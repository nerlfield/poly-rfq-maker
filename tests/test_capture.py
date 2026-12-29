"""Phase 4: real local sockets and a separate journal process, no venue access."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import websockets

from poly_rfq.config import AppConfig, PolymarketCredentials
from poly_rfq.feeds.capture import MarketCapture
from poly_rfq.feeds.catalog import CatalogClient
from poly_rfq.feeds.collector import run_capture
from poly_rfq.feeds.delivery import TimedMarketConnection
from poly_rfq.storage.capture_worker import ArchiveWorker, metrics
from poly_rfq.storage.ingress import CaptureWriter, Observation
from poly_rfq.storage.journal import Consumer, JournalError, JournalWriter, read, status
from poly_rfq.storage.journal_events import Kind, LegView, Packet, Stamp
from poly_rfq.types import LegMeta, RFQRequest, RFQTrade, Settlement
from scripts.feed_health_report import summarize
from scripts.journal import verify
from scripts.verify_desk_fills import verify_desk_fills
from tests.test_feed_recovery import delta, snapshot
from tests.test_verify_desk_fills import MS, _sample

ROOT = Path(__file__).resolve().parents[1]
CREDS = PolymarketCredentials(
    api_key="sensitive-fixture",
    api_secret="other-fixture",
    api_passphrase="pass",
    signer_address="signer",
    maker_address="maker",
)


def request(rid="r", user="pub"):
    return dict(
        type="RFQ_REQUEST",
        rfq_id=rid,
        requestor_public_id=user,
        condition_id="cond",
        direction="BUY",
        leg_position_ids=["a", "b"],
        requested_size={"unit": "shares", "value_e6": 10000000},
    )


def archive_cli(root):
    return json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                "scripts/run_storage_worker.py",
                "--journal",
                str(root),
                "--once",
            ],
            cwd=ROOT,
            timeout=20,
        )
    )


def tick(n):
    now = time.time_ns()
    return Observation(Stamp("clock", 1, n, now, now), Kind.CLOCK, {"tick": n})


def test_resume_while_live_and_retire_only_after_last_ack(tmp_path):
    root = tmp_path / "tape"
    w = CaptureWriter(root, min_free_gib=0, segment_seconds=0.08)

    def send(n):
        w.emit(tick(n))
        until = time.monotonic() + 4
        while time.monotonic() < until and status(root)["high"] < n:
            time.sleep(0.01)
        assert status(root)["high"] == n

    try:
        lagging = Consumer(root, "other", "fixture")
        send(1)
        time.sleep(0.1)
        send(2)
        first = archive_cli(root)
        assert first["archive_checkpoint"] == 1 and first["archive_lag_events"] == 1
        # No archive process while producer and hot journal continue.
        send(3)
        time.sleep(0.1)
        send(4)
        assert metrics(root)["archive_lag_events"] == 3
        second = archive_cli(root)
        assert second["archive_checkpoint"] == 3 and second["archive_lag_events"] == 1
        assert second["capture_id"] == first["capture_id"]
    finally:
        w.close()
    archive = ArchiveWorker(root, min_free_gib=0, retire_after_s=0)
    assert archive.run_once()["retired"] == 0
    assert [e.seq for e in lagging.poll()] == [1, 2, 3, 4]
    lagging.checkpoint(b"ok")
    assert archive.run_once()["retired"] == 4
    assert archive.run_once()["published"] == 0
    assert [e.data["tick"] for e in read(root)] == [1, 2, 3, 4]
    assert verify(root) == verify(root, archive=True)


def test_reject_low_disk_and_detect_killed_journal(tmp_path):
    root = tmp_path / "tape"
    with pytest.raises(JournalError, match="reserve"):
        CaptureWriter(root, min_free_gib=1e8)
    assert not root.exists()
    w = CaptureWriter(root, min_free_gib=0)
    w.process.kill()
    w.process.join(4)
    with pytest.raises(JournalError, match="unavailable"):
        w.check()
    with pytest.raises(JournalError, match="Unclean"):
        w.close()
    assert status(root, audit=True)["status"] == "unclean"
    with pytest.raises(JournalError):
        ArchiveWorker(root, min_free_gib=0).run_once()


def test_overflow_stops_capture(tmp_path):
    root = tmp_path / "tape"
    w = CaptureWriter(root, min_free_gib=0, capacity=1)
    try:
        with pytest.raises(JournalError, match="full"):
            for n in range(1, 10000):
                w.emit(tick(n))
    finally:
        w.close(complete=False)
    assert status(root, audit=True)["status"] == "incomplete"
    with pytest.raises(JournalError):
        list(read(root))


@pytest.mark.parametrize(
    "compact,delay", [(False, None), (True, None), (True, "increment"), (True, "queue")]
)
@pytest.mark.asyncio
async def test_local_collector_and_archive(monkeypatch, tmp_path, compact, delay):
    if delay == "queue":
        # Age the data message at the parser boundary; leave both clocks, its wire
        # timestamp, the RFQ socket and the subsequent healthy heartbeat untouched.
        process = TimedMarketConnection.process_event

        def queued(self, event):
            before = len(self.pending_ns)
            process(self, event)
            if len(self.pending_ns) > before and b"price_changes" in event.data:
                self.pending_ns[-1] -= 1_100_000_000

        monkeypatch.setattr(TimedMarketConnection, "process_event", queued)
    got_book = asyncio.Event()
    send_resolution = asyncio.Event()
    recv_trade = asyncio.Event()

    async def gamma(self, **_):
        out = []
        for pid in ("a", "b"):
            m = LegMeta(pid, "cond" + pid, event_id=pid)
            self.catalog.upsert_leg(m)
            self.on_leg_metadata(m, time.time_ns())
            out.append((m, pid))
        return out

    async def empty(self, *args, **kw):
        return []

    monkeypatch.setattr(CatalogClient, "fetch_gamma_combo_markets", gamma)
    for name in ("fetch_combo_catalog", "resolve_position_ids", "poll_settlements"):
        monkeypatch.setattr(CatalogClient, name, empty)

    async def market(ws):
        await ws.recv()
        stamp = time.time_ns() // 1_000_000 - (11_000 if delay == "increment" else 0)
        change = dict(delta("a"), timestamp=str(stamp))
        await ws.send(json.dumps([snapshot("a"), snapshot("b"), change]))
        # In compact mode, observe a genuine socket PING/PONG before the RFQ.
        # Full mode exercises the no-first-heartbeat rejection instead.
        if compact:
            assert await ws.recv() == "PING"
            await ws.send("PONG")
        got_book.set()
        await send_resolution.wait()
        for pid in ("a", "b"):
            await ws.send(
                json.dumps(
                    dict(
                        event_type="market_resolved",
                        market="cond" + pid,
                        winning_asset_id=pid,
                        assets_ids=[pid, "other" + pid],
                    )
                )
            )
        await ws.wait_closed()

    async def rfq(ws):
        assert json.loads(await ws.recv())["type"] == "auth"
        await ws.send(json.dumps({"type": "auth", "success": True}))
        await got_book.wait()
        await asyncio.sleep(0.05)
        for frame in (
            request(),
            request(),
            dict(request(), type="RFQ_TRADE", size_e6=7000000, blended_price_e6=400000),
        ):
            await ws.send(json.dumps(frame))
        await asyncio.sleep(0.05)
        recv_trade.set()
        send_resolution.set()
        await ws.wait_closed()

    async with (
        websockets.serve(rfq, "127.0.0.1", 0) as rfqs,
        websockets.serve(market, "127.0.0.1", 0) as markets,
    ):
        cfg = AppConfig()
        cfg.storage.min_free_gib = 0
        cfg.feeds.rfq_ws_connections = 1
        cfg.feeds.clob_ws_max_sockets = 1  # server sends both legs on this connection
        cfg.feeds.clob_ws_ping_interval_s = 0.1
        cfg.feeds.rfq_ws_url = "ws://127.0.0.1:" + str(rfqs.sockets[0].getsockname()[1])
        cfg.feeds.clob_ws_url = "ws://127.0.0.1:" + str(markets.sockets[0].getsockname()[1])
        cfg.feeds.telemetry_interval_s = 0.25
        root = tmp_path / "v2"
        summary = await asyncio.wait_for(
            run_capture(cfg, CREDS, root, duration_s=1.2, decision_only=compact), 12
        )
    assert recv_trade.is_set()
    health = summarize(next((root / "diagnostics").glob("*.jsonl")))
    assert health["stopped_cleanly"] and not health["coverage_warning"]
    assert health["journal"]["committed"] == summary["offered"]
    assert health["journal"]["archive_lag_events"] == summary["offered"]
    assert summary["offered"] == summary["committed"]
    events = list(read(root))
    assert events[0].data["action"] == "begin" and events[-1].data["action"] == "end"
    assert not any(b"sensitive-fixture" in e.body for e in events)
    assert set(e.kind for e in events) >= {
        Kind.CLOCK,
        Kind.META,
        Kind.SUBSCRIPTION,
        Kind.TRADE,
        Kind.LEG_OUTCOME,
        Kind.SETTLEMENT,
    }
    (req,) = [e for e in events if e.admitted]
    leg = req.data["legs"][0]
    assert leg["book"]["best_bid"] == 0.45
    eligible = compact and delay is None
    assert req.data["request"]["ws_healthy"] is eligible
    assert all(
        x["book"]["ws_verified_ns"] == (req.stamp.recv_ns if eligible else 0)
        for x in req.data["legs"]
    )
    if compact:
        assert not any(e.kind in (Kind.SNAPSHOT, Kind.DELTA) for e in events)
    else:
        assert events[leg["book_version"] - 1].kind == Kind.DELTA
        assert any(e.kind == Kind.SNAPSHOT for e in events)
    assert events[leg["metadata_version"] - 1].kind == Kind.META
    assert any(e.data.get("action") == "authenticated" for e in events)
    assert not list((root / "normalized").glob("*"))
    assert archive_cli(root)["archive_checkpoint"] == len(events)
    assert list(read(root, archive=True)) == events
    from scripts.capture_report import report

    audit = report(root)
    assert audit["profile"] == ("decisions-v1" if compact else "depth-v2")
    assert audit["archive_matches"] and audit["fresh"] == audit["admitted"] == 1
    assert audit["health_policy"] == "h60-v1"
    assert audit["delivery_policy"] == "market-delivery-v1"
    assert audit["first_filter"]["unhealthy_leg_ws"] == int(not eligible)
    stats = health["market_delivery"]["clob-0"]
    assert stats["snapshots"] == 2 and stats["increments"] == 1
    assert stats["late_increments"] == int(delay == "increment")
    assert stats["wait_ge_1s"] == int(delay == "queue")
    assert stats["blocks"] == int(bool(delay))
    if delay:
        from poly_rfq.execution.journal_runner import records, run
        from scripts.reconcile_journal_paper import reconcile

        rust = ROOT / "rust_replay/target/audit/release/journal_audit"
        for sizing in (None, "cap10", "cap10g10", "cap10g25"):
            desk = tmp_path / (sizing or "control")
            run(root, desk, sizing=sizing)
            (decision,) = [d["decision"] for _, d in records(desk) if "decision" in d]
            assert decision["reason"] == "UNHEALTHY_LEG_WS"
            if rust.is_file():
                result = reconcile(root, desk, desk / "audit", sizing=sizing, rust=rust)
                assert result["status"] == "pass", result
                assert result["rust"]["through_seq"] == len(events)
    assert any('"storage"' in p.read_text() for p in (root / "diagnostics").glob("*.jsonl"))


@pytest.mark.asyncio
async def test_missing_filtered_and_frozen_inputs():
    events = []

    class Banned:
        def is_banned(self, worker, **kw):
            return True

        def record_dropped_banned(self, *args, **kw):
            pass

    cap = MarketCapture("offline", AppConfig().feeds, CREDS, Banned(), events.append)
    try:
        cap.health.attempt("rfq-0")
        await cap.rfq._handle_raw_text(json.dumps(request()), 1000, "rfq-0")
        assert events[-1].kind == Kind.REQUEST and not events[-1].fields["admitted"]
        assert events[-1].fields["reason"] == "banned"
        await cap.rfq._handle_raw_text("{invalid", 1500, "rfq-0")
        assert events[-1].kind == Kind.GAP
        cap.rfq.bot_filter = None
        await cap.rfq._handle_raw_text(json.dumps(request("before")), 2000, "rfq-0")
        missing = events[-1]
        for pid in ("a", "b"):
            m = LegMeta(pid, pid, event_id=pid)
            cap.catalog.upsert_leg(m)
            cap.meta(m, 2500)
            cap.clob.request_subscribe_position_ids([pid])
            owner = cap.clob._token_to_shard[pid]
            cap.clob._apply_event_dict(snapshot(pid), 3000, f"clob-{owner}")
        await cap.rfq._handle_raw_text(json.dumps(request("after")), 4000, "rfq-0")
        frozen = events[-1]
        cap.clob._apply_event_dict(delta("a"), 5000, "clob-0")
        assert json.loads(missing.encode().body)["legs"][0]["book"] is None
        assert json.loads(frozen.encode().body)["legs"][0]["book"]["best_bid"] == 0.4
    finally:
        await cap.client.close()


def test_independent_fill_verification_after_retirement(tmp_path):
    report = _sample(tmp_path / "v1")
    root = tmp_path / "v2"
    ids = ("one", "two")
    req = RFQRequest(
        "a",
        "user",
        "c",
        "yes",
        "no",
        ids,
        "BUY",
        requested_value_e6=4000000,
        recv_ts_ns=1000 * MS,
        submission_deadline_ms=1251,
        exchange_ts_ms=900,
    )
    trade = RFQTrade(
        "a",
        "user",
        "c",
        ids,
        "BUY",
        side="YES",
        blended_price_e6=400000,
        size_e6=7000000,
        executed_at_ms=1500,
        recv_ts_ns=1600 * MS,
    )
    settle = Settlement("other", ("two", "three"), (0.5, 0.0), 0.0, 1.0, "partial", 2000, 1900 * MS)

    def at(i, t):
        return Stamp("fixture", 1, i, t * MS, t * MS)

    with JournalWriter(root) as w:
        w.offer(
            Packet.request(
                at(1, 1000),
                req,
                admitted=True,
                reason="pass",
                policy="v1",
                legs=tuple(
                    LegView(pid, None, None, None, None, None, 0, False, "missing", "missing")
                    for pid in ids
                ),
            )
        )
        w.offer(Packet.confirmation(at(2, 1600), trade))
        w.offer(Packet.observation(at(3, 1800), Kind.LEG_OUTCOME, pid="one", payout=1.0))
        w.offer(Packet.confirmation(at(4, 1900), settle))
        # The v2 event clock must advance before a future-dated outcome is knowable.
        w.offer(Packet.observation(at(5, 2000), Kind.CLOCK))
    ArchiveWorker(root, min_free_gib=0, retire_after_s=0).run_once()
    with pytest.raises(ValueError, match="Settlement status"):
        verify_desk_fills(dict(report, through_seq=4), root)
    assert verify_desk_fills(report, tmp_path / "v1") == verify_desk_fills(report, root)
    with pytest.raises(ValueError, match="Settlement status"):
        verify_desk_fills(dict(report, end_ns=2000 * MS - 1), root)


def test_fast_jump_range_matches_tick_store_including_expiry_and_overflow():
    from random import Random

    from poly_rfq.feeds.recovery import WINDOW_NS, ContinuousJumps
    from poly_rfq.types import LegBook

    rng = Random(846)
    j = ContinuousJumps()
    for cycle in range(4):
        j.invalidate(["leg"])
        for i in range(7600):
            t = 10**15 + i * (30_000_000 if cycle != 3 else 1_000_000)
            if cycle == 0:
                price = rng.randint(5, 95) / 100.0
            elif cycle == 1:
                price = 0.61 if i % 2503 else 0.39
            else:
                price = 0.1 + 0.0001 * i
            j.update(LegBook("leg", best_bid=price - 0.01, best_ask=price + 0.01, recv_ts_ns=t))
            if i % 13 == 0 or i in (2049, 6000, 6147, 7599):
                for ts in (t, t + 1, t + WINDOW_NS // 2, t + WINDOW_NS + 1, t):
                    assert j.read("leg", ts)[0] == j._legs["leg"].window.range_abs(
                        ts - WINDOW_NS, ts
                    )


@pytest.mark.asyncio
async def test_fatal_feed_exit_marks_interval_unusable(tmp_path, monkeypatch):
    from poly_rfq.feeds.clob_ws import ClobMarketListener
    from poly_rfq.feeds.rfq_ws import CombosRFQListener, FatalAuthError

    async def fatal(self):
        await asyncio.sleep(0.05)
        raise FatalAuthError("offline test refusal")

    async def empty(self, *a, **kw):
        return []

    async def idle(self):
        await asyncio.Event().wait()

    monkeypatch.setattr(CombosRFQListener, "run", fatal)
    monkeypatch.setattr(ClobMarketListener, "run", idle)
    for name in ("fetch_combo_catalog", "fetch_gamma_combo_markets", "poll_settlements"):
        monkeypatch.setattr(CatalogClient, name, empty)
    root = tmp_path / "incomplete"
    cfg = AppConfig()
    cfg.storage.min_free_gib = 0
    with pytest.raises(FatalAuthError):
        await asyncio.wait_for(run_capture(cfg, CREDS, root, duration_s=2), 12)
    assert status(root, audit=True)["status"] == "incomplete"
    report = summarize(next((root / "diagnostics").glob("*.jsonl")))
    assert not report["stopped_cleanly"] and report["coverage_warning"]
    with pytest.raises(JournalError):
        ArchiveWorker(root, min_free_gib=0).run_once()


def test_empty_but_sealed_capture_never_counts_as_healthy(tmp_path):
    path = tmp_path / "diag.jsonl"
    rows = [
        dict(event="start", settings={}),
        dict(
            event="health",
            loop_lag_ms={},
            capture_sealed=True,
            capture_failed=False,
            committed=3,
            offered=3,
            requests=0,
            all_books_fresh=0,
            ipc_peak=1,
            dedup_bytes=0,
            diagnostic_drops=0,
            diagnostic_write_errors=0,
            resolver_queue_drops=0,
        ),
        dict(event="stop"),
    ]
    path.write_text(
        "".join(
            json.dumps(dict(row, session="test", mono_ns=i)) + "\n" for i, row in enumerate(rows)
        )
    )
    report = summarize(path)
    assert report["stopped_cleanly"] and report["coverage_warning"]
    assert "no_rfq_authentication" in report["journal"]["coverage_flags"]
    assert "no_admitted_requests" in report["journal"]["coverage_flags"]
