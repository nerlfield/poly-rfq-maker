"""Feed diagnostics must not change eligibility, FIFO order or delivery."""

from __future__ import annotations

import asyncio
import json
import queue
from unittest.mock import AsyncMock

import pytest

from poly_rfq.config import FeedsConfig, PolymarketCredentials
from poly_rfq.feeds.health import FeedHealth, WriteQueue, fresh_book, percentiles
from poly_rfq.feeds.rfq_ws import CombosRFQListener
from poly_rfq.types import LegBook
from scripts.bench_feed_health import exercise
from scripts.verify_s0_reference import fingerprint


def test_fifo_signature_and_oldest_age(monkeypatch):
    clock = iter([0, 1_000_000, 2_000_000, 2_500_000])
    monkeypatch.setattr("poly_rfq.feeds.health.time.monotonic_ns", lambda: next(clock))
    q = WriteQueue(maxsize=2)
    q.put_nowait(("raw", 0))
    q.put_nowait(None)
    with pytest.raises(queue.Full):
        q.put_nowait("full")
    assert q.oldest_ms() == 2
    assert q.get_nowait() == ("raw", 0)
    assert q.oldest_ms() == 1.5
    assert q.get_nowait() is None
    assert q.oldest_ms() == 0


def test_repeated_failures_span_one_gap(monkeypatch):
    now = 1_000_000
    monkeypatch.setattr("poly_rfq.feeds.health.time.monotonic_ns", lambda: now)
    h = FeedHealth("test")
    h.attempt("clob-0")
    h.subscribed("clob-0", ["old-token"])
    h.disconnected("clob-0", OSError("SECRET"), 1)
    now += 3_000_000
    h.attempt("clob-0")
    h.disconnected("clob-0", TimeoutError(), 2)
    now += 5_000_000
    h.attempt("clob-0")
    h.subscribed("clob-0", ["first-token", "second-token"])
    h.snapshot("clob-0", "old-token")
    assert h.events[-1]["event"] == "subscribe"
    h.snapshot("clob-0", "first-token")
    assert h.events[-1]["event"] == "first_snapshot"
    assert h.events[-1]["gap_ms"] == 8
    assert h.events[-1]["generation"] == 3
    assert h.events[-1]["attempt_ms"] == 0
    h.snapshot("clob-0", "second-token")
    assert h.events[-1]["event"] == "snapshots_complete"
    assert not any(s in str(h.events) for s in ("SECRET", "first-token", "old-token"))


@pytest.mark.asyncio
async def test_ping_failure_is_recorded_without_credentials():
    health = FeedHealth("test")
    health.attempt("rfq-1")
    reader = CombosRFQListener(
        FeedsConfig(), PolymarketCredentials(api_key="SECRET"), health=health
    )
    ws = AsyncMock()
    ws.ping.side_effect = TimeoutError("SECRET")
    with pytest.raises(TimeoutError):
        await reader._probe(ws, "rfq-1")
    assert health.events[-1]["error"] == "TimeoutError"
    assert "SECRET" not in str(health.events)
    ws.ping.side_effect = None
    pong = asyncio.get_running_loop().create_future()
    pong.set_result(0.01)
    ws.ping.return_value = pong
    await reader._probe(ws, "rfq-1")
    assert health.events[-1]["event"] == "pong"
    assert health.events[-1]["since_last_ping_ms"] >= 0


@pytest.mark.asyncio
async def test_redacted_health_log_and_drop_counts(tmp_path):
    health = FeedHealth("test")
    q = asyncio.Queue(maxsize=1)
    health.resolve(q, ("leg-A",))
    health.resolve(q, ("leg-B",))
    assert q.get_nowait() == ("leg-A",)
    health.request(500, 100_000_000, True)
    health.request(500, 600_000_000, False)
    cfg = FeedsConfig(rfq_ws_url="not-a-public-url", clob_ws_max_sockets=28)
    stop = asyncio.Event()
    stop.set()
    path = tmp_path / "diag" / "test.jsonl"
    await health.monitor(stop, path, cfg, lambda: {"write_queue_drops": 1})
    text = path.read_text()
    assert "not-a-public-url" not in text and "leg-A" not in text
    first, m, last = [json.loads(line) for line in text.splitlines()]
    assert first["settings"]["clob_ws_max_sockets"] == 28
    assert m["write_queue_drops"] == m["resolver_queue_drops"] == 1
    assert m["requests"] == 2 and m["all_books_fresh"] == 1
    assert m["slack_ms"]["p50"] == -100 and m["slack_ms"]["p99"] == 400
    assert last["event"] == "stop"
    h = FeedHealth("test", capacity=2)
    for _ in range(3):
        h.record("event")
    assert h.dropped == 1
    await h.flush(tmp_path)  # A directory cannot be opened as a file
    assert h.dropped == 3 and h.write_errors == 1


def test_age_diagnostic_has_no_lookahead():
    now = 16_000_000_000
    assert not fresh_book(None, now)
    assert fresh_book(LegBook("leg", recv_ts_ns=now - 15_000_000_000), now)
    assert not fresh_book(LegBook("leg", recv_ts_ns=now - 15_000_000_001), now)
    assert not fresh_book(LegBook("leg", recv_ts_ns=now + 1), now)
    assert not fresh_book(LegBook("leg", recv_ts_ns=now, observed_ts_ns=now + 1), now)
    assert percentiles([]) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["reader", "record", "paper"])
async def test_offline_benchmark_roundtrip(tmp_path, mode):
    result = await exercise(mode, tmp_path, count=16, rate=400, burst=8, updates=2)
    assert result["fresh"] == 16
    assert result["rows"] == (0 if mode == "reader" else 16)
    assert result["quotes"] == ([16] * 4 if mode == "paper" else [])


def test_reference_is_order_sensitive_and_checks_cash():
    s0 = {
        "cash_error_usd": 0,
        "fills": [dict(rfq_id=i, settled=False) for i in range(2)],
        "summary": dict(
            counts=dict(received=2, quoted=2, executed=2), settled_fills=0, realized_pnl_usd=0
        ),
    }
    ledger = dict(
        start_ns=1,
        end_ns=2,
        initial_cash=50000,
        settings={},
        strategies={"s0": s0},
        verification={"prefixes": [dict(cut_ns=1, requests=1, digest="test")]},
    )
    original = fingerprint(ledger)
    s0["fills"].reverse()
    assert original["ordered_fills"] != fingerprint(ledger)["ordered_fills"]
    s0["cash_error_usd"] = 0.01
    with pytest.raises(ValueError, match="cash conservation"):
        fingerprint(ledger)


def test_report_includes_retries_and_unrecovered_gaps(tmp_path):
    from scripts.feed_health_report import summarize

    rows = []

    def append(t, event, conn="", **fields):
        rows.append(dict(session="fixture", event=event, mono_ns=t * 10**9, conn=conn, **fields))

    append(0, "start", settings={})
    append(0, "attempt", "rfq-0")
    append(0, "attempt", "clob-0")
    append(1, "ping_failed", "rfq-0", error="TimeoutError")
    append(1, "disconnect", "rfq-0", error="TimeoutError")
    append(2, "attempt", "rfq-0")
    append(3, "disconnect", "rfq-0", error="TimeoutError")
    append(4, "attempt", "rfq-0")
    append(5, "authenticated", "rfq-0")
    append(7, "disconnect", "clob-0", error="OSError")
    append(
        9, "health", loop_lag_ms={"p100": 11}, requests=10, all_books_fresh=8, write_queue_drops=1
    )
    append(10, "stop")
    path = tmp_path / "diag.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = summarize(path)
    assert report["coverage_warning"]
    assert report["fresh_fraction"] == 0.8
    assert report["feeds"]["rfq"]["recovery_ms"]["p50"] == 4000
    assert report["feeds"]["rfq"]["disconnects"] == 2
    assert report["feeds"]["clob"]["unresolved_intervals"] == 1
    assert report["feeds"]["clob"]["detected_gap_seconds_per_connection_hour"] == 1080
    assert report["loop_lag_max_in_ping_failure_intervals_ms"]["p99"] == 11
    with path.open("a") as f:
        f.write(json.dumps(dict(session="other", event="attempt", mono_ns=11 * 10**9)))
    with pytest.raises(ValueError, match="Mixed sessions"):
        summarize(path)


@pytest.mark.asyncio
@pytest.mark.parametrize("paper,guarded", [(False, False), (True, False), (True, True)])
async def test_launchers_record_effective_settings_and_final_health(
    tmp_path, monkeypatch, paper, guarded
):
    from poly_rfq.config import AppConfig
    from scripts import run_listener, run_paper_desk
    from scripts.feed_health_report import summarize

    module = run_paper_desk if paper else run_listener
    cfg = AppConfig()
    cfg.feeds.clob_ws_max_sockets = 3
    cfg.feeds.bot_filter_enabled = False
    cfg.feeds.telemetry_interval_s = 0.1
    cfg.storage.min_free_gib = 0.0
    creds = PolymarketCredentials(
        api_key="test-secret",
        api_secret="test-secret",
        api_passphrase="test-secret",
        signer_address="test",
        maker_address="test",
    )
    monkeypatch.setattr(module, "load_credentials", lambda _: creds)
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", lambda *_: None)
    for attr in (
        "fetch_gamma_combo_markets",
        "fetch_combo_catalog",
        "resolve_position_ids",
        "poll_settlements",
    ):
        monkeypatch.setattr(module.CatalogClient, attr, AsyncMock(return_value=[]))
    monkeypatch.setattr(module.ClobMarketListener, "run", AsyncMock())

    async def fake_run(self):
        self.health.attempt("rfq-0")
        import time

        self.health.ready("rfq-0", "authenticated")
        await self._handle_raw_text(
            json.dumps(
                dict(
                    type="RFQ_REQUEST",
                    rfq_id="test-id",
                    condition_id="unknown",
                    leg_position_ids=["1", "2"],
                    direction="BUY",
                    requested_size=dict(unit="notional", value_e6="5000000"),
                )
            ),
            time.time_ns(),
            "rfq-0",
        )
        self.on_gap(time.time_ns())

    monkeypatch.setattr(module.CombosRFQListener, "run", fake_run)
    if paper:
        monkeypatch.setattr(module.DeskWebServer, "start", AsyncMock())
        monkeypatch.setattr(module.DeskWebServer, "stop", AsyncMock())
    run = module.run_paper_desk if paper else module.run_listener
    await asyncio.wait_for(
        run(
            cfg,
            env_path="unused",
            data_dir=str(tmp_path),
            duration_s=0.15,
            **({"guarded_s0": guarded} if paper else {}),
        ),
        timeout=6,
    )
    (path,) = (tmp_path / "diagnostics").glob("*.jsonl")
    assert "test-secret" not in path.read_text()
    report = summarize(path)
    assert report["settings"]["clob_ws_max_sockets"] == (28 if paper else 3)
    assert report["requests"] == 1 and report["all_books_fresh"] == 0
    assert report["stopped_cleanly"] and not report["coverage_warning"]
    if paper:
        ckpt = json.loads((tmp_path / "state/checkpoint.json").read_text())
        assert ckpt["primary"]["name"] == ("m7_s0_continuous_v1" if guarded else "m7_default")
    else:
        from poly_rfq.backtest.desk_replay import iter_desk_events
        from poly_rfq.storage.parquet_worker import ParquetCompactionWorker
        from poly_rfq.types import FeedGap, RFQRequest

        worker = ParquetCompactionWorker(tmp_path, min_free_gib=0.01)
        worker.compact_once(include_current=True)
        events = [event for _, event in iter_desk_events(tmp_path)]
        assert events[0] == FeedGap("session")
        assert isinstance(events[1], RFQRequest)
        assert events[1].jump_history_complete is False and events[1].observed_jump_3m == 0
        assert events[2:] == [FeedGap("rfq")]
