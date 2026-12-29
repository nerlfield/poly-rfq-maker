"""Continuity failures must not reuse depth or assume absence of market movement."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from dataclasses import asdict, replace

import pytest
import websockets

from poly_rfq.backtest.desk_analysis import AnalysisDesk
from poly_rfq.backtest.desk_replay import replay_desk
from poly_rfq.config import FeedsConfig
from poly_rfq.feeds.catalog import MarketCatalog
from poly_rfq.feeds.clob_ws import ClobMarketListener
from poly_rfq.feeds.recovery import WINDOW_NS, ContinuousJumps
from poly_rfq.pricing.physics import Soccer4DCalibrator
from poly_rfq.types import FeedGap, LegMeta
from scripts.fair_value_study import BRIDGE_SCRIPT, RUST_BIN, _ledger, _python_parity
from tests.test_desk_replay import LEGS, MS, T, _book, _request, _start, _trade, _write


def snapshot(pid="a", price=".4"):
    return dict(
        event_type="book",
        asset_id=pid,
        bids=[dict(price=price, size="400")],
        asks=[dict(price=".55", size="500")],
    )


def delta(pid="a"):
    return dict(
        event_type="price_change",
        price_changes=[dict(asset_id=pid, side="BUY", price=".45", size=400)],
    )


def markets(*, capacity=2, per_socket=1, complement=False):
    cfg = FeedsConfig(
        clob_ws_max_sockets=1 if per_socket >= capacity else 2,
        clob_ws_tokens_per_socket=per_socket,
        clob_ws_max_tracked_legs=capacity,
        clob_ws_dedup_complements=False,
    )
    catalog = MarketCatalog()
    for pid in LEGS:
        catalog.upsert_leg(
            LegMeta(
                pid,
                "pair" if complement else "cond-" + pid,
                outcome_side="Yes" if pid == "a" else "No",
            )
        )
    gaps = []
    reader = ClobMarketListener(
        cfg, catalog, on_book_gap=lambda positions, ts, reason: gaps.append((positions, reason))
    )
    reader.request_subscribe_position_ids(LEGS)
    for shard in reader._shards:
        shard.generation = 1
        shard.connected = True
        shard.wired.update(shard.tokens)
        for pid in shard.tokens:
            reader._apply_event_dict(snapshot(pid), T, shard.conn_id, generation=1)
    return reader, gaps


def test_disconnect_scope_and_source_fallback():
    reader, gaps = markets()
    a, b = reader._shards
    reader._apply_event_dict(
        dict(event_type="last_trade_price", asset_id="a", price=0.43),
        T + 5000 * MS,
        a.conn_id,
        generation=1,
    )
    assert reader.get_leg_book("a").recv_ts_ns == T
    reader._disconnect(a, 1)
    reader._disconnect(a, 1)
    assert gaps == [(("a",), "disconnect")]
    assert reader.get_leg_book("a") is None and reader.get_leg_book("b").recv_ts_ns == T
    reader._apply_event_dict(snapshot("a"), T + 5100 * MS, b.conn_id, generation=1)
    assert reader.get_leg_book("a") is None
    a.generation = 2
    a.connected = True
    a.wired.update(a.tokens)
    reader._apply_event_dict(snapshot("a"), T + 5200 * MS, a.conn_id, generation=1)
    assert reader.get_leg_book("a") is None
    reader._apply_event_dict(snapshot("a"), T + 5300 * MS, a.conn_id, generation=2)
    reader._disconnect(a, 1)
    assert reader.get_leg_book("a").recv_ts_ns == T + 5300 * MS
    reader, gaps = markets(complement=True)
    reader._disconnect(reader._shards[0], 1)
    assert reader.get_leg_book("a").best_bid == pytest.approx(0.45)
    assert gaps[0][0] == ("a", "b")
    reader._disconnect(reader._shards[1], 1)
    assert reader.get_leg_book("a") is None and reader.get_leg_book("b") is None


def test_no_resurrection_after_unsubscribe_eviction_or_malformed_frame():
    reader, gaps = markets(per_socket=2)
    shard = reader._shards[0]
    reader.unsubscribe_position_ids(["a"], mark_resolved=False)
    reader.request_subscribe_position_ids(["a"])
    reader._apply_event_dict(snapshot(), T + 1, shard.conn_id, generation=1)
    assert reader.get_leg_book("a") is None
    reader._apply_event_dict(
        dict(event_type="book", asset_id="b", bids=[]), T + 2, shard.conn_id, generation=1
    )
    reader._apply_event_dict(delta("b"), T + 3, shard.conn_id, generation=1)
    assert reader.get_leg_book("b") is None
    assert [r for _, r in gaps] == ["unsubscribe", "incomplete_snapshot"]
    reader, gaps = markets(per_socket=2)
    reader._token_sub_mono["a"] = -1e30
    reader.catalog.upsert_leg(LegMeta("c", "c"))
    reader.request_subscribe_position_ids(["c"])
    reader._apply_event_dict(snapshot("a"), T + 1, "clob-0", generation=1)
    assert reader.get_leg_book("a") is None and reader.subscribed_token_count == 2
    assert gaps == [(("a",), "eviction")]


@pytest.mark.asyncio
async def test_local_socket_reconnect_waits_per_token_for_full_snapshot():
    second = asyncio.Event()
    send_first = asyncio.Event()
    ready = asyncio.Event()
    release = asyncio.Event()
    observed = []
    attempts = []

    def update(book):
        observed.append(book.leg_position_id)
        if len(observed) == 3:
            ready.set()

    async def server(ws):
        attempts.append(json.loads(await ws.recv()))
        if len(attempts) == 1:
            await ws.send(json.dumps([snapshot("a"), snapshot("b")]))
            await ws.close(code=1011, reason="test")
        else:
            second.set()
            await send_first.wait()
            await ws.send(
                json.dumps(
                    [
                        delta("a"),
                        dict(event_type="best_bid_ask", asset_id="b", best_bid=0.4, best_ask=0.5),
                        snapshot("a"),
                    ]
                )
            )
            await release.wait()

    async with websockets.serve(server, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        cfg = FeedsConfig(
            clob_ws_url=f"ws://127.0.0.1:{port}",
            clob_ws_max_sockets=1,  # this fixture reconnects a single shared socket
            reconnect_min_backoff_s=0.01,
            reconnect_max_backoff_s=0.03,
        )
        reader = ClobMarketListener(cfg, MarketCatalog(), on_book_update=update)
        for pid in LEGS:
            reader.catalog.upsert_leg(LegMeta(pid, "cond-" + pid))
        assert reader.request_subscribe_position_ids(LEGS) == 2
        task = asyncio.create_task(reader.run())
        try:
            await asyncio.wait_for(second.wait(), 3)
            assert reader.tracked_book_count == 0
            send_first.set()
            await asyncio.wait_for(ready.wait(), 3)
            assert reader.get_leg_book("a") and reader.get_leg_book("b") is None
            assert reader.ignored_before_snapshot == 2
            assert observed == ["a", "b", "a"]
        finally:
            send_first.set()
            release.set()
            reader.stop()
            await asyncio.wait_for(task, 3)


def test_jump_guard_coverage_and_cache_invalidation():
    history = ContinuousJumps()
    history.update(_book("a", 0.50))
    history.update(_book("a", 0.58, T + MS))
    history.update(_book("a", 0.50, T + 2 * MS))
    assert not history.read("a", T + WINDOW_NS - 1)[1]
    value, complete = history.read("a", T + WINDOW_NS)
    assert value == pytest.approx(0.08) and complete
    history.invalidate(("a",))
    history.update(_book("a", 0.5, T + WINDOW_NS))
    assert history.read("a", T + WINDOW_NS) == (0, False)
    assert history.read("a", T + 2 * WINDOW_NS) == (0, True)
    history.update(replace(_book("a", 0.5, T + 2 * WINDOW_NS), best_ask=None))
    assert not history.read("a", T + 2 * WINDOW_NS)[1]
    cal = Soccer4DCalibrator()
    cal._cache.update({("a", 1): None, ("b", 1): None})
    cal.invalidate({"a"})
    assert list(cal._cache) == [("b", 1)]


def test_missed_confirmation_versus_late_confirmed_fill():
    for trade in [False, True]:
        ledger = AnalysisDesk("m7")
        events = _start() + [(T, _request()), (T + MS, FeedGap("rfq"))]
        if trade:
            events.extend([(_trade().recv_ts_ns, _trade())] * 2)
        replay_desk(events, tracker=ledger, end_ns=T + 30_000 * MS)
        assert ledger.counts.get("uncertain_expired", 0) == int(not trade)
        assert ledger.counts["executed"] == int(trade)
        assert not ledger.pending and ledger.pend_coll == pytest.approx(0)
        assert ledger.as_result()["timed_out"] == 0
        restored = AnalysisDesk("m7")
        restored.load_checkpoint(ledger.to_checkpoint())
        assert restored.counts == ledger.counts


@pytest.mark.skipif(not RUST_BIN.exists(), reason="build release replay first")
def test_python_rust_gap_parity(tmp_path):
    (tmp_path / "kickoff_times.json").write_text("{}")
    (tmp_path / "resolutions.json").write_text("[]")
    _write(
        tmp_path,
        "leg_metadata",
        [dict(asdict(m), recv_ts_ns=ts, tags_json="[]") for ts, m in _start()[:2]],
    )
    _write(
        tmp_path,
        "leg_snapshots",
        [
            dict(asdict(_book(pid, ts=ts)), write_ts_ns=ts, trigger="rfq_arrival")
            for pid, ts in [("a", T), ("b", T), ("a", T + 4 * MS)]
        ],
    )
    _write(
        tmp_path,
        "feed_gaps",
        [
            dict(
                kind=kind,
                recv_ts_ns=T + ms * MS,
                reason="test",
                session_id="s",
                leg_position_ids_json=json.dumps(pids),
            )
            for ms, kind, pids in [(1, "rfq", []), (2, "book", ["a"]), (9, "session", [])]
        ],
    )
    _write(
        tmp_path,
        "rfq_requests",
        [
            dict(
                asdict(_request(f"r{ms}", T + ms * MS)),
                leg_position_ids_json=json.dumps(LEGS),
                observed_jump_3m=jump,
                jump_history_complete=ready,
            )
            for ms, jump, ready in [
                (0, 0.0, True),
                (3, 0.0, True),
                (5, 0.0, False),
                (6, 0.04, True),
                (7, 0.0, True),
                (10, 0.0, True),
            ]
        ],
    )
    end = T + 60_000 * MS
    out = tmp_path / "result.json"
    subprocess.run(
        [
            RUST_BIN,
            "--data-dir",
            tmp_path,
            "--resolutions-json",
            tmp_path / "resolutions.json",
            "--kickoffs-json",
            tmp_path / "kickoff_times.json",
            "--python",
            sys.executable,
            "--bridge-script",
            BRIDGE_SCRIPT,
            "--end-ns",
            str(end),
            "--out-json",
            out,
            "--study",
            "all",
        ],
        check=True,
    )
    raw = json.loads(out.read_text())
    ledger = _ledger(raw, tmp_path)
    _python_parity(tmp_path, [], end, raw, ledger)
    for trk in raw["trackers"]:
        assert trk["counts"]["uncertain_expired"] == 2
        assert trk["counts"]["quoted"] == 2
        assert trk["rejects"]["MISSING_LEG_BOOK"] == 2
        assert trk["rejects"]["INCOMPLETE_JUMP_HISTORY"] == 1
        assert trk["rejects"]["FAST_JUMP_TOXICITY"] == 1


def test_guarded_ledger_separation(tmp_path):
    from scripts.run_paper_desk import _guard_profile

    legacy = tmp_path / "state"
    legacy.mkdir()
    with pytest.raises(ValueError, match="empty"):
        _guard_profile(tmp_path, True, 30, True)
    with pytest.raises(ValueError, match="30-minute"):
        _guard_profile(tmp_path, True, 5, False)
    target = tmp_path / "isolated"
    target.mkdir()
    settings = _guard_profile(target, True, 30, True)
    assert settings == dict(max_trailing_jump=0.04, expiry_buffer_s=1800)
    assert _guard_profile(target, True, 30, False) == settings
    with pytest.raises(ValueError, match="separate"):
        _guard_profile(target, False, 30, False)
    with pytest.raises(ValueError, match="fresh"):
        _guard_profile(target, True, 30, True)


def test_disconnect_invalidates_actual_owner_after_catalog_eviction():
    catalog = MarketCatalog(max_legs=1)
    catalog.upsert_leg(LegMeta("original", "A"), clob_token_id="token-A")
    affected = []
    listener = ClobMarketListener(
        FeedsConfig(), catalog, on_book_gap=lambda ids, *_: affected.extend(ids)
    )
    listener.request_subscribe_position_ids(["original"])
    listener._apply_event_dict(snapshot("token-A"), T, "clob-0")
    assert listener.get_leg_book("original") is not None
    catalog.upsert_leg(LegMeta("new", "B"), clob_token_id="token-B")
    assert not catalog.has_clob_mapping("original")
    shard = listener._shards[0]
    shard.connected = True
    listener._disconnect(shard, 0)
    catalog.upsert_leg(LegMeta("original", "A"), clob_token_id="token-A")
    assert listener.tracked_book_count == 0 and listener.get_leg_book("original") is None
    assert affected == ["original"]
