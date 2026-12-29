"""H60 must attest the underlying socket and book at this RFQ, never redate depth."""

import json
import subprocess
import sys
from dataclasses import asdict, replace

import pytest

from poly_rfq.backtest.desk_replay import replay_desk
from poly_rfq.config import PricingConfig, configure_desk_pricing
from poly_rfq.execution.paper_desk import StrategyTracker
from poly_rfq.feeds.health import FeedHealth
from poly_rfq.pricing.leg_fair import estimate_leg_fair
from scripts.fair_value_study import BRIDGE_SCRIPT, RUST_BIN, _ledger, _python_parity
from tests.test_desk_replay import LEGS, MS, T, _book, _request, _start, _write
from tests.test_feed_recovery import markets

S = 1000 * MS


@pytest.fixture
def clock(monkeypatch):
    now = [T + 45 * S]
    monkeypatch.setattr("poly_rfq.feeds.health.time.monotonic_ns", lambda: now[0])
    monkeypatch.setattr("poly_rfq.feeds.health.time.time_ns", lambda: now[0])
    return now


def _ready(h, token="a", conn="clob-0"):
    h.attempt(conn)
    h.subscribed(conn, [token])
    h.snapshot(conn, token)


def test_heartbeat_outstanding_and_reconnect(clock):
    h = FeedHealth("health")
    _ready(h)
    c = "clob-0"

    def ok(gen=1):
        return h.quote_healthy(c, gen, "a", clock[0])

    assert not ok()
    h.pong(c)  # unsolicited
    assert not ok()
    h.ping(c)
    h.pong(c)
    assert ok() and not ok(2)
    h.ping(c)
    for _ in range(50):
        clock[0] += 100 * MS
        h._tick()
    assert not ok()  # 5s overdue, even with a recent previous PONG
    h.ping(c)
    h.pong(c)
    assert not ok()
    h.ping(c)
    h.pong(c)
    assert ok()
    h.disconnected(c, ConnectionError(), 1)
    assert not ok()
    _ready(h)
    assert not ok(2)
    h.ping(c)
    h.pong(c)
    assert ok(2)
    for _ in range(200):
        clock[0] += 100 * MS
        h._tick()
    assert ok(2)
    clock[0] += 1
    assert not ok(2)


def test_physical_mirror_source_stall_and_immutable_cut(clock):
    reader, _ = markets(complement=True)
    h = reader.health = FeedHealth("feed")
    c = "clob-1"
    _ready(h, "b", c)
    h.ping(c)
    h.pong(c)
    reader._disconnect(reader._shards[0], 1)
    pid, b = reader.quote_book("a", clock[0])
    assert pid == "b" and b.conn_id == c and b.recv_ts_ns == T and b.ws_verified_ns == clock[0]
    assert reader.get_leg_book("b").ws_verified_ns is None
    assert reader.quote_book("a", clock[0] - 1)[1].ws_verified_ns == 0
    clock[0] += S
    assert reader.quote_book("a", clock[0])[1].ws_verified_ns == 0
    h._tick()
    assert reader.quote_book("a", clock[0])[1].ws_verified_ns == 0
    clock[0] += 1
    h.ping(c)
    h.pong(c)
    assert reader.quote_book("a", clock[0])[1].ws_verified_ns == clock[0]
    reader._shards[1].wired.clear()
    assert reader.quote_book("a", clock[0])[1].ws_verified_ns == 0
    assert b.recv_ts_ns == T and b.ws_verified_ns == T + 45 * S


def test_desk_age_and_no_reservations_without_health():
    cfg = PricingConfig()
    configure_desk_pricing(cfg)
    assert estimate_leg_fair(_book("a"), _start()[0][1], T + 60 * S, cfg).is_valid
    assert not estimate_leg_fair(_book("a"), _start()[0][1], T + 60 * S + 1, cfg).is_valid
    tracker = StrategyTracker("test", require_ws_health=True)
    replay_desk(_start() + [(T, _request())], tracker=tracker)
    assert (
        tracker.rejects["UNHEALTHY_LEG_WS"] == 1 and not tracker.pending and tracker.pend_coll == 0
    )


@pytest.mark.skipif(not RUST_BIN.exists(), reason="build release replay first")
def test_h60_python_rust_boundary_and_same_depth_rechecks(tmp_path):
    (tmp_path / "kickoff_times.json").write_text("{}")
    (tmp_path / "resolutions.json").write_text("[]")
    _write(
        tmp_path,
        "leg_metadata",
        [dict(asdict(m), recv_ts_ns=t, tags_json="[]") for t, m in _start()[:2]],
    )
    rows = []
    reqs = []
    for i, (age, ok, proof) in enumerate(
        [
            (16 * S, None, None),
            (20 * S, True, True),
            (22 * S, False, False),
            (35 * S, True, False),
            (45 * S, True, True),
            (55 * S, True, None),
            (60 * S, True, True),
            (60 * S + 1, True, True),
        ]
    ):
        ts = T + age
        if proof is not None or not rows:
            for pid in LEGS:
                stamp = (
                    ts
                    if proof or pid == "a" and proof is not None
                    else (0 if proof is not None else None)
                )
                rows.append(
                    dict(
                        asdict(_book(pid)),
                        write_ts_ns=ts,
                        trigger="rfq_arrival",
                        ws_verified_ns=stamp,
                    )
                )
        reqs.append(
            dict(
                asdict(replace(_request(f"q{i}", ts), ws_healthy=ok)),
                leg_position_ids_json=json.dumps(LEGS),
                observed_jump_3m=0.0,
                jump_history_complete=True,
            )
        )
    _write(tmp_path, "leg_snapshots", rows)
    _write(tmp_path, "rfq_requests", reqs)
    end = T + 100 * S
    out = tmp_path / "export.json"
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
    run = json.loads(out.read_text())
    _python_parity(tmp_path, [], end, run, _ledger(run, tmp_path))
    for desk in run["trackers"]:
        assert desk["counts"]["quoted"] == 3
        assert desk["rejects"]["STALE_LEG"] == 2
        assert desk["rejects"]["UNHEALTHY_LEG_WS"] == 3
