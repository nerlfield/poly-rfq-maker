"""The audit reads only the isolated capture and ledger created in each test."""

import json
import sqlite3
from contextlib import closing

import pytest

from poly_rfq.backtest.paper_audit import checkpoint
from poly_rfq.backtest.paper_evidence import Evidence
from poly_rfq.backtest.paper_monitor import Activity
from poly_rfq.execution.journal_desk import JournalDesk
from poly_rfq.execution.journal_runner import run
from poly_rfq.storage.journal_archive import archive_closed
from scripts.reconcile_journal_paper import reconcile
from tests.test_journal_desk import fixture


@pytest.fixture
def paths(tmp_path):
    src, desk, dst = (tmp_path / n for n in ("capture", "desk", "validation"))
    fixture(src)
    return src, desk, dst


def test_cross_window_settlement_and_cold_rebuild(paths):
    src, desk, dst = paths
    run(src, desk, through=3)
    assert "TimeoutError" in reconcile(*paths)["error"]
    assert not (dst / "verified.z").exists()
    archive_closed(src)
    a = reconcile(*paths)
    assert a["pending"] == 2 and a["verified_fills"] == 0
    run(src, desk, through=4)
    b = reconcile(*paths)
    assert (b["after_seq"], b["events_checked"], b["verified_fills"], b["settled"]) == (3, 1, 1, 0)
    run(src, desk, follow=True)
    c = reconcile(*paths)
    assert c["after_seq"] == 4 and c["settled"] == 1
    assert c["delivery"]["replay"]["realized_pnl"] == pytest.approx(-0.475)
    assert c["delivery"]["catchup"]["settled"] == 0
    d = reconcile(*paths, full=True)
    assert d["after_seq"] == 0 and d["state_sha256"] == c["state_sha256"]
    assert d["trace"] == c["trace"] and d["delivery"] == c["delivery"]
    assert len((dst / "parity.jsonl").read_text().splitlines()) == 5


def test_bad_quote_reports_first_field_and_does_not_advance(paths, monkeypatch):
    src, desk, dst = paths
    archive_closed(src)
    run(src, desk, through=2)
    assert reconcile(*paths)["status"] == "pass"
    verified = (dst / "verified.z").read_bytes()
    run(src, desk)
    original = JournalDesk._quote

    def wrong_price(self, ticket):
        d = original(self, ticket)
        if d["accepted"]:
            d["price_e6"] += 1
        return d

    with monkeypatch.context() as m:
        m.setattr(JournalDesk, "_quote", wrong_price)
        failure = reconcile(*paths)
    assert failure["status"] == "failed"
    diff = failure["difference"]
    assert (diff["seq"], diff["field"], diff["rfq_id"]) == (3, "record.decision.price_e6", "r2")
    assert (dst / "verified.z").read_bytes() == verified
    assert json.loads((dst / "parity.json").read_text()) == failure
    assert reconcile(*paths)["after_seq"] == 2


def test_no_venue_trade_no_pass(paths, monkeypatch):
    src, desk, dst = paths
    archive_closed(src)
    run(src, desk)
    original = Evidence.observe

    def lose_trade(self, *args):
        original(self, *args)
        self.trades.clear()

    monkeypatch.setattr(Evidence, "observe", lose_trade)
    assert "Missing venue evidence" in reconcile(*paths)["error"]
    assert not (dst / "verified.z").exists()


def test_corrupted_ledger_and_audit_state(paths):
    src, desk, dst = paths
    archive_closed(src)
    run(src, desk, through=3)
    assert reconcile(*paths)["status"] == "pass"
    (dst / "verified.z").write_bytes(b"bad")
    assert "Damaged validation checkpoint" in reconcile(*paths)["error"]
    assert reconcile(*paths, full=True)["status"] == "pass"
    run(src, desk)
    with closing(sqlite3.connect(desk / "paper.sqlite")) as db, db:
        db.execute("UPDATE batches SET digest='changed' WHERE last=12")
    assert "Damaged paper batch" in reconcile(*paths)["error"]
    with pytest.raises(ValueError, match="Damaged paper batch"):
        Activity().advance(desk, checkpoint(desk)[1])


def test_silent_stream_while_paper_keeps_advancing():
    from scripts.monitor_journal_paper import check_progress

    def tick(t, previous=None, requests=10, frames=20, archive=3):
        row = dict(
            capture_id="a",
            updated_ns=t * 10**9,
            committed=100 + t,
            through_seq=99 + t,
            archive_through=archive,
            alerts=[],
            feed=dict(requests=requests, clob_frames=frames, rfq_reconnects=0, clob_reconnects=0),
        )
        check_progress(row, previous)
        return row

    baseline = tick(1)
    assert not baseline["alerts"]
    quiet = tick(61, baseline, frames=30)
    assert quiet["alerts"] == ["rfq_not_advancing"]
    stuck = tick(602, quiet, requests=42, frames=30)
    assert set(stuck["alerts"]) == {"clob_not_advancing", "archive_not_advancing"}
    assert tick(632, stuck, requests=51, frames=40, archive=600)["alerts"] == []
    with pytest.raises(ValueError, match="regressed"):
        tick(633, stuck, archive=1)


def test_replay_freshness_uses_event_time_not_job_finish(tmp_path):
    from scripts.monitor_journal_paper import check_parity

    path = tmp_path / "parity.json"
    now = 6000 * 10**9

    def check():
        row = dict(capture_id="a", committed=13, through_seq=12, updated_ns=now, alerts=[])
        check_parity(row, path)
        return row

    assert check()["alerts"] == ["parity_pending"]
    result = dict(status="pass", capture_id="a", through_seq=8, updated_ns=now, cutoff_ns=1)
    path.write_text(json.dumps(result))
    assert check()["alerts"] == ["parity_stale"]
    path.write_text(json.dumps(result | dict(cutoff_ns=now)))
    assert check()["unverified_events"] == 4 and not check()["alerts"]
    path.write_text(json.dumps(result | dict(capture_id="other")))
    assert check()["alerts"] == ["parity_failed"]
    path.write_text(json.dumps(result | dict(status="failed")))
    assert check()["alerts"] == ["parity_failed"]


def test_activity_split_and_cash_from_events(paths):
    src, desk, _ = paths
    run(src, desk, through=3)
    activity = Activity()
    a = activity.advance(desk, checkpoint(desk)[1])
    assert a["replay"]["pending"] == 2
    run(src, desk, follow=True)
    _, engine, _ = checkpoint(desk)
    b = activity.advance(desk, engine)
    assert b == Activity().advance(desk, engine)
    assert b["replay"]["unique_combos"] == b["replay"]["confirmed_catchup"] == 1
    assert b["catchup"]["fills"] == 0 and b["replay"]["settled"] == 1
    engine.desk.cash += 0.01
    with pytest.raises(ValueError, match="Cash"):
        activity.advance(desk, engine)


def test_rust_disagreement_pinpoints_quote():
    from poly_rfq.backtest.paper_audit import Divergence
    from poly_rfq.backtest.paper_rust import check_decision

    row = {
        "decision": dict(
            rfq_id="test", reason="QUOTED", fair_p=0.4, price_e6=420000, size_e6=5000000
        )
    }
    with pytest.raises(Divergence) as err:
        check_decision(98, "forward", row, [98, "test", "QUOTED", 0.4, 420001, 5000000])
    assert err.value.detail["field"] == "rust.price_e6"


def test_rust_incremental_parity(paths):
    import os
    from pathlib import Path

    rust = Path(os.getenv("RFQ_RUST_AUDIT", "rust_replay/target/audit/release/journal_audit"))
    if not rust.is_file():
        pytest.skip("Build the optional journal_audit binary first")
    src, desk, dst = paths
    archive_closed(src)
    for seq in [3, 4, 12]:
        run(src, desk, through=seq)
        out = reconcile(*paths, rust=rust)
        assert out["status"] == "pass", out.get("error")
        assert out["rust"]["through_seq"] == seq
    assert out["settled"] == 1
    assert reconcile(*paths)["status"] == "failed"
    cold = reconcile(*paths, rust=rust, full=True)
    assert cold["rust"]["status"] == "pass" and cold["trace"] == out["trace"]


def test_monitor_does_not_treat_python_only_as_dual(tmp_path):
    from scripts.monitor_journal_paper import check_parity

    path = tmp_path / "parity.json"
    for rust in (
        {},
        {"status": "pass", "through_seq": 2},
        {"status": "failed", "through_seq": 3},
        {"status": "pass", "through_seq": 3},
    ):
        path.write_text(
            json.dumps(
                dict(capture_id="test", status="pass", through_seq=3, cutoff_ns=10, rust=rust)
            )
        )
        row = dict(capture_id="test", through_seq=4, committed=4, alerts=[], updated_ns=12)
        check_parity(row, path, require_rust=True)
        assert (row["parity"] == "pass") == (rust == {"status": "pass", "through_seq": 3})


def test_stale_monitor_sample_not_reported_healthy(tmp_path):
    from scripts.paper_health import report

    out = tmp_path / "data/phase6"
    out.mkdir(parents=True)
    (out / "health.json").write_text(json.dumps({"updated_ns": 1, "alerts": [], "ledger": "pass"}))
    with pytest.raises(ValueError, match="old"):
        report(tmp_path, 100 * 10**9)


@pytest.mark.parametrize("case", ["duplicate", "clock", "future", "trade"])
def test_settlement_uses_first_knowable_journal_time(tmp_path, case):
    from dataclasses import replace

    from poly_rfq.execution.journal_desk import NAME
    from poly_rfq.storage.journal import JournalWriter
    from poly_rfq.storage.journal_events import Kind, Packet
    from scripts.verify_desk_fills import verify_desk_fills
    from tests.test_desk_replay import T, _settlement, _trade
    from tests.test_journal_desk import S, request, stamp

    src, desk, dst = (tmp_path / n for n in ("capture", "desk", "validation"))
    st = _settlement()
    raw = st.recv_ts_ns
    expected = raw + 115_246
    with JournalWriter(src) as w:
        w.offer(
            Packet.observation(
                stamp(1, T - 1),
                Kind.CONNECTION,
                action="begin",
                health_policy="h60-v1",
                capture_profile="decisions-v1",
                jump_window_s=180,
            )
        )
        w.offer(request(2, T, "r1"))
        trade = _trade()
        if case == "trade":
            # All outcomes known before a delayed trade confirmation is processed.
            st = replace(st, recv_ts_ns=T + 10 * S, resolved_at_ms=(T + 9 * S) // 10**6)
            w.offer(Packet.confirmation(stamp(3, st.recv_ts_ns), st))
            expected = trade.recv_ts_ns + 115_246
            w.offer(Packet.observation(stamp(4, expected), Kind.CLOCK))
            w.offer(Packet.confirmation(stamp(5, trade.recv_ts_ns), trade))
        else:
            w.offer(Packet.confirmation(stamp(3, trade.recv_ts_ns), trade))
            if case == "duplicate":
                w.offer(
                    Packet.observation(
                        stamp(4, expected - 1), Kind.LEG_OUTCOME, pid="a", payout=1.0
                    )
                )
                w.offer(
                    Packet.observation(stamp(5, expected), Kind.LEG_OUTCOME, pid="b", payout=0.5)
                )
                w.offer(Packet.confirmation(stamp(6, raw), st))
            elif case == "clock":
                w.offer(Packet.observation(stamp(4, expected), Kind.CLOCK))
                w.offer(Packet.confirmation(stamp(5, raw), st))
            else:
                w.offer(
                    Packet.confirmation(stamp(4, raw), replace(st, resolved_at_ms=raw // 10**6 + 1))
                )
                expected = raw + 2 * S
                w.offer(Packet.observation(stamp(5, expected), Kind.CLOCK))
    archive_closed(src)
    run(src, desk, through=5 if case == "duplicate" else 4)
    first = reconcile(src, desk, dst)
    assert first["status"] == "pass", first
    assert first["settled"] == int(case == "duplicate")
    report = run(src, desk)
    fill = report["strategies"][NAME]["fills"][0]
    assert fill["settled_ts_ns"] == expected
    for full in (False, True):
        result = reconcile(src, desk, dst, full=full)
        assert result["status"] == "pass", result
        assert result["settled"] == 1
    assert verify_desk_fills(report, src)["verified_fills"] == 1
    fill["settled_ts_ns"] -= 1
    with pytest.raises(ValueError, match="Settlement time mismatch"):
        verify_desk_fills(report, src)


def test_upgrade_pre_clock_proof_from_archive(paths):
    import hashlib
    import zlib

    from poly_rfq.storage.journal_events import encode

    src, desk, dst = paths
    archive_closed(src)
    run(src, desk, through=11)
    assert reconcile(*paths)["settled"] == 1
    proof = dst / "verified.z"
    state = json.loads(zlib.decompress(proof.read_bytes()[32:]))
    prior = state["evidence"]
    prior["outcomes"] = prior.pop("clock")["known"]
    for outcome in prior["outcomes"].values():
        outcome[0] -= 115_246  # legacy minimum timestamp, must not be carried forward
    for _, trade in prior["trades"].values():
        del trade["journal_ns"]
    body = zlib.compress(encode(state))
    proof.write_bytes(hashlib.sha256(body).digest() + body)
    run(src, desk)
    upgraded = reconcile(*paths)
    assert upgraded["status"] == "pass" and upgraded["after_seq"] == 11
    upgraded_state = proof.read_bytes()
    assert reconcile(*paths, full=True)["status"] == "pass"
    assert proof.read_bytes() == upgraded_state


def test_conflicting_backdated_leg_rejected():
    from poly_rfq.storage.audit import SettlementClock
    from poly_rfq.storage.journal_events import Event, Kind, encode
    from tests.test_journal_desk import stamp

    clock = SettlementClock()
    clock.observe(
        Event("test", 1, stamp(1, 20), Kind.LEG_OUTCOME, encode(dict(pid="a", payout=1.0)))
    )
    with pytest.raises(ValueError, match="Conflicting"):
        clock.observe(
            Event("test", 2, stamp(2, 19), Kind.LEG_OUTCOME, encode(dict(pid="a", payout=0.0)))
        )
