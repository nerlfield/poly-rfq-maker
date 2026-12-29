"""Only simulated, local-journal S0 variants. No loaded credentials or order submission."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from poly_rfq.backtest.desk_replay import replay_journal
from poly_rfq.backtest.paper_audit import checkpoint
from poly_rfq.execution.journal_runner import records, run
from poly_rfq.execution.s0 import S0, SIZING, paper_spec
from poly_rfq.storage import journal
from poly_rfq.storage.journal_archive import archive_closed
from poly_rfq.storage.journal_events import Kind, Packet, encode
from scripts.reconcile_journal_paper import reconcile
from scripts.verify_desk_fills import verify_desk_fills
from tests.test_desk_replay import T, _settlement, _trade
from tests.test_journal_desk import S, request, stamp


def repeat_tape(src):
    with journal.JournalWriter(src) as w:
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
        # Different requester, opposite side and leg order, still the same parlay.
        q = request(3, T + S, "r2")
        data = json.loads(q.body)
        data["legs"].reverse()
        req = data["request"]
        req["leg_position_ids"].reverse()
        req.update(
            direction="SELL",
            size_unit="shares",
            requested_value_e6=100_000_000,
            requestor_public_id="other",
        )
        w.offer(replace(q, body=encode(data)))
        w.offer(request(4, T + 2 * S, "r3"))
        w.offer(request(5, T + 3 * S, "r4"))
        # A small confirmation releases the unused part, not the entire reservation.
        w.offer(Packet.confirmation(stamp(6, T + 11 * S), _trade()))
        w.offer(request(7, T + 12 * S, "r5"))
        w.offer(request(8, T + 40 * S, "r6"))  # all remaining offers expired
        w.offer(Packet.confirmation(stamp(9, T + 60 * S), _settlement()))
        assert w.flush() == 9
    assert archive_closed(src) == 1


@pytest.mark.parametrize(
    "profile,expected",
    [
        ("cap10g10", [10, 0, 0, 0, 8.525, 8.525]),
        ("cap10g25", [10, 10, 5, 0, 8.525, 10]),
        ("cap10", [10] * 6),
    ],
)
def test_repeat_limits_and_restart(tmp_path, profile, expected):
    src, desk = tmp_path / "src", tmp_path / "desk"
    repeat_tape(src)
    run(src, desk, sizing=profile, through=6)
    manifest, engine, _ = checkpoint(desk, sizing=profile)
    assert manifest["strategy"] == f"s0-h60-{profile}"
    assert engine.desk.exec_locked == pytest.approx(1.475)
    with pytest.raises(ValueError, match="new experiment"):
        run(src, desk)
    with pytest.raises(ValueError, match="Wrong paper"):
        checkpoint(desk)
    result = run(src, desk, sizing=profile)
    assert result == replay_journal(src, sizing=profile, archive=True)
    assert verify_desk_fills(result, src)["verified_fills"] == 1
    assert [
        row["decision"].get("coll", 0) for _, row in records(desk) if "decision" in row
    ] == pytest.approx(expected, abs=1e-6)
    assert checkpoint(desk, sizing=profile)[1].desk.realized_pnl == pytest.approx(-0.475)


def test_control_and_small_requests(tmp_path):
    src, desk = tmp_path / "src", tmp_path / "desk"
    repeat_tape(src)
    assert paper_spec() == S0.load() and paper_spec().max_single_coll == 500
    with pytest.raises(ValueError):
        run(src, desk, sizing="unrecognized")
    run(src, desk, through=2)
    assert checkpoint(desk)[1].desk.pend_coll > 10
    small = tmp_path / "small"
    with journal.JournalWriter(small) as w:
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
        for i, amount in enumerate((2_000_000, 100_000), start=2):
            q = request(i, T + i, str(i))
            data = json.loads(q.body)
            data["request"].update(size_unit="notional", requested_value_e6=amount)
            w.offer(replace(q, body=encode(data)))
        assert w.flush() == 3
    out = tmp_path / "small-desk"
    run(small, out, sizing="cap10g25")
    a, b = [row["decision"] for _, row in records(out)]
    assert 0 < a["coll"] < 10
    assert b["reason"] == "SIZE_BELOW_MINIMUM"


def test_shadow_read_failure_does_not_mark_capture(tmp_path):
    src = tmp_path / "src"
    repeat_tape(src)
    next(src.glob("*.seg")).unlink()
    with pytest.raises(journal.JournalError):
        run(src, tmp_path / "desk", sizing="cap10")
    assert journal.status(src)["status"] == "sealed"


@pytest.mark.parametrize("profile", SIZING)
def test_sizing_parity(tmp_path, profile):
    rust = Path(os.getenv("RFQ_RUST_AUDIT", "rust_replay/target/audit/release/journal_audit"))
    if not rust.is_file():
        pytest.skip("Build the optional journal_audit binary first")
    src, desk, out = tmp_path / "src", tmp_path / "desk", tmp_path / "audit"
    repeat_tape(src)
    for end in (6, 9):
        run(src, desk, sizing=profile, through=end)
        result = reconcile(src, desk, out, sizing=profile, rust=rust)
        assert result["status"] == "pass", result
        assert result["rust"]["through_seq"] == end
    assert result["verified_fills"] == result["settled"] == 1


def test_compare_uses_shared_forward_quote_and_one_cutoff(tmp_path):
    import sqlite3
    from contextlib import closing

    from scripts.sizing_status import compare

    src = tmp_path / "capture"
    repeat_tape(src)
    a, b = tmp_path / "a", tmp_path / "b"
    run(src, a, batch_size=1, sizing="cap10")
    run(src, b, batch_size=2, sizing="cap10g25")
    assert compare([a, b], 9) is None
    # First quote forward on both. One later missed batch, confirmation delivered
    # during catch-up, settlement one event beyond the first comparison cutoff.
    for desk in (a, b):
        with closing(sqlite3.connect(desk / "paper.sqlite")) as db, db:
            db.execute("UPDATE batches SET phase='forward'")
            if desk == a:
                db.execute("UPDATE batches SET phase='catchup' WHERE last IN (4,6)")
    first, count, skipped, stats = compare([a, b], 8)
    assert (first, count, skipped) == (2, 5, 1)
    assert [s.quotes for s in stats] == [5, 4]
    assert all(len(s.opened) == 1 and not s.settled for s in stats)
    *_, stats = compare([a, b], 9)
    assert all(s.settled == 1 and not s.opened and s.pnl == pytest.approx(-0.475) for s in stats)
    with closing(sqlite3.connect(b / "paper.sqlite")) as db, db:
        db.execute("UPDATE batches SET phase='catchup' WHERE last=3")
    *_, stats = compare([a, b], 9)
    assert all(not s.settled and not s.combos for s in stats)
