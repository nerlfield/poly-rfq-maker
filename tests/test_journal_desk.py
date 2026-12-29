"""V2: identical decisions and balances after cutoff, archive retirement and SIGKILL."""

import json
import signal
import socket
import sqlite3
import subprocess
import sys
import zlib
from dataclasses import replace

import pytest

from poly_rfq.backtest.desk_replay import replay_journal
from poly_rfq.execution import journal_runner as runner
from poly_rfq.execution.journal_desk import NAME
from poly_rfq.execution.s0 import S0, SPEC
from poly_rfq.storage.journal import Consumer, JournalWriter
from poly_rfq.storage.journal_archive import archive_closed, retire
from poly_rfq.storage.journal_events import Kind, LegView, Packet, Stamp, encode
from scripts.verify_desk_fills import verify_desk_fills
from tests.test_desk_replay import T, _request, _settlement, _start, _trade

S = 1_000_000_000


def stamp(i, ts):
    return Stamp("writer", 1, i, ts, ts)


def request(i, ts, rid, *, admitted=True, health=True, jump=0.0):
    q = replace(_request(rid, ts), ws_healthy=health)
    views = tuple(
        LegView(
            m.leg_position_id,
            replace(
                b, recv_ts_ns=ts - 45 * S, observed_ts_ns=ts, ws_verified_ns=ts if health else 0
            ),
            m,
            1,
            1,
            T - 1,
            jump,
            True,
            jump_observed_ns=ts,
        )
        for (_, m), (_, b) in zip(_start()[:2], _start()[2:], strict=True)
    )
    return Packet.request(
        stamp(i, ts),
        q,
        admitted=admitted,
        policy="recorded",
        reason="allow" if admitted else "ban",
        legs=views if admitted else (),
    )


def fixture(path, *, policy="h60-v1"):
    with JournalWriter(path) as w:
        w.offer(
            Packet.observation(
                stamp(1, T - 1),
                Kind.CONNECTION,
                action="begin",
                health_policy=policy,
                capture_profile="decisions-v1",
                jump_window_s=180,
            )
        )
        w.offer(request(2, T, "r1"))
        w.offer(request(3, T + S, "r2"))
        w.offer(Packet.confirmation(stamp(4, T + 11 * S), _trade()))
        w.offer(Packet.confirmation(stamp(5, T + 11 * S), _trade()))
        w.offer(Packet.observation(stamp(6, T + 12 * S), Kind.GAP, scope="rfq", reason="offline"))
        w.offer(request(7, T + 13 * S, "blocked", admitted=False))
        w.offer(request(8, T + 14 * S, "no_ws", health=False))
        w.offer(request(9, T + 15 * S, "moved", jump=0.04))
        w.offer(Packet.observation(stamp(10, T + 26 * S), Kind.CLOCK))
        w.offer(Packet.confirmation(stamp(11, T + 60 * S), _settlement()))
        w.offer(request(12, T + 62 * S, "resolved"))
        assert w.flush() == 12


def state(out):
    with sqlite3.connect(out / "paper.sqlite") as db:
        return json.loads(zlib.decompress(db.execute("SELECT state FROM checkpoint").fetchone()[0]))


def test_hard_kill_and_archived_recovery(tmp_path):
    src, out, control = tmp_path / "capture", tmp_path / "resume", tmp_path / "control"
    fixture(src)
    # Hard kill after an uncommitted transaction has started, not a graceful close.
    cmd = """
import os, signal, sys
from pathlib import Path
from poly_rfq.execution import journal_runner as j
real=j._commit
def commit(db,engine,*args):
    if engine.seq>4:
        db.execute('UPDATE checkpoint SET seq=5')
        os.kill(os.getpid(),signal.SIGKILL)
    real(db,engine,*args)
j._commit=commit
j.run(Path(sys.argv[1]),Path(sys.argv[2]),batch_size=3)
"""
    crashed = subprocess.run([sys.executable, "-c", cmd, str(src), str(out)], timeout=30)
    assert crashed.returncode == -signal.SIGKILL
    mid = state(out)
    assert mid["seq"] == 4 and mid["extras"]["pend_coll"] > 0 and len(mid["pending"]) == 1
    assert mid["tracker"]["cash"] < 50000 and not mid["tracker"]["all_fills"][0]["settled"]
    prefix = replay_journal(src, through=4)
    assert verify_desk_fills(prefix, src)["verified_fills"] == 1
    baseline = runner.run(src, control)
    assert archive_closed(src) == 1
    archived = Consumer(src, "recorder", "v2")
    assert len(archived.poll()) == 12
    archived.checkpoint(b"verified")
    retire(src, 1)
    restored = runner.run(src, out, batch_size=1)
    assert encode(restored) == encode(baseline) == encode(replay_journal(src, archive=True))
    assert state(control) == state(out)
    assert list(runner.records(control)) == list(runner.records(out))
    assert runner.run(src, out) == restored
    assert verify_desk_fills(restored, src)["strategies"][NAME]["settled"] == 1
    assert restored["raw"]["duplicate"] == 1 and restored["raw"]["filtered"] == 1
    portfolio = restored["strategies"][NAME]
    assert portfolio["pending"] == 0 and portfolio["summary"]["counts"]["uncertain_expired"] == 1
    assert portfolio["fills"][0]["shares"] == 2 and portfolio["cash_error_usd"] == pytest.approx(
        0, abs=1e-6
    )
    assert [row["decision"]["reason"] for _, row in runner.records(out) if "decision" in row] == [
        "QUOTED",
        "QUOTED",
        "UNHEALTHY_LEG_WS",
        "FAST_JUMP_TOXICITY",
        "RESOLVED_LEG",
    ]


def test_locked_profile_isolated_and_immutable(tmp_path):
    src, out = tmp_path / "capture", tmp_path / "desk"
    fixture(src)
    with runner.experiment(src, out, S0.load()), pytest.raises(ValueError, match="Another desk"):
        runner.run(src, out)
    with (
        pytest.raises(ValueError, match="new experiment"),
        runner.experiment(src, out, replace(S0.load(), base_edge=0.02)),
    ):
        pytest.fail()
    fixture(tmp_path / "source2")
    with pytest.raises(ValueError, match="new experiment"):
        runner.run(tmp_path / "source2", out)
    with pytest.raises(ValueError, match="outside"):
        runner.run(src, src / "bad")
    fixture(tmp_path / "old", policy="legacy")
    with pytest.raises(ValueError, match="H60"):
        runner.run(tmp_path / "old", tmp_path / "bad")
    for change in [
        dict(unknown=1),
        dict(enforce_deadline=True),
        dict(max_leg_risk=20),
        dict(max_leg_spread=0.5),
        dict(quote_ttl_s=0),
    ]:
        f = tmp_path / "config.json"
        f.write_bytes(encode(json.loads(SPEC.read_bytes()) | change))
        with pytest.raises(ValueError):
            S0.load(f)


def test_offline_only_and_replay_cutoff(tmp_path, monkeypatch):
    src, out = tmp_path / "capture", tmp_path / "desk"
    fixture(src)
    monkeypatch.setattr(socket, "socket", lambda *args: pytest.fail("desk created socket"))
    report = runner.run(src, out, through=6)
    assert report["through_seq"] == 6
    assert report["strategies"][NAME]["pending"] == 1
    assert state(out)["pending"][0]["confirmation_uncertain"]
    assert not report["strategies"][NAME]["fills"][0]["settled"]
    with pytest.raises(ValueError, match="Cutoff"):
        runner.run(src, out, through=3)
    with pytest.raises(ValueError, match="Cutoff"):
        runner.run(src, out, through=13)
    with sqlite3.connect(out / "paper.sqlite") as db:
        db.execute("UPDATE checkpoint SET digest='broken'")
    with pytest.raises(ValueError, match="Damaged"):
        runner.run(src, out)


def test_failed_delivery_rolls_back_and_replays_only_uncommitted(tmp_path, monkeypatch):
    src, out = tmp_path / "capture", tmp_path / "desk"
    fixture(src)
    runner.run(src, out, through=3)
    before = state(out)
    original = runner.journal.read

    def interrupted(*args, **kwargs):
        for event in original(*args, **kwargs):
            if event.seq == 5:
                raise runner.journal.JournalError("forced read failure after trade")
            yield event

    with monkeypatch.context() as m:
        m.setattr(runner.journal, "read", interrupted)
        with pytest.raises(runner.journal.JournalError, match="forced"):
            runner.run(src, out, follow=True)
    assert state(out) == before
    assert json.loads((out / "status.json").read_text())["last_sequence"] == 3
    assert runner.run(src, out, follow=True) == replay_journal(src)
    assert [phase for phase, row in runner.records(out) if row.get("fill")] == ["catchup"]
    with sqlite3.connect(out / "paper.sqlite") as db:
        db.execute("UPDATE batches SET digest='tampered'")
    with pytest.raises(ValueError, match="batch"):
        list(runner.records(out))
