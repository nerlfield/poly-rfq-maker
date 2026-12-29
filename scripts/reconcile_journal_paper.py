#!/usr/bin/env python3
"""Reconcile one committed S0-H60 checkpoint with verified Parquet, never the hot journal."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
import zlib
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from poly_rfq.backtest.paper_audit import (
    Divergence,
    archive_events,
    checkpoint,
    readonly,
    replay_batches,
    require,
)
from poly_rfq.backtest.paper_evidence import Evidence
from poly_rfq.backtest.paper_rust import rust_check
from poly_rfq.execution.journal_desk import JournalDesk
from poly_rfq.storage.journal_events import encode
from scripts.continuous_paper import location
from scripts.monitor_journal_paper import publish


def wait_for_archive(root, paper, timeout):
    deadline = time.monotonic() + timeout
    while True:
        with closing(readonly(root / "index.sqlite")) as db:
            cid, high, status = db.execute("SELECT id,high,status FROM capture").fetchone()
            require(
                cid == paper.capture_id and high >= paper.seq and status in ("open", "sealed"),
                "Wrong or incomplete capture",
            )
            last = db.execute(
                "SELECT coalesce(max(last),0) FROM segments WHERE archived=1"
            ).fetchone()[0]
        if last >= paper.seq:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Verified archive through {last}, need {paper.seq}")
        time.sleep(min(3.0, max(0.0, deadline - time.monotonic())))


def replay_cut(root, ledger, cut, resume, rust=None):
    manifest, paper, digest = cut
    replay = JournalDesk(paper.capture_id, paper.spec)
    evidence = Evidence()
    if resume is not None:
        require(resume["manifest"] == manifest, "Wrong validation checkpoint identity")
        replay.restore(resume["state"])
        require(
            encode(replay.snapshot()) == encode(resume["state"]),
            "Cannot restore validation checkpoint",
        )
        evidence = Evidence(resume["evidence"])
        if "clock" not in resume["evidence"]:
            evidence.rebuild_clock(archive_events(root, paper.capture_id, 0, replay.seq))
        evidence.verify(replay)
    after = replay.seq
    events = archive_events(root, paper.capture_id, after, paper.seq)
    progress = {}
    extra = {}
    with rust_check(rust, resume, replay) as cross:

        def observe(event, phase, row):
            evidence.observe(event, phase, row)
            if cross:
                cross.observe(event, phase, row)

        if not after:
            header = next(events)
            require(
                hashlib.sha256(header.wire()).hexdigest() == manifest["header_sha256"],
                "Archive header mismatch",
            )
            replay.apply_event(header)
            observe(header, "header", None)
        replay_batches(ledger, replay, paper, events, observe)
        if cross:
            extra["rust"], progress["rust"] = cross.finish(paper)
    proof = evidence.verify(replay)
    state = replay.snapshot()
    require(hashlib.sha256(encode(state)).hexdigest() == digest, "Final checkpoint digest mismatch")
    result = dict(
        after_seq=after,
        events_checked=paper.seq - after,
        trace=replay.trace,
        state_sha256=digest,
        counts=replay.desk.counts,
        cash=replay.desk.cash,
        pending=len(replay.desk.pending),
        pending_collateral=replay.desk.pend_coll,
        executed_collateral=replay.desk.exec_locked,
        realized_pnl=replay.desk.realized_pnl,
        **proof,
        **extra,
    )
    return result, dict(manifest=manifest, state=state, evidence=evidence.snapshot(), **progress)


def reconcile(root, ledger, out, *, wait_s=0, full=False, rust=None, sizing=None):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out / "audit.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base = out / "verified.z"
        result = dict(started_ns=time.time_ns(), engine="python-parquet-v1", status="failed")
        try:
            if rust:
                result["engine"] = "python-rust-parquet-v1"
            cut = checkpoint(ledger, sizing=sizing)
            _, paper, _ = cut
            result.update(
                strategy=paper.desk.name,
                capture_id=paper.capture_id,
                through_seq=paper.seq,
                cutoff_ns=paper.now,
            )
            resume = None
            if base.exists() and not full:
                blob = base.read_bytes()
                require(
                    hashlib.sha256(blob[32:]).digest() == blob[:32], "Damaged validation checkpoint"
                )
                resume = json.loads(zlib.decompress(blob[32:]))
                require(resume["state"]["seq"] <= paper.seq, "Paper checkpoint regression")
            wait_for_archive(root, paper, wait_s)
            verified, progress = replay_cut(root, ledger, cut, resume, rust)
            blob = zlib.compress(encode(progress), 1)
            tmp = base.with_suffix(".tmp")
            tmp.write_bytes(hashlib.sha256(blob).digest() + blob)
            tmp.replace(base)
            result.update(status="pass", **verified)
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"[:500]
            if isinstance(exc, Divergence):
                result["difference"] = exc.detail
        result["updated_ns"] = time.time_ns()
        publish(out / "parity.json", result)
        with (out / "parity.jsonl").open("ab") as log:
            log.write(encode(result) + b"\n")
        return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--full", action="store_true", help="Rebuild from the first archived event")
    parser.add_argument("--wait-s", type=int, default=600)
    parser.add_argument("--rust", type=Path, help="Also require an independent Rust tracker")
    args = parser.parse_args()
    repo = args.repo.resolve()
    run, ledger = location(repo)
    report = reconcile(
        run / "capture",
        ledger,
        repo / "data/phase6" / run.name,
        wait_s=args.wait_s,
        full=args.full,
        rust=args.rust,
    )
    print(json.dumps(report), flush=True)
    sys.exit(int(report["status"] != "pass"))
