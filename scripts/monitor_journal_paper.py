#!/usr/bin/env python3
"""Read-only live ledger and feed monitor. Writes only to a separate reports directory."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from poly_rfq.backtest.paper_audit import checkpoint, readonly, require
from poly_rfq.backtest.paper_monitor import Activity
from poly_rfq.storage.journal_events import encode
from scripts.continuous_paper import location


def latest(path, event=None):
    # Ignore an in-progress final line, and never read hours of diagnostics.
    with path.open("rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - 512 * 1024))
        lines = f.read().split(b"\n")[:-1]
    for line in reversed(lines):
        if not line.startswith(b"{"):
            continue
        row = json.loads(line)
        if not event or row["event"] == event:
            return row
    raise ValueError("No complete heartbeat")


def sample(run, ledger, activity):
    manifest, engine, digest = checkpoint(ledger)
    phases = activity.advance(ledger, engine)
    # Building counters from the entire ledger can take seconds on a cold start.
    # Refresh the cutoff once so that audit startup is not mistaken for desk lag.
    if time.time_ns() - engine.now > 2_000_000_000:
        manifest, engine, digest = checkpoint(ledger)
        phases = activity.advance(ledger, engine)
    status = json.loads((ledger / "status.json").read_bytes())
    capture = run / "capture"
    worker = run / "worker.jsonl"
    arch = latest(worker)
    diag = latest(capture / "diagnostics" / (manifest["feed"]["session"] + ".jsonl"), "health")
    with closing(readonly(capture / "index.sqlite")) as db:
        cid, high, state = db.execute("SELECT id,high,status FROM capture").fetchone()
    require(
        cid == engine.capture_id == status["capture_id"] == arch["capture_id"],
        "Different capture IDs",
    )
    require(high >= engine.seq and high >= status["last_sequence"], "Journal watermark regression")
    now = time.time_ns()

    def age(t):
        return round((now - t) / 1e9, 3)

    ages = {
        "status": age(status["updated_ns"]),
        "paper_event": age(engine.now),
        "feed": age(diag["ts_ns"]),
        "worker": age(worker.stat().st_mtime_ns),
    }
    alerts = [
        key + "_stale"
        for key, limit in [("status", 10), ("paper_event", 5), ("feed", 45), ("worker", 60)]
        if not -1 <= ages[key] <= limit
    ]
    require(0 <= arch["archive_through"] <= high, "Invalid archive progress")
    if state != "open" or diag["capture_failed"] or diag["capture_sealed"]:
        alerts.append("capture_not_open")
    if status["status"] not in ("running", "waiting") or status["mode"] != "forward":
        alerts.append("paper_not_forward")
    feed = {
        key: diag[key]
        for key in (
            "rfq_reconnects",
            "clob_reconnects",
            "resolver_queue_drops",
            "diagnostic_drops",
            "diagnostic_write_errors",
            "ipc_pending",
            "awaiting_snapshots",
            "loop_lag_ms",
            "clob_subs",
            "clob_shards",
            "requests",
            "clob_frames",
            "rfq_trades",
        )
    }
    if any(
        feed[k] for k in ("resolver_queue_drops", "diagnostic_drops", "diagnostic_write_errors")
    ):
        alerts.append("feed_drops_or_errors")
    free = shutil.disk_usage(run).free / 2**30
    if free < 20:
        alerts.append("low_disk")
    if engine.stats["gaps_rfq"]:
        alerts.append("rfq_gap_in_capture")
    minute = engine.now // 60_000_000_000 - 1
    c = activity.recent.get(minute, {})
    if sum(c.values()) >= 100:
        if c.get("UNHEALTHY_LEG_WS", 0) >= sum(c.values()) * 0.1:
            alerts.append("high_ws_rejections")
        if not c.get("QUOTED"):
            alerts.append("no_forward_quotes")
    d = engine.desk
    return dict(
        updated_ns=now,
        capture_id=cid,
        through_seq=engine.seq,
        trace=engine.trace,
        state_sha256=digest,
        raw=dict(engine.stats),
        delivery=phases,
        mode=status["mode"],
        committed=high,
        backlog_events=high - engine.seq,
        archive_through=arch["archive_through"],
        free_gib=round(free, 2),
        ages_s=ages,
        feed=feed,
        alerts=alerts,
        previous_minute_utc=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(minute * 60)),
        forward_minute=c,
        portfolio=dict(
            initial_cash=d.initial_cash,
            cash=d.cash,
            free_after_full_reservation=d.cash - d.pend_coll,
            executed_collateral=d.exec_locked,
            pending_collateral=d.pend_coll,
            realized_pnl=d.realized_pnl,
            open_positions=len(d.open_fills),
        ),
        ledger="pass",
    )


def publish(path, result):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(encode(result) + b"\n")
    tmp.replace(path)


def check_progress(report, previous):
    """Measure independent progress: journal clocks alone cannot prove a feed is live."""
    if previous and previous["capture_id"] != report["capture_id"]:
        report["alerts"].append("new_capture_separate_portfolio")
        previous = None
    if previous:
        if previous["through_seq"] == report["through_seq"]:
            report["alerts"].append("paper_not_advancing")
        for key in ("committed", "through_seq", "archive_through"):
            require(report[key] >= previous[key], f"{key} regressed")
        if any(
            previous["feed"][key] < report["feed"][key]
            for key in ("clob_reconnects", "rfq_reconnects")
        ):
            report["alerts"].append("feed_reconnect")
    now = report["updated_ns"]
    changed = report["last_progress_ns"] = {}
    for name, key, limit in [
        ("rfq", "requests", 60),
        ("clob", "clob_frames", 60),
        ("archive", "archive_through", 600),
    ]:

        def counter(r, key=key):
            return r[key] if key == "archive_through" else r["feed"][key]

        since = now
        if previous and counter(report) == counter(previous):
            since = previous["last_progress_ns"][name]
        changed[name] = since
        if now - since >= limit * 10**9 and (
            name != "archive" or report["committed"] > report["archive_through"]
        ):
            report["alerts"].append(name + "_not_advancing")


def check_parity(report, path, require_rust=False):
    if not path.is_file():
        report["parity"] = "pending"
        report["alerts"].append("parity_pending")
        return
    check = json.loads(path.read_bytes())
    if check.get("capture_id") != report["capture_id"] or check.get("status") != "pass":
        report["parity"] = "failed"
        report["alerts"].append("parity_failed")
        return
    seq = check["through_seq"]
    require(0 < seq <= report["committed"], "Invalid verification cutoff")
    report["verified_engine"] = check.get("engine")
    rust = check.get("rust", {})
    if require_rust and (rust.get("status") != "pass" or rust.get("through_seq") != seq):
        report["parity"] = "failed"
        report["alerts"].append("rust_not_verified")
        return
    report["checked_through"] = seq
    report["unverified_events"] = max(0, report["through_seq"] - seq)
    age = report["updated_ns"] - check["cutoff_ns"]
    report["verified_cutoff_age_s"] = round(age / 1e9, 3)
    if not -(10**9) <= age <= 5400 * 10**9:
        report["parity"] = "stale"
        report["alerts"].append("parity_stale")
    else:
        report["parity"] = "pass"


def monitor(repo, once=False, interval=30, require_rust=False):
    out = repo / "data/phase6"
    last_run = None
    previous = None
    while True:
        try:
            run, ledger = location(repo)
            if last_run != run:
                activity = Activity()
                last_run = run
            report = sample(run, ledger, activity)
            check_progress(report, previous)
            check_parity(report, out / run.name / "parity.json", require_rust)
            previous = report
        except Exception as exc:
            # Do not keep serving an old green status, or reuse partially updated counters.
            last_run = previous = None
            report = dict(
                updated_ns=time.time_ns(),
                ledger="failed",
                alerts=["monitor_error"],
                error=f"{type(exc).__name__}: {exc}"[:300],
            )
        publish(out / "health.json", report)
        with (out / "health.jsonl").open("ab") as log:
            log.write(encode(report) + b"\n")
        print(
            json.dumps(
                {
                    k: report.get(k)
                    for k in (
                        "capture_id",
                        "through_seq",
                        "ledger",
                        "alerts",
                        "error",
                        "parity",
                        "checked_through",
                    )
                }
            ),
            flush=True,
        )
        if once:
            return int(bool(report["alerts"]))
        time.sleep(interval)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--require-rust", action="store_true")
    args = parser.parse_args()
    sys.exit(monitor(args.repo.resolve(), args.once, require_rust=args.require_rust))
