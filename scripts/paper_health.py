#!/usr/bin/env python3
"""Read the latest S0-H60 sample and audit without touching either live database."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def utc(ns):
    return datetime.fromtimestamp(ns / 1e9, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def report(repo, now):
    out = repo / "data/phase6"
    h = json.loads((out / "health.json").read_bytes())
    age = (now - h["updated_ns"]) / 1e9
    if not -1 <= age <= 90:
        raise ValueError(f"Monitor sample is {age:.0f}s old; check poly-rfq-monitor.service")
    if h["ledger"] != "pass":
        raise ValueError(h.get("error", "Ledger check failed"))
    run = (repo / "data/v2-continuous/current").resolve(strict=True)
    live = json.loads(
        (repo / "data/experiments" / (run.name + "-s0-h60") / "status.json").read_bytes()
    )
    if h["capture_id"] != live.get("capture_id"):
        raise ValueError("Latest sample is not from the current paper session")
    alerts = list(h["alerts"])
    if (
        not -1 <= (now - live["updated_ns"]) / 1e9 <= 10
        or live.get("status") not in ("running", "waiting")
        or live.get("mode") != "forward"
    ):
        alerts.append("desk_not_current")
    print(
        f"S0-H60 simulated | {utc(h['updated_ns'])} ({age:.0f}s ago) | {h['mode']} | ledger checked through {h['through_seq']:,}"
    )
    print(
        f"Recorder {h['committed']:,} | paper backlog {h['backlog_events']:,} events ({h['ages_s']['paper_event']:.3f}s event age) | archive {h['archive_through']:,} | disk free {h['free_gib']:.1f} GiB"
    )
    for label in ("forward", "catchup", "replay"):
        p = h["delivery"][label]
        if label == "forward" or p["decisions"]:
            print(
                f"{label:8} {p['decisions']:,} decisions | {p['quotes']:,} quotes ({p.get('already_late_at_receipt', 0)} already late) | {p['fills']} fills / {p['unique_combos']} distinct parlays | {p['settled']} settled | realized ${p['realized_pnl']:,.2f} | open ${p['open_collateral']:,.2f}"
            )
    p = h["portfolio"]
    print(
        f"All phases: cash ${p['cash']:,.2f} + open collateral ${p['executed_collateral']:,.2f}; reserved for pending ${p['pending_collateral']:,.2f}"
    )
    c = h["forward_minute"]
    print(
        f"{h['previous_minute_utc']}: {sum(c.values()):,} decisions | {c.get('QUOTED', 0)} quotes | {c.get('UNHEALTHY_LEG_WS', 0)} WS rejects | {c.get('STALE_LEG', 0)} stale"
    )
    check = json.loads((out / run.name / "parity.json").read_bytes())
    if check.get("capture_id") != h["capture_id"] or check.get("status") != "pass":
        raise ValueError(check.get("error", "No passing audit for the current session"))
    if not -1 <= (now - check["cutoff_ns"]) / 1e9 <= 5400:
        alerts.append("audit_not_current")
    seq = check["through_seq"]
    if check.get("rust", {}).get("through_seq") != seq or check["rust"].get("status") != "pass":
        alerts.append("rust_not_verified")
    print(
        f"Last replay: {check['engine']} through {seq:,} at {utc(check['cutoff_ns'])} | {check['counts']['received']:,} decisions | {check['verified_fills']} fills | {max(0, h['through_seq'] - seq):,} later events not yet replayed"
    )
    print("Alerts: " + (", ".join(alerts) if alerts else "none"))
    return int(bool(alerts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        result = report(args.repo, time.time_ns())
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"UNVERIFIED: {exc}\n")
    raise SystemExit(result)
