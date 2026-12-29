"""Summarize a single session diagnostics JSONL. No network or credentials needed."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poly_rfq.feeds.health import percentiles


def summarize(path: Path) -> dict[str, Any]:
    start = end = None
    active_since: dict[str, int] = {}
    offline: dict[str, int] = {}
    exposure = Counter()
    downtime = Counter()
    causes = Counter()
    disconnects = Counter()
    gaps = defaultdict(list)
    pings = defaultdict(list)
    failures = Counter()
    pending_failures = 0
    max_lag_during_failure_intervals = []
    max_lag = []
    peak_depth = 0
    peak_age = 0.0
    last = {}
    storage = {}
    authenticated = 0
    discovery_failures = Counter()
    peak_uncommitted = 0
    delivery = defaultdict(lambda: Counter(blocks=0, recoveries=0))
    max_pong_ms = Counter()

    def add_interval(name, sample):
        counts = delivery[name]
        increments = sample["increment_skew"]
        counts.update(
            messages=sample["messages"],
            wait_ge_1s=sample["wait_ge_1s"],
            snapshots=sample["snapshot_skew"]["events"],
            old_snapshots=sample["snapshot_skew"]["ge_5s"],
            increments=increments["events"],
            late_increments=increments["ge_5s"],
            missing_increments=increments["missing"],
            future_increments=increments["future_gt_1s"],
        )
        for metric in ("peak_pending", "max_wait_ms", "oldest_ms"):
            counts[metric] = max(counts[metric], sample[metric])
        if "wired" in sample:
            counts["peak_wired"] = max(counts["peak_wired"], sample["wired"])
            counts["peak_messages_s"] = max(counts["peak_messages_s"], sample["messages_s"])

    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if start is None:
                if row["event"] != "start":
                    raise ValueError("Missing session start; coverage is unknown")
                start = row
            if row["session"] != start["session"] or (end and row["mono_ns"] < end["mono_ns"]):
                raise ValueError("Mixed sessions or out-of-order log")
            end = row
            event = row["event"]
            conn = row.get("conn", "")
            kind = conn.partition("-")[0]
            now = row["mono_ns"]
            if event == "authenticated":
                authenticated += 1
            if event in {"catalog_failure", "refresh_failure", "settlements_failure"}:
                discovery_failures[event] += 1
            if event == "attempt":
                active_since.setdefault(conn, now)
            elif event == "disconnect":
                offline.setdefault(conn, now)
                disconnects[kind] += 1
                causes[f"{kind}:{row['error']}:{row.get('close_code')}"] += 1
            elif event in ("first_snapshot", "authenticated") and conn in offline:
                gap = now - offline.pop(conn)
                gaps[kind].append(gap / 1e6)
                downtime[kind] += gap
            elif event == "pong" and row.get("since_last_ping_ms") is not None:
                pings[kind].append(row["since_last_ping_ms"])
                max_pong_ms[conn] = max(max_pong_ms[conn], row["since_last_ping_ms"])
            elif event == "ping_failed":
                failures[f"{kind}:{row['error']}"] += 1
                pending_failures += 1
            elif event == "delivery_block":
                delivery[conn]["blocks"] += 1
            elif event == "delivery_recovered":
                delivery[conn]["recoveries"] += 1
            elif event == "delivery_final":
                add_interval(conn, row)
            elif event == "storage":
                storage = {
                    k: row[k]
                    for k in (
                        "archive_lag_events",
                        "hot_bytes",
                        "archive_bytes",
                        "archive_through",
                        "free_bytes",
                        "hot_headroom_s",
                        "hot_bytes_per_day",
                        "archived_bytes_per_day",
                    )
                    if k in row
                }
            elif event == "health":
                last = row
                for name, sample in row.get("market_delivery", {}).items():
                    add_interval(name, sample)
                peak_uncommitted = max(
                    peak_uncommitted, row.get("offered", 0) - row.get("committed", 0)
                )
                peak_depth = max(peak_depth, row.get("write_depth", 0))
                peak_age = max(peak_age, row.get("oldest_write_ms", 0))
                if row["loop_lag_ms"]:
                    value = row["loop_lag_ms"]["p100"]
                    max_lag.append(value)
                    if pending_failures:
                        max_lag_during_failure_intervals.append(value)
                        pending_failures = 0
    if not start or not end or not last:
        raise ValueError("No health sample, cannot estimate session coverage")
    for conn, t in active_since.items():
        exposure[conn.partition("-")[0]] += end["mono_ns"] - t
    for conn, t in offline.items():
        downtime[conn.partition("-")[0]] += end["mono_ns"] - t
    feeds = {}
    for kind, total in exposure.items():
        feeds[kind] = dict(
            connection_hours=round(total / 3.6e12, 6),
            disconnects=disconnects[kind],
            recovered_intervals=len(gaps[kind]),
            unresolved_intervals=sum(c.partition("-")[0] == kind for c in offline),
            detected_gap_seconds_per_connection_hour=round(3600 * downtime[kind] / total, 3)
            if total
            else None,
            recovery_ms=percentiles(gaps[kind]),
            since_last_ping_ms=percentiles(pings[kind]),
        )
    v2 = "capture_sealed" in last
    keys = ["diagnostic_drops", "diagnostic_write_errors", "resolver_queue_drops"]
    if not v2:
        keys.extend(("write_queue_drops", "write_errors", "disk_drops"))
    losses = {k: last.get(k) for k in keys}
    clean = end["event"] == "stop"
    journal = {}
    missing = []
    if v2:
        if not authenticated:
            missing.append("no_rfq_authentication")
        if not last["requests"]:
            missing.append("no_admitted_requests")
        if not last["all_books_fresh"]:
            missing.append("no_fully_fresh_requests")
        if "ticket_books" in last:
            if sum(last["ticket_books"].values()) != last["requests"]:
                missing.append("inconsistent_book_counts")
            if not last["ticket_books"].get("fresh_two_sided"):
                missing.append("no_fresh_two_sided_requests")
        if offline:
            missing.append("unresolved_disconnect")
        if discovery_failures:
            missing.append("catalog_or_settlement_errors")
        clean = (
            clean
            and last["capture_sealed"]
            and not last["capture_failed"]
            and last["committed"] == last["offered"]
        )
        journal = {
            "journal": dict(
                authentication_count=authenticated,
                coverage_flags=missing,
                discovery_failures=dict(discovery_failures),
                offered=last["offered"],
                committed=last["committed"],
                peak_ipc_backlog=last["ipc_peak"],
                peak_sampled_uncommitted=peak_uncommitted,
                temporary_dedup_bytes=last["dedup_bytes"],
                **storage,
            )
        }
    return dict(
        session=start["session"],
        stopped_cleanly=clean,
        settings=start["settings"],
        coverage_warning=(not clean or bool(missing) or any(v != 0 for v in losses.values())),
        **journal,
        feeds=feeds,
        market_delivery={k: dict(v, peak_pong_ms=max_pong_ms.get(k)) for k, v in delivery.items()},
        close_causes=dict(causes),
        ping_failures=dict(failures),
        loop_lag_interval_max_ms=percentiles(max_lag),
        loop_lag_max_in_ping_failure_intervals_ms=percentiles(max_lag_during_failure_intervals),
        peak_sampled_write_queue=peak_depth,
        oldest_sampled_write_ms=peak_age,
        losses=losses,
        requests=last["requests"],
        age_only_diagnostic_s=15,
        all_books_fresh=last["all_books_fresh"],
        fresh_fraction=last["all_books_fresh"] / last["requests"] if last["requests"] else None,
        ticket_books=last.get("ticket_books"),
        gc_max_ms_by_generation=last.get("gc_max_ms_by_generation"),
        fresh_two_sided_fraction=(
            last["ticket_books"].get("fresh_two_sided", 0) / last["requests"]
            if last["requests"] and "ticket_books" in last
            else None
        ),
        subscription_pressure={
            key: last[key]
            for key in (
                "evictions",
                "prefetch_skipped",
                "dwell_skipped",
                "rerouted",
                "forced_rotations",
            )
            if key in last
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    print(json.dumps(summarize(parser.parse_args().session), indent=2))
