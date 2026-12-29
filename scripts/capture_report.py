#!/usr/bin/env python3
"""Read-only postflight for a sealed collector session. No request IDs in the result."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from poly_rfq.config import DESK_BOOK_AGE_MS, LEGACY_BOOK_AGE_MS
from poly_rfq.storage.capture_worker import metrics
from poly_rfq.storage.journal import JournalError, read
from poly_rfq.storage.journal_events import Kind
from scripts.feed_health_report import summarize
from scripts.journal import verify


def request_check(data, ts, seq, compact, *, require_health=False):
    """Mutually exclusive first failure. Arrival does not imply execution eligibility."""
    req = data["request"]
    legs = data["legs"]
    if not data["admitted"]:
        return "filtered"
    if (
        not legs
        or [leg["pid"] for leg in legs] != req["leg_position_ids"]
        or req["recv_ts_ns"] != ts
    ):
        raise JournalError("Request view sequence or clock mismatch")
    for x in legs + data["siblings"]:
        b = x["book"]
        if (
            (x["metadata_available_ns"] or 0) > ts
            or (x["jump_observed_ns"] or 0) > ts
            or (x["metadata_version"] or 0) >= seq
        ):
            raise JournalError("Future metadata or jump")
        if b and (
            max(b["recv_ts_ns"], b["observed_ts_ns"]) > ts
            or not x["book_version"]
            or (not compact and x["book_version"] >= seq)
        ):
            raise JournalError("Future or unversioned book")
    if (
        max(x["jump_3m"] for x in legs) != req["observed_jump_3m"]
        or all(x["history_complete"] for x in legs) != req["jump_history_complete"]
    ):
        raise JournalError("Ticket and leg guards disagree")
    if any(not x["book"] for x in legs):
        return "missing"
    checked = require_health or req.get("ws_healthy") is not None
    if checked and (
        req.get("ws_healthy") is not True
        or any(x["book"].get("ws_verified_ns") != ts for x in legs)
    ):
        return "unhealthy_leg_ws"
    limit_ms = DESK_BOOK_AGE_MS if checked else LEGACY_BOOK_AGE_MS
    if any(ts - x["book"]["recv_ts_ns"] > limit_ms * 1_000_000 for x in legs):
        return "stale"
    if not all(0 < (x["book"]["best_bid"] or 0) < (x["book"]["best_ask"] or 0) < 1 for x in legs):
        return "unusable_touch"
    if not all(x["metadata"] for x in legs):
        return "missing_metadata"
    if not req["jump_history_complete"]:
        return "incomplete_history"
    return "jump_excluded" if req["observed_jump_3m"] >= 0.04 else "passes_feed_checks"


def duration_check(first_ns, last_ns, longest_gap_ns, minimum_s):
    """Use received requests, not process uptime. Count filtered traffic too."""
    if minimum_s < 0:
        raise ValueError("Minimum RFQ span must be nonnegative")
    span = max(0, last_ns - first_ns) if first_ns is not None else 0
    return dict(
        rfq_span_s=span / 1e9,
        min_rfq_span_s=minimum_s,
        rfq_span_met=span >= minimum_s * 1_000_000_000,
        longest_rfq_silence_s=longest_gap_ns / 1e9,
    )


def report(root: Path, min_rfq_span_s: int = 0):
    info = metrics(root)
    if (
        info["status"] != "sealed"
        or not info["high"]
        or info["high"] != info["archive_checkpoint"]
        or info["archive_lag_events"]
    ):
        raise JournalError("Need sealed, fully archived input")
    [path] = (root / "diagnostics").glob("*.jsonl")
    health = summarize(path)
    j = health["journal"]
    samples = []
    kinds = Counter()
    gaps = Counter()
    interrupted = {}
    recovery = Counter()
    rows = Counter()
    post = Counter()
    minutes = defaultdict(Counter)
    for line in path.open():
        d = json.loads(line)
        if d["event"] == "health":
            samples.append(d)
    end = samples[-1]
    if (
        j["committed"] != info["high"]
        or j["offered"] != info["high"]
        or not health["stopped_cleanly"]
    ):
        raise JournalError("Session and recorder counters disagree")
    digest = verify(root)
    if digest != verify(root, archive=True):
        raise JournalError("Archive digest mismatch")
    first = None
    last = None
    profile = health_policy = delivery_policy = None
    deadline = late = admitted = fresh = 0
    first_request = last_request = None
    longest_gap = 0
    seq = 0
    for event in read(root, archive=True):
        seq = event.seq
        ts = event.stamp.recv_ns
        kinds[event.kind.value] += 1
        if seq == 1:
            first = ts
            health_policy = event.data.get("health_policy")
            delivery_policy = event.data.get("delivery_policy")
            profile = event.data.get("capture_profile", "depth-v2")
            if event.data.get("action") != "begin" or profile not in ("decisions-v1", "depth-v2"):
                raise JournalError("Unknown capture profile")
        if (
            seq == info["high"]
            and event.kind == Kind.CONNECTION
            and event.data.get("action") == "end"
        ):
            last = ts
        if event.kind == Kind.GAP:
            gap = event.data
            gaps[gap["reason"]] += 1
            if gap.get("scope") == "book":
                for pid in gap["positions"]:
                    interrupted[pid] = ts
        if event.kind != Kind.REQUEST:
            continue
        if first_request is None:
            first_request = ts
        else:
            longest_gap = max(longest_gap, ts - last_request)
        last_request = ts
        d = event.data
        result = request_check(
            d, ts, seq, profile == "decisions-v1", require_health=health_policy is not None
        )
        rows[result] += 1
        minutes[max(0, (ts - first) // 60_000_000_000) + 1][result] += 1
        if ts - first >= 180_000_000_000:
            post[result] += 1
        if result == "filtered":
            continue
        for leg in d["legs"]:
            lost = interrupted.get(leg["pid"])
            if lost is not None and ts - lost < 180_000_000_000:
                if leg["history_complete"]:
                    raise JournalError("Jump coverage marked complete too soon after a book gap")
                if leg["book"] is None:
                    recovery["unavailable"] += 1
                elif leg["book"]["recv_ts_ns"] < lost:
                    # A still-valid complementary source on another shard may remain available.
                    recovery["pre_gap_review"] += 1
                else:
                    recovery["newer_than_gap"] += 1
        admitted += 1
        # Compare the historical 15s age-only diagnostic independently of H60.
        fresh += all(
            x["book"] is not None and ts - x["book"]["recv_ts_ns"] <= LEGACY_BOOK_AGE_MS * 1_000_000
            for x in d["legs"]
        )
        dl = d["request"]["submission_deadline_ms"]
        if dl:
            deadline += 1
            late += ts >= dl * 1_000_000
    if (
        seq != info["high"]
        or not last
        or last <= first
        or admitted != health["requests"]
        or fresh != health["all_books_fresh"]
    ):
        raise JournalError("Missing end marker or live and archived counters disagree")
    seconds = (last - first) / 1e9
    retained = info["archive_bytes"] + info["index_bytes"]

    def rate(n):
        return round(n * 86400 / seconds / 2**30, 3)

    stats = {
        key: end.get(key)
        for key in (
            "depth_seen",
            "clob_subs",
            "clob_shards",
            "ignored_before_snapshot",
            "book_invalidations",
            "empty_side_updates",
            "one_sided_books",
            "two_sided_recoveries",
            "rfq_reconnects",
            "clob_reconnects",
        )
    }
    timing = duration_check(first_request, last_request, longest_gap, min_rfq_span_s)
    flags = list(j["coverage_flags"])
    if not timing["rfq_span_met"]:
        flags.append("insufficient_rfq_span")
    if recovery["pre_gap_review"]:
        flags.append("pre_gap_review")
    return dict(
        **timing,
        profile=profile,
        health_policy=health_policy,
        delivery_policy=delivery_policy,
        market_delivery=health["market_delivery"],
        diagnostic_age_ms=LEGACY_BOOK_AGE_MS,
        elapsed_s=round(seconds, 3),
        digest=digest,
        archive_matches=True,
        archive_backlog=info["archive_lag_events"],
        kind_counts=kinds,
        gaps=gaps,
        recovery_leg_views=recovery,
        admitted=admitted,
        fresh=fresh,
        first_filter=rows,
        after_warmup=post,
        minutes=minutes,
        deadlines_present=deadline,
        expired_at_receipt=late,
        metrics=stats,
        losses=health["losses"],
        coverage_warning=health["coverage_warning"] or bool(flags),
        coverage_flags=flags,
        ping_failures=health["ping_failures"],
        loop_lag_interval_max_ms=health["loop_lag_interval_max_ms"],
        retained_bytes=retained,
        retained_gib_per_day=rate(retained),
        hot_gib_per_day=rate(info["hot_written_bytes"]),
        temporary_id_bytes=j["temporary_dedup_bytes"],
        notes=[
            "Extrapolation over the measured session only, not a 24h forecast.",
            "Feed checks are not simulated quotes. Each ticket is counted once at first failure. After warmup excludes the first 180s.",
            "Depth version is a capture-local counter in decision mode, not a pointer to a raw event. Digest covers committed journal events, not messages the venue never delivered.",
        ],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    cli.add_argument(
        "--min-rfq-span-s",
        type=int,
        default=0,
        help="Require this many seconds between first and last delivered RFQ",
    )
    args = cli.parse_args()
    if args.min_rfq_span_s < 0:
        cli.error("--min-rfq-span-s must be nonnegative")
    out = report(args.capture, args.min_rfq_span_s)
    print(json.dumps(out, indent=2))
    sys.exit(1 if out["coverage_warning"] else 0)
