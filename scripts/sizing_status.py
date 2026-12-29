#!/usr/bin/env python3
"""Compare S0 sizing on exactly the same forward-origin requests, through a common cutoff."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from poly_rfq.backtest.paper_audit import batches, readonly, require
from poly_rfq.execution.s0 import SIZING, paper_spec
from scripts.continuous_paper import location
from scripts.sizing_paper import paths


@dataclass
class Totals:
    quotes: int = 0
    late: int = 0
    settled: int = 0
    pnl: float = 0
    settled_coll: float = 0
    pending: set = field(default_factory=set)
    opened: dict = field(default_factory=dict)
    combos: Counter = field(default_factory=Counter)
    net_by_parlay: Counter = field(default_factory=Counter)

    def quote(self, row):
        q = row["decision"]
        if q["accepted"]:
            self.pending.add(q["quote_id"])
            self.quotes += 1
            self.late += int(row["ts_ns"] >= q["deadline_ms"] * 10**6)

    def event(self, row):
        self.pending.difference_update(row.get("expired", ()))
        fill = row.get("fill")
        if fill and fill["quote_id"] in self.pending:
            self.pending.remove(fill["quote_id"])
            self.opened[fill["fill_id"]] = fill["coll"]
            self.combos[tuple(sorted(fill["leg_ids"]))] += fill["coll"]
        for f in row.get("settled", ()):
            if f["fill_id"] in self.opened:
                self.settled_coll += self.opened.pop(f["fill_id"])
                self.pnl += f["realized_pnl"]
                self.net_by_parlay[tuple(sorted(f["leg_ids"]))] += f["realized_pnl"]
                self.settled += 1


def decisions(ledger, start, end, totals):
    # Batch boundaries differ between followers. Verify complete overlapping batches,
    # clipping individual records to the same dense journal interval for all desks.
    with closing(readonly(ledger / "paper.sqlite")) as db:
        prev = db.execute(
            "SELECT last,trace FROM batches WHERE last<? ORDER BY last DESC LIMIT 1", (start,)
        ).fetchone()
        last = db.execute("SELECT min(last) FROM batches WHERE last>=?", (end,)).fetchone()[0]
    require(last is not None, "Ledger behind comparison cutoff")
    after, trace = prev or (1, "00" * 32)
    for _, phase, _, rows in batches(ledger, after, last, trace):
        for row in rows:
            if start <= row["seq"] <= end:
                if "decision" in row:
                    yield phase, row
                totals.event(row)


def compare(ledgers, end):
    first = []
    for ledger in ledgers:
        with closing(readonly(ledger / "paper.sqlite")) as db:
            seq = db.execute("SELECT min(first) FROM batches WHERE phase='forward'").fetchone()[0]
        if seq is None or seq > end:
            return None
        first.append(seq)
    start = max(first)
    stats = [Totals() for _ in ledgers]
    streams = [decisions(p, start, end, s) for p, s in zip(ledgers, stats, strict=True)]
    included = skipped = 0
    for match in zip(*streams, strict=True):
        ids = {(r["seq"], r["decision"]["rfq_id"], r["ts_ns"]) for _, r in match}
        require(len(ids) == 1, "Desks did not see identical requests")
        if all(phase == "forward" for phase, _ in match):
            included += 1
            for s, (_, r) in zip(stats, match, strict=True):
                s.quote(r)
        else:
            skipped += 1
    return start, included, skipped, stats


def report(repo, verified):
    session, control = location(repo)
    variants = {"control": (control, repo / "data/phase6" / session.name)}
    variants.update({p: paths(repo, session, p) for p in SIZING})
    cutoffs = []
    proofs = []
    inputs = set()
    now = time.time_ns()
    print(f"S0-H60 | {session.name} | paper only")
    for label, (ledger, audit) in variants.items():
        m = json.loads((ledger / "manifest.json").read_bytes())
        s = json.loads((ledger / "status.json").read_bytes())
        spec = paper_spec(None if label == "control" else label)
        inputs.add((m["capture_id"], m["header_sha256"]))
        require(
            m["strategy"] == spec.paper_name
            and m["strategy_settings"] == asdict(spec)
            and m["pricing"] == asdict(spec.pricing())
            and s.get("capture_id") == m["capture_id"],
            f"Wrong ledger for {label}",
        )
        require(
            s["status"] in ("running", "waiting") and -1 <= (now - s["updated_ns"]) / 1e9 <= 30,
            f"{label} stopped or stale",
        )
        seq = s["last_sequence"]
        cutoffs.append(seq)
        proof = "pending"
        if (audit / "parity.json").exists():
            a = json.loads((audit / "parity.json").read_bytes())
            require(
                a.get("capture_id") == s["capture_id"]
                and a.get("strategy", "s0-h60") == spec.paper_name
                and a["status"] == "pass"
                and a.get("rust", {}).get("status") == "pass"
                and a["rust"]["through_seq"] == a["through_seq"],
                f"{label} replay failed or incomplete",
            )
            with closing(readonly(ledger / "paper.sqlite")) as db:
                proof_trace = db.execute(
                    "SELECT trace FROM batches WHERE last=?", (a["through_seq"],)
                ).fetchone()
            require(proof_trace == (a["trace"],), f"{label} proof does not match this ledger")
            proofs.append(a["through_seq"])
            proof = f"{a['through_seq']:,} ({datetime.fromtimestamp(a['cutoff_ns'] / 1e9, UTC):%m-%d %H:%M} UTC)"
        print(
            f"{label:10} {s['mode']:8} through {seq:,}  last event {(now - s['updated_ns']) / 1e9 + s['lag_seconds']:.1f}s ago | replay: {proof}"
        )
    require(len(inputs) == 1, "Different captures")
    if verified and len(proofs) != len(variants):
        print("Waiting for all four archive checks.")
        return 2
    end = min(cutoffs + proofs if verified else cutoffs)
    result = compare([pair[0] for pair in variants.values()], end)
    if not result:
        print("No shared forward interval at this cutoff yet.")
        return 2
    start, count, skipped, stats = result
    print(
        f"{'Replay-checked' if verified else 'Provisional'} | {start:,}–{end:,} | {count:,} shared forward requests | {skipped:,} later non-common requests excluded"
    )
    print(
        "Profile      Quotes   Late  Fills  Parlays  Settled  Settled USD  P&L USD  Open USD  Top parlay USD"
    )
    for label, s in zip(variants, stats, strict=True):
        print(
            f"{label:10} {s.quotes:8,} {s.late:6,} {s.settled + len(s.opened):6,} {len(s.combos):8,} {s.settled:8,} {s.settled_coll:12.2f} {s.pnl:8.2f} {sum(s.opened.values()):9.2f} {max(s.combos.values(), default=0):15.2f}"
        )
    for label, s in zip(variants, stats, strict=True):
        if s.settled_coll:
            winners = sum(max(0, v) for _, v in s.net_by_parlay.most_common(3))
            print(
                f"{label:10} settled return {s.pnl / s.settled_coll:.2%} | "
                f"P&L without up to three largest winning parlays ${s.pnl - winners:,.2f}"
            )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verified",
        action="store_true",
        help="Restrict to latest common Python/Rust replay cutoff",
    )
    args = parser.parse_args()
    try:
        sys.exit(report(ROOT, args.verified))
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(f"Sizing comparison unavailable: {exc}")
