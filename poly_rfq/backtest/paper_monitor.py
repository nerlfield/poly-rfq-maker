"""Incremental ledger checks. Attribute P&L to the original quote, not the payment time."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import isclose

from poly_rfq.backtest.paper_audit import batches, require


class Activity:
    def __init__(self):
        self.seq = 1
        self.trace = "00" * 32
        self.counts = defaultdict(Counter)
        self.reasons = defaultdict(Counter)
        self.pending = {}
        self.unfilled = set()
        self.open = {}
        self.combos = defaultdict(Counter)
        self.recent = {}
        self.first_ts = {}
        self.last_ts = {}

    def observe(self, phase, row):
        ts = row["ts_ns"]
        minute = ts // 60_000_000_000
        c = self.counts[phase]
        c["records"] += 1
        self.first_ts.setdefault(phase, ts)
        self.last_ts[phase] = ts
        for qid in row.get("expired", []):
            origin, _, _, expiry = self.pending.pop(qid)
            self.counts[origin]["expired"] += 1
            self.counts[origin]["timeouts"] += 1
        if "decision" in row:
            d = row["decision"]
            c["decisions"] += 1
            reason = d["reason"]
            self.reasons[phase][reason] += 1
            if phase == "forward":
                self.recent.setdefault(minute, Counter())[reason] += 1
            require(d["accepted"] == (reason == "QUOTED"), f"Inconsistent decision at {row['seq']}")
            if d["accepted"]:
                c["quotes"] += 1
                if ts >= d["deadline_ms"] * 1_000_000:
                    c["already_late_at_receipt"] += 1
                qid = d["quote_id"]
                require(qid not in self.pending, "Duplicate pending quote")
                self.pending[qid] = (phase, d["rfq_id"], d["coll"], d["expiry_ns"])
            else:
                c["rejected"] += 1
        if "fill" in row:
            c["trade_observations"] += 1
            f = row["fill"]
            if not f:
                self.unfilled.add(row["rfq_id"])
            if f:
                origin, rid, coll, expiry = self.pending.pop(f["quote_id"])
                require(
                    f["rfq_id"] == rid == row["rfq_id"]
                    and ts < expiry
                    and 0 < f["coll"] <= coll + 1e-6,
                    "Invalid fill against offer",
                )
                self.counts[origin]["fills"] += 1
                self.counts[origin]["confirmed_" + phase] += 1
                self.combos[origin][tuple(sorted(f["leg_ids"]))] += 1
                require(f["fill_id"] not in self.open, "Duplicate open fill")
                self.open[f["fill_id"]] = (origin, f["coll"])
        for f in row.get("settled", []):
            origin, coll = self.open.pop(f["fill_id"])
            yes = f["payout_yes"]
            pnl = (1 - yes if f["direction"] == "BUY" else yes) * f["shares"] - coll
            require(
                isclose(pnl, f["realized_pnl"], rel_tol=0, abs_tol=1e-6), "Settlement P&L mismatch"
            )
            self.counts[origin]["settled"] += 1
            self.counts[origin]["realized_pnl"] += pnl
        if "scope" in row:
            c["gaps_" + row["scope"]] += 1
        if len(self.recent) > 12:
            del self.recent[min(self.recent)]

    def advance(self, ledger, engine):
        require(self.seq <= engine.seq, "Ledger regression")
        for end, phase, trace, rows in batches(ledger, self.seq, engine.seq, self.trace):
            for row in rows:
                self.observe(phase, row)
            self.seq, self.trace = end, trace
        require(self.trace == engine.trace, "Trace mismatch at checkpoint")
        d = engine.desk
        totals = Counter()
        reasons = Counter()
        for phase, c in list(self.counts.items()):
            totals.update(c)
            reasons.update(self.reasons[phase])
        # v1 trade rows say fill=None both for a non-match (offer still live)
        # and an outbid (offer closed). Only classify missing reservations at the
        # committed cutoff, after processing any explicit TTL expiries.
        for qid in self.pending.keys() - d.pending.keys():
            origin, rid, _, _ = self.pending.pop(qid)
            require(rid in self.unfilled, "Reservation disappeared without a trade")
            self.counts[origin]["expired"] += 1
            self.counts[origin]["outbid"] += 1
            totals["expired"] += 1
            totals["outbid"] += 1
        self.unfilled.intersection_update(v[1] for v in self.pending.values())
        require(totals["outbid"] == sum(map(len, d.outbid_gaps.values())), "Outbid count mismatch")
        for col, key in [
            ("received", "decisions"),
            ("quoted", "quotes"),
            ("rejected", "rejected"),
            ("executed", "fills"),
            ("expired", "expired"),
        ]:
            require(d.counts[col] == totals[key], f"{col} mismatch")
        reasons.pop("QUOTED", None)
        require(reasons == Counter(d.rejects), "Reject totals mismatch")
        require(totals["trade_observations"] == engine.stats["trade"], "Missing trade observation")
        require(
            set(self.pending) == set(d.pending)
            and set(self.open) == {f.fill_id for f in d.open_fills},
            "Inventory mismatch",
        )
        for name, actual, expected in [
            ("pending", d.pend_coll, sum(v[2] for v in self.pending.values())),
            ("executed", d.exec_locked, sum(v[1] for v in self.open.values())),
            ("realized", d.realized_pnl, totals["realized_pnl"]),
        ]:
            require(isclose(actual, expected, rel_tol=0, abs_tol=1e-6), f"{name} balance mismatch")
        require(
            isclose(
                d.cash,
                engine.spec.initial_cash
                + totals["realized_pnl"]
                - sum(x[1] for x in self.open.values()),
                abs_tol=1e-6,
                rel_tol=0,
            ),
            "Cash does not match fills and outcomes",
        )
        result = {}
        for phase in ("forward", "catchup", "replay"):
            c = self.counts.get(phase, Counter())
            result[phase] = {
                k: c[k]
                for k in (
                    "decisions",
                    "quotes",
                    "rejected",
                    "fills",
                    "settled",
                    "realized_pnl",
                    "trade_observations",
                    "expired",
                    "outbid",
                    "timeouts",
                )
            }
            result[phase].update(c)
            result[phase].update(
                first_record_ns=self.first_ts.get(phase),
                last_record_ns=self.last_ts.get(phase),
                unique_combos=len(self.combos[phase]),
                most_fills_one_combo=max(self.combos[phase].values(), default=0),
            )
            result[phase].update(
                reasons=dict(self.reasons.get(phase, {})),
                open_collateral=sum(coll for ph, coll in self.open.values() if ph == phase),
                pending=sum(v[0] == phase for v in self.pending.values()),
            )
        return result
