"""Compact evidence retained across audit windows; not an input to pricing."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict

from poly_rfq.backtest.paper_audit import require
from poly_rfq.storage.audit import SettlementClock
from poly_rfq.storage.journal_events import Kind
from scripts.verify_desk_fills import _verify_fill


def _venue(row):
    return dict(row, leg_position_ids_json=json.dumps(row["leg_position_ids"]))


class Evidence:
    """Extract raw inputs separately from the ledger; retain pending and executed offers."""

    def __init__(self, state=None):
        state = state or {}
        self.requests = state.get("requests", {})
        self.trades = state.get("trades", {})
        self.clock = SettlementClock(**state.get("clock", {}))
        self.counts = {k: Counter(v) for k, v in state.get("counts", {}).items()}

    def rebuild_clock(self, events):
        """Upgrade a pre-clock proof from the verified archive, not desk timestamps."""
        for event in events:
            self.clock.observe(event)
            if event.kind == Kind.TRADE:
                trade = event.data
                prior = self.trades.get(trade["rfq_id"])
                if prior:
                    require(prior[1] == _venue(trade), "Checkpoint trade evidence mismatch")
                    prior[1]["journal_ns"] = self.clock.now
        require(all("journal_ns" in t for _, t in self.trades.values()), "Missing trade clock")

    def observe(self, event, phase, row):
        self.clock.observe(event)
        if not row:
            return
        counts = self.counts.setdefault(phase, Counter())
        if "decision" in row:
            counts["decisions"] += 1
            decision = row["decision"]
            if decision["accepted"]:
                counts["quotes"] += 1
                req = event.data["request"]
                rid = req["rfq_id"]
                require(
                    rid == decision["rfq_id"] and rid not in self.requests, "Wrong or duplicate RFQ"
                )
                self.requests[rid] = [phase, _venue(req)]
        if event.kind == Kind.TRADE:
            trade = event.data
            rid = trade["rfq_id"]
            if rid in self.requests:
                trade["journal_ns"] = self.clock.now
                self.trades.setdefault(rid, [phase, _venue(trade)])

    def verify(self, engine):
        d = engine.desk
        pending = {q.rfq_id for q in d.pending.values()}
        done = set()
        known = self.clock.known
        require(self.clock.now == engine.now, "Settlement clock mismatch")
        require(
            {pid: v for pid, (_, v) in known.items()} == engine.outcomes, "Leg evidence mismatch"
        )
        slacks = []
        results = {
            ph: dict(
                self.counts.get(ph, {}), fills=0, settled=0, realized_pnl=0.0, open_collateral=0.0
            )
            for ph in ("forward", "catchup", "replay")
        }
        for fill in d.as_result()["fills"]:
            rid = fill["rfq_id"]
            require(rid not in done and rid not in pending, f"Duplicate fill {rid}")
            require(
                rid in self.requests and rid in self.trades, f"Missing venue evidence for {rid}"
            )
            origin, req = self.requests[rid]
            confirmed, trade = self.trades[rid]
            try:
                slacks.append(_verify_fill(fill, req, trade, known) / 1e6)
            except ValueError as exc:
                raise ValueError(f"{rid}: {exc}") from exc
            result = results[origin]
            result["fills"] += 1
            result["confirmed_" + confirmed] = result.get("confirmed_" + confirmed, 0) + 1
            if fill["settled"]:
                result["settled"] += 1
                result["realized_pnl"] += fill["realized_pnl"]
            else:
                result["open_collateral"] += fill["coll"]
            done.add(rid)
        require(pending <= self.requests.keys(), "Missing pending RFQ evidence")
        require(len(done) == d.counts["executed"], "Fill count mismatch")
        for key, name in [("decisions", "received"), ("quotes", "quoted")]:
            require(
                sum(r.get(key, 0) for r in results.values()) == d.counts[name], f"Wrong total {key}"
            )
        for k, target in [("realized_pnl", d.realized_pnl), ("open_collateral", d.exec_locked)]:
            require(
                abs(math.fsum(r[k] for r in results.values()) - target) <= 1e-6, f"Wrong total {k}"
            )
        self.requests = {k: v for k, v in self.requests.items() if k in pending or k in done}
        self.trades = {k: v for k, v in self.trades.items() if k in self.requests}
        return dict(
            verified_fills=len(done),
            settled=len(d.settled_fills),
            min_receipt_slack_ms=min(slacks, default=None),
            delivery=results,
        )

    def snapshot(self):
        return dict(
            requests=self.requests, trades=self.trades, clock=asdict(self.clock), counts=self.counts
        )
