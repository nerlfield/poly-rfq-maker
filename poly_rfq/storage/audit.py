"""Generate independent audit projections on demand, not a second permanent archive."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from poly_rfq.storage.journal import read
from poly_rfq.storage.journal_events import Event, Kind


@dataclass
class SettlementClock:
    """First knowable leg payouts, independently reconstructed in journal order."""

    now: int = 0
    known: dict[str, list] = field(default_factory=dict)
    deferred: dict[str, list] = field(default_factory=dict)

    def _record(self, pid, value, due=0):
        prior = self.known.get(pid) or self.deferred.get(pid)
        if not pid or not 0 <= value <= 1 or (prior and prior[1] != value):
            raise ValueError("Conflicting or invalid outcome")
        if pid in self.known:
            return  # A later combo can carry an earlier frame time. Never backdate.
        if due > self.now:
            if not prior or due < prior[0]:
                self.deferred[pid] = [due, value]
        else:
            self.deferred.pop(pid, None)
            self.known[pid] = [self.now, value]

    def observe(self, event: Event):
        # Even a non-trading event can release a future-dated combo. Settlement
        # happens at that event's clock, not between events at resolved_at_ms.
        self.now = max(self.now, event.stamp.recv_ns)
        if self.deferred:
            for pid, (due, value) in list(self.deferred.items()):
                if due <= self.now:
                    self._record(pid, value)
        if event.kind == Kind.LEG_OUTCOME:
            data = event.data
            self._record(data["pid"], data["payout"])
        elif event.kind == Kind.SETTLEMENT:
            data = event.data
            ids, payouts = data["leg_position_ids"], data["leg_outcomes"]
            if not ids or math.prod(payouts) != data["payout_yes"]:
                raise ValueError("Invalid combo settlement")
            due = data["resolved_at_ms"] * 1_000_000
            for pid, value in zip(ids, payouts, strict=True):
                self._record(pid, value, due)


def evidence(root: Path, ids: set[str], start: int, end: int, *, through: int | None = None):
    requests = {}
    trades = {}
    clock = SettlementClock()
    for event in read(root, through=through):
        ts = event.stamp.recv_ns
        if ts > end:
            break  # No subsequent event can fall inside the monotonic cutoff.
        clock.observe(event)
        if ts >= start and event.kind in (Kind.REQUEST, Kind.TRADE):
            row = event.data
            if event.kind == Kind.REQUEST:
                if not row["admitted"]:
                    continue
                row = row["request"]
                target = requests
            else:
                row["journal_ns"] = clock.now
                target = trades
            if row["rfq_id"] in ids:
                row["leg_position_ids_json"] = json.dumps(row["leg_position_ids"])
                target.setdefault(row["rfq_id"], row)
    return requests, trades, clock.known
