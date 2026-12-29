"""Sequence-driven paper/replay state machine. No sockets, wall clock or live executor."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, OrderedDict
from dataclasses import asdict
from typing import Any

from poly_rfq.backtest.desk_analysis import AnalysisDesk
from poly_rfq.backtest.desk_replay import _check_cash, _evaluate_request
from poly_rfq.execution.paper_desk import TrackedPendingQuote
from poly_rfq.execution.s0 import S0
from poly_rfq.fixed_point import float_to_e6
from poly_rfq.pricing.physics import Soccer4DCalibrator, extract_match_key
from poly_rfq.storage.journal_events import Event, Kind, encode
from poly_rfq.types import LegBook, LegMeta, RFQRequest, RFQTrade, Settlement

HEALTH = "h60-v1"
NAME = "s0-h60"


def _book(row):
    # The sequencer has already mirrored depth and computed every scalar input.
    return LegBook(**{**row, "bids": (), "asks": ()})


def _meta(row):
    return LegMeta(**{**row, "tags": tuple(row.get("tags", ()))})


class Ticket:
    """Ticket-local catalog. No prior or subsequent RFQ can supply a missing input."""

    def __init__(self, data: dict, now: int):
        row = data["request"]
        pids = tuple(row["leg_position_ids"])
        self.request = RFQRequest(**{**row, "leg_position_ids": pids, "legs_meta": ()})
        legs = data["legs"]
        if now != self.request.recv_ts_ns or not pids or tuple(x["pid"] for x in legs) != pids:
            raise ValueError("Request clock or leg order mismatch")
        if self.request.jump_history_complete is not all(
            x["history_complete"] is True for x in legs
        ) or self.request.observed_jump_3m != max(x["jump_3m"] for x in legs):
            raise ValueError("Inconsistent jump evidence")
        self.metas = {}
        self.books = {}
        self.ranges = {}
        for view in (*legs, *data["siblings"]):
            pid = view["pid"]
            if pid in self.ranges:
                raise ValueError("Repeated ticket input")
            if not 0 <= view["jump_3m"] <= 1 or view["jump_observed_ns"] != now:
                raise ValueError("Invalid jump observation")
            self.ranges[pid] = view["jump_3m"]
            m = view["metadata"]
            b = view["book"]
            if m is not None:
                if m["leg_position_id"] != pid or not 0 < view["metadata_available_ns"] <= now:
                    raise ValueError("Invalid metadata observation")
                self.metas[pid] = _meta(m)
            if b is not None:
                if (
                    b["leg_position_id"] != pid
                    or max(b["recv_ts_ns"], b["observed_ts_ns"]) > now
                    or b.get("ws_verified_ns") not in (None, 0, now)
                ):
                    raise ValueError("Invalid depth observation")
                self.books[pid] = _book(b)

    def get_leg(self, pid):
        return self.metas.get(pid)

    def get_legs_for_match(self, key):
        return [m for m in self.metas.values() if extract_match_key(m) == key]

    def recent_range_abs(self, pid, now, window):
        return self.ranges[pid]


class PriceMatchExecutor:
    """Only execution route: the tracker's own-price, partial-size competition proxy."""

    def __init__(self, tracker: AnalysisDesk):
        self.tracker = tracker

    def confirm(self, data, now):
        if data["recv_ts_ns"] != now:
            raise ValueError("Trade receipt mismatch")
        trade = RFQTrade(**{**data, "leg_position_ids": tuple(data["leg_position_ids"])})
        return self.tracker.on_rfq_trade(trade, now_ns=now)


class JournalDesk:
    """One portfolio per ledger. Sequence, not timestamp sorting, determines delivery."""

    def __init__(self, capture_id: str, spec: S0):
        self.capture_id = capture_id
        self.spec = spec
        self.pricing = spec.pricing()
        self.desk = AnalysisDesk(
            spec.paper_name,
            scenario=(
                spec.paper_name,
                dict(**spec.options(), is_primary=True, require_ws_health=True),
            ),
        )
        self.executor = PriceMatchExecutor(self.desk)
        self.seq = self.start_ns = self.now = self.last_request = 0
        self.trace = "00" * 32
        self.stats = Counter()
        self.outcomes: dict[str, float] = {}
        self.deferred = []
        # Marks, never pricing inputs. Only retain views for pending/open risk.
        self.mark_books: dict[str, LegBook] = {}
        self.mark_metas: dict[str, LegMeta] = {}

    def _mark(self):
        if not self.desk.open_fills:
            return
        usable = {
            pid: b
            for pid, b in self.mark_books.items()
            if 0 <= self.now - b.recv_ts_ns <= self.pricing.max_leg_stale_ms_default * 1e6
        }
        self.desk.update_open_marks(
            usable, leg_resolutions=self.outcomes, leg_metas=self.mark_metas, now_ns=self.now
        )

    def _remember(self, ticket):
        d = self.desk
        for pid in ticket.ranges:
            if pid not in d.leg_gross and pid not in d.pend_leg_gross:
                continue
            b = ticket.books.get(pid)
            if b and b.ws_verified_ns == ticket.request.recv_ts_ns and pid in ticket.metas:
                self.mark_books[pid] = b
                self.mark_metas[pid] = ticket.metas[pid]
            else:
                self.mark_books.pop(pid, None)
                self.mark_metas.pop(pid, None)

    def _quote(self, ticket: Ticket) -> dict:
        d = self.desk
        req = ticket.request
        now = req.recv_ts_ns
        if any(pid in self.outcomes for pid in req.leg_position_ids):
            decision = d.record_precheck_reject("RESOLVED_LEG", now_ns=now)
        else:
            # Each RFQ carries exact sibling observations. Do not retain even a
            # negative soccer fit across tickets. H60 checks each sibling proof.
            decision = _evaluate_request(
                req,
                [d],
                [(d, d.counts, d.rejects)],
                ticket,
                ticket.books,
                {},
                ticket,
                [Soccer4DCalibrator(bucket_seconds=120)],
                self.pricing,
                live_stale_ns=self.pricing.max_leg_stale_ms_live_sports * 1e6,
                default_stale_ns=self.pricing.max_leg_stale_ms_default * 1e6,
                jump_window_ns=self.spec.jump_window_s * 10**9,
                need_decision=True,
            )
        self._remember(ticket)
        result = dict(
            rfq_id=req.rfq_id,
            reason=decision["reason"],
            accepted=decision["accepted"],
            fair_p=decision["fair_p"],
            deadline_ms=req.submission_deadline_ms,
        )
        if decision["accepted"]:
            q = d.pending[decision["quote_id"]]
            result.update(
                quote_id=q.quote_id,
                price_e6=float_to_e6(q.quote_p),
                size_e6=float_to_e6(q.shares),
                fair_p=q.fair_p,
                coll=q.coll,
                expiry_ns=q.expires_ts_ns,
                edge=q.exp_edge,
                adjustments={k: v for k, v in decision.items() if k.startswith("adj_")},
            )
        return result

    def _resolve(self, pid, value):
        if not pid or not 0 <= value <= 1 or self.outcomes.setdefault(pid, value) != value:
            raise ValueError("Invalid or conflicting outcome")
        self.mark_books.pop(pid, None)
        self.mark_metas.pop(pid, None)

    def _settle(self, data):
        ids = tuple(data["leg_position_ids"])
        values = tuple(data["leg_outcomes"])
        if (
            not ids
            or len(ids) != len(values)
            or math.prod(values) != data["payout_yes"]
            or abs(1 - data["payout_yes"] - data["payout_no"]) > 1e-9
        ):
            raise ValueError("Invalid settlement payout")
        for pid, value in zip(ids, values, strict=True):
            self._resolve(pid, value)
        st = Settlement(**{**data, "leg_position_ids": ids, "leg_outcomes": values})
        self.desk.on_settlement(st, leg_resolutions=self.outcomes, now_ns=self.now)

    def apply_event(self, e: Event) -> dict | None:
        if e.capture_id != self.capture_id or e.seq != self.seq + 1:
            raise ValueError("Wrong capture or non-contiguous sequence")
        k = e.kind
        cut = e.stamp.recv_ns
        d = self.desk
        if not self.seq:
            header = e.data
            if (
                k != Kind.CONNECTION
                or header.get("action") != "begin"
                or header.get("health_policy") != HEALTH
                or header.get("capture_profile") not in ("decisions-v1", "depth-v2")
                or header.get("jump_window_s") != self.spec.jump_window_s
            ):
                raise ValueError("Requires an H60 journal session with continuous jump evidence")
            self.start_ns = cut
        self.seq = e.seq
        self.stats[k.value] += 1
        self.now = max(self.now, cut)
        detail: dict[str, Any] = {}
        settled = len(d.settled_fills)
        if d.pending and self.now >= d._next_expire_ns:
            expired = d.expire_pending(self.now)
            if expired:
                detail["expired"] = [q.quote_id for q in expired]
        if self.deferred:
            future = []
            for row in self.deferred:
                if row["resolved_at_ms"] * 10**6 <= self.now:
                    self._settle(row)
                else:
                    future.append(row)
            self.deferred = future
        if k == Kind.REQUEST:
            data = e.data
            # The sequencer already deduplicated and applied the requester policy.
            if data["admitted"] is True:
                if cut < self.last_request:
                    raise ValueError("Out-of-order request receipt")
                self.last_request = cut
                self.stats["admitted"] += 1
                detail["decision"] = self._quote(Ticket(data, cut))
            else:
                self.stats["filtered"] += 1
        elif k == Kind.TRADE:
            data = e.data
            fill = self.executor.confirm(data, cut)
            detail.update(rfq_id=data["rfq_id"], fill=fill.to_dict() if fill else None)
            if fill:
                d.settle_resolved_legs(self.outcomes, now_ns=self.now)
        elif k == Kind.GAP:
            data = e.data
            scope = data["scope"]
            detail.update(scope=scope, reason=data["reason"])
            self.stats["gaps_" + scope] += 1
            if scope == "rfq":
                detail["uncertain"] = d.mark_confirmation_gap(cut)
            elif scope == "book":
                for pid in data["positions"]:
                    self.mark_books.pop(pid, None)
                    self.mark_metas.pop(pid, None)
        elif k == Kind.LEG_OUTCOME:
            data = e.data
            self._resolve(data["pid"], data["payout"])
            d.settle_resolved_legs(self.outcomes, now_ns=self.now)
        elif k == Kind.SETTLEMENT:
            data = e.data
            if data["recv_ts_ns"] != cut:
                raise ValueError("Settlement receipt mismatch")
            if data["resolved_at_ms"] * 10**6 > self.now:
                self.deferred.append(data)
            else:
                self._settle(data)
        if (
            k in (Kind.CLOCK, Kind.TRADE, Kind.LEG_OUTCOME, Kind.SETTLEMENT)
            or len(d.settled_fills) > settled
        ):
            self._mark()
        if len(d.settled_fills) > settled:
            detail["settled"] = [f.to_dict() for f in d.settled_fills[settled:]]
        if detail:
            record = dict(seq=self.seq, ts_ns=cut, kind=k.value, **detail)
            self.trace = hashlib.sha256(bytes.fromhex(self.trace) + encode(record)).hexdigest()
            return record
        return None

    def check(self):
        d = self.desk
        _check_cash(d)
        if d.max_parlay_coll is not None:
            gross = Counter()
            for group in (d.pending.values(), d.open_fills):
                for item in group:
                    gross[tuple(sorted(item.leg_ids))] += float_to_e6(item.coll)
            if max(gross.values(), default=0) > float_to_e6(d.max_parlay_coll):
                raise ValueError("Identical parlay limit exceeded")
        if (
            self.stats["admitted"] != d.counts["received"]
            or self.stats["request"] != self.stats["admitted"] + self.stats["filtered"]
        ):
            raise ValueError("Admission accounting mismatch")
        if not math.isclose(
            d.pend_coll, sum(q.coll for q in d.pending.values()), abs_tol=1e-6, rel_tol=0
        ):
            raise ValueError("Pending collateral mismatch")
        if (
            d.counts["executed"] != len(d.all_fills)
            or d.counts["quoted"] != d.counts["expired"] + len(d.pending) + d.counts["executed"]
        ):
            raise ValueError("Quote accounting mismatch")

    def report(self):
        self.check()
        return dict(
            capture_id=self.capture_id,
            through_seq=self.seq,
            start_ns=self.start_ns,
            end_ns=self.now,
            trace=self.trace,
            raw=dict(self.stats),
            strategies={self.desk.name: self.desk.as_result()},
        )

    def snapshot(self):
        self.check()
        d = self.desk
        for pid in list(self.mark_books):
            if pid not in d.leg_gross and pid not in d.pend_leg_gross:
                self.mark_books.pop(pid)
                self.mark_metas.pop(pid)
        # Preserve exact floating-point accumulators and settlement order: rebuilding
        # by summing open trades in a different order can change a fixed-point floor.
        extras = {
            k: getattr(d, k)
            for k in (
                "leg_exp",
                "leg_gross",
                "mk_exp",
                "pend_leg",
                "pend_leg_gross",
                "pend_mk",
                "pend_coll",
                "outbid_gaps",
                "trade_count",
                "raw_settled",
                "fill_details",
            )
        }
        return dict(
            seq=self.seq,
            capture_id=self.capture_id,
            start_ns=self.start_ns,
            now=self.now,
            last_request=self.last_request,
            trace=self.trace,
            stats=dict(self.stats),
            outcomes=self.outcomes,
            deferred=self.deferred,
            marks=[
                [asdict(b), asdict(self.mark_metas[pid])]
                for pid, b in sorted(self.mark_books.items())
            ],
            tracker=d.to_checkpoint(),
            extras=extras,
            pending=[asdict(q) for q in d.pending.values()],
            settled_order=[f.fill_id for f in d.settled_fills],
        )

    def restore(self, state):
        if self.seq or state["capture_id"] != self.capture_id:
            raise ValueError("Wrong checkpoint capture or non-empty desk")
        self.seq = state["seq"]
        self.now = state["now"]
        self.last_request = state["last_request"]
        self.start_ns = state["start_ns"]
        self.trace = state["trace"]
        self.stats = Counter(state["stats"])
        self.outcomes = state["outcomes"]
        self.deferred = state["deferred"]
        for b, m in state["marks"]:
            pid = b["leg_position_id"]
            self.mark_books[pid], self.mark_metas[pid] = _book(b), _meta(m)
        d = self.desk
        d.load_checkpoint(state["tracker"])
        for key in (
            "leg_exp",
            "leg_gross",
            "mk_exp",
            "pend_leg",
            "pend_leg_gross",
            "pend_mk",
            "pend_coll",
            "outbid_gaps",
            "trade_count",
            "raw_settled",
            "fill_details",
        ):
            setattr(d, key, state["extras"][key])
        settled = {f.fill_id: f for f in d.settled_fills}
        d.settled_fills = [settled[x] for x in state["settled_order"]]
        d.pending = OrderedDict()
        for row in state["pending"]:
            q = TrackedPendingQuote(
                **{**row, "leg_ids": tuple(row["leg_ids"]), "match_keys": tuple(row["match_keys"])}
            )
            d.pending[q.quote_id] = q
            d.pending_by_rfq[q.rfq_id] = q.quote_id
        d._next_expire_ns = next(iter(d.pending.values())).expires_ts_ns if d.pending else 0
        self.check()
