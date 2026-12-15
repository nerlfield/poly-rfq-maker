"""Paper-trading executor sharing the exact QuoteEngine & RiskManager with zero wire-order risk.

Records the complete internal lifecycle (`DRAFT -> REVISED -> SUBMITTED -> CANCELED / EXPIRED /
LAST_LOOK_REQ -> CONFIRMED / DECLINED -> MATCHED`) without ever sending signed orders over WS.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

from poly_rfq.config import AppConfig
from poly_rfq.execution.rate_limit import LastLookMonitor
from poly_rfq.fixed_point import e6_to_float
from poly_rfq.pricing.quoter import QuoteEngine
from poly_rfq.risk.limits import RiskManager
from poly_rfq.risk.portfolio import Portfolio
from poly_rfq.types import (
    Fill,
    LegBook,
    LegMeta,
    PendingQuote,
    QuoteDecision,
    QuoteLifecycleEvent,
    RFQRequest,
    RFQTrade,
    Settlement,
)

log = logging.getLogger(__name__)


class PaperExecutor:
    """Zero-risk paper executor achieving 0.0 decision parity with ReplayEngine."""

    def __init__(
        self,
        config: AppConfig,
        quote_engine: QuoteEngine,
        risk_manager: RiskManager,
        portfolio: Portfolio,
        *,
        session_id: str = "paper",
        on_lifecycle: Callable[[QuoteLifecycleEvent], None] | None = None,
        on_execution: Callable[[Fill], None] | None = None,
    ) -> None:
        self.cfg = config
        self.quoter = quote_engine
        self.risk = risk_manager
        self.portfolio = portfolio
        self.session_id = session_id
        self.on_lifecycle = on_lifecycle
        self.on_execution = on_execution
        self.last_look_monitor = LastLookMonitor(
            window_s=config.execution.last_look_window_s,
            warn_rate=config.execution.last_look_decline_warn_rate,
            hard_rate=config.execution.last_look_decline_hard_rate,
        )
        self._quote_seq = 0
        self._active_by_rfq: dict[
            str, tuple[str, RFQRequest, tuple[LegMeta, ...], QuoteDecision, int]
        ] = {}
        self.lifecycle_events: list[QuoteLifecycleEvent] = []
        self.fills: list[Fill] = []

    def _emit_lifecycle(
        self,
        *,
        rfq_id: str,
        quote_id: str,
        revision: int,
        stage: str,
        fair_price: float,
        quoted_price_e6: int,
        size_e6: int,
        expected_edge_bps: float,
        reason: str,
        explanation_obj: dict[str, Any],
        ts_ns: int,
    ) -> QuoteLifecycleEvent:
        ev = QuoteLifecycleEvent(
            rfq_id=rfq_id,
            quote_id=quote_id,
            revision=revision,
            stage=stage,
            fair_price=fair_price,
            quoted_price_e6=quoted_price_e6,
            size_e6=size_e6,
            expected_edge_bps=expected_edge_bps,
            reason=reason,
            explanation_json=json.dumps(explanation_obj, separators=(",", ":")),
            ts_ns=ts_ns,
            session_id=self.session_id,
        )
        self.lifecycle_events.append(ev)
        if self.on_lifecycle is not None:
            self.on_lifecycle(ev)
        return ev

    def on_rfq(
        self,
        rfq: RFQRequest,
        leg_books: Mapping[str, LegBook | None],
        legs_meta: Sequence[LegMeta],
        now_ns: int | None = None,
    ) -> QuoteDecision:
        """Evaluate an incoming RFQ using the exact shared QuoteEngine + RiskManager."""
        ts_ns = time.time_ns() if now_ns is None else now_ns
        self.expire_quotes(ts_ns)

        decision = self.quoter.evaluate(
            rfq=rfq,
            leg_books=leg_books,
            legs_meta=legs_meta,
            now_ns=ts_ns,
            risk_provider=self.risk,
        )
        if now_ns is None:
            ts_ns = time.time_ns()
        decision = decision.check_submission(rfq, ts_ns, self.cfg.execution.min_deadline_slack_ms)
        expl_obj: dict[str, Any] = {"text": decision.explanation}
        if decision.breakdown is not None:
            expl_obj["breakdown"] = {
                k: v for k, v in asdict(decision.breakdown).items() if k != "correlation_matrix"
            }

        if not decision.accepted:
            self._emit_lifecycle(
                rfq_id=rfq.rfq_id,
                quote_id="",
                revision=0,
                stage="REJECTED_LOCAL",
                fair_price=decision.fair_price,
                quoted_price_e6=0,
                size_e6=0,
                expected_edge_bps=0.0,
                reason=decision.reason,
                explanation_obj=expl_obj,
                ts_ns=ts_ns,
            )
            return decision

        self._quote_seq += 1
        quote_id = f"paper-q-{self._quote_seq:06d}"

        # Record DRAFT -> SUBMITTED lifecycle stages explicitly
        self._emit_lifecycle(
            rfq_id=rfq.rfq_id,
            quote_id=quote_id,
            revision=1,
            stage="DRAFT",
            fair_price=decision.fair_price,
            quoted_price_e6=decision.quoted_price_e6,
            size_e6=decision.size_e6,
            expected_edge_bps=decision.expected_edge_bps,
            reason="INITIAL_DRAFT",
            explanation_obj=expl_obj,
            ts_ns=ts_ns,
        )

        pq = PendingQuote(
            rfq_id=rfq.rfq_id,
            quote_id=quote_id,
            condition_id=rfq.condition_id,
            direction=rfq.direction,
            price_e6=decision.quoted_price_e6,
            size_e6=decision.size_e6,
            funding_source=decision.funding_source,
            reserved_collateral_usd=0.0,
            leg_position_ids=rfq.leg_position_ids,
            legs_meta=tuple(legs_meta),
            fair_price=decision.fair_price,
            created_ts_ns=ts_ns,
            expires_ts_ns=ts_ns + 10_000_000_000,
            leg_sensitivities=decision.breakdown.leg_sensitivities if decision.breakdown else (),
        )
        self.portfolio.reserve_pending(pq)
        self._active_by_rfq[rfq.rfq_id] = (quote_id, rfq, tuple(legs_meta), decision, 1)

        self._emit_lifecycle(
            rfq_id=rfq.rfq_id,
            quote_id=quote_id,
            revision=1,
            stage="SUBMITTED",
            fair_price=decision.fair_price,
            quoted_price_e6=decision.quoted_price_e6,
            size_e6=decision.size_e6,
            expected_edge_bps=decision.expected_edge_bps,
            reason="PAPER_SUBMITTED",
            explanation_obj=expl_obj,
            ts_ns=ts_ns,
        )
        return decision

    def revise_or_cancel_if_moved(
        self,
        rfq_id: str,
        leg_books: Mapping[str, LegBook | None],
        now_ns: int | None = None,
    ) -> str | None:
        """Re-evaluate an active paper quote if underlying leg fair moved adversely."""
        entry = self._active_by_rfq.get(rfq_id)
        if entry is None:
            return None
        ts_ns = time.time_ns() if now_ns is None else now_ns
        quote_id, rfq, legs_meta, prev_dec, rev = entry

        # Temporarily evaluate fresh fair value without double-counting our own pending quote
        fresh = self.quoter.evaluate(
            rfq=rfq,
            leg_books=leg_books,
            legs_meta=legs_meta,
            now_ns=ts_ns,
            risk_provider=None,
        )
        if not fresh.accepted:
            self.portfolio.release_pending(quote_id)
            self._active_by_rfq.pop(rfq_id, None)
            self._emit_lifecycle(
                rfq_id=rfq_id,
                quote_id=quote_id,
                revision=rev + 1,
                stage="CANCELED",
                fair_price=fresh.fair_price,
                quoted_price_e6=prev_dec.quoted_price_e6,
                size_e6=prev_dec.size_e6,
                expected_edge_bps=0.0,
                reason=f"ADVERSE_CANCEL:{fresh.reason}",
                explanation_obj={"text": fresh.explanation},
                ts_ns=ts_ns,
            )
            return "CANCELED"

        adv_move = (
            fresh.fair_price - prev_dec.fair_price
            if rfq.direction == "BUY"
            else prev_dec.fair_price - fresh.fair_price
        )
        if adv_move > self.cfg.execution.last_look_adverse_move_bps / 10_000.0:
            self.portfolio.release_pending(quote_id)
            self._active_by_rfq.pop(rfq_id, None)
            self._emit_lifecycle(
                rfq_id=rfq_id,
                quote_id=quote_id,
                revision=rev + 1,
                stage="CANCELED",
                fair_price=fresh.fair_price,
                quoted_price_e6=prev_dec.quoted_price_e6,
                size_e6=prev_dec.size_e6,
                expected_edge_bps=0.0,
                reason=f"FAIR_MOVED_ADVERSELY:{adv_move * 10000:.1f}bps",
                explanation_obj={"text": fresh.explanation},
                ts_ns=ts_ns,
            )
            return "CANCELED"

        guard_ms = self.cfg.execution.min_deadline_slack_ms
        ready_ns = time.time_ns() if now_ns is None else now_ns
        if not rfq.can_submit(ready_ns, int(guard_ms * 1_000_000)):
            return None
        if abs(fresh.quoted_price_e6 - prev_dec.quoted_price_e6) >= 2_000:
            # Release old reservation, re-evaluate WITH full RiskManager so caps & cash headroom
            # are strictly enforced, and re-reserve the revised quote atomically.
            old_pq = self.portfolio.release_pending(quote_id)
            revised = self.quoter.evaluate(
                rfq=rfq,
                leg_books=leg_books,
                legs_meta=legs_meta,
                now_ns=ts_ns,
                risk_provider=self.risk,
            )
            ready_ns = time.time_ns() if now_ns is None else now_ns
            if not rfq.can_submit(ready_ns, int(guard_ms * 1_000_000)):
                if old_pq is not None:
                    self.portfolio.reserve_pending(old_pq)
                return None
            if not revised.accepted:
                self._active_by_rfq.pop(rfq_id, None)
                self._emit_lifecycle(
                    rfq_id=rfq_id,
                    quote_id=quote_id,
                    revision=rev + 1,
                    stage="CANCELED",
                    fair_price=revised.fair_price,
                    quoted_price_e6=prev_dec.quoted_price_e6,
                    size_e6=prev_dec.size_e6,
                    expected_edge_bps=0.0,
                    reason=f"REVISE_RISK_CANCEL:{revised.reason}",
                    explanation_obj={"text": revised.explanation},
                    ts_ns=ts_ns,
                )
                return "CANCELED"

            new_pq = PendingQuote(
                rfq_id=rfq.rfq_id,
                quote_id=quote_id,
                condition_id=rfq.condition_id,
                direction=rfq.direction,
                price_e6=revised.quoted_price_e6,
                size_e6=revised.size_e6,
                funding_source=revised.funding_source,
                reserved_collateral_usd=0.0,
                leg_position_ids=rfq.leg_position_ids,
                legs_meta=tuple(legs_meta),
                fair_price=revised.fair_price,
                created_ts_ns=old_pq.created_ts_ns if old_pq is not None else ts_ns,
                expires_ts_ns=old_pq.expires_ts_ns
                if old_pq is not None
                else ts_ns + 10_000_000_000,
                leg_sensitivities=revised.breakdown.leg_sensitivities if revised.breakdown else (),
            )
            self.portfolio.reserve_pending(new_pq)
            self._active_by_rfq[rfq_id] = (quote_id, rfq, legs_meta, revised, rev + 1)
            self._emit_lifecycle(
                rfq_id=rfq_id,
                quote_id=quote_id,
                revision=rev + 1,
                stage="REVISED",
                fair_price=revised.fair_price,
                quoted_price_e6=revised.quoted_price_e6,
                size_e6=revised.size_e6,
                expected_edge_bps=revised.expected_edge_bps,
                reason="INTERNAL_REPRICE",
                explanation_obj={"text": revised.explanation},
                ts_ns=ts_ns,
            )
            return "REVISED"
        return None

    def on_rfq_trade(
        self,
        trade: RFQTrade,
        *,
        leg_books: Mapping[str, LegBook | None] | None = None,
        now_ns: int | None = None,
    ) -> Fill | None:
        """Match an active paper quote against a confirmed venue `RFQ_TRADE` broadcast."""
        ts_ns = trade.recv_ts_ns if now_ns is None else now_ns
        self.expire_quotes(ts_ns)
        entry = self._active_by_rfq.get(trade.rfq_id)
        if entry is None:
            return None
        quote_id, rfq, legs_meta, decision, rev = entry
        pending = self.portfolio.pending.get(quote_id)
        if pending is None or trade.recv_ts_ns > ts_ns or not trade.matches_quote(
            rfq.rfq_id, rfq.condition_id, rfq.direction, rfq.leg_position_ids, pending.created_ts_ns
        ):
            return None
        self._active_by_rfq.pop(trade.rfq_id)

        won = (
            decision.quoted_price_e6 <= trade.blended_price_e6
            if rfq.direction == "BUY"
            else decision.quoted_price_e6 >= trade.blended_price_e6
        )
        if not won:
            self.portfolio.release_pending(quote_id)
            self._emit_lifecycle(
                rfq_id=rfq.rfq_id,
                quote_id=quote_id,
                revision=rev,
                stage="EXPIRED",
                fair_price=decision.fair_price,
                quoted_price_e6=decision.quoted_price_e6,
                size_e6=decision.size_e6,
                expected_edge_bps=decision.expected_edge_bps,
                reason="OUTBID_BY_VENUE_TRADE",
                explanation_obj={"market_price_e6": trade.blended_price_e6},
                ts_ns=ts_ns,
            )
            return None

        # Optional simulated Last Look check
        if self.cfg.backtest.enable_last_look and leg_books is not None:
            self._emit_lifecycle(
                rfq_id=rfq.rfq_id,
                quote_id=quote_id,
                revision=rev,
                stage="LAST_LOOK_REQ",
                fair_price=decision.fair_price,
                quoted_price_e6=decision.quoted_price_e6,
                size_e6=min(decision.size_e6, trade.size_e6),
                expected_edge_bps=decision.expected_edge_bps,
                reason="SIMULATED_LAST_LOOK",
                explanation_obj={},
                ts_ns=ts_ns,
            )
            fresh = self.quoter.evaluate(rfq, leg_books, legs_meta, ts_ns, risk_provider=None)
            adv_move = (
                (fresh.fair_price - decision.fair_price)
                if rfq.direction == "BUY"
                else (decision.fair_price - fresh.fair_price)
            )
            should_decline = (
                fresh.accepted
                and adv_move > self.cfg.execution.last_look_adverse_move_bps / 10_000.0
                and self.last_look_monitor.can_decline(ts_ns)
            )
            self.last_look_monitor.record(should_decline, ts_ns)
            if should_decline:
                self.portfolio.release_pending(quote_id)
                self._emit_lifecycle(
                    rfq_id=rfq.rfq_id,
                    quote_id=quote_id,
                    revision=rev,
                    stage="DECLINED",
                    fair_price=fresh.fair_price,
                    quoted_price_e6=decision.quoted_price_e6,
                    size_e6=decision.size_e6,
                    expected_edge_bps=0.0,
                    reason="LAST_LOOK_ADVERSE_MOVE",
                    explanation_obj={},
                    ts_ns=ts_ns,
                )
                return None

        fill_size_e6 = min(decision.size_e6, trade.size_e6)
        fill_sh = e6_to_float(fill_size_e6)
        gap = (
            e6_to_float(trade.blended_price_e6 - decision.quoted_price_e6)
            if rfq.direction == "BUY"
            else e6_to_float(decision.quoted_price_e6 - trade.blended_price_e6)
        )
        fill = Fill(
            rfq_id=rfq.rfq_id,
            quote_id=quote_id,
            condition_id=rfq.condition_id,
            yes_position_id=rfq.yes_position_id,
            no_position_id=rfq.no_position_id,
            direction=rfq.direction,
            fill_price_e6=decision.quoted_price_e6,
            fill_size_e6=fill_size_e6,
            fair_price=decision.fair_price,
            expected_edge_usd=decision.expected_edge_per_share * fill_sh,
            funding_source=decision.funding_source,
            leg_position_ids=rfq.leg_position_ids,
            legs_meta=legs_meta,
            mode="paper",
            status="CONFIRMED",
            market_clearing_price_e6=trade.blended_price_e6,
            winners_curse_flag=gap > self.cfg.backtest.winners_curse_gap_threshold,
            ts_ns=ts_ns,
        )
        self.portfolio.apply_fill(fill, release_quote_id=quote_id)
        self.fills.append(fill)
        self._emit_lifecycle(
            rfq_id=rfq.rfq_id,
            quote_id=quote_id,
            revision=rev,
            stage="CONFIRMED",
            fair_price=decision.fair_price,
            quoted_price_e6=fill.fill_price_e6,
            size_e6=fill.fill_size_e6,
            expected_edge_bps=decision.expected_edge_bps,
            reason="PAPER_MATCHED_RFQ_TRADE",
            explanation_obj={"market_price_e6": trade.blended_price_e6},
            ts_ns=ts_ns,
        )
        if self.on_execution is not None:
            self.on_execution(fill)
        return fill

    def on_settlement(
        self,
        settlement: Settlement,
        *,
        leg_meta_map: Mapping[str, LegMeta] | None = None,
    ) -> float:
        meta_lookup: Mapping[str, LegMeta] | Sequence[LegMeta] | None = leg_meta_map
        if meta_lookup is None:
            pos = self.portfolio.positions.get(settlement.condition_id)
            if pos is not None and pos.legs_meta:
                meta_lookup = pos.legs_meta
        self.quoter.corr.record_settlement(settlement, meta_lookup)
        return self.portfolio.apply_settlement(settlement)

    def expire_quotes(self, now_ns: int) -> list[PendingQuote]:
        expired = self.portfolio.expire_stale_pending(now_ns)
        for pq in expired:
            entry = self._active_by_rfq.pop(pq.rfq_id, None)
            rev = entry[4] if entry is not None else 1
            self._emit_lifecycle(
                rfq_id=pq.rfq_id,
                quote_id=pq.quote_id,
                revision=rev,
                stage="EXPIRED",
                fair_price=pq.fair_price,
                quoted_price_e6=pq.price_e6,
                size_e6=pq.size_e6,
                expected_edge_bps=0.0,
                reason="ACCEPTANCE_WINDOW_EXPIRED",
                explanation_obj={},
                ts_ns=now_ns,
            )
        return expired
