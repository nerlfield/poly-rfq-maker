"""Calibrated RFQ fill models: empirical RFQ_TRADE clearing match, logistic competition, and Last Look."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from poly_rfq.config import BacktestConfig, ExecutionConfig
from poly_rfq.fixed_point import e6_to_float
from poly_rfq.types import QuoteDecision, RFQRequest, RFQTrade


@dataclass(slots=True)
class FillEvaluation:
    outcome: str  # "EXECUTED" | "EXPIRED" | "MISSED_DEADLINE" | "CANCELED" | "DECLINED_LAST_LOOK"
    fill_price_e6: int = 0
    fill_size_e6: int = 0
    exec_ts_ns: int = 0
    market_clearing_price_e6: int = 0
    winners_curse: bool = False
    reason: str = ""


def check_deadline_slack_ms(
    rfq: RFQRequest,
    eval_latency_ms: float,
    min_slack_ms: float = 0.0,
    *,
    network_rtt_ms: float = 0.0,
    jitter_ms: float = 0.0,
) -> tuple[bool, float]:
    """Return `(made_deadline, remaining_slack_ms)`."""
    window_ms = min(400.0, rfq.submission_slack_ns(rfq.recv_ts_ns) / 1e6)
    total_response_ms = max(0.0, eval_latency_ms) + max(0.0, network_rtt_ms) + max(0.0, jitter_ms)
    slack_ms = window_ms - total_response_ms
    return slack_ms > max(0.0, min_slack_ms), slack_ms


def _eligible_trade(
    rfq: RFQRequest, trade: RFQTrade, bt_cfg: BacktestConfig, extra_latency_ms: float
) -> bool:
    response_ms = sum(max(0.0, ms) for ms in (
        bt_cfg.eval_latency_ms, bt_cfg.network_rtt_ms, extra_latency_ms
    ))
    return trade.matches_quote(
        rfq.rfq_id, rfq.condition_id, rfq.direction, rfq.leg_position_ids,
        rfq.recv_ts_ns + int(response_ms * 1_000_000),
    )


def evaluate_empirical_fill(
    rfq: RFQRequest,
    decision: QuoteDecision,
    trade: RFQTrade | None,
    *,
    bt_cfg: BacktestConfig,
    exec_cfg: ExecutionConfig,
    extra_latency_ms: float = 0.0,
) -> FillEvaluation:
    """Primary fill model: match quote against real recorded `RFQ_TRADE` clearing broadcast.

    - Enforces 400 ms submission deadline against configured `eval_latency_ms` + regional network latency.
    - Fills iff our quote beats or matches the venue's blended clearing price (`RFQ_TRADE`).
    - Caps fill size at `min(our_size_e6, trade.size_e6)`.
    - Flags winner's curse when our quote is materially more aggressive than the clearing price.
    """
    made_deadline, _ = check_deadline_slack_ms(
        rfq,
        bt_cfg.eval_latency_ms,
        min_slack_ms=exec_cfg.min_deadline_slack_ms,
        network_rtt_ms=bt_cfg.network_rtt_ms,
        jitter_ms=extra_latency_ms,
    )
    if not made_deadline:
        return FillEvaluation(outcome="MISSED_DEADLINE", reason="EXCEEDED_400MS_WINDOW")

    if trade is None or not _eligible_trade(rfq, trade, bt_cfg, extra_latency_ms):
        expire_ns = rfq.recv_ts_ns + 7_000_000_000
        return FillEvaluation(
            outcome="EXPIRED",
            exec_ts_ns=expire_ns,
            reason="NO_VENUE_TRADE",
        )

    our_p = decision.quoted_price_e6
    mkt_p = trade.blended_price_e6
    exec_ns = max(trade.recv_ts_ns, trade.executed_at_ms * 1_000_000)

    if rfq.direction == "BUY":
        # Requester BUY YES => lower ask wins
        won = our_p <= mkt_p
        gap = e6_to_float(mkt_p - our_p)
    else:
        # Requester SELL YES => higher bid wins
        won = our_p >= mkt_p
        gap = e6_to_float(our_p - mkt_p)

    if not won:
        return FillEvaluation(
            outcome="EXPIRED",
            exec_ts_ns=exec_ns,
            market_clearing_price_e6=mkt_p,
            reason="OUTBID_BY_COMPETING_MAKER",
        )

    fill_size_e6 = min(decision.size_e6, trade.size_e6)
    winners_curse = gap > bt_cfg.winners_curse_gap_threshold
    return FillEvaluation(
        outcome="EXECUTED",
        fill_price_e6=our_p,
        fill_size_e6=fill_size_e6,
        exec_ts_ns=exec_ns,
        market_clearing_price_e6=mkt_p,
        winners_curse=winners_curse,
        reason="MATCHED_EMPIRICAL_RFQ_TRADE",
    )


def evaluate_logistic_fill(
    rfq: RFQRequest,
    decision: QuoteDecision,
    trade: RFQTrade | None,
    *,
    bt_cfg: BacktestConfig,
    rng: np.random.Generator,
    extra_latency_ms: float = 0.0,
) -> FillEvaluation:
    """Parametric logistic competition fill model calibrated around clearing/fair spread."""
    made_deadline, _ = check_deadline_slack_ms(
        rfq,
        bt_cfg.eval_latency_ms,
        min_slack_ms=0.0,
        network_rtt_ms=bt_cfg.network_rtt_ms,
        jitter_ms=extra_latency_ms,
    )
    if not made_deadline:
        return FillEvaluation(outcome="MISSED_DEADLINE", reason="EXCEEDED_400MS_WINDOW")

    if rng.random() < bt_cfg.logistic_base_abandon_rate:
        return FillEvaluation(
            outcome="EXPIRED",
            exec_ts_ns=rfq.recv_ts_ns + 7_000_000_000,
            reason="REQUESTER_ABANDONED",
        )

    our_p = e6_to_float(decision.quoted_price_e6)
    if trade is not None:
        if not _eligible_trade(rfq, trade, bt_cfg, extra_latency_ms):
            return FillEvaluation(outcome="EXPIRED", reason="INVALID_VENUE_TRADE")
        anchor = e6_to_float(trade.blended_price_e6)
        mkt_p_e6 = trade.blended_price_e6
        max_sz_e6 = min(decision.size_e6, trade.size_e6)
        exec_ns = max(trade.recv_ts_ns, trade.executed_at_ms * 1_000_000)
    else:
        # Anchor against a typical 3.5c competing maker spread around fair
        anchor = decision.fair_price + (0.035 if rfq.direction == "BUY" else -0.035)
        mkt_p_e6 = 0
        max_sz_e6 = decision.size_e6
        exec_ns = rfq.recv_ts_ns + int(bt_cfg.last_look_delay_ms * 1_000_000)

    # Advantage > 0 means our quote is tighter than the reference competitor
    advantage = (anchor - our_p) if rfq.direction == "BUY" else (our_p - anchor)
    scale = max(1e-4, bt_cfg.logistic_spread_scale)
    x = max(-20.0, min(20.0, advantage / scale))
    fill_prob = 1.0 / (1.0 + math.exp(-x))

    if rng.random() > fill_prob:
        return FillEvaluation(
            outcome="EXPIRED",
            exec_ts_ns=exec_ns,
            market_clearing_price_e6=mkt_p_e6,
            reason="LOGISTIC_OUTBID",
        )

    wc = (mkt_p_e6 > 0) and (advantage > bt_cfg.winners_curse_gap_threshold)
    return FillEvaluation(
        outcome="EXECUTED",
        fill_price_e6=decision.quoted_price_e6,
        fill_size_e6=max_sz_e6,
        exec_ts_ns=exec_ns,
        market_clearing_price_e6=mkt_p_e6,
        winners_curse=wc,
        reason="MATCHED_LOGISTIC",
    )
