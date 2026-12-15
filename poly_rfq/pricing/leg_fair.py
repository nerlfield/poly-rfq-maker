"""Per-leg fair probability estimation from L2 CLOB books with staleness & settlement guards."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from poly_rfq.config import PricingConfig
from poly_rfq.types import LegBook, LegMeta


@dataclass(slots=True)
class LegFairEstimate:
    leg_position_id: str
    is_valid: bool
    reject_reason: str
    fair_prob: float
    binary_prob: float
    spread: float
    half_spread: float
    book_age_ms: float
    depth_100_min: float
    sigma_p: float
    recent_jump_abs: float = 0.0
    expected_settlement_adj: float = 0.0


class FairProbProvider(Protocol):
    """Generic optional external fair-probability override/fusion hook."""

    def get_leg_fair_prob(self, leg: LegMeta, now_ns: int) -> tuple[float, float] | None:
        """Return `(fair_prob, sigma_p)` or `None` if unavailable."""
        ...


def _is_valid_prob(x: float | None) -> bool:
    return x is not None and math.isfinite(x) and 0.0 < x < 1.0


def bounded_book_mid(book: LegBook) -> float | None:
    """Use the $100 VWAP mid for tracking and calibration, bounded by the current touch."""
    bid, ask = book.best_bid, book.best_ask
    if bid is None or ask is None or not 0.0 < bid < ask < 1.0:
        return None
    for p in (book.vwap_mid_100, book.microprice):
        if p is not None and _is_valid_prob(p):
            return min(ask, max(bid, p))
    return (bid + ask) / 2


def estimate_leg_fair(
    book: LegBook | None,
    meta: LegMeta,
    now_ns: int,
    cfg: PricingConfig,
    *,
    recent_jump_abs: float = 0.0,
    external_provider: FairProbProvider | None = None,
) -> LegFairEstimate:
    """Compute depth-weighted VWAP/microprice fair probability for a single combo leg.

    Guards strictly against missing books, NaN/Inf values, crossed or one-sided quotes,
    excessive spread, and category-aware staleness.
    """
    pid = meta.leg_position_id
    future = book is not None and max(book.recv_ts_ns, book.observed_ts_ns) > now_ns
    if book is None or book.recv_ts_ns <= 0 or future:
        return LegFairEstimate(
            leg_position_id=pid,
            is_valid=False,
            reject_reason="FUTURE_LEG_BOOK" if future else "MISSING_LEG_BOOK",
            fair_prob=0.5,
            binary_prob=0.5,
            spread=1.0,
            half_spread=0.5,
            book_age_ms=float("inf"),
            depth_100_min=0.0,
            sigma_p=0.5,
        )

    age_ms = (now_ns - book.recv_ts_ns) / 1e6
    now_ms = now_ns // 1_000_000
    is_live_sports = meta.category == "sports" and (
        meta.is_live or (meta.end_ts_ms > 0 and now_ms >= meta.end_ts_ms)
    )
    max_stale_ms = cfg.max_leg_stale_ms_live_sports if is_live_sports else cfg.max_leg_stale_ms_default
    if age_ms > max_stale_ms:
        return LegFairEstimate(
            leg_position_id=pid,
            is_valid=False,
            reject_reason="STALE_LEG",
            fair_prob=0.5,
            binary_prob=0.5,
            spread=book.spread if (book.spread is not None and math.isfinite(book.spread)) else 1.0,
            half_spread=0.5,
            book_age_ms=age_ms,
            depth_100_min=min(book.bid_depth_100, book.ask_depth_100),
            sigma_p=0.25,
        )

    bb = book.best_bid
    ba = book.best_ask
    if not (_is_valid_prob(bb) and _is_valid_prob(ba)):
        return LegFairEstimate(
            leg_position_id=pid,
            is_valid=False,
            reject_reason="ONE_SIDED_OR_INVALID_BOOK",
            fair_prob=0.5,
            binary_prob=0.5,
            spread=1.0,
            half_spread=0.5,
            book_age_ms=age_ms,
            depth_100_min=0.0,
            sigma_p=0.5,
        )
    assert bb is not None and ba is not None
    if ba <= bb:
        return LegFairEstimate(
            leg_position_id=pid,
            is_valid=False,
            reject_reason="CROSSED_BOOK",
            fair_prob=0.5,
            binary_prob=0.5,
            spread=ba - bb,
            half_spread=0.5,
            book_age_ms=age_ms,
            depth_100_min=0.0,
            sigma_p=0.5,
        )

    spread = ba - bb
    if spread > cfg.max_leg_spread_reject:
        return LegFairEstimate(
            leg_position_id=pid,
            is_valid=False,
            reject_reason="WIDE_LEG_SPREAD",
            fair_prob=0.5 * (bb + ba),
            binary_prob=0.5 * (bb + ba),
            spread=spread,
            half_spread=0.5 * spread,
            book_age_ms=age_ms,
            depth_100_min=min(book.bid_depth_100, book.ask_depth_100),
            sigma_p=0.5 * spread,
        )

    micro = book.microprice if _is_valid_prob(book.microprice) else 0.5 * (bb + ba)
    vwap100 = book.vwap_mid_100 if _is_valid_prob(book.vwap_mid_100) else micro
    vwap250 = book.vwap_mid_250 if _is_valid_prob(book.vwap_mid_250) else vwap100
    assert micro is not None and vwap100 is not None and vwap250 is not None

    min_depth = max(0.0, min(book.bid_depth_100, book.ask_depth_100))
    # Higher depth -> trust VWAP mid more heavily; thin book -> lean toward microprice + gentle shrink
    liq_ratio = min(1.0, min_depth / max(1.0, cfg.vwap_depth_primary_usd))
    w_vwap100 = 0.25 + 0.45 * liq_ratio
    w_vwap250 = 0.05 + 0.15 * liq_ratio
    w_micro = 1.0 - w_vwap100 - w_vwap250
    clob_prob = w_vwap100 * vwap100 + w_vwap250 * vwap250 + w_micro * micro

    if min_depth < cfg.thin_book_depth_usd and cfg.thin_book_prior_shrink > 0.0:
        thin_frac = 1.0 - (min_depth / max(1.0, cfg.thin_book_depth_usd))
        shrink = cfg.thin_book_prior_shrink * thin_frac
        clob_prob = (1.0 - shrink) * clob_prob + shrink * 0.5

    eps = cfg.prob_clip_eps
    # Walking a thin side can drag the depth midpoint far outside the quoted spread.
    # Bound the book contribution before independent information or settlement adjustments.
    binary_prob = min(1.0 - eps, max(eps, clob_prob))
    binary_prob = min(ba, max(bb, binary_prob))

    # Leg probability uncertainty from half-spread, staleness, and recent jump
    sigma_p = math.hypot(
        0.5 * spread,
        0.002 * math.sqrt(age_ms / 1000.0) + 0.35 * max(0.0, recent_jump_abs),
    )

    # Optional inverse-variance Bayesian fusion with external fair-prob provider
    if external_provider is not None:
        ext = external_provider.get_leg_fair_prob(meta, now_ns)
        if ext is not None and _is_valid_prob(ext[0]) and math.isfinite(ext[1]) and ext[1] > 0.0:
            p_ext, s_ext = ext
            w_clob = 1.0 / max(1e-8, sigma_p * sigma_p)
            w_ext = 1.0 / max(1e-8, s_ext * s_ext)
            binary_prob = min(
                1.0 - eps, max(eps, (w_clob * binary_prob + w_ext * p_ext) / (w_clob + w_ext))
            )
            sigma_p = 1.0 / math.sqrt(w_clob + w_ext)

    # Non-binary settlement adjustment for 50-50 push/split risk: E[X] = (1 - p_half)*p + p_half*0.5
    p_half = min(0.5, max(0.0, meta.half_split_prob))
    fair_prob = (1.0 - p_half) * binary_prob + p_half * 0.5
    settle_adj = fair_prob - binary_prob

    return LegFairEstimate(
        leg_position_id=pid,
        is_valid=True,
        reject_reason="",
        fair_prob=fair_prob,
        binary_prob=binary_prob,
        spread=spread,
        half_spread=0.5 * spread,
        book_age_ms=age_ms,
        depth_100_min=min_depth,
        sigma_p=sigma_p,
        recent_jump_abs=max(0.0, recent_jump_abs),
        expected_settlement_adj=settle_adj,
    )
