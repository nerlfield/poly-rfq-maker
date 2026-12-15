"""Pure QuoteEngine shared identically between historical replay and live/paper bots.

Produces an explicit 8-term adjustment waterfall, exact *_e6 integer wire price/size,
venue safety guards (0.90909 BUY cap, 0% maker rebates), and human-readable explanation.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from poly_rfq.config import AppConfig
from poly_rfq.fixed_point import (
    BUY_SAFETY_CAP_E6,
    MIN_BID_E6,
    SCALE,
    e6_to_float,
    float_to_e6,
    max_shares_e6_for_request,
)
from poly_rfq.pricing.correlation import CorrelationEstimator, ensure_psd_correlation
from poly_rfq.pricing.leg_fair import FairProbProvider, estimate_leg_fair
from poly_rfq.pricing.physics import Soccer4DCalibrator, price_combo_m7
from poly_rfq.types import (
    FundingSource,
    LegBook,
    LegMeta,
    PricingBreakdown,
    QuoteDecision,
    RFQRequest,
)


@dataclass(slots=True)
class RiskQuoteGuidance:
    allowed: bool
    reject_reason: str
    inventory_skew: float  # signed shift applied to YES quote price (+ raises ask/bid, - lowers)
    inventory_widen: float  # non-negative widening applied against requester
    max_shares: float  # maximum allowed share size after partial-fill & cash buffer caps
    funding_source: FundingSource = "collateral"
    max_utilization: float = 0.0
    limiting_dimension: str = ""
    is_risk_reducing: bool = False
    max_collateral_allowed_usd: float | None = None


class RiskGuidanceProvider(Protocol):
    def evaluate_quote_risk(
        self,
        *,
        rfq: RFQRequest,
        legs_meta: Sequence[LegMeta],
        fair_prob: float,
        tentative_price: float,
        requested_shares: float,
        leg_sensitivities: Sequence[float],
        corr_matrix: np.ndarray,
        now_ns: int,
        leg_probs: Mapping[str, float] | None = None,
        min_quote_size_shares: float = 5.0,
    ) -> RiskQuoteGuidance: ...


class _UnconstrainedRiskGuidance:
    """Fallback used only in isolated pricing unit tests when no RiskManager is attached."""

    def evaluate_quote_risk(
        self,
        *,
        rfq: RFQRequest,
        legs_meta: Sequence[LegMeta],
        fair_prob: float,
        tentative_price: float,
        requested_shares: float,
        leg_sensitivities: Sequence[float],
        corr_matrix: np.ndarray,
        now_ns: int,
        leg_probs: Mapping[str, float] | None = None,
        min_quote_size_shares: float = 5.0,
    ) -> RiskQuoteGuidance:
        _ = (
            rfq,
            legs_meta,
            fair_prob,
            tentative_price,
            leg_sensitivities,
            corr_matrix,
            now_ns,
            leg_probs,
            min_quote_size_shares,
        )
        return RiskQuoteGuidance(
            allowed=True,
            reject_reason="",
            inventory_skew=0.0,
            inventory_widen=0.0,
            max_shares=requested_shares,
            funding_source="collateral",
        )


def _combo_days_to_expiry(legs_meta: Sequence[LegMeta], now_ns: int, default_days: float) -> float:
    now_ms = now_ns // 1_000_000
    expiries = [m.end_ts_ms for m in legs_meta if m.end_ts_ms > now_ms]
    if not expiries:
        return default_days
    max_exp_ms = max(expiries)
    days = (max_exp_ms - now_ms) / (86_400_000.0)
    return min(365.0, max(0.05, days))


def _format_explanation(
    *,
    rfq: RFQRequest,
    legs_meta: Sequence[LegMeta],
    bd: PricingBreakdown,
    quoted_price: float,
    size_shares: float,
    exp_edge_per_sh: float,
    exp_edge_usd: float,
    guidance: RiskQuoteGuidance,
) -> str:
    cats = sorted({m.category for m in legs_meta if m.category and m.category != "unknown"})
    cat_str = "+".join(cats[:2]).upper() if cats else "COMBO"
    side_lbl = "ask" if rfq.direction == "BUY" else "bid"
    corr_adj = bd.correlation_adj + 0.0
    inv_skew = bd.inventory_skew + 0.0
    util_txt = (
        f" ({guidance.limiting_dimension} util {guidance.max_utilization * 100:.0f}%)"
        if guidance.limiting_dimension and guidance.max_utilization > 0.05
        else ""
    )
    return (
        f"{len(legs_meta)}-leg {cat_str} combo ({rfq.direction}) | "
        f"ind={bd.independent_prob:.4f} corr({corr_adj:+.4f}, "
        f"{bd.dependence_class}, max|rho|={bd.max_abs_corr:.2f}) -> fair={bd.copula_fair_prob:.4f} | "
        f"corr_unc={bd.corr_uncertainty_charge:.4f} leg_liq={bd.leg_liquidity_charge:.4f} "
        f"adv_sel={bd.adverse_selection_charge:.4f} margin={bd.base_margin:.4f} "
        f"lockup={bd.capital_lockup_charge:.4f} inv_skew={inv_skew:+.4f} "
        f"inv_widen={bd.inventory_widen:.4f}{util_txt} -> "
        f"{side_lbl}={quoted_price:.4f} for {size_shares:,.1f} sh "
        f"(exp edge {exp_edge_per_sh * 100:+.2f}c/sh, ${exp_edge_usd:+.2f})"
    )


class QuoteEngine:
    """Pure decision engine translating an incoming RFQ + causal leg books + risk state into a QuoteDecision."""

    def __init__(
        self,
        config: AppConfig,
        corr_estimator: CorrelationEstimator,
        *,
        external_provider: FairProbProvider | None = None,
        match_legs_provider: object | None = None,
        soccer_calibrator: Soccer4DCalibrator | None = None,
    ) -> None:
        self.cfg = config
        self.corr = corr_estimator
        self.external_provider = external_provider
        self.match_legs_provider = match_legs_provider
        self.soccer_calibrator = soccer_calibrator or Soccer4DCalibrator()
        self._fallback_risk = _UnconstrainedRiskGuidance()

    def evaluate(
        self,
        rfq: RFQRequest,
        leg_books: Mapping[str, LegBook | None],
        legs_meta: Sequence[LegMeta],
        now_ns: int,
        risk_provider: RiskGuidanceProvider | None = None,
    ) -> QuoteDecision:
        t0_ns = time.perf_counter_ns()
        pcfg = self.cfg.pricing
        risk = risk_provider or self._fallback_risk

        def _reject(
            reason: str, fair_p: float = 0.0, bd: PricingBreakdown | None = None
        ) -> QuoteDecision:
            return QuoteDecision(
                rfq_id=rfq.rfq_id,
                accepted=False,
                reason=reason,
                direction=rfq.direction,
                fair_price=fair_p,
                breakdown=bd,
                explanation=f"REJECTED ({reason}) for {rfq.rfq_id}",
                ts_ns=now_ns,
            )

        k = len(rfq.leg_position_ids)
        if k < 2 or k > 50:
            return _reject(f"INVALID_LEG_COUNT:{k}")
        if len(legs_meta) != k:
            return _reject("LEG_METADATA_MISMATCH")

        # 1. Causal in-play / jump-velocity toxicity guards + per-leg fair probabilities
        if pcfg.reject_live_sports and any(m.is_live for m in legs_meta):
            return _reject("LIVE_IN_PLAY_TOXICITY")

        leg_ests = []
        for pid, meta in zip(rfq.leg_position_ids, legs_meta, strict=True):
            jump = self.corr.recent_jump_abs(pid, now_ns)
            if pcfg.max_trailing_jump_reject > 0.0:
                rng_jump = self.corr.recent_range_abs(
                    pid, now_ns, window_s=pcfg.trailing_jump_window_s
                )
                if rng_jump >= pcfg.max_trailing_jump_reject - 1e-12:
                    return _reject(f"FAST_JUMP_TOXICITY:{rng_jump * 100:.1f}c")
            est = estimate_leg_fair(
                leg_books.get(pid),
                meta,
                now_ns,
                pcfg,
                recent_jump_abs=jump,
                external_provider=self.external_provider,
            )
            if not est.is_valid:
                return _reject(f"{est.reject_reason}:{pid}")
            leg_ests.append(est)

        leg_probs = [e.fair_prob for e in leg_ests]
        ind_prob = float(np.prod(leg_probs))

        # 2. Joint probability: M7 4D Latent-Score Physics OR legacy 3-layer Copula
        if pcfg.use_physics_m7:
            phys = price_combo_m7(
                legs_meta,
                leg_probs,
                calibrator=self.soccer_calibrator,
                match_legs_provider=self.match_legs_provider,
                leg_books=leg_books,
                now_ns=now_ns,
                corr_shock=self.cfg.correlation.corr_shock,
                mode="m7",
            )
            if phys.has_contradiction:
                return _reject("CONTRADICTORY_LEGS", fair_p=0.0)
            if pcfg.reject_unmodeled_same_game and phys.has_unmodeled_se:
                return _reject("UNMODELED_SAME_GAME", fair_p=phys.fair_prob)
            fair_prob = phys.fair_prob
            correlation_adj = fair_prob - ind_prob
            sensitivities = phys.sensitivities
            corr_matrix = phys.corr_matrix
            max_abs_corr = phys.max_abs_rho
            dep_class = "+".join(phys.model_tags)
            avg_corr_unc = 0.06 if phys.has_same_game else 0.0
            corr_uncertainty_charge = (0.012 * pcfg.corr_uncertainty_mult) if phys.has_same_game else 0.0
        else:
            corr_est = self.corr.estimate_matrix(legs_meta, now_ns)
            if corr_est.has_mutually_exclusive_legs:
                return _reject("CONTRADICTORY_LEGS", fair_p=0.0)
            if corr_est.has_duplicate_legs and pcfg.reject_duplicate_legs:
                return _reject("DUPLICATE_OR_PERFECTLY_CORRELATED_LEGS", fair_p=min(leg_probs))

            fair_prob = self.corr.evaluate_joint(leg_probs, corr_est.corr_matrix)
            correlation_adj = fair_prob - ind_prob
            sensitivities = self.corr.evaluate_sensitivities(
                leg_probs, corr_est.corr_matrix, fair_prob
            )
            corr_matrix = corr_est.corr_matrix
            max_abs_corr = corr_est.max_abs_corr
            dep_class = corr_est.dependence_class
            avg_corr_unc = corr_est.avg_uncertainty

            # 3. Term 2: Correlation uncertainty charge (conservative adversarial boundary)
            corr_plus = ensure_psd_correlation(
                np.clip(corr_est.corr_matrix + corr_est.uncertainty_matrix, -0.99, 0.99),
                min_eig=self.cfg.correlation.min_eigenvalue,
            )
            corr_minus = ensure_psd_correlation(
                np.clip(corr_est.corr_matrix - corr_est.uncertainty_matrix, -0.99, 0.99),
                min_eig=self.cfg.correlation.min_eigenvalue,
            )
            p_plus = self.corr.evaluate_joint(leg_probs, corr_plus)
            p_minus = self.corr.evaluate_joint(leg_probs, corr_minus)

            if rfq.direction == "BUY":
                raw_corr_unc = max(0.0, max(p_plus, p_minus) - fair_prob)
            else:
                raw_corr_unc = max(0.0, fair_prob - min(p_plus, p_minus))
            corr_uncertainty_charge = raw_corr_unc * pcfg.corr_uncertainty_mult

        # 4. Term 3: Leg liquidity & staleness charge: sum_i |dP/dp_i| * (0.5*s_i + lambda_stale * age_s)
        leg_liq_charge = 0.0
        for est, sens in zip(leg_ests, sensitivities, strict=True):
            stale_pen = (pcfg.leg_staleness_penalty_bps_per_s / 10_000.0) * (
                est.book_age_ms / 1000.0
            )
            leg_liq_charge += abs(sens) * (est.half_spread + stale_pen)

        # 5. Term 4: Adverse selection charge (combo size, same-event rho, pre-RFQ jumps, notional)
        jump_term = sum(
            abs(sens) * pcfg.adverse_selection_jump_mult * est.recent_jump_abs
            for est, sens in zip(leg_ests, sensitivities, strict=True)
        )
        est_notional_usd = (
            e6_to_float(rfq.requested_value_e6)
            if rfq.size_unit == "notional"
            else e6_to_float(rfq.requested_value_e6) * max(0.02, fair_prob)
        )
        size_factor = math.log1p(
            max(0.0, est_notional_usd) / max(1.0, pcfg.adverse_selection_size_ref_usd)
        )
        combo_complexity = 1.0 + 0.15 * max(0, k - 2)
        prob_vol_scale = max(0.20, 2.0 * math.sqrt(max(1e-6, fair_prob * (1.0 - fair_prob))))
        adverse_selection_charge = (
            (pcfg.adverse_selection_base_bps / 10_000.0) * combo_complexity * prob_vol_scale
            + (pcfg.adverse_selection_same_event_bps / 10_000.0)
            * max_abs_corr
            * prob_vol_scale
            + (pcfg.adverse_selection_size_bps / 10_000.0) * size_factor * prob_vol_scale
            + jump_term
        )

        # 6. Term 5: Base profit margin (0% maker rebates on Combos -> pure pricing economics)
        base_margin = (pcfg.base_margin_bps / 10_000.0) * max(0.25, prob_vol_scale)

        # 7. Term 6: Capital lockup charge (collateral per share * annualized hurdle * days/365)
        days_to_exp = _combo_days_to_expiry(legs_meta, now_ns, pcfg.default_days_to_expiry)
        collat_per_share = (1.0 - fair_prob) if rfq.direction == "BUY" else fair_prob
        base_lockup_charge = (
            pcfg.annual_capital_hurdle_rate * (days_to_exp / 365.0) * collat_per_share
        )

        # Compute pre-risk tentative price to determine requested share size for RiskManager
        pre_risk_widen = (
            corr_uncertainty_charge
            + leg_liq_charge
            + adverse_selection_charge
            + base_margin
            + base_lockup_charge
        )
        tentative_price = (
            fair_prob + pre_risk_widen if rfq.direction == "BUY" else fair_prob - pre_risk_widen
        )
        tentative_price = min(
            e6_to_float(pcfg.buy_safety_cap_e6) if rfq.direction == "BUY" else 0.999,
            max(e6_to_float(pcfg.min_bid_e6), tentative_price),
        )
        tentative_price_e6 = float_to_e6(
            tentative_price,
            rounding="ceil" if rfq.direction == "BUY" else "floor",
        )
        if rfq.direction == "BUY":
            tentative_price_e6 = min(
                tentative_price_e6, min(BUY_SAFETY_CAP_E6, pcfg.buy_safety_cap_e6)
            )
        else:
            tentative_price_e6 = max(tentative_price_e6, max(MIN_BID_E6, pcfg.min_bid_e6))

        try:
            req_max_shares_e6 = max_shares_e6_for_request(
                rfq.direction,
                rfq.size_unit,
                rfq.requested_value_e6,
                tentative_price_e6,
            )
        except ValueError as exc:
            return _reject(f"INVALID_REQUEST_SIZE:{exc}", fair_p=fair_prob)

        # 8. Terms 7 & 8: Inventory skew, widening, partial-fill cap & funding source from RiskManager
        leg_prob_map = {
            pid: est.fair_prob for pid, est in zip(rfq.leg_position_ids, leg_ests, strict=True)
        }
        guidance = risk.evaluate_quote_risk(
            rfq=rfq,
            legs_meta=legs_meta,
            fair_prob=fair_prob,
            tentative_price=e6_to_float(tentative_price_e6),
            requested_shares=e6_to_float(req_max_shares_e6),
            leg_sensitivities=sensitivities,
            corr_matrix=corr_matrix,
            now_ns=now_ns,
            leg_probs=leg_prob_map,
            min_quote_size_shares=pcfg.min_quote_size_shares,
        )
        if not guidance.allowed:
            return _reject(guidance.reject_reason or "RISK_REJECTED", fair_p=fair_prob)

        # Inventory-funded fills release cash instead of locking collateral -> zero lockup charge!
        capital_lockup_charge = (
            0.0 if guidance.funding_source == "inventory" else base_lockup_charge
        )
        inventory_skew = guidance.inventory_skew
        inventory_widen = max(0.0, guidance.inventory_widen)

        total_widen = (
            corr_uncertainty_charge
            + leg_liq_charge
            + adverse_selection_charge
            + base_margin
            + capital_lockup_charge
            + inventory_widen
        )

        if rfq.direction == "BUY":
            # Requester BUY YES => Maker quotes ASK (higher = more conservative)
            raw_quote = fair_prob + total_widen + inventory_skew
            # Enforce positive edge even when risk-reducing skew pulls ask down
            min_edge = pcfg.min_expected_edge_bps / 10_000.0
            raw_quote = max(fair_prob + min_edge, raw_quote)
            cap_float = min(BUY_SAFETY_CAP_E6, pcfg.buy_safety_cap_e6) / SCALE
            if raw_quote > cap_float:
                return _reject("QUOTED_PRICE_ABOVE_SAFETY_THRESHOLD", fair_p=fair_prob)
            quoted_price_e6 = float_to_e6(raw_quote, rounding="ceil")
            if quoted_price_e6 > min(BUY_SAFETY_CAP_E6, pcfg.buy_safety_cap_e6):
                return _reject("QUOTED_PRICE_ABOVE_SAFETY_THRESHOLD", fair_p=fair_prob)
        else:
            # Requester SELL YES => Maker quotes BID (lower = more conservative)
            raw_quote = fair_prob - total_widen + inventory_skew
            min_edge = pcfg.min_expected_edge_bps / 10_000.0
            raw_quote = min(fair_prob - min_edge, raw_quote)
            floor_float = max(MIN_BID_E6, pcfg.min_bid_e6) / SCALE
            if raw_quote < floor_float:
                return _reject("QUOTED_PRICE_BELOW_MIN_BID", fair_p=fair_prob)
            quoted_price_e6 = float_to_e6(raw_quote, rounding="floor")
            if quoted_price_e6 < max(MIN_BID_E6, pcfg.min_bid_e6):
                return _reject("QUOTED_PRICE_BELOW_MIN_BID", fair_p=fair_prob)

        final_price = e6_to_float(quoted_price_e6)
        exact_req_shares_e6 = max_shares_e6_for_request(
            rfq.direction,
            rfq.size_unit,
            rfq.requested_value_e6,
            quoted_price_e6,
        )
        max_allowed_sh = max(0.0, guidance.max_shares)
        # Re-enforce collateral headroom at the FINAL skewed/widened price so reserve_pending never breaches
        if (
            guidance.funding_source == "collateral"
            and guidance.max_collateral_allowed_usd is not None
        ):
            final_collat_per_sh = max(
                1e-4, (1.0 - final_price) if rfq.direction == "BUY" else final_price
            )
            max_allowed_sh = min(
                max_allowed_sh,
                max(0.0, guidance.max_collateral_allowed_usd) / final_collat_per_sh,
            )
        allowed_shares_e6 = float_to_e6(max_allowed_sh, rounding="floor")
        size_e6 = min(exact_req_shares_e6, allowed_shares_e6)
        min_size_e6 = float_to_e6(pcfg.min_quote_size_shares, rounding="ceil")
        if size_e6 < min_size_e6:
            return _reject("SIZE_BELOW_MINIMUM", fair_p=fair_prob)

        exp_edge_per_sh = (
            final_price - fair_prob if rfq.direction == "BUY" else fair_prob - final_price
        )
        if exp_edge_per_sh < (pcfg.min_expected_edge_bps / 10_000.0) - 1e-9:
            return _reject("INSUFFICIENT_EXPECTED_EDGE", fair_p=fair_prob)

        size_shares = e6_to_float(size_e6)
        exp_edge_usd = exp_edge_per_sh * size_shares
        exp_edge_bps = exp_edge_per_sh * 10_000.0
        eval_ms = (time.perf_counter_ns() - t0_ns) / 1e6

        bd = PricingBreakdown(
            independent_prob=ind_prob,
            copula_fair_prob=fair_prob,
            correlation_adj=correlation_adj,
            corr_uncertainty_charge=corr_uncertainty_charge,
            leg_liquidity_charge=leg_liq_charge,
            adverse_selection_charge=adverse_selection_charge,
            base_margin=base_margin,
            capital_lockup_charge=capital_lockup_charge,
            inventory_skew=inventory_skew,
            inventory_widen=inventory_widen,
            raw_quote_price=raw_quote,
            final_quote_price=final_price,
            max_abs_corr=max_abs_corr,
            avg_corr_uncertainty=avg_corr_unc,
            leg_probs=tuple(leg_probs),
            leg_sensitivities=sensitivities,
            correlation_matrix=tuple(tuple(float(v) for v in row) for row in corr_matrix),
            dependence_class=dep_class,
            eval_ms=eval_ms,
        )
        explanation = _format_explanation(
            rfq=rfq,
            legs_meta=legs_meta,
            bd=bd,
            quoted_price=final_price,
            size_shares=size_shares,
            exp_edge_per_sh=exp_edge_per_sh,
            exp_edge_usd=exp_edge_usd,
            guidance=guidance,
        )

        return QuoteDecision(
            rfq_id=rfq.rfq_id,
            accepted=True,
            reason="QUOTED",
            direction=rfq.direction,
            fair_price=fair_prob,
            quoted_price_e6=quoted_price_e6,
            size_e6=size_e6,
            requested_max_shares_e6=exact_req_shares_e6,
            funding_source=guidance.funding_source,
            expected_edge_per_share=exp_edge_per_sh,
            expected_edge_usd=exp_edge_usd,
            expected_edge_bps=exp_edge_bps,
            breakdown=bd,
            explanation=explanation,
            ts_ns=now_ns,
        )
