"""Multi-level $50k correlated risk manager (combo, leg, event, Monte Carlo VaR99, smooth skew/widen/sizing)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

from poly_rfq.config import RiskConfig
from poly_rfq.fixed_point import e6_to_float
from poly_rfq.pricing.correlation import CorrelationEstimator, ensure_psd_correlation
from poly_rfq.pricing.physics import extract_match_key
from poly_rfq.pricing.quoter import RiskQuoteGuidance
from poly_rfq.risk.portfolio import Portfolio
from poly_rfq.types import FundingSource, LegMeta, Position, RFQRequest


@dataclass(slots=True)
class PortfolioTailRisk:
    var99_usd: float
    cvar99_usd: float
    portfolio_std_usd: float
    gross_max_loss_usd: float
    top_leg_exposures: dict[str, float]
    max_leg_exposure_usd: float
    max_event_exposure_usd: float


class RiskManager:
    """Enforces hierarchical exposure caps and smooth quote adaptation on $50k capital."""

    def __init__(
        self,
        config: RiskConfig,
        portfolio: Portfolio,
        corr_estimator: CorrelationEstimator,
    ) -> None:
        self.cfg = config
        self.portfolio = portfolio
        self.corr = corr_estimator
        self._mc_rng_base = np.random.default_rng(config.var_mc_seed)
        # Pre-generate a deterministic standard-normal matrix for fast vectorized VaR/CVaR (up to 64 active legs)
        self._base_normals = self._mc_rng_base.standard_normal((config.var_mc_draws, 64))

    def _get_normals(self, n_legs: int) -> np.ndarray:
        if n_legs <= self._base_normals.shape[1]:
            return self._base_normals[:, :n_legs]
        rng = np.random.default_rng(self.cfg.var_mc_seed + n_legs)
        return rng.standard_normal((self.cfg.var_mc_draws, n_legs))

    def _aggregate_exposures(
        self,
        *,
        include_pending: bool = True,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
        """Compute signed & worst-case exposures across combo, leg, and event dimensions.

        Returns `(combo_max_loss, leg_signed_delta, leg_worst_loss, event_worst_loss)`.
        """
        combo_loss: dict[str, float] = {}
        leg_signed: dict[str, float] = {}
        leg_abs_shock: dict[str, float] = {}
        event_signed: dict[str, float] = {}
        event_abs_shock: dict[str, float] = {}

        def _add_exposure(
            cid: str,
            net_yes: float,
            max_loss: float,
            legs: Sequence[LegMeta],
            leg_ids: Sequence[str],
            sensitivities: Sequence[float] | None,
        ) -> None:
            combo_loss[cid] = combo_loss.get(cid, 0.0) + max_loss
            k = max(1, len(leg_ids))
            default_sens = 1.0 / math.sqrt(k)
            seen_events: set[str] = set()
            for idx, pid in enumerate(leg_ids):
                s = (
                    float(sensitivities[idx])
                    if (sensitivities and idx < len(sensitivities))
                    else default_sens
                )
                delta_usd = net_yes * max(0.15, s)
                leg_signed[pid] = leg_signed.get(pid, 0.0) + delta_usd
                # Binary shock on leg i: if net_yes < 0 (maker short YES), leg hitting 1 can trigger max_loss
                leg_abs_shock[pid] = leg_abs_shock.get(pid, 0.0) + max_loss * max(
                    0.25, min(1.0, s * 1.25)
                )
                if idx < len(legs) and (legs[idx].event_id or legs[idx].slug or legs[idx].title):
                    ev = extract_match_key(legs[idx])
                    event_signed[ev] = event_signed.get(ev, 0.0) + delta_usd
                    if ev not in seen_events:
                        event_abs_shock[ev] = event_abs_shock.get(ev, 0.0) + max_loss
                        seen_events.add(ev)

        for cid, pos in self.portfolio.positions.items():
            # Worst-case binary payoff loss on this combo position
            loss_if_yes = pos.no_cost_basis_usd - max(0.0, pos.yes_shares - pos.yes_cost_basis_usd)
            loss_if_no = pos.yes_cost_basis_usd - max(0.0, pos.no_shares - pos.no_cost_basis_usd)
            max_loss = max(0.0, loss_if_yes, loss_if_no)
            _add_exposure(
                cid, pos.net_yes_shares, max_loss, pos.legs_meta, pos.leg_position_ids, None
            )

        if include_pending:
            for pq in self.portfolio.pending.values():
                sh = e6_to_float(pq.size_e6)
                signed_yes = -sh if pq.direction == "BUY" else sh
                _add_exposure(
                    pq.condition_id,
                    signed_yes,
                    pq.reserved_collateral_usd,
                    pq.legs_meta,
                    pq.leg_position_ids,
                    pq.leg_sensitivities or None,
                )

        # Combine directional delta magnitude and worst-case shock cleanly
        leg_exp = {
            pid: max(abs(leg_signed.get(pid, 0.0)), leg_abs_shock.get(pid, 0.0))
            for pid in set(leg_signed) | set(leg_abs_shock)
        }
        event_exp = {
            ev: max(abs(event_signed.get(ev, 0.0)), event_abs_shock.get(ev, 0.0))
            for ev in set(event_signed) | set(event_abs_shock)
        }
        return combo_loss, leg_signed, leg_exp, event_exp

    def compute_portfolio_tail_risk(
        self,
        leg_probs: Mapping[str, float],
        now_ns: int,
        *,
        hypothetical_position: Position | None = None,
    ) -> PortfolioTailRisk:
        """Vectorized 5,000-draw Gaussian-copula binary simulation for portfolio VaR99 / CVaR99."""
        combo_loss, _, leg_exp, event_exp = self._aggregate_exposures(include_pending=True)
        positions: list[Position] = list(self.portfolio.positions.values())

        # Include pending collateral-funded quotes as worst-case provisional fills
        for pq in self.portfolio.pending.values():
            if pq.funding_source == "inventory":
                continue
            sh = e6_to_float(pq.size_e6)
            p = e6_to_float(pq.price_e6)
            if pq.direction == "BUY":
                positions.append(
                    Position(
                        condition_id=pq.condition_id,
                        yes_position_id="",
                        no_position_id="",
                        leg_position_ids=pq.leg_position_ids,
                        legs_meta=pq.legs_meta,
                        no_shares=sh,
                        no_cost_basis_usd=(1.0 - p) * sh,
                        last_fair_yes=pq.fair_price,
                    )
                )
            else:
                positions.append(
                    Position(
                        condition_id=pq.condition_id,
                        yes_position_id="",
                        no_position_id="",
                        leg_position_ids=pq.leg_position_ids,
                        legs_meta=pq.legs_meta,
                        yes_shares=sh,
                        yes_cost_basis_usd=p * sh,
                        last_fair_yes=pq.fair_price,
                    )
                )

        if hypothetical_position is not None:
            positions.append(hypothetical_position)

        gross_max_loss = sum(
            max(0.0, pos.no_cost_basis_usd, pos.yes_cost_basis_usd) for pos in positions
        )
        top_legs = dict(sorted(leg_exp.items(), key=lambda kv: kv[1], reverse=True)[:5])
        max_leg = max(leg_exp.values(), default=0.0)
        max_evt = max(event_exp.values(), default=0.0)

        if not positions or gross_max_loss <= 1e-6:
            return PortfolioTailRisk(
                var99_usd=0.0,
                cvar99_usd=0.0,
                portfolio_std_usd=0.0,
                gross_max_loss_usd=0.0,
                top_leg_exposures=top_legs,
                max_leg_exposure_usd=max_leg,
                max_event_exposure_usd=max_evt,
            )

        # Collect unique active underlying legs
        leg_meta_map: dict[str, LegMeta] = {}
        for pos in positions:
            for idx, pid in enumerate(pos.leg_position_ids):
                if pid not in leg_meta_map:
                    if idx < len(pos.legs_meta):
                        leg_meta_map[pid] = pos.legs_meta[idx]
                    else:
                        leg_meta_map[pid] = LegMeta(leg_position_id=pid)

        unique_pids = sorted(leg_meta_map.keys())
        pid_to_idx = {pid: i for i, pid in enumerate(unique_pids)}
        metas = [leg_meta_map[pid] for pid in unique_pids]
        probs = np.array(
            [min(0.9999, max(0.0001, leg_probs.get(pid, 0.5))) for pid in unique_pids],
            dtype=float,
        )

        # Build causal correlation matrix across all active portfolio legs
        if len(metas) == 1:
            corr = np.ones((1, 1), dtype=float)
        else:
            corr_est = self.corr.estimate_matrix(metas, now_ns)
            corr = ensure_psd_correlation(corr_est.corr_matrix, min_eig=1e-5)

        chol = np.linalg.cholesky(corr)
        z_draws = self._get_normals(len(unique_pids)) @ chol.T
        z_cut = ndtri(probs)
        leg_wins = z_draws <= z_cut  # bool array (N_draws, N_legs)

        pnl_draws = np.zeros(self.cfg.var_mc_draws, dtype=float)
        for pos in positions:
            idxs = [pid_to_idx[pid] for pid in pos.leg_position_ids if pid in pid_to_idx]
            if not idxs:
                continue
            combo_yes = np.all(leg_wins[:, idxs], axis=1).astype(float)
            payout = pos.yes_shares * combo_yes + pos.no_shares * (1.0 - combo_yes)
            # Loss relative to current MTM value (not cost basis, so unrealized losses aren't double-counted)
            pnl_draws += payout - pos.mtm_value_usd()

        losses = -pnl_draws
        var99 = max(0.0, float(np.quantile(losses, 0.99)))
        tail = losses[losses >= var99]
        cvar99 = max(var99, float(np.mean(tail))) if len(tail) > 0 else var99
        port_std = float(np.std(pnl_draws))

        return PortfolioTailRisk(
            var99_usd=var99,
            cvar99_usd=cvar99,
            portfolio_std_usd=port_std,
            gross_max_loss_usd=gross_max_loss,
            top_leg_exposures=top_legs,
            max_leg_exposure_usd=max_leg,
            max_event_exposure_usd=max_evt,
        )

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
        """Compute smooth skew, widening, partial-fill size cap, and hard limit rejections."""
        _ = corr_matrix
        cfg = self.cfg

        # 1. Session loss stop check
        if self.portfolio.session_pnl_mtm_usd <= -cfg.session_loss_stop_usd:
            return RiskQuoteGuidance(
                allowed=False,
                reject_reason="SESSION_LOSS_STOP",
                inventory_skew=0.0,
                inventory_widen=0.0,
                max_shares=0.0,
            )

        # 2. Check if this RFQ can be funded from existing YES/NO inventory (frees cash & reduces risk!)
        # Only switch to inventory funding if available inventory meets minimum quote size; otherwise
        # quote from collateral instead of causing a false SIZE_BELOW_MINIMUM rejection on dust.
        funding_source: FundingSource = "collateral"
        avail_inv = (
            self.portfolio.available_inventory_yes(rfq.condition_id)
            if rfq.direction == "BUY"
            else self.portfolio.available_inventory_no(rfq.condition_id)
        )
        if avail_inv >= max(1.0, min_quote_size_shares):
            funding_source = "inventory"

        combo_loss, leg_signed, leg_exp, event_exp = self._aggregate_exposures(include_pending=True)
        existing_pos = self.portfolio.positions.get(rfq.condition_id)
        existing_net_yes = existing_pos.net_yes_shares if existing_pos is not None else 0.0
        trade_sign_yes = -1.0 if rfq.direction == "BUY" else 1.0

        # Determine if this trade strictly reduces risk on combo OR on aggregate leg delta
        agg_leg_signed = sum(
            leg_signed.get(pid, 0.0) * max(0.15, float(s))
            for pid, s in zip(rfq.leg_position_ids, leg_sensitivities, strict=True)
        )
        is_risk_reducing = (
            funding_source == "inventory"
            or (existing_net_yes * trade_sign_yes < -1e-6)
            or (agg_leg_signed * trade_sign_yes < -50.0)
        )

        # 3. Compute current utilizations across combo, legs, events, pending, and cash
        u_combo = combo_loss.get(rfq.condition_id, 0.0) / max(1.0, cfg.single_combo_max_loss_usd)
        u_leg = max(
            (
                leg_exp.get(pid, 0.0) / max(1.0, cfg.single_leg_max_exposure_usd)
                for pid in rfq.leg_position_ids
            ),
            default=0.0,
        )
        event_ids = {
            extract_match_key(m) for m in legs_meta if (m.event_id or m.slug or m.title)
        }
        u_event = max(
            (
                event_exp.get(ev, 0.0) / max(1.0, cfg.event_cluster_max_exposure_usd)
                for ev in event_ids
            ),
            default=0.0,
        )
        u_pending_cnt = len(self.portfolio.pending) / max(1, cfg.max_concurrent_pending)
        u_pending_usd = self.portfolio.pending_locked_usd / max(1.0, cfg.max_pending_locked_usd)

        dims = [
            ("combo", u_combo),
            ("leg", u_leg),
            ("event", u_event),
            ("pending_count", u_pending_cnt),
            ("pending_usd", u_pending_usd),
        ]
        limiting_dim, max_u = max(dims, key=lambda kv: kv[1])

        # 4. Linear inventory skew (in YES price space):
        # If portfolio is net SHORT YES (agg_leg_signed < 0), we want to RAISE YES ask & RAISE YES bid
        # -> positive skew when short YES, negative skew when long YES!
        combo_pressure = -existing_net_yes / max(1.0, cfg.single_combo_max_loss_usd)
        leg_pressure = -agg_leg_signed / max(1.0, cfg.single_leg_max_exposure_usd)
        signed_pressure = float(np.clip(0.5 * combo_pressure + 0.5 * leg_pressure, -2.0, 2.0))
        inventory_skew = cfg.skew_gamma * signed_pressure

        # 5. Fast path for strictly risk-reducing quotes (allowed even at or above risk caps!)
        if is_risk_reducing:
            if funding_source == "inventory":
                allowed_sh = min(requested_shares, avail_inv)
                max_collat_red: float | None = None
            else:
                # Collateral-funded quote that still reduces leg/event delta must respect free cash
                collat_per_sh = (
                    (1.0 - tentative_price) if rfq.direction == "BUY" else tentative_price
                )
                free_avail = max(0.0, self.portfolio.free_pusd - cfg.min_free_cash_usd * 0.5)
                max_collat_red = free_avail
                allowed_sh = min(requested_shares, free_avail / max(1e-4, collat_per_sh))
            return RiskQuoteGuidance(
                allowed=allowed_sh > 0.0,
                reject_reason="" if allowed_sh > 0.0 else "RISK_LIMIT_BREACH:free_cash",
                inventory_skew=inventory_skew,
                inventory_widen=0.0,
                max_shares=allowed_sh,
                funding_source=funding_source,
                max_utilization=max_u,
                limiting_dimension=limiting_dim,
                is_risk_reducing=True,
                max_collateral_allowed_usd=max_collat_red,
            )

        # 6. Hard cap checks for risk-increasing quotes
        if len(self.portfolio.pending) >= cfg.max_concurrent_pending:
            return RiskQuoteGuidance(
                allowed=False,
                reject_reason="RISK_LIMIT_BREACH:max_concurrent_pending",
                inventory_skew=inventory_skew,
                inventory_widen=0.0,
                max_shares=0.0,
                max_utilization=u_pending_cnt,
                limiting_dimension="pending_count",
            )
        if max_u >= 1.0:
            return RiskQuoteGuidance(
                allowed=False,
                reject_reason=f"RISK_LIMIT_BREACH:{limiting_dim}",
                inventory_skew=inventory_skew,
                inventory_widen=0.0,
                max_shares=0.0,
                max_utilization=max_u,
                limiting_dimension=limiting_dim,
            )

        # 7. Smooth quadratic widening (u >= 0.30) and partial-fill size reduction (u >= 0.70)
        if max_u < cfg.widen_u_start:
            inv_widen = 0.0
            size_mult = 1.0
        elif max_u < cfg.widen_u_partial:
            frac = (max_u - cfg.widen_u_start) / max(1e-6, cfg.widen_u_partial - cfg.widen_u_start)
            inv_widen = cfg.widen_max_add * 0.5 * (frac * frac)
            size_mult = 1.0
        else:
            frac = min(1.0, (max_u - cfg.widen_u_start) / max(1e-6, 1.0 - cfg.widen_u_start))
            inv_widen = cfg.widen_max_add * (frac * frac)
            size_mult = max(0.05, (1.0 - max_u) / max(1e-6, 1.0 - cfg.widen_u_partial))

        # 8. Headroom-based partial-fill share capping across every risk dimension
        collat_per_sh = max(
            1e-4, (1.0 - tentative_price) if rfq.direction == "BUY" else tentative_price
        )
        combo_headroom_usd = max(
            0.0, cfg.single_combo_max_loss_usd - combo_loss.get(rfq.condition_id, 0.0)
        )
        leg_headroom_usd = min(
            (
                max(0.0, cfg.single_leg_max_exposure_usd - leg_exp.get(pid, 0.0))
                / max(0.25, min(1.0, float(s) * 1.25))
                for pid, s in zip(rfq.leg_position_ids, leg_sensitivities, strict=True)
            ),
            default=combo_headroom_usd,
        )
        event_headroom_usd = min(
            (
                max(0.0, cfg.event_cluster_max_exposure_usd - event_exp.get(ev, 0.0))
                for ev in event_ids
            ),
            default=combo_headroom_usd,
        )
        cash_headroom_usd = max(0.0, self.portfolio.free_pusd - cfg.min_free_cash_usd)
        pending_headroom_usd = max(
            0.0, cfg.max_pending_locked_usd - self.portfolio.pending_locked_usd
        )

        max_collat_allowed = min(
            combo_headroom_usd,
            leg_headroom_usd,
            event_headroom_usd,
            cash_headroom_usd,
            pending_headroom_usd,
        )
        max_shares_headroom = max_collat_allowed / collat_per_sh
        allowed_shares = min(requested_shares * size_mult, max_shares_headroom)
        if allowed_shares <= 0.0:
            reason = (
                "RISK_LIMIT_BREACH:free_cash"
                if cash_headroom_usd <= 1e-6
                else f"RISK_LIMIT_BREACH:{limiting_dim}"
            )
            return RiskQuoteGuidance(
                allowed=False,
                reject_reason=reason,
                inventory_skew=inventory_skew,
                inventory_widen=inv_widen,
                max_shares=0.0,
                max_utilization=max_u,
                limiting_dimension=limiting_dim,
            )

        # 9. Correlated portfolio VaR99 gate using actual causal leg probabilities & marginal headroom
        prospective_gross_loss = (
            self.portfolio.total_locked_collateral_usd + allowed_shares * collat_per_sh
        )
        if prospective_gross_loss > cfg.portfolio_var99_limit_usd:
            hyp = Position(
                condition_id=rfq.condition_id,
                yes_position_id=rfq.yes_position_id,
                no_position_id=rfq.no_position_id,
                leg_position_ids=rfq.leg_position_ids,
                legs_meta=tuple(legs_meta),
                no_shares=allowed_shares if rfq.direction == "BUY" else 0.0,
                no_cost_basis_usd=(allowed_shares * collat_per_sh)
                if rfq.direction == "BUY"
                else 0.0,
                yes_shares=allowed_shares if rfq.direction == "SELL" else 0.0,
                yes_cost_basis_usd=(allowed_shares * collat_per_sh)
                if rfq.direction == "SELL"
                else 0.0,
                last_fair_yes=fair_prob,
            )
            merged_leg_probs = self.corr.latest_leg_probs(now_ns)
            if leg_probs is not None:
                merged_leg_probs.update(leg_probs)
            tail = self.compute_portfolio_tail_risk(
                merged_leg_probs, now_ns, hypothetical_position=hyp
            )
            if tail.var99_usd > cfg.portfolio_var99_limit_usd:
                base_tail = self.compute_portfolio_tail_risk(merged_leg_probs, now_ns)
                var_headroom = cfg.portfolio_var99_limit_usd - base_tail.var99_usd
                marg_var = max(1e-6, tail.var99_usd - base_tail.var99_usd)
                if var_headroom <= 0.0:
                    return RiskQuoteGuidance(
                        allowed=False,
                        reject_reason="RISK_LIMIT_BREACH:portfolio_var99",
                        inventory_skew=inventory_skew,
                        inventory_widen=cfg.widen_max_add,
                        max_shares=0.0,
                        max_utilization=tail.var99_usd / max(1.0, cfg.portfolio_var99_limit_usd),
                        limiting_dimension="portfolio_var99",
                    )
                scale = var_headroom / marg_var
                if scale < 0.15:
                    return RiskQuoteGuidance(
                        allowed=False,
                        reject_reason="RISK_LIMIT_BREACH:portfolio_var99",
                        inventory_skew=inventory_skew,
                        inventory_widen=cfg.widen_max_add,
                        max_shares=0.0,
                        max_utilization=tail.var99_usd / max(1.0, cfg.portfolio_var99_limit_usd),
                        limiting_dimension="portfolio_var99",
                    )
                allowed_shares *= min(0.95, scale * 0.90)
                max_collat_allowed = min(max_collat_allowed, allowed_shares * collat_per_sh)
                inv_widen = max(inv_widen, cfg.widen_max_add * 0.75)

        return RiskQuoteGuidance(
            allowed=True,
            reject_reason="",
            inventory_skew=inventory_skew,
            inventory_widen=inv_widen,
            max_shares=allowed_shares,
            funding_source=funding_source,
            max_utilization=max_u,
            limiting_dimension=limiting_dim,
            is_risk_reducing=False,
            max_collateral_allowed_usd=max_collat_allowed,
        )
