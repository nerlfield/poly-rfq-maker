"""Comprehensive BacktestReport computation, block-bootstrap 95% CIs, excursions & stress sweeps."""

from __future__ import annotations

import copy
import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from poly_rfq.backtest.replay import EquityPoint, ReplayDataset, ReplayEngine, ReplayResult
from poly_rfq.config import AppConfig
from poly_rfq.fixed_point import e6_to_float
from poly_rfq.pricing.correlation import recover_implied_correlation
from poly_rfq.storage.parquet_worker import load_parquet_table


@dataclass(slots=True)
class GroupStats:
    group: str
    received: int
    quoted: int
    executed: int
    quote_rate: float
    exec_rate_of_quoted: float
    notional_usd: float
    expected_pnl_usd: float
    realized_pnl_usd: float
    unrealized_mtm_pnl_usd: float
    total_pnl_usd: float
    winners_curse_count: int


@dataclass(slots=True)
class StressScenarioRow:
    scenario_key: str
    label: str
    quoted: int
    executed: int
    quote_rate: float
    exec_rate_of_quoted: float
    expected_pnl_usd: float
    realized_pnl_usd: float
    total_mtm_pnl_usd: float
    pnl_residual_usd: float
    max_downswing_mtm_usd: float
    max_upswing_mtm_usd: float
    peak_var99_usd: float
    winners_curse_rate: float


@dataclass(slots=True)
class RegionalLatencyRow:
    scenario_key: str
    label: str
    region: str
    network_rtt_ms: float
    network_jitter_p95_ms: float
    eval_latency_ms: float
    book_propagation_delay_ms: float
    p50_response_ms: float
    p95_response_ms: float
    quoted: int
    missed_deadline: int
    deadline_miss_rate: float
    stale_rejects: int
    executed: int
    exec_rate_of_quoted: float
    expected_pnl_usd: float
    total_mtm_pnl_usd: float
    max_downswing_mtm_usd: float
    winners_curse_rate: float


@dataclass(slots=True)
class MarketQuoteObservation:
    obs_id: str
    source: str  # "rfq_trade" | "probe_quotes"
    direction: str
    category_bucket: str
    dependence_class: str
    n_legs: int
    naive_indep_prob: float
    baseline_quote_price: float
    copula_fair_prob: float
    model_quote_price: float
    market_price: float
    model_max_abs_corr: float
    implied_corr_raw: float | None = None
    implied_corr_net_spread: float | None = None
    corr_uncertainty_charge: float = 0.0
    leg_liquidity_charge: float = 0.0
    adverse_selection_charge: float = 0.0
    base_margin_and_lockup: float = 0.0
    inventory_adj: float = 0.0
    unattributed_widen: float = 0.0
    has_waterfall_breakdown: bool = False


@dataclass(slots=True)
class ThreeWayBenchmarkSegment:
    segment: str
    n_obs: int
    naive_mae_cents: float
    baseline_quote_mae_cents: float
    copula_fair_mae_cents: float
    model_quote_mae_cents: float
    mae_improvement_vs_naive_pct: float
    mean_market_minus_indep_cents: float
    mean_model_gap_to_market_cents: float
    implied_fill_rate_baseline: float
    implied_fill_rate_model: float
    mean_implied_corr_raw: float | None
    mean_implied_corr_net_spread: float | None
    mean_model_corr_abs: float
    n_implied_corr_valid: int
    mean_abs_implied_corr_net_spread: float | None = None


@dataclass(slots=True)
class ThreeWayBenchmarkReport:
    n_total_obs: int
    n_rfq_trade_obs: int
    n_probe_quote_obs: int
    baseline_flat_margin_bps: float
    estimated_uncorr_mm_spread_cents: float
    segments: list[ThreeWayBenchmarkSegment]
    gap_decomposition_cents: dict[str, float]
    observations: list[MarketQuoteObservation] = field(default_factory=list)


@dataclass(slots=True)
class BacktestReport:
    # 1. Funnel
    rfqs_received: int
    rfqs_quoted: int
    rfqs_rejected: int
    rfqs_missed_deadline: int
    rfqs_canceled: int
    rfqs_expired: int
    rfqs_declined_last_look: int
    rfqs_executed: int
    reject_reasons: dict[str, int]

    # 2. Rates
    quote_rate: float
    exec_rate_of_quoted: float
    exec_rate_overall: float
    deadline_miss_rate: float
    last_look_decline_rate: float
    winners_curse_rate: float

    # 3. P&L, calibration & block-bootstrap 95% CIs
    initial_capital_usd: float
    expected_pnl_usd: float
    realized_pnl_usd: float
    unrealized_mtm_pnl_usd: float
    total_mtm_pnl_usd: float
    realized_vs_expected_ratio: float
    total_vs_expected_ratio: float
    pnl_residual_usd: float
    expected_pnl_ci95: tuple[float, float]
    total_pnl_ci95: tuple[float, float]
    residual_ci95: tuple[float, float]
    return_on_50k_pct: float
    return_on_avg_locked_capital_pct: float
    sharpe_ratio: float
    total_volume_shares: float
    total_notional_usd: float
    avg_expected_edge_bps: float

    # 4. Excursions (USD & % of initial capital)
    max_downswing_mtm_usd: float
    max_downswing_mtm_pct: float
    max_upswing_mtm_usd: float
    max_upswing_mtm_pct: float
    max_downswing_realized_usd: float
    max_downswing_realized_pct: float
    max_upswing_realized_usd: float
    max_upswing_realized_pct: float

    # 5. Inventory & risk summary
    avg_locked_collateral_usd: float
    peak_locked_collateral_usd: float
    min_free_cash_usd: float
    peak_var99_usd: float
    peak_cvar99_usd: float
    peak_leg_exposure_usd: float
    peak_event_exposure_usd: float
    open_positions_at_end: int
    collateral_return_releasable_usd: float
    top_5_leg_exposures: dict[str, float]

    # 6. Stratified breakdowns
    by_category: list[GroupStats]
    by_combo_size: list[GroupStats]
    by_dependence_class: list[GroupStats]
    by_direction: list[GroupStats]

    # 7. Sensitivity sweeps & three-way market benchmark (populated when requested)
    correlation_sweep: list[StressScenarioRow] = field(default_factory=list)
    latency_sweep: list[StressScenarioRow] = field(default_factory=list)
    regional_latency_sweep: list[RegionalLatencyRow] = field(default_factory=list)
    three_way_benchmark: ThreeWayBenchmarkReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_excursions(series: list[float]) -> tuple[float, float]:
    """Compute `(max_downswing_usd, max_upswing_usd)` as non-negative USD magnitudes."""
    if not series:
        return 0.0, 0.0
    peak = series[0]
    trough = series[0]
    max_dd = 0.0
    max_up = 0.0
    for v in series:
        if v > peak:
            peak = v
        dd = peak - v
        if dd > max_dd:
            max_dd = dd

        if v < trough:
            trough = v
        up = v - trough
        if up > max_up:
            max_up = up
    return float(max_dd), float(max_up)


def block_bootstrap_sum_ci(
    values: list[float],
    *,
    block_size: int = 10,
    n_resamples: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Circular block-bootstrap 95% confidence interval for the sum of correlated trade P&Ls."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (float(values[0]), float(values[0]))
    arr = np.asarray(values, dtype=float)
    b = max(1, min(block_size, max(1, n // 3)))
    n_blocks = int(math.ceil(n / b))
    rng = np.random.default_rng(seed)
    totals = np.empty(n_resamples, dtype=float)
    for r in range(n_resamples):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(np.arange(b) + s) % n for s in starts])[:n]
        totals[r] = float(np.sum(arr[idx]))
    lo, hi = np.quantile(totals, [0.025, 0.975])
    return (float(lo), float(hi))


def _build_group_stats(result: ReplayResult, key_fn: Any) -> list[GroupStats]:
    buckets: dict[str, list[Any]] = defaultdict(list)
    for rec in result.records:
        buckets[str(key_fn(rec))].append(rec)

    out: list[GroupStats] = []
    for grp in sorted(buckets.keys()):
        recs = buckets[grp]
        rcv = len(recs)
        q = sum(1 for r in recs if r.decision.accepted)
        ex = sum(1 for r in recs if r.fill is not None)
        notional = sum(
            e6_to_float(r.fill.fill_size_e6) * e6_to_float(r.fill.fill_price_e6)
            for r in recs
            if r.fill is not None
        )
        exp_pnl = sum(r.fill.expected_edge_usd for r in recs if r.fill is not None)
        real_pnl = sum(r.realized_pnl_usd for r in recs if r.realized_pnl_usd is not None)
        unr_pnl = sum(r.unrealized_pnl_usd for r in recs if r.fill is not None)
        wc = sum(1 for r in recs if r.fill is not None and r.fill.winners_curse_flag)
        out.append(
            GroupStats(
                group=grp,
                received=rcv,
                quoted=q,
                executed=ex,
                quote_rate=q / rcv if rcv else 0.0,
                exec_rate_of_quoted=ex / q if q else 0.0,
                notional_usd=notional,
                expected_pnl_usd=exp_pnl,
                realized_pnl_usd=real_pnl,
                unrealized_mtm_pnl_usd=unr_pnl,
                total_pnl_usd=real_pnl + unr_pnl,
                winners_curse_count=wc,
            )
        )
    return out


def build_backtest_report(result: ReplayResult) -> BacktestReport:
    cfg = result.config
    init_cap = cfg.risk.initial_capital_usd
    recs = result.records
    n_recv = len(recs)
    n_quoted = sum(1 for r in recs if r.decision.accepted)
    n_rejected = sum(1 for r in recs if not r.decision.accepted)
    n_missed = sum(1 for r in recs if r.outcome == "MISSED_DEADLINE")
    n_canceled = sum(1 for r in recs if r.outcome == "CANCELED")
    n_expired = sum(1 for r in recs if r.outcome == "EXPIRED")
    n_declined = sum(1 for r in recs if r.outcome == "DECLINED_LAST_LOOK")
    n_exec = len(result.fills)

    rej_counts = Counter(r.decision.reason.split(":")[0] for r in recs if not r.decision.accepted)

    quote_rate = n_quoted / n_recv if n_recv else 0.0
    exec_of_q = n_exec / n_quoted if n_quoted else 0.0
    exec_overall = n_exec / n_recv if n_recv else 0.0
    attempts = n_quoted + n_missed
    miss_rate = n_missed / attempts if attempts else 0.0
    ll_rate = (
        result.last_look_declines / result.last_look_requests if result.last_look_requests else 0.0
    )
    wc_count = sum(1 for f in result.fills if f.winners_curse_flag)
    wc_rate = wc_count / n_exec if n_exec else 0.0

    port = result.final_portfolio
    exp_pnl = sum(f.expected_edge_usd for f in result.fills)
    real_pnl = port.realized_pnl_usd
    unr_pnl = port.unrealized_pnl_usd
    total_mtm_pnl = real_pnl + unr_pnl
    residual = total_mtm_pnl - exp_pnl

    real_vs_exp = real_pnl / exp_pnl if abs(exp_pnl) > 1e-6 else 0.0
    tot_vs_exp = total_mtm_pnl / exp_pnl if abs(exp_pnl) > 1e-6 else 0.0

    # Per-fill arrays for block-bootstrap 95% CIs
    per_fill_exp = [r.fill.expected_edge_usd for r in recs if r.fill is not None]
    per_fill_tot = [
        (r.realized_pnl_usd or 0.0) + r.unrealized_pnl_usd for r in recs if r.fill is not None
    ]
    per_fill_res = [t - e for t, e in zip(per_fill_tot, per_fill_exp, strict=True)]

    bs_n = cfg.backtest.bootstrap_resamples
    bs_blk = cfg.backtest.bootstrap_block_size
    exp_ci = block_bootstrap_sum_ci(per_fill_exp, block_size=bs_blk, n_resamples=bs_n, seed=11)
    tot_ci = block_bootstrap_sum_ci(per_fill_tot, block_size=bs_blk, n_resamples=bs_n, seed=12)
    res_ci = block_bootstrap_sum_ci(per_fill_res, block_size=bs_blk, n_resamples=bs_n, seed=13)

    # Equity curve excursions & risk peaks
    eq_curve: list[EquityPoint] = result.equity_curve
    mtm_series = [init_cap] + [pt.equity_mtm_usd for pt in eq_curve]
    real_series = [init_cap] + [init_cap + pt.realized_pnl_usd for pt in eq_curve]
    dd_mtm, up_mtm = compute_excursions(mtm_series)
    dd_real, up_real = compute_excursions(real_series)

    avg_locked = float(np.mean([pt.locked_collateral_usd for pt in eq_curve])) if eq_curve else 0.0
    peak_locked = max((pt.locked_collateral_usd for pt in eq_curve), default=0.0)
    min_free = min((pt.free_pusd for pt in eq_curve), default=init_cap)
    peak_var = max((pt.var99_usd for pt in eq_curve), default=0.0)
    peak_cvar = max((pt.cvar99_usd for pt in eq_curve), default=0.0)
    peak_leg = max((pt.max_leg_exposure_usd for pt in eq_curve), default=0.0)
    peak_evt = max((pt.max_event_exposure_usd for pt in eq_curve), default=0.0)

    # Sharpe ratio across block-level MTM returns
    sharpe = 0.0
    if len(mtm_series) >= 3:
        diffs = np.diff(np.asarray(mtm_series, dtype=float))
        std = float(np.std(diffs, ddof=1))
        if std > 1e-9:
            sharpe = float(np.mean(diffs) / std * math.sqrt(len(diffs)))

    tot_shares = sum(e6_to_float(f.fill_size_e6) for f in result.fills)
    tot_notional = sum(
        e6_to_float(f.fill_size_e6) * e6_to_float(f.fill_price_e6) for f in result.fills
    )
    avg_edge_bps = (
        float(np.mean([r.decision.expected_edge_bps for r in recs if r.fill is not None]))
        if n_exec
        else 0.0
    )

    ret_50k = (total_mtm_pnl / init_cap) * 100.0 if init_cap > 0 else 0.0
    ret_locked = (total_mtm_pnl / avg_locked) * 100.0 if avg_locked > 1.0 else 0.0

    return BacktestReport(
        rfqs_received=n_recv,
        rfqs_quoted=n_quoted,
        rfqs_rejected=n_rejected,
        rfqs_missed_deadline=n_missed,
        rfqs_canceled=n_canceled,
        rfqs_expired=n_expired,
        rfqs_declined_last_look=n_declined,
        rfqs_executed=n_exec,
        reject_reasons=dict(rej_counts.most_common()),
        quote_rate=quote_rate,
        exec_rate_of_quoted=exec_of_q,
        exec_rate_overall=exec_overall,
        deadline_miss_rate=miss_rate,
        last_look_decline_rate=ll_rate,
        winners_curse_rate=wc_rate,
        initial_capital_usd=init_cap,
        expected_pnl_usd=exp_pnl,
        realized_pnl_usd=real_pnl,
        unrealized_mtm_pnl_usd=unr_pnl,
        total_mtm_pnl_usd=total_mtm_pnl,
        realized_vs_expected_ratio=real_vs_exp,
        total_vs_expected_ratio=tot_vs_exp,
        pnl_residual_usd=residual,
        expected_pnl_ci95=exp_ci,
        total_pnl_ci95=tot_ci,
        residual_ci95=res_ci,
        return_on_50k_pct=ret_50k,
        return_on_avg_locked_capital_pct=ret_locked,
        sharpe_ratio=sharpe,
        total_volume_shares=tot_shares,
        total_notional_usd=tot_notional,
        avg_expected_edge_bps=avg_edge_bps,
        max_downswing_mtm_usd=dd_mtm,
        max_downswing_mtm_pct=(dd_mtm / init_cap) * 100.0 if init_cap > 0 else 0.0,
        max_upswing_mtm_usd=up_mtm,
        max_upswing_mtm_pct=(up_mtm / init_cap) * 100.0 if init_cap > 0 else 0.0,
        max_downswing_realized_usd=dd_real,
        max_downswing_realized_pct=(dd_real / init_cap) * 100.0 if init_cap > 0 else 0.0,
        max_upswing_realized_usd=up_real,
        max_upswing_realized_pct=(up_real / init_cap) * 100.0 if init_cap > 0 else 0.0,
        avg_locked_collateral_usd=avg_locked,
        peak_locked_collateral_usd=peak_locked,
        min_free_cash_usd=min_free,
        peak_var99_usd=peak_var,
        peak_cvar99_usd=peak_cvar,
        peak_leg_exposure_usd=peak_leg,
        peak_event_exposure_usd=peak_evt,
        open_positions_at_end=len(port.positions),
        collateral_return_releasable_usd=result.collateral_return_releasable_usd,
        top_5_leg_exposures=result.top_leg_exposures,
        by_category=_build_group_stats(result, lambda r: r.category_bucket),
        by_combo_size=_build_group_stats(result, lambda r: r.combo_size_bucket),
        by_dependence_class=_build_group_stats(result, lambda r: r.dependence_class),
        by_direction=_build_group_stats(result, lambda r: r.rfq.direction),
    )


def run_stress_sweeps(
    base_cfg: AppConfig,
    dataset: ReplayDataset,
    scenarios_toml: dict[str, Any],
    *,
    seed: int = 42,
) -> tuple[list[StressScenarioRow], list[StressScenarioRow]]:
    """Run correlation sensitivity sweep & latency stress sweep on the exact same dataset."""
    corr_rows: list[StressScenarioRow] = []
    for key, params in scenarios_toml.get("correlation_scenarios", {}).items():
        cfg = copy.deepcopy(base_cfg)
        cfg.correlation.mode = str(params.get("mode", cfg.correlation.mode))
        cfg.correlation.copula_family = str(
            params.get("copula_family", cfg.correlation.copula_family)
        )
        cfg.correlation.corr_shock = float(params.get("corr_shock", 0.0))
        if "student_t_df" in params:
            cfg.correlation.student_t_df = float(params["student_t_df"])
        res = ReplayEngine(cfg).run(dataset, seed=seed)
        rep = build_backtest_report(res)
        corr_rows.append(
            StressScenarioRow(
                scenario_key=key,
                label=str(params.get("label", key)),
                quoted=rep.rfqs_quoted,
                executed=rep.rfqs_executed,
                quote_rate=rep.quote_rate,
                exec_rate_of_quoted=rep.exec_rate_of_quoted,
                expected_pnl_usd=rep.expected_pnl_usd,
                realized_pnl_usd=rep.realized_pnl_usd,
                total_mtm_pnl_usd=rep.total_mtm_pnl_usd,
                pnl_residual_usd=rep.pnl_residual_usd,
                max_downswing_mtm_usd=rep.max_downswing_mtm_usd,
                max_upswing_mtm_usd=rep.max_upswing_mtm_usd,
                peak_var99_usd=rep.peak_var99_usd,
                winners_curse_rate=rep.winners_curse_rate,
            )
        )

    lat_rows: list[StressScenarioRow] = []
    latencies = scenarios_toml.get("latency_scenarios", {}).get("eval_latencies_ms", [])
    for lat_ms in latencies:
        cfg = copy.deepcopy(base_cfg)
        cfg.backtest.eval_latency_ms = float(lat_ms)
        res = ReplayEngine(cfg).run(dataset, seed=seed)
        rep = build_backtest_report(res)
        lat_rows.append(
            StressScenarioRow(
                scenario_key=f"latency_{int(lat_ms)}ms",
                label=f"Eval Latency {lat_ms:.0f} ms",
                quoted=rep.rfqs_quoted,
                executed=rep.rfqs_executed,
                quote_rate=rep.quote_rate,
                exec_rate_of_quoted=rep.exec_rate_of_quoted,
                expected_pnl_usd=rep.expected_pnl_usd,
                realized_pnl_usd=rep.realized_pnl_usd,
                total_mtm_pnl_usd=rep.total_mtm_pnl_usd,
                pnl_residual_usd=rep.pnl_residual_usd,
                max_downswing_mtm_usd=rep.max_downswing_mtm_usd,
                max_upswing_mtm_usd=rep.max_upswing_mtm_usd,
                peak_var99_usd=rep.peak_var99_usd,
                winners_curse_rate=rep.winners_curse_rate,
            )
        )
    return corr_rows, lat_rows


def run_regional_latency_sweep(
    base_cfg: AppConfig,
    dataset: ReplayDataset,
    scenarios_toml: dict[str, Any],
    *,
    seed: int = 42,
) -> list[RegionalLatencyRow]:
    """Run parameterized regional latency sweep (Local / London / US-East / Tokyo)."""
    rows: list[RegionalLatencyRow] = []
    for key, params in scenarios_toml.get("regional_latency_scenarios", {}).items():
        cfg = copy.deepcopy(base_cfg)
        cfg.backtest.network_rtt_ms = float(params.get("network_rtt_ms", 0.0))
        cfg.backtest.network_jitter_p95_ms = float(params.get("network_jitter_p95_ms", 0.0))
        cfg.backtest.eval_latency_ms = float(
            params.get("eval_latency_ms", cfg.backtest.eval_latency_ms)
        )
        cfg.backtest.book_propagation_delay_ms = float(params.get("book_propagation_delay_ms", 0.0))
        res = ReplayEngine(cfg).run(dataset, seed=seed)
        rep = build_backtest_report(res)
        resp_ms = [r.effective_response_ms for r in res.records if r.effective_response_ms > 0.0]
        p50 = float(np.percentile(resp_ms, 50)) if resp_ms else cfg.backtest.eval_latency_ms
        p95 = float(np.percentile(resp_ms, 95)) if resp_ms else cfg.backtest.eval_latency_ms
        rows.append(
            RegionalLatencyRow(
                scenario_key=key,
                label=str(params.get("label", key)),
                region=str(params.get("region", key)),
                network_rtt_ms=cfg.backtest.network_rtt_ms,
                network_jitter_p95_ms=cfg.backtest.network_jitter_p95_ms,
                eval_latency_ms=cfg.backtest.eval_latency_ms,
                book_propagation_delay_ms=cfg.backtest.book_propagation_delay_ms,
                p50_response_ms=p50,
                p95_response_ms=p95,
                quoted=rep.rfqs_quoted,
                missed_deadline=rep.rfqs_missed_deadline,
                deadline_miss_rate=rep.deadline_miss_rate,
                stale_rejects=int(rep.reject_reasons.get("STALE_LEG", 0)),
                executed=rep.rfqs_executed,
                exec_rate_of_quoted=rep.exec_rate_of_quoted,
                expected_pnl_usd=rep.expected_pnl_usd,
                total_mtm_pnl_usd=rep.total_mtm_pnl_usd,
                max_downswing_mtm_usd=rep.max_downswing_mtm_usd,
                winners_curse_rate=rep.winners_curse_rate,
            )
        )
    return rows


def _signed_gap_to_market(direction: str, our_quote: float, market_price: float) -> float:
    """Positive means our quote is wider/less aggressive than competing market; <=0 beats/matches."""
    if direction == "BUY":
        return our_quote - market_price
    return market_price - our_quote


def _signed_market_lift_vs_indep(direction: str, market_price: float, indep_prob: float) -> float:
    """Signed market quote minus naive independent product in probability units."""
    _ = direction
    return market_price - indep_prob


def _summarize_benchmark_segment(
    segment: str, obs: Sequence[MarketQuoteObservation]
) -> ThreeWayBenchmarkSegment:
    n = len(obs)
    if n == 0:
        return ThreeWayBenchmarkSegment(
            segment=segment,
            n_obs=0,
            naive_mae_cents=0.0,
            baseline_quote_mae_cents=0.0,
            copula_fair_mae_cents=0.0,
            model_quote_mae_cents=0.0,
            mae_improvement_vs_naive_pct=0.0,
            mean_market_minus_indep_cents=0.0,
            mean_model_gap_to_market_cents=0.0,
            implied_fill_rate_baseline=0.0,
            implied_fill_rate_model=0.0,
            mean_implied_corr_raw=None,
            mean_implied_corr_net_spread=None,
            mean_model_corr_abs=0.0,
            n_implied_corr_valid=0,
        )

    naive_mae = float(np.mean([abs(o.naive_indep_prob - o.market_price) * 100.0 for o in obs]))
    base_q_mae = float(np.mean([abs(o.baseline_quote_price - o.market_price) * 100.0 for o in obs]))
    cop_mae = float(np.mean([abs(o.copula_fair_prob - o.market_price) * 100.0 for o in obs]))
    mod_q_mae = float(np.mean([abs(o.model_quote_price - o.market_price) * 100.0 for o in obs]))
    impr_pct = ((naive_mae - cop_mae) / naive_mae * 100.0) if naive_mae > 1e-9 else 0.0

    mkt_vs_ind = float(
        np.mean(
            [
                _signed_market_lift_vs_indep(o.direction, o.market_price, o.naive_indep_prob)
                * 100.0
                for o in obs
            ]
        )
    )
    mod_gap = float(
        np.mean(
            [
                _signed_gap_to_market(o.direction, o.model_quote_price, o.market_price) * 100.0
                for o in obs
            ]
        )
    )
    fill_base = (
        sum(
            1
            for o in obs
            if _signed_gap_to_market(o.direction, o.baseline_quote_price, o.market_price) <= 1e-6
        )
        / n
    )
    fill_mod = (
        sum(
            1
            for o in obs
            if _signed_gap_to_market(o.direction, o.model_quote_price, o.market_price) <= 1e-6
        )
        / n
    )

    raw_rhos = [o.implied_corr_raw for o in obs if o.implied_corr_raw is not None]
    net_rhos = [o.implied_corr_net_spread for o in obs if o.implied_corr_net_spread is not None]
    mean_raw = float(np.mean(raw_rhos)) if raw_rhos else None
    mean_net = float(np.mean(net_rhos)) if net_rhos else None
    mean_abs_net = float(np.mean([abs(r) for r in net_rhos])) if net_rhos else None
    mean_mod_c = float(np.mean([o.model_max_abs_corr for o in obs]))

    return ThreeWayBenchmarkSegment(
        segment=segment,
        n_obs=n,
        naive_mae_cents=naive_mae,
        baseline_quote_mae_cents=base_q_mae,
        copula_fair_mae_cents=cop_mae,
        model_quote_mae_cents=mod_q_mae,
        mae_improvement_vs_naive_pct=impr_pct,
        mean_market_minus_indep_cents=mkt_vs_ind,
        mean_model_gap_to_market_cents=mod_gap,
        implied_fill_rate_baseline=fill_base,
        implied_fill_rate_model=fill_mod,
        mean_implied_corr_raw=mean_raw,
        mean_implied_corr_net_spread=mean_net,
        mean_model_corr_abs=mean_mod_c,
        n_implied_corr_valid=len(net_rhos),
        mean_abs_implied_corr_net_spread=mean_abs_net,
    )


def build_three_way_benchmark(
    result: ReplayResult | None = None,
    dataset: ReplayDataset | None = None,
    *,
    probe_quotes_dir: str | Path | None = None,
    probe_rows: Sequence[dict[str, Any]] | None = None,
    baseline_flat_margin_bps: float | None = None,
) -> ThreeWayBenchmarkReport:
    """Compare Baseline (naive product + flat margin) vs. Improved Copula vs. Live Market Quotes.

    Unifies real confirmed `RFQ_TRADE` clearing fills (from `result` + `dataset`) with competing
    MM quotes from `probe_quotes` (from Parquet or in-memory rows), recovers market-implied
    correlations, computes implied fill rates, and attributes the remaining gap to live quotes.
    """
    margin_bps = (
        float(baseline_flat_margin_bps)
        if baseline_flat_margin_bps is not None
        else (result.config.backtest.baseline_flat_margin_bps if result is not None else 150.0)
    )
    flat_margin = margin_bps / 10_000.0
    raw_items: list[tuple[MarketQuoteObservation, tuple[float, ...]]] = []

    # 1. Extract confirmed RFQ_TRADE observations from ReplayResult
    if result is not None and dataset is not None:
        for rec in result.records:
            tr = dataset.rfq_trades_map.get(rec.rfq.rfq_id)
            bd = rec.decision.breakdown
            if tr is None or bd is None or tr.blended_price_e6 <= 0:
                continue
            mkt_p = e6_to_float(tr.blended_price_e6)
            ind_p = bd.independent_prob
            base_q = (
                min(0.90909, ind_p + flat_margin)
                if rec.rfq.direction == "BUY"
                else max(0.001, ind_p - flat_margin)
            )
            obs = MarketQuoteObservation(
                obs_id=rec.rfq.rfq_id,
                source="rfq_trade",
                direction=rec.rfq.direction,
                category_bucket=rec.category_bucket,
                dependence_class=rec.dependence_class,
                n_legs=len(rec.rfq.leg_position_ids),
                naive_indep_prob=ind_p,
                baseline_quote_price=base_q,
                copula_fair_prob=bd.copula_fair_prob,
                model_quote_price=bd.final_quote_price,
                market_price=mkt_p,
                model_max_abs_corr=bd.max_abs_corr,
                corr_uncertainty_charge=bd.corr_uncertainty_charge,
                leg_liquidity_charge=bd.leg_liquidity_charge,
                adverse_selection_charge=bd.adverse_selection_charge,
                base_margin_and_lockup=bd.base_margin + bd.capital_lockup_charge,
                inventory_adj=bd.inventory_widen
                + (bd.inventory_skew if rec.rfq.direction == "BUY" else -bd.inventory_skew),
                has_waterfall_breakdown=True,
            )
            raw_items.append((obs, bd.leg_probs))

    # 2. Extract competing MM quotes from `probe_quotes` Parquet table or rows
    p_rows: list[dict[str, Any]] = []
    if probe_rows is not None:
        p_rows.extend(probe_rows)
    elif probe_quotes_dir is not None:
        pq_tbl = load_parquet_table(probe_quotes_dir, "probe_quotes")
        if pq_tbl.num_rows > 0:
            p_rows.extend(pq_tbl.to_pylist())

    for row in p_rows:
        if str(row.get("status") or "").upper() != "QUOTED":
            continue
        mm_e6 = int(row.get("mm_blended_price_e6") or 0)
        if mm_e6 <= 0:
            continue
        mkt_p = e6_to_float(mm_e6)
        direction = "BUY" if str(row.get("direction") or "BUY").upper() == "BUY" else "SELL"
        ind_p = float(row.get("naive_indep_prob") or 0.0)
        cop_p = float(row.get("copula_fair_prob") or ind_p)
        mod_q = float(row.get("model_quote_price") or cop_p)
        if not (0.0 < ind_p < 1.0 and 0.0 < mkt_p < 1.0):
            continue
        base_q = (
            min(0.90909, ind_p + flat_margin)
            if direction == "BUY"
            else max(0.001, ind_p - flat_margin)
        )
        raw_leg_ps = row.get("leg_probs_json") or "[]"
        try:
            leg_ps = tuple(
                float(x)
                for x in (json.loads(raw_leg_ps) if isinstance(raw_leg_ps, str) else raw_leg_ps)
            )
        except (TypeError, ValueError, json.JSONDecodeError):
            leg_ps = ()
        has_wf = bool(row.get("has_waterfall_breakdown", False))
        signed_widen = (mod_q - cop_p) if direction == "BUY" else (cop_p - mod_q)
        obs = MarketQuoteObservation(
            obs_id=str(row.get("probe_id") or row.get("rfq_id") or ""),
            source="probe_quotes",
            direction=direction,
            category_bucket=str(row.get("category_bucket") or "other"),
            dependence_class=str(row.get("dependence_class") or "cross_event_independent"),
            n_legs=int(row.get("n_legs") or len(leg_ps) or 2),
            naive_indep_prob=ind_p,
            baseline_quote_price=base_q,
            copula_fair_prob=cop_p,
            model_quote_price=mod_q,
            market_price=mkt_p,
            model_max_abs_corr=float(row.get("model_max_abs_corr") or 0.0),
            implied_corr_raw=row.get("implied_corr_rho"),
            corr_uncertainty_charge=float(row.get("corr_uncertainty_charge") or 0.0)
            if has_wf
            else 0.0,
            leg_liquidity_charge=float(row.get("leg_liquidity_charge") or 0.0) if has_wf else 0.0,
            adverse_selection_charge=float(row.get("adverse_selection_charge") or 0.0)
            if has_wf
            else 0.0,
            base_margin_and_lockup=float(row.get("base_margin_and_lockup") or 0.0)
            if has_wf
            else 0.0,
            inventory_adj=float(row.get("inventory_adj") or 0.0) if has_wf else 0.0,
            unattributed_widen=0.0 if has_wf else signed_widen,
            has_waterfall_breakdown=has_wf,
        )
        raw_items.append((obs, leg_ps))

    # 3. Calibrate empirical competitor spread from uncorrelated combos to separate spread vs correlation
    uncorr_spreads: list[float] = []
    for obs, _ in raw_items:
        if obs.dependence_class == "cross_event_independent":
            sp = (
                obs.market_price - obs.naive_indep_prob
                if obs.direction == "BUY"
                else obs.naive_indep_prob - obs.market_price
            )
            uncorr_spreads.append(sp)
    est_mm_spread = (
        float(np.clip(np.median(uncorr_spreads), 0.0, 0.06)) if uncorr_spreads else 0.015
    )

    # 4. Recover raw & net-of-spread implied correlation rho for every observation
    observations: list[MarketQuoteObservation] = []
    for obs, leg_ps in raw_items:
        if len(leg_ps) >= 2:
            if obs.implied_corr_raw is None:
                obs.implied_corr_raw = recover_implied_correlation(leg_ps, obs.market_price)
            net_fair_est = (
                obs.market_price - est_mm_spread
                if obs.direction == "BUY"
                else obs.market_price + est_mm_spread
            )
            if 1e-4 < net_fair_est < 1.0 - 1e-4:
                obs.implied_corr_net_spread = recover_implied_correlation(leg_ps, net_fair_est)
        observations.append(obs)

    # 5. Stratified benchmark segments
    seg_groups: list[tuple[str, list[MarketQuoteObservation]]] = [
        ("overall", observations),
        (
            "correlated_all",
            [o for o in observations if o.dependence_class != "cross_event_independent"],
        ),
        ("same_event", [o for o in observations if o.dependence_class == "same_event"]),
        ("shared_theme", [o for o in observations if o.dependence_class == "shared_theme"]),
        (
            "uncorrelated",
            [o for o in observations if o.dependence_class == "cross_event_independent"],
        ),
        ("source:rfq_trade", [o for o in observations if o.source == "rfq_trade"]),
        ("source:probe_quotes", [o for o in observations if o.source == "probe_quotes"]),
    ]
    cats = sorted({o.category_bucket for o in observations})
    for c in cats:
        seg_groups.append((f"category:{c}", [o for o in observations if o.category_bucket == c]))

    segments = [_summarize_benchmark_segment(name, grp) for name, grp in seg_groups if grp]

    # 6. Gap decomposition explaining what accounts for (our_quote - best_market_quote)
    # Per-term waterfall charges are averaged strictly over observations carrying a genuine
    # `PricingBreakdown` (`has_waterfall_breakdown=True`) so Parquet `probe_quotes` rows lacking
    # term-level columns NEVER dilute correlation/liquidity terms or inflate `base_margin_and_lockup`.
    gap_decomp: dict[str, float] = {}
    if observations:
        total_gap_c = float(
            np.mean(
                [
                    _signed_gap_to_market(o.direction, o.model_quote_price, o.market_price) * 100.0
                    for o in observations
                ]
            )
        )
        fair_gap_c = float(
            np.mean(
                [
                    _signed_gap_to_market(o.direction, o.copula_fair_prob, o.market_price) * 100.0
                    for o in observations
                ]
            )
        )
        wf_obs = [o for o in observations if o.has_waterfall_breakdown]
        no_wf_obs = [o for o in observations if not o.has_waterfall_breakdown]
        gap_decomp = {
            "total_model_minus_market_cents": total_gap_c,
            "copula_fair_minus_market_cents": fair_gap_c,
            "total_model_widen_cents": total_gap_c - fair_gap_c,
        }
        if wf_obs:
            gap_decomp["corr_uncertainty_charge_cents"] = float(
                np.mean([o.corr_uncertainty_charge * 100.0 for o in wf_obs])
            )
            gap_decomp["leg_liquidity_charge_cents"] = float(
                np.mean([o.leg_liquidity_charge * 100.0 for o in wf_obs])
            )
            gap_decomp["adverse_selection_charge_cents"] = float(
                np.mean([o.adverse_selection_charge * 100.0 for o in wf_obs])
            )
            gap_decomp["base_margin_and_lockup_cents"] = float(
                np.mean([o.base_margin_and_lockup * 100.0 for o in wf_obs])
            )
            gap_decomp["inventory_adj_cents"] = float(
                np.mean([o.inventory_adj * 100.0 for o in wf_obs])
            )
        if no_wf_obs:
            gap_decomp["probe_unattributed_widen_cents"] = float(
                np.mean([o.unattributed_widen * 100.0 for o in no_wf_obs])
            )
        gap_decomp["waterfall_breakdown_coverage_pct"] = 100.0 * len(wf_obs) / len(observations)
        gap_decomp["estimated_competitor_uncorr_spread_cents"] = est_mm_spread * 100.0

    return ThreeWayBenchmarkReport(
        n_total_obs=len(observations),
        n_rfq_trade_obs=sum(1 for o in observations if o.source == "rfq_trade"),
        n_probe_quote_obs=sum(1 for o in observations if o.source == "probe_quotes"),
        baseline_flat_margin_bps=margin_bps,
        estimated_uncorr_mm_spread_cents=est_mm_spread * 100.0,
        segments=segments,
        gap_decomposition_cents=gap_decomp,
        observations=observations,
    )


def format_report_markdown(report: BacktestReport) -> str:
    """Render a clean executive Markdown summary of BacktestReport."""
    lines = [
        "# Backtest Report (`poly-rfq-maker`, $50,000 Capital)",
        "",
        "## 1. RFQ Funnel & Execution Rates",
        "| Metric | Value |",
        "|---|---:|",
        f"| RFQs Received | {report.rfqs_received:,} |",
        f"| RFQs Quoted | {report.rfqs_quoted:,} ({report.quote_rate * 100:.1f}%) |",
        f"| RFQs Rejected Locally | {report.rfqs_rejected:,} |",
        f"| Missed 400ms Deadline | {report.rfqs_missed_deadline:,} ({report.deadline_miss_rate * 100:.2f}%) |",
        f"| Expired / Outbid | {report.rfqs_expired:,} |",
        f"| Declined (Last Look) | {report.rfqs_declined_last_look:,} ({report.last_look_decline_rate * 100:.2f}%) |",
        f"| Executed Fills | {report.rfqs_executed:,} (of quoted: {report.exec_rate_of_quoted * 100:.1f}%, overall: {report.exec_rate_overall * 100:.1f}%) |",
        f"| Winner's Curse Flag Rate | {report.winners_curse_rate * 100:.1f}% |",
        "",
        "## 2. P&L, Excursions & Correlated Risk",
        "| Metric | Value |",
        "|---|---:|",
        f"| Expected P&L (sum edge) | ${report.expected_pnl_usd:,.2f} (95% CI: [${report.expected_pnl_ci95[0]:,.2f}, ${report.expected_pnl_ci95[1]:,.2f}]) |",
        f"| Realized Settlement P&L | ${report.realized_pnl_usd:,.2f} |",
        f"| Unrealized MTM P&L (open) | ${report.unrealized_mtm_pnl_usd:,.2f} ({report.open_positions_at_end} open) |",
        f"| Total MTM P&L | ${report.total_mtm_pnl_usd:,.2f} (95% CI: [${report.total_pnl_ci95[0]:,.2f}, ${report.total_pnl_ci95[1]:,.2f}]) |",
        f"| Residual (Total - Expected) | ${report.pnl_residual_usd:,.2f} (95% CI: [${report.residual_ci95[0]:,.2f}, ${report.residual_ci95[1]:,.2f}]) |",
        f"| Return on $50k / Avg Locked | {report.return_on_50k_pct:+.2f}% / {report.return_on_avg_locked_capital_pct:+.2f}% |",
        f"| Period Sharpe Ratio (MTM) | {report.sharpe_ratio:.2f} |",
        f"| Max Downswing (MTM / Realized) | -${report.max_downswing_mtm_usd:,.2f} (-{report.max_downswing_mtm_pct:.2f}%) / -${report.max_downswing_realized_usd:,.2f} (-{report.max_downswing_realized_pct:.2f}%) |",
        f"| Max Upswing (MTM / Realized) | +${report.max_upswing_mtm_usd:,.2f} (+{report.max_upswing_mtm_pct:.2f}%) / +${report.max_upswing_realized_usd:,.2f} (+{report.max_upswing_realized_pct:.2f}%) |",
        f"| Peak Locked Collateral / Min Free Cash | ${report.peak_locked_collateral_usd:,.2f} / ${report.min_free_cash_usd:,.2f} |",
        f"| Peak Correlated VaR99 / CVaR99 | ${report.peak_var99_usd:,.2f} / ${report.peak_cvar99_usd:,.2f} |",
        f"| Releasable Collateral Return | ${report.collateral_return_releasable_usd:,.2f} |",
    ]
    if report.reject_reasons:
        lines.extend(
            [
                "",
                "### Local Reject Reasons",
                "| Reason | Count |",
                "|---|---:|",
            ]
        )
        for reason, cnt in report.reject_reasons.items():
            lines.append(f"| {reason} | {cnt:,} |")

    lines.extend(
        [
            "",
            "## 3. Breakdown by Market Category",
            "| Category | Recv | Quoted | Exec | Quote% | Exec/Q% | Exp PnL | Total PnL |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for g in report.by_category:
        lines.append(
            f"| {g.group} | {g.received} | {g.quoted} | {g.executed} | "
            f"{g.quote_rate * 100:.1f}% | {g.exec_rate_of_quoted * 100:.1f}% | "
            f"${g.expected_pnl_usd:,.2f} | ${g.total_pnl_usd:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Breakdown by Combo Size",
            "| Size | Recv | Quoted | Exec | Quote% | Exec/Q% | Exp PnL | Total PnL |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for g in report.by_combo_size:
        lines.append(
            f"| {g.group} | {g.received} | {g.quoted} | {g.executed} | "
            f"{g.quote_rate * 100:.1f}% | {g.exec_rate_of_quoted * 100:.1f}% | "
            f"${g.expected_pnl_usd:,.2f} | ${g.total_pnl_usd:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Breakdown by Dependence Class & Direction",
            "| Segment | Recv | Quoted | Exec | Quote% | Exec/Q% | Exp PnL | Total PnL |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for g in report.by_dependence_class + report.by_direction:
        lines.append(
            f"| {g.group} | {g.received} | {g.quoted} | {g.executed} | "
            f"{g.quote_rate * 100:.1f}% | {g.exec_rate_of_quoted * 100:.1f}% | "
            f"${g.expected_pnl_usd:,.2f} | ${g.total_pnl_usd:,.2f} |"
        )

    if report.top_5_leg_exposures:
        lines.extend(
            [
                "",
                "### Top 5 Open Leg Exposures (End of Window)",
                "| Leg Position ID | Exposure (USD) |",
                "|---|---:|",
            ]
        )
        for pid, exp_usd in report.top_5_leg_exposures.items():
            lines.append(f"| {pid} | ${exp_usd:,.2f} |")

    if report.correlation_sweep:
        lines.extend(
            [
                "",
                "## 6. Correlation & Tail-Dependence Sensitivity Sweep",
                "| Scenario | Quoted | Exec | Exp PnL | Total PnL | Residual | Max DD | Peak VaR99 | WC% |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s in report.correlation_sweep:
            lines.append(
                f"| {s.label} | {s.quoted} | {s.executed} | ${s.expected_pnl_usd:,.2f} | "
                f"${s.total_mtm_pnl_usd:,.2f} | ${s.pnl_residual_usd:,.2f} | "
                f"-${s.max_downswing_mtm_usd:,.2f} | ${s.peak_var99_usd:,.2f} | {s.winners_curse_rate * 100:.1f}% |"
            )

    if report.latency_sweep:
        lines.extend(
            [
                "",
                "## 7. Latency Stress Sweep",
                "| Scenario | Quoted | Exec | Exp PnL | Total PnL | Max DD |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for s in report.latency_sweep:
            lines.append(
                f"| {s.label} | {s.quoted} | {s.executed} | ${s.expected_pnl_usd:,.2f} | "
                f"${s.total_mtm_pnl_usd:,.2f} | -${s.max_downswing_mtm_usd:,.2f} |"
            )

    if report.regional_latency_sweep:
        lines.extend(
            [
                "",
                "## 8. Regional Deployment Latency Sweep (vs. AWS eu-west-2)",
                "| Region | RTT (ms) | P50/P95 Resp (ms) | Miss% | Stale Rej | Exec | Exec/Q% | Total PnL | Max DD |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in report.regional_latency_sweep:
            lines.append(
                f"| {r.label} | {r.network_rtt_ms:.0f} | {r.p50_response_ms:.0f} / {r.p95_response_ms:.0f} | "
                f"{r.deadline_miss_rate * 100:.1f}% | {r.stale_rejects} | {r.executed} | "
                f"{r.exec_rate_of_quoted * 100:.1f}% | ${r.total_mtm_pnl_usd:,.2f} | -${r.max_downswing_mtm_usd:,.2f} |"
            )

    if report.three_way_benchmark and report.three_way_benchmark.n_total_obs > 0:
        bm = report.three_way_benchmark
        lines.extend(
            [
                "",
                f"## 9. Three-Way Market Benchmark (Baseline vs. Improved Copula vs. Live Market, n={bm.n_total_obs})",
                "| Segment | n | Naive MAE (¢) | Copula MAE (¢) | Δ MAE | Mkt−Indep (¢) | Model Gap (¢) | Imp Fill (Base / Mod) | Implied ρ / |ρ| (Net) | Model |ρ| |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for seg in bm.segments:
            if (
                seg.mean_implied_corr_net_spread is not None
                and seg.mean_abs_implied_corr_net_spread is not None
            ):
                rho_str = f"{seg.mean_implied_corr_net_spread:+.2f} / {seg.mean_abs_implied_corr_net_spread:.2f}"
            elif seg.mean_implied_corr_net_spread is not None:
                rho_str = f"{seg.mean_implied_corr_net_spread:+.2f}"
            else:
                rho_str = "n/a"
            lines.append(
                f"| {seg.segment} | {seg.n_obs} | {seg.naive_mae_cents:.2f} | {seg.copula_fair_mae_cents:.2f} | "
                f"{-seg.mae_improvement_vs_naive_pct:+.1f}% | {seg.mean_market_minus_indep_cents:+.2f} | "
                f"{seg.mean_model_gap_to_market_cents:+.2f} | "
                f"{seg.implied_fill_rate_baseline * 100:.0f}% / {seg.implied_fill_rate_model * 100:.0f}% | "
                f"{rho_str} | {seg.mean_model_corr_abs:.2f} |"
            )

    return "\n".join(lines) + "\n"
