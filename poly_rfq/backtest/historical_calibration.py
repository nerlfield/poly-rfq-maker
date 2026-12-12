"""Strictly causal calibration & backtesting on official Polymarket 1m candles + Gamma settlements.

Evaluates multiple dependence/copula models against real realized Polymarket binary / 0.5 / LFMP
joint combo payouts using proper scoring rules (Joint Brier Score, Joint Log-Loss, Calibration
Bias, and event-clustered block-bootstrap 95% confidence intervals) with zero lookahead.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from poly_rfq.config import AppConfig
from poly_rfq.pricing.correlation import (
    CorrelationEstimator,
    copula_joint_probability,
)
from poly_rfq.types import LegMeta, Settlement

EPS_LOGLOSS = 1e-6


@dataclass(slots=True)
class ModelScoreSummary:
    model_name: str
    n_combos: int
    mean_pred_prob: float
    mean_realized_payout: float
    calibration_bias: float  # mean(realized - pred)
    brier_score: float
    brier_skill_vs_naive: float
    log_loss: float
    delta_log_loss_vs_naive: float  # negative = better than naive
    delta_log_loss_ci95_low: float
    delta_log_loss_ci95_high: float
    delta_brier_ci95_low: float
    delta_brier_ci95_high: float
    mean_model_abs_rho: float
    mean_empirical_abs_rho: float
    mean_n_eff: float


@dataclass(slots=True)
class SegmentCalibrationRow:
    segment: str
    n_combos: int
    realized_win_rate: float
    naive_mean_pred: float
    copula_mean_pred: float
    naive_brier: float
    copula_brier: float
    brier_reduction_pct: float
    naive_log_loss: float
    copula_log_loss: float
    log_loss_reduction_pct: float
    mean_prior_rho: float
    mean_emp_rho: float
    mean_model_rho: float
    mean_n_eff: float
    realized_pair_corr: float | None = None


@dataclass(slots=True)
class HyperparamGridPoint:
    bar_interval_s: int
    shrinkage_n0: float
    brier_score: float
    log_loss: float
    brier_skill_vs_naive: float
    mean_n_eff: float


@dataclass(slots=True)
class ComboEvalPrediction:
    rfq_id: str
    condition_id: str
    eval_ts_s: int
    resolved_ts_s: int
    event_cluster: str
    category_bucket: str
    dependence_class: str
    n_legs: int
    leg_probs: list[float]
    leg_outcomes: list[float]
    realized_payout_yes: float
    pred_prob: float
    naive_prob: float
    mean_prior_rho: float
    mean_emp_rho: float
    mean_model_rho: float
    mean_abs_model_rho: float
    mean_abs_emp_rho: float
    mean_n_eff: float


@dataclass(slots=True)
class HistoricalCalibrationReport:
    n_legs: int
    n_bars_1m: int
    n_combos: int
    n_unique_events: int
    models: list[ModelScoreSummary] = field(default_factory=list)
    by_dependence: list[SegmentCalibrationRow] = field(default_factory=list)
    by_category: list[SegmentCalibrationRow] = field(default_factory=list)
    hyperparam_grid: list[HyperparamGridPoint] = field(default_factory=list)
    predictions_default: list[ComboEvalPrediction] = field(default_factory=list)
    bar_resolution_min: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "bar_resolution_min": self.bar_resolution_min,
            "n_legs": self.n_legs,
            "n_bars_1m": self.n_bars_1m,
            "n_combos": self.n_combos,
            "n_unique_events": self.n_unique_events,
            "models": [asdict(m) for m in self.models],
            "by_dependence": [asdict(s) for s in self.by_dependence],
            "by_category": [asdict(s) for s in self.by_category],
            "hyperparam_grid": [asdict(g) for g in self.hyperparam_grid],
        }


def _brier(pred: float, y: float) -> float:
    return (pred - y) ** 2


def _log_loss(pred: float, y: float) -> float:
    p = min(1.0 - EPS_LOGLOSS, max(EPS_LOGLOSS, pred))
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def _offdiag_stats(mat: np.ndarray) -> tuple[float, float]:
    k = mat.shape[0]
    if k < 2:
        return 0.0, 0.0
    vals = [float(mat[i, j]) for i in range(k) for j in range(i + 1, k)]
    return float(np.mean(vals)), float(np.mean([abs(v) for v in vals]))


def _combo_category_bucket(metas: list[LegMeta]) -> str:
    cats = {m.category for m in metas}
    if len(cats) == 1:
        return next(iter(cats))
    return "mixed_cross_category"


def _cluster_bootstrap_diff_ci(
    diffs_by_cluster: dict[str, list[float]],
    *,
    n_resamples: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Event-clustered bootstrap 95% CI on mean score difference (accounts for shared-event correlation)."""
    clusters = list(diffs_by_cluster.values())
    if not clusters:
        return 0.0, 0.0
    if len(clusters) == 1:
        m = float(np.mean(clusters[0]))
        return m, m
    rng = np.random.default_rng(seed)
    c_sums = np.array([sum(c) for c in clusters], dtype=np.float64)
    c_lens = np.array([len(c) for c in clusters], dtype=np.float64)
    n_c = len(clusters)
    means = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n_c, size=n_c)
        means[b] = float(c_sums[idx].sum() / max(1.0, c_lens[idx].sum()))
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def evaluate_model_causally(
    cfg: AppConfig,
    leg_metas: dict[str, LegMeta],
    bars_by_leg: dict[str, list[tuple[int, float]]],
    combos: list[dict[str, Any]],
) -> list[ComboEvalPrediction]:
    """Run a single strictly causal chronological pass over official 1m bars, settlements, and combos.

    Uses O(n_legs) forward pointers instead of pushing millions of bars onto a global heap,
    keeping peak memory O(1) while strictly guaranteeing:
      - Every bar fed into `CorrelationEstimator` has `bar_ts_s <= eval_ts_s`.
      - Every settlement fed into `RecurrentEventCorrelationTracker` has `resolved_ts_s <= eval_ts_s`.
    """
    corr = CorrelationEstimator(cfg.correlation, cfg.pricing)
    latest_prob: dict[str, float] = {}

    ordered_combos = sorted(combos, key=lambda c: (int(c["eval_ts_s"]), str(c["rfq_id"])))
    # Pre-sort unique settlements chronologically for causal pointer advance
    seen_conds: set[str] = set()
    ordered_settlements: list[dict[str, Any]] = []
    for c in ordered_combos:
        cid = str(c["condition_id"])
        if cid not in seen_conds:
            seen_conds.add(cid)
            ordered_settlements.append(c)
    ordered_settlements.sort(key=lambda c: (int(c["resolved_ts_s"]), str(c["condition_id"])))

    bar_cursors: dict[str, int] = defaultdict(int)
    settle_idx = 0
    n_settle = len(ordered_settlements)
    preds: list[ComboEvalPrediction] = []
    eps = cfg.pricing.prob_clip_eps

    for payload in ordered_combos:
        ts_s = int(payload["eval_ts_s"])
        ts_ns = ts_s * 1_000_000_000

        # 1. Causally advance settlements resolved strictly <= ts_s
        while (
            settle_idx < n_settle and int(ordered_settlements[settle_idx]["resolved_ts_s"]) <= ts_s
        ):
            sc = ordered_settlements[settle_idx]
            settle_idx += 1
            s_pids = [str(pid) for pid in sc["leg_ids"]]
            s_outs = [float(sc["leg_outcomes"].get(pid, 0.0)) for pid in s_pids]
            r_ts = int(sc["resolved_ts_s"])
            st = Settlement(
                condition_id=str(sc["condition_id"]),
                rfq_id=str(sc["rfq_id"]),
                leg_position_ids=tuple(s_pids),
                leg_outcomes=tuple(s_outs),
                payout_yes=float(sc["payout_yes"]),
                payout_no=float(sc["payout_no"]),
                settlement_mode=str(sc.get("settlement_mode") or "BINARY"),
                resolved_at_ms=r_ts * 1000,
                recv_ts_ns=r_ts * 1_000_000_000,
            )
            corr.record_settlement(st, leg_metas)

        # 2. Causally advance ONLY this combo's leg bars up to <= ts_s (exact O(1) extra memory!)
        leg_ids = [str(pid) for pid in payload["leg_ids"]]
        for pid in leg_ids:
            seq = bars_by_leg.get(pid)
            if not seq:
                continue
            cur = bar_cursors[pid]
            n_seq = len(seq)
            while cur < n_seq and seq[cur][0] <= ts_s:
                b_ts, b_mid = seq[cur]
                if math.isfinite(b_mid) and 0.0 < b_mid < 1.0:
                    latest_prob[pid] = b_mid
                    corr.update_leg_price(pid, b_mid, b_ts * 1_000_000_000)
                cur += 1
            bar_cursors[pid] = cur

        # 3. Evaluate strictly causal joint probability at ts_s
        metas = [leg_metas[pid] for pid in leg_ids if pid in leg_metas]
        if len(metas) != len(leg_ids):
            continue
        probs = [latest_prob.get(pid) for pid in leg_ids]
        if any(p is None for p in probs):
            continue
        p_vec = [min(1.0 - eps, max(eps, float(p))) for p in probs if p is not None]
        naive_p = float(np.prod(p_vec))

        est = corr.estimate_matrix(metas, now_ns=ts_ns)
        if est.has_mutually_exclusive_legs:
            pred_p = 0.0
        elif est.has_duplicate_legs:
            pred_p = float(min(p_vec))
        else:
            pred_p = copula_joint_probability(
                p_vec,
                est.corr_matrix,
                copula_family=cfg.correlation.copula_family,
                student_t_df=cfg.correlation.student_t_df,
                sobol_samples=cfg.correlation.sobol_samples,
                sobol_seed=cfg.correlation.sobol_seed,
            )

        mean_prior, _ = _offdiag_stats(est.prior_matrix)
        mean_emp, mean_abs_emp = _offdiag_stats(est.empirical_matrix)
        mean_mod, mean_abs_mod = _offdiag_stats(est.corr_matrix)
        mean_neff, _ = _offdiag_stats(est.n_eff_matrix)
        outcomes = [float(payload["leg_outcomes"].get(pid, 0.0)) for pid in leg_ids]
        ev_cluster = (
            metas[0].event_id
            if est.dependence_class == "same_event"
            else "|".join(sorted({m.event_id for m in metas}))
        )

        preds.append(
            ComboEvalPrediction(
                rfq_id=str(payload["rfq_id"]),
                condition_id=str(payload["condition_id"]),
                eval_ts_s=ts_s,
                resolved_ts_s=int(payload["resolved_ts_s"]),
                event_cluster=ev_cluster,
                category_bucket=_combo_category_bucket(metas),
                dependence_class=est.dependence_class,
                n_legs=len(metas),
                leg_probs=p_vec,
                leg_outcomes=outcomes,
                realized_payout_yes=float(payload["payout_yes"]),
                pred_prob=float(pred_p),
                naive_prob=naive_p,
                mean_prior_rho=mean_prior,
                mean_emp_rho=mean_emp,
                mean_model_rho=mean_mod,
                mean_abs_model_rho=mean_abs_mod,
                mean_abs_emp_rho=mean_abs_emp,
                mean_n_eff=mean_neff,
            )
        )

    return preds


def _summarize_model(
    name: str,
    preds: list[ComboEvalPrediction],
    naive_preds: list[ComboEvalPrediction],
) -> ModelScoreSummary:
    n = len(preds)
    if n == 0:
        return ModelScoreSummary(
            model_name=name,
            n_combos=0,
            mean_pred_prob=0.0,
            mean_realized_payout=0.0,
            calibration_bias=0.0,
            brier_score=0.0,
            brier_skill_vs_naive=0.0,
            log_loss=0.0,
            delta_log_loss_vs_naive=0.0,
            delta_log_loss_ci95_low=0.0,
            delta_log_loss_ci95_high=0.0,
            delta_brier_ci95_low=0.0,
            delta_brier_ci95_high=0.0,
            mean_model_abs_rho=0.0,
            mean_empirical_abs_rho=0.0,
            mean_n_eff=0.0,
        )

    naive_by_id = {p.rfq_id: p for p in naive_preds}
    briers: list[float] = []
    naive_briers: list[float] = []
    lls: list[float] = []
    naive_lls: list[float] = []
    ll_diffs_by_cluster: dict[str, list[float]] = defaultdict(list)
    br_diffs_by_cluster: dict[str, list[float]] = defaultdict(list)

    for p in preds:
        np_ref = naive_by_id.get(p.rfq_id, p)
        b_m = _brier(p.pred_prob, p.realized_payout_yes)
        b_n = _brier(np_ref.naive_prob, p.realized_payout_yes)
        l_m = _log_loss(p.pred_prob, p.realized_payout_yes)
        l_n = _log_loss(np_ref.naive_prob, p.realized_payout_yes)
        briers.append(b_m)
        naive_briers.append(b_n)
        lls.append(l_m)
        naive_lls.append(l_n)
        ll_diffs_by_cluster[p.event_cluster].append(l_m - l_n)
        br_diffs_by_cluster[p.event_cluster].append(b_m - b_n)

    mean_b = float(np.mean(briers))
    mean_nb = float(np.mean(naive_briers))
    mean_ll = float(np.mean(lls))
    mean_nll = float(np.mean(naive_lls))
    bss = (1.0 - mean_b / mean_nb) if mean_nb > 1e-12 else 0.0
    ll_lo, ll_hi = _cluster_bootstrap_diff_ci(ll_diffs_by_cluster)
    br_lo, br_hi = _cluster_bootstrap_diff_ci(br_diffs_by_cluster)
    mean_pred = float(np.mean([p.pred_prob for p in preds]))
    mean_real = float(np.mean([p.realized_payout_yes for p in preds]))

    return ModelScoreSummary(
        model_name=name,
        n_combos=n,
        mean_pred_prob=mean_pred,
        mean_realized_payout=mean_real,
        calibration_bias=mean_real - mean_pred,
        brier_score=mean_b,
        brier_skill_vs_naive=bss,
        log_loss=mean_ll,
        delta_log_loss_vs_naive=mean_ll - mean_nll,
        delta_log_loss_ci95_low=ll_lo,
        delta_log_loss_ci95_high=ll_hi,
        delta_brier_ci95_low=br_lo,
        delta_brier_ci95_high=br_hi,
        mean_model_abs_rho=float(np.mean([p.mean_abs_model_rho for p in preds])),
        mean_empirical_abs_rho=float(np.mean([p.mean_abs_emp_rho for p in preds])),
        mean_n_eff=float(np.mean([p.mean_n_eff for p in preds])),
    )


def _summarize_segments(
    preds: list[ComboEvalPrediction],
    key_fn: Any,
) -> list[SegmentCalibrationRow]:
    groups: dict[str, list[ComboEvalPrediction]] = defaultdict(list)
    for p in preds:
        groups[str(key_fn(p))].append(p)

    rows: list[SegmentCalibrationRow] = []
    for seg in sorted(groups.keys()):
        items = groups[seg]
        nb = float(np.mean([_brier(p.naive_prob, p.realized_payout_yes) for p in items]))
        cb = float(np.mean([_brier(p.pred_prob, p.realized_payout_yes) for p in items]))
        nll = float(np.mean([_log_loss(p.naive_prob, p.realized_payout_yes) for p in items]))
        cll = float(np.mean([_log_loss(p.pred_prob, p.realized_payout_yes) for p in items]))

        # Realized pairwise outcome correlation on 2-leg standardized residuals (x_i - p_i)
        xs: list[float] = []
        ys: list[float] = []
        for p in items:
            if len(p.leg_outcomes) >= 2 and len(p.leg_probs) >= 2:
                xs.append(p.leg_outcomes[0] - p.leg_probs[0])
                ys.append(p.leg_outcomes[1] - p.leg_probs[1])
        real_corr: float | None = None
        if len(xs) >= 8:
            sx = float(np.std(xs))
            sy = float(np.std(ys))
            if sx > 1e-6 and sy > 1e-6:
                real_corr = float(np.corrcoef(xs, ys)[0, 1])

        rows.append(
            SegmentCalibrationRow(
                segment=seg,
                n_combos=len(items),
                realized_win_rate=float(np.mean([p.realized_payout_yes for p in items])),
                naive_mean_pred=float(np.mean([p.naive_prob for p in items])),
                copula_mean_pred=float(np.mean([p.pred_prob for p in items])),
                naive_brier=nb,
                copula_brier=cb,
                brier_reduction_pct=((nb - cb) / nb * 100.0) if nb > 1e-12 else 0.0,
                naive_log_loss=nll,
                copula_log_loss=cll,
                log_loss_reduction_pct=((nll - cll) / nll * 100.0) if nll > 1e-12 else 0.0,
                mean_prior_rho=float(np.mean([p.mean_prior_rho for p in items])),
                mean_emp_rho=float(np.mean([p.mean_emp_rho for p in items])),
                mean_model_rho=float(np.mean([p.mean_model_rho for p in items])),
                mean_n_eff=float(np.mean([p.mean_n_eff for p in items])),
                realized_pair_corr=real_corr,
            )
        )
    return rows


def run_historical_1m_calibration(
    base_cfg: AppConfig,
    leg_metas: dict[str, LegMeta],
    bars_by_leg: dict[str, list[tuple[int, float]]],
    combos: list[dict[str, Any]],
    *,
    run_grid_sweep: bool = True,
    bar_resolution_min: int = 1,
    grid_bar_intervals: tuple[int, ...] | None = None,
) -> HistoricalCalibrationReport:
    """Compare 5 causal correlation models & bar/shrinkage grid on real CLOB candles + Gamma settlements."""
    model_specs: list[tuple[str, dict[str, Any]]] = [
        ("Naive Independent (prod p_i)", {"mode": "independent", "copula_family": "gaussian"}),
        ("Layer A Structural Prior Only", {"mode": "prior_only", "copula_family": "gaussian"}),
        (
            f"Layer B Causal {bar_resolution_min}m Empirical Only",
            {"mode": "shrinkage", "shrinkage_n0": 1e-6, "copula_family": "gaussian"},
        ),
        (
            "3-Layer Shrinkage Copula (Gaussian)",
            {"mode": "shrinkage", "copula_family": "gaussian"},
        ),
        (
            "3-Layer Shrinkage Copula (Student-t df=5)",
            {"mode": "shrinkage", "copula_family": "student_t", "student_t_df": 5.0},
        ),
    ]

    preds_by_name: dict[str, list[ComboEvalPrediction]] = {}
    for label, overrides in model_specs:
        cfg = copy.deepcopy(base_cfg)
        for k, v in overrides.items():
            setattr(cfg.correlation, k, v)
        preds_by_name[label] = evaluate_model_causally(cfg, leg_metas, bars_by_leg, combos)

    naive_preds = preds_by_name["Naive Independent (prod p_i)"]
    default_preds = preds_by_name["3-Layer Shrinkage Copula (Gaussian)"]

    models_summary = [
        _summarize_model(label, preds_by_name[label], naive_preds) for label, _ in model_specs
    ]

    intervals = (
        grid_bar_intervals
        if grid_bar_intervals is not None
        else ((300, 900, 1800) if bar_resolution_min >= 5 else (60, 300, 900))
    )

    grid_points: list[HyperparamGridPoint] = []
    if run_grid_sweep and naive_preds:
        naive_brier = float(
            np.mean([_brier(p.naive_prob, p.realized_payout_yes) for p in naive_preds])
        )
        for bar_s in intervals:
            for n0 in (6.0, 12.0, 24.0, 48.0):
                cfg = copy.deepcopy(base_cfg)
                cfg.correlation.mode = "shrinkage"
                cfg.correlation.bar_interval_s = bar_s
                cfg.correlation.shrinkage_n0 = n0
                # Scale max_bars_per_leg so bars cover ~48-72h lookback cleanly
                cfg.correlation.max_bars_per_leg = max(288, int((72 * 3600) // bar_s))
                g_preds = evaluate_model_causally(cfg, leg_metas, bars_by_leg, combos)
                if not g_preds:
                    continue
                gb = float(np.mean([_brier(p.pred_prob, p.realized_payout_yes) for p in g_preds]))
                gll = float(
                    np.mean([_log_loss(p.pred_prob, p.realized_payout_yes) for p in g_preds])
                )
                grid_points.append(
                    HyperparamGridPoint(
                        bar_interval_s=bar_s,
                        shrinkage_n0=n0,
                        brier_score=gb,
                        log_loss=gll,
                        brier_skill_vs_naive=(1.0 - gb / naive_brier)
                        if naive_brier > 1e-12
                        else 0.0,
                        mean_n_eff=float(np.mean([p.mean_n_eff for p in g_preds])),
                    )
                )

    unique_events = {m.event_id for m in leg_metas.values() if m.event_id}
    return HistoricalCalibrationReport(
        n_legs=len(leg_metas),
        n_bars_1m=sum(len(v) for v in bars_by_leg.values()),
        n_combos=len(default_preds),
        n_unique_events=len(unique_events),
        models=models_summary,
        by_dependence=_summarize_segments(default_preds, lambda p: p.dependence_class),
        by_category=_summarize_segments(default_preds, lambda p: p.category_bucket),
        hyperparam_grid=grid_points,
        predictions_default=default_preds,
        bar_resolution_min=int(bar_resolution_min),
    )


def format_calibration_markdown(report: HistoricalCalibrationReport) -> str:
    res_m = int(report.bar_resolution_min)
    lines = [
        f"# Official Polymarket {res_m}m Candle & Real Gamma Settlement Calibration",
        "",
        f"- **Data source:** 100% official Polymarket public APIs (`gamma-api.polymarket.com/events?closed=true` + `clob.polymarket.com/prices-history?fidelity={res_m}`, zero third-party vendors)",
        f"- **Dataset size:** `{report.n_unique_events}` resolved multi-market events | `{report.n_legs}` resolved legs | `{report.n_bars_1m:,}` official {res_m}-minute CLOB candles (in evaluated combo legs) | `{report.n_combos}` strictly pre-outcome multi-leg combos",
        "",
        "## 1. Model Comparison (Proper Scoring Rules vs. Realized Gamma Settlements)",
        "| Model | n | Mean Pred | Realized | Bias (R-P) | Brier | BSS vs Naive | Log-Loss | Δ Log-Loss (95% Event-Cluster CI) | Mean |ρ| | Mean n_eff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for m in report.models:
        ci_s = f"{m.delta_log_loss_vs_naive:+.4f} [{m.delta_log_loss_ci95_low:+.4f}, {m.delta_log_loss_ci95_high:+.4f}]"
        lines.append(
            f"| {m.model_name} | {m.n_combos} | {m.mean_pred_prob:.4f} | {m.mean_realized_payout:.4f} "
            f"| {m.calibration_bias:+.4f} | {m.brier_score:.4f} | {m.brier_skill_vs_naive * 100:+.2f}% "
            f"| {m.log_loss:.4f} | {ci_s} | {m.mean_model_abs_rho:.2f} | {m.mean_n_eff:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Breakdown by Dependence Class (Default 3-Layer Shrinkage Copula vs. Naive)",
            "| Dependence Class | n | Realized | Naive Pred | Copula Pred | Naive Brier | Copula Brier | Δ Brier | Naive LL | Copula LL | Δ LL | Prior ρ | Emp ρ | Model ρ | Realized Residual ρ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for s in report.by_dependence:
        rc = f"{s.realized_pair_corr:+.2f}" if s.realized_pair_corr is not None else "n/a"
        lines.append(
            f"| {s.segment} | {s.n_combos} | {s.realized_win_rate:.4f} | {s.naive_mean_pred:.4f} | {s.copula_mean_pred:.4f} "
            f"| {s.naive_brier:.4f} | {s.copula_brier:.4f} | {s.brier_reduction_pct:+.1f}% "
            f"| {s.naive_log_loss:.4f} | {s.copula_log_loss:.4f} | {s.log_loss_reduction_pct:+.1f}% "
            f"| {s.mean_prior_rho:+.2f} | {s.mean_emp_rho:+.2f} | {s.mean_model_rho:+.2f} | {rc} |"
        )

    lines.extend(
        [
            "",
            "## 3. Breakdown by Market Category",
            "| Category | n | Realized | Naive Pred | Copula Pred | Naive Brier | Copula Brier | Δ Brier | Naive LL | Copula LL | Δ LL | Prior ρ | Emp ρ | Model ρ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for s in report.by_category:
        lines.append(
            f"| {s.segment} | {s.n_combos} | {s.realized_win_rate:.4f} | {s.naive_mean_pred:.4f} | {s.copula_mean_pred:.4f} "
            f"| {s.naive_brier:.4f} | {s.copula_brier:.4f} | {s.brier_reduction_pct:+.1f}% "
            f"| {s.naive_log_loss:.4f} | {s.copula_log_loss:.4f} | {s.log_loss_reduction_pct:+.1f}% "
            f"| {s.mean_prior_rho:+.2f} | {s.mean_emp_rho:+.2f} | {s.mean_model_rho:+.2f} |"
        )

    if report.hyperparam_grid:
        lines.extend(
            [
                "",
                f"## 4. Bar Cadence & Empirical-Bayes Shrinkage Grid Sweep (Official {res_m}m Bars)",
                "| Bar Interval (s) | Shrinkage n0 | Brier Score | BSS vs Naive | Log-Loss | Mean n_eff |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for g in sorted(report.hyperparam_grid, key=lambda x: x.log_loss):
            lines.append(
                f"| {g.bar_interval_s} | {g.shrinkage_n0:.1f} | {g.brier_score:.4f} "
                f"| {g.brier_skill_vs_naive * 100:+.2f}% | {g.log_loss:.4f} | {g.mean_n_eff:.1f} |"
            )

    return "\n".join(lines) + "\n"
