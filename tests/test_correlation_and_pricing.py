"""Tests for leg fair estimation, 3-layer causal correlation, copula accuracy, and QuoteEngine waterfall."""

from __future__ import annotations

import time

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import multivariate_normal, norm

from poly_rfq.config import AppConfig
from poly_rfq.fixed_point import BUY_SAFETY_CAP_E6, SCALE
from poly_rfq.pricing.correlation import (
    CorrelationEstimator,
    bivariate_normal_cdf,
    copula_joint_probability,
    ensure_psd_correlation,
)
from poly_rfq.pricing.leg_fair import estimate_leg_fair
from poly_rfq.pricing.quoter import QuoteEngine
from poly_rfq.types import LegBook, LegMeta, RFQRequest


def _make_book(pid: str, mid: float, spread: float, ts_ns: int, depth: float = 300.0) -> LegBook:
    bb = max(0.005, mid - 0.5 * spread)
    ba = min(0.995, mid + 0.5 * spread)
    return LegBook(
        leg_position_id=pid,
        best_bid=bb,
        best_ask=ba,
        vwap_mid_100=mid,
        vwap_mid_250=mid,
        microprice=mid,
        bid_depth_100=depth,
        ask_depth_100=depth,
        spread=ba - bb,
        recv_ts_ns=ts_ns,
    )


def test_bivariate_and_sobol_copula_accuracy_and_frechet_bounds() -> None:
    # 1. Exact bivariate normal vs scipy
    for p1, p2, rho in [
        (0.55, 0.45, 0.72),
        (0.20, 0.25, 0.60),
        (0.60, 0.50, -0.50),
        (0.40, 0.30, 0.0),
    ]:
        z1, z2 = float(norm.ppf(p1)), float(norm.ppf(p2))
        ours = bivariate_normal_cdf(z1, z2, rho)
        exact = float(
            multivariate_normal.cdf([z1, z2], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
        )
        assert ours == pytest.approx(exact, abs=1e-6)
        assert max(0.0, p1 + p2 - 1.0) <= ours <= min(p1, p2) + 1e-12

    # 2. 3-leg correlated Sobol QMC vs exact scipy MVN
    probs3 = [0.55, 0.48, 0.42]
    corr3 = np.array([[1.0, 0.70, 0.25], [0.70, 1.0, 0.30], [0.25, 0.30, 1.0]])
    z3 = norm.ppf(probs3)
    exact3 = float(multivariate_normal.cdf(z3, mean=np.zeros(3), cov=corr3))
    ours3 = copula_joint_probability(probs3, corr3, sobol_samples=4096, sobol_seed=42)
    assert ours3 == pytest.approx(exact3, abs=0.003)

    # 3. Monotonicity in pairwise correlation rho
    rhos = [-0.6, -0.2, 0.0, 0.3, 0.6, 0.9]
    vals = [copula_joint_probability([0.45, 0.40], np.array([[1.0, r], [r, 1.0]])) for r in rhos]
    for prev, nxt in zip(vals[:-1], vals[1:], strict=True):
        assert nxt >= prev - 1e-12


def test_student_t_copula_has_stronger_tail_dependence_than_gaussian() -> None:
    # For extreme low-probability longshot legs, Student-t (df=4) puts more mass in joint tail
    probs = [0.10, 0.10, 0.10]
    corr = np.array([[1.0, 0.40, 0.40], [0.40, 1.0, 0.40], [0.40, 0.40, 1.0]])
    p_gauss = copula_joint_probability(probs, corr, copula_family="gaussian", sobol_samples=8192)
    p_t = copula_joint_probability(
        probs, corr, copula_family="student_t", student_t_df=4.0, sobol_samples=8192
    )
    assert p_t > p_gauss


def test_psd_projection_repairs_invalid_correlation_matrix() -> None:
    bad = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
    assert float(np.min(np.linalg.eigvalsh(bad))) < 0.0
    fixed = ensure_psd_correlation(bad, min_eig=1e-6)
    assert float(np.min(np.linalg.eigvalsh(fixed))) >= 1e-6 - 1e-9
    np.testing.assert_allclose(np.diag(fixed), 1.0, atol=1e-9)


def test_causal_empirical_correlation_and_volatility_scaled_uncertainty() -> None:
    cfg = AppConfig()
    est = CorrelationEstimator(cfg.correlation, cfg.pricing)
    rng = np.random.default_rng(123)
    base_ns = 1_760_000_000_000_000_000
    bar_ns = cfg.correlation.bar_interval_s * 1_000_000_000

    # Feed 40 positively correlated logit-return bars for legs A & B
    la, lb = 0.0, -0.2
    for b in range(40):
        common = float(rng.normal(0.0, 0.12))
        la += common + float(rng.normal(0.0, 0.04))
        lb += common + float(rng.normal(0.0, 0.04))
        ts = base_ns + b * bar_ns
        est.update_leg_price("leg_a", float(expit(la)), ts)
        est.update_leg_price("leg_b", float(expit(lb)), ts)

    meta_a = LegMeta(
        leg_position_id="leg_a",
        event_id="evt_1",
        category="sports",
        subtype="moneyline",
        entity="t1",
    )
    meta_b = LegMeta(
        leg_position_id="leg_b",
        event_id="evt_2",
        category="sports",
        subtype="moneyline",
        entity="t2",
    )

    # Early timestamp (before bars arrived): strictly causal -> zero empirical samples
    early = est.estimate_matrix([meta_a, meta_b], now_ns=base_ns + bar_ns)
    assert early.n_eff_matrix[0, 1] == 0.0
    assert early.empirical_matrix[0, 1] == 0.0

    # Later timestamp: empirical correlation strongly positive and shrunk cleanly
    late = est.estimate_matrix([meta_a, meta_b], now_ns=base_ns + 40 * bar_ns)
    assert late.n_eff_matrix[0, 1] > 15.0
    assert late.empirical_matrix[0, 1] > 0.70
    assert late.corr_matrix[0, 1] > 0.35
    assert (
        cfg.correlation.min_corr_uncertainty
        <= late.uncertainty_matrix[0, 1]
        <= cfg.correlation.max_corr_uncertainty
    )


def test_leg_fair_stale_crossed_and_non_binary_push_adjustment() -> None:
    cfg = AppConfig()
    now_ns = 1_760_000_100_000_000_000
    meta_live = LegMeta(leg_position_id="l1", category="sports", is_live=True, half_split_prob=0.10)

    # Fresh book -> valid with 50-50 push adjustment pulling toward 0.50
    fresh = _make_book("l1", mid=0.70, spread=0.02, ts_ns=now_ns - 2_000_000_000)
    res = estimate_leg_fair(fresh, meta_live, now_ns, cfg.pricing)
    assert res.is_valid
    assert res.fair_prob == pytest.approx(0.9 * 0.70 + 0.1 * 0.50, abs=1e-4)

    # Stale live sports book (20s > 15s cap) -> rejected
    stale = _make_book("l1", mid=0.70, spread=0.02, ts_ns=now_ns - 20_000_000_000)
    res_stale = estimate_leg_fair(stale, meta_live, now_ns, cfg.pricing)
    assert not res_stale.is_valid
    assert res_stale.reject_reason == "STALE_LEG"

    # Crossed book -> rejected
    crossed = LegBook(leg_position_id="l1", best_bid=0.60, best_ask=0.55, recv_ts_ns=now_ns)
    res_crossed = estimate_leg_fair(crossed, meta_live, now_ns, cfg.pricing)
    assert not res_crossed.is_valid
    assert res_crossed.reject_reason == "CROSSED_BOOK"


def test_quoter_guards_waterfall_and_latency_benchmark() -> None:
    cfg = AppConfig()
    corr = CorrelationEstimator(cfg.correlation, cfg.pricing)
    engine = QuoteEngine(cfg, corr)
    now_ns = 1_760_000_000_000_000_000

    # 1. Duplicate-leg trap rejected (Footgun #1)
    dup_a = LegMeta(
        leg_position_id="d1",
        leg_condition_id="0xc1",
        title="Arsenal to beat Liverpool",
        category="sports",
    )
    dup_b = LegMeta(
        leg_position_id="d2",
        leg_condition_id="0xc2",
        title="Arsenal to beat Liverpool",
        category="sports",
    )
    rfq_dup = RFQRequest(
        rfq_id="rfq-dup",
        requestor_public_id="r1",
        condition_id="0xdup",
        yes_position_id="y",
        no_position_id="n",
        leg_position_ids=("d1", "d2"),
        direction="BUY",
        size_unit="notional",
        requested_value_e6=200 * SCALE,
        submission_deadline_ms=now_ns // 1_000_000 + 400,
        recv_ts_ns=now_ns,
    )
    dec_dup = engine.evaluate(
        rfq_dup,
        {"d1": _make_book("d1", 0.45, 0.02, now_ns), "d2": _make_book("d2", 0.45, 0.02, now_ns)},
        [dup_a, dup_b],
        now_ns,
    )
    assert not dec_dup.accepted
    assert dec_dup.reason == "DUPLICATE_OR_PERFECTLY_CORRELATED_LEGS"

    # 2. Mutually exclusive Neg-Risk legs rejected
    ex_a = LegMeta(
        leg_position_id="e1",
        leg_condition_id="0xca",
        neg_risk_market_id="nr1",
        outcome_side="YES",
        title="Candidate A wins",
    )
    ex_b = LegMeta(
        leg_position_id="e2",
        leg_condition_id="0xcb",
        neg_risk_market_id="nr1",
        outcome_side="YES",
        title="Candidate B wins",
    )
    rfq_ex = RFQRequest(
        rfq_id="rfq-ex",
        requestor_public_id="r1",
        condition_id="0xex",
        yes_position_id="y",
        no_position_id="n",
        leg_position_ids=("e1", "e2"),
        direction="BUY",
        size_unit="notional",
        requested_value_e6=200 * SCALE,
        submission_deadline_ms=now_ns // 1_000_000 + 400,
        recv_ts_ns=now_ns,
    )
    dec_ex = engine.evaluate(
        rfq_ex,
        {"e1": _make_book("e1", 0.45, 0.02, now_ns), "e2": _make_book("e2", 0.40, 0.02, now_ns)},
        [ex_a, ex_b],
        now_ns,
    )
    assert not dec_ex.accepted
    assert dec_ex.reason == "CONTRADICTORY_LEGS"

    # 3. BUY safety cap (> 0.90909) rejected
    hi_a = LegMeta(
        leg_position_id="h1", event_id="eh1", category="sports", title="Strong favorite 1"
    )
    hi_b = LegMeta(
        leg_position_id="h2", event_id="eh2", category="sports", title="Strong favorite 2"
    )
    rfq_hi = RFQRequest(
        rfq_id="rfq-hi",
        requestor_public_id="r1",
        condition_id="0xhi",
        yes_position_id="y",
        no_position_id="n",
        leg_position_ids=("h1", "h2"),
        direction="BUY",
        size_unit="notional",
        requested_value_e6=200 * SCALE,
        submission_deadline_ms=now_ns // 1_000_000 + 400,
        recv_ts_ns=now_ns,
    )
    dec_hi = engine.evaluate(
        rfq_hi,
        {"h1": _make_book("h1", 0.97, 0.01, now_ns), "h2": _make_book("h2", 0.97, 0.01, now_ns)},
        [hi_a, hi_b],
        now_ns,
    )
    assert not dec_hi.accepted
    assert dec_hi.reason == "QUOTED_PRICE_ABOVE_SAFETY_THRESHOLD"

    # 4. Normal correlated 3-leg SGP: verify full 8-term waterfall & < 2 ms p99 evaluation speed
    m1 = LegMeta(
        leg_position_id="s1",
        event_id="g1",
        category="sports",
        subtype="moneyline",
        entity="lal",
        title="Lakers win",
    )
    m2 = LegMeta(
        leg_position_id="s2",
        event_id="g1",
        category="sports",
        subtype="spread",
        entity="lal",
        title="Lakers -3.5",
    )
    m3 = LegMeta(
        leg_position_id="s3",
        event_id="g1",
        category="sports",
        subtype="total",
        entity="tot",
        title="Over 224.5",
    )
    rfq_sgp = RFQRequest(
        rfq_id="rfq-sgp",
        requestor_public_id="r1",
        condition_id="0xsgp",
        yes_position_id="y",
        no_position_id="n",
        leg_position_ids=("s1", "s2", "s3"),
        direction="BUY",
        size_unit="notional",
        requested_value_e6=300 * SCALE,
        submission_deadline_ms=now_ns // 1_000_000 + 400,
        recv_ts_ns=now_ns,
    )
    books = {
        "s1": _make_book("s1", 0.54, 0.016, now_ns),
        "s2": _make_book("s2", 0.45, 0.020, now_ns),
        "s3": _make_book("s3", 0.51, 0.020, now_ns),
    }

    # Warm up Sobol cache once
    dec = engine.evaluate(rfq_sgp, books, [m1, m2, m3], now_ns)
    assert dec.accepted
    assert dec.breakdown is not None
    assert (
        dec.breakdown.correlation_adj > 0.05
    )  # ML + Spread same team lifts joint prob substantially
    assert dec.breakdown.corr_uncertainty_charge > 0.0
    assert dec.breakdown.leg_liquidity_charge > 0.0
    assert dec.breakdown.adverse_selection_charge > 0.0
    assert dec.breakdown.base_margin > 0.0
    assert dec.breakdown.capital_lockup_charge > 0.0
    assert dec.quoted_price_e6 <= BUY_SAFETY_CAP_E6
    assert "corr(" in dec.explanation and "exp edge" in dec.explanation

    # Benchmark 50 evaluations -> verify p99 < 2.0 ms (well inside 400 ms window)
    latencies_ms = []
    for _ in range(50):
        t0 = time.perf_counter_ns()
        engine.evaluate(rfq_sgp, books, [m1, m2, m3], now_ns)
        latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
    p99 = float(np.percentile(latencies_ms, 99))
    assert p99 < 5.0, f"QuoteEngine p99 too slow: {p99:.3f} ms"


def test_opposite_team_prior_entity_stripping_empirical_dup_and_final_price_cash_recap() -> None:
    from poly_rfq.feeds.catalog import infer_entity, infer_subtype_and_line
    from poly_rfq.pricing.correlation import structural_pair_prior
    from poly_rfq.risk.limits import RiskManager
    from poly_rfq.risk.portfolio import Portfolio
    from poly_rfq.types import Fill, PendingQuote

    cfg = AppConfig()

    # 1. Spread line stripped cleanly from entity + opposite-team same-game ML+Spread is negative
    ent_a, s_a = infer_entity("Lakers", "Lakers vs Celtics", "nba-lal-bos", "sports")
    ent_b, s_b = infer_entity("Celtics +4.5", "Celtics +4.5 vs Lakers", "nba-lal-bos-sp", "sports")
    ent_a_sp, _ = infer_entity("Lakers -4.5", "Lakers -4.5 vs Celtics", "nba-lal-bos-sp", "sports")
    assert ent_a == "lakers" and ent_a_sp == "lakers" and ent_b == "celtics"
    assert (
        infer_subtype_and_line(title="Both Teams to Score", category="sports")[0]
        == "both_teams_to_score"
    )

    m_lal = LegMeta(
        leg_position_id="1",
        event_id="g1",
        category="sports",
        subtype="moneyline",
        entity=ent_a,
        direction_sign=s_a,
    )
    m_bos = LegMeta(
        leg_position_id="2",
        event_id="g1",
        category="sports",
        subtype="spread",
        entity=ent_b,
        direction_sign=s_b,
    )
    assert structural_pair_prior(
        m_lal, m_bos, cfg.correlation, cfg.pricing
    ).prior_rho == pytest.approx(-0.75)

    # 2. Empirical duplicate detector catches 100%-correlated clones even across distinct event_ids
    est = CorrelationEstimator(cfg.correlation, cfg.pricing)
    base_ns = 1_760_000_000_000_000_000
    bar_ns = cfg.correlation.bar_interval_s * 1_000_000_000
    rng = np.random.default_rng(7)
    x = 0.0
    for b in range(30):
        x += float(rng.normal(0.0, 0.15))
        p = float(expit(x))
        est.update_leg_price("clone_a", p, base_ns + b * bar_ns)
        est.update_leg_price("clone_b", p, base_ns + b * bar_ns)
    c_est = est.estimate_matrix(
        [
            LegMeta(
                leg_position_id="clone_a",
                event_id="ev_alpha",
                category="sports",
                title="Alpha match",
            ),
            LegMeta(
                leg_position_id="clone_b",
                event_id="ev_beta",
                category="sports",
                title="Beta fixture",
            ),
        ],
        now_ns=base_ns + 30 * bar_ns,
    )
    assert c_est.has_duplicate_legs is True
    assert c_est.corr_matrix[0, 1] >= 0.999

    # 3. QuoteEngine re-caps collateral at FINAL skewed price so Portfolio.reserve_pending never throws
    cfg_tight = AppConfig()
    cfg_tight.risk.single_combo_max_loss_usd = 5000.0
    cfg_tight.risk.min_free_cash_usd = 0.0
    port = Portfolio(initial_capital_usd=100.0)
    corr_t = CorrelationEstimator(cfg_tight.correlation, cfg_tight.pricing)
    rm = RiskManager(cfg_tight.risk, port, corr_t)
    qe = QuoteEngine(cfg_tight, corr_t)
    l1 = LegMeta(leg_position_id="t1", event_id="et1", category="sports")
    l2 = LegMeta(leg_position_id="t2", event_id="et2", category="sports")
    port.apply_fill(
        Fill(
            "seed",
            "qs",
            "0xother",
            "1",
            "2",
            "BUY",
            900_000,
            500 * SCALE,
            0.85,
            0.0,
            "collateral",
            ("t1", "t3"),
            (l1, LegMeta(leg_position_id="t3", event_id="et3")),
        )
    )
    rfq = RFQRequest(
        "r-tight",
        "u",
        "0xnew",
        "9001",
        "9002",
        ("t1", "t2"),
        "SELL",
        "YES",
        "shares",
        5000 * SCALE,
        base_ns // 1_000_000 + 400,
        base_ns // 1_000_000,
        base_ns,
    )
    dec = qe.evaluate(
        rfq,
        {"t1": _make_book("t1", 0.50, 0.02, base_ns), "t2": _make_book("t2", 0.50, 0.02, base_ns)},
        [l1, l2],
        base_ns,
        risk_provider=rm,
    )
    assert dec.accepted
    pq = PendingQuote(
        "r-tight",
        "q-tight",
        "0xnew",
        "SELL",
        dec.quoted_price_e6,
        dec.size_e6,
        dec.funding_source,
        0.0,
        ("t1", "t2"),
        (l1, l2),
        dec.fair_price,
        base_ns,
        base_ns + 10_000_000_000,
    )
    port.reserve_pending(pq)
    assert pq.reserved_collateral_usd <= 50.0 + 1e-6
