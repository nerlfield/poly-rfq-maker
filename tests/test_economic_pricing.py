"""Regression cases for economic guardrails on fast and thin books."""

from dataclasses import replace

import pytest

from poly_rfq.config import CorrelationConfig, PricingConfig
from poly_rfq.pricing.correlation import CorrelationEstimator
from poly_rfq.pricing.leg_fair import bounded_book_mid, estimate_leg_fair
from poly_rfq.pricing.physics import Soccer4DCalibrator
from poly_rfq.types import LegBook, LegMeta

SECOND = 1_000_000_000


def test_jump_window_survives_bursts_and_expires_at_exact_cutoff() -> None:
    est = CorrelationEstimator(CorrelationConfig(), PricingConfig())
    start = 10 * SECOND
    est.update_leg_price("leg", 0.575, start)
    est.update_leg_price("leg", 0.485, start + SECOND)
    for i in range(12_000):
        est.update_leg_price("leg", 0.55 if i % 2 else 0.555, start + 2 * SECOND + i)
    now = start + 180 * SECOND
    assert est.recent_range_abs("leg", now) == pytest.approx(0.09)
    assert est.recent_jump_abs("leg", now, window_s=180) == pytest.approx(0.09)
    assert est.recent_range_abs("leg", now + 1) == pytest.approx(0.07)
    assert est.recent_range_abs("leg", now + SECOND + 1) == pytest.approx(0.005)
    assert est.recent_range_abs("leg", now + 3 * SECOND) == 0


def test_exact_four_cent_jump_is_not_rounded_below_guard_threshold() -> None:
    est = CorrelationEstimator(CorrelationConfig(), PricingConfig())
    est.update_leg_price("leg", 0.57, SECOND)
    est.update_leg_price("leg", 0.53, SECOND + 1)
    assert est.recent_range_abs("leg", SECOND + 1) == 0.04


def test_jump_window_handles_late_updates_future_tampering_and_longer_config() -> None:
    est = CorrelationEstimator(CorrelationConfig(), PricingConfig(trailing_jump_window_s=240))
    now = 301 * SECOND
    est.update_leg_price("leg", 0.75, now - 230 * SECOND)
    est.update_leg_price("leg", 0.50, now)
    est.update_leg_price("leg", 0.43, now - SECOND)
    est.update_leg_price("leg", 0.99, now + 1)
    assert est.latest_leg_probs(now)["leg"] == 0.50
    assert est.recent_jump_abs("leg", now) == pytest.approx(0.07)
    assert est.recent_range_abs("leg", now) == pytest.approx(0.07)
    assert est.recent_range_abs("leg", now, window_s=240) == pytest.approx(0.32)
    assert est.recent_range_abs("leg", now + 1) == pytest.approx(0.56)


def test_leg_churn_preserves_active_history_and_bounds_memory() -> None:
    est = CorrelationEstimator(CorrelationConfig(), PricingConfig())
    est.update_leg_price("hot", 0.55, SECOND)
    for i in range(14_000):
        est.update_leg_price(str(i), 0.50, SECOND + i)
    est.update_leg_price("hot", 0.65, 2 * SECOND)
    for i in range(14_000, 21_000):
        est.update_leg_price(str(i), 0.50, 2 * SECOND + i)
    assert len(est._recent_probs) == len(est._bars) == est._max_legs_tracked
    assert est.recent_range_abs("hot", 3 * SECOND) == pytest.approx(0.10)


def test_extreme_overflow_fails_closed_until_missing_ticks_expire() -> None:
    est = CorrelationEstimator(CorrelationConfig(), PricingConfig())
    for i in range(7000):
        est.update_leg_price("leg", 0.50 + i * 0.000001, SECOND + i)
    assert est.recent_range_abs("leg", 2 * SECOND) == 1.0
    assert est.recent_range_abs("leg", 181 * SECOND + 1000) == pytest.approx(0.005999)


@pytest.mark.parametrize(
    ("bid", "ask", "vwap", "bound"),
    [(0.75, 0.83, 0.58, 0.75), (0.20, 0.22, 0.57, 0.22)],
)
def test_book_fair_bound_includes_thin_prior_but_preserves_settlement(
    bid: float, ask: float, vwap: float, bound: float
) -> None:
    book = LegBook(
        "leg",
        best_bid=bid,
        best_ask=ask,
        vwap_mid_100=vwap,
        vwap_mid_250=vwap,
        microprice=(bid + ask) / 2,
        recv_ts_ns=SECOND,
    )
    meta = LegMeta("leg")
    assert bounded_book_mid(book) == bound
    est = estimate_leg_fair(book, meta, SECOND, PricingConfig())
    assert est.is_valid and est.fair_prob == bound
    split = estimate_leg_fair(book, replace(meta, half_split_prob=0.2), SECOND, PricingConfig())
    assert split.binary_prob == bound
    assert split.fair_prob == pytest.approx(0.8 * bound + 0.1)
    assert not estimate_leg_fair(book, meta, SECOND - 1, PricingConfig()).is_valid


def test_tracker_mid_requires_two_valid_sides_and_falls_back_on_bad_vwap() -> None:
    book = LegBook("leg", best_bid=0.3, best_ask=0.4, vwap_mid_100=float("nan"))
    assert bounded_book_mid(book) == pytest.approx(0.35)
    assert bounded_book_mid(replace(book, microprice=0.32)) == 0.32
    for ask in (None, float("nan"), 0.29, 0.30, 1.0):
        assert bounded_book_mid(replace(book, best_ask=ask)) is None


def test_sibling_calibration_bounds_depth_and_never_uses_a_future_fit() -> None:
    legs = [
        LegMeta("a", category="sports", title="Arsenal vs. Chelsea: O/U 2.5"),
        LegMeta("b", category="sports", title="Arsenal vs. Chelsea: Both Teams to Score"),
    ]
    books = {
        "a": LegBook("a", best_bid=0.6, best_ask=0.62, vwap_mid_100=0.25, recv_ts_ns=SECOND),
        "b": LegBook("b", best_bid=0.55, best_ask=0.57, vwap_mid_100=0.75, recv_ts_ns=SECOND),
    }
    reference = {
        "a": replace(books["a"], vwap_mid_100=0.6),
        "b": replace(books["b"], vwap_mid_100=0.57),
    }
    cal = Soccer4DCalibrator()
    model = cal.get_or_fit("match", SECOND, legs, books)
    expected = Soccer4DCalibrator().get_or_fit("match", SECOND, legs, reference)
    assert model is not None and expected is not None
    assert (model.lam_h, model.lam_a) == (expected.lam_h, expected.lam_a)
    assert cal.get_or_fit("match", SECOND - 1, legs, books) is None
    books["b"].best_ask = None
    assert Soccer4DCalibrator().get_or_fit("match", SECOND, legs, books) is None
