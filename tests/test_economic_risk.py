"""Hard collateral limits under overlapping, opposite and inventory-backed quotes."""

from dataclasses import replace

import numpy as np
import pytest

from poly_rfq.config import CorrelationConfig, PricingConfig, RiskConfig
from poly_rfq.fixed_point import SCALE
from poly_rfq.pricing.correlation import CorrelationEstimator
from poly_rfq.pricing.quoter import RiskQuoteGuidance
from poly_rfq.risk.limits import RiskManager
from poly_rfq.risk.portfolio import Portfolio
from poly_rfq.types import Direction, Fill, LegMeta, PendingQuote, RFQRequest

LEGS = (
    LegMeta("a", event_id="main", slug="epl-ars-che-2026-12-11-total"),
    LegMeta("b", event_id="more", slug="epl-ars-che-2026-12-11-btts"),
    LegMeta("c", event_id="other"),
    LegMeta("d", event_id="last"),
)
PIDS = tuple(m.leg_position_id for m in LEGS)


def _risk(port: Portfolio, **limits: float) -> RiskManager:
    corr = CorrelationEstimator(CorrelationConfig(), PricingConfig())
    return RiskManager(RiskConfig(**limits), port, corr)


def _quote(
    rm: RiskManager,
    legs: tuple[LegMeta, ...],
    direction: Direction = "BUY",
    condition: str = "new",
    sensitivity: float = 0.01,
) -> RiskQuoteGuidance:
    ids = tuple(m.leg_position_id for m in legs)
    return rm.evaluate_quote_risk(
        rfq=RFQRequest("rfq", "user", condition, "yes", "no", ids, direction),
        legs_meta=legs,
        fair_prob=0.5,
        tentative_price=0.5,
        requested_shares=10_000,
        leg_sensitivities=(sensitivity,) * len(ids),
        corr_matrix=np.eye(len(ids)),
        now_ns=10**12,
    )


def _pending() -> PendingQuote:
    return PendingQuote(
        "r",
        "q",
        "combo",
        "BUY",
        200_000,
        1000 * SCALE,
        "collateral",
        0,
        PIDS,
        LEGS,
        leg_sensitivities=(0.01,) * len(LEGS),
    )


def test_full_commitment_per_leg_and_once_per_canonical_match() -> None:
    port = Portfolio(pending_reserve_factor=0.15)
    rm = _risk(port, single_leg_max_exposure_usd=1100, event_cluster_max_exposure_usd=1150)
    port.reserve_pending(_pending())
    port.reserve_pending(replace(_pending(), quote_id="q2", direction="SELL"))
    combo, signed, legs, events = rm._aggregate_exposures()
    assert combo == {"combo": 1000}
    assert signed == dict.fromkeys(PIDS, 0)
    assert legs == dict.fromkeys(PIDS, 1000)
    assert events == {"slug:epl-ars-che-2026-12-11": 1000, "ev:other": 1000, "ev:last": 1000}
    assert _quote(rm, LEGS).max_shares == pytest.approx(200)
    sibling = replace(LEGS[0], leg_position_id="e", event_id="additional")
    assert _quote(rm, (sibling, LegMeta("f"))).max_shares == pytest.approx(300)
    port.release_pending("q2")
    assert _quote(rm, LEGS).max_collateral_allowed_usd == pytest.approx(300)
    port.assert_conservation()


@pytest.mark.parametrize(("min_cash", "pending_cap"), [(100, 10_000), (0, 900)])
def test_discounted_pending_cannot_bypass_cash_or_pending_cap(
    min_cash: float, pending_cap: float
) -> None:
    port = Portfolio(1000, pending_reserve_factor=0.15)
    rm = _risk(port, min_free_cash_usd=min_cash, max_pending_locked_usd=pending_cap)
    port.reserve_pending(_pending())  # $800 exposure under either accounting policy
    guidance = _quote(rm, (LegMeta("x"), LegMeta("y")))
    assert guidance.allowed
    assert guidance.max_collateral_allowed_usd == pytest.approx(100)
    assert guidance.max_shares == pytest.approx(200)


def test_pending_commitment_rounds_up_to_the_wire_amount() -> None:
    port = Portfolio(pending_reserve_factor=0.0)
    rm = _risk(port, max_pending_locked_usd=5.600001)
    port.reserve_pending(replace(_pending(), size_e6=7 * SCALE + 1))
    assert rm._aggregate_exposures()[0]["combo"] == 5.600001
    assert _quote(rm, LEGS).reject_reason == "RISK_LIMIT_BREACH:pending_usd"


def test_only_unreserved_inventory_can_bypass_full_leg_limit() -> None:
    port = Portfolio()
    rm = _risk(port, single_leg_max_exposure_usd=800)
    port.apply_fill(
        Fill(
            "r",
            "q",
            "combo",
            "yes",
            "no",
            "BUY",
            200_000,
            1000 * SCALE,
            0.2,
            0,
            "collateral",
            PIDS,
            LEGS,
        )
    )
    assert rm._aggregate_exposures()[2] == dict.fromkeys(PIDS, 800)
    # A bid on another combo containing one common leg offsets delta but still needs cash.
    opposite = _quote(rm, (LEGS[0], LegMeta("new")), "SELL", sensitivity=1)
    assert opposite.inventory_skew > 0
    assert not opposite.allowed and not opposite.is_risk_reducing
    assert opposite.reject_reason == "RISK_LIMIT_BREACH:leg"

    inventory = _quote(rm, LEGS, "SELL", condition="combo")
    assert inventory.allowed and inventory.is_risk_reducing
    assert inventory.funding_source == "inventory" and inventory.max_shares == 1000
    port.reserve_pending(
        replace(_pending(), direction="SELL", funding_source="inventory", size_e6=998 * SCALE)
    )
    # Two remaining shares are dust. A collateral fallback has to pass every cap.
    dust = _quote(rm, LEGS, "SELL", condition="combo")
    assert not dust.allowed and not dust.is_risk_reducing
    assert rm._aggregate_exposures()[2] == dict.fromkeys(PIDS, 800)
    port.assert_conservation()
