"""Tests for $50k portfolio accounting, multi-level risk limits, smooth quote adaptation & Collateral Return."""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from poly_rfq.config import AppConfig
from poly_rfq.fixed_point import SCALE
from poly_rfq.pricing.correlation import CorrelationEstimator
from poly_rfq.risk.collateral_return import (
    CollateralReturnClient,
    analyze_cross_combo_netting,
    parse_collateral_return_plan,
)
from poly_rfq.risk.limits import RiskManager
from poly_rfq.risk.portfolio import Portfolio
from poly_rfq.types import Fill, LegMeta, PendingQuote, RFQRequest, Settlement


def test_portfolio_pending_executed_inventory_and_settlement_conservation() -> None:
    port = Portfolio(initial_capital_usd=50_000.0)
    assert port.free_pusd == 50_000.0

    # 1. Reserve pending collateral for BUY YES RFQ at 0.30 for 1000 shares -> locks $700
    pq = PendingQuote(
        rfq_id="rfq-1",
        quote_id="q-1",
        condition_id="0xc1",
        direction="BUY",
        price_e6=300_000,
        size_e6=1000 * SCALE,
        funding_source="collateral",
        reserved_collateral_usd=0.0,
        leg_position_ids=("l1", "l2"),
        fair_price=0.26,
    )
    port.reserve_pending(pq)
    assert port.free_pusd == pytest.approx(49_300.0)
    assert port.pending_locked_usd == pytest.approx(700.0)
    assert port.equity_mtm_usd == pytest.approx(50_000.0)

    # 2. Fill transitions pending -> executed (maker holds 1000 NO shares costing $700)
    fill1 = Fill(
        rfq_id="rfq-1",
        quote_id="q-1",
        condition_id="0xc1",
        yes_position_id="y1",
        no_position_id="n1",
        direction="BUY",
        fill_price_e6=300_000,
        fill_size_e6=1000 * SCALE,
        fair_price=0.26,
        expected_edge_usd=40.0,
        funding_source="collateral",
        leg_position_ids=("l1", "l2"),
    )
    port.apply_fill(fill1, release_quote_id="q-1")
    assert port.pending_locked_usd == 0.0
    assert port.free_pusd == pytest.approx(49_300.0)
    assert port.positions["0xc1"].no_shares == pytest.approx(1000.0)
    # MTM of 1000 NO shares at fair_yes=0.26 is 1000 * 0.74 = $740 -> unrealized PnL = +$40
    assert port.unrealized_pnl_usd == pytest.approx(40.0)
    assert port.equity_mtm_usd == pytest.approx(50_040.0)

    # 3. Inventory-funded SELL YES RFQ (maker sells 400 NO shares at YES=0.25 => NO=0.75 => $300 cash freed!)
    fill2 = Fill(
        rfq_id="rfq-2",
        quote_id="q-2",
        condition_id="0xc1",
        yes_position_id="y1",
        no_position_id="n1",
        direction="SELL",
        fill_price_e6=250_000,
        fill_size_e6=400 * SCALE,
        fair_price=0.26,
        expected_edge_usd=4.0,
        funding_source="inventory",
        leg_position_ids=("l1", "l2"),
    )
    port.apply_fill(fill2)
    assert port.free_pusd == pytest.approx(49_600.0)
    assert port.positions["0xc1"].no_shares == pytest.approx(600.0)
    # Realized profit on 400 NO shares: sold at 0.75 vs basis 0.70 => +$20
    assert port.realized_pnl_usd == pytest.approx(20.0)

    # 4. Partial 50-50 settlement: leg outcomes [1.0, 0.5] -> payout_yes=0.5, payout_no=0.5
    st = Settlement(
        condition_id="0xc1",
        leg_position_ids=("l1", "l2"),
        leg_outcomes=(1.0, 0.5),
        payout_yes=0.5,
        payout_no=0.5,
        settlement_mode="PARTIAL_50_50",
        resolved_at_ms=1000,
        recv_ts_ns=1_000_000_000,
    )
    pnl = port.apply_settlement(st)
    # 600 NO shares paid $300 vs $420 basis => -$120
    assert pnl == pytest.approx(-120.0)
    assert port.positions == {}
    assert port.realized_pnl_usd == pytest.approx(-100.0)
    assert port.free_pusd - 50_000.0 == pytest.approx(port.realized_pnl_usd, abs=1e-6)


def test_risk_manager_smooth_skew_widen_partial_and_reject_transitions() -> None:
    cfg = AppConfig()
    port = Portfolio(initial_capital_usd=50_000.0)
    corr = CorrelationEstimator(cfg.correlation, cfg.pricing)
    rm = RiskManager(cfg.risk, port, corr)

    legs = [
        LegMeta(leg_position_id="l1", event_id="ev1", category="sports"),
        LegMeta(leg_position_id="l2", event_id="ev2", category="sports"),
    ]
    rfq_buy = RFQRequest(
        rfq_id="r-buy",
        requestor_public_id="u1",
        condition_id="0xc_risk",
        yes_position_id="y",
        no_position_id="n",
        leg_position_ids=("l1", "l2"),
        direction="BUY",
        size_unit="notional",
        requested_value_e6=500 * SCALE,
        submission_deadline_ms=1000,
    )
    rfq_sell = RFQRequest(
        rfq_id="r-sell",
        requestor_public_id="u1",
        condition_id="0xc_risk",
        yes_position_id="y",
        no_position_id="n",
        leg_position_ids=("l1", "l2"),
        direction="SELL",
        size_unit="shares",
        requested_value_e6=500 * SCALE,
        submission_deadline_ms=1000,
    )
    now_ns = 1_760_000_000_000_000_000
    eye2 = np.eye(2)

    # Low utilization (u = 0): zero widen, full size
    g0 = rm.evaluate_quote_risk(
        rfq=rfq_buy,
        legs_meta=legs,
        fair_prob=0.25,
        tentative_price=0.30,
        requested_shares=1000.0,
        leg_sensitivities=(0.5, 0.5),
        corr_matrix=eye2,
        now_ns=now_ns,
    )
    assert g0.allowed and g0.inventory_widen == 0.0

    # Push single-combo utilization to ~50% ($1,250 / $2,500) -> positive skew & quadratic widen
    port.apply_fill(
        Fill(
            rfq_id="f1",
            quote_id="q1",
            condition_id="0xc_risk",
            yes_position_id="y",
            no_position_id="n",
            direction="BUY",
            fill_price_e6=300_000,
            fill_size_e6=int(1786 * SCALE),  # locks ~$1,250
            fair_price=0.25,
            expected_edge_usd=89.0,
            funding_source="collateral",
            leg_position_ids=("l1", "l2"),
            legs_meta=tuple(legs),
        )
    )
    g50 = rm.evaluate_quote_risk(
        rfq=rfq_buy,
        legs_meta=legs,
        fair_prob=0.25,
        tentative_price=0.30,
        requested_shares=1000.0,
        leg_sensitivities=(0.5, 0.5),
        corr_matrix=eye2,
        now_ns=now_ns,
    )
    assert g50.allowed
    assert g50.inventory_skew > 0.0  # short YES -> positive skew raises ask
    assert g50.inventory_widen > 0.0

    # Push utilization to ~85% ($2,125 / $2,500) -> partial-fill size reduction kicks in
    port.apply_fill(
        Fill(
            rfq_id="f2",
            quote_id="q2",
            condition_id="0xc_risk",
            yes_position_id="y",
            no_position_id="n",
            direction="BUY",
            fill_price_e6=300_000,
            fill_size_e6=int(1250 * SCALE),  # adds $875 -> $2,125 locked
            fair_price=0.25,
            expected_edge_usd=62.5,
            funding_source="collateral",
            leg_position_ids=("l1", "l2"),
            legs_meta=tuple(legs),
        )
    )
    g85 = rm.evaluate_quote_risk(
        rfq=rfq_buy,
        legs_meta=legs,
        fair_prob=0.25,
        tentative_price=0.30,
        requested_shares=2000.0,
        leg_sensitivities=(0.5, 0.5),
        corr_matrix=eye2,
        now_ns=now_ns,
    )
    assert g85.allowed
    assert g85.max_shares < 2000.0  # partial-fill reduced
    assert g85.inventory_widen > g50.inventory_widen

    # Push utilization >= 100% -> risk-increasing BUY rejected, risk-reducing SELL still allowed from inventory!
    port.apply_fill(
        Fill(
            rfq_id="f3",
            quote_id="q3",
            condition_id="0xc_risk",
            yes_position_id="y",
            no_position_id="n",
            direction="BUY",
            fill_price_e6=300_000,
            fill_size_e6=int(600 * SCALE),  # crosses $2,500 cap
            fair_price=0.25,
            expected_edge_usd=30.0,
            funding_source="collateral",
            leg_position_ids=("l1", "l2"),
            legs_meta=tuple(legs),
        )
    )
    g100_inc = rm.evaluate_quote_risk(
        rfq=rfq_buy,
        legs_meta=legs,
        fair_prob=0.25,
        tentative_price=0.30,
        requested_shares=500.0,
        leg_sensitivities=(0.5, 0.5),
        corr_matrix=eye2,
        now_ns=now_ns,
    )
    assert not g100_inc.allowed
    assert g100_inc.reject_reason.startswith("RISK_LIMIT_BREACH:")

    g100_red = rm.evaluate_quote_risk(
        rfq=rfq_sell,
        legs_meta=legs,
        fair_prob=0.25,
        tentative_price=0.22,
        requested_shares=500.0,
        leg_sensitivities=(0.5, 0.5),
        corr_matrix=eye2,
        now_ns=now_ns,
    )
    assert g100_red.allowed
    assert g100_red.is_risk_reducing
    assert g100_red.funding_source == "inventory"


def test_collateral_return_offline_netting_and_mixed_format_plan_parsing() -> None:
    port = Portfolio(initial_capital_usd=50_000.0)
    leg_a_yes = LegMeta(leg_position_id="a_yes", leg_condition_id="0xcond_a", outcome_side="YES")
    leg_a_no = LegMeta(leg_position_id="a_no", leg_condition_id="0xcond_a", outcome_side="NO")
    leg_b = LegMeta(leg_position_id="b_yes", leg_condition_id="0xcond_b", outcome_side="YES")

    # NO(A & B) + NO(~A & B) releases $1/share across 200 matched shares
    port.apply_fill(
        Fill(
            rfq_id="r1",
            quote_id="q1",
            condition_id="0xab",
            yes_position_id="y1",
            no_position_id="n1",
            direction="BUY",
            fill_price_e6=250_000,
            fill_size_e6=200 * SCALE,
            fair_price=0.25,
            expected_edge_usd=0.0,
            funding_source="collateral",
            leg_position_ids=("a_yes", "b_yes"),
            legs_meta=(leg_a_yes, leg_b),
        )
    )
    port.apply_fill(
        Fill(
            rfq_id="r2",
            quote_id="q2",
            condition_id="0xnab",
            yes_position_id="y2",
            no_position_id="n2",
            direction="BUY",
            fill_price_e6=250_000,
            fill_size_e6=350 * SCALE,
            fair_price=0.25,
            expected_edge_usd=0.0,
            funding_source="collateral",
            leg_position_ids=("a_no", "b_yes"),
            legs_meta=(leg_a_no, leg_b),
        )
    )
    opps = analyze_cross_combo_netting(port)
    assert len(opps) == 1
    assert opps[0].kind == "COMPLEMENTARY_LEG_NETTING"
    assert opps[0].releasable_pusd == pytest.approx(200.0)

    # Footgun #10 mixed decimal string vs *_e6 integer string parsing
    plan = parse_collateral_return_plan(
        "0x0000000000000000000000000000000000000002",
        {
            "starting_pusd": "5.000000",
            "net_pusd_out": "12.500000",
            "final_pusd": "17.500000",
            "estimated_cost": "0.020000",
            "truncated": True,
            "operations": [{"type": "MERGE_COMPLEMENT", "amount": "12500000"}],
        },
    )
    assert plan.starting_pusd_e6 == 5_000_000
    assert plan.net_pusd_out_e6 == 12_500_000
    assert plan.final_pusd_e6 == 17_500_000
    assert plan.operations[0].amount_e6 == 12_500_000
    assert plan.truncated is True


async def test_collateral_return_truncated_loop_and_eoa_guard() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "starting_pusd": "10.000000",
                "net_pusd_out": "5.000000" if calls <= 2 else "0.000000",
                "final_pusd": "15.000000",
                "estimated_cost": "0.010000",
                "truncated": calls == 1,
                "operations": [{"type": "DECOMPOSE", "amount": "5000000"}] if calls <= 2 else [],
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = CollateralReturnClient(http_client=http_client)
        with pytest.raises(ValueError, match="EOA"):
            await client.request_plan(
                "0x0000000000000000000000000000000000000001", signature_type=0
            )

        submitted: list[int] = []

        async def submit_fn(plan: object) -> str:
            submitted.append(1)
            return f"tx-{len(submitted)}"

        async def wait_fn(_tx_id: str) -> bool:
            return True

        plans = await client.execute_truncated_loop(
            "0x0000000000000000000000000000000000000002",
            signature_type=3,
            build_and_submit=submit_fn,
            wait_confirmed=wait_fn,
        )
        assert len(plans) == 2
        assert plans[0].truncated is True
        assert plans[1].truncated is False


def test_risk_manager_causal_var99_probs_dust_inventory_fallback_and_int_usd_plan() -> None:
    from poly_rfq.pricing.quoter import QuoteEngine
    from poly_rfq.types import LegBook

    cfg = AppConfig()
    port = Portfolio(50_000.0)
    corr = CorrelationEstimator(cfg.correlation, cfg.pricing)
    rm = RiskManager(cfg.risk, port, corr)
    qe = QuoteEngine(cfg, corr)
    now_ns = 1_760_000_000_000_000_000

    # 1. Dust YES inventory (< min_quote_size_shares=5) falls back to collateral instead of rejecting
    legs = [
        LegMeta(leg_position_id="d1", event_id="e1"),
        LegMeta(leg_position_id="d2", event_id="e2"),
    ]
    port.apply_fill(
        Fill(
            "seed",
            "qs",
            "0xdust",
            "y",
            "n",
            "SELL",
            250_000,
            2 * SCALE,
            0.25,
            0.0,
            "collateral",
            ("d1", "d2"),
            tuple(legs),
        )
    )
    rfq_dust = RFQRequest(
        "r-dust",
        "u",
        "0xdust",
        "y",
        "n",
        ("d1", "d2"),
        "BUY",
        "YES",
        "notional",
        200 * SCALE,
        now_ns // 1_000_000 + 400,
        now_ns // 1_000_000,
        now_ns,
    )
    books = {
        "d1": LegBook(
            "d1",
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=300,
            ask_depth_100=300,
            spread=0.02,
            recv_ts_ns=now_ns,
        ),
        "d2": LegBook(
            "d2",
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=300,
            ask_depth_100=300,
            spread=0.02,
            recv_ts_ns=now_ns,
        ),
    }
    dec = qe.evaluate(rfq_dust, books, legs, now_ns, risk_provider=rm)
    assert dec.accepted and dec.funding_source == "collateral"

    # 2. VaR99 gate uses actual causal leg probabilities (0.20) rather than hardcoded 0.50
    port2 = Portfolio(50_000.0)
    corr2 = CorrelationEstimator(cfg.correlation, cfg.pricing)
    rm2 = RiskManager(cfg.risk, port2, corr2)
    for i in range(11):
        corr2.update_leg_price(f"la{i}", 0.20, now_ns)
        corr2.update_leg_price(f"lb{i}", 0.20, now_ns)
        lpair = (
            LegMeta(leg_position_id=f"la{i}", event_id=f"eva{i}"),
            LegMeta(leg_position_id=f"lb{i}", event_id=f"evb{i}"),
        )
        port2.apply_fill(
            Fill(
                f"f{i}",
                f"q{i}",
                f"c{i}",
                "y",
                "n",
                "BUY",
                60_000,
                1000 * SCALE,
                0.04,
                20.0,
                "collateral",
                (f"la{i}", f"lb{i}"),
                lpair,
            )
        )
    tail_real = rm2.compute_portfolio_tail_risk(corr2.latest_leg_probs(now_ns), now_ns)
    tail_fake = rm2.compute_portfolio_tail_risk(
        {f"la{i}": 0.5 for i in range(11)} | {f"lb{i}": 0.5 for i in range(11)}, now_ns
    )
    assert tail_real.var99_usd < tail_fake.var99_usd * 0.5

    # 3. Collateral Return integer top-level pUSD string ("5" -> 5_000_000 e6, NOT 5)
    plan = parse_collateral_return_plan(
        "0x0000000000000000000000000000000000000002",
        {
            "starting_pusd": "5",
            "net_pusd_out": "12",
            "final_pusd": "17",
            "estimated_cost": "0",
            "operations": [{"type": "MERGE", "amount": "12000000"}],
        },
    )
    assert plan.starting_pusd_e6 == 5_000_000
    assert plan.net_pusd_out_e6 == 12_000_000
    assert plan.operations[0].amount_e6 == 12_000_000
