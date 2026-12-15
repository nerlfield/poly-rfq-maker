"""The report, ledger and charts must describe the same decisions."""

from dataclasses import replace

import pytest

from poly_rfq.backtest import desk_analysis
from poly_rfq.types import LegBook, LegMeta, RFQRequest, RFQTrade, Settlement
from scripts.desk_backtest_charts import make_figures
from scripts.desk_backtest_report import render_backtest

T = 1_800_000_000_000_000_000
MS = 10**6


@pytest.fixture
def replay(monkeypatch):
    legs = ("alpha", "beta")
    req = RFQRequest(
        "req1",
        "test",
        "combo",
        "yes",
        "no",
        legs,
        "BUY",
        requested_value_e6=20_000_000,
        submission_deadline_ms=T // MS + 150,
        recv_ts_ns=T,
    )
    trade = RFQTrade(
        "req1",
        "test",
        "combo",
        legs,
        "BUY",
        "YES",
        650_000,
        2_000_000,
        executed_at_ms=T // MS + 400,
        recv_ts_ns=T + 500 * MS,
    )
    st = Settlement(
        "combo",
        legs,
        (1.0, 0.5),
        0.5,
        0.5,
        "PARTIAL_50_50",
        resolved_at_ms=T // MS + 700,
        recv_ts_ns=T + 800 * MS,
    )
    events = (
        [(T - MS, LegMeta(pid, f"condition-{pid}", event_id=f"event-{pid}")) for pid in legs]
        + [
            (
                T,
                LegBook(
                    pid,
                    best_bid=0.49,
                    best_ask=0.51,
                    spread=0.02,
                    bid_depth_100=200,
                    ask_depth_100=200,
                    vwap_mid_100=0.5,
                    recv_ts_ns=T,
                ),
            )
            for pid in legs
        ]
        + [
            (T, req),
            (T, req),  # duplicate
            (T, replace(req, rfq_id="outbid")),
            (T, replace(req, rfq_id="untraded")),
            (trade.recv_ts_ns, trade),
            (trade.recv_ts_ns, replace(trade, rfq_id="outbid", blended_price_e6=120_000)),
            (st.recv_ts_ns, st),
            (T + 900 * MS, replace(req, rfq_id="late", recv_ts_ns=T + 900 * MS)),
        ]
    )
    monkeypatch.setattr(
        desk_analysis, "observed_events", lambda root, end: (e for e in events if e[0] <= end)
    )
    return desk_analysis.run_analysis("unused", end_ns=T + 1000 * MS)


def test_day2_includes_untraded_requests_and_recomputes_all_scenarios(replay):
    assert replay["raw"]["RFQRequest"] == 5
    assert replay["verification"]["changed"] == {"RFQTrade": 2, "Settlement": 1, "RFQRequest": 1}
    assert replay["verification"]["prefix"]["quotes"] == 3
    assert len(replay["strategies"]) == 9
    primary = replay["strategies"]["m7"]
    assert primary["summary"]["counts"]["received"] == 4
    assert primary["pending"] == primary["outbid"] == 1
    assert len(primary["fills"]) == primary["summary"]["settled_fills"] == 1
    assert primary["fills"][0]["realized_pnl"] == pytest.approx(-0.475)
    s = primary["summary"]
    assert s["total_volume_shares"] == pytest.approx(2.0)
    assert s["total_volume_notional_usd"] == pytest.approx(2.0 * primary["fills"][0]["quote_p"], abs=0.01)
    assert s["total_collateral_usd"] == pytest.approx(1.48)
    assert s["ev_per_share_all_cents"] == pytest.approx(primary["fills"][0]["exp_edge"] / 2.0 * 100.0, abs=0.01)
    assert s["roi_realized_bankroll_pct"] == pytest.approx(-0.475 / 50_000 * 100, abs=1e-4)
    figures = make_figures(replay)
    assert set(figures) == {"comparison", "pnl", "exposure", "breakdown", "sensitivity"}
    assert figures["pnl"].axes[0].lines[0].get_ydata()[-1] == pytest.approx(-0.475)
    html = render_backtest(replay, {k: f"<img id='{k}'>" for k in figures})
    assert "−$0.48" in html and "4 RFQs" in html
    assert html.count("<img ") == 5
    assert all(s["label"] in html for s in replay["strategies"].values())


@pytest.mark.parametrize("corrupt", ["settled", "price", "cash", "scenario", "timing", "drawdown"])
def test_do_not_publish_an_inconsistent_run(replay, corrupt):
    desk = replay["strategies"]["m7"]
    if corrupt == "settled":
        desk["fills"][0]["settled"] = False
    elif corrupt == "price":
        desk["summary"]["realized_pnl_usd"] += 0.02
    elif corrupt == "cash":
        desk["cash"] += 0.01
    elif corrupt == "scenario":
        del replay["strategies"]["empirical"]
    elif corrupt == "timing":
        desk["fills"][0]["submitted_ns"] = T + 501 * MS
    else:
        desk["summary"]["max_downswing_usd"] += 10
    with pytest.raises(ValueError):
        desk_analysis.validate_result(replay)


def test_match_concentration_counts_a_ticket_once_even_for_repeated_legs(replay):
    from scripts.desk_backtest_report import match_attribution

    models = replay["strategies"]
    models["naive"]["fills"][0].update(match_keys=["match", "match"], realized_pnl=10)
    models["m7"]["fills"][0].update(match_keys=["match", "other"], realized_pnl=-5)
    models["m7"]["fills"].append(dict(settled=False, match_keys=["match"], realized_pnl=100))
    models["m7"]["fills"].append(dict(settled=True, match_keys=["other"], realized_pnl=3))
    match, rows = match_attribution(dict(reversed(models.items())))
    assert match == "match"
    assert rows[0] == {"Strategy": "M7", "Tickets": 1, "On match": -5, "Remaining": 3}
    assert rows[1] == {"Strategy": "Naive", "Tickets": 1, "On match": 10, "Remaining": 0}


def test_empirical_desk_marks_open_same_game_with_empirical_copula():
    from poly_rfq.backtest.empirical_copula import price_empirical_copula
    from poly_rfq.execution.paper_desk import TrackedFill

    desk = desk_analysis.make_desk("empirical")
    m1 = LegMeta(
        "p1", "c1", outcome_side="Yes", event_id="ev1", category="sports",
        subtype="both_teams_to_score", slug="epl-ars-che-2026-12-10-btts",
        title="Arsenal vs Chelsea: Both Teams to Score",
    )
    m2 = LegMeta(
        "p2", "c2", outcome_side="Over", event_id="ev2", category="sports",
        subtype="total", line_value=2.5, slug="epl-ars-che-2026-12-10-total-2pt5",
        title="Arsenal vs Chelsea: O/U 2.5",
    )
    b1 = LegBook("p1", best_bid=0.64, best_ask=0.66, spread=0.02, vwap_mid_100=0.65, recv_ts_ns=T)
    b2 = LegBook("p2", best_bid=0.65, best_ask=0.67, spread=0.02, vwap_mid_100=0.66, recv_ts_ns=T)
    fill = TrackedFill(
        fill_id="e1", quote_id="q1", rfq_id="r1", condition_id="cond", direction="BUY",
        leg_ids=("p1", "p2"), match_keys=("slug:epl-ars-che-2026-12-10",) * 2,
        market_type="soccer", n_legs=2, has_se=True, model_tag="empirical",
        fair_p=0.50, quote_p=0.53, trade_p=0.55, winner_curse_gap=0.05, fill_latency_ms=1000.0,
        shares=10.0, coll=4.7, exp_edge=0.3, filled_ts_ns=T, l_map={}, m_map={},
    )
    desk.open_fills.append(fill)
    desk.update_open_marks(
        {"p1": b1, "p2": b2},
        leg_metas={"p1": m1, "p2": m2},
        now_ns=T,
    )
    expected = price_empirical_copula([m1, m2], [0.65, 0.66], compute_sensitivities=False).fair_prob
    assert fill.last_mark_yes == pytest.approx(expected, abs=1e-9)
