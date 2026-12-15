"""Submission, attribution, size and collateral invariants on the desk and replay."""

from dataclasses import replace

import pytest

from poly_rfq.backtest.fill_model import check_deadline_slack_ms, evaluate_empirical_fill
from poly_rfq.config import AppConfig
from poly_rfq.execution.paper_desk import StrategyTracker
from poly_rfq.fixed_point import SCALE
from poly_rfq.pricing.physics import Soccer4DCalibrator
from poly_rfq.types import LegMeta, QuoteDecision, RFQRequest, RFQTrade

MS = 1_000_000
T = 10_000 * MS
REQ = RFQRequest(
    "request",
    "user",
    "combo",
    "yes",
    "no",
    ("a", "b"),
    "BUY",
    requested_value_e6=200 * SCALE,
    submission_deadline_ms=10_400,
    recv_ts_ns=T,
)
TRADE = RFQTrade(
    "request",
    "user",
    "combo",
    ("b", "a"),
    "BUY",
    "YES",
    500_000,
    1_000_001,
    10_100,
    T + 150 * MS,
)


def _quote(desk, req=REQ, *, ready=T, same_match=False):
    metas = [LegMeta(pid, event_id="shared" if same_match else pid) for pid in req.leg_position_ids]
    return desk.evaluate_rfq(
        req,
        metas,
        [0.5, 0.5],
        [0.02, 0.02],
        [0.0, 0.0],
        calibrator=Soccer4DCalibrator(),
        match_legs_provider=lambda _: metas,
        leg_books={},
        now_ns=req.recv_ts_ns,
        clock_ns=lambda: ready,
    )


@pytest.mark.parametrize("deadline", [0, 9999, 10_000, 10_050])
def test_missing_expired_and_insufficient_deadlines_do_not_reserve(deadline):
    req = replace(REQ, submission_deadline_ms=deadline)
    # Explicit deadline guard rejects when opted in; default location-agnostic mode ignores location slack
    desk = StrategyTracker("m7", latency_guard_ms=50.0, enforce_deadline=True)
    assert _quote(desk, req)["reason"] == "MISSED_DEADLINE"
    assert check_deadline_slack_ms(req, 10, network_rtt_ms=40)[0] is False
    assert not desk.pending and not desk.pend_coll
    default_desk = StrategyTracker("m7")
    assert _quote(default_desk, req)["accepted"]


def test_time_spent_evaluating_counts_toward_both_deadline_and_fill_guard():
    desk = StrategyTracker("m7", latency_guard_ms=50.0, enforce_deadline=True)
    assert _quote(desk, ready=T + 350 * MS)["reason"] == "MISSED_DEADLINE"
    assert not desk.pending and not desk.pend_leg_gross
    assert _quote(desk, ready=T + 60 * MS)["accepted"]
    assert desk.on_rfq_trade(TRADE, now_ns=TRADE.recv_ts_ns) is None
    assert len(desk.pending) == 1


def test_exact_trade_identity_partial_size_and_outbid_release():
    desk = StrategyTracker("m7")
    assert _quote(desk)["accepted"]
    assert not _quote(desk)["accepted"]
    for bad in (
        replace(TRADE, rfq_id="other"),
        replace(TRADE, condition_id="unrelated"),
        replace(TRADE, leg_position_ids=("a", "c")),
        replace(TRADE, direction="SELL"),
        replace(TRADE, size_e6=0),
        replace(TRADE, recv_ts_ns=T - 10 * MS),
    ):
        assert desk.on_rfq_trade(bad, now_ns=TRADE.recv_ts_ns) is None
        assert len(desk.pending) == 1
    fill = desk.on_rfq_trade(TRADE, now_ns=TRADE.recv_ts_ns)
    assert fill.shares == 1.000001
    assert fill.coll == 0.737501
    assert not desk.pending and not desk.pend_leg_gross and not desk.pend_mk
    assert desk.cash + desk.exec_locked == pytest.approx(desk.initial_cash, abs=1e-8)
    assert desk.on_rfq_trade(TRADE, now_ns=TRADE.recv_ts_ns) is None

    desk = StrategyTracker("m7")
    assert _quote(desk)["accepted"]
    lost = replace(TRADE, blended_price_e6=200_000)
    assert desk.on_rfq_trade(lost, now_ns=lost.recv_ts_ns) is None
    assert desk.counts["expired"] == 1
    assert not desk.pending and not desk.pend_leg_gross and not desk.pend_mk


@pytest.mark.parametrize("direction", ["BUY", "SELL"])
def test_minimum_does_not_enlarge_small_requests(direction):
    desk = StrategyTracker("m7")
    req = replace(REQ, direction=direction, size_unit="shares", requested_value_e6=5 * SCALE - 1)
    assert _quote(desk, req)["reason"] == "SIZE_BELOW_MINIMUM"
    assert not desk.pending
    assert _quote(desk, replace(req, requested_value_e6=5 * SCALE))["accepted"]
    assert next(iter(desk.pending.values())).shares == 5


def test_full_collateral_on_shared_leg_across_opposing_offers_and_checkpoint():
    desk = StrategyTracker("m7", pending_reserve_weight=0, max_leg_risk=100)
    assert _quote(desk)["accepted"]
    first = next(iter(desk.pending.values()))
    assert first.coll == pytest.approx(100, abs=1e-6)
    assert desk.pend_leg_gross == {"a": first.coll, "b": first.coll}
    other = replace(
        REQ, rfq_id="opposite", leg_position_ids=("a", "c"), direction="SELL", size_unit="shares"
    )
    assert _quote(desk, other)["reason"] == "RISK_OR_CAPITAL_LIMIT"
    trade = replace(TRADE, size_e6=1_000 * SCALE)
    fill = desk.on_rfq_trade(trade, now_ns=trade.recv_ts_ns)
    checkpoint = desk.to_checkpoint()
    # Legacy checkpoints divided each ticket between the legs.
    old = checkpoint["all_fills"][0]
    old["l_map"] = dict.fromkeys(fill.leg_ids, fill.coll / 2)
    old["m_map"] = dict.fromkeys(fill.match_keys, fill.coll / 2)
    restored = StrategyTracker("m7", max_leg_risk=100)
    restored.load_checkpoint(checkpoint)
    assert restored.leg_gross == dict.fromkeys(fill.leg_ids, fill.coll)
    assert restored.mk_exp == dict.fromkeys(fill.match_keys, fill.coll)
    assert (
        _quote(restored, replace(other, recv_ts_ns=trade.recv_ts_ns))["reason"]
        == "RISK_OR_CAPITAL_LIMIT"
    )
    restored.settle_resolved_legs({"a": 1.0, "b": 0.0}, now_ns=T + 300 * MS)
    assert not restored.leg_gross and not restored.leg_exp and not restored.mk_exp
    assert restored.cash == pytest.approx(restored.initial_cash + restored.realized_pnl, abs=1e-8)


def test_distinct_legs_same_match_count_once_and_expiry_returns_capacity():
    desk = StrategyTracker("test", mode="naive", max_match_risk=120, max_single_coll=80)
    assert _quote(desk, same_match=True)["accepted"]
    assert list(desk.pend_mk.values()) == [80]
    second = replace(REQ, rfq_id="other", leg_position_ids=("c", "d"))
    assert _quote(desk, second, same_match=True)["accepted"]
    assert list(desk.pend_mk.values()) == [120]
    assert desk.pend_coll == 120
    assert len(desk.expire_pending(T + desk.quote_ttl_ns)) == 2
    assert not desk.pend_mk and not desk.pend_leg_gross and not desk.pend_coll


def test_hard_limit_counts_all_pending_even_when_pricing_weight_is_zero():
    desk = StrategyTracker("m7", max_port_locked=100, pending_reserve_weight=0)
    assert _quote(desk)["accepted"]
    second = replace(REQ, rfq_id="other", leg_position_ids=("c", "d"))
    assert _quote(desk, second)["reason"] == "RISK_OR_CAPITAL_LIMIT"
    assert desk.summary_dict()["reserved_usd"] == 100


def test_empirical_matching_uses_exact_request_and_receipt_time():
    cfg = AppConfig()
    decision = QuoteDecision("request", True, "OK", "BUY", 0.25, 270_000, 5 * SCALE)

    def evaluate(trade):
        return evaluate_empirical_fill(
            REQ,
            decision,
            trade,
            bt_cfg=cfg.backtest,
            exec_cfg=cfg.execution,
        )

    assert evaluate(replace(TRADE, rfq_id="other")).outcome == "EXPIRED"
    assert evaluate(replace(TRADE, executed_at_ms=9_999)).outcome == "EXPIRED"
    actual = evaluate(TRADE)
    assert actual.exec_ts_ns == TRADE.recv_ts_ns
    assert actual.fill_size_e6 == TRADE.size_e6


def test_legacy_fills_regain_match_limit_when_catalog_returns():
    desk = StrategyTracker("m7")
    assert _quote(desk)["accepted"]
    fill = desk.on_rfq_trade(TRADE, now_ns=TRADE.recv_ts_ns)
    checkpoint = desk.to_checkpoint()
    del checkpoint["all_fills"][0]["match_keys"]
    desk.load_checkpoint(checkpoint)
    assert desk.mk_exp == {"pid:a": fill.coll, "pid:b": fill.coll}
    for pid in ("b", "a", "b"):
        desk.restore_match_key(pid, "same-game")
    assert desk.mk_exp == {"same-game": fill.coll}
    assert desk.leg_gross == {"a": fill.coll, "b": fill.coll}
    assert desk.summary_dict()["free_cash_usd"] == round(desk.cash, 2)
    desk.settle_resolved_legs({"a": 0, "b": 1}, now_ns=T + 300 * MS)
    assert not desk.mk_exp


def test_replay_withholds_confirmation_books_and_excludes_misses_from_quotes():
    from poly_rfq.backtest.metrics import build_backtest_report
    from poly_rfq.backtest.replay import ReplayDataset, ReplayEngine
    from poly_rfq.types import LegBook

    legs = {pid: LegMeta(pid, event_id=pid, category="sports") for pid in ("a", "b")}
    books = [
        LegBook(
            pid,
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.5,
            bid_depth_100=500,
            ask_depth_100=500,
            recv_ts_ns=T - 10 * MS,
        )
        for pid in legs
    ]
    books.append(
        replace(
            books[0],
            best_bid=0.89,
            best_ask=0.91,
            vwap_mid_100=0.90,
            recv_ts_ns=T - MS,
            observed_ts_ns=T + 100 * MS,
        )
    )
    late = replace(REQ, rfq_id="late", recv_ts_ns=T + MS, submission_deadline_ms=10_000)
    data = ReplayDataset(legs, books, [REQ, late], {}, {"request": TRADE}, [])
    result = ReplayEngine(AppConfig()).run(data)
    assert result.records[0].decision.fair_price == pytest.approx(0.25)
    assert result.records[0].fill.ts_ns == TRADE.recv_ts_ns
    assert not result.records[1].decision.accepted
    report = build_backtest_report(result)
    assert report.rfqs_quoted == report.rfqs_missed_deadline == 1
    assert report.deadline_miss_rate == 0.5
