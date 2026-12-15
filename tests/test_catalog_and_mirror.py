"""Unit tests for MarketCatalog complement lookup, YES/NO book mirroring, and causal replay mirroring."""

from __future__ import annotations

from dataclasses import replace

import pytest

from poly_rfq.backtest.desk_replay import replay_desk
from poly_rfq.config import FeedsConfig
from poly_rfq.execution.paper_desk import StrategyTracker
from poly_rfq.feeds.catalog import MarketCatalog
from poly_rfq.feeds.clob_ws import ClobMarketListener, mirror_leg_book
from poly_rfq.types import BookLevel, LegBook, LegMeta, RFQRequest


def _meta(pid: str, cid: str, side: str, title: str = "Will Team A win on 2026-12-14?") -> LegMeta:
    return LegMeta(
        leg_position_id=pid,
        leg_condition_id=cid,
        outcome_side=side,
        event_id="ev-1",
        neg_risk_market_id="",
        category="sports",
        subtype="moneyline",
        entity="Team A",
        direction_sign=1 if side == "Yes" else -1,
        line_value=None,
        slug="epl-ars-che-2026-12-14-ars",
        title=title,
        tags=("sports", "soccer"),
        combo_status="active",
        end_ts_ms=2_000_000_000_000,
        is_live=False,
        half_split_prob=0.0,
    )


def test_catalog_complement_lookup_exact_binary_pair() -> None:
    cat = MarketCatalog(max_legs=10)
    cat.upsert_leg(_meta("pos_yes", "cond_1", "Yes"))
    assert cat.get_complement_position_id("pos_yes") is None

    cat.upsert_leg(_meta("pos_no", "cond_1", "No"))
    assert cat.get_complement_position_id("pos_yes") == "pos_no"
    assert cat.get_complement_position_id("pos_no") == "pos_yes"

    # Non-binary condition (3 tokens) must NOT return a complement
    cat.upsert_leg(_meta("pos_3", "cond_1", "Other"))
    assert cat.get_complement_position_id("pos_yes") is None


def test_mirror_leg_book_l2_and_summary_exact() -> None:
    # Full L2 book
    l2 = LegBook(
        leg_position_id="yes_1",
        bids=(BookLevel(0.48, 200.0), BookLevel(0.47, 500.0)),
        asks=(BookLevel(0.49, 300.0), BookLevel(0.50, 400.0)),
        best_bid=0.48,
        best_ask=0.49,
        vwap_mid_100=0.485,
        vwap_mid_250=0.485,
        microprice=0.484,
        bid_depth_100=96.0,
        ask_depth_100=147.0,
        spread=0.01,
        last_trade_price=0.48,
        tick_size=0.01,
        exchange_ts_ms=1000,
        recv_ts_ns=5_000_000_000,
        observed_ts_ns=5_000_000_000,
        conn_id="clob-0",
    )
    mir = mirror_leg_book(l2, "no_1")
    assert mir.leg_position_id == "no_1"
    assert mir.best_bid == pytest.approx(0.51)
    assert mir.best_ask == pytest.approx(0.52)
    assert mir.spread == pytest.approx(0.01)
    assert mir.bids[0] == BookLevel(0.51, 300.0)
    assert mir.asks[0] == BookLevel(0.52, 200.0)
    assert mir.last_trade_price == pytest.approx(0.52)
    assert mir.recv_ts_ns == l2.recv_ts_ns

    # Parquet summary book (empty bids/asks tuples)
    summary = LegBook(
        leg_position_id="yes_1",
        best_bid=0.27,
        best_ask=0.99,
        vwap_mid_100=0.63,
        vwap_mid_250=0.62,
        microprice=0.63,
        bid_depth_100=50.0,
        ask_depth_100=120.0,
        spread=0.72,
        recv_ts_ns=6_000_000_000,
        observed_ts_ns=6_000_000_000,
    )
    mir_s = mirror_leg_book(summary, "no_1")
    assert mir_s.best_bid == pytest.approx(0.01)
    assert mir_s.best_ask == pytest.approx(0.73)
    assert mir_s.vwap_mid_100 == pytest.approx(0.37)
    assert mir_s.vwap_mid_250 == pytest.approx(0.38)
    assert mir_s.bid_depth_100 == 120.0
    assert mir_s.ask_depth_100 == 50.0


def test_clob_listener_dedup_complements_and_mirror_get_book() -> None:
    cat = MarketCatalog(max_legs=100)
    cat.upsert_leg(_meta("pid_a", "cond_x", "Yes"), clob_token_id="tok_a")
    cat.upsert_leg(_meta("pid_b", "cond_x", "No"), clob_token_id="tok_b")

    cfg = FeedsConfig(
        clob_ws_tokens_per_socket=10,
        clob_ws_max_sockets=1,
        clob_ws_max_tracked_legs=10,
        clob_ws_dedup_complements=True,
    )
    updates: list[LegBook] = []
    listener = ClobMarketListener(cfg, cat, on_book_update=updates.append)

    added = listener.request_subscribe_position_ids(["pid_a", "pid_b"])
    assert added == 1
    assert listener.subscribed_token_count == 1

    # Feed a book snapshot for tok_a -> get_leg_book(pid_b) must return exact 1-p mirror!
    listener._apply_event_dict(
        {
            "event_type": "book",
            "asset_id": "tok_a",
            "bids": [{"price": "0.58", "size": "200"}],
            "asks": [{"price": "0.61", "size": "200"}],
            "timestamp": "1700000000000",
        },
        recv_ts_ns=1_700_000_000_000_000_000,
        conn_id="clob-0",
    )
    ba = listener.get_leg_book("pid_a")
    bb = listener.get_leg_book("pid_b")
    assert ba is not None and bb is not None
    assert ba.best_bid == pytest.approx(0.58) and ba.best_ask == pytest.approx(0.61)
    assert bb.best_bid == pytest.approx(0.39) and bb.best_ask == pytest.approx(0.42)
    # Both direct and mirrored callbacks fired for jump tracking
    assert {b.leg_position_id for b in updates} == {"pid_a", "pid_b"}


def test_replay_desk_mirrors_complement_book_causally() -> None:
    t0 = 1_796_900_000_000_000_000
    m1_yes = _meta("leg1_yes", "c1", "Yes", "Will Arsenal win on 2026-12-14?")
    m1_no = _meta("leg1_no", "c1", "No", "Will Arsenal win on 2026-12-14?")
    m2_yes = replace(_meta("leg2_yes", "c2", "Yes", "Will Chelsea win on 2026-12-14?"), event_id="ev-2", slug="epl-che-liv-2026-12-14-che")

    # Only leg1_yes and leg2_yes have recorded books; RFQ asks for leg1_no + leg2_yes!
    b1 = LegBook("leg1_yes", best_bid=0.69, best_ask=0.71, vwap_mid_100=0.70, microprice=0.70, bid_depth_100=200.0, ask_depth_100=200.0, recv_ts_ns=t0 + 10, observed_ts_ns=t0 + 10)
    b2 = LegBook("leg2_yes", best_bid=0.59, best_ask=0.61, vwap_mid_100=0.60, microprice=0.60, bid_depth_100=200.0, ask_depth_100=200.0, recv_ts_ns=t0 + 20, observed_ts_ns=t0 + 20)
    rfq = RFQRequest(
        rfq_id="rfq-mir-1",
        requestor_public_id="user-1",
        condition_id="combo-1",
        yes_position_id="cy",
        no_position_id="cn",
        leg_position_ids=("leg1_no", "leg2_yes"),
        direction="BUY",
        side="YES",
        size_unit="notional",
        requested_value_e6=50_000_000,
        submission_deadline_ms=(t0 + 1_000_000_000) // 1_000_000,
        recv_ts_ns=t0 + 100,
    )
    events = [
        (t0 + 1, m1_yes),
        (t0 + 2, m1_no),
        (t0 + 3, m2_yes),
        (t0 + 10, b1),
        (t0 + 20, b2),
        (t0 + 100, rfq),
    ]
    tracker = StrategyTracker("m7", is_primary=True)
    decisions: list[dict] = []
    replay_desk(events, tracker=tracker, on_decision=lambda _r, d: decisions.append(d))
    assert len(decisions) == 1
    assert decisions[0]["accepted"] is True
    # leg1_no fair = 1 - 0.70 = 0.30; leg2_yes fair = 0.60 -> joint = 0.18
    assert decisions[0]["fair_p"] == pytest.approx(0.18, abs=1e-4)


def test_end_ts_ms_live_kickoff_guard_and_dota2_sport_tag() -> None:
    from poly_rfq.pricing.physics import parse_sport_from_meta

    dota = replace(_meta("d1", "cd1", "Team Yandex", "Game Handicap: TY (-1.5) vs 1win (+1.5)"), slug="dota2-ty-1win-2026-12-10")
    assert parse_sport_from_meta(dota) == "esports"

    # Even when Gamma's `is_live` stays False, a sports leg past scheduled `end_ts_ms` is rejected!
    t0 = 1_796_900_000_000_000_000
    m1 = replace(_meta("l1", "c1", "Yes"), end_ts_ms=(t0 // 1_000_000) - 60_000, is_live=False)
    m2 = replace(_meta("l2", "c2", "Yes"), event_id="ev-2", slug="epl-che-liv-2026-12-14-che", end_ts_ms=(t0 // 1_000_000) + 3_600_000, is_live=False)
    b1 = LegBook("l1", best_bid=0.49, best_ask=0.51, vwap_mid_100=0.50, microprice=0.50, bid_depth_100=200.0, ask_depth_100=200.0, recv_ts_ns=t0 + 10, observed_ts_ns=t0 + 10)
    b2 = LegBook("l2", best_bid=0.59, best_ask=0.61, vwap_mid_100=0.60, microprice=0.60, bid_depth_100=200.0, ask_depth_100=200.0, recv_ts_ns=t0 + 20, observed_ts_ns=t0 + 20)
    rfq = RFQRequest(
        rfq_id="rfq-live-kickoff",
        requestor_public_id="user-1",
        condition_id="combo-live",
        yes_position_id="cy",
        no_position_id="cn",
        leg_position_ids=("l1", "l2"),
        direction="BUY",
        side="YES",
        size_unit="notional",
        requested_value_e6=50_000_000,
        submission_deadline_ms=(t0 + 1_000_000_000) // 1_000_000,
        recv_ts_ns=t0 + 100,
    )
    events = [(t0 + 1, m1), (t0 + 2, m2), (t0 + 10, b1), (t0 + 20, b2), (t0 + 100, rfq)]
    guarded = StrategyTracker("m7", is_primary=True, reject_live_toxicity=True)
    unguarded = StrategyTracker("no_live", is_primary=False, reject_live_toxicity=False)
    replay_desk(events, tracker=guarded, shadows=[unguarded])
    assert guarded.rejects == {"LIVE_IN_PLAY_TOXICITY": 1}
    assert unguarded.counts["quoted"] == 1


def test_empirical_copula_does_not_mutate_cached_parsed_leg() -> None:
    from poly_rfq.backtest.empirical_copula import price_empirical_copula
    from poly_rfq.pricing.physics import parse_leg_meta

    m1 = replace(
        _meta("sp1", "csp1", "Yes", "Game Handicap: Arsenal (-1.5) vs Chelsea (+1.5)"),
        subtype="spread",
        slug="epl-ars-che-2026-12-14-hcap",
    )
    m2 = replace(
        _meta("ml1", "cml1", "Yes", "Will Arsenal win on 2026-12-14?"),
        subtype="moneyline",
        slug="epl-ars-che-2026-12-14-ars",
    )
    before = parse_leg_meta(m1)
    assert before.clean_st == "spread"
    assert before.sport == "soccer"
    price_empirical_copula([m1, m2], [0.40, 0.65], compute_sensitivities=False)
    after = parse_leg_meta(m1)
    assert after == before
    assert after.clean_st == "spread"
    assert after.sport == "soccer"


def test_strict_15s_stale_book_and_kickoff_ttl_and_unknown_kickoff_guards() -> None:
    t0 = 1_796_900_000_000_000_000
    future_ms = (t0 // 1_000_000) + 3_600_000
    m1 = replace(_meta("l1", "c1", "Yes"), end_ts_ms=future_ms, is_live=False)
    m2 = replace(_meta("l2", "c2", "Yes"), event_id="ev-2", slug="epl-che-liv-2026-12-14-che", end_ts_ms=future_ms, is_live=False)

    def _rfq(rid: str, ts: int) -> RFQRequest:
        return RFQRequest(
            rfq_id=rid,
            requestor_public_id="user-1",
            condition_id="combo-strict",
            yes_position_id="cy",
            no_position_id="cn",
            leg_position_ids=("l1", "l2"),
            direction="BUY",
            side="YES",
            size_unit="notional",
            requested_value_e6=50_000_000,
            submission_deadline_ms=(ts + 1_000_000_000) // 1_000_000,
            recv_ts_ns=ts,
        )

    # 1. Book age 15.1s -> rejected as STALE_LEG; book age 14.9s -> accepted
    b1_stale = LegBook("l1", best_bid=0.49, best_ask=0.51, vwap_mid_100=0.50, microprice=0.50, bid_depth_100=200.0, ask_depth_100=200.0, recv_ts_ns=t0, observed_ts_ns=t0)
    b2_fresh = LegBook("l2", best_bid=0.59, best_ask=0.61, vwap_mid_100=0.60, microprice=0.60, bid_depth_100=200.0, ask_depth_100=200.0, recv_ts_ns=t0 + 15_000_000_000, observed_ts_ns=t0 + 15_000_000_000)
    trk_stale = StrategyTracker("m7", is_primary=True)
    replay_desk(
        [(t0 - 10, m1), (t0 - 9, m2), (t0, b1_stale), (t0 + 15_000_000_000, b2_fresh), (t0 + 15_100_000_000, _rfq("rfq-stale", t0 + 15_100_000_000))],
        tracker=trk_stale,
    )
    assert trk_stale.rejects == {"STALE_LEG": 1}

    trk_ok = StrategyTracker("m7", is_primary=True)
    replay_desk(
        [(t0 - 10, m1), (t0 - 9, m2), (t0, b1_stale), (t0 + 14_800_000_000, replace(b2_fresh, recv_ts_ns=t0 + 14_800_000_000, observed_ts_ns=t0 + 14_800_000_000)), (t0 + 14_900_000_000, _rfq("rfq-ok", t0 + 14_900_000_000))],
        tracker=trk_ok,
    )
    assert trk_ok.counts["quoted"] == 1

    # 2. Sports leg with unknown kickoff (end_ts_ms=0) -> LIVE_IN_PLAY_TOXICITY
    m1_unk = replace(m1, end_ts_ms=0)
    trk_unk = StrategyTracker("m7", is_primary=True)
    replay_desk(
        [(t0, m1_unk), (t0 + 1, m2), (t0 + 10, replace(b1_stale, recv_ts_ns=t0 + 10, observed_ts_ns=t0 + 10)), (t0 + 11, replace(b2_fresh, recv_ts_ns=t0 + 11, observed_ts_ns=t0 + 11)), (t0 + 100, _rfq("rfq-unk", t0 + 100))],
        tracker=trk_unk,
    )
    assert trk_unk.rejects == {"LIVE_IN_PLAY_TOXICITY": 1}

    # 3. Sports leg kicking off within quote TTL (10s ahead < 25s TTL) -> LIVE_IN_PLAY_TOXICITY
    m1_soon = replace(m1, end_ts_ms=(t0 // 1_000_000) + 10_000)
    trk_soon = StrategyTracker("m7", is_primary=True)
    replay_desk(
        [(t0, m1_soon), (t0 + 1, m2), (t0 + 10, replace(b1_stale, recv_ts_ns=t0 + 10, observed_ts_ns=t0 + 10)), (t0 + 11, replace(b2_fresh, recv_ts_ns=t0 + 11, observed_ts_ns=t0 + 11)), (t0 + 100, _rfq("rfq-soon", t0 + 100))],
        tracker=trk_soon,
    )
    assert trk_soon.rejects == {"LIVE_IN_PLAY_TOXICITY": 1}

    # 4. Pre-kickoff 30-minute cutoff (live paper desk): 29m -> PRE_KICKOFF_CUTOFF, 31m -> quoted
    m1_29m = replace(m1, end_ts_ms=(t0 // 1_000_000) + 29 * 60_000)
    trk_29m = StrategyTracker("m7", is_primary=True, pre_kickoff_cutoff_s=1800.0)
    replay_desk(
        [(t0, m1_29m), (t0 + 1, m2), (t0 + 10, replace(b1_stale, recv_ts_ns=t0 + 10, observed_ts_ns=t0 + 10)), (t0 + 11, replace(b2_fresh, recv_ts_ns=t0 + 11, observed_ts_ns=t0 + 11)), (t0 + 100, _rfq("rfq-29m", t0 + 100))],
        tracker=trk_29m,
    )
    assert trk_29m.rejects == {"PRE_KICKOFF_CUTOFF": 1}

    m1_31m = replace(m1, end_ts_ms=(t0 // 1_000_000) + 31 * 60_000)
    trk_31m = StrategyTracker("m7", is_primary=True, pre_kickoff_cutoff_s=1800.0)
    replay_desk(
        [(t0, m1_31m), (t0 + 1, m2), (t0 + 10, replace(b1_stale, recv_ts_ns=t0 + 10, observed_ts_ns=t0 + 10)), (t0 + 11, replace(b2_fresh, recv_ts_ns=t0 + 11, observed_ts_ns=t0 + 11)), (t0 + 100, _rfq("rfq-31m", t0 + 100))],
        tracker=trk_31m,
    )
    assert trk_31m.counts["quoted"] == 1


def test_parse_gamma_market_legs_causal_kickoff_esports_and_tennis() -> None:
    from poly_rfq.feeds.catalog import parse_gamma_market_legs

    # Esports: endDate is +6h past kickoff -> must use gameStartTime!
    dota_mkt = {
        "conditionId": "0xdota",
        "positionIds": '["p1", "p2"]',
        "clobTokenIds": '["c1", "c2"]',
        "outcomes": '["Amaru", "old blood"]',
        "slug": "dota2-amaru-oldblo-2026-12-10-game2",
        "question": "Dota 2: Amaru vs old blood - Game 2 Winner",
        "sportsMarketType": "moneyline",
        "gameStartTime": "2026-12-10 19:20:00+00",
        "endDate": "2026-12-11T01:20:00Z",
        "events": [{"id": "99", "live": False, "startTime": "2026-12-10T19:20:00Z"}],
    }
    legs = parse_gamma_market_legs(dota_mkt)
    assert legs and legs[0][0].end_ts_ms == 1_796_930_400_000  # 2026-12-10T19:20:00Z

    # Tennis: endDate is +7d past scheduled kickoff; delayed gameStartTime must NOT cause lookahead!
    itf_mkt = {
        "conditionId": "0xitf",
        "positionIds": '["t1", "t2"]',
        "clobTokenIds": '["tc1", "tc2"]',
        "outcomes": '["Son", "Shah"]',
        "slug": "itf-son1-shah3-2026-12-13",
        "question": "W15 Hua Hin: Ha Yoon Son vs Maahi Shah",
        "sportsMarketType": "moneyline",
        "gameStartTime": "2026-12-13 06:12:49.33+00",
        "endDate": "2026-12-20T04:30:00Z",
        "events": [{"id": "100", "live": False, "startTime": "2026-12-13T06:12:49.33Z"}],
    }
    tlegs = parse_gamma_market_legs(itf_mkt)
    assert tlegs and tlegs[0][0].end_ts_ms == 1_797_136_200_000  # 2026-12-13T04:30:00Z (endDate - 7d)


