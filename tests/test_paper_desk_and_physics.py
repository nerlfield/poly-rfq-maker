"""Comprehensive tests for M7 4D Physics, parser fixes, match_key risk, 50ms fill guard,
hourly JSONL -> Zstd-3 Parquet compaction, WS reconnect recovery, 30m reports, and Web Desk UI.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import aiohttp
import pyarrow.parquet as pq
import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from poly_rfq.config import AppConfig, PolymarketCredentials
from poly_rfq.execution.desk_ui import DeskWebServer
from poly_rfq.execution.paper_desk import (
    HourlyParquetLogger,
    ReportEngine,
    StrategyTracker,
    reconstruct_checkpoint_from_logs,
)
from poly_rfq.feeds.catalog import (
    MarketCatalog,
    infer_entity,
    infer_subtype_and_line,
)
from poly_rfq.feeds.rfq_ws import CombosRFQListener
from poly_rfq.pricing.correlation import CorrelationEstimator
from poly_rfq.pricing.physics import (
    Soccer4DCalibrator,
    extract_match_key,
    price_combo_m7,
)
from poly_rfq.pricing.quoter import QuoteEngine
from poly_rfq.risk.limits import RiskManager
from poly_rfq.risk.portfolio import Portfolio
from poly_rfq.types import BookLevel, LegBook, LegMeta, PendingQuote, RFQRequest, RFQTrade, Settlement


def _make_leg(
    pid: str,
    *,
    cond: str = "",
    event_id: str = "ev1",
    neg_risk_id: str = "",
    slug: str = "epl-ars-che-2026-12-10-btts",
    title: str = "Arsenal vs Chelsea: Both Teams to Score",
    outcome: str = "Yes",
    category: str = "sports",
    subtype: str = "both_teams_to_score",
    entity: str = "",
    sign: int = 1,
    line: float | None = None,
    is_live: bool = False,
) -> LegMeta:
    return LegMeta(
        leg_position_id=pid,
        leg_condition_id=cond or f"c-{pid}",
        outcome_side=outcome,
        event_id=event_id,
        neg_risk_market_id=neg_risk_id,
        category=category,
        subtype=subtype,
        entity=entity,
        direction_sign=sign,
        line_value=line,
        slug=slug,
        title=title,
        tags=("sports", "soccer"),
        combo_status="enabled",
        end_ts_ms=2_000_000_000_000,
        is_live=is_live,
    )


def _make_book(pid: str, mid: float, spread: float = 0.02, now_ns: int = 10_000_000_000) -> LegBook:
    bb = max(0.01, mid - 0.5 * spread)
    ba = min(0.99, mid + 0.5 * spread)
    return LegBook(
        leg_position_id=pid,
        bids=(BookLevel(bb, 500.0),),
        asks=(BookLevel(ba, 500.0),),
        best_bid=bb,
        best_ask=ba,
        vwap_mid_100=mid,
        vwap_mid_250=mid,
        microprice=mid,
        bid_depth_100=100.0,
        ask_depth_100=100.0,
        spread=ba - bb,
        last_trade_price=mid,
        tick_size=0.01,
        exchange_ts_ms=now_ns // 1_000_000,
        recv_ts_ns=now_ns - 500_000_000,
        conn_id="test",
    )


def _make_rfq(
    rfq_id: str,
    legs: tuple[str, ...],
    *,
    cond_id: str = "combo-cond-1",
    direction: str = "BUY",
    notional_usd: float = 200.0,
    now_ns: int = 10_000_000_000,
) -> RFQRequest:
    return RFQRequest(
        rfq_id=rfq_id,
        requestor_public_id="user-1",
        condition_id=cond_id,
        yes_position_id="yes-1",
        no_position_id="no-1",
        leg_position_ids=legs,
        direction="BUY" if direction == "BUY" else "SELL",
        side="YES",
        size_unit="notional",
        requested_value_e6=int(notional_usd * 1_000_000),
        submission_deadline_ms=now_ns // 1_000_000 + 5000,
        exchange_ts_ms=now_ns // 1_000_000,
        recv_ts_ns=now_ns,
        conn_id="rfq-0",
        session_id="test",
    )


# ---------------------------------------------------------------------------
# 1. Parser Fixes & Canonical match_key Tests
# ---------------------------------------------------------------------------


def test_catalog_parser_fixes_edge_cases() -> None:
    # 1st Half must NOT parse "1" as line_value
    sub, line = infer_subtype_and_line(
        sports_market_type="",
        slug="epl-ars-che-2026-12-10-1h-total-2pt5",
        title="Arsenal vs Chelsea: 1st Half O/U 2.5",
        category="sports",
    )
    assert sub == "total"
    assert line == pytest.approx(2.5)

    # Team year (Como 1907) must NOT parse 1907.0 as line_value
    sub2, line2 = infer_subtype_and_line(
        sports_market_type="",
        slug="sea-com-mil-2026-12-10-total-2pt5",
        title="Como 1907 vs AC Milan: O/U 2.5",
        category="sports",
    )
    assert sub2 == "total"
    assert line2 == pytest.approx(2.5)

    # Esports " - Game 1 Winner" must NOT false-positive as spread
    sub3, _ = infer_subtype_and_line(
        sports_market_type="",
        slug="dota2-nav-liq-2026-12-10-game1",
        title="Dota 2: NaVi vs Liquid - Game 1 Winner (BO3)",
        category="sports",
    )
    assert sub3 == "moneyline"

    # Corners must be recognized explicitly
    sub4, line4 = infer_subtype_and_line(
        sports_market_type="",
        slug="epl-ars-che-2026-12-10-corners-9pt5",
        title="Arsenal vs Chelsea: Corners O/U 9.5",
        category="sports",
    )
    assert sub4 == "corners"
    assert line4 == pytest.approx(9.5)

    # Odd vs Even must get opposite direction signs
    _, sign_odd = infer_entity("Odd", "Total Goals Odd/Even", "slug", "sports")
    _, sign_even = infer_entity("Even", "Total Goals Odd/Even", "slug", "sports")
    assert sign_odd == 1
    assert sign_even == -1


def test_match_key_unifies_split_event_ids() -> None:
    leg_a = _make_leg("p1", event_id="ev-main-111", slug="epl-ars-che-2026-12-10-btts")
    leg_b = _make_leg("p2", event_id="ev-more-999", slug="epl-ars-che-2026-12-10-total-2pt5")
    assert extract_match_key(leg_a) == extract_match_key(leg_b) == "slug:epl-ars-che-2026-12-10"


# ---------------------------------------------------------------------------
# 2. M7 4D Physics Parity, Sign Symmetry, Neg-Risk & Guards
# ---------------------------------------------------------------------------


def test_m7_physics_soccer_btts_total_and_negation() -> None:
    cal = Soccer4DCalibrator()
    now_ns = 10_000_000_000
    btts_yes = _make_leg(
        "p_btts_y",
        event_id="ev-1",
        slug="epl-ars-che-2026-12-10-btts",
        title="Arsenal vs Chelsea: Both Teams to Score",
        outcome="Yes",
        subtype="both_teams_to_score",
        sign=1,
    )
    btts_no = _make_leg(
        "p_btts_n",
        event_id="ev-1",
        slug="epl-ars-che-2026-12-10-btts",
        title="Arsenal vs Chelsea: Both Teams to Score",
        outcome="No",
        subtype="both_teams_to_score",
        sign=-1,
    )
    ou25_over = _make_leg(
        "p_o25",
        event_id="ev-2",  # deliberately split event_id!
        slug="epl-ars-che-2026-12-10-total-2pt5",
        title="Arsenal vs Chelsea: O/U 2.5",
        outcome="Over",
        subtype="total",
        sign=1,
        line=2.5,
    )

    res_yes = price_combo_m7([btts_yes, ou25_over], [0.55, 0.58], calibrator=cal, now_ns=now_ns)
    res_no = price_combo_m7([btts_no, ou25_over], [0.45, 0.58], calibrator=cal, now_ns=now_ns)

    assert res_yes.has_same_game
    assert res_yes.fair_prob > 0.55 * 0.58 + 0.04  # strong positive correlation
    assert res_no.fair_prob < 0.45 * 0.58 - 0.04  # exact negative flip!
    # Law of total probability: P(BTTS=Yes, O2.5) + P(BTTS=No, O2.5) == P(O2.5)
    assert res_yes.fair_prob + res_no.fair_prob == pytest.approx(0.58, abs=0.015)


def test_m7_physics_subset_contradiction_esports_and_unmodeled() -> None:
    cal = Soccer4DCalibrator()
    now_ns = 10_000_000_000

    # Strict subset: Arsenal -2.5 implies O/U 1.5 Over (need >=3 goals to win by 3)
    sp_fav = _make_leg(
        "p_sp",
        slug="epl-ars-che-2026-12-10-spread-ars-2pt5",
        title="Spread: Arsenal (-2.5)",
        outcome="Arsenal",
        subtype="spread",
        entity="arsenal",
        sign=1,
        line=-2.5,
    )
    o15 = _make_leg(
        "p_o15",
        slug="epl-ars-che-2026-12-10-total-1pt5",
        title="Arsenal vs Chelsea: O/U 1.5",
        outcome="Over",
        subtype="total",
        sign=1,
        line=1.5,
    )
    res_sub = price_combo_m7([sp_fav, o15], [0.18, 0.78], calibrator=cal, now_ns=now_ns)
    assert res_sub.fair_prob == pytest.approx(0.18, abs=0.005)

    # Neg-risk mutual exclusion -> contradiction (fair == 0.0)
    nr1 = _make_leg("nr1", neg_risk_id="nr-race-1", slug="epl-ars-che-2026-12-10-ars", title="Will Arsenal win?", outcome="Yes", subtype="moneyline", entity="arsenal")
    nr2 = _make_leg("nr2", neg_risk_id="nr-race-1", slug="epl-ars-che-2026-12-10-che", title="Will Chelsea win?", outcome="Yes", subtype="moneyline", entity="chelsea")
    res_nr = price_combo_m7([nr1, nr2], [0.45, 0.30], calibrator=cal, now_ns=now_ns)
    assert res_nr.has_contradiction
    assert res_nr.fair_prob == 0.0

    # Esports BO3: Map 1 Winner + Match Winner (BO3) -> positive correlation
    m1 = _make_leg("es1", slug="cs2-faze-navi-2026-12-10-map1", title="Counter-Strike: FaZe vs NaVi (BO3) - Map 1 Winner", outcome="FaZe", subtype="moneyline", entity="faze")
    bo3 = _make_leg("es2", slug="cs2-faze-navi-2026-12-10-match", title="Counter-Strike: FaZe vs NaVi (BO3)", outcome="FaZe", subtype="moneyline", entity="faze")
    res_es = price_combo_m7([m1, bo3], [0.55, 0.58], calibrator=cal, now_ns=now_ns)
    assert res_es.fair_prob > 0.55 * 0.58 + 0.08

    # Unmodeled same-game (corners) -> flagged cleanly
    c1 = _make_leg("c1", slug="epl-ars-che-2026-12-10-corners-9pt5", title="Arsenal vs Chelsea: Corners O/U 9.5", outcome="Over", subtype="corners", line=9.5)
    res_unm = price_combo_m7([c1, o15], [0.50, 0.78], calibrator=cal, now_ns=now_ns)
    assert res_unm.has_unmodeled_se


# ---------------------------------------------------------------------------
# 3. QuoteEngine M7 + Live/Jump Toxicity + Split-Event Risk Caps
# ---------------------------------------------------------------------------


def test_quoter_m7_guards_and_match_key_risk_limits() -> None:
    cfg = AppConfig()
    cfg.pricing.use_physics_m7 = True
    cfg.pricing.reject_live_sports = True
    cfg.pricing.max_trailing_jump_reject = 0.04
    cfg.pricing.reject_unmodeled_same_game = True

    corr = CorrelationEstimator(cfg.correlation, cfg.pricing)
    qe = QuoteEngine(cfg, corr)
    port = Portfolio(initial_capital_usd=50_000.0)
    rm = RiskManager(cfg.risk, port, corr)
    now_ns = 1_000_000_000_000

    # Case A: Live in-play sports leg -> rejected cleanly
    leg_live = _make_leg("l1", is_live=True)
    leg_pre = _make_leg("l2", slug="nba-lal-bos-2026-12-10-ml", title="Lakers vs Celtics", is_live=False)
    rfq = _make_rfq("rfq-live", ("l1", "l2"), now_ns=now_ns)
    dec_live = qe.evaluate(
        rfq,
        {"l1": _make_book("l1", 0.5, now_ns=now_ns), "l2": _make_book("l2", 0.5, now_ns=now_ns)},
        [leg_live, leg_pre],
        now_ns=now_ns,
        risk_provider=rm,
    )
    assert not dec_live.accepted
    assert dec_live.reason == "LIVE_IN_PLAY_TOXICITY"

    # Case B: Fast 3-min jump >= 4c -> rejected cleanly
    leg_ok1 = _make_leg("j1", slug="epl-ars-che-2026-12-10-ml", title="Arsenal vs Chelsea")
    leg_ok2 = _make_leg("j2", slug="nba-lal-bos-2026-12-10-ml", title="Lakers vs Celtics")
    corr.update_leg_price("j1", 0.45, now_ns - 60_000_000_000)
    corr.update_leg_price("j1", 0.51, now_ns - 5_000_000_000)  # 6c jump in 55s!
    dec_jump = qe.evaluate(
        _make_rfq("rfq-jump", ("j1", "j2"), now_ns=now_ns),
        {"j1": _make_book("j1", 0.51, now_ns=now_ns), "j2": _make_book("j2", 0.55, now_ns=now_ns)},
        [leg_ok1, leg_ok2],
        now_ns=now_ns,
        risk_provider=rm,
    )
    assert not dec_jump.accepted
    assert dec_jump.reason.startswith("FAST_JUMP_TOXICITY")

    # Case C: Split-event match_key unified risk check in RiskManager
    leg_e1 = _make_leg("m1", event_id="ev-main-1", slug="epl-ars-che-2026-12-10-btts")
    leg_e2 = _make_leg("m2", event_id="ev-more-2", slug="epl-ars-che-2026-12-10-total-2pt5")
    port.reserve_pending(
        PendingQuote(
            rfq_id="prev",
            quote_id="q-prev",
            condition_id="c-prev",
            direction="BUY",
            price_e6=500_000,
            size_e6=9_500_000_000,  # 9500 shares -> $4,750 collateral
            funding_source="collateral",
            reserved_collateral_usd=4_750.0,
            leg_position_ids=("m1",),
            legs_meta=(leg_e1,),
            fair_price=0.48,
            created_ts_ns=now_ns - 1000,
            expires_ts_ns=now_ns + 60_000_000_000,
            leg_sensitivities=(1.0,),
        )
    )
    # Event cap is $5,000; existing exposure on leg_e1 is $4,750 under same match_key -> leg_e2 must see ~$250 headroom!
    import numpy as np

    rfq_e2 = _make_rfq("rfq-e2", ("m2", "j2"), cond_id="c-e2", now_ns=now_ns)
    risk = rm.evaluate_quote_risk(
        rfq=rfq_e2,
        legs_meta=[leg_e2, leg_ok2],
        fair_prob=0.45,
        tentative_price=0.50,
        requested_shares=2_000.0,
        leg_sensitivities=(1.0, 1.0),
        corr_matrix=np.eye(2),
        now_ns=now_ns,
    )
    # Max collateral per share at tentative_price=0.50 is $0.50 -> remaining $250 cap allows <= 500 shares!
    assert risk.max_shares <= 501.0


# ---------------------------------------------------------------------------
# 4. StrategyTracker: 50ms Latency Guard, Fills, Settlement & Shadows
# ---------------------------------------------------------------------------


def test_strategy_tracker_latency_guard_settlement_and_shadows() -> None:
    cal = Soccer4DCalibrator()
    now_ns = 1_000_000_000_000
    l1 = _make_leg("p1", event_id="ev1", slug="epl-ars-che-2026-12-10-btts", title="Arsenal vs Chelsea: Both Teams to Score", outcome="Yes", subtype="both_teams_to_score")
    l2 = _make_leg("p2", event_id="ev2", slug="epl-ars-che-2026-12-10-total-2pt5", title="Arsenal vs Chelsea: O/U 2.5", outcome="Over", subtype="total", line=2.5)
    books = {"p1": _make_book("p1", 0.55, now_ns=now_ns), "p2": _make_book("p2", 0.58, now_ns=now_ns)}
    rfq = _make_rfq("rfq-sg-1", ("p1", "p2"), cond_id="cond-sg-1", direction="BUY", notional_usd=300.0, now_ns=now_ns)

    m7 = StrategyTracker("m7_default", mode="m7", corr_shock=0.0, latency_guard_ms=50.0, is_primary=True)
    naive = StrategyTracker("naive_rho0", mode="naive", corr_shock=0.0, latency_guard_ms=50.0)

    r_m7 = m7.evaluate_rfq(rfq, [l1, l2], [0.55, 0.58], [0.02, 0.02], [0.0, 0.0], calibrator=cal, match_legs_provider=lambda _: [l1, l2], leg_books=books, now_ns=now_ns)
    r_nv = naive.evaluate_rfq(
        rfq,
        [l1, l2],
        [0.55, 0.58],
        [0.02, 0.02],
        [0.0, 0.0],
        calibrator=cal,
        match_legs_provider=lambda _: [l1, l2],
        leg_books=books,
        now_ns=now_ns,
        precomputed_phys=r_m7.get("_phys"),
    )
    assert r_m7["accepted"] and r_nv["accepted"]
    assert r_m7["quote_p"] > r_nv["quote_p"] + 0.05  # M7 prices positive correlation properly!

    # Trade 1: arrives only 20ms after quote -> MUST BE IGNORED by 50ms latency guard
    tr_too_fast = RFQTrade(
        rfq_id="rfq-sg-1",
        requester_id="user-1",
        condition_id="cond-sg-1",
        leg_position_ids=("p1", "p2"),
        direction="BUY",
        side="YES",
        blended_price_e6=int((r_m7["quote_p"] + 0.02) * 1_000_000),
        size_e6=500_000_000,
        executed_at_ms=now_ns // 1_000_000 + 20,
        recv_ts_ns=now_ns + 20_000_000,
        conn_id="rfq-0",
        session_id="test",
    )
    assert m7.on_rfq_trade(tr_too_fast, now_ns=now_ns + 20_000_000) is None
    assert m7.counts["executed"] == 0

    # Trade 2: arrives 80ms after quote with clearing price >= quote -> FILLS!
    tr_ok = RFQTrade(
        rfq_id="rfq-sg-1",
        requester_id="user-1",
        condition_id="cond-sg-1",
        leg_position_ids=("p1", "p2"),
        direction="BUY",
        side="YES",
        blended_price_e6=int((r_m7["quote_p"] + 0.02) * 1_000_000),
        size_e6=500_000_000,
        executed_at_ms=now_ns // 1_000_000 + 80,
        recv_ts_ns=now_ns + 80_000_000,
        conn_id="rfq-0",
        session_id="test",
    )
    fill = m7.on_rfq_trade(tr_ok, now_ns=now_ns + 80_000_000)
    assert fill is not None
    assert fill.fill_latency_ms == pytest.approx(80.0, abs=0.5)
    assert m7.exec_locked > 0.0

    # Settlement: combo resolves NO (payout_yes=0.0) -> maker who sold YES wins full premium!
    st = Settlement(
        condition_id="cond-sg-1",
        rfq_id="rfq-sg-1",
        leg_position_ids=("p1", "p2"),
        leg_outcomes=(1.0, 0.0),
        payout_yes=0.0,
        payout_no=1.0,
        settlement_mode="explicit",
        resolved_at_ms=now_ns // 1_000_000 + 5000,
        recv_ts_ns=now_ns + 5_000_000_000,
    )
    settled = m7.on_settlement(st, now_ns=now_ns + 5_000_000_000)
    assert len(settled) == 1
    assert m7.realized_pnl == pytest.approx(fill.shares * fill.quote_p, abs=0.02)
    assert m7.max_upswing > 0.0
    assert m7.exec_locked == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 5. Hourly JSONL -> Verified Zstd-3 Parquet Compaction + Mid-Hour Merge
# ---------------------------------------------------------------------------


def test_hourly_jsonl_to_parquet_compaction_and_merge(tmp_path: Path) -> None:
    logger = HourlyParquetLogger(tmp_path, zstd_level=3, min_free_gib=0.1)

    # Write 5 records in hour 18 (with fair_p=None to test null->double merge!) and 3 in hour 19
    ts_h18 = 1796925600 * 1_000_000_000  # 2026-12-10 18:00:00 UTC
    ts_h19 = ts_h18 + 3600 * 1_000_000_000  # 2026-12-10 19:00:00 UTC
    for i in range(5):
        logger.write("rfq_decisions", {"rfq_id": f"r18-{i}", "fair_p": None, "meta": {"a": i}}, ts_ns=ts_h18 + i)
    for i in range(3):
        logger.write("rfq_decisions", {"rfq_id": f"r19-{i}", "fair_p": 0.42, "meta": {"a": i}}, ts_ns=ts_h19 + i)

    # Compact closed hours when current hour is 19 -> ONLY hour 18 compacted & deleted!
    events = logger.compact_closed_hours(current_hour_key="2026-12-10_19")
    assert len(events) == 1
    ev = events[0]
    assert ev.hour_key == "2026-12-10_18"
    assert ev.rows == 5
    assert not (tmp_path / "jsonl" / "rfq_decisions" / "2026-12-10_18.jsonl").exists()
    assert (tmp_path / "jsonl" / "rfq_decisions" / "2026-12-10_19.jsonl").exists()

    pq_file = Path(ev.parquet_path)
    assert pq_file.exists()
    tbl = pq.read_table(pq_file)
    assert tbl.num_rows == 5

    # Simulate restart writing 2 more rows into hour 18 WITH float fair_p -> clean merge!
    for i in range(2):
        logger.write("rfq_decisions", {"rfq_id": f"r18-extra-{i}", "fair_p": 0.61, "meta": {"a": 9}}, ts_ns=ts_h18 + 99 + i)
    events2 = logger.compact_closed_hours(current_hour_key="2026-12-10_19")
    assert len(events2) == 1
    tbl2 = pq.read_table(pq_file)
    assert tbl2.num_rows == 7
    logger.close()


# ---------------------------------------------------------------------------
# 6. WS Automatic Reconnect Safety Test (CombosRFQListener)
# ---------------------------------------------------------------------------


def test_rfq_ws_listener_reconnects_safely_after_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[str] = []
    attempt = {"n": 0}

    class FakeWS:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.sent: list[str] = []
            self.step = 0

        async def __aenter__(self) -> FakeWS:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def send(self, data: str) -> None:
            self.sent.append(data)

        async def ping(self, payload: bytes = b"rfq") -> asyncio.Future[None]:
            fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            fut.set_result(None)
            return fut

        async def close(self, code: int = 1000, reason: str = "") -> None:
            return None

        async def recv(self) -> str:
            self.step += 1
            if self.step == 1:
                return json.dumps({"type": "auth", "success": True, "role": "quoter"})
            if self.step == 2:
                return json.dumps(
                    {
                        "type": "RFQ_REQUEST",
                        "rfq_id": f"rfq-attempt-{self.idx}",
                        "condition_id": "cond-1",
                        "leg_position_ids": ["p1", "p2"],
                        "direction": "BUY",
                        "requested_size": {"unit": "notional", "value_e6": "100000000"},
                        "submission_deadline": int(time.time() * 1000) + 5000,
                    }
                )
            if self.idx == 1:
                # Simulate unexpected drop after delivering RFQ #1
                raise ConnectionClosedError(Close(1006, "simulated drop"), None)
            # On reconnect #2, stay alive briefly until listener stops
            await asyncio.sleep(0.05)
            raise ConnectionClosedError(Close(1000, "done"), None)

    def fake_connect(*args: Any, **kwargs: Any) -> FakeWS:
        attempt["n"] += 1
        return FakeWS(attempt["n"])

    monkeypatch.setattr("poly_rfq.feeds.rfq_ws.websockets.connect", fake_connect)

    async def _run() -> CombosRFQListener:
        cfg = AppConfig()
        cfg.feeds.rfq_ws_connections = 1
        cfg.feeds.reconnect_min_backoff_s = 0.05
        cfg.feeds.reconnect_max_backoff_s = 0.1
        creds = PolymarketCredentials("k", "s", "p", "0x1", "0x2")
        listener: CombosRFQListener

        def on_req(req: RFQRequest) -> None:
            received.append(req.rfq_id)
            if len(received) >= 2:
                listener.stop()

        listener = CombosRFQListener(cfg.feeds, creds, on_rfq_request=on_req)
        await asyncio.wait_for(listener.run(), timeout=5.0)
        return listener

    listener = asyncio.run(_run())
    assert listener.reconnects >= 1
    assert received == ["rfq-attempt-1", "rfq-attempt-2"]


# ---------------------------------------------------------------------------
# 7. ReportEngine & Live DeskWebServer Endpoints Test
# ---------------------------------------------------------------------------


def test_report_engine_and_web_desk_endpoints(tmp_path: Path) -> None:
    primary = StrategyTracker("m7_default", mode="m7", is_primary=True)
    shadows = [
        StrategyTracker("naive_rho0", mode="naive"),
        StrategyTracker("m7_shock_-0.15", mode="m7", corr_shock=-0.15),
        StrategyTracker("m7_shock_+0.15", mode="m7", corr_shock=+0.15),
    ]
    eng = ReportEngine(tmp_path)
    infra = {"rfq_ws_conns": 1, "rfq_reconnects": 0, "clob_books": 250, "clob_reconnects": 0, "eval_p50_ms": 0.4, "eval_p95_ms": 1.2, "eval_p99_ms": 2.1, "cpu_pct": 3.5, "ram_mb": 120.0, "disk_free_gib": 50.0, "compacted_files": 2}
    rec = eng.generate(primary=primary, shadows=shadows, infra=infra, started_ts_ns=time.time_ns() - 60_000_000_000, label="30m")

    # Verify all required report sections are present
    md = rec["markdown"]
    for heading in (
        "RFQ Funnel & Rates",
        "P&L & Excursions",
        "Inventory & Correlated Exposure Over Time",
        "Breakdown by Market Type & Combo Size",
        "Live Sensitivity to Correlation",
    ):
        assert heading in md
    assert (tmp_path / "reports" / "latest.md").exists()

    # Reload history on restart
    eng2 = ReportEngine(tmp_path)
    assert len(eng2.history) == 1

    # Verify live aiohttp DeskWebServer HTTP endpoints
    async def _check_http() -> None:
        srv = DeskWebServer(
            host="127.0.0.1",
            port=0,  # ephemeral port
            get_state=lambda: {"headline": "ok", "primary": primary.summary_dict(), "sensitivity": [], "infra": infra, "storage": {}, "infra_events": [], "recent_decisions": [], "recent_fills": []},
            get_reports=lambda: list(eng2.history),
            trigger_report=lambda: eng2.generate(primary=primary, shadows=shadows, infra=infra, started_ts_ns=time.time_ns() - 60_000_000_000, label="manual"),
        )
        await srv.start()
        assert srv._site is not None
        bound_port = srv._site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base = f"http://127.0.0.1:{bound_port}"
        try:
            async with aiohttp.ClientSession() as sess:
                async with sess.get(f"{base}/") as r:
                    assert r.status == 200
                    body = await r.text()
                    assert "Poly RFQ Paper Desk" in body
                    assert "Pause UI" in body
                async with sess.get(f"{base}/health") as r:
                    assert r.status == 200
                    h = await r.json()
                    assert h["status"] == "ok"
                async with sess.get(f"{base}/api/state") as r:
                    assert r.status == 200
                    st = await r.json()
                    assert st["infra"]["clob_books"] == 250
                async with sess.post(f"{base}/api/report_now") as r:
                    assert r.status == 200
                    rp = await r.json()
                    assert rp["ok"] is True
                async with sess.get(f"{base}/api/reports") as r:
                    assert r.status == 200
                    reps = await r.json()
                    assert len(reps["reports"]) == 2
        finally:
            await srv.stop()

    asyncio.run(_check_http())


def test_checkpoint_save_restore_and_log_backfill(tmp_path: Path) -> None:
    cal = Soccer4DCalibrator()
    now_ns = 1_000_000_000_000
    l1 = _make_leg("p1", event_id="ev1", slug="epl-ars-che-2026-12-10-btts", title="Arsenal vs Chelsea: Both Teams to Score", outcome="Yes", subtype="both_teams_to_score")
    l2 = _make_leg("p2", event_id="ev2", slug="epl-ars-che-2026-12-10-total-2pt5", title="Arsenal vs Chelsea: O/U 2.5", outcome="Over", subtype="total", line=2.5)
    books = {"p1": _make_book("p1", 0.55, now_ns=now_ns), "p2": _make_book("p2", 0.58, now_ns=now_ns)}
    rfq = _make_rfq("rfq-cp-1", ("p1", "p2"), cond_id="cond-cp-1", direction="BUY", notional_usd=250.0, now_ns=now_ns)

    t1 = StrategyTracker("m7_default", mode="m7", latency_guard_ms=50.0, is_primary=True)
    res = t1.evaluate_rfq(rfq, [l1, l2], [0.55, 0.58], [0.02, 0.02], [0.0, 0.0], calibrator=cal, match_legs_provider=lambda _: [l1, l2], leg_books=books, now_ns=now_ns)
    tr = RFQTrade(
        rfq_id="rfq-cp-1",
        requester_id="user-1",
        condition_id="cond-cp-1",
        leg_position_ids=("p1", "p2"),
        direction="BUY",
        side="YES",
        blended_price_e6=int((res["quote_p"] + 0.02) * 1_000_000),
        size_e6=500_000_000,
        executed_at_ms=now_ns // 1_000_000 + 100,
        recv_ts_ns=now_ns + 100_000_000,
        conn_id="rfq-0",
        session_id="test",
    )
    fill = t1.on_rfq_trade(tr, now_ns=now_ns + 100_000_000)
    assert fill is not None

    # Round-trip StrategyTracker checkpoint
    cp = t1.to_checkpoint()
    t2 = StrategyTracker("m7_default", mode="m7", latency_guard_ms=50.0, is_primary=True)
    t2.load_checkpoint(cp)
    assert t2.counts == t1.counts
    assert len(t2.open_fills) == 1
    assert t2.exec_locked == pytest.approx(t1.exec_locked, abs=1e-6)
    assert t2.cash == pytest.approx(t1.cash, abs=1e-6)
    assert t2.mk_exp == t1.mk_exp

    # Verify log reconstruction from JSONL/Parquet
    lg = HourlyParquetLogger(tmp_path, min_free_gib=0.1)
    lg.write("rfq_decisions", {"ts_ns": now_ns, "ts_utc": "2026-12-10 20:00:00 UTC", "rfq_id": "rfq-cp-1", "direction": "BUY", "market_type": "soccer", "n_legs": 2, "has_se": True, "accepted": True, "reason": "QUOTED", "explanation": "ok", "eval_ms": 0.5}, ts_ns=now_ns)
    lg.write("paper_executions", {"ts_ns": now_ns + 100_000_000, "ts_utc": "2026-12-10 20:00:00 UTC", "rfq_id": "rfq-cp-1", "condition_id": "cond-cp-1", "direction": "BUY", "n_legs": 2, "leg_position_ids_json": '["p1","p2"]', "primary_filled": True, "market_type": "soccer", "has_se": True, "model_tag": "dc_4d", "fair_p": 0.48, "quote_p": 0.51, "trade_p": 0.53, "fill_shares": 100.0, "fill_coll_usd": 49.0, "fill_exp_edge_usd": 3.0, "shadow_fills_json": '{"naive_rho0":true,"m7_shock_-0.15":true,"m7_shock_+0.15":false}'}, ts_ns=now_ns)
    lg.close()
    lg.compact_closed_hours(force_all=True)

    rebuilt = reconstruct_checkpoint_from_logs(tmp_path)
    assert rebuilt is not None
    assert rebuilt["primary"]["counts"]["quoted"] == 1
    assert rebuilt["primary"]["counts"]["executed"] == 1
    assert len(rebuilt["primary"]["all_fills"]) == 1
    assert rebuilt["storage"]["total_compacted_files"] == 2
    assert rebuilt["shadows"]["naive_rho0"]["counts"]["executed"] == 1
    assert rebuilt["shadows"]["m7_shock_+0.15"]["counts"]["executed"] == 0
