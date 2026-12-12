"""Tests for official Polymarket 1m historical candle ingestion and strictly causal calibration."""

from __future__ import annotations

import asyncio
import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from poly_rfq.backtest.historical_calibration import (
    evaluate_model_causally,
    run_historical_1m_calibration,
)
from poly_rfq.backtest.replay import ReplayEngine, load_replay_dataset
from poly_rfq.config import load_config
from poly_rfq.feeds.history import (
    HistoricalLegSeries,
    build_historical_combo_grid,
    collect_official_sports_5m_dataset,
    load_historical_combos_from_parquet,
    normalize_sport_tags,
    select_resolved_event_legs,
    stream_official_sports_5m_to_parquet,
    write_historical_1m_parquet,
    write_historical_candles_parquet,
)
from poly_rfq.types import LegMeta


def _make_leg(
    pid: str,
    cid: str,
    event_id: str,
    category: str,
    subtype: str,
    entity: str,
    tags: tuple[str, ...],
    outcome: float,
    bars_1m: list[tuple[int, float]],
    closed_ts_s: int,
    neg_risk_id: str = "",
) -> HistoricalLegSeries:
    meta = LegMeta(
        leg_position_id=pid,
        leg_condition_id=cid,
        outcome_side="YES",
        event_id=event_id,
        neg_risk_market_id=neg_risk_id,
        category=category,
        subtype=subtype,
        entity=entity,
        direction_sign=1,
        slug=f"{category}-{event_id}-{subtype}-{pid}",
        title=f"{category.upper()} {entity} {subtype} {pid}",
        tags=tags,
        combo_status="enabled",
        end_ts_ms=closed_ts_s * 1000,
    )
    return HistoricalLegSeries(
        meta=meta,
        clob_token_id=f"clob_{pid}",
        event_title=f"Event {event_id}",
        event_volume_usd=250_000.0,
        market_volume_usd=50_000.0,
        closed_ts_s=closed_ts_s,
        start_ts_s=closed_ts_s - 3600,
        resolved_outcome=outcome,
        bars_1m=bars_1m,
    )


def test_select_resolved_event_legs_respects_neg_risk_exclusivity() -> None:
    event = {
        "id": "ev_soccer_1",
        "title": "Team A vs Team B",
        "volume": 500_000.0,
        "closedTime": "2026-10-10T20:00:00Z",
        "tags": [{"slug": "soccer"}, {"slug": "sports"}],
        "markets": [
            # Two mutually exclusive 3-way moneyline legs sharing negRiskMarketID -> keep ONLY higher volume
            {
                "conditionId": "0xml_a",
                "positionIds": ["pos_ml_a_yes", "pos_ml_a_no"],
                "clobTokenIds": ["clob_ml_a_yes", "clob_ml_a_no"],
                "outcomes": ["Yes", "No"],
                "outcomePrices": ["1", "0"],
                "negRiskMarketID": "0xneg_ml",
                "sportsMarketType": "moneyline",
                "question": "Will Team A win?",
                "slug": "team-a-win",
                "volume": 200_000.0,
                "closed": True,
                "closedTime": "2026-10-10T20:00:00Z",
                "umaResolutionStatus": "resolved",
            },
            {
                "conditionId": "0xml_b",
                "positionIds": ["pos_ml_b_yes", "pos_ml_b_no"],
                "clobTokenIds": ["clob_ml_b_yes", "clob_ml_b_no"],
                "outcomes": ["Yes", "No"],
                "outcomePrices": ["0", "1"],
                "negRiskMarketID": "0xneg_ml",
                "sportsMarketType": "moneyline",
                "question": "Will Team B win?",
                "slug": "team-b-win",
                "volume": 120_000.0,
                "closed": True,
                "closedTime": "2026-10-10T20:00:00Z",
                "umaResolutionStatus": "resolved",
            },
            # Compatible non-NegRisk total market in same event -> kept!
            {
                "conditionId": "0xtot",
                "positionIds": ["pos_tot_over", "pos_tot_under"],
                "clobTokenIds": ["clob_tot_over", "clob_tot_under"],
                "outcomes": ["Over", "Under"],
                "outcomePrices": ["1", "0"],
                "sportsMarketType": "totals",
                "question": "Team A vs Team B Over 2.5 goals?",
                "slug": "team-a-b-ou-2-5",
                "volume": 80_000.0,
                "closed": True,
                "closedTime": "2026-10-10T20:00:00Z",
                "umaResolutionStatus": "resolved",
            },
        ],
    }

    legs = select_resolved_event_legs(event, max_markets_per_event=5, min_market_volume_usd=1000.0)
    assert len(legs) == 2
    pids = {leg.meta.leg_position_id for leg in legs}
    assert "pos_ml_a_yes" in pids
    assert "pos_ml_b_yes" not in pids  # Excluded duplicate negRiskMarketID
    assert "pos_tot_over" in pids


def test_historical_1m_zero_lookahead_future_tamper_and_parquet_roundtrip(tmp_path: Path) -> None:
    cfg = load_config("config/default.toml")
    rng = np.random.default_rng(77)

    # Build 8 correlated crypto multi-strike events spanning sequential timestamps
    base_ts = 1_780_000_000
    all_legs: list[HistoricalLegSeries] = []
    for ev_i in range(8):
        ev_start = base_ts + ev_i * 86_400
        ev_close = ev_start + 72 * 3600
        # 180 1m bars ending at ev_close - 24h (and continuing to ev_close)
        times = [ev_start + k * 60 for k in range(360)]
        # Shared latent random walk generating real positive logit co-movement (~0.8)
        z_common = np.cumsum(rng.normal(0.0, 0.04, size=len(times)))
        z1 = z_common + np.cumsum(rng.normal(0.0, 0.015, size=len(times)))
        z2 = z_common + np.cumsum(rng.normal(0.0, 0.015, size=len(times)))
        p1 = [float(1.0 / (1.0 + math.exp(-v))) for v in z1]
        p2 = [float(1.0 / (1.0 + math.exp(-v))) for v in z2]
        # Correlated binary realization driven by shared latent draw
        u = float(rng.normal())
        y1 = 1.0 if (0.85 * u + 0.52 * float(rng.normal())) > 0.0 else 0.0
        y2 = 1.0 if (0.85 * u + 0.52 * float(rng.normal())) > 0.0 else 0.0
        # Include one 0.5 partial settlement to verify multiplicative non-binary handling
        if ev_i == 7:
            y2 = 0.5

        all_legs.append(
            _make_leg(
                pid=f"btc_a_{ev_i}",
                cid=f"0xc_a_{ev_i}",
                event_id=f"ev_btc_{ev_i}",
                category="crypto",
                subtype="strike",
                entity="btc",
                tags=("crypto", "btc"),
                outcome=y1,
                bars_1m=list(zip(times, p1, strict=True)),
                closed_ts_s=ev_close,
            )
        )
        all_legs.append(
            _make_leg(
                pid=f"btc_b_{ev_i}",
                cid=f"0xc_b_{ev_i}",
                event_id=f"ev_btc_{ev_i}",
                category="crypto",
                subtype="strike",
                entity="btc",
                tags=("crypto", "btc"),
                outcome=y2,
                bars_1m=list(zip(times, p2, strict=True)),
                closed_ts_s=ev_close,
            )
        )

    combos = build_historical_combo_grid(
        all_legs,
        max_same_event_combos=20,
        max_shared_theme_combos=10,
        max_cross_event_combos=10,
        seed=7,
    )
    assert len(combos) >= 8
    for c in combos:
        # Strictly pre-outcome cutoff before earliest leg close
        assert c.eval_ts_s < min(leg.closed_ts_s for leg in c.legs)
        assert all(0.05 <= p <= 0.95 for p in c.leg_eval_probs)

    # Round-trip via normalized Parquet (must write ZERO synthetic rfq_trades)
    write_historical_1m_parquet(tmp_path, all_legs, combos)
    leg_metas, bars_by_leg, loaded_combos = load_historical_combos_from_parquet(tmp_path)
    assert len(loaded_combos) == len(combos)

    ds = load_replay_dataset(tmp_path)
    assert len(ds.rfq_trades_map) == 0
    assert len(ds.settlements) == len(combos)

    # ReplayEngine runs cleanly with 1m staleness preset and conserves capital to 1e-6
    replay_cfg = copy.deepcopy(cfg)
    replay_cfg.pricing.max_leg_stale_ms_default = 120_000.0
    replay_cfg.pricing.max_leg_stale_ms_live_sports = 120_000.0
    replay_cfg.backtest.fill_model = "logistic"
    res = ReplayEngine(replay_cfg).run(ds, seed=42)
    assert (
        abs(res.final_portfolio.free_pusd - (50_000.0 + res.final_portfolio.realized_pnl_usd))
        < 1e-5
    )

    # Mandatory Zero-Lookahead Future-Tamper Test on evaluate_model_causally
    baseline_preds = evaluate_model_causally(cfg, leg_metas, bars_by_leg, loaded_combos)
    assert len(baseline_preds) == len(loaded_combos)

    mid_idx = len(baseline_preds) // 2
    t_cut = baseline_preds[mid_idx].eval_ts_s

    tampered_bars: dict[str, list[tuple[int, float]]] = {}
    for pid, seq in bars_by_leg.items():
        tampered_bars[pid] = [
            (ts, (0.99 if ts % 120 == 0 else 0.01) if ts > t_cut else p) for ts, p in seq
        ]
    tampered_combos = copy.deepcopy(loaded_combos)
    for c in tampered_combos:
        if c["resolved_ts_s"] > t_cut:
            c["payout_yes"] = 1.0 - c["payout_yes"]
            c["payout_no"] = 1.0 - c["payout_no"]
            c["leg_outcomes"] = {k: 1.0 - v for k, v in c["leg_outcomes"].items()}

    tampered_preds = evaluate_model_causally(cfg, leg_metas, tampered_bars, tampered_combos)
    base_pre = [p for p in baseline_preds if p.eval_ts_s <= t_cut]
    tamp_pre = [p for p in tampered_preds if p.eval_ts_s <= t_cut]
    assert len(base_pre) == len(tamp_pre) and len(base_pre) >= 1
    for bp, tp in zip(base_pre, tamp_pre, strict=True):
        assert bp.rfq_id == tp.rfq_id
        assert abs(bp.pred_prob - tp.pred_prob) == 0.0
        assert abs(bp.naive_prob - tp.naive_prob) == 0.0
        assert abs(bp.mean_emp_rho - tp.mean_emp_rho) == 0.0
        assert abs(bp.mean_n_eff - tp.mean_n_eff) == 0.0

    # Verify full 5-model calibration & hyperparameter sweep run cleanly
    report = run_historical_1m_calibration(
        cfg, leg_metas, bars_by_leg, loaded_combos, run_grid_sweep=True
    )
    assert len(report.models) == 5
    assert len(report.hyperparam_grid) == 12


def _make_mock_market(
    cid: str,
    pid_yes: str,
    clob_yes: str,
    *,
    smt: str,
    question: str,
    slug: str,
    volume: float,
    outcome_yes: str = "1",
    neg_risk_id: str | None = None,
    closed_time: str = "2026-10-18T17:48:20Z",
    extra_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out_no = "0" if outcome_yes == "1" else "1"
    mkt: dict[str, Any] = {
        "conditionId": cid,
        "positionIds": [pid_yes, f"{pid_yes}_no"],
        "clobTokenIds": [clob_yes, f"{clob_yes}_no"],
        "outcomes": ["Yes", "No"],
        "outcomePrices": [outcome_yes, out_no],
        "sportsMarketType": smt,
        "question": question,
        "slug": slug,
        "volume": volume,
        "closed": True,
        "closedTime": closed_time,
        "umaResolutionStatus": "resolved",
    }
    if neg_risk_id:
        mkt["negRiskMarketID"] = neg_risk_id
    if extra_events is not None:
        mkt["events"] = extra_events
    return mkt


def test_sports_5m_all_legs_soccer_more_markets_and_daily_cap(tmp_path: Path) -> None:
    assert normalize_sport_tags(["NBA", "soccer", "football", "nfl"]) == ("nba", "soccer", "nfl")

    # 1. Soccer parent (3-way ML sharing negRiskMarketID) + sibling -more-markets (BTTS, O/U, illiquid dust)
    soccer_parent = {
        "id": "ev_epl_1",
        "slug": "epl-not-ars-2026-10-18",
        "title": "Nottingham Forest vs Arsenal",
        "volume": 13_700_000.0,
        "startTime": "2026-10-18T15:30:00Z",
        "closedTime": "2026-10-18T17:48:20Z",
        "tags": [{"slug": "soccer"}, {"slug": "epl"}, {"slug": "sports"}],
        "markets": [
            _make_mock_market(
                "0xml_home",
                "pos_ml_home",
                "clob_ml_home",
                smt="moneyline",
                question="Will Forest win?",
                slug="epl-not-ars-home",
                volume=700_000.0,
                outcome_yes="0",
                neg_risk_id="0xneg_epl_1",
            ),
            _make_mock_market(
                "0xml_draw",
                "pos_ml_draw",
                "clob_ml_draw",
                smt="moneyline",
                question="Will Forest vs Arsenal end in a draw?",
                slug="epl-not-ars-draw",
                volume=135_000.0,
                outcome_yes="0",
                neg_risk_id="0xneg_epl_1",
            ),
            _make_mock_market(
                "0xml_away",
                "pos_ml_away",
                "clob_ml_away",
                smt="moneyline",
                question="Will Arsenal win?",
                slug="epl-not-ars-away",
                volume=12_800_000.0,
                outcome_yes="1",
                neg_risk_id="0xneg_epl_1",
            ),
        ],
    }
    soccer_more_markets = {
        "id": "ev_epl_1_mm",
        "slug": "epl-not-ars-2026-10-18-more-markets",
        "title": "Nottingham Forest vs Arsenal - More Markets",
        "volume": 1_500_000.0,
        "closedTime": "2026-10-18T17:48:20Z",
        "markets": [
            _make_mock_market(
                "0xou25",
                "pos_ou25",
                "clob_ou25",
                smt="totals",
                question="Forest vs Arsenal O/U 2.5 goals",
                slug="epl-not-ars-total-2pt5",
                volume=720_000.0,
                outcome_yes="0",
                extra_events=[{"id": "ev_epl_1_mm"}],  # Must be overridden to parent ev_epl_1!
            ),
            _make_mock_market(
                "0xbtts",
                "pos_btts",
                "clob_btts",
                smt="both_teams_to_score",
                question="Both Teams to Score?",
                slug="epl-not-ars-btts",
                volume=55_000.0,
                outcome_yes="0",
            ),
            _make_mock_market(
                "0xdust",
                "pos_dust",
                "clob_dust",
                smt="totals",
                question="Illiquid corner total",
                slug="epl-not-ars-corners",
                volume=1_200.0,  # Filtered out by min_market_volume_usd=20_000
                outcome_yes="1",
            ),
        ],
    }
    # Standalone -more-markets event and non-game futures must be rejected when require_sports_game=True
    assert (
        select_resolved_event_legs(
            soccer_more_markets,
            max_markets_per_event=None,
            min_market_volume_usd=20_000.0,
            keep_all_neg_risk=True,
            require_sports_game=True,
        )
        == []
    )
    futures_event = {
        "id": "ev_nba_fut",
        "slug": "nba-champion-2026",
        "title": "NBA Champion",
        "volume": 9_000_000.0,
        "closedTime": "2026-10-18T22:00:00Z",
        "markets": [
            {
                "conditionId": "0xfut1",
                "positionIds": ["p_f1", "p_f1_n"],
                "clobTokenIds": ["c_f1", "c_f1_n"],
                "outcomes": ["Yes", "No"],
                "outcomePrices": ["1", "0"],
                "question": "Will Celtics win NBA Finals?",
                "slug": "nba-champ-bos",
                "volume": 500_000.0,
                "closed": True,
                "closedTime": "2026-10-18T22:00:00Z",
                "umaResolutionStatus": "resolved",
            }
        ],
    }
    assert (
        select_resolved_event_legs(
            futures_event,
            max_markets_per_event=None,
            min_market_volume_usd=20_000.0,
            keep_all_neg_risk=True,
            require_sports_game=True,
        )
        == []
    )

    # All 5 liquid legs (3-way ML + O/U 2.5 + BTTS) retained under unified parent event_id; dust dropped
    legs_merged = select_resolved_event_legs(
        soccer_parent,
        max_markets_per_event=None,
        min_market_volume_usd=20_000.0,
        keep_all_neg_risk=True,
        require_sports_game=True,
        extra_markets=soccer_more_markets["markets"],
    )
    assert len(legs_merged) == 5
    assert {leg.meta.leg_position_id for leg in legs_merged} == {
        "pos_ml_home",
        "pos_ml_draw",
        "pos_ml_away",
        "pos_ou25",
        "pos_btts",
    }
    assert all(leg.meta.event_id == "ev_epl_1" for leg in legs_merged)

    # Mock client testing daily cap (max_events_per_day=2), illiquid filtering, soccer merge & fidelity=5
    def _make_nba_game(ev_id: str, slug: str, vol: float, closed_iso: str) -> dict[str, Any]:
        return {
            "id": ev_id,
            "slug": slug,
            "title": f"NBA {slug}",
            "volume": vol,
            "startTime": "2026-10-18T15:30:00Z",
            "closedTime": closed_iso,
            "tags": [{"slug": "nba"}, {"slug": "sports"}],
            "markets": [
                _make_mock_market(
                    f"0x{ev_id}_ml",
                    f"pos_{ev_id}_ml",
                    f"clob_{ev_id}_ml",
                    smt="moneyline",
                    question="Team A vs Team B",
                    slug=f"{slug}-ml",
                    volume=500_000.0,
                    outcome_yes="1",
                    closed_time=closed_iso,
                ),
                _make_mock_market(
                    f"0x{ev_id}_sp",
                    f"pos_{ev_id}_sp",
                    f"clob_{ev_id}_sp",
                    smt="spreads",
                    question="Spread -4.5",
                    slug=f"{slug}-spread",
                    volume=120_000.0,
                    outcome_yes="1",
                    closed_time=closed_iso,
                ),
                _make_mock_market(
                    f"0x{ev_id}_tot",
                    f"pos_{ev_id}_tot",
                    f"clob_{ev_id}_tot",
                    smt="totals",
                    question="O/U 221.5",
                    slug=f"{slug}-total",
                    volume=80_000.0,
                    outcome_yes="0",
                    closed_time=closed_iso,
                ),
            ],
        }

    nba_ev1 = _make_nba_game(
        "ev_nba_1", "nba-cle-phi-2026-10-18", 4_000_000.0, "2026-10-18T21:00:00Z"
    )
    nba_ev2 = _make_nba_game(
        "ev_nba_2", "nba-lal-bos-2026-10-18", 3_000_000.0, "2026-10-18T22:00:00Z"
    )
    nba_low = _make_nba_game(
        "ev_nba_low", "nba-low-vol-2026-10-18", 50_000.0, "2026-10-18T23:00:00Z"
    )

    class _MockClient:
        def __init__(self) -> None:
            self.seen_fidelities: set[int] = set()

        async def fetch_closed_events(
            self,
            *,
            tag_slug: str,
            end_date_min: str = "",
            limit: int = 100,
            offset: int = 0,
            order: str = "volume",
        ) -> list[dict[str, Any]]:
            _ = (end_date_min, limit, order)
            if offset > 0:
                return []
            if tag_slug == "nba":
                return [futures_event, nba_ev1, nba_ev2, nba_low]
            if tag_slug == "soccer":
                # Same UTC day 2026-10-18 -> will be capped if max_events_per_day=2,
                # so also provide a second-day soccer match!
                soccer_day2 = copy.deepcopy(soccer_parent)
                soccer_day2["id"] = "ev_epl_day2"
                soccer_day2["slug"] = "epl-not-ars-2026-10-19"
                soccer_day2["startTime"] = "2026-10-19T15:30:00Z"
                soccer_day2["closedTime"] = "2026-10-19T17:48:20Z"
                for m in soccer_day2["markets"]:
                    m["conditionId"] = m["conditionId"] + "_d2"
                    m["positionIds"] = [p + "_d2" for p in m["positionIds"]]
                    m["clobTokenIds"] = [c + "_d2" for c in m["clobTokenIds"]]
                    m["closedTime"] = "2026-10-19T17:48:20Z"
                return [soccer_parent, soccer_day2]
            return []

        async def fetch_event_by_slug(self, slug: str) -> dict[str, Any] | None:
            if slug == "epl-not-ars-2026-10-19-more-markets":
                mm2 = copy.deepcopy(soccer_more_markets)
                for m in mm2["markets"]:
                    m["conditionId"] = m["conditionId"] + "_d2"
                    m["positionIds"] = [p + "_d2" for p in m["positionIds"]]
                    m["clobTokenIds"] = [c + "_d2" for c in m["clobTokenIds"]]
                    m["closedTime"] = "2026-10-19T17:48:20Z"
                return mm2
            return None

        async def fetch_price_candles(
            self,
            clob_token_id: str,
            *,
            start_ts: int,
            end_ts: int,
            fidelity: int = 5,
        ) -> list[tuple[int, float]]:
            _ = clob_token_id
            self.seen_fidelities.add(fidelity)
            step = fidelity * 60
            return [
                (t, 0.35 + 0.25 * math.sin((t - start_ts) / 7200.0))
                for t in range(start_ts, end_ts, step)
            ]

        async def close(self) -> None:
            return None

    mock_client = _MockClient()
    pop_legs, ingest_stats = asyncio.run(
        collect_official_sports_5m_dataset(
            sports=("nba", "soccer", "football"),
            max_events_per_day=2,
            max_events_per_sport=10,
            min_event_volume_usd=250_000.0,
            min_market_volume_usd=20_000.0,
            lookback_hours=24.0,
            min_bars_per_leg=24,
            client=mock_client,  # type: ignore[arg-type]
        )
    )
    assert mock_client.seen_fidelities == {5}
    assert ingest_stats.max_events_single_day == 2
    assert ingest_stats.events_skipped_daily_cap == 1  # soccer_parent capped on 2026-10-18
    assert ingest_stats.events_skipped_illiquid == 1  # nba_low filtered
    assert ingest_stats.events_skipped_non_game == 1  # futures_event filtered
    assert ingest_stats.soccer_more_markets_merged == 1
    assert ingest_stats.events_populated_by_sport == {"nba": 2, "soccer": 1}
    assert len(pop_legs) == 2 * 3 + 5  # 6 NBA legs + 5 Soccer legs (3 ML + O/U 2.5 + BTTS)

    # Combo builder MUST NEVER pair mutually exclusive same-negRiskMarketID Soccer ML legs
    combos = build_historical_combo_grid(
        pop_legs,
        max_same_event_combos=30,
        max_shared_theme_combos=0,
        max_cross_event_combos=10,
        min_pre_bars=18,
        seed=42,
    )
    assert len(combos) >= 4
    for c in combos:
        neg_ids = [leg.meta.neg_risk_market_id for leg in c.legs if leg.meta.neg_risk_market_id]
        assert len(neg_ids) == len(set(neg_ids))

    # Write 5m Parquet and verify trigger/conn_id tags and causal calibration with 5m grid
    write_historical_candles_parquet(tmp_path, pop_legs, combos, fidelity_min=5)
    snap_files = sorted((tmp_path / "normalized" / "leg_snapshots").rglob("*.parquet"))
    assert snap_files
    snap_tbl = pq.read_table(snap_files[0], columns=["trigger", "conn_id"])
    assert set(snap_tbl["trigger"].to_pylist()) == {"official_5m_candle"}
    assert set(snap_tbl["conn_id"].to_pylist()) == {"polymarket_official_clob_5m"}

    leg_metas, bars_by_leg, loaded_combos = load_historical_combos_from_parquet(tmp_path)
    cfg = load_config("config/default.toml")
    cal_5m = run_historical_1m_calibration(
        cfg,
        leg_metas,
        bars_by_leg,
        loaded_combos,
        run_grid_sweep=True,
        bar_resolution_min=5,
    )
    assert cal_5m.bar_resolution_min == 5
    assert {g.bar_interval_s for g in cal_5m.hyperparam_grid} == {300, 900, 1800}

    # Verify bounded-RAM streaming batch writer replaces stale normalized data cleanly
    stream_dir = tmp_path / "streamed"
    s_stats, c_stats, s_combos = asyncio.run(
        stream_official_sports_5m_to_parquet(
            stream_dir,
            sports=("nba", "soccer", "football"),
            end_date_min="2026-10-18T00:00:00Z",
            max_events_per_day=2,
            max_events_per_sport=10,
            min_event_volume_usd=250_000.0,
            min_market_volume_usd=20_000.0,
            lookback_hours=24.0,
            min_bars_per_leg=24,
            batch_games=1,
            clean_existing=True,
            client=mock_client,  # type: ignore[arg-type]
        )
    )
    assert s_stats.total_events_populated == 3
    assert s_stats.total_legs_populated == 11
    assert c_stats.rows_written > 0
    assert len(s_combos) >= 2
    s_metas, s_bars, s_loaded = load_historical_combos_from_parquet(stream_dir)
    assert len(s_metas) == 11
    assert len(s_loaded) == len(s_combos)
    assert len(s_bars) >= 2
