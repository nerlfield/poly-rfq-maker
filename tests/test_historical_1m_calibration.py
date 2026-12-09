"""Tests for official Polymarket 1m historical candle ingestion and strictly causal calibration."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from poly_rfq.backtest.historical_calibration import (
    evaluate_model_causally,
    run_historical_1m_calibration,
)
from poly_rfq.backtest.replay import ReplayEngine, load_replay_dataset
from poly_rfq.config import load_config
from poly_rfq.feeds.history import (
    HistoricalLegSeries,
    build_historical_combo_grid,
    load_historical_combos_from_parquet,
    select_resolved_event_legs,
    write_historical_1m_parquet,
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
