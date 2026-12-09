#!/usr/bin/env python3
"""Ingest official Polymarket 1-minute CLOB candles + Gamma settlements and run causal calibration.

Strictly uses official Polymarket public APIs (zero PMXT / third-party archive dependencies):
  - `https://gamma-api.polymarket.com/events?closed=true`
  - `https://clob.polymarket.com/prices-history?fidelity=1`

Writes normalized Parquet tables (`leg_metadata`, `leg_snapshots`, `settlements`, `rfq_requests`,
`rfq_legs`, `rfq_trades`) into `--data-dir` (default `data/historical_1m`), runs proper-scoring-rule
calibration across 5 causal correlation models + bar/shrinkage grid, and runs the full $50,000
`ReplayEngine` with a 1m-bar staleness preset (`max_leg_stale_ms = 120_000`) + correlation sweep.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poly_rfq.backtest.historical_calibration import (
    format_calibration_markdown,
    run_historical_1m_calibration,
)
from poly_rfq.backtest.metrics import (
    build_backtest_report,
    format_report_markdown,
    run_stress_sweeps,
)
from poly_rfq.backtest.replay import ReplayDataset, ReplayEngine
from poly_rfq.config import load_config, load_stress_scenarios
from poly_rfq.feeds.history import (
    DEFAULT_SPREAD_PRIORS,
    build_historical_combo_grid,
    collect_official_1m_dataset,
    estimate_live_spread_priors,
    load_historical_combos_from_parquet,
    write_historical_1m_parquet,
)
from poly_rfq.fixed_point import float_to_e6
from poly_rfq.types import LegBook, LegMeta, RFQRequest, Settlement


def _parse_tag_quotas(raw: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out


async def _run_async(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    data_dir = Path(args.data_dir)

    if not args.skip_fetch:
        tag_quotas = _parse_tag_quotas(args.tag_quotas)
        print(f"Fetching official Polymarket 1m candles + Gamma settlements: quotas={tag_quotas}")
        legs = await collect_official_1m_dataset(
            tag_quotas=tag_quotas,
            end_date_min=args.end_date_min,
            lookback_hours_sports=args.lookback_hours_sports,
            lookback_hours_non_sports=args.lookback_hours_non_sports,
            max_markets_per_event=args.max_markets_per_event,
            min_market_volume_usd=args.min_market_volume_usd,
            min_bars_per_leg=args.min_bars_per_leg,
            max_concurrency=args.max_concurrency,
        )
        if not legs:
            print(
                "ERROR: No resolved legs with sufficient 1m history were retrieved.",
                file=sys.stderr,
            )
            return 2

        combos = build_historical_combo_grid(
            legs,
            max_same_event_combos=args.max_same_event_combos,
            max_shared_theme_combos=args.max_shared_theme_combos,
            max_cross_event_combos=args.max_cross_event_combos,
            seed=args.seed,
        )
        if not combos:
            print(
                "ERROR: No valid strictly pre-outcome combos could be constructed.", file=sys.stderr
            )
            return 2

        spread_priors = estimate_live_spread_priors(args.live_data_dir)
        print(
            f"Calibrated empirical spread/depth priors from {args.live_data_dir}: {spread_priors}"
        )
        stats = write_historical_1m_parquet(
            data_dir=data_dir,
            legs=legs,
            combos=combos,
            spread_priors=spread_priors,
        )
        print(
            f"Wrote normalized official 1m Parquet dataset to {data_dir}: "
            f"files={stats.files_processed}, rows={stats.rows_written:,}, combos={len(combos)}"
        )

    leg_metas, bars_by_leg, loaded_combos = load_historical_combos_from_parquet(data_dir)
    if not loaded_combos:
        print(f"ERROR: No combos found in {data_dir}/normalized", file=sys.stderr)
        return 2

    print(
        f"Running strictly causal calibration on {len(loaded_combos)} combos across "
        f"{len(leg_metas)} legs ({sum(len(v) for v in bars_by_leg.values()):,} 1m bars)..."
    )
    cal_report = run_historical_1m_calibration(
        cfg,
        leg_metas,
        bars_by_leg,
        loaded_combos,
        run_grid_sweep=not args.no_grid,
    )
    cal_md = format_calibration_markdown(cal_report)
    print("\n" + cal_md)

    # Also run $50k ReplayEngine using explicit 1m-bar staleness preset (120s) + logistic fill model
    # Build compact active-window ReplayDataset (all 1m bars within 60m pre-eval + 5m bars up to 48h prior)
    # so 7-scenario correlation sweep completes in <15s and <250MB RAM on 2.5M+ archived candles.
    replay_md = ""
    replay_dict: dict[str, object] = {}
    if not args.skip_replay:
        replay_cfg = copy.deepcopy(cfg)
        replay_cfg.pricing.max_leg_stale_ms_default = 120_000.0
        replay_cfg.pricing.max_leg_stale_ms_live_sports = 120_000.0
        replay_cfg.backtest.fill_model = args.replay_fill_model
        replay_cfg.correlation.bar_interval_s = args.replay_bar_interval_s
        replay_cfg.correlation.shrinkage_n0 = args.replay_shrinkage_n0
        replay_cfg.correlation.max_bars_per_leg = max(
            288, int((48 * 3600) // args.replay_bar_interval_s)
        )
        # Multi-month historical replay horizon uses a multi-month drawdown cap rather than an intraday 5% halt
        replay_cfg.risk.session_loss_stop_usd = args.replay_session_stop_usd

        spread_priors = estimate_live_spread_priors(args.live_data_dir)
        active_eval_times: dict[str, list[int]] = {}
        rfq_reqs: list[RFQRequest] = []
        rfq_legs_map: dict[str, list[LegMeta]] = {}
        settlements: list[Settlement] = []
        for c in loaded_combos:
            eval_s = int(c["eval_ts_s"])
            eval_ns = eval_s * 1_000_000_000
            lids = [str(x) for x in c["leg_ids"]]
            for pid in lids:
                active_eval_times.setdefault(pid, []).append(eval_s)
            metas_c = [leg_metas[pid] for pid in lids]
            # Approximate request sizing matching parquet writer
            notional_usd = 200.0
            direction = str(c.get("direction") or "BUY")
            unit = "notional" if direction == "BUY" else "shares"
            val_e6 = float_to_e6(notional_usd if direction == "BUY" else 500.0)
            rfq_reqs.append(
                RFQRequest(
                    rfq_id=str(c["rfq_id"]),
                    requestor_public_id="hist_1m",
                    condition_id=str(c["condition_id"]),
                    yes_position_id=f"{c['condition_id']}_yes",
                    no_position_id=f"{c['condition_id']}_no",
                    leg_position_ids=tuple(lids),
                    direction=direction,  # type: ignore[arg-type]
                    side="YES",
                    size_unit=unit,  # type: ignore[arg-type]
                    requested_value_e6=val_e6,
                    submission_deadline_ms=eval_s * 1000 + 400,
                    exchange_ts_ms=eval_s * 1000,
                    recv_ts_ns=eval_ns,
                )
            )
            rfq_legs_map[str(c["rfq_id"])] = metas_c
            r_ts = int(c["resolved_ts_s"])
            settlements.append(
                Settlement(
                    condition_id=str(c["condition_id"]),
                    rfq_id=str(c["rfq_id"]),
                    leg_position_ids=tuple(lids),
                    leg_outcomes=tuple(float(c["leg_outcomes"].get(pid, 0.0)) for pid in lids),
                    payout_yes=float(c["payout_yes"]),
                    payout_no=float(c["payout_no"]),
                    settlement_mode=str(c.get("settlement_mode") or "BINARY"),  # type: ignore[arg-type]
                    resolved_at_ms=r_ts * 1000,
                    recv_ts_ns=r_ts * 1_000_000_000,
                )
            )

        snaps_for_replay: list[LegBook] = []
        for pid, eval_list in active_eval_times.items():
            seq = bars_by_leg.get(pid, [])
            if not seq:
                continue
            min_ev = min(eval_list)
            max_ev = max(eval_list)
            win_lo = min_ev - 48 * 3600
            m = leg_metas[pid]
            sp, dep = spread_priors.get(m.category, DEFAULT_SPREAD_PRIORS["other"])
            last_kept_5m = -1
            for ts_s, mid in seq:
                if ts_s < win_lo or ts_s > max_ev + 3600:
                    continue
                near_eval = any(0 <= ev_s - ts_s <= 3600 for ev_s in eval_list)
                bucket_5m = ts_s // 300
                if not near_eval and bucket_5m == last_kept_5m:
                    continue
                last_kept_5m = bucket_5m
                clamped = min(0.999, max(0.001, float(mid)))
                bid = max(0.001, clamped - 0.5 * sp)
                ask = min(0.999, clamped + 0.5 * sp)
                ts_ns = ts_s * 1_000_000_000
                snaps_for_replay.append(
                    LegBook(
                        leg_position_id=pid,
                        best_bid=bid,
                        best_ask=ask,
                        vwap_mid_100=clamped,
                        vwap_mid_250=clamped,
                        microprice=clamped,
                        bid_depth_100=dep,
                        ask_depth_100=dep,
                        spread=ask - bid,
                        last_trade_price=clamped,
                        tick_size=0.01,
                        exchange_ts_ms=ts_s * 1000,
                        recv_ts_ns=ts_ns,
                        conn_id="official_1m_history",
                    )
                )

        ds = ReplayDataset(
            leg_metadata=leg_metas,
            leg_snapshots=snaps_for_replay,
            rfq_requests=rfq_reqs,
            rfq_legs_map=rfq_legs_map,
            rfq_trades_map={},
            settlements=settlements,
        )
        res = ReplayEngine(replay_cfg).run(ds, seed=args.seed)
        bt_report = build_backtest_report(res)
        scenarios = load_stress_scenarios(args.stress_scenarios)
        corr_only_scenarios = {
            "correlation_scenarios": scenarios.get("correlation_scenarios", {}),
            "latency_scenarios": {},
        }
        corr_sw, _ = run_stress_sweeps(replay_cfg, ds, corr_only_scenarios, seed=args.seed)
        bt_report.correlation_sweep = corr_sw
        replay_md = format_report_markdown(bt_report)
        replay_dict = bt_report.to_dict()
        print(
            f"\n=== $50k Settled Official 1m Replay Summary ({args.replay_fill_model}) ===\n"
            f"Quoted={bt_report.rfqs_quoted}/{bt_report.rfqs_received} | Exec={bt_report.rfqs_executed} | "
            f"Expected=${bt_report.expected_pnl_usd:,.2f} | Realized=${bt_report.realized_pnl_usd:,.2f} | "
            f"MaxDD=${bt_report.max_downswing_mtm_usd:,.2f} | PeakVaR99=${bt_report.peak_var99_usd:,.2f}"
        )

    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(
            json.dumps(
                {
                    "calibration": cal_report.to_dict(),
                    "replay_50k": replay_dict,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        full_md = cal_md + ("\n---\n\n" + replay_md if replay_md else "")
        out_m.write_text(full_md, encoding="utf-8")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Official Polymarket 1m CLOB candle + Gamma settlement ingestor & calibration."
    )
    parser.add_argument("--config", default="config/default.toml", help="TOML config path.")
    parser.add_argument(
        "--data-dir",
        default="data/historical_1m",
        help="Destination Parquet directory for official 1m historical data.",
    )
    parser.add_argument(
        "--live-data-dir",
        default="data/live",
        help="Optional local live capture root used only to measure realistic category spread priors.",
    )
    parser.add_argument(
        "--tag-quotas",
        default="nba=20,nfl=20,soccer=15,crypto=25,politics=15,geopolitics=15",
        help="Comma-separated Gamma tag_slug=event_count quotas.",
    )
    parser.add_argument(
        "--end-date-min",
        default="2026-07-01T00:00:00Z",
        help="Earliest closed event date to query from official Gamma API.",
    )
    parser.add_argument("--lookback-hours-sports", type=float, default=48.0)
    parser.add_argument("--lookback-hours-non-sports", type=float, default=120.0)
    parser.add_argument("--max-markets-per-event", type=int, default=5)
    parser.add_argument("--min-market-volume-usd", type=float, default=5000.0)
    parser.add_argument("--min-bars-per-leg", type=int, default=60)
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--max-same-event-combos", type=int, default=220)
    parser.add_argument("--max-shared-theme-combos", type=int, default=90)
    parser.add_argument("--max-cross-event-combos", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stress-scenarios",
        default="config/stress_scenarios.toml",
        help="Stress sweep scenario TOML path.",
    )
    parser.add_argument(
        "--replay-fill-model",
        default="logistic",
        choices=["empirical_rfq_trade", "logistic"],
        help="Fill model for the $50k historical 1m replay.",
    )
    parser.add_argument(
        "--replay-bar-interval-s",
        type=int,
        default=900,
        help="Bar interval (s) for empirical correlation in historical 1m replay (default 900s = 15m).",
    )
    parser.add_argument(
        "--replay-shrinkage-n0",
        type=float,
        default=48.0,
        help="Empirical-Bayes shrinkage n0 for historical 1m replay.",
    )
    parser.add_argument(
        "--replay-session-stop-usd",
        type=float,
        default=15000.0,
        help="Multi-month drawdown halt for historical 1m replay (default $15k).",
    )
    parser.add_argument(
        "--skip-fetch", action="store_true", help="Reuse existing Parquet in --data-dir."
    )
    parser.add_argument(
        "--skip-replay", action="store_true", help="Skip the $50k ReplayEngine sweep."
    )
    parser.add_argument(
        "--no-grid", action="store_true", help="Skip bar_interval x shrinkage_n0 sweep."
    )
    parser.add_argument("--output-json", default="reports/historical_1m_calibration.json")
    parser.add_argument("--output-md", default="reports/historical_1m_calibration.md")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    raise SystemExit(asyncio.run(_run_async(args)))


if __name__ == "__main__":
    main()
