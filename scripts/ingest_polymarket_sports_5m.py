#!/usr/bin/env python3
"""Stream ALL liquid legs' 5-minute CLOB candles for mainstream sports (NBA, Soccer, NFL) + run calibration.

Strictly uses official Polymarket public APIs (zero PMXT / third-party archive dependencies):
  - `https://gamma-api.polymarket.com/events?closed=true` (plus `<match-slug>-more-markets` for Soccer)
  - `https://clob.polymarket.com/prices-history?fidelity=5`

Key properties:
  - Prioritizes liquid mainstream sports games (`nba`, `soccer`, `nfl` / `football`).
  - Pulls ALL liquid resolved legs per game (Moneyline, 3-way Moneyline, Spreads, Totals, BTTS,
    1H, Team Totals, liquid Player Props) with no 5-leg cap, filtering out illiquid games/legs.
  - Enforces a strict UTC daily event cap (`--max-events-per-day 500`).
  - Streams daily Zstd-3 Parquet partitions in bounded memory (<250 MB RSS) so multi-month archives
    (June–December, 1,000+ games, 15M+ bars) write safely without OOM.
  - Uses a 10-minute (`600_000 ms`) staleness preset for `$50k` replay on 5-minute bars.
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
    estimate_live_spread_priors,
    load_historical_combos_from_parquet,
    normalize_sport_tags,
    stream_official_sports_5m_to_parquet,
)
from poly_rfq.fixed_point import float_to_e6
from poly_rfq.types import LegBook, LegMeta, RFQRequest, Settlement


def _format_ingest_summary_md(ingest_stats: dict[str, object]) -> str:
    ev_pop = ingest_stats.get("events_populated_by_sport") or {}
    leg_pop = ingest_stats.get("legs_populated_by_sport") or {}
    bar_pop = ingest_stats.get("bars_populated_by_sport") or {}
    lines = [
        "## Sports 5m All-Liquid-Legs Archive Summary",
        "",
        f"- **Sports priority:** `{', '.join(ingest_stats.get('sports_priority') or [])}` | **Cadence:** `{ingest_stats.get('fidelity_min', 5)}m` (`fidelity=5`)",
        f"- **Liquidity filters:** event volume >= `${ingest_stats.get('min_event_volume_usd', 0):,.0f}` | leg volume >= `${ingest_stats.get('min_market_volume_usd', 0):,.0f}` | daily cap <= `{ingest_stats.get('max_events_per_day', 500)}` events/UTC day",
        f"- **Archived totals:** `{ingest_stats.get('total_events_populated', 0):,}` games across `{ingest_stats.get('unique_utc_days', 0)}` UTC days (max `{ingest_stats.get('max_events_single_day', 0)}` games/day) | `{ingest_stats.get('total_legs_populated', 0):,}` liquid legs | `{ingest_stats.get('total_bars_populated', 0):,}` 5m bars",
        f"- **Merges & filtering:** `{ingest_stats.get('soccer_more_markets_merged', 0):,}` Soccer `-more-markets` siblings merged | `{ingest_stats.get('legs_filtered_illiquid', 0):,}` illiquid/unresolved legs dropped | `{ingest_stats.get('events_skipped_non_game', 0):,}` non-game futures skipped | `{ingest_stats.get('events_skipped_daily_cap', 0):,}` capped by daily limit",
        "",
        "| Sport | Games | Liquid Legs | Avg Legs / Game | 5m Bars |",
        "|---|---:|---:|---:|---:|",
    ]
    for sport in ingest_stats.get("sports_priority") or []:
        g = int(ev_pop.get(sport, 0)) if isinstance(ev_pop, dict) else 0
        lg = int(leg_pop.get(sport, 0)) if isinstance(leg_pop, dict) else 0
        b = int(bar_pop.get(sport, 0)) if isinstance(bar_pop, dict) else 0
        avg_lg = lg / g if g > 0 else 0.0
        lines.append(f"| {sport.upper()} | {g:,} | {lg:,} | {avg_lg:.1f} | {b:,} |")
    return "\n".join(lines) + "\n"


async def _run_async(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    data_dir = Path(args.data_dir)
    ingest_dict: dict[str, object] = {}

    if not args.skip_fetch:
        sports = normalize_sport_tags([s.strip() for s in args.sports.split(",") if s.strip()])
        spread_priors = estimate_live_spread_priors(args.live_data_dir)
        print(
            f"Streaming official Polymarket 5m candles for sports={list(sports)} "
            f"from {args.end_date_min} to {args.end_date_max or 'now'} "
            f"(max_events_per_day={args.max_events_per_day}, "
            f"max_events_per_sport={args.max_events_per_sport or 'all'}, "
            f"event_vol>=${args.min_event_volume_usd:,.0f}, leg_vol>=${args.min_market_volume_usd:,.0f})"
        )
        ingest_stats, comp_stats, combos = await stream_official_sports_5m_to_parquet(
            data_dir=data_dir,
            sports=sports,
            end_date_min=args.end_date_min,
            end_date_max=args.end_date_max,
            fidelity=5,
            lookback_hours=args.lookback_hours,
            max_events_per_day=args.max_events_per_day,
            max_events_per_sport=(
                args.max_events_per_sport if args.max_events_per_sport > 0 else None
            ),
            min_event_volume_usd=args.min_event_volume_usd,
            min_market_volume_usd=args.min_market_volume_usd,
            min_bars_per_leg=args.min_bars_per_leg,
            max_pages_per_sport=args.max_pages_per_sport,
            max_concurrency=args.max_concurrency,
            batch_games=args.batch_games,
            spread_priors=spread_priors,
            max_same_event_combos=args.max_same_event_combos,
            max_cross_event_combos=args.max_cross_event_combos,
            max_pairs_per_event=args.max_pairs_per_event,
            clean_existing=True,
            seed=args.seed,
        )
        ingest_dict = ingest_stats.to_dict()
        if ingest_stats.total_legs_populated == 0:
            print(
                "ERROR: No resolved liquid sports legs with sufficient 5m history were retrieved.",
                file=sys.stderr,
            )
            return 2

        print(_format_ingest_summary_md(ingest_dict))
        print(
            f"Wrote normalized official sports 5m Parquet dataset to {data_dir}: "
            f"files={comp_stats.files_processed}, rows={comp_stats.rows_written:,}, combos={len(combos)}"
        )
        if args.scrape_only:
            return 0

    leg_metas, bars_by_leg, loaded_combos = load_historical_combos_from_parquet(data_dir)
    if not loaded_combos:
        print(f"ERROR: No combos found in {data_dir}/normalized", file=sys.stderr)
        return 2

    print(
        f"Running strictly causal calibration on {len(loaded_combos)} sports combos across "
        f"{len(leg_metas):,} archived legs ({sum(len(v) for v in bars_by_leg.values()):,} 5m bars in evaluated legs)..."
    )
    cal_report = run_historical_1m_calibration(
        cfg,
        leg_metas,
        bars_by_leg,
        loaded_combos,
        run_grid_sweep=not args.no_grid,
        bar_resolution_min=5,
        grid_bar_intervals=(300, 900, 1800),
    )
    cal_md = format_calibration_markdown(cal_report)
    print("\n" + cal_md)

    replay_md = ""
    replay_dict: dict[str, object] = {}
    if not args.skip_replay:
        replay_cfg = copy.deepcopy(cfg)
        # 5-minute bar cadence -> 10-minute (2x bar interval) staleness guard
        replay_cfg.pricing.max_leg_stale_ms_default = 600_000.0
        replay_cfg.pricing.max_leg_stale_ms_live_sports = 600_000.0
        replay_cfg.backtest.fill_model = args.replay_fill_model
        replay_cfg.correlation.bar_interval_s = args.replay_bar_interval_s
        replay_cfg.correlation.shrinkage_n0 = args.replay_shrinkage_n0
        replay_cfg.correlation.max_bars_per_leg = max(
            288, int((72 * 3600) // args.replay_bar_interval_s)
        )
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
            notional_usd = 200.0
            direction = str(c.get("direction") or "BUY")
            unit = "notional" if direction == "BUY" else "shares"
            val_e6 = float_to_e6(notional_usd if direction == "BUY" else 500.0)
            rfq_reqs.append(
                RFQRequest(
                    rfq_id=str(c["rfq_id"]),
                    requestor_public_id="hist_sports_5m",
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
            win_lo = min_ev - 72 * 3600
            m = leg_metas[pid]
            sp, dep = spread_priors.get(m.category, DEFAULT_SPREAD_PRIORS["sports"])
            for ts_s, mid in seq:
                if ts_s < win_lo or ts_s > max_ev + 3600:
                    continue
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
                        conn_id="official_5m_history",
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
            f"\n=== $50k Settled Official Sports 5m Replay Summary ({args.replay_fill_model}) ===\n"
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
                    "ingest_stats": ingest_dict,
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
        parts = [cal_md]
        if ingest_dict:
            parts.insert(0, _format_ingest_summary_md(ingest_dict))
        if replay_md:
            parts.append("---\n\n" + replay_md)
        out_m.write_text("\n".join(parts), encoding="utf-8")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Official Polymarket sports 5m CLOB candle streaming ingestor (all liquid legs) & calibration."
    )
    parser.add_argument("--config", default="config/default.toml", help="TOML config path.")
    parser.add_argument(
        "--data-dir",
        default="data/historical_sports_5m",
        help="Destination Parquet directory for official sports 5m historical data.",
    )
    parser.add_argument(
        "--live-data-dir",
        default="data/live",
        help="Optional local live capture root used only to measure realistic category spread priors.",
    )
    parser.add_argument(
        "--sports",
        default="nba,soccer,nfl",
        help="Comma-separated priority sports (e.g. nba,soccer,football -> nba,soccer,nfl).",
    )
    parser.add_argument(
        "--end-date-min",
        default="2026-06-01T00:00:00Z",
        help="Earliest closed event date to query from official Gamma API.",
    )
    parser.add_argument(
        "--end-date-max",
        default=None,
        help="Optional exclusive upper bound for closed event date (ISO UTC).",
    )
    parser.add_argument(
        "--max-events-per-day",
        type=int,
        default=500,
        help="Maximum sports games admitted per UTC closing day (default 500).",
    )
    parser.add_argument(
        "--max-events-per-sport",
        type=int,
        default=0,
        help="Optional cap per sport (0 = pull all liquid games up to --max-events-per-day).",
    )
    parser.add_argument(
        "--min-event-volume-usd",
        type=float,
        default=250_000.0,
        help="Minimum total event volume ($) to filter out illiquid matches.",
    )
    parser.add_argument(
        "--min-market-volume-usd",
        type=float,
        default=20_000.0,
        help="Minimum individual leg volume ($) to keep liquid legs only.",
    )
    parser.add_argument(
        "--lookback-hours",
        type=float,
        default=72.0,
        help="Hours of 5-minute CLOB candles to fetch before each leg closes.",
    )
    parser.add_argument("--min-bars-per-leg", type=int, default=24)
    parser.add_argument("--max-pages-per-sport", type=int, default=80)
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--batch-games", type=int, default=40)
    parser.add_argument("--max-same-event-combos", type=int, default=600)
    parser.add_argument("--max-cross-event-combos", type=int, default=200)
    parser.add_argument("--max-pairs-per-event", type=int, default=2)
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
    )
    parser.add_argument("--replay-bar-interval-s", type=int, default=900)
    parser.add_argument("--replay-shrinkage-n0", type=float, default=48.0)
    parser.add_argument("--replay-session-stop-usd", type=float, default=15000.0)
    parser.add_argument(
        "--skip-fetch", action="store_true", help="Reuse existing Parquet in --data-dir."
    )
    parser.add_argument(
        "--skip-replay", action="store_true", help="Skip the $50k ReplayEngine sweep."
    )
    parser.add_argument(
        "--scrape-only",
        action="store_true",
        help="Only fetch and write Parquet files; skip calibration and replay.",
    )
    parser.add_argument(
        "--no-grid", action="store_true", help="Skip bar_interval x shrinkage_n0 sweep."
    )
    parser.add_argument("--output-json", default="reports/historical_sports_5m_calibration.json")
    parser.add_argument("--output-md", default="reports/historical_sports_5m_calibration.md")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    # Keep HTTP transport quiet during multi-thousand-leg streaming pulls
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    raise SystemExit(asyncio.run(_run_async(args)))


if __name__ == "__main__":
    main()
