#!/usr/bin/env python3
"""Non-executing Polymarket Combos probe taker bot CLI.

Pings Polymarket's Combos Requester API (`POST /v1/requester/rfq/requests`) strictly below
the 15/min rate limit (default <= 6/min) across diverse sports, crypto, politics, and
correlated vs. uncorrelated 2-4 leg combos. NEVER accepts or executes any order.
Saves time-aligned competing MM quotes + CLOB L2 snapshots into `<data-dir>/normalized/probe_quotes`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poly_rfq.backtest.metrics import build_three_way_benchmark
from poly_rfq.config import load_config, load_credentials
from poly_rfq.feeds.taker_probe import (
    RequesterEligibilityError,
    TakerProbeClient,
    validate_requester_eligibility,
)
from poly_rfq.fixed_point import e6_to_float


async def _main_async(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    creds = load_credentials(args.env)

    if not args.dry_run:
        ok, msg = validate_requester_eligibility(creds)
        if not ok:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 2

    client = TakerProbeClient(
        cfg,
        creds,
        max_requests_per_min=args.max_rpm,
    )
    try:
        results = await client.run_probe_session(
            data_dir=args.data_dir,
            max_probes=args.max_probes,
            notional_usd=args.notional_usd,
            dry_run=args.dry_run,
            catalog_pages=args.catalog_pages,
            seed=args.seed,
        )
    except RequesterEligibilityError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        await client.close()

    quoted = [r for r in results if r.status == "QUOTED"]
    print(
        f"\n=== Probe Taker Summary (mode={'DRY_RUN' if args.dry_run else 'LIVE_NON_EXECUTING'}) ==="
    )
    print(f"Total combos probed: {len(results)} | Competing MM Quotes received: {len(quoted)}")
    for r in results:
        mm_s = f"{e6_to_float(r.mm_blended_price_e6):.4f}" if r.mm_blended_price_e6 > 0 else "-"
        rho_s = f"{r.implied_corr_rho:+.2f}" if r.implied_corr_rho is not None else "n/a"
        print(
            f"  {r.probe_group:18s} | {r.category_bucket:14s} | {r.dependence_class:23s} | "
            f"{r.n_legs}L | indep={r.naive_indep_prob:.4f} | copula={r.copula_fair_prob:.4f} | "
            f"mm={mm_s:>7s} | status={r.status} ({r.error_code or 'ok'}) | imp_rho={rho_s}"
        )

    if quoted:
        bm = build_three_way_benchmark(
            probe_rows=[r.to_benchmark_row() for r in quoted],
            baseline_flat_margin_bps=cfg.backtest.baseline_flat_margin_bps,
        )
        print("\n=== Three-Way Benchmark on Captured Probe Quotes ===")
        for seg in bm.segments:
            rho_net = (
                f"{seg.mean_implied_corr_net_spread:+.2f}"
                if seg.mean_implied_corr_net_spread is not None
                else "n/a"
            )
            print(
                f"  {seg.segment:24s} n={seg.n_obs:3d} | Naive MAE={seg.naive_mae_cents:5.2f}c | "
                f"Copula MAE={seg.copula_fair_mae_cents:5.2f}c | Mkt-Indep={seg.mean_market_minus_indep_cents:+5.2f}c | "
                f"ModelGap={seg.mean_model_gap_to_market_cents:+5.2f}c | ImpliedRho(net)={rho_net}"
            )
        if args.output_json:
            out_p = Path(args.output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                json.dumps(
                    {
                        "n_probed": len(results),
                        "n_quoted": len(quoted),
                        "probes": [r.to_parquet_record() for r in results],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Non-executing Polymarket Combos probe taker bot (never accepts/executes fills)."
    )
    parser.add_argument("--config", default="config/default.toml", help="TOML config path.")
    parser.add_argument("--env", default=".env", help="Path to .env credentials file.")
    parser.add_argument("--data-dir", default="data/live", help="Output Parquet dataset root.")
    parser.add_argument(
        "--max-probes", type=int, default=20, help="Maximum diverse combos to ping in this session."
    )
    parser.add_argument(
        "--max-rpm",
        type=int,
        default=6,
        help="Max requests per rolling minute (hard-clamped strictly < 15/min).",
    )
    parser.add_argument(
        "--notional-usd",
        type=float,
        default=10.0,
        help="Notional size in pUSD for non-executing BUY quote probes.",
    )
    parser.add_argument(
        "--catalog-pages",
        type=int,
        default=8,
        help="Gamma catalog pages to scan for diverse combo legs.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic combo sampling seed.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch catalog + CLOB books and plan combos without calling Requester API.",
    )
    parser.add_argument("--output-json", default=None, help="Optional JSON summary output path.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    sys.exit(asyncio.run(_main_async(args)))


if __name__ == "__main__":
    main()
