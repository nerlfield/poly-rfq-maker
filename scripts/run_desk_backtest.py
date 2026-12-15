#!/usr/bin/env python3
"""Reproduce the M7 desk section from the listener's local capture, without any venue calls."""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poly_rfq.backtest.desk_analysis import END_NS, export_desk_csvs, run_analysis, save_result
from scripts.verify_desk_fills import verify_desk_fills


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/live")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/desk_backtest.json")
    parser.add_argument(
        "--sweeps-out",
        type=Path,
        default=ROOT / "reports/desk_sweeps.json",
        help="Write verified base-edge & $10k-$500k saturation sweeps from the exact same pass",
    )
    parser.add_argument("--no-sweeps", action="store_true", help="Skip embedded sweeps in this run")
    parser.add_argument(
        "--until", type=datetime.fromisoformat, help="Exclusive ISO timestamp with timezone"
    )
    parser.add_argument(
        "--workers", type=int, default=2, help="Worker processes (2 = low-RAM main pass + verify_prefix; 1 = single-process)"
    )
    args = parser.parse_args()
    end_ns = END_NS
    if args.until:
        if args.until.tzinfo is None:
            parser.error("--until requires an explicit timezone")
        end_ns = int(args.until.timestamp() * 1e6) * 1000 - 1
    sweeps_out = None if args.no_sweeps else args.sweeps_out
    result = run_analysis(args.data_dir, end_ns=end_ns, workers=args.workers, sweeps_out=sweeps_out)
    if any(s["fills"] for s in result["strategies"].values()):
        result["audit"] = verify_desk_fills(result, args.data_dir)
    save_result(result, args.out)
    sum_csv, fills_csv = export_desk_csvs(result, args.out)
    print(f"Verified {result['verification']['prefix']['requests']:,} pre-cut decisions")
    print(f"Exported {sum_csv.name} & {fills_csv.name}" + (f" + {sweeps_out.name}" if sweeps_out else ""))
    for strategy in result["strategies"].values():
        s = strategy["summary"]
        print(
            f"{strategy['label']:24} {s['counts']['executed']:5,} fills, "
            f"{s['settled_fills']:5,} settled, {s['total_volume_shares']:9,.1f} sh, "
            f"EV {s['ev_per_share_all_cents']:+5.2f}c/sh, "
            f"${s['realized_pnl_usd']:+9,.2f} realized, "
            f"ROI {s['roi_realized_bankroll_pct']:+5.2f}%, Sharpe {s['sharpe_per_fill']:+5.2f}"
        )


if __name__ == "__main__":
    # MarketCatalog iterates sets of sibling legs. Keep the calibration input order stable.
    if os.getenv("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    main()
