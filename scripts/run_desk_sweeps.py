#!/usr/bin/env python3
"""Standalone single-pass causal parameter-sensitivity & $10k-$500k capital-saturation sweeps.

Runs all 16 unique M7 sweep trackers in ONE low-RAM streaming pass (reusing M7 physics across
every config — identical to `scripts/run_desk_backtest.py --sweeps-out`).
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poly_rfq.backtest.desk_analysis import (
    END_NS,
    assemble_sweeps_result,
    make_replay_bot_filter,
    make_unique_sweep_trackers,
    observed_events,
    save_sweeps,
)
from poly_rfq.backtest.desk_replay import replay_desk
from poly_rfq.backtest.leg_resolutions import iter_leg_resolutions


def run_sweeps(data_dir: Path, *, end_ns: int = END_NS) -> dict[str, Any]:
    resolutions = list(iter_leg_resolutions(data_dir, end_ns=end_ns))
    stream = observed_events(data_dir, end_ns, resolutions=resolutions)
    start_ns = next(stream)[0]
    specs = make_unique_sweep_trackers(reuse_m7_default=False)
    # Put base_150 first so all 15 sibling M7 sweep trackers reuse its precomputed_phys.
    specs.sort(key=lambda item: (0 if item[0] == "base_150" else 1))
    trackers = [t for _, _, t in specs]
    replay_desk(
        observed_events(data_dir, end_ns, resolutions=resolutions),
        tracker=trackers[0],
        shadows=trackers[1:],
        end_ns=end_ns,
        bot_filter=make_replay_bot_filter(),
    )
    tmap = {key: trk for (key, _lbl, trk) in specs}
    return assemble_sweeps_result(start_ns, end_ns, tmap)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/live")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/desk_sweeps.json")
    parser.add_argument("--until", type=datetime.fromisoformat, help="Exclusive ISO timestamp with timezone")
    args = parser.parse_args()
    end_ns = END_NS
    if args.until:
        if args.until.tzinfo is None:
            parser.error("--until requires an explicit timezone")
        end_ns = int(args.until.timestamp() * 1e6) * 1000 - 1
    res = run_sweeps(args.data_dir, end_ns=end_ns)
    save_sweeps(res, args.out)
    print(f"Saved causal sweeps ({res['duration_hours']:.1f}h) -> {args.out}")
    print("--- Base-edge sweep ($50k) ---")
    for r in res["base_edge_sweep"]:
        s = r["summary"]
        print(
            f"  {r['label']:14} fills={s['counts']['executed']:4} set={s['settled_fills']:3} "
            f"ev={s['ev_per_share_all_cents']:+5.2f}c/sh exp_all=${s['exp_pnl_all_usd']:+8.2f} "
            f"real=${s['realized_pnl_usd']:+8.2f} dd=${s['max_downswing_usd']:+7.2f}"
        )
    print("--- Capital saturation (flat 1.5c vs asym 0.75c/1.5c) ---")
    for rf, ra in zip(res["capital_saturation_flat"], res["capital_saturation_asym"], strict=True):
        sf, sa = rf["summary"], ra["summary"]
        print(
            f"  {rf['label']:6} | flat: fills={sf['counts']['executed']:4} peak_exec=${sf['peak_exec_locked_usd']:9,.0f} "
            f"exp=${sf['exp_pnl_all_usd']:+8.2f} real=${sf['realized_pnl_usd']:+8.2f} | "
            f"asym: fills={sa['counts']['executed']:4} peak_exec=${sa['peak_exec_locked_usd']:9,.0f} "
            f"exp=${sa['exp_pnl_all_usd']:+8.2f} real=${sa['realized_pnl_usd']:+8.2f}"
        )


if __name__ == "__main__":
    if os.getenv("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    main()
