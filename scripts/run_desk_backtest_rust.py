#!/usr/bin/env python3
"""Run the hybrid Rust+Python causal replay (all 8 scenarios + 18 sweeps + tamper check) in minutes.

Orchestrates:
1. Precomputes raw CLOB `leg_resolutions` once in Python (`iter_leg_resolutions`).
2. Launches TWO independent `rust_replay` processes in parallel (~500 MB RAM total):
   - Process 1: All 8 scenarios + 15 unique M7 sweeps over `[start_ns, end_ns]`.
   - Process 2: Future-tamper prefix verification (`--tamper-cut-ns`) over `[start_ns, cut + 300s]`.
3. Hydrates exported Rust ledgers directly into Python `AnalysisDesk` / `StrategyTracker` so
   `summary_dict()`, `assemble_result()`, `assemble_sweeps_result()`, `validate_result()`,
   `verify_desk_fills()`, and `export_desk_csvs()` share ONE exact source of truth.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poly_rfq.backtest.desk_analysis import (
    END_NS,
    SCENARIOS,
    AnalysisDesk,
    assemble_result,
    assemble_sweeps_result,
    export_desk_csvs,
    make_desk,
    save_result,
    save_sweeps,
)
from poly_rfq.backtest.leg_resolutions import iter_leg_resolutions
from poly_rfq.execution.paper_desk import StrategyTracker, TrackedFill
from poly_rfq.types import Settlement
from scripts.verify_desk_fills import verify_desk_fills

RUST_BIN = ROOT / "rust_replay" / "target" / "release" / "rust_replay"
BRIDGE_SCRIPT = ROOT / "scripts" / "physics_bridge.py"


def _hydrate_tracker(exp: dict[str, Any], *, scenario=None) -> StrategyTracker:
    """Hydrate a Rust `TrackerExport` into a Python StrategyTracker/AnalysisDesk for exact summary_dict()."""
    key = exp["key"]
    if scenario is not None:
        trk = AnalysisDesk(key, scenario=scenario)
    elif not exp["is_sweep"] and key in SCENARIOS:
        trk: StrategyTracker = make_desk(key)
    else:
        trk = StrategyTracker(
            key,
            mode="m7",
            is_primary=False,
            base_edge=exp["base_edge"],
            cross_game_base_edge=exp["cross_game_base_edge"],
            initial_cash=exp["initial_cash"],
            max_port_locked=exp["max_port_locked"],
            max_match_risk=exp["max_match_risk"],
            max_leg_risk=exp["max_leg_risk"],
            max_single_coll=0.01 * exp["initial_cash"],
        )

    trk.cash = float(exp["cash"])
    trk.realized_pnl = float(exp["realized_pnl"])
    trk.max_upswing = float(exp["max_upswing"])
    trk.max_downswing = float(exp["max_downswing"])
    trk.peak_exec_locked = float(exp["peak_exec_locked"])
    trk.peak_total_locked = float(exp["peak_total_locked"])
    trk.peak_leg_exp = float(exp["peak_leg_exp"])
    trk.peak_match_exp = float(exp["peak_match_exp"])
    trk.peak_corr_locked = float(exp["peak_corr_locked"])
    trk.counts = {k: int(v) for k, v in exp["counts"].items()}
    trk.rejects = {k: int(v) for k, v in exp["rejects"].items()}
    trk.risk_actions = {k: int(v) for k, v in exp["risk_actions"].items()}

    trk.all_fills = []
    trk.open_fills = []
    trk.settled_fills = []
    for fd in exp["fills"]:
        f = TrackedFill.from_dict(fd)
        trk.all_fills.append(f)
        if f.settled:
            trk.settled_fills.append(f)
        else:
            trk.open_fills.append(f)
        if isinstance(trk, AnalysisDesk):
            trk.fill_details[f.rfq_id] = {
                "submitted_ns": int(fd["submitted_ns"]),
                "offered_shares": float(fd["offered_shares"]),
                "trade_shares": float(fd["trade_shares"]),
                "executed_at_ms": int(fd["executed_at_ms"]),
            }

    if isinstance(trk, AnalysisDesk):
        trk.outbid_gaps = {
            "BUY": [float(x) for x in exp["outbid_buy"]],
            "SELL": [float(x) for x in exp["outbid_sell"]],
        }
        trk.trade_count = int(exp["trades"])
        trk.raw_settled = int(exp["raw_settled"])
    return trk


def _analysis_result_from_export(exp: dict[str, Any], trk: AnalysisDesk) -> dict[str, Any]:
    """Build exact AnalysisDesk.as_result() dict preserving Rust's pending count."""
    n_pending = int(exp["pending"])
    n_outbid = len(trk.outbid_gaps["BUY"]) + len(trk.outbid_gaps["SELL"])
    c = trk.counts
    if c["received"] != c["quoted"] + c["rejected"] or c["rejected"] != sum(trk.rejects.values()):
        raise AssertionError(f"Request funnel mismatch for {trk.name}")
    if c["quoted"] != c["expired"] + c["executed"] + n_pending:
        raise AssertionError(f"Quote funnel mismatch for {trk.name}")
    error = trk.cash + trk.exec_locked - trk.initial_cash - trk.realized_pnl
    if abs(error) > 1e-6:
        raise AssertionError(f"Cash conservation failed for {trk.name}: {error}")
    return {
        "label": trk.label,
        "summary": trk.summary_dict(),
        "pending": n_pending,
        "outbid": n_outbid,
        "timed_out": c["expired"] - n_outbid - c.get("uncertain_expired", 0),
        "outbid_gaps": trk.outbid_gaps,
        "trades": trk.trade_count,
        "raw_settled": trk.raw_settled,
        "cash_error_usd": error,
        "cash": trk.cash,
        "realized_pnl": trk.realized_pnl,
        "fills": [dict(f.to_dict(), **trk.fill_details[f.rfq_id]) for f in trk.all_fills],
    }


def run_rust_analysis(
    data_dir: Path,
    *,
    end_ns: int = END_NS,
    include_sweeps: bool = True,
    no_bot_filter: bool = False,
    sequential: bool = False,
    split_workers: bool = False,
    work_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if not RUST_BIN.is_file():
        raise FileNotFoundError(f"Missing compiled Rust binary at {RUST_BIN}. Run cargo build --release.")

    t0 = time.perf_counter()
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        res_path = work_dir / "resolutions.json"
        if res_path.is_file():
            res_raw = json.loads(res_path.read_text(encoding="utf-8"))
            resolutions = [
                (int(ts), Settlement(**{k: tuple(v) if isinstance(v, list) else v for k, v in st.items()}))
                for ts, st in res_raw
            ]
            print(f"Reused {len(resolutions):,} cached resolutions from {res_path}")
        else:
            resolutions = list(iter_leg_resolutions(data_dir, end_ns=end_ns))
            res_payload = [
                [int(ts), {**asdict(st), "rfq_id": st.rfq_id or ""}]
                for ts, st in resolutions
            ]
            res_path.write_text(json.dumps(res_payload, separators=(",", ":")), encoding="utf-8")
            print(f"Prepared {len(resolutions):,} raw leg resolutions in {time.perf_counter() - t0:.1f}s")
        tmp_ctx = None
        tmp = work_dir
    else:
        resolutions = list(iter_leg_resolutions(data_dir, end_ns=end_ns))
        print(f"Prepared {len(resolutions):,} raw leg resolutions in {time.perf_counter() - t0:.1f}s")
        tmp_ctx = tempfile.TemporaryDirectory(prefix="rust_replay_")
        tmp = Path(tmp_ctx.name)
        res_path = tmp / "resolutions.json"
        res_payload = [
            [int(ts), {**asdict(st), "rfq_id": st.rfq_id or ""}]
            for ts, st in resolutions
        ]
        res_path.write_text(json.dumps(res_payload, separators=(",", ":")), encoding="utf-8")

    try:
        # Determine exact start_ns quickly via first event metadata or tiny peek using observed_events
        from poly_rfq.backtest.desk_analysis import observed_events

        first_ts = next(observed_events(data_dir, end_ns, resolutions=resolutions))[0]
        cut_ns = (first_ts + end_ns) // 2

        main_out = tmp / "main_out.json"
        tamper_out = tmp / "tamper_out.json"

        common = [
            str(RUST_BIN),
            "--data-dir", str(data_dir),
            "--resolutions-json", str(res_path),
            "--end-ns", str(end_ns),
            "--python", sys.executable,
            "--bridge-script", str(BRIDGE_SCRIPT),
        ]
        kickoffs_path = Path(data_dir) / "kickoff_times.json"
        if kickoffs_path.is_file():
            common.extend(["--kickoffs-json", str(kickoffs_path)])
        if no_bot_filter:
            common.append("--no-bot-filter")

        cmd_tamper = [*common, "--out-json", str(tamper_out), "--tamper-cut-ns", str(cut_ns)]

        if split_workers:
            out_a = tmp / "main_a.json"
            out_b = tmp / "main_b.json"
            cmd_a = [*common, "--out-json", str(out_a), "--worker-group", "a"]
            if include_sweeps:
                cmd_a.append("--include-sweeps")
            cmd_b = [*common, "--out-json", str(out_b), "--worker-group", "b"]
            pa = None if (work_dir is not None and out_a.is_file()) else subprocess.Popen(cmd_a)
            pb = None if (work_dir is not None and out_b.is_file()) else subprocess.Popen(cmd_b)
            if pa is not None:
                rc_a = pa.wait()
                if rc_a != 0:
                    raise RuntimeError(f"rust_replay worker A exited with {rc_a}")
            if pb is not None:
                rc_b = pb.wait()
                if rc_b != 0:
                    raise RuntimeError(f"rust_replay worker B exited with {rc_b}")
            if not (work_dir is not None and tamper_out.is_file()):
                rc_tamper = subprocess.call(cmd_tamper)
                if rc_tamper != 0:
                    raise RuntimeError(f"rust_replay tamper pass exited with {rc_tamper}")
            main_data = json.loads(out_a.read_text(encoding="utf-8"))
            b_data = json.loads(out_b.read_text(encoding="utf-8"))
            main_data["trackers"].extend(b_data["trackers"])
            tamper_data = json.loads(tamper_out.read_text(encoding="utf-8"))
        elif sequential:
            cmd_main = [*common, "--out-json", str(main_out)]
            if include_sweeps:
                cmd_main.append("--include-sweeps")
            if not (work_dir is not None and main_out.is_file()):
                rc_main = subprocess.call(cmd_main)
                if rc_main != 0:
                    raise RuntimeError(f"rust_replay main pass exited with {rc_main}")
            if not (work_dir is not None and tamper_out.is_file()):
                rc_tamper = subprocess.call(cmd_tamper)
                if rc_tamper != 0:
                    raise RuntimeError(f"rust_replay tamper pass exited with {rc_tamper}")
            main_data = json.loads(main_out.read_text(encoding="utf-8"))
            tamper_data = json.loads(tamper_out.read_text(encoding="utf-8"))
        else:
            cmd_main = [*common, "--out-json", str(main_out)]
            if include_sweeps:
                cmd_main.append("--include-sweeps")
            p_main = subprocess.Popen(cmd_main)
            p_tamper = subprocess.Popen(cmd_tamper)
            rc_main = p_main.wait()
            rc_tamper = p_tamper.wait()
            if rc_main != 0:
                raise RuntimeError(f"rust_replay main pass exited with {rc_main}")
            if rc_tamper != 0:
                raise RuntimeError(f"rust_replay tamper pass exited with {rc_tamper}")
            main_data = json.loads(main_out.read_text(encoding="utf-8"))
            tamper_data = json.loads(tamper_out.read_text(encoding="utf-8"))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    raw_strategies: dict[str, Any] = {}
    sweep_trackers: dict[str, StrategyTracker] = {}
    for exp in main_data["trackers"]:
        trk = _hydrate_tracker(exp)
        if not exp["is_sweep"] and exp["key"] in SCENARIOS:
            assert isinstance(trk, AnalysisDesk)
            raw_strategies[exp["key"]] = _analysis_result_from_export(exp, trk)
            if exp["key"] == "m7":
                sweep_trackers["m7"] = trk
        else:
            sweep_trackers[exp["key"]] = trk
    strategies = {k: raw_strategies[k] for k in SCENARIOS if k in raw_strategies}

    verification = {
        "prefix": tamper_data["prefix"],
        "changed": tamper_data["changed"],
        "check_end_ns": tamper_data["check_end_ns"],
    }
    if main_data["prefix"] != verification["prefix"]:
        print(f"PREFIX MISMATCH!\n  main  ={main_data['prefix']}\n  tamper={verification['prefix']}\n  changed={verification['changed']}")
    result = assemble_result(
        start_ns=main_data["start_ns"],
        end_ns=end_ns,
        last_ns=main_data["last_ns"],
        raw=Counter(main_data["raw"]),
        strategies=strategies,
        prefix=main_data["prefix"],
        verification=verification,
        exposure=main_data["exposure"],
    )
    sweeps = (
        assemble_sweeps_result(main_data["start_ns"], end_ns, sweep_trackers)
        if include_sweeps
        else None
    )
    return result, sweeps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fair-value-study", action="store_true",
                        help="Run the isolated control and six guarded research portfolios")
    parser.add_argument("--study-dir", type=Path, default=ROOT / "reports/fair_value_study")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/live")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/desk_backtest.json")
    parser.add_argument("--sweeps-out", type=Path, default=ROOT / "reports/desk_sweeps.json")
    parser.add_argument("--no-sweeps", action="store_true")
    parser.add_argument("--no-bot-filter", action="store_true")
    parser.add_argument("--sequential", action="store_true", help="Run main and tamper passes sequentially to cut peak RAM in half")
    parser.add_argument("--split-workers", action="store_true", help="Split scenarios across 2 parallel Rust workers (A+B), then run tamper sequentially")
    parser.add_argument("--work-dir", type=Path, default=None, help="Persistent directory to cache/resume worker JSONs")
    parser.add_argument("--until", type=datetime.fromisoformat, help="Exclusive ISO timestamp with timezone")
    args = parser.parse_args()

    end_ns = END_NS
    if args.until:
        if args.until.tzinfo is None:
            parser.error("--until requires an explicit timezone")
        end_ns = int(args.until.timestamp() * 1e6) * 1000 - 1

    if args.fair_value_study:
        from scripts.fair_value_study import run_study

        if args.no_bot_filter or args.split_workers or args.work_dir:
            parser.error("Study uses the published requester filter and independent clean passes")
        run_study(args.data_dir, args.study_dir, end_ns=end_ns)
        return

    t0 = time.perf_counter()
    result, sweeps = run_rust_analysis(
        args.data_dir,
        end_ns=end_ns,
        include_sweeps=not args.no_sweeps,
        no_bot_filter=args.no_bot_filter,
        sequential=args.sequential,
        split_workers=args.split_workers,
        work_dir=args.work_dir,
    )
    if any(s["fills"] for s in result["strategies"].values()):
        result["audit"] = verify_desk_fills(result, args.data_dir)
    save_result(result, args.out)
    sum_csv, fills_csv = export_desk_csvs(result, args.out)
    if sweeps is not None and args.sweeps_out is not None:
        save_sweeps(sweeps, args.sweeps_out)
    dt = time.perf_counter() - t0
    print(f"Completed verified Rust replay + audit in {dt:.1f}s")
    print(f"Verified {result['verification']['prefix']['requests']:,} pre-cut decisions | BotDropped={result['raw'].get('BotDropped', 0):,}")
    print(f"Exported {sum_csv.name}, {fills_csv.name}" + (f", {args.sweeps_out.name}" if sweeps else ""))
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
    if os.getenv("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    main()
