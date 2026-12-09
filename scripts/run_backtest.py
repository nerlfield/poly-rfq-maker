#!/usr/bin/env python3
"""CLI runner for strictly causal historical replay and correlation/latency stress sweeps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poly_rfq.backtest.metrics import (
    build_backtest_report,
    build_three_way_benchmark,
    format_report_markdown,
    run_regional_latency_sweep,
    run_stress_sweeps,
)
from poly_rfq.backtest.replay import ReplayEngine, load_replay_dataset
from poly_rfq.config import load_config, load_stress_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description="Run causal Polymarket Combos RFQ backtest.")
    parser.add_argument("--data-dir", required=True, help="Parquet dataset root directory.")
    parser.add_argument("--config", default="config/default.toml", help="TOML config path.")
    parser.add_argument(
        "--stress-scenarios",
        default="config/stress_scenarios.toml",
        help="Stress sweep scenario TOML path.",
    )
    parser.add_argument(
        "--stress-sweep", action="store_true", help="Run correlation & latency sweeps."
    )
    parser.add_argument("--fill-model", choices=["empirical_rfq_trade", "logistic"], default=None)
    parser.add_argument("--max-rfqs", type=int, default=None, help="Optional cap on replayed RFQs.")
    parser.add_argument(
        "--only-with-books",
        action="store_true",
        help="Filter to RFQs whose legs all have recorded CLOB snapshots.",
    )
    parser.add_argument(
        "--include-all-traded",
        action="store_true",
        help="When combined with --max-rfqs on huge live captures, retain 100% of traded RFQs + thinned flow.",
    )
    parser.add_argument("--output-json", default=None, help="Optional path to save JSON report.")
    parser.add_argument("--output-md", default=None, help="Optional path to save Markdown report.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.fill_model:
        cfg.backtest.fill_model = args.fill_model

    dataset = load_replay_dataset(
        args.data_dir,
        max_rfqs=args.max_rfqs,
        only_rfqs_with_books=args.only_with_books,
        include_all_traded=args.include_all_traded,
    )
    result = ReplayEngine(cfg).run(dataset, seed=42)
    report = build_backtest_report(result)
    report.three_way_benchmark = build_three_way_benchmark(
        result,
        dataset,
        probe_quotes_dir=args.data_dir,
        baseline_flat_margin_bps=cfg.backtest.baseline_flat_margin_bps,
    )

    if args.stress_sweep:
        scenarios = load_stress_scenarios(args.stress_scenarios)
        corr_sw, lat_sw = run_stress_sweeps(cfg, dataset, scenarios, seed=42)
        report.correlation_sweep = corr_sw
        report.latency_sweep = lat_sw
        report.regional_latency_sweep = run_regional_latency_sweep(cfg, dataset, scenarios, seed=42)

    md = format_report_markdown(report)
    print(md)

    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
