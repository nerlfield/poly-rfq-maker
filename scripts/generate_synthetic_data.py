#!/usr/bin/env python3
"""Generate a deterministic synthetic Polymarket Combos Parquet dataset for local showcase & CI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poly_rfq.backtest.synthetic import generate_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Polymarket Combos Parquet dataset."
    )
    parser.add_argument("--data-dir", default="data/synthetic", help="Target data directory.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--n-rfqs", type=int, default=260, help="Number of synthetic RFQs.")
    parser.add_argument(
        "--duration-hours", type=float, default=6.0, help="Dataset duration in hours."
    )
    args = parser.parse_args()

    summary = generate_synthetic_dataset(
        data_dir=args.data_dir,
        seed=args.seed,
        n_rfqs=args.n_rfqs,
        duration_hours=args.duration_hours,
    )
    print(
        json.dumps(
            {
                "data_dir": summary.data_dir,
                "n_legs": summary.n_legs,
                "n_snapshots": summary.n_snapshots,
                "n_rfqs": summary.n_rfqs,
                "n_trades": summary.n_trades,
                "n_settlements": summary.n_settlements,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
