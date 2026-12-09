#!/usr/bin/env python3
"""Process 3: Unified Paper / Live Polymarket Combos RFQ market-making bot CLI."""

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

from poly_rfq.config import load_config, load_credentials
from poly_rfq.execution.bot import run_bot


def main() -> None:
    parser = argparse.ArgumentParser(description="Polymarket Combos RFQ market-making bot.")
    parser.add_argument(
        "--mode",
        choices=["paper", "live"],
        default="paper",
        help="Execution mode (default: paper).",
    )
    parser.add_argument("--config", default="config/default.toml", help="TOML config path.")
    parser.add_argument("--env", default=".env", help="Path to .env credentials file.")
    parser.add_argument("--data-dir", default=None, help="Override data spool directory.")
    parser.add_argument(
        "--duration-seconds", type=float, default=0.0, help="Optional bounded runtime."
    )
    parser.add_argument(
        "--i-understand-live",
        action="store_true",
        help="Required explicit opt-in flag to submit real signed orders in --mode live.",
    )
    parser.add_argument(
        "--disable-bot-filter",
        action="store_true",
        help="Disable per-requester RPS anti-bot filter (default: enabled per config).",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    if args.mode == "live" and not args.i_understand_live:
        print(
            "ERROR: --mode live requires explicit --i-understand-live confirmation flag.",
            file=sys.stderr,
        )
        sys.exit(2)

    cfg = load_config(args.config)
    if args.disable_bot_filter:
        cfg.feeds.bot_filter_enabled = False
    creds = load_credentials(args.env)
    summary = asyncio.run(
        run_bot(
            cfg,
            creds,
            mode=args.mode,
            i_understand_live=args.i_understand_live,
            data_dir=args.data_dir,
            duration_s=args.duration_seconds,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
