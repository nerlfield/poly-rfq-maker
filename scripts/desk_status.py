#!/usr/bin/env python3
"""Calm, 1-screen CLI status viewer for the live Poly RFQ Paper Desk.

Queries `http://127.0.0.1:8787/api/state` (or falls back to `data/paper_live/state/desk_state.json`).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any


def fetch_state(url: str, fallback_file: Path) -> tuple[dict[str, Any], str]:
    try:
        with urllib.request.urlopen(url, timeout=3.0) as resp:
            return json.loads(resp.read().decode("utf-8")), f"live ({url})"
    except Exception:
        if fallback_file.exists():
            return json.loads(fallback_file.read_text(encoding="utf-8")), f"snapshot ({fallback_file})"
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="1-screen CLI status for Poly RFQ Paper Desk.")
    parser.add_argument("--url", default="http://127.0.0.1:8787/api/state")
    parser.add_argument("--state-file", default="data/paper_live/state/desk_state.json")
    args = parser.parse_args()

    try:
        st, src = fetch_state(args.url, Path(args.state_file))
    except Exception as exc:
        print(f"[OFFLINE] Could not reach paper desk ({exc})")
        sys.exit(1)

    p = st.get("primary", {})
    c = p.get("counts", {})
    inf = st.get("infra", {})
    stor = st.get("storage", {})

    print("=" * 78)
    print(f" POLY RFQ PAPER DESK  |  Source: {src}  |  Uptime: {inf.get('uptime_str', '?')}")
    print("=" * 78)
    print(f" {st.get('headline', '')}")
    print("-" * 78)
    print(
        f" WS HEALTH   : RFQ {inf.get('rfq_ws_conns', 0)} active ({inf.get('rfq_reconnects', 0)} rec) | "
        f"CLOB {inf.get('clob_books', 0):,} books ({inf.get('clob_reconnects', 0)} rec, {inf.get('clob_stale', 0)} stale)"
    )
    print(
        f" LAT & INFRA : eval p50={inf.get('eval_p50_ms', 0):.2f}ms  p95={inf.get('eval_p95_ms', 0):.2f}ms | "
        f"RAM {inf.get('ram_mb', 0):.0f}MB | Disk Free {inf.get('disk_free_gib', 0):.1f}GB"
    )
    print(
        f" STORAGE     : UTC Hour {stor.get('current_utc_hour', '?')} | "
        f"Active JSONL streams: {len(stor.get('active_files', []))} | "
        f"Parquets compacted: {stor.get('total_compacted_files', 0)} ({stor.get('total_compacted_rows', 0):,} rows)"
    )
    print("-" * 78)
    print(
        f" FUNNEL      : Received {c.get('received', 0):,} (bot drop {inf.get('bot_dropped', 0):,}) | "
        f"Quoted {c.get('quoted', 0):,} ({p.get('quote_rate_pct', 0):.2f}%) | "
        f"Filled {c.get('executed', 0):,} ({p.get('exec_rate_of_quoted_pct', 0):.4f}%)"
    )
    print(
        f" VOLUME      : {p.get('total_volume_shares', 0):,.1f} shares | "
        f"${p.get('total_volume_notional_usd', 0):,.2f} notional | "
        f"${p.get('total_collateral_usd', 0):,.2f} maker coll"
    )
    print(
        f" P&L ($50k)  : Realized ${p.get('realized_pnl_usd', 0):+,.2f} | "
        f"Expected ${p.get('exp_pnl_all_usd', 0):+,.2f} ({p.get('ev_per_share_all_cents', 0):+.2f}c/sh) | "
        f"MTM ${p.get('unrealized_mtm_usd', 0):+,.2f}"
    )
    print(
        f" ROI/SHARPE  : ROI {p.get('roi_realized_bankroll_pct', 0):+.2f}% real / "
        f"{p.get('roi_total_mtm_bankroll_pct', 0):+.2f}% MTM / "
        f"{p.get('roi_expected_all_bankroll_pct', 0):+.2f}% exp | "
        f"Sharpe {p.get('sharpe_per_fill', 0):+.3f}/fill ({p.get('sharpe_run', 0):+.2f} run)"
    )
    print(
        f" SWINGS      : Max Downswing ${p.get('max_downswing_usd', 0):+,.2f} ({p.get('max_downswing_pct', 0):+.2f}%) | "
        f"Max Upswing ${p.get('max_upswing_usd', 0):+,.2f}"
    )
    reserved = p.get("reserved_usd", p.get("exec_locked_usd", 0) + p.get("pend_locked_usd", 0))
    print(
        f" RISK / INV  : Exec Locked ${p.get('exec_locked_usd', 0):,.0f} | Reserved ${reserved:,.0f} / $50,000 "
        f"(raw pend ${p.get('pend_locked_usd', 0):,.0f}) | Peak Exec Match ${p.get('peak_match_exp_usd', 0):,.0f} / $3,000"
    )
    print("-" * 78)
    print(" CORRELATION SENSITIVITY (LIVE SHADOW TRACKERS):")
    for row in st.get("sensitivity", []):
        rc = row.get("counts", {})
        mark = "*" if row.get("name") == p.get("name") else " "
        print(
            f" {mark} {row.get('name', ''):<16} quoted={rc.get('quoted', 0):>5}  exec={rc.get('executed', 0):>4}  "
            f"exp=${row.get('exp_pnl_all_usd', 0):>+8.2f}  real=${row.get('realized_pnl_usd', 0):>+8.2f}  "
            f"sg=${row.get('same_game_realized_usd', 0):>+7.2f}"
        )
    recents = [x for x in st.get("recent_decisions", []) if x.get("accepted")][:4]
    if recents:
        print("-" * 78)
        print(" LATEST QUOTED EXPLANATIONS:")
        for d in recents:
            print(f"  [{d.get('ts_utc')}] {d.get('direction')} {d.get('market_type')} ({d.get('n_legs')}L): {d.get('explanation')}")
    print("=" * 78)


if __name__ == "__main__":
    main()
