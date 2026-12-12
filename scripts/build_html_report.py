#!/usr/bin/env python3
"""Builds the standalone editorial 7-tab HTML technical report for poly-rfq-maker.

Design goals:
- Calm editorial reading experience (single ~880px column, generous whitespace,
  subtle underline tabs, impersonal technical tone, zero dashboard clutter).
- Embeds all 12 executed Matplotlib plots from the research/replay notebooks,
  plus cohesive matching Matplotlib EDA & system figures computed directly from
  audited live capture (49.4h, 45.70M RFQs, 24,920 trades), historical 5m bars
  (24.12M), live host metrics, and live paper desk state.
- Includes Mermaid service diagrams (Tab 2 collapsed ingestion design; Tab 3 full
  system architecture) with lazy rendering and Light/Dark theme sync, plus a calm
  editorial interactive 5x5 scoreline explorer on Tab 4.
"""

from __future__ import annotations

import argparse
import base64
import copy
import datetime as dt
import io
import json
from math import exp, factorial
from pathlib import Path
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "reports" / "poly_rfq_report.html"
NB_MODEL = ROOT / "notebooks" / "day1_research_and_model.ipynb"
NB_REPLAY = ROOT / "notebooks" / "day2_replay_and_risk.ipynb"
FIG_DIR = ROOT / "docs" / "figures"
DESK_STATE_PATH = ROOT / "data" / "paper_live" / "state" / "desk_state.json"
CHECKPOINT_PATH = ROOT / "data" / "paper_live" / "state" / "checkpoint.json"

# Cohesive notebook color palette
C_GREEN = "#3a8f5e"
C_RED = "#dc3545"
C_BLUE = "#4682b4"
C_AMBER = "#e68a1e"
C_SLATE = "#64748b"
C_DARK = "#1f2937"
C_GRID = "#e5e7eb"


# ---------------------------------------------------------------------------
# Baseline Live Snapshot (auto-refreshed from data/paper_live/state/)
# ---------------------------------------------------------------------------
BASE_LIVE: dict[str, Any] = {
    "snapshot_utc": "2026-12-11 16:40 UTC",
    "cum_hours": 20.2,
    "received": 14869638,
    "quoted": 3822088,
    "rejected": 11047550,
    "expired": 3819449,
    "executed": 137,
    "settled": 43,
    "open_fills": 94,
    "quote_rate_pct": 25.7,
    "realized_pnl": 640.33,
    "exp_all_pnl": 498.48,
    "exp_settled_pnl": 195.95,
    "unrealized_mtm": -42.68,
    "max_dd": -755.36,
    "max_dd_pct": -1.51,
    "max_up": 652.49,
    "max_up_pct": 1.30,
    "exec_locked": 6376.84,
    "eff_locked": 23661.88,
    "corr_locked": 304.70,
    "eval_p50_ms": 0.87,
    "eval_p95_ms": 3.83,
    "eval_p99_ms": 7.41,
    "ram_mb": 957.4,
    "clob_books": 14000,
    "clob_reconnects": 41,
    "compacted_files": 115,
    "compacted_rows": 14754837,
    "saved_gb": 28.83,
    "shadows": [
        {"name": "naive_rho0", "exec": 202, "settled": 45, "total": 572.07, "sg": 86.32, "sg_fills": 78, "dd": -804.91},
        {"name": "m7_shock_-0.15", "exec": 151, "settled": 41, "total": 602.46, "sg": 103.96, "sg_fills": 31, "dd": -798.28},
        {"name": "m7_default", "exec": 137, "settled": 43, "total": 640.33, "sg": 138.27, "sg_fills": 23, "dd": -755.36},
        {"name": "m7_shock_+0.15", "exec": 138, "settled": 38, "total": 668.56, "sg": 137.23, "sg_fills": 20, "dd": -776.03},
    ],
    "by_sport": [
        {"sport": "Esports", "exec": 43, "settled": 17, "real": 818.85},
        {"sport": "NBA", "exec": 11, "settled": 7, "real": 423.71},
        {"sport": "NHL", "exec": 8, "settled": 6, "real": 15.35},
        {"sport": "NFL", "exec": 3, "settled": 0, "real": 0.00},
        {"sport": "Tennis", "exec": 19, "settled": 7, "real": -240.57},
        {"sport": "Soccer", "exec": 53, "settled": 6, "real": -377.01},
    ],
    "by_size": [
        {"group": "2-leg", "exec": 97, "settled": 35, "real": 908.00},
        {"group": "3-leg", "exec": 15, "settled": 3, "real": -284.50},
        {"group": "4-leg", "exec": 10, "settled": 3, "real": 23.52},
        {"group": "5+-leg", "exec": 15, "settled": 2, "real": -6.69},
    ],
    "pnl_series": [],
}


# ---------------------------------------------------------------------------
# Anonymized Real Raw API & Derived Records (Audited Directly from Disk)
# ---------------------------------------------------------------------------
RAW_SAMPLES: dict[str, tuple[str, str]] = {
    "rfq_req": (
        "Raw RFQ_REQUEST (rfq_ws)",
        """{
  "exchange_ts_ms": 1796829278354,
  "recv_ts_ns": 1796829278081904997,
  "stream": "rfq_ws",
  "conn_id": "rfq-0",
  "msg_type": "RFQ_REQUEST",
  "rfq_id": "rfq-9b37279768cfba9b86027ca9",
  "payload": {
    "type": "RFQ_REQUEST",
    "rfq_id": "rfq-9b37279768cfba9b86027ca9",
    "requestor_public_id": "req_f33b0fbf...e890",
    "leg_position_ids": ["89582743...1152", "91988125...2000"],
    "condition_id": "0x036339d1d1e05b2a2a665425e52efefce5000000...",
    "yes_position_id": "15322554...7664",
    "no_position_id": "15322554...7665",
    "direction": "BUY",
    "side": "YES",
    "requested_size": {"unit": "notional", "value_e6": "52000000"},
    "submission_deadline": 1796829278354
  }
}""",
    ),
    "rfq_trade": (
        "Raw RFQ_TRADE (rfq_ws)",
        """{
  "exchange_ts_ms": 1796829281918,
  "recv_ts_ns": 1796829282085330916,
  "stream": "rfq_ws",
  "conn_id": "rfq-0",
  "msg_type": "RFQ_TRADE",
  "rfq_id": "rfq-bd61eaaac169519aa21ef52a",
  "payload": {
    "type": "RFQ_TRADE",
    "rfq_id": "rfq-bd61eaaac169519aa21ef52a",
    "requester_id": "req_20c3185e...a017",
    "condition_id": "0x03f8dcb7f82713bfea9ed981782f0b06e5000000...",
    "leg_position_ids": ["93426169...8688", "94755770...6416", "...(5 legs)"],
    "direction": "BUY",
    "side": "YES",
    "price_e6": "8196",
    "size_e6": "3487464138",
    "executed_at": 1796829281918
  }
}
// Note: size_e6 / 1e6 is YES shares; cash notional = shares * (price_e6 / 1e6).""",
    ),
    "clob_book": (
        "Raw CLOB Orderbook & Delta (clob_ws)",
        """// 1) Raw 'book' snapshot frame (clob_ws; truncated from 54 bid / 36 ask levels)
{
  "stream": "clob_ws", "conn_id": "clob-0", "msg_type": "book", "exchange_ts_ms": 1796829276724,
  "payload": [{
    "event_type": "book", "version": "v2", "tick_size": "0.01", "last_trade_price": "0.370",
    "market": "0x0177c5e1722a23dd2c7edb32e1592490b5000000...",
    "asset_id": "66393337...2288", "timestamp": "1796829276724",
    "bids": [{"price": "0.01", "size": "335500"}, {"price": "0.02", "size": "31656"}],
    "asks": [{"price": "0.99", "size": "296148"}, {"price": "0.98", "size": "23100"}]
  }]
}

// 2) Raw 'price_change' delta (exact YES/NO mirror pair: 0.021 + 0.979 = 1.000)
{
  "stream": "clob_ws", "conn_id": "clob-0", "msg_type": "price_change", "exchange_ts_ms": 1796829278427,
  "payload": {
    "event_type": "price_change", "market": "0x7586a965...187b37",
    "price_changes": [
      {"asset_id": "20006732...7548", "side": "BUY",  "best_bid": "0.021", "best_ask": "0.022"},
      {"asset_id": "54533569...8530", "side": "SELL", "best_bid": "0.978", "best_ask": "0.979"}
    ]
  }
}

// 3) Normalized 'leg_snapshots' row stored at RFQ arrival
{
  "leg_position_id": "11956959...2656",
  "best_bid": 0.993, "best_ask": 0.996, "spread": 0.003,
  "vwap_mid_100": 0.9945, "vwap_mid_250": 0.9945, "microprice": 0.9931,
  "bid_depth_100": 100.0, "ask_depth_100": 100.0, "book_age_ms": 7933.99,
  "trigger": "rfq_arrival", "conn_id": "clob-4"
}""",
    ),
    "meta": (
        "Market Metadata (Gamma REST -> leg_metadata)",
        """// 1) Raw Gamma REST payload: GET /markets/keyset?closed=false&combo_status=enabled&limit=100
{
  "conditionId": "0x012c83e711b0a96026b906a983587e851a000000...",
  "slug": "el2-sal-col-2026-12-12-spread-away-3pt5",
  "question": "Spread: Colchester United FC (-3.5)",
  "sportsMarketType": "spreads", "line": -3.5, "comboStatus": "enabled",
  "outcomes": "[\\"Colchester United FC\\", \\"Salford City FC\\"]",
  "clobTokenIds": "[\\"53096447...7392\\", \\"53096447...7393\\"]",
  "negRiskMarketID": "", "endDate": "2026-12-12T15:00:00Z",
  "events": [{"id": "1516496", "seriesSlug": "soccer-el2", "live": false}]
}

// 2) Normalized 'leg_metadata' Parquet row (parsed by poly_rfq/feeds/catalog.py)
{
  "leg_position_id": "53096447...7392",
  "leg_condition_id": "0x012c83e711b0a96026b906a983587e851a000000...",
  "outcome_side": "Colchester United FC",
  "event_id": "1516496",
  "match_key": "slug:el2-sal-col-2026-12-12",
  "neg_risk_market_id": "",
  "category": "sports",
  "subtype": "spread",
  "entity": "colchester_united_fc",
  "direction_sign": 1,
  "line_value": -3.5,
  "slug": "el2-sal-col-2026-12-12-spread-away-3pt5",
  "title": "Spread: Colchester United FC (-3.5)",
  "tags_json": "[\\"soccer-el2\\"]",
  "combo_status": "enabled",
  "end_ts_ms": 1797087600000,
  "is_live": false
}""",
    ),
    "decision": (
        "Derived rfq_decision (Internal)",
        """{
  "ts_utc": "2026-12-11 12:00:00 UTC",
  "rfq_id": "rfq-9fb863db8e3c4713bcaf5a5c",
  "direction": "BUY", "size_unit": "notional", "requested_value": 15.0, "n_legs": 2,
  "market_type": "soccer", "has_se": true, "accepted": true, "reason": "QUOTED",
  "model_tag": "dc_4d", "p_naive": 0.16088, "fair_p": 0.11500, "rho_max": 0.3335,
  "adj_base": 0.015, "adj_liq": 0.0025, "adj_corr": 0.012, "adj_widen": 0.01798, "adj_skew": 0.00001,
  "quote_p": 0.16250, "shares": 92.309, "coll_usd": 77.31, "exp_edge_usd": 4.384,
  "explanation": "[dc_4d] ind=0.161 -> fair=0.115 (rho=0.33) | +base=1.5c +liq=0.2c +corr=1.2c +widen=1.8c +skew=0.0c -> quote=0.162 (92sh, edge=$4.38)",
  "dc_params": {"slug:ned2-alm-ven-2026-12-11": {"lam_h": 2.325, "lam_a": 1.4012, "alpha_1h": 0.4516}},
  "shadows": {
    "naive_rho0":     {"fair_p": 0.16088, "quote_p": 0.20839},
    "m7_shock_-0.15": {"fair_p": 0.13605, "quote_p": 0.18358},
    "m7_shock_+0.15": {"fair_p": 0.09278, "quote_p": 0.14025}
  },
  "eval_ms": 20.369, "primary_exec_locked": 6414.89, "primary_cash": 43705.52
}""",
    ),
    "paper_exec": (
        "Derived paper_execution (Internal)",
        """{
  "ts_utc": "2026-12-11 11:57:08 UTC",
  "rfq_id": "rfq-3297932f6db65daf0263161a",
  "direction": "BUY", "n_legs": 2,
  "trade_p": 0.55810, "trade_shares": 26.033, "executed_at_ms": 1796990227038,
  "primary_filled": true, "fill_id": "m7_default-f-000101",
  "market_type": "soccer", "has_se": true, "model_tag": "dc_4d",
  "fair_p": 0.49053, "quote_p": 0.54322, "winner_curse_gap": 0.06757,
  "fill_latency_ms": 15332.14, "fill_shares": 26.033, "fill_coll_usd": 11.89, "fill_exp_edge_usd": 1.372,
  "shadow_fills": {"naive_rho0": true, "m7_shock_-0.15": true, "m7_shock_+0.15": false},
  "leg_books_at_trade": [
    {"pid": "5354...5600", "bid": 0.71, "ask": 0.76, "vwap100": 0.7206},
    {"pid": "8465...5936", "bid": 0.59, "ask": 0.60, "vwap100": 0.5950}
  ]
}""",
    ),
}


def _fmt_sport(name: str) -> str:
    m = {"nba": "NBA", "nhl": "NHL", "nfl": "NFL", "ufc": "UFC", "soccer": "Soccer", "esports": "Esports", "tennis": "Tennis"}
    return m.get(name.lower(), name.title())


def load_live_state(static: bool = False) -> dict[str, Any]:
    pl = copy.deepcopy(BASE_LIVE)
    if static or not DESK_STATE_PATH.exists():
        return pl
    try:
        ds = json.loads(DESK_STATE_PATH.read_text(encoding="utf-8"))
        cp = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8")) if CHECKPOINT_PATH.exists() else {}
    except Exception:
        return pl

    p = ds.get("primary") or {}
    infra = ds.get("infra") or {}
    storage = ds.get("storage") or {}
    counts = p.get("counts") or {}

    started_ns = cp.get("started_ts_ns")
    saved_ns = cp.get("saved_ts_ns")
    if started_ns and saved_ns and saved_ns > started_ns:
        pl["cum_hours"] = round((saved_ns - started_ns) / 3.6e12, 1)

    ts_utc = str(infra.get("ts_utc") or pl["snapshot_utc"])
    pl["snapshot_utc"] = ts_utc[:16] + " UTC" if len(ts_utc) >= 16 and not ts_utc.endswith("UTC") else ts_utc
    pl["received"] = int(counts.get("received", pl["received"]))
    pl["quoted"] = int(counts.get("quoted", pl["quoted"]))
    pl["rejected"] = int(counts.get("rejected", pl["rejected"]))
    pl["expired"] = int(counts.get("expired", pl["expired"]))
    pl["executed"] = int(counts.get("executed", pl["executed"]))
    pl["settled"] = int(p.get("settled_fills", pl["settled"]))
    pl["open_fills"] = int(p.get("open_fills", pl["open_fills"]))
    pl["quote_rate_pct"] = round(float(p.get("quote_rate_pct", pl["quote_rate_pct"])), 1)
    pl["realized_pnl"] = round(float(p.get("realized_pnl_usd", pl["realized_pnl"])), 2)
    pl["exp_all_pnl"] = round(float(p.get("exp_pnl_all_usd", pl["exp_all_pnl"])), 2)
    pl["exp_settled_pnl"] = round(float(p.get("exp_pnl_settled_usd", pl["exp_settled_pnl"])), 2)
    pl["unrealized_mtm"] = round(float(p.get("unrealized_mtm_usd", pl["unrealized_mtm"])), 2)
    pl["max_dd"] = round(float(p.get("max_downswing_usd", pl["max_dd"])), 2)
    pl["max_dd_pct"] = round(float(p.get("max_downswing_pct", pl["max_dd_pct"])), 2)
    pl["max_up"] = round(float(p.get("max_upswing_usd", pl["max_up"])), 2)
    pl["max_up_pct"] = round(float(p.get("max_upswing_pct", pl["max_up_pct"])), 2)
    pl["exec_locked"] = round(float(p.get("exec_locked_usd", pl["exec_locked"])), 2)
    pl["eff_locked"] = round(float(p.get("eff_locked_usd", pl["eff_locked"])), 2)
    pl["corr_locked"] = round(float(p.get("corr_locked_usd", pl["corr_locked"])), 2)
    pl["eval_p50_ms"] = round(float(infra.get("eval_p50_ms", pl["eval_p50_ms"])), 2)
    pl["eval_p95_ms"] = round(float(infra.get("eval_p95_ms", pl["eval_p95_ms"])), 2)
    pl["eval_p99_ms"] = round(float(infra.get("eval_p99_ms", pl["eval_p99_ms"])), 2)
    pl["ram_mb"] = round(float(infra.get("ram_mb", pl["ram_mb"])), 1)
    pl["clob_books"] = int(infra.get("clob_books", pl["clob_books"]))
    pl["clob_reconnects"] = int(infra.get("clob_reconnects", pl["clob_reconnects"]))
    pl["compacted_files"] = int(storage.get("total_compacted_files", pl["compacted_files"]))
    pl["compacted_rows"] = int(storage.get("total_compacted_rows", pl["compacted_rows"]))
    if storage.get("total_saved_bytes"):
        pl["saved_gb"] = round(float(storage["total_saved_bytes"]) / 1e9, 2)

    if ds.get("sensitivity"):
        pl["shadows"] = [
            {
                "name": str(s.get("name", "")),
                "exec": int((s.get("counts") or {}).get("executed", 0)),
                "settled": int(s.get("settled_fills", 0)),
                "total": round(float(s.get("realized_pnl_usd", 0.0)), 2),
                "sg": round(float(s.get("same_game_realized_usd", 0.0)), 2),
                "sg_fills": int(s.get("same_game_fills", 0)),
                "dd": round(float(s.get("max_downswing_usd", 0.0)), 2),
            }
            for s in ds["sensitivity"]
        ]

    if p.get("by_market_type"):
        sports = [
            {
                "sport": _fmt_sport(str(r.get("group", ""))),
                "exec": int(r.get("exec", 0)),
                "settled": int(r.get("settled", 0)),
                "real": round(float(r.get("realized_pnl_usd", 0.0)), 2),
            }
            for r in p["by_market_type"]
        ]
        sports.sort(key=lambda r: r["real"], reverse=True)
        pl["by_sport"] = sports

    if p.get("by_combo_size"):
        order = {"2-leg": 0, "3-leg": 1, "4-leg": 2, "5+-leg": 3}
        sizes = [
            {
                "group": str(r.get("group", "")),
                "exec": int(r.get("exec", 0)),
                "settled": int(r.get("settled", 0)),
                "real": round(float(r.get("realized_pnl_usd", 0.0)), 2),
            }
            for r in p["by_combo_size"]
        ]
        sizes.sort(key=lambda r: order.get(r["group"], 99))
        pl["by_size"] = sizes

    cp_series = ((cp.get("primary") or {}).get("pnl_series")) or []
    if cp_series:
        pts = [{"t": "Start", "real": 0.0, "exp": 0.0, "n": 0}]
        for idx, pt in enumerate(cp_series, 1):
            ts_ms = int(pt.get("ts_ms", 0))
            t_lbl = dt.datetime.fromtimestamp(ts_ms / 1000.0, tz=dt.timezone.utc).strftime("%H:%M") if ts_ms else f"#{idx}"
            pts.append({
                "t": t_lbl,
                "real": round(float(pt.get("realized_pnl", 0.0)), 2),
                "exp": round(float(pt.get("exp_settled", 0.0)), 2),
                "n": idx,
            })
        pl["pnl_series"] = pts

    return pl


# ---------------------------------------------------------------------------
# Helpers: Extract Notebook PNGs + Cohesive Matplotlib Styling
# ---------------------------------------------------------------------------
def extract_notebook_pngs(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    out: list[str] = []
    for cell in nb.get("cells", []):
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "image/png" in data:
                b64 = "".join(data["image/png"]) if isinstance(data["image/png"], list) else str(data["image/png"])
                out.append(b64.strip())
    return out


def load_png_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _sanitize_nb_plot_b64(b64: str, kind: str, save_dir: Path | None = None) -> str:
    """Replace internal milestone legend/title strings baked into 4 notebook PNGs
    with neutral model names ('Empirical Copula' / 'EmpCop'), without altering any
    plotted data pixels."""
    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")
    draw = ImageDraw.Draw(im)
    font_path = fm.findfont("DejaVu Sans")
    ink = (0, 0, 0, 255)
    bg = (255, 255, 255, 255)

    if kind == "d1_5":
        # d1_plot_6_cell29.png (989x490): legend row 2 -> 'M1. Empirical Copula'
        f13 = ImageFont.truetype(font_path, 13)
        draw.rectangle((754, 391, 965, 408), fill=bg)
        draw.text((755, 392), "M1. Empirical Copula", fill=ink, font=f13)
    elif kind == "d1_6":
        # d1_plot_7_cell33.png (1289x380): middle subplot title -> 'Empirical Copula (MAE=3.09c)'
        f13 = ImageFont.truetype(font_path, 13)
        draw.rectangle((535, 6, 805, 26), fill=bg)
        draw.text((670, 9), "Empirical Copula (MAE=3.09c)", fill=ink, font=f13, anchor="mt")
    elif kind == "d1_7":
        # d1_plot_8_cell33.png (989x430): legend row 2 -> 'Empirical Copula'
        f13 = ImageFont.truetype(font_path, 13)
        draw.rectangle((772, 331, 968, 349), fill=bg)
        draw.text((773, 332), "Empirical Copula", fill=ink, font=f13)
    elif kind == "d2_3":
        # d2_plot_4_cell22.png (1239x399): left xtick #4 line 1 & right legend row 3
        f11 = ImageFont.truetype(font_path, 11)
        draw.rectangle((322, 353, 376, 367), fill=bg)
        draw.text((349, 355), "EmpCop", fill=ink, font=f11, anchor="mt")
        draw.rectangle((1086, 70, 1221, 85), fill=bg)
        draw.text((1088, 72), "4. EmpCop (w/ live)", fill=ink, font=f11)

    buf = io.BytesIO()
    im.save(buf, format="PNG")
    raw = buf.getvalue()
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / f"sanitized_{kind}.png").write_bytes(raw)
    return base64.b64encode(raw).decode("ascii")


def _apply_nb_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "axes.axisbelow": True,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "medium",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#d1d5db",
        "legend.fontsize": 8.6,
        "text.parse_math": False,
    })


def _fig_to_b64(fig: plt.Figure, save_path: Path | None = None) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=145, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)
    raw = buf.getvalue()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(raw)
    return base64.b64encode(raw).decode("ascii")


def _fmt_m(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _fmt_usd(v: float, signed: bool = True, dec: int = 2) -> str:
    sign = "+" if (signed and v > 0) else ("−" if v < 0 else "")
    return f"{sign}${abs(v):,.{dec}f}"


# ---------------------------------------------------------------------------
# Tab 1 Figure: Worked $100 Combo Outcome & Payoff Diagram
# ---------------------------------------------------------------------------
def make_fig_combo_payoff(save_dir: Path | None) -> str:
    """Worked 2-leg combo payoff: Team A (0.70) + Team B (0.70) quoted at 0.50 ($100 taker + $100 maker)."""
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6))

    outcomes = ["Both Win\n(A & B)", "Only A Wins\n(B loses)", "Only B Wins\n(A loses)", "Both Lose\n(neither)"]
    probs = [49.0, 21.0, 21.0, 9.0]
    cols = [C_RED, C_GREEN, C_GREEN, C_GREEN]
    x = np.arange(len(outcomes))
    bars = ax1.bar(x, probs, color=cols, width=0.56)
    ax1.set_xticks(x, outcomes, fontsize=8.6)
    ax1.set_ylabel("Probability (%)")
    ax1.set_ylim(0, 62)
    ax1.set_title("4 Outcomes for Independent 2-Leg Combo (0.70 × 0.70)")
    for b, p, lbl in zip(bars, probs, ["49%\nTaker wins", "21%\nMaker wins", "21%\nMaker wins", "9%\nMaker wins"]):
        ax1.text(b.get_x() + b.get_width() / 2, p + 1.4, lbl, ha="center", va="bottom", fontsize=8.1, color=C_DARK)

    # Right: Dollar P&L per outcome & Expected Value on 200 shares ($100 taker / $100 maker at 0.50)
    cats = ["Both Win\n(49% prob)", "Any Leg Loses\n(51% prob)", "Expected P&L\n(EV per trade)"]
    taker_pnl = [100.0, -100.0, -2.0]
    maker_pnl = [-100.0, 100.0, 2.0]
    x2 = np.arange(len(cats))
    w = 0.34
    b_t = ax2.bar(x2 - w / 2, taker_pnl, width=w, color=C_BLUE, label="Taker (200 Combo-YES @ 0.50)")
    b_m = ax2.bar(x2 + w / 2, maker_pnl, width=w, color=C_GREEN, label="Maker (200 Combo-NO @ 0.50)")
    ax2.axhline(0, color="#111827", linewidth=0.9)
    ax2.set_xticks(x2, cats, fontsize=8.6)
    ax2.set_ylabel("Net P&L ($)")
    ax2.set_ylim(-135, 175)
    ax2.set_title("Net P&L on $100 Taker + $100 Maker Vault Lock")
    ax2.legend(loc="upper right", fontsize=7.8)
    for bars_g in (b_t, b_m):
        for b in bars_g:
            v = b.get_height()
            off = 4 if v >= 0 else -5
            ax2.text(b.get_x() + b.get_width() / 2, v + off, f"{'+' if v>0 else '−'}${abs(v):.0f}", ha="center",
                     va="bottom" if v >= 0 else "top", fontsize=8.2, fontweight="bold", color=C_DARK)

    fig.tight_layout(w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_combo_payoff.png") if save_dir else None)


# ---------------------------------------------------------------------------
# Tab 2 Matching Matplotlib EDA Figures (100% Real Audited 49.4h & 24.1M Data)
# ---------------------------------------------------------------------------
def make_fig_accounts_and_funnel(save_dir: Path | None) -> str:
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))

    groups = ["Real Traders\n(≥1 trade)", "Bot Pollers\n(0 trades, ≥5k RFQs)", "Casual Previewers\n(0 trades, UI slip)"]
    acct_pct = [12.2, 0.8, 87.0]
    rfq_pct = [23.4, 47.3, 29.4]
    trd_pct = [100.0, 0.0, 0.0]
    x = np.arange(len(groups))
    w = 0.25
    b1 = ax1.bar(x - w, acct_pct, width=w, color=C_SLATE, label="% of Accounts (39.5k)")
    b2 = ax1.bar(x, rfq_pct, width=w, color=C_RED, label="% of Stored RFQs (45.7M)")
    b3 = ax1.bar(x + w, trd_pct, width=w, color=C_GREEN, label="% of Executed Trades (24.9k)")
    ax1.set_xticks(x, groups, fontsize=8.6)
    ax1.set_ylabel("Share (%)")
    ax1.set_ylim(0, 136)
    ax1.set_title("Account Segmentation Over 49.4h Capture")
    ax1.legend(loc="upper center", ncol=1, fontsize=8.0)
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            if v >= 0.5:
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.1f}%" if v < 99 else "100%", ha="center", va="bottom", fontsize=7.6, color=C_DARK)

    stages = [
        "Stored RFQs\n(post ingress filter)",
        "Non-Bot RFQs\n(Traders + Preview)",
        "Executed Trades\n(0.10% of non-bot)",
        "Settled Trades\n(44.8% resolved)",
        "Open Trades\n(55.2% unresolved)",
    ][::-1]
    counts = [45_703_454, 24_101_756, 24_920, 11_162, 13_758][::-1]
    cols = [C_SLATE, C_BLUE, C_AMBER, C_GREEN, C_SLATE][::-1]
    y = np.arange(len(stages))
    ax2.barh(y, counts, color=cols, height=0.58)
    ax2.set_xscale("log")
    ax2.set_xlim(2e3, 4.2e8)
    ax2.set_xticks([1e4, 1e5, 1e6, 1e7, 1e8])
    ax2.set_xticklabels(["10k", "100k", "1M", "10M", "100M"])
    ax2.minorticks_off()
    ax2.set_yticks(y, stages, fontsize=8.5)
    ax2.set_xlabel("Count (log scale)")
    ax2.set_title("Live Capture Funnel: RFQs → Executed → Settled")
    for yi, c in zip(y, counts):
        lbl = f"{c/1e6:.2f}M" if c >= 1e6 else f"{c:,}"
        ax2.text(c * 1.18, yi, lbl, va="center", fontsize=8.6, fontweight="bold", color=C_DARK)

    fig.tight_layout(w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_accounts_funnel.png") if save_dir else None)


def make_fig_cadence_and_buysell(save_dir: Path | None) -> str:
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9), gridspec_kw={"width_ratios": [1.45, 1.0]})

    rps = [
        385.5, 361.4, 101.9, 228.7, 286.6, 284.3, 275.6, 280.0, 284.2,
        298.0, 262.5, 253.5, 282.9, 283.1, 266.4, 242.7, 238.9, 243.7,
        249.0, 258.8, 259.9, 260.5, 253.9, 250.0, 257.1, 259.0, 262.4,
        276.6, 265.8, 262.2, 253.4, 253.3, 235.0,
        226.7, 223.8, 227.5, 217.0, 227.4, 227.1, 252.1, 246.6, 236.0,
        253.6, 249.6, 257.2, 259.6, 261.3, 268.2, 263.9, 262.7,
    ]
    trades_hr = [
        521, 732, 1087, 636, 1511, 1051, 927, 493, 243,
        276, 184, 167, 133, 119, 153, 182, 201, 258,
        258, 245, 419, 502, 610, 828, 688, 740, 1155,
        711, 1425, 782, 899, 543, 521,
        498, 496, 483, 371, 294, 296, 219, 243, 259,
        244, 271, 353, 303, 350, 335, 399, 306,
    ]
    x = np.arange(len(rps))
    l1 = ax1.plot(x, rps, color=C_BLUE, linewidth=1.8, label="RFQ Arrival Rate (req/s)")
    ax1.axvline(2.5, color=C_RED, linestyle=":", linewidth=1.2)
    ax1.text(3.1, 368, ">50 rpm filter on", fontsize=8.0, color=C_RED)
    ax1.set_ylabel("RFQ Arrival Rate (req/s)", color=C_BLUE)
    ax1.set_ylim(0, 425)
    ax1.set_xticks([0, 9, 18, 27, 33, 42, 49], ["12-09 15h", "12-10 00h", "12-10 09h", "12-10 18h", "12-11 00h", "12-11 09h", "12-11 16h"], rotation=22, ha="right", fontsize=8.1)
    ax1.set_title("Hourly RFQ Cadence vs. Executed Trade Cycle (49.4h)")

    ax1b = ax1.twinx()
    ax1b.grid(False)
    l2 = ax1b.fill_between(x, trades_hr, color=C_GREEN, alpha=0.22, label="Executed Trades / hr")
    ax1b.plot(x, trades_hr, color=C_GREEN, linewidth=1.2, alpha=0.85)
    ax1b.set_ylabel("Executed Trades / Hour", color=C_GREEN)
    ax1b.set_ylim(0, 1800)
    ax1.legend(handles=[l1[0], l2], loc="upper right", fontsize=8.0)

    metrics = ["RFQs\n(45.70M)", "Executed\n(24,920)", "Cash Volume\n($2.67M)"]
    buy_pct = [77.7, 86.5, 73.4]
    sell_pct = [22.3, 13.5, 26.6]
    x2 = np.arange(len(metrics))
    ax2.bar(x2, buy_pct, width=0.52, color=C_GREEN, label="BUY (YES)")
    ax2.bar(x2, sell_pct, bottom=buy_pct, width=0.52, color=C_RED, label="SELL (YES)")
    ax2.set_xticks(x2, metrics, fontsize=8.8)
    ax2.set_ylabel("Share (%)")
    ax2.set_ylim(0, 114)
    ax2.set_title("BUY vs. SELL Split (100% side=YES)")
    for xi, bp, sp in zip(x2, buy_pct, sell_pct):
        ax2.text(xi, bp / 2, f"BUY\n{bp:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax2.text(xi, bp + sp / 2, f"{sp:.1f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
    ax2.legend(loc="upper center", ncol=2, fontsize=8.2)

    fig.tight_layout(w_pad=2.4)
    return _fig_to_b64(fig, (save_dir / "fig_cadence_buysell.png") if save_dir else None)


def make_fig_rfq_trade_latency(save_dir: Path | None) -> str:
    _apply_nb_style()
    fig, ax = plt.subplots(figsize=(10.2, 3.4))
    edges = np.array([4.0 + 0.5 * i for i in range(39)])
    counts = np.array([
        1, 0, 0, 9, 53, 199, 376, 631, 841, 1041, 1335, 1492, 1749, 1734, 1791, 1637,
        1585, 1391, 1247, 1132, 970, 867, 748, 663, 596, 518, 300, 204, 106, 43, 15, 7, 2, 0, 0, 2, 0, 0
    ])
    centers = (edges[:-1] + edges[1:]) / 2.0
    ax.bar(centers, counts, width=0.47, color=C_BLUE, alpha=0.88, edgecolor="white", linewidth=0.4)
    for val, lbl, col, yoff in [
        (8.62, "p10: 8.6s", C_DARK, 1650),
        (11.62, "p50: 11.6s", C_GREEN, 1880),
        (15.59, "p90: 15.6s", C_AMBER, 1520),
        (17.85, "p99: 17.9s", C_RED, 1220),
    ]:
        ax.axvline(val, color=col, linestyle="--", linewidth=1.4)
        ax.text(val + 0.18, yoff, lbl, color=col, fontsize=8.8, fontweight="bold", va="center")
    ax.set_xlim(5.0, 21.5)
    ax.set_ylim(0, 2080)
    ax.set_xlabel("Elapsed Time (seconds: 0.4s auction + taker accept + 1s Last Look + Polygon finality)")
    ax.set_ylabel("Executed Trades")
    ax.set_title("Time from RFQ_REQUEST to Confirmed RFQ_TRADE (n = 23,291 matched fills)")
    fig.tight_layout()
    return _fig_to_b64(fig, (save_dir / "fig_rfq_trade_latency.png") if save_dir else None)


def make_fig_maker_prices(save_dir: Path | None) -> str:
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))

    bins = ["0–.1", ".1–.2", ".2–.3", ".3–.4", ".4–.5", ".5–.6", ".6–.7", ".7–.8", ".8–.9", ".9–1"]
    buy_c = np.array([7476, 3825, 3033, 2366, 2204, 1309, 638, 411, 269, 34], dtype=float)
    sell_c = np.array([697, 382, 273, 209, 180, 128, 115, 129, 130, 1112], dtype=float)
    buy_pct = buy_c / buy_c.sum() * 100.0
    sell_pct = sell_c / sell_c.sum() * 100.0
    x = np.arange(len(bins))
    w = 0.38
    ax1.bar(x - w / 2, buy_pct, width=w, color=C_BLUE, label="BUY (n=21,565 • med 0.19)")
    ax1.bar(x + w / 2, sell_pct, width=w, color=C_AMBER, label="SELL (n=3,355 • med 0.47)")
    ax1.annotate("33.1% early cash-outs\n(0.90–1.00)", xy=(9.18, 33.1), xytext=(5.4, 31.5),
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.0), fontsize=8.0, color=C_DARK)
    ax1.set_xticks(x, bins, fontsize=8.2)
    ax1.set_xlabel("Clearing Price Bin (YES Share Price)")
    ax1.set_ylabel("Share within Side (%)")
    ax1.set_ylim(0, 41)
    ax1.set_title("Venue Clearing Prices: BUY Entries vs. SELL Cash-Outs")
    ax1.legend(loc="upper center", fontsize=8.2)

    sp_labels = ["<−2¢", "−2..−1", "−1..0", "0..+0.5", "+0.5..1", "+1..2", "+2..3", "+3..5", "+5..10", ">+10¢"]
    sp_counts = [213, 80, 985, 3430, 1121, 674, 230, 188, 116, 106]
    sp_pct = np.array(sp_counts) / sum(sp_counts) * 100.0
    x2 = np.arange(len(sp_labels))
    cols2 = [C_RED if i < 3 else (C_GREEN if i < 6 else C_BLUE) for i in range(len(sp_labels))]
    ax2.bar(x2, sp_pct, color=cols2, width=0.68)
    ax2.set_xticks(x2, sp_labels, rotation=30, ha="right", fontsize=8.0)
    ax2.set_xlabel("Competing Maker Spread vs. M7 Fair Value (cents)")
    ax2.set_ylabel("Share of Clean Fills (%)")
    ax2.set_ylim(0, 56)
    ax2.set_title("Maker Clearing Spread Over M7 Fair (n = 7,143 Tight Pre-Live)")
    ax2.text(
        0.97, 0.94,
        "49.4h tight clean (n=7,143):\nCross-game med: +0.25¢\nSame-game med: +0.70¢",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d1d5db"),
    )

    fig.tight_layout(w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_maker_prices.png") if save_dir else None)


def make_fig_categories_and_sizes(save_dir: Path | None) -> str:
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))

    sports = ["Soccer", "NBA", "Mixed Sports", "Esports", "Tennis", "NHL", "NFL", "UFC/Cricket"][::-1]
    sp_pct = [60.8, 11.7, 10.2, 9.4, 4.3, 1.9, 1.1, 0.7][::-1]
    sp_n = [15146, 2916, 2547, 2337, 1074, 469, 268, 163][::-1]
    y = np.arange(len(sports))
    ax1.barh(y, sp_pct, color=C_BLUE, height=0.62)
    ax1.set_yticks(y, sports)
    ax1.set_xlabel("Share of Executed Trades (%)")
    ax1.set_xlim(0, 79)
    ax1.set_title("Sport Mix (n = 24,920 Trades; 0.30% Geo in Catalog)")
    for yi, p, n in zip(y, sp_pct, sp_n):
        ax1.text(p + 1.0, yi, f"{p:.1f}% ({n:,})", va="center", fontsize=8.3, color=C_DARK)

    leg_labels = ["2 legs", "3 legs", "4 legs", "5 legs", "6+ legs"]
    rfq_leg_pct = [81.9, 5.7, 3.2, 2.3, 6.9]
    trd_leg_pct = [37.7, 19.8, 13.4, 8.7, 20.4]
    x2 = np.arange(len(leg_labels))
    w = 0.36
    b1 = ax2.bar(x2 - w / 2, rfq_leg_pct, width=w, color=C_SLATE, label="All Stored RFQs (45.7M)")
    b2 = ax2.bar(x2 + w / 2, trd_leg_pct, width=w, color=C_GREEN, label="Executed Trades (24.9k)")
    ax2.set_xticks(x2, leg_labels, fontsize=8.8)
    ax2.set_ylabel("Share (%)")
    ax2.set_ylim(0, 96)
    ax2.set_title("Combo Size: All RFQs vs. Executed Trades")
    ax2.legend(loc="upper right", fontsize=8.3)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color=C_DARK)

    fig.tight_layout(w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_categories_sizes.png") if save_dir else None)


def make_fig_market_types(save_dir: Path | None) -> str:
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    mtypes = [
        "Moneyline (ML)", "Total (O/U)", "Spread (Handicap)", "BTTS", "Team Total",
        "1st Half / HT", "Exact Score", "Corners", "Player Props", "Esports Maps", "Other",
    ][::-1]
    exec_pct = [62.56, 18.32, 6.82, 4.81, 2.65, 1.55, 1.34, 0.95, 0.55, 0.32, 0.13][::-1]
    cat_pct = [9.68, 14.01, 15.89, 1.52, 13.32, 9.33, 20.08, 2.64, 8.58, 0.85, 4.09][::-1]

    y = np.arange(len(mtypes))
    h = 0.38
    ax1.barh(y + h / 2, exec_pct, height=h, color=C_GREEN, label="Executed Trade Legs (n = 102,259)")
    ax1.barh(y - h / 2, cat_pct, height=h, color=C_SLATE, alpha=0.75, label="Catalog Listed Legs (n = 67,072)")
    ax1.set_yticks(y, mtypes, fontsize=8.8)
    ax1.set_xlabel("Share of Legs (%)")
    ax1.set_xlim(0, 76)
    ax1.set_title("Live Market Types: Executed Demand vs. Catalog Supply")
    ax1.legend(loc="lower right", fontsize=8.1)
    for yi, ep, cp in zip(y, exec_pct, cat_pct):
        if ep >= 1.0:
            ax1.text(ep + 0.9, yi + h / 2, f"{ep:.1f}%", va="center", fontsize=7.9, fontweight="bold", color=C_DARK)
        elif ep >= 0.2:
            ax1.text(ep + 0.9, yi + h / 2, f"{ep:.1f}%", va="center", fontsize=7.5, color=C_DARK)
        if cp >= 8.0:
            ax1.text(cp + 0.9, yi - h / 2, f"{cp:.1f}%", va="center", fontsize=7.5, color=C_SLATE)

    h_types = [
        "Total (O/U)", "Moneyline (ML)", "Spread (Handicap)", "1st Half / HT",
        "BTTS", "Team Total", "Player Props", "Corners", "Other",
    ][::-1]
    h_pct = [38.92, 24.26, 24.11, 3.91, 3.33, 2.81, 1.25, 1.10, 0.32][::-1]
    h_n = [13180, 8216, 8165, 1323, 1127, 950, 424, 371, 107][::-1]
    y2 = np.arange(len(h_types))
    ax2.barh(y2, h_pct, height=0.6, color=C_BLUE)
    ax2.set_yticks(y2, h_types, fontsize=8.8)
    ax2.set_xlabel("Share of Archive Legs (%)")
    ax2.set_xlim(0, 58)
    ax2.set_title("Historical 5m Archive by Type (n = 33,863)")
    for yi, p, n in zip(y2, h_pct, h_n):
        ax2.text(p + 0.8, yi, f"{p:.1f}% ({n:,})", va="center", fontsize=7.9, color=C_DARK)

    fig.tight_layout(w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_market_types.png") if save_dir else None)


def make_fig_hist_5m_eda(save_dir: Path | None) -> str:
    _apply_nb_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.2))

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec*"]
    bars_m = np.array([2.535, 2.109, 0.525, 1.971, 1.771, 2.578, 1.434, 1.233, 2.439, 3.505, 3.198, 0.764])
    ax = axes[0, 0]
    ax.bar(np.arange(len(months)), bars_m, color=C_BLUE, width=0.65)
    ax.set_xticks(np.arange(len(months)), months, fontsize=8.4)
    ax.set_ylabel("5m Bars (Millions)")
    ax.set_title("Monthly 5m Bar Volume (24.12M Total, 2026)")
    ax.set_ylim(0, 4.1)

    ax = axes[0, 1]
    sp = ["Soccer\n(2,488 games)", "NBA\n(1,060 games)", "NFL\n(253 games)"]
    legs_k = [21.01, 9.42, 3.43]
    win_rt = [40.8, 48.1, 45.2]
    x = np.arange(len(sp))
    bars = ax.bar(x, legs_k, width=0.5, color=[C_GREEN, C_BLUE, C_AMBER])
    ax.set_xticks(x, sp, fontsize=8.6)
    ax.set_ylabel("Unique Legs (Thousands)")
    ax.set_ylim(0, 26)
    ax.set_title("Historical Archive by Sport (33,863 Legs)")
    for b, lk, wr in zip(bars, legs_k, win_rt):
        ax.text(b.get_x() + b.get_width() / 2, lk + 0.6, f"{lk:.1f}k legs\n({wr:.1f}% YES win)", ha="center", va="bottom", fontsize=8.2, color=C_DARK)

    ax = axes[1, 0]
    cov_lbl = ["0–6h", "6–12h", "12–24h", "24–48h", "48–72h"]
    cov_n = np.array([214, 693, 1673, 5313, 25970])
    cov_pct = cov_n / cov_n.sum() * 100.0
    bars3 = ax.bar(np.arange(len(cov_lbl)), cov_pct, width=0.55, color=C_GREEN)
    ax.set_xticks(np.arange(len(cov_lbl)), cov_lbl)
    ax.set_ylabel("Share of Legs (%)")
    ax.set_ylim(0, 92)
    ax.set_title("Pre-Live Window Coverage (Median 71.9h / 854 Bars)")
    for b, p in zip(bars3, cov_pct):
        ax.text(b.get_x() + b.get_width() / 2, p + 1.8, f"{p:.1f}%", ha="center", va="bottom", fontsize=8.4, color=C_DARK)

    ax = axes[1, 1]
    pbins = ["0–.1", ".1–.2", ".2–.3", ".3–.4", ".4–.5", ".5–.6", ".6–.7", ".7–.8", ".8–.9", ".9–1"]
    pvals = np.array([2.477, 2.497, 3.825, 2.756, 3.854, 3.828, 1.751, 1.338, 0.839, 0.953])
    ax.bar(np.arange(len(pbins)), pvals, width=0.68, color=C_SLATE)
    ax.set_xticks(np.arange(len(pbins)), pbins, fontsize=8.1)
    ax.set_xlabel("Single-Leg Price Bin")
    ax.set_ylabel("5m Bars (Millions)")
    ax.set_ylim(0, 4.5)
    ax.set_title("Price Distribution Across All 24.12M 5m Bars")

    fig.tight_layout(h_pad=2.2, w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_hist_5m_eda.png") if save_dir else None)


def make_fig_parser_bugs(save_dir: Path | None) -> str:
    _apply_nb_style()
    fig, ax = plt.subplots(figsize=(10.2, 3.2))
    labels = [
        "Unused neg_risk_market_id (exact P=0 missed)",
        "1st Half parsed as line = 1.0",
        "Corners mislabeled as match score totals",
        "Split event_id hiding 69% of live same-game",
        "Odd / Even both assigned sign = +1",
        "Team years parsed as lines (e.g. Como 1907)",
    ][::-1]
    counts = [5766, 4084, 1396, 1232, 906, 784][::-1]
    y = np.arange(len(labels))
    colors = [C_RED if c >= 1200 else C_AMBER for c in counts]
    ax.barh(y, counts, color=colors, height=0.6)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Affected Rows / Trades Caught in Forensic Audit")
    ax.set_title("Raw Metadata & Parser Pitfalls Fixed Before Modeling")
    ax.set_xlim(0, 6800)
    for yi, c in zip(y, counts):
        ax.text(c + 90, yi, f"{c:,}", va="center", fontsize=8.8, fontweight="bold", color=C_DARK)
    fig.tight_layout()
    return _fig_to_b64(fig, (save_dir / "fig_parser_bugs.png") if save_dir else None)


# ---------------------------------------------------------------------------
# Tab 3 Figure: Wire-to-Wire Latency + Per-Service Memory Footprint
# ---------------------------------------------------------------------------
def make_fig_infra_latency_and_ram(pl: dict[str, Any], save_dir: Path | None) -> str:
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Wire-to-wire latency breakdown vs 400ms auction deadline (log scale)
    items = [
        ("WS Decode + Bot Filter", 0.17, C_GREEN),
        ("Local Pricing Eval (p50)", pl["eval_p50_ms"], C_GREEN),
        ("Local Pricing Eval (p99)", pl["eval_p99_ms"], C_GREEN),
        ("Wire-to-Wire: EU Colo (eu-west-2)", 17.5, C_BLUE),
        ("Wire-to-Wire: London Cloud", 37.5, C_BLUE),
        ("Wire-to-Wire: US-East Cloud", 107.5, C_AMBER),
        ("Wire-to-Wire: Tokyo (20.6% miss)", 365.5, C_RED),
    ][::-1]
    y = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    ax1.barh(y, vals, color=cols, height=0.58)
    ax1.axvline(400.0, color=C_RED, linestyle="--", linewidth=1.4, label="400 ms quote deadline")
    ax1.set_xscale("log")
    ax1.set_xlim(0.1, 1400)
    ax1.set_xticks([0.2, 1, 5, 20, 100, 400])
    ax1.set_xticklabels(["0.2ms", "1ms", "5ms", "20ms", "100ms", "400ms"])
    ax1.minorticks_off()
    ax1.set_yticks(y, [it[0] for it in items], fontsize=8.4)
    ax1.set_xlabel("Latency (ms, log scale)")
    ax1.set_title("Wire-to-Wire Latency vs. 400 ms Budget")
    for yi, v in zip(y, vals):
        ax1.text(v * 1.18, yi, f"{v:.2f}ms" if v < 10 else f"{v:.0f}ms", va="center", fontsize=8.2, color=C_DARK)
    ax1.legend(loc="upper right", fontsize=8.0)

    # Right: Measured RSS RAM per live service (MB)
    svcs = [
        "Data Ingestor\n(run_listener)",
        "Paper Bot + UI\n(run_paper_desk)",
        "Parquet Child\n(VmHWM, 90s/hr)",
        "Storage Worker\n(data/live)",
    ][::-1]
    rams = [1255, int(round(pl["ram_mb"])), 257, 230][::-1]
    scols = [C_BLUE, C_GREEN, C_AMBER, C_SLATE][::-1]
    y2 = np.arange(len(svcs))
    ax2.barh(y2, rams, color=scols, height=0.56)
    ax2.axvline(1500, color=C_RED, linestyle=":", linewidth=1.3, label="1,500 MB alert threshold")
    ax2.set_yticks(y2, svcs, fontsize=8.5)
    ax2.set_xlabel("Resident Memory (MB RSS)")
    ax2.set_xlim(0, 1750)
    ax2.set_title("Live Service Memory Footprint (15 GiB Host)")
    for yi, r in zip(y2, rams):
        ax2.text(r + 30, yi, f"{r:,} MB", va="center", fontsize=8.4, fontweight="bold", color=C_DARK)
    ax2.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_infra_latency_ram.png") if save_dir else None)


# ---------------------------------------------------------------------------
# Tabs 4, 5, 7 Matching Matplotlib Figures
# ---------------------------------------------------------------------------
def make_fig_goal_grid(save_dir: Path | None) -> str:
    _apply_nb_style()

    def pmf(k: int, lam: float) -> float:
        return exp(-lam) * (lam ** k) / factorial(k)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    specs = [
        (
            axes[0],
            "Positive Dependence: BTTS Yes + Over 2.5\n(PSV vs. Atlético • Naive 43.6% vs. M7 55.8% | Mkt 55.7%)",
            1.72, 1.48,
            lambda h, a: (h >= 1 and a >= 1),
            lambda h, a: (h + a >= 3),
        ),
        (
            axes[1],
            "Negative Dependence: BTTS No + Over 2.5\n(Thun vs. Gent • Naive 23.7% vs. M7 9.9% | Mkt 10.0%)",
            1.38, 1.46,
            lambda h, a: (h == 0 or a == 0),
            lambda h, a: (h + a >= 3),
        ),
    ]
    cmap = matplotlib.colors.ListedColormap(["#f3f4f6", "#dbeafe", "#fef3c7", C_GREEN])
    for ax, title, lh, la, fnA, fnB in specs:
        cat = np.zeros((5, 5), dtype=int)
        probs = np.zeros((5, 5), dtype=float)
        for h in range(5):
            for a in range(5):
                probs[h, a] = pmf(h, lh) * pmf(a, la) * 100.0
                inA, inB = fnA(h, a), fnB(h, a)
                cat[h, a] = 3 if (inA and inB) else (1 if inA else (2 if inB else 0))
        ax.imshow(cat, cmap=cmap, vmin=0, vmax=3, aspect="equal")
        ax.grid(False)
        for h in range(5):
            for a in range(5):
                txt_col = "white" if cat[h, a] == 3 else C_DARK
                ax.text(a, h, f"{h}–{a}\n{probs[h, a]:.1f}%", ha="center", va="center",
                        fontsize=8.2, fontweight="bold" if cat[h, a] == 3 else "normal", color=txt_col)
        ax.set_xticks(range(5), [f"A={a}" for a in range(5)])
        ax.set_yticks(range(5), [f"H={h}" for h in range(5)])
        ax.set_xlabel("Away Goals")
        ax.set_ylabel("Home Goals")
        ax.set_title(title, fontsize=9.8)
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
        ax.tick_params(which="minor", bottom=False, left=False)

    handles = [
        Patch(facecolor=C_GREEN, edgecolor="#374151", label="Both legs win (A ∩ B)"),
        Patch(facecolor="#dbeafe", edgecolor="#374151", label="Leg A only (BTTS)"),
        Patch(facecolor="#fef3c7", edgecolor="#374151", label="Leg B only (Over 2.5)"),
        Patch(facecolor="#f3f4f6", edgecolor="#374151", label="Neither"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), frameon=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_goal_grid.png") if save_dir else None)


def make_fig_corr_intuition(save_dir: Path | None) -> str:
    """Tab 4 Section 4: Linear Interpolation vs. Exact Gaussian Copula + Why 100% Corr = min(p1, p2)."""
    from scipy.stats import multivariate_normal, norm as sp_norm
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))

    rhos = np.linspace(-0.995, 0.995, 161)

    def copula_curve(p1: float, p2: float) -> tuple[np.ndarray, np.ndarray]:
        z1, z2 = float(sp_norm.ppf(p1)), float(sp_norm.ppf(p2))
        lo, hi, prod = max(0.0, p1 + p2 - 1.0), min(p1, p2), p1 * p2
        gauss = np.array([
            float(multivariate_normal.cdf([z1, z2], mean=[0.0, 0.0], cov=[[1.0, float(r)], [float(r), 1.0]]))
            for r in rhos
        ]) * 100.0
        lin = np.where(rhos >= 0.0, prod + rhos * (hi - prod), prod + (-rhos) * (lo - prod)) * 100.0
        return gauss, lin

    # Left: Equal odds (0.70, 0.70) — Linear guess vs Gaussian copula
    g1, l1 = copula_curve(0.70, 0.70)
    ax1.plot(rhos, l1, color=C_SLATE, linestyle="--", linewidth=1.6, label="Linear interpolation guess")
    ax1.plot(rhos, g1, color=C_GREEN, linewidth=2.3, label="Exact Gaussian copula C(ρ)")
    ax1.fill_between(rhos, g1, l1, color=C_AMBER, alpha=0.14, label="Non-linear gap (up to −4.7¢)")
    ax1.axvline(0.0, color="#9ca3af", linewidth=0.9, linestyle=":")
    ax1.scatter([0.0, 0.30, 0.70], [49.0, 52.81, 59.05], color=C_GREEN, s=34, zorder=5)
    ax1.scatter([0.30, 0.70], [55.30, 63.70], color=C_SLATE, s=28, zorder=5)
    ax1.annotate("ρ = +0.30:\nLinear 55.3¢\nCopula 52.8¢ (−2.5¢)", xy=(0.30, 52.81), xytext=(-0.82, 57.5),
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.0), fontsize=7.9, color=C_DARK,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d1d5db"))
    ax1.annotate("ρ = +0.70:\n−4.7¢ gap", xy=(0.70, 59.05), xytext=(0.15, 43.2),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.0), fontsize=7.9, color=C_DARK)
    ax1.set_xlim(-1.02, 1.02)
    ax1.set_ylim(37, 75)
    ax1.set_xlabel("Underlying Return Correlation (ρ)")
    ax1.set_ylabel("Joint Combo Fair Value (cents)")
    ax1.set_title("BTC > X & ETH > Y (0.70 / 0.70): Linear vs. Copula")
    ax1.legend(loc="upper left", fontsize=7.8)

    # Right: Unequal odds (0.70, 0.30) — Proving 100% corr = min(p1, p2) = 30c, NEVER max = 70c
    g2, l2 = copula_curve(0.70, 0.30)
    ax2.axhspan(30.0, 76.0, color=C_RED, alpha=0.07)
    ax2.axhline(70.0, color=C_RED, linestyle=":", linewidth=1.4, label="max(0.70, 0.30) = 70¢ (impossible!)")
    ax2.axhline(30.0, color=C_GREEN, linestyle="--", linewidth=1.4, label="min(0.70, 0.30) = 30¢ (exact 100% cap)")
    ax2.plot(rhos, l2, color=C_SLATE, linestyle="--", linewidth=1.4, label="Linear interpolation guess")
    ax2.plot(rhos, g2, color=C_BLUE, linewidth=2.3, label="Exact Gaussian copula C(ρ)")
    ax2.axvline(0.0, color="#9ca3af", linewidth=0.9, linestyle=":")
    ax2.scatter([0.0, 0.995], [21.0, 30.0], color=C_BLUE, s=34, zorder=5)
    ax2.text(0.0, 41.5, "IMPOSSIBLE ZONE\nBoth cannot win >30% of the time\nif Leg 2 only wins 30%",
             ha="center", va="center", fontsize=8.1, color=C_RED, fontweight="bold")
    ax2.annotate("ρ=0: 21.0¢", xy=(0.0, 21.0), xytext=(-0.55, 6.0),
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.9), fontsize=8.0, color=C_DARK)
    ax2.set_xlim(-1.02, 1.02)
    ax2.set_ylim(-2, 79)
    ax2.set_xlabel("Underlying Return Correlation (ρ)")
    ax2.set_ylabel("Joint Combo Fair Value (cents)")
    ax2.set_title("Unequal Odds (0.70 / 0.30): Why 100% Corr = min, Not max")
    ax2.legend(loc="upper left", fontsize=7.5)

    fig.tight_layout(w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_corr_intuition.png") if save_dir else None)


def make_fig_quoting_risk(save_dir: Path | None) -> str:
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))

    steps = ["Naive\n(p1×p2)", "M7 4D\nFair", "−Base\n1.5¢", "−Liq\n0.8¢", "−Corr\n1.2¢", "−Widen\n1.7¢", "Final\nQuote"]
    bottoms = [0.0, 0.0, 12.23, 11.48, 10.28, 8.56, 0.0]
    heights = [16.72, 13.73, 1.50, 0.75, 1.20, 1.72, 8.56]
    colors = [C_SLATE, C_BLUE, C_AMBER, C_AMBER, C_AMBER, C_RED, C_GREEN]
    x = np.arange(len(steps))
    ax1.bar(x, heights, bottom=bottoms, color=colors, width=0.58, edgecolor="#374151", linewidth=0.6)
    ax1.set_xticks(x, steps, fontsize=8.3)
    ax1.set_ylabel("Price (cents)")
    ax1.set_ylim(0, 20.5)
    ax1.set_title("Live SELL Quote Waterfall Example (Soccer 2-Leg)")
    for xi, b, h, lbl in zip(x, bottoms, heights, ["16.7¢", "13.7¢", "−1.5¢", "−0.8¢", "−1.2¢", "−1.7¢", "8.6¢"]):
        ax1.text(xi, b + h + 0.45, lbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_DARK)

    u = np.linspace(0, 100, 200)
    widen_c = 2.5 * np.maximum(0.0, u / 100.0 - 0.25)
    base_c = np.full_like(u, 1.5)
    ax2.plot(u, base_c, linestyle="--", color=C_SLATE, linewidth=1.3, label="Base edge (1.5¢)")
    ax2.plot(u, base_c + widen_c, color=C_BLUE, linewidth=2.2, label="Base + utilization widen (paper_desk.py)")
    ax2.fill_between(u, base_c, base_c + widen_c, color=C_BLUE, alpha=0.14)
    ax2.axvline(25, color=C_AMBER, linestyle=":", linewidth=1.4, label="25% util: widening starts ($6.25k)")
    ax2.axvline(100, color=C_RED, linestyle="--", linewidth=1.4, label="100% cap: reject ($25k locked)")
    ax2.set_xlabel("Portfolio Cap Utilization (% of $25k max locked)")
    ax2.set_ylabel("Half-Spread Component (cents)")
    ax2.set_ylim(0, 4.5)
    ax2.set_xlim(0, 105)
    ax2.set_title("Dynamic Spread Widening vs. Portfolio Utilization")
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout(w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_quoting_risk.png") if save_dir else None)


def make_fig_param_sensitivity(save_dir: Path | None) -> str:
    """Tab 5: Empirical Base-Edge Sensitivity ($50k Replay) + Live Pending-Weight Counterfactual."""
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))

    # Left: Base Edge Sensitivity on $50k Replay (27.6h)
    lbls = ["0.50¢", "0.75¢", "1.00¢", "1.50¢\n(Def)", "2.00¢", "Asym\n.75/1.5"]
    real_k = [4.095, 6.711, 7.025, 4.986, 5.074, 7.315]
    sg_k = [-0.139, 0.340, 0.342, 0.353, 0.758, 0.762]
    dd_k = [-2.373, -2.228, -2.713, -1.889, -1.900, -2.180]
    x = np.arange(len(lbls))
    w = 0.27
    b1 = ax1.bar(x - w, real_k, width=w, color=C_GREEN, label="Realized P&L ($k)")
    b2 = ax1.bar(x, sg_k, width=w, color=C_BLUE, label="Same-Game P&L ($k)")
    b3 = ax1.bar(x + w, dd_k, width=w, color=C_RED, alpha=0.85, label="Max Downswing ($k)")
    ax1.axhline(0, color="#111827", linewidth=0.9)
    ax1.set_xticks(x, lbls, fontsize=8.3)
    ax1.set_ylabel("Dollars ($ thousands)")
    ax1.set_ylim(-4.2, 10.2)
    ax1.set_title("Base-Edge Sensitivity ($50k Causal Replay)")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.6)
    for b, v in zip(b1, real_k):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.18, f"+${v:.1f}k", ha="center", va="bottom", fontsize=7.2, color=C_DARK)
    ax1.annotate("SG bleeds (−$139)", xy=(0.0, -0.18), xytext=(0.1, -3.75),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95), fontsize=7.6, color=C_RED, fontweight="bold")
    ax1.annotate("Min DD (−$1.89k)", xy=(3.27, -1.92), xytext=(3.15, -3.75),
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.95), fontsize=7.5, color=C_DARK)

    # Right: Live Paper Counterfactual (n = 2,177 quoted trades): pw=0.15 vs pw=0.015
    bases = ["0.50¢", "1.00¢", "1.50¢ (Def)", "2.00¢"]
    cur_fills = [173, 128, 110, 91]
    fix_fills = [421, 262, 184, 147]
    cur_ev = [663, 523, 474, 406]
    fix_ev = [1194, 878, 582, 518]
    x2 = np.arange(len(bases))
    w2 = 0.35
    p1 = ax2.bar(x2 - w2 / 2, cur_ev, width=w2, color=C_SLATE, label="Current Live (pw=0.15, ~95% widened)")
    p2 = ax2.bar(x2 + w2 / 2, fix_ev, width=w2, color=C_GREEN, label="Exec-Only Widen (pw=0.015)")
    ax2.set_xticks(x2, bases, fontsize=8.6)
    ax2.set_ylabel("Expected Edge ($ on Quoted Live Trades)")
    ax2.set_ylim(0, 1480)
    ax2.set_title("Live Counterfactual: Fixing Phantom Pending Load")
    ax2.legend(loc="upper right", fontsize=7.9)
    for b, ev, nf in zip(p1, cur_ev, cur_fills):
        ax2.text(b.get_x() + b.get_width() / 2, ev + 22, f"${ev}\n({nf}f)", ha="center", va="bottom", fontsize=7.4, color=C_SLATE)
    for b, ev, nf in zip(p2, fix_ev, fix_fills):
        ax2.text(b.get_x() + b.get_width() / 2, ev + 22, f"${ev}\n({nf}f)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_DARK)

    fig.tight_layout(w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_param_sensitivity.png") if save_dir else None)


def make_fig_capital_saturation(save_dir: Path | None) -> str:
    """Tab 5: Capital Scaling & Returns Saturation Curve ($10k -> $500k) on 49.4h capture."""
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))

    cap_lbls = ["$10k", "$25k", "$50k", "$100k", "$250k", "$500k"]
    x = np.arange(len(cap_lbls))
    # Audited 49.4h proportional-cap replay (14k books)
    ev_cur = [806, 1556, 2154, 2767, 3774, 4224]
    ev_tight = [624, 1280, 2136, 3047, 4384, 5634]
    roi_cur = [8.06, 6.23, 4.31, 2.77, 1.51, 0.85]
    roi_tight = [6.24, 5.12, 4.27, 3.05, 1.75, 1.13]
    util_cur = [50.0, 50.0, 44.8, 37.6, 28.5, 18.1]
    util_tight = [50.0, 50.0, 50.0, 49.7, 42.0, 35.0]

    ax1.plot(x, ev_cur, color=C_BLUE, marker="o", linewidth=2.1, label="Current 14k Books (+1.5¢ flat)")
    ax1.plot(x, ev_tight, color=C_GREEN, marker="s", linewidth=2.1, linestyle="--", label="14k Books (+0.5¢ cross / +1.5¢ SG)")
    ax1.axvspan(2.0, 3.0, color=C_GREEN, alpha=0.09, label="Optimal today ($50k–$100k)")
    ax1.set_xticks(x, cap_lbls, fontsize=8.8)
    ax1.set_xlabel("Initial Bankroll (Proportional 50% Cap / 6% Match / 3% Trade)")
    ax1.set_ylabel("Expected Daily Edge ($ / day)")
    ax1.set_ylim(0, 6600)
    ax1.set_title("Expected Daily Profit Saturation (14k Book Coverage)")
    ax1.legend(loc="upper left", fontsize=7.9)
    for xi, vc, vt in zip(x, ev_cur, ev_tight):
        y_off = -340 if xi >= 3 else (360 if xi == 2 else 220)
        ax1.text(xi, vc + y_off, f"${vc:,}", ha="center", va="center", fontsize=7.6, color=C_BLUE, fontweight="bold")
        if xi >= 3:
            ax1.text(xi, vt + 240, f"${vt:,}", ha="center", va="bottom", fontsize=7.6, color=C_GREEN, fontweight="bold")
    ax1.annotate("Saturates ~$150k–$200k:\n+$250k adds only +$450/d", xy=(5, 4224), xytext=(2.85, 1450),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0), fontsize=7.8, color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#fecaca"))

    l1 = ax2.plot(x, util_cur, color=C_BLUE, marker="o", linewidth=2.0, label="Peak Exec Util % (+1.5¢ flat)")
    l2 = ax2.plot(x, util_tight, color=C_GREEN, marker="s", linewidth=1.8, linestyle="--", label="Peak Exec Util % (+0.5¢ cross)")
    ax2.set_xticks(x, cap_lbls, fontsize=8.8)
    ax2.set_xlabel("Initial Bankroll")
    ax2.set_ylabel("Peak Executed Utilization (% of Bankroll)", color=C_BLUE)
    ax2.set_ylim(0, 70)
    ax2.set_title("Capital Utilization & Daily ROI Compression")

    ax2b = ax2.twinx()
    ax2b.grid(False)
    l3 = ax2b.plot(x, roi_cur, color=C_AMBER, marker="^", linewidth=1.9, linestyle=":", label="Exp Daily ROI % (+1.5¢ flat)")
    ax2b.set_ylabel("Expected Daily ROI (% / day)", color=C_AMBER)
    ax2b.set_ylim(0, 10.6)
    for xi, u, r in zip(x, util_cur, roi_cur):
        y_u = u - 4.2 if xi in (0, 2, 3, 4, 5) else u + 3.0
        ax2.text(xi, y_u, f"{u:.0f}%", ha="center", va="center", fontsize=7.5, color=C_BLUE)
        ax2b.text(xi, r + 0.45, f"{r:.1f}%", ha="center", va="bottom", fontsize=7.4, color=C_AMBER, fontweight="bold")
    ax2.legend(handles=l1 + l2 + l3, loc="upper right", fontsize=7.6)

    fig.tight_layout(w_pad=2.4)
    return _fig_to_b64(fig, (save_dir / "fig_capital_saturation.png") if save_dir else None)


def make_fig_replay_m7_vs_naive(save_dir: Path | None) -> str:
    """Tab 6: Direct Chronological Comparison — M7 4D Physics vs. Naive Models on $50k Replay."""
    _apply_nb_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Exact bit-for-bit verified cumulative settlement series from day2_replay_and_risk.ipynb
    m7_real = [
        0.0, 7.55, -164.25, -70.21, -69.97, -63.39, -5.49, 89.11, 93.96, 101.62, 102.71, 91.02, 81.88, 98.1, 80.15, 89.59,
        178.58, 254.57, 648.66, 698.62, 712.98, 713.1, 714.48, 711.84, 657.82, 654.9, 653.83, 470.8, 446.95, 447.76, 491.13,
        492.08, 440.05, 464.35, 662.42, 674.42, 1639.25, 1644.06, 1667.58, 1665.76, 1689.59, 1699.01, 1750.98, 1753.18, 1937.28,
        1972.42, 2060.11, 2064.34, 2083.19, 1982.71, 1976.53, 1980.93, 1776.32, 1915.64, 3227.4, 3214.25, 3205.18, 3232.34,
        3208.78, 3213.32, 3377.74, 3591.35, 3593.15, 3513.23, 3610.31, 4160.3, 4183.24, 4181.74, 4378.09, 4385.85, 4395.36,
        4395.97, 4398.59, 4399.39, 4399.48, 2899.63, 2996.33, 2990.1, 3010.48, 3005.33, 2943.89, 2991.54, 2976.92, 2981.24,
        2995.28, 2998.55, 2940.57, 2939.68, 2918.57, 2916.99, 3014.83, 3112.32, 4079.16, 4130.82, 4162.6, 4143.4, 4517.92,
        3165.07, 3152.42, 3169.33, 3165.54, 3559.65, 2672.77, 2876.72, 2796.92, 2796.23, 2896.92, 2676.08, 2628.79, 3915.72,
        3915.68, 3962.76, 4047.17, 4158.56, 4157.97, 4149.96, 4540.33, 4529.88, 4517.45, 4506.12, 4540.06, 4577.06, 4881.64,
        4899.93, 4909.28, 4780.1, 4737.53, 4696.84, 4648.69, 4604.94, 4937.47, 4966.19, 4965.62, 4965.54, 4969.88, 4993.12,
        5024.78, 5029.04, 5031.77, 5041.35, 5003.09, 5001.99, 4999.81, 4994.73, 4599.5, 4608.91, 4616.43, 4624.8, 4652.86,
        4581.98, 4604.41, 4652.11, 4700.72, 4687.54, 4921.52, 5015.17, 5037.67, 5038.47, 5033.35, 5015.36, 5004.8, 4994.24,
        5023.52, 5016.11, 5009.32, 4997.4, 5011.65, 5011.0, 5017.94, 5016.72, 5008.73, 5007.93, 5006.53, 5005.14, 5004.71,
        5001.56, 4986.36,
    ]
    m7_exp = [
        0.0, 0.46, 4.27, 6.38, 6.4, 6.8, 10.32, 13.86, 14.03, 14.72, 14.9, 15.74, 16.62, 22.68, 23.28, 25.18, 31.17, 39.42,
        52.8, 54.9, 56.09, 56.12, 56.22, 56.37, 58.38, 58.53, 58.64, 79.9, 81.69, 81.89, 85.9, 85.97, 88.49, 90.71, 112.23,
        113.27, 164.26, 164.8, 166.54, 166.63, 167.66, 168.79, 175.82, 176.54, 190.69, 194.08, 203.71, 203.87, 206.79, 210.8,
        211.31, 211.49, 217.75, 223.89, 281.6, 282.03, 282.43, 285.05, 288.05, 288.26, 292.63, 300.71, 301.01, 304.65, 308.91,
        335.77, 339.56, 339.65, 344.82, 345.29, 346.99, 347.22, 348.4, 348.46, 348.5, 409.48, 414.67, 414.82, 416.38, 416.52,
        418.21, 420.09, 420.46, 420.63, 421.9, 422.23, 425.4, 425.45, 426.19, 426.24, 429.8, 432.13, 473.11, 476.58, 479.43,
        481.66, 498.18, 556.94, 557.43, 558.63, 558.82, 581.44, 622.05, 652.18, 656.36, 656.44, 660.57, 668.88, 672.09, 736.56,
        736.57, 743.1, 749.35, 768.42, 768.44, 768.69, 796.36, 796.64, 796.93, 797.21, 803.87, 805.09, 831.52, 834.59, 834.98,
        850.42, 856.06, 861.26, 868.05, 873.96, 920.91, 925.99, 926.03, 926.05, 926.36, 927.19, 929.91, 930.28, 930.42, 931.74,
        933.52, 933.6, 933.71, 934.23, 956.57, 957.84, 961.02, 962.02, 963.22, 968.86, 970.51, 976.49, 981.52, 982.14, 1012.73,
        1021.33, 1021.92, 1022.1, 1022.35, 1022.81, 1023.08, 1023.35, 1024.06, 1024.73, 1025.11, 1025.62, 1029.98, 1030.0,
        1030.46, 1030.49, 1030.79, 1030.82, 1030.87, 1030.91, 1030.93, 1031.07, 1031.74,
    ]
    naive_live = [
        0.0, 7.55, -164.25, -171.77, -77.73, -77.48, -70.89, -64.11, -6.05, 88.56, 93.41, 101.1, 76.31, 79.74, 80.89, 69.19,
        60.07, 32.72, 46.61, 53.93, 66.28, 78.47, 701.15, 856.56, 858.54, 874.85, 856.81, 866.33, 955.63, 1031.62, 1426.62,
        1447.05, 1428.73, 1451.03, 1468.77, 1460.53, 1472.36, 1486.79, 1471.89, 1472.01, 1477.59, 1478.98, 1476.34, 1422.41,
        1419.48, 1418.42, 1252.38, 1228.58, 1229.48, 1230.3, 1273.95, 1274.9, 1222.88, 1247.17, 1445.25, 1457.25, 2422.08,
        2425.9, 2449.42, 2445.04, 2443.22, 2467.05, 2476.48, 2528.45, 2530.65, 2714.74, 2749.88, 2838.08, 2842.32, 2861.16,
        2760.68, 2754.5, 2758.91, 2554.31, 2693.99, 4005.84, 3992.69, 4052.64, 4043.59, 4070.76, 4047.21, 4051.75, 4216.24,
        4430.29, 4432.1, 4352.19, 4902.85, 4925.85, 4924.35, 5120.84, 5135.84, 5173.35, 5177.11, 5195.0, 5222.95, 5267.57,
        5275.35, 5275.96, 5278.69, 5278.78, 3778.93, 3875.63, 3869.4, 3889.78, 3884.63, 3823.31, 3870.96, 3856.35, 3860.67,
        3874.77, 3878.06, 3820.18, 3819.29, 3798.18, 3796.6, 3894.6, 4863.41, 4915.07, 4946.88, 4927.82, 5303.58, 3954.7,
        3942.07, 3959.03, 3955.24, 4351.62, 3468.02, 3674.41, 3594.61, 3563.4, 3711.49, 3710.61, 3711.28, 3812.19, 3765.15,
        5063.36, 4883.71, 4883.67, 4931.47, 5016.34, 4768.07, 4722.33, 4368.19, 4251.84, 4116.77, 4078.13, 4191.13, 4190.54,
        4182.56, 4572.47, 4562.05, 4549.66, 4538.36, 4572.94, 4562.12, 4562.43, 4599.53, 4617.66, 4627.06, 4472.78, 4421.34,
        4372.36, 4314.97, 4262.53, 4647.58, 4684.89, 4684.33, 4684.25, 4688.6, 4652.56, 4675.87, 4706.51, 4710.64, 4713.36,
        4675.24, 4674.14, 4671.96, 4666.91, 4268.29, 4276.04, 4284.48, 4288.02, 4316.15, 4245.91, 4292.09, 4340.84, 4327.73,
        4334.45, 4330.78, 4567.42, 4661.83, 4684.35, 4670.04, 4670.86, 4667.96, 4662.87, 4644.93, 4634.4, 4623.87, 4653.21,
        4645.85, 4642.82, 4636.04, 4624.14, 4623.49, 4608.71, 4615.67, 4614.45, 4606.48, 4605.68, 4604.29, 4602.9, 4602.47,
        4599.33, 4584.15,
    ]
    naive_raw = [
        0.0, 0.84, 1.66, -9.46, -1.91, -1492.52, -1503.73, -998.7, -2456.52, -2628.05, -2635.57, -2541.51, -2541.26, -2539.68,
        -2533.1, -2532.77, -2525.99, -2525.54, -2430.25, -2422.3, -2447.08, -2444.89, -2441.46, -2440.3, -2451.75, -2460.73,
        -2487.74, -2473.85, -2466.53, -2454.17, -2441.99, -1819.03, -1662.69, -1660.7, -1678.67, -1588.01, -1587.04, -1509.13,
        -1112.47, -1091.79, -1082.29, -1100.6, -1078.13, -1059.71, -1103.91, -1101.49, -1089.61, -1104.49, -1104.36, -1098.73,
        -1097.33, -1150.74, -1153.61, -1154.66, -1176.71, -1341.75, -1365.21, -1364.3, -1363.45, -1319.49, -1362.2, -1356.82,
        -1408.36, -1383.28, -1179.92, -1393.31, -1380.99, -409.44, -405.55, -382.04, -386.39, -388.18, -364.35, -310.59,
        -308.27, -119.97, -52.69, -16.71, 75.26, 79.5, 74.94, 127.26, 137.53, 114.51, -115.09, -145.59, -475.99, -471.52,
        -466.18, -302.07, -286.14, 46.84, 81.24, -121.7, 18.99, -8.7, 1331.63, 1331.72, 1400.25, 939.33, 1000.03, 1009.1,
        1000.27, 1027.86, 1004.88, 913.2, 917.81, 1083.48, 1085.38, 1006.36, 1559.45, 1583.04, 1581.54, 1596.7, 1634.76,
        1637.59, 1641.39, 1659.49, 1687.62, 1733.59, 1741.43, 1742.04, 1744.85, 1744.94, 245.42, 342.98, 337.87, 340.65,
        388.54, 373.99, 378.36, 379.26, 362.81, 152.78, 156.1, 108.83, 51.08, 50.18, 29.11, 27.53, 125.8, 1097.1, 1148.91,
        1130.02, 1225.33, 1602.33, 257.56, 244.97, 261.99, 258.22, 656.33, -223.45, -220.71, -218.07, -1.67, -32.41, 116.63,
        85.61, 84.74, 85.4, 186.62, 187.63, 140.75, 142.88, 144.77, 1447.82, 1268.72, 1272.45, 1321.04, 1406.8, 1160.16,
        1114.53, 762.64, 647.01, 512.79, 474.28, 590.48, 589.9, 593.53, 614.63, 606.71, 998.26, 1166.57, 1248.47, 1411.1,
        1533.63, 1572.16, 1625.06, 1730.24, 1719.84, 1707.47, 1696.19, 1731.45, 1720.65, 1720.98, 1778.66, 1797.1, 2014.59,
        2010.75, 1989.26, 1995.08, 1996.0, 2005.31, 1839.15, 1848.65, 1842.37, 391.14, -256.69, -658.39, -859.24, -959.66,
        -1009.88, -1013.01, -1066.07, -1084.56, -1085.12, -1080.74, -1116.63, -1093.18, -1062.32, -1058.16, -1055.39, -1057.29,
        -1058.39, -1063.24, -1083.32, -1481.69, -1473.6, -1465.12, -1461.56, -1433.37, -1503.17, -1456.51, -1407.22, -1407.92,
        -1420.99, -1414.18, -1417.8, -1323.55, -1300.83, -1315.02, -1314.17, -1317.06, -1308.02, -1313.08, -1330.98, -1341.49,
        -1352.0, -1359.29, -1362.28, -1369.04, -1380.93, -1381.58, -1396.17, -1389.17, -1390.39, -1388.45, -1396.36, -1397.16,
        -1398.54, -1399.92, -1400.35, -1377.98, -1393.12,
    ]

    ax1.axhline(0, color="#111827", linewidth=0.9)
    ax1.plot(np.arange(len(m7_real)), m7_real, color=C_GREEN, linewidth=2.2, label="M7 4D Physics (Def): +$4,986")
    ax1.plot(np.arange(len(naive_live)), naive_live, color=C_AMBER, linewidth=1.6, linestyle="-.", label="Naive (+live guard): +$4,584")
    ax1.plot(np.arange(len(naive_raw)), naive_raw, color=C_RED, linewidth=1.5, linestyle="--", label="Naive (no guards): −$1,393")
    ax1.plot(np.arange(len(m7_exp)), m7_exp, color=C_BLUE, linewidth=1.6, linestyle=":", label="M7 Expected Settled: +$1,032")
    ax1.set_xlabel("Chronological Settled Fill #")
    ax1.set_ylabel("Cumulative Settled P&L ($)")
    ax1.set_ylim(-3100, 7400)
    ax1.set_title("Naive vs. M7 4D Physics Equity Curves ($50k Replay)")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.5)

    # Right: Side-by-side summary bars (Total Realized vs Same-Game P&L vs Max DD)
    models = ["Naive\n(No Guards)", "Naive\n(+Live Guard)", "M7 4D\n(Default)"]
    tot = [-1393, 4584, 4986]
    sg = [-2385, 113, 353]
    dd = [-3518, -1836, -1889]
    x2 = np.arange(len(models))
    w = 0.26
    r1 = ax2.bar(x2 - w, tot, width=w, color=C_GREEN, label="Total Realized ($)")
    r2 = ax2.bar(x2, sg, width=w, color=C_BLUE, label="Same-Game ($)")
    r3 = ax2.bar(x2 + w, dd, width=w, color=C_RED, alpha=0.85, label="Max DD ($)")
    ax2.axhline(0, color="#111827", linewidth=0.9)
    ax2.set_xticks(x2, models, fontsize=8.4)
    ax2.set_ylabel("Dollars ($)")
    ax2.set_ylim(-4300, 7400)
    ax2.set_title("Total vs. Same-Game P&L & Downswing")
    ax2.legend(loc="upper left", ncol=2, fontsize=7.4)
    for bars in (r1, r2, r3):
        for b in bars:
            v = b.get_height()
            off = 140 if v >= 0 else -160
            lbl = f"{'+' if v>0 else '−'}${abs(v)/1000:.1f}k" if abs(v) >= 1000 else f"{'+' if v>0 else '−'}${abs(v):.0f}"
            ax2.text(b.get_x() + b.get_width() / 2, v + off, lbl, ha="center", va="bottom" if v >= 0 else "top", fontsize=7.2, color=C_DARK)

    fig.tight_layout(w_pad=2.2)
    return _fig_to_b64(fig, (save_dir / "fig_replay_m7_vs_naive.png") if save_dir else None)


def make_fig_paper_live(pl: dict[str, Any], save_dir: Path | None) -> tuple[str, str]:
    _apply_nb_style()

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    pts = pl.get("pnl_series") or []
    if len(pts) >= 2:
        xs = np.arange(len(pts))
        reals = [p["real"] for p in pts]
        exps = [p["exp"] for p in pts]
        ax1.axhline(0, color="#111827", linewidth=0.9)
        ax1.plot(xs, reals, color=C_GREEN, linewidth=2.0, marker="o", markersize=3.5, label=f"Realized P&L ({_fmt_usd(pl['realized_pnl'])})")
        ax1.plot(xs, exps, color=C_BLUE, linestyle="--", linewidth=1.6, label=f"Expected Edge ({_fmt_usd(pl['exp_settled_pnl'])})")
        step = max(1, len(pts) // 5)
        tidx = list(range(0, len(pts), step))
        if (len(pts) - 1) - tidx[-1] < max(2, step // 2):
            tidx[-1] = len(pts) - 1
        elif tidx[-1] != len(pts) - 1:
            tidx.append(len(pts) - 1)
        ax1.set_xticks(tidx, [pts[i]["t"] for i in tidx], rotation=20, ha="right")
        ax1.set_ylabel("Cumulative Settled P&L ($)")
        ax1.set_xlabel("UTC Settlement Time")
        ax1.set_title(f"Live Paper Settled P&L ({pl['settled']} Settled / {pl['executed']} Fills)")
        ax1.legend(loc="upper left")
    else:
        ax1.text(0.5, 0.5, "Static snapshot (run without --static for live curve)", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("Live Paper Settled P&L")

    shadows = pl["shadows"]
    sh_names = [s["name"].replace("m7_default", "m7_default\n(Active)").replace("m7_shock_", "m7 ρ") for s in shadows]
    sh_sg = [s["sg"] for s in shadows]
    sh_fills = [s["sg_fills"] for s in shadows]
    x2 = np.arange(len(shadows))
    cols2 = [C_GREEN if "default" in s["name"] else (C_RED if "naive" in s["name"] else C_BLUE) for s in shadows]
    bars = ax2.bar(x2, sh_sg, color=cols2, width=0.55)
    ax2.axhline(0, color="#111827", linewidth=0.9)
    ax2.set_xticks(x2, sh_names, fontsize=8.8)
    ax2.set_ylabel("Same-Game Realized P&L ($)")
    ax2.set_title("Live Parallel Shadows: Same-Game P&L")
    ymin = min(0, min(sh_sg) - 15)
    ymax = max(130, max(sh_sg) * 1.28)
    ax2.set_ylim(ymin, ymax)
    for b, v, nf in zip(bars, sh_sg, sh_fills):
        y_pos = v + 3 if v >= 0 else v - 9
        ax2.text(b.get_x() + b.get_width() / 2, y_pos, f"{_fmt_usd(v)}\n({nf} SG)", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.4, fontweight="bold", color=C_DARK)

    fig1.tight_layout(w_pad=2.2)
    b64_a = _fig_to_b64(fig1, (save_dir / "fig_paper_live_pnl.png") if save_dir else None)

    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(10.5, 3.6))
    sp = pl["by_sport"]
    x3 = np.arange(len(sp))
    v3 = [r["real"] for r in sp]
    ax3.bar(x3, v3, color=[C_GREEN if v >= 0 else C_RED for v in v3], width=0.58)
    ax3.axhline(0, color="#111827", linewidth=0.9)
    ax3.set_xticks(x3, [f"{r['sport']}\n({r['settled']}/{r['exec']})" for r in sp], fontsize=8.6)
    ax3.set_ylabel("Realized P&L ($)")
    ax3.set_title("Live Paper Realized P&L by Sport (settled/exec)")
    pad3 = max(50.0, (max(v3 + [0]) - min(v3 + [0])) * 0.16)
    ax3.set_ylim(min(v3 + [0]) - pad3, max(v3 + [0]) + pad3)
    for xi, v in zip(x3, v3):
        ax3.text(xi, v + (pad3 * 0.16 if v >= 0 else -pad3 * 0.16), _fmt_usd(v, dec=0), ha="center", va="bottom" if v >= 0 else "top", fontsize=8.3, color=C_DARK)

    sz = pl["by_size"]
    x4 = np.arange(len(sz))
    v4 = [r["real"] for r in sz]
    ax4.bar(x4, v4, color=[C_GREEN if v >= 0 else C_RED for v in v4], width=0.52)
    ax4.axhline(0, color="#111827", linewidth=0.9)
    ax4.set_xticks(x4, [f"{r['group']}\n({r['settled']}/{r['exec']})" for r in sz], fontsize=8.8)
    ax4.set_ylabel("Realized P&L ($)")
    ax4.set_title("Live Paper Realized P&L by Combo Size (settled/exec)")
    pad4 = max(18.0, (max(v4 + [0]) - min(v4 + [0])) * 0.22)
    ax4.set_ylim(min(v4 + [0]) - pad4, max(v4 + [0]) + pad4)
    for xi, v in zip(x4, v4):
        ax4.text(xi, v + (pad4 * 0.16 if v >= 0 else -pad4 * 0.16), _fmt_usd(v, dec=1), ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, color=C_DARK)

    fig2.tight_layout(w_pad=2.2)
    b64_b = _fig_to_b64(fig2, (save_dir / "fig_paper_live_breakdowns.png") if save_dir else None)

    return b64_a, b64_b


def _img_fig(b64: str, caption: str, alt: str) -> str:
    return f"""<figure class="fig">
  <img src="data:image/png;base64,{b64}" alt="{alt}" loading="lazy" onclick="openZoom(this)" />
  <figcaption>{caption}</figcaption>
</figure>"""


def _inject_page_tocs(html: str) -> str:
    """Assign deterministic anchor IDs to every <h2> and marked <details data-toc>
    inside each tab panel, and inject a compact 'On this page' jump bar right
    after each tab's <p class="lead">...</p>."""
    panel_re = re.compile(
        r'(<section\s+class="panel[^"]*"\s+id="tab-([a-z]+)"[^>]*>)(.*?)(</section>)',
        re.S,
    )
    target_re = re.compile(
        r'(<(?:h2|details)\b[^>]*)(>)(.*?)(</h2>)?',
        re.S,
    )

    def _process_panel(pm: re.Match[str]) -> str:
        open_tag, tab_name, body, close_tag = pm.groups()
        items: list[tuple[str, str]] = []
        seq = 0

        def _tag_heading(hm: re.Match[str]) -> str:
            nonlocal seq
            start, gt, inner, end_h2 = hm.groups()
            is_h2 = start.startswith("<h2")
            toc_m = re.search(r'data-toc="([^"]+)"', start)
            if not is_h2 and not toc_m:
                return hm.group(0)
            id_m = re.search(r'\bid="([^"]+)"', start)
            if id_m:
                sec_id = id_m.group(1)
            else:
                seq += 1
                sec_id = f"sec-{tab_name}-{seq}"
                start = f'{start} id="{sec_id}"'
            label = toc_m.group(1) if toc_m else re.sub(r"<[^>]+>", "", inner).strip()
            items.append((sec_id, label))
            return f"{start}{gt}{inner}{end_h2 or ''}"

        # Match <h2 ...>...</h2> and <details ... data-toc="..."> separately so inner text of <details> isn't greedily eaten
        body_out = re.sub(
            r'(<h2\b[^>]*>.*?</h2>|<details\b[^>]*\bdata-toc="[^"]*"[^>]*>)',
            lambda m: _tag_heading(
                re.match(r'(<(?:h2|details)\b[^>]*)(>)(.*?)(</h2>)?$', m.group(1), re.S)  # type: ignore[arg-type]
            ),
            body,
            flags=re.S,
        )
        if not items:
            return pm.group(0)

        btns = "\n        ".join(
            f'<button class="toc-link" onclick="jumpTo(\'{sid}\')"><span class="toc-num">{idx}.</span>{lbl}</button>'
            for idx, (sid, lbl) in enumerate(items, 1)
        )
        toc_html = (
            '\n    <nav class="page-toc" aria-label="On this page">\n'
            '      <div class="toc-head">On this page</div>\n'
            '      <div class="toc-list">\n'
            f'        {btns}\n'
            '      </div>\n'
            '    </nav>'
        )
        body_out = re.sub(r'(<p class="lead">.*?</p>)', r'\1' + toc_html, body_out, count=1, flags=re.S)
        return f"{open_tag}{body_out}{close_tag}"

    return panel_re.sub(_process_panel, html)


def build_html(static: bool = False, save_figs: Path | None = None) -> tuple[str, dict[str, Any]]:
    pl = load_live_state(static=static)

    # 1. Extract all 12 real executed notebook plots (sanitize internal milestone labels on 4 PNGs)
    d1 = extract_notebook_pngs(NB_MODEL)
    d2 = extract_notebook_pngs(NB_REPLAY)
    if len(d1) < 8 or len(d2) < 4:
        raise RuntimeError(f"Expected >=8 modeling plots and >=4 replay plots; got {len(d1)} and {len(d2)}")
    d1[5] = _sanitize_nb_plot_b64(d1[5], "d1_5", save_figs)
    d1[6] = _sanitize_nb_plot_b64(d1[6], "d1_6", save_figs)
    d1[7] = _sanitize_nb_plot_b64(d1[7], "d1_7", save_figs)
    d2[3] = _sanitize_nb_plot_b64(d2[3], "d2_3", save_figs)

    # 2. Load real competitor scatter plot
    fig_comp = load_png_b64(FIG_DIR / "00_competitor_mm_quotes.png")

    # 3. Generate all matching Matplotlib figures
    fig_payoff = make_fig_combo_payoff(save_figs)
    fig_acct_funnel = make_fig_accounts_and_funnel(save_figs)
    fig_cadence = make_fig_cadence_and_buysell(save_figs)
    fig_rfq_lat = make_fig_rfq_trade_latency(save_figs)
    fig_maker_px = make_fig_maker_prices(save_figs)
    fig_cat_sz = make_fig_categories_and_sizes(save_figs)
    fig_mtypes = make_fig_market_types(save_figs)
    fig_hist_5m = make_fig_hist_5m_eda(save_figs)
    fig_bugs = make_fig_parser_bugs(save_figs)
    fig_infra_lat = make_fig_infra_latency_and_ram(pl, save_figs)
    fig_corr_int = make_fig_corr_intuition(save_figs)
    fig_grid = make_fig_goal_grid(save_figs)
    fig_quote = make_fig_quoting_risk(save_figs)
    fig_param_sens = make_fig_param_sensitivity(save_figs)
    fig_cap_sat = make_fig_capital_saturation(save_figs)
    fig_m7_naive = make_fig_replay_m7_vs_naive(save_figs)
    fig_live_pnl, fig_live_brk = make_fig_paper_live(pl, save_figs)

    # Build raw record mini-tabs & pre blocks
    raw_tabs_html = []
    raw_pres_html = []
    for idx, (key, (label, payload)) in enumerate(RAW_SAMPLES.items()):
        active = " active" if idx == 0 else ""
        disp = "block" if idx == 0 else "none"
        esc = payload.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        raw_tabs_html.append(f'<button class="mini-tab{active}" data-raw="{key}" onclick="showRaw(\'{key}\')">{label}</button>')
        raw_pres_html.append(f'<pre class="raw-pre" id="raw-{key}" style="display:{disp}">{esc}</pre>')

    naive_sh = next((s for s in pl["shadows"] if "naive" in s["name"]), pl["shadows"][0])
    m7_sh = next((s for s in pl["shadows"] if "default" in s["name"]), pl["shadows"][-1])
    sg_ratio = (m7_sh["sg"] / naive_sh["sg"]) if naive_sh["sg"] > 0 else 1.6

    mermaid_ingestion = """flowchart LR
    subgraph Feeds["Polymarket External Feeds"]
        RFQ_WS["RFQ Quoter WS<br/>~386 req/s gross<br/>RFQ_REQUEST / RFQ_TRADE"]
        CLOB_WS["CLOB Market WS<br/>book / price_change<br/>10s text PING keepalive"]
        REST["Gamma &amp; Combos REST<br/>/markets/keyset<br/>/v1/rfq/combo-markets"]
    end

    subgraph Ingress["Ingress Sharding &amp; Filtering"]
        BOT["Bot Filter<br/>&gt;50 rpm + 0 trades<br/>5m-72h exp ban<br/>Drops ~29-34% spam"]
        SHARDS["28 x 500 CLOB Shards<br/>14,000 live books<br/>Per-shard asyncio.Lock<br/>120s LRU dwell + 35s PONG"]
        CAT["Catalog &amp; Parser<br/>Canonical match_key<br/>neg_risk_market_id<br/>Line &amp; sign normalization"]
    end

    subgraph Core["State &amp; Evaluation"]
        BOOKS["In-Memory Book Store<br/>bid/ask/vwap/3m jump"]
        ENG["Paper Desk Engine<br/>M7 4D Physics + 4 Shadows<br/>10s atomic checkpoint.json"]
    end

    subgraph Storage["O(1)-RAM Storage Pipeline"]
        JSONL["Hourly JSONL Buffers<br/>6 streams (raw + derived)"]
        COMP["Isolated Subprocess<br/>2-pass streaming ZSTD-3<br/>8,192-row batches, 257 MB peak"]
        PQ["Partitioned Parquet<br/>date=YYYY-MM-DD/hour=HH.parquet<br/>14.7x compression"]
    end

    RFQ_WS --> BOT --> ENG
    CLOB_WS --> SHARDS --> BOOKS --> ENG
    REST --> CAT --> ENG
    CAT -.->|"active token IDs"| SHARDS
    ENG --> JSONL --> COMP --> PQ"""

    mermaid_infra = f"""flowchart TB
    subgraph External["External Polymarket &amp; Chain Services"]
        P_RFQ["Combos RFQ WS / REST<br/>Exchange v3"]
        P_CLOB["CLOB Market WS<br/>28 x 500 Shards"]
        P_GAMMA["Gamma &amp; Combos Catalog<br/>REST Metadata"]
        P_RPC["Polygon RPC<br/>Settlements &amp; USDC"]
    end

    subgraph Ingestor["Dedicated Live Data Ingestor Stack (data/live)"]
        LIST["run_listener.py<br/>~1.26 GB RAM | 63% 1-vCPU<br/>Spools 5m raw + norm JSONL"]
        WORK["run_storage_worker.py<br/>~230 MB RAM | 4% CPU<br/>ZSTD Parquet Partitioner"]
        DL_DISK[("data/live/ Parquet<br/>18 GB | ~9.2 GB/day")]
    end

    subgraph BotStack["Paper Trading &amp; Monitoring Stack (data/paper_live)"]
        BOT["run_paper_desk.py<br/>{int(round(pl['ram_mb']))} MB RAM | ~1 vCPU<br/>M7 Engine + 4 Shadows + Risk"]
        UI["Admin Terminal / Web UI<br/>aiohttp :8787 + SSE Stream"]
        CLI["desk_status.py<br/>1-screen CLI Monitor"]
        SUB["Hourly Compaction Child<br/>257 MB VmHWM (~90s/hr)"]
        PL_DISK[("data/paper_live/<br/>Parquet + checkpoint.json<br/>~3.2 GB/day")]
        KILL["KILL File / Disk Guard<br/>&lt;10 GiB pause + Live Gate"]
    end

    subgraph Ops["Health &amp; Watchdog"]
        CRON["2-Hour Watchdog Cron<br/>PID, /health, RAM, Disk, Logs"]
    end

    P_RFQ --> LIST
    P_CLOB --> LIST
    P_GAMMA --> LIST
    LIST -->|"5m JSONL spool"| WORK --> DL_DISK

    P_RFQ --> BOT
    P_CLOB --> BOT
    P_GAMMA --> BOT
    P_RPC -.->|"resolutions"| BOT
    BOT <--> UI
    UI -->|"GET /api/state"| CLI
    BOT -->|"hourly spawn"| SUB --> PL_DISK
    BOT -->|"10s atomic save"| PL_DISK
    KILL -.->|"halt / pause"| BOT
    CRON -.->|"GET /health + ps"| UI
    CRON -.->|"audit logs &amp; RAM"| PL_DISK"""

    mermaid_json = json.dumps(
        {"mermaidIngest": mermaid_ingestion, "mermaidInfra": mermaid_infra},
        separators=(",", ":"),
    ).replace("</", "<\\/")

    # Interactive M7 5x5 Scoreline Explorer data (embedded cleanly for Tab 4)
    interactive_examples = [
        {
            "id": "btts_yes",
            "title": "BTTS Yes + Over 2.5 (Positive)",
            "match": "PSV vs. Atlético Madrid",
            "legA": "Both Teams Score [Yes]", "pA": 0.655,
            "legB": "Total Goals > 2.5", "pB": 0.665,
            "naive": 0.436, "m7": 0.558, "mkt": 0.557,
            "lamH": 1.72, "lamA": 1.48, "ruleA": "btts_yes", "ruleB": "over_2_5",
            "note": "Both teams scoring guarantees >=2 goals, leaving only 1 goal needed for Over 2.5. Naive underprices by -12.1c; M7 sums the emerald overlap cells to land within 0.1c of the market.",
        },
        {
            "id": "btts_no",
            "title": "BTTS No + Over 2.5 (Negative)",
            "match": "FC Thun vs. KAA Gent",
            "legA": "Both Teams Score [No]", "pA": 0.422,
            "legB": "Total Goals > 2.5", "pB": 0.561,
            "naive": 0.237, "m7": 0.099, "mkt": 0.100,
            "lamH": 1.38, "lamA": 1.46, "ruleA": "btts_no", "ruleB": "over_2_5",
            "note": "Reaching 3+ goals while keeping one side at zero survives only on the extreme 3-0 / 4-0 grid edges. Naive overprices by +13.7c; M7 exact negation lands within 0.1c.",
        },
        {
            "id": "lower_bound",
            "title": "Dog +1.5 + Over 1.5 (Exact Cover)",
            "match": "Real Betis vs. Como 1907",
            "legA": "Home Spread (+1.5)", "pA": 0.815,
            "legB": "Total Goals > 1.5", "pB": 0.816,
            "naive": 0.665, "m7": 0.631, "mkt": 0.647,
            "lamH": 1.55, "lamA": 1.35, "ruleA": "home_plus_1_5", "ruleB": "over_1_5",
            "note": "Every single cell in the entire grid satisfies either Home +1.5 or Over 1.5 (zero gray cells: A union B = full space). Exact Fréchet lower bound pA + pB - 1 cuts error in half.",
        },
        {
            "id": "home_over",
            "title": "Home Win + Over 1.5 (Scoring Helps Win)",
            "match": "Typical Favorite Soccer Match",
            "legA": "Home Win (ML)", "pA": 0.520,
            "legB": "Total Goals > 1.5", "pB": 0.778,
            "naive": 0.405, "m7": 0.449, "mkt": 0.452,
            "lamH": 1.75, "lamA": 1.05, "ruleA": "home_win", "ruleB": "over_1_5",
            "note": "Almost every Home Win (2-0, 2-1, 3-0, 3-1) already satisfies Over 1.5 — only a lone 1-0 result misses. Summing the emerald cells captures positive dependence analytically.",
        },
    ]
    inter_json = json.dumps(interactive_examples, separators=(",", ":")).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Polymarket Combos RFQ Market Maker — Technical Report</title>
<style>
  :root {{
    --bg: #ffffff;
    --bg-subtle: #f9fafb;
    --ink: #18181b;
    --muted: #52525b;
    --line: #e4e4e7;
    --accent: #1d4ed8;
    --pos: #15803d;
    --neg: #b91c1c;
    --code-bg: #f4f4f5;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}
  [data-theme="dark"] {{
    --bg: #111214;
    --bg-subtle: #181a1e;
    --ink: #f4f4f5;
    --muted: #a1a1aa;
    --line: #27272a;
    --accent: #60a5fa;
    --pos: #4ade80;
    --neg: #f87171;
    --code-bg: #1f2228;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 15.5px;
    line-height: 1.65;
    -webkit-font-smoothing: antialiased;
  }}

  /* Quiet Editorial Header */
  .site-header {{
    position: sticky; top: 0; z-index: 40;
    background: color-mix(in srgb, var(--bg) 95%, transparent);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--line);
  }}
  .header-inner {{
    max-width: 880px;
    margin: 0 auto;
    padding: 14px 20px 0;
  }}
  .title-row {{
    display: flex; align-items: baseline; justify-content: space-between;
    gap: 12px; flex-wrap: wrap;
    margin-bottom: 10px;
  }}
  .site-title {{
    margin: 0; font-size: 17px; font-weight: 700; letter-spacing: -0.02em;
  }}
  .site-meta {{
    font-size: 13px; color: var(--muted);
    display: flex; align-items: center; gap: 14px;
  }}
  .theme-toggle {{
    background: none; border: none; padding: 0;
    color: var(--muted); font-size: 13px; cursor: pointer;
    text-decoration: underline; text-underline-offset: 3px;
  }}
  .theme-toggle:hover {{ color: var(--ink); }}

  /* Subtle Underline Tabs */
  .tab-nav {{
    display: flex; gap: 20px; overflow-x: auto;
    scrollbar-width: none;
  }}
  .tab-nav::-webkit-scrollbar {{ display: none; }}
  .tab-btn {{
    background: none; border: none; border-bottom: 2px solid transparent;
    padding: 8px 2px 10px;
    font-family: var(--sans); font-size: 13.5px; font-weight: 500;
    color: var(--muted); cursor: pointer; white-space: nowrap;
    transition: color .15s, border-color .15s;
  }}
  .tab-btn:hover {{ color: var(--ink); }}
  .tab-btn.active {{
    color: var(--ink); font-weight: 600;
    border-bottom-color: var(--ink);
  }}

  /* Main Reading Column */
  main {{
    max-width: 880px;
    margin: 0 auto;
    padding: 36px 20px 80px;
  }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}

  /* Typography & Breathing Room */
  h1 {{
    margin: 0 0 10px;
    font-size: 28px; font-weight: 700; letter-spacing: -0.025em; line-height: 1.25;
  }}
  .lead {{
    margin: 0 0 28px;
    font-size: 16.5px; color: var(--muted); line-height: 1.6;
    max-width: 74ch;
  }}
  h2 {{
    margin: 44px 0 10px;
    font-size: 19px; font-weight: 700; letter-spacing: -0.015em;
    padding-top: 22px;
    border-top: 1px solid var(--line);
  }}
  h2.first {{ margin-top: 28px; }}
  h3 {{
    margin: 24px 0 8px;
    font-size: 15.5px; font-weight: 600;
  }}
  p {{ margin: 0 0 14px; max-width: 74ch; }}
  ul, ol {{ margin: 0 0 18px; padding-left: 20px; max-width: 74ch; }}
  li {{ margin-bottom: 6px; }}
  code {{
    font-family: var(--mono); font-size: 0.87em;
    background: var(--code-bg); padding: 1.5px 5px; border-radius: 4px;
  }}
  .pos {{ color: var(--pos); font-weight: 600; }}
  .neg {{ color: var(--neg); font-weight: 600; }}
  .muted {{ color: var(--muted); }}
  .mono {{ font-family: var(--mono); }}

  /* Quiet Editorial Page Headline Outline (On This Page) */
  .page-toc {{
    margin: -10px 0 24px;
    padding: 11px 14px;
    border: 1px solid var(--line);
    border-left: 2.5px solid var(--accent);
    border-radius: 6px;
    background: var(--bg-subtle);
  }}
  .toc-head {{
    font-size: 11px; font-weight: 700; letter-spacing: 0.06em;
    text-transform: uppercase; color: var(--muted);
    margin-bottom: 7px;
  }}
  .toc-list {{
    display: flex; flex-wrap: wrap; gap: 5px 14px;
    align-items: baseline;
  }}
  .toc-link {{
    background: none; border: none; padding: 1px 0;
    font-family: var(--sans); font-size: 13px; color: var(--muted);
    cursor: pointer; text-align: left;
    transition: color .12s;
  }}
  .toc-link:hover {{ color: var(--ink); text-decoration: underline; text-underline-offset: 3px; }}
  .toc-num {{ font-family: var(--mono); font-size: 11.5px; color: var(--accent); margin-right: 4px; opacity: 0.9; }}
  h2, details[data-toc] {{ scroll-margin-top: 96px; }}

  /* Inline Key-Numbers Strip */
  .stat-strip {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    border-top: 1px solid var(--line);
    border-bottom: 1px solid var(--line);
    padding: 16px 0;
    margin: 24px 0 32px;
    gap: 16px;
  }}
  @media (max-width: 680px) {{
    .stat-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .stat-item {{
    padding-right: 12px;
    border-right: 1px solid var(--line);
  }}
  .stat-item:last-child {{ border-right: none; }}
  @media (max-width: 680px) {{
    .stat-item:nth-child(2n) {{ border-right: none; }}
  }}
  .stat-label {{ font-size: 12px; color: var(--muted); margin-bottom: 2px; }}
  .stat-val {{
    font-size: 24px; font-weight: 700; letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums; line-height: 1.2;
  }}
  .stat-note {{ font-size: 12.5px; color: var(--muted); margin-top: 3px; }}

  /* Quiet Note Block */
  .note {{
    border-left: 2.5px solid var(--ink);
    padding: 4px 0 4px 16px;
    margin: 20px 0 24px;
    color: var(--ink);
    max-width: 74ch;
  }}
  .note p:last-child {{ margin-bottom: 0; }}

  /* Full-Width Crisp Figures */
  figure.fig {{
    margin: 22px 0 30px;
    padding: 0;
  }}
  figure.fig img {{
    display: block;
    width: 100%;
    height: auto;
    border: 1px solid var(--line);
    border-radius: 6px;
    background: #ffffff;
    cursor: zoom-in;
  }}
  [data-theme="dark"] figure.fig img {{
    filter: brightness(0.93) contrast(1.02);
  }}
  figure.fig figcaption {{
    margin-top: 8px;
    font-size: 13.5px;
    color: var(--muted);
    line-height: 1.5;
  }}

  /* Minimalist Monochrome Diagrams & Mermaid Box */
  .diagram {{
    margin: 20px 0 24px;
    padding: 14px 10px;
    border: 1px solid var(--line);
    border-radius: 6px;
    background: var(--bg-subtle);
    overflow-x: auto;
  }}
  .diagram svg {{ display: block; width: 100%; height: auto; }}
  .mermaid-wrap {{
    padding: 14px;
    border: 1px solid var(--line);
    border-radius: 6px;
    background: var(--bg-subtle);
    overflow-x: auto;
    margin: 16px 0 24px;
  }}
  .mermaid-wrap svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}

  /* Calm Editorial Interactive 5x5 Scoreline Explorer (Tab 4) */
  .explorer-box {{
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 18px;
    margin: 20px 0 28px;
    background: var(--bg-subtle);
  }}
  .exp-layout {{
    display: grid; grid-template-columns: auto 1fr; gap: 22px; align-items: start;
    margin-top: 14px;
  }}
  @media (max-width: 720px) {{ .exp-layout {{ grid-template-columns: 1fr; }} }}
  .hm-grid {{
    display: grid; grid-template-columns: 38px repeat(5, minmax(42px, 50px));
    gap: 3px; font-family: var(--mono); font-size: 10.5px;
  }}
  .hm-h {{ text-align: center; color: var(--muted); font-weight: 600; padding: 3px 0; }}
  .hm-c {{
    border-radius: 4px; padding: 5px 2px; text-align: center;
    border: 1px solid var(--line); line-height: 1.25;
  }}
  .hm-0 {{ background: var(--bg); color: var(--muted); }}
  .hm-a {{ background: #dbeafe; color: #1e3a8a; border-color: #93c5fd; }}
  .hm-b {{ background: #fef3c7; color: #78350f; border-color: #fcd34d; }}
  .hm-ab {{ background: #3a8f5e; color: #ffffff; border-color: #2f774d; font-weight: 700; }}
  [data-theme="dark"] .hm-a {{ background: rgba(96,165,250,0.22); color: #bfdbfe; border-color: #3b82f6; }}
  [data-theme="dark"] .hm-b {{ background: rgba(251,191,36,0.22); color: #fde68a; border-color: #d97706; }}
  .exp-legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--muted); margin-top: 8px; }}
  .sw {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; border: 1px solid var(--line); }}

  /* Interactive Correlation & Copula Lab (Tab 4) */
  .ctrl-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px 20px; margin: 10px 0 14px; }}
  @media (max-width: 680px) {{ .ctrl-grid {{ grid-template-columns: 1fr; }} }}
  .ctrl-row label {{ display: flex; justify-content: space-between; font-size: 12.8px; font-weight: 600; margin-bottom: 4px; }}
  .ctrl-row input[type="range"] {{ width: 100%; accent-color: var(--accent); cursor: pointer; }}
  .corr-out {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 18px; align-items: start; margin-top: 12px; }}
  @media (max-width: 740px) {{ .corr-out {{ grid-template-columns: 1fr; }} }}
  .copula-canvas-wrap {{ border: 1px solid var(--line); border-radius: 6px; background: var(--bg); padding: 8px; }}
  .copula-canvas-wrap canvas {{ display: block; width: 100%; height: auto; border-radius: 4px; }}
  .corr-bar-track {{ position: relative; height: 22px; background: var(--bg); border: 1px solid var(--line); border-radius: 4px; margin: 10px 0 6px; }}
  .corr-bar-feas {{ position: absolute; top: 0; bottom: 0; background: rgba(70, 130, 180, 0.24); border-left: 1px solid rgba(70, 130, 180, 0.55); border-right: 1px solid rgba(70, 130, 180, 0.55); border-radius: 2px; }}
  [data-theme="dark"] .corr-bar-feas {{ background: rgba(96, 165, 250, 0.28); border-color: rgba(96, 165, 250, 0.6); }}
  .corr-pin {{ position: absolute; top: -3px; bottom: -3px; width: 3px; border-radius: 2px; }}
  .corr-mat {{ display: grid; grid-template-columns: 64px 1fr 1fr; gap: 4px; font-size: 12px; font-family: var(--mono); }}
  .corr-cell {{ padding: 7px 6px; border: 1px solid var(--line); border-radius: 4px; text-align: center; }}
  .corr-cell:not(.hm-a):not(.hm-b):not(.hm-0):not(.both) {{ background: var(--bg); }}
  .corr-cell.both {{ background: #3a8f5e; color: #fff; border-color: #2f774d; font-weight: 700; }}

  /* Hairline Tables */
  .tbl-wrap {{ overflow-x: auto; margin: 16px 0 26px; }}
  table {{
    width: 100%; border-collapse: collapse;
    font-size: 13.5px; font-variant-numeric: tabular-nums;
  }}
  th {{
    text-align: left; font-weight: 600; font-size: 12px;
    color: var(--muted); padding: 8px 10px;
    border-bottom: 1.5px solid var(--ink);
    white-space: nowrap;
  }}
  td {{
    padding: 8px 10px;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }}
  tr.hl td {{ font-weight: 600; background: var(--bg-subtle); }}
  .num {{ text-align: right; font-family: var(--mono); white-space: nowrap; }}

  /* Quiet Collapsible Details & Code */
  details {{
    margin: 18px 0 24px;
    border-top: 1px solid var(--line);
    border-bottom: 1px solid var(--line);
    padding: 10px 0;
  }}
  details summary {{
    cursor: pointer; font-size: 14.5px; font-weight: 600;
    color: var(--ink); user-select: none;
  }}
  details[open] summary {{ margin-bottom: 14px; }}
  .mini-tabs {{ display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 10px; border-bottom: 1px solid var(--line); }}
  .mini-tab {{
    background: none; border: none; border-bottom: 2px solid transparent;
    padding: 5px 0 7px; font-size: 12.8px; color: var(--muted); cursor: pointer;
  }}
  .mini-tab:hover {{ color: var(--ink); }}
  .mini-tab.active {{ color: var(--ink); font-weight: 600; border-bottom-color: var(--ink); }}

  pre {{
    margin: 0; padding: 14px 16px;
    border: 1px solid var(--line); border-radius: 6px;
    background: var(--bg-subtle);
    font-family: var(--mono); font-size: 12px; line-height: 1.5;
    overflow-x: auto;
  }}

  /* Page Footer Navigation */
  .pager {{
    display: flex; justify-content: space-between; align-items: center;
    margin-top: 52px; padding-top: 18px;
    border-top: 1px solid var(--line);
    font-size: 14px;
  }}
  .pager button {{
    background: none; border: none; padding: 4px 0;
    font-family: var(--sans); font-size: 14px; font-weight: 600;
    color: var(--accent); cursor: pointer;
  }}
  .pager button:hover {{ text-decoration: underline; }}

  /* Lightbox Zoom Overlay */
  .lightbox {{
    position: fixed; inset: 0; z-index: 100;
    background: rgba(0, 0, 0, 0.82);
    display: none; align-items: center; justify-content: center;
    padding: 24px; cursor: zoom-out;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox img {{
    max-width: 96vw; max-height: 92vh;
    background: #ffffff; border-radius: 6px; padding: 8px;
  }}
</style>
</head>
<body>

<!-- Shared SVG arrow marker (outside hidden tab panels so arrowheads always render) -->
<svg aria-hidden="true" style="position:absolute;width:0;height:0;overflow:hidden">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0 1.5 L8.5 5 L0 8.5 z" fill="var(--muted)"/>
    </marker>
  </defs>
</svg>

<header class="site-header">
  <div class="header-inner">
    <div class="title-row">
      <div class="site-title">Polymarket Combos RFQ Market Maker</div>
      <div class="site-meta">
        <span>$50k Bankroll &middot; 58/58 Tests &middot; Paper Live ({pl['cum_hours']}h)</span>
        <button class="theme-toggle" id="themeBtn" onclick="toggleTheme()">Light</button>
      </div>
    </div>
    <nav class="tab-nav" role="tablist" aria-label="Sections">
      <button class="tab-btn active" role="tab" aria-selected="true" data-tab="overview" onclick="openTab('overview')">1. Overview</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="ingestion" onclick="openTab('ingestion')">2. Data Ingestion</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="infra" onclick="openTab('infra')">3. Infra &amp; API</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="model" onclick="openTab('model')">4. Correlation &amp; Fair Value</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="risk" onclick="openTab('risk')">5. Quoting &amp; Risk</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="backtest" onclick="openTab('backtest')">6. Backtesting</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="paper" onclick="openTab('paper')">7. Paper &amp; Live</button>
    </nav>
  </div>
</header>

<main>

  <!-- ==================== 1. OVERVIEW (1-PAGER) ==================== -->
  <section class="panel active" id="tab-overview" role="tabpanel">
    <h1>Project Overview</h1>
    <p class="lead">
      A causal Polymarket Combos RFQ market maker built from first principles on a $50k bankroll:
      audit raw market feeds first, price same-game dependence with zero-training 4D latent-score physics (<code>M7</code>),
      protect against in-play sniping and match concentration, and verify via strict zero-lookahead replay and live paper trading.
    </p>

    <div class="stat-strip">
      <div class="stat-item">
        <div class="stat-label">Live Same-Game MAE</div>
        <div class="stat-val pos">1.75&cent;</div>
        <div class="stat-note">&minus;69% vs. Naive (5.68&cent;), n=410</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Zero-Lookahead Replay</div>
        <div class="stat-val pos">+$4,986</div>
        <div class="stat-note">Max DD &minus;$1,889 (&minus;3.78%), 348 fills</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Live Paper ({pl['cum_hours']}h)</div>
        <div class="stat-val {'pos' if pl['realized_pnl'] >= 0 else 'neg'}">{_fmt_usd(pl['realized_pnl'])}</div>
        <div class="stat-note">{pl['executed']} fills ({pl['settled']} settled), MTM {_fmt_usd(pl['unrealized_mtm'], dec=0)}</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Live Pricing Speed</div>
        <div class="stat-val">{pl['eval_p50_ms']:.2f} ms</div>
        <div class="stat-note">p99 {pl['eval_p99_ms']:.2f} ms vs. 400 ms cap</div>
      </div>
    </div>

    <!-- Collapsed Intro to RFQs & Combos (Plain-English Primer) -->
    <details data-toc="Intro to RFQs &amp; Combos">
      <summary>Intro to RFQs &amp; Combos (Plain-English Primer, Worked $100 Example &amp; Market Labels)</summary>

      <h3>What Is an RFQ and What Is a Combo?</h3>
      <p><strong>RFQ (Request for Quote):</strong> Unlike standard single-event markets, custom multi-leg combinations have too many permutations to maintain resting orderbooks. Instead, a taker requests a price for a specific bundle of legs; competing market makers reply privately within <strong>400 ms</strong>, and the best price wins.</p>
      <p><strong>Combo (Parlay):</strong> A single binary contract combining 2–10 individual outcomes (legs). The combo pays <strong>$1.00 per share only if every leg wins</strong>. If even one leg loses, the Combo-YES token expires at $0 and the counterparty holding Combo-NO receives $1.00 per share.</p>

      <h3>Worked $100 Example: Collateral, Tokens &amp; Maker Edge</h3>
      <p>Suppose a taker wants to buy a 2-leg combo on two independent matches: <strong>Team A wins</strong> (<code>p = 0.70</code>) and <strong>Team B wins</strong> (<code>p = 0.70</code>).</p>
      <ul>
        <li><strong>Fair value:</strong> Under independence, joint probability is <code>0.70 &times; 0.70 = 0.49</code> (49&cent; per $1 share).</li>
        <li><strong>Adding maker margin:</strong> Adding <code>+0.01</code> (1&cent;) half-spread produces a quote of <strong>0.50</strong>.</li>
        <li><strong>Vault collateral &amp; shares:</strong> The taker deposits <strong>$100</strong> at <code>0.50</code> to receive <strong>200 Combo-YES shares</strong> (pays $200 only if both teams win). The maker posts the complementary <strong>$100</strong> collateral (<code>200 &times; (1 &minus; 0.50)</code>) and receives <strong>200 Combo-NO shares</strong> (pays $200 if Team A loses, Team B loses, or both lose).</li>
        <li><strong>Expected value:</strong> Both teams win <code>49%</code> of the time (maker P&amp;L <code>&minus;$100</code>); at least one team loses <code>51%</code> of the time (maker P&amp;L <code>+$100</code>). Expected maker profit = <code>0.51 &times; $100 &minus; 0.49 &times; $100 = +$2.00</code> (exactly <code>200 shares &times; 1&cent;</code> margin).</li>
      </ul>
      {_img_fig(fig_payoff, "Worked $100 independent combo example (Team A 0.70 × Team B 0.70, quoted at 0.50): outcome probabilities (left) and net dollar P&L for taker vs. maker (right).", "Worked combo payoff example")}

      <h3>What Happens When Legs Are Correlated? (Market vs. Model Example)</h3>
      <p>In a single soccer match (<strong>PSV vs. Atlético Madrid</strong>), <em>Both Teams To Score [Yes]</em> trades at <code>65.5%</code> and <em>Total Goals Over 2.5</em> trades at <code>66.5%</code>:</p>
      <ul>
        <li><strong>Naive multiplication:</strong> <code>0.655 &times; 0.665 = 43.6&cent;</code>.</li>
        <li><strong>Physics model (<code>M7</code>):</strong> Recognizes that if both teams score, the match already has at least 2 goals, so only 1 more goal is needed for Over 2.5 &rarr; predicts <strong>55.8&cent;</strong>.</li>
        <li><strong>Real Polymarket clearing price:</strong> <strong>55.7&cent;</strong>. A maker quoting naive <code>44.6&cent;</code> sells a <code>55.7&cent;</code> contract for <code>44.6&cent;</code> and loses <strong>&minus;11.1&cent; per share</strong> immediately to informed takers.</li>
      </ul>

      <h3>Quick Sports Label Reference</h3>
      <div class="tbl-wrap" style="margin:8px 0 0">
        <table>
          <thead><tr><th>Label</th><th>Plain-English Meaning</th><th>Example</th></tr></thead>
          <tbody>
            <tr><td><strong>ML (Moneyline)</strong></td><td>Straight winner of the match (or Draw in 3-way soccer).</td><td><code>Arsenal to win</code> (any winning score)</td></tr>
            <tr><td><strong>Spread</strong></td><td>Virtual point/goal head-start or handicap added to one team.</td><td><code>Team A (&minus;1.5)</code> must win by 2+ goals</td></tr>
            <tr><td><strong>Total (O/U)</strong></td><td>Combined score of both teams Over or Under a threshold.</td><td><code>O/U 2.5 [Over]</code> wins on 3+ total goals</td></tr>
            <tr><td><strong>BTTS</strong></td><td>Both Teams To Score — neither side finishes with zero.</td><td><code>BTTS [Yes]</code> wins on 1–1, 2–1; loses on 2–0</td></tr>
            <tr><td><strong>Prop</strong></td><td>Individual player or side statistic (points, rebounds, corners).</td><td><code>Player Points O/U 24.5 [Over]</code></td></tr>
            <tr><td><strong>Subset (<code>A &sube; B</code>)</strong></td><td>One leg logically implies the other; joint probability equals <code>min(p₁, p₂)</code>.</td><td><code>BTTS Yes</code> implies <code>Over 1.5 Goals</code></td></tr>
            <tr><td><strong>Mutual Exclusion</strong></td><td>Two legs cannot both happen; joint probability is exactly <code>0.0</code>.</td><td><code>Team A Win</code> + <code>Team B Win</code> in same match</td></tr>
          </tbody>
        </table>
      </div>
    </details>

    <div class="diagram">
      <svg viewBox="0 0 840 94" xmlns="http://www.w3.org/2000/svg">
        <g style="cursor:pointer" onclick="openTab('ingestion')">
          <rect x="6" y="12" width="144" height="68" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
          <text x="78" y="37" text-anchor="middle" fill="var(--ink)" font-size="11.5" font-weight="700">1. Ingest &amp; Clean</text>
          <text x="78" y="55" text-anchor="middle" fill="var(--muted)" font-size="10">45.7M RFQs &middot; 24.9k trades</text>
          <text x="78" y="70" text-anchor="middle" fill="var(--muted)" font-size="9.5">24.1M 5m bars</text>
        </g>
        <line x1="150" y1="46" x2="174" y2="46" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>
        <g style="cursor:pointer" onclick="openTab('infra')">
          <rect x="178" y="12" width="144" height="68" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
          <text x="250" y="37" text-anchor="middle" fill="var(--ink)" font-size="11.5" font-weight="700">2. Infra &amp; API</text>
          <text x="250" y="55" text-anchor="middle" fill="var(--muted)" font-size="10">Exchange v3 &middot; 400ms</text>
          <text x="250" y="70" text-anchor="middle" fill="var(--muted)" font-size="9.5">28&times;500 CLOB shards</text>
        </g>
        <line x1="322" y1="46" x2="346" y2="46" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>
        <g style="cursor:pointer" onclick="openTab('model')">
          <rect x="350" y="12" width="144" height="68" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1.5"/>
          <text x="422" y="37" text-anchor="middle" fill="var(--ink)" font-size="11.5" font-weight="700">3. M7 4D Physics</text>
          <text x="422" y="55" text-anchor="middle" fill="var(--pos)" font-size="10" font-weight="600">1.75&cent; Live MAE</text>
          <text x="422" y="70" text-anchor="middle" fill="var(--muted)" font-size="9.5">0-train &middot; exact bounds</text>
        </g>
        <line x1="494" y1="46" x2="518" y2="46" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>
        <g style="cursor:pointer" onclick="openTab('risk')">
          <rect x="522" y="12" width="144" height="68" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
          <text x="594" y="37" text-anchor="middle" fill="var(--ink)" font-size="11.5" font-weight="700">4. Quote &amp; Risk</text>
          <text x="594" y="55" text-anchor="middle" fill="var(--muted)" font-size="10">$50k &middot; 12 gates</text>
          <text x="594" y="70" text-anchor="middle" fill="var(--muted)" font-size="9.5">match_key caps</text>
        </g>
        <line x1="666" y1="46" x2="690" y2="46" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>
        <g style="cursor:pointer" onclick="openTab('paper')">
          <rect x="694" y="12" width="140" height="68" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
          <text x="764" y="37" text-anchor="middle" fill="var(--ink)" font-size="11.5" font-weight="700">5. Replay &amp; Paper</text>
          <text x="764" y="55" text-anchor="middle" fill="var(--pos)" font-size="10" font-weight="600">SG {sg_ratio:.1f}&times; Naive live</text>
          <text x="764" y="70" text-anchor="middle" fill="var(--muted)" font-size="9.5">{pl['compacted_files']} Parquets saved</text>
        </g>
      </svg>
    </div>

    <h2 class="first" data-toc="Approach">Approach &amp; Research Sequence</h2>
    <p>Every component was verified bottom-up in standalone notebooks before integration into the live paper-trading engine:</p>
    <ol>
      <li><strong>Stage 1 — Raw Data Audit &amp; Pricing Model:</strong> Inspect one real game first, audit metadata bugs, build uncorrelated vs. correlated combinatorics sets across <code>24.1M</code> 5-minute bars, verify the naive baseline bleeds on correlated combos (<code>&minus;$20,771</code>), and develop <code>M7</code> (4D latent-score physics) — cutting live same-game pricing error by <code>&minus;69%</code>.</li>
      <li><strong>Stage 2 — $50k Causal Replay &amp; Inventory Risk:</strong> Replay <code>10,767</code> chronological live RFQs with a future-tamper causality proof (<code>0.0</code> diff), enforce <code>match_key</code> concentration limits and a causal live-toxicity guard, and report all 7 core evaluation metrics.</li>
      <li><strong>Stage 3 — Live Paper Desk:</strong> Run <code>M7</code> + risk controls + 4 parallel correlation shadows continuously on live Polymarket feeds with hourly subprocess Parquet compaction, atomic checkpoints, a monitoring UI, and an automated health watchdog.</li>
    </ol>

    <h2>Key Findings</h2>
    <div class="note">
      <p><strong>1. Auditing raw data outperformed blind ML.</strong> Replacing split <code>event_id</code> joins with canonical <code>match_key</code> rescued <strong>+69%</strong> of live same-game trades. LightGBM (<code>M8</code>) won offline Log-Loss by absorbing early 5m single-leg calibration bias, then degraded <strong>2&times; worse</strong> on tight live markets.</p>
      <p><strong>2. Zero-training physics generalizes across sports.</strong> Calibrating half-by-half soccer goal rates (<code>&lambda;_H, &lambda;_A, &alpha;_1H</code>) and BO3 map combinatorics directly from live sibling CLOB books cuts BTTS+Total error from <strong>12.62&cent; &rarr; 0.95&cent;</strong> with zero historical overfitting.</p>
      <p><strong>3. The causal live-toxicity guard protects the book.</strong> Blocking in-play and fast-jumping legs (<code>&ge;4&cent;</code> in 3 min) stops mid-game latency sniping (e.g. a live Dota 2 game where a lagging flag cost <code>&minus;$2,654</code> in 4 fills) and flips replay P&amp;L from <strong>&minus;$72 &rarr; +$4,986</strong>.</p>
    </div>

    <h2>Repository Map</h2>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Path</th><th>Role</th></tr></thead>
        <tbody>
          <tr><td><code>notebooks/</code> (Research &amp; Modeling)</td><td>Raw metadata audit, 24.1M 5m archive EDA, M7 vs. M8 vs. Naive benchmark</td></tr>
          <tr><td><code>notebooks/</code> (Causal Replay &amp; Risk)</td><td>Zero-lookahead $50k replay, future-tamper proof, 7 core backtest metrics</td></tr>
          <tr><td><code>poly_rfq/pricing/physics.py</code></td><td>M7 4D Dixon-Coles, BO3 combinatorics, score polytope &amp; canonical <code>match_key</code></td></tr>
          <tr><td><code>poly_rfq/pricing/quoter.py</code></td><td>Production 8-term QuoteEngine &amp; causal toxicity guards</td></tr>
          <tr><td><code>poly_rfq/feeds/{{rfq,clob}}_ws.py</code></td><td>RFQ WS, 28&times;500 CLOB shards, 10s text PING keepalive &amp; bot filter</td></tr>
          <tr><td><code>poly_rfq/risk/{{limits,portfolio}}.py</code></td><td>$50k exposure limits, <code>match_key</code> caps &amp; Monte Carlo VaR99</td></tr>
          <tr><td><code>poly_rfq/execution/paper_desk.py</code></td><td>Live 5-term StrategyTracker, 4 parallel shadows, Parquet compactor &amp; 30m reports</td></tr>
          <tr><td><code>scripts/run_paper_desk.py</code> &amp; <code>desk_status.py</code></td><td>Live paper bot daemon, Web UI (<code>:8787</code>), atomic checkpoints &amp; CLI monitor</td></tr>
          <tr><td><code>tests/</code> (8 files, 58 tests)</td><td>Physics invariants, EIP-712 signing, zero-lookahead replay, WS &amp; UI tests</td></tr>
        </tbody>
      </table>
    </div>

    <div class="pager">
      <span class="muted">1 / 7</span>
      <button onclick="openTab('ingestion')">Next: Data Ingestion &rarr;</button>
    </div>
  </section>

  <!-- ==================== 2. DATA INGESTION ==================== -->
  <section class="panel" id="tab-ingestion" role="tabpanel">
    <h1>Data Ingestion &amp; Exploratory Analysis</h1>
    <p class="lead">
      Combining two complementary datasets: a 24.12M-bar historical 5-minute archive (Jan–Dec 2026) for correlation research,
      and a continuous 49.4-hour live Polymarket RFQ + CLOB capture (<code>45.70M</code> stored RFQs, <code>24,920</code> executed trades, <code>$2.67M</code> taker cash / <code>$11.05M</code> maker collateral).
    </p>

    <div class="stat-strip">
      <div class="stat-item">
        <div class="stat-label">Historical 5m Archive</div>
        <div class="stat-val">24.12M</div>
        <div class="stat-note">3,801 games &middot; 33,863 legs (2026)</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Live Stored RFQs (49.4h)</div>
        <div class="stat-val">45.70M</div>
        <div class="stat-note">~65M gross &middot; 39,529 accounts</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Live Executed Trades</div>
        <div class="stat-val">24,920</div>
        <div class="stat-note">$2.67M cash &middot; 44.8% settled</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Parquet Compression</div>
        <div class="stat-val pos">14.7&times;</div>
        <div class="stat-note">{pl['compacted_files']} files &middot; {pl['saved_gb']:.1f} GB saved</div>
      </div>
    </div>

    <!-- High-level overview diagram -->
    <div class="diagram">
      <svg viewBox="0 0 840 86" xmlns="http://www.w3.org/2000/svg">
        <rect x="6" y="14" width="144" height="58" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="78" y="38" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700">Polymarket WS</text>
        <text x="78" y="55" text-anchor="middle" fill="var(--muted)" font-size="9.5">RFQ (~386/s) + CLOB 14k</text>
        <line x1="150" y1="43" x2="174" y2="43" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>

        <rect x="178" y="14" width="144" height="58" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="250" y="38" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700">Bot Filter</text>
        <text x="250" y="55" text-anchor="middle" fill="var(--muted)" font-size="9.5">&gt;50 rpm + 0 trades banned</text>
        <line x1="322" y1="43" x2="346" y2="43" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>

        <rect x="350" y="14" width="144" height="58" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="422" y="38" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700">Clean Parser</text>
        <text x="422" y="55" text-anchor="middle" fill="var(--muted)" font-size="9.5">match_key + neg_risk</text>
        <line x1="494" y1="43" x2="518" y2="43" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>

        <rect x="522" y="14" width="144" height="58" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="594" y="38" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700">Hourly JSONL</text>
        <text x="594" y="55" text-anchor="middle" fill="var(--muted)" font-size="9.5">6 streams + 10s save</text>
        <line x1="666" y1="43" x2="690" y2="43" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>

        <rect x="694" y="14" width="140" height="58" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="764" y="38" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700">ZSTD Parquet</text>
        <text x="764" y="55" text-anchor="middle" fill="var(--muted)" font-size="9.5">Subprocess, 257 MB peak</text>
      </svg>
    </div>

    <!-- Collapsed by default Mermaid Service Design Diagram -->
    <details id="mermaidDetails" data-toc="Service Diagram" ontoggle="renderMermaidNode('mermaidIngest', this)">
      <summary>Service Design &amp; Sharding Architecture (Mermaid Diagram)</summary>
      <div class="mermaid-wrap" style="margin:0">
        <div class="mermaid-host" id="mermaidIngest"></div>
      </div>
      <p class="muted" style="font-size:12.8px;margin-top:8px">
        CLOB subscriptions are sharded across 28 sockets &times; 500 assets (14,000 live books) with per-shard write locks and 120s LRU dwell protection. Hourly compaction runs inside a short-lived OS subprocess so PyArrow arenas return 100% of RAM immediately on exit.
      </p>
    </details>

    <h2 class="first" data-toc="Accounts &amp; Funnel">Who Sends RFQs &amp; Conversion Funnel (RFQs &rarr; Executed &rarr; Settled)</h2>
    <p>Across <code>39,529</code> unique requester accounts observed over 49.4 hours, traffic splits cleanly into three groups adding to 100%:</p>
    <ul>
      <li><strong>Real Traders (<code>12.2%</code>, 4,841 accounts):</strong> Send <code>23.4%</code> of stored RFQs (<code>10.68M</code>) and generate <strong>100% of executed trades</strong> (<code>24,920</code>).</li>
      <li><strong>Bot Pollers (<code>0.80%</code>, 315 accounts):</strong> Automated scrapers with <code>0</code> trades and <code>&ge;5,000</code> RFQs each (median peak <code>49 rpm</code>, throttled below Polymarket's <code>60 rpm</code> cap) — generating <strong>47.3% of stored RFQs</strong> (<code>21.60M</code>) with <strong>0 executed trades</strong>.</li>
      <li><strong>Casual Bet-Slip Previewers (<code>87.0%</code>, 34,373 accounts):</strong> Ordinary Polymarket web/mobile users clicking legs in the parlay builder to preview odds and payout (median <code>3 rpm</code>; every UI click fires an indicative RFQ) without submitting a trade — generating <code>29.4%</code> of stored RFQs (<code>13.42M</code>) and <strong>0 trades</strong>.</li>
    </ul>
    <p>Across the full live capture funnel, <code>45.70M</code> stored RFQs (<code>24.10M</code> non-bot) convert into <strong>24,920 executed trades</strong> (<code>0.10%</code> of non-bot RFQs), of which <strong>11,162 (44.8%)</strong> have settled on-chain (<code>32.1%</code> YES wins, <code>67.9%</code> NO wins) and <strong>13,758 (55.2%)</strong> remain open.</p>
    {_img_fig(fig_acct_funnel, "Left: Complete 3-way account segmentation across 39,529 accounts (explaining the 87.0% casual UI previewers). Right: Log-scale conversion funnel from stored RFQs to executed and settled trades.", "Account segmentation and RFQ conversion funnel")}

    <h2 data-toc="Cadence &amp; BUY/SELL">RFQ Arrival Cadence &amp; BUY / SELL Split</h2>
    <p>Raw ingress starts at <code>361–386 req/s</code> before the runtime <code>&gt;50 rpm</code> bot filter activates (dropping ~29–34% of gross spam at ingress), stabilizing at a flat <strong>217–298 non-bot req/s</strong> around the clock. Executed trades, however, follow a sharp 10&times; diurnal cycle peaking during European soccer kickoffs (<code>17:00–21:00 UTC</code>: <code>1,155–1,511 trades/hr</code> vs. overnight <code>119–243 trades/hr</code>).</p>
    <p>Every recorded RFQ and trade is denominated on <code>side = YES</code>. Taker flow is heavily BUY-skewed by count (<code>77.7%</code> of RFQs, <code>86.5%</code> of executed trades), while SELL tickets are ~1.9&times; larger in cash notional (median <code>$17.75</code> vs. <code>$9.52</code>), accounting for <code>26.6%</code> of total cash volume (<code>$712k</code> of <code>$2.67M</code>).</p>
    {_img_fig(fig_cadence, "Left: 49.4-hour hourly RFQ arrival cadence (blue) overlaid with executed trade volume per hour (green). Right: BUY vs. SELL share across RFQs, executed trades, and cash notional.", "RFQ arrival cadence and buy sell split")}

    <h2 data-toc="RFQ → Trade Latency">Time from <code>RFQ_REQUEST</code> to Confirmed <code>RFQ_TRADE</code></h2>
    <p>Matching <code>n = 23,291</code> confirmed trades back to their originating <code>RFQ_REQUEST</code> timestamp measures total end-to-end clearing latency (0.4 s quote auction + taker decision + 1 s Last Look + Polygon finality): median <strong>11.6 s</strong>, p10 <code>8.6 s</code>, p90 <code>15.6 s</code>, and p99 <strong>17.9 s</strong> — directly grounding the <code>25 s</code> quote TTL.</p>
    {_img_fig(fig_rfq_lat, "Elapsed time from RFQ_REQUEST to confirmed RFQ_TRADE across 23,291 matched fills in the 49.4-hour capture.", "Time from RFQ request to confirmed trade")}

    <h2 data-toc="Maker Prices">Maker Quoted &amp; Venue Clearing Prices</h2>
    <p>BUY and SELL trades exhibit distinct price regimes: BUY entries cluster on long-shot parlays (median <code>0.185</code>, <code>34.7%</code> below <code>0.10</code>), whereas SELL trades are strongly bimodal — <strong>33.1% (1,112 trades) clear at <code>0.90–1.00</code></strong> as takers cash out winning parlays early before UMA resolution.</p>
    <p>Measuring competing maker clearing prices across <code>n = 7,143</code> tight pre-live fills (<code>&le;12&cent;</code> leg spread, fresh <code>&le;60 s</code> book) against <code>M7</code> fair value reveals intense competition: cross-game combos clear at a median <strong>+0.25&cent;</strong> over fair (<code>+0.30&cent;</code> across wider <code>&le;25&cent;</code> books, <code>n = 8,821</code>), while same-game combos clear at a median <strong>+0.70&cent;</strong> over <code>M7</code> (<code>+1.02&cent;</code> across <code>n = 8,821</code>) despite diverging wildly (<code>&minus;5.0&cent;</code> to <code>+12.4&cent;</code>) from naive <code>&prod; p_i</code> — confirming active correlation pricing among competing makers.</p>
    {_img_fig(fig_maker_px, "Left: Venue clearing price histograms split by BUY vs. SELL (highlighting early winning cash-outs at 0.90–1.00). Right: Distribution of competing maker clearing spread over M7 fair value across 7,143 tight pre-live fills.", "Maker clearing prices and spreads")}

    <h2 data-toc="Sports &amp; Sizes">Market Categories, Sport Mix &amp; Combo Sizes</h2>
    <p>Auditing all <code>67,072</code> unique catalog legs confirms Polymarket Combos is overwhelmingly sports-driven: <strong>99.70% Sports</strong> (<code>66,872</code> legs) and <strong>0.30% Geopolitics/Politics</strong> (<code>200</code> legs), with <strong>0.00% Crypto</strong> (raw metadata flagged 2 legs due to substring <code>"eth"</code> inside <code>"Hegseth"</code>). Across the 49.4-hour snapshot (<code>n = 24,920</code> executed trades), volume is <strong>99.98% Sports</strong> (6 Esports+Geopolitics mixed combos, 0 pure non-sports), led by Soccer (<code>60.8%</code>, <code>15,146</code> trades), NBA (<code>11.7%</code>), Mixed Sports (<code>10.2%</code>), and Esports (<code>9.4%</code>).</p>
    <p>While <code>81.9%</code> of incoming RFQs are 2-leg slips, executed trades skew much heavier toward multi-leg tickets: <code>37.7%</code> 2-leg, <code>19.8%</code> 3-leg, and <strong>20.4% 6+-leg</strong> (median ticket <code>$9.54</code>, p99 <code>$1,913</code>).</p>
    {_img_fig(fig_cat_sz, "Left: Executed trade mix across sports (full 49.4h capture, n = 24,920). Right: Leg-count distribution comparing all stored RFQs against executed trades.", "Market categories and combo sizes")}

    <h2 data-toc="Market Types">Market Types Breakdown (ML, Total, Spread, BTTS &amp; Props)</h2>
    <p>Catalog listing supply and real executed taker demand diverge sharply. <strong>Exact Score</strong> makes up <code>20.1%</code> of listed catalog legs (<code>13,466</code> markets) because each soccer match spawns ~25 scoreline contracts, yet represents only <code>1.3%</code> of executed legs. Real execution concentrates heavily in <strong>Moneyline (<code>62.6%</code>)</strong>, <strong>Total O/U (<code>18.3%</code>)</strong>, <strong>Spread (<code>6.8%</code>)</strong>, and <strong>BTTS (<code>4.8%</code>)</strong> — the exact core markets modeled analytically on the <code>M7</code> score grid.</p>
    {_img_fig(fig_mtypes, "Left: Live executed trade legs (n = 102,259) vs. listed catalog legs (n = 67,072) classified via the clean physics.py parser. Right: Market-type mix across the 33,863-leg historical 5m archive.", "Market type breakdown live vs catalog vs historical")}

    <details>
      <summary>Plain-English Glossary of Sports Market Types</summary>
      <div class="tbl-wrap" style="margin:0">
        <table>
          <thead><tr><th>Market Type</th><th>Plain-English Meaning</th><th>Simple Example</th></tr></thead>
          <tbody>
            <tr><td><strong>Moneyline (ML)</strong></td><td>Straight winner of the match (or Draw in 3-way soccer). Margin of victory does not matter.</td><td><code>Liverpool to win</code> — wins on 1–0, 2–1, 3–0, etc.</td></tr>
            <tr><td><strong>Total (O/U)</strong></td><td>Combined score of both teams goes <strong>Over</strong> or <strong>Under</strong> a threshold line.</td><td><code>Total Goals O/U 2.5 [Over]</code> — wins if total goals &ge; 3 (2–1, 3–0).</td></tr>
            <tr><td><strong>Spread (Handicap)</strong></td><td>Virtual head-start or handicap added to a team's score to level uneven matchups.</td><td><code>Team A (&minus;1.5)</code> must win by 2+; <code>Team B (+1.5)</code> wins even if losing by 1.</td></tr>
            <tr><td><strong>BTTS</strong></td><td><strong>Both Teams To Score</strong> — whether neither team ends with zero goals.</td><td><code>BTTS [Yes]</code> wins on 1–1, 2–1; loses on 0–0, 2–0, 3–0.</td></tr>
            <tr><td><strong>Team Total</strong></td><td>Over/Under goals or points scored by <em>one specific team</em> only.</td><td><code>Arsenal Team Total Over 1.5</code> — wins if Arsenal scores 2+ goals.</td></tr>
            <tr><td><strong>1st Half / HT</strong></td><td>Result, spread, or total goals counted strictly inside the first half (45 min / Q1–Q2).</td><td><code>1st Half O/U 0.5 [Over]</code> — wins if at least 1 goal is scored before halftime.</td></tr>
            <tr><td><strong>Exact Score</strong></td><td>Predicting the exact final scoreline (each match lists ~20–30 mutually exclusive scorelines).</td><td><code>Exact Score 2–1</code> — wins only if the match finishes 2–1.</td></tr>
            <tr><td><strong>Corners</strong></td><td>Over/Under total corner kicks awarded in a soccer match (outside the goal-score grid).</td><td><code>Total Corners O/U 9.5 [Over]</code> — wins on 10+ total corners.</td></tr>
            <tr><td><strong>Player Props</strong></td><td>Individual athlete statistics (points, rebounds, assists, threes, goalscorer, touchdowns).</td><td><code>Luka Don&#269;i&#263; Points O/U 29.5 [Over]</code> — wins if scoring 30+ points.</td></tr>
            <tr><td><strong>Esports Maps</strong></td><td>Winner of a specific map or Over/Under total maps played in a Best-of-3 / Best-of-5 series.</td><td><code>BO3 Total Maps O/U 2.5 [Over]</code> — wins if the series goes to a 3rd map (2–1 / 1–2).</td></tr>
            <tr><td><strong>Odd / Even &amp; Other</strong></td><td>Whether total score is odd/even, first team to score, UFC finish method/round, or non-sports binary events.</td><td><code>Total Goals Odd/Even [Odd]</code> — wins on 1–0, 2–1, 3–0, etc.</td></tr>
          </tbody>
        </table>
      </div>
    </details>

    <h2 data-toc="5m Archive EDA">Historical 5-Minute Archive EDA (24.12M Bars, Jan–Dec 2026)</h2>
    <p>Two non-overlapping historical captures combine into <strong>24,117,397 five-minute CLOB bars</strong> spanning 11.4 months (<code>2025-12-29</code> to <code>2026-12-09</code>) across <strong>3,801 games</strong> and <strong>33,863 legs</strong> (Soccer <code>62.0%</code>, NBA <code>27.8%</code>, NFL <code>10.1%</code>). Inspecting one game first (<code>Lakers vs. Clippers</code>) illustrates why pre-live bars are stable while in-play bars jump violently inside the final 6 hours:</p>
    {_img_fig(d1[0], "Single-game sanity check (Lakers vs. Clippers): calm pre-live price evolution followed by sharp in-play jumps past the 6h cutoff.", "Lakers vs Clippers 5m prices")}
    <p>Across the full 24.12M-bar archive, <strong>76.7% of legs</strong> carry 48–72 hours of pre-live history (median <code>71.9h</code> / <code>854</code> bars), prices span the full <code>[0, 1]</code> range, and terminal resolution averages <code>43.25%</code> YES wins (NBA <code>48.1%</code>, NFL <code>45.2%</code>, Soccer <code>40.8%</code> due to 3-way ML/draw and high O/U lines).</p>
    {_img_fig(fig_hist_5m, "Historical 5-minute archive summary: monthly bar volume (Dec* partial through Dec 9), sport leg counts & YES win rates, pre-live coverage hours, and global price distribution.", "Historical 5m bars archive EDA")}

    <h2 data-toc="Raw Records &amp; Schema">Raw Records, Derived Entities &amp; Storage Schema</h2>
    <details>
      <summary>Inspect All Raw API / WS Payloads &amp; Derived Internal Records (6 Types)</summary>
      <div class="mini-tabs">
        {"".join(raw_tabs_html)}
      </div>
      {"".join(raw_pres_html)}
    </details>

    <details>
      <summary>Storage Directory Layout &amp; Parquet Schema</summary>
      <div class="tbl-wrap" style="margin:0">
        <table>
          <thead><tr><th>Store / Stream</th><th>Partition Path</th><th>Primary Key</th><th class="num">Volume / Rows</th><th>Notes</th></tr></thead>
          <tbody>
            <tr><td><code>data/live/raw/raw_messages</code></td><td><code>date=YYYY-MM-DD/part_*.parquet</code></td><td><code>(stream, conn_id, recv_ts_ns)</code></td><td class="num">7.8 GB &middot; 65.8M</td><td>Exact raw JSON frames from RFQ + CLOB WS</td></tr>
            <tr><td><code>data/live/normalized/rfq_requests</code></td><td><code>date=YYYY-MM-DD/part_*.parquet</code></td><td><code>rfq_id</code></td><td class="num">4.3 GB &middot; 45.7M</td><td>Flattened request headers + <code>size_unit</code></td></tr>
            <tr><td><code>data/live/normalized/rfq_legs</code></td><td><code>date=YYYY-MM-DD/part_*.parquet</code></td><td><code>(rfq_id, leg_idx)</code></td><td class="num">4.9 GB &middot; 122.6M</td><td>Exploded leg token IDs per RFQ</td></tr>
            <tr><td><code>data/live/normalized/leg_snapshots</code></td><td><code>date=YYYY-MM-DD/part_*.parquet</code></td><td><code>(leg_position_id, recv_ts_ns)</code></td><td class="num">1.4 GB &middot; 24.8M</td><td>CLOB bid/ask/vwap/microprice at RFQ arrival</td></tr>
            <tr><td><code>data/live/normalized/leg_metadata</code></td><td><code>date=YYYY-MM-DD/part_*.parquet</code></td><td><code>leg_position_id</code></td><td class="num">46 MB &middot; 67.1k dedup</td><td>Gamma &amp; Combos catalog attributes</td></tr>
            <tr><td><code>data/live/normalized/rfq_trades</code></td><td><code>date=YYYY-MM-DD/part_*.parquet</code></td><td><code>rfq_id</code></td><td class="num">8.9 MB &middot; 24.9k</td><td>Confirmed venue executions</td></tr>
            <tr><td><code>data/live/normalized/settlements</code></td><td><code>date=YYYY-MM-DD/part_*.parquet</code></td><td><code>condition_id</code></td><td class="num">2.6 MB &middot; 7.9k</td><td>Resolved binary payouts (0 or 1)</td></tr>
            <tr><td><code>data/paper_live/parquet/rfq_decisions</code></td><td><code>date=.../hour=HH.parquet</code></td><td><code>(rfq_id, ts_ns)</code></td><td class="num">2.0 GB &middot; {pl['compacted_rows'] / 1e6:.1f}M</td><td>38 cols: M7 fair, 5-term waterfall, 4 shadows (14.7&times; ZSTD)</td></tr>
            <tr><td><code>data/paper_live/parquet/paper_executions</code></td><td><code>date=.../hour=HH.parquet</code></td><td><code>(rfq_id, fill_id)</code></td><td class="num">1.4 MB &middot; 6.3k</td><td>Observed trades + primary/shadow fill simulation</td></tr>
            <tr><td><code>data/paper_live/state/checkpoint.json</code></td><td>Atomic replace every 10 s</td><td>Singleton state</td><td class="num">~450 KB</td><td>Fills, balances, P&amp;L series, shadow ledgers</td></tr>
            <tr><td><code>data/historical_sports_5m*/</code></td><td><code>date=YYYY-MM-DD/*.parquet</code></td><td><code>(leg_position_id, ts)</code></td><td class="num">310 MB &middot; 24.1M</td><td>Jan–May + Jun–Dec 5m CLOB bars (0 overlap)</td></tr>
          </tbody>
        </table>
      </div>
    </details>

    <h2 data-toc="YES/NO Books &amp; Limits">Coverage Limits, YES/NO Complementary Books &amp; Next Steps</h2>
    <ul>
      <li><strong>YES / NO tokens are exact complementary mirrors (verified empirically):</strong> Polymarket's <code>CTFExchange</code> runs unified MINT/MERGE matching on binary conditions — a YES bid at <code>p</code> is exposed identically as a NO ask at <code>1 &minus; p</code>. Auditing 25 simultaneous paired live CLOB books (<code>dt &le; 5 s</code>) confirmed a <strong>100.0% exact mirror</strong> (<code>max |bid_A + ask_B &minus; 1| = 0.000000</code>, <code>max |ask_A + bid_B &minus; 1| = 0.000000</code>). Thus, ingesting primary YES/Over tokens only in the historical 5m archive is <strong>not a price/orderbook gap</strong> (<code>p_no = 1 &minus; p_yes</code>); negation only matters when computing opposite-sign pair correlations, which <code>M7</code> handles analytically.</li>
      <li><strong>2&times; Live CLOB capacity optimization (Next Step):</strong> Because YES and NO books mirror exactly, subscribing to <strong>1 token per <code>leg_condition_id</code></strong> and deriving the complementary book locally immediately doubles live coverage from <strong>14,000 &rarr; 28,000 legs</strong> on the exact same 28&times;500 WebSocket shards — directly attacking the <code>MISSING_LEG_BOOK</code> reject rate (~53% of paper rejections) before adding more shards (50–80 shards &rarr; 50k+ effective legs).</li>
    </ul>

    <!-- Parser Bugs moved to the bottom and collapsed under Data Audit Learnings -->
    <details data-toc="Audit Learnings">
      <summary>Data Audit Learnings (6 Raw Metadata &amp; Parser Pitfalls Fixed)</summary>
      <p style="margin-top:4px">Forensic checks on raw <code>leg_metadata</code> and live trades uncovered 6 parser bugs before any model fitting (plus a substring collision where <code>"Hegseth"</code> matched <code>"eth"</code> as crypto). Parsing directly from <code>slug</code>, <code>title</code>, <code>outcome_side</code>, and <code>neg_risk_market_id</code> eliminated all of them and rescued <strong>+69%</strong> of live same-game trades:</p>
      {_img_fig(fig_bugs, "Affected rows/trades per raw metadata pitfall identified during the pre-modeling audit.", "Six raw metadata pitfalls")}
    </details>

    <div class="pager">
      <button onclick="openTab('overview')">&larr; Overview</button>
      <span class="muted">2 / 7</span>
      <button onclick="openTab('infra')">Next: Infra &amp; API &rarr;</button>
    </div>
  </section>

  <!-- ==================== 3. INFRA & POLYMARKET API ==================== -->
  <section class="panel" id="tab-infra" role="tabpanel">
    <h1>Infrastructure &amp; Polymarket API</h1>
    <p class="lead">
      Polymarket Combos executes on <strong>Exchange v3</strong> (separate from CLOB v2) with a strict <strong>400 ms quote deadline</strong>
      and a <strong>1 s Last Look</strong> window. Below are the venue protocol lifecycle, deployed service topology, host resource profile, latency/peak-load telemetry, credentials, and operational safety mechanics.
    </p>

    <!-- General Venue RFQ Lifecycle (NO model or internal gates mentioned!) -->
    <h2 class="first" data-toc="RFQ Lifecycle">General Polymarket Combos RFQ Lifecycle</h2>
    <p>Protocol-level sequence between taker, venue auction engine, competing makers, and Polygon settlement — independent of any internal pricing logic:</p>
    <div class="diagram">
      <svg viewBox="0 0 840 120" xmlns="http://www.w3.org/2000/svg">
        <rect x="6" y="12" width="144" height="72" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="78" y="33" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700">1. RFQ Broadcast</text>
        <text x="78" y="50" text-anchor="middle" fill="var(--muted)" font-size="9.5">2–10 legs, side, size</text>
        <text x="78" y="68" text-anchor="middle" fill="var(--ink)" font-size="9.5" font-weight="600">t = 0 ms</text>
        <line x1="150" y1="48" x2="174" y2="48" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>

        <rect x="178" y="12" width="144" height="72" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1.5"/>
        <text x="250" y="33" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700">2. Indicative Quote</text>
        <text x="250" y="50" text-anchor="middle" fill="var(--muted)" font-size="9.5">Makers submit price</text>
        <text x="250" y="68" text-anchor="middle" fill="var(--ink)" font-size="9.5" font-weight="600">Hard cap: 400 ms</text>
        <line x1="322" y1="48" x2="346" y2="48" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>

        <rect x="350" y="12" width="144" height="72" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="422" y="33" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700">3. Auction &amp; Accept</text>
        <text x="422" y="50" text-anchor="middle" fill="var(--muted)" font-size="9.5">Best quote to taker</text>
        <text x="422" y="68" text-anchor="middle" fill="var(--ink)" font-size="9.5" font-weight="600">Taker clicks accept</text>
        <line x1="494" y1="48" x2="518" y2="48" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>

        <rect x="522" y="12" width="144" height="72" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="594" y="33" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700">4. Last Look</text>
        <text x="594" y="50" text-anchor="middle" fill="var(--muted)" font-size="9.5">EIP-712 Exchange v3</text>
        <text x="594" y="68" text-anchor="middle" fill="var(--ink)" font-size="9.5" font-weight="600">1 s (&lt;15%/1h rej)</text>
        <line x1="666" y1="48" x2="690" y2="48" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)"/>

        <rect x="694" y="12" width="140" height="72" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="764" y="33" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700">5. On-Chain Settle</text>
        <text x="764" y="50" text-anchor="middle" fill="var(--muted)" font-size="9.5">USDC locked in vault</text>
        <text x="764" y="68" text-anchor="middle" fill="var(--ink)" font-size="9.5" font-weight="600">All YES / Any NO</text>

        <text x="420" y="106" text-anchor="middle" fill="var(--muted)" font-size="10">
          Venue limits: 400 ms quote window &middot; 1,000 ms Last Look (&lt;15%/1h reject ceiling) &middot; 0.90909 price cap &middot; $5 min &middot; 10 legs max &middot; 0% maker / 5% taker fee
        </text>
      </svg>
    </div>

    <h2 data-toc="System Topology">System Topology &amp; Service Dependencies (Mermaid)</h2>
    <p>The platform separates long-term raw capture (<code>data/live</code>) from active paper quoting, admin monitoring, and hourly compaction (<code>data/paper_live</code>) so storage spikes never interfere with live quote latency:</p>
    <div class="mermaid-wrap">
      <div class="mermaid-host" id="mermaidInfra"></div>
    </div>

    <h3>Core Services</h3>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Service</th><th>Entrypoint</th><th>Responsibility &amp; Communication</th><th class="num">Live Footprint</th></tr></thead>
        <tbody>
          <tr><td><strong>Paper Trading Bot</strong></td><td><code>scripts/run_paper_desk.py</code></td><td>Ingests RFQ + 28&times;500 CLOB WS, prices combos, manages $50k paper portfolio + 4 shadows, spawns hourly compaction child, writes 10s atomic checkpoints</td><td class="num">{int(round(pl['ram_mb']))} MB &middot; ~1 vCPU</td></tr>
          <tr><td><strong>Admin Terminal &amp; CLI</strong></td><td><code>desk_ui.py</code> (<code>:8787</code>) &amp; <code>desk_status.py</code></td><td>Live local HTTP dashboard (<code>/health</code>, <code>/api/state</code>, real-time SSE stream) plus 1-screen CLI health summary</td><td class="num">In-process (&lt;15 MB)</td></tr>
          <tr><td><strong>Live Data Ingestor</strong></td><td><code>scripts/run_listener.py</code></td><td>Independent raw capture daemon recording all RFQ + CLOB WS frames and normalized records to 5-minute JSONL spools</td><td class="num">1,255 MB &middot; 0.63 vCPU</td></tr>
          <tr><td><strong>Storage Worker</strong></td><td><code>scripts/run_storage_worker.py</code></td><td>Polls <code>data/live</code> spools asynchronously and compacts into partitioned ZSTD Parquet files</td><td class="num">230 MB &middot; 0.04 vCPU</td></tr>
          <tr><td><strong>Health Watchdog</strong></td><td>Scheduled 2h Cron</td><td>Checks PID liveness, <code>/health</code>, RAM (<code>&lt;1500 MB</code>), disk free (<code>&gt;10 GiB</code>), Parquet progress, and error logs</td><td class="num">Stateless check</td></tr>
        </tbody>
      </table>
    </div>

    <h2 data-toc="Latency &amp; Memory">Wire-to-Wire Latency, Peak Load &amp; Service Memory</h2>
    <p>Local processing consumes under <strong>1.2 ms median</strong> end-to-end (WS decode &amp; JSON parse <code>~0.15 ms</code> + bot filter <code>&lt;0.02 ms</code> + book lookup &amp; gates <code>~0.10 ms</code> + pricing &amp; risk <code>{pl['eval_p50_ms']:.2f} ms</code> p50 / <code>{pl['eval_p99_ms']:.2f} ms</code> p99). Network RTT therefore dominates total wire-to-wire time: London colocation (<code>eu-west-2</code>, ~16 ms RTT) totals <strong>~17.5 ms</strong> against the 400 ms ceiling (<strong>22&times; headroom</strong>, 0% misses).</p>
    <p><strong>Peak Load Observed (6,189 live 10s samples):</strong> Post-filter RFQ rate p50 <code>239.3 req/s</code>, p95 <code>281.1 req/s</code>, <strong>peak <code>474.2 req/s</code></strong> (gross pre-filter bursts ~<code>650–700 req/s</code>); CLOB WS throughput <code>~3,940 frames/s</code> (<code>14.2M frames/hr</code> across 28 shards); worst single GC/calibration eval spike <code>120.7 ms</code> (still under <code>400 ms</code>).</p>
    {_img_fig(fig_infra_lat, "Left: Wire-to-wire latency breakdown vs. the 400 ms quote deadline (log scale). Right: Live measured resident memory (RSS) across all active services on the 15 GiB host.", "Wire to wire latency and per service memory")}

    <h2 data-toc="Host Spec &amp; Scaling">Machine Spec, Write Throughput &amp; Scale Projection</h2>
    <ul>
      <li><strong>Current Host &amp; Location:</strong> AWS EC2 <code>c7i.2xlarge</code> in <strong>Tokyo (<code>ap-northeast-1c</code>)</strong> (<code>Linux 7.0.0-1018-aws</code>), <strong>8 vCPUs</strong> (<code>Intel Xeon Platinum 8488C</code>), <strong>15 GiB RAM (0 B Swap)</strong>, <strong>387 GB EBS</strong> root volume. Target production region for live signing: <strong>London (<code>eu-west-2</code>)</strong> for ~16 ms RTT to Polymarket matching infrastructure (vs. ~170–230 ms from Tokyo).</li>
      <li><strong>Measured File Writes:</strong> Paper desk streams <code>1.6–2.3 GB/hr</code> active JSONL across 5–6 streams, compacting hourly via an isolated subprocess (<code>257 MB</code> peak VmHWM, ~90 s runtime) to <strong>120–148 MB/hr ZSTD Parquet</strong> (<code>13.5–15.8&times;</code> ratio, ~<code>3.2 GB/day</code>). Separate <code>data/live</code> full raw ingestor writes ~<code>380 MB/hr</code> Parquet (~<code>9.2 GB/day</code>).</li>
    </ul>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Scale Tier</th><th>CLOB Coverage</th><th class="num">Peak RFQs</th><th class="num">Bot RAM</th><th class="num">vCPU Need</th><th class="num">Parquet / Day</th></tr></thead>
        <tbody>
          <tr class="hl"><td><strong>1&times; Current (Paper Live)</strong></td><td>28&times;500 shards (14k books)</td><td class="num">~475 req/s</td><td class="num">{int(round(pl['ram_mb']))} MB</td><td class="num">~1.0 core</td><td class="num">~3.2 GB/day</td></tr>
          <tr><td><strong>2&times; YES/NO Mirroring</strong></td><td>28&times;500 shards (28k legs mirrored)</td><td class="num">~700 req/s</td><td class="num">~1.15 GB</td><td class="num">~1.4 cores</td><td class="num">~4.0 GB/day</td></tr>
          <tr><td><strong>4&times; Full Universe + Live</strong></td><td>60&times;500 shards (60k legs mirrored)</td><td class="num">~1,500 req/s</td><td class="num">~1.90 GB</td><td class="num">~2.5 cores</td><td class="num">~7.5 GB/day</td></tr>
        </tbody>
      </table>
    </div>

    <h2 data-toc="Secrets &amp; Scope">Secrets, Credentials &amp; Scope Isolation</h2>
    <p>Loaded from environment variables or local <code>.env</code> via <code>poly_rfq/config.py</code> (never logged or committed). Signing credentials are strictly isolated from read-only ingestion and paper trading:</p>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Credential / Env Var</th><th>Responsibility</th><th>Required By</th></tr></thead>
        <tbody>
          <tr><td><code>POLY_API_KEY</code>, <code>POLY_API_SECRET</code>, <code>POLY_API_PASSPHRASE</code></td><td>L2 HMAC authentication for Polymarket Combos RFQ WebSocket &amp; REST quote submission</td><td>Data Ingestor, Paper Bot, Live Bot</td></tr>
          <tr><td><code>POLY_ADDRESS</code>, <code>POLY_SIGNER_ADDRESS</code>, <code>POLY_MAKER_ADDRESS</code>, <code>POLY_SIGNATURE_TYPE</code></td><td>Identifies maker vault address and wallet type (<code>0</code>=EOA, <code>1</code>=Poly Proxy, <code>2</code>=Gnosis Safe)</td><td>Paper Bot (metadata), Live Bot</td></tr>
          <tr><td><code>PRIVATE_KEY</code> (<code>POLY_PRIVATE_KEY</code>)</td><td>Signs EIP-712 Exchange v3 orders during the 1 s Last-Look acceptance step</td><td><strong>Live Execution ONLY</strong> (unused in paper/ingest)</td></tr>
          <tr><td><code>POLYGON_RPC_URL</code></td><td>Reads on-chain USDC balance, Exchange v3 allowances, and CTF settlement payouts</td><td>Paper Bot, Live Bot</td></tr>
          <tr><td><code>RELAYER_API_KEY</code>, <code>RELAYER_API_KEY_ADDRESS</code></td><td>Optional gasless meta-transaction relayer for on-chain CTF split / merge / redeem</td><td>Live Bot (optional)</td></tr>
        </tbody>
      </table>
    </div>

    <h2 data-toc="Safety Mechanics">Safety Mechanics: Health Monitoring &amp; Resource Management</h2>
    <ul>
      <li><strong>Memory &amp; Zero-Swap Protection:</strong> Isolated subprocess compaction guarantees PyArrow arenas are 100% reclaimed by the OS every hour; bounded in-memory ring buffers cap UI history; plain diagonal loops prevent C-heap leaks.</li>
      <li><strong>Disk Protection:</strong> Active monitor checks free disk space continuously and sets <code>disk_paused = True</code> below <code>10 GiB</code> free to halt heavy JSONL writes before the host volume can fill.</li>
      <li><strong>WebSocket Resilience:</strong> Per-shard <code>asyncio.Lock</code> prevents concurrent send corruption; raw text <code>"PING"</code> every 10 s with a 35 s PONG stale-socket watchdog; exponential reconnect backoff resetting to 1 s after 30 s healthy uptime; 120 s LRU dwell prevents subscription thrashing.</li>
      <li><strong>Execution &amp; State Safety:</strong> Presence of a local <code>KILL</code> file halts live quoting immediately; live mode requires an explicit <code>--i-understand</code> CLI flag; atomic 10 s <code>checkpoint.json</code> replacement preserves fills and shadow ledgers across restarts; an external 2-hour watchdog monitors PID, <code>/health</code>, RAM, disk, and compaction logs.</li>
    </ul>

    <h2 data-toc="API Nuances">Polymarket API Nuances</h2>
    <ul>
      <li><strong>Exchange v3 &ne; CLOB v2:</strong> Combos use fixed-point <code>price_e6</code> / <code>size_e6</code> payloads and <code>0x0332...</code> condition IDs, completely separate from single-leg CLOB v2 orders.</li>
      <li><strong>Raw text <code>"PING"</code> keepalives:</strong> CLOB Market WS expects plain text <code>"PING"</code> every 10 s (not RFC WebSocket ping frames) and drops silent connections after ~60 s.</li>
      <li><strong>Geo-restrictions:</strong> Read-only feeds and paper execution run anywhere; live signing requires compliant EU egress.</li>
    </ul>

    <!-- Production Bugs Hidden in Collapsed Learnings Field -->
    <details data-toc="Prod Learnings">
      <summary>Engineering Learnings (6 Production Reliability Bugs Resolved Under Live Load)</summary>
      <div class="tbl-wrap" style="margin:0">
        <table>
          <thead><tr><th>Failure Mode</th><th>Root Cause</th><th>Fix &amp; Measured Impact</th></tr></thead>
          <tbody>
            <tr><td>CLOB WS ~1-min drops</td><td>Concurrent <code>ws.send()</code> crashed <code>_ping_loop</code> in <code>websockets 13.1</code></td><td>Per-shard <code>asyncio.Lock</code> + 35s PONG watchdog (<strong>481 &rarr; 0–1 drops</strong>)</td></tr>
            <tr><td>Steady +30 MB/min RAM leak</td><td>Upstream <code>numpy 2.4.0</code> C-leak inside <code>np.eye()</code> / <code>fill_diagonal()</code></td><td>Plain diagonal loops in <code>physics.py</code> (<strong>+170 MB &rarr; +0.9 MB</strong> / 32k evals)</td></tr>
            <tr><td>OOM on hourly compaction</td><td>Loading 1.1 GB JSONL into Python list spiked RAM to 3.4 GB</td><td>2-pass streaming 8,192-row ParquetWriter in subprocess (<strong>257 MB peak</strong>)</td></tr>
            <tr><td>CLOB shard LRU thrash</td><td>10&times;1k sockets saturated at 10k cap &amp; churned subscriptions</td><td>Re-sharded to 28&times;500 (<code>14k</code> legs) + 120s dwell protection</td></tr>
            <tr><td>State lost on restart</td><td>Paper fills &amp; P&amp;L lived in memory only</td><td>10s atomic <code>checkpoint.json</code> + O(1)-RAM log reconstruction</td></tr>
            <tr><td>Cap jammed by pending quotes</td><td>Counting 100% of raw indicative quotes hit $25k cap immediately</td><td>Weighted pending at <code>15%</code>; separated Executed Locked vs. Effective Risk</td></tr>
          </tbody>
        </table>
      </div>
    </details>

    <div class="pager">
      <button onclick="openTab('ingestion')">&larr; Data Ingestion</button>
      <span class="muted">3 / 7</span>
      <button onclick="openTab('model')">Next: Correlation &amp; Fair Value &rarr;</button>
    </div>
  </section>

  <!-- ==================== 4. CORRELATION & FAIR VALUE ==================== -->
  <section class="panel" id="tab-model" role="tabpanel">
    <h1>Correlation &amp; Fair Value Model</h1>
    <p class="lead">
      A step-by-step progression from parlay mechanics and independent multiplication to where independence breaks,
      how dependence is calibrated and modeled across candidate approaches, why <code>M7</code> wins live (plus its tail risks and generalization),
      and the full historical &amp; live validation evidence.
    </p>

    <h2 class="first" data-toc="Parlay Basics">1. What Is a Parlay (Combo)?</h2>
    <p>A parlay bundles <code>k</code> binary event outcomes (legs) into one all-or-nothing contract paying <code>$1.00</code> if and only if <em>every</em> leg resolves YES. For example, combining <strong>Liverpool to win</strong> (<code>p₁ = 0.55</code>) and <strong>Total Goals Over 2.5</strong> (<code>p₂ = 0.62</code>) pays <code>$1.00</code> on scores like <code>2–1</code>, <code>3–0</code>, or <code>3–1</code>, and pays <code>$0.00</code> on <code>1–0</code>, <code>2–0</code>, or any non-Liverpool win.</p>

    <h2 data-toc="Naive Baseline">2. Baseline: Independent Odds Multiplication</h2>
    <p>The simplest fair-value baseline assumes leg outcomes are statistically independent and multiplies single-leg midpoints directly:</p>
    <p class="mono" style="padding:8px 12px;background:var(--bg-subtle);border:1px solid var(--line);border-radius:6px;display:inline-block">P_naive(A &cap; B) = p₁ &times; p₂</p>
    <p>For legs drawn from unrelated matches (e.g. an NBA game in Los Angeles and a soccer match in Madrid), independence holds closely and <code>&prod; p_i</code> is an accurate starting point.</p>

    <h2 data-toc="Where It Breaks">3. Where Independence Breaks (Naive Mispricing by Market Type)</h2>
    <p>Inside the same match, legs are driven by the exact same underlying goals or points — causing independent multiplication to miss by <strong>5&cent;–13&cent;+</strong>:</p>
    <ul>
      <li><strong>Logical subset:</strong> <code>BTTS Yes</code> automatically forces at least 2 goals, so <code>BTTS Yes + Over 1.5</code> occurs whenever <code>BTTS Yes</code> occurs (<code>min(p₁, p₂)</code>), not <code>p₁ &times; p₂</code> (<strong>+13.4&cent;</strong> naive underpricing!).</li>
      <li><strong>Team-direction coupling:</strong> On historical fit data (<code>Jan–Aug 2026</code>), pairing <code>Team A Spread + Team A Over</code> adds <strong>+8.84&cent;</strong> lift (<code>corr +0.380</code>), while flipping to the <em>opposite</em> team's total flips lift negative to <strong>&minus;2.26&cent;</strong> (<code>corr &minus;0.160</code>; moneyline + opp team total: <strong>&minus;5.27&cent;</strong>).</li>
      <li><strong>Mutual exclusion:</strong> Two outcomes sharing a <code>neg_risk_market_id</code> have a <strong>0.0000</strong> realized joint win rate across <code>4,517</code> pairs (<code>&minus;9.85&cent;</code> naive overpricing).</li>
    </ul>
    {_img_fig(d1[4], "Naive baseline mispricing (red) vs. M7 4D Physics (green) across 15 pair types (realized win rate minus predicted price; closer to 0 is better). Naive misses by +13.4¢ on SUBSET and +10.4¢ on BTTS+Total.", "Naive vs M7 mispricing by pair type")}

    <details>
      <summary>Relational Mechanics Proof Table (Same Team vs. Opposite Team &amp; Mutual Exclusion)</summary>
      <div class="tbl-wrap" style="margin:0">
        <table>
          <thead><tr><th>Pair Relation (FIT Jan–Aug Only)</th><th class="num">Pairs</th><th class="num">Lift vs. Naive</th><th class="num">Realized Win</th><th class="num">Outcome Corr</th></tr></thead>
          <tbody>
            <tr><td><code>spread + team_tot</code> (SAME team)</td><td class="num">1,098</td><td class="num pos">+8.84&cent;</td><td class="num">23.22%</td><td class="num pos">+0.380</td></tr>
            <tr><td><code>moneyline + team_tot</code> (SAME team)</td><td class="num">637</td><td class="num pos">+8.40&cent;</td><td class="num">31.71%</td><td class="num pos">+0.429</td></tr>
            <tr><td><code>spread + team_tot</code> (OPP team)</td><td class="num">840</td><td class="num neg">&minus;2.26&cent;</td><td class="num">5.00%</td><td class="num neg">&minus;0.160</td></tr>
            <tr><td><code>moneyline + team_tot</code> (OPP team)</td><td class="num">616</td><td class="num neg">&minus;5.27&cent;</td><td class="num">8.44%</td><td class="num neg">&minus;0.311</td></tr>
            <tr><td>Same <code>neg_risk_market_id</code> (YES+YES)</td><td class="num">4,517</td><td class="num neg">&minus;9.85&cent;</td><td class="num">0.00%</td><td class="num neg">&minus;0.492</td></tr>
          </tbody>
        </table>
      </div>
    </details>

    <h2 data-toc="Copula &amp; Lab">4. What Is Correlation, How Is It Measured &amp; How Is It Estimated?</h2>
    <p><strong>What correlation means for binary outcomes:</strong> For two binary legs <code>A, B &isin; {{0, 1}}</code> with probabilities <code>p₁</code> and <code>p₂</code>, correlation measures whether both legs tend to win <em>together</em> (<code>&rho; &gt; 0</code>) or push <em>against</em> each other (<code>&rho; &lt; 0</code>) beyond pure chance <code>p₁ &times; p₂</code>. Any valid joint probability must sit inside the exact <strong>Fr&eacute;chet bounds</strong> <code>max(0, p₁ + p₂ &minus; 1) &le; P(A &cap; B) &le; min(p₁, p₂)</code>.</p>

    <h3>Intuitive Walkthrough: <code>BTC &gt; X</code> &amp; <code>ETH &gt; Y</code> in 1 Hour</h3>
    <ol>
      <li><strong>How to estimate <code>&rho;</code> from past returns (Pearson vs. MSE):</strong> Raw Mean Squared Error (MSE) mixes correlation with volatility scale (ETH moves ~1.5&times; wider than BTC, so MSE looks large even when they move in lockstep). Standardizing each return by its own volatility <code>(r_t &minus; &mu;) / &sigma;</code> first removes scale and gives <strong>Pearson correlation</strong> <code>&rho; = Cov(r_BTC, r_ETH) / (&sigma;_BTC &middot; &sigma;_ETH) &isin; [&minus;1, +1]</code> (e.g. rolling EWMA <code>&rho; = +0.30</code>).</li>
      <li><strong>Independent (<code>&rho; = 0%</code>):</strong> With <code>p_BTC = 0.70</code> and <code>p_ETH = 0.70</code>, joint fair value is simply <code>0.70 &times; 0.70 = 49.0&cent;</code>.</li>
      <li><strong>100% Correlated (<code>&rho; = +100%</code>) — <code>min(p₁, p₂)</code>, NOT <code>max(p₁, p₂)</code>:</strong> When both legs equal <code>0.70</code>, <code>min(0.70, 0.70) = max(0.70, 0.70) = 70.0&cent;</code>, hiding the trap. With unequal legs (<code>p_BTC = 0.70</code>, <code>p_ETH = 0.30</code>), both events cannot win <code>70%</code> of the time if ETH only wins <code>30%</code> of the time — even in 100% lockstep, the joint probability caps at <strong><code>min(0.70, 0.30) = 30.0&cent;</code></strong>.</li>
      <li><strong>Between 0% and 100% (<code>&rho; = +30%</code>) — Why a Copula Beats Linear Interpolation:</strong> A straight linear guess between <code>49.0&cent;</code> and <code>70.0&cent;</code> predicts <code>49.0 + 0.30 &times; (70.0 &minus; 49.0) = 55.3&cent;</code>. The exact <strong>Gaussian copula</strong> gives <strong>52.8&cent;</strong> (<code>&minus;2.5&cent;</code> lower; at <code>&rho; = +0.70</code>, the gap widens to <code>&minus;4.7&cent;</code>!). Why? Because <code>&rho;</code> is the correlation of <em>continuous underlying returns</em>; thresholding continuous returns into binary pass/fail switches attenuates dependence nonlinearly until tail co-movement accelerates near <code>&rho; &rarr; 1</code>.</li>
    </ol>
    {_img_fig(fig_corr_int, "Left: BTC/ETH (0.70 / 0.70) joint fair value across ρ ∈ [−1, +1] showing the non-linear gap (−2.5¢ at ρ=+0.30; −4.7¢ at ρ=+0.70) between a linear guess and the exact Gaussian copula. Right: Unequal odds (0.70 / 0.30) proving 100% correlation hits min(p₁, p₂) = 30¢, never max = 70¢.", "Linear interpolation vs exact Gaussian copula and min bound proof")}

    <h3>Three Ways Correlation Is Estimated Across Asset Classes</h3>
    <ul>
      <li><strong>Method 1 — Empirical binary correlation (historical outcomes):</strong> On settled past matches, compute binary Pearson (phi) correlation <code>&rho;_bin = (P(A&cap;B) &minus; p₁p₂) / &radic;(p₁(1&minus;p₁)p₂(1&minus;p₂))</code> (or continuous return correlation for crypto/equities). Simple, but brittle on unseen sports, rare lines, and negation flips.</li>
      <li><strong>Method 2 — Latent Gaussian / Student-t copula (2 or more legs):</strong> Map each marginal probability to a normal threshold <code>z_i = &Phi;<sup>&minus;1</sup>(p_i)</code>, construct pairwise correlation matrix <code>&Sigma;</code> (Cholesky <code>L&middot;&epsilon;</code> for 3+ legs), and integrate <code>P(Z₁ &le; z₁, &hellip;, Z_k &le; z_k)</code>. Guarantees valid joint probabilities across arbitrary <code>k</code>-leg combos.</li>
      <li><strong>Method 3 — Real-time structural physics (<code>M7</code>, zero history):</strong> Instead of guessing a historical <code>&rho;</code>, invert live match parameters (half-by-half expected goals <code>&lambda;_H, &lambda;_A, &alpha;_1H</code>) directly from <em>live sibling CLOB books</em> of that exact match, then sum <code>P(A &cap; B)</code> on the shared score grid. Correlation emerges naturally from the physics of goals/maps, with exact symmetry under <code>No</code>/<code>Under</code> negation.</li>
    </ul>

    <h3>What Is a Copula? (Plain-English Visual Intuition)</h3>
    <div class="note">
      <p><strong>A copula is mathematical glue</strong> that separates <em>how likely each individual leg is</em> (<code>p₁, p₂</code>) from <em>how tightly they move together</em> (<code>&rho;</code>) — in three visual steps:</p>
      <ol style="margin:6px 0 0">
        <li><strong>Draw the fences (<code>p₁, p₂</code>):</strong> Convert each leg's win chance into a dashed cut-line on a 2D map. Right of the vertical fence = Leg 1 wins; above the horizontal fence = Leg 2 wins.</li>
        <li><strong>Tilt the cloud (<code>&rho;</code>):</strong> Simulate 400 match scenarios whose tilt is controlled purely by <code>&rho;</code> (round circle at <code>0</code>, diagonal cigar pointing top-right at <code>&rho; &gt; 0</code>, top-left at <code>&rho; &lt; 0</code>) without ever changing how many dots win Leg 1 or Leg 2 individually.</li>
        <li><strong>Count the green corner:</strong> Combo fair value is simply the <strong>share of dots landing in the top-right "Both Win" quadrant</strong>. Drag the sliders below to watch the cloud tilt and the fences slide live.</li>
      </ol>
    </div>

    <!-- Interactive Copula Visual Cloud & Multi-Leg Fair Value Lab -->
    <div class="explorer-box" id="corrLabBox">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px">
        <div style="font-weight:700;font-size:14.5px">Interactive Copula Cloud &amp; Correlation Lab (Drag <code>p₁, p₂, p₃</code> &amp; <code>&rho;</code>)</div>
        <label style="font-size:12.5px;color:var(--muted);cursor:pointer;user-select:none">
          <input type="checkbox" id="clLeg3Toggle" onchange="updateCorrLab()" style="vertical-align:-1px;margin-right:4px" />Include 3rd Leg (<code>p₃</code>)
        </label>
      </div>
      <div class="mini-tabs" style="margin-bottom:10px">
        <button class="mini-tab" onclick="setCorrPreset(0.70,0.70,0.30,false)">BTC + ETH (0.70/0.70, +0.30)</button>
        <button class="mini-tab" onclick="setCorrPreset(0.70,0.30,0.95,false)">Unequal min-bound (0.70/0.30, +0.95)</button>
        <button class="mini-tab" onclick="setCorrPreset(0.66,0.67,0.77,false)">BTTS Yes + Over (+0.77)</button>
        <button class="mini-tab" onclick="setCorrPreset(0.42,0.56,-0.62,false)">BTTS No + Over (&minus;0.62)</button>
        <button class="mini-tab" onclick="setCorrPreset(0.60,0.60,0.45,true,0.60)">3-Leg Correlated (+0.45)</button>
      </div>
      <div class="ctrl-grid">
        <div class="ctrl-row">
          <label><span>Leg 1 Prob (<code>p₁</code>)</span><span class="mono" id="clP1Val">70%</span></label>
          <input type="range" id="clP1" min="5" max="95" step="1" value="70" oninput="updateCorrLab()" />
        </div>
        <div class="ctrl-row">
          <label><span>Leg 2 Prob (<code>p₂</code>)</span><span class="mono" id="clP2Val">70%</span></label>
          <input type="range" id="clP2" min="5" max="95" step="1" value="70" oninput="updateCorrLab()" />
        </div>
        <div class="ctrl-row">
          <label><span>Latent Correlation (<code>&rho;</code>)</span><span class="mono" id="clRhoVal">+0.30</span></label>
          <input type="range" id="clRho" min="-85" max="95" step="1" value="30" oninput="updateCorrLab()" />
        </div>
        <div class="ctrl-row" id="clP3Wrap" style="opacity:0.42">
          <label><span>Leg 3 Prob (<code>p₃</code>)</span><span class="mono" id="clP3Val">60% (off)</span></label>
          <input type="range" id="clP3" min="5" max="95" step="1" value="60" disabled oninput="updateCorrLab()" />
        </div>
      </div>
      <div class="corr-out">
        <div>
          <div class="copula-canvas-wrap">
            <canvas id="copulaCanvas" width="380" height="310"></canvas>
          </div>
          <div class="exp-legend" style="margin-top:6px">
            <span><span class="sw hm-ab"></span>Both Win</span>
            <span><span class="sw hm-a"></span>Leg 1 only</span>
            <span><span class="sw hm-b"></span>Leg 2 only</span>
            <span><span class="sw hm-0"></span>Neither</span>
          </div>
          <p class="muted" id="clCloudNote" style="font-size:11.8px;margin:5px 0 0">400 deterministic Gaussian copula scenarios (1&sigma; &amp; 2&sigma; tilt ellipses + live win fences).</p>
        </div>
        <div>
          <div class="tbl-wrap" style="margin:0">
            <table>
              <tbody>
                <tr><td>Fr&eacute;chet Range (<code>max</code> &ndash; <code>min</code>)</td><td class="num" id="clBounds">40.0&cent; &ndash; 70.0&cent;</td></tr>
                <tr><td>Naive Independent (<code>&prod; p_i</code>)</td><td class="num" id="clNaive">49.0&cent;</td></tr>
                <tr><td>Linear Interpolation Guess</td><td class="num muted" id="clLinear">55.3&cent;</td></tr>
                <tr class="hl"><td>Exact Gaussian Copula (<code>C_&rho;</code>)</td><td class="num pos" id="clFair">52.8&cent;</td></tr>
                <tr><td>Correlation Lift vs. Naive</td><td class="num" id="clLift">+3.8&cent;</td></tr>
                <tr><td>Implied Binary Correlation (<code>&rho;_bin</code>)</td><td class="num" id="clPhi">+0.18</td></tr>
              </tbody>
            </table>
          </div>
          <div class="corr-bar-track" title="Feasible Fréchet range (shaded), Naive marker (gray), Copula Fair Value marker (green)">
            <div class="corr-bar-feas" id="clBarFeas"></div>
            <div class="corr-pin" id="clPinNaive" style="background:#64748b"></div>
            <div class="corr-pin" id="clPinFair" style="background:#3a8f5e;width:4px"></div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-bottom:10px">
            <span>0&cent;</span><span>Gray=Naive &middot; Green=Copula &middot; Shaded=Bounds</span><span>100&cent;</span>
          </div>
          <div style="font-size:12.5px;font-weight:600;margin-bottom:6px" id="clMatTitle">2&times;2 Joint Outcome Probabilities</div>
          <div class="corr-mat" id="clMat"></div>
          <p class="muted" id="clHint" style="font-size:12px;margin:8px 0 0"></p>
        </div>
      </div>
    </div>

    <h2 data-toc="Data &amp; Combinatorics">5. Datasets, 5m-Bar Combinatorics &amp; Dependency Regimes</h2>
    <ul>
      <li><strong>Historical 5m Archive (<code>24.12M</code> bars, Jan–Dec 2026):</strong> Streamed in batches to extract each leg's pre-live price (<code>6h–48h</code> before resolution) and terminal binary settlement (<code>y &isin; {{0, 1}}</code>) &rarr; <strong>31,156 clean legs</strong> across <strong>3,628 unique <code>match_key</code> games</strong> (Soccer <code>18,883</code>, NBA <code>9,040</code>, NFL <code>3,233</code>).</li>
      <li><strong>Live Polymarket RFQ &amp; CLOB Capture:</strong> <code>99.7%</code> Sports catalog / <code>99.98%</code> Sports executed trades (Soccer <code>60.8%</code>, NBA <code>11.7%</code>, Mixed <code>10.2%</code>, Esports <code>9.4%</code>, Tennis <code>4.3%</code>); executed legs concentrated in <code>ML</code> (<code>62.6%</code>), <code>Total</code> (<code>18.3%</code>), <code>Spread</code> (<code>6.8%</code>), <code>BTTS</code> (<code>4.8%</code>), <code>Team Total</code> (<code>2.7%</code>), and <code>1st Half</code> (<code>1.6%</code>), with <code>n = 410</code> clean pre-game same-game trades used for live benchmark validation.</li>
      <li><strong>Three dependency regimes:</strong> (a) Exact logical bounds (mutual exclusion, subset, cover), (b) Continuous/discrete latent-score same-game dependence, and (c) Cross-game independence.</li>
    </ul>

    <h3>Combinatorial Parlay Generation on Historical 5m Bars</h3>
    <p>Because historical 5-minute CLOB bars record <em>individual</em> markets rather than pre-packaged parlays, synthetic 2-leg and 3-leg combos are generated combinatorially to calibrate empirical baselines (<code>M1</code>, <code>M8</code>) and stress-test out-of-sample accuracy:</p>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Combinatorial Dataset</th><th>Construction Rule (<code>itertools.combinations</code>)</th><th>Chronological Split &amp; Volume</th><th>Purpose</th></tr></thead>
        <tbody>
          <tr><td><strong>Same-Game Pairs (Calibration &amp; Holdout)</strong></td><td>Within each <code>match_key</code>, sample &le;10 legs &rarr; enumerate <code>C(k, 2)</code> pairs, drop exact <code>P=0</code> contradictions (<code>neg_risk_market_id</code> / polytope), cap at <strong>12 pairs/game</strong> so large soccer slates never dominate</td><td><code>TRAIN</code> Jan–Nov 14: <strong>32,155 pairs</strong> (3,105 games)<br/><code>HOLD</code> Nov 15–Dec 9: <strong>4,222 pairs</strong> (363 games)</td><td>Calibrates <code>M1</code> copula &amp; <code>M8</code> residual ML strictly on <code>TRAIN</code>; scores <code>M7</code> (0-train) &amp; all models out-of-sample on <code>HOLD</code></td></tr>
          <tr><td><strong>Correlated 2L &amp; 3L Test Combos</strong></td><td>Within each <code>match_key</code>, sample &le;8 legs &rarr; generate valid non-contradiction <code>C(k, 2)</code> pairs (&le;8/game) and <code>C(k, 3)</code> triples (&le;4/game); realized outcome <code>Y_combo = &prod; y_i</code></td><td><code>TEST</code> Oct 1–Dec 9: <strong>11,261 correlated combos</strong> (2-leg &amp; 3-leg)</td><td>Measures economic P&amp;L bleed of naive multiplication (<code>&minus;$20,771</code>) vs. <code>M7</code> (<code>+$38,649</code>)</td></tr>
          <tr><td><strong>Uncorrelated 2L &amp; 3L Control Set</strong></td><td>Randomly pair 2 or 3 legs from <em>different</em> <code>match_key</code>s resolving on the exact same UTC calendar day</td><td><code>TEST</code> Oct 1–Dec 9: <strong>1,626 uncorrelated combos</strong></td><td>Sanity-checks that pricing preserves independent profits identically (<code>+$2,348</code>) without distorting cross-game flow</td></tr>
        </tbody>
      </table>
    </div>

    <h2 data-toc="Models">6. Candidate Models Evaluated</h2>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Model</th><th>Mechanism</th><th>Expected Advantage Over Naive</th><th>Key Limitation</th></tr></thead>
        <tbody>
          <tr><td><strong>M0. Naive</strong></td><td><code>&prod; p_i</code> (<code>&rho; = 0</code>)</td><td>Baseline — fast and unbiased on unrelated games</td><td>Bleeds 5–13&cent; on same-game parlays</td></tr>
          <tr><td><strong>M1. Empirical Copula</strong></td><td>2D Gaussian copula using pair-type <code>&rho;</code> fit on Jan–Aug outcomes</td><td>Corrects average correlation on seen soccer/NBA/NFL buckets</td><td>Fails on unseen sports (Esports), split <code>event_id</code>s, and rare line combos</td></tr>
          <tr><td><strong>M8. Residual LGBM (ML)</strong></td><td>LightGBM predicting residual correlation shift over <code>M7</code> from leg/price features</td><td>Can learn non-linear interactions across lines, favorites, and pair types</td><td>Overfits early 5m single-leg calibration drift; degrades 2&times; live</td></tr>
          <tr class="hl"><td><strong>M7. 4D Latent-Score Physics</strong></td><td>Exact score polytope + causal 4D Dixon-Coles (Soccer) + BO3 map sim (Esports) + Probit (NBA/NFL)</td><td>Zero historical training; exact negation; works on unseen leagues &amp; Esports out-of-the-box</td><td>Sensitive to stale/noisy sibling books; does not cover corners/player props</td></tr>
        </tbody>
      </table>
    </div>

    <h2 data-toc="Performance &amp; ML Trap">7. Model Performance, Calibration &amp; The Offline ML Trap</h2>
    <p>Evaluating all four models on BOTH the sealed historical holdout (<code>n = 4,222</code> settled pairs) and real live Polymarket clearing prices (<code>n = 410</code> clean pre-game same-game trades) exposed a critical modeling lesson:</p>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr><th>Model</th><th class="num">Holdout Brier</th><th class="num">Holdout LogLoss</th><th class="num">Live All (n=410)</th><th class="num">Live Soccer (n=360)</th><th class="num">Live Esports BO3 (n=35)</th><th class="num">Rescued Split (n=274)</th></tr>
        </thead>
        <tbody>
          <tr><td>M0. Naive (<code>&prod; p_i</code>)</td><td class="num">0.19166</td><td class="num">0.5909</td><td class="num neg">5.68&cent;</td><td class="num neg">5.74&cent;</td><td class="num neg">6.24&cent;</td><td class="num">3.48&cent;</td></tr>
          <tr><td>M1. Empirical Copula</td><td class="num">0.18227</td><td class="num">0.5446</td><td class="num">3.09&cent;</td><td class="num">2.79&cent;</td><td class="num neg">6.24&cent;</td><td class="num">3.48&cent;</td></tr>
          <tr><td>M8. Residual LGBM (ML)</td><td class="num pos">0.18144</td><td class="num pos">0.5419</td><td class="num neg">3.50&cent;</td><td class="num">3.14&cent;</td><td class="num neg">6.13&cent;</td><td class="num">3.23&cent;</td></tr>
          <tr class="hl"><td>M7. 4D Physics (0-train)</td><td class="num">0.18290</td><td class="num">0.5472</td><td class="num pos">1.75&cent;</td><td class="num pos">1.48&cent;</td><td class="num pos">3.58&cent;</td><td class="num pos">1.78&cent;</td></tr>
        </tbody>
      </table>
    </div>
    <p><strong>Why did <code>M8</code> (LGBM) win offline Log-Loss yet lose 2&times; worse live?</strong> Early <code>6h–48h</code> historical 5m books show strong regression-to-the-mean bias (<code>+6.9&cent;</code> on longshots, <code>&minus;9.0&cent;</code> on favorites). Gradient-boosted trees exploited that single-leg miscalibration by distorting correlation <code>&rho;</code> to beat offline Log-Loss — which backfired on sharp, liquid live books:</p>
    {_img_fig(d1[1], "Single-leg calibration audit across 31,156 historical pre-live legs — revealing the early-book drift that fooled offline ML.", "Single-leg calibration and early bias")}

    <h2 data-toc="M7 Deep Dive &amp; Risks">8. Best Model Deep Dive (<code>M7</code>): Intuition, Risks, Tail Risk &amp; Generalization</h2>
    <p><code>M7</code> prices any combo in three causal tiers in under <code>1 ms</code>: (1) <strong>Exact Logical Polytope</strong> over <code>(H1, A1, H2, A2)</code> goals (<code>P=0</code> contradiction, <code>min</code> subset, <code>p₁+p₂&minus;1</code> cover), (2) <strong>Causal Latent Physics</strong> (fitting soccer 4D Dixon-Coles <code>(&lambda;_H, &lambda;_A, &alpha;_1H)</code> from live sibling CLOB books, BO3 Beta-Binomial map combinatorics for Esports, correlated Probit for NBA/NFL), and (3) <strong>Safe Fallback + Guard</strong> (independent multiplication cross-game; reject unmodeled corners/player props).</p>

    <!-- Interactive Editorial 5x5 Scoreline Explorer -->
    <div class="explorer-box">
      <div style="font-weight:700;font-size:14.5px;margin-bottom:6px">Interactive 5&times;5 Scoreline Explorer (How <code>M7</code> Computes Joint Probability)</div>
      <div class="mini-tabs" id="expTabs" style="margin-bottom:4px"></div>
      <div class="exp-layout">
        <div>
          <div id="expGrid"></div>
          <div class="exp-legend">
            <span><span class="sw hm-ab"></span>Both Win (A &cap; B)</span>
            <span><span class="sw hm-a"></span>Leg A only</span>
            <span><span class="sw hm-b"></span>Leg B only</span>
            <span><span class="sw hm-0"></span>Neither</span>
          </div>
          <p class="muted" style="font-size:11.5px;margin:6px 0 0">5&times;5 visual slice shows main goal mass; full M7 integrates an 8&times;8 Dixon-Coles grid.</p>
        </div>
        <div>
          <div id="expMatch" style="font-weight:700;font-size:14px;margin-bottom:6px"></div>
          <div class="tbl-wrap" style="margin:0 0 10px">
            <table>
              <tbody>
                <tr><td>Leg A</td><td id="expLegA"></td><td class="num" id="expPA"></td></tr>
                <tr><td>Leg B</td><td id="expLegB"></td><td class="num" id="expPB"></td></tr>
                <tr><td>Naive (<code>p₁ &times; p₂</code>)</td><td>Assumes &rho; = 0</td><td class="num neg" id="expNaive"></td></tr>
                <tr class="hl"><td>M7 4D Physics</td><td>Dixon-Coles 4D (full 8&times;8 grid)</td><td class="num pos" id="expM7"></td></tr>
                <tr><td>Actual Market</td><td>Real clearing price</td><td class="num" id="expMkt"></td></tr>
              </tbody>
            </table>
          </div>
          <p id="expNote" class="muted" style="font-size:13px;margin:0"></p>
        </div>
      </div>
    </div>

    {_img_fig(fig_grid, "Side-by-side comparison of opposite-sign dependence on the exact same (Home, Away) goal grid: BTTS Yes + Over 2.5 (+12.1¢ lift) vs. BTTS No + Over 2.5 (−13.7¢ drop).", "Soccer 5x5 goal score heatmap")}

    <h3>Risks of <code>M7</code> &amp; Tail-Risk (<code>p99</code>) Trade-Off</h3>
    <p>Evaluating unseen live 2-leg same-game trades from the paper desk (<code>n = 159</code> clean accepted trades) highlights an important distinction between <strong>body accuracy</strong> and <strong>extreme tail risk</strong>:</p>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Model (Unseen Live Same-Game, n=159)</th><th class="num">MAE</th><th class="num">p50</th><th class="num">p90</th><th class="num">p95</th><th class="num">p99</th><th class="num">Max</th></tr></thead>
        <tbody>
          <tr><td>Naive (<code>&rho; = 0</code>)</td><td class="num neg">5.67&cent;</td><td class="num">2.82&cent;</td><td class="num neg">13.67&cent;</td><td class="num neg">14.06&cent;</td><td class="num">18.17&cent;</td><td class="num">22.86&cent;</td></tr>
          <tr class="hl"><td>M7 4D Physics (Default)</td><td class="num pos">1.86&cent;</td><td class="num pos">0.98&cent;</td><td class="num pos">3.17&cent;</td><td class="num pos">6.77&cent;</td><td class="num">19.13&cent;</td><td class="num">25.75&cent;</td></tr>
          <tr><td>M7 Shock (<code>&rho; &minus; 0.15</code>)</td><td class="num">2.78&cent;</td><td class="num">1.83&cent;</td><td class="num">5.00&cent;</td><td class="num">7.77&cent;</td><td class="num">19.34&cent;</td><td class="num">23.87&cent;</td></tr>
          <tr><td>M7 Shock (<code>&rho; + 0.15</code>)</td><td class="num">2.85&cent;</td><td class="num">1.82&cent;</td><td class="num">5.47&cent;</td><td class="num">6.28&cent;</td><td class="num">18.66&cent;</td><td class="num">27.56&cent;</td></tr>
        </tbody>
      </table>
    </div>
    <ul>
      <li><strong>Model risks:</strong> (1) <em>Calibration garbage-in:</em> if a sibling CLOB book is wide or stale due to a lagging <code>is_live</code> flag, inverted <code>(&lambda;_H, &lambda;_A)</code> can overshoot. (2) <em>Structural misspecification:</em> red cards, overtime/penalties, or CS2 map-pool asymmetry depart from stationary Poisson/Beta-Binomial assumptions. (3) <em>Out-of-grid props:</em> corners and player props live outside <code>(H, A)</code> goals and must be explicitly rejected.</li>
      <li><strong>Can a "worse-average" model reduce <code>p99.9</code> tail risk?</strong> Yes. Notice <code>M7</code> cuts <code>p90</code> error by <code>&minus;77%</code> (<code>13.67&cent; &rarr; 3.17&cent;</code>), yet its <code>max</code> tail (<code>25.75&cent;</code> on an esports BO3 outlier) is slightly wider than Naive's (<code>22.86&cent;</code>). Blending a regularized shrinkage prior (e.g. <code>0.80 &times; M7 + 0.20 &times; Naive</code> when sibling spreads are wide, or capping implied <code>|&rho;| &le; 0.80</code> outside exact polytope bounds) sacrifices ~0.4&cent; median accuracy in exchange for tighter <code>p99.9</code> tail protection — complemented by the <code>+1.2&cent;</code> correlation charge and <code>&ge;4&cent;/3m</code> jump toxicity guard.</li>
    </ul>

    <h3>Generalization to Crypto, Macro &amp; Traditional Finance Combos</h3>
    <p>The 3-tier architecture transfers cleanly beyond sports — only the Tier-2 latent process changes:</p>
    <ul>
      <li><strong>Tier 1 (Exact Logical Polytope) transfers 1:1 untouched:</strong> Threshold ladders (<code>BTC &gt; $120k &sube; BTC &gt; $100k &rarr; exact min(p₁, p₂)</code>), range covers, and mutually exclusive buckets (e.g. Fed rate hike/hold/cut via <code>neg_risk_market_id &rarr; 0.0</code>) obey identical probability laws.</li>
      <li><strong>Tier 2 for Crypto Combos:</strong> Replace <code>(H, A)</code> goals with a correlated <strong>Jump-Diffusion / Student-t Copula</strong> (<code>&nu; &approx; 4–6</code> degrees of freedom to capture crash tail dependence across BTC, ETH, and SOL), calibrated causally from live single-leg option/CLOB implied probabilities rather than static history.</li>
      <li><strong>Tier 2 for Macro / Equities / Politics:</strong> Map binary markets onto a low-dimensional <strong>latent Gaussian or t-factor model</strong> (e.g. CPI surprise, Fed Funds path, S&amp;P 500 drawdown, or regional election swing states) where correlated risk is priced causally from live marginal books plus regularized cross-asset correlation priors.</li>
    </ul>

    <h2 data-toc="Validation Plots">9. Full Historical &amp; Live Validation Evidence</h2>
    <p>Out-of-sample Oct–Dec historical test combos demonstrate the economic impact directly: the naive baseline earns <code>+$2,348</code> on uncorrelated combos while losing <strong>&minus;$20,771</strong> on correlated same-game combos. <code>M7</code> preserves uncorrelated profit identically and flips correlated P&amp;L to <strong>+$38,649</strong>.</p>
    {_img_fig(d1[2], "Out-of-sample Oct–Dec test set: naive multiplication (+2.5¢ margin) wins on uncorrelated combos and bleeds steadily on correlated same-game combos.", "Dumb baseline uncorrelated vs correlated PnL")}
    {_img_fig(d1[3], "Exact same Oct–Dec test set priced by M7 4D Physics: uncorrelated unchanged (+$2,348), correlated flipped from −$20,771 to +$38,649.", "M7 vs Dumb Baseline on Oct-Dec test set")}
    {_img_fig(d1[5], "Sealed holdout (Nov 15 – Dec 9) pure correlation lift: realized lift vs. empirical copula baseline vs. M7 4D Physics.", "Sealed holdout pure correlation lift")}
    {_img_fig(d1[6], "Live Polymarket validation (n = 410 clean same-game trades): predicted fair price vs. real clearing price snapping onto the 45° diagonal under M7 (1.75¢ MAE).", "Live Polymarket 3-way scatter")}
    {_img_fig(d1[7], "Live market pricing MAE by pair type. Notice corners+total remains flat (~2.6¢), motivating the unmodeled same-game guard.", "Live market accuracy by pair type")}

    <details>
      <summary>Inspect Sample Real Live Same-Game Trades Side-by-Side</summary>
      <div class="tbl-wrap" style="margin:0">
        <table>
          <thead><tr><th>Sport</th><th>Pair</th><th>Match (Abbreviated)</th><th class="num">Naive</th><th class="num">Emp Copula</th><th class="num">M7</th><th class="num">Market</th></tr></thead>
          <tbody>
            <tr><td>Soccer</td><td><code>btts+total</code></td><td>PSV vs. Atlético [Yes + Over]</td><td class="num">0.436</td><td class="num">0.551</td><td class="num pos">0.558</td><td class="num">0.557</td></tr>
            <tr><td>Soccer</td><td><code>btts+total</code></td><td>Freiburg vs. Panathinaikos [No + Over]</td><td class="num">0.242</td><td class="num">0.112</td><td class="num pos">0.105</td><td class="num">0.109</td></tr>
            <tr><td>Soccer</td><td><code>btts+total</code></td><td>FC Thun vs. KAA Gent [No + Over]</td><td class="num">0.237</td><td class="num">0.109</td><td class="num pos">0.099</td><td class="num">0.100</td></tr>
            <tr><td>Soccer</td><td><code>btts+total</code></td><td>Liverpool vs. FC Porto [Yes + Over]</td><td class="num">0.384</td><td class="num">0.506</td><td class="num pos">0.508</td><td class="num">0.512</td></tr>
            <tr><td>Soccer</td><td><code>spread+total</code></td><td>Real Betis (+1.5) + Over 1.5</td><td class="num">0.665</td><td class="num">0.665</td><td class="num pos">0.631</td><td class="num">0.647</td></tr>
            <tr><td>Soccer</td><td><code>corners+total</code></td><td>Betis vs. Como (unmodeled &rarr; guarded)</td><td class="num">0.539</td><td class="num">0.539</td><td class="num">0.539</td><td class="num">0.562</td></tr>
            <tr><td>Esports</td><td><code>bo3_maps+ml</code></td><td>CS2: G2 vs. NIP [Win + Over 2.5]</td><td class="num">0.265</td><td class="num">0.265</td><td class="num pos">0.253</td><td class="num">0.269</td></tr>
            <tr><td>Esports</td><td><code>bo3_maps+ml</code></td><td>CS2: FURIA vs. Spirit [FURIA + O2.5]</td><td class="num">0.242</td><td class="num">0.242</td><td class="num">0.239</td><td class="num">0.260</td></tr>
          </tbody>
        </table>
      </div>
    </details>

    <h2 data-toc="Competing Makers">10. Market Overview: Competing Makers &amp; Spreads</h2>
    <p>Live quote probes and 49.4h clearing data (<code>n = 7,143</code> tight pre-live fills; <code>n = 8,821</code> up to 25&cent; leg spread) reveal tight competition on uncorrelated sports (<strong>+0.25&cent;–0.30&cent;</strong> median clearing spread; probes as tight as <code>&minus;0.03&cent;..+0.20&cent;</code>). Quoting edge concentrates where dependence modeling is required: same-game combos clear at <strong>+0.70&cent;–1.02&cent;</strong> median over <code>M7</code> (mean <code>+2.48&cent;</code>), mixed Sports+Geopolitics at <code>+2.0–5.2&cent;</code>, and pure Geopolitics at <code>+4.8–7.0&cent;</code>.</p>
    {_img_fig(fig_comp, "Competing MM clearing prices vs. naive multiplication across 284 live quotes/trades. Gray cross-event dots hug y=x; green same-event dots break sharply off the line.", "Competing MM quotes vs naive")}

    <div class="pager">
      <button onclick="openTab('infra')">&larr; Infra &amp; API</button>
      <span class="muted">4 / 7</span>
      <button onclick="openTab('risk')">Next: Quoting &amp; Risk &rarr;</button>
    </div>
  </section>

  <!-- ==================== 5. QUOTING & RISK ($50k) ==================== -->
  <section class="panel" id="tab-risk" role="tabpanel">
    <h1>Quoting, Risk &amp; Capital Scaling ($50k Bankroll)</h1>
    <p class="lead">
      Converting a fair probability into a safe quote requires charging for leg liquidity, correlation uncertainty,
      and portfolio load — grounding every parameter in empirical market data, setting pre-run expectations before backtesting,
      and understanding where returns saturate as capital scales from <code>$10k</code> to <code>$500k</code>.
    </p>

    <div class="note">
      <p><strong>Engine Scope Note:</strong> Historical Replay and the Live Paper Desk run <code>StrategyTracker</code> (<code>paper_desk.py</code> — the 5-term waterfall and hard caps documented below). The full production <code>QuoteEngine + RiskManager</code> (<code>quoter.py</code> / <code>limits.py</code>) extends this to 8 pricing terms, Monte Carlo VaR99, and a daily stop-loss.</p>
    </div>

    <h2 class="first" data-toc="Pricing Waterfall">1. Pricing Waterfall &amp; Utilization Widening</h2>
    <p>Every accepted quote starts from <code>M7</code> fair value and layers five explicit adjustments (added for taker <code>BUY</code>, subtracted for taker <code>SELL</code>; BUY capped at <code>0.909</code>, SELL floored at <code>0.01</code>):</p>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Term</th><th>Rule / Formula</th><th>Empirical Basis</th><th>Concrete Example (Soccer 2-Leg)</th></tr></thead>
        <tbody>
          <tr><td><strong>1. Base Edge</strong></td><td class="mono">+1.50&cent;</td><td>Conservative knee on $50k replay (min DD <code>&minus;$1,889</code>); beats winner's curse</td><td>Fair <code>13.7&cent;</code> &rarr; <code>&minus;1.5&cent;</code></td></tr>
          <tr><td><strong>2. Liquidity Charge</strong></td><td class="mono">0.25 &times; mean(leg spreads)</td><td>~0.5&times; first-order CLOB crossing cost (median leg spread <code>1.0&cent;</code> &rarr; <code>0.25&cent;</code>)</td><td>Mean leg spread <code>3.0&cent;</code> &rarr; <code>&minus;0.75&cent;</code></td></tr>
          <tr><td><strong>3. Same-Game Corr</strong></td><td class="mono">+1.20&cent; (if same match)</td><td>Covers <code>M7</code> live residual error (p50 <code>0.98&cent;</code>, MAE <code>1.75&cent;</code>) &amp; venue SG premium</td><td>Same soccer match &rarr; <code>&minus;1.20&cent;</code></td></tr>
          <tr><td><strong>4. Util Widening</strong></td><td class="mono">+2.5&cent; &times; max(0, u &minus; 0.25)</td><td>Ramps linearly above 25% of $25k cap (<code>$6.25k</code>) to throttle peak load</td><td>At <code>u = 94%</code> &rarr; <code>&minus;1.72&cent;</code></td></tr>
          <tr><td><strong>5. Directional Skew</strong></td><td class="mono">up to +3.0&cent; (same side)</td><td>Discourages stacking identical exposure on an already-held leg; <code>0&cent;</code> if hedging</td><td>Flat leg &rarr; <code>0.0&cent;</code> (Final: <code>8.6&cent;</code>)</td></tr>
        </tbody>
      </table>
    </div>
    {_img_fig(fig_quote, "Left: Real live SELL quote breakdown from rfq_decisions (naive 16.7¢ → M7 13.7¢ → 5-term waterfall → quote 8.6¢). Right: Exact utilization widening schedule as locked collateral approaches the $25k ceiling.", "Quoting waterfall and utilization widening")}

    <details>
      <summary>Inspect Sample Logged Per-Quote Explanations (From Causal Replay)</summary>
      <pre style="margin:0">[SAME-GAME | BUY] [dc_4d]   fair=0.558 (rho=0.77) + base=1.5c + liq=0.3c + corr=1.2c + widen=0.0c + skew=0.0c -> quote=0.588 (30sh, edge=$0.88)
[SAME-GAME | BUY] [bo3_sim] fair=0.253 (rho=0.08) + base=1.5c + liq=0.2c + corr=1.2c + widen=0.0c + skew=0.0c -> quote=0.282 (7sh,  edge=$0.21)
[SKEWED    | BUY] [indep]   fair=0.023 (rho=0.00) + base=1.5c + liq=0.3c + corr=0.0c + widen=0.0c + skew=0.1c -> quote=0.042 (191sh, edge=$3.51)
[SKEWED    | BUY] [indep]   fair=0.165 (rho=0.00) + base=1.5c + liq=0.3c + corr=0.0c + widen=0.0c + skew=0.4c -> quote=0.186 (12sh, edge=$0.25)</pre>
    </details>

    <h2 data-toc="Parameter Derivation">2. Empirical Parameter Derivation (No Magic Numbers)</h2>
    <p>Every quoting constant is anchored directly to audited live book spreads, competing maker clearing prices (<code>n = 7,143</code> tight / <code>8,821</code> broad pre-live fills), and <code>M7</code> residual errors:</p>
    <ul>
      <li><strong>Why <code>+1.5&cent;</code> base edge?</strong> Competing makers clear at median <code>+0.25&cent;–0.30&cent;</code> on cross-game and <code>+0.70&cent;–1.02&cent;</code> on same-game combos. Sweeping base edge from <code>0.50&cent;</code> to <code>2.00&cent;</code> on the $50k replay proves that dropping flat to <code>0.50&cent;</code> causes same-game adverse selection (<code>&minus;$139</code>), while <code>1.50&cent;</code> hits the minimum-drawdown knee (<code>&minus;$1,889</code> DD) with zero cap clipping. Splitting asymmetrically (<code>+0.75&cent;</code> cross-game / <code>+1.50&cent;</code> same-game) lifts fills <code>+22%</code> (<code>348 &rarr; 426</code>) and Realized P&amp;L to <strong>+$7,315</strong>.</li>
      <li><strong>Why <code>0.25 &times; mean(leg spreads)</code>?</strong> Across <code>65,579</code> valid leg snapshots, median spread is <code>1.0&cent;</code> (p90 <code>2.5&cent;</code>). Full first-order CLOB-crossing cost (<code>&sum; |&part;P/&part;p_i| &times; 0.5 s_i</code>) has median <code>0.58&cent;</code>; charging <code>0.25 &times; mean(s)</code> (median <code>0.25&cent;–0.38&cent;</code>) prices ~half of instantaneous crossing cost since combos are warehoused to settlement rather than legged out immediately.</li>
      <li><strong>Why <code>+1.2&cent;</code> same-game buffer?</strong> Matches <code>M7</code>'s live p50 residual error (<code>0.98&cent;</code>) and combines with base edge (<code>2.7&cent;</code>) to clear <code>1.75&cent;</code> MAE. Replay ablation across <code>0.0&cent;–2.5&cent;</code> confirms <code>+1.2&cent;</code> maximizes total Expected Edge (<code>$2,157</code>); halving it to <code>0.6&cent;</code> cuts same-game P&amp;L in half (<code>+$353 &rarr; +$173</code>).</li>
      <li><strong>Live bottleneck caught on <code>0.15</code> pending weight:</strong> Designed for replay's <code>~7%</code> fill rate, <code>0.15</code> applied to live browsing traffic (<code>~205 req/s &times; 25 s</code> &approx; <code>$108k–$115k</code> raw pending) creates <code>$16.3k–$17.3k</code> of phantom reserve, pinning live <code>u</code> at <code>95%–97%</code> and adding <code>+1.42&cent;–1.79&cent;</code> unnecessary widening on <code>~95%</code> of live quotes. A live counterfactual on <code>2,177</code> quoted venue trades shows reducing pending weight to <code>0.015</code> lifts fills <strong>+67%</strong> (<code>110 &rarr; 184</code>) immediately.</li>
    </ul>
    {_img_fig(fig_param_sens, "Left: $50k replay sensitivity across flat base edges (0.50¢–2.00¢) and asymmetric 0.75¢/1.50¢ pricing. Right: Live paper counterfactual (n = 2,177 quoted trades) showing fills and expected edge gained by fixing the 0.15 phantom pending-reserve weight.", "Empirical parameter sensitivity and pending weight counterfactual")}

    <h2 data-toc="Exposure &amp; EV Allocation">3. How Existing Exposure Impacts Quoting &amp; EV-Aware Allocation</h2>
    <p>Existing inventory affects new quotes through <strong>two distinct mechanisms</strong> (one on price, one on size):</p>
    <ul>
      <li><strong>Pricing impact (Same-Leg Directional Skew):</strong> Holding <code>$750</code> of <code>BUY</code> exposure on <code>Liverpool ML</code> (<code>50%</code> of the <code>$1,500</code> leg cap) adds <code>0.50 &times; 3.0&cent; = +1.5&cent;</code> skew to any new <code>BUY</code> combo containing <code>Liverpool ML</code>, discouraging stacking identical risk while adding <code>0.0&cent;</code> to offsetting <code>SELL</code> quotes that reduce exposure.</li>
      <li><strong>Sizing impact (Same-Match <code>match_key</code> Cap):</strong> Holding <code>$2,400</code> across open combos on <code>slug:epl-liv-ars</code> leaves only <code>$600</code> under the <code>$3,000</code> match cap. Any new combo touching that match — even on a <em>different</em> leg such as <code>Over 2.5</code> or <code>BTTS</code> — is automatically sized down to <code>&le; $600</code> collateral (or rejected if <code>&lt; 5</code> shares). <em>Note:</em> Current <code>StrategyTracker</code> applies price skew at the leg level and caps match risk via size; extending directional skew to the <code>match_key</code> level is a direct upgrade.</li>
    </ul>

    <div class="note">
      <p><strong>Design Critique — Why Flat Utilization Widening Should Become EV-Aware:</strong> In the current formula, <code>+2.5&cent; &times; (u &minus; 0.25)</code> taxes a clean independent combo identically to a noisy same-game combo — hitting <code>80.4%</code> of replay quotes and <code>~95%</code> of live quotes (<code>98%</code> in recent busy hours). Yet replay data proves <strong>cross-game independent combos</strong> deliver higher risk-adjusted quality (<code>EV / &sigma; = 0.39</code> vs. <code>0.33</code> for same-game, zero correlation-model error, and <code>1/&radic;N</code> diversification across matches). An elegant next-generation rule replaces flat widening with a <strong>shadow price of capital + model-variance charge</strong>:</p>
      <p class="mono" style="margin:6px 0">m* = base_type + &lambda;(u_exec)&middot;T_settle + &gamma;&middot;&sigma;&sup2;_model(combo), &nbsp;&nbsp; size* &prop; EV / (&sigma;&sup2;_fill + cov(fill, book))</p>
      <p>Clean independent combos stay sharp (<code>+0.75&cent;</code>) until executed utilization exceeds <code>50%</code>, while uncertain correlated combos widen and shrink first — lifting replay Realized P&amp;L from <code>+$4,986 &rarr; +$7,315</code> (caveat: setting widening to <code>0&cent;</code> everywhere at thin spreads saturates a small $50k bankroll early with low-margin flow).</p>
    </div>

    <h2 data-toc="$10k–$500k Saturation">4. Capital Scaling &amp; Returns Saturation (<code>$10k &rarr; $500k</code>)</h2>
    <p><em>Core question: What capital is optimal, and if <code>$500k</code> is available, can it be utilized efficiently?</em> Sweeping initial bankroll from <code>$10k</code> to <code>$500k</code> (with proportional <code>50%</code> portfolio, <code>6%</code> match, and <code>3%</code> single-trade caps) across the 49.4-hour live capture reveals an explicit saturation curve:</p>
    {_img_fig(fig_cap_sat, "Left: Expected daily profit ($/day) across bankrolls $10k–$500k under current 14k book coverage (+1.5¢ flat vs. +0.5¢ cross-game). Right: Peak executed capital utilization (%) and daily ROI compression (% / day).", "Capital scaling and returns saturation curve")}

    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Bankroll <code>B</code></th><th class="num">Peak Exec (+1.5&cent;)</th><th class="num">Util (%B)</th><th class="num">Exp Edge / Day</th><th class="num">Daily ROI</th><th class="num">Tighter (+0.5&cent; CG) Util</th><th class="num">Tighter Exp / Day</th></tr></thead>
        <tbody>
          <tr><td>$10,000</td><td class="num">$5,000</td><td class="num">50.0%</td><td class="num">$806/d</td><td class="num pos">8.06%</td><td class="num">50.0%</td><td class="num">$624/d</td></tr>
          <tr><td>$25,000</td><td class="num">$12,499</td><td class="num">50.0%</td><td class="num">$1,556/d</td><td class="num pos">6.23%</td><td class="num">50.0%</td><td class="num">$1,280/d</td></tr>
          <tr class="hl"><td>$50,000 (Current)</td><td class="num">$22,398</td><td class="num">44.8%</td><td class="num">$2,154/d</td><td class="num pos">4.31%</td><td class="num">50.0%</td><td class="num">$2,136/d</td></tr>
          <tr class="hl"><td>$100,000 (Sweet Spot)</td><td class="num">$37,610</td><td class="num">37.6%</td><td class="num">$2,767/d</td><td class="num">2.77%</td><td class="num">49.7%</td><td class="num">$3,047/d</td></tr>
          <tr><td>$250,000</td><td class="num">$71,355</td><td class="num">28.5%</td><td class="num">$3,774/d</td><td class="num">1.51%</td><td class="num">42.0%</td><td class="num">$4,384/d</td></tr>
          <tr><td>$500,000</td><td class="num">$90,277</td><td class="num neg">18.1%</td><td class="num">$4,224/d</td><td class="num">0.85%</td><td class="num">35.0%</td><td class="num">$5,634/d</td></tr>
        </tbody>
      </table>
    </div>
    <ul>
      <li><strong>Under current setup (<code>14k</code> books + <code>+1.5&cent;</code> flat): NO, <code>$500k</code> cannot be deployed efficiently.</strong> Marginal ROI drops below <code>1%/day</code> past <code>$100k</code> and hard-saturates around <code>$150k–$200k</code>. At <code>$500k</code>, <strong>82%–84% of capital sits idle</strong>, and the last <code>$250k</code> earns only <code>+$245–$450/day</code> (<code>0.10%–0.18%/day</code>). Optimal bankroll today is <strong>$50k–$100k</strong>.</li>
      <li><strong>With 3 upgrades (<code>60k</code> full-universe books via YES/NO mirroring + <code>+0.5&cent;–0.75&cent;</code> cross-game spreads + fixed pending weight): YES — saturation shifts to <code>$500k–$900k</code>.</strong> Total Polymarket Combos venue maker collateral is <code>$5.37M/day</code> (<code>$4.43M/day</code> pre-live eligible: <code>94.1%</code> cross-game <code>$4.17M/d</code> vs. <code>5.9%</code> same-game <code>$260k/d</code>). Expanding <code>14k &rarr; 60k</code> books lifts clean eligible flow <code>1.9&times;</code> (<code>$1.51M &rarr; $2.87M/day</code>), and tightening cross-game spreads doubles fill share (<code>7.6% &rarr; ~15%</code>). At <code>12h–24h</code> average sports settlement lockup, steady locked collateral reaches <strong>$216k–$431k</strong> — utilizing a <code>$500k</code> bankroll at <code>43%–50%+</code> (provided single-trade caps scale to <code>$7.5k–$15k</code> to absorb the whale tail, where <code>5.7%</code> of trades represent <code>69.7%</code> of venue collateral).</li>
    </ul>

    <h2 data-toc="Hypothesis vs. Actuals">5. Pre-Run Expectations vs. Backtest vs. Live Paper (Hypothesis Check)</h2>
    <p>Setting quantitative expectations from parameters and market EDA <em>before</em> execution makes replay-to-live deviations immediately actionable:</p>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Metric ($50k Bankroll)</th><th>Pre-Run Hypothesis</th><th>Replay Actual (27.6h)</th><th>Live Paper Actual ({pl['cum_hours']}h)</th><th>Diagnosis of Deviation</th></tr></thead>
        <tbody>
          <tr><td><strong>Quote Rate</strong></td><td>40%–50%</td><td class="num">47.0%</td><td class="num neg">{pl['quote_rate_pct']}%</td><td><code>14k</code> book cap causes <code>50.4%</code> of live rejects (<code>37%</code> of live RFQs)</td></tr>
          <tr><td><strong>Fill Rate</strong></td><td>5%–8% of quoted trades</td><td class="num">6.88%</td><td class="num">5.05% <span class="muted">(2.2% all trades)</span></td><td>Browsing polls (&gt;99% untraded) + phantom widening cut fill share</td></tr>
          <tr><td><strong>Quotes Widened (<code>u&gt;25%</code>)</strong></td><td>30%–50% at peak</td><td class="num">80.4% (+0.54&cent;)</td><td class="num neg">~95% (+1.42&cent;)</td><td><code>0.15 &times; $115k</code> browsing pending pins live <code>u &approx; 95%–97%</code></td></tr>
          <tr><td><strong>Avg Edge / Fill</strong></td><td>2.2&cent;–3.0&cent;/sh ($4–$7)</td><td class="num">2.79&cent;/sh ($6.20)</td><td class="num">3.54&cent;/sh ($3.64)</td><td>Wider live quotes fill smaller, higher-margin tickets</td></tr>
          <tr><td><strong>Peak Exec Locked</strong></td><td>$18k–$25k (36–50%)</td><td class="num">$22.1k <span class="muted">($22.9k eff)</span></td><td class="num">$7.2k <span class="muted">($25.3k eff)</span></td><td>Phantom pending + missing books throttle execution velocity</td></tr>
          <tr><td><strong>Exp (All) vs. Realized</strong></td><td>~$1.5k–$2k/d; Real &isin; Exp &plusmn; 2&sigma;</td><td class="num pos">+$2.2k / +$4.99k</td><td class="num pos">+{_fmt_usd(pl['exp_all_pnl'], signed=False, dec=0)} / {_fmt_usd(pl['realized_pnl'], dec=0)}</td><td>Both beat settled EV once filled; live has 4.9&times; less volume</td></tr>
          <tr><td><strong>Max Drawdown</strong></td><td>&minus;3% to &minus;6%</td><td class="num">&minus;3.78% (&minus;$1.89k)</td><td class="num pos">{pl['max_dd_pct']:.2f}% ({_fmt_usd(pl['max_dd'], dec=0)})</td><td>Strictly inside $50k risk budget in both runs</td></tr>
        </tbody>
      </table>
    </div>

    <h2 data-toc="Hard Caps &amp; Gates">6. Hard Caps &amp; Safety Gates ($50k Bankroll)</h2>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Risk Layer / Gate</th><th class="num">Rule / Hard Cap</th><th>Purpose</th></tr></thead>
        <tbody>
          <tr><td><strong>Data Freshness &amp; Spread</strong></td><td class="num">Book &le;600s (&le;15s live), spread &le;25&cent;</td><td>Rejects stale, missing, one-sided, or crossed books</td></tr>
          <tr><td><strong>Toxicity &amp; Model Guards</strong></td><td class="num">No <code>is_live</code>, jump &lt;4&cent;/3m, no unmodeled SG</td><td>Blocks in-play sniping (Dota 2 cost <code>&minus;$2,654</code>) &amp; corners/props</td></tr>
          <tr><td><strong>Total Portfolio Locked</strong></td><td class="num">$25,000 (50%)</td><td>Exec + weighted pending; $2,000 free-cash floor</td></tr>
          <tr><td><strong>Same-Match (<code>match_key</code>)</strong></td><td class="num">$3,000 (6%)</td><td>Aggregates split <code>event_id</code>s so one game cannot concentrate risk</td></tr>
          <tr><td><strong>Single-Trade / Single-Leg</strong></td><td class="num">$1,500 (3%) each</td><td>Dynamic sizing caps whales (up to $154k coll observed) &amp; triggers leg skew</td></tr>
        </tbody>
      </table>
    </div>

    <div class="pager">
      <button onclick="openTab('model')">&larr; Correlation &amp; Fair Value</button>
      <span class="muted">5 / 7</span>
      <button onclick="openTab('backtest')">Next: Backtesting &rarr;</button>
    </div>
  </section>

  <!-- ==================== 6. BACKTESTING ==================== -->
  <section class="panel" id="tab-backtest" role="tabpanel">
    <h1>Zero-Lookahead Historical Replay</h1>
    <p class="lead">
      Chronological replay of <code>10,767</code> recorded live Polymarket RFQs (<code>9,059</code> real trades + <code>1,708</code> untraded requests)
      over <code>27.6</code> hours on a $50k bankroll, verified against lookahead bias by a strict future-tamper proof.
    </p>

    <div class="note">
      <p><strong>Future-Tamper Causality Proof — PASS:</strong> Overwriting every CLOB snapshot strictly after the midpoint <code>T_cut</code> with garbage (<code>0.99</code>) produced an exact <strong>0.000000 difference</strong> across all <code>1,969</code> pre-cut <code>M7</code> quotes — proving zero future prices leaked backward.</p>
    </div>

    <details data-toc="Causality Proof">
      <summary>What Is the Future-Tamper Causality Proof? (Plain-English Walkthrough &amp; Real Example)</summary>
      <p style="margin-top:4px">Backtests often leak future information accidentally (e.g. via global normalization, unsorted joins, or using end-of-day prices). The <strong>Future-Tamper Test</strong> catches any lookahead bug mechanically:</p>
      <ol>
        <li>Pick the exact midpoint timestamp <code>T_cut = 2026-12-10 11:26:32 UTC</code> (event #5,383 of 10,767).</li>
        <li>Corrupt <em>every</em> CLOB leg snapshot strictly after <code>T_cut</code> to garbage price <code>0.99</code> — destroying <strong>178,270 / 485,196 (36.7%)</strong> snapshots across <code>15,590</code> legs (including soccer calibration legs and trailing jump windows).</li>
        <li>Re-run the entire replay from scratch. If any pre-cut quote changes by even <code>$0.000001</code>, the engine leaked future data.</li>
      </ol>
      <p><strong>Concrete Pre-Cut Example (155 s before <code>T_cut</code>, 46 future snapshots on its legs overwritten to <code>0.99</code>):</strong><br/>
      <code>rfq-0c1ec61d...</code> (<em>Lion City Sailors vs. Persib Bandung: O/U 4.5 [Under] + Home Win</em>, BUY)<br/>
      Clean run: <code>fair = 0.378857</code>, <code>quote = 0.412485</code>, <code>shares = 1.2710</code> &nbsp;|&nbsp; Tampered run: <code>fair = 0.378857</code>, <code>quote = 0.412485</code>, <code>shares = 1.2710</code> &rarr; <strong>diff = 0.000000</strong>. Across all <code>1,969</code> pre-cut quotes, max diff was <code>0.000000</code>, while post-cut quotes collapsed from <code>3,089 &rarr; 1</code> (e.g. <code>rfq-34825391...</code> just <code>9.2 s</code> after <code>T_cut</code> flipped from quoted to <code>REJECTED</code>).</p>
    </details>

    <div class="stat-strip">
      <div class="stat-item">
        <div class="stat-label">Realized / Expected P&amp;L</div>
        <div class="stat-val pos">+$4,986</div>
        <div class="stat-note">Exp settled +$1,032 / all +$2,157</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Max Downswing / Upswing</div>
        <div class="stat-val">&minus;$1,889</div>
        <div class="stat-note">&minus;3.78% DD &middot; Peak +$5,041 (+10.1%)</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Quote / Fill Rates</div>
        <div class="stat-val">47.0% / 6.9%</div>
        <div class="stat-note">5,058 quoted &middot; 348 exec &middot; 176 settled</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Peak Exposure</div>
        <div class="stat-val">$22.9k</div>
        <div class="stat-note">of $25k cap &middot; Match $1,675 / $3k</div>
      </div>
    </div>

    <h2 class="first" data-toc="Key Definitions">Plain-English Definitions: Replay Funnel &amp; P&amp;L Terms</h2>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Term</th><th class="num">Replay Value</th><th>Plain-English Meaning</th></tr></thead>
        <tbody>
          <tr><td><strong>Executed</strong></td><td class="num">348</td><td>RFQs where a real venue trade happened at a price equal to or worse for the taker than the bot's quote (taker BUY: <code>quote_p &le; trade_p</code>; taker SELL: <code>quote_p &ge; trade_p</code>), so the bot would have won the auction.</td></tr>
          <tr><td><strong>Settled vs. Open</strong></td><td class="num">176 / 172</td><td><strong>Settled (176):</strong> executed trades whose games finished and resolved on-chain (<code>0</code> or <code>1</code>) before the 27.6h capture ended. <strong>Open (172):</strong> games scheduled later that evening or next day — still unresolved at window cutoff.</td></tr>
          <tr><td><strong>Realized P&amp;L</strong></td><td class="num pos">+$4,986</td><td>Actual cash profit/loss paid out across those <strong>176 settled fills</strong> (each binary trade either wins the taker's cash or pays <code>$1/share</code>). Includes both quoted edge and short-run binary coin-flip variance.</td></tr>
          <tr><td><strong>Expected Settled P&amp;L</strong></td><td class="num">+$1,032</td><td>Theoretical average EV <code>|quote_p &minus; fair_p| &times; shares</code> summed over the <em>exact same 176 settled fills</em>. Comparing Realized (<code>+$4,986</code>) vs. Expected Settled (<code>+$1,032</code>) separates structural edge from luck.</td></tr>
          <tr><td><strong>Expected All P&amp;L</strong></td><td class="num">+$2,157</td><td>Theoretical average EV summed across <strong>all 348 executed fills</strong> (176 settled + 172 still open).</td></tr>
          <tr><td><strong>Expired vs. Outbid</strong></td><td class="num">133 / 4,577</td><td>Of <code>4,710</code> non-filled quotes: <strong>Expired (133, 2.8%)</strong> = taker never traded on Polymarket within TTL. <strong>Outbid (4,577, 97.2%)</strong> = venue traded, but another maker offered a better price — lower for taker BUY (median gap <code>2.24&cent;</code>) or higher for taker SELL (median <code>1.45&cent;</code>).</td></tr>
        </tbody>
      </table>
    </div>

    <h2 data-toc="Metrics 1–4 (Naive vs. M7)">Metrics 1–4: Funnel, Naive vs. M7, Expected vs. Realized P&amp;L &amp; Excursions</h2>
    <p>Out of <code>10,767</code> chronological RFQs, <code>5,058</code> were quoted (<code>47.0%</code>), <code>5,709</code> were rejected by safety gates, <code>4,710</code> went unfilled (<code>133</code> expired, <code>4,577</code> outbid), and <code>348</code> executed (<code>6.9%</code> of quoted; <code>176</code> settled). Realized P&amp;L finished at <strong>+$4,986.36</strong> (extended 43.6h check: <strong>+$14,122</strong>). Comparing <code>M7</code> directly against Naive models isolates both the value of toxicity guards (Naive no-guards crashes to <code>&minus;$1,393</code>) and correlation physics (even with identical live guards, Naive earns only <code>+$113</code> on same-game combos vs. <code>+$353</code> for <code>M7</code>):</p>
    {_img_fig(fig_m7_naive, "Left: Chronological realized P&L comparing M7 4D Physics (+$4,986) against Naive with live guard (+$4,584), Naive without guards (−$1,393), and M7 Expected Settled (+$1,032). Right: Total realized P&L, same-game P&L, and max downswing comparison.", "Naive vs M7 replay PnL comparison")}
    {_img_fig(d2[0], "M7 Default tick-by-tick cumulative Realized P&L (+$4,986) vs. steady Expected Edge (+$1,032 settled). Max downswing was −$1,889 (−3.78% of $50k).", "Replay realized vs expected PnL")}

    <details>
      <summary>Breakdown of All 5,709 Rejections by Safety Rule (What Was Rejected &amp; Why)</summary>
      <div class="tbl-wrap" style="margin:0">
        <table>
          <thead><tr><th>Rejection Rule</th><th class="num">Count</th><th class="num">% of Rej</th><th>Plain-English Reason</th></tr></thead>
          <tbody>
            <tr><td><code>STALE_OR_MISSING_BOOK</code></td><td class="num">3,761</td><td class="num">65.9%</td><td>At least one leg lacked a fresh (&le;60s) two-sided CLOB snapshot on the 14k shard cap</td></tr>
            <tr><td><code>LIVE_OR_JUMP_TOXICITY</code></td><td class="num">1,345</td><td class="num">23.6%</td><td><code>748</code> already in-play (<code>is_live</code>), <code>530</code> jumped &ge;4&cent; in trailing 3 min, <code>67</code> both</td></tr>
            <tr><td><code>UNMODELED_SAME_GAME</code></td><td class="num">292</td><td class="num">5.1%</td><td>Same-match combo using corners or player props outside the (H, A) goal grid</td></tr>
            <tr><td><code>OUT_OF_PRICE_BOUNDS</code></td><td class="num">205</td><td class="num">3.6%</td><td>Fair probability outside <code>(0.005, 0.90)</code> (extreme lottery dust or &gt;0.909 venue cap)</td></tr>
            <tr><td><code>WIDE_LEG_SPREAD</code></td><td class="num">106</td><td class="num">1.9%</td><td>Underlying single-leg CLOB bid-ask spread exceeded threshold (unreliable midpoint)</td></tr>
            <tr><td><code>RISK_OR_CAPITAL_LIMIT</code></td><td class="num">0</td><td class="num">0.0%</td><td>No hard cap rejections at $50k (dynamic sizing tapered 252 quotes instead)</td></tr>
          </tbody>
        </table>
      </div>
    </details>

    <details>
      <summary>Where Money Was Made vs. Lost: Luck vs. Edge Attribution (176 Settled Fills)</summary>
      <p style="margin-top:4px">Honest statistical decomposition of <code>+$4,986.36</code> across <code>176</code> settled fills (<code>102</code> wins avg <code>+$110</code>; <code>74</code> losses avg <code>&minus;$84</code>):</p>
      <ul>
        <li><strong>Edge vs. Variance split:</strong> Expected settled EV = <strong>+$1,031.74 (20.7%)</strong>; favorable binary settlement variance = <strong>+$3,954.62 (79.3%)</strong>. Given theoretical 1-sigma binary payout SD <code>&radic;&sum;(shares&sup2;&middot;p(1&minus;p)) = $3,638.81</code>, realized P&amp;L landed at <strong>+1.09&sigma;</strong> — a completely normal favorable outcome draw on large tickets, NOT guaranteed to repeat at 4.8&times; expected edge every day.</li>
        <li><strong>What caused the <code>&minus;$1,889</code> Max Downswing (fills #96 &rarr; #108):</strong> Peak <code>+$4,518</code> dipped to <code>+$2,629</code> in 12 fills when two full-size 3-leg ITF tennis BUY parlays hit (fill #97 <code>&minus;$1,353</code> on 2,811 sh; fill #102 <code>&minus;$887</code> on 1,822 sh), plus fill #107 (<code>&minus;$221</code>). An earlier <code>&minus;$1,500</code> single-fill loss (#75, 4-leg tennis) had already recovered fully.</li>
        <li><strong>What drove the <code>+$5,041</code> Max Upswing (fills #108 &rarr; #139):</strong> A <code>+$2,413</code> rebound across 31 fills led by #109 (<code>+$1,287</code>, 3-leg tennis BUY where one favorite lost), #116 (<code>+$390</code>, Dota 2 + tennis BUY), #130 (<code>+$333</code>, same-game Dota 2 BO3 SELL), and #122 (<code>+$305</code>, CS2 3-leg BUY).</li>
      </ul>
      <div class="tbl-wrap" style="margin:6px 0 0">
        <table>
          <thead><tr><th>Extreme Fill</th><th>Sport &amp; Legs</th><th>Dir / Fair / Quote</th><th class="num">Shares</th><th class="num">Exp Edge</th><th class="num">Realized</th></tr></thead>
          <tbody>
            <tr><td><strong>Top Win #1</strong> (<code>rfq-23c9e2ec</code>)</td><td>ITF Tennis (3L, indep)</td><td>BUY &middot; 45.3&cent; &rarr; 47.4&cent;</td><td class="num">2,770</td><td class="num">+$57.72</td><td class="num pos">+$1,311.76</td></tr>
            <tr><td><strong>Top Win #2</strong> (<code>rfq-cfd5f18f</code>)</td><td>Tennis (3L, indep)</td><td>BUY &middot; 44.2&cent; &rarr; 46.5&cent;</td><td class="num">2,765</td><td class="num">+$64.47</td><td class="num pos">+$1,286.93</td></tr>
            <tr><td><strong>Top Win #3</strong> (<code>rfq-05edf73a</code>)</td><td>ITF Tennis (3L, indep)</td><td>BUY &middot; 47.1&cent; &rarr; 49.2&cent;</td><td class="num">1,964</td><td class="num">+$40.99</td><td class="num pos">+$966.83</td></tr>
            <tr><td><strong>Top Loss #1</strong> (<code>rfq-2ce41c5a</code>)</td><td>ITF Tennis (4L, indep)</td><td>BUY &middot; 44.0&cent; &rarr; 46.2&cent;</td><td class="num">2,787</td><td class="num">+$60.98</td><td class="num neg">&minus;$1,499.85</td></tr>
            <tr><td><strong>Top Loss #2</strong> (<code>rfq-971cb6f8</code>)</td><td>ITF Tennis (3L, indep)</td><td>BUY &middot; 49.8&cent; &rarr; 51.9&cent;</td><td class="num">2,811</td><td class="num">+$58.76</td><td class="num neg">&minus;$1,352.85</td></tr>
            <tr><td><strong>Top Loss #3</strong> (<code>rfq-008c0c63</code>)</td><td>ITF Tennis (3L, indep)</td><td>BUY &middot; 49.1&cent; &rarr; 51.3&cent;</td><td class="num">1,822</td><td class="num">+$40.61</td><td class="num neg">&minus;$886.89</td></tr>
          </tbody>
        </table>
      </div>
    </details>

    <h2 data-toc="Metric 5 (Exposure)">Metric 5: Inventory &amp; Correlated Exposure Over Time</h2>
    <p>Top panel tracks total executed vs. executed+pending locked collateral staying below the red dashed <code>$25,000</code> ceiling (peak <code>$22,874</code>). Bottom panel tracks two concentration metrics:</p>
    <ul>
      <li><strong>Peak Single-Match Exposure (<code>$1,675</code> vs. <code>$3,000</code> cap):</strong> The maximum total USDC collateral locked simultaneously across <em>all</em> open trades touching the same sports match (unified via canonical <code>match_key</code>). <em>Example:</em> holding <code>$900</code> collateral on <em>Arsenal ML + NBA Lakers</em> and <code>$775</code> on <em>Arsenal Over 2.5 + BTTS</em> puts <code>$1,675</code> of single-match exposure on the Arsenal game — even though Polymarket gave those markets different <code>event_id</code>s.</li>
      <li><strong>Same-Game Correlated Exposure:</strong> Total locked collateral across open fills that combine <code>&ge;2</code> legs from the <em>same</em> match (e.g. <em>Arsenal Win + Over 2.5</em>), where correlated legs can win or lose together — tracked separately from diversified cross-game exposure.</li>
    </ul>
    {_img_fig(d2[1], "Portfolio capital utilization and match_key-unified correlated exposure across the 27.6-hour replay window.", "Portfolio utilization and match exposure over time")}

    <h2 data-toc="Metric 6 (Sport &amp; Size)">Metric 6: Results by Market Type &amp; Combo Size</h2>
    <p>Core single-sport verticals (Soccer <code>+$2,187</code>, Tennis <code>+$1,516</code>, Esports <code>+$1,091</code>, NHL <code>+$886</code>) and 2–3 leg combos drove 100% of profit. Mixed-sport parlays (<code>&minus;$694</code>) and 4–5+ leg longshots showed higher settlement variance; NBA (<code>9</code>) and NFL (<code>2</code>) had 11 open fills still unsettled at cutoff.</p>
    {_img_fig(d2[2], "Realized P&L broken down by market type (left) and combo leg count (right).", "Realized PnL by market type and combo size")}

    <h2 data-toc="Metric 7 (Sensitivity)">Metric 7: Sensitivity to Correlation &amp; Toxicity Guards</h2>
    <p>Ablating individual guards and stressing correlation assumptions tests whether profits depend on brittle tuning:</p>
    <ul>
      <li><strong>Live-Toxicity Guard:</strong> Rejects (a) matches already kicked off in-play (<code>is_live=True</code>) and (b) pre-game legs whose CLOB midpoint jumped <code>&ge;4&cent;</code> in the trailing 3 minutes (catches unflagged live goals, red cards, or late scratch news before books settle). Removing it wipes out replay P&amp;L (<code>+$4,986 &rarr; &minus;$72</code>).</li>
      <li><strong>Unmodeled Same-Game Guard:</strong> A <em>same-game fill</em> is any parlay containing 2+ legs from the same match. When those legs fall outside the <code>(H, A)</code> goal grid (e.g. <em>Corners + Total Goals</em> or <em>Player Props + ML</em>), the guard rejects them rather than falling back to naive multiplication. Removing it flips same-game P&amp;L negative (<code>+$353 &rarr; &minus;$497</code>).</li>
      <li><strong>Shocking M7 Correlation (<code>&rho; &plusmn; 0.15</code>):</strong> Stress-tests estimation error by artificially shifting every same-game correlation up or down by <code>0.15</code> before quoting. Both shocks remain strongly profitable (Total <code>+$5.4k–$6.1k</code>; Same-Game <code>+$621–$1,286</code>).</li>
    </ul>
    {_img_fig(d2[3], "Left: Realized P&L vs. max downswing across all 7 scenarios. Right: Chronological equity curves showing Naive and No-Live-Guard collapsing below zero.", "Correlation sensitivity and guard ablations")}

    <details>
      <summary>Full 8-Scenario Table &amp; Parameter Glossary (What &rho; &plusmn; 0.15 Means &amp; Worked Example)</summary>
      <p style="margin-top:4px"><strong>Where does <code>&plusmn;0.15</code> come from?</strong> Empirical sports copula correlation estimates typically carry a standard error of <code>0.05–0.08</code> across sample sizes of 50–300 matches; <code>&plusmn;0.15</code> represents a deliberate <strong>~2&sigma; stress band</strong> (roughly half the distance between moderate <code>0.30</code> and strong <code>0.60</code> dependence). For example, on <em>PSV vs. Atl&eacute;tico (BTTS Yes 65.5% + Over 2.5 66.5%)</em>, default <code>M7</code> implies <code>&rho; = 0.77 &rarr; fair 55.8&cent;</code>; shocking <code>&rho; &minus; 0.15</code> (<code>0.62</code>) shifts fair to <code>52.9&cent;</code>, and <code>&rho; + 0.15</code> (<code>0.92</code>) shifts fair to <code>59.9&cent;</code>.</p>
      <div class="tbl-wrap" style="margin:8px 0 0">
        <table>
          <thead><tr><th>Scenario</th><th class="num">Exec</th><th class="num">Total P&amp;L</th><th class="num">Same-Game</th><th class="num">Max DD</th></tr></thead>
          <tbody>
            <tr><td>1. Naive (no guards)</td><td class="num">532</td><td class="num neg">&minus;$1,393</td><td class="num neg">&minus;$2,385</td><td class="num neg">&minus;$3,518</td></tr>
            <tr><td>1b. Naive (+live guard)</td><td class="num">466</td><td class="num pos">+$4,584</td><td class="num">+$113</td><td class="num neg">&minus;$1,836</td></tr>
            <tr><td>2. M7 (no live toxicity guard)</td><td class="num">429</td><td class="num neg">&minus;$72</td><td class="num neg">&minus;$1,699</td><td class="num neg">&minus;$3,103</td></tr>
            <tr><td>3. M7 (no unmodeled guard)</td><td class="num">424</td><td class="num pos">+$4,351</td><td class="num neg">&minus;$497</td><td class="num neg">&minus;$1,843</td></tr>
            <tr><td>4. Empirical Copula (+live guard)</td><td class="num">409</td><td class="num pos">+$5,644</td><td class="num neg">&minus;$114</td><td class="num neg">&minus;$1,833</td></tr>
            <tr><td>5. M7 Shock (&rho; &minus; 0.15)</td><td class="num">365</td><td class="num pos">+$6,065</td><td class="num pos">+$1,286</td><td class="num neg">&minus;$1,844</td></tr>
            <tr class="hl"><td>6. M7 4D Physics (Default)</td><td class="num">348</td><td class="num pos">+$4,986</td><td class="num pos">+$353</td><td class="num neg">&minus;$1,889</td></tr>
            <tr><td>7. M7 Shock (&rho; + 0.15)</td><td class="num">348</td><td class="num pos">+$5,375</td><td class="num pos">+$621</td><td class="num neg">&minus;$1,886</td></tr>
          </tbody>
        </table>
      </div>
    </details>

    <div class="pager">
      <button onclick="openTab('risk')">&larr; Quoting &amp; Risk</button>
      <span class="muted">6 / 7</span>
      <button onclick="openTab('paper')">Next: Paper &amp; Live &rarr;</button>
    </div>
  </section>

  <!-- ==================== 7. PAPER TRADING & LIVE EXECUTION ==================== -->
  <section class="panel" id="tab-paper" role="tabpanel">
    <h1>Paper Trading &amp; Live Execution</h1>
    <p class="lead">
      Live paper-desk snapshot as of <code>{pl['snapshot_utc']}</code> ({pl['cum_hours']} cumulative hours against live Polymarket feeds).
      Re-running <code>scripts/build_html_report.py</code> automatically refreshes every live figure and table from <code>data/paper_live/state/</code>.
    </p>

    <div class="stat-strip">
      <div class="stat-item">
        <div class="stat-label">Live Realized / Exp</div>
        <div class="stat-val {'pos' if pl['realized_pnl'] >= 0 else 'neg'}">{_fmt_usd(pl['realized_pnl'])}</div>
        <div class="stat-note">Exp settled {_fmt_usd(pl['exp_settled_pnl'])} &middot; all {_fmt_usd(pl['exp_all_pnl'])}</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Upswing / Downswing</div>
        <div class="stat-val">{_fmt_usd(pl['max_up'], dec=0)} / {_fmt_usd(pl['max_dd'], dec=0)}</div>
        <div class="stat-note">{pl['max_up_pct']:+.2f}% up &middot; {pl['max_dd_pct']:.2f}% DD</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Flow &amp; Execution</div>
        <div class="stat-val">{pl['executed']} fills</div>
        <div class="stat-note">{_fmt_m(pl['received'])} RFQs &middot; {_fmt_m(pl['quoted'])} quoted ({pl['quote_rate_pct']}%)</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Health &amp; Storage</div>
        <div class="stat-val">{int(round(pl['ram_mb']))} MB</div>
        <div class="stat-note">{pl['clob_books']:,} books &middot; {pl['compacted_files']} Parquets</div>
      </div>
    </div>

    <h2 class="first" data-toc="Live Architecture">Live System Architecture</h2>
    <div class="diagram">
      <svg viewBox="0 0 840 132" xmlns="http://www.w3.org/2000/svg">
        <rect x="6" y="10" width="176" height="32" rx="4" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="94" y="30" text-anchor="middle" fill="var(--ink)" font-size="10.5" font-weight="600">RFQ WS + Bot Filter</text>
        <rect x="6" y="50" width="176" height="32" rx="4" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="94" y="70" text-anchor="middle" fill="var(--ink)" font-size="10.5" font-weight="600">CLOB WS (28&times;500 = 14k)</text>
        <rect x="6" y="90" width="176" height="32" rx="4" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="94" y="110" text-anchor="middle" fill="var(--ink)" font-size="10.5" font-weight="600">Catalog &amp; Resolution Poller</text>

        <line x1="182" y1="26" x2="218" y2="54" stroke="var(--muted)" stroke-width="1.1" marker-end="url(#arr)"/>
        <line x1="182" y1="66" x2="218" y2="66" stroke="var(--muted)" stroke-width="1.1" marker-end="url(#arr)"/>
        <line x1="182" y1="106" x2="218" y2="78" stroke="var(--muted)" stroke-width="1.1" marker-end="url(#arr)"/>

        <rect x="222" y="16" width="218" height="100" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1.5"/>
        <text x="331" y="38" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700">Paper Desk Core Engine</text>
        <text x="331" y="57" text-anchor="middle" fill="var(--muted)" font-size="9.8">M7 4D Physics ({pl['eval_p50_ms']:.2f} ms p50)</text>
        <text x="331" y="74" text-anchor="middle" fill="var(--muted)" font-size="9.8">4 Parallel Shadows + 50ms Guard</text>
        <text x="331" y="91" text-anchor="middle" fill="var(--muted)" font-size="9.8">$50k Caps &middot; {int(round(pl['ram_mb']))} MB RSS</text>
        <text x="331" y="108" text-anchor="middle" fill="var(--muted)" font-size="9.5">10s Atomic State Checkpoints</text>

        <line x1="440" y1="44" x2="476" y2="26" stroke="var(--muted)" stroke-width="1.1" marker-end="url(#arr)"/>
        <line x1="440" y1="66" x2="476" y2="66" stroke="var(--muted)" stroke-width="1.1" marker-end="url(#arr)"/>
        <line x1="440" y1="88" x2="476" y2="106" stroke="var(--muted)" stroke-width="1.1" marker-end="url(#arr)"/>

        <rect x="480" y="10" width="174" height="32" rx="4" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="567" y="30" text-anchor="middle" fill="var(--ink)" font-size="10.2" font-weight="600">Hourly Parquet Subprocess</text>
        <rect x="480" y="50" width="174" height="32" rx="4" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="567" y="70" text-anchor="middle" fill="var(--ink)" font-size="10.2" font-weight="600">30m Reports + Checkpoint</text>
        <rect x="480" y="90" width="174" height="32" rx="4" fill="var(--bg)" stroke="var(--ink)" stroke-width="1"/>
        <text x="567" y="110" text-anchor="middle" fill="var(--ink)" font-size="10.2" font-weight="600">Live Desk UI (:8787) + Cron</text>

        <line x1="654" y1="66" x2="684" y2="66" stroke="var(--muted)" stroke-width="1.1" marker-end="url(#arr)"/>

        <rect x="688" y="22" width="146" height="88" rx="5" fill="var(--bg)" stroke="var(--ink)" stroke-width="1" stroke-dasharray="4 3"/>
        <text x="761" y="45" text-anchor="middle" fill="var(--ink)" font-size="10.5" font-weight="700">Live Gate (Ready)</text>
        <text x="761" y="64" text-anchor="middle" fill="var(--muted)" font-size="9.5">EIP-712 Exchange v3</text>
        <text x="761" y="80" text-anchor="middle" fill="var(--muted)" font-size="9.5">1s Last Look + KILL file</text>
        <text x="761" y="96" text-anchor="middle" fill="var(--muted)" font-size="9.5">Canary $50–$200 caps</text>
      </svg>
    </div>

    <h2 data-toc="Replay vs. Live Paper">Why Replay (<code>+$4,986</code>) Differs From Early Live Paper Trading</h2>
    <p>Live paper trading is <strong>not underperforming its quoted edge</strong> — realized P&amp;L (<strong>{_fmt_usd(pl['realized_pnl'])}</strong>) currently sits above its settled expected edge (<strong>{_fmt_usd(pl['exp_settled_pnl'])}</strong> across <code>n = {pl['settled']}</code> settled fills). The dollar gap and early negative dips vs. replay (<code>+$4,986</code>) come from four measurable effects:</p>
    <ol>
      <li><strong>4.85&times; smaller deployed volume (<code>$9.6k</code> vs. <code>$46.5k</code> collateral):</strong> Live paper faces two real-world throttles absent in replay: (a) the <code>14k</code> CLOB shard cap drives <code>50.4%</code> of all live rejections (<code>37%</code> of live RFQs rejected on <code>MISSING_LEG_BOOK</code>), and (b) <strong>phantom pending-reserve widening</strong> — because <code>~205 req/s</code> of live browsing RFQs &times; <code>25 s</code> TTL holds <code>~$115k</code> in raw pending quotes, <code>0.15</code> pending weight adds <code>~$17.3k</code> phantom risk onto only <code>${pl['exec_locked']:,.0f}</code> executed collateral, pinning utilization at <code>95%–97%</code> and widening <code>~95%</code> of live quotes by <code>+1.42&cent;–1.79&cent;</code> (cutting share of all venue trades from <code>3.84% &rarr; 2.21%</code>, or <code>5.05%</code> of quoted venue trades).</li>
      <li><strong>Small-sample binary payout variance (<code>1&sigma; = $857</code> on <code>n = 43</code> settled):</strong> With only ~40 settled fills, 3 large binary losses (<code>&minus;$397</code> Soccer, <code>&minus;$294</code> Esports, <code>&minus;$289</code> Tennis) briefly pushed realized P&amp;L to <code>&minus;$296</code> (<code>&minus;$755</code> drawdown), before two winning Esports settlements (<code>+$802</code>, <code>+$147</code>) swung realized P&amp;L back to <code>{_fmt_usd(pl['realized_pnl'])}</code> (<code>+0.52&sigma;</code> over settled EV). Replay itself benefited from <code>+1.09&sigma;</code> favorable settlement variance (<code>+$4,986</code> vs. <code>+$1,032</code> expected settled).</li>
      <li><strong>Large unsettled backlog (<code>{pl['open_fills']} / {pl['executed']}</code> open):</strong> <code>{round(pl['open_fills'] / max(1, pl['executed']) * 100)}%</code> of live paper fills are still awaiting sports outcomes, carrying <code>${pl['exec_locked']:,.0f}</code> locked collateral and <code>{_fmt_usd(pl['exp_all_pnl'] - pl['exp_settled_pnl'])}</code> of unresolved expected edge.</li>
      <li><strong>Same-game edge still holds live:</strong> Across the exact same live stream, <code>m7_default</code> beats <code>naive_rho0</code> on same-game parlays (<code>{_fmt_usd(m7_sh['sg'])}</code> across <code>{m7_sh['sg_fills']}</code> fills vs. <code>{_fmt_usd(naive_sh['sg'])}</code> across <code>{naive_sh['sg_fills']}</code> fills — <code>{sg_ratio:.1f}&times;</code> edge with far fewer toxic fills).</li>
    </ol>

    <h2 data-toc="Settled P&amp;L &amp; Shadows">Live Settled P&amp;L &amp; Parallel Shadows</h2>
    <p>Four strategies run simultaneously on the exact same live stream. On same-game parlays, <code>naive_rho0</code> filled <strong>{naive_sh['sg_fills']}</strong> trades for <strong>{_fmt_usd(naive_sh['sg'])}</strong>, while <code>m7_default</code> filtered bad pricing down to <strong>{m7_sh['sg_fills']}</strong> fills for <strong>{_fmt_usd(m7_sh['sg'])}</strong> — <strong>{sg_ratio:.1f}&times; the same-game edge</strong> with far fewer toxic fills.</p>
    {_img_fig(fig_live_pnl, f"Auto-generated from live paper desk state ({pl['snapshot_utc']}). Left: Chronological settled P&L vs. expected edge. Right: Live parallel shadows on same-game fills.", "Live paper settled PnL and parallel shadows")}

    <h2 data-toc="Sport &amp; Size Breakdown">Live Paper Breakdown by Sport &amp; Combo Size</h2>
    <p>Early live settlement sample (<code>{pl['settled']}</code> settled, <code>{pl['open_fills']}</code> open with <code>{_fmt_usd(pl['unrealized_mtm'])}</code> unrealized MTM; executed capital locked <code>${pl['exec_locked']:,.0f}</code>, effective risk <code>${pl['eff_locked']:,.0f} / $25k</code>).</p>
    {_img_fig(fig_live_brk, f"Live paper realized P&L by sport (all {pl['executed']} fills including NFL) and combo size as of {pl['snapshot_utc']}.", "Live paper PnL by sport and combo size")}

    <h2 data-toc="Parameters &amp; Terms">Key Live Parameters &amp; Execution Terms Explained</h2>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Parameter / Term</th><th>Value</th><th>Plain-English Meaning &amp; Origin</th></tr></thead>
        <tbody>
          <tr><td><strong>50 ms Fill-Latency Guard</strong></td><td class="mono"><code>dt &ge; 50 ms</code></td><td>Paper trading only credits a fill if the observed Polymarket trade occurred at least <code>50 ms</code> <em>after</em> the quote timestamp. Derived from realistic London deployment latency (<code>~16 ms</code> RTT + <code>~1 ms</code> eval + <code>~33 ms</code> buffer = <code>50 ms</code>) to prevent impossible zero-latency simulation wins. (Fastest real fill took <code>2.11 s</code>; blocks <code>0</code> genuine trades.)</td></tr>
          <tr><td><strong>Canary <code>$50–$200</code> Caps</strong></td><td class="mono"><code>$50–$200</code> / trade</td><td>Phased live launch: starting real-money trading with tiny per-trade collateral limits (instead of <code>$1,500</code>) for the first 24 hours so any live-only issue (EIP-712 signing, Last-Look rejects, gas/allowance) is caught at minimal dollar risk before scaling to full <code>$50k</code> limits.</td></tr>
          <tr><td><code>initial_cash</code> / <code>max_port_locked</code></td><td class="mono">$50,000 / $25,000</td><td>50% exposure ceiling with $2k free-cash floor</td></tr>
          <tr><td><code>max_match_risk</code> / <code>max_leg_risk</code></td><td class="mono">$3,000 / $1,500</td><td>Caps concentration per canonical <code>match_key</code> and single leg</td></tr>
          <tr><td><code>pending_reserve_weight</code> / <code>quote_ttl_s</code></td><td class="mono">0.15 &rarr; 0.015 / 18 s</td><td>Live run exposed phantom load at <code>0.15</code>; next iteration lowers to <code>0.015</code> and aligns TTL to <code>p99 = 17.9 s</code></td></tr>
          <tr><td><code>reject_live_toxicity</code> / <code>max_trailing_jump</code></td><td class="mono">ON / 4&cent; in 3 min</td><td>Blocks in-play &amp; mid-game jump sniping</td></tr>
          <tr><td><code>clob_shards</code> / <code>compaction</code></td><td class="mono">28&times;500 / Hourly ZSTD</td><td>14,000 live books (28,000 with YES/NO mirroring) + subprocess Parquet</td></tr>
        </tbody>
      </table>
    </div>

    <h2 data-toc="Path to Live">Path from Paper Trading to Live Execution</h2>
    <ol>
      <li><strong>Apply Two Live-Paper Fixes First:</strong> Lower <code>pending_reserve_weight</code> (<code>0.15 &rarr; 0.015</code>, exec-only widening) and enable <strong>YES/NO book mirroring</strong> (<code>14k &rarr; 28k</code> books on existing 28 shards).</li>
      <li><strong>EU Colo &amp; Compliant Egress:</strong> Deploy in <code>eu-west-2</code> (16 ms RTT) with non-restricted egress for live signing.</li>
      <li><strong>Enable EIP-712 Exchange v3 Signer:</strong> Wire live signing + 1 s Last-Look CLOB re-check staying well below the 15%/1h reject ceiling.</li>
      <li><strong>Canary Mode First (<code>$50–$200</code> caps):</strong> Run 24 hours with tiny per-trade limits, active <code>KILL</code> switch file, and explicit <code>--i-understand</code> flag, comparing live fill rates and adverse selection against paper shadows before scaling toward full $50k.</li>
    </ol>

    <div class="pager">
      <button onclick="openTab('backtest')">&larr; Backtesting</button>
      <span class="muted">7 / 7</span>
      <button onclick="openTab('overview')">Back to Overview &uarr;</button>
    </div>
  </section>

</main>

<div class="lightbox" id="lightbox" onclick="closeZoom()">
  <img id="lightboxImg" src="" alt="Zoomed figure" />
</div>

<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<script>
const TABS = ['overview', 'ingestion', 'infra', 'model', 'risk', 'backtest', 'paper'];
const EXP_DATA = {inter_json};
const MERMAID_SRCS = {mermaid_json};
const mermaidDoneTheme = {{}};
let mermaidSeq = 0;

if (typeof mermaid !== 'undefined') {{
  mermaid.initialize({{
    startOnLoad: false,
    theme: document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'neutral',
    securityLevel: 'loose',
    flowchart: {{ curve: 'basis', nodeSpacing: 24, rankSpacing: 34 }}
  }});
}}

async function renderMermaidNode(id, detEl) {{
  const host = document.getElementById(id);
  const src = MERMAID_SRCS[id];
  if (!host || !src) return;
  if (detEl && !detEl.open) return;
  const panel = host.closest('.panel');
  if (panel && !panel.classList.contains('active')) return;
  if (typeof mermaid === 'undefined') {{
    host.innerHTML = '<pre style="margin:0;white-space:pre-wrap">' + src.replace(/<br\\/>/g, '\\n') + '</pre>';
    return;
  }}
  const theme = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'neutral';
  if (mermaidDoneTheme[id] === theme) return;
  mermaid.initialize({{
    startOnLoad: false,
    theme: theme,
    securityLevel: 'loose',
    flowchart: {{ curve: 'basis', nodeSpacing: 24, rankSpacing: 34 }}
  }});
  try {{
    const out = await mermaid.render('m-' + id + '-' + (++mermaidSeq), src);
    host.innerHTML = out.svg;
    mermaidDoneTheme[id] = theme;
  }} catch (err) {{
    host.innerHTML = '<pre style="margin:0;white-space:pre-wrap">' + src.replace(/<br\\/>/g, '\\n') + '</pre>';
  }}
}}

function openTab(name, pushHash) {{
  if (!TABS.includes(name)) name = 'overview';
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => {{
    const on = b.dataset.tab === name;
    b.classList.toggle('active', on);
    b.setAttribute('aria-selected', on ? 'true' : 'false');
  }});
  const el = document.getElementById('tab-' + name);
  if (el) el.classList.add('active');
  if (pushHash !== false && history.replaceState) history.replaceState(null, '', '#' + name);
  if (name === 'ingestion') requestAnimationFrame(() => renderMermaidNode('mermaidIngest', document.getElementById('mermaidDetails')));
  if (name === 'infra') requestAnimationFrame(() => renderMermaidNode('mermaidInfra', null));
  if (name === 'model') requestAnimationFrame(() => updateCorrLab());
  window.scrollTo({{top: 0, behavior: 'instant'}});
}}

function toggleTheme() {{
  const root = document.documentElement;
  const dark = root.getAttribute('data-theme') === 'dark';
  root.setAttribute('data-theme', dark ? 'light' : 'dark');
  document.getElementById('themeBtn').textContent = dark ? 'Dark' : 'Light';
  delete mermaidDoneTheme.mermaidIngest;
  delete mermaidDoneTheme.mermaidInfra;
  renderMermaidNode('mermaidIngest', document.getElementById('mermaidDetails'));
  renderMermaidNode('mermaidInfra', null);
  updateCorrLab();
}}

function showRaw(key) {{
  document.querySelectorAll('.mini-tab[data-raw]').forEach(b => b.classList.toggle('active', b.dataset.raw === key));
  document.querySelectorAll('.raw-pre').forEach(p => p.style.display = (p.id === 'raw-' + key) ? 'block' : 'none');
}}

/* Interactive Editorial 5x5 Scoreline Explorer (Tab 4) */
function pmf(k, lam) {{
  let f = 1;
  for (let i = 2; i <= k; i++) f *= i;
  return Math.exp(-lam) * Math.pow(lam, k) / f;
}}
function matchRule(rule, h, a) {{
  if (rule === 'btts_yes') return h >= 1 && a >= 1;
  if (rule === 'btts_no') return h === 0 || a === 0;
  if (rule === 'over_2_5') return (h + a) >= 3;
  if (rule === 'over_1_5') return (h + a) >= 2;
  if (rule === 'home_plus_1_5') return (h - a) >= -1;
  if (rule === 'home_win') return h > a;
  return false;
}}
function selectScoreExample(id) {{
  const ex = EXP_DATA.find(x => x.id === id) || EXP_DATA[0];
  document.querySelectorAll('.mini-tab[data-exp]').forEach(b => b.classList.toggle('active', b.dataset.exp === ex.id));
  document.getElementById('expMatch').textContent = ex.match;
  document.getElementById('expLegA').textContent = ex.legA;
  document.getElementById('expPA').textContent = (ex.pA * 100).toFixed(1) + '%';
  document.getElementById('expLegB').textContent = ex.legB;
  document.getElementById('expPB').textContent = (ex.pB * 100).toFixed(1) + '%';
  document.getElementById('expNaive').textContent = (ex.naive * 100).toFixed(1) + '¢';
  document.getElementById('expM7').textContent = (ex.m7 * 100).toFixed(1) + '¢';
  document.getElementById('expMkt').textContent = (ex.mkt * 100).toFixed(1) + '¢';
  document.getElementById('expNote').textContent = ex.note;
  let html = '<div class="hm-grid"><div class="hm-h">H/A</div>';
  for (let a = 0; a < 5; a++) html += '<div class="hm-h">A=' + a + '</div>';
  for (let h = 0; h < 5; h++) {{
    html += '<div class="hm-h" style="display:grid;place-items:center">H=' + h + '</div>';
    for (let a = 0; a < 5; a++) {{
      const pr = pmf(h, ex.lamH) * pmf(a, ex.lamA) * 100;
      const inA = matchRule(ex.ruleA, h, a);
      const inB = matchRule(ex.ruleB, h, a);
      const cls = (inA && inB) ? 'hm-ab' : (inA ? 'hm-a' : (inB ? 'hm-b' : 'hm-0'));
      html += '<div class="hm-c ' + cls + '" title="Score ' + h + '-' + a + ': ' + pr.toFixed(1) + '%">' + h + '–' + a + '<br/>' + pr.toFixed(1) + '%</div>';
    }}
  }}
  html += '</div>';
  document.getElementById('expGrid').innerHTML = html;
}}
(function initExplorer() {{
  const bar = document.getElementById('expTabs');
  bar.innerHTML = EXP_DATA.map((x, i) =>
    '<button class="mini-tab' + (i === 0 ? ' active' : '') + '" data-exp="' + x.id + '" onclick="selectScoreExample(\\'' + x.id + '\\')">' + x.title + '</button>'
  ).join('');
  selectScoreExample(EXP_DATA[0].id);
}})();

/* Interactive Correlation & Multi-Leg Fair Value Lab (Tab 4, Section 4) */
function normCdf(x) {{
  const s = x < 0 ? -1 : 1;
  const ax = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return 0.5 * (1 + s * y);
}}
function normInv(p) {{
  if (p <= 1e-9) return -6.0;
  if (p >= 1 - 1e-9) return 6.0;
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425, ph = 1 - pl;
  if (p < pl) {{
    const q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
  }}
  if (p <= ph) {{
    const q = p - 0.5, r = q * q;
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1);
  }}
  const q = Math.sqrt(-2 * Math.log(1 - p));
  return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
}}
const GL8_X = [-0.9602898565, -0.7966664774, -0.5255324099, -0.1834346425, 0.1834346425, 0.5255324099, 0.7966664774, 0.9602898565];
const GL8_W = [0.1012285363, 0.2223810345, 0.3137066459, 0.3626837834, 0.3626837834, 0.3137066459, 0.2223810345, 0.1012285363];
function bvnCdf(a, b, rho) {{
  const base = normCdf(a) * normCdf(b);
  if (Math.abs(rho) < 1e-6) return base;
  const rClamped = Math.max(-0.995, Math.min(0.995, rho));
  const half = rClamped * 0.5;
  let sum = 0;
  for (let i = 0; i < 8; i++) {{
    const r = half * (GL8_X[i] + 1);
    const omr2 = 1 - r * r;
    const dens = Math.exp(-(a*a - 2*r*a*b + b*b) / (2 * omr2)) / (2 * Math.PI * Math.sqrt(omr2));
    sum += GL8_W[i] * dens;
  }}
  const pA = normCdf(a), pB = normCdf(b);
  return Math.max(Math.max(0, pA + pB - 1), Math.min(Math.min(pA, pB), base + half * sum));
}}
function tvnCdf(z1, z2, z3, rho) {{
  const p1 = normCdf(z1), p2 = normCdf(z2), p3 = normCdf(z3);
  const lo = Math.max(0, p1 + p2 + p3 - 2), hi = Math.min(p1, p2, p3);
  if (Math.abs(rho) < 1e-6) return p1 * p2 * p3;
  if (rho > 0) {{
    const sr = Math.sqrt(rho), s1 = Math.sqrt(1 - rho);
    const N = 45, loF = -5.5, hiF = 5.5, step = (hiF - loF) / N;
    let total = 0;
    for (let i = 0; i < N; i++) {{
      const f = loF + (i + 0.5) * step;
      const phi = Math.exp(-0.5 * f * f) / Math.sqrt(2 * Math.PI);
      total += phi * normCdf((z1 - sr*f)/s1) * normCdf((z2 - sr*f)/s1) * normCdf((z3 - sr*f)/s1);
    }}
    return Math.max(lo, Math.min(hi, total * step));
  }}
  // Exact 1D conditional-BVN integral for negative equicorrelation (r in [-0.45, 0)): max err < 0.02c
  const r = Math.max(-0.45, rho);
  const s = Math.sqrt(1 - r * r);
  const rCond = r / (1 + r);
  const loU = -6.0, hiU = z1;
  if (hiU <= loU) return lo;
  const N = 40, h = (hiU - loU) / N;
  let total = 0;
  for (let i = 0; i < N; i++) {{
    const u = loU + (i + 0.5) * h;
    const phi = Math.exp(-0.5 * u * u) / Math.sqrt(2 * Math.PI);
    total += phi * bvnCdf((z2 - r * u) / s, (z3 - r * u) / s, rCond);
  }}
  return Math.max(lo, Math.min(hi, total * h));
}}
/* Deterministic 400-point Halton quasi-random standard normals for smooth 2D Copula Cloud */
function halton(idx, base) {{
  let f = 1, r = 0, i = idx;
  while (i > 0) {{ f /= base; r += f * (i % base); i = Math.floor(i / base); }}
  return r;
}}
const COPULA_UV = [];
for (let i = 1; i <= 400; i++) {{
  const u1 = Math.min(0.998, Math.max(0.002, halton(i, 2)));
  const u2 = Math.min(0.998, Math.max(0.002, halton(i, 3)));
  COPULA_UV.push([normInv(u1), normInv(u2)]);
}}
function drawCopulaCanvas(p1, p2, rho, exactPair, use3) {{
  const cvs = document.getElementById('copulaCanvas');
  if (!cvs || !cvs.getContext) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = 380, H = 310;
  if (cvs.width !== W * dpr || cvs.height !== H * dpr) {{
    cvs.width = W * dpr; cvs.height = H * dpr;
  }}
  const ctx = cvs.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';

  const padL = 34, padR = 14, padT = 26, padB = 30;
  const pw = W - padL - padR, ph = H - padT - padB;
  const lim = 3.1;
  const sx = (x) => padL + ((x + lim) / (2 * lim)) * pw;
  const sy = (y) => padT + ((lim - y) / (2 * lim)) * ph;

  // Background
  ctx.fillStyle = dark ? '#121418' : '#ffffff';
  ctx.fillRect(0, 0, W, H);

  // Win thresholds (top-right = Both Win: X > -z1, Y > -z2)
  const t1 = -normInv(p1);
  const t2 = -normInv(p2);
  const xCut = Math.max(padL, Math.min(padL + pw, sx(t1)));
  const yCut = Math.max(padT, Math.min(padT + ph, sy(t2)));

  // Soft highlight on top-right "Both Win" quadrant
  ctx.fillStyle = dark ? 'rgba(74, 222, 128, 0.13)' : 'rgba(58, 143, 94, 0.12)';
  ctx.fillRect(xCut, padT, (padL + pw) - xCut, yCut - padT);

  // Subtle zero axes & plot border
  ctx.strokeStyle = dark ? '#272a30' : '#e5e7eb';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(sx(0), padT); ctx.lineTo(sx(0), padT + ph);
  ctx.moveTo(padL, sy(0)); ctx.lineTo(padL + pw, sy(0));
  ctx.stroke();
  ctx.strokeRect(padL, padT, pw, ph);

  // 1-sigma & 2-sigma correlation tilt ellipses
  const rC = Math.max(-0.98, Math.min(0.98, rho));
  const rxBase = Math.sqrt(1 + rC), ryBase = Math.sqrt(1 - rC);
  ctx.save();
  ctx.beginPath(); ctx.rect(padL, padT, pw, ph); ctx.clip();
  for (const k of [1.0, 2.0]) {{
    ctx.beginPath();
    for (let a = 0; a <= 64; a++) {{
      const th = (a / 64) * Math.PI * 2;
      const e1 = k * rxBase * Math.cos(th);
      const e2 = k * ryBase * Math.sin(th);
      const gx = (e1 - e2) / Math.SQRT2;
      const gy = (e1 + e2) / Math.SQRT2;
      const px = sx(gx), py = sy(gy);
      if (a === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.strokeStyle = dark ? 'rgba(161, 161, 170, 0.25)' : 'rgba(100, 116, 139, 0.28)';
    ctx.lineWidth = k === 1.0 ? 1.2 : 0.9;
    ctx.setLineDash(k === 2.0 ? [3, 3] : []);
    ctx.stroke();
  }}
  ctx.setLineDash([]);

  // 400 tilted Gaussian copula dots
  const s1 = Math.sqrt(Math.max(1e-6, 1 - rC * rC));
  const cBoth = dark ? '#4ade80' : '#2f855a';
  const cA = dark ? '#60a5fa' : '#3b82f6';
  const cB = dark ? '#fbbf24' : '#d97706';
  const c0 = dark ? '#4b5563' : '#cbd5e1';
  let nBoth = 0;
  for (let i = 0; i < COPULA_UV.length; i++) {{
    const x = COPULA_UV[i][0];
    const y = rC * x + s1 * COPULA_UV[i][1];
    const win1 = x > t1, win2 = y > t2;
    if (win1 && win2) nBoth++;
    const px = sx(x), py = sy(y);
    if (px < padL - 2 || px > padL + pw + 2 || py < padT - 2 || py > padT + ph + 2) continue;
    ctx.fillStyle = (win1 && win2) ? cBoth : (win1 ? cA : (win2 ? cB : c0));
    ctx.beginPath();
    ctx.arc(px, py, (win1 && win2) ? 2.5 : 2.0, 0, Math.PI * 2);
    ctx.fill();
  }}
  ctx.restore();

  // Dashed threshold fences
  ctx.strokeStyle = dark ? '#e4e4e7' : '#18181b';
  ctx.lineWidth = 1.3;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(xCut, padT); ctx.lineTo(xCut, padT + ph);
  ctx.moveTo(padL, yCut); ctx.lineTo(padL + pw, yCut);
  ctx.stroke();
  ctx.setLineDash([]);

  // Crisp labels
  ctx.font = '600 10.5px -apple-system, BlinkMacSystemFont, Inter, sans-serif';
  ctx.fillStyle = dark ? '#e4e4e7' : '#18181b';
  ctx.textAlign = 'left';
  ctx.fillText('Both Win (L1 & L2): ' + (exactPair * 100).toFixed(1) + '% exact (' + nBoth + '/400 dots)', padL, 16);

  ctx.font = '500 10px -apple-system, BlinkMacSystemFont, Inter, sans-serif';
  ctx.fillStyle = dark ? '#a1a1aa' : '#52525b';
  ctx.textAlign = 'center';
  ctx.fillText('Leg 1 latent score →  (wins right of fence: ' + Math.round(p1 * 100) + '%)', padL + pw / 2, H - 9);

  ctx.save();
  ctx.translate(12, padT + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.fillText('Leg 2 latent score → (' + Math.round(p2 * 100) + '%)', 0, 0);
  ctx.restore();

  const note = document.getElementById('clCloudNote');
  if (note) {{
    note.textContent = use3
      ? '2D projection of Leg 1 vs. Leg 2 (exact 3-leg probability shown in table on right).'
      : '400 deterministic scenarios: fences hold L1=' + Math.round(p1 * 100) + '%, L2=' + Math.round(p2 * 100) + '% fixed while ρ tilts the cloud.';
  }}
}}

function setCorrPreset(p1, p2, rho, use3, p3) {{
  document.getElementById('clP1').value = Math.round(p1 * 100);
  document.getElementById('clP2').value = Math.round(p2 * 100);
  document.getElementById('clRho').value = Math.round(rho * 100);
  const cb = document.getElementById('clLeg3Toggle');
  cb.checked = !!use3;
  if (p3 !== undefined) document.getElementById('clP3').value = Math.round(p3 * 100);
  updateCorrLab();
}}
function updateCorrLab() {{
  const p1 = Number(document.getElementById('clP1').value) / 100;
  const p2 = Number(document.getElementById('clP2').value) / 100;
  const use3 = document.getElementById('clLeg3Toggle').checked;
  const p3El = document.getElementById('clP3');
  p3El.disabled = !use3;
  document.getElementById('clP3Wrap').style.opacity = use3 ? '1' : '0.42';
  const p3 = Number(p3El.value) / 100;
  let rho = Number(document.getElementById('clRho').value) / 100;
  let clampedNote = '';
  if (use3 && rho < -0.45) {{
    rho = -0.45;
    clampedNote = ' (3-leg symmetric matrix floor: −0.45)';
  }}
  document.getElementById('clP1Val').textContent = Math.round(p1 * 100) + '%';
  document.getElementById('clP2Val').textContent = Math.round(p2 * 100) + '%';
  document.getElementById('clP3Val').textContent = use3 ? (Math.round(p3 * 100) + '%') : (Math.round(p3 * 100) + '% (off)');
  document.getElementById('clRhoVal').textContent = (rho >= 0 ? '+' : '−') + Math.abs(rho).toFixed(2) + clampedNote;

  const z1 = normInv(p1), z2 = normInv(p2), z3 = normInv(p3);
  const naive = use3 ? (p1 * p2 * p3) : (p1 * p2);
  const lo = use3 ? Math.max(0, p1 + p2 + p3 - 2) : Math.max(0, p1 + p2 - 1);
  const hi = use3 ? Math.min(p1, p2, p3) : Math.min(p1, p2);
  const fair = use3 ? tvnCdf(z1, z2, z3, rho) : bvnCdf(z1, z2, rho);
  const lin = rho >= 0 ? (naive + rho * (hi - naive)) : (naive + (-rho) * (lo - naive));
  const lift = (fair - naive) * 100;
  const pair12 = bvnCdf(z1, z2, rho);
  const phi = (pair12 - p1 * p2) / Math.sqrt(p1 * (1 - p1) * p2 * (1 - p2));

  document.getElementById('clBounds').textContent = (lo * 100).toFixed(1) + '¢ – ' + (hi * 100).toFixed(1) + '¢';
  document.getElementById('clNaive').textContent = (naive * 100).toFixed(1) + '¢';
  document.getElementById('clLinear').textContent = (lin * 100).toFixed(1) + '¢ (' + ((fair - lin) * 100 >= 0 ? '+' : '−') + Math.abs((fair - lin) * 100).toFixed(1) + '¢ diff)';
  document.getElementById('clFair').textContent = (fair * 100).toFixed(1) + '¢';
  const liftEl = document.getElementById('clLift');
  liftEl.textContent = (lift >= 0 ? '+' : '−') + Math.abs(lift).toFixed(1) + '¢';
  liftEl.className = 'num ' + (lift > 0.2 ? 'pos' : (lift < -0.2 ? 'neg' : ''));
  document.getElementById('clPhi').textContent = (phi >= 0 ? '+' : '−') + Math.abs(phi).toFixed(2);

  document.getElementById('clBarFeas').style.left = (lo * 100) + '%';
  document.getElementById('clBarFeas').style.width = Math.max(1, (hi - lo) * 100) + '%';
  document.getElementById('clPinNaive').style.left = 'calc(' + (naive * 100) + '% - 1.5px)';
  document.getElementById('clPinFair').style.left = 'calc(' + (fair * 100) + '% - 2px)';
  drawCopulaCanvas(p1, p2, rho, pair12, use3);

  const mat = document.getElementById('clMat');
  const title = document.getElementById('clMatTitle');
  const hint = document.getElementById('clHint');
  if (!use3) {{
    title.textContent = '2×2 Joint Outcome Probabilities (Sum = 100%)';
    const pAB = pair12, pAnB = Math.max(0, p1 - pAB), pnAB = Math.max(0, p2 - pAB), pnAnB = Math.max(0, 1 - p1 - p2 + pAB);
    mat.innerHTML =
      '<div></div><div class="hm-h">Leg 2 Win</div><div class="hm-h">Leg 2 Lose</div>' +
      '<div class="hm-h" style="display:grid;place-items:center">Leg 1 Win</div>' +
      '<div class="corr-cell both">Both<br/>' + (pAB*100).toFixed(1) + '%</div>' +
      '<div class="corr-cell hm-a">Only L1<br/>' + (pAnB*100).toFixed(1) + '%</div>' +
      '<div class="hm-h" style="display:grid;place-items:center">Leg 1 Lose</div>' +
      '<div class="corr-cell hm-b">Only L2<br/>' + (pnAB*100).toFixed(1) + '%</div>' +
      '<div class="corr-cell hm-0">Neither<br/>' + (pnAnB*100).toFixed(1) + '%</div>';
    hint.textContent = rho > 0.05
      ? 'Positive correlation pulls mass into "Both" and "Neither", raising combo fair value above p₁×p₂.'
      : (rho < -0.05
        ? 'Negative correlation pulls mass into "Only L1" and "Only L2", cutting combo fair value below p₁×p₂.'
        : 'At ρ = 0, joint probability equals independent multiplication p₁×p₂ exactly.');
  }} else {{
    title.textContent = '3-Leg Combo Fair Value Summary (Pairwise ρ)';
    const mult = naive > 1e-6 ? (fair / naive) : 1.0;
    mat.innerHTML =
      '<div></div><div class="hm-h">Naive (ρ=0)</div><div class="hm-h">Copula (ρ)</div>' +
      '<div class="hm-h" style="display:grid;place-items:center">All 3 Win</div>' +
      '<div class="corr-cell">' + (naive*100).toFixed(1) + '%</div>' +
      '<div class="corr-cell both">' + (fair*100).toFixed(1) + '%</div>' +
      '<div class="hm-h" style="display:grid;place-items:center">Any Loses</div>' +
      '<div class="corr-cell">' + ((1-naive)*100).toFixed(1) + '%</div>' +
      '<div class="corr-cell hm-0">' + ((1-fair)*100).toFixed(1) + '%</div>';
    hint.textContent = 'On 3 legs, dependence compounds across all 3 pairs — fair value is ' + mult.toFixed(2) + '× independent p₁×p₂×p₃.' + (clampedNote ? ' Note: a 3×3 symmetric correlation matrix requires ρ ≥ −0.50.' : '');
  }}
}}
updateCorrLab();

function openZoom(img) {{
  document.getElementById('lightboxImg').src = img.src;
  document.getElementById('lightbox').classList.add('open');
}}
function closeZoom() {{
  document.getElementById('lightbox').classList.remove('open');
}}
function jumpTo(id) {{
  const el = document.getElementById(id);
  if (!el) return;
  if (el.tagName === 'DETAILS' && !el.open) {{
    el.open = true;
    if (id === 'mermaidDetails') renderMermaidNode('mermaidIngest', el);
  }}
  el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
}}

document.addEventListener('keydown', (e) => {{
  if (e.key === 'Escape') {{ closeZoom(); return; }}
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes((e.target && e.target.tagName) || '')) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key >= '1' && e.key <= '7') openTab(TABS[Number(e.key) - 1]);
  else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {{
    const cur = document.querySelector('.tab-btn.active');
    const i = TABS.indexOf(cur ? cur.dataset.tab : 'overview');
    openTab(TABS[(i + (e.key === 'ArrowRight' ? 1 : -1) + TABS.length) % TABS.length]);
  }}
}});

if (location.hash) {{
  const h = location.hash.replace('#', '');
  if (TABS.includes(h)) openTab(h, false);
}}
</script>
</body>
</html>
"""
    html = _inject_page_tocs(html)
    return html, pl


def main() -> None:
    parser = argparse.ArgumentParser(description="Build calm editorial 7-tab HTML technical report.")
    parser.add_argument("--static", action="store_true", help="Skip live paper_live refresh")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output HTML path")
    parser.add_argument("--save-figs", type=Path, default=None, help="Optionally save generated PNGs for visual inspection")
    args = parser.parse_args()

    html, pl = build_html(static=args.static, save_figs=args.save_figs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(
        f"Built editorial report -> {args.out} ({args.out.stat().st_size / 1024:.0f} KB) | "
        f"Live snapshot: {pl['snapshot_utc']} ({pl['cum_hours']}h, {pl['executed']} fills, realized {_fmt_usd(pl['realized_pnl'])})"
    )


if __name__ == "__main__":
    main()
