#!/usr/bin/env python3
"""Persistent NDJSON stdin/stdout physics & catalog bridge for the Rust replay engine.

Keeps 100% single-source-of-truth parity with Python's MarketCatalog, extract_match_key,
parse_sport_from_meta, Soccer4DCalibrator, price_combo_m7, and price_empirical_copula.
Called ONLY on new LegMeta records (~67k total) and same-game physics cache misses.
"""

from __future__ import annotations

import base64
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poly_rfq.backtest.empirical_copula import price_empirical_copula
from poly_rfq.feeds.catalog import MarketCatalog
from poly_rfq.pricing.physics import (
    Soccer4DCalibrator,
    extract_match_key,
    parse_sport_from_meta,
    price_combo_m7,
)
from poly_rfq.types import LegBook, LegMeta


def _make_book(arr: list[Any]) -> LegBook:
    # [pid, bid, ask, v100, v250, micro, bd, ad, recv_ns]
    bid, ask = arr[1], arr[2]
    return LegBook(
        leg_position_id=arr[0],
        best_bid=bid,
        best_ask=ask,
        vwap_mid_100=arr[3],
        vwap_mid_250=arr[4],
        microprice=arr[5],
        bid_depth_100=arr[6],
        ask_depth_100=arr[7],
        spread=(ask - bid) if (bid is not None and ask is not None) else None,
        last_trade_price=None,
        tick_size=0.01,
        exchange_ts_ms=0,
        recv_ts_ns=int(arr[8]),
        ws_verified_ns=arr[9] if len(arr) > 9 else None,
        conn_id="",
    )


def _make_meta(d: dict[str, Any]) -> LegMeta:
    return LegMeta(
        leg_position_id=d["pid"],
        leg_condition_id=d["cid"],
        outcome_side=d["side"],
        event_id=d["ev"],
        neg_risk_market_id=d["nr"],
        category=d["cat"],
        subtype=d["sub"],
        entity=d["ent"],
        direction_sign=int(d["sgn"]),
        line_value=d["line"],
        slug=d["slug"],
        title=d["title"],
        tags=tuple(d["tags"]),
        combo_status=d["stat"],
        end_ts_ms=int(d["end_ms"]),
        is_live=bool(d["live"]),
        half_split_prob=float(d["half"]),
    )


def main() -> None:
    if os.getenv("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])

    catalog = MarketCatalog(max_legs=250_000)
    calibrators: dict[int, Soccer4DCalibrator] = {}
    books: dict[str, LegBook] = {}
    ticket: dict[str, LegMeta] | None = None

    def ticket_legs(key):
        return [m for m in ticket.values() if extract_match_key(m) == key]

    def _evict_meta(pids: list[str]) -> None:
        for old_pid in pids:
            old_meta = catalog._legs.pop(old_pid, None)
            if old_meta is None:
                continue
            old_mk = extract_match_key(old_meta)
            mset = catalog._match_to_positions.get(old_mk)
            if mset is not None:
                mset.discard(old_pid)
                if not mset:
                    catalog._match_to_positions.pop(old_mk, None)
            if old_meta.leg_condition_id:
                lst_old = catalog._condition_to_positions.get(old_meta.leg_condition_id)
                if lst_old is not None:
                    with_removed = [x for x in lst_old if x != old_pid]
                    if with_removed:
                        catalog._condition_to_positions[old_meta.leg_condition_id] = with_removed
                    else:
                        catalog._condition_to_positions.pop(old_meta.leg_condition_id, None)

    stdin = sys.stdin
    stdout = sys.stdout
    dumps = json.dumps
    loads = json.loads

    for line in stdin:
        if not line or line == "\n":
            continue
        req = loads(line)
        op = req["op"]
        if req.get("evict_meta"):
            _evict_meta(req["evict_meta"])

        if op == "gap":
            ids = req["pids"]
            if ids is None:
                books.clear()
                calibrators.clear()
            else:
                affected = [catalog.get_leg(pid) for pid in ids]
                matches = {extract_match_key(m) for m in affected if m is not None}
                for cal in calibrators.values():
                    cal.invalidate(None if None in affected else matches)
                for pid in ids:
                    books.pop(pid, None)
            stdout.write("{}\n")
            stdout.flush()

        elif op == "ticket":
            # Journal audit: preserve observed sibling order, never reuse a prior fit.
            books.clear()
            calibrators.clear()
            ticket = {}
            labels = []
            for item in req["legs"]:
                meta = LegMeta(**{**item, "tags": tuple(item["tags"])})
                ticket[meta.leg_position_id] = meta
                labels.append((extract_match_key(meta), parse_sport_from_meta(meta)))
            stdout.write(dumps(labels, separators=(",", ":")) + "\n")
            stdout.flush()

        elif op == "meta":
            meta = _make_meta(req["leg"])
            catalog.upsert_leg(meta)
            mk = extract_match_key(meta)
            sport = parse_sport_from_meta(meta)
            stdout.write(dumps({"mk": mk, "sport": sport}, separators=(",", ":")) + "\n")
            stdout.flush()

        elif op == "meta_batch":
            out = []
            for item in req["legs"]:
                meta = _make_meta(item)
                catalog.upsert_leg(meta)
                out.append([extract_match_key(meta), parse_sport_from_meta(meta)])
            stdout.write(dumps({"res": out}, separators=(",", ":")) + "\n")
            stdout.flush()

        elif op == "price":
            for b in req.get("books", ()):
                if b[1] is None and b[2] is None and b[8] == -1:
                    books.pop(b[0], None)
                else:
                    books[b[0]] = _make_book(b)

            lookup = ticket.get if ticket is not None else catalog.get_leg
            metas = [lookup(pid) for pid in req["leg_ids"]]
            if any(m is None for m in metas):
                stdout.write('{"err":"missing_meta"}\n')
                stdout.flush()
                continue
            probs = req["probs"]
            mode = req["mode"]
            if mode == "empirical":
                phys = price_empirical_copula(metas, probs, compute_sensitivities=False)  # type: ignore[arg-type]
            else:
                cal_id = int(req["cal_id"])
                cal = calibrators.get(cal_id)
                if cal is None:
                    cal = Soccer4DCalibrator(bucket_seconds=120)
                    calibrators[cal_id] = cal
                phys = price_combo_m7(
                    metas,  # type: ignore[arg-type]
                    probs,
                    calibrator=cal,
                    match_legs_provider=ticket_legs if ticket is not None else catalog.get_legs_for_match,
                    leg_books=books,
                    now_ns=int(req["now_ns"]),
                    corr_shock=float(req["shock"]),
                    mode=mode,
                    compute_sensitivities=False,
                )
            corr_b64 = (
                base64.b64encode(phys.corr_matrix.tobytes()).decode("ascii")
                if req.get("want_corr")
                else ""
            )
            stdout.write(
                dumps(
                    {
                        "fair_p": float(phys.fair_prob),
                        "fair_bits": struct.unpack("<Q", struct.pack("<d", phys.fair_prob))[0],
                        "ind_p": float(phys.independent_prob),
                        "rho": float(phys.max_abs_rho),
                        "contra": bool(phys.has_contradiction),
                        "unmod": bool(phys.has_unmodeled_se),
                        "has_se": bool(phys.has_same_game),
                        "tags": "+".join(phys.model_tags),
                        "diagnostics": phys.study_diagnostics,
                        "corr_b64": corr_b64,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            stdout.flush()

        elif op == "mark_open":
            for b in req.get("books", ()):
                if b[1] is None and b[2] is None and b[8] == -1:
                    books.pop(b[0], None)
                else:
                    books[b[0]] = _make_book(b)
            metas = [catalog.get_leg(pid) for pid in req["leg_ids"]]
            if any(m is None for m in metas):
                stdout.write('{"mark":null}\n')
                stdout.flush()
                continue
            probs = req["probs"]
            mode = req["mode"]
            if mode == "empirical":
                phys = price_empirical_copula(metas, probs, compute_sensitivities=False)  # type: ignore[arg-type]
            else:
                cal_id = int(req["cal_id"])
                cal = calibrators.get(cal_id)
                if cal is None:
                    cal = Soccer4DCalibrator(bucket_seconds=120)
                    calibrators[cal_id] = cal
                phys = price_combo_m7(
                    metas,  # type: ignore[arg-type]
                    probs,
                    calibrator=cal,
                    match_legs_provider=catalog.get_legs_for_match,
                    leg_books=books,
                    now_ns=int(req["now_ns"]),
                    corr_shock=float(req["shock"]),
                    mode=mode,
                    compute_sensitivities=False,
                )
            mark = None if phys.has_unmodeled_se else float(phys.fair_prob)
            bits = None if mark is None else struct.unpack("<Q", struct.pack("<d", mark))[0]
            stdout.write(dumps({"mark": mark, "bits": bits}, separators=(",", ":")) + "\n")
            stdout.flush()

        elif op == "quit":
            break


if __name__ == "__main__":
    main()
