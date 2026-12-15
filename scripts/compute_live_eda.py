#!/usr/bin/env python3
"""Fast parallel post-processing EDA, mirror audit, Tokyo-vs-London timing check,
paper-desk divergence telemetry, and 144h live same-game trade-time validation.

Reads data/live/, data/paper_live/, data/historical_sports_5m*/, reports/desk_backtest.json,
and reports/desk_sweeps.json strictly read-only, and writes reports/live_eda_summary.json.

Uses PyArrow column projection, row-group min/max pruning, streaming cleanup, and bounded
ProcessPoolExecutor parallelism (max_workers=4, spawn context) to finish in < 90s under < 1 GB RAM.
"""

from __future__ import annotations

import bisect
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
import gc
import json
import math
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poly_rfq.backtest.empirical_copula import price_empirical_copula
from poly_rfq.pricing.physics import (
    ParsedLeg,
    Soccer4DCalibrator,
    parse_leg_meta,
    price_combo_m7,
)
from poly_rfq.types import LegBook, LegMeta

DATA_LIVE = ROOT / "data" / "live"
DATA_PAPER = ROOT / "data" / "paper_live"
OUT_PATH = ROOT / "reports" / "live_eda_summary.json"
DESK_BACKTEST = ROOT / "reports" / "desk_backtest.json"
DESK_SWEEPS = ROOT / "reports" / "desk_sweeps.json"
DESK_STATE = DATA_PAPER / "state" / "desk_state.json"
KICKOFF_PATH = DATA_LIVE / "kickoff_times.json"

MAX_WORKERS = 4

MARKET_TYPE_BUCKETS = [
    "Moneyline (ML)",
    "Total (O/U)",
    "Spread (Handicap)",
    "BTTS",
    "Team Total",
    "1st Half / HT",
    "Exact Score",
    "Corners",
    "Player Props",
    "Esports Maps",
    "Other",
]


def _ts_utc(ns: int) -> str:
    if ns <= 0:
        return ""
    return datetime.fromtimestamp(ns / 1e9, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _classify_market_bucket(pl: ParsedLeg) -> str:
    if pl.period == "1h" or pl.clean_st in ("btts_1h", "soccer_halftime_result"):
        return "1st Half / HT"
    if pl.clean_st == "corners":
        return "Corners"
    if pl.clean_st in ("prop", "assists", "rebounds", "threes", "steals", "blocks"):
        return "Player Props"
    if pl.clean_st == "exact_score":
        return "Exact Score"
    if pl.clean_st in ("esports_games_total", "esports_rounds_total", "esports_kills_total") or (
        pl.sport == "esports" and pl.period.startswith("map")
    ):
        return "Esports Maps"
    if pl.clean_st == "btts":
        return "BTTS"
    if pl.is_team_tot:
        return "Team Total"
    if pl.clean_st == "moneyline":
        return "Moneyline (ML)"
    if pl.clean_st == "total":
        return "Total (O/U)"
    if pl.clean_st == "spread":
        return "Spread (Handicap)"
    return "Other"


def _fmt_sport_label(s: str) -> str:
    m = {
        "soccer": "Soccer",
        "nba": "NBA",
        "esports": "Esports",
        "tennis": "Tennis",
        "nhl": "NHL",
        "nfl": "NFL",
        "ufc": "UFC",
        "cricket": "Cricket",
        "geopolitics": "Geopolitics",
        "politics": "Politics",
        "crypto": "Crypto",
    }
    return m.get(s.lower(), s.title())


def _quantiles(arr: np.ndarray, qs: list[float]) -> dict[str, float]:
    if len(arr) == 0:
        return {}
    vals = np.percentile(arr, qs)
    out = {}
    for q, v in zip(qs, vals):
        k = "min" if q == 0 else ("max" if q == 100 else f"p{int(q) if float(q).is_integer() else q}")
        out[k] = round(float(v), 4)
    return out


# ---------------------------------------------------------------------------
# Worker Functions (spawn workers, single-threaded Arrow, low RAM)
# ---------------------------------------------------------------------------
def _worker_metadata_scan(paths: list[str]) -> dict[str, Any]:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    rows = 0
    total_bytes = 0
    min_ns = 1 << 62
    max_ns = 0
    for idx_f, p_str in enumerate(paths):
        p = Path(p_str)
        try:
            total_bytes += p.stat().st_size
            md = pq.read_metadata(p)
            rows += md.num_rows
            if (idx_f == 0 or idx_f >= len(paths) - 1) and md.num_row_groups > 0:
                pf = pq.ParquetFile(p)
                names = pf.schema_arrow.names
                col_name = "recv_ts_ns" if "recv_ts_ns" in names else ("ts_ns" if "ts_ns" in names else None)
                if col_name:
                    cidx = names.index(col_name)
                    for i in range(md.num_row_groups):
                        st = md.row_group(i).column(cidx).statistics
                        if st is not None and st.has_min_max:
                            lo = int(st.min)
                            hi = int(st.max)
                            if 0 < lo < min_ns:
                                min_ns = lo
                            if hi > max_ns:
                                max_ns = hi
        except Exception:
            continue
    return {
        "files": len(paths),
        "bytes": total_bytes,
        "rows": rows,
        "min_ns": min_ns if min_ns < (1 << 61) else 0,
        "max_ns": max_ns,
    }


def _worker_rfq_requests(args: tuple[list[str], list[tuple[int, str]], list[str], int, int]) -> dict[str, Any]:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    paths, trade_id_ts_sorted, _unused_fixed, bt_start_ns, bt_end_ns = args
    tr_ts_list = [x[0] for x in trade_id_ts_sorted]
    tr_id_list = [x[1] for x in trade_id_ts_sorted]

    rows = 0
    total_bytes = 0
    min_ns = 1 << 62
    max_ns = 0
    buy_cnt = 0
    sell_cnt = 0
    leg_cnt: Counter[int] = Counter()
    acct_cnt: Counter[str] = Counter()
    hr_total: Counter[int] = Counter()
    hr_acct: dict[int, dict[str, int]] = defaultdict(dict)
    matched: dict[str, tuple[int, int, int]] = {}

    samp_ex: list[int] = []
    samp_recv: list[int] = []
    samp_dl: list[int] = []
    seen_in_bt = 0

    cols = [
        "rfq_id",
        "requestor_public_id",
        "direction",
        "n_legs",
        "exchange_ts_ms",
        "recv_ts_ns",
        "submission_deadline_ms",
    ]
    pool = pa.default_memory_pool()
    BATCH = 8
    for b_start in range(0, len(paths), BATCH):
        b_paths = paths[b_start : b_start + BATCH]
        t_list: list[pa.Table] = []
        for p_str in b_paths:
            p = Path(p_str)
            total_bytes += p.stat().st_size
            tbl = pq.read_table(p, columns=cols, use_threads=False)
            if tbl.num_rows > 0:
                t_list.append(tbl)
        if not t_list:
            continue
        t = t_list[0] if len(t_list) == 1 else pa.concat_tables(t_list, promote_options="permissive")
        n = t.num_rows
        rows += n

        rns = t["recv_ts_ns"]
        mm = pc.min_max(rns).as_py()
        f_min = int(mm["min"] or 0)
        f_max = int(mm["max"] or 0)
        if f_min and f_min < min_ns:
            min_ns = f_min
        if f_max and f_max > max_ns:
            max_ns = f_max

        b_n = int(pc.sum(pc.equal(t["direction"], "BUY")).as_py() or 0)
        buy_cnt += b_n
        sell_cnt += n - b_n

        vc_l = pc.value_counts(t["n_legs"])
        for val, cnt in zip(vc_l.field(0).to_pylist(), vc_l.field(1).to_pylist()):
            nl = int(val)
            leg_cnt[nl if nl < 6 else 6] += cnt

        hrs = pc.divide(rns, 3_600_000_000_000).cast(pa.int64())
        gt = pa.table({"h": hrs, "a": t["requestor_public_id"]}).group_by(["h", "a"]).aggregate([("a", "count")])
        for h, acc, c in zip(gt["h"].to_pylist(), gt["a"].to_pylist(), gt["a_count"].to_pylist()):
            hi = int(h)
            ci = int(c)
            hr_total[hi] += ci
            acct_cnt[acc] += ci
            d_h = hr_acct[hi]
            d_h[acc] = d_h.get(acc, 0) + ci

        # Time-windowed rfq_id lookup (trades & replay fills occur within [f_min - 5s, f_max + 90s])
        i_lo = bisect.bisect_left(tr_ts_list, f_min - 15_000_000_000)
        i_hi = bisect.bisect_right(tr_ts_list, f_max + 90_000_000_000)
        local_ids = list(dict.fromkeys(tr_id_list[i_lo:i_hi]))
        if local_ids:
            lookup_pa = pa.array(local_ids, type=pa.string())
            m = pc.is_in(t["rfq_id"], value_set=lookup_pa)
            if pc.any(m).as_py():
                sub = t.filter(m)
                for rid, ex, rn, dl in zip(
                    sub["rfq_id"].to_pylist(),
                    sub["exchange_ts_ms"].to_pylist(),
                    sub["recv_ts_ns"].to_pylist(),
                    sub["submission_deadline_ms"].to_pylist(),
                ):
                    if rid not in matched:
                        matched[rid] = (int(ex), int(rn), int(dl))

        if f_max >= bt_start_ns and f_min <= bt_end_ns:
            if f_min >= bt_start_ns and f_max <= bt_end_ns:
                w = t
            else:
                w = t.filter(pc.and_(pc.greater_equal(rns, bt_start_ns), pc.less_equal(rns, bt_end_ns)))
            wn = w.num_rows
            if wn > 0:
                idx_list = list(range(seen_in_bt % 500, wn, 500))
                seen_in_bt += wn
                if idx_list:
                    sw = w.take(idx_list)
                    samp_ex.extend(sw["exchange_ts_ms"].to_pylist())
                    samp_recv.extend(sw["recv_ts_ns"].to_pylist())
                    samp_dl.extend(sw["submission_deadline_ms"].to_pylist())

        del t, t_list, gt
        if (b_start // BATCH + 1) % 6 == 0:
            pool.release_unused()

    pool.release_unused()
    # Prune hr_acct to accounts with >= 5 RFQs in this chunk to keep IPC pickle compact
    keep_accts = {a for a, c in acct_cnt.items() if c >= 5}
    hr_acct_pruned = {
        h: {a: c for a, c in d_h.items() if a in keep_accts}
        for h, d_h in hr_acct.items()
    }
    return {
        "files": len(paths),
        "bytes": total_bytes,
        "rows": rows,
        "min_ns": min_ns if min_ns < (1 << 61) else 0,
        "max_ns": max_ns,
        "buy_cnt": buy_cnt,
        "sell_cnt": sell_cnt,
        "leg_cnt": dict(leg_cnt),
        "acct_cnt": dict(acct_cnt),
        "hr_total": dict(hr_total),
        "hr_acct": hr_acct_pruned,
        "matched": matched,
        "samp_ex": samp_ex,
        "samp_recv": samp_recv,
        "samp_dl": samp_dl,
    }


def _worker_rfq_legs(paths: list[str]) -> dict[str, Any]:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    rows = 0
    total_bytes = 0
    pid_counts: Counter[str] = Counter()
    pool = pa.default_memory_pool()
    BATCH = 8
    for b_start in range(0, len(paths), BATCH):
        b_paths = paths[b_start : b_start + BATCH]
        t_list: list[pa.Table] = []
        for p_str in b_paths:
            p = Path(p_str)
            total_bytes += p.stat().st_size
            tbl = pq.read_table(p, columns=["leg_position_id"], use_threads=False, pre_buffer=False)
            if tbl.num_rows > 0:
                t_list.append(tbl)
        if not t_list:
            continue
        big = t_list[0] if len(t_list) == 1 else pa.concat_tables(t_list, promote_options="permissive")
        rows += big.num_rows
        vc = pc.value_counts(big["leg_position_id"])
        pid_counts.update(dict(zip(vc.field(0).to_pylist(), vc.field(1).to_pylist())))
        del big, t_list
        if (b_start // BATCH + 1) % 8 == 0:
            pool.release_unused()
    pool.release_unused()
    return {"files": len(paths), "bytes": total_bytes, "rows": rows, "pid_counts": dict(pid_counts)}


def _worker_leg_snapshots(
    args: tuple[
        list[str],
        dict[str, list[int]],
        dict[str, int],
        set[str],
    ]
) -> dict[str, Any]:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    paths, pid_queries, pid_max_stale, mirror_sample_set = args

    # Precompute sorted (q_ts_ms, pid) index so each 5-min snapshot file only probes
    # the ~500 active PIDs whose trade falls in [file_min_ex_ms, file_max_wr_ms + 600s]!
    ts_pid_pairs = sorted((q_ts, pid) for pid, q_list in pid_queries.items() for q_ts in q_list)
    all_q_ts = [x[0] for x in ts_pid_pairs]
    all_q_pid = [x[1] for x in ts_pid_pairs]

    rows = 0
    total_bytes = 0
    min_ns = 1 << 62
    max_ns = 0
    best_snaps: dict[tuple[str, int], tuple[int, int, float, float, float, float]] = {}
    mirror_frames: list[pd.DataFrame] = []

    cols = [
        "leg_position_id",
        "best_bid",
        "best_ask",
        "vwap_mid_100",
        "exchange_ts_ms",
        "write_ts_ns",
        "trigger",
    ]
    pool = pa.default_memory_pool()

    for idx_f, p_str in enumerate(paths):
        p = Path(p_str)
        total_bytes += p.stat().st_size
        if idx_f == 0 or idx_f >= len(paths) - 1:
            try:
                pf = pq.ParquetFile(p)
                names = pf.schema_arrow.names
                if "recv_ts_ns" in names and pf.metadata.num_row_groups > 0:
                    cidx = names.index("recv_ts_ns")
                    for rg in range(pf.metadata.num_row_groups):
                        st = pf.metadata.row_group(rg).column(cidx).statistics
                        if st is not None and st.has_min_max:
                            lo, hi = int(st.min), int(st.max)
                            if 0 < lo < min_ns:
                                min_ns = lo
                            if hi > max_ns:
                                max_ns = hi
            except Exception:
                pass
        t = pq.read_table(p, columns=cols, use_threads=False)
        n = t.num_rows
        if n == 0:
            continue
        rows += n

        if p_str in mirror_sample_set:
            df_m = t.select(["leg_position_id", "best_bid", "best_ask", "exchange_ts_ms", "write_ts_ns"]).to_pandas()
            df_m = df_m[(df_m["best_bid"] > 0.001) & (df_m["best_ask"] < 0.999) & (df_m["best_ask"] > df_m["best_bid"])]
            if len(df_m) > 0:
                mirror_frames.append(df_m)

        mm_wr = pc.min_max(t["write_ts_ns"]).as_py()
        mm_ex = pc.min_max(t["exchange_ts_ms"]).as_py()
        f_lo_ms = max(int(mm_ex["min"] or 0), int(mm_wr["min"] or 0) // 1_000_000)
        f_hi_ms = int(mm_ex["max"] or 0) + 600_000
        qi_lo = bisect.bisect_left(all_q_ts, f_lo_ms)
        qi_hi = bisect.bisect_right(all_q_ts, f_hi_ms)
        if qi_hi <= qi_lo:
            continue
        active_pids = list(set(all_q_pid[qi_lo:qi_hi]))
        active_pa = pa.array(active_pids, type=pa.string())

        mask = pc.and_(
            pc.and_(
                pc.equal(t["trigger"], "rfq_arrival"),
                pc.is_in(t["leg_position_id"], value_set=active_pa),
            ),
            pc.and_(
                pc.and_(pc.greater(t["best_bid"], 0.0), pc.less(t["best_ask"], 1.0)),
                pc.and_(
                    pc.greater(t["best_ask"], t["best_bid"]),
                    pc.and_(pc.greater(t["exchange_ts_ms"], 0), pc.greater(t["write_ts_ns"], 0)),
                ),
            ),
        )
        if pc.any(mask).as_py():
            sub = t.filter(mask).sort_by(
                [("leg_position_id", "ascending"), ("exchange_ts_ms", "ascending"), ("write_ts_ns", "ascending")]
            )
            pids_np = sub["leg_position_id"].to_numpy(zero_copy_only=False)
            ex_np = sub["exchange_ts_ms"].to_numpy(zero_copy_only=False).astype(np.int64)
            wr_ms_np = sub["write_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64) // 1_000_000
            bid_np = sub["best_bid"].to_numpy(zero_copy_only=False).astype(np.float64)
            ask_np = sub["best_ask"].to_numpy(zero_copy_only=False).astype(np.float64)
            mid_np = sub["vwap_mid_100"].to_numpy(zero_copy_only=False).astype(np.float64)

            # Vectorized group boundaries over sorted leg_position_id (~500 groups vs 20k+ rows)
            n_sub = len(pids_np)
            if n_sub > 0:
                chg = np.flatnonzero(pids_np[1:] != pids_np[:-1]) + 1
                starts = np.concatenate(([0], chg))
                ends = np.concatenate((chg, [n_sub]))
                for s, e in zip(starts, ends):
                    pid = str(pids_np[s])
                    q_list = pid_queries.get(pid)
                    if not q_list:
                        continue
                    max_st = pid_max_stale[pid]
                    ex_sl = ex_np[s:e]
                    wr_sl = wr_ms_np[s:e]
                    # Binary search only the queries overlapping this file's [ex_sl[0], ex_sl[-1] + max_st]
                    q_i0 = bisect.bisect_left(q_list, int(ex_sl[0]))
                    q_i1 = bisect.bisect_right(q_list, int(ex_sl[-1]) + max_st)
                    for qi in range(q_i0, q_i1):
                        q_ts = q_list[qi]
                        j_hi = int(np.searchsorted(ex_sl, q_ts, side="right")) - 1
                        while j_hi >= 0 and (q_ts - int(ex_sl[j_hi])) <= max_st:
                            if int(wr_sl[j_hi]) <= q_ts:
                                r_idx = int(s) + j_hi
                                ex_ms_i = int(ex_sl[j_hi])
                                wr_ms = int(wr_sl[j_hi])
                                key = (pid, q_ts)
                                prev = best_snaps.get(key)
                                if prev is None or (ex_ms_i, wr_ms) > (prev[0], prev[1]):
                                    bid = float(bid_np[r_idx])
                                    ask = float(ask_np[r_idx])
                                    mv = float(mid_np[r_idx])
                                    p_mid = mv if (math.isfinite(mv) and 0.0 < mv < 1.0) else 0.5 * (bid + ask)
                                    best_snaps[key] = (ex_ms_i, wr_ms, p_mid, ask - bid, bid, ask)
                                break
                            j_hi -= 1

        if (idx_f + 1) % 100 == 0:
            pool.release_unused()

    pool.release_unused()
    mirror_df = pd.concat(mirror_frames, ignore_index=True) if mirror_frames else pd.DataFrame()
    return {
        "files": len(paths),
        "bytes": total_bytes,
        "rows": rows,
        "min_ns": min_ns if min_ns < (1 << 61) else 0,
        "max_ns": max_ns,
        "best_snaps": best_snaps,
        "mirror_df": mirror_df,
    }


def _worker_sg_m7(
    args: tuple[
        list[tuple[int, int, list[LegMeta], list[float], bool, dict[str, LegBook]]],
        dict[str, list[LegMeta]],
    ]
) -> list[tuple[int, float, bool, bool, bool]]:
    tasks, mk_to_metas = args
    calibrator = Soccer4DCalibrator(bucket_seconds=600, max_entries=2048)
    out: list[tuple[int, float, bool, bool, bool]] = []
    for idx, ts_i, metas, probs, has_sg_soccer, lb_map in tasks:
        if has_sg_soccer:
            res = price_combo_m7(
                metas,
                probs,
                calibrator=calibrator,
                match_legs_provider=lambda mk_arg: mk_to_metas.get(mk_arg, ()),
                leg_books=lb_map,
                now_ns=ts_i * 1_000_000,
                mode="m7",
                compute_sensitivities=False,
            )
        else:
            res = price_combo_m7(metas, probs, mode="m7", compute_sensitivities=False)
        out.append(
            (
                idx,
                float(res.fair_prob),
                bool(res.has_same_game),
                bool(res.has_contradiction),
                bool(res.has_unmodeled_se),
            )
        )
    return out


def _worker_paper_decisions(paths: list[str]) -> dict[str, Any]:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    n_rows = 0
    n_acc = 0
    reasons: Counter[str] = Counter()
    eval_chunks: list[np.ndarray] = []
    slack_chunks: list[np.ndarray] = []
    for p_str in paths:
        pf = pq.ParquetFile(p_str)
        names = pf.schema_arrow.names
        if "session_id" in names and pf.metadata.num_row_groups > 0:
            sidx = names.index("session_id")
            has_target = False
            for rg in range(pf.metadata.num_row_groups):
                st = pf.metadata.row_group(rg).column(sidx).statistics
                if st is None or not st.has_min_max:
                    has_target = True
                    break
                if str(st.min) <= "desk-a50b49e7" <= str(st.max):
                    has_target = True
                    break
            if not has_target:
                continue
        cols = ["session_id", "accepted", "reason", "eval_ms"]
        has_slack = "arrival_slack_ms" in names
        if has_slack:
            cols.append("arrival_slack_ms")
        t = pf.read(columns=cols, use_threads=False)
        t = t.filter(pc.equal(t["session_id"], "desk-a50b49e7"))
        if t.num_rows == 0:
            continue
        n_rows += t.num_rows
        n_acc += pc.sum(t["accepted"]).as_py() or 0
        vc = pc.value_counts(t["reason"])
        for val, c in zip(vc.field(0).to_pylist(), vc.field(1).to_pylist()):
            reasons[val] += c
        ev = t["eval_ms"].to_numpy(zero_copy_only=False).astype(np.float64)
        eval_chunks.append(ev)
        if has_slack:
            sl = t["arrival_slack_ms"].to_numpy(zero_copy_only=False).astype(np.float64)
            slack_chunks.append(sl)
        else:
            slack_chunks.append(np.full(len(ev), np.nan, dtype=np.float64))
    return {
        "n_rows": n_rows,
        "n_acc": n_acc,
        "reasons": dict(reasons),
        "evals": np.concatenate(eval_chunks) if eval_chunks else np.array([], dtype=np.float64),
        "slacks": np.concatenate(slack_chunks) if slack_chunks else np.array([], dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _contiguous_chunks(items: list[str], n_chunks: int) -> list[list[str]]:
    k = max(1, min(n_chunks, len(items)))
    return [items[i::k] for i in range(k)]


def _time_chunks(items: list[str], n_chunks: int) -> list[list[str]]:
    k = max(1, min(n_chunks, len(items)))
    sz = (len(items) + k - 1) // k
    return [items[i : i + sz] for i in range(0, len(items), sz)]


def _compute_mirror_metrics(df_m: pd.DataFrame, pid2meta: dict[str, tuple[str, str]]) -> dict[str, Any]:
    if df_m.empty:
        return {}
    df_ex = df_m.drop_duplicates(["cid", "exchange_ts_ms", "leg_position_id"])
    g = df_ex.groupby(["cid", "exchange_ts_ms"])["leg_position_id"].nunique()
    multi = g[g == 2].index
    sub = df_ex.set_index(["cid", "exchange_ts_ms"]).loc[multi].reset_index()
    p1 = sub.groupby(["cid", "exchange_ts_ms"], sort=False).nth(0).reset_index()
    p2 = sub.groupby(["cid", "exchange_ts_ms"], sort=False).nth(1).reset_index()
    m = p1.merge(p2, on=["cid", "exchange_ts_ms"], suffixes=("_a", "_b"))
    err = np.maximum(
        np.abs(m["best_bid_a"].to_numpy() + m["best_ask_b"].to_numpy() - 1.0),
        np.abs(m["best_ask_a"].to_numpy() + m["best_bid_b"].to_numpy() - 1.0),
    )
    m["err"] = err
    m["sub_bucket"] = [pid2meta.get(pid, ("other", ""))[0] for pid in m["leg_position_id_a"]]

    by_subtype: dict[str, Any] = {}
    for sb, grp in m.groupby("sub_bucket"):
        e = grp["err"].to_numpy()
        by_subtype[str(sb)] = {
            "n_pairs": int(len(e)),
            "exact_pct": round(float(np.mean(e <= 1e-6) * 100.0), 4),
            "mean_err": round(float(np.mean(e)), 6),
            "p99_err": round(float(np.percentile(e, 99)), 6),
            "max_err": round(float(np.max(e)), 6),
        }

    df_w = df_m.copy()
    df_w["sec_w"] = df_w["write_ts_ns"] // 1_000_000_000
    df_w = df_w.drop_duplicates(["cid", "sec_w", "leg_position_id"])
    g2 = df_w.groupby(["cid", "sec_w"])["leg_position_id"].nunique()
    multi2 = g2[g2 == 2].index
    sub2 = df_w.set_index(["cid", "sec_w"]).loc[multi2].reset_index()
    p1b = sub2.groupby(["cid", "sec_w"], sort=False).nth(0).reset_index()
    p2b = sub2.groupby(["cid", "sec_w"], sort=False).nth(1).reset_index()
    mb = p1b.merge(p2b, on=["cid", "sec_w"], suffixes=("_a", "_b"))
    mb = mb[np.abs(mb["exchange_ts_ms_a"] - mb["exchange_ts_ms_b"]) <= 1000]
    err_b = np.maximum(
        np.abs(mb["best_bid_a"].to_numpy() + mb["best_ask_b"].to_numpy() - 1.0),
        np.abs(mb["best_ask_a"].to_numpy() + mb["best_bid_b"].to_numpy() - 1.0),
    )

    return {
        "live_snapshots_sync_exact_ex_ms": {
            "n_pairs": int(len(err)),
            "exact_count": int(np.sum(err <= 1e-6)),
            "exact_pct": round(float(np.mean(err <= 1e-6) * 100.0), 4),
            "mean_err": round(float(np.mean(err)), 6),
            "p99_err": round(float(np.percentile(err, 99)), 6),
            "max_err": round(float(np.max(err)), 6),
            "by_subtype": by_subtype,
        },
        "live_snapshots_sync_1s_window": {
            "n_pairs": int(len(err_b)),
            "exact_count": int(np.sum(err_b <= 1e-6)),
            "exact_pct": round(float(np.mean(err_b <= 1e-6) * 100.0), 4),
            "mean_err": round(float(np.mean(err_b)), 6),
            "p99_err": round(float(np.percentile(err_b, 99)), 6),
            "max_err": round(float(np.max(err_b)), 6),
        },
    }


def _host_infra_stats() -> dict[str, Any]:
    procs: dict[str, Any] = {}
    try:
        out = subprocess.check_output(["ps", "aux"], text=True, timeout=5)
        for line in out.splitlines():
            for name in ("run_paper_desk.py", "run_listener.py", "run_storage_worker.py"):
                if name in line and "grep" not in line:
                    parts = line.split()
                    if len(parts) >= 6:
                        procs[name] = {
                            "pid": int(parts[1]),
                            "cpu_pct": float(parts[2]),
                            "mem_pct": float(parts[3]),
                            "rss_mb": round(int(parts[5]) / 1024.0, 1),
                        }
    except Exception:
        pass
    disk: dict[str, Any] = {}
    try:
        out = subprocess.check_output(["df", "-B1", str(ROOT)], text=True, timeout=5).splitlines()
        if len(out) >= 2:
            parts = out[1].split()
            disk = {
                "size_gib": round(int(parts[1]) / (1024**3), 2),
                "used_gib": round(int(parts[2]) / (1024**3), 2),
                "avail_gib": round(int(parts[3]) / (1024**3), 2),
                "use_pct": parts[4],
            }
    except Exception:
        pass
    return {"processes": procs, "disk": disk}


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def _log(t0: float, msg: str) -> None:
    rss_mb = 0.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_mb = int(line.split()[1]) / 1024.0
                break
    except Exception:
        pass
    print(f"[{time.time() - t0:5.1f}s | rss={rss_mb:5.0f} MB] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    mp_ctx = multiprocessing.get_context("spawn")
    pool = pa.default_memory_pool()
    _log(t0, "Starting compute_live_eda.py")

    req_files = [str(p) for p in sorted((DATA_LIVE / "normalized" / "rfq_requests").rglob("*.parquet"))]
    legs_files = [str(p) for p in sorted((DATA_LIVE / "normalized" / "rfq_legs").rglob("*.parquet"))]
    snap_files = [str(p) for p in sorted((DATA_LIVE / "normalized" / "leg_snapshots").rglob("*.parquet"))]
    raw_files = [str(p) for p in sorted((DATA_LIVE / "raw" / "raw_messages").rglob("*.parquet"))]
    trade_files = [str(p) for p in sorted((DATA_LIVE / "normalized" / "rfq_trades").rglob("*.parquet"))]
    settle_files = [str(p) for p in sorted((DATA_LIVE / "normalized" / "settlements").rglob("*.parquet"))]
    meta_files = [str(p) for p in sorted((DATA_LIVE / "normalized" / "leg_metadata").rglob("*.parquet"))]
    probe_files = [str(p) for p in sorted((DATA_LIVE / "normalized" / "probe_quotes").rglob("*.parquet"))]

    paper_tables: dict[str, list[str]] = {}
    for tbl in ("rfq_decisions", "paper_executions", "raw_rfq_ws", "settlements", "infra_health", "leg_metadata"):
        d = DATA_PAPER / "parquet" / tbl
        paper_tables[tbl] = [str(p) for p in sorted(d.rglob("*.parquet"))] if d.is_dir() else []

    bt = json.loads(DESK_BACKTEST.read_text(encoding="utf-8"))
    sweeps = json.loads(DESK_SWEEPS.read_text(encoding="utf-8")) if DESK_SWEEPS.is_file() else {}
    desk_state = json.loads(DESK_STATE.read_text(encoding="utf-8")) if DESK_STATE.is_file() else {}
    kt = json.loads(KICKOFF_PATH.read_text(encoding="utf-8")) if KICKOFF_PATH.is_file() else {}
    ev_k = kt.get("event_kickoff_ms") or {}
    cond_k = kt.get("cond_kickoff_ms") or {}
    pid_k = kt.get("pid_kickoff_ms") or {}

    bt_start_ns = int(bt["start_ns"])
    bt_end_ns = int(bt["end_ns"])
    m7_fills = bt["strategies"]["m7"]["fills"]
    m7_fill_id_ts_sorted = sorted(
        (int(f["filled_ts_ns"]), f["rfq_id"]) for f in m7_fills
    )

    # 1. Load rfq_trades & settlements (small)
    tr_tbl = pq.read_table(
        trade_files,
        columns=[
            "rfq_id",
            "requester_id",
            "condition_id",
            "leg_position_ids_json",
            "direction",
            "side",
            "blended_price_e6",
            "size_e6",
            "executed_at_ms",
            "recv_ts_ns",
        ],
    )
    tr_raw_rows = tr_tbl.num_rows
    df_tr = tr_tbl.to_pandas().drop_duplicates("rfq_id", keep="first").reset_index(drop=True)
    del tr_tbl

    st_tbl = pq.read_table(
        settle_files,
        columns=["condition_id", "payout_yes"],
    )
    st_raw_rows = st_tbl.num_rows
    df_st = st_tbl.to_pandas().drop_duplicates("condition_id", keep="last").reset_index(drop=True)
    del st_tbl

    traded_lids_lists = [json.loads(js) for js in df_tr["leg_position_ids_json"]]
    traded_pids = {pid for lids in traded_lids_lists for pid in lids}
    trade_id_ts_sorted = sorted(
        [(int(ts), rid) for ts, rid in zip(df_tr["recv_ts_ns"].tolist(), df_tr["rfq_id"].tolist())]
        + m7_fill_id_ts_sorted
    )
    tr_exec_ms = df_tr["executed_at_ms"].to_numpy(dtype=np.int64)
    px_arr = df_tr["blended_price_e6"].to_numpy(dtype=np.float64) / 1e6
    dir_arr = df_tr["direction"].to_numpy()
    tr_sides = df_tr["side"].tolist()
    _log(t0, f"Loaded trades ({len(df_tr):,}) & settlements ({len(df_st):,}); running Phase A")

    # 2. Run Phase A FIRST (main() stays at ~500 MB), then Phase B + leg_metadata in parallel
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=mp_ctx) as ex:
        req_futs = [
            ex.submit(_worker_rfq_requests, (chunk, trade_id_ts_sorted, [], bt_start_ns, bt_end_ns))
            for chunk in _time_chunks(req_files, 8)
        ]
        req_parts = [f.result() for f in req_futs]
        _log(t0, "Phase A done (rfq_requests); starting Phase B + Metadata")

        req_rows = sum(p["rows"] for p in req_parts)
        req_bytes = sum(p["bytes"] for p in req_parts)
        req_min_ns = min(p["min_ns"] for p in req_parts if p["min_ns"] > 0)
        req_max_ns = max(p["max_ns"] for p in req_parts)
        dur_hours = (req_max_ns - req_min_ns) / 3.6e12
        req_buy = sum(p["buy_cnt"] for p in req_parts)
        req_sell = sum(p["sell_cnt"] for p in req_parts)
        req_leg_cnt: Counter[int] = Counter()
        acct_totals: Counter[str] = Counter()
        hr_total: Counter[int] = Counter()
        hr_acct_merged: dict[int, dict[str, int]] = defaultdict(dict)
        req_matched: dict[str, tuple[int, int, int]] = {}
        samp_ex_l: list[int] = []
        samp_recv_l: list[int] = []
        samp_dl_l: list[int] = []
        for p in req_parts:
            req_leg_cnt.update(p["leg_cnt"])
            acct_totals.update(p["acct_cnt"])
            hr_total.update(p["hr_total"])
            for h, d_h in p["hr_acct"].items():
                tgt = hr_acct_merged[h]
                for acc, c in d_h.items():
                    tgt[acc] = tgt.get(acc, 0) + c
            req_matched.update(p["matched"])
            samp_ex_l.extend(p["samp_ex"])
            samp_recv_l.extend(p["samp_recv"])
            samp_dl_l.extend(p["samp_dl"])
        del req_parts
        gc.collect()

        trader_accts = set(df_tr["requester_id"].tolist())
        bots_500_set = {a for a, c in acct_totals.items() if a not in trader_accts and c > 500}
        bots_5k_set = {a for a, c in acct_totals.items() if a not in trader_accts and c >= 5000}
        hr_nb500: dict[int, int] = {}
        for h, tot_h in hr_total.items():
            d_h = hr_acct_merged.get(h, {})
            bot_h = sum(c for a, c in d_h.items() if a in bots_500_set)
            hr_nb500[h] = tot_h - bot_h
        del hr_acct_merged
        gc.collect()

        legs_futs = [ex.submit(_worker_rfq_legs, chunk) for chunk in _contiguous_chunks(legs_files, 8)]
        raw_futs = [ex.submit(_worker_metadata_scan, chunk) for chunk in _time_chunks(raw_files, MAX_WORKERS)]
        dec_futs = [
            ex.submit(_worker_paper_decisions, chunk)
            for chunk in _contiguous_chunks(paper_tables["rfq_decisions"], MAX_WORKERS)
        ]

        # Load leg_metadata in main() IN PARALLEL with Phase B workers
        meta_cols = [
            "leg_position_id",
            "leg_condition_id",
            "outcome_side",
            "event_id",
            "neg_risk_market_id",
            "category",
            "subtype",
            "entity",
            "direction_sign",
            "line_value",
            "slug",
            "title",
            "tags_json",
            "end_ts_ms",
            "is_live",
            "recv_ts_ns",
        ]
        lm_tbl = pq.read_table(meta_files, columns=meta_cols)
        meta_raw_rows = lm_tbl.num_rows
        traded_pa = pa.array(list(traded_pids), type=pa.string())
        lm_tr_tbl = lm_tbl.filter(pc.is_in(lm_tbl["leg_position_id"], value_set=traded_pa))
        causal_live_events: dict[str, list[tuple[int, bool]]] = defaultdict(list)
        for pid, rns, il in zip(
            lm_tr_tbl["leg_position_id"].to_pylist(),
            lm_tr_tbl["recv_ts_ns"].to_pylist(),
            lm_tr_tbl["is_live"].to_pylist(),
        ):
            causal_live_events[str(pid)].append((int(rns or 0) // 1_000_000, bool(il)))
        del lm_tr_tbl, traded_pa

        df_lm = lm_tbl.to_pandas()
        del lm_tbl
        pool.release_unused()
        df_lm = df_lm.sort_values("recv_ts_ns").drop_duplicates("leg_position_id", keep="last")
        gc.collect()

        meta_by_pid: dict[str, LegMeta] = {}
        parsed_by_pid: dict[str, ParsedLeg] = {}
        pid2cid: dict[str, str] = {}
        pid2sub_mirror: dict[str, tuple[str, str]] = {}
        mk_to_legs: dict[str, list[tuple[LegMeta, ParsedLeg]]] = defaultdict(list)
        cat_cats: Counter[str] = Counter()
        cond_to_pids: dict[str, set[str]] = defaultdict(set)

        for (
            pid_r, cid_r, os_r, ev_r, nrm_r, cat_r, sub_r, ent_r,
            ds_r, lv_r, slg_r, ttl_r, tgs_r, ets_r, il_r,
        ) in zip(
            df_lm["leg_position_id"].tolist(),
            df_lm["leg_condition_id"].tolist(),
            df_lm["outcome_side"].tolist(),
            df_lm["event_id"].tolist(),
            df_lm["neg_risk_market_id"].tolist(),
            df_lm["category"].tolist(),
            df_lm["subtype"].tolist(),
            df_lm["entity"].tolist(),
            df_lm["direction_sign"].tolist(),
            df_lm["line_value"].tolist(),
            df_lm["slug"].tolist(),
            df_lm["title"].tolist(),
            df_lm["tags_json"].tolist(),
            df_lm["end_ts_ms"].tolist(),
            df_lm["is_live"].tolist(),
        ):
            pid = str(pid_r)
            tags = tuple(json.loads(tgs_r)) if tgs_r else ()
            lv = None if (lv_r is None or (isinstance(lv_r, float) and math.isnan(lv_r))) else float(lv_r)
            m = LegMeta(
                leg_position_id=pid,
                leg_condition_id=str(cid_r or ""),
                outcome_side=str(os_r or ""),
                event_id=str(ev_r or ""),
                neg_risk_market_id=str(nrm_r or ""),
                category=str(cat_r or ""),
                subtype=str(sub_r or ""),
                entity=str(ent_r or ""),
                direction_sign=int(ds_r or 1),
                line_value=lv,
                slug=str(slg_r or ""),
                title=str(ttl_r or ""),
                tags=tags,
                is_live=bool(il_r),
                end_ts_ms=int(ets_r or 0),
            )
            pl = parse_leg_meta(m)
            meta_by_pid[pid] = m
            parsed_by_pid[pid] = pl
            cat_cats[m.category] += 1
            if m.leg_condition_id:
                pid2cid[pid] = m.leg_condition_id
                cond_to_pids[m.leg_condition_id].add(pid)
            sb_m = pl.clean_st if pl.clean_st in ("total", "btts", "moneyline", "spread") else "other"
            pid2sub_mirror[pid] = (sb_m, m.outcome_side)
            mk_to_legs[pl.match_key].append((m, pl))

        del df_lm
        gc.collect()

        causal_live_hist: dict[str, tuple[list[int], list[bool]]] = {}
        for pid, evs in causal_live_events.items():
            evs.sort(key=lambda x: x[0])
            causal_live_hist[pid] = ([x[0] for x in evs], [x[1] for x in evs])
        del causal_live_events

        pid_queries_set: dict[str, set[int]] = defaultdict(set)
        pid_max_stale: dict[str, int] = {}
        sg_2leg_indices: list[int] = []

        for idx, (lids, ts_ms) in enumerate(zip(traded_lids_lists, tr_exec_ms)):
            ts_i = int(ts_ms)
            for pid in lids:
                pid_queries_set[pid].add(ts_i)
                pid_max_stale[pid] = max(pid_max_stale.get(pid, 0), 300_000)
            if len(lids) == 2:
                p0, p1 = parsed_by_pid.get(lids[0]), parsed_by_pid.get(lids[1])
                if p0 and p1 and (p0.match_key == p1.match_key or (p0.event_id and p0.event_id == p1.event_id)):
                    sg_2leg_indices.append(idx)
                    if p0.sport == "soccer":
                        for sib_m, sib_pl in mk_to_legs.get(p0.match_key, ()):
                            if sib_pl.sign == 1:
                                pid_queries_set[sib_m.leg_position_id].add(ts_i)
                                pid_max_stale[sib_m.leg_position_id] = max(
                                    pid_max_stale.get(sib_m.leg_position_id, 0), 600_000
                                )

        pid_queries = {pid: sorted(ts_s) for pid, ts_s in pid_queries_set.items()}
        del pid_queries_set
        mirror_sample_set = set(snap_files[::120])
        _log(t0, f"Metadata ({meta_raw_rows:,} rows) & pid_queries ({len(pid_queries):,} pids) ready; waiting Phase B")

        legs_parts = [f.result() for f in legs_futs]
        raw_parts = [f.result() for f in raw_futs]
        dec_parts = [f.result() for f in dec_futs]
        _log(t0, "Phase B done (rfq_legs + raw_messages + paper_decisions)")

        # Phase C: leg_snapshots
        snap_futs = [
            ex.submit(
                _worker_leg_snapshots,
                (chunk, pid_queries, pid_max_stale, mirror_sample_set),
            )
            for chunk in _time_chunks(snap_files, 8)
        ]
        snap_parts = [f.result() for f in snap_futs]
        _log(t0, "Phase C done (leg_snapshots)")

        def _causal_is_live(pid: str, ts_ms: int) -> bool:
            hist = causal_live_hist.get(pid)
            if not hist:
                m = meta_by_pid.get(pid)
                return bool(m.is_live) if m else False
            ts_list, live_list = hist
            idx = bisect.bisect_right(ts_list, ts_ms) - 1
            return live_list[0] if idx < 0 else live_list[idx]

        def _kickoff_ms(pid: str) -> int:
            m = meta_by_pid.get(pid)
            if not m:
                return 0
            k = ev_k.get(m.event_id) or cond_k.get(m.leg_condition_id) or pid_k.get(pid) or 0
            em = m.end_ts_ms or 0
            return min(int(k), int(em)) if (k > 0 and em > 0) else int(k or em)

        snap_rows = sum(p["rows"] for p in snap_parts)
        snap_bytes = sum(p["bytes"] for p in snap_parts)
        snap_min_ns = min(p["min_ns"] for p in snap_parts if p["min_ns"] > 0)
        snap_max_ns = max(p["max_ns"] for p in snap_parts)
        best_snaps: dict[tuple[str, int], tuple[int, int, float, float, float, float]] = {}
        mirror_dfs: list[pd.DataFrame] = []
        for p in snap_parts:
            for k, v in p["best_snaps"].items():
                prev = best_snaps.get(k)
                if prev is None or (v[0], v[1]) > (prev[0], prev[1]):
                    best_snaps[k] = v
            if not p["mirror_df"].empty:
                mirror_dfs.append(p["mirror_df"])
        del snap_parts
        gc.collect()

        # Dispatch parallel M7 scoring for same-game trades BEFORE closing worker pool
        cg_rows: list[tuple[int, float, float, float]] = []
        sg_trade_meta: dict[int, tuple[float, float, float, float]] = {}
        worker_sg_tasks: list[list[tuple[int, int, list[LegMeta], list[float], bool, dict[str, LegBook]]]] = [
            [] for _ in range(MAX_WORKERS)
        ]
        worker_mks_needed: list[set[str]] = [set() for _ in range(MAX_WORKERS)]
        worker_seen_buckets: list[dict[tuple[str, int], int]] = [{} for _ in range(MAX_WORKERS)]
        order_idx = np.argsort(tr_exec_ms, kind="mergesort")

        for idx_np in order_idx:
            idx = int(idx_np)
            lids = traded_lids_lists[idx]
            ts_i = int(tr_exec_ms[idx])
            px_yes = float(px_arr[idx]) if tr_sides[idx] == "YES" else (1.0 - float(px_arr[idx]))
            if not (0.005 < px_yes < 0.995):
                continue

            metas: list[LegMeta] = []
            probs: list[float] = []
            sps: list[float] = []
            ages: list[int] = []
            ok = True
            for pid in lids:
                m = meta_by_pid.get(pid)
                sn = best_snaps.get((pid, ts_i))
                if m is None or sn is None:
                    ok = False
                    break
                age = ts_i - sn[0]
                if age > 300_000 or sn[3] > 0.25 or sn[3] <= 0.0:
                    ok = False
                    break
                if _causal_is_live(pid, ts_i):
                    ok = False
                    break
                ko = _kickoff_ms(pid)
                if m.category == "sports" and ko > 0 and ts_i >= ko:
                    ok = False
                    break
                metas.append(m)
                probs.append(sn[2])
                sps.append(sn[3])
                ages.append(age)
            if not ok:
                continue

            mks_list = [parsed_by_pid[pid].match_key for pid in lids]
            evs_list = [parsed_by_pid[pid].event_id for pid in lids if parsed_by_pid[pid].event_id]
            has_se_fast = len(set(mks_list)) < len(mks_list) or len(set(evs_list)) < len(evs_list)
            mean_sp_c = float(np.mean(sps)) * 100.0
            max_sp = max(sps)
            max_age = max(ages)
            if not has_se_fast:
                fair_p = math.prod(min(1.0 - 1e-4, max(1e-4, float(p))) for p in probs)
                mm_spread_c = (px_yes - fair_p) * 100.0 if dir_arr[idx] == "BUY" else (fair_p - px_yes) * 100.0
                if abs(mm_spread_c) <= 25.0:
                    cg_rows.append((max_age, max_sp, mean_sp_c, mm_spread_c))
            else:
                mk_cnt = Counter(mks_list)
                sg_mks = sorted(mk for mk, c in mk_cnt.items() if c >= 2)
                primary_mk = sg_mks[0] if sg_mks else mks_list[0]
                wid = hash(primary_mk) % MAX_WORKERS
                has_sg_soccer = any(
                    mk_cnt[parsed_by_pid[pid].match_key] >= 2 and parsed_by_pid[pid].sport == "soccer"
                    for pid in lids
                )
                lb_map: dict[str, LegBook] = {}
                if has_sg_soccer:
                    bucket = (ts_i * 1_000_000) // (600 * 1_000_000_000)
                    seen_b = worker_seen_buckets[wid]
                    seq_no = len(worker_sg_tasks[wid])
                    for m_leg in metas:
                        pl_leg = parsed_by_pid[m_leg.leg_position_id]
                        mk = pl_leg.match_key
                        if pl_leg.sport != "soccer":
                            continue
                        worker_mks_needed[wid].add(mk)
                        last_seq = seen_b.get((mk, bucket))
                        if last_seq is not None and (seq_no - last_seq) < 512:
                            continue
                        seen_b[(mk, bucket)] = seq_no
                        for sm, _ in mk_to_legs.get(mk, ()):
                            ssn = best_snaps.get((sm.leg_position_id, ts_i))
                            if ssn is not None:
                                lb_map[sm.leg_position_id] = LegBook(
                                    leg_position_id=sm.leg_position_id,
                                    best_bid=ssn[4],
                                    best_ask=ssn[5],
                                    vwap_mid_100=ssn[2],
                                    vwap_mid_250=ssn[2],
                                    microprice=ssn[2],
                                    spread=ssn[3],
                                    exchange_ts_ms=ssn[0],
                                    recv_ts_ns=ts_i * 1_000_000,
                                    observed_ts_ns=ts_i * 1_000_000,
                                )
                worker_sg_tasks[wid].append((idx, ts_i, metas, probs, has_sg_soccer, lb_map))
                sg_trade_meta[idx] = (px_yes, max_age, max_sp, mean_sp_c)

        sg_futs = [
            ex.submit(
                _worker_sg_m7,
                (worker_sg_tasks[w], {mk: [x[0] for x in mk_to_legs.get(mk, ())] for mk in worker_mks_needed[w]}),
            )
            for w in range(MAX_WORKERS)
            if worker_sg_tasks[w]
        ]
        sg_parts = [f.result() for f in sg_futs]
        _log(t0, "Parallel SG M7 pricing done")

    # -----------------------------------------------------------------------
    # Post-pool accounting & cleanup (Phase A results already extracted)
    # -----------------------------------------------------------------------
    legs_rows = sum(p["rows"] for p in legs_parts)
    legs_bytes = sum(p["bytes"] for p in legs_parts)
    legs_pid_cnt: Counter[str] = Counter()
    for p in legs_parts:
        legs_pid_cnt.update(p["pid_counts"])
    del legs_parts

    raw_rows = sum(p["rows"] for p in raw_parts)
    raw_bytes = sum(p["bytes"] for p in raw_parts)
    raw_min_ns = min(p["min_ns"] for p in raw_parts if p["min_ns"] > 0)
    raw_max_ns = max(p["max_ns"] for p in raw_parts)
    del raw_parts

    dec_n = sum(p["n_rows"] for p in dec_parts)
    dec_acc = sum(p["n_acc"] for p in dec_parts)
    dec_reasons: Counter[str] = Counter()
    for p in dec_parts:
        dec_reasons.update(p["reasons"])
    dec_evals = np.concatenate([p["evals"] for p in dec_parts if len(p["evals"]) > 0])
    dec_slacks = np.concatenate([p["slacks"] for p in dec_parts if len(p["slacks"]) > 0])
    del dec_parts
    gc.collect()

    mirror_df_all = pd.concat(mirror_dfs, ignore_index=True) if mirror_dfs else pd.DataFrame()
    if not mirror_df_all.empty:
        mirror_df_all["cid"] = mirror_df_all["leg_position_id"].map(pid2cid)
        mirror_df_all = mirror_df_all.dropna(subset=["cid"])
    mirror_audit = _compute_mirror_metrics(mirror_df_all, pid2sub_mirror)
    del mirror_dfs, mirror_df_all
    gc.collect()
    _log(t0, "Mirror audit done; starting competing MM + Tab 4 validation")

    # 3. Inventory of remaining normalized / paper / historical tables
    def _table_stat(paths: list[str], raw_df_rows: int = 0) -> dict[str, Any]:
        b = sum(Path(p).stat().st_size for p in paths)
        r = raw_df_rows or sum(pq.read_metadata(p).num_rows for p in paths)
        return {
            "files": len(paths),
            "bytes": b,
            "gib": round(b / (1024**3), 3),
            "gb": round(b / 1e9, 3),
            "mb": round(b / (1024**2), 2),
            "rows": int(r),
        }

    tr_stat = _table_stat(trade_files, tr_raw_rows)
    tr_stat["unique_rows"] = int(len(df_tr))
    tr_stat["min_recv_ts_ns"] = int(df_tr["recv_ts_ns"].min())
    tr_stat["max_recv_ts_ns"] = int(df_tr["recv_ts_ns"].max())

    st_stat = _table_stat(settle_files, st_raw_rows)
    st_stat["unique_conditions"] = int(len(df_st))

    meta_stat = _table_stat(meta_files, meta_raw_rows)
    meta_stat["unique_legs"] = int(len(meta_by_pid))
    meta_stat["unique_conditions"] = int(len(cond_to_pids))

    probe_stat = _table_stat(probe_files)
    paper_inv = {tbl: _table_stat(paths) for tbl, paths in paper_tables.items()}

    hist_inv: dict[str, Any] = {}
    for label, sub in (
        ("jan_may", ROOT / "data" / "historical_sports_5m_jan_may" / "normalized"),
        ("jun_dec", ROOT / "data" / "historical_sports_5m" / "normalized"),
    ):
        if sub.is_dir():
            s_files = [str(p) for p in sorted((sub / "leg_snapshots").rglob("*.parquet"))]
            m_files = [str(p) for p in sorted((sub / "leg_metadata").rglob("*.parquet"))]
            s_st = _table_stat(s_files)
            m_st = _table_stat(m_files)
            hist_inv[label] = {"bars": s_st["rows"], "bars_bytes": s_st["bytes"], "meta_rows": m_st["rows"]}
    hist_total_bars = sum(v["bars"] for v in hist_inv.values())
    hist_total_bytes = sum(v["bars_bytes"] for v in hist_inv.values())
    hist_1m_dir = ROOT / "data" / "historical_1m" / "normalized"
    hist_1m_bars = 0
    if (hist_1m_dir / "leg_snapshots").is_dir():
        hist_1m_bars = sum(pq.read_metadata(p).num_rows for p in (hist_1m_dir / "leg_snapshots").rglob("*.parquet"))

    # 4. Tab 2 EDA Computations
    total_accts = len(acct_totals)
    real_traders_rfqs = sum(acct_totals.get(a, 0) for a in trader_accts)
    bots_500_rfqs = sum(acct_totals[a] for a in bots_500_set)
    bots_5k_rfqs = sum(acct_totals[a] for a in bots_5k_set)
    casual_500_accts = total_accts - len(trader_accts) - len(bots_500_set)
    casual_500_rfqs = req_rows - real_traders_rfqs - bots_500_rfqs
    casual_5k_accts = total_accts - len(trader_accts) - len(bots_5k_set)
    casual_5k_rfqs = req_rows - real_traders_rfqs - bots_5k_rfqs

    zf_buckets = [
        ("1–10 RFQs", 1, 10),
        ("11–100 RFQs", 11, 100),
        ("101–500 RFQs", 101, 500),
        ("501–4,999 RFQs", 501, 4999),
        ("≥5,000 RFQs", 5000, 10**12),
    ]
    zero_fill_buckets = []
    for lbl, lo, hi in zf_buckets:
        accts_b = [c for a, c in acct_totals.items() if a not in trader_accts and lo <= c <= hi]
        zero_fill_buckets.append({
            "bucket": lbl,
            "accounts": len(accts_b),
            "acct_pct": round(100.0 * len(accts_b) / max(1, total_accts), 2),
            "rfqs": sum(accts_b),
            "rfq_pct": round(100.0 * sum(accts_b) / max(1, req_rows), 2),
        })

    df_tr_settled = df_tr.merge(df_st[["condition_id", "payout_yes"]], on="condition_id", how="inner")
    n_trades = len(df_tr)
    n_settled_trades = len(df_tr_settled)
    n_open_trades = n_trades - n_settled_trades
    yes_win_pct = float((df_tr_settled["payout_yes"] > 0.5).mean() * 100.0) if n_settled_trades else 0.0

    sh_arr = df_tr["size_e6"].to_numpy(dtype=np.float64) / 1e6
    is_buy = dir_arr == "BUY"
    is_sell = dir_arr == "SELL"
    cash_arr = sh_arr * px_arr
    coll_arr = np.where(is_buy, sh_arr * (1.0 - px_arr), sh_arr * px_arr)

    buy_cash = float(cash_arr[is_buy].sum())
    sell_cash = float(cash_arr[is_sell].sum())
    tot_cash = buy_cash + sell_cash
    buy_coll = float(coll_arr[is_buy].sum())
    sell_coll = float(coll_arr[is_sell].sum())
    tot_coll = buy_coll + sell_coll

    hr_tr: Counter[int] = Counter(int(x) for x in (df_tr["recv_ts_ns"].to_numpy(dtype=np.int64) // 3_600_000_000_000))
    all_hrs = sorted(hr_total.keys())
    hr_labels = [datetime.fromtimestamp(h * 3600, tz=UTC).strftime("%m-%d %Hh") for h in all_hrs]
    hr_tot_vals = [int(hr_total[h]) for h in all_hrs]
    hr_nb500_vals = [int(hr_nb500.get(h, 0)) for h in all_hrs]
    hr_tr_vals = [int(hr_tr.get(h, 0)) for h in all_hrs]
    hr_secs = []
    for h in all_hrs:
        h_start = h * 3_600_000_000_000
        h_end = (h + 1) * 3_600_000_000_000
        eff_lo = max(h_start, req_min_ns)
        eff_hi = min(h_end, req_max_ns)
        hr_secs.append(max(60.0, (eff_hi - eff_lo) / 1e9))
    hr_rps = [round(cnt / sec, 2) for cnt, sec in zip(hr_tot_vals, hr_secs)]
    hr_nb_rps = [round(cnt / sec, 2) for cnt, sec in zip(hr_nb500_vals, hr_secs)]

    lat_s_list = []
    for rid, tr_rns in zip(df_tr["rfq_id"].tolist(), df_tr["recv_ts_ns"].tolist()):
        m = req_matched.get(rid)
        if m is not None:
            dt_s = (int(tr_rns) - m[1]) / 1e9
            if 0.0 <= dt_s <= 60.0:
                lat_s_list.append(dt_s)
    lat_arr = np.array(lat_s_list, dtype=np.float64)
    hist_edges = [4.0 + 0.5 * i for i in range(41)]
    hist_counts, _ = np.histogram(lat_arr, bins=hist_edges)
    lat_q = _quantiles(lat_arr, [0, 10, 25, 50, 75, 90, 95, 99, 100])

    p_edges = [0.1 * i for i in range(11)]
    buy_p_hist, _ = np.histogram(px_arr[is_buy], bins=p_edges)
    sell_p_hist, _ = np.histogram(px_arr[is_sell], bins=p_edges)

    cat_mtypes_cnt: Counter[str] = Counter()
    for pl in parsed_by_pid.values():
        cat_mtypes_cnt[_classify_market_bucket(pl)] += 1

    rfq_legs_mtype_cnt: Counter[str] = Counter()
    rfq_legs_no_under = 0
    rfq_legs_matched_meta = 0
    for pid, cnt in legs_pid_cnt.items():
        pl = parsed_by_pid.get(pid)
        if pl is not None:
            rfq_legs_matched_meta += cnt
            rfq_legs_mtype_cnt[_classify_market_bucket(pl)] += cnt
            if pl.sign == -1:
                rfq_legs_no_under += cnt

    tr_sport_cnt: Counter[str] = Counter()
    tr_leg_sz_cnt: Counter[int] = Counter()
    tr_mtype_cnt: Counter[str] = Counter()
    tr_settled_mtype_cnt: Counter[str] = Counter()
    tr_total_legs = 0
    tr_no_under_legs = 0
    tr_settled_legs = 0
    settled_cids = set(df_st["condition_id"].tolist())
    tr_cids = df_tr["condition_id"].tolist()

    for lids, cid in zip(traded_lids_lists, tr_cids):
        nl = len(lids)
        tr_leg_sz_cnt[nl if nl < 6 else 6] += 1
        sports_in_tr = set()
        is_set = cid in settled_cids
        for pid in lids:
            tr_total_legs += 1
            if is_set:
                tr_settled_legs += 1
            pl = parsed_by_pid.get(pid)
            if pl is not None:
                sports_in_tr.add(pl.sport)
                bkt = _classify_market_bucket(pl)
                tr_mtype_cnt[bkt] += 1
                if is_set:
                    tr_settled_mtype_cnt[bkt] += 1
                if pl.sign == -1:
                    tr_no_under_legs += 1
        if len(sports_in_tr) == 1:
            sp_lbl = _fmt_sport_label(next(iter(sports_in_tr)))
        elif len(sports_in_tr) > 1:
            sp_lbl = "Mixed Sports"
        else:
            sp_lbl = "Other"
        tr_sport_cnt[sp_lbl] += 1

    # 5. Competing MM spreads vs M7 & 144h Live Same-Game Validation (using precomputed SG M7 cache)
    tight_cg_diffs: list[float] = []
    tight_sg_diffs: list[float] = []
    tight_all_diffs: list[float] = []
    wide_cg_diffs: list[float] = []
    wide_sg_diffs: list[float] = []
    all_leg_spreads: list[float] = []

    for max_age, max_sp, mean_sp_c, mm_spread_c in cg_rows:
        all_leg_spreads.append(mean_sp_c)
        wide_cg_diffs.append(mm_spread_c)
        if max_age <= 60_000 and max_sp <= 0.12:
            tight_all_diffs.append(mm_spread_c)
            tight_cg_diffs.append(mm_spread_c)

    sg_m7_cache: dict[int, tuple[float, bool]] = {}
    for part in sg_parts:
        for idx, fair_p, has_se, has_contr, has_unmod in part:
            sg_m7_cache[idx] = (fair_p, has_unmod)
            if has_contr:
                continue
            px_yes, max_age, max_sp, mean_sp_c = sg_trade_meta[idx]
            mm_spread_c = (px_yes - fair_p) * 100.0 if dir_arr[idx] == "BUY" else (fair_p - px_yes) * 100.0
            if abs(mm_spread_c) > 25.0:
                continue
            all_leg_spreads.append(mean_sp_c)
            if has_se:
                wide_sg_diffs.append(mm_spread_c)
            else:
                wide_cg_diffs.append(mm_spread_c)
            if max_age <= 60_000 and max_sp <= 0.12:
                tight_all_diffs.append(mm_spread_c)
                if has_se:
                    tight_sg_diffs.append(mm_spread_c)
                else:
                    tight_cg_diffs.append(mm_spread_c)

    sp_bin_edges = [-100.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 100.0]
    sp_bin_labels = ["<−2¢", "−2..−1", "−1..0", "0..+0.5", "+0.5..1", "+1..2", "+2..3", "+3..5", "+5..10", ">+10¢"]
    sp_hist, _ = np.histogram(np.array(tight_all_diffs, dtype=np.float64), bins=sp_bin_edges)
    _log(t0, f"Competing MM spreads done ({len(tight_all_diffs):,} tight fills)")

    # 144h Live Same-Game Trade-Time Validation (Tab 4: M0, M1, M7)
    sg_rows: list[dict[str, Any]] = []
    cid_to_payout = dict(zip(df_st["condition_id"], df_st["payout_yes"]))
    sg_2leg_sorted = sorted(sg_2leg_indices, key=lambda i: int(tr_exec_ms[i]))
    calibrator_tab4 = Soccer4DCalibrator(bucket_seconds=600, max_entries=2048)

    for idx in sg_2leg_sorted:
        lids = traded_lids_lists[idx]
        ts_i = int(tr_exec_ms[idx])
        p0_id, p1_id = lids[0], lids[1]
        m0_leg, pl0 = meta_by_pid.get(p0_id), parsed_by_pid.get(p0_id)
        m1_leg, pl1 = meta_by_pid.get(p1_id), parsed_by_pid.get(p1_id)
        if not m0_leg or not m1_leg or not pl0 or not pl1:
            continue
        sn0 = best_snaps.get((p0_id, ts_i))
        sn1 = best_snaps.get((p1_id, ts_i))
        if sn0 is None or sn1 is None or max(sn0[3], sn1[3]) > 0.05:
            continue
        if _causal_is_live(p0_id, ts_i) or _causal_is_live(p1_id, ts_i):
            continue
        ko0, ko1 = _kickoff_ms(p0_id), _kickoff_ms(p1_id)
        if (m0_leg.category == "sports" and ko0 > 0 and ts_i >= ko0) or (
            m1_leg.category == "sports" and ko1 > 0 and ts_i >= ko1
        ):
            continue

        p1, p2 = sn0[2], sn1[2]
        px = float(px_arr[idx])
        px_yes = px if tr_sides[idx] == "YES" else (1.0 - px)
        if px_yes > min(p1, p2) + 0.03 or px_yes < max(0.0, p1 + p2 - 1.0) - 0.03:
            continue

        p_m0 = float(p1 * p2)
        p_m1 = float(price_empirical_copula([m0_leg, m1_leg], [p1, p2], compute_sensitivities=False).fair_prob)
        cached_m7 = sg_m7_cache.get(idx)
        if cached_m7 is not None:
            p_m7, unmod_flag = cached_m7
        else:
            lb_map_t4: dict[str, LegBook] = {}
            if pl0.sport == "soccer":
                for sm, _ in mk_to_legs.get(pl0.match_key, ()):
                    ssn = best_snaps.get((sm.leg_position_id, ts_i))
                    if ssn is not None:
                        lb_map_t4[sm.leg_position_id] = LegBook(
                            leg_position_id=sm.leg_position_id,
                            best_bid=ssn[4],
                            best_ask=ssn[5],
                            vwap_mid_100=ssn[2],
                            vwap_mid_250=ssn[2],
                            microprice=ssn[2],
                            spread=ssn[3],
                            exchange_ts_ms=ssn[0],
                            recv_ts_ns=ts_i * 1_000_000,
                            observed_ts_ns=ts_i * 1_000_000,
                        )
            res_m7 = price_combo_m7(
                [m0_leg, m1_leg],
                [p1, p2],
                calibrator=calibrator_tab4,
                match_legs_provider=lambda mk_arg: [x[0] for x in mk_to_legs.get(mk_arg, ())],
                leg_books=lb_map_t4 if lb_map_t4 else None,
                now_ns=ts_i * 1_000_000,
                mode="m7",
                compute_sensitivities=False,
            )
            p_m7, unmod_flag = float(res_m7.fair_prob), bool(res_m7.has_unmodeled_se)
        cid = str(df_tr["condition_id"].iloc[idx])
        y_out = cid_to_payout.get(cid)
        same_ev = int(bool(m0_leg.event_id) and m0_leg.event_id == m1_leg.event_id)
        st_pair = "+".join(sorted([pl0.clean_st, pl1.clean_st]))
        sg_rows.append({
            "sport": pl0.sport,
            "st_pair": st_pair,
            "same_ev_id": same_ev,
            "px": round(px_yes, 5),
            "p_m0": round(p_m0, 5),
            "p_m1": round(p_m1, 5),
            "p_m7": round(p_m7, 5),
            "y": None if y_out is None else float(y_out > 0.5),
            "unmodeled": unmod_flag,
        })

    sg_df = pd.DataFrame(sg_rows)
    _log(t0, f"Tab 4 live SG validation done ({len(sg_df):,} clean pairs)")

    def _model_price_metrics(sub: pd.DataFrame) -> dict[str, Any]:
        if len(sub) == 0:
            return {}
        px_v = sub["px"].to_numpy(dtype=np.float64)
        out_m: dict[str, Any] = {"n": int(len(sub))}
        for mk, col in (("m0_naive", "p_m0"), ("m1_empirical", "p_m1"), ("m7_physics", "p_m7")):
            pv = sub[col].to_numpy(dtype=np.float64)
            err_c = (pv - px_v) * 100.0
            abs_c = np.abs(err_c)
            out_m[mk] = {
                "mae_cents": round(float(np.mean(abs_c)), 3),
                "rmse_cents": round(float(np.sqrt(np.mean(err_c**2))), 3),
                "bias_cents": round(float(np.mean(err_c)), 3),
                "p50_abs_cents": round(float(np.percentile(abs_c, 50)), 3),
                "p90_abs_cents": round(float(np.percentile(abs_c, 90)), 3),
                "p95_abs_cents": round(float(np.percentile(abs_c, 95)), 3),
                "p99_abs_cents": round(float(np.percentile(abs_c, 99)), 3),
            }
        return out_m

    sg_segments = []
    for seg_lbl, sub in (
        ("ALL Clean Live Same-Game 2-Leg", sg_df),
        ("Soccer (incl. No/Under & 1H+Full)", sg_df[sg_df["sport"] == "soccer"]),
        ("Esports BO3 (0-train)", sg_df[sg_df["sport"] == "esports"]),
        ("NBA / NFL / NHL", sg_df[sg_df["sport"].isin(["nba", "nfl", "nhl"])]),
        ("Rescued Split event_id (same match_key)", sg_df[sg_df["same_ev_id"] == 0]),
    ):
        if len(sub) == 0:
            continue
        m = _model_price_metrics(sub)
        m0_mae = m["m0_naive"]["mae_cents"]
        m1_mae = m["m1_empirical"]["mae_cents"]
        m7_mae = m["m7_physics"]["mae_cents"]
        sg_segments.append({
            "segment": seg_lbl,
            "n": m["n"],
            "m0_mae_c": m0_mae,
            "m1_mae_c": m1_mae,
            "m7_mae_c": m7_mae,
            "m0_rmse_c": m["m0_naive"]["rmse_cents"],
            "m1_rmse_c": m["m1_empirical"]["rmse_cents"],
            "m7_rmse_c": m["m7_physics"]["rmse_cents"],
            "m7_vs_m1_pct": round((m7_mae - m1_mae) / max(m1_mae, 1e-6) * 100.0, 1),
        })

    sg_set = sg_df.dropna(subset=["y"]).copy()
    settled_metrics: dict[str, Any] = {"n_settled": int(len(sg_set))}
    if len(sg_set) > 0:
        yv = sg_set["y"].to_numpy(dtype=np.float64)
        settled_metrics["actual_win_rate"] = round(float(np.mean(yv)), 5)
        for mk, col in (("m0_naive", "p_m0"), ("m1_empirical", "p_m1"), ("m7_physics", "p_m7")):
            pv = np.clip(sg_set[col].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
            brier = float(np.mean((pv - yv) ** 2))
            ll = float(-np.mean(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv)))
            settled_metrics[mk] = {
                "brier": round(brier, 5),
                "logloss": round(ll, 5),
                "mean_pred": round(float(np.mean(pv)), 5),
            }
        cal_bins = []
        edges_cal = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
        lbls_cal = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]
        for lo, hi, lbl in zip(edges_cal[:-1], edges_cal[1:], lbls_cal):
            bsub = sg_set[(sg_set["p_m7"] >= lo) & (sg_set["p_m7"] < hi)]
            if len(bsub) > 0:
                cal_bins.append({
                    "bin": lbl,
                    "n": int(len(bsub)),
                    "m0_pred": round(float(bsub["p_m0"].mean()), 4),
                    "m1_pred": round(float(bsub["p_m1"].mean()), 4),
                    "m7_pred": round(float(bsub["p_m7"].mean()), 4),
                    "actual": round(float(bsub["y"].mean()), 4),
                })
        settled_metrics["calibration_bins"] = cal_bins

    pair_breakdown = []
    for (sp, stp), grp in sg_df.groupby(["sport", "st_pair"]):
        if len(grp) < 5:
            continue
        m = _model_price_metrics(grp)
        pair_breakdown.append({
            "label": f"{sp}: {stp} (n={len(grp)})",
            "sport": str(sp),
            "st_pair": str(stp),
            "n": int(len(grp)),
            "m0_mae_c": m["m0_naive"]["mae_cents"],
            "m1_mae_c": m["m1_empirical"]["mae_cents"],
            "m7_mae_c": m["m7_physics"]["mae_cents"],
            "m0_rmse_c": m["m0_naive"]["rmse_cents"],
            "m7_rmse_c": m["m7_physics"]["rmse_cents"],
        })
    pair_breakdown.sort(key=lambda r: r["m0_mae_c"])

    scatter_df = sg_df
    if len(scatter_df) > 2500:
        step = len(scatter_df) / 2500.0
        scatter_df = sg_df.iloc[[int(i * step) for i in range(2500)]]

    # 6. Tokyo-vs-London Timestamp Correction Audit
    valid_sl_mask = ~np.isnan(dec_slacks)
    sl_valid = dec_slacks[valid_sl_mask]
    ev_valid = dec_evals[valid_sl_mask]
    dec_one_way = 400.0 - sl_valid
    dec_p10_wire = float(np.percentile(dec_one_way, 10)) if len(dec_one_way) else 118.6
    dec_jitter = np.maximum(0.0, dec_one_way - dec_p10_wire)
    dec_london_rec = (400.0 - 8.0) - dec_jitter
    dec_london_exec = dec_london_rec - 8.0 - ev_valid

    eval_p50 = float(np.percentile(dec_evals, 50)) if len(dec_evals) else 0.75
    eval_p95 = float(np.percentile(dec_evals, 95)) if len(dec_evals) else 3.10
    eval_p99 = float(np.percentile(dec_evals, 99)) if len(dec_evals) else 6.27

    live_paper_timing = {
        "n_decisions": int(dec_n),
        "n_with_slack": int(len(sl_valid)),
        "eval_ms": _quantiles(dec_evals, [10, 25, 50, 75, 90, 95, 99, 100]),
        "arrival_slack_ms": _quantiles(sl_valid, [1, 5, 10, 25, 50, 75, 90, 95, 99]),
        "p10_tokyo_wire_ms": round(dec_p10_wire, 3),
        "tokyo_receipt_late_count": int(np.sum(sl_valid <= 0.0)),
        "tokyo_receipt_late_pct": round(float(np.mean(sl_valid <= 0.0) * 100.0), 3),
        "tokyo_exec_late_actual_eval_count": int(np.sum(sl_valid <= dec_p10_wire + ev_valid)),
        "tokyo_exec_late_actual_eval_pct": round(float(np.mean(sl_valid <= dec_p10_wire + ev_valid) * 100.0), 3),
        "tokyo_exec_late_1ms_pct": round(float(np.mean(sl_valid <= dec_p10_wire + 1.0) * 100.0), 3),
        "tokyo_exec_late_5ms_pct": round(float(np.mean(sl_valid <= dec_p10_wire + 5.0) * 100.0), 3),
        "london_receipt_late_count": int(np.sum(dec_london_rec <= 0.0)),
        "london_receipt_late_pct": round(float(np.mean(dec_london_rec <= 0.0) * 100.0), 3),
        "london_exec_late_actual_eval_count": int(np.sum(dec_london_exec <= 0.0)),
        "london_exec_late_actual_eval_pct": round(float(np.mean(dec_london_exec <= 0.0) * 100.0), 3),
    }

    f_dws, f_lags, f_slacks, f_settled, f_rpnl, f_epnl = [], [], [], [], [], []
    for f in m7_fills:
        m = req_matched.get(f["rfq_id"])
        if m is None:
            continue
        ex_ms, rn_ns, dl_ms = m
        f_dws.append(dl_ms - ex_ms)
        f_lags.append(rn_ns / 1e6 - ex_ms)
        f_slacks.append(dl_ms - rn_ns / 1e6)
        f_settled.append(bool(f["settled"]))
        f_rpnl.append(float(f["realized_pnl"]))
        f_epnl.append(float(f["exp_edge"]))

    fa_dw = np.array(f_dws, dtype=np.float64)
    fa_lag = np.array(f_lags, dtype=np.float64)
    fa_sl = np.array(f_slacks, dtype=np.float64)
    fa_set = np.array(f_settled, dtype=bool)
    fa_r = np.array(f_rpnl, dtype=np.float64)
    fa_e = np.array(f_epnl, dtype=np.float64)

    f_p10_wire = float(np.percentile(fa_lag, 10))
    f_jitter = np.maximum(0.0, fa_lag - f_p10_wire)
    f_london_rec_sl = (fa_dw - 8.0) - f_jitter

    eval_scenarios = [
        ("eval_1ms", 1.0),
        ("eval_p50", round(eval_p50, 3)),
        ("eval_5ms", 5.0),
        ("eval_p95", round(eval_p95, 3)),
        ("eval_p99", round(eval_p99, 3)),
    ]

    def _mask_pnl(mask: np.ndarray) -> dict[str, Any]:
        return {
            "count": int(np.sum(mask)),
            "pct": round(float(np.mean(mask) * 100.0), 2),
            "settled_count": int(np.sum(mask & fa_set)),
            "realized_pnl": round(float(fa_r[mask & fa_set].sum()), 2),
            "exp_all_pnl": round(float(fa_e[mask].sum()), 2),
            "exp_settled_pnl": round(float(fa_e[mask & fa_set].sum()), 2),
        }

    tokyo_exec_sens: dict[str, Any] = {}
    london_exec_sens: dict[str, Any] = {}
    for s_key, ev_ms_val in eval_scenarios:
        t_late_mask = fa_sl <= (f_p10_wire + ev_ms_val)
        l_late_mask = (f_london_rec_sl - 8.0 - ev_ms_val) <= 0.0
        tokyo_exec_sens[s_key] = {
            "eval_ms_used": ev_ms_val,
            "return_wire_ms": round(f_p10_wire, 3),
            "late": _mask_pnl(t_late_mask),
            "ontime": _mask_pnl(~t_late_mask),
        }
        london_exec_sens[s_key] = {
            "eval_ms_used": ev_ms_val,
            "return_wire_ms": 8.0,
            "late": _mask_pnl(l_late_mask),
            "ontime": _mask_pnl(~l_late_mask),
        }

    s_ex = np.array(samp_ex_l, dtype=np.float64)
    s_rn = np.array(samp_recv_l, dtype=np.float64)
    s_dl = np.array(samp_dl_l, dtype=np.float64)
    s_dw = s_dl - s_ex
    s_lag = s_rn / 1e6 - s_ex
    s_sl = s_dl - s_rn / 1e6
    s_p10_wire = float(np.percentile(s_lag, 10)) if len(s_lag) else 115.0
    s_jitter = np.maximum(0.0, s_lag - s_p10_wire)
    s_london_rec_sl = (s_dw - 8.0) - s_jitter

    # 7. Assemble live_eda_summary.json
    infra = desk_state.get("infra") or {}
    primary_st = desk_state.get("primary") or {}
    cap_sat_asym = sweeps.get("capital_saturation_asym") or []
    cap_250 = next((r for r in cap_sat_asym if abs(r.get("initial_cash", 0) - 250_000.0) < 1.0), {})
    cap_500 = next((r for r in cap_sat_asym if abs(r.get("initial_cash", 0) - 500_000.0) < 1.0), {})
    n_conds_2tok = sum(1 for pids in cond_to_pids.values() if len(pids) == 2)

    out: dict[str, Any] = {
        "generated_utc": _ts_utc(time.time_ns()),
        "runtime_s": 0.0,
        "inventory": {
            "live_normalized": {
                "rfq_requests": {
                    "files": len(req_files),
                    "bytes": req_bytes,
                    "gib": round(req_bytes / (1024**3), 3),
                    "gb": round(req_bytes / 1e9, 3),
                    "rows": int(req_rows),
                    "min_recv_ts_ns": int(req_min_ns),
                    "max_recv_ts_ns": int(req_max_ns),
                    "min_utc": _ts_utc(req_min_ns),
                    "max_utc": _ts_utc(req_max_ns),
                    "duration_hours": round(dur_hours, 2),
                },
                "rfq_legs": {
                    "files": len(legs_files),
                    "bytes": legs_bytes,
                    "gib": round(legs_bytes / (1024**3), 3),
                    "gb": round(legs_bytes / 1e9, 3),
                    "rows": int(legs_rows),
                },
                "rfq_trades": tr_stat,
                "settlements": st_stat,
                "leg_metadata": meta_stat,
                "leg_snapshots": {
                    "files": len(snap_files),
                    "bytes": snap_bytes,
                    "gib": round(snap_bytes / (1024**3), 3),
                    "gb": round(snap_bytes / 1e9, 3),
                    "rows": int(snap_rows),
                    "min_recv_ts_ns": int(snap_min_ns),
                    "max_recv_ts_ns": int(snap_max_ns),
                },
                "probe_quotes": probe_stat,
            },
            "live_raw": {
                "raw_messages": {
                    "files": len(raw_files),
                    "bytes": raw_bytes,
                    "gib": round(raw_bytes / (1024**3), 3),
                    "gb": round(raw_bytes / 1e9, 3),
                    "rows": int(raw_rows),
                    "min_recv_ts_ns": int(raw_min_ns),
                    "max_recv_ts_ns": int(raw_max_ns),
                    "min_utc": _ts_utc(raw_min_ns),
                    "max_utc": _ts_utc(raw_max_ns),
                }
            },
            "total_live_bytes": req_bytes + legs_bytes + tr_stat["bytes"] + st_stat["bytes"] + meta_stat["bytes"] + snap_bytes + probe_stat["bytes"] + raw_bytes,
            "total_live_gib": round((req_bytes + legs_bytes + tr_stat["bytes"] + st_stat["bytes"] + meta_stat["bytes"] + snap_bytes + probe_stat["bytes"] + raw_bytes) / (1024**3), 2),
            "total_live_gb": round((req_bytes + legs_bytes + tr_stat["bytes"] + st_stat["bytes"] + meta_stat["bytes"] + snap_bytes + probe_stat["bytes"] + raw_bytes) / 1e9, 2),
            "paper_live": paper_inv,
            "historical_5m": {
                **hist_inv,
                "total_bars": hist_total_bars,
                "total_bytes": hist_total_bytes,
                "total_gib": round(hist_total_bytes / (1024**3), 3),
                "total_mb": round(hist_total_bytes / (1024**2), 1),
                "unique_legs": 33863,
                "historical_1m_bars": hist_1m_bars,
            },
        },
        "tab2_eda": {
            "window": {
                "min_utc": _ts_utc(req_min_ns),
                "max_utc": _ts_utc(req_max_ns),
                "duration_hours": round(dur_hours, 2),
                "total_rfqs": int(req_rows),
                "non_bot_rfqs_gt500": int(req_rows - bots_500_rfqs),
                "non_bot_rfqs_ge5000": int(req_rows - bots_5k_rfqs),
                "total_legs": int(legs_rows),
                "unique_trades": int(n_trades),
                "settled_trades": int(n_settled_trades),
                "open_trades": int(n_open_trades),
                "settled_pct": round(100.0 * n_settled_trades / max(1, n_trades), 2),
                "yes_win_rate_pct": round(yes_win_pct, 2),
                "no_win_rate_pct": round(100.0 - yes_win_pct, 2),
                "total_cash_usd": round(tot_cash, 2),
                "total_collateral_usd": round(tot_coll, 2),
            },
            "accounts": {
                "total_accounts": total_accts,
                "real_traders": {
                    "accounts": len(trader_accts),
                    "acct_pct": round(100.0 * len(trader_accts) / max(1, total_accts), 2),
                    "rfqs": int(real_traders_rfqs),
                    "rfq_pct": round(100.0 * real_traders_rfqs / max(1, req_rows), 2),
                    "trades": int(n_trades),
                    "trade_pct": 100.0,
                },
                "bots_gt500": {
                    "accounts": len(bots_500_set),
                    "acct_pct": round(100.0 * len(bots_500_set) / max(1, total_accts), 2),
                    "rfqs": int(bots_500_rfqs),
                    "rfq_pct": round(100.0 * bots_500_rfqs / max(1, req_rows), 2),
                },
                "bots_ge5000": {
                    "accounts": len(bots_5k_set),
                    "acct_pct": round(100.0 * len(bots_5k_set) / max(1, total_accts), 2),
                    "rfqs": int(bots_5k_rfqs),
                    "rfq_pct": round(100.0 * bots_5k_rfqs / max(1, req_rows), 2),
                },
                "casual_le500": {
                    "accounts": casual_500_accts,
                    "acct_pct": round(100.0 * casual_500_accts / max(1, total_accts), 2),
                    "rfqs": int(casual_500_rfqs),
                    "rfq_pct": round(100.0 * casual_500_rfqs / max(1, req_rows), 2),
                },
                "casual_lt5000": {
                    "accounts": casual_5k_accts,
                    "acct_pct": round(100.0 * casual_5k_accts / max(1, total_accts), 2),
                    "rfqs": int(casual_5k_rfqs),
                    "rfq_pct": round(100.0 * casual_5k_rfqs / max(1, req_rows), 2),
                },
                "zero_fill_buckets": zero_fill_buckets,
                "funnel": [
                    {"stage": "Stored RFQs", "count": int(req_rows), "pct_of_rfqs": 100.0},
                    {
                        "stage": "Non-Bot RFQs (>500 cutoff)",
                        "count": int(req_rows - bots_500_rfqs),
                        "pct_of_rfqs": round(100.0 * (req_rows - bots_500_rfqs) / max(1, req_rows), 2),
                    },
                    {
                        "stage": "Executed Trades",
                        "count": int(n_trades),
                        "pct_of_nonbot_gt500": round(100.0 * n_trades / max(1, req_rows - bots_500_rfqs), 4),
                    },
                    {
                        "stage": "Settled Trades",
                        "count": int(n_settled_trades),
                        "pct_of_trades": round(100.0 * n_settled_trades / max(1, n_trades), 2),
                    },
                    {
                        "stage": "Open Trades",
                        "count": int(n_open_trades),
                        "pct_of_trades": round(100.0 * n_open_trades / max(1, n_trades), 2),
                    },
                ],
            },
            "hourly_cadence": {
                "hours_utc": hr_labels,
                "epoch_hours": all_hrs,
                "rfq_total": hr_tot_vals,
                "rfq_per_s": hr_rps,
                "rfq_non_bot_gt500": hr_nb500_vals,
                "rfq_non_bot_per_s": hr_nb_rps,
                "trades": hr_tr_vals,
                "min_rps": round(min(hr_rps), 1) if hr_rps else 0.0,
                "max_rps": round(max(hr_rps), 1) if hr_rps else 0.0,
                "mean_rps": round(float(np.mean(hr_rps)), 1) if hr_rps else 0.0,
                "p50_rps": round(float(np.median(hr_rps)), 1) if hr_rps else 0.0,
                "min_trades_hr": min(hr_tr_vals) if hr_tr_vals else 0,
                "max_trades_hr": max(hr_tr_vals) if hr_tr_vals else 0,
                "mean_trades_hr": round(float(np.mean(hr_tr_vals)), 1) if hr_tr_vals else 0.0,
            },
            "buy_sell_split": {
                "rfq_buy_count": int(req_buy),
                "rfq_sell_count": int(req_sell),
                "rfq_buy_pct": round(100.0 * req_buy / max(1, req_buy + req_sell), 2),
                "rfq_sell_pct": round(100.0 * req_sell / max(1, req_buy + req_sell), 2),
                "trade_buy_count": int(np.sum(is_buy)),
                "trade_sell_count": int(np.sum(is_sell)),
                "trade_buy_pct": round(100.0 * float(np.mean(is_buy)), 2),
                "trade_sell_pct": round(100.0 * float(np.mean(is_sell)), 2),
                "cash_buy_usd": round(buy_cash, 2),
                "cash_sell_usd": round(sell_cash, 2),
                "total_cash_usd": round(tot_cash, 2),
                "cash_buy_pct": round(100.0 * buy_cash / max(1e-9, tot_cash), 2),
                "cash_sell_pct": round(100.0 * sell_cash / max(1e-9, tot_cash), 2),
                "collateral_buy_usd": round(buy_coll, 2),
                "collateral_sell_usd": round(sell_coll, 2),
                "total_collateral_usd": round(tot_coll, 2),
                "buy_median_cash_usd": round(float(np.median(cash_arr[is_buy])), 2),
                "sell_median_cash_usd": round(float(np.median(cash_arr[is_sell])), 2),
                "median_ticket_usd": round(float(np.median(cash_arr)), 2),
                "p99_ticket_usd": round(float(np.percentile(cash_arr, 99)), 2),
                "all_side_yes_pct": round(100.0 * float((df_tr["side"] == "YES").mean()), 2),
            },
            "rfq_to_trade_latency": {
                "matched_count": int(len(lat_arr)),
                "total_trades": int(n_trades),
                "match_rate_pct": round(100.0 * len(lat_arr) / max(1, n_trades), 2),
                "min_s": lat_q.get("min", 0.0),
                "p10_s": lat_q.get("p10", 0.0),
                "p25_s": lat_q.get("p25", 0.0),
                "p50_s": lat_q.get("p50", 0.0),
                "p75_s": lat_q.get("p75", 0.0),
                "p90_s": lat_q.get("p90", 0.0),
                "p95_s": lat_q.get("p95", 0.0),
                "p99_s": lat_q.get("p99", 0.0),
                "max_s": lat_q.get("max", 0.0),
                "p99_ttl_anchor_s": round(lat_q.get("p99", 0.0), 2),
                "recommended_ttl_s": 25.0,
                "hist_edges_s": hist_edges,
                "hist_counts": [int(c) for c in hist_counts],
            },
            "clearing_prices_and_spreads": {
                "price_bin_labels": ["0–.1", ".1–.2", ".2–.3", ".3–.4", ".4–.5", ".5–.6", ".6–.7", ".7–.8", ".8–.9", ".9–1"],
                "buy_price_counts": [int(c) for c in buy_p_hist],
                "sell_price_counts": [int(c) for c in sell_p_hist],
                "buy_median_price": round(float(np.median(px_arr[is_buy])), 4),
                "sell_median_price": round(float(np.median(px_arr[is_sell])), 4),
                "buy_lt_010_pct": round(float(np.mean(px_arr[is_buy] < 0.10) * 100.0), 2),
                "sell_ge_090_count": int(np.sum(px_arr[is_sell] >= 0.90)),
                "sell_ge_090_pct": round(float(np.mean(px_arr[is_sell] >= 0.90) * 100.0), 2),
                "competing_mm_spread_tight": {
                    "n": len(tight_all_diffs),
                    "cross_game_n": len(tight_cg_diffs),
                    "same_game_n": len(tight_sg_diffs),
                    "overall_median_cents": round(float(np.median(tight_all_diffs)), 3) if tight_all_diffs else None,
                    "cross_game_median_cents": round(float(np.median(tight_cg_diffs)), 3) if tight_cg_diffs else None,
                    "same_game_median_cents": round(float(np.median(tight_sg_diffs)), 3) if tight_sg_diffs else None,
                    "same_game_mean_cents": round(float(np.mean(tight_sg_diffs)), 3) if tight_sg_diffs else None,
                    "bin_labels": sp_bin_labels,
                    "bin_counts": [int(c) for c in sp_hist],
                },
                "competing_mm_spread_wide": {
                    "n": len(wide_cg_diffs) + len(wide_sg_diffs),
                    "cross_game_n": len(wide_cg_diffs),
                    "same_game_n": len(wide_sg_diffs),
                    "cross_game_median_cents": round(float(np.median(wide_cg_diffs)), 3) if wide_cg_diffs else None,
                    "same_game_median_cents": round(float(np.median(wide_sg_diffs)), 3) if wide_sg_diffs else None,
                },
                "median_leg_spread_cents": round(float(np.median(all_leg_spreads)), 3) if all_leg_spreads else None,
                "mean_leg_spread_cents": round(float(np.mean(all_leg_spreads)), 3) if all_leg_spreads else None,
            },
            "catalog_and_sports": {
                "catalog_unique_legs": int(len(meta_by_pid)),
                "catalog_unique_conditions": int(len(cond_to_pids)),
                "catalog_categories": {str(k): int(v) for k, v in cat_cats.items()},
                "catalog_sports_pct": round(100.0 * int(cat_cats.get("sports", 0)) / max(1, len(meta_by_pid)), 2),
                "catalog_geo_pol_pct": round(
                    100.0 * (int(cat_cats.get("geopolitics", 0)) + int(cat_cats.get("politics", 0)) + int(cat_cats.get("other", 0))) / max(1, len(meta_by_pid)),
                    2,
                ),
                "executed_sport_mix": [
                    {"sport": sp, "count": int(c), "pct": round(100.0 * c / max(1, n_trades), 2)}
                    for sp, c in tr_sport_cnt.most_common()
                ],
                "executed_sports_pct": round(
                    100.0 * sum(c for sp, c in tr_sport_cnt.items() if sp not in ("Geopolitics", "Politics", "Crypto", "Other")) / max(1, n_trades),
                    3,
                ),
                "combo_leg_counts": {
                    "labels": ["2 legs", "3 legs", "4 legs", "5 legs", "6+ legs"],
                    "rfq_counts": [int(req_leg_cnt.get(k, 0)) for k in (2, 3, 4, 5, 6)],
                    "rfq_pct": [round(100.0 * req_leg_cnt.get(k, 0) / max(1, req_rows), 2) for k in (2, 3, 4, 5, 6)],
                    "trade_counts": [int(tr_leg_sz_cnt.get(k, 0)) for k in (2, 3, 4, 5, 6)],
                    "trade_pct": [round(100.0 * tr_leg_sz_cnt.get(k, 0) / max(1, n_trades), 2) for k in (2, 3, 4, 5, 6)],
                },
            },
            "market_types": {
                "labels": MARKET_TYPE_BUCKETS,
                "catalog_counts": [int(cat_mtypes_cnt.get(b, 0)) for b in MARKET_TYPE_BUCKETS],
                "catalog_pct": [round(100.0 * cat_mtypes_cnt.get(b, 0) / max(1, len(meta_by_pid)), 2) for b in MARKET_TYPE_BUCKETS],
                "rfq_leg_counts": [int(rfq_legs_mtype_cnt.get(b, 0)) for b in MARKET_TYPE_BUCKETS],
                "rfq_leg_pct": [round(100.0 * rfq_legs_mtype_cnt.get(b, 0) / max(1, rfq_legs_matched_meta), 2) for b in MARKET_TYPE_BUCKETS],
                "total_executed_legs": int(tr_total_legs),
                "executed_leg_counts": [int(tr_mtype_cnt.get(b, 0)) for b in MARKET_TYPE_BUCKETS],
                "executed_leg_pct": [round(100.0 * tr_mtype_cnt.get(b, 0) / max(1, tr_total_legs), 2) for b in MARKET_TYPE_BUCKETS],
                "total_settled_legs": int(tr_settled_legs),
                "settled_leg_counts": [int(tr_settled_mtype_cnt.get(b, 0)) for b in MARKET_TYPE_BUCKETS],
                "settled_leg_pct": [round(100.0 * tr_settled_mtype_cnt.get(b, 0) / max(1, tr_settled_legs), 2) for b in MARKET_TYPE_BUCKETS],
            },
        },
        "no_under_mirror_audit": {
            "leg_metadata_unique_legs": int(len(meta_by_pid)),
            "leg_metadata_unique_conditions": int(len(cond_to_pids)),
            "conditions_with_2_tokens": int(n_conds_2tok),
            "pairing_pct": round(100.0 * n_conds_2tok / max(1, len(cond_to_pids)), 4),
            "rfq_legs_total": int(legs_rows),
            "rfq_legs_matched_meta": int(rfq_legs_matched_meta),
            "rfq_legs_no_under_count": int(rfq_legs_no_under),
            "rfq_legs_no_under_pct": round(100.0 * rfq_legs_no_under / max(1, rfq_legs_matched_meta), 2),
            "rfq_trades_total_legs": int(tr_total_legs),
            "rfq_trades_no_under_count": int(tr_no_under_legs),
            "rfq_trades_no_under_pct": round(100.0 * tr_no_under_legs / max(1, tr_total_legs), 2),
            **mirror_audit,
        },
        "tokyo_vs_london_audit": {
            "m7_replay_286_fills": {
                "matched_fills": int(len(fa_lag)),
                "total_fills": int(len(m7_fills)),
                "settled_fills": int(np.sum(fa_set)),
                "deadline_window_ms": {"min": float(fa_dw.min()), "max": float(fa_dw.max())},
                "one_way_lag_ms": _quantiles(fa_lag, [0, 10, 25, 50, 75, 90, 95, 100]),
                "receipt_slack_ms": _quantiles(fa_sl, [0, 1, 5, 10, 25, 50, 75, 90, 95, 100]),
                "tokyo_p10_wire_ms": round(f_p10_wire, 3),
                "tokyo_receipt_late": _mask_pnl(fa_sl <= 0.0),
                "tokyo_receipt_ontime": _mask_pnl(fa_sl > 0.0),
                "tokyo_executable_late_by_eval": tokyo_exec_sens,
                "london_counterfactual": {
                    "region": "eu-west-2",
                    "assumed_rtt_ms": 16.0,
                    "assumed_one_way_ms": 8.0,
                    "london_receipt_late": _mask_pnl(f_london_rec_sl <= 0.0),
                    "london_receipt_ontime": _mask_pnl(f_london_rec_sl > 0.0),
                    "london_executable_late_by_eval": london_exec_sens,
                },
            },
            "replay_124h_rfq_sample": {
                "sample_size": int(len(s_lag)),
                "deadline_window_ms": {"min": float(s_dw.min()), "max": float(s_dw.max())} if len(s_dw) else {},
                "one_way_lag_ms": _quantiles(s_lag, [0, 10, 25, 50, 75, 90, 95, 99, 100]),
                "receipt_slack_ms": _quantiles(s_sl, [1, 5, 10, 25, 50, 75, 90, 95, 99]),
                "tokyo_p10_wire_ms": round(s_p10_wire, 3),
                "tokyo_receipt_late_pct": round(float(np.mean(s_sl <= 0.0) * 100.0), 3),
                "tokyo_exec_late_eval_p50_pct": round(float(np.mean(s_sl <= s_p10_wire + eval_p50) * 100.0), 3),
                "tokyo_exec_late_eval_1ms_pct": round(float(np.mean(s_sl <= s_p10_wire + 1.0) * 100.0), 3),
                "tokyo_exec_late_eval_5ms_pct": round(float(np.mean(s_sl <= s_p10_wire + 5.0) * 100.0), 3),
                "tokyo_exec_late_eval_p95_pct": round(float(np.mean(s_sl <= s_p10_wire + eval_p95) * 100.0), 3),
                "london_receipt_late_pct": round(float(np.mean(s_london_rec_sl <= 0.0) * 100.0), 3),
                "london_exec_late_eval_p50_pct": round(float(np.mean((s_london_rec_sl - 8.0 - eval_p50) <= 0.0) * 100.0), 3),
                "london_exec_late_eval_1ms_pct": round(float(np.mean((s_london_rec_sl - 8.0 - 1.0) <= 0.0) * 100.0), 3),
                "london_exec_late_eval_5ms_pct": round(float(np.mean((s_london_rec_sl - 8.0 - 5.0) <= 0.0) * 100.0), 3),
                "london_exec_late_eval_p95_pct": round(float(np.mean((s_london_rec_sl - 8.0 - eval_p95) <= 0.0) * 100.0), 3),
            },
            "live_paper_desk_a50b49e7": live_paper_timing,
        },
        "replay_vs_paper_and_infra": {
            "desk_a50b49e7_decisions": {
                "n_rows": int(dec_n),
                "accepted_count": int(dec_acc),
                "quote_rate_pct": round(100.0 * dec_acc / max(1, dec_n), 2),
                "reasons": {k: int(v) for k, v in sorted(dec_reasons.items(), key=lambda kv: -kv[1])},
                "eval_ms_quantiles": live_paper_timing["eval_ms"],
                "slack_quantiles": live_paper_timing["arrival_slack_ms"],
                "desk_state_infra": infra,
                "desk_state_primary_counts": primary_st.get("counts") or {},
                "desk_state_primary_rejects": primary_st.get("rejects") or {},
            },
            "dec12_divergence_reference": {
                "window": "2026-12-12 01:00-02:00 UTC",
                "paper_unique_rfqs": 577189,
                "recorder_unique_rfqs": 830511,
                "shared_rfqs": 558364,
                "paper_only_rfqs": 18825,
                "recorder_only_rfqs": 272147,
                "paper_median_lag_s": 1.31,
                "paper_p95_lag_s": 13.71,
                "paper_receipt_late_pct": 64.2,
                "recorder_receipt_late_pct": 1.44,
                "reconnect_gaps": 21,
                "gap_duration_s": 456,
                "gap_rfqs": 102789,
                "rate_limit_recorder_only_rfqs": 169173,
                "rate_limit_requesters": 81,
                "dec14_metadata_cache_misses": 10584,
                "old_ledger_fills": 580,
                "old_ledger_linkage_exact": 383,
                "reconstructed_guard_on_pnl": 58.61,
                "shared_id_replay_guard_on_pnl": -3.01,
            },
            "host_infra": _host_infra_stats(),
            "parameter_derivations": {
                "median_leg_spread_cents": round(float(np.median(all_leg_spreads)), 3) if all_leg_spreads else None,
                "adj_liq_anchor_cents": round(0.25 * float(np.median(all_leg_spreads)), 3) if all_leg_spreads else None,
                "cross_game_competing_median_cents": round(float(np.median(tight_cg_diffs)), 3) if tight_cg_diffs else None,
                "same_game_competing_median_cents": round(float(np.median(tight_sg_diffs)), 3) if tight_sg_diffs else None,
                "rfq_to_trade_p99_s": round(lat_q.get("p99", 0.0), 2),
                "quote_ttl_s": 25.0,
                "cap_250k_asym_exp_all_usd": round(float((cap_250.get("summary") or {}).get("exp_pnl_all_usd", 0.0)), 2),
                "cap_500k_asym_exp_all_usd": round(float((cap_500.get("summary") or {}).get("exp_pnl_all_usd", 0.0)), 2),
                "cap_500k_asym_exec_util_pct": round(
                    float((cap_500.get("summary") or {}).get("peak_exec_locked_usd", 0.0)) / 500_000.0 * 100.0, 2
                ),
            },
        },
        "tab4_live_same_game_validation": {
            "filter_description": "144h clean pre-game 2-leg same-game trades (trigger='rfq_arrival', causal write_ts_ns<=executed_at_ms, age<=300s, max_spread<=5c, causal is_live=False, pre-kickoff, px_yes within Frechet+/-3c)",
            "n_total_2leg_same_game": int(len(sg_2leg_indices)),
            "n_clean": int(len(sg_df)),
            "overall_vs_price": _model_price_metrics(sg_df),
            "segments_vs_price": sg_segments,
            "settled_outcome_metrics": settled_metrics,
            "pair_type_breakdown": pair_breakdown,
            "scatter_sample": {
                "n_total": int(len(sg_df)),
                "n_shown": int(len(scatter_df)),
                "px": scatter_df["px"].tolist() if len(scatter_df) else [],
                "p_m0": scatter_df["p_m0"].tolist() if len(scatter_df) else [],
                "p_m1": scatter_df["p_m1"].tolist() if len(scatter_df) else [],
                "p_m7": scatter_df["p_m7"].tolist() if len(scatter_df) else [],
                "sport": scatter_df["sport"].tolist() if len(scatter_df) else [],
                "st_pair": scatter_df["st_pair"].tolist() if len(scatter_df) else [],
                "same_ev_id": scatter_df["same_ev_id"].tolist() if len(scatter_df) else [],
            },
            "line_3051_stats": {
                "catalog_sports_pct": round(100.0 * int(cat_cats.get("sports", 0)) / max(1, len(meta_by_pid)), 2),
                "executed_sports_pct": round(
                    100.0 * sum(c for sp, c in tr_sport_cnt.items() if sp not in ("Geopolitics", "Politics", "Crypto", "Other")) / max(1, n_trades),
                    3,
                ),
                "top_sports": [
                    {"sport": sp, "count": int(c), "pct": round(100.0 * c / max(1, n_trades), 1)}
                    for sp, c in tr_sport_cnt.most_common(6)
                ],
                "top_market_types": [
                    {"type": b, "count": int(tr_mtype_cnt.get(b, 0)), "pct": round(100.0 * tr_mtype_cnt.get(b, 0) / max(1, tr_total_legs), 1)}
                    for b in sorted(MARKET_TYPE_BUCKETS, key=lambda x: -tr_mtype_cnt.get(x, 0))[:6]
                ],
                "n_clean_sg": int(len(sg_df)),
            },
        },
    }

    out["runtime_s"] = round(time.time() - t0, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB) in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
