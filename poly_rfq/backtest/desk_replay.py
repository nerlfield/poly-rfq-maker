"""Replay the paper desk from normalized listener captures, in information arrival order.

The capture contains on-demand CLOB snapshots. A snapshot records when the
book last changed (recv_ts_ns) and when the listener saw it (write_ts_ns).
Only the latter can make the observation available to the replay. The former
still controls staleness and the trailing price range.
"""

from __future__ import annotations

import heapq
import json
import math
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from poly_rfq.config import AppConfig, PricingConfig, configure_desk_pricing
from poly_rfq.execution.paper_desk import StrategyTracker
from poly_rfq.execution.rate_limit import RequesterBotFilter
from poly_rfq.feeds.catalog import MarketCatalog
from poly_rfq.feeds.clob_ws import mirror_leg_book
from poly_rfq.feeds.rfq_ws import BoundedLRU
from poly_rfq.pricing.correlation import _JumpWindow
from poly_rfq.pricing.leg_fair import _is_valid_prob, bounded_book_mid
from poly_rfq.pricing.physics import Soccer4DCalibrator, extract_match_key
from poly_rfq.types import FeedGap, LegBook, LegMeta, RFQRequest, RFQTrade, Settlement

DeskEvent = tuple[int, Settlement | LegMeta | FeedGap | LegBook | RFQRequest | RFQTrade]
DecisionCallback = Callable[[RFQRequest, dict[str, Any]], None]

# The order also breaks ties. Arrival snapshots precede the RFQ that triggered them.
_TABLES = {
    "settlements": Settlement,
    "leg_metadata": LegMeta,
    "feed_gaps": FeedGap,
    "leg_snapshots": LegBook,
    "rfq_requests": RFQRequest,
    "rfq_trades": RFQTrade,
}


@lru_cache(maxsize=65536)
def _parse_str_tuple(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(json.loads(raw))


@lru_cache(maxsize=4096)
def _parse_float_tuple(raw: str | None) -> tuple[float, ...]:
    if not raw:
        return ()
    return tuple(json.loads(raw))


def _col_min_int(reader: pq.ParquetFile, col_name: str) -> int | None:
    if col_name not in reader.schema_arrow.names or reader.num_row_groups == 0:
        return None
    idx = reader.schema_arrow.names.index(col_name)
    mins: list[int] = []
    for i in range(reader.num_row_groups):
        stats = reader.metadata.row_group(i).column(idx).statistics
        if stats is None or not stats.has_min_max:
            return None
        mins.append(int(stats.min))
    return min(mins) if mins else None


def _file_min_available_ns(path: Path, table: str) -> int:
    """Lower bound on the earliest available_ns emitted by one Parquet part (metadata-only)."""
    with pq.ParquetFile(path) as reader:
        if reader.metadata.num_rows == 0:
            return 1 << 62
        r_min = _col_min_int(reader, "recv_ts_ns")
        if r_min is None:
            return 0
        if table == "leg_snapshots":
            w_min = _col_min_int(reader, "write_ts_ns")
            return max(r_min, w_min) if w_min is not None else r_min
        if table == "settlements":
            res_min = _col_min_int(reader, "resolved_at_ms")
            return max(r_min, res_min * 1_000_000) if res_min is not None else r_min
        return r_min


_TABLE_COLUMNS: dict[str, list[str]] = {
    "rfq_requests": [
        "recv_ts_ns",
        "rfq_id",
        "requestor_public_id",
        "condition_id",
        "leg_position_ids_json",
        "direction",
        "side",
        "size_unit",
        "requested_value_e6",
        "submission_deadline_ms",
        "observed_jump_3m",
        "jump_history_complete",
        "ws_healthy",
    ],
    "leg_snapshots": [
        "recv_ts_ns",
        "write_ts_ns",
        "ws_verified_ns",
        "trigger",
        "leg_position_id",
        "best_bid",
        "best_ask",
        "vwap_mid_100",
        "vwap_mid_250",
        "microprice",
        "bid_depth_100",
        "ask_depth_100",
    ],
    "leg_metadata": [
        "recv_ts_ns",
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
        "combo_status",
        "end_ts_ms",
        "is_live",
        "half_split_prob",
    ],
    "rfq_trades": [
        "recv_ts_ns",
        "rfq_id",
        "requester_id",
        "condition_id",
        "leg_position_ids_json",
        "direction",
        "side",
        "blended_price_e6",
        "size_e6",
        "executed_at_ms",
    ],
    "settlements": [
        "recv_ts_ns",
        "condition_id",
        "rfq_id",
        "leg_position_ids_json",
        "leg_outcomes_json",
        "payout_yes",
        "payout_no",
        "settlement_mode",
        "resolved_at_ms",
    ],
}


def _load_kickoff_times(data_dir: str | Path) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    """Load causal pre-match kickoff lookup if present (`data/live/kickoff_times.json`)."""
    p = Path(data_dir) / "kickoff_times.json"
    if not p.is_file():
        return {}, {}, {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return (
        {str(k): int(v) for k, v in (raw.get("event_kickoff_ms") or {}).items() if v},
        {str(k): int(v) for k, v in (raw.get("cond_kickoff_ms") or {}).items() if v},
        {str(k): int(v) for k, v in (raw.get("pid_kickoff_ms") or {}).items() if v},
    )


def _part_events(
    path: Path,
    table: str,
    priority: int,
    kickoffs: tuple[dict[str, int], dict[str, int], dict[str, int]] | None = None,
) -> Iterator[tuple[int, int, Any]]:
    """Sort one listener part, including keep-last metadata rows that can arrive out of order."""
    pf = pq.ParquetFile(path)
    want = _TABLE_COLUMNS.get(table)
    if want is not None:
        avail_names = set(pf.schema_arrow.names)
        cols = [c for c in want if c in avail_names]
        data = pf.read(columns=cols, use_threads=False)
    else:
        data = pf.read(use_threads=False)
    if data.num_rows == 0:
        return
    clock = data["recv_ts_ns"]
    if table == "leg_snapshots":
        # leg_book_to_snapshot_record stamps write_ts_ns with the trigger time.
        # An old book first recorded at trade confirmation must never price the request.
        if pc.any(pc.fill_null(pc.less_equal(data["write_ts_ns"], 0), True)).as_py():
            raise ValueError(f"Missing snapshot observation time in {path}")
        clock = pc.max_element_wise(clock, data["write_ts_ns"])
    elif table == "settlements":
        clock = pc.max_element_wise(clock, pc.multiply(data["resolved_at_ms"], 1_000_000))

    data = data.append_column("available_ns", clock)
    if table == "leg_snapshots":
        # A trade snapshot at a tied timestamp belongs after the request.
        late = pc.equal(data["trigger"], "rfq_trade")
        data = data.append_column("late", late).sort_by(
            [("available_ns", "ascending"), ("late", "ascending")]
        )
    else:
        data = data.sort_by([("available_ns", "ascending")])

    avail = data["available_ns"].to_pylist()
    if table == "feed_gaps":
        for row in data.to_pylist():
            yield row["recv_ts_ns"], priority, FeedGap(row["kind"], _parse_str_tuple(row["leg_position_ids_json"]))
    elif table == "rfq_requests":
        parse_legs = _parse_str_tuple
        req_cls = RFQRequest
        c_req_pub = (
            data["requestor_public_id"].to_pylist()
            if "requestor_public_id" in data.column_names
            else [""] * len(avail)
        )
        def optional_column(name):
            return data[name].to_pylist() if name in data.column_names else [None] * len(avail)

        for av, rid, req_pub, cond, legs_s, dirc, side, unit, val, dl, recv, jump, complete, ws_ok in zip(
            avail,
            data["rfq_id"].to_pylist(),
            c_req_pub,
            data["condition_id"].to_pylist(),
            data["leg_position_ids_json"].to_pylist(),
            data["direction"].to_pylist(),
            data["side"].to_pylist(),
            data["size_unit"].to_pylist(),
            data["requested_value_e6"].to_pylist(),
            data["submission_deadline_ms"].to_pylist(),
            data["recv_ts_ns"].to_pylist(),
            optional_column("observed_jump_3m"),
            optional_column("jump_history_complete"),
            optional_column("ws_healthy"),
            strict=True,
        ):
            if (jump is None) != (complete is None) or (jump is not None and not 0 <= jump <= 1):
                raise ValueError("Invalid observed jump fields")
            yield (
                av,
                priority,
                req_cls(
                    rfq_id=rid,
                    requestor_public_id=req_pub or "",
                    condition_id=cond,
                    yes_position_id="",
                    no_position_id="",
                    leg_position_ids=parse_legs(legs_s),
                    direction=dirc,
                    side=side,
                    size_unit=unit,
                    requested_value_e6=val,
                    submission_deadline_ms=dl,
                    observed_jump_3m=jump,
                    jump_history_complete=complete,
                    ws_healthy=ws_ok,
                    exchange_ts_ms=0,
                    recv_ts_ns=recv,
                    conn_id="",
                    session_id="",
                ),
            )
    elif table == "leg_snapshots":
        late_rank = len(_TABLES)
        book_cls = LegBook
        for av, is_late, pid, bid, ask, v100, v250, micro, bd, ad, recv, proof, written in zip(
            avail,
            data["late"].to_pylist(),
            data["leg_position_id"].to_pylist(),
            data["best_bid"].to_pylist(),
            data["best_ask"].to_pylist(),
            data["vwap_mid_100"].to_pylist(),
            data["vwap_mid_250"].to_pylist(),
            data["microprice"].to_pylist(),
            data["bid_depth_100"].to_pylist(),
            data["ask_depth_100"].to_pylist(),
            data["recv_ts_ns"].to_pylist(),
            data["ws_verified_ns"].to_pylist() if "ws_verified_ns" in data.column_names else [None] * len(avail),
            data["write_ts_ns"].to_pylist(),
            strict=True,
        ):
            if proof not in (None, 0, written):
                raise ValueError("Invalid WS verification clock")
            yield (
                av,
                late_rank if is_late else priority,
                book_cls(
                    leg_position_id=pid,
                    best_bid=bid,
                    best_ask=ask,
                    vwap_mid_100=v100,
                    vwap_mid_250=v250,
                    microprice=micro,
                    bid_depth_100=bd,
                    ask_depth_100=ad,
                    spread=(ask - bid) if (bid is not None and ask is not None) else None,
                    last_trade_price=None,
                    tick_size=0.01,
                    exchange_ts_ms=0,
                    recv_ts_ns=recv,
                    conn_id="",
                    ws_verified_ns=proof,
                ),
            )
    elif table == "leg_metadata":
        parse_tags = _parse_str_tuple
        meta_cls = LegMeta
        ev_k, cond_k, pid_k = kickoffs if kickoffs is not None else ({}, {}, {})
        for (
            av, pid, cid, side, ev, nr, cat, sub, ent, sgn, line, slug, title, tags_s, stat, end_ms, live, half
        ) in zip(
            avail,
            data["leg_position_id"].to_pylist(),
            data["leg_condition_id"].to_pylist(),
            data["outcome_side"].to_pylist(),
            data["event_id"].to_pylist(),
            data["neg_risk_market_id"].to_pylist(),
            data["category"].to_pylist(),
            data["subtype"].to_pylist(),
            data["entity"].to_pylist(),
            data["direction_sign"].to_pylist(),
            data["line_value"].to_pylist(),
            data["slug"].to_pylist(),
            data["title"].to_pylist(),
            data["tags_json"].to_pylist(),
            data["combo_status"].to_pylist(),
            data["end_ts_ms"].to_pylist(),
            data["is_live"].to_pylist(),
            data["half_split_prob"].to_pylist(),
            strict=True,
        ):
            if slug and slug.lower().startswith("cfb-"):
                cat = "sports"
            if cat == "sports":
                k_ms = ev_k.get(ev) or cond_k.get(cid) or pid_k.get(pid) or 0
                if k_ms > 0:
                    end_ms = min(end_ms, k_ms) if end_ms > 0 else k_ms
            yield (
                av,
                priority,
                meta_cls(
                    leg_position_id=pid,
                    leg_condition_id=cid,
                    outcome_side=side,
                    event_id=ev,
                    neg_risk_market_id=nr,
                    category=cat,
                    subtype=sub,
                    entity=ent,
                    direction_sign=sgn,
                    line_value=line,
                    slug=slug,
                    title=title,
                    tags=parse_tags(tags_s),
                    combo_status=stat,
                    end_ts_ms=end_ms,
                    is_live=live,
                    half_split_prob=half,
                ),
            )
    elif table == "rfq_trades":
        parse_legs = _parse_str_tuple
        trd_cls = RFQTrade
        for av, rid, req, cond, legs_s, dirc, side, px, sz, ex, recv in zip(
            avail,
            data["rfq_id"].to_pylist(),
            data["requester_id"].to_pylist(),
            data["condition_id"].to_pylist(),
            data["leg_position_ids_json"].to_pylist(),
            data["direction"].to_pylist(),
            data["side"].to_pylist(),
            data["blended_price_e6"].to_pylist(),
            data["size_e6"].to_pylist(),
            data["executed_at_ms"].to_pylist(),
            data["recv_ts_ns"].to_pylist(),
            strict=True,
        ):
            yield (
                av,
                priority,
                trd_cls(
                    rfq_id=rid,
                    requester_id=req,
                    condition_id=cond,
                    leg_position_ids=parse_legs(legs_s),
                    direction=dirc,
                    side=side,
                    blended_price_e6=px,
                    size_e6=sz,
                    executed_at_ms=ex,
                    recv_ts_ns=recv,
                    conn_id="",
                    session_id="",
                ),
            )
    else:  # settlements
        parse_legs = _parse_str_tuple
        parse_outs = _parse_float_tuple
        set_cls = Settlement
        for av, cond, rid, legs_s, out_s, yes_p, no_p, mode, res_ms, recv in zip(
            avail,
            data["condition_id"].to_pylist(),
            data["rfq_id"].to_pylist(),
            data["leg_position_ids_json"].to_pylist(),
            data["leg_outcomes_json"].to_pylist(),
            data["payout_yes"].to_pylist(),
            data["payout_no"].to_pylist(),
            data["settlement_mode"].to_pylist(),
            data["resolved_at_ms"].to_pylist(),
            data["recv_ts_ns"].to_pylist(),
            strict=True,
        ):
            yield (
                av,
                priority,
                set_cls(
                    condition_id=cond,
                    rfq_id=rid,
                    leg_position_ids=parse_legs(legs_s),
                    leg_outcomes=parse_outs(out_s),
                    payout_yes=yes_p,
                    payout_no=no_p,
                    settlement_mode=mode,
                    resolved_at_ms=res_ms,
                    recv_ts_ns=recv,
                ),
            )


def iter_desk_events(data_dir: str | Path, *, end_ns: int | None = None) -> Iterator[DeskEvent]:
    """Globally merge normalized listener parts in observation-time order (safe across 5m boundaries).

    Reads only Parquet metadata to order parts by earliest possible available_ns, skips files
    strictly beyond end_ns, and lazily opens overlapping parts into a min-heap so cross-boundary
    timestamps (e.g. write_ts_ns or resolved_at_ms) never violate monotonicity.
    """
    root = Path(data_dir) / "normalized"
    if not (root / "rfq_requests").is_dir():
        raise FileNotFoundError(root / "rfq_requests")

    max_date = (
        (datetime.fromtimestamp(end_ns / 1e9, tz=UTC) + timedelta(days=1)).strftime("%Y-%m-%d")
        if end_ns is not None
        else None
    )
    parts: list[tuple[int, int, str, Path, str]] = []
    for priority, table in enumerate(_TABLES):
        tdir = root / table
        if not tdir.is_dir():
            continue
        for path in sorted(tdir.rglob("*.parquet")):
            if max_date is not None:
                dname = path.parent.name
                if dname.startswith("date=") and dname[5:] > max_date:
                    continue
            min_ts = _file_min_available_ns(path, table)
            if min_ts >= (1 << 62):
                continue
            if end_ns is not None and min_ts > end_ns:
                continue
            parts.append((min_ts, priority, str(path), path, table))

    parts.sort(key=lambda item: (item[0], item[1], item[2]))

    kickoffs = _load_kickoff_times(data_dir)
    # Active heap entries: (ts_ns, rank, seq, payload, iterator)
    heap: list[tuple[int, int, int, Any, Iterator[tuple[int, int, Any]]]] = []
    next_idx = 0
    seq = 0

    def _open_next() -> None:
        nonlocal next_idx, seq
        _, prio, _, path, table = parts[next_idx]
        next_idx += 1
        if (next_idx & 63) == 0:
            pa.default_memory_pool().release_unused()
        it = _part_events(path, table, prio, kickoffs=kickoffs if table == "leg_metadata" else None)
        first = next(it, None)
        if first is not None:
            seq += 1
            heapq.heappush(heap, (first[0], first[1], seq, first[2], it))

    heappop = heapq.heappop
    heapreplace = heapq.heapreplace
    n_parts = len(parts)
    while next_idx < n_parts or heap:
        if not heap:
            _open_next()
            continue
        top = heap[0]
        top_ts = top[0]
        while next_idx < n_parts and parts[next_idx][0] <= top_ts:
            _open_next()
            top = heap[0]
            top_ts = top[0]
        if end_ns is not None and top_ts > end_ns:
            return
        payload = top[3]
        it = top[4]
        nxt = next(it, None)
        if nxt is not None:
            seq += 1
            heapreplace(heap, (nxt[0], nxt[1], seq, nxt[2], it))
        else:
            heappop(heap)
        yield top_ts, payload


class _ReplayJumpTracker:
    """Bit-for-bit equivalent of CorrelationEstimator's trailing jump window without unused logit/bar state."""

    __slots__ = ("_eps", "_max_legs", "_horizon_ns", "_windows")

    def __init__(self, pricing_cfg: PricingConfig, *, max_legs: int) -> None:
        self._eps = pricing_cfg.prob_clip_eps
        self._max_legs = max_legs
        self._horizon_ns = max(int(pricing_cfg.trailing_jump_window_s), 180) * 1_000_000_000
        self._windows: OrderedDict[str, _JumpWindow] = OrderedDict()

    def update(self, pid: str, prob: float, ts_ns: int) -> None:
        if not (math.isfinite(prob) and 0.0 < prob < 1.0) or ts_ns <= 0:
            return
        eps = self._eps
        p_clip = min(1.0 - eps, max(eps, prob))
        win = self._windows.get(pid)
        if win is None:
            if len(self._windows) >= self._max_legs:
                self._windows.popitem(last=False)
            win = _JumpWindow()
            self._windows[pid] = win
        else:
            self._windows.move_to_end(pid)
        win.add(ts_ns, p_clip, self._horizon_ns)

    def recent_range_abs(self, pid: str, now_ns: int, window_ns: int) -> float:
        win = self._windows.get(pid)
        if win is None:
            return 0.0
        return win.range_abs(now_ns - window_ns, now_ns)


def _precompute_book_entry(
    book: LegBook, cfg: PricingConfig
) -> tuple[int, int, str, float, float]:
    """Compute static LegFairEstimate fields lazily on first RFQ lookup for this book."""
    recv_ts = book.recv_ts_ns
    max_ts = recv_ts if recv_ts >= book.observed_ts_ns else book.observed_ts_ns
    bb = book.best_bid
    ba = book.best_ask
    if not (_is_valid_prob(bb) and _is_valid_prob(ba)):
        return (recv_ts, max_ts, "ONE_SIDED_OR_INVALID_BOOK", 0.5, 1.0)
    assert bb is not None and ba is not None
    if ba <= bb:
        return (recv_ts, max_ts, "CROSSED_BOOK", 0.5, ba - bb)
    spread = ba - bb
    if spread > cfg.max_leg_spread_reject:
        return (recv_ts, max_ts, "WIDE_LEG_SPREAD", 0.5 * (bb + ba), spread)
    mic_raw = book.microprice
    v100_raw = book.vwap_mid_100
    micro = mic_raw if _is_valid_prob(mic_raw) else 0.5 * (bb + ba)
    vwap100 = v100_raw if _is_valid_prob(v100_raw) else micro
    v250_raw = book.vwap_mid_250
    vwap250 = v250_raw if _is_valid_prob(v250_raw) else vwap100
    assert micro is not None and vwap100 is not None and vwap250 is not None
    min_depth = max(0.0, min(book.bid_depth_100, book.ask_depth_100))
    liq_ratio = min(1.0, min_depth / max(1.0, cfg.vwap_depth_primary_usd))
    w_vwap100 = 0.25 + 0.45 * liq_ratio
    w_vwap250 = 0.05 + 0.15 * liq_ratio
    w_micro = 1.0 - w_vwap100 - w_vwap250
    clob_prob = w_vwap100 * vwap100 + w_vwap250 * vwap250 + w_micro * micro
    if min_depth < cfg.thin_book_depth_usd and cfg.thin_book_prior_shrink > 0.0:
        thin_frac = 1.0 - (min_depth / max(1.0, cfg.thin_book_depth_usd))
        shrink = cfg.thin_book_prior_shrink * thin_frac
        clob_prob = (1.0 - shrink) * clob_prob + shrink * 0.5
    eps = cfg.prob_clip_eps
    binary_prob = min(1.0 - eps, max(eps, clob_prob))
    binary_prob = min(ba, max(bb, binary_prob))
    return (recv_ts, max_ts, "", binary_prob, spread)


def _evaluate_request(
    request: RFQRequest,
    trackers: Sequence[StrategyTracker],
    tracker_fast: list[tuple[StrategyTracker, dict[str, int], dict[str, int]]],
    catalog: MarketCatalog,
    books: dict[str, LegBook],
    book_cache: dict[str, tuple[int, int, str, float, float]],
    jumps: _ReplayJumpTracker,
    calibrators: Sequence[Soccer4DCalibrator],
    pricing_cfg: PricingConfig,
    *,
    live_stale_ns: float,
    default_stale_ns: float,
    jump_window_ns: int,
    need_decision: bool,
) -> dict[str, Any] | None:
    now = request.recv_ts_ns
    metas = []
    probs, spreads, ranges = [], [], []
    reject = ""
    get_leg = catalog.get_leg
    for pid in request.leg_position_ids:
        meta = get_leg(pid)
        if meta is None:
            reject = "MISSING_LEG_META"
            break
        metas.append(meta)
    if not reject:
        get_entry = book_cache.get
        get_book = books.get
        for meta in metas:
            pid = meta.leg_position_id
            entry = get_entry(pid)
            if entry is None:
                book = get_book(pid)
                if book is None:
                    reject = "MISSING_LEG_BOOK"
                    break
                entry = _precompute_book_entry(book, pricing_cfg)
                book_cache[pid] = entry
            recv_ts, max_ts, s_rej, bin_p, sp = entry
            if max_ts > now:
                reject = "FUTURE_LEG_BOOK"
                break
            if recv_ts <= 0:
                reject = "MISSING_LEG_BOOK"
                break
            now_ms = now // 1_000_000
            is_live_sports = meta.category == "sports" and (
                meta.is_live or (meta.end_ts_ms > 0 and now_ms >= meta.end_ts_ms)
            )
            proof = books[pid].ws_verified_ns
            h60 = trackers[0].require_ws_health or request.ws_healthy is not None or proof is not None
            if h60 and (request.ws_healthy is not True or proof != now):
                reject = "UNHEALTHY_LEG_WS"
                break
            max_stale = live_stale_ns if is_live_sports or not h60 else default_stale_ns
            if (now - recv_ts) > max_stale:
                reject = "STALE_LEG"
                break
            if s_rej:
                reject = s_rej
                break
            p_half = meta.half_split_prob
            if p_half > 0.0:
                ph = 0.5 if p_half > 0.5 else p_half
                probs.append((1.0 - ph) * bin_p + ph * 0.5)
            else:
                probs.append(bin_p)
            spreads.append(sp)
        if not reject:
            for meta in metas:
                ranges.append(jumps.recent_range_abs(meta.leg_position_id, now, jump_window_ns))

    if reject:
        for trk, cnts, rejs in tracker_fast:
            if trk._next_expire_ns and now >= trk._next_expire_ns:
                trk.expire_pending(now)
            cnts["received"] += 1
            cnts["rejected"] += 1
            rejs[reject] = rejs.get(reject, 0) + 1
        return {"accepted": False, "reason": reject, "fair_p": 0.0} if need_decision else None

    results = []
    t0 = trackers[0]
    base_model = t0.mode == "m7" and t0.corr_shock == 0
    t0_live = t0.reject_live_toxicity
    t0_jump = t0.max_trailing_jump
    get_match_legs = catalog.get_legs_for_match
    for idx, (tracker, calibrator) in enumerate(zip(trackers, calibrators, strict=True)):
        decision = tracker.evaluate_rfq(
            request,
            metas,
            probs,
            spreads,
            ranges,
            calibrator=calibrator,
            match_legs_provider=get_match_legs,
            leg_books=books,
            now_ns=now,
            # Different guard settings can seed different calibration caches.
            precomputed_phys=(
                results[0].get("_phys")
                if idx > 0
                and base_model
                and tracker.mode in ("m7", "naive")
                and tracker.expiry_buffer_ns == t0.expiry_buffer_ns
                and tracker.pre_kickoff_cutoff_ms == t0.pre_kickoff_cutoff_ms
                and tracker.corr_shock == 0
                and tracker.reject_live_toxicity == t0_live
                and tracker.max_trailing_jump == t0_jump
                else None
            ),
        )
        results.append(decision)
    return results[0]


def _check_cash(desk: StrategyTracker) -> None:
    if not math.isclose(
        desk.cash + desk.exec_locked,
        desk.initial_cash + desk.realized_pnl,
        rel_tol=0,
        abs_tol=1e-6,
    ):
        raise AssertionError("Replay cash and executed collateral do not reconcile")


def replay_desk(
    events: Iterable[DeskEvent],
    *,
    tracker: StrategyTracker | None = None,
    shadows: Sequence[StrategyTracker] = (),
    on_decision: DecisionCallback | None = None,
    end_ns: int | None = None,
    bot_filter: RequesterBotFilter | None = None,
) -> StrategyTracker:
    """Run paper pricing, pending risk, fills and settlements on a single streaming clock.

    The callback sees primary decisions immediately, before any future fills.
    Only the tracker retains fills and its bounded dashboard history. Outstanding
    quotes and unresolved positions remain open at the end of the observed window.
    """
    primary = tracker or StrategyTracker("m7_default", is_primary=True)
    trackers = (primary, *shadows)
    tracker_fast = [(t, t.counts, t.rejects) for t in trackers]
    config = AppConfig()
    configure_desk_pricing(config.pricing)
    pricing_cfg = config.pricing
    live_stale_ns = pricing_cfg.max_leg_stale_ms_live_sports * 1_000_000.0
    default_stale_ns = pricing_cfg.max_leg_stale_ms_default * 1_000_000.0
    jump_window_ns = int(pricing_cfg.trailing_jump_window_s * 1_000_000_000)
    catalog = MarketCatalog(max_legs=250_000)
    jumps = _ReplayJumpTracker(pricing_cfg, max_legs=250_000)
    # A shadow with disabled guards may fit games the primary refused to price.
    # Never let those observations seed a later primary calibration.
    calibrators = [Soccer4DCalibrator(bucket_seconds=120) for _ in trackers]
    books: OrderedDict[str, LegBook] = OrderedDict()
    book_cache: dict[str, tuple[int, int, str, float, float]] = {}
    seen_requests = BoundedLRU(config.feeds.seen_rfq_cache_max)
    seen_trades = BoundedLRU(config.feeds.seen_rfq_cache_max)
    resolved: dict[str, float] = {}
    need_dec = on_decision is not None
    now = 0

    def _store_book(pid: str, book: LegBook) -> None:
        books[pid] = book
        books.move_to_end(pid)
        book_cache.pop(pid, None)
        if len(books) > 250_000:
            evicted_pid, _ = books.popitem(last=False)
            book_cache.pop(evicted_pid, None)
        bmid = bounded_book_mid(book)
        if bmid is not None:
            jumps.update(pid, bmid, book.recv_ts_ns)
    for ts_ns, event in events:
        if ts_ns < now or ts_ns <= 0:
            raise ValueError("Replay events must be in observation time order")
        now = ts_ns
        etype = type(event)
        if etype is RFQRequest:
            if event.recv_ts_ns != now:
                raise ValueError("Decision clock must equal RFQ_REQUEST receipt")
            if seen_requests.add_if_absent(event.rfq_id):
                if (
                    bot_filter is not None
                    and event.requestor_public_id
                    and not bot_filter.allow(event.requestor_public_id, now_s=now / 1e9)
                ):
                    continue
                decision = _evaluate_request(
                    event,
                    trackers,
                    tracker_fast,
                    catalog,
                    books,
                    book_cache,
                    jumps,
                    calibrators,
                    pricing_cfg,
                    live_stale_ns=live_stale_ns,
                    default_stale_ns=default_stale_ns,
                    jump_window_ns=jump_window_ns,
                    need_decision=need_dec,
                )
                if on_decision is not None and decision is not None:
                    on_decision(event, decision)
        elif etype is FeedGap:
            if event.kind in ("rfq", "session"):
                for desk in trackers:
                    desk.mark_confirmation_gap(now)
            if event.kind == "session":
                books.clear()
                book_cache.clear()
                jumps = _ReplayJumpTracker(pricing_cfg, max_legs=250_000)
                for cal in calibrators:
                    cal.invalidate()
            elif event.kind == "book":
                affected = [catalog.get_leg(pid) for pid in event.positions]
                matches = {extract_match_key(m) for m in affected if m is not None}
                for cal in calibrators:
                    cal.invalidate(None if None in affected else matches)
                for pid in event.positions:
                    books.pop(pid, None)
                    book_cache.pop(pid, None)
                    jumps._windows.pop(pid, None)
        elif etype is LegBook:
            if event.recv_ts_ns > now:
                raise ValueError("Book receipt is in the future")
            pid = event.leg_position_id
            if pid in resolved or (pid in books and (
                event.recv_ts_ns < books[pid].recv_ts_ns
                or (event.recv_ts_ns == books[pid].recv_ts_ns and event.ws_verified_ns is None)
            )):
                continue
            _store_book(pid, event)
            comp_pid = catalog.get_complement_position_id(pid)
            if (
                comp_pid is not None
                and comp_pid not in resolved
                and (comp_pid not in books or event.recv_ts_ns > books[comp_pid].recv_ts_ns)
            ):
                _store_book(comp_pid, mirror_leg_book(event, comp_pid))
        elif etype is LegMeta:
            catalog.upsert_leg(event)
            pid = event.leg_position_id
            comp_pid = catalog.get_complement_position_id(pid)
            if comp_pid is not None:
                if pid not in resolved and comp_pid in books:
                    cb = books[comp_pid]
                    if pid not in books or cb.recv_ts_ns > books[pid].recv_ts_ns:
                        mb = mirror_leg_book(cb, pid)
                        _store_book(pid, replace(mb, observed_ts_ns=max(cb.observed_ts_ns, now)))
                if comp_pid not in resolved and pid in books:
                    pb = books[pid]
                    if comp_pid not in books or pb.recv_ts_ns > books[comp_pid].recv_ts_ns:
                        mb = mirror_leg_book(pb, comp_pid)
                        _store_book(comp_pid, replace(mb, observed_ts_ns=max(pb.observed_ts_ns, now)))
        elif etype is RFQTrade:
            if event.recv_ts_ns != now:
                raise ValueError("Execution clock must equal RFQ_TRADE receipt")
            if seen_trades.add_if_absent(event.rfq_id):
                if bot_filter is not None and event.requester_id:
                    bot_filter.record_trade(event.requester_id, now_s=now / 1e9)
                for desk in trackers:
                    fill = desk.on_rfq_trade(event, now_ns=now)
                    if fill is not None:
                        desk.settle_resolved_legs(resolved, now_ns=now)
                        _check_cash(desk)
        elif etype is Settlement:
            if max(event.recv_ts_ns, event.resolved_at_ms * 1_000_000) > now:
                raise ValueError("Settlement is in the future")
            resolved.update(zip(event.leg_position_ids, event.leg_outcomes, strict=True))
            # The paper listener unsubscribes resolved assets. Do not quote a
            # stale book or the terminal snapshot taken during settlement.
            for pid in event.leg_position_ids:
                books.pop(pid, None)
                book_cache.pop(pid, None)
            for desk in trackers:
                desk.expire_pending(now)
                desk.on_settlement(event, leg_resolutions=resolved, now_ns=now)
                _check_cash(desk)

    if end_ns is not None:
        if end_ns < now:
            raise ValueError("Received an event beyond the replay cutoff")
        now = end_ns
    metas = {m.leg_position_id: m for m in catalog.all_legs()}
    for desk, calibrator in zip(trackers, calibrators, strict=True):
        desk.expire_pending(now)
        desk.update_open_marks(
            books,
            leg_resolutions=resolved,
            leg_metas=metas,
            calibrator=calibrator,
            match_legs_provider=catalog.get_legs_for_match,
            now_ns=now,
        )
        _check_cash(desk)
    return primary


def replay_journal(
    root: Path, *, through: int | None = None, archive: bool = False, on_record=None, sizing: str | None = None
) -> dict:
    """Replay the exact journal-desk state machine without a persistent consumer."""
    from poly_rfq.execution.journal_desk import JournalDesk
    from poly_rfq.execution.s0 import paper_spec
    from poly_rfq.storage import journal

    root = Path(root).resolve(strict=True)
    info = journal.status(root)
    end = info["high"] if through is None else through
    if not 1 <= end <= info["high"]:
        raise ValueError("Replay needs a committed contiguous prefix")
    engine = JournalDesk(info["id"], paper_spec(sizing))
    for event in journal.read(root, through=end, archive=archive, readonly=True):
        row = engine.apply_event(event)
        if row is not None and on_record is not None:
            on_record(row)
    return engine.report()
