"""Strictly causal discrete-event historical replay engine for Polymarket Combos RFQ.

Event ordering at identical timestamps is strictly deterministic:
    SETTLEMENT (0) < LEG_BOOK (1) < RFQ_REQUEST (2) < FILL_RESOLUTION (3) < QUOTE_EXPIRY (4)

Zero lookahead guarantee:
- At any RFQ at time t, QuoteEngine, CorrelationEstimator, and RiskManager see ONLY
  leg snapshots, leg bars, fills, settlements, and pending quotes with timestamp <= t.
- Imports and executes the EXACT SAME pure QuoteEngine and RiskManager as live/paper bots.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from poly_rfq.backtest.fill_model import (
    check_deadline_slack_ms,
    evaluate_empirical_fill,
    evaluate_logistic_fill,
)
from poly_rfq.config import AppConfig
from poly_rfq.execution.rate_limit import LastLookMonitor
from poly_rfq.fixed_point import e6_to_float
from poly_rfq.pricing.correlation import CorrelationEstimator
from poly_rfq.pricing.leg_fair import bounded_book_mid, estimate_leg_fair
from poly_rfq.pricing.quoter import QuoteEngine
from poly_rfq.risk.collateral_return import analyze_cross_combo_netting
from poly_rfq.risk.limits import RiskManager
from poly_rfq.risk.portfolio import Portfolio
from poly_rfq.storage.parquet_worker import _align_table_to_schema, load_parquet_table
from poly_rfq.storage.schemas import TABLE_SCHEMAS
from poly_rfq.types import (
    Fill,
    LegBook,
    LegMeta,
    PendingQuote,
    QuoteDecision,
    RFQRequest,
    RFQTrade,
    Settlement,
)

# Priority constants at identical nanosecond timestamps
PRIO_SETTLEMENT = 0
PRIO_LEG_META = 1
PRIO_LEG_BOOK = 2
PRIO_RFQ_REQUEST = 3
PRIO_FILL_RESOLUTION = 4
PRIO_QUOTE_EXPIRY = 5


@dataclass(slots=True)
class ReplayDataset:
    leg_metadata: dict[str, LegMeta]
    leg_snapshots: list[LegBook]
    rfq_requests: list[RFQRequest]
    rfq_legs_map: dict[str, list[LegMeta]]
    rfq_trades_map: dict[str, RFQTrade]
    settlements: list[Settlement]
    leg_metadata_events: list[tuple[int, LegMeta]] = field(default_factory=list)


@dataclass(slots=True)
class ReplayRFQRecord:
    rfq: RFQRequest
    legs_meta: tuple[LegMeta, ...]
    decision: QuoteDecision
    outcome: str  # REJECTED | MISSED_DEADLINE | EXPIRED | CANCELED | DECLINED_LAST_LOOK | EXECUTED
    fill: Fill | None = None
    realized_pnl_usd: float | None = None
    unrealized_pnl_usd: float = 0.0
    category_bucket: str = "other"
    combo_size_bucket: str = "2-leg"
    dependence_class: str = "cross_event_independent"
    effective_response_ms: float = 0.0


@dataclass(slots=True)
class EquityPoint:
    ts_ns: int
    free_pusd: float
    locked_collateral_usd: float
    pending_locked_usd: float
    mtm_positions_usd: float
    equity_mtm_usd: float
    realized_pnl_usd: float
    unrealized_pnl_usd: float
    expected_pnl_cum_usd: float
    var99_usd: float
    cvar99_usd: float
    portfolio_std_usd: float
    max_leg_exposure_usd: float
    max_event_exposure_usd: float
    n_open_positions: int


@dataclass(slots=True)
class ReplayResult:
    config: AppConfig
    records: list[ReplayRFQRecord]
    fills: list[Fill]
    equity_curve: list[EquityPoint]
    final_portfolio: Portfolio
    top_leg_exposures: dict[str, float] = field(default_factory=dict)
    collateral_return_releasable_usd: float = 0.0
    last_look_requests: int = 0
    last_look_declines: int = 0


def classify_combo_category(legs_meta: list[LegMeta] | tuple[LegMeta, ...]) -> str:
    cats = {m.category for m in legs_meta if m.category and m.category != "unknown"}
    if not cats:
        return "other"
    if len(cats) == 1:
        c = next(iter(cats))
        return c if c in ("sports", "politics", "crypto", "geopolitics", "finance") else "other"
    return "mixed_cross_category"


def classify_combo_size(n_legs: int) -> str:
    if n_legs <= 2:
        return "2-leg"
    if n_legs == 3:
        return "3-leg"
    if n_legs == 4:
        return "4-leg"
    return "5+ legs"


def _safe_json_loads(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def load_replay_dataset(
    data_dir: str | Path,
    *,
    max_rfqs: int | None = None,
    only_rfqs_with_books: bool = False,
    include_all_traded: bool = False,
) -> ReplayDataset:
    """Load normalized Parquet tables into strongly typed structures for causal replay."""
    d = Path(data_dir)

    # 1. Leg metadata (keep strictly causal timestamped stream + latest map for inspection)
    leg_meta_tbl = load_parquet_table(d, "leg_metadata")
    leg_metadata: dict[str, LegMeta] = {}
    leg_metadata_events: list[tuple[int, LegMeta]] = []
    if leg_meta_tbl.num_rows > 0:
        rows = leg_meta_tbl.to_pylist()
        rows.sort(key=lambda r: int(r.get("recv_ts_ns") or 0))
        for r in rows:
            pid = str(r["leg_position_id"])
            tags = tuple(str(x) for x in _safe_json_loads(r.get("tags_json"), []))
            meta_obj = LegMeta(
                leg_position_id=pid,
                leg_condition_id=str(r.get("leg_condition_id") or ""),
                outcome_side=str(r.get("outcome_side") or "YES"),
                event_id=str(r.get("event_id") or ""),
                neg_risk_market_id=str(r.get("neg_risk_market_id") or ""),
                category=str(r.get("category") or "unknown"),
                subtype=str(r.get("subtype") or "unknown"),
                entity=str(r.get("entity") or ""),
                direction_sign=int(r.get("direction_sign") or 1),
                line_value=r.get("line_value"),
                slug=str(r.get("slug") or ""),
                title=str(r.get("title") or ""),
                tags=tags,
                combo_status=str(r.get("combo_status") or "enabled"),
                end_ts_ms=int(r.get("end_ts_ms") or 0),
                is_live=bool(r.get("is_live") or False),
                half_split_prob=float(r.get("half_split_prob") or 0.0),
            )
            leg_metadata[pid] = meta_obj
            leg_metadata_events.append((int(r.get("recv_ts_ns") or 0), meta_obj))

    # 2. Leg snapshots
    snap_tbl = load_parquet_table(d, "leg_snapshots")
    leg_snapshots: list[LegBook] = []
    legs_with_books: set[str] = set()
    if snap_tbl.num_rows > 0:
        for r in snap_tbl.to_pylist():
            pid = str(r["leg_position_id"])
            legs_with_books.add(pid)
            leg_snapshots.append(
                LegBook(
                    leg_position_id=pid,
                    best_bid=r.get("best_bid"),
                    best_ask=r.get("best_ask"),
                    vwap_mid_100=r.get("vwap_mid_100"),
                    vwap_mid_250=r.get("vwap_mid_250"),
                    microprice=r.get("microprice"),
                    bid_depth_100=float(r.get("bid_depth_100") or 0.0),
                    ask_depth_100=float(r.get("ask_depth_100") or 0.0),
                    spread=r.get("spread"),
                    last_trade_price=r.get("last_trade_price"),
                    tick_size=float(r.get("tick_size") or 0.01),
                    exchange_ts_ms=int(r.get("exchange_ts_ms") or 0),
                    recv_ts_ns=int(r.get("recv_ts_ns") or 0),
                    conn_id=str(r.get("conn_id") or ""),
                    observed_ts_ns=int(r.get("write_ts_ns") or 0)
                    if r.get("trigger") in {"rfq_arrival", "rfq_trade", "market_resolved", "settlement_poll"}
                    else 0,
                )
            )
    leg_snapshots.sort(key=lambda b: b.recv_ts_ns)

    # 3. RFQ trades (loaded first so `include_all_traded` can keep all traded RFQs when downsampling)
    tr_tbl = load_parquet_table(d, "rfq_trades")
    rfq_trades_map: dict[str, RFQTrade] = {}
    if tr_tbl.num_rows > 0:
        for r in tr_tbl.to_pylist():
            rid = str(r["rfq_id"])
            if rid in rfq_trades_map:
                continue
            direction = "BUY" if str(r.get("direction", "BUY")).upper() == "BUY" else "SELL"
            rfq_trades_map[rid] = RFQTrade(
                rfq_id=rid,
                requester_id=str(r.get("requester_id") or ""),
                condition_id=str(r.get("condition_id") or ""),
                leg_position_ids=tuple(
                    str(x) for x in _safe_json_loads(r.get("leg_position_ids_json"), [])
                ),
                direction=direction,
                side="YES",
                blended_price_e6=int(r.get("blended_price_e6") or 0),
                size_e6=int(r.get("size_e6") or 0),
                executed_at_ms=int(r.get("executed_at_ms") or 0),
                recv_ts_ns=int(r.get("recv_ts_ns") or 0),
                conn_id=str(r.get("conn_id") or ""),
                session_id=str(r.get("session_id") or ""),
            )

    # 4. RFQ requests (streamed file-by-file so multi-million-RFQ captures stay < 100 MB RAM!)
    req_root = d / "normalized" / "rfq_requests"
    req_files = sorted(req_root.rglob("*.parquet")) if req_root.exists() else []
    rfq_requests: list[RFQRequest] = []
    seen_rfqs: set[str] = set()
    if req_files:
        req_schema = TABLE_SCHEMAS["rfq_requests"]
        n_total = sum(pq.read_metadata(f).num_rows for f in req_files)
        stride = 1
        if include_all_traded and max_rfqs is not None and n_total > max_rfqs:
            stride = max(1, n_total // max(1, max_rfqs - len(rfq_trades_map)))

        global_idx = 0
        for fpath in req_files:
            part_tbl = _align_table_to_schema(pq.read_table(fpath), req_schema)
            n_part = part_tbl.num_rows
            if n_part == 0:
                continue
            rfq_ids_col = part_tbl["rfq_id"].to_pylist()
            legs_json_col = part_tbl["leg_position_ids_json"].to_pylist()
            keep_local: list[int] = []
            for loc_i in range(n_part):
                idx = global_idx + loc_i
                rid = str(rfq_ids_col[loc_i])
                if rid in seen_rfqs:
                    continue
                is_traded = rid in rfq_trades_map
                if include_all_traded and stride > 1 and not is_traded and (idx % stride != 0):
                    continue
                if only_rfqs_with_books:
                    lids = _safe_json_loads(legs_json_col[loc_i], [])
                    if not lids or not all(str(lid) in legs_with_books for lid in lids):
                        continue
                seen_rfqs.add(rid)
                keep_local.append(loc_i)
                if (
                    not include_all_traded
                    and max_rfqs is not None
                    and len(rfq_requests) + len(keep_local) >= max_rfqs
                ):
                    break
            global_idx += n_part

            if keep_local:
                sub_req = part_tbl.take(pa.array(keep_local, type=pa.int64()))
                for r in sub_req.to_pylist():
                    rid = str(r["rfq_id"])
                    leg_ids = tuple(
                        str(x) for x in _safe_json_loads(r.get("leg_position_ids_json"), [])
                    )
                    direction = "BUY" if str(r.get("direction", "BUY")).upper() == "BUY" else "SELL"
                    size_unit = (
                        "shares"
                        if str(r.get("size_unit", "notional")).lower() == "shares"
                        else "notional"
                    )
                    rfq_requests.append(
                        RFQRequest(
                            rfq_id=rid,
                            requestor_public_id=str(r.get("requestor_public_id") or ""),
                            condition_id=str(r.get("condition_id") or ""),
                            yes_position_id=str(r.get("yes_position_id") or ""),
                            no_position_id=str(r.get("no_position_id") or ""),
                            leg_position_ids=leg_ids,
                            direction=direction,
                            side="YES",
                            size_unit=size_unit,
                            requested_value_e6=int(r.get("requested_value_e6") or 0),
                            submission_deadline_ms=int(r.get("submission_deadline_ms") or 0),
                            exchange_ts_ms=int(r.get("exchange_ts_ms") or 0),
                            recv_ts_ns=int(r.get("recv_ts_ns") or 0),
                            conn_id=str(r.get("conn_id") or ""),
                            session_id=str(r.get("session_id") or ""),
                        )
                    )
            del part_tbl
            if not include_all_traded and max_rfqs is not None and len(rfq_requests) >= max_rfqs:
                break

        rfq_requests.sort(key=lambda r: (r.recv_ts_ns, r.rfq_id))
        if include_all_traded and max_rfqs is not None and len(rfq_requests) > max_rfqs:
            traded_reqs = [r for r in rfq_requests if r.rfq_id in rfq_trades_map]
            other_reqs = [r for r in rfq_requests if r.rfq_id not in rfq_trades_map]
            rem = max(0, max_rfqs - len(traded_reqs))
            if rem > 0 and other_reqs:
                step = max(1, len(other_reqs) // rem)
                other_reqs = other_reqs[::step][:rem]
            else:
                other_reqs = []
            rfq_requests = sorted(traded_reqs + other_reqs, key=lambda r: (r.recv_ts_ns, r.rfq_id))
        seen_rfqs = {r.rfq_id for r in rfq_requests}

    # 5. RFQ legs table (streamed file-by-file with Arrow C++ filter -> flat RSS on huge captures)
    legs_root = d / "normalized" / "rfq_legs"
    legs_files = sorted(legs_root.rglob("*.parquet")) if legs_root.exists() else []
    rfq_legs_map: dict[str, list[tuple[int, LegMeta]]] = {}
    if legs_files and seen_rfqs:
        received = {req.rfq_id: req.recv_ts_ns for req in rfq_requests}
        legs_schema = TABLE_SCHEMAS["rfq_legs"]
        rfq_id_arr = pa.array(list(seen_rfqs), type=pa.string())
        for fpath in legs_files:
            part_legs = _align_table_to_schema(pq.read_table(fpath), legs_schema)
            if part_legs.num_rows == 0:
                continue
            mask = pc.is_in(part_legs["rfq_id"], value_set=rfq_id_arr)
            filtered = part_legs.filter(mask)
            del part_legs
            if filtered.num_rows == 0:
                continue
            for r in filtered.to_pylist():
                rid = str(r["rfq_id"])
                if int(r.get("recv_ts_ns") or 0) > received[rid]:
                    continue
                pid = str(r["leg_position_id"])
                tags = tuple(str(x) for x in _safe_json_loads(r.get("tags_json"), []))
                lm = LegMeta(
                    leg_position_id=pid,
                    leg_condition_id=str(r.get("leg_condition_id") or ""),
                    outcome_side=str(r.get("outcome_side") or "YES"),
                    event_id=str(r.get("event_id") or ""),
                    neg_risk_market_id=str(r.get("neg_risk_market_id") or ""),
                    category=str(r.get("category") or "unknown"),
                    subtype=str(r.get("subtype") or "unknown"),
                    entity=str(r.get("entity") or ""),
                    direction_sign=int(r.get("direction_sign") or 1),
                    slug=str(r.get("slug") or ""),
                    title=str(r.get("title") or ""),
                    tags=tags,
                    combo_status=str(r.get("combo_status") or "enabled"),
                    end_ts_ms=int(r.get("end_ts_ms") or 0),
                )
                rfq_legs_map.setdefault(rid, []).append((int(r.get("leg_idx") or 0), lm))
            del filtered

    final_legs_map: dict[str, list[LegMeta]] = {}
    for rid, pairs in rfq_legs_map.items():
        pairs.sort(key=lambda kv: kv[0])
        final_legs_map[rid] = [lm for _, lm in pairs]

    # 6. Use the first observable resolution. A later duplicate cannot delay settlement.
    st_tbl = load_parquet_table(d, "settlements")
    settlement_by_cond: dict[str, Settlement] = {}
    if st_tbl.num_rows > 0:
        st_rows = st_tbl.to_pylist()
        st_rows.sort(key=lambda r: max(int(r.get("resolved_at_ms") or 0) * 1_000_000,
                                       int(r.get("recv_ts_ns") or 0)))
        for r in st_rows:
            cid = str(r["condition_id"])
            if cid in settlement_by_cond:
                continue
            mode_s = str(r.get("settlement_mode") or "BINARY")
            mode = mode_s if mode_s in ("BINARY", "PARTIAL_50_50", "LFMP") else "BINARY"
            resolved_ms = int(r.get("resolved_at_ms") or 0)
            recv_ns = int(r.get("recv_ts_ns") or (resolved_ms * 1_000_000))
            settlement_by_cond[cid] = Settlement(
                condition_id=cid,
                rfq_id=r.get("rfq_id"),
                leg_position_ids=tuple(
                    str(x) for x in _safe_json_loads(r.get("leg_position_ids_json"), [])
                ),
                leg_outcomes=tuple(
                    float(x) for x in _safe_json_loads(r.get("leg_outcomes_json"), [])
                ),
                payout_yes=float(r.get("payout_yes") or 0.0),
                payout_no=float(r.get("payout_no") or 0.0),
                settlement_mode=mode,  # type: ignore[arg-type]
                resolved_at_ms=resolved_ms,
                recv_ts_ns=recv_ns,
            )
    settlements = sorted(settlement_by_cond.values(), key=lambda s: s.recv_ts_ns)

    return ReplayDataset(
        leg_metadata=leg_metadata,
        leg_snapshots=leg_snapshots,
        rfq_requests=rfq_requests,
        rfq_legs_map=final_legs_map,
        rfq_trades_map=rfq_trades_map,
        settlements=settlements,
        leg_metadata_events=leg_metadata_events,
    )


def resolve_causal_legs_meta(
    req: RFQRequest,
    rfq_legs_map: dict[str, list[LegMeta]],
    causal_leg_metadata: dict[str, LegMeta],
) -> tuple[LegMeta, ...]:
    """Resolve strictly causal `LegMeta` for an RFQ using metadata known `<= req.recv_ts_ns`."""
    stored = rfq_legs_map.get(req.rfq_id)
    out: list[LegMeta] = []
    for pid in req.leg_position_ids:
        cat_m = causal_leg_metadata.get(pid)
        leg_m = next((m for m in stored if m.leg_position_id == pid), None) if stored else None
        if leg_m is not None and leg_m.category != "unknown" and leg_m.event_id:
            if cat_m is not None:
                out.append(
                    LegMeta(
                        leg_position_id=leg_m.leg_position_id,
                        leg_condition_id=leg_m.leg_condition_id or cat_m.leg_condition_id,
                        outcome_side=leg_m.outcome_side or cat_m.outcome_side,
                        event_id=leg_m.event_id or cat_m.event_id,
                        neg_risk_market_id=leg_m.neg_risk_market_id or cat_m.neg_risk_market_id,
                        category=leg_m.category,
                        subtype=leg_m.subtype if leg_m.subtype != "unknown" else cat_m.subtype,
                        entity=leg_m.entity or cat_m.entity,
                        direction_sign=leg_m.direction_sign,
                        line_value=cat_m.line_value,
                        slug=leg_m.slug or cat_m.slug,
                        title=leg_m.title or cat_m.title,
                        tags=leg_m.tags or cat_m.tags,
                        combo_status=leg_m.combo_status or cat_m.combo_status,
                        end_ts_ms=leg_m.end_ts_ms or cat_m.end_ts_ms,
                        is_live=cat_m.is_live,
                        half_split_prob=cat_m.half_split_prob,
                    )
                )
            else:
                out.append(leg_m)
        elif cat_m is not None:
            out.append(cat_m)
        elif leg_m is not None:
            out.append(leg_m)
        else:
            out.append(LegMeta(leg_position_id=pid))
    return tuple(out)


def _deterministic_jitter_ms(seed: int, rfq_id: str, jitter_p95_ms: float) -> float:
    """Causal, RFQ-keyed exponential network jitter calibrated so P95 == `jitter_p95_ms`."""
    if jitter_p95_ms <= 0.0:
        return 0.0
    digest = hashlib.blake2b(f"{seed}:{rfq_id}".encode(), digest_size=8).digest()
    u = int.from_bytes(digest, "big") / float(1 << 64)
    u = min(1.0 - 1e-9, max(1e-9, u))
    # For Exp(scale), P95 = -scale * ln(0.05) = scale * ln(20)
    scale = jitter_p95_ms / math.log(20.0)
    return float(-scale * math.log(1.0 - u))


class ReplayEngine:
    """Strictly causal discrete-event backtester executing the exact production decision core."""

    def __init__(self, config: AppConfig) -> None:
        self.cfg = config

    def run(
        self, dataset: ReplayDataset, *, seed: int = 42, sample_var_every_n: int = 20
    ) -> ReplayResult:
        rng = np.random.default_rng(seed)
        corr = CorrelationEstimator(self.cfg.correlation, self.cfg.pricing)
        quoter = QuoteEngine(self.cfg, corr)
        portfolio = Portfolio(
            initial_capital_usd=self.cfg.risk.initial_capital_usd,
            pending_reserve_factor=self.cfg.risk.pending_reserve_factor,
        )
        risk_mgr = RiskManager(self.cfg.risk, portfolio, corr)

        # Causal state maintained strictly <= current event timestamp
        current_books: dict[str, LegBook] = {}
        current_leg_probs: dict[str, float] = {}
        causal_leg_metadata: dict[str, LegMeta] = (
            {} if dataset.leg_metadata_events else dict(dataset.leg_metadata)
        )
        records: list[ReplayRFQRecord] = []
        record_by_rfq: dict[str, ReplayRFQRecord] = {}
        active_pending_by_rfq: dict[
            str, tuple[RFQRequest, tuple[LegMeta, ...], QuoteDecision, str, float]
        ] = {}
        book_prop_ns = int(max(0.0, self.cfg.backtest.book_propagation_delay_ms) * 1_000_000)
        # Exact open-lot tracking per condition_id so realized + unrealized PnL across records
        # ALWAYS reconciles to Portfolio accounting even on partial/full inventory closes!
        open_lots_yes: dict[str, list[list[Any]]] = {}  # [rec, rem_shares, cost_per_sh]
        open_lots_no: dict[str, list[list[Any]]] = {}
        fills: list[Fill] = []
        equity_curve: list[EquityPoint] = []
        expected_pnl_cum = 0.0

        # Shared rolling 1-hour Last Look monitor (100% parity with PaperExecutor & LiveExecutor)
        ll_monitor = LastLookMonitor(
            window_s=self.cfg.execution.last_look_window_s,
            warn_rate=self.cfg.execution.last_look_decline_warn_rate,
            hard_rate=self.cfg.execution.last_look_decline_hard_rate,
        )
        ll_requests = 0
        ll_declines = 0

        # Priority queue of (ts_ns, priority, seq, payload)
        events: list[tuple[int, int, int, Any]] = []
        seq = 0

        for st in dataset.settlements:
            ts = max(st.recv_ts_ns, st.resolved_at_ms * 1_000_000)
            heapq.heappush(events, (ts, PRIO_SETTLEMENT, seq, st))
            seq += 1

        for meta_ts_ns, meta_obj in dataset.leg_metadata_events:
            heapq.heappush(events, (meta_ts_ns, PRIO_LEG_META, seq, meta_obj))
            seq += 1

        for snap in dataset.leg_snapshots:
            # Delay CLOB book delivery by regional one-way propagation lag so unpropagated
            # updates occurring within `book_propagation_delay_ms` before an RFQ are genuinely unseen!
            available_ns = max(snap.recv_ts_ns + book_prop_ns, snap.observed_ts_ns)
            heapq.heappush(events, (available_ns, PRIO_LEG_BOOK, seq, snap))
            seq += 1

        for req in dataset.rfq_requests:
            heapq.heappush(events, (req.recv_ts_ns, PRIO_RFQ_REQUEST, seq, req))
            seq += 1

        # Schedule venue RFQ_TRADE broadcasts causally at their own execution/receipt timestamp
        for tr in dataset.rfq_trades_map.values():
            tr_ts = max(tr.recv_ts_ns, tr.executed_at_ms * 1_000_000)
            heapq.heappush(events, (tr_ts, PRIO_FILL_RESOLUTION, seq, ("TRADE", tr)))
            seq += 1

        def _resolve_legs_meta(req: RFQRequest) -> tuple[LegMeta, ...]:
            return resolve_causal_legs_meta(req, dataset.rfq_legs_map, causal_leg_metadata)

        def _mark_open_positions(now_ns: int) -> None:
            if not portfolio.positions:
                return
            marks: dict[str, float] = {}
            for cid, pos in portfolio.positions.items():
                if not pos.leg_position_ids:
                    continue
                probs = []
                valid = True
                for idx, pid in enumerate(pos.leg_position_ids):
                    b = current_books.get(pid)
                    m = (
                        pos.legs_meta[idx]
                        if idx < len(pos.legs_meta)
                        else LegMeta(leg_position_id=pid)
                    )
                    if b is None:
                        valid = False
                        break
                    p_mid = bounded_book_mid(b)
                    if p_mid is None or not math.isfinite(p_mid):
                        valid = False
                        break
                    p_clip = min(0.9999, max(0.0001, p_mid))
                    probs.append((1.0 - m.half_split_prob) * p_clip + m.half_split_prob * 0.5)
                if not valid or len(probs) != len(pos.leg_position_ids):
                    continue
                metas = (
                    pos.legs_meta
                    if len(pos.legs_meta) == len(probs)
                    else tuple(LegMeta(leg_position_id=p) for p in pos.leg_position_ids)
                )
                c_est = corr.estimate_matrix(metas, now_ns)
                if c_est.has_mutually_exclusive_legs:
                    marks[cid] = 0.0
                else:
                    marks[cid] = corr.evaluate_joint(probs, c_est.corr_matrix)
            if marks:
                portfolio.update_mark_prices(marks)

        def _record_equity_point(ts_ns: int, *, compute_var: bool) -> None:
            _mark_open_positions(ts_ns)
            if compute_var and (portfolio.positions or portfolio.pending):
                tail = risk_mgr.compute_portfolio_tail_risk(current_leg_probs, ts_ns)
                v99, cv99, pstd = tail.var99_usd, tail.cvar99_usd, tail.portfolio_std_usd
                mleg, mevt = tail.max_leg_exposure_usd, tail.max_event_exposure_usd
            else:
                _, _, leg_e, evt_e = risk_mgr._aggregate_exposures(include_pending=True)
                v99 = equity_curve[-1].var99_usd if equity_curve and portfolio.positions else 0.0
                cv99 = equity_curve[-1].cvar99_usd if equity_curve and portfolio.positions else 0.0
                pstd = (
                    equity_curve[-1].portfolio_std_usd
                    if equity_curve and portfolio.positions
                    else 0.0
                )
                mleg = max(leg_e.values(), default=0.0)
                mevt = max(evt_e.values(), default=0.0)

            equity_curve.append(
                EquityPoint(
                    ts_ns=ts_ns,
                    free_pusd=portfolio.free_pusd,
                    locked_collateral_usd=portfolio.executed_locked_cost_usd,
                    pending_locked_usd=portfolio.pending_locked_usd,
                    mtm_positions_usd=portfolio.mtm_positions_value_usd,
                    equity_mtm_usd=portfolio.equity_mtm_usd,
                    realized_pnl_usd=portfolio.realized_pnl_usd,
                    unrealized_pnl_usd=portfolio.unrealized_pnl_usd,
                    expected_pnl_cum_usd=expected_pnl_cum,
                    var99_usd=v99,
                    cvar99_usd=cv99,
                    portfolio_std_usd=pstd,
                    max_leg_exposure_usd=mleg,
                    max_event_exposure_usd=mevt,
                    n_open_positions=len(portfolio.positions),
                )
            )

        quote_counter = 0
        rfq_processed = 0
        last_event_ts_ns = 0

        def _reduce_open_lots(
            lots_map: dict[str, list[list[Any]]], condition_id: str, closed_shares: float
        ) -> None:
            lots = lots_map.get(condition_id)
            if not lots or closed_shares <= 1e-12:
                return
            total_rem = sum(float(lot[1]) for lot in lots)
            if total_rem <= 1e-12:
                lots_map.pop(condition_id, None)
                return
            keep_frac = max(0.0, (total_rem - closed_shares) / total_rem)
            if keep_frac <= 1e-12:
                lots_map.pop(condition_id, None)
                return
            for lot in lots:
                lot[1] = float(lot[1]) * keep_frac

        while events:
            ts_ns, prio, _, payload = heapq.heappop(events)
            last_event_ts_ns = ts_ns

            if prio == PRIO_SETTLEMENT:
                st: Settlement = payload
                corr.record_settlement(st, causal_leg_metadata)
                pnl = portfolio.apply_settlement(st)
                # Remove any lingering pending entries on this settled condition
                for rid in [
                    k
                    for k, v in active_pending_by_rfq.items()
                    if v[0].condition_id == st.condition_id
                ]:
                    active_pending_by_rfq.pop(rid, None)
                    rec_c = record_by_rfq.get(rid)
                    if rec_c is not None and rec_c.outcome == "PENDING":
                        rec_c.outcome = "CANCELED"

                # Attribute exact settlement P&L to open lots on this condition
                for lot_rec, rem_sh, cost_per_sh in open_lots_yes.pop(st.condition_id, []):
                    lot_pnl = float(rem_sh) * (st.payout_yes - float(cost_per_sh))
                    lot_rec.realized_pnl_usd = (lot_rec.realized_pnl_usd or 0.0) + lot_pnl
                    lot_rec.unrealized_pnl_usd = 0.0
                for lot_rec, rem_sh, cost_per_sh in open_lots_no.pop(st.condition_id, []):
                    lot_pnl = float(rem_sh) * (st.payout_no - float(cost_per_sh))
                    lot_rec.realized_pnl_usd = (lot_rec.realized_pnl_usd or 0.0) + lot_pnl
                    lot_rec.unrealized_pnl_usd = 0.0
                if abs(pnl) > 1e-12:
                    _record_equity_point(ts_ns, compute_var=True)

            elif prio == PRIO_LEG_META:
                meta_ev: LegMeta = payload
                causal_leg_metadata[meta_ev.leg_position_id] = meta_ev

            elif prio == PRIO_LEG_BOOK:
                book: LegBook = payload
                previous = current_books.get(book.leg_position_id)
                if previous is not None and previous.recv_ts_ns >= book.recv_ts_ns:
                    continue
                current_books[book.leg_position_id] = book
                p_est = bounded_book_mid(book)
                if p_est is not None and math.isfinite(p_est) and 0.0 < p_est < 1.0:
                    current_leg_probs[book.leg_position_id] = p_est
                    corr.update_leg_price(book.leg_position_id, p_est, book.recv_ts_ns)

            elif prio == PRIO_RFQ_REQUEST:
                req: RFQRequest = payload
                rfq_processed += 1
                expired_pqs = portfolio.expire_stale_pending(ts_ns)
                for epq in expired_pqs:
                    active_pending_by_rfq.pop(epq.rfq_id, None)
                    erec = record_by_rfq.get(epq.rfq_id)
                    if erec is not None and erec.outcome == "PENDING":
                        erec.outcome = "EXPIRED"

                legs_meta = _resolve_legs_meta(req)
                jitter_ms = _deterministic_jitter_ms(
                    seed, req.rfq_id, self.cfg.backtest.network_jitter_p95_ms
                )
                eff_response_ms = (
                    max(0.0, self.cfg.backtest.eval_latency_ms)
                    + max(0.0, self.cfg.backtest.network_rtt_ms)
                    + jitter_ms
                )

                decision = quoter.evaluate(
                    rfq=req,
                    leg_books=current_books,
                    legs_meta=legs_meta,
                    now_ns=ts_ns,
                    risk_provider=risk_mgr,
                )
                cat_b = classify_combo_category(legs_meta)
                size_b = classify_combo_size(len(req.leg_position_ids))
                dep_cls = (
                    decision.breakdown.dependence_class
                    if decision.breakdown
                    else "cross_event_independent"
                )

                rec = ReplayRFQRecord(
                    rfq=req,
                    legs_meta=legs_meta,
                    decision=decision,
                    outcome="REJECTED" if not decision.accepted else "PENDING",
                    category_bucket=cat_b,
                    combo_size_bucket=size_b,
                    dependence_class=dep_cls,
                    effective_response_ms=eff_response_ms,
                )
                records.append(rec)
                record_by_rfq[req.rfq_id] = rec

                if not decision.accepted:
                    continue

                # Strictly causal 400 ms submission deadline check (ZERO peeking at future trades!)
                made_deadline, _ = check_deadline_slack_ms(
                    req,
                    self.cfg.backtest.eval_latency_ms,
                    min_slack_ms=self.cfg.execution.min_deadline_slack_ms,
                    network_rtt_ms=self.cfg.backtest.network_rtt_ms,
                    jitter_ms=jitter_ms,
                )
                if not made_deadline:
                    rec.decision = decision.deadline_rejection(ts_ns + int(eff_response_ms * 1e6))
                    rec.outcome = "MISSED_DEADLINE"
                    continue

                quote_counter += 1
                qid = f"bt-q-{quote_counter:06d}"
                # Causal 10s acceptance expiry matching PaperExecutor (released early if RFQ_TRADE arrives)
                expire_ts = ts_ns + 10_000_000_000
                pq = PendingQuote(
                    rfq_id=req.rfq_id,
                    quote_id=qid,
                    condition_id=req.condition_id,
                    direction=req.direction,
                    price_e6=decision.quoted_price_e6,
                    size_e6=decision.size_e6,
                    funding_source=decision.funding_source,
                    reserved_collateral_usd=0.0,
                    leg_position_ids=req.leg_position_ids,
                    legs_meta=legs_meta,
                    fair_price=decision.fair_price,
                    created_ts_ns=ts_ns,
                    expires_ts_ns=expire_ts,
                    leg_sensitivities=decision.breakdown.leg_sensitivities
                    if decision.breakdown
                    else (),
                )
                portfolio.reserve_pending(pq)
                active_pending_by_rfq[req.rfq_id] = (req, legs_meta, decision, qid, jitter_ms)
                heapq.heappush(
                    events, (expire_ts, PRIO_QUOTE_EXPIRY, seq, (req.rfq_id, qid, "EXPIRED"))
                )
                seq += 1

                if self.cfg.backtest.fill_model == "logistic":
                    ll_timer_ts = ts_ns + int(self.cfg.backtest.last_look_delay_ms * 1_000_000)
                    heapq.heappush(
                        events,
                        (ll_timer_ts, PRIO_FILL_RESOLUTION, seq, ("LOGISTIC_TIMER", req.rfq_id)),
                    )
                    seq += 1

            elif prio == PRIO_FILL_RESOLUTION:
                kind, ev_obj = payload
                if kind == "TRADE":
                    tr_ev: RFQTrade = ev_obj
                    rfq_id = tr_ev.rfq_id
                    trade_for_eval: RFQTrade | None = tr_ev
                else:
                    rfq_id = str(ev_obj)
                    trade_for_eval = None

                entry = active_pending_by_rfq.pop(rfq_id, None)
                if entry is None:
                    continue
                req, legs_meta, decision, qid, jitter_ms = entry
                rec = record_by_rfq[req.rfq_id]
                if qid not in portfolio.pending:
                    rec.outcome = "CANCELED"
                    continue

                if self.cfg.backtest.fill_model == "logistic":
                    fev = evaluate_logistic_fill(
                        req,
                        decision,
                        trade_for_eval,
                        bt_cfg=self.cfg.backtest,
                        rng=rng,
                        extra_latency_ms=jitter_ms,
                    )
                else:
                    fev = evaluate_empirical_fill(
                        req,
                        decision,
                        trade_for_eval,
                        bt_cfg=self.cfg.backtest,
                        exec_cfg=self.cfg.execution,
                        extra_latency_ms=jitter_ms,
                    )

                if fev.outcome != "EXECUTED":
                    portfolio.release_pending(qid)
                    rec.outcome = fev.outcome
                    continue

                # Optional causal Last Look check at `ts_ns` using shared LastLookMonitor (< 15% cap)
                if self.cfg.backtest.enable_last_look:
                    ll_requests += 1
                    leg_ps = []
                    valid_ll = True
                    for pid, lm in zip(req.leg_position_ids, legs_meta, strict=True):
                        est = estimate_leg_fair(current_books.get(pid), lm, ts_ns, self.cfg.pricing)
                        if not est.is_valid:
                            valid_ll = False
                            break
                        leg_ps.append(est.fair_prob)
                    declined = False
                    if valid_ll:
                        c_now = corr.estimate_matrix(legs_meta, ts_ns)
                        fair_now = corr.evaluate_joint(leg_ps, c_now.corr_matrix)
                        adv_move = (
                            fair_now - decision.fair_price
                            if req.direction == "BUY"
                            else decision.fair_price - fair_now
                        )
                        if (
                            adv_move > self.cfg.execution.last_look_adverse_move_bps / 10_000.0
                            and ll_monitor.can_decline(ts_ns)
                        ):
                            declined = True
                    ll_monitor.record(declined, ts_ns)
                    if declined:
                        ll_declines += 1
                        portfolio.release_pending(qid)
                        rec.outcome = "DECLINED_LAST_LOOK"
                        continue

                fill_sh = e6_to_float(fev.fill_size_e6)
                fill_price = e6_to_float(fev.fill_price_e6)
                fill_exp_edge = decision.expected_edge_per_share * fill_sh
                fill = Fill(
                    rfq_id=req.rfq_id,
                    quote_id=qid,
                    condition_id=req.condition_id,
                    yes_position_id=req.yes_position_id,
                    no_position_id=req.no_position_id,
                    direction=req.direction,
                    fill_price_e6=fev.fill_price_e6,
                    fill_size_e6=fev.fill_size_e6,
                    fair_price=decision.fair_price,
                    expected_edge_usd=fill_exp_edge,
                    funding_source=decision.funding_source,
                    leg_position_ids=req.leg_position_ids,
                    legs_meta=legs_meta,
                    mode="backtest",
                    status="CONFIRMED",
                    market_clearing_price_e6=fev.market_clearing_price_e6,
                    winners_curse_flag=fev.winners_curse,
                    ts_ns=ts_ns,
                )
                pos_before = portfolio.positions.get(req.condition_id)
                yes_before = pos_before.yes_shares if pos_before is not None else 0.0
                no_before = pos_before.no_shares if pos_before is not None else 0.0
                realized_delta = portfolio.apply_fill(fill, release_quote_id=qid)

                # Keep per-record lot accounting 100% synchronized with Portfolio's executed book
                if fill.direction == "BUY":
                    if fill.funding_source == "inventory" and yes_before >= fill_sh - 1e-6:
                        _reduce_open_lots(open_lots_yes, req.condition_id, min(fill_sh, yes_before))
                        rec.realized_pnl_usd = (rec.realized_pnl_usd or 0.0) + realized_delta
                    else:
                        open_lots_no.setdefault(req.condition_id, []).append(
                            [rec, fill_sh, 1.0 - fill_price]
                        )
                else:
                    if fill.funding_source == "inventory" and no_before >= fill_sh - 1e-6:
                        _reduce_open_lots(open_lots_no, req.condition_id, min(fill_sh, no_before))
                        rec.realized_pnl_usd = (rec.realized_pnl_usd or 0.0) + realized_delta
                    else:
                        open_lots_yes.setdefault(req.condition_id, []).append(
                            [rec, fill_sh, fill_price]
                        )

                fills.append(fill)
                rec.outcome = "EXECUTED"
                rec.fill = fill
                expected_pnl_cum += fill_exp_edge

                compute_var_now = (len(fills) <= 10) or (
                    len(fills) % max(1, sample_var_every_n) == 0
                )
                _record_equity_point(ts_ns, compute_var=compute_var_now)

            elif prio == PRIO_QUOTE_EXPIRY:
                rfq_id, qid, exp_outcome = payload
                active_pending_by_rfq.pop(rfq_id, None)
                portfolio.release_pending(qid)
                rec = record_by_rfq.get(rfq_id)
                if rec is not None and rec.outcome == "PENDING":
                    rec.outcome = exp_outcome

        # Release any remaining pending quotes at end of replay window
        for qid in list(portfolio.pending.keys()):
            pq = portfolio.release_pending(qid)
            if pq is not None:
                active_pending_by_rfq.pop(pq.rfq_id, None)
                rec = record_by_rfq.get(pq.rfq_id)
                if rec is not None and rec.outcome == "PENDING":
                    rec.outcome = "EXPIRED"

        # Final causal MTM valuation for any still-open lots (reconciles exactly to portfolio.unrealized_pnl_usd)
        _mark_open_positions(last_event_ts_ns)
        for cid, lots in open_lots_yes.items():
            pos = portfolio.positions.get(cid)
            if pos is None:
                continue
            for lot_rec, rem_sh, cost_per_sh in lots:
                lot_rec.unrealized_pnl_usd += float(rem_sh) * (
                    pos.last_fair_yes - float(cost_per_sh)
                )
        for cid, lots in open_lots_no.items():
            pos = portfolio.positions.get(cid)
            if pos is None:
                continue
            for lot_rec, rem_sh, cost_per_sh in lots:
                lot_rec.unrealized_pnl_usd += float(rem_sh) * (
                    (1.0 - pos.last_fair_yes) - float(cost_per_sh)
                )

        final_tail = risk_mgr.compute_portfolio_tail_risk(current_leg_probs, last_event_ts_ns)
        if last_event_ts_ns > 0:
            _record_equity_point(last_event_ts_ns, compute_var=True)
        portfolio.assert_conservation()

        netting_opps = analyze_cross_combo_netting(portfolio)
        releasable = sum(op.releasable_pusd for op in netting_opps)

        return ReplayResult(
            config=self.cfg,
            records=records,
            fills=fills,
            equity_curve=equity_curve,
            final_portfolio=portfolio,
            top_leg_exposures=final_tail.top_leg_exposures,
            collateral_return_releasable_usd=releasable,
            last_look_requests=ll_requests,
            last_look_declines=ll_declines,
        )
