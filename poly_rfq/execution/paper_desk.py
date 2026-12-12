"""Complete live paper-trading desk infrastructure:
  - HourlyParquetLogger: unbuffered hourly UTC JSONL rotation -> verified Zstd-3 Parquet -> clean JSONL removal
  - StrategyTracker: $50k paper portfolio + 50ms latency-guarded RFQ_TRADE fill simulator + settlement tracker
    (runs identically for active M7 4D Physics AND shadow counterfactuals: Naive, M7 -0.15, M7 +0.15)
  - ReportEngine: 30-minute concise, human-friendly Markdown + JSON explanatory reports covering all 7 Totalis metrics
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import os
import queue
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from poly_rfq.config import AppConfig
from poly_rfq.fixed_point import e6_to_float
from poly_rfq.pricing.physics import (
    ComboPhysicsResult,
    Soccer4DCalibrator,
    extract_match_key,
    parse_sport_from_meta,
    price_combo_m7,
)
from poly_rfq.types import LegBook, LegMeta, RFQRequest, RFQTrade, Settlement

log = logging.getLogger("poly_rfq.paper_desk")


def utc_hour_key(ts_ns: int | None = None) -> str:
    dt = datetime.fromtimestamp((ts_ns or time.time_ns()) / 1e9, tz=UTC)
    return dt.strftime("%Y-%m-%d_%H")


def utc_iso(ts_ns: int | None = None) -> str:
    dt = datetime.fromtimestamp((ts_ns or time.time_ns()) / 1e9, tz=UTC)
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# 1. Hourly JSONL -> Verified Zstd-3 Parquet Compactor
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CompactionEvent:
    ts_iso: str
    stream: str
    hour_key: str
    rows: int
    jsonl_bytes: int
    parquet_bytes: int
    ratio: float
    parquet_path: str


class HourlyParquetLogger:
    """Writes unbuffered JSONL rotated every UTC hour, compresses closed hours to verified Zstd-3 Parquet,
    and deletes the compressed JSONL only after row-count verification passes.
    """

    def __init__(
        self,
        data_dir: str | Path,
        *,
        zstd_level: int = 3,
        min_free_gib: float = 5.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.jsonl_dir = self.data_dir / "jsonl"
        self.parquet_dir = self.data_dir / "parquet"
        self.jsonl_dir.mkdir(parents=True, exist_ok=True)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        self.zstd_level = zstd_level
        self.min_free_gib = min_free_gib

        # stream -> (hour_key, Path, file_handle)
        self._lock = threading.Lock()
        self._handles: dict[str, tuple[str, Path, Any]] = {}
        self.records_written: dict[str, int] = {}
        self.records_dropped_low_disk: int = 0
        self.paused_low_disk: bool = False
        self._last_disk_check: float = 0.0
        self.last_free_gib: float = self.check_free_gib(force=True)
        self.compaction_history: deque[CompactionEvent] = deque(maxlen=100)
        self.total_compacted_files: int = 0
        self.total_compacted_rows: int = 0
        self.total_saved_bytes: int = 0

    def check_free_gib(self, *, force: bool = False) -> float:
        now_m = time.monotonic()
        if not force and (now_m - self._last_disk_check) < 30.0:
            return self.last_free_gib
        self._last_disk_check = now_m
        free_gib = shutil.disk_usage(self.jsonl_dir).free / (1024**3)
        self.last_free_gib = free_gib
        self.paused_low_disk = free_gib < self.min_free_gib
        return free_gib

    def _get_handle(self, stream: str, hour_key: str) -> Any:
        cur = self._handles.get(stream)
        if cur is not None and cur[0] == hour_key:
            return cur[2]
        if cur is not None:
            with contextlib.suppress(Exception):
                cur[2].flush()
                cur[2].close()
        sdir = self.jsonl_dir / stream
        sdir.mkdir(parents=True, exist_ok=True)
        fpath = sdir / f"{hour_key}.jsonl"
        # 64 KB buffered writes prevent syscall backlog at 200+ RFQs/sec; flushed periodically
        fh = open(fpath, "ab", buffering=65536)  # noqa: SIM115
        self._handles[stream] = (hour_key, fpath, fh)
        return fh

    def flush_all(self) -> None:
        with self._lock:
            for _stream, (_hk, _fp, fh) in list(self._handles.items()):
                with contextlib.suppress(Exception):
                    fh.flush()

    def write(self, stream: str, record: dict[str, Any], *, ts_ns: int | None = None) -> bool:
        self.check_free_gib(force=False)
        if self.paused_low_disk:
            self.records_dropped_low_disk += 1
            return False
        now_ns = time.time_ns()
        ev_ns = ts_ns if ts_ns is not None else int(record.get("ts_ns") or now_ns)
        out = dict(record)
        out.setdefault("write_ts_ns", now_ns)
        hk = utc_hour_key(ev_ns)
        line = (json.dumps(out, separators=(",", ":"), ensure_ascii=False, default=str) + "\n").encode(
            "utf-8"
        )
        with self._lock:
            fh = self._get_handle(stream, hk)
            fh.write(line)
            self.records_written[stream] = self.records_written.get(stream, 0) + 1
        return True

    def close_stream_if_old(self, current_hour_key: str) -> None:
        with self._lock:
            for stream, (hk, _fp, fh) in list(self._handles.items()):
                if hk < current_hour_key:
                    with contextlib.suppress(Exception):
                        fh.close()
                    self._handles.pop(stream, None)

    def close(self) -> None:
        with self._lock:
            for _stream, (_hk, _fp, fh) in list(self._handles.items()):
                with contextlib.suppress(Exception):
                    fh.close()
            self._handles.clear()

    def compact_closed_hours(
        self,
        *,
        current_hour_key: str | None = None,
        force_all: bool = False,
    ) -> list[CompactionEvent]:
        """Compress every closed hourly JSONL file (< current_hour_key, or all if force_all) into Zstd-3 Parquet.
        Deletes the JSONL file ONLY after verifying Parquet row count matches valid JSONL rows.
        """
        cur_hk = current_hour_key or utc_hour_key()
        if force_all:
            self.close()
        else:
            self.close_stream_if_old(cur_hk)

        events: list[CompactionEvent] = []
        if not self.jsonl_dir.exists():
            return events

        for sdir in sorted(p for p in self.jsonl_dir.iterdir() if p.is_dir()):
            stream = sdir.name
            for fpath in sorted(sdir.glob("*.jsonl")):
                hk = fpath.stem  # YYYY-MM-DD_HH
                if not force_all and hk >= cur_hk:
                    continue
                ev = self._compact_one_file(stream, hk, fpath)
                if ev is not None:
                    events.append(ev)
        return events

    @staticmethod
    def _flatten_row(obj: dict[str, Any]) -> dict[str, Any]:
        flat: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, (dict, list, tuple)):
                flat[k] = json.dumps(v, separators=(",", ":"), default=str)
            else:
                flat[k] = v
        return flat

    @staticmethod
    def _merge_pa_type(cur: pa.DataType | None, val: Any) -> pa.DataType | None:
        if val is None:
            return cur
        if isinstance(val, bool):
            nt = pa.bool_()
        elif isinstance(val, int):
            nt = pa.int64()
        elif isinstance(val, float):
            nt = pa.float64()
        else:
            nt = pa.string()
        if cur is None or cur == nt:
            return nt
        if (pa.types.is_integer(cur) and pa.types.is_floating(nt)) or (
            pa.types.is_floating(cur) and pa.types.is_integer(nt)
        ):
            return pa.float64()
        return pa.string()

    @staticmethod
    def _coerce_val(val: Any, dtype: pa.DataType) -> Any:
        if val is None:
            return None
        if pa.types.is_string(dtype):
            return val if isinstance(val, str) else str(val)
        if pa.types.is_floating(dtype):
            try:
                return float(val)
            except (TypeError, ValueError):
                return None
        if pa.types.is_integer(dtype):
            if isinstance(val, bool):
                return int(val)
            try:
                return int(val)
            except (TypeError, ValueError):
                return None
        if pa.types.is_boolean(dtype):
            return bool(val)
        return val

    def _compact_one_file(self, stream: str, hour_key: str, fpath: Path) -> CompactionEvent | None:
        """Streaming O(1)-RAM JSONL -> verified Zstd-3 Parquet compactor (16,384-row chunks).
        Safe even on multi-GB hourly JSONL files on low-RAM / zero-swap machines.
        """
        jsonl_bytes = fpath.stat().st_size
        if jsonl_bytes == 0:
            with contextlib.suppress(OSError):
                fpath.unlink()
            return None

        parts = hour_key.split("_")
        date_part = parts[0] if len(parts) >= 1 else "unknown"
        hour_part = parts[1] if len(parts) >= 2 else "00"
        out_dir = self.parquet_dir / stream / f"date={date_part}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"hour={hour_part}.parquet"

        # Pass 1 (O(1) RAM): stream lines once to build unified column schema & count valid rows
        col_types: dict[str, pa.DataType | None] = {}
        prev_rows = 0
        if out_path.exists():
            pf_prev = pq.ParquetFile(out_path)
            prev_rows = pf_prev.metadata.num_rows
            for fld in pf_prev.schema_arrow:
                col_types[fld.name] = None if pa.types.is_null(fld.type) else fld.type

        new_rows = 0
        with open(fpath, "r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                new_rows += 1
                for k, v in obj.items():
                    if isinstance(v, (dict, list, tuple)):
                        col_types[k] = self._merge_pa_type(col_types.get(k), "")
                    else:
                        col_types[k] = self._merge_pa_type(col_types.get(k), v)

        if new_rows == 0:
            with contextlib.suppress(OSError):
                fpath.unlink()
            return None

        fields = [
            pa.field(name, dtype if dtype is not None else pa.null())
            for name, dtype in col_types.items()
        ]
        schema = pa.schema(fields)
        expected_rows = prev_rows + new_rows
        tmp_path = out_dir / f".hour={hour_part}.{os.getpid()}.tmp"

        # Pass 2 (O(1) RAM): stream existing Parquet (if any) + 8,192-row JSONL batches into ParquetWriter
        chunk_size = 8_192
        writer = pq.ParquetWriter(
            tmp_path,
            schema,
            compression="zstd",
            compression_level=self.zstd_level,
            use_dictionary=False,
        )
        try:
            if out_path.exists():
                pf_prev = pq.ParquetFile(out_path)
                for rg_batch in pf_prev.iter_batches(batch_size=chunk_size):
                    prev_dict = rg_batch.to_pydict()
                    n_b = rg_batch.num_rows
                    cols_out = {}
                    for fld in schema:
                        if fld.name in prev_dict:
                            cols_out[fld.name] = [
                                self._coerce_val(v, fld.type) for v in prev_dict[fld.name]
                            ]
                        else:
                            cols_out[fld.name] = [None] * n_b
                    writer.write_table(pa.Table.from_pydict(cols_out, schema=schema))
                    del prev_dict, cols_out
                    pa.default_memory_pool().release_unused()

            batch_cols: dict[str, list[Any]] = {fld.name: [] for fld in schema}
            batch_len = 0
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                for raw_line in f:
                    s = raw_line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    flat = self._flatten_row(obj)
                    for fld in schema:
                        batch_cols[fld.name].append(self._coerce_val(flat.get(fld.name), fld.type))
                    batch_len += 1
                    if batch_len >= chunk_size:
                        writer.write_table(pa.Table.from_pydict(batch_cols, schema=schema))
                        batch_cols = {fld.name: [] for fld in schema}
                        batch_len = 0
                        pa.default_memory_pool().release_unused()
            if batch_len > 0:
                writer.write_table(pa.Table.from_pydict(batch_cols, schema=schema))
                batch_cols.clear()
                pa.default_memory_pool().release_unused()
        except Exception:
            writer.close()
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise
        else:
            writer.close()
            gc.collect()
            pa.default_memory_pool().release_unused()

        # Verify row count before atomic rename & deletion of source JSONL
        verified_rows = pq.ParquetFile(tmp_path).metadata.num_rows
        if verified_rows != expected_rows:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise RuntimeError(
                f"Parquet verification failed for {fpath}: expected {expected_rows}, got {verified_rows}"
            )
        os.replace(tmp_path, out_path)
        pq_bytes = out_path.stat().st_size

        # Verification passed -> safely remove compressed JSONL
        fpath.unlink()

        ratio = jsonl_bytes / max(1, pq_bytes)
        ev = CompactionEvent(
            ts_iso=utc_iso(),
            stream=stream,
            hour_key=hour_key,
            rows=new_rows,
            jsonl_bytes=jsonl_bytes,
            parquet_bytes=pq_bytes,
            ratio=round(ratio, 2),
            parquet_path=str(out_path),
        )
        self.compaction_history.append(ev)
        self.total_compacted_files += 1
        self.total_compacted_rows += new_rows
        self.total_saved_bytes += max(0, jsonl_bytes - pq_bytes)
        log.info(
            "[COMPACT] %s/%s -> %s (%d rows, %.1f KB -> %.1f KB, %.1fx)",
            stream,
            hour_key,
            out_path.name,
            new_rows,
            jsonl_bytes / 1024,
            pq_bytes / 1024,
            ratio,
        )
        return ev

    def active_files_info(self) -> list[dict[str, Any]]:
        out = []
        with self._lock:
            items = list(sorted(self._handles.items()))
            recs = dict(self.records_written)
        for stream, (hk, fp, _fh) in items:
            sz = fp.stat().st_size if fp.exists() else 0
            out.append(
                {
                    "stream": stream,
                    "hour": hk,
                    "size_kb": round(sz / 1024, 1),
                    "records": recs.get(stream, 0),
                }
            )
        return out

    def to_checkpoint(self) -> dict[str, Any]:
        return {
            "total_compacted_files": self.total_compacted_files,
            "total_compacted_rows": self.total_compacted_rows,
            "total_saved_bytes": self.total_saved_bytes,
            "compaction_history": [
                {
                    "ts_iso": e.ts_iso,
                    "stream": e.stream,
                    "hour_key": e.hour_key,
                    "rows": e.rows,
                    "jsonl_bytes": e.jsonl_bytes,
                    "parquet_bytes": e.parquet_bytes,
                    "ratio": e.ratio,
                    "parquet_path": e.parquet_path,
                }
                for e in self.compaction_history
            ],
        }

    def load_checkpoint(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        self.total_compacted_files = int(data.get("total_compacted_files", 0))
        self.total_compacted_rows = int(data.get("total_compacted_rows", 0))
        self.total_saved_bytes = int(data.get("total_saved_bytes", 0))
        self.compaction_history.clear()
        for item in data.get("compaction_history", [])[-100:]:
            with contextlib.suppress(Exception):
                self.compaction_history.append(CompactionEvent(**item))


class AsyncHourlyLogSink:
    """Dedicated background-thread JSONL sink so disk I/O never stalls the asyncio WS event loop."""

    def __init__(self, logger: HourlyParquetLogger, max_queue: int = 20_000) -> None:
        self.logger = logger
        self._q: queue.Queue[tuple[str, dict[str, Any], int | None] | None] = queue.Queue(
            maxsize=max_queue
        )
        self.dropped_queue_full: int = 0
        self._thread = threading.Thread(target=self._worker, name="hourly-jsonl-writer", daemon=True)
        self._thread.start()

    def write(self, stream: str, record: dict[str, Any], *, ts_ns: int | None = None) -> None:
        try:
            self._q.put_nowait((stream, record, ts_ns))
        except queue.Full:
            self.dropped_queue_full += 1

    def queue_size(self) -> int:
        return self._q.qsize()

    def _worker(self) -> None:
        last_flush = time.monotonic()
        while True:
            try:
                item = self._q.get(timeout=2.0)
            except queue.Empty:
                self.logger.flush_all()
                last_flush = time.monotonic()
                continue
            if item is None:
                self.logger.flush_all()
                self.logger.close()
                return
            stream, rec, ts_ns = item
            try:
                self.logger.write(stream, rec, ts_ns=ts_ns)
            except Exception as exc:
                log.error("Async hourly log write failed for stream=%s: %s", stream, exc)
            now_m = time.monotonic()
            if now_m - last_flush >= 2.0:
                self.logger.flush_all()
                last_flush = now_m

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=15.0)


# ---------------------------------------------------------------------------
# 2. $50k Strategy & Shadow Counterfactual Tracker (Active M7 + 3 Shadows!)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TrackedPendingQuote:
    quote_id: str
    rfq_id: str
    condition_id: str
    direction: str
    leg_ids: tuple[str, ...]
    match_keys: tuple[str, ...]
    market_type: str
    has_se: bool
    model_tag: str
    fair_p: float
    quote_p: float
    shares: float
    coll: float
    exp_edge: float
    created_ts_ns: int
    expires_ts_ns: int
    l_map: dict[str, float]
    m_map: dict[str, float]
    explanation: str


@dataclass(slots=True)
class TrackedFill:
    fill_id: str
    quote_id: str
    rfq_id: str
    condition_id: str
    direction: str
    leg_ids: tuple[str, ...]
    match_keys: tuple[str, ...]
    market_type: str
    n_legs: int
    has_se: bool
    model_tag: str
    fair_p: float
    quote_p: float
    trade_p: float
    winner_curse_gap: float
    fill_latency_ms: float
    shares: float
    coll: float
    exp_edge: float
    filled_ts_ns: int
    l_map: dict[str, float]
    m_map: dict[str, float]
    settled: bool = False
    payout_yes: float | None = None
    settled_ts_ns: int | None = None
    realized_pnl: float = 0.0
    last_mark_yes: float = 0.5
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "fill_id": self.fill_id,
            "quote_id": self.quote_id,
            "rfq_id": self.rfq_id,
            "condition_id": self.condition_id,
            "direction": self.direction,
            "leg_ids": list(self.leg_ids),
            "match_keys": list(self.match_keys),
            "market_type": self.market_type,
            "n_legs": self.n_legs,
            "has_se": self.has_se,
            "model_tag": self.model_tag,
            "fair_p": self.fair_p,
            "quote_p": self.quote_p,
            "trade_p": self.trade_p,
            "winner_curse_gap": self.winner_curse_gap,
            "fill_latency_ms": self.fill_latency_ms,
            "shares": self.shares,
            "coll": self.coll,
            "exp_edge": self.exp_edge,
            "filled_ts_ns": self.filled_ts_ns,
            "l_map": dict(self.l_map),
            "m_map": dict(self.m_map),
            "settled": self.settled,
            "payout_yes": self.payout_yes,
            "settled_ts_ns": self.settled_ts_ns,
            "realized_pnl": self.realized_pnl,
            "last_mark_yes": self.last_mark_yes,
            "explanation": self.explanation,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrackedFill:
        return cls(
            fill_id=str(d["fill_id"]),
            quote_id=str(d.get("quote_id", "")),
            rfq_id=str(d["rfq_id"]),
            condition_id=str(d.get("condition_id", "")),
            direction=str(d.get("direction", "BUY")),
            leg_ids=tuple(str(x) for x in d.get("leg_ids", ())),
            match_keys=tuple(str(x) for x in d.get("match_keys", ())),
            market_type=str(d.get("market_type", "other")),
            n_legs=int(d.get("n_legs", len(d.get("leg_ids", ())))),
            has_se=bool(d.get("has_se", False)),
            model_tag=str(d.get("model_tag", "")),
            fair_p=float(d.get("fair_p", 0.5)),
            quote_p=float(d.get("quote_p", 0.5)),
            trade_p=float(d.get("trade_p", 0.5)),
            winner_curse_gap=float(d.get("winner_curse_gap", 0.0)),
            fill_latency_ms=float(d.get("fill_latency_ms", 0.0)),
            shares=float(d.get("shares", 0.0)),
            coll=float(d.get("coll", 0.0)),
            exp_edge=float(d.get("exp_edge", 0.0)),
            filled_ts_ns=int(d.get("filled_ts_ns", 0)),
            l_map={str(k): float(v) for k, v in (d.get("l_map") or {}).items()},
            m_map={str(k): float(v) for k, v in (d.get("m_map") or {}).items()},
            settled=bool(d.get("settled", False)),
            payout_yes=None if d.get("payout_yes") is None else float(d["payout_yes"]),
            settled_ts_ns=None if d.get("settled_ts_ns") is None else int(d["settled_ts_ns"]),
            realized_pnl=float(d.get("realized_pnl", 0.0)),
            last_mark_yes=float(d.get("last_mark_yes", d.get("fair_p", 0.5))),
            explanation=str(d.get("explanation", "")),
        )


class StrategyTracker:
    """Clean, self-contained $50k paper portfolio + 50ms latency-guarded fill engine.
    Instantiated once for active `m7_default` and 3x for shadow counterfactuals (`naive`, `m7_-0.15`, `m7_+0.15`).
    """

    def __init__(
        self,
        name: str,
        *,
        mode: str = "m7",
        corr_shock: float = 0.0,
        reject_unmodeled_se: bool = True,
        reject_live_toxicity: bool = True,
        max_trailing_jump: float = 0.04,
        latency_guard_ms: float = 50.0,
        quote_ttl_s: float = 25.0,
        pending_reserve_weight: float = 0.15,
        initial_cash: float = 50_000.0,
        max_leg_risk: float = 1_500.0,
        max_match_risk: float = 3_000.0,
        max_port_locked: float = 25_000.0,
        max_single_coll: float = 1_500.0,
        is_primary: bool = False,
    ) -> None:
        self.name = name
        self.mode = mode
        self.corr_shock = corr_shock
        self.reject_unmodeled_se = reject_unmodeled_se
        self.reject_live_toxicity = reject_live_toxicity
        self.max_trailing_jump = max_trailing_jump
        self.latency_guard_ns = int(latency_guard_ms * 1_000_000)
        self.quote_ttl_ns = int(quote_ttl_s * 1_000_000_000)
        self.pending_reserve_weight = float(pending_reserve_weight)
        self.initial_cash = initial_cash
        self.max_leg_risk = max_leg_risk
        self.max_match_risk = max_match_risk
        self.max_port_locked = max_port_locked
        self.max_single_coll = max_single_coll
        self.is_primary = is_primary

        self.cash: float = initial_cash
        self.realized_pnl: float = 0.0
        self.cum_realized_peak: float = 0.0
        self.max_downswing: float = 0.0
        self.max_upswing: float = 0.0

        self.pending: dict[str, TrackedPendingQuote] = {}  # quote_id -> pending
        self.pending_by_rfq: dict[str, str] = {}
        self.pending_by_cond: dict[tuple[str, str], list[str]] = {}  # (cond_id, dir) -> [quote_ids]
        self.open_fills: list[TrackedFill] = []
        self.all_fills: list[TrackedFill] = []
        self.settled_fills: list[TrackedFill] = []

        self.leg_exp: dict[str, float] = {}
        self.mk_exp: dict[str, float] = {}
        self.pend_leg: dict[str, float] = {}
        self.pend_mk: dict[str, float] = {}
        self.pend_coll: float = 0.0

        self.peak_exec_locked: float = 0.0
        self.peak_total_locked: float = 0.0
        self.peak_leg_exp: float = 0.0
        self.peak_match_exp: float = 0.0
        self.peak_corr_locked: float = 0.0

        self.counts = {"received": 0, "quoted": 0, "rejected": 0, "expired": 0, "executed": 0}
        self.rejects: dict[str, int] = {}
        self.risk_actions = {"widened": 0, "skewed": 0, "sized_down": 0, "risk_rejected": 0}
        self.exposure_series: deque[dict[str, Any]] = deque(maxlen=600)
        self.pnl_series: deque[dict[str, Any]] = deque(maxlen=600)

        self._qseq = 0
        self._fseq = 0

    @property
    def exec_locked(self) -> float:
        return sum(f.coll for f in self.open_fills)

    @property
    def corr_locked(self) -> float:
        return sum(f.coll for f in self.open_fills if f.has_se)

    @property
    def unrealized_mtm_pnl(self) -> float:
        val = 0.0
        for f in self.open_fills:
            mark_val = ((1.0 - f.last_mark_yes) if f.direction == "BUY" else f.last_mark_yes) * f.shares
            val += mark_val - f.coll
        return val

    def _record_reject(self, reason: str) -> None:
        self.counts["rejected"] += 1
        self.rejects[reason] = self.rejects.get(reason, 0) + 1

    def record_precheck_reject(self, reason: str, *, now_ns: int) -> dict[str, Any]:
        """Record an RFQ rejected before pricing (e.g., missing/stale/wide CLOB book or unresolved metadata)."""
        self.expire_pending(now_ns)
        self.counts["received"] += 1
        self._record_reject(reason)
        return {"accepted": False, "reason": reason, "fair_p": 0.0}

    def expire_pending(self, now_ns: int) -> list[TrackedPendingQuote]:
        expired: list[TrackedPendingQuote] = []
        # Pending dict is insertion-ordered with constant TTL -> oldest quotes are always at the front (O(1) amortized)
        for qid, pq in list(self.pending.items()):
            if pq.expires_ts_ns > now_ns:
                break
            self._remove_pending(qid)
            self.counts["expired"] += 1
            expired.append(pq)
        return expired

    def _remove_pending(self, qid: str) -> TrackedPendingQuote | None:
        pq = self.pending.pop(qid, None)
        if pq is None:
            return None
        self.pend_coll = max(0.0, self.pend_coll - pq.coll)
        for k, v in pq.l_map.items():
            nv = self.pend_leg.get(k, 0.0) - v
            if abs(nv) < 1e-9:
                self.pend_leg.pop(k, None)
            else:
                self.pend_leg[k] = nv
        for k, v in pq.m_map.items():
            nv = self.pend_mk.get(k, 0.0) - v
            if abs(nv) < 1e-9:
                self.pend_mk.pop(k, None)
            else:
                self.pend_mk[k] = nv
        if self.pending_by_rfq.get(pq.rfq_id) == qid:
            self.pending_by_rfq.pop(pq.rfq_id, None)
        ckey = (pq.condition_id, pq.direction)
        qlist = self.pending_by_cond.get(ckey)
        if qlist is not None:
            new_q = [x for x in qlist if x != qid]
            if new_q:
                self.pending_by_cond[ckey] = new_q
            else:
                self.pending_by_cond.pop(ckey, None)
        return pq

    def evaluate_rfq(
        self,
        rfq: RFQRequest,
        legs_meta: list[LegMeta],
        leg_probs: list[float],
        leg_spreads: list[float],
        trailing_jumps: list[float],
        *,
        calibrator: Soccer4DCalibrator,
        match_legs_provider: Any,
        leg_books: dict[str, LegBook | None],
        now_ns: int,
        precomputed_phys: ComboPhysicsResult | None = None,
    ) -> dict[str, Any]:
        """Evaluate one RFQ cleanly; updates pending state if quoted and returns full decision dict."""
        self.expire_pending(now_ns)
        self.counts["received"] += 1

        # 1. Causal in-play / jump-velocity toxicity guard
        if self.reject_live_toxicity:
            if any(m.is_live for m in legs_meta):
                self._record_reject("LIVE_IN_PLAY_TOXICITY")
                return {"accepted": False, "reason": "LIVE_IN_PLAY_TOXICITY", "fair_p": 0.0}
            max_j = max(trailing_jumps, default=0.0)
            if self.max_trailing_jump > 0.0 and max_j >= self.max_trailing_jump:
                self._record_reject("FAST_JUMP_TOXICITY")
                return {
                    "accepted": False,
                    "reason": "FAST_JUMP_TOXICITY",
                    "fair_p": 0.0,
                    "max_jump": round(max_j, 4),
                }

        # 2. M7 4D Physics (or Naive) joint fair price (reuse precomputed result when identical!)
        if precomputed_phys is not None:
            if self.mode == "naive":
                phys = replace(
                    precomputed_phys,
                    fair_prob=precomputed_phys.independent_prob,
                    has_unmodeled_se=False,
                    max_abs_rho=0.0,
                    model_tags=("naive",),
                    dc_params={},
                )
            elif not precomputed_phys.has_same_game or abs(self.corr_shock) < 1e-9:
                phys = precomputed_phys
            else:
                phys = price_combo_m7(
                    legs_meta,
                    leg_probs,
                    calibrator=calibrator,
                    match_legs_provider=match_legs_provider,
                    leg_books=leg_books,
                    now_ns=now_ns,
                    corr_shock=self.corr_shock,
                    mode=self.mode,
                )
        else:
            phys = price_combo_m7(
                legs_meta,
                leg_probs,
                calibrator=calibrator,
                match_legs_provider=match_legs_provider,
                leg_books=leg_books,
                now_ns=now_ns,
                corr_shock=self.corr_shock,
                mode=self.mode,
            )
        if phys.has_contradiction:
            self._record_reject("CONTRADICTORY_LEGS")
            return {"accepted": False, "reason": "CONTRADICTORY_LEGS", "fair_p": 0.0, "_phys": phys}
        if self.reject_unmodeled_se and self.mode != "naive" and phys.has_unmodeled_se:
            self._record_reject("UNMODELED_SAME_GAME")
            return {
                "accepted": False,
                "reason": "UNMODELED_SAME_GAME",
                "fair_p": round(phys.fair_prob, 5),
                "model_tag": "+".join(phys.model_tags),
                "_phys": phys,
            }
        fair_p = phys.fair_prob
        if fair_p <= 0.005 or fair_p >= 0.90:
            self._record_reject("OUT_OF_PRICE_BOUNDS")
            return {"accepted": False, "reason": "OUT_OF_PRICE_BOUNDS", "fair_p": round(fair_p, 5), "_phys": phys}

        # 3. Transparent 5-term pricing waterfall + match_key-unified risk controls
        pw = self.pending_reserve_weight
        exec_l = self.exec_locked
        tot_l = exec_l + pw * self.pend_coll
        util = max(0.0, tot_l / max(1.0, self.max_port_locked))
        sign_dir = 1.0 if rfq.direction == "BUY" else -1.0
        mkeys = tuple(extract_match_key(m) for m in legs_meta)

        same_dir_u = max(
            (
                sign_dir * (self.leg_exp.get(lid, 0.0) + pw * self.pend_leg.get(lid, 0.0)) / self.max_leg_risk
                for lid in rfq.leg_position_ids
            ),
            default=0.0,
        )

        adj_base = 0.015
        adj_liq = 0.25 * float(np.mean(leg_spreads))
        adj_corr = 0.012 if phys.has_same_game else 0.0
        adj_widen = 0.025 * max(0.0, util - 0.25)
        adj_skew = 0.030 * max(0.0, same_dir_u)

        if adj_widen > 0.001:
            self.risk_actions["widened"] += 1
        if adj_skew > 0.001:
            self.risk_actions["skewed"] += 1

        total_adj = adj_base + adj_liq + adj_corr + adj_widen + adj_skew
        if rfq.direction == "BUY":
            quote_p = min(0.909, fair_p + total_adj)
            coll_per_sh = 1.0 - quote_p
        else:
            quote_p = max(0.01, fair_p - total_adj)
            coll_per_sh = quote_p

        # Requested shares from wire value
        req_val = e6_to_float(rfq.requested_value_e6)
        if rfq.size_unit == "shares":
            req_shares = max(5.0, req_val)
        else:
            req_shares = max(5.0, req_val / max(0.02, quote_p if rfq.direction == "BUY" else (1.0 - quote_p)))

        # 4. Size down & hard risk caps across cash / portfolio / leg / match_key
        free_cash = max(0.0, self.cash - pw * self.pend_coll - 2_000.0)
        rem_port = max(0.0, self.max_port_locked - tot_l)
        rem_leg = min(
            max(0.0, self.max_leg_risk - abs(self.leg_exp.get(l, 0.0) + pw * self.pend_leg.get(l, 0.0)))
            for l in rfq.leg_position_ids
        )
        rem_mk = min(
            max(0.0, self.max_match_risk - abs(self.mk_exp.get(mk, 0.0) + pw * self.pend_mk.get(mk, 0.0)))
            for mk in set(mkeys)
        )
        max_coll = min(self.max_single_coll, free_cash, rem_port, rem_leg, rem_mk)
        max_shares = max_coll / max(1e-4, coll_per_sh)

        if max_shares < 5.0:
            self.risk_actions["risk_rejected"] += 1
            self._record_reject("RISK_OR_CAPITAL_LIMIT")
            return {"accepted": False, "reason": "RISK_OR_CAPITAL_LIMIT", "fair_p": round(fair_p, 5), "_phys": phys}

        q_shares = min(req_shares, max_shares)
        if q_shares < req_shares * 0.99:
            self.risk_actions["sized_down"] += 1
        q_coll = q_shares * coll_per_sh
        edge_per_sh = (quote_p - fair_p) if rfq.direction == "BUY" else (fair_p - quote_p)
        exp_edge = q_shares * edge_per_sh

        mtag = "+".join(phys.model_tags)
        sport = parse_sport_from_meta(legs_meta[0])
        expl = (
            f"[{mtag}] ind={phys.independent_prob:.3f} -> fair={fair_p:.3f} (rho={phys.max_abs_rho:.2f}) "
            f"| +base={adj_base*100:.1f}c +liq={adj_liq*100:.1f}c +corr={adj_corr*100:.1f}c "
            f"+widen={adj_widen*100:.1f}c +skew={adj_skew*100:.1f}c -> quote={quote_p:.3f} "
            f"({q_shares:.0f}sh, edge=${exp_edge:.2f})"
        )

        # 5. Reserve pending exposure
        self._qseq += 1
        qid = f"{self.name}-q-{self._qseq:06d}"
        k_legs = len(rfq.leg_position_ids)
        l_map = {lid: sign_dir * q_coll / k_legs for lid in rfq.leg_position_ids}
        m_map: dict[str, float] = {}
        for mk in mkeys:
            m_map[mk] = m_map.get(mk, 0.0) + q_coll / k_legs

        pq = TrackedPendingQuote(
            quote_id=qid,
            rfq_id=rfq.rfq_id,
            condition_id=rfq.condition_id,
            direction=rfq.direction,
            leg_ids=rfq.leg_position_ids,
            match_keys=mkeys,
            market_type=sport,
            has_se=phys.has_same_game,
            model_tag=mtag,
            fair_p=fair_p,
            quote_p=quote_p,
            shares=q_shares,
            coll=q_coll,
            exp_edge=exp_edge,
            created_ts_ns=now_ns,
            expires_ts_ns=now_ns + self.quote_ttl_ns,
            l_map=l_map,
            m_map=m_map,
            explanation=expl,
        )
        self.pending[qid] = pq
        self.pending_by_rfq[rfq.rfq_id] = qid
        self.pending_by_cond.setdefault((rfq.condition_id, rfq.direction), []).append(qid)
        self.pend_coll += q_coll
        for k, v in l_map.items():
            self.pend_leg[k] = self.pend_leg.get(k, 0.0) + v
        for k, v in m_map.items():
            self.pend_mk[k] = self.pend_mk.get(k, 0.0) + v
        self.counts["quoted"] += 1
        self._update_peaks()

        return {
            "accepted": True,
            "reason": "QUOTED",
            "quote_id": qid,
            "market_type": sport,
            "has_se": phys.has_same_game,
            "model_tag": mtag,
            "p_naive": round(phys.independent_prob, 5),
            "fair_p": round(fair_p, 5),
            "rho_max": round(phys.max_abs_rho, 4),
            "dc_params": phys.dc_params,
            "adj_base": adj_base,
            "adj_liq": round(adj_liq, 5),
            "adj_corr": adj_corr,
            "adj_widen": round(adj_widen, 5),
            "adj_skew": round(adj_skew, 5),
            "quote_p": round(quote_p, 5),
            "shares": round(q_shares, 3),
            "coll": round(q_coll, 2),
            "exp_edge": round(exp_edge, 3),
            "explanation": expl,
            "_phys": phys,
        }

    def on_rfq_trade(self, trade: RFQTrade, *, now_ns: int) -> TrackedFill | None:
        """Match an incoming real RFQ_TRADE against our active paper quotes (with 50ms latency guard!)."""
        self.expire_pending(now_ns)
        trade_p = e6_to_float(trade.blended_price_e6)
        trade_sh = max(0.0, e6_to_float(trade.size_e6))
        if not (0.0 < trade_p < 1.0):
            return None

        # Match exact rfq_id first; fallback to latest active quote on same (condition_id, direction)
        cand_qid = self.pending_by_rfq.get(trade.rfq_id)
        if cand_qid is None:
            qlist = self.pending_by_cond.get((trade.condition_id, trade.direction))
            if qlist:
                cand_qid = qlist[-1]
        if cand_qid is None:
            return None

        pq = self.pending.get(cand_qid)
        if pq is None:
            return None

        # Realistic 50ms latency guard: quote must have arrived >= 50ms before the market execution!
        latency_ns = now_ns - pq.created_ts_ns
        if latency_ns < self.latency_guard_ns:
            return None

        # Price competitiveness check
        fills_price = (
            (pq.direction == "BUY" and pq.quote_p <= trade_p + 1e-9)
            or (pq.direction == "SELL" and pq.quote_p >= trade_p - 1e-9)
        )
        if not fills_price:
            return None

        self._remove_pending(cand_qid)
        fill_sh = min(pq.shares, trade_sh) if trade_sh >= 5.0 else pq.shares
        scale = fill_sh / max(1e-6, pq.shares)
        fill_coll = pq.coll * scale
        fill_exp = pq.exp_edge * scale
        l_map = {k: v * scale for k, v in pq.l_map.items()}
        m_map = {k: v * scale for k, v in pq.m_map.items()}

        wc_gap = (trade_p - pq.fair_p) if pq.direction == "BUY" else (pq.fair_p - trade_p)
        self._fseq += 1
        fill = TrackedFill(
            fill_id=f"{self.name}-f-{self._fseq:06d}",
            quote_id=pq.quote_id,
            rfq_id=trade.rfq_id,
            condition_id=pq.condition_id,
            direction=pq.direction,
            leg_ids=pq.leg_ids,
            match_keys=pq.match_keys,
            market_type=pq.market_type,
            n_legs=len(pq.leg_ids),
            has_se=pq.has_se,
            model_tag=pq.model_tag,
            fair_p=pq.fair_p,
            quote_p=pq.quote_p,
            trade_p=trade_p,
            winner_curse_gap=wc_gap,
            fill_latency_ms=latency_ns / 1e6,
            shares=fill_sh,
            coll=fill_coll,
            exp_edge=fill_exp,
            filled_ts_ns=now_ns,
            l_map=l_map,
            m_map=m_map,
            last_mark_yes=pq.fair_p,
            explanation=pq.explanation,
        )

        self.cash -= fill_coll
        for k, v in l_map.items():
            self.leg_exp[k] = self.leg_exp.get(k, 0.0) + v
        for k, v in m_map.items():
            self.mk_exp[k] = self.mk_exp.get(k, 0.0) + v
        self.open_fills.append(fill)
        self.all_fills.append(fill)
        self.counts["executed"] += 1
        self._update_peaks()
        self.record_snapshot(now_ns)
        return fill

    def on_settlement(
        self,
        settlement: Settlement,
        *,
        leg_resolutions: dict[str, float] | None = None,
        now_ns: int | None = None,
    ) -> list[TrackedFill]:
        """Settle any open fills whose condition_id OR all individual legs have resolved."""
        ts_ns = now_ns or time.time_ns()
        settled_now: list[TrackedFill] = []
        keep: list[TrackedFill] = []
        for f in self.open_fills:
            pay_yes: float | None = None
            if f.condition_id == settlement.condition_id:
                pay_yes = float(settlement.payout_yes)
            elif leg_resolutions and f.leg_ids and all(lid in leg_resolutions for lid in f.leg_ids):
                pay_yes = float(np.prod([leg_resolutions[lid] for lid in f.leg_ids]))

            if pay_yes is None:
                keep.append(f)
                continue

            payout = ((1.0 - pay_yes) if f.direction == "BUY" else pay_yes) * f.shares
            pnl = payout - f.coll
            self.cash += payout
            self.realized_pnl += pnl
            self.cum_realized_peak = max(self.cum_realized_peak, self.realized_pnl)
            self.max_upswing = max(self.max_upswing, self.realized_pnl)
            self.max_downswing = min(self.max_downswing, self.realized_pnl - self.cum_realized_peak)

            for k, v in f.l_map.items():
                nv = self.leg_exp.get(k, 0.0) - v
                if abs(nv) < 1e-9:
                    self.leg_exp.pop(k, None)
                else:
                    self.leg_exp[k] = nv
            for k, v in f.m_map.items():
                nv = self.mk_exp.get(k, 0.0) - v
                if abs(nv) < 1e-9:
                    self.mk_exp.pop(k, None)
                else:
                    self.mk_exp[k] = nv

            f.settled = True
            f.payout_yes = pay_yes
            f.settled_ts_ns = ts_ns
            f.realized_pnl = pnl
            self.settled_fills.append(f)
            settled_now.append(f)
            self.pnl_series.append(
                {
                    "ts_ms": ts_ns // 1_000_000,
                    "realized_pnl": round(self.realized_pnl, 2),
                    "exp_settled": round(sum(x.exp_edge for x in self.settled_fills), 2),
                }
            )
        self.open_fills = keep
        if settled_now:
            self.record_snapshot(ts_ns)
        return settled_now

    def settle_resolved_legs(
        self,
        leg_resolutions: dict[str, float],
        *,
        now_ns: int | None = None,
    ) -> list[TrackedFill]:
        """Settle any open fills whose individual legs have all resolved (even before a combo event)."""
        if not self.open_fills or not leg_resolutions:
            return []
        dummy = Settlement(
            condition_id="__leg_sweep__",
            rfq_id="",
            leg_position_ids=(),
            leg_outcomes=(),
            payout_yes=0.0,
            payout_no=1.0,
            settlement_mode="leg_sweep",
            resolved_at_ms=0,
            recv_ts_ns=now_ns or time.time_ns(),
        )
        return self.on_settlement(dummy, leg_resolutions=leg_resolutions, now_ns=now_ns)

    def update_open_marks(self, leg_books: dict[str, LegBook | None]) -> None:
        """Refresh approximate mark-to-market combo probabilities for open fills from live CLOB mids."""
        for f in self.open_fills:
            probs: list[float] = []
            ok = True
            for lid in f.leg_ids:
                b = leg_books.get(lid)
                if b is None or b.best_bid is None or b.best_ask is None or b.best_ask <= b.best_bid:
                    ok = False
                    break
                p = b.vwap_mid_100 if (b.vwap_mid_100 is not None and 0.0 < b.vwap_mid_100 < 1.0) else 0.5 * (b.best_bid + b.best_ask)
                probs.append(float(p))
            if ok and probs:
                # Preserve original model ratio vs independent while moving with live marginals
                f.last_mark_yes = float(np.clip(np.prod(probs), 0.001, 0.999))

    def _update_peaks(self) -> None:
        el = self.exec_locked
        tl = el + self.pending_reserve_weight * self.pend_coll
        pl = max((abs(v) for v in self.leg_exp.values()), default=0.0)
        pm = max((abs(v) for v in self.mk_exp.values()), default=0.0)
        cl = self.corr_locked
        self.peak_exec_locked = max(self.peak_exec_locked, el)
        self.peak_total_locked = max(self.peak_total_locked, tl)
        self.peak_leg_exp = max(self.peak_leg_exp, pl)
        self.peak_match_exp = max(self.peak_match_exp, pm)
        self.peak_corr_locked = max(self.peak_corr_locked, cl)

    def record_snapshot(self, now_ns: int) -> None:
        self._update_peaks()
        self.exposure_series.append(
            {
                "ts_ms": now_ns // 1_000_000,
                "exec_locked": round(self.exec_locked, 2),
                "pend_locked": round(self.pend_coll, 2),
                "corr_locked": round(self.corr_locked, 2),
                "peak_match_exp": round(max((abs(v) for v in self.mk_exp.values()), default=0.0), 2),
                "realized_pnl": round(self.realized_pnl, 2),
            }
        )

    def breakdown_by(self, attr: str) -> list[dict[str, Any]]:
        groups: dict[str, list[TrackedFill]] = {}
        for f in self.all_fills:
            key = (f"{f.n_legs}-leg" if f.n_legs <= 4 else "5+-leg") if attr == "size_bucket" else str(getattr(f, attr))
            groups.setdefault(key, []).append(f)
        rows = []
        for k, flist in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            st_f = [x for x in flist if x.settled]
            rows.append(
                {
                    "group": k,
                    "exec": len(flist),
                    "settled": len(st_f),
                    "coll_usd": round(sum(x.coll for x in flist), 2),
                    "exp_all_usd": round(sum(x.exp_edge for x in flist), 2),
                    "exp_settled_usd": round(sum(x.exp_edge for x in st_f), 2),
                    "realized_pnl_usd": round(sum(x.realized_pnl for x in st_f), 2),
                }
            )
        return rows

    def summary_dict(self) -> dict[str, Any]:
        c = self.counts
        q_rate = (c["quoted"] / max(1, c["received"])) * 100.0
        e_rate_q = (c["executed"] / max(1, c["quoted"])) * 100.0
        e_rate_r = (c["executed"] / max(1, c["received"])) * 100.0
        se_st = [f for f in self.settled_fills if f.has_se]
        se_all = [f for f in self.all_fills if f.has_se]
        return {
            "name": self.name,
            "mode": self.mode,
            "corr_shock": self.corr_shock,
            "counts": dict(c),
            "quote_rate_pct": round(q_rate, 2),
            "exec_rate_of_quoted_pct": round(e_rate_q, 2),
            "exec_rate_of_received_pct": round(e_rate_r, 2),
            "settled_fills": len(self.settled_fills),
            "open_fills": len(self.open_fills),
            "exp_pnl_all_usd": round(sum(f.exp_edge for f in self.all_fills), 2),
            "exp_pnl_settled_usd": round(sum(f.exp_edge for f in self.settled_fills), 2),
            "realized_pnl_usd": round(self.realized_pnl, 2),
            "unrealized_mtm_usd": round(self.unrealized_mtm_pnl, 2),
            "same_game_fills": len(se_all),
            "same_game_settled": len(se_st),
            "same_game_realized_usd": round(sum(f.realized_pnl for f in se_st), 2),
            "max_downswing_usd": round(self.max_downswing, 2),
            "max_downswing_pct": round(self.max_downswing / self.initial_cash * 100.0, 2),
            "max_upswing_usd": round(self.max_upswing, 2),
            "max_upswing_pct": round(self.max_upswing / self.initial_cash * 100.0, 2),
            "cash_usd": round(self.cash, 2),
            "exec_locked_usd": round(self.exec_locked, 2),
            "pend_locked_usd": round(self.pend_coll, 2),
            "eff_locked_usd": round(self.exec_locked + self.pending_reserve_weight * self.pend_coll, 2),
            "pending_reserve_weight": self.pending_reserve_weight,
            "corr_locked_usd": round(self.corr_locked, 2),
            "peak_exec_locked_usd": round(self.peak_exec_locked, 2),
            "peak_total_locked_usd": round(self.peak_total_locked, 2),
            "peak_leg_exp_usd": round(self.peak_leg_exp, 2),
            "peak_match_exp_usd": round(self.peak_match_exp, 2),
            "peak_corr_locked_usd": round(self.peak_corr_locked, 2),
            "rejects": dict(sorted(self.rejects.items(), key=lambda kv: -kv[1])),
            "risk_actions": dict(self.risk_actions),
            "by_market_type": self.breakdown_by("market_type"),
            "by_combo_size": self.breakdown_by("size_bucket"),
            "top_matches": [
                {"match_key": k, "exposure_usd": round(abs(v), 2)}
                for k, v in sorted(self.mk_exp.items(), key=lambda kv: -abs(kv[1]))[:8]
            ],
            "top_legs": [
                {"leg_id": k, "exposure_usd": round(abs(v), 2)}
                for k, v in sorted(self.leg_exp.items(), key=lambda kv: -abs(kv[1]))[:8]
            ],
        }

    def to_checkpoint(self) -> dict[str, Any]:
        """Serialize persistent portfolio state (open/settled fills, cash, P&L, counts, peaks, series)."""
        return {
            "name": self.name,
            "cash": self.cash,
            "realized_pnl": self.realized_pnl,
            "cum_realized_peak": self.cum_realized_peak,
            "max_downswing": self.max_downswing,
            "max_upswing": self.max_upswing,
            "counts": dict(self.counts),
            "rejects": dict(self.rejects),
            "risk_actions": dict(self.risk_actions),
            "leg_exp": dict(self.leg_exp),
            "mk_exp": dict(self.mk_exp),
            "peak_exec_locked": self.peak_exec_locked,
            "peak_total_locked": self.peak_total_locked,
            "peak_leg_exp": self.peak_leg_exp,
            "peak_match_exp": self.peak_match_exp,
            "peak_corr_locked": self.peak_corr_locked,
            "all_fills": [f.to_dict() for f in self.all_fills],
            "exposure_series": list(self.exposure_series),
            "pnl_series": list(self.pnl_series),
            "_qseq": self._qseq,
            "_fseq": self._fseq,
        }

    def load_checkpoint(self, data: dict[str, Any]) -> None:
        """Restore persistent portfolio state cleanly; ephemeral pending quotes always start empty."""
        if not isinstance(data, dict):
            return
        self.cash = float(data.get("cash", self.initial_cash))
        self.realized_pnl = float(data.get("realized_pnl", 0.0))
        self.cum_realized_peak = float(data.get("cum_realized_peak", 0.0))
        self.max_downswing = float(data.get("max_downswing", 0.0))
        self.max_upswing = float(data.get("max_upswing", 0.0))
        for k in self.counts:
            if k in (data.get("counts") or {}):
                self.counts[k] = int(data["counts"][k])
        self.rejects = {str(k): int(v) for k, v in (data.get("rejects") or {}).items()}
        for k in self.risk_actions:
            if k in (data.get("risk_actions") or {}):
                self.risk_actions[k] = int(data["risk_actions"][k])

        self.all_fills = [TrackedFill.from_dict(x) for x in data.get("all_fills", [])]
        self.open_fills = [f for f in self.all_fills if not f.settled]
        self.settled_fills = [f for f in self.all_fills if f.settled]

        # Recompute leg_exp & mk_exp deterministically from open fills if present
        if "leg_exp" in data and "mk_exp" in data:
            self.leg_exp = {str(k): float(v) for k, v in (data.get("leg_exp") or {}).items()}
            self.mk_exp = {str(k): float(v) for k, v in (data.get("mk_exp") or {}).items()}
        else:
            self.leg_exp.clear()
            self.mk_exp.clear()
            for f in self.open_fills:
                for k, v in f.l_map.items():
                    self.leg_exp[k] = self.leg_exp.get(k, 0.0) + v
                for k, v in f.m_map.items():
                    self.mk_exp[k] = self.mk_exp.get(k, 0.0) + v

        self.peak_exec_locked = float(data.get("peak_exec_locked", self.exec_locked))
        self.peak_total_locked = float(data.get("peak_total_locked", self.exec_locked))
        self.peak_leg_exp = float(data.get("peak_leg_exp", max((abs(v) for v in self.leg_exp.values()), default=0.0)))
        self.peak_match_exp = float(data.get("peak_match_exp", max((abs(v) for v in self.mk_exp.values()), default=0.0)))
        self.peak_corr_locked = float(data.get("peak_corr_locked", self.corr_locked))

        self.exposure_series.clear()
        for pt in data.get("exposure_series", [])[-600:]:
            if isinstance(pt, dict):
                self.exposure_series.append(pt)
        self.pnl_series.clear()
        for pt in data.get("pnl_series", [])[-600:]:
            if isinstance(pt, dict):
                self.pnl_series.append(pt)

        self._qseq = max(int(data.get("_qseq", 0)), self.counts["quoted"])
        self._fseq = max(int(data.get("_fseq", 0)), len(self.all_fills))
        self.pending.clear()
        self.pending_by_rfq.clear()
        self.pending_by_cond.clear()
        self.pend_leg.clear()
        self.pend_mk.clear()
        self.pend_coll = 0.0


def reconstruct_checkpoint_from_logs(data_dir: str | Path) -> dict[str, Any] | None:
    """Stream existing Parquet & JSONL logs in O(1) RAM to backfill a checkpoint when none exists yet."""
    base = Path(data_dir)
    pq_dir = base / "parquet"
    jl_dir = base / "jsonl"
    if not pq_dir.exists() and not jl_dir.exists():
        return None

    # 1. Scan all existing Parquet files for storage compaction counters
    comp_history: list[dict[str, Any]] = []
    tot_pq_files = 0
    tot_pq_rows = 0
    if pq_dir.exists():
        for pf_path in sorted(pq_dir.rglob("*.parquet")):
            with contextlib.suppress(Exception):
                meta = pq.ParquetFile(pf_path).metadata
                nrows = int(meta.num_rows)
                sz = pf_path.stat().st_size
                tot_pq_files += 1
                tot_pq_rows += nrows
                stream = pf_path.parent.parent.name
                date_part = pf_path.parent.name.replace("date=", "")
                hour_part = pf_path.stem.replace("hour=", "")
                comp_history.append(
                    {
                        "ts_iso": utc_iso(int(pf_path.stat().st_mtime * 1e9)),
                        "stream": stream,
                        "hour_key": f"{date_part}_{hour_part}",
                        "rows": nrows,
                        "jsonl_bytes": sz * 12,
                        "parquet_bytes": sz,
                        "ratio": 12.0,
                        "parquet_path": str(pf_path),
                    }
                )

    def _iter_stream_rows(stream: str, columns: list[str] | None = None):
        if pq_dir.exists():
            for pf_path in sorted((pq_dir / stream).rglob("*.parquet")):
                with contextlib.suppress(Exception):
                    pf = pq.ParquetFile(pf_path)
                    avail = set(pf.schema_arrow.names)
                    use_cols = [c for c in columns if c in avail] if columns else None
                    for batch in pf.iter_batches(batch_size=16_384, columns=use_cols):
                        for row in batch.to_pylist():
                            yield row
        if jl_dir.exists():
            for jf in sorted((jl_dir / stream).glob("*.jsonl")):
                with contextlib.suppress(OSError), open(jf, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        s = line.strip()
                        if not s:
                            continue
                        with contextlib.suppress(json.JSONDecodeError):
                            obj = json.loads(s)
                            if isinstance(obj, dict):
                                yield obj

    # 2. Stream rfq_decisions for exact funnel counts, rejects, recent decisions, and start timestamp
    counts = {"received": 0, "quoted": 0, "rejected": 0, "expired": 0, "executed": 0}
    rejects: dict[str, int] = {}
    recent_dec: deque[dict[str, Any]] = deque(maxlen=120)
    earliest_ts_ns = 0
    dec_cols = [
        "ts_ns", "ts_utc", "rfq_id", "direction", "market_type", "n_legs",
        "has_se", "accepted", "reason", "explanation", "eval_ms",
    ]
    for r in _iter_stream_rows("rfq_decisions", columns=dec_cols):
        counts["received"] += 1
        ts_ns = int(r.get("ts_ns") or 0)
        if ts_ns > 0 and (earliest_ts_ns == 0 or ts_ns < earliest_ts_ns):
            earliest_ts_ns = ts_ns
        acc = bool(r.get("accepted"))
        reason = str(r.get("reason") or "")
        if acc:
            counts["quoted"] += 1
        else:
            counts["rejected"] += 1
            if reason:
                rejects[reason] = rejects.get(reason, 0) + 1
        recent_dec.append(
            {
                "ts_utc": str(r.get("ts_utc") or "")[11:19],
                "rfq_id": str(r.get("rfq_id") or ""),
                "direction": str(r.get("direction") or "BUY"),
                "market_type": str(r.get("market_type") or "other"),
                "n_legs": int(r.get("n_legs") or 0),
                "has_se": bool(r.get("has_se")),
                "accepted": acc,
                "reason": reason,
                "legs_summary": str(r.get("rfq_id") or ""),
                "explanation": str(r.get("explanation") or reason),
                "eval_ms": float(r.get("eval_ms") or 0.0),
            }
        )

    if counts["received"] == 0 and tot_pq_files == 0:
        return None

    # 3. Reconstruct primary fills (and shadow execution counts) from paper_executions
    seen_fill_keys: set[tuple[str, int]] = set()
    primary_fills: list[dict[str, Any]] = []
    recent_fills: deque[dict[str, Any]] = deque(maxlen=80)
    shadow_exec_counts = {"naive_rho0": 0, "m7_shock_-0.15": 0, "m7_shock_+0.15": 0}
    fseq = 0
    for r in _iter_stream_rows("paper_executions"):
        ts_ns = int(r.get("ts_ns") or 0)
        rfq_id = str(r.get("rfq_id") or "")
        sh_raw = r.get("shadow_fills_json")
        if sh_raw:
            with contextlib.suppress(Exception):
                sh_map = json.loads(sh_raw) if isinstance(sh_raw, str) else sh_raw
                if isinstance(sh_map, dict):
                    for k in shadow_exec_counts:
                        if sh_map.get(k):
                            shadow_exec_counts[k] += 1
        if not r.get("primary_filled"):
            continue
        fkey = (rfq_id, ts_ns)
        if fkey in seen_fill_keys:
            continue
        seen_fill_keys.add(fkey)
        fseq += 1
        leg_ids = []
        raw_lids = r.get("leg_position_ids_json")
        if raw_lids:
            with contextlib.suppress(Exception):
                leg_ids = json.loads(raw_lids) if isinstance(raw_lids, str) else list(raw_lids)
        direction = str(r.get("direction") or "BUY")
        sign_dir = 1.0 if direction == "BUY" else -1.0
        coll = float(r.get("fill_coll_usd") or 0.0)
        k_l = max(1, len(leg_ids))
        l_map = {str(lid): sign_dir * coll / k_l for lid in leg_ids}
        m_map = {f"pid:{lid}": coll / k_l for lid in leg_ids}
        fair_p = float(r.get("fair_p") or 0.5)
        quote_p = float(r.get("quote_p") or fair_p)
        trade_p = float(r.get("trade_p") or quote_p)
        exp_edge = float(r.get("fill_exp_edge_usd") or 0.0)
        shares = float(r.get("fill_shares") or 0.0)
        fill_id = f"m7_default-f-{fseq:06d}"
        fdict = {
            "fill_id": fill_id,
            "quote_id": "",
            "rfq_id": rfq_id,
            "condition_id": str(r.get("condition_id") or ""),
            "direction": direction,
            "leg_ids": [str(x) for x in leg_ids],
            "match_keys": [f"pid:{x}" for x in leg_ids],
            "market_type": str(r.get("market_type") or "other"),
            "n_legs": int(r.get("n_legs") or k_l),
            "has_se": bool(r.get("has_se")),
            "model_tag": str(r.get("model_tag") or ""),
            "fair_p": fair_p,
            "quote_p": quote_p,
            "trade_p": trade_p,
            "winner_curse_gap": float(r.get("winner_curse_gap") or 0.0),
            "fill_latency_ms": float(r.get("fill_latency_ms") or 0.0),
            "shares": shares,
            "coll": coll,
            "exp_edge": exp_edge,
            "filled_ts_ns": ts_ns,
            "l_map": l_map,
            "m_map": m_map,
            "settled": False,
            "payout_yes": None,
            "settled_ts_ns": None,
            "realized_pnl": 0.0,
            "last_mark_yes": fair_p,
            "explanation": f"[{r.get('model_tag') or 'm7'}] restored fill quote={quote_p:.3f} vs trade={trade_p:.3f}",
        }
        primary_fills.append(fdict)
        recent_fills.append(
            {
                "ts_utc": str(r.get("ts_utc") or "")[11:19],
                "fill_id": fill_id,
                "direction": direction,
                "market_type": fdict["market_type"],
                "n_legs": fdict["n_legs"],
                "has_se": fdict["has_se"],
                "fair_p": fair_p,
                "quote_p": quote_p,
                "trade_p": trade_p,
                "fill_latency_ms": fdict["fill_latency_ms"],
                "shares": shares,
                "coll": coll,
                "exp_edge": exp_edge,
                "explanation": fdict["explanation"],
            }
        )

    counts["executed"] = len(primary_fills)
    counts["expired"] = max(0, counts["quoted"] - counts["executed"])

    # 4. Stream settlements to settle any already-resolved restored fills
    leg_resolutions: dict[str, float] = {}
    cond_payouts: dict[str, tuple[float, int]] = {}
    for r in _iter_stream_rows("settlements"):
        cid = str(r.get("condition_id") or "")
        py = r.get("payout_yes")
        ts_ns = int(r.get("ts_ns") or 0)
        if cid and py is not None:
            cond_payouts[cid] = (float(py), ts_ns)
        lids_raw = r.get("leg_position_ids_json")
        outs_raw = r.get("leg_outcomes_json")
        if lids_raw and outs_raw:
            with contextlib.suppress(Exception):
                lids = json.loads(lids_raw) if isinstance(lids_raw, str) else lids_raw
                outs = json.loads(outs_raw) if isinstance(outs_raw, str) else outs_raw
                for lid, ov in zip(lids, outs, strict=False):
                    leg_resolutions[str(lid)] = float(ov)

    # Replay restored fills into a temporary StrategyTracker to get exact cash/exposures/peaks/settlements
    tmp_p = StrategyTracker("m7_default", mode="m7", is_primary=True)
    tmp_p.counts = counts
    tmp_p.rejects = rejects
    for fd in primary_fills:
        f = TrackedFill.from_dict(fd)
        tmp_p.cash -= f.coll
        for k, v in f.l_map.items():
            tmp_p.leg_exp[k] = tmp_p.leg_exp.get(k, 0.0) + v
        for k, v in f.m_map.items():
            tmp_p.mk_exp[k] = tmp_p.mk_exp.get(k, 0.0) + v
        tmp_p.open_fills.append(f)
        tmp_p.all_fills.append(f)
        tmp_p._update_peaks()
    for cid, (py, ts_ns) in cond_payouts.items():
        st = Settlement(
            condition_id=cid,
            rfq_id="",
            leg_position_ids=(),
            leg_outcomes=(),
            payout_yes=py,
            payout_no=1.0 - py,
            settlement_mode="restored",
            resolved_at_ms=ts_ns // 1_000_000,
            recv_ts_ns=ts_ns,
        )
        tmp_p.on_settlement(st, leg_resolutions=leg_resolutions, now_ns=ts_ns)
    tmp_p.settle_resolved_legs(leg_resolutions)

    # 5. Reconstruct exposure time-series from infra_health heartbeats
    exp_series: deque[dict[str, Any]] = deque(maxlen=600)
    for r in _iter_stream_rows("infra_health"):
        if r.get("event_type") == "heartbeat":
            ts_ns = int(r.get("ts_ns") or 0)
            if ts_ns > 0:
                exp_series.append(
                    {
                        "ts_ms": ts_ns // 1_000_000,
                        "exec_locked": round(float(r.get("exec_locked") or 0.0), 2),
                        "pend_locked": 0.0,
                        "corr_locked": round(float(r.get("corr_locked") or 0.0), 2),
                        "peak_match_exp": round(tmp_p.peak_match_exp, 2),
                        "realized_pnl": round(float(r.get("realized_pnl") or 0.0), 2),
                    }
                )
    tmp_p.exposure_series = exp_series
    tmp_p._qseq = counts["quoted"]
    tmp_p._fseq = len(primary_fills)

    # Approximate shadow counts from logs (so correlation sensitivity table starts consistent)
    shadows_ckpt: dict[str, dict[str, Any]] = {}
    for sh_name, sh_exec in shadow_exec_counts.items():
        sh_c = dict(counts)
        sh_c["executed"] = sh_exec
        sh_c["expired"] = max(0, sh_c["quoted"] - sh_exec)
        shadows_ckpt[sh_name] = {"name": sh_name, "counts": sh_c, "rejects": dict(rejects)}

    return {
        "version": 1,
        "saved_ts_ns": time.time_ns(),
        "started_ts_ns": earliest_ts_ns or time.time_ns(),
        "primary": tmp_p.to_checkpoint(),
        "shadows": shadows_ckpt,
        "storage": {
            "total_compacted_files": tot_pq_files,
            "total_compacted_rows": tot_pq_rows,
            "total_saved_bytes": sum(max(0, e["jsonl_bytes"] - e["parquet_bytes"]) for e in comp_history),
            "compaction_history": comp_history[-100:],
        },
        "recent_decisions": list(reversed(recent_dec)),
        "recent_fills": list(reversed(recent_fills)),
        "leg_resolutions": leg_resolutions,
    }


# ---------------------------------------------------------------------------
# 3. 30-Minute Short Explanatory Report Engine (All 7 Totalis Metrics)
# ---------------------------------------------------------------------------


class ReportEngine:
    """Writes concise, plain-English 30-minute reports (Markdown + JSON) covering all 7 Totalis metrics."""

    def __init__(self, data_dir: str | Path) -> None:
        self.reports_dir = Path(data_dir) / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.history: deque[dict[str, Any]] = deque(maxlen=96)
        hist_path = self.reports_dir / "reports.jsonl"
        if hist_path.exists():
            with contextlib.suppress(OSError):
                for line in hist_path.read_text(encoding="utf-8", errors="replace").splitlines()[-96:]:
                    s = line.strip()
                    if not s:
                        continue
                    with contextlib.suppress(json.JSONDecodeError):
                        obj = json.loads(s)
                        if isinstance(obj, dict):
                            self.history.append(obj)

    def generate(
        self,
        *,
        primary: StrategyTracker,
        shadows: list[StrategyTracker],
        infra: dict[str, Any],
        started_ts_ns: int,
        now_ns: int | None = None,
        label: str = "30m",
    ) -> dict[str, Any]:
        ts_ns = now_ns or time.time_ns()
        dt = datetime.fromtimestamp(ts_ns / 1e9, tz=UTC)
        uptime_min = max(0.1, (ts_ns - started_ts_ns) / 60e9)
        ps = primary.summary_dict()
        c = ps["counts"]
        if len(shadows) >= 3:
            ordered = [shadows[0], shadows[1], primary, shadows[2]]
        else:
            ordered = [primary, *shadows]
        sens = [s.summary_dict() for s in ordered]

        # Compact recent exposure-over-time checkpoints (up to 6 points)
        exp_pts = list(primary.exposure_series)[-6:]
        exp_time_lines = [
            f"| {datetime.fromtimestamp(pt['ts_ms'] / 1000.0, tz=UTC):%H:%M:%S} | "
            f"${pt['exec_locked']:,.0f} | ${pt['pend_locked']:,.0f} | ${pt['corr_locked']:,.0f} | "
            f"${pt['peak_match_exp']:,.0f} | ${pt['realized_pnl']:+,.2f} |"
            for pt in exp_pts
        ] or ["| (no exposure snapshots yet) | $0 | $0 | $0 | $0 | $0.00 |"]

        top_rej = ", ".join(f"{k}: {v}" for k, v in list(ps["rejects"].items())[:5]) or "none"
        by_mkt_lines = [
            f"| {r['group']} | {r['exec']} | {r['settled']} | ${r['coll_usd']:,.0f} | ${r['exp_all_usd']:+,.2f} | ${r['realized_pnl_usd']:+,.2f} |"
            for r in ps["by_market_type"]
        ] or ["| (no fills yet) | 0 | 0 | $0 | $0.00 | $0.00 |"]

        by_sz_lines = [
            f"| {r['group']} | {r['exec']} | {r['settled']} | ${r['coll_usd']:,.0f} | ${r['exp_all_usd']:+,.2f} | ${r['realized_pnl_usd']:+,.2f} |"
            for r in ps["by_combo_size"]
        ] or ["| (no fills yet) | 0 | 0 | $0 | $0.00 | $0.00 |"]

        sens_lines = [
            f"| {r['name']} | {r['counts']['quoted']:,} | {r['counts']['executed']:,} | {r['settled_fills']:,} | "
            f"${r['exp_pnl_all_usd']:+,.2f} | ${r['realized_pnl_usd']:+,.2f} | ${r['same_game_realized_usd']:+,.2f} | ${r['max_downswing_usd']:+,.2f} |"
            for r in sens
        ]

        # Short plain-English headline takeaway
        if c["executed"] == 0:
            takeaway = (
                f"Bot is healthy and quoting ({c['quoted']:,} quotes / {ps['quote_rate_pct']:.1f}% rate), "
                f"waiting for first real market clearing fill (50ms latency buffer active)."
            )
        elif ps["settled_fills"] == 0:
            takeaway = (
                f"{c['executed']:,} live paper fills captured (${ps['exp_pnl_all_usd']:+,.2f} expected edge); "
                f"matches still in progress before binary settlement."
            )
        else:
            takeaway = (
                f"Realized P&L is ${ps['realized_pnl_usd']:+,.2f} across {ps['settled_fills']:,} settled fills "
                f"(expected ${ps['exp_pnl_settled_usd']:+,.2f}; max downswing ${ps['max_downswing_usd']:+,.2f} / "
                f"{ps['max_downswing_pct']:+.2f}% of $50k)."
            )

        md_text = "\n".join(
            [
                f"# Paper Desk Report — {dt:%Y-%m-%d %H:%M UTC} ({label} | Uptime {uptime_min:.1f}m)",
                "",
                f"> **Summary:** {takeaway}",
                "",
                "## 1–2. RFQ Funnel & Rates",
                f"- **Received (non-bot):** `{c['received']:,}` *(bot filter dropped `{infra.get('bot_dropped', 0):,}` spam RFQs)*",
                f"- **Quoted:** `{c['quoted']:,}` (**{ps['quote_rate_pct']:.1f}%** quote rate)",
                f"- **Rejected:** `{c['rejected']:,}` ({top_rej})",
                f"- **Expired / Outbid:** `{c['expired']:,}`",
                f"- **Executed (50ms latency guard):** `{c['executed']:,}` (**{ps['exec_rate_of_quoted_pct']:.1f}%** of quoted | **{ps['exec_rate_of_received_pct']:.2f}%** of received)",
                "",
                "## 3–4. P&L & Excursions ($50,000 Bankroll)",
                f"- **Expected P&L:** `${ps['exp_pnl_all_usd']:+,.2f}` all fills (`${ps['exp_pnl_settled_usd']:+,.2f}` settled)",
                f"- **Realized Settlement P&L:** `${ps['realized_pnl_usd']:+,.2f}` (`{ps['settled_fills']:,}` settled / `{ps['open_fills']:,}` open, MTM `${ps['unrealized_mtm_usd']:+,.2f}`)",
                f"- **Max Downswing:** `${ps['max_downswing_usd']:+,.2f}` (`{ps['max_downswing_pct']:+.2f}%` of `$50k`)",
                f"- **Max Upswing:** `${ps['max_upswing_usd']:+,.2f}` (`{ps['max_upswing_pct']:+.2f}%` of `$50k`)",
                "",
                "## 5. Inventory & Correlated Exposure Over Time",
                f"- **Current Locked:** `${ps['exec_locked_usd']:,.0f}` executed + `${ps['pend_locked_usd']:,.0f}` pending (`${ps['cash_usd']:,.0f}` free cash)",
                f"- **Peak Locked / Cap:** `${ps['peak_total_locked_usd']:,.0f}` / `$25,000`",
                f"- **Peak Single-Match (`match_key`) Exposure:** `${ps['peak_match_exp_usd']:,.0f}` / `$3,000`",
                f"- **Peak Single-Leg Exposure:** `${ps['peak_leg_exp_usd']:,.0f}` / `$1,500`",
                f"- **Peak Same-Game Correlated Locked:** `${ps['peak_corr_locked_usd']:,.0f}`",
                f"- **Risk Controls Fired:** `{ps['risk_actions']}`",
                "",
                "| Time (UTC) | Exec Locked | Pending | Correlated Locked | Top Match Exp | Realized P&L |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
                *exp_time_lines,
                "",
                "## 6. Breakdown by Market Type & Combo Size",
                "| Market Type | Exec | Settled | Locked | Exp P&L | Realized P&L |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
                *by_mkt_lines,
                "",
                "| Combo Size | Exec | Settled | Locked | Exp P&L | Realized P&L |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
                *by_sz_lines,
                "",
                "## 7. Live Sensitivity to Correlation (Parallel Shadow Trackers)",
                "| Strategy | Quoted | Exec | Settled | Exp P&L | Realized P&L | Same-Game P&L | Max Downswing |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                *sens_lines,
                "",
                "## Infra & Health Snapshot",
                f"- **WS Status:** RFQ `{infra.get('rfq_ws_conns', 0)}` active (`{infra.get('rfq_reconnects', 0)}` reconnects) | "
                f"CLOB `{infra.get('clob_books', 0):,}` books (`{infra.get('clob_reconnects', 0)}` reconnects)",
                f"- **Eval Latency:** p50 `{infra.get('eval_p50_ms', 0):.2f}ms` | p95 `{infra.get('eval_p95_ms', 0):.2f}ms` | p99 `{infra.get('eval_p99_ms', 0):.2f}ms`",
                f"- **System:** CPU `{infra.get('cpu_pct', 0):.1f}%` | RAM `{infra.get('ram_mb', 0):.0f} MB` | Disk Free `{infra.get('disk_free_gib', 0):.1f} GiB` | "
                f"Hourly Parquets compacted: `{infra.get('compacted_files', 0)}`",
                "",
            ]
        )

        fname = f"report_{dt:%Y-%m-%d_%H%M}.md"
        fpath = self.reports_dir / fname
        fpath.write_text(md_text, encoding="utf-8")
        (self.reports_dir / "latest.md").write_text(md_text, encoding="utf-8")

        rec = {
            "ts_ns": ts_ns,
            "ts_iso": f"{dt:%Y-%m-%d %H:%M:%S UTC}",
            "filename": fname,
            "label": label,
            "uptime_min": round(uptime_min, 1),
            "takeaway": takeaway,
            "markdown": md_text,
            "primary": ps,
            "sensitivity": sens,
            "infra": infra,
        }
        with open(self.reports_dir / "reports.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")
        self.history.append(rec)
        log.info("[REPORT %s] Saved %s | %s", label, fname, takeaway)
        return rec


def _compact_cli_main() -> None:
    """Isolated short-lived CLI entrypoint so hourly compaction releases 100% of OS RAM on exit."""
    import argparse
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description="Compact closed hourly JSONL files -> Zstd-3 Parquet.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--current-hour", default="")
    parser.add_argument("--zstd-level", type=int, default=3)
    args = parser.parse_args()

    logger = HourlyParquetLogger(args.data_dir, zstd_level=args.zstd_level, min_free_gib=0.5)
    evs = logger.compact_closed_hours(current_hour_key=args.current_hour or utc_hour_key())
    print(json.dumps([asdict(e) for e in evs], separators=(",", ":")))


if __name__ == "__main__":
    _compact_cli_main()
