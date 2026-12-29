"""Complete live paper-trading desk infrastructure:
  - HourlyParquetLogger: unbuffered hourly UTC JSONL rotation -> verified Zstd-3 Parquet -> clean JSONL removal
  - StrategyTracker: $50k paper portfolio + causal RFQ_TRADE price-match fill simulator + settlement tracker
    (runs identically for active M7 4D Physics AND shadow counterfactuals: Naive, M7 -0.15, M7 +0.15)
  - ReportEngine: 30-minute concise, human-friendly Markdown + JSON explanatory reports
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import math
import os
import queue
import shutil
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from poly_rfq.config import DESK_BOOK_AGE_MS, AppConfig
from poly_rfq.feeds.health import WriteQueue
from poly_rfq.fixed_point import (
    SCALE,
    ceil_div,
    e6_to_float,
    float_to_e6,
    max_shares_e6_for_request,
    multiplicative_settlement,
)
from poly_rfq.pricing.leg_fair import bounded_book_mid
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
        self._q = WriteQueue(maxsize=max_queue)
        self.write_errors = 0
        self.dropped_queue_full: int = 0
        self._thread = threading.Thread(target=self._worker, name="hourly-jsonl-writer", daemon=True)
        self._thread.start()

    def write(self, stream: str, record: dict[str, Any], *, ts_ns: int | None = None) -> None:
        try:
            self._q.put_nowait((stream, record, ts_ns))
        except queue.Full:
            self.dropped_queue_full += 1

    def queue_metrics(self) -> dict[str, int | float]:
        return {
            "write_depth": self.queue_size(), "oldest_write_ms": round(self._q.oldest_ms(), 3),
            "write_queue_drops": self.dropped_queue_full, "write_errors": self.write_errors,
        }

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
                self.write_errors += 1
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
    confirmation_uncertain: bool = False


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


def _exposure_maps(
    legs: tuple[str, ...], matches: tuple[str, ...], direction: str, collateral: float
) -> tuple[dict[str, float], dict[str, float]]:
    """Every leg can decide the entire payout. Count a repeated match only once."""
    signed = collateral if direction == "BUY" else -collateral
    return dict.fromkeys(legs, signed), dict.fromkeys(matches, collateral)


class StrategyTracker:
    """Clean, self-contained $50k paper portfolio + causal price-match fill engine.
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
        max_trailing_jump: float = 0.0,
        latency_guard_ms: float = 0.0,
        enforce_deadline: bool | None = None,
        quote_ttl_s: float = 25.0,
        pre_kickoff_cutoff_s: float = 0.0,
        expiry_buffer_s: float = 0.0,
        pending_reserve_weight: float = 0.15,
        base_edge: float = 0.015,
        cross_game_base_edge: float | None = 0.0075,
        same_game_corr_charge: float = 0.012,
        initial_cash: float = 50_000.0,
        max_leg_risk: float = 1_500.0,
        max_match_risk: float = 3_000.0,
        max_port_locked: float = 50_000.0,
        max_single_coll: float = 500.0,
        max_parlay_coll: int | None = None,
        is_primary: bool = False,
        require_ws_health: bool = False,
    ) -> None:
        self.name = name
        self.mode = mode
        self.corr_shock = corr_shock
        self.reject_unmodeled_se = reject_unmodeled_se
        self.reject_live_toxicity = reject_live_toxicity
        self.max_trailing_jump = max_trailing_jump
        self.latency_guard_ns = max(0, int(latency_guard_ms * 1_000_000))
        self.enforce_deadline = (
            bool(enforce_deadline) if enforce_deadline is not None else (self.latency_guard_ns > 0)
        )
        self.quote_ttl_ns = int(quote_ttl_s * 1_000_000_000)
        self.expiry_buffer_ns = max(0, int(expiry_buffer_s * 1e9))
        self.pre_kickoff_cutoff_ms = max(0, int(pre_kickoff_cutoff_s * 1000))
        self.pending_reserve_weight = float(pending_reserve_weight)
        self.base_edge = float(base_edge)
        self.cross_game_base_edge = (
            float(cross_game_base_edge) if cross_game_base_edge is not None else float(base_edge)
        )
        self.same_game_corr_charge = float(same_game_corr_charge)
        self.initial_cash = initial_cash
        self.max_leg_risk = max_leg_risk
        self.max_match_risk = max_match_risk
        self.max_port_locked = max_port_locked
        self.max_single_coll = max_single_coll
        if max_parlay_coll is not None and (type(max_parlay_coll) is not int or max_parlay_coll <= 0):
            raise ValueError("Expected a positive whole-dollar parlay limit")
        self.max_parlay_coll = max_parlay_coll
        self.is_primary = is_primary
        self.require_ws_health = require_ws_health

        self.cash: float = initial_cash
        self.realized_pnl: float = 0.0
        self.cum_realized_peak: float = 0.0
        self.max_downswing: float = 0.0
        self.max_upswing: float = 0.0

        self.pending: OrderedDict[str, TrackedPendingQuote] = OrderedDict()
        self.pending_by_rfq: dict[str, str] = {}
        self._next_expire_ns: int = 0
        self.open_fills: list[TrackedFill] = []
        self.all_fills: list[TrackedFill] = []
        self.settled_fills: list[TrackedFill] = []

        self.leg_exp: dict[str, float] = {}  # signed for skew only
        self.leg_gross: dict[str, float] = {}
        self.mk_exp: dict[str, float] = {}
        self.pend_leg: dict[str, float] = {}
        self.pend_leg_gross: dict[str, float] = {}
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

    def mark_confirmation_gap(self, now_ns: int) -> int:
        """Keep collateral reserved: a later confirmation can still resolve the offer."""
        self.expire_pending(now_ns)
        marked = 0
        for offer in self.pending.values():
            if offer.created_ts_ns <= now_ns and not offer.confirmation_uncertain:
                offer.confirmation_uncertain = True
                marked += 1
        return marked

    def expire_pending(self, now_ns: int) -> list[TrackedPendingQuote]:
        if not self.pending or (self._next_expire_ns and now_ns < self._next_expire_ns):
            return []
        expired: list[TrackedPendingQuote] = []
        # Pending dict is insertion-ordered with constant TTL -> oldest quotes are always at the front (O(1) amortized)
        while self.pending:
            qid = next(iter(self.pending))
            pq = self.pending[qid]
            if pq.expires_ts_ns > now_ns:
                self._next_expire_ns = pq.expires_ts_ns
                break
            self._remove_pending(qid)
            self.counts["expired"] += 1
            if pq.confirmation_uncertain:
                self.counts["uncertain_expired"] = self.counts.get("uncertain_expired", 0) + 1
            expired.append(pq)
        if not self.pending:
            self._next_expire_ns = 0
        return expired

    def _change_exposure(self, item: TrackedPendingQuote | TrackedFill, sign: int) -> None:
        pending = isinstance(item, TrackedPendingQuote)
        signed = self.pend_leg if pending else self.leg_exp
        gross = self.pend_leg_gross if pending else self.leg_gross
        matches = self.pend_mk if pending else self.mk_exp

        def update(amounts: dict[str, float], key: str, delta: float) -> None:
            value = amounts.get(key, 0.0) + sign * delta
            if abs(value) < 1e-9:
                amounts.pop(key, None)
            else:
                amounts[key] = value

        for key, amount in item.l_map.items():
            update(signed, key, amount)
            update(gross, key, abs(amount))
        for key, amount in item.m_map.items():
            update(matches, key, amount)

    def restore_match_key(self, leg_id: str, match_key: str) -> None:
        """Replace temporary per-token keys once metadata returns for legacy positions."""
        fallback = f"pid:{leg_id}"
        if fallback == match_key or fallback not in self.mk_exp:
            return
        for fill in self.open_fills:
            if fallback not in fill.m_map:
                continue
            self._change_exposure(fill, -1)
            fill.match_keys = tuple(match_key if k == fallback else k for k in fill.match_keys)
            fill.l_map, fill.m_map = _exposure_maps(
                fill.leg_ids, fill.match_keys, fill.direction, fill.coll
            )
            self._change_exposure(fill, 1)
        self._update_peaks()

    def _remove_pending(self, qid: str) -> TrackedPendingQuote | None:
        pq = self.pending.pop(qid, None)
        if pq is None:
            return None
        self.pend_coll = max(0.0, self.pend_coll - pq.coll)
        self._change_exposure(pq, -1)
        if self.pending_by_rfq.get(pq.rfq_id) == qid:
            self.pending_by_rfq.pop(pq.rfq_id, None)
        if self.pending:
            self._next_expire_ns = next(iter(self.pending.values())).expires_ts_ns
        else:
            self._next_expire_ns = 0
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
        clock_ns: Callable[[], int] | None = None,
    ) -> dict[str, Any]:
        """Evaluate one RFQ cleanly; updates pending state if quoted and returns full decision dict."""
        self.expire_pending(now_ns)
        self.counts["received"] += 1

        def deadline_miss(ready_ns: int) -> dict[str, Any]:
            self._record_reject("MISSED_DEADLINE")
            return {
                "accepted": False, "reason": "MISSED_DEADLINE", "fair_p": 0.0, "ready_ts_ns": ready_ns
            }

        if self.enforce_deadline and not rfq.can_submit(now_ns, self.latency_guard_ns):
            return deadline_miss(now_ns)
        legs_ids = rfq.leg_position_ids
        if (
            not rfq.rfq_id
            or rfq.rfq_id in self.pending_by_rfq
            or not legs_ids
            or len(legs_ids) != len(legs_meta)
            or rfq.side != "YES"
        ):
            self._record_reject("INVALID_OR_DUPLICATE_RFQ")
            return {"accepted": False, "reason": "INVALID_OR_DUPLICATE_RFQ", "fair_p": 0.0}
        for idx in range(len(legs_ids)):
            if legs_ids[idx] != legs_meta[idx].leg_position_id:
                self._record_reject("INVALID_OR_DUPLICATE_RFQ")
                return {"accepted": False, "reason": "INVALID_OR_DUPLICATE_RFQ", "fair_p": 0.0}

        if self.require_ws_health or rfq.ws_healthy is not None:
            for pid in legs_ids:
                b = leg_books.get(pid)
                if rfq.ws_healthy is not True or b is None or b.ws_verified_ns != now_ns:
                    self._record_reject("UNHEALTHY_LEG_WS")
                    return {"accepted": False, "reason": "UNHEALTHY_LEG_WS", "fair_p": 0.0}
                if not 0 < b.recv_ts_ns <= now_ns or b.observed_ts_ns > now_ns or now_ns - b.recv_ts_ns > DESK_BOOK_AGE_MS * 1_000_000:
                    self._record_reject("STALE_LEG")
                    return {"accepted": False, "reason": "STALE_LEG", "fair_p": 0.0}

        # 1. Causal in-play / pre-kickoff / jump-velocity toxicity guard
        # Gamma's `live` flag lags kickoff, and `endDate` can sit +6h/+7d past start.
        # Block any explicitly live leg, any sports leg with unknown kickoff (end_ts_ms <= 0),
        # or any sports leg whose kickoff occurs before our quote TTL expires (or inside
        # the configured `pre_kickoff_cutoff_s` pre-match stop-trading window).
        if self.reject_live_toxicity:
            now_ms = now_ns // 1_000_000
            ttl_ms = self.quote_ttl_ns // 1_000_000
            if any(
                m.is_live
                or (
                    m.category == "sports"
                    and (m.end_ts_ms <= 0 or (now_ms + ttl_ms) >= m.end_ts_ms)
                )
                for m in legs_meta
            ):
                self._record_reject("LIVE_IN_PLAY_TOXICITY")
                return {"accepted": False, "reason": "LIVE_IN_PLAY_TOXICITY", "fair_p": 0.0}
            if self.pre_kickoff_cutoff_ms > ttl_ms and any(
                m.category == "sports"
                and m.end_ts_ms > 0
                and (now_ms + self.pre_kickoff_cutoff_ms) >= m.end_ts_ms
                for m in legs_meta
            ):
                self._record_reject("PRE_KICKOFF_CUTOFF")
                return {"accepted": False, "reason": "PRE_KICKOFF_CUTOFF", "fair_p": 0.0}
            if self.expiry_buffer_ns and any(
                m.category == "sports"
                and now_ns + self.quote_ttl_ns + self.expiry_buffer_ns > m.end_ts_ms * 1_000_000
                for m in legs_meta
            ):
                self._record_reject("PRE_KICKOFF_CUTOFF")
                return {"accepted": False, "reason": "PRE_KICKOFF_CUTOFF", "fair_p": 0.0}
            if self.max_trailing_jump > 0.0 and rfq.jump_history_complete is False:
                self._record_reject("INCOMPLETE_JUMP_HISTORY")
                return {"accepted": False, "reason": "INCOMPLETE_JUMP_HISTORY", "fair_p": 0.0}
            max_j = rfq.observed_jump_3m
            if max_j is None:
                max_j = max(trailing_jumps, default=0.0)
            if self.max_trailing_jump > 0.0 and max_j >= self.max_trailing_jump - 1e-12:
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
                    has_contradiction=False,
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
                    compute_sensitivities=False,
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
                compute_sensitivities=False,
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

        same_dir_u = 0.0
        if self.leg_exp or self.pend_leg:
            inv_leg_risk = 1.0 / self.max_leg_risk
            for lid in legs_ids:
                v = sign_dir * (self.leg_exp.get(lid, 0.0) + pw * self.pend_leg.get(lid, 0.0)) * inv_leg_risk
                if v > same_dir_u:
                    same_dir_u = v

        adj_base = self.base_edge if phys.has_same_game else self.cross_game_base_edge
        adj_liq = 0.25 * (sum(leg_spreads) / len(leg_spreads)) if leg_spreads else 0.0
        adj_corr = self.same_game_corr_charge if phys.has_same_game else 0.0
        adj_widen = 0.025 * max(0.0, util - 0.25)
        adj_skew = 0.030 * max(0.0, same_dir_u)

        total_adj = adj_base + adj_liq + adj_corr + adj_widen + adj_skew
        if rfq.direction == "BUY":
            price_e6 = float_to_e6(min(0.909, fair_p + total_adj), "ceil")
            unit_cost_e6 = SCALE - price_e6
        else:
            price_e6 = float_to_e6(max(0.01, fair_p - total_adj), "floor")
            unit_cost_e6 = price_e6
        quote_p = e6_to_float(price_e6)
        edge_per_sh = sign_dir * (quote_p - fair_p)
        if edge_per_sh <= 0:
            self._record_reject("NON_POSITIVE_EDGE")
            return {"accepted": False, "reason": "NON_POSITIVE_EDGE", "fair_p": fair_p, "_phys": phys}

        # The minimum quote size is a rejection threshold, never a size override.
        requested_e6 = 0
        if rfq.requested_value_e6 > 0:
            requested_e6 = max_shares_e6_for_request(
                rfq.direction, rfq.size_unit, rfq.requested_value_e6, price_e6
            )
        if requested_e6 < 5 * SCALE:
            self._record_reject("SIZE_BELOW_MINIMUM")
            return {"accepted": False, "reason": "SIZE_BELOW_MINIMUM", "fair_p": fair_p, "_phys": phys}

        # 4. Weight browsing flow only for pricing. All outstanding offers can fill.
        free_cash = self.cash - self.pend_coll
        rem_port = self.max_port_locked - exec_l - self.pend_coll
        rem_leg = min(
            self.max_leg_risk - self.leg_gross.get(lid, 0.0) - self.pend_leg_gross.get(lid, 0.0)
            for lid in rfq.leg_position_ids
        )
        rem_mk = min(
            self.max_match_risk - self.mk_exp.get(mk, 0.0) - self.pend_mk.get(mk, 0.0)
            for mk in mkeys
        )
        max_coll = max(0.0, min(self.max_single_coll, free_cash, rem_port, rem_leg, rem_mk))
        budget_e6 = float_to_e6(max_coll, "floor")
        if self.max_parlay_coll is not None:
            # Gross by exact leg set, across both directions and all requesters.
            # Derive from actual reservations/fills, including after checkpoint restore.
            key = frozenset(legs_ids)
            used_e6 = sum(
                float_to_e6(item.coll)
                for group in (self.pending.values(), self.open_fills)
                for item in group
                if len(item.leg_ids) == len(legs_ids) and frozenset(item.leg_ids) == key
            )
            budget_e6 = min(budget_e6, max(0, self.max_parlay_coll * SCALE - used_e6))
        max_size_e6 = budget_e6 * SCALE // unit_cost_e6
        if max_size_e6 < 5 * SCALE:
            self.risk_actions["risk_rejected"] += 1
            self._record_reject("RISK_OR_CAPITAL_LIMIT")
            return {"accepted": False, "reason": "RISK_OR_CAPITAL_LIMIT", "fair_p": fair_p, "_phys": phys}

        size_e6 = min(requested_e6, max_size_e6)
        q_shares = e6_to_float(size_e6)
        q_coll = e6_to_float(ceil_div(size_e6 * unit_cost_e6, SCALE))
        exp_edge = q_shares * edge_per_sh

        mtag = "+".join(phys.model_tags)
        sport = parse_sport_from_meta(legs_meta[0])
        expl = (
            f"[{mtag}] ind={phys.independent_prob:.3f} -> fair={fair_p:.3f} (rho={phys.max_abs_rho:.2f}) "
            f"| +base={adj_base*100:.1f}c +liq={adj_liq*100:.1f}c +corr={adj_corr*100:.1f}c "
            f"+widen={adj_widen*100:.1f}c +skew={adj_skew*100:.1f}c -> quote={quote_p:.3f} "
            f"({q_shares:.0f}sh, edge=${exp_edge:.2f})"
        )

        # 5. Optional submission deadline check (disabled by default in location-agnostic paper/replay mode).
        ready_ns = max(now_ns, clock_ns()) if clock_ns is not None else now_ns
        if self.reject_live_toxicity and self.expiry_buffer_ns and ready_ns != now_ns and any(
            m.category == "sports"
            and ready_ns + self.quote_ttl_ns + self.expiry_buffer_ns > m.end_ts_ms * 1_000_000
            for m in legs_meta
        ):
            self._record_reject("PRE_KICKOFF_CUTOFF")
            return {"accepted": False, "reason": "PRE_KICKOFF_CUTOFF", "fair_p": 0.0}
        if self.enforce_deadline and not rfq.can_submit(ready_ns, self.latency_guard_ns):
            return deadline_miss(ready_ns)
        if adj_widen > 0.001:
            self.risk_actions["widened"] += 1
        if adj_skew > 0.001:
            self.risk_actions["skewed"] += 1
        if size_e6 < requested_e6:
            self.risk_actions["sized_down"] += 1

        self._qseq += 1
        qid = f"{self.name}-q-{self._qseq:06d}"
        l_map, m_map = _exposure_maps(rfq.leg_position_ids, mkeys, rfq.direction, q_coll)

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
            created_ts_ns=ready_ns,
            expires_ts_ns=ready_ns + self.quote_ttl_ns,
            l_map=l_map,
            m_map=m_map,
            explanation=expl,
        )
        self.pending[qid] = pq
        if not self._next_expire_ns or pq.expires_ts_ns < self._next_expire_ns:
            self._next_expire_ns = pq.expires_ts_ns
        self.pending_by_rfq[rfq.rfq_id] = qid
        self.pend_coll += q_coll
        self._change_exposure(pq, 1)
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
            "quote_p": quote_p,
            "ready_ts_ns": ready_ns,
            "shares": q_shares,
            "coll": q_coll,
            "exp_edge": exp_edge,
            "explanation": expl,
            "_phys": phys,
        }

    def on_rfq_trade(self, trade: RFQTrade, *, now_ns: int) -> TrackedFill | None:
        """Use the confirmed blend as a competition proxy only for its own RFQ."""
        self.expire_pending(now_ns)
        cand_qid = self.pending_by_rfq.get(trade.rfq_id)
        if cand_qid is None:
            return None
        pq = self.pending[cand_qid]
        earliest_ns = pq.created_ts_ns + self.latency_guard_ns
        if trade.recv_ts_ns > now_ns or not trade.matches_quote(
            pq.rfq_id, pq.condition_id, pq.direction, pq.leg_ids, earliest_ns
        ):
            return None

        latency_ns = now_ns - pq.created_ts_ns
        trade_p = e6_to_float(trade.blended_price_e6)

        # Price competitiveness check
        fills_price = (
            (pq.direction == "BUY" and pq.quote_p <= trade_p + 1e-9)
            or (pq.direction == "SELL" and pq.quote_p >= trade_p - 1e-9)
        )
        self._remove_pending(cand_qid)
        if not fills_price:
            self.counts["expired"] += 1
            return None

        fill_e6 = min(float_to_e6(pq.shares), trade.size_e6)
        fill_sh = e6_to_float(fill_e6)
        price_e6 = float_to_e6(pq.quote_p)
        unit_cost_e6 = SCALE - price_e6 if pq.direction == "BUY" else price_e6
        fill_coll = e6_to_float(ceil_div(fill_e6 * unit_cost_e6, SCALE))
        fill_exp = pq.exp_edge * fill_sh / pq.shares
        l_map, m_map = _exposure_maps(pq.leg_ids, pq.match_keys, pq.direction, fill_coll)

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
        self._change_exposure(fill, 1)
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
        ts_ns = now_ns if now_ns is not None else (settlement.recv_ts_ns or time.time_ns())
        if settlement.recv_ts_ns > ts_ns or settlement.resolved_at_ms * 1_000_000 > ts_ns:
            return []
        settled_now: list[TrackedFill] = []
        keep: list[TrackedFill] = []
        for f in self.open_fills:
            pay_yes: float | None = None
            if f.filled_ts_ns > ts_ns:
                keep.append(f)
                continue
            if f.condition_id == settlement.condition_id:
                if not settlement.leg_position_ids or sorted(settlement.leg_position_ids) == sorted(f.leg_ids):
                    pay_yes = float(settlement.payout_yes)
            elif leg_resolutions and f.leg_ids and all(lid in leg_resolutions for lid in f.leg_ids):
                pay_yes, _, _ = multiplicative_settlement([leg_resolutions[lid] for lid in f.leg_ids])

            if pay_yes is None or not 0.0 <= pay_yes <= 1.0:
                keep.append(f)
                continue

            payout = ((1.0 - pay_yes) if f.direction == "BUY" else pay_yes) * f.shares
            pnl = payout - f.coll
            self.cash += payout
            self.realized_pnl += pnl
            self.cum_realized_peak = max(self.cum_realized_peak, self.realized_pnl)
            self.max_upswing = max(self.max_upswing, self.realized_pnl)
            self.max_downswing = min(self.max_downswing, self.realized_pnl - self.cum_realized_peak)

            self._change_exposure(f, -1)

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

    def _price_open_same_game(
        self,
        unresolved_metas: list[LegMeta],
        probs: list[float],
        *,
        calibrator: Soccer4DCalibrator | None,
        match_legs_provider: Any,
        leg_books: dict[str, LegBook | None],
        now_ns: int,
    ) -> float | None:
        phys = price_combo_m7(
            unresolved_metas,
            probs,
            calibrator=calibrator,
            match_legs_provider=match_legs_provider,
            leg_books=leg_books,
            now_ns=now_ns,
            corr_shock=self.corr_shock,
            mode=self.mode,
            compute_sensitivities=False,
        )
        if phys.has_unmodeled_se:
            return None
        return phys.fair_prob

    def update_open_marks(
        self,
        leg_books: dict[str, LegBook | None],
        *,
        leg_resolutions: dict[str, float] | None = None,
        leg_metas: dict[str, LegMeta] | None = None,
        calibrator: Soccer4DCalibrator | None = None,
        match_legs_provider: Any = None,
        now_ns: int = 0,
    ) -> None:
        """Value known legs exactly without releasing cash before final settlement."""
        outcomes = leg_resolutions or {}
        for f in self.open_fills:
            if not f.leg_ids:
                continue
            known = 1.0
            unresolved = []
            for lid in f.leg_ids:
                if lid in outcomes:
                    known *= outcomes[lid]
                else:
                    unresolved.append(lid)
            if known == 0.0 or not unresolved:
                f.last_mark_yes = known
                continue
            # A known fraction bounds the remaining payout even if a live book is missing.
            f.last_mark_yes = min(known, f.last_mark_yes)
            probs: list[float] = []
            for lid in unresolved:
                b = leg_books.get(lid)
                if b is None or (now_ns and b.recv_ts_ns > now_ns):
                    break
                mid = bounded_book_mid(b)
                if mid is None:
                    break
                probs.append(mid)
            if len(probs) != len(unresolved):
                continue
            if f.has_se and self.mode != "naive" and len(unresolved) > 1:
                if not leg_metas or any(lid not in leg_metas for lid in unresolved):
                    continue
                mark = self._price_open_same_game(
                    [leg_metas[lid] for lid in unresolved],
                    probs,
                    calibrator=calibrator,
                    match_legs_provider=match_legs_provider,
                    leg_books=leg_books,
                    now_ns=now_ns,
                )
                if mark is None:
                    continue
            else:
                mark = float(np.prod(probs))
            if 0.0 <= mark <= 1.0:
                f.last_mark_yes = known * mark

    def _update_peaks(self) -> None:
        el = self.exec_locked
        tl = el + self.pend_coll
        pl = max(self.leg_gross.values(), default=0.0)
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
            shares_all = sum(x.shares for x in flist)
            notional_all = sum(x.shares * x.quote_p for x in flist)
            rows.append(
                {
                    "group": k,
                    "exec": len(flist),
                    "settled": len(st_f),
                    "shares": round(shares_all, 2),
                    "notional_usd": round(notional_all, 2),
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

        exp_all = sum(f.exp_edge for f in self.all_fills)
        exp_settled = sum(f.exp_edge for f in self.settled_fills)
        unr_mtm = self.unrealized_mtm_pnl
        tot_mtm = self.realized_pnl + unr_mtm

        tot_shares = sum(f.shares for f in self.all_fills)
        set_shares = sum(f.shares for f in self.settled_fills)
        tot_notional = sum(f.shares * f.quote_p for f in self.all_fills)
        set_notional = sum(f.shares * f.quote_p for f in self.settled_fills)
        tot_coll = sum(f.coll for f in self.all_fills)
        set_coll = sum(f.coll for f in self.settled_fills)

        ev_sh_all_usd = (exp_all / tot_shares) if tot_shares > 1e-12 else 0.0
        ev_sh_set_usd = (exp_settled / set_shares) if set_shares > 1e-12 else 0.0
        real_sh_set_usd = (self.realized_pnl / set_shares) if set_shares > 1e-12 else 0.0

        roi_real_bank = (self.realized_pnl / self.initial_cash * 100.0) if self.initial_cash > 0 else 0.0
        roi_mtm_bank = (tot_mtm / self.initial_cash * 100.0) if self.initial_cash > 0 else 0.0
        roi_exp_bank = (exp_all / self.initial_cash * 100.0) if self.initial_cash > 0 else 0.0
        roi_real_coll = (self.realized_pnl / set_coll * 100.0) if set_coll > 1e-9 else 0.0
        roi_exp_coll = (exp_all / tot_coll * 100.0) if tot_coll > 1e-9 else 0.0

        # Realized Sharpe (unannualized per settled fill + horizon t-stat across settled fills)
        sharpe_per_fill = 0.0
        sharpe_run = 0.0
        if len(self.settled_fills) >= 2:
            arr = np.asarray([f.realized_pnl for f in self.settled_fills], dtype=float)
            sd = float(np.std(arr, ddof=1))
            if sd > 1e-12:
                sharpe_per_fill = float(np.mean(arr) / sd)
                sharpe_run = sharpe_per_fill * math.sqrt(len(arr))

        # Theoretical Bernoulli expected Sharpe from quoted edge & binary variance shares^2 * p(1-p)
        exp_var_all = sum((f.shares**2) * f.fair_p * (1.0 - f.fair_p) for f in self.all_fills)
        sharpe_exp_run = (exp_all / math.sqrt(exp_var_all)) if exp_var_all > 1e-12 else 0.0
        sharpe_exp_per_fill = (
            sharpe_exp_run / math.sqrt(len(self.all_fills)) if self.all_fills else 0.0
        )

        return {
            "name": self.name,
            "mode": self.mode,
            "corr_shock": self.corr_shock,
            "counts": dict(c),
            "quote_rate_pct": round(q_rate, 4),
            "exec_rate_of_quoted_pct": round(e_rate_q, 5),
            "exec_rate_of_received_pct": round(e_rate_r, 6),
            "settled_fills": len(self.settled_fills),
            "open_fills": len(self.open_fills),
            "total_volume_shares": round(tot_shares, 4),
            "settled_volume_shares": round(set_shares, 4),
            "total_volume_notional_usd": round(tot_notional, 2),
            "settled_volume_notional_usd": round(set_notional, 2),
            "total_collateral_usd": round(tot_coll, 2),
            "settled_collateral_usd": round(set_coll, 2),
            "exp_pnl_all_usd": round(exp_all, 2),
            "exp_pnl_settled_usd": round(exp_settled, 2),
            "realized_pnl_usd": round(self.realized_pnl, 2),
            "unrealized_mtm_usd": round(unr_mtm, 2),
            "total_mtm_pnl_usd": round(tot_mtm, 2),
            "ev_per_share_all_usd": round(ev_sh_all_usd, 6),
            "ev_per_share_all_cents": round(ev_sh_all_usd * 100.0, 4),
            "ev_per_share_settled_usd": round(ev_sh_set_usd, 6),
            "ev_per_share_settled_cents": round(ev_sh_set_usd * 100.0, 4),
            "realized_pnl_per_share_usd": round(real_sh_set_usd, 6),
            "realized_pnl_per_share_cents": round(real_sh_set_usd * 100.0, 4),
            "roi_realized_bankroll_pct": round(roi_real_bank, 4),
            "roi_total_mtm_bankroll_pct": round(roi_mtm_bank, 4),
            "roi_expected_all_bankroll_pct": round(roi_exp_bank, 4),
            "roi_realized_collateral_pct": round(roi_real_coll, 4),
            "roi_expected_collateral_pct": round(roi_exp_coll, 4),
            "sharpe_per_fill": round(sharpe_per_fill, 4),
            "sharpe_run": round(sharpe_run, 4),
            "sharpe_expected_per_fill": round(sharpe_exp_per_fill, 4),
            "sharpe_expected_run": round(sharpe_exp_run, 4),
            "same_game_fills": len(se_all),
            "same_game_settled": len(se_st),
            "same_game_realized_usd": round(sum(f.realized_pnl for f in se_st), 2),
            "max_downswing_usd": round(self.max_downswing, 2),
            "max_downswing_pct": round(self.max_downswing / self.initial_cash * 100.0, 2),
            "max_upswing_usd": round(self.max_upswing, 2),
            "max_upswing_pct": round(self.max_upswing / self.initial_cash * 100.0, 2),
            "cash_usd": round(self.cash, 2),
            "free_cash_usd": round(self.cash - self.pend_coll, 2),
            "exec_locked_usd": round(self.exec_locked, 2),
            "pend_locked_usd": round(self.pend_coll, 2),
            "reserved_usd": round(self.exec_locked + self.pend_coll, 2),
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
                for k, v in sorted(self.leg_gross.items(), key=lambda kv: -kv[1])[:8]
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
        if "uncertain_expired" in (data.get("counts") or {}):
            self.counts["uncertain_expired"] = 0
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

        # Rebuild old checkpoints that prorated collateral across legs.
        self.leg_exp.clear()
        self.leg_gross.clear()
        self.mk_exp.clear()
        for f in self.open_fills:
            if len(f.match_keys) != len(f.leg_ids):
                f.match_keys = tuple(f"pid:{lid}" for lid in f.leg_ids)
            f.l_map, f.m_map = _exposure_maps(f.leg_ids, f.match_keys, f.direction, f.coll)
            self._change_exposure(f, 1)

        self.peak_exec_locked = float(data.get("peak_exec_locked", self.exec_locked))
        self.peak_total_locked = float(data.get("peak_total_locked", self.exec_locked))
        self.peak_leg_exp = float(data.get("peak_leg_exp", max(self.leg_gross.values(), default=0.0)))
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
        self._next_expire_ns = 0
        self.pend_leg_gross.clear()
        self.pend_leg.clear()
        self.pend_mk.clear()
        self.pend_coll = 0.0
        self._update_peaks()


def reconstruct_checkpoint_from_logs(
    data_dir: str | Path, *, as_of_ns: int | None = None
) -> dict[str, Any] | None:
    """Stream decisions and replay the much smaller fill and settlement ledger in time order."""
    cutoff = as_of_ns if as_of_ns is not None else time.time_ns()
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
                with pq.ParquetFile(pf_path) as pf:
                    avail = set(pf.schema_arrow.names)
                    use_cols = [c for c in columns if c in avail] if columns else None
                    for batch in pf.iter_batches(batch_size=16_384, columns=use_cols):
                        yield from batch.to_pylist()
        if jl_dir.exists():
            for jf in sorted((jl_dir / stream).glob("*.jsonl")):
                with jf.open(encoding="utf-8", errors="replace") as f:
                    for line in f:
                        s = line.strip()
                        if not s:
                            continue
                        try:
                            obj = json.loads(s)
                        except json.JSONDecodeError:
                            if line.endswith("\n"):
                                raise
                            continue  # incomplete trailing write after an interrupted shutdown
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
        ts_ns = int(r.get("ts_ns") or 0)
        if ts_ns > cutoff:
            continue
        counts["received"] += 1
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

    # 3. Executions are logged once per RFQ, including shadow-only wins.
    primary = StrategyTracker("m7_default", is_primary=True)
    shadows = {
        "naive_rho0": StrategyTracker("naive_rho0", mode="naive"),
        "m7_shock_-0.15": StrategyTracker("m7_shock_-0.15", corr_shock=-0.15),
        "m7_shock_+0.15": StrategyTracker("m7_shock_+0.15", corr_shock=0.15),
    }
    for tracker in [primary, *shadows.values()]:
        tracker.counts = dict(counts)
        tracker.rejects = dict(rejects)
    events: list[tuple[int, StrategyTracker | None, TrackedFill | Settlement]] = []
    seen_rfqs: set[str] = set()
    recent_fills: deque[dict[str, Any]] = deque(maxlen=80)

    def decoded(value: Any) -> Any:
        return json.loads(value) if isinstance(value, str) and value else value

    for r in _iter_stream_rows("paper_executions"):
        ts_ns = int(r.get("ts_ns") or 0)
        rfq_id = str(r.get("rfq_id") or "")
        if ts_ns > cutoff or rfq_id in seen_rfqs:
            continue
        positions = decoded(r.get("shadow_positions_json")) or {}
        flags = decoded(r.get("shadow_fills_json")) or {}
        if not (r.get("primary_filled") or positions or any(flags.values())):
            continue
        seen_rfqs.add(rfq_id)
        if ts_ns > 0 and (not earliest_ts_ns or ts_ns < earliest_ts_ns):
            earliest_ts_ns = ts_ns
        for name, tracker in shadows.items():
            if name in positions:
                fill = TrackedFill.from_dict(positions[name])
                if fill.filled_ts_ns > cutoff:
                    continue
                events.append((fill.filled_ts_ns, tracker, fill))
            elif not flags.get(name):
                continue
            # Old boolean-only logs prove a fill occurred but cannot reconstruct its terms.
            tracker.counts["executed"] += 1
        if not r.get("primary_filled"):
            continue
        primary.counts["executed"] += 1
        fseq = primary.counts["executed"]
        leg_ids = decoded(r.get("leg_position_ids_json")) or []
        match_keys = decoded(r.get("match_keys_json")) or []
        direction = str(r.get("direction") or "BUY")
        coll = float(r.get("fill_coll_usd") or 0.0)
        fair_p = float(r.get("fair_p") or 0.5)
        quote_p = float(r.get("quote_p") or fair_p)
        trade_p = float(r.get("trade_p") or quote_p)
        exp_edge = float(r.get("fill_exp_edge_usd") or 0.0)
        shares = float(r.get("fill_shares") or 0.0)
        fill_id = str(r.get("fill_id") or f"m7_default-f-{fseq:06d}")
        fdict = {
            "fill_id": fill_id,
            "quote_id": str(r.get("quote_id") or ""),
            "rfq_id": rfq_id,
            "condition_id": str(r.get("condition_id") or ""),
            "direction": direction,
            "leg_ids": [str(x) for x in leg_ids],
            "match_keys": match_keys,
            "market_type": str(r.get("market_type") or "other"),
            "n_legs": int(r.get("n_legs") or len(leg_ids)),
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
            "last_mark_yes": fair_p,
            "explanation": f"[{r.get('model_tag') or 'm7'}] restored fill quote={quote_p:.3f} vs trade={trade_p:.3f}",
        }
        events.append((ts_ns, primary, TrackedFill.from_dict(fdict)))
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

    if not counts["received"] and not seen_rfqs:
        return None

    # 4. Apply each resolution at the first timestamp when the desk could know it.
    for r in _iter_stream_rows("settlements"):
        resolved_ms = int(r.get("resolved_at_ms") or 0)
        ts_ns = max(
            int(r.get("ts_ns") or 0),
            int(r.get("recv_ts_ns") or 0),
            resolved_ms * 1_000_000,
        )
        if not 0 < ts_ns <= cutoff:
            continue
        lids = tuple(str(x) for x in (decoded(r.get("leg_position_ids_json")) or []))
        outcomes = tuple(float(x) for x in (decoded(r.get("leg_outcomes_json")) or []))
        if len(lids) != len(outcomes):
            raise ValueError("Invalid leg outcomes in settlement log")
        payout = r.get("payout_yes")
        if outcomes:
            product, _, _ = multiplicative_settlement(outcomes)
            if payout is not None and not abs(float(payout) - product) <= 1e-9:
                raise ValueError("Inconsistent combo payout in settlement log")
            payout = product
        if payout is None:
            continue
        st = Settlement(
            condition_id=str(r.get("condition_id") or ""),
            leg_position_ids=lids,
            leg_outcomes=outcomes,
            payout_yes=float(payout),
            payout_no=1.0 - float(payout),
            settlement_mode=r.get("settlement_mode") or "BINARY",
            resolved_at_ms=resolved_ms,
            recv_ts_ns=ts_ns,
        )
        events.append((ts_ns, None, st))

    leg_resolutions: dict[str, float] = {}
    trackers = [primary, *shadows.values()]
    # Stable sort keeps fills before simultaneous settlements. Peak exposure and
    # drawdown must reflect only positions that were actually open at that time.
    for ts_ns, owner, event in sorted(events, key=lambda item: item[0]):
        if isinstance(event, Settlement):
            for lid, value in zip(event.leg_position_ids, event.leg_outcomes, strict=True):
                if leg_resolutions.setdefault(lid, value) != value:
                    raise ValueError(f"Conflicting settlements for leg {lid}")
            for tracker in trackers:
                tracker.on_settlement(event, leg_resolutions=leg_resolutions, now_ns=ts_ns)
            continue
        assert owner is not None
        if len(event.match_keys) != len(event.leg_ids):
            event.match_keys = tuple(f"pid:{lid}" for lid in event.leg_ids)
        event.l_map, event.m_map = _exposure_maps(
            event.leg_ids, event.match_keys, event.direction, event.coll
        )
        owner.cash -= event.coll
        owner._change_exposure(event, 1)
        owner.open_fills.append(event)
        owner.all_fills.append(event)
        owner.record_snapshot(ts_ns)
        if event.leg_ids and all(lid in leg_resolutions for lid in event.leg_ids):
            owner.settle_resolved_legs(leg_resolutions, now_ns=ts_ns)

    for tracker in trackers:
        tracker.update_open_marks({}, leg_resolutions=leg_resolutions)
        tracker._qseq = tracker.counts["quoted"]
        tracker._fseq = tracker.counts["executed"]
        tracker.counts["expired"] = max(0, tracker._qseq - tracker._fseq)

    return {
        "version": 1,
        "saved_ts_ns": cutoff,
        "started_ts_ns": earliest_ts_ns or cutoff,
        "primary": primary.to_checkpoint(),
        "shadows": {name: tracker.to_checkpoint() for name, tracker in shadows.items()},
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
# 3. 30-Minute Short Explanatory Report Engine
# ---------------------------------------------------------------------------


class ReportEngine:
    """Writes concise, plain-English 30-minute reports (Markdown + JSON) matching replay metrics."""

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
                f"waiting for first real market price-match fill."
            )
        elif ps["settled_fills"] == 0:
            takeaway = (
                f"{c['executed']:,} live paper fills captured (${ps['exp_pnl_all_usd']:+,.2f} expected edge, "
                f"{ps['ev_per_share_all_cents']:+.2f}c/sh across {ps['total_volume_shares']:,.1f} sh); "
                f"matches still in progress before binary settlement."
            )
        else:
            takeaway = (
                f"Realized P&L is ${ps['realized_pnl_usd']:+,.2f} ({ps['roi_realized_bankroll_pct']:+.2f}% ROI, "
                f"Sharpe {ps['sharpe_per_fill']:+.2f}/fill) across {ps['settled_fills']:,} settled fills "
                f"(expected ${ps['exp_pnl_settled_usd']:+,.2f} / {ps['ev_per_share_all_cents']:+.2f}c/sh; "
                f"max downswing ${ps['max_downswing_usd']:+,.2f} / {ps['max_downswing_pct']:+.2f}% of $50k)."
            )

        md_text = "\n".join(
            [
                f"# Paper Desk Report — {dt:%Y-%m-%d %H:%M UTC} ({label} | Uptime {uptime_min:.1f}m)",
                "",
                f"> **Summary:** {takeaway}",
                "",
                "## 1–2. RFQ Funnel & Rates",
                f"- **Received (non-bot):** `{c['received']:,}` *(bot filter dropped `{infra.get('bot_dropped', 0):,}` spam RFQs)*",
                f"- **Quoted:** `{c['quoted']:,}` (**{ps['quote_rate_pct']:.2f}%** quote rate)",
                f"- **Rejected:** `{c['rejected']:,}` ({top_rej})",
                f"- **Expired / Outbid:** `{c['expired']:,}`",
                f"- **Executed (price-match):** `{c['executed']:,}` (**{ps['exec_rate_of_quoted_pct']:.4f}%** of quoted | **{ps['exec_rate_of_received_pct']:.5f}%** of received)",
                "",
                "## 3–4. P&L & Excursions, Volume, EV/Share, ROI & Sharpe ($50,000 Bankroll)",
                f"- **Volume Processed:** `{ps['total_volume_shares']:,.2f}` shares | `${ps['total_volume_notional_usd']:,.2f}` notional | `${ps['total_collateral_usd']:,.2f}` maker collateral",
                f"- **EV per Share:** `{ps['ev_per_share_all_cents']:+.3f}c/sh` all fills (`{ps['ev_per_share_settled_cents']:+.3f}c/sh` settled | `{ps['realized_pnl_per_share_cents']:+.3f}c/sh` realized)",
                f"- **Expected P&L:** `${ps['exp_pnl_all_usd']:+,.2f}` all fills (`${ps['exp_pnl_settled_usd']:+,.2f}` settled)",
                f"- **Realized Settlement P&L:** `${ps['realized_pnl_usd']:+,.2f}` (`{ps['settled_fills']:,}` settled / `{ps['open_fills']:,}` open, MTM `${ps['unrealized_mtm_usd']:+,.2f}`, Total `${ps['total_mtm_pnl_usd']:+,.2f}`)",
                f"- **ROI:** `{ps['roi_realized_bankroll_pct']:+.3f}%` realized on `$50k` (`{ps['roi_total_mtm_bankroll_pct']:+.3f}%` total MTM | `{ps['roi_expected_all_bankroll_pct']:+.3f}%` expected | `{ps['roi_realized_collateral_pct']:+.2f}%` on settled collateral)",
                f"- **Sharpe:** `{ps['sharpe_per_fill']:+.3f}` / settled fill (`{ps['sharpe_run']:+.2f}` run t-stat | `{ps['sharpe_expected_per_fill']:+.3f}` expected / fill)",
                f"- **Max Downswing:** `${ps['max_downswing_usd']:+,.2f}` (`{ps['max_downswing_pct']:+.2f}%` of `$50k`)",
                f"- **Max Upswing:** `${ps['max_upswing_usd']:+,.2f}` (`{ps['max_upswing_pct']:+.2f}%` of `$50k`)",
                "",
                "## 5. Inventory & Correlated Exposure Over Time",
                f"- **Current Locked:** `${ps['exec_locked_usd']:,.0f}` executed + `${ps['pend_locked_usd']:,.0f}` pending (`${ps['free_cash_usd']:,.0f}` free cash)",
                f"- **Peak Locked / Cap:** `${ps['peak_total_locked_usd']:,.0f}` / `${primary.max_port_locked:,.0f}`",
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
