"""Separate-process streaming JSONL -> Zstd-3 Parquet compactor with crash recovery.

Operational invariants (infra_and_backtest_learnings.md):
- Runs outside the hot WS/quoting process (typically `nice 10`).
- Processes only closed UTC rotation buckets unless `include_current=True`.
- Reads JSONL in bounded `batch_rows` chunks (`8,192`) so RSS remains flat.
- Preserves truncated crash-tail lines into `<name>.partial` instead of crashing.
- Deduplicates per table's semantic key.
- Writes Zstd level-3 Parquet to `<dest>.parquet.tmp`, atomically renames via `os.replace()`,
  and deletes the source JSONL ONLY after the atomic rename succeeds.
- Checks free disk space (`min_free_gib`); pauses gracefully on low disk, never deletes data.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from poly_rfq.storage.schemas import (
    DEDUP_KEEP_LAST,
    DEDUP_KEYS,
    RAW_TABLES,
    TABLE_SCHEMAS,
)
from poly_rfq.storage.spool import utc_bucket_key

log = logging.getLogger(__name__)

_SPOOL_NAME_RE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<hhmm>\d{4})_(?P<tag>.+)\.jsonl$")


@dataclass(slots=True)
class CompactionStats:
    files_processed: int = 0
    rows_written: int = 0
    rows_deduped: int = 0
    partial_tails_saved: int = 0
    files_skipped_active: int = 0
    paused_low_disk: bool = False


def _coerce_value(val: Any, pa_type: pa.DataType) -> Any:
    if val is None:
        return None
    if pa.types.is_int64(pa_type) or pa.types.is_int32(pa_type):
        return int(val)
    if pa.types.is_float64(pa_type):
        return float(val)
    if pa.types.is_boolean(pa_type):
        return bool(val)
    if pa.types.is_string(pa_type):
        if isinstance(val, str):
            return val
        return json.dumps(val, separators=(",", ":"), ensure_ascii=False)
    return val


def _rows_to_table(rows: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    columns: dict[str, list[Any]] = {field.name: [] for field in schema}
    for row in rows:
        for field in schema:
            raw_val = row.get(field.name)
            columns[field.name].append(_coerce_value(raw_val, field.type))
    arrays = [pa.array(columns[field.name], type=field.type) for field in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def _dedup_key_digest(row: dict[str, Any], key_cols: tuple[str, ...]) -> bytes:
    """Compact 16-byte hash of dedup key columns so huge JSON payloads never bloat RSS."""
    h = hashlib.blake2b(digest_size=16)
    for col in key_cols:
        val = row.get(col)
        h.update(b"\x1f")
        if val is not None:
            h.update(str(val).encode("utf-8", errors="replace"))
    return h.digest()


def _dedup_rows(
    rows: list[dict[str, Any]],
    table_name: str,
    seen_keys: set[bytes],
) -> tuple[list[dict[str, Any]], int]:
    key_cols = DEDUP_KEYS.get(table_name)
    if not key_cols:
        return rows, 0

    if table_name in DEDUP_KEEP_LAST:
        latest: dict[bytes, dict[str, Any]] = {}
        dups = 0
        for row in rows:
            key = _dedup_key_digest(row, key_cols)
            if key in latest:
                dups += 1
            latest[key] = row
        return list(latest.values()), dups

    out: list[dict[str, Any]] = []
    dups = 0
    for row in rows:
        key = _dedup_key_digest(row, key_cols)
        if key in seen_keys:
            dups += 1
            continue
        seen_keys.add(key)
        out.append(row)
    return out, dups


class ParquetCompactionWorker:
    """Watches `<data_dir>/_live/<table>/*.jsonl` and compacts closed files to Zstd Parquet."""

    def __init__(
        self,
        data_dir: str | Path,
        rotate_minutes: int = 5,
        batch_rows: int = 8192,
        zstd_level: int = 3,
        min_free_gib: float = 5.0,
        close_grace_seconds: float = 20.0,
        spool_subdir: str = "_live",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.live_dir = self.data_dir / spool_subdir
        self.rotate_minutes = rotate_minutes
        self.batch_rows = max(1, batch_rows)
        self.zstd_level = zstd_level
        self.min_free_gib = min_free_gib
        self.close_grace_seconds = max(0.0, float(close_grace_seconds))

    def _bucket_end_ns(self, date_str: str, hhmm: str) -> int:
        dt = datetime.strptime(f"{date_str}_{hhmm}", "%Y-%m-%d_%H%M").replace(tzinfo=UTC)
        end_s = int(dt.timestamp()) + self.rotate_minutes * 60
        return end_s * 1_000_000_000

    def free_gib(self) -> float:
        target = self.data_dir if self.data_dir.exists() else Path(".")
        return shutil.disk_usage(target).free / (1024**3)

    def pending_backlog_count(self) -> int:
        if not self.live_dir.exists():
            return 0
        return sum(1 for _ in self.live_dir.glob("*/*.jsonl"))

    def compact_once(
        self,
        *,
        include_current: bool = False,
        now_ns: int | None = None,
    ) -> CompactionStats:
        """Run one compaction sweep across all tables in `_live/`."""
        stats = CompactionStats()
        if not self.live_dir.exists():
            return stats

        if self.free_gib() < self.min_free_gib:
            stats.paused_low_disk = True
            log.error(
                "Compaction paused: free disk %.2f GiB < %.2f GiB guard.",
                self.free_gib(),
                self.min_free_gib,
            )
            return stats

        ts = time.time_ns() if now_ns is None else now_ns
        cur_date, cur_hhmm = utc_bucket_key(ts, self.rotate_minutes)
        current_bucket = f"{cur_date}_{cur_hhmm}"

        for table_dir in sorted(self.live_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            table_name = table_dir.name
            if table_name not in TABLE_SCHEMAS:
                log.warning("Skipping unknown spool table directory: %s", table_dir)
                continue

            for jsonl_path in sorted(table_dir.glob("*.jsonl")):
                match = _SPOOL_NAME_RE.match(jsonl_path.name)
                if match:
                    file_bucket = f"{match.group('date')}_{match.group('hhmm')}"
                    date_str = match.group("date")
                    hhmm = match.group("hhmm")
                    tag = match.group("tag")
                else:
                    file_bucket = "0000-00-00_0000"
                    date_str = cur_date
                    hhmm = cur_hhmm
                    tag = jsonl_path.stem

                if not include_current:
                    if file_bucket >= current_bucket:
                        stats.files_skipped_active += 1
                        continue
                    if match and self.close_grace_seconds > 0.0:
                        bucket_end_ns = self._bucket_end_ns(date_str, hhmm)
                        grace_ns = int(self.close_grace_seconds * 1_000_000_000)
                        if ts < bucket_end_ns + grace_ns:
                            stats.files_skipped_active += 1
                            continue
                        # When using wall clock (now_ns is None), also ensure file was not just written
                        if now_ns is None:
                            try:
                                mtime_age = time.time() - jsonl_path.stat().st_mtime
                                if mtime_age < min(5.0, self.close_grace_seconds):
                                    stats.files_skipped_active += 1
                                    continue
                            except OSError:
                                continue

                if self.free_gib() < self.min_free_gib:
                    stats.paused_low_disk = True
                    return stats

                self._compact_file(
                    table_name=table_name,
                    jsonl_path=jsonl_path,
                    date_str=date_str,
                    hhmm=hhmm,
                    tag=tag,
                    stats=stats,
                )

        return stats

    def _compact_file(
        self,
        *,
        table_name: str,
        jsonl_path: Path,
        date_str: str,
        hhmm: str,
        tag: str,
        stats: CompactionStats,
    ) -> None:
        schema = TABLE_SCHEMAS[table_name]
        layer = "raw" if table_name in RAW_TABLES else "normalized"
        out_dir = self.data_dir / layer / table_name / f"date={date_str}"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Unique suffix ensures restarts within the same 5m bucket never overwrite prior parts.
        stem = f"part_{hhmm}_{tag}_{time.time_ns() % 1_000_000_000:09d}"
        final_path = out_dir / f"{stem}.parquet"
        tmp_path = out_dir / f"{stem}.parquet.tmp"

        writer: pq.ParquetWriter | None = None
        seen_keys: set[bytes] = set()
        batch: list[dict[str, Any]] = []
        partial_fragments: list[bytes] = []
        rows_written_file = 0

        try:
            with jsonl_path.open("rb") as fh:
                for raw_line in fh:
                    if not raw_line.strip():
                        continue
                    # Non-newline-terminated final fragment indicates crash mid-write.
                    if not raw_line.endswith(b"\n"):
                        partial_fragments.append(raw_line)
                        continue
                    try:
                        obj = json.loads(raw_line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        partial_fragments.append(raw_line)
                        continue
                    if not isinstance(obj, dict):
                        partial_fragments.append(raw_line)
                        continue
                    batch.append(obj)
                    if len(batch) >= self.batch_rows and table_name not in DEDUP_KEEP_LAST:
                        deduped, dups = _dedup_rows(batch, table_name, seen_keys)
                        stats.rows_deduped += dups
                        if deduped:
                            pa_tbl = _rows_to_table(deduped, schema)
                            if writer is None:
                                writer = pq.ParquetWriter(
                                    tmp_path,
                                    schema,
                                    compression="zstd",
                                    compression_level=self.zstd_level,
                                )
                            writer.write_table(pa_tbl)
                            rows_written_file += len(deduped)
                        batch.clear()

            if batch:
                deduped, dups = _dedup_rows(batch, table_name, seen_keys)
                stats.rows_deduped += dups
                if deduped:
                    pa_tbl = _rows_to_table(deduped, schema)
                    if writer is None:
                        writer = pq.ParquetWriter(
                            tmp_path,
                            schema,
                            compression="zstd",
                            compression_level=self.zstd_level,
                        )
                    writer.write_table(pa_tbl)
                    rows_written_file += len(deduped)
                batch.clear()

            if writer is not None:
                writer.close()
                writer = None
                os.replace(tmp_path, final_path)
                stats.rows_written += rows_written_file

            if partial_fragments:
                partial_path = jsonl_path.with_suffix(".partial")
                with partial_path.open("ab") as pfh:
                    for frag in partial_fragments:
                        pfh.write(frag)
                stats.partial_tails_saved += len(partial_fragments)
                log.warning(
                    "Preserved %d malformed/truncated crash fragment(s) from %s -> %s",
                    len(partial_fragments),
                    jsonl_path,
                    partial_path,
                )

            # Remove source JSONL ONLY after atomic Parquet publish succeeded.
            jsonl_path.unlink(missing_ok=True)
            stats.files_processed += 1

        except Exception:
            if writer is not None:
                with contextlib.suppress(Exception):
                    writer.close()
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise


def _align_table_to_schema(tbl: pa.Table, target_schema: pa.Schema) -> pa.Table:
    """Align a Parquet table to `target_schema`, casting types and filling missing optional columns."""
    n = tbl.num_rows
    arrays: list[pa.Array | pa.ChunkedArray] = []
    existing = set(tbl.schema.names)
    for field in target_schema:
        if field.name in existing:
            col = tbl[field.name]
            if col.type != field.type:
                col = col.cast(field.type, safe=False)
            arrays.append(col)
        else:
            arrays.append(pa.nulls(n, type=field.type))
    return pa.Table.from_arrays(arrays, schema=target_schema)


def count_parquet_rows(data_dir: str | Path, table_name: str) -> int:
    """Return total Parquet row count using footer metadata only (O(1) RAM, never loads data)."""
    if table_name not in TABLE_SCHEMAS:
        raise KeyError(f"Unknown storage table: {table_name!r}")
    layer = "raw" if table_name in RAW_TABLES else "normalized"
    root = Path(data_dir) / layer / table_name
    if not root.exists():
        return 0
    return sum(pq.read_metadata(f).num_rows for f in root.rglob("*.parquet"))


def load_parquet_table(
    data_dir: str | Path,
    table_name: str,
    *,
    columns: Sequence[str] | None = None,
) -> pa.Table:
    """Load all Parquet partitions for a table (schema-tolerant for external historical archives)."""
    schema = TABLE_SCHEMAS[table_name]
    target_schema = pa.schema([schema.field(c) for c in columns]) if columns is not None else schema
    layer = "raw" if table_name in RAW_TABLES else "normalized"
    root = Path(data_dir) / layer / table_name
    if not root.exists():
        return target_schema.empty_table()
    files = sorted(root.rglob("*.parquet"))
    if not files:
        return target_schema.empty_table()

    tables: list[pa.Table] = []
    req_cols = list(columns) if columns is not None else None
    for f in files:
        if req_cols is not None:
            avail = set(pq.read_schema(f).names)
            present = [c for c in req_cols if c in avail]
            raw_tbl = (
                pq.read_table(f, columns=present)
                if present
                else pa.table(
                    {"_dummy": pa.nulls(pq.read_metadata(f).num_rows, type=pa.int8())}
                ).drop(["_dummy"])
            )
        else:
            raw_tbl = pq.read_table(f)
        tables.append(_align_table_to_schema(raw_tbl, target_schema))
    return pa.concat_tables(tables)


def ingest_external_bar_archive(
    data_dir: str | Path,
    *,
    leg_metadata_rows: Sequence[dict[str, Any]] = (),
    bar_snapshot_rows: Sequence[dict[str, Any]] = (),
    settlement_rows: Sequence[dict[str, Any]] = (),
    rfq_request_rows: Sequence[dict[str, Any]] = (),
    rfq_legs_rows: Sequence[dict[str, Any]] = (),
    rfq_trade_rows: Sequence[dict[str, Any]] = (),
    bar_resolution_label: str = "external_bar",
    min_free_gib: float = 0.1,
    zstd_level: int = 3,
) -> CompactionStats:
    """Normalize external 1s/1m/bar-level historical CLOB archives + Gamma settlements into Parquet.

    Writes directly into daily-partitioned Zstd-3 Parquet (`date=YYYY-MM-DD/part_ext_<hash>.parquet`)
    using atomic `.tmp -> os.replace()` so multi-month historical datasets compact in seconds
    without creating thousands of tiny 5-minute buckets.
    """
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    stats = CompactionStats()

    if shutil.disk_usage(base).free / (1024**3) < min_free_gib:
        stats.paused_low_disk = True
        return stats

    def _date_str(ts_ns: int) -> str:
        return datetime.fromtimestamp(ts_ns / 1e9, tz=UTC).strftime("%Y-%m-%d")

    def _write_table_partitions(table_name: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        schema = TABLE_SCHEMAS[table_name]
        by_day: dict[str, list[dict[str, Any]]] = {}
        for rec in rows:
            ts_ns = int(rec.get("recv_ts_ns") or 0)
            day = _date_str(ts_ns) if ts_ns > 0 else "1970-01-01"
            by_day.setdefault(day, []).append(rec)

        root_kind = "raw" if table_name in RAW_TABLES else "normalized"
        for day, day_rows in sorted(by_day.items()):
            deduped, n_dups = _dedup_rows(day_rows, table_name, set())
            stats.rows_deduped += n_dups
            if not deduped:
                continue
            dest_dir = base / root_kind / table_name / f"date={day}"
            dest_dir.mkdir(parents=True, exist_ok=True)
            tag_hash = hashlib.blake2b(
                f"{table_name}:{day}:{len(deduped)}:{time.time_ns()}".encode(),
                digest_size=4,
            ).hexdigest()
            final_path = dest_dir / f"part_0000_ext_{tag_hash}.parquet"
            tmp_path = dest_dir / f"part_0000_ext_{tag_hash}.parquet.tmp"
            tbl = _rows_to_table(deduped, schema)
            pq.write_table(tbl, tmp_path, compression="zstd", compression_level=zstd_level)
            os.replace(tmp_path, final_path)
            stats.files_processed += 1
            stats.rows_written += len(deduped)

    norm_meta: list[dict[str, Any]] = []
    for row in leg_metadata_rows:
        rec = dict(row)
        ts_ns = int(
            rec.get("recv_ts_ns")
            or (int(rec.get("ts_ms") or 0) * 1_000_000)
            or (int(rec.get("ts_s") or 0) * 1_000_000_000)
            or time.time_ns()
        )
        rec["recv_ts_ns"] = ts_ns
        rec.setdefault("write_ts_ns", ts_ns)
        rec.setdefault("outcome_side", "YES")
        rec.setdefault("category", "other")
        rec.setdefault("subtype", "binary")
        rec.setdefault("direction_sign", 1)
        rec.setdefault("tags_json", "[]")
        rec.setdefault("combo_status", "enabled")
        rec.setdefault("is_live", False)
        rec.setdefault("half_split_prob", 0.0)
        norm_meta.append(rec)

    norm_snaps: list[dict[str, Any]] = []
    for row in bar_snapshot_rows:
        rec = dict(row)
        ts_ns = int(
            rec.get("recv_ts_ns")
            or (int(rec.get("ts_ms") or 0) * 1_000_000)
            or (int(rec.get("ts_s") or 0) * 1_000_000_000)
            or (int(rec.get("exchange_ts_ms") or 0) * 1_000_000)
        )
        bid = rec.get("best_bid")
        ask = rec.get("best_ask")
        mid = rec.get("vwap_mid_100")
        if mid is None and bid is not None and ask is not None:
            mid = 0.5 * (float(bid) + float(ask))
        elif mid is not None and (bid is None or ask is None):
            sp = float(rec.get("spread") or 0.02)
            bid = max(0.001, float(mid) - 0.5 * sp) if bid is None else float(bid)
            ask = min(0.999, float(mid) + 0.5 * sp) if ask is None else float(ask)
        spread = (
            float(ask) - float(bid)
            if (rec.get("spread") is None and bid is not None and ask is not None)
            else rec.get("spread")
        )
        norm_snaps.append(
            {
                "leg_position_id": str(rec["leg_position_id"]),
                "best_bid": float(bid) if bid is not None else None,
                "best_ask": float(ask) if ask is not None else None,
                "vwap_mid_100": float(mid) if mid is not None else None,
                "vwap_mid_250": float(
                    rec.get("vwap_mid_250") if rec.get("vwap_mid_250") is not None else mid
                )
                if mid is not None
                else None,
                "microprice": float(
                    rec.get("microprice") if rec.get("microprice") is not None else mid
                )
                if mid is not None
                else None,
                "bid_depth_100": float(rec.get("bid_depth_100") or 250.0),
                "ask_depth_100": float(rec.get("ask_depth_100") or 250.0),
                "spread": float(spread) if spread is not None else None,
                "last_trade_price": float(
                    rec.get("last_trade_price") if rec.get("last_trade_price") is not None else mid
                )
                if mid is not None
                else None,
                "tick_size": float(rec.get("tick_size") or 0.01),
                "book_age_ms": float(rec.get("book_age_ms") or 0.0),
                "trigger": str(rec.get("trigger") or bar_resolution_label),
                "exchange_ts_ms": int(rec.get("exchange_ts_ms") or (ts_ns // 1_000_000)),
                "recv_ts_ns": ts_ns,
                "write_ts_ns": ts_ns,
                "conn_id": str(rec.get("conn_id") or "external_archive"),
            }
        )

    norm_settle: list[dict[str, Any]] = []
    for row in settlement_rows:
        rec = dict(row)
        resolved_ms = int(
            rec.get("resolved_at_ms")
            or (int(rec.get("recv_ts_ns") or 0) // 1_000_000)
            or (int(rec.get("ts_s") or 0) * 1000)
        )
        ts_ns = int(rec.get("recv_ts_ns") or (resolved_ms * 1_000_000))
        rec["resolved_at_ms"] = resolved_ms
        rec["recv_ts_ns"] = ts_ns
        rec.setdefault("write_ts_ns", ts_ns)
        rec.setdefault("settlement_mode", "BINARY")
        norm_settle.append(rec)

    norm_reqs: list[dict[str, Any]] = []
    for row in rfq_request_rows:
        rec = dict(row)
        ts_ns = int(rec.get("recv_ts_ns") or (int(rec.get("exchange_ts_ms") or 0) * 1_000_000))
        rec["recv_ts_ns"] = ts_ns
        rec.setdefault("write_ts_ns", ts_ns)
        norm_reqs.append(rec)

    norm_legs: list[dict[str, Any]] = []
    for row in rfq_legs_rows:
        rec = dict(row)
        ts_ns = int(rec.get("recv_ts_ns") or time.time_ns())
        rec["recv_ts_ns"] = ts_ns
        rec.setdefault("write_ts_ns", ts_ns)
        norm_legs.append(rec)

    norm_trades: list[dict[str, Any]] = []
    for row in rfq_trade_rows:
        rec = dict(row)
        ts_ns = int(rec.get("recv_ts_ns") or (int(rec.get("executed_at_ms") or 0) * 1_000_000))
        rec["recv_ts_ns"] = ts_ns
        rec.setdefault("write_ts_ns", ts_ns)
        norm_trades.append(rec)

    _write_table_partitions("leg_metadata", norm_meta)
    _write_table_partitions("leg_snapshots", norm_snaps)
    _write_table_partitions("settlements", norm_settle)
    _write_table_partitions("rfq_requests", norm_reqs)
    _write_table_partitions("rfq_legs", norm_legs)
    _write_table_partitions("rfq_trades", norm_trades)
    return stats
