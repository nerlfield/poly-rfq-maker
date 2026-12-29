"""Pack multiple commits into each Parquet row group. Verify each original commit separately."""

from __future__ import annotations

import contextlib
import os
import sqlite3
import tempfile
from bisect import bisect_right
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from poly_rfq.storage.journal import (
    JournalError,
    _chunk_bytes,
    _db,
    _decode,
    _frame,
    _info,
    _path,
    _read,
    _sync_dir,
)
from poly_rfq.storage.journal_events import VERSION, Event, Kind, Stamp
from poly_rfq.storage.view_pool import pack, unpack

# Keep the original event schema. Bound peak memory and random-access read
# amplification separately from the low-latency commit size. Never split a commit.
_GROUP_ROWS = 32_768
_GROUP_BYTES = 32 << 20

SCHEMA = pa.schema(
    [
        ("version", pa.int16()),
        ("capture_id", pa.string()),
        ("seq", pa.int64()),
        ("kind", pa.string()),
        ("source", pa.string()),
        ("generation", pa.int64()),
        ("counter", pa.int64()),
        ("recv_ns", pa.int64()),
        ("available_ns", pa.int64()),
        ("exchange_ms", pa.int64()),
        ("body", pa.binary()),
    ]
)


# Deliberately different column names: generic readers must not interpret a
# pooled payload as plain JSON. Old archive files keep their original schema.
_DECISIONS = pa.schema(
    [*list(SCHEMA)[:-1], ("packed_body_v1", pa.binary()), ("view_pool_v1", pa.binary())]
)


def _archive(root: Path, first: int) -> Path:
    return root / "archive" / f"{first:020d}.parquet"


class _Archive:
    """Cache exactly one Arrow group; slice it by sequence before converting to Python."""

    def __init__(self, file: pq.ParquetFile, first: int, last: int):
        self.pooled = file.schema_arrow == _DECISIONS
        self.views = []
        if (
            not self.pooled and file.schema_arrow != SCHEMA
        ) or file.metadata.num_rows != last - first + 1:
            raise JournalError("Parquet segment schema or count mismatch")
        self.file = file
        self.starts = []
        col = SCHEMA.get_field_index("seq")
        for i in range(file.num_row_groups):
            group = file.metadata.row_group(i)
            stats = group.column(col).statistics
            if not stats or stats.min != first or stats.max != first + group.num_rows - 1:
                raise JournalError("Parquet sequence gap or overlap")
            self.starts.append(first)
            first += group.num_rows
        self.index = -1
        self.table = None

    def chunk(self, chunk: sqlite3.Row) -> bytes:
        index = bisect_right(self.starts, chunk["first"]) - 1
        if index < 0:
            raise JournalError("Missing archive group")
        if index != self.index:
            self.table = self.file.read_row_group(index, use_threads=False)
            if self.pooled:
                pool = self.table["view_pool_v1"]
                if pool.null_count != len(pool) - 1 or not pool[0].is_valid:
                    raise JournalError("Missing or duplicated archive view pool")
                payload = pool[0].as_py()
                self.views = payload.split(b"\n") if payload else []
                self.table = self.table.drop(["view_pool_v1"])
            self.index = index
        offset = chunk["first"] - self.starts[index]
        count = chunk["last"] - chunk["first"] + 1
        if offset + count > self.table.num_rows:
            raise JournalError("Commit straddles archive group")
        buf = bytearray()
        for row in self.table.slice(offset, count).to_pylist():
            if row.pop("version") != VERSION:
                raise JournalError("Unsupported archive schema")
            if self.pooled:
                row["body"] = unpack(row.pop("packed_body_v1"), row["recv_ns"], self.views)
            capture, seq, kind, body = (
                row.pop("capture_id"),
                row.pop("seq"),
                row.pop("kind"),
                row.pop("body"),
            )
            buf.extend(_frame(Event(capture, seq, Stamp(**row), Kind(kind), body)))
        return bytes(buf)


@contextlib.contextmanager
def open_archive(root: Path, chunk: sqlite3.Row):
    if not chunk["archived"]:
        raise JournalError("Segment has no verified archive")
    with pq.ParquetFile(_archive(root, chunk["segment"])) as file:
        yield _Archive(file, chunk["segment"], chunk["segment_last"])


def _verify(path: Path, chunks: list[sqlite3.Row], capture: str) -> None:
    with pq.ParquetFile(path) as file:
        reader = _Archive(file, chunks[0]["first"], chunks[-1]["last"])
        for chunk in chunks:
            for _ in _decode(chunk, reader.chunk(chunk), capture):
                pass


def _write_group(writer, rows, pooled):
    if pooled:
        views = {}
        for row in rows:
            row["packed_body_v1"] = pack(row.pop("body"), row["recv_ns"], views)
        rows[0]["view_pool_v1"] = b"\n".join(views)
    table = pa.Table.from_pylist(rows, schema=_DECISIONS if pooled else SCHEMA)
    writer.write_table(table, row_group_size=len(rows))


def _write(
    path: Path, root: Path, chunks: list[sqlite3.Row], capture: str, *, pooled=False
) -> None:
    # Repeated strings use dictionaries. Delta encoding makes monotone counters
    # and nanosecond clocks cheap without quantizing a single timestamp.
    integer_cols = ("seq", "counter", "generation", "recv_ns", "available_ns", "exchange_ms")
    schema = _DECISIONS if pooled else SCHEMA
    with pq.ParquetWriter(
        path,
        schema,
        compression="zstd",
        # Reserve the slower codec for the actual payload, off the ingest path.
        compression_level={
            name: (16 if name == "body" else 15 if name.endswith("_v1") else 9)
            for name in schema.names
        },
        write_statistics=["seq"],
        use_dictionary=["kind", "source", "capture_id"],
        column_encoding={k: "DELTA_BINARY_PACKED" for k in integer_cols},
        data_page_size=_GROUP_BYTES,
    ) as writer:
        rows = []
        size = 0
        for chunk in chunks:
            raw = _chunk_bytes(root, chunk)
            count = chunk["last"] - chunk["first"] + 1
            if rows and (size + len(raw) > _GROUP_BYTES or len(rows) + count > _GROUP_ROWS):
                _write_group(writer, rows, pooled)
                rows.clear()
                size = 0
            rows.extend(ev.row() for ev in _decode(chunk, raw, capture))
            size += len(raw)
        if rows:
            _write_group(writer, rows, pooled)


def archive_closed(root: Path) -> int:
    """Idempotent. An active segment stays local until rotation or a clean seal."""
    root = Path(root)
    (root / "archive").mkdir(exist_ok=True)
    _sync_dir(root)
    with contextlib.closing(_db(root)) as db:
        info = _info(db, root)
        end = info["high"] - int(info["status"] == "open")
        segments = db.execute(
            "SELECT * FROM segments WHERE last<=? AND NOT archived ORDER BY first", (end,)
        ).fetchall()
        if not segments:
            return 0
        (start,) = _read(db, root, info["id"], 0, 1)
        pooled = (
            start.kind == Kind.CONNECTION and start.data.get("capture_profile") == "decisions-v1"
        )
        for seg in segments:
            first = seg["first"]
            chunks = db.execute(
                "SELECT c.*,0 AS retired FROM chunks c WHERE segment=? ORDER BY first", (first,)
            ).fetchall()
            final = _archive(root, first)
            with tempfile.NamedTemporaryFile(dir=final.parent, delete=False) as tmp:
                path = Path(tmp.name)
            try:
                expected = first
                for chunk in chunks:
                    if chunk["first"] != expected:
                        raise JournalError("Missing archive sequence")
                    expected = chunk["last"] + 1
                if expected != seg["last"] + 1:
                    raise JournalError("Missing archive tail")
                _write(path, root, chunks, info["id"], pooled=pooled)
                with path.open("rb") as f:
                    os.fsync(f.fileno())
                _verify(path, chunks, info["id"])
                os.replace(path, final)
                _sync_dir(final.parent)
                with db:
                    db.execute("UPDATE segments SET archived=1 WHERE first=?", (first,))
            finally:
                path.unlink(missing_ok=True)
        return len(segments)


def retire(root: Path, first: int) -> None:
    """Explicit opt-in only. Keep hot files until every registered consumer has acknowledged."""
    root = Path(root)
    with contextlib.closing(_db(root)) as db:
        info = _info(db, root)
        seg = db.execute("SELECT * FROM segments WHERE first=?", (first,)).fetchone()
        if not seg or not seg["archived"]:
            raise JournalError("Archive must be verified first")
        if not seg["retired"]:
            for _ in _read(db, root, info["id"], first - 1, seg["last"], archive=True):
                pass
            with db:
                db.execute("BEGIN IMMEDIATE")
                lowest = db.execute("SELECT min(ack) FROM consumers").fetchone()[0]
                if lowest is None or lowest < seg["last"]:
                    raise JournalError("Register consumers and wait for lagging checkpoints")
                db.execute("UPDATE segments SET retired=1 WHERE first=?", (first,))
        _path(root, first).unlink(missing_ok=True)
        _sync_dir(root)
