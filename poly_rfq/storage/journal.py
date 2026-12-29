"""Local single-writer journal. A capture is a new directory, never a resumed socket.

Ordering: one producer calls offer(); one worker sequences, checksums and syncs
batches. A FULL-sync SQLite commit is the only publication point. The binary
segments are append-only. Readers never infer completeness from file length.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import logging
import os
import queue
import sqlite3
import struct
import threading
import time
import uuid
import zlib
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa

from poly_rfq.storage.journal_events import VERSION, Event, Kind, Packet, encode

log = logging.getLogger(__name__)
_LEN = struct.Struct(">I")
_SCHEMA = """
CREATE TABLE capture(version INTEGER, id TEXT, high INTEGER, status TEXT, error TEXT);
CREATE TABLE segments(first INTEGER PRIMARY KEY, last INTEGER, size INTEGER,
                      archived INTEGER DEFAULT 0, retired INTEGER DEFAULT 0);
CREATE TABLE chunks(first INTEGER PRIMARY KEY, last INTEGER UNIQUE, segment INTEGER,
                    pos INTEGER, size INTEGER, sha BLOB);
CREATE INDEX by_segment ON chunks(segment,first);
CREATE TABLE consumers(name TEXT PRIMARY KEY, profile TEXT, ack INTEGER, state BLOB);
"""


class JournalError(RuntimeError):
    """Continuity or durability cannot be guaranteed; stop trading on this capture."""


class Busy(JournalError):
    pass


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _db(root: Path, *, readonly: bool = False) -> sqlite3.Connection:
    db = sqlite3.connect(
        (root / "index.sqlite").absolute().as_uri() + ("?mode=ro" if readonly else "?mode=rw"),
        uri=True,
        timeout=5,
    )
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA synchronous=FULL")
    return db


def _lock(root: Path, mode: int = fcntl.LOCK_EX):
    handle = (root / "writer.lock").open("rb" if mode == fcntl.LOCK_SH else "a+b")
    try:
        fcntl.flock(handle, mode | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise Busy("Capture already has an active writer") from exc
    return handle


def _info(db: sqlite3.Connection, root: Path, *, audit: bool = False) -> sqlite3.Row | dict:
    row = db.execute("SELECT * FROM capture").fetchone()
    if not row or row["version"] != VERSION:
        raise JournalError("Unknown journal schema")
    if row["status"] == "open":
        # A dead writer cannot set an error flag. Also works on ENOSPC.
        try:
            handle = _lock(root, fcntl.LOCK_SH)
        except Busy:
            pass
        else:
            handle.close()
            row = db.execute("SELECT * FROM capture").fetchone()
            if row["status"] == "open":
                if audit:
                    return {**dict(row), "status": "unclean", "error": "Unknown gap; run recovery"}
                raise JournalError("Unclean capture, unknown gap; run recovery")
    if not audit and row["status"] not in ("open", "sealed"):
        raise JournalError("Incomplete capture: " + row["error"])
    return row


def _path(root: Path, first: int) -> Path:
    return root / f"{first:020d}.seg"


def _frame(event: Event) -> bytes:
    raw = event.wire()
    return _LEN.pack(len(raw)) + raw


# The first four bytes of an uncompressed commit are a bounded frame length;
# a leading 0xff is impossible for a valid legacy frame. CRC protects the packed
# bytes; the existing SHA-256 always checks the decompressed event sequence.
_PACKED = struct.Struct(">4sII")
_MAGIC = b"\xffZJ1"
_MAX_EXPANDED = 16 << 20


def _pack(raw: bytes, codec: pa.Codec) -> bytes:
    if len(raw) < 512 or len(raw) > _MAX_EXPANDED:
        return raw
    data = codec.compress(raw, asbytes=True)
    if len(data) + _PACKED.size >= len(raw):
        return raw
    return _PACKED.pack(_MAGIC, len(raw), zlib.crc32(data)) + data


def _unpack(payload: bytes, chunk: sqlite3.Row) -> bytes:
    if len(payload) != chunk["size"]:
        raise JournalError("Committed segment truncated")
    if not payload.startswith(_MAGIC):
        return payload
    _, size, crc = _PACKED.unpack_from(payload)
    data = payload[_PACKED.size :]
    if not 0 < size <= _MAX_EXPANDED or crc != zlib.crc32(data):
        raise JournalError("Damaged compressed journal block")
    return pa.decompress(data, decompressed_size=size, codec="zstd", asbytes=True)


def _decode(chunk: sqlite3.Row, raw: bytes, capture: str) -> Iterator[Event]:
    if hashlib.sha256(raw).digest() != chunk["sha"]:
        raise JournalError(f"Committed chunk {chunk['first']} truncated or corrupt")
    pos = 0
    for seq in range(chunk["first"], chunk["last"] + 1):
        size = _LEN.unpack_from(raw, pos)[0]
        pos += _LEN.size
        ev = Event.from_wire(raw[pos : pos + size])
        if ev.seq != seq or ev.capture_id != capture:
            raise JournalError("Sequence or capture mismatch")
        pos += size
        yield ev
    if pos != len(raw):
        raise JournalError("Chunk record count mismatch")


def _fail(db: sqlite3.Connection, reason: str) -> None:
    db.rollback()
    with db:
        db.execute(
            "UPDATE capture SET status='incomplete', error=? WHERE status!='incomplete'", (reason,)
        )


class _Appender:
    """Worker-only; segment size is a soft limit (a commit is never split)."""

    def __init__(
        self,
        root: Path,
        capture: str,
        db: sqlite3.Connection,
        segment_bytes: int,
        segment_seconds: float = 0,
    ):
        self.root, self.capture, self.db = root, capture, db
        self.segment_bytes = segment_bytes
        self.high = self.first = self.size = 0
        self.sources: dict[str, tuple[int, int]] = {}
        self.stream = None
        self.segment_seconds = segment_seconds
        self.rotates_at = 0.0
        self.codec = pa.Codec("zstd", compression_level=1)
        # Writers never reopen a capture. Only this live connection needs the
        # exact ID lookup. The actual duplicate events remain durable forever.
        db.execute("PRAGMA temp_store=FILE")
        db.execute(
            "CREATE TEMP TABLE seen(kind TEXT, identity TEXT, seq INTEGER, "
            "PRIMARY KEY(kind,identity)) WITHOUT ROWID"
        )

    def _sequence(self, packet: Packet, seq: int) -> Event:
        s, kind, body = packet.stamp, packet.kind, packet.body
        prev_gen, prev_counter = self.sources.get(s.source, (s.generation, 0))
        expected = prev_counter + 1 if s.generation == prev_gen else 1
        if s.generation < prev_gen or s.counter != expected:
            raise JournalError(f"Source sequence gap or regression before global sequence {seq}")
        self.sources[s.source] = (s.generation, s.counter)
        if packet.identity:
            inserted = self.db.execute(
                "INSERT OR IGNORE INTO seen VALUES(?,?,?)", (kind.value, packet.identity, seq)
            ).rowcount
            if not inserted:
                original = self.db.execute(
                    "SELECT seq FROM seen WHERE kind=? AND identity=?",
                    (kind.value, packet.identity),
                ).fetchone()[0]
                body = encode(dict(original_seq=original, kind=kind.value, rfq_id=packet.identity))
                kind = Kind.DUPLICATE
        return Event(self.capture, seq, s, kind, body)

    def commit(self, packets: list[Packet]) -> int:
        start = self.high + 1
        self.db.execute("BEGIN IMMEDIATE")
        with self.db:
            if self.db.execute("SELECT status FROM capture").fetchone()[0] != "open":
                raise JournalError("Capture invalidated by another process")
            raw = b"".join(
                _frame(self._sequence(packet, i)) for i, packet in enumerate(packets, start)
            )
            block = _pack(raw, self.codec)
            if (
                not self.stream
                or self.size + len(block) > self.segment_bytes
                or (self.segment_seconds and time.monotonic() >= self.rotates_at)
            ):
                self.rotates_at = time.monotonic() + self.segment_seconds
                self.close()
                self.stream = _path(self.root, start).open("xb")
                self.first, self.size = start, 0
                _sync_dir(self.root)
            self.stream.write(block)
            self.stream.flush()
            os.fsync(self.stream.fileno())
            last = self.high + len(packets)
            self.db.execute(
                "INSERT INTO chunks VALUES(?,?,?,?,?,?)",
                (start, last, self.first, self.size, len(block), hashlib.sha256(raw).digest()),
            )
            self.db.execute(
                "INSERT INTO segments(first,last,size) VALUES(?,?,?) "
                "ON CONFLICT(first) DO UPDATE SET last=excluded.last,size=excluded.size",
                (self.first, last, self.size + len(block)),
            )
            self.db.execute("UPDATE capture SET high=?", (last,))
        self.size += len(block)
        self.high = last
        return last

    def close(self):
        if self.stream:
            self.stream.close()


class JournalWriter:
    """Bounded single-producer FIFO. The return of offer is NOT a durability ack."""

    def __init__(
        self,
        path: Path,
        *,
        capacity: int = 8192,
        segment_bytes: int = 16 << 20,
        segment_seconds: float = 0,
        batch_size: int = 256,
        batch_ms: float = 5.0,
        queue_bytes: int = 64 << 20,
    ):
        if (
            not 0 <= segment_seconds < float("inf")
            or min(capacity, segment_bytes, batch_size, queue_bytes) < 1
            or not 0 < batch_ms <= 1000
        ):
            raise ValueError("Invalid journal limits")
        self.root = Path(path)
        self.capture_id = uuid.uuid4().hex
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        with (
            _lock(self.root),
            contextlib.closing(sqlite3.connect(self.root / "index.sqlite")) as db,
        ):
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.executescript(_SCHEMA)
            with db:
                db.execute(
                    "INSERT INTO capture VALUES(?,?,0,'open','')", (VERSION, self.capture_id)
                )
            _sync_dir(self.root)
            _sync_dir(self.root.parent)
        self._q: queue.Queue[Packet] = queue.Queue(capacity)
        self._batch_size = batch_size
        self._interval = batch_ms / 1000
        self._segment_bytes = segment_bytes
        self._segment_seconds = segment_seconds
        self._queue_bytes = queue_bytes
        self._dedup_bytes = 0
        self._pending_bytes = 0
        self._submitted = self._high = 0
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error: Exception | None = None
        self._worker = threading.Thread(target=self._run, name="rfq-journal", daemon=True)
        self._worker.start()
        self._ready.wait()
        self._check()

    def __enter__(self):
        return self

    def __exit__(self, typ, exc, tb):
        if exc is not None:
            self.abort("Producer stopped unexpectedly")
            self._worker.join()
        else:
            self.close()

    def _check(self):
        if self._error:
            raise JournalError("Journal stopped: " + str(self._error)) from self._error

    def abort(self, reason: str) -> None:
        with self._condition:
            if not self._error:
                self._error = JournalError(reason)
                log.error("Capture %s incomplete: %s", self.capture_id, reason)
            self._stop.set()
            self._condition.notify_all()

    def offer(self, packet: Packet) -> int:
        """No file IO or capacity waits. On overflow abandon the capture; never skip ahead."""
        with self._condition:
            self._check()
            if self._stop.is_set():
                raise JournalError("Writer closed")
            try:
                if self._pending_bytes + len(packet.body) > self._queue_bytes:
                    raise queue.Full
                self._q.put_nowait(packet)
            except queue.Full as exc:
                self.abort("Ingress overflow; unknown loss after committed prefix")
                raise JournalError("Ingress overflow") from exc
            self._pending_bytes += len(packet.body)
            self._submitted += 1
            return self._submitted

    def metrics(self) -> dict[str, int]:
        with self._condition:
            self._check()
            return {
                "submitted": self._submitted,
                "committed": self._high,
                "pending_events": self._submitted - self._high,
                "pending_bytes": self._pending_bytes,
                "dedup_bytes": self._dedup_bytes,
            }

    def flush(self, timeout: float = 30) -> int:
        with self._condition:
            target = self._submitted
            if not self._condition.wait_for(lambda: self._error or self._high >= target, timeout):
                raise TimeoutError("Journal commit timeout")
            self._check()
            return self._high

    def close(self) -> None:
        with self._condition:
            self._stop.set()
        self._worker.join()
        self._check()

    def _pump(self, db: sqlite3.Connection) -> None:
        appender = _Appender(
            self.root, self.capture_id, db, self._segment_bytes, self._segment_seconds
        )
        temp_page_size = db.execute("PRAGMA temp.page_size").fetchone()[0]
        try:
            while not self._stop.is_set() or not self._q.empty():
                self._check()
                try:
                    batch = [self._q.get(timeout=0.05)]
                except queue.Empty:
                    continue
                until = time.monotonic() + self._interval
                while len(batch) < self._batch_size:
                    wait = 0 if self._stop.is_set() else until - time.monotonic()
                    if wait < 0:
                        break
                    try:
                        batch.append(self._q.get(timeout=wait))
                    except queue.Empty:
                        break
                self._check()
                high = appender.commit(batch)
                dedup_bytes = db.execute("PRAGMA temp.page_count").fetchone()[0] * temp_page_size
                with self._condition:
                    self._dedup_bytes = dedup_bytes
                    self._high = high
                    self._pending_bytes -= sum(len(p.body) for p in batch)
                    self._condition.notify_all()
            self._check()
        finally:
            appender.close()

    def _run(self) -> None:
        try:
            with _lock(self.root), contextlib.closing(_db(self.root)) as db:
                self._ready.set()
                try:
                    self._pump(db)
                    with db:
                        db.execute("UPDATE capture SET status='sealed' WHERE status='open'")
                except Exception as exc:
                    self.abort(str(exc))
                    _fail(db, str(exc))
        except Exception as exc:
            self.abort(str(exc))
        finally:
            self._ready.set()


def status(root: Path, *, audit: bool = False) -> dict:
    """Snapshot of durable watermarks. Audit mode never permits delivery or checkpointing."""
    with contextlib.closing(_db(root, readonly=True)) as db:
        capture = dict(_info(db, root, audit=audit))
        counts = db.execute(
            "SELECT count(*),coalesce(sum(size*(1-retired)),0),coalesce(sum(archived),0) FROM segments"
        ).fetchone()
        capture["segments"], capture["hot_bytes"], capture["archived_segments"] = counts
        capture["consumers"] = {
            name: ack for name, ack in db.execute("SELECT name,ack FROM consumers")
        }
        return capture


def _chunk_bytes(root: Path, chunk: sqlite3.Row) -> bytes:
    if not chunk["retired"]:
        try:
            with _path(root, chunk["segment"]).open("rb") as f:
                f.seek(chunk["pos"])
                return _unpack(f.read(chunk["size"]), chunk)
        except FileNotFoundError as exc:
            # A concurrent retirement may have just switched to verified Parquet.
            with contextlib.closing(_db(root, readonly=True)) as db:
                row = db.execute(
                    "SELECT retired FROM segments WHERE first=?", (chunk["segment"],)
                ).fetchone()
                if row is None or not row[0]:
                    raise JournalError(f"Missing segment {chunk['segment']}") from exc
    from poly_rfq.storage.journal_archive import open_archive

    with open_archive(root, chunk) as file:
        return file.chunk(chunk)


def _read(
    db: sqlite3.Connection,
    root: Path,
    capture: str,
    after: int,
    end: int,
    archive: bool = False,
    *,
    readonly: bool = False,
) -> Iterator[Event]:
    if after < 0 or end < after:
        raise ValueError("Invalid sequence interval")
    try:
        with contextlib.ExitStack() as opened:
            yield from _verified_events(db, root, capture, after, end, archive, opened)
    except (JournalError, ValueError, OSError, struct.error) as exc:
        # Missing optional Parquet does not invalidate an intact local segment.
        # Missing/corrupt primary storage (including retired segments) does.
        if not archive and not readonly:
            log.error("Invalid journal %s: %s", capture, exc)
            with contextlib.closing(_db(root)) as marker:
                _fail(marker, str(exc))
        raise


def _verified_events(
    db: sqlite3.Connection,
    root: Path,
    capture: str,
    after: int,
    end: int,
    archive: bool,
    opened: contextlib.ExitStack,
) -> Iterator[Event]:
    if end == after:
        return
    rows = db.execute(
        "SELECT c.*,s.retired,s.archived,s.last AS segment_last,s.size AS segment_size "
        "FROM chunks c JOIN segments s ON c.segment=s.first "
        "WHERE c.last>? AND c.first<=? ORDER BY c.last",
        (after, end),
    )
    expected = after + 1
    active_segment = None
    for chunk in rows:
        if not chunk["first"] <= expected <= chunk["last"] or (
            expected > after + 1 and chunk["first"] != expected
        ):
            raise JournalError(f"Missing or overlapping sequence {expected}")
        if (
            chunk["pos"] + chunk["size"] > chunk["segment_size"]
            or chunk["last"] > chunk["segment_last"]
        ):
            raise JournalError("Invalid segment boundaries")
        if archive or chunk["retired"]:
            from poly_rfq.storage.journal_archive import open_archive

            if active_segment != chunk["segment"]:
                opened.close()
                file = opened.enter_context(open_archive(root, chunk))
                active_segment = chunk["segment"]
            raw = file.chunk(chunk)
        else:
            raw = _chunk_bytes(root, chunk)
        for event in _decode(chunk, raw, capture):
            if after < event.seq <= end:
                expected = event.seq + 1
                yield event
    if expected != end + 1:
        raise JournalError(f"Missing sequence {expected}")


def read(
    root: Path,
    *,
    after: int = 0,
    through: int | None = None,
    archive: bool = False,
    audit: bool = False,
    readonly: bool = False,
) -> Iterator[Event]:
    """Ordered prefix as of first iteration. `audit` is only for inspecting damaged captures."""
    with contextlib.closing(_db(root, readonly=readonly)) as db:
        info = _info(db, root, audit=audit)
        end = info["high"] if through is None else through
        if end > info["high"]:
            raise JournalError("Cannot read beyond the committed watermark")
        yield from _read(db, root, info["id"], after, end, archive, readonly=readonly)


class Consumer:
    """One outstanding delivery. State and offset advance in a single CAS transaction.

    After a crash the last unacknowledged delivery repeats. External effects must
    be idempotent under (capture_id, seq); a checkpoint is not a venue order ack.
    """

    def __init__(self, root: Path, name: str, profile: str):
        if not name or not profile:
            raise ValueError("A consumer name and profile fingerprint are required")
        self.root, self.name, self.profile = Path(root), name, profile
        self._delivered = None
        with contextlib.closing(_db(self.root)) as db:
            info = _info(db, self.root)
            self.capture_id = info["id"]
            with db:
                db.execute("INSERT OR IGNORE INTO consumers VALUES(?,?,0,?)", (name, profile, b""))
            row = db.execute("SELECT * FROM consumers WHERE name=?", (name,)).fetchone()
            if row["profile"] != profile:
                raise JournalError("Profile mismatch: start a separate consumer")
            self.offset, self.state = row["ack"], row["state"]

    def poll(self, limit: int = 1024) -> list[Event]:
        if limit <= 0:
            raise ValueError("Positive poll limit required")
        if self._delivered is not None:
            raise JournalError("Checkpoint outstanding delivery before polling again")
        with contextlib.closing(_db(self.root)) as db:
            info = _info(db, self.root)
            if self.capture_id != info["id"] or self.offset > info["high"]:
                raise JournalError("Capture or watermark changed")
            end = min(info["high"], self.offset + limit)
            events = list(_read(db, self.root, self.capture_id, self.offset, end))
            if events:
                # Another reader may have reported damage while we decoded a batch.
                _info(db, self.root)
                self._delivered = end
            return events

    def checkpoint(self, state: bytes) -> None:
        if self._delivered is None or not isinstance(state, bytes):
            raise JournalError("Checkpoint needs a delivery and immutable state")
        with contextlib.closing(_db(self.root)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            info = _info(db, self.root)
            if info["id"] != self.capture_id or self._delivered > info["high"]:
                raise JournalError("Invalid checkpoint capture or sequence")
            saved = db.execute(
                "UPDATE consumers SET ack=?,state=? WHERE name=? AND profile=? AND ack=?",
                (self._delivered, state, self.name, self.profile, self.offset),
            ).rowcount
            if saved != 1:
                raise JournalError("Another process advanced this checkpoint; reload state")
        self.offset, self.state = self._delivered, state
        self._delivered = None


def recover(root: Path) -> dict:
    """Offline repair. Discard ONLY uncommitted tails. A dead writer leaves an unknown gap.

    Never append to this capture or lower a watermark. A committed hole is fatal.
    """
    with _lock(root), contextlib.closing(_db(root)) as db:
        row = _info(db, root, audit=True)
        if row["status"] in ("open", "unclean"):
            _fail(db, "Unclean shutdown: unknown gap after last committed sequence")
        try:
            for _ in _read(db, root, row["id"], 0, row["high"]):
                pass
            sizes = {
                seg["first"]: seg["size"]
                for seg in db.execute("SELECT * FROM segments WHERE NOT retired")
            }
            discarded = 0
            for path in root.glob("*.seg"):
                first = int(path.stem)
                if first not in sizes and first <= row["high"]:
                    continue  # A crash after retirement can leave a redundant, verified copy.
                size = sizes.get(first, 0)
                extra = path.stat().st_size - size
                if extra < 0:
                    raise JournalError("Short committed segment")
                if extra:
                    if row["status"] == "sealed":
                        raise JournalError("Unexpected bytes after clean seal")
                    with path.open("r+b") as f:
                        f.truncate(size)
                        os.fsync(f.fileno())
                    discarded += extra
                if not size:
                    path.unlink()
            _sync_dir(root)
        except Exception as exc:
            _fail(db, str(exc))
            raise
        return {**dict(_info(db, root, audit=True)), "discarded_bytes": discarded}
