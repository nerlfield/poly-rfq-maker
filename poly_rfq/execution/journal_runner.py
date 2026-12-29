"""Fault-isolated v2 research desk. Only the experiment directory is written.

An experiment owns its offset: immutable Parquet is a fallback for retired journal
segments, so a paused desk does not pin the recorder's temporary storage.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import sqlite3
import time
import zlib
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

from poly_rfq.execution.journal_desk import HEALTH, JournalDesk
from poly_rfq.execution.s0 import S0, paper_spec
from poly_rfq.storage import journal
from poly_rfq.storage.journal_events import encode

SCHEMA = 1


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _strategy_code():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for pattern in (
        "config.py",
        "types.py",
        "fixed_point.py",
        "pricing/*.py",
        "execution/s0.py",
        "execution/paper_desk.py",
        "execution/journal_desk.py",
        "backtest/desk_analysis.py",
        "backtest/desk_replay.py",
        "backtest/empirical_copula.py",
    ):
        for path in sorted(root.glob(pattern)):
            digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def _publish(path: Path, data: dict):
    # Derived files are never used for recovery. Recreate them from SQLite on restart.
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(data) + b"\n")
    os.replace(tmp, path)


@contextmanager
def experiment(root: Path, output: Path, spec: S0):
    """One writer. Configuration, source and code are immutable even across restarts."""
    root = root.resolve(strict=True)
    output = output.resolve()
    if output == root or root in output.parents or output in root.parents:
        raise ValueError("Experiment must be outside the journal and its parents")
    info = journal.status(root)
    if not info["high"]:
        raise ValueError("Waiting for a committed journal header; retry when capture is ready")
    first = list(journal.read(root, through=1, readonly=True))[0]
    engine = JournalDesk(info["id"], spec)
    engine.apply_event(first)  # reject incompatible sources before creating any files
    manifest = dict(
        schema=SCHEMA,
        strategy=spec.paper_name,
        capture_id=info["id"],
        header_sha256=_sha(first.wire()),
        strategy_code_sha256=_strategy_code(),
        strategy_settings=asdict(spec),
        pricing=asdict(engine.pricing),
        health_policy=HEALTH,
        feed=first.data,
    )
    profile = encode(manifest)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (output / "paper.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another desk owns this experiment") from exc
        path = output / "paper.sqlite"
        new = not path.exists()
        if new and any(x.name != "paper.lock" for x in output.iterdir()):
            raise ValueError("Use a new experiment directory, not a legacy portfolio")
        with closing(sqlite3.connect(path, timeout=5)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            if not db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchone():
                if (output / "manifest.json").exists():
                    raise ValueError("Existing portfolio lost its ledger")
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute(
                        "CREATE TABLE checkpoint (id INTEGER PRIMARY KEY CHECK(id=1), manifest BLOB, seq INTEGER, digest TEXT, state BLOB)"
                    )
                    db.execute(
                        "CREATE TABLE batches (last INTEGER PRIMARY KEY, first INTEGER UNIQUE, phase TEXT, trace TEXT, digest TEXT, records BLOB)"
                    )
                    state = encode(engine.snapshot())
                    db.execute(
                        "INSERT INTO checkpoint VALUES(1,?,?,?,?)",
                        (profile, 1, _sha(state), zlib.compress(state, 1)),
                    )
            else:
                row = db.execute(
                    "SELECT manifest,seq,digest,state FROM checkpoint WHERE id=1"
                ).fetchone()
                if not row or row[0] != profile:
                    raise ValueError(
                        "New capture, settings, code or schema: start a new experiment"
                    )
                _, seq, digest, blob = row
                state = zlib.decompress(blob)
                if _sha(state) != digest or not 1 <= seq <= info["high"]:
                    raise ValueError("Damaged checkpoint or capture rollback")
                engine = JournalDesk(info["id"], spec)
                engine.restore(json.loads(state))
                last = db.execute(
                    "SELECT last,trace FROM batches ORDER BY last DESC LIMIT 1"
                ).fetchone()
                if (
                    engine.seq != seq
                    or encode(engine.snapshot()) != state
                    or (last or (1, "00" * 32)) != (seq, engine.trace)
                ):
                    raise ValueError("Unreproducible checkpoint or mismatched decision log")
            _publish(output / "manifest.json", manifest)
            yield db, engine


def _commit(db, engine, first, phase, records):
    raw = encode(records)
    blob = zlib.compress(raw, 1)
    state = encode(engine.snapshot())
    packed = zlib.compress(state, 1)
    with db:
        db.execute(
            "INSERT INTO batches VALUES(?,?,?,?,?,?)",
            (engine.seq, first, phase, engine.trace, _sha(raw), blob),
        )
        if (
            db.execute(
                "UPDATE checkpoint SET seq=?,digest=?,state=? WHERE id=1 AND seq=?",
                (engine.seq, _sha(state), packed, first - 1),
            ).rowcount
            != 1
        ):
            raise ValueError("Concurrent checkpoint change")


def records(output: Path):
    """Stream durable decision, expiration, fill, gap and settlement rows with delivery tags."""
    uri = (output / "paper.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        expected, trace = 1, "00" * 32
        for end, start, phase, want, digest, blob in db.execute(
            "SELECT * FROM batches ORDER BY last"
        ):
            raw = zlib.decompress(blob)
            if _sha(raw) != digest or start != expected + 1 or end < start:
                raise ValueError("Damaged or missing paper batch")
            prev = start - 1
            for r in json.loads(raw):
                if not prev < r["seq"] <= end:
                    raise ValueError("Decision sequence mismatch")
                prev = r["seq"]
                trace = _sha(bytes.fromhex(trace) + encode(r))
                yield phase, r
            if trace != want:
                raise ValueError("Decision fingerprint mismatch")
            expected = end
        if db.execute("SELECT seq FROM checkpoint").fetchone() != (expected,):
            raise ValueError("Paper log ends before checkpoint")


def run(
    root: Path,
    output: Path,
    *,
    through: int | None = None,
    follow: bool = False,
    duration_s: float = 0,
    batch_size: int = 4096,
    sizing: str | None = None,
    stop: Callable[[], bool] = lambda: False,
):
    """Follow one capture or replay a fixed prefix. Wall time affects delivery labels only."""
    if (
        not 0 < batch_size <= 16384
        or not 0 <= duration_s < float("inf")
        or (follow and through is not None)
    ):
        raise ValueError("Choose a bounded replay or follow a single capture")
    root = root.resolve(strict=True)  # pin even if the recorder switches the 'current' symlink
    output = output.resolve()
    started = time.monotonic()
    last_publish = -float("inf")
    with experiment(root, output, paper_spec(sizing)) as (db, engine):
        info = journal.status(root)
        initial = info["high"]
        target = None if follow else (through if through is not None else initial)
        if target is not None and not engine.seq <= target <= initial:
            raise ValueError("Cutoff behind checkpoint or beyond journal")
        phase = "catchup" if follow else "replay"

        def publish(status):
            _publish(
                output / "status.json",
                dict(
                    capture_id=engine.capture_id,
                    strategy=engine.desk.name,
                    mode=phase,
                    status=status,
                    updated_ns=time.time_ns(),
                    last_sequence=engine.seq,
                    committed=info["high"],
                    lag_events=info["high"] - engine.seq,
                    lag_seconds=max(0, (time.time_ns() - engine.now) / 1e9),
                    pending=len(engine.desk.pending),
                    pending_collateral=engine.desk.pend_coll,
                    executed_collateral=engine.desk.exec_locked,
                    open_positions=len(engine.desk.open_fills),
                    cash=engine.desk.cash,
                    realized_pnl=engine.desk.realized_pnl,
                    counts=engine.desk.counts,
                    trace=engine.trace,
                ),
            )

        try:
            while True:
                info = journal.status(root)
                if info["id"] != engine.capture_id or info["high"] < engine.seq:
                    raise ValueError("Replaced capture or watermark regression")
                end = min(engine.seq + batch_size, info["high"] if target is None else target)
                if stop() or (duration_s and time.monotonic() - started >= duration_s):
                    result = "stopped"
                    break
                if end == engine.seq:
                    if target is not None or info["status"] == "sealed":
                        result = "complete"
                        break
                    if time.monotonic() - last_publish > 2:
                        publish("waiting")
                        last_publish = time.monotonic()
                    time.sleep(0.1)
                    continue
                first = engine.seq + 1
                rows = []
                if follow:
                    if first <= initial:
                        end = min(initial, end)
                    phase = "catchup"
                for event in journal.read(root, after=engine.seq, through=end, readonly=True):
                    if (
                        follow
                        and event.seq == first
                        and first > initial
                        and end == info["high"]
                        and info["status"] == "open"
                        and 0 <= time.time_ns() - event.stamp.recv_ns < 1_000_000_000
                    ):
                        phase = "forward"
                    row = engine.apply_event(event)
                    if row is not None:
                        rows.append(row)
                if engine.seq != end or journal.status(root)["id"] != engine.capture_id:
                    raise ValueError("Incomplete or changed journal delivery")
                _commit(db, engine, first, phase, rows)
                if time.monotonic() - last_publish >= 2:
                    publish("running")
                    last_publish = time.monotonic()
            report = engine.report()
            _publish(output / "report.json", report)
            publish(result)
            return report
        except Exception as exc:
            # Never publish speculative offsets or report an incomplete journal as complete.
            seq = db.execute("SELECT seq FROM checkpoint").fetchone()[0]
            _publish(
                output / "status.json",
                dict(
                    status="failed",
                    last_sequence=seq,
                    error=type(exc).__name__,
                    updated_ns=time.time_ns(),
                ),
            )
            raise


def launch(root, output, *, once, through, duration_s):
    stopped = False

    def request_stop(*_):
        nonlocal stopped
        stopped = True

    signals = (signal.SIGTERM, signal.SIGINT)
    old = {sig: signal.signal(sig, request_stop) for sig in signals}
    try:
        report = run(
            root,
            output,
            through=through,
            follow=not once and through is None,
            duration_s=duration_s,
            stop=lambda: stopped,
        )
        print(json.dumps({k: report[k] for k in ("capture_id", "through_seq", "trace", "raw")}))
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)
