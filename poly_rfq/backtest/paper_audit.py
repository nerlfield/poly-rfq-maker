"""Read-only inspection of a committed, append-only S0-H60 experiment."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import zlib
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from poly_rfq.execution.journal_desk import HEALTH, NAME, JournalDesk
from poly_rfq.execution.journal_runner import SCHEMA, _strategy_code
from poly_rfq.execution.s0 import S0
from poly_rfq.storage.journal_events import encode


def readonly(path: Path):
    return sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=5)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checkpoint(ledger: Path, *, sizing: str | None = None):
    # Close the read transaction before decompression, let writers recycle the WAL.
    with closing(readonly(ledger / "paper.sqlite")) as db:
        db.execute("BEGIN")
        manifest, seq, digest, blob = db.execute(
            "SELECT manifest,seq,digest,state FROM checkpoint WHERE id=1"
        ).fetchone()
        last = db.execute("SELECT last,trace FROM batches ORDER BY last DESC LIMIT 1").fetchone()
    # Audit releases may overlay the original pinned control (pre-sizing code).
    # Never take an expected strategy or cap from the ledger being verified.
    if sizing is None:
        spec, name = S0.load(), NAME
    else:
        from poly_rfq.execution.s0 import paper_spec

        spec = paper_spec(sizing)
        name = spec.paper_name
    m = json.loads(manifest)
    require(m == json.loads((ledger / "manifest.json").read_bytes()), "Changed manifest")
    require(
        m["schema"] == SCHEMA
        and m["strategy"] == name
        and m["health_policy"] == HEALTH
        and m["strategy_settings"] == asdict(spec)
        and m["pricing"] == asdict(spec.pricing())
        and m["strategy_code_sha256"] == _strategy_code(),
        "Wrong paper build or strategy",
    )
    state = zlib.decompress(blob)
    require(hashlib.sha256(state).hexdigest() == digest, "Damaged checkpoint")
    desk = JournalDesk(m["capture_id"], spec)
    desk.restore(json.loads(state))
    require(seq == desk.seq and encode(desk.snapshot()) == state, "Checkpoint cannot be reproduced")
    require((last or (1, "00" * 32)) == (seq, desk.trace), "Checkpoint and log disagree")
    return m, desk, digest


def batches(ledger: Path, after: int, through: int, trace: str):
    """Keyset pagination over immutable batches. No SQL cursor open while yielding."""
    with closing(readonly(ledger / "paper.sqlite")) as db:
        while after < through:
            page = db.execute(
                "SELECT last,first,phase,trace,digest,records FROM batches WHERE last>? AND last<=? ORDER BY last LIMIT 128",
                (after, through),
            ).fetchall()
            require(page, f"Incomplete paper history after {after}")
            for end, start, phase, want, digest, blob in page:
                require(
                    start == after + 1
                    and start <= end
                    and phase in ("forward", "catchup", "replay"),
                    f"Invalid paper batch after {after}",
                )
                raw = zlib.decompress(blob)
                require(
                    hashlib.sha256(raw).hexdigest() == digest, f"Damaged paper batch {start}:{end}"
                )
                rows = json.loads(raw)
                prev = after
                for row in rows:
                    require(prev < row["seq"] <= end, f"Invalid paper sequence after {prev}")
                    prev = row["seq"]
                    trace = hashlib.sha256(bytes.fromhex(trace) + encode(row)).hexdigest()
                require(trace == want, f"Paper trace mismatch at {end}")
                yield end, phase, trace, rows
                after = end


def archive_events(root: Path, capture_id: str, after: int, through: int):
    """Read verified Parquet only; never hold a WAL snapshot while pricing."""
    from poly_rfq.storage.journal import _read
    from poly_rfq.storage.journal_events import VERSION

    require(0 <= after <= through, "Invalid audit interval")
    for start in range(after, through, 16384):
        with closing(readonly(root / "index.sqlite")) as db:
            db.row_factory = sqlite3.Row
            info = db.execute("SELECT * FROM capture").fetchone()
            require(
                info and info["id"] == capture_id and info["version"] == VERSION, "Wrong archive"
            )
            require(
                info["status"] in ("open", "sealed") and info["high"] >= through,
                "Capture incomplete or regressed",
            )
            page = list(
                _read(db, root, capture_id, start, min(through, start + 16384), archive=True)
            )
        yield from page


class Divergence(ValueError):
    """Bounded evidence for the first event that fails an exact replay."""

    def __init__(self, seq, phase, path, paper, replay, rfq_id=None):
        self.detail = dict(
            seq=seq,
            phase=phase,
            field=path,
            rfq_id=rfq_id,
            paper=str(paper)[:240],
            replay=str(replay)[:240],
        )
        super().__init__(f"First difference at {seq} ({phase}): {path}")


def compare_row(seq, phase, paper, replay):
    if paper is None and replay is None:
        return
    if encode(paper) == encode(replay):
        return
    row = paper or replay or {}
    rid = row.get("rfq_id") or row.get("decision", {}).get("rfq_id")

    def descend(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(a.keys() | b.keys()):
                if key not in a or key not in b or encode(a[key]) != encode(b[key]):
                    descend(a.get(key, "<missing>"), b.get(key, "<missing>"), f"{path}.{key}")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                descend(len(a), len(b), path + ".length")
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                if encode(x) != encode(y):
                    descend(x, y, f"{path}[{i}]")
        raise Divergence(seq, phase, path, a, b, rid)

    descend(paper, replay, "record")


def replay_batches(ledger: Path, replay: JournalDesk, paper: JournalDesk, events, observe):
    """Join sparse paper decisions to a dense independent archive by sequence, not time."""
    require(
        replay.capture_id == paper.capture_id and 1 <= replay.seq <= paper.seq,
        "Invalid replay base",
    )
    for end, phase, trace, rows in batches(ledger, replay.seq, paper.seq, replay.trace):
        expected = iter(rows)
        row = next(expected, None)
        while replay.seq < end:
            event = next(events, None)
            require(event is not None, f"Archive ended before {replay.seq + 1}")
            actual = replay.apply_event(event)
            logged = row if row and row["seq"] == event.seq else None
            compare_row(event.seq, phase, logged, actual)
            observe(event, phase, logged)
            if logged is not None:
                row = next(expected, None)
        require(row is None and replay.trace == trace, f"Batch trace mismatch at {end}")
    require(next(events, None) is None, "Unexpected event past cutoff")
    compare_row(paper.seq, "checkpoint", paper.snapshot(), replay.snapshot())
