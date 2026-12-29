"""Independent archive worker and read-only retention metrics for the v2 listener."""

from __future__ import annotations

import contextlib
import fcntl
import shutil
import time
from pathlib import Path

from poly_rfq.storage.journal import Busy, Consumer, JournalError, _db, _info
from poly_rfq.storage.journal_archive import archive_closed, retire


def _watermark(db) -> int:
    row = db.execute(
        "SELECT first FROM segments WHERE archived=0 ORDER BY first LIMIT 1"
    ).fetchone()
    if row:
        return row[0] - 1
    return db.execute("SELECT COALESCE(MAX(last),0) FROM segments WHERE archived=1").fetchone()[0]


def metrics(root: Path, min_free_gib: float = 0) -> dict:
    """Cumulative growth rates over the capture; hot headroom assumes a stopped worker."""
    with contextlib.closing(_db(root)) as db:
        db.execute("BEGIN")
        info = _info(db, root)
        total, hot = db.execute(
            "SELECT coalesce(sum(size),0),coalesce(sum(size*(1-retired)),0) FROM segments"
        ).fetchone()
        verified = _watermark(db)
        ack = db.execute("SELECT ack FROM consumers WHERE name='archive-v2'").fetchone()
    start = (root / "writer.lock").stat().st_mtime
    elapsed = max(time.time() - start, 1)
    free = shutil.disk_usage(root).free
    reserve = int(min_free_gib * 2**30)
    archive_bytes = sum(f.stat().st_size for f in (root / "archive").glob("*.parquet"))
    index_bytes = (root / "index.sqlite").stat().st_size
    return dict(
        capture_id=info["id"],
        status=info["status"],
        high=info["high"],
        archive_through=verified,
        archive_lag_events=info["high"] - verified,
        archive_checkpoint=ack[0] if ack else 0,
        free_bytes=free,
        hot_bytes=hot,
        archive_bytes=archive_bytes,
        index_bytes=index_bytes,
        hot_written_bytes=total,
        elapsed_s=round(elapsed, 3),
        hot_bytes_per_day=round(total * 86400 / elapsed),
        archived_bytes_per_day=round(archive_bytes * 86400 / elapsed),
        hot_headroom_s=round(max(0, free - reserve) * elapsed / total, 1) if total else None,
    )


class ArchiveWorker:
    def __init__(self, root: Path, *, min_free_gib: float, retire_after_s: float | None = None):
        self.root = Path(root)
        if min_free_gib < 0 or (
            retire_after_s is not None and not 0 <= retire_after_s < float("inf")
        ):
            raise ValueError("Invalid archive limits")
        self.reserve = min_free_gib
        self.retire_after_s = retire_after_s

    def run_once(self):
        with (self.root / "archive-worker.lock").open("a+b") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise Busy("Another archive worker is active") from exc
            return self._archive()

    def _archive(self):
        root = self.root
        recorder = Consumer(root, "archive-v2", "parquet-v2")
        if shutil.disk_usage(root).free < self.reserve * 2**30:
            raise JournalError("Insufficient free disk for archive")
        published = archive_closed(root)
        with contextlib.closing(_db(root)) as db:
            end = _watermark(db)
        if end < recorder.offset:
            raise JournalError("Archive checkpoint ahead of verified data")
        while recorder.offset < end:
            # Bounded deliveries. Publication preceded this ack, so restarting
            # between renaming, confirming and checkpointing is idempotent.
            recorder.poll(min(1024, end - recorder.offset))
            recorder.checkpoint(b"published")
        retired = 0
        if self.retire_after_s is not None:
            with contextlib.closing(_db(root)) as db:
                eligible = db.execute(
                    "SELECT first FROM segments WHERE archived=1 AND retired=0 AND last<=(SELECT min(ack) FROM consumers) ORDER BY first"
                ).fetchall()
            cutoff = time.time() - self.retire_after_s
            for (first,) in eligible:
                path = root / f"{first:020d}.seg"
                if path.stat().st_mtime > cutoff:
                    break
                retire(root, first)
                retired += 1
        return dict(published=published, retired=retired, **metrics(root, self.reserve))
