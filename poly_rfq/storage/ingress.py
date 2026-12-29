"""Bounded single-producer handoff from the market loop to the journal process.

Only detached market values cross this boundary. No clients, credentials or mutable
book caches. The child verifies every provisional index, including the final seal.
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing as mp
import queue
import shutil
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from poly_rfq.storage.journal import JournalError, JournalWriter
from poly_rfq.storage.journal_events import Kind, Packet, Stamp

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Observation:
    stamp: Stamp
    kind: Kind
    fields: dict[str, Any]

    def encode(self) -> Packet:
        if self.kind == Kind.REQUEST:
            return Packet.request(self.stamp, **self.fields)
        if self.kind in (Kind.SETTLEMENT, Kind.TRADE):
            return Packet.confirmation(self.stamp, self.fields["value"])
        fields = self.fields
        if self.kind in (Kind.META, Kind.SNAPSHOT):
            fields = {**fields, "value": asdict(fields["value"])}
        return Packet.observation(self.stamp, self.kind, **fields)


def _write(root, inbox, abort, ready, stats, min_free, segment_bytes, segment_seconds):
    # Only the parent handles a process-group signal. An unannounced loss of the
    # parent is NOT a clean seal, even if the IPC queue happens to be empty.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    parent = mp.parent_process()
    try:
        with JournalWriter(
            root, segment_bytes=segment_bytes, segment_seconds=segment_seconds
        ) as writer:
            ready.set()
            next_check = 0
            received = 0
            while True:
                now = time.monotonic()
                if abort.is_set():
                    raise JournalError("Capture producer aborted")
                if now >= next_check:
                    if not parent.is_alive():
                        raise JournalError("Market process disappeared")
                    if shutil.disk_usage(root).free < min_free:
                        raise JournalError("Disk reserve reached")
                    next_check = now + 0.5
                if received != stats[0] or now >= stats[4] / 1e9 + 0.1:
                    m = writer.metrics()
                    # Only the encoding child can wait for fsync. Drain well
                    # before the journal's 8192 record / 64 MiB hard limits.
                    if m["pending_events"] >= 4096 or m["pending_bytes"] >= (32 << 20):
                        writer.flush(timeout=10)
                        m = writer.metrics()
                    stats[0], stats[1], stats[2], stats[3], stats[4] = (
                        received,
                        m["committed"],
                        m["pending_bytes"],
                        m["dedup_bytes"],
                        time.monotonic_ns(),
                    )
                try:
                    seq, batch = inbox.get(timeout=0.1)
                except queue.Empty:
                    continue
                if batch is None:
                    if received != seq or abort.is_set() or writer.flush() != seq:
                        raise JournalError("Ingress count mismatch at close")
                    stats[0] = stats[1] = seq
                    stats[2] = 0
                    stats[3] = writer.metrics()["dedup_bytes"]
                    return
                if seq != received + len(batch) or not batch:
                    raise JournalError("Missing ingress sequence")
                for event in batch:
                    received += 1
                    packet = event.encode()
                    if len(packet.body) >= 1 << 20:
                        writer.flush(timeout=10)
                    if writer.offer(packet) != received:
                        raise JournalError("Unexpected journal sequence")
    except BaseException:
        abort.set()
        ready.set()
        raise


class CaptureWriter:
    """The archive worker is independent of this essential ingest+WAL pair."""

    def __init__(
        self,
        root: Path,
        *,
        min_free_gib: float,
        capacity: int = 32768,
        segment_bytes: int = 16 << 20,
        segment_seconds: float = 60,
    ):
        if capacity < 1 or segment_seconds <= 0 or min_free_gib < 0:
            raise ValueError("Invalid ingress limits")
        root = Path(root)
        root.parent.mkdir(parents=True, exist_ok=True)
        if root.exists():
            raise FileExistsError("Choose a new capture directory")
        reserve = int(min_free_gib * 2**30)
        if shutil.disk_usage(root.parent).free < reserve:
            raise JournalError("Disk reserve reached")
        ctx = mp.get_context("spawn")
        self.inbox = ctx.Queue(maxsize=capacity)
        self.inbox.cancel_join_thread()  # never wait on a broken feeder pipe after child death
        self.abort_event = ctx.Event()
        ready = ctx.Event()
        self.stats = ctx.RawArray(
            "Q", 5
        )  # approximate metrics only; not a commit or flow-control signal
        self.capacity = capacity
        self.staged = []
        self.timer = None
        self.submitted = 0
        self.peak = 0
        self.closed = False
        self.process = ctx.Process(
            target=_write,
            args=(
                root,
                self.inbox,
                self.abort_event,
                ready,
                self.stats,
                reserve,
                segment_bytes,
                segment_seconds,
            ),
            name="capture-wal",
        )
        self.process.start()
        if not ready.wait(20) or self.abort_event.is_set():
            self.abort_event.set()
            self._join(3)
            raise JournalError("Journal worker failed to initialize")

    def check(self):
        if self.closed or self.abort_event.is_set() or not self.process.is_alive():
            raise JournalError("Capture writer unavailable")
        if self.stats[4] and time.monotonic_ns() - self.stats[4] > 30_000_000_000:
            self.abort_event.set()
            raise JournalError("Journal worker stalled")

    def emit(self, event: Observation):
        if self.closed or self.abort_event.is_set():
            raise JournalError("Capture stopped")
        if self.submitted - self.stats[0] >= self.capacity:
            self.abort_event.set()
            raise JournalError("Market handoff full; incomplete capture")
        self.submitted += 1
        self.staged.append(event)
        self.peak = max(self.peak, self.submitted - self.stats[0])
        if len(self.staged) >= min(32, self.capacity):
            self.flush_pending()
        elif self.timer is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                self.flush_pending()
            else:
                self.timer = loop.call_later(0.002, self.flush_pending)

    def flush_pending(self):
        # Single producer. Transfer ownership of this entire list; the queue's
        # feeder thread serializes it later, without copying live book caches.
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        if not self.staged:
            return
        batch, self.staged = self.staged, []
        try:
            self.inbox.put_nowait((self.submitted, batch))
        except queue.Full as exc:
            self.abort_event.set()
            raise JournalError("Market handoff full; incomplete capture") from exc

    def metrics(self):
        return dict(
            offered=self.submitted,
            ipc_pending=self.submitted - self.stats[0],
            ipc_peak=self.peak,
            committed=self.stats[1],
            writer_pending_bytes=self.stats[2],
            dedup_bytes=self.stats[3],
        )

    def _join(self, timeout):
        self.process.join(timeout)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.inbox.close()

    def close(self, *, complete=True):
        if self.closed:
            return
        self.closed = True
        try:
            self.flush_pending()
            if not complete or self.abort_event.is_set() or not self.process.is_alive():
                self.abort_event.set()
            else:
                self.inbox.put((self.submitted, None), timeout=10)
        finally:
            self._join(30)
        if complete and (self.process.exitcode or self.stats[1] != self.submitted):
            raise JournalError("Unclean journal shutdown")
