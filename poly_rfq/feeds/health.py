"""Bounded feed diagnostics. No wire payloads, requester IDs, URLs or exception text."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import queue
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from poly_rfq.config import LEGACY_BOOK_AGE_MS, FeedsConfig
from poly_rfq.types import LegBook

log = logging.getLogger(__name__)


def percentiles(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {}
    ordered = sorted(samples)
    return {
        f"p{p}": round(ordered[math.ceil(p * len(ordered) / 100) - 1], 3) for p in (50, 95, 99, 100)
    }


def fresh_book(book: LegBook | None, now_ns: int) -> bool:
    """15s baseline diagnostic only; not the H60 quote admission rule."""
    return bool(
        book
        and 0 < book.recv_ts_ns <= now_ns
        and book.observed_ts_ns <= now_ns
        and now_ns - book.recv_ts_ns <= LEGACY_BOOK_AGE_MS * 1_000_000
    )


class WriteQueue(queue.Queue):
    """Wrap the existing single-writer queues without changing their FIFO semantics."""

    def _put(self, item: Any) -> None:
        super()._put((time.monotonic_ns(), item))

    def _get(self) -> Any:
        return super()._get()[1]

    def oldest_ms(self) -> float:
        with self.mutex:
            return (time.monotonic_ns() - self.queue[0][0]) / 1e6 if self.queue else 0.0


class ProcessCPU:
    """Process CPU as a percentage of one core over the last observation interval."""

    def __init__(self) -> None:
        self._wall = time.monotonic()
        self._cpu = time.process_time()

    def sample(self) -> float:
        wall, cpu = time.monotonic(), time.process_time()
        pct = 100 * (cpu - self._cpu) / max(1e-9, wall - self._wall)
        self._wall, self._cpu = wall, cpu
        return round(pct, 1)


@dataclass(slots=True)
class Connection:
    generation: int = 0
    attempt_ns: int = 0
    offline_ns: int | None = None
    ping_ns: int | None = None
    pong_ns: int = 0
    pong_wall_ns: int = 0
    awaiting: set[str] = field(default_factory=set)
    first_seen: bool = False
    delivery_block_ns: int | None = None
    delivery_fresh_ns: int | None = None


class FeedHealth:
    """One event-loop writer. Only infrequent, detached batches touch the disk."""

    def __init__(self, session_id: str, capacity: int = 4096) -> None:
        self.session_id = session_id
        self.events: deque[dict[str, Any]] = deque(maxlen=capacity)
        self.connections: dict[str, Connection] = {}
        self.dropped = 0
        self.write_errors = 0
        self.lag_ms: deque[float] = deque(maxlen=4096)
        self.slack_ms: deque[float] = deque(maxlen=8192)
        self.requests = self.fresh = 0
        self._cpu = ProcessCPU()
        self.resolver_drops = 0
        self.loop_tick_ns = time.monotonic_ns()
        self.last_stall_ns = 0

    def record(self, event: str, conn_id: str = "", **fields: Any) -> None:
        if len(self.events) == self.events.maxlen:
            self.dropped += 1
        row = dict(
            session=self.session_id, ts_ns=time.time_ns(), mono_ns=time.monotonic_ns(), event=event
        )
        if conn_id:
            row.update(conn=conn_id, generation=self.connections[conn_id].generation)
        self.events.append({**row, **fields})

    def attempt(self, conn_id: str) -> None:
        state = self.connections.setdefault(conn_id, Connection())
        state.generation += 1
        state.attempt_ns = time.monotonic_ns()
        state.ping_ns = None
        state.pong_ns = state.pong_wall_ns = 0
        state.awaiting.clear()
        state.first_seen = False
        state.delivery_block_ns = state.delivery_fresh_ns = None
        self.record("attempt", conn_id)

    def disconnected(self, conn_id: str, exc: Exception, retry_s: float | None) -> None:
        state = self.connections[conn_id]
        if state.offline_ns is None:
            state.offline_ns = time.monotonic_ns()
        cause = exc.__cause__ or exc
        self.record(
            "disconnect",
            conn_id,
            error=type(cause).__name__,
            retry_s=retry_s,
            close_code=getattr(getattr(cause, "rcvd", None), "code", None),
        )

    def ready(self, conn_id: str, event: str) -> None:
        # RFQ authenticated or CLOB first requested full snapshot, NOT all tokens valid.
        state = self.connections[conn_id]
        now = time.monotonic_ns()
        gap_ms = (now - state.offline_ns) / 1e6 if state.offline_ns is not None else None
        self.record(event, conn_id, attempt_ms=(now - state.attempt_ns) / 1e6, gap_ms=gap_ms)
        state.offline_ns = None

    def subscribed(self, conn_id: str, tokens: list[str]) -> None:
        state = self.connections[conn_id]
        state.awaiting.update(tokens)
        self.record("subscribe", conn_id, count=len(tokens), awaiting=len(state.awaiting))

    def snapshot(self, conn_id: str, token: str) -> None:
        state = self.connections.get(conn_id)
        if state is None or token not in state.awaiting:
            return
        state.awaiting.remove(token)
        if not state.first_seen:
            state.first_seen = True
            self.ready(conn_id, "first_snapshot")
        if not state.awaiting:
            self.record(
                "snapshots_complete",
                conn_id,
                attempt_ms=(time.monotonic_ns() - state.attempt_ns) / 1e6,
            )

    def delivery_fault(self, conn_id: str, generation: int, reason: str) -> None:
        c = self.connections.get(conn_id)
        if c is None or c.generation != generation:
            return
        if c.delivery_block_ns is None:
            c.delivery_block_ns = time.monotonic_ns()
            self.record("delivery_block", conn_id, reason=reason)
        c.delivery_fresh_ns = None

    def delivery_fresh(self, conn_id: str, generation: int) -> None:
        c = self.connections.get(conn_id)
        if (
            c
            and c.generation == generation
            and c.delivery_block_ns is not None
            and c.delivery_fresh_ns is None
        ):
            c.delivery_fresh_ns = time.monotonic_ns()

    def ping(self, conn_id: str) -> None:
        state = self.connections[conn_id]
        self.record("ping", conn_id, previous_unanswered=state.ping_ns is not None)
        # Do not redate a missing PING: application PONGs have no nonce.
        if state.ping_ns is None:
            state.ping_ns = time.monotonic_ns()

    def pong(self, conn_id: str) -> None:
        state = self.connections[conn_id]
        now = time.monotonic_ns()
        rtt = now - state.ping_ns if state.ping_ns is not None else None
        elapsed = rtt / 1e6 if rtt is not None else None
        if rtt is not None:
            good = 0 <= rtt < 5_000_000_000
            state.pong_ns = now if good else 0
            state.pong_wall_ns = time.time_ns() if good else 0
            # An old in-flight PING or a healthy heartbeat alone cannot clear a backlog.
            if (
                good
                and state.delivery_block_ns is not None
                and state.delivery_fresh_ns is not None
                and state.ping_ns is not None
                and state.ping_ns > state.delivery_fresh_ns
            ):
                blocked_ms = (now - state.delivery_block_ns) / 1e6
                state.delivery_block_ns = state.delivery_fresh_ns = None
                self.record("delivery_recovered", conn_id, blocked_ms=blocked_ms)
        state.ping_ns = None
        self.record("pong", conn_id, since_last_ping_ms=elapsed)

    def quote_healthy(self, conn_id: str, generation: int, token: str, cut_ns: int) -> bool:
        """H60: positive, generation-local heartbeat and loop evidence at the RFQ cut."""
        c = self.connections.get(conn_id)
        if (
            not c
            or generation <= 0
            or c.generation != generation
            or c.offline_ns is not None
            or c.delivery_block_ns is not None
            or not c.first_seen
            or token in c.awaiting
            or c.pong_ns <= self.last_stall_ns
        ):
            return False
        now = time.monotonic_ns()
        return (
            0 < c.pong_wall_ns <= cut_ns <= c.pong_wall_ns + 20_000_000_000
            and 0 <= now - c.pong_ns <= 20_000_000_000
            and (c.ping_ns is None or 0 <= now - c.ping_ns < 5_000_000_000)
            and 0 <= now - self.loop_tick_ns < 1_000_000_000
        )

    def _tick(self) -> None:
        now = time.monotonic_ns()
        if now - self.loop_tick_ns >= 1_000_000_000:
            # A paused loop can have a backlog on every shard. Require a new PONG.
            self.last_stall_ns = now
        self.loop_tick_ns = now

    def resolve(self, pending: asyncio.Queue, pids: tuple[str, ...]) -> None:
        try:
            pending.put_nowait(pids)
        except asyncio.QueueFull:
            self.resolver_drops += 1

    def request(self, deadline_ms: int, recv_ns: int, all_books_fresh: bool) -> None:
        self.requests += 1
        self.fresh += int(all_books_fresh)
        if deadline_ms > 0:
            self.slack_ms.append(deadline_ms - recv_ns / 1e6)

    def sample(self, counters: dict[str, Any]) -> None:
        self.record(
            "health",
            loop_lag_ms=percentiles(list(self.lag_ms)),
            cpu_pct=self._cpu.sample(),
            lag_samples=len(self.lag_ms),
            slack_ms=percentiles(list(self.slack_ms)),
            slack_samples=len(self.slack_ms),
            requests=self.requests,
            all_books_fresh=self.fresh,
            resolver_queue_drops=self.resolver_drops,
            diagnostic_drops=self.dropped,
            diagnostic_write_errors=self.write_errors,
            awaiting_snapshots=sum(len(c.awaiting) for c in self.connections.values()),
            **counters,
        )
        self.lag_ms.clear()
        self.slack_ms.clear()

    @staticmethod
    def _append(path: Path, batch: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for row in batch:
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    async def flush(self, path: Path) -> None:
        batch = list(self.events)
        self.events.clear()
        try:
            await asyncio.to_thread(self._append, path, batch)
        except OSError as exc:
            self.dropped += len(batch)
            self.write_errors += 1
            log.error(
                "Feed diagnostics write failed (%s), lost up to %d rows",
                type(exc).__name__,
                len(batch),
            )

    async def monitor(
        self,
        stop: asyncio.Event,
        path: Path,
        feeds: FeedsConfig,
        counters: Callable[[], dict[str, Any]],
    ) -> None:
        # An explicit allow-list: never serialize config/credentials or untrusted WS messages.
        self.record(
            "start",
            settings={
                k: getattr(feeds, k)
                for k in (
                    "rfq_ws_connections",
                    "rfq_ws_idle_timeout_s",
                    "clob_ws_max_sockets",
                    "clob_ws_tokens_per_socket",
                    "clob_ws_max_tracked_legs",
                    "clob_ws_ping_interval_s",
                    "clob_ws_subscribe_batch_size",
                    "clob_ws_dedup_complements",
                    "bot_filter_enabled",
                    "bot_filter_max_requests_per_min",
                    "bot_filter_min_trade_conversion",
                    "reconnect_min_backoff_s",
                    "reconnect_max_backoff_s",
                    "telemetry_interval_s",
                )
            },
        )
        next_sample = time.monotonic() + feeds.telemetry_interval_s
        while not stop.is_set():
            target = time.monotonic() + 0.1
            await asyncio.sleep(0.1)
            now = time.monotonic()
            self._tick()
            self.lag_ms.append(max(0, now - target) * 1000)
            if now >= next_sample:
                self.sample(counters())
                await self.flush(path)
                next_sample = now + feeds.telemetry_interval_s
        self.sample(counters())
        self.record("stop")
        await self.flush(path)
