"""Generation-local market WebSocket arrival times and bounded interval diagnostics."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from websockets.asyncio.client import ClientConnection
from websockets.frames import Frame, Opcode

DELIVERY_POLICY = "market-delivery-v1"
MAX_QUEUE_NS = 1_000_000_000
MAX_SKEW_NS = 5_000_000_000
FUTURE_TOLERANCE_NS = 1_000_000_000


class TimedMarketConnection(ClientConnection):
    """One timestamp per recv(), including fragmented messages, not control frames.

    This is the first *parsed* data frame, not NIC arrival time. The single reader
    consumes a stamp only after a successful recv(). Flow control remains with
    websockets; we don't retain the payload or read its private assembler queue.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.pending_ns: deque[int] = deque()

    def process_event(self, event: Any) -> None:
        if isinstance(event, Frame) and event.opcode in (Opcode.TEXT, Opcode.BINARY):
            self.pending_ns.append(time.monotonic_ns())
        super().process_event(event)


@dataclass(slots=True)
class Skew:
    count: int = 0
    missing: int = 0
    late: int = 0
    future: int = 0
    max_ns: int | None = None

    def add(self, ns: int | None) -> None:
        self.count += 1
        if ns is None:
            self.missing += 1
            return
        if ns >= MAX_SKEW_NS:
            self.late += 1
        elif ns < -FUTURE_TOLERANCE_NS:
            self.future += 1
        if self.max_ns is None or ns > self.max_ns:
            self.max_ns = ns

    def report(self) -> dict:
        return dict(
            events=self.count,
            missing=self.missing,
            ge_5s=self.late,
            future_gt_1s=self.future,
            max_ms=None if self.max_ns is None else round(self.max_ns / 1e6, 3),
        )


@dataclass(slots=True)
class MarketDelivery:
    """Measurements for one physical connection. Sampling must never reset a guard."""

    pending_ns: deque[int] = field(default_factory=deque)
    start_ns: int = field(default_factory=time.monotonic_ns)
    messages: int = 0
    high_water: int = 0
    wait_ns: int = 0
    max_wait_ns: int = 0
    slow_messages: int = 0
    snapshots: Skew = field(default_factory=Skew)
    increments: Skew = field(default_factory=Skew)

    def backed_up(self) -> bool:
        return bool(self.pending_ns and time.monotonic_ns() - self.pending_ns[0] >= MAX_QUEUE_NS)

    def dequeue(self) -> bool:
        if not self.pending_ns:
            raise ConnectionError("Missing market WebSocket arrival timestamp")
        self.messages += 1
        self.high_water = max(self.high_water, len(self.pending_ns))
        self.wait_ns = time.monotonic_ns() - self.pending_ns.popleft()
        self.max_wait_ns = max(self.max_wait_ns, self.wait_ns)
        if self.wait_ns >= MAX_QUEUE_NS:
            self.slow_messages += 1
            return False
        return True

    def sample(self) -> dict:
        now = time.monotonic_ns()
        oldest = now - self.pending_ns[0] if self.pending_ns else 0
        row = dict(
            messages=self.messages,
            messages_s=round(self.messages * 1e9 / max(1, now - self.start_ns), 2),
            pending=len(self.pending_ns),
            peak_pending=max(self.high_water, len(self.pending_ns)),
            oldest_ms=round(oldest / 1e6, 3),
            max_wait_ms=round(self.max_wait_ns / 1e6, 3),
            wait_ge_1s=self.slow_messages,
            snapshot_skew=self.snapshots.report(),
            increment_skew=self.increments.report(),
        )
        self.start_ns = now
        self.messages = self.high_water = self.max_wait_ns = self.slow_messages = 0
        self.snapshots, self.increments = Skew(), Skew()
        return row
