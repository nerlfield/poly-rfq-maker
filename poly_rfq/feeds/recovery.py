"""Live midpoint continuity, shared by paper and recording (no inference across gaps)."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from struct import Struct

from poly_rfq.pricing.correlation import _JumpWindow
from poly_rfq.pricing.leg_fair import bounded_book_mid
from poly_rfq.types import LegBook

WINDOW_NS = 180_000_000_000


_TICK = Struct("=qd")  # signed nanoseconds, original binary64 price


class _TickRing:
    """Packed FIFO for ordered live ticks. Grow only busy legs up to 2048.

    The live history is reset on backward time, so _JumpWindow never needs
    sorted insertions here. Replay retains its own out-of-order deque.
    """

    __slots__ = ("_buf", "_head", "_n")
    maxlen = 2048

    def __init__(self):
        self._buf = bytearray(8 * _TICK.size)
        self._head = self._n = 0

    def __len__(self):
        return self._n

    def __getitem__(self, index):
        if index < 0:
            index += self._n
        if not 0 <= index < self._n:
            raise IndexError(index)
        return _TICK.unpack_from(self._buf, (self._head + index * _TICK.size) % len(self._buf))

    def __iter__(self):
        data = memoryview(self._buf)
        end = self._head + self._n * _TICK.size
        yield from _TICK.iter_unpack(data[self._head : end])
        if end > len(data):
            yield from _TICK.iter_unpack(data[: end - len(data)])

    def popleft(self):
        tick = self[0]
        self._head = (self._head + _TICK.size) % len(self._buf)
        self._n -= 1
        return tick

    def append(self, tick):
        used = self._n * _TICK.size
        if used == len(self._buf):
            if self._n == self.maxlen:
                raise OverflowError("Jump tick must fold into suffix extrema first")
            self._buf = self._buf[self._head :] + self._buf[: self._head] + bytearray(used)
            self._head = 0
        _TICK.pack_into(self._buf, (self._head + used) % len(self._buf), *tick)
        self._n += 1


@dataclass(slots=True)
class _History:
    since_ns: int
    latest_ns: int
    window: _JumpWindow = field(default_factory=_JumpWindow, init=False)
    # Fast path only for forward live queries whose extrema have not expired.
    # Leave the original tick store authoritative for all other queries.
    low: float = 2.0
    high: float = -1.0
    low_ns: int = 0
    high_ns: int = 0

    def __post_init__(self) -> None:
        # Start small and grow with memcpy, not a simultaneous per-leg copy
        # of thousands of retained (time, mid) pairs during subscription bursts.
        self.window.ticks = _TickRing()

    def add(self, ts: int, mid: float) -> None:
        self.window.add(ts, mid, WINDOW_NS)
        if mid <= self.low:
            self.low, self.low_ns = mid, ts
        if mid >= self.high:
            self.high, self.high_ns = mid, ts

    def change(self, cutoff: int, now: int) -> float:
        if self.window.overflow_ns and cutoff <= self.window.overflow_ns <= now:
            return self.window.range_abs(cutoff, now)
        if min(self.low_ns, self.high_ns) < cutoff:
            # Recompute at *latest_ns*, not at query time: a quiet period
            # mustn't destroy information if a later read uses an earlier cut.
            horizon = self.latest_ns - WINDOW_NS
            if min(self.low_ns, self.high_ns) >= horizon:
                return self.window.range_abs(cutoff, now)
            lows, highs = self.window.lows, self.window.highs
            self.low_ns, self.low = lows[0] if lows else (0, 2.0)
            self.high_ns, self.high = highs[0] if highs else (0, -1.0)
            for t, price in self.window.ticks:
                if price <= self.low:
                    self.low_ns, self.low = t, price
                if price >= self.high:
                    self.high_ns, self.high = t, price
            if min(self.low_ns, self.high_ns) < cutoff:
                return self.window.range_abs(cutoff, now)
        return round(self.high - self.low, 12)


class ContinuousJumps:
    """A quiet, subscribed book has coverage; a missing snapshot or unusable mid does not."""

    def __init__(self, max_positions: int = 60_000) -> None:
        self.capacity = max_positions
        self._legs: OrderedDict[str, _History] = OrderedDict()

    def invalidate(self, positions: Sequence[str]) -> None:
        for pid in positions:
            self._legs.pop(pid, None)

    def update(self, book: LegBook) -> None:
        self.update_mid(book.leg_position_id, book.recv_ts_ns, bounded_book_mid(book))

    def update_mid(self, pid: str, now: int, mid: float | None) -> None:
        if mid is None or now <= 0:
            self._legs.pop(pid, None)
            return
        history = self._legs.get(pid)
        if history is None or now < history.latest_ns:
            history = self._legs[pid] = _History(now, now)
            if len(self._legs) > self.capacity:
                self._legs.popitem(last=False)
        self._legs.move_to_end(pid)
        history.latest_ns = now
        history.add(now, mid)

    def read(self, pid: str, now_ns: int) -> tuple[float, bool]:
        history = self._legs.get(pid)
        if history is None or now_ns < history.latest_ns:
            return 0.0, False
        cutoff = now_ns - WINDOW_NS
        return history.change(cutoff, now_ns), history.since_ns <= cutoff

    def ticket(self, pids: Sequence[str], now_ns: int) -> tuple[float, bool]:
        largest, complete = 0.0, bool(pids)
        for pid in pids:
            change, ready = self.read(pid, now_ns)
            largest = max(largest, change)
            complete &= ready
        return largest, complete
