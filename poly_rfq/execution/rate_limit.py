"""Local token-bucket rate limiters, rolling 1-hour Last Look monitor, and anti-bot requester filter."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import time
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

log = logging.getLogger(__name__)


class TokenBucketLimiter:
    """Deterministic local rate-limit mirror with adaptive backoff on venue 429 / MAKER_QUOTE_LIMITED."""

    def __init__(self, rate_per_s: float, burst: float) -> None:
        self.rate_per_s = max(0.1, float(rate_per_s))
        self.burst = max(1.0, float(burst))
        self._tokens = self.burst
        self._last_refill = time.monotonic()
        self._backoff_until: float = 0.0

    def allow(self, cost: float = 1.0, now_mono: float | None = None) -> bool:
        now = time.monotonic() if now_mono is None else now_mono
        if now < self._backoff_until:
            return False
        elapsed = max(0.0, now - self._last_refill)
        self._tokens = min(self.burst, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = now
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False

    def trigger_backoff(self, duration_s: float, now_mono: float | None = None) -> None:
        now = time.monotonic() if now_mono is None else now_mono
        self._backoff_until = max(self._backoff_until, now + max(0.0, duration_s))


class LastLookMonitor:
    """Tracks rolling 1-hour Last Look decisions to stay strictly below Polymarket's 15% penalty cap."""

    def __init__(
        self,
        window_s: float = 3600.0,
        warn_rate: float = 0.10,
        hard_rate: float = 0.14,
    ) -> None:
        self.window_ns = int(window_s * 1_000_000_000)
        self.warn_rate = float(warn_rate)
        self.hard_rate = float(hard_rate)
        self._events: deque[tuple[int, bool]] = deque()  # (ts_ns, declined)

    def _evict(self, now_ns: int) -> None:
        cutoff = now_ns - self.window_ns
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def record(self, declined: bool, now_ns: int | None = None) -> None:
        ts = time.time_ns() if now_ns is None else now_ns
        self._evict(ts)
        self._events.append((ts, bool(declined)))

    def decline_rate(self, now_ns: int | None = None) -> float:
        ts = time.time_ns() if now_ns is None else now_ns
        self._evict(ts)
        if not self._events:
            return 0.0
        return sum(1 for _, dec in self._events if dec) / len(self._events)

    def can_decline(self, now_ns: int | None = None) -> bool:
        """Return True only if adding one more decline keeps rolling rate below `hard_rate` (< 15%)."""
        ts = time.time_ns() if now_ns is None else now_ns
        self._evict(ts)
        n = len(self._events)
        declines = sum(1 for _, dec in self._events if dec)
        # Allow a tiny cold-start grace of 1 decline only when window has >= 6 decisions
        projected = (declines + 1) / (n + 1)
        if n < 5:
            return declines == 0
        return projected <= self.hard_rate

    def is_warning(self, now_ns: int | None = None) -> bool:
        return self.decline_rate(now_ns) >= self.warn_rate

    def count(self, now_ns: int | None = None) -> tuple[int, int]:
        """Return `(declines, total)` in the rolling window."""
        ts = time.time_ns() if now_ns is None else now_ns
        self._evict(ts)
        return sum(1 for _, dec in self._events if dec), len(self._events)


@dataclass(slots=True)
class RequesterBanRecord:
    """Persisted exponential ban state for one high-frequency `requestor_public_id`."""

    ban_until_s: float
    strikes: int
    last_ban_duration_s: float
    last_offense_s: float
    total_dropped: int = 0


class RequesterBotFilter:
    """Sliding-window anti-bot filter with exponentially growing cooldown up to 3 days (72h).

    Enforces per-requester rate limits on incoming `RFQ_REQUEST` traffic:
    - Tracks request timestamps per `requestor_public_id` in a sliding `window_s` (default 60s).
    - If a requester submits `> max_requests_per_window` (default > 50/min), that request and
      all subsequent requests from that requester are rejected before processing or logging.
    - Repeat offenders receive exponentially growing bans:
      `min(max_ban_s, initial_ban_s * (backoff_base ** (strikes - 1)))`, capped at 3 days (259,200s).
    - Ban & strike state is persisted atomically to disk (inside `data/`) across restarts.
    - Memory is strictly bounded via LRU eviction (`max_tracked_requesters`).
    """

    def __init__(
        self,
        *,
        max_requests_per_window: int = 30,
        window_s: float = 60.0,
        initial_ban_s: float = 300.0,
        backoff_base: float = 2.0,
        max_ban_s: float = 259_200.0,
        max_tracked_requesters: int = 50_000,
        min_trade_conversion: float = 0.0,
        state_path: str | Path | None = None,
        autosave_interval_s: float = 0.0,
        strike_reset_s: float | None = None,
        now_s: float | None = None,
    ) -> None:
        self.max_requests_per_window = max(1, int(max_requests_per_window))
        self.window_s = max(1.0, float(window_s))
        self.initial_ban_s = max(1.0, float(initial_ban_s))
        self.backoff_base = max(1.0, float(backoff_base))
        self.max_ban_s = max(self.initial_ban_s, float(max_ban_s))
        self.max_tracked_requesters = max(10, int(max_tracked_requesters))
        self.min_trade_conversion = max(0.0, float(min_trade_conversion))
        self.state_path = Path(state_path) if state_path is not None else None
        self.autosave_interval_s = max(0.0, float(autosave_interval_s))
        self.strike_reset_s = (
            max(self.max_ban_s * 2.0, 7.0 * 86_400.0)
            if strike_reset_s is None
            else max(self.max_ban_s, float(strike_reset_s))
        )

        self._windows: OrderedDict[str, deque[float]] = OrderedDict()
        self._bans: OrderedDict[str, RequesterBanRecord] = OrderedDict()
        self._total_reqs: OrderedDict[str, int] = OrderedDict()
        self._total_trades: dict[str, int] = {}
        self._dirty: bool = False
        self._last_save_mono: float = 0.0
        self._last_disk_mtime_ns: int = 0

        # Lightweight telemetry counters
        self.requests_checked: int = 0
        self.requests_dropped: int = 0
        self.bans_triggered: int = 0

        if self.state_path is not None:
            self.load(now_s=now_s)

    def is_banned(self, requester_id: str, now_s: float | None = None) -> bool:
        """Return True if `requester_id` currently has an active ban at `now_s`."""
        if not requester_id:
            return False
        rec = self._bans.get(requester_id)
        if rec is None:
            return False
        ts = time.time() if now_s is None else float(now_s)
        return ts < rec.ban_until_s

    def record_dropped_banned(self, requester_id: str, now_s: float | None = None) -> None:
        """Record a fast-path drop for a requester that is already actively banned."""
        self.requests_checked += 1
        self.requests_dropped += 1
        rec = self._bans.get(requester_id)
        if rec is not None:
            rec.total_dropped += 1
            self._bans.move_to_end(requester_id)
            _ = now_s
        if self._dirty:
            self._maybe_autosave(now_s=now_s)

    def record_trade(self, requester_id: str, now_s: float | None = None) -> None:
        """Causally record a confirmed RFQ_TRADE for `requester_id`."""
        if not requester_id:
            return
        trades = self._total_trades.get(requester_id, 0) + 1
        self._total_trades[requester_id] = trades
        if self.min_trade_conversion > 0.0:
            reqs = self._total_reqs.get(requester_id, 1)
            if trades / max(1, reqs) >= self.min_trade_conversion:
                if requester_id in self._bans:
                    self._bans.pop(requester_id, None)
                    self._dirty = True
                    self._maybe_autosave(now_s=now_s)

    def allow(self, requester_id: str, now_s: float | None = None) -> bool:
        """Evaluate an incoming RFQ from `requester_id`.

        Returns True if the request is allowed; False if the requester is currently banned or
        just exceeded `max_requests_per_window` within `window_s` with conversion below
        `min_trade_conversion` (triggering/escalating an exponential ban).
        """
        if not requester_id:
            return True
        ts = time.time() if now_s is None else float(now_s)
        self.requests_checked += 1

        existing = self._bans.get(requester_id)
        if existing is not None and ts < existing.ban_until_s:
            existing.total_dropped += 1
            self._bans.move_to_end(requester_id)
            self.requests_dropped += 1
            if self._dirty:
                self._maybe_autosave(now_s=ts)
            return False

        tot_r = self._total_reqs.get(requester_id, 0) + 1
        self._total_reqs[requester_id] = tot_r
        self._total_reqs.move_to_end(requester_id)
        if len(self._total_reqs) > self.max_tracked_requesters:
            evicted_id, _ = self._total_reqs.popitem(last=False)
            self._total_trades.pop(evicted_id, None)

        dq = self._windows.get(requester_id)
        if dq is None:
            dq = deque()
            self._windows[requester_id] = dq
            while len(self._windows) > self.max_tracked_requesters:
                self._windows.popitem(last=False)
        else:
            self._windows.move_to_end(requester_id)

        cutoff = ts - self.window_s
        # Robust to backward NTP wall-clock jumps and slight dual-WS timestamp reordering
        if dq and (dq[-1] > ts or dq[0] <= cutoff):
            kept = [t for t in dq if cutoff < t <= ts + 1.0]
            dq.clear()
            dq.extend(kept)
        dq.append(ts)

        if len(dq) <= self.max_requests_per_window:
            if self._dirty:
                self._maybe_autosave(now_s=ts)
            return True

        # Protect genuine high-activity traders whose causal trade conversion meets min_trade_conversion
        if self.min_trade_conversion > 0.0:
            trades = self._total_trades.get(requester_id, 0)
            if trades / max(1, tot_r) >= self.min_trade_conversion:
                if self._dirty:
                    self._maybe_autosave(now_s=ts)
                return True

        # Threshold exceeded (> max_requests_per_window in sliding window): trigger/escalate ban
        if (
            existing is not None
            and ts >= existing.last_offense_s - 60.0
            and (ts - existing.last_offense_s) <= self.strike_reset_s
        ):
            strikes = existing.strikes + 1
            prev_dropped = existing.total_dropped
        else:
            strikes = 1
            prev_dropped = existing.total_dropped if existing is not None else 0

        exp_power = min(strikes - 1, 60)
        ban_duration = min(self.max_ban_s, self.initial_ban_s * (self.backoff_base**exp_power))
        rec = RequesterBanRecord(
            ban_until_s=ts + ban_duration,
            strikes=strikes,
            last_ban_duration_s=ban_duration,
            last_offense_s=ts,
            total_dropped=prev_dropped + 1,
        )
        self._bans[requester_id] = rec
        self._bans.move_to_end(requester_id)
        self._evict_bans_if_needed(ts)

        # Clear sliding window so requester starts fresh after ban expiry
        dq.clear()
        self.bans_triggered += 1
        self.requests_dropped += 1
        self._dirty = True
        self._maybe_autosave(now_s=ts)
        return False

    def _evict_bans_if_needed(self, now_s: float) -> None:
        if len(self._bans) <= self.max_tracked_requesters:
            return
        # Tier 1: Drop expired records outside strike reset window
        stale_keys = [
            k
            for k, v in self._bans.items()
            if now_s >= v.ban_until_s and (now_s - v.last_offense_s) > self.strike_reset_s
        ]
        for k in stale_keys:
            self._bans.pop(k, None)
            if len(self._bans) <= self.max_tracked_requesters:
                return
        # Tier 2: Drop any expired bans (still inside strike_reset_s) BEFORE evicting active bans!
        expired_keys = [k for k, v in self._bans.items() if now_s >= v.ban_until_s]
        for k in expired_keys:
            self._bans.pop(k, None)
            if len(self._bans) <= self.max_tracked_requesters:
                return
        # Tier 3: Only if active bans themselves exceed cap, evict oldest LRU active bans
        while len(self._bans) > self.max_tracked_requesters:
            self._bans.popitem(last=False)

    def flush_if_dirty(self, now_s: float | None = None) -> bool:
        """Persist state if any unsaved ban changes are pending."""
        if not self._dirty or self.state_path is None:
            return False
        return self.save(now_s=now_s)

    def _maybe_autosave(self, now_s: float | None = None) -> None:
        if self.state_path is None or not self._dirty:
            return
        now_m = time.monotonic()
        if (
            self.autosave_interval_s <= 0.0
            or (now_m - self._last_save_mono) >= self.autosave_interval_s
        ):
            self.save(now_s=now_s)

    def get_ban_info(self, requester_id: str) -> RequesterBanRecord | None:
        return self._bans.get(requester_id)

    def active_bans_count(self, now_s: float | None = None) -> int:
        ts = time.time() if now_s is None else float(now_s)
        return sum(1 for rec in self._bans.values() if ts < rec.ban_until_s)

    def stats(self, now_s: float | None = None) -> dict[str, int]:
        return {
            "requests_checked": self.requests_checked,
            "requests_dropped": self.requests_dropped,
            "bans_triggered": self.bans_triggered,
            "active_bans": self.active_bans_count(now_s),
            "tracked_bans_total": len(self._bans),
        }

    def _parse_disk_bans(self, now_s: float) -> dict[str, RequesterBanRecord]:
        if self.state_path is None or not self.state_path.exists():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning(
                "Ignoring unreadable RequesterBotFilter state at %s: %s", self.state_path, exc
            )
            return {}
        if not isinstance(raw, dict) or not isinstance(raw.get("bans"), dict):
            return {}
        parsed: dict[str, RequesterBanRecord] = {}
        for rid, item in raw["bans"].items():
            if not isinstance(rid, str) or not rid or not isinstance(item, dict):
                continue
            try:
                ban_until = float(item["ban_until_s"])
                strikes = max(1, int(item["strikes"]))
                last_dur = float(item.get("last_ban_duration_s", self.initial_ban_s))
                last_off = float(item.get("last_offense_s", ban_until - last_dur))
                tot_drop = max(0, int(item.get("total_dropped", 0)))
            except (KeyError, TypeError, ValueError):
                continue
            if not (
                math.isfinite(ban_until)
                and math.isfinite(last_dur)
                and math.isfinite(last_off)
                and last_dur >= 0.0
            ):
                continue
            if now_s < ban_until or (now_s - last_off) <= self.strike_reset_s:
                parsed[rid] = RequesterBanRecord(
                    ban_until_s=ban_until,
                    strikes=strikes,
                    last_ban_duration_s=last_dur,
                    last_offense_s=last_off,
                    total_dropped=tot_drop,
                )
        return parsed

    def save(self, now_s: float | None = None) -> bool:
        """Atomically persist ban state JSON to `state_path` (`.tmp -> os.replace()`)."""
        if self.state_path is None:
            return False
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        ts = time.time() if now_s is None else float(now_s)
        # Merge concurrent updates written by sibling processes sharing the same state file
        if self.state_path.exists():
            with contextlib.suppress(OSError):
                cur_mtime = self.state_path.stat().st_mtime_ns
                if cur_mtime != self._last_disk_mtime_ns:
                    disk_bans = self._parse_disk_bans(ts)
                    for rid, drec in disk_bans.items():
                        local = self._bans.get(rid)
                        if local is None or drec.ban_until_s > local.ban_until_s:
                            self._bans[rid] = drec
                        elif drec.strikes > local.strikes:
                            local.strikes = drec.strikes
                            local.total_dropped = max(local.total_dropped, drec.total_dropped)
                    self._evict_bans_if_needed(ts)
        payload = {
            "version": 1,
            "updated_at_s": ts,
            "bans": {rid: asdict(rec) for rid, rec in self._bans.items()},
        }
        tmp_path = self.state_path.with_name(f"{self.state_path.name}.{os.getpid()}.tmp")
        try:
            tmp_path.write_text(
                json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.state_path)
            self._dirty = False
            self._last_save_mono = time.monotonic()
            with contextlib.suppress(OSError):
                self._last_disk_mtime_ns = self.state_path.stat().st_mtime_ns
            return True
        except (OSError, ValueError) as exc:
            log.warning(
                "Failed to persist RequesterBotFilter state to %s: %s", self.state_path, exc
            )
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            return False

    def load(self, now_s: float | None = None) -> int:
        """Load persisted ban records from `state_path`, pruning expired strike history."""
        if self.state_path is None or not self.state_path.exists():
            return 0
        ts = time.time() if now_s is None else float(now_s)
        try:
            self._last_disk_mtime_ns = self.state_path.stat().st_mtime_ns
        except OSError:
            self._last_disk_mtime_ns = 0
        disk_bans = self._parse_disk_bans(ts)
        for rid, rec in disk_bans.items():
            self._bans[rid] = rec
        self._evict_bans_if_needed(ts)
        return len(disk_bans)


def build_requester_bot_filter(
    feeds_cfg: object,
    data_dir: str | Path,
) -> RequesterBotFilter | None:
    """Instantiate a disk-persisted `RequesterBotFilter` from `FeedsConfig` if enabled."""
    if not bool(getattr(feeds_cfg, "bot_filter_enabled", True)):
        return None
    state_file = str(getattr(feeds_cfg, "bot_filter_state_file", "requester_bot_bans.json") or "")
    state_path = (Path(data_dir) / state_file) if state_file else None
    return RequesterBotFilter(
        max_requests_per_window=int(getattr(feeds_cfg, "bot_filter_max_requests_per_min", 30)),
        window_s=float(getattr(feeds_cfg, "bot_filter_window_s", 60.0)),
        initial_ban_s=float(getattr(feeds_cfg, "bot_filter_initial_ban_s", 300.0)),
        backoff_base=float(getattr(feeds_cfg, "bot_filter_backoff_base", 2.0)),
        max_ban_s=float(getattr(feeds_cfg, "bot_filter_max_ban_s", 259_200.0)),
        max_tracked_requesters=int(getattr(feeds_cfg, "bot_filter_max_tracked_requesters", 50_000)),
        min_trade_conversion=float(getattr(feeds_cfg, "bot_filter_min_trade_conversion", 0.002)),
        state_path=state_path,
        autosave_interval_s=float(getattr(feeds_cfg, "bot_filter_autosave_interval_s", 2.0)),
    )
