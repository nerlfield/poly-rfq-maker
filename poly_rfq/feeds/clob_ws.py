"""Polymarket CLOB Market WebSocket listener & bounded L2 orderbook tracker for underlying legs.

Handles:
- Subscription to `wss://ws-subscriptions-clob.polymarket.com/ws/market` (subscribe before first ping,
  application-level text `"PING"` every 10s, dynamic subscription for newly discovered legs).
- All CLOB market message types: `book` (list or dict), `price_change` / `price_changes`,
  `best_bid_ask`, `last_trade_price`, `tick_size_change`, `market_resolved`.
- Unconditional raw wire frame archival via `on_raw_message` (no data-dropping flags).
- Exact depth-weighted VWAP mid ($100 & $250), top-of-book microprice, depth, spread,
  per-leg staleness tracking, and strict `math.isfinite()` / `(0, 1)` guards.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import random
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import lru_cache
from typing import Any

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None  # type: ignore[assignment]

from poly_rfq.config import FeedsConfig
from poly_rfq.feeds.catalog import MarketCatalog
from poly_rfq.feeds.delivery import (
    FUTURE_TOLERANCE_NS,
    MAX_QUEUE_NS,
    MAX_SKEW_NS,
    MarketDelivery,
    TimedMarketConnection,
)
from poly_rfq.feeds.health import FeedHealth
from poly_rfq.pricing.leg_fair import bounded_book_mid
from poly_rfq.types import BookLevel, LegBook

log = logging.getLogger(__name__)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def compute_vwap_price(
    levels: Sequence[BookLevel], target_notional_usd: float
) -> tuple[float | None, float]:
    """Walk sorted book levels up to `target_notional_usd` of USDC notional.

    Returns (vwap_price_or_None, total_notional_depth_usd_up_to_target).
    """
    if not levels or target_notional_usd <= 0.0:
        return None, 0.0
    rem = target_notional_usd
    total_notional = 0.0
    total_shares = 0.0
    for lvl in levels:
        if lvl.price <= 0.0 or lvl.price >= 1.0 or lvl.size <= 0.0:
            continue
        lvl_notional = lvl.price * lvl.size
        take_notional = min(rem, lvl_notional)
        take_shares = take_notional / lvl.price
        total_notional += take_notional
        total_shares += take_shares
        rem -= take_notional
        if rem <= 1e-9:
            break
    if total_shares <= 0.0:
        return None, 0.0
    return total_notional / total_shares, total_notional


class OrderBookState:
    """In-memory L2 orderbook for one leg with strict NaN/(0, 1) hygiene."""

    def __init__(self, leg_position_id: str, clob_token_id: str) -> None:
        self.leg_position_id = leg_position_id
        self.clob_token_id = clob_token_id
        self.bids: dict[float, float] = {}  # price -> size (shares)
        self.asks: dict[float, float] = {}
        self.best_bid: float | None = None
        self.best_ask: float | None = None
        self.last_trade_price: float | None = None
        self.tick_size: float = 0.01
        self.exchange_ts_ms: int = 0
        self.recv_ts_ns: int = 0
        self.conn_id: str = ""
        self.dirty: bool = False
        self.delivery_valid = False
        self._bid_levels = self._ask_levels = None
        self._prices: LegBook | None = None

    def apply_book_snapshot(
        self,
        raw_bids: Sequence[dict[str, Any]],
        raw_asks: Sequence[dict[str, Any]],
        *,
        exchange_ts_ms: int,
        recv_ts_ns: int,
        conn_id: str,
    ) -> None:
        new_bids: dict[float, float] = {}
        for lvl in raw_bids:
            p = _safe_float(lvl.get("price"))
            s = _safe_float(lvl.get("size"))
            if p is not None and s is not None and 0.0 < p < 1.0 and s > 0.0:
                new_bids[p] = s

        new_asks: dict[float, float] = {}
        for lvl in raw_asks:
            p = _safe_float(lvl.get("price"))
            s = _safe_float(lvl.get("size"))
            if p is not None and s is not None and 0.0 < p < 1.0 and s > 0.0:
                new_asks[p] = s

        self._bid_levels = self._ask_levels = self._prices = None
        self.bids = new_bids
        self.asks = new_asks
        self.best_bid = max(self.bids.keys()) if self.bids else None
        self.best_ask = min(self.asks.keys()) if self.asks else None
        self.exchange_ts_ms = exchange_ts_ms
        self.recv_ts_ns = recv_ts_ns
        self.conn_id = conn_id
        self.dirty = True

    def _touch(self, bid, ask):
        # On the CLOB wire 0 for best_bid and 1 for best_ask mean
        # *empty side*, not broken subscription or a tradable price.
        if bid is not None and 0 <= bid < 1:
            if bid == 0:
                self.bids.clear()
                self._bid_levels = None
            elif self.best_bid is None or bid < self.best_bid or self._bid_levels is None:
                for price in [p for p in self.bids if p > bid + 1e-9]:
                    del self.bids[price]
                    self._bid_levels = None
            self.best_bid = bid or None
        if ask is not None and 0 < ask <= 1:
            if ask == 1:
                self.asks.clear()
                self._ask_levels = None
            elif self.best_ask is None or ask > self.best_ask or self._ask_levels is None:
                for price in [p for p in self.asks if p < ask - 1e-9]:
                    del self.asks[price]
                    self._ask_levels = None
            self.best_ask = ask if ask < 1 else None

    def apply_price_change(
        self,
        *,
        side: str,
        price: float | None,
        size: float | None,
        best_bid: float | None = None,
        best_ask: float | None = None,
        exchange_ts_ms: int,
        recv_ts_ns: int,
        conn_id: str,
    ) -> None:
        side_u = side.upper()
        if price is not None and 0.0 < price < 1.0 and size is not None and size >= 0.0:
            if side_u in ("BUY", "BID"):
                book = self.bids
            elif side_u in ("SELL", "ASK"):
                book = self.asks
            else:
                book = None
            if book is not None:
                if book is self.bids:
                    if (
                        not self._bid_levels
                        or len(self._bid_levels) < 10
                        or price >= self._bid_levels[-1].price
                    ):
                        self._bid_levels = None
                elif (
                    not self._ask_levels
                    or len(self._ask_levels) < 10
                    or price <= self._ask_levels[-1].price
                ):
                    self._ask_levels = None
                if size <= 1e-12:
                    book.pop(price, None)
                else:
                    book[price] = size
        self._touch(best_bid, best_ask)
        if best_bid is None:
            self.best_bid = max(self.bids, default=None)
        if best_ask is None:
            self.best_ask = min(self.asks, default=None)
        self.exchange_ts_ms = exchange_ts_ms
        self.recv_ts_ns = recv_ts_ns
        self.conn_id = conn_id
        self.dirty = True

    def apply_best_bid_ask(
        self,
        best_bid: float | None,
        best_ask: float | None,
        *,
        exchange_ts_ms: int,
        recv_ts_ns: int,
        conn_id: str,
    ) -> None:
        self._touch(best_bid, best_ask)
        self.exchange_ts_ms = exchange_ts_ms
        self.recv_ts_ns = recv_ts_ns
        self.conn_id = conn_id
        self.dirty = True

    def to_leg_book(self, top_n: int = 10) -> LegBook:
        # Cache immutable top-ten tuples only. A deep level change still advances
        # the receipt clock, and may later enter the top ten after a deletion.
        bid_lvls = self._bid_levels if top_n == 10 else None
        ask_lvls = self._ask_levels if top_n == 10 else None
        if bid_lvls is None:
            bid_lvls = tuple(
                BookLevel(p, self.bids[p]) for p in sorted(self.bids, reverse=True)[:top_n]
            )
        if ask_lvls is None:
            ask_lvls = tuple(BookLevel(p, self.asks[p]) for p in sorted(self.asks)[:top_n])
        old = self._prices
        if top_n == 10:
            if (
                old is not None
                and old.bids is bid_lvls
                and old.asks is ask_lvls
                and old.best_bid == self.best_bid
                and old.best_ask == self.best_ask
            ):
                return LegBook(
                    self.leg_position_id,
                    bid_lvls,
                    ask_lvls,
                    self.best_bid,
                    self.best_ask,
                    old.vwap_mid_100,
                    old.vwap_mid_250,
                    old.microprice,
                    old.bid_depth_100,
                    old.ask_depth_100,
                    old.spread,
                    self.last_trade_price,
                    self.tick_size,
                    self.exchange_ts_ms,
                    self.recv_ts_ns,
                    self.conn_id,
                )
            self._bid_levels, self._ask_levels = bid_lvls, ask_lvls
        l2_bb = bid_lvls[0].price if bid_lvls else None
        l2_ba = ask_lvls[0].price if ask_lvls else None
        # Authoritative best_bid / best_ask always takes precedence over lagging L2 levels
        bb = self.best_bid if self.best_bid is not None else l2_bb
        ba = self.best_ask if self.best_ask is not None else l2_ba
        l2_bid_synced = l2_bb is not None and bb is not None and abs(l2_bb - bb) <= 1e-6
        l2_ask_synced = l2_ba is not None and ba is not None and abs(l2_ba - ba) <= 1e-6
        bb_sz = bid_lvls[0].size if l2_bid_synced else 0.0
        ba_sz = ask_lvls[0].size if l2_ask_synced else 0.0

        micro: float | None = None
        spread: float | None = None
        if bb is not None and ba is not None and ba > bb:
            spread = ba - bb
            if (bb_sz + ba_sz) > 0.0 and l2_bid_synced and l2_ask_synced:
                micro = (bb * ba_sz + ba * bb_sz) / (bb_sz + ba_sz)
            else:
                micro = 0.5 * (bb + ba)

        vwap_bid_100, bid_depth_100 = compute_vwap_price(bid_lvls, 100.0)
        vwap_ask_100, ask_depth_100 = compute_vwap_price(ask_lvls, 100.0)
        if (
            l2_bid_synced
            and l2_ask_synced
            and vwap_bid_100 is not None
            and vwap_ask_100 is not None
        ):
            vwap_mid_100 = 0.5 * (vwap_bid_100 + vwap_ask_100)
        else:
            vwap_mid_100 = micro

        vwap_bid_250, _ = compute_vwap_price(bid_lvls, 250.0)
        vwap_ask_250, _ = compute_vwap_price(ask_lvls, 250.0)
        if (
            l2_bid_synced
            and l2_ask_synced
            and vwap_bid_250 is not None
            and vwap_ask_250 is not None
        ):
            vwap_mid_250 = 0.5 * (vwap_bid_250 + vwap_ask_250)
        else:
            vwap_mid_250 = vwap_mid_100

        out = LegBook(
            leg_position_id=self.leg_position_id,
            bids=bid_lvls,
            asks=ask_lvls,
            best_bid=bb,
            best_ask=ba,
            vwap_mid_100=vwap_mid_100,
            vwap_mid_250=vwap_mid_250,
            microprice=micro,
            bid_depth_100=bid_depth_100,
            ask_depth_100=ask_depth_100,
            spread=spread,
            last_trade_price=self.last_trade_price,
            tick_size=self.tick_size,
            exchange_ts_ms=self.exchange_ts_ms,
            recv_ts_ns=self.recv_ts_ns,
            conn_id=self.conn_id,
        )
        if top_n == 10:
            self._prices = out
        return out


@lru_cache(maxsize=4096)
def _inv(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    v = round(1.0 - float(val), 6)
    return v if 0.0 < v < 1.0 else None


def _mirror_100(levels: tuple[BookLevel, ...], touch: float) -> float | None:
    # Same arithmetic/order as compute_vwap_price, but don't allocate a
    # ten-level mirror for every tick. Inversion changes notional weights.
    if not levels or abs((_inv(levels[0].price) or -1) - touch) > 1e-6:
        return None
    rem = 100.0
    total = shares = 0.0
    for level in levels:
        price = _inv(level.price)
        if price is None or level.size <= 0:
            continue
        take = min(rem, price * level.size)
        total += take
        shares += take / price
        rem -= take
        if rem <= 1e-9:
            break
    return total / shares if shares > 0 else None


def mirrored_jump_mid(book: LegBook) -> float | None:
    """Exact bounded $100 midpoint for the jump monitor only, never a quote."""
    bid, ask = _inv(book.best_ask), _inv(book.best_bid)
    if bid is None or ask is None or bid >= ask:
        return None
    b = _mirror_100(book.asks, bid)
    a = _mirror_100(book.bids, ask)
    if b is None or a is None:
        # Use the authoritative implementation for incomplete/lagging L2.
        return bounded_book_mid(mirror_leg_book(book, "jump"))
    return min(ask, max(bid, (b + a) * 0.5))


def mirror_leg_book(book: LegBook, target_position_id: str) -> LegBook:
    """Exact Polymarket CTF binary complement mirror: NO_bid = 1 - YES_ask, NO_ask = 1 - YES_bid."""

    bb = _inv(book.best_ask)
    ba = _inv(book.best_bid)
    # Mirror full L2 levels when present (live WS), preserving descending bids / ascending asks
    bids = tuple(
        BookLevel(price=p, size=lvl.size) for lvl in book.asks if (p := _inv(lvl.price)) is not None
    )
    asks = tuple(
        BookLevel(price=p, size=lvl.size) for lvl in book.bids if (p := _inv(lvl.price)) is not None
    )
    spread = round(ba - bb, 6) if (bb is not None and ba is not None and ba > bb) else None
    if bids or asks:
        l2_bb = bids[0].price if bids else None
        l2_ba = asks[0].price if asks else None
        l2_bid_synced = l2_bb is not None and bb is not None and abs(l2_bb - bb) <= 1e-6
        l2_ask_synced = l2_ba is not None and ba is not None and abs(l2_ba - ba) <= 1e-6
        bb_sz = bids[0].size if l2_bid_synced else 0.0
        ba_sz = asks[0].size if l2_ask_synced else 0.0
        micro: float | None = None
        if bb is not None and ba is not None and ba > bb:
            if (bb_sz + ba_sz) > 0.0 and l2_bid_synced and l2_ask_synced:
                micro = (bb * ba_sz + ba * bb_sz) / (bb_sz + ba_sz)
            else:
                micro = 0.5 * (bb + ba)
        vwap_b100, bid_d100 = compute_vwap_price(bids, 100.0)
        vwap_a100, ask_d100 = compute_vwap_price(asks, 100.0)
        vwap100 = (
            0.5 * (vwap_b100 + vwap_a100)
            if (l2_bid_synced and l2_ask_synced and vwap_b100 is not None and vwap_a100 is not None)
            else micro
        )
        vwap_b250, _ = compute_vwap_price(bids, 250.0)
        vwap_a250, _ = compute_vwap_price(asks, 250.0)
        vwap250 = (
            0.5 * (vwap_b250 + vwap_a250)
            if (l2_bid_synced and l2_ask_synced and vwap_b250 is not None and vwap_a250 is not None)
            else vwap100
        )
    else:
        micro = _inv(book.microprice)
        vwap100 = _inv(book.vwap_mid_100)
        vwap250 = _inv(book.vwap_mid_250)
        bid_d100 = book.ask_depth_100
        ask_d100 = book.bid_depth_100

    return LegBook(
        leg_position_id=str(target_position_id),
        bids=bids,
        asks=asks,
        best_bid=bb,
        best_ask=ba,
        vwap_mid_100=vwap100,
        vwap_mid_250=vwap250,
        microprice=micro,
        bid_depth_100=bid_d100,
        ask_depth_100=ask_d100,
        spread=spread,
        last_trade_price=_inv(book.last_trade_price),
        tick_size=book.tick_size,
        exchange_ts_ms=book.exchange_ts_ms,
        recv_ts_ns=book.recv_ts_ns,
        observed_ts_ns=book.observed_ts_ns,
        ws_verified_ns=book.ws_verified_ns,
        conn_id=book.conn_id,
    )


def leg_book_to_snapshot_record(book: LegBook, *, now_ns: int, trigger: str) -> dict[str, Any]:
    age_ms = max(0.0, (now_ns - book.recv_ts_ns) / 1e6) if book.recv_ts_ns > 0 else float("inf")
    return {
        "leg_position_id": book.leg_position_id,
        "best_bid": book.best_bid,
        "best_ask": book.best_ask,
        "vwap_mid_100": book.vwap_mid_100,
        "vwap_mid_250": book.vwap_mid_250,
        "microprice": book.microprice,
        "bid_depth_100": book.bid_depth_100,
        "ask_depth_100": book.ask_depth_100,
        "spread": book.spread,
        "last_trade_price": book.last_trade_price,
        "tick_size": book.tick_size,
        "book_age_ms": age_ms if math.isfinite(age_ms) else None,
        "ws_verified_ns": book.ws_verified_ns,
        "trigger": trigger,
        "exchange_ts_ms": book.exchange_ts_ms,
        "recv_ts_ns": book.recv_ts_ns or now_ns,
        "write_ts_ns": now_ns,
        "conn_id": book.conn_id,
    }


RawClobCallback = Callable[[str, str, str, Any, int, int, str], None]


class _ClobShard:
    """One CLOB Market WebSocket shard holding up to `tokens_per_socket` subscriptions."""

    def __init__(self, shard_idx: int) -> None:
        self.shard_idx = shard_idx
        self.conn_id = f"clob-{shard_idx}"
        # Desired token -> subscription version. Only the socket task mutates `wired`.
        self.tokens: OrderedDict[str, int] = OrderedDict()
        self.changed = asyncio.Event()
        self.generation = 0
        self.delivery = MarketDelivery()
        self.connected = False
        self.wired: dict[str, int] = {}
        self.retired: set[str] = set()
        self.subscribing: dict[str, int] = {}  # send() may yield before wired is updated
        self.task: asyncio.Task[None] | None = None


class ClobMarketListener:
    """Async multi-socket sharded CLOB Market WS client tracking bounded L2 orderbooks."""

    def __init__(
        self,
        config: FeedsConfig,
        catalog: MarketCatalog,
        *,
        health: FeedHealth | None = None,
        on_raw_message: RawClobCallback | None = None,
        on_book_update: Callable[[LegBook], None] | None = None,
        on_mirror_mid: Callable[[str, int, float | None], None] | None = None,
        on_depth: Callable[[LegBook, str, dict[str, Any], int, str], None] | None = None,
        on_subscription: Callable[[str, str, tuple[str, ...]], None] | None = None,
        on_book_gap: Callable[[tuple[str, ...], int, str], None] | None = None,
        on_market_resolved: Callable[[str, dict[str, Any], int], None] | None = None,
    ) -> None:
        self.config = config
        self.catalog = catalog
        self.health = health
        self.on_raw_message = on_raw_message
        self.on_book_update = on_book_update
        self.on_mirror_mid = on_mirror_mid
        self.on_depth = on_depth
        self.on_subscription = on_subscription
        self.on_book_gap = on_book_gap
        self._subscription_version = 0
        # Catalog entries can be evicted before the socket. Preserve actual source
        # identity for gap invalidation even when the metadata mapping is gone.
        self._book_owner: dict[str, str] = {}
        self.ignored_before_snapshot = 0
        self.book_invalidations = 0
        self.evictions = self.prefetch_skipped = self.dwell_skipped = 0
        self.rerouted = self.forced_rotations = 0
        self.empty_side_updates = self.two_sided_recoveries = 0
        self._one_sided: set[str] = set()
        self.on_market_resolved = on_market_resolved

        self._books: OrderedDict[str, OrderBookState] = OrderedDict()  # keyed by leg_position_id
        self._tokens_per_socket = max(1, int(config.clob_ws_tokens_per_socket))
        self._max_sockets = max(1, int(config.clob_ws_max_sockets))
        self._max_capacity = min(
            max(1, int(config.clob_ws_max_tracked_legs)),
            self._tokens_per_socket * self._max_sockets,
        )
        self._shards: list[_ClobShard] = [_ClobShard(0)]
        self._token_to_shard: OrderedDict[str, int] = OrderedDict()  # LRU by latest RFQ touch
        self._token_sub_mono: dict[str, float] = {}  # clob_id -> monotonic subscribe timestamp
        self._min_evict_dwell_s: float = 120.0
        self._resolved_tokens: OrderedDict[str, None] = OrderedDict()
        self._max_resolved_tokens = 50_000
        self._stop_event = asyncio.Event()
        self._running = False

        self.frames_received: int = 0
        self.reconnects: int = 0
        self.unsubscribed_resolved: int = 0
        self.last_msg_ts_ns: int = 0

    def stop(self) -> None:
        self._stop_event.set()

    def _invalidate(self, tokens: Sequence[str], reason: str) -> None:
        affected: set[str] = set()
        for token in tokens:
            pid = self._book_owner.pop(token, None)
            if pid is None:
                continue
            state = self._books.get(pid)
            if state is None or state.clob_token_id != token:
                continue
            del self._books[pid]
            self._one_sided.discard(pid)
            self.book_invalidations += 1
            affected.add(pid)
            comp = self.catalog.get_complement_position_id(pid)
            if comp is not None:
                affected.add(comp)
        if affected:
            if self.health:
                self.health.record("book_gap", reason=reason, positions=len(affected))
            if self.on_book_gap:
                self.on_book_gap(tuple(sorted(affected)), time.time_ns(), reason)

    def _disconnect(self, shard: _ClobShard, generation: int) -> None:
        # Synchronous: no book may be used during close handshakes or backoff.
        if generation != shard.generation or not shard.connected:
            return
        shard.connected = False
        if self.health and shard.conn_id in self.health.connections:
            self.health.record("delivery_final", shard.conn_id, **shard.delivery.sample())
        shard.delivery = MarketDelivery()
        shard.wired.clear()
        shard.subscribing.clear()
        shard.retired.clear()
        self._invalidate(tuple(shard.tokens), "disconnect")

    def _spawn_shard_if_running(self, shard: _ClobShard) -> None:
        if self._running and shard.task is None and not self._stop_event.is_set():
            shard.task = asyncio.create_task(self._shard_loop(shard), name=shard.conn_id)

    def _assign_token_to_shard(
        self, clob_id: str, *, prefetch: bool = False, protected: dict[str, None] | None = None
    ) -> bool:
        if not clob_id or clob_id in self._resolved_tokens:
            return False
        if clob_id in self._token_to_shard:
            if not prefetch:
                self._token_to_shard.move_to_end(clob_id)
            return False

        # The server doesn't tag frames with subscription versions. Don't force
        # a whole socket (and all its jump histories) to restart just because
        # the oldest LRU slot happens to be on this token's previous socket.
        def clean(sh):
            return (
                clob_id not in sh.retired
                and clob_id not in sh.wired
                and clob_id not in sh.subscribing
            )

        target_shard = fallback = None
        if len(self._token_to_shard) < self._max_capacity:
            # Unopened sockets have zero load. Stripe admission order across
            # sockets, never move a live subscription just to rebalance counts.
            for sh in self._shards:
                if len(sh.tokens) >= self._tokens_per_socket:
                    continue
                if not clean(sh):
                    fallback = sh
                elif target_shard is None or len(sh.tokens) < len(target_shard.tokens):
                    target_shard = sh
            if (target_shard is None or target_shard.tokens) and len(
                self._shards
            ) < self._max_sockets:
                target_shard = _ClobShard(len(self._shards))
                self._shards.append(target_shard)
                self._spawn_shard_if_running(target_shard)
        now_m = time.monotonic()
        if target_shard is None:
            if prefetch:
                # No LRU promotions, evictions or reconnects for optional inputs.
                self.prefetch_skipped += 1
                return False
            # Bounded scan. An ineligible oldest slot must not head-of-line
            # block every other shard. Fall back to the original safety fence
            # when only an already-used socket can serve a required token.
            victim = first = None
            for index, (token, owner) in enumerate(self._token_to_shard.items()):
                if index == 128:
                    break
                if protected and token in protected:
                    continue
                if now_m - self._token_sub_mono.get(token, 0.0) < self._min_evict_dwell_s:
                    continue
                sh = self._shards[owner]
                if clean(sh):
                    target_shard, victim = sh, token
                    break
                if fallback is None:
                    fallback, first = sh, token
            if target_shard is None:
                if fallback is None:
                    self.dwell_skipped += 1
                    return False
                target_shard, victim = fallback, first
            if victim is not None:
                del self._token_to_shard[victim]
                self._token_sub_mono.pop(victim, None)
                self._invalidate([victim], "eviction")
                target_shard.tokens.pop(victim)
                self.evictions += 1
        if fallback is not None and target_shard is not fallback:
            self.rerouted += 1

        self._subscription_version += 1
        target_shard.tokens[clob_id] = self._subscription_version
        self._token_to_shard[clob_id] = target_shard.shard_idx
        self._token_sub_mono[clob_id] = now_m
        target_shard.changed.set()
        return True

    def request_subscribe_position_ids(
        self, position_ids: Sequence[str], *, prefetch: bool = False
    ) -> int:
        """Schedule CLOB WS subscriptions for active (unresolved) leg position IDs."""
        added = 0
        dedup = bool(self.config.clob_ws_dedup_complements)
        required = {}
        for pid in position_ids:
            pid_s = str(pid)
            if self.catalog.get_leg_resolution(pid_s) is not None:
                continue
            if not self.catalog.has_clob_mapping(pid_s):
                continue
            target_pid = pid_s
            if dedup:
                comp_pid = self.catalog.get_complement_position_id(pid_s)
                if comp_pid is not None and self.catalog.has_clob_mapping(comp_pid):
                    if self.catalog.get_leg_resolution(comp_pid) is not None:
                        continue
                    comp_clob = self.catalog.get_clob_token_id(comp_pid)
                    direct_clob = self.catalog.get_clob_token_id(pid_s)
                    if comp_clob in self._token_to_shard:
                        # Complement already subscribed -> pin it hot; get_leg_book mirrors exact 1-p book
                        if not prefetch:
                            required[comp_clob] = None
                            self._token_to_shard.move_to_end(comp_clob)
                        continue
                    if direct_clob not in self._token_to_shard:
                        # Pick deterministic canonical token per binary market -> 2x effective socket capacity
                        target_pid = pid_s if pid_s <= comp_pid else comp_pid
            clob_id = self.catalog.get_clob_token_id(target_pid)
            required[clob_id] = None
        # Protect every current ticket leg before touching any LRU victim.
        for clob_id in required:
            if self._assign_token_to_shard(clob_id, prefetch=prefetch, protected=required):
                added += 1
        return added

    def _mark_resolved_token(self, clob_id: str) -> None:
        if not clob_id:
            return
        self._resolved_tokens[clob_id] = None
        self._resolved_tokens.move_to_end(clob_id)
        while len(self._resolved_tokens) > self._max_resolved_tokens:
            self._resolved_tokens.popitem(last=False)

    def unsubscribe_clob_tokens(
        self, clob_ids: Sequence[str], *, mark_resolved: bool = True
    ) -> int:
        """Unsubscribe CLOB tokens on their shard socket, evict books, and guard against re-sub."""
        removed = 0
        for raw_id in clob_ids:
            clob_id = str(raw_id)
            if not clob_id:
                continue
            if mark_resolved:
                self._mark_resolved_token(clob_id)
            self._invalidate([clob_id], "resolved" if mark_resolved else "unsubscribe")
            shard_idx = self._token_to_shard.pop(clob_id, None)
            self._token_sub_mono.pop(clob_id, None)
            if shard_idx is None:
                continue
            shard = self._shards[shard_idx]
            shard.tokens.pop(clob_id, None)
            shard.changed.set()
            removed += 1
            if mark_resolved:
                self.unsubscribed_resolved += 1
        return removed

    def unsubscribe_position_ids(
        self, position_ids: Sequence[str], *, mark_resolved: bool = True
    ) -> int:
        """Unsubscribe Exchange v3 position IDs from CLOB WS and evict their in-memory books."""
        clob_ids: list[str] = []
        for pid in position_ids:
            pid_s = str(pid)
            clob_id = self.catalog.get_clob_token_id(pid_s)
            if clob_id:
                clob_ids.append(clob_id)
        return self.unsubscribe_clob_tokens(clob_ids, mark_resolved=mark_resolved)

    def unsubscribe_condition(self, condition_id: str, *, mark_resolved: bool = True) -> int:
        """Unsubscribe every leg token belonging to a resolved market condition ID."""
        if not condition_id:
            return 0
        pids = self.catalog.get_positions_for_condition(condition_id)
        return self.unsubscribe_position_ids(pids, mark_resolved=mark_resolved)

    def get_leg_book(self, leg_position_id: str) -> LegBook | None:
        return self.book_source(leg_position_id)[1]

    def has_direct_book(self, pid: str) -> bool:
        return pid in self._books

    def book_source(
        self, leg_position_id: str, *, views: dict[str, LegBook] | None = None
    ) -> tuple[str, LegBook | None]:
        """Return the selected physical source and the direct or mirrored pricing view."""
        pid_s = str(leg_position_id)
        if (
            self.catalog.get_clob_token_id(pid_s) in self._resolved_tokens
            or self.catalog.get_leg_resolution(pid_s) is not None
        ):
            return pid_s, None
        direct = self._books.get(pid_s)
        if direct and self.catalog.get_clob_token_id(pid_s) != direct.clob_token_id:
            direct = None
        comp_pid = self.catalog.get_complement_position_id(pid_s)
        comp = self._books.get(comp_pid) if comp_pid is not None else None
        if comp and self.catalog.get_clob_token_id(comp_pid) != comp.clob_token_id:
            comp = None
        if direct is not None and (comp is None or direct.recv_ts_ns >= comp.recv_ts_ns):
            self._books.move_to_end(pid_s)
            return pid_s, direct.to_leg_book() if views is None else views[pid_s]
        if comp is not None and comp_pid is not None:
            self._books.move_to_end(comp_pid)
            return comp_pid, mirror_leg_book(
                comp.to_leg_book() if views is None else views[comp_pid], pid_s
            )
        return pid_s, None

    def quote_book(
        self, pid: str, cut_ns: int, *, views: dict[str, LegBook] | None = None
    ) -> tuple[str, LegBook | None]:
        """Freeze the selected physical socket's health, never mutate cached depth."""
        physical, book = self.book_source(pid, views=views)
        if book is None:
            return physical, None
        state = self._books[physical]
        token = state.clob_token_id
        idx = self._token_to_shard.get(token)
        sh = self._shards[idx] if idx is not None else None
        ok = bool(
            self.health
            and sh
            and sh.connected
            and state.delivery_valid
            and not sh.delivery.backed_up()
            and book.conn_id == sh.conn_id
            and token in sh.tokens
            and sh.wired.get(token) == sh.tokens[token]
            and 0 < book.recv_ts_ns <= cut_ns
            and book.observed_ts_ns <= cut_ns
            and self.health.quote_healthy(sh.conn_id, sh.generation, token, cut_ns)
        )
        return physical, replace(book, ws_verified_ns=cut_ns if ok else 0)

    def get_dirty_books(self, *, clear_dirty: bool = True) -> list[LegBook]:
        out: list[LegBook] = []
        for state in self._books.values():
            if state.dirty:
                out.append(state.to_leg_book())
                if clear_dirty:
                    state.dirty = False
        return out

    def delivery_sample(self) -> dict:
        rows = {}
        for sh in self._shards:
            if sh.connected:
                c = self.health.connections.get(sh.conn_id) if self.health else None
                rows[sh.conn_id] = dict(
                    generation=sh.generation,
                    wired=len(sh.wired),
                    blocked=bool(c and c.delivery_block_ns is not None) or sh.delivery.backed_up(),
                    **sh.delivery.sample(),
                )
        return rows

    def count_stale_legs(self, now_ns: int, stale_ms: float = 60_000.0) -> int:
        stale = 0
        for state in self._books.values():
            if state.recv_ts_ns <= 0 or (now_ns - state.recv_ts_ns) / 1e6 > stale_ms:
                stale += 1
        return stale

    @property
    def tracked_book_count(self) -> int:
        return len(self._books)

    @property
    def active_shard_count(self) -> int:
        return len(self._shards)

    @property
    def subscribed_token_count(self) -> int:
        return len(self._token_to_shard)

    async def run(self) -> None:
        self._running = True
        try:
            for sh in list(self._shards):
                self._spawn_shard_if_running(sh)
            await self._stop_event.wait()
        finally:
            self._running = False
            tasks = [sh.task for sh in self._shards if sh.task is not None]
            for t in tasks:
                if not t.done():
                    t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            for sh in self._shards:
                sh.task = None

    async def _shard_loop(self, shard: _ClobShard) -> None:
        backoff = self.config.reconnect_min_backoff_s
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                if self.health:
                    self.health.attempt(shard.conn_id)
                await self._run_shard_connection(shard)
                backoff = self.config.reconnect_min_backoff_s
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Reset backoff if the socket lived healthily for >= 30s before dropping
                if (time.monotonic() - t0) >= 30.0:
                    backoff = self.config.reconnect_min_backoff_s
                self.reconnects += 1
                delay = min(self.config.reconnect_max_backoff_s, backoff) + random.uniform(0.0, 0.5)
                if self.health:
                    self.health.disconnected(shard.conn_id, exc, delay)
                log.warning(
                    "[%s] CLOB WS disconnected (%s); reconnecting in %.2fs",
                    shard.conn_id,
                    exc,
                    delay,
                )
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                    return
                except TimeoutError:
                    pass
                backoff = min(self.config.reconnect_max_backoff_s, backoff * 2.0)

    async def _run_shard_connection(self, shard: _ClobShard) -> None:
        conn_id = shard.conn_id
        send_lock = asyncio.Lock()
        while not shard.tokens:
            shard.changed.clear()
            await shard.changed.wait()
        shard.generation += 1
        generation = shard.generation

        async def _safe_send(ws_sock: Any, payload_str: str) -> None:
            async with send_lock:
                await ws_sock.send(payload_str)

        async with connect(
            self.config.clob_ws_url,
            create_connection=TimedMarketConnection,
            ping_interval=None,
            close_timeout=5.0,
            max_size=8 * 1024 * 1024,
        ) as ws:
            if self.health:
                self.health.record("connected", conn_id)
            shard.delivery = MarketDelivery(ws.pending_ns)
            shard.connected = True
            ping_task = sub_task = None
            try:
                # Subscribe BEFORE the first PING; pace initial snapshot bursts.
                batch_size = max(1, self.config.clob_ws_subscribe_batch_size)
                initial = list(shard.tokens.items())
                initialized = False
                for i in range(0, len(initial), batch_size):
                    if i:
                        await asyncio.sleep(0.05)
                    batch = {
                        t: v for t, v in initial[i : i + batch_size] if shard.tokens.get(t) == v
                    }
                    if batch:
                        await self._subscribe(ws, shard, _safe_send, batch, initialized)
                        initialized = True
                log.info("[%s] Subscribed to %d CLOB leg tokens", conn_id, len(shard.wired))
                ping_task = asyncio.create_task(self._ping_loop(ws, shard, _safe_send))
                sub_task = asyncio.create_task(
                    self._dynamic_subscribe_loop(
                        ws, shard, _safe_send, already_initialized=initialized
                    )
                )
                # Expect at least a text "PONG" within 35s since we send text "PING" every 10s
                recv_timeout = max(25.0, self.config.clob_ws_ping_interval_s * 3.5)
                # recv() needn't yield while a socket has queued data. Bound
                # each shard's turn even during a reconnect or price burst.
                yield_at = time.monotonic() + 0.002
                while not self._stop_event.is_set():
                    if time.monotonic() >= yield_at:
                        await asyncio.sleep(0)
                        yield_at = time.monotonic() + 0.002
                    try:
                        async with asyncio.timeout(recv_timeout):
                            raw = await ws.recv()
                    except TimeoutError as exc:
                        raise ConnectionError(
                            f"CLOB WS silent freeze (no PONG/data in {recv_timeout:.0f}s)"
                        ) from exc
                    except ConnectionClosed as exc:
                        code = exc.rcvd.code if exc.rcvd else None
                        raise ConnectionError(f"CLOB WS closed: code={code}") from exc

                    recv_ts_ns = time.time_ns()
                    if not shard.delivery.dequeue() and self.health:
                        self.health.delivery_fault(conn_id, generation, "local_queue")
                    self.last_msg_ts_ns = recv_ts_ns
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    if raw == "PONG" or raw == "PING":
                        if raw == "PONG" and self.health:
                            self.health.pong(conn_id)
                        continue
                    self._handle_raw_text(raw, recv_ts_ns, conn_id, generation=generation)
            finally:
                self._disconnect(shard, generation)
                tasks = [t for t in (ping_task, sub_task) if t is not None]
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def _ping_loop(
        self,
        ws: Any,
        shard: _ClobShard,
        safe_send: Callable[[Any, str], Any],
    ) -> None:
        """Application-level text 'PING' every 10s per Polymarket CLOB WS spec (serialized via send_lock)."""
        conn_id = shard.conn_id
        generation = shard.generation
        try:
            while not self._stop_event.is_set():
                await asyncio.sleep(self.config.clob_ws_ping_interval_s)
                try:
                    if self.health:
                        self.health.ping(conn_id)
                    await safe_send(ws, "PING")
                except Exception as exc:
                    self._disconnect(shard, generation)
                    if self.health:
                        self.health.record("ping_failed", conn_id, error=type(exc).__name__)
                    log.warning(
                        "[%s] CLOB text PING send error (%s); forcing reconnect", conn_id, exc
                    )
                    with contextlib.suppress(Exception):
                        await ws.close(code=1011, reason="ping send failed")
                    return
        except asyncio.CancelledError:
            return

    async def _subscribe(
        self, ws, shard, safe_send, batch: dict[str, int], initialized: bool
    ) -> None:
        # The venue doesn't echo subscription versions. Reusing a token on this
        # socket could accept a delayed old snapshot. Re-open just this shard.
        if shard.retired.intersection(batch):
            self.forced_rotations += 1
            raise ConnectionError("Subscription version changed; fresh socket required")
        tokens = list(batch)
        message = {"assets_ids": tokens, "custom_feature_enabled": True}
        message.update({"operation": "subscribe"} if initialized else {"type": "market"})
        shard.subscribing = batch
        try:
            await safe_send(ws, json.dumps(message, separators=(",", ":")))
        finally:
            shard.subscribing = {}
        shard.wired.update(batch)
        if self.on_subscription:
            self.on_subscription(shard.conn_id, "subscribe", tuple(tokens))
        if self.health:
            self.health.subscribed(shard.conn_id, tokens)

    async def _dynamic_subscribe_loop(
        self,
        ws: Any,
        shard: _ClobShard,
        safe_send: Callable[[Any, str], Any],
        *,
        already_initialized: bool,
    ) -> None:
        # Reconcile desired vs sent versions. Queued subscribe/unsubscribe pairs
        # must never resurrect resolved or evicted tokens on the next socket.
        size = max(1, self.config.clob_ws_subscribe_batch_size)
        generation = shard.generation
        try:
            while not self._stop_event.is_set():
                await shard.changed.wait()
                await asyncio.sleep(0.25)
                shard.changed.clear()
                removed = [t for t, v in shard.wired.items() if shard.tokens.get(t) != v]
                for i in range(0, len(removed), size):
                    batch = removed[i : i + size]
                    await safe_send(
                        ws, json.dumps({"assets_ids": batch, "operation": "unsubscribe"})
                    )
                    for token in batch:
                        del shard.wired[token]
                    shard.retired.update(batch)
                    if self.on_subscription:
                        self.on_subscription(shard.conn_id, "unsubscribe", tuple(batch))
                    if self.health:
                        self.health.connections[shard.conn_id].awaiting.difference_update(batch)
                        self.health.record("unsubscribe", shard.conn_id, count=len(batch))
                if len(shard.retired) > 4096:
                    raise ConnectionError("Rotating shard after subscription churn")
                added = [(t, v) for t, v in shard.tokens.items() if t not in shard.wired]
                for i in range(0, len(added), size):
                    if i:
                        await asyncio.sleep(0.05)
                    current = {t: v for t, v in added[i : i + size] if shard.tokens.get(t) == v}
                    if current:
                        await self._subscribe(ws, shard, safe_send, current, already_initialized)
                        already_initialized = True
        except Exception as exc:
            self._disconnect(shard, generation)
            if self.health:
                self.health.record("subscription_failed", shard.conn_id, error=type(exc).__name__)
            log.warning("[%s] Dynamic subscription failed: %s", shard.conn_id, exc)
            with contextlib.suppress(Exception):
                await ws.close(code=1011, reason="subscription failed")

    def _accepts(self, token: str, conn_id: str, generation: int | None) -> bool:
        owner = self._token_to_shard.get(token)
        if owner is None:
            return False
        shard = self._shards[owner]
        if shard.conn_id != conn_id:
            return False
        if self.catalog.get_clob_token_id(self.catalog.get_position_id_for_clob(token)) != token:
            return False
        if generation is None:
            # Direct frame injection is used only by offline fixtures before run().
            return not self._running and shard.generation == 0
        return (
            shard.connected
            and generation == shard.generation
            and shard.wired.get(token) == shard.tokens[token]
        )

    def _delta_book(
        self, token: str, conn_id: str, generation: int | None
    ) -> OrderBookState | None:
        if not self._accepts(token, conn_id, generation):
            return None
        pid = self._book_owner.get(token)
        state = self._books.get(pid) if pid is not None else None
        if state is None or state.clob_token_id != token:
            self.ignored_before_snapshot += 1
            return None
        return state

    def _get_or_create_book(self, clob_token_id: str) -> OrderBookState:
        pid = self.catalog.get_position_id_for_clob(clob_token_id)
        if self._book_owner.get(clob_token_id, pid) != pid:
            self._invalidate([clob_token_id], "remapped")
        state = self._books.get(pid)
        if state is not None and state.clob_token_id != clob_token_id:
            self._invalidate([state.clob_token_id], "remapped")
            state = None
        if state is None:
            self._book_owner[clob_token_id] = pid
            state = OrderBookState(leg_position_id=pid, clob_token_id=clob_token_id)
            self._books[pid] = state
            # The subscription LRU is the sole eviction authority.
        else:
            self._books.move_to_end(pid)
        return state

    def _handle_raw_text(
        self, raw_text: str, recv_ts_ns: int, conn_id: str, *, generation: int | None = None
    ) -> None:
        try:
            payload = _orjson.loads(raw_text) if _orjson is not None else json.loads(raw_text)
        except ValueError as exc:
            if generation is not None:
                raise ConnectionError("Unreadable market frame; continuity unknown") from exc
            return
        self.frames_received += 1

        if self.on_raw_message is not None:
            msg_type = self._classify_clob_msg_type(payload)
            exch_ms = self._extract_exchange_ts_ms(payload)
            self.on_raw_message("clob_ws", conn_id, msg_type, payload, recv_ts_ns, exch_ms, "")

        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict):
                    self._apply_event_dict(item, recv_ts_ns, conn_id, generation=generation)
        elif isinstance(payload, dict):
            self._apply_event_dict(payload, recv_ts_ns, conn_id, generation=generation)

    @staticmethod
    def _classify_clob_msg_type(payload: Any) -> str:
        if isinstance(payload, list):
            if payload and isinstance(payload[0], dict):
                return str(
                    payload[0].get("event_type") or ("book" if "bids" in payload[0] else "batch")
                )
            return "batch"
        if isinstance(payload, dict):
            if payload.get("event_type"):
                return str(payload["event_type"])
            if "price_changes" in payload:
                return "price_change"
            if "bids" in payload or "asks" in payload:
                return "book"
            if "best_bid" in payload and "best_ask" in payload:
                return "best_bid_ask"
        return "clob_event"

    @staticmethod
    def _extract_exchange_ts_ms(payload: Any) -> int:
        obj = (
            payload[0]
            if isinstance(payload, list) and payload and isinstance(payload[0], dict)
            else payload
        )
        if not isinstance(obj, dict):
            return 0
        raw_ts = obj.get("timestamp")
        if isinstance(raw_ts, str):
            if not (raw_ts.isascii() and raw_ts.isdigit() and len(raw_ts) <= 13):
                return 0
            raw_ts = int(raw_ts)
        return raw_ts if type(raw_ts) is int and 0 < raw_ts < 10**13 else 0

    def _delivery(
        self, shard: _ClobShard | None, recv_ns: int, exchange_ms: int, *, snapshot: bool = False
    ) -> bool:
        if shard is None:  # pre-run, offline injection; cannot attest a quote
            return False
        timing = shard.delivery
        skew_ns = recv_ns - exchange_ms * 1_000_000 if exchange_ms else None
        (timing.snapshots if snapshot else timing.increments).add(skew_ns)
        if timing.wait_ns >= MAX_QUEUE_NS:
            # dequeue() already fenced the socket. This message can't prove recovery.
            return False
        if snapshot:
            # A snapshot may be dated at the last change on a quiet book.
            return True
        valid = skew_ns is not None and -FUTURE_TOLERANCE_NS <= skew_ns < MAX_SKEW_NS
        if self.health:
            if valid:
                self.health.delivery_fresh(shard.conn_id, shard.generation)
            else:
                reason = (
                    "missing_timestamp"
                    if skew_ns is None
                    else ("late_increment" if skew_ns >= 0 else "future_increment")
                )
                self.health.delivery_fault(shard.conn_id, shard.generation, reason)
        return valid

    def _emit_book_update(
        self, state: OrderBookState, change: str, values: dict[str, Any], now_ns: int, conn_id: str
    ) -> None:
        if self.on_book_update is None and self.on_depth is None:
            return
        book = state.to_leg_book()
        if change not in ("last_trade_price", "tick_size_change"):
            pid = state.leg_position_id
            if book.best_bid is None or book.best_ask is None:
                self.empty_side_updates += 1
                self._one_sided.add(pid)
            elif book.best_bid < book.best_ask and pid in self._one_sided:
                self.two_sided_recoveries += 1
                self._one_sided.discard(pid)
        if self.on_depth:
            if change == "book":
                values = {"bids": tuple(state.bids.items()), "asks": tuple(state.asks.items())}
            self.on_depth(book, change, values, now_ns, conn_id)
        if self.on_book_update is None or change in ("last_trade_price", "tick_size_change"):
            return
        self.on_book_update(book)
        comp_pid = self.catalog.get_complement_position_id(state.leg_position_id)
        if comp_pid is not None:
            comp_state = self._books.get(comp_pid)
            if comp_state is None or state.recv_ts_ns > comp_state.recv_ts_ns:
                if self.on_mirror_mid is not None:
                    self.on_mirror_mid(comp_pid, now_ns, mirrored_jump_mid(book))
                else:
                    self.on_book_update(mirror_leg_book(book, comp_pid))

    def _apply_event_dict(
        self, event: dict[str, Any], recv_ts_ns: int, conn_id: str, *, generation: int | None = None
    ) -> None:
        shard = None
        if generation is not None:
            shard = self._shards[int(conn_id.split("-")[-1])]
            if not shard.connected or generation != shard.generation:
                return
        exch_ms = self._extract_exchange_ts_ms(event)
        ev_type = str(event.get("event_type") or "").lower()

        # 1. Full L2 book snapshot
        if ev_type == "book" or ("bids" in event and "asks" in event and "asset_id" in event):
            clob_id = str(event.get("asset_id") or "")
            if not self._accepts(clob_id, conn_id, generation):
                return
            if not isinstance(event.get("bids"), list) or not isinstance(event.get("asks"), list):
                self._invalidate([clob_id], "incomplete_snapshot")
                return
            state = self._get_or_create_book(clob_id)
            state.delivery_valid = self._delivery(shard, recv_ts_ns, exch_ms, snapshot=True)
            state.apply_book_snapshot(
                event.get("bids") or [],
                event.get("asks") or [],
                exchange_ts_ms=exch_ms,
                recv_ts_ns=recv_ts_ns,
                conn_id=conn_id,
            )
            if self.health:
                self.health.snapshot(conn_id, clob_id)
            self._emit_book_update(state, "book", event, recv_ts_ns, conn_id)
            return

        # 2. Incremental price_changes array
        if "price_changes" in event and isinstance(event["price_changes"], list):
            delivery_valid = None
            for ch in event["price_changes"]:
                if not isinstance(ch, dict):
                    continue
                clob_id = str(ch.get("asset_id") or "")
                if not clob_id:
                    continue
                state = self._delta_book(clob_id, conn_id, generation)
                if not state:
                    continue
                side = str(ch.get("side") or "").upper()
                price = _safe_float(ch.get("price"))
                if (
                    side not in ("BUY", "SELL", "BID", "ASK")
                    or not 0 < (price or 0) < 1
                    or (size := _safe_float(ch.get("size"))) is None
                    or size < 0
                ):
                    self._invalidate([clob_id], "bad_delta")
                    continue
                bid, ask = _safe_float(ch.get("best_bid")), _safe_float(ch.get("best_ask"))
                if ("best_bid" in ch and (bid is None or not 0 <= bid < 1)) or (
                    "best_ask" in ch and (ask is None or not 0 < ask <= 1)
                ):
                    self._invalidate([clob_id], "bad_delta")
                    continue
                # One timestamp per event, possibly many accepted changes.
                if delivery_valid is None:
                    delivery_valid = self._delivery(shard, recv_ts_ns, exch_ms)
                state.delivery_valid = delivery_valid
                state.apply_price_change(
                    side=side,
                    price=price,
                    size=size,
                    best_bid=bid,
                    best_ask=ask,
                    exchange_ts_ms=exch_ms,
                    recv_ts_ns=recv_ts_ns,
                    conn_id=conn_id,
                )
                self._emit_book_update(state, "price_change", ch, recv_ts_ns, conn_id)
            return

        # 3. best_bid_ask event
        if ev_type == "best_bid_ask" or (
            "best_bid" in event and "best_ask" in event and "asset_id" in event
        ):
            clob_id = str(event.get("asset_id") or "")
            if not clob_id:
                return
            state = self._delta_book(clob_id, conn_id, generation)
            if state is None:
                return
            bid, ask = _safe_float(event.get("best_bid")), _safe_float(event.get("best_ask"))
            if bid is None or ask is None or not (0 <= bid < ask <= 1):
                self._invalidate([clob_id], "bad_bbo")
                return
            state.delivery_valid = self._delivery(shard, recv_ts_ns, exch_ms)
            state.apply_best_bid_ask(
                bid,
                ask,
                exchange_ts_ms=exch_ms,
                recv_ts_ns=recv_ts_ns,
                conn_id=conn_id,
            )
            self._emit_book_update(state, "best_bid_ask", event, recv_ts_ns, conn_id)
            return

        # 4. last_trade_price
        if ev_type == "last_trade_price" and "asset_id" in event:
            clob_id = str(event["asset_id"])
            p = _safe_float(event.get("price"))
            state = self._delta_book(clob_id, conn_id, generation)
            if state and p is not None and 0.0 < p < 1.0:
                state.last_trade_price = p
                if self.on_depth:
                    self._emit_book_update(state, ev_type, event, recv_ts_ns, conn_id)
            return

        # 5. tick_size_change
        if ev_type == "tick_size_change" and "asset_id" in event:
            clob_id = str(event["asset_id"])
            ts = _safe_float(event.get("new_tick_size") or event.get("tick_size"))
            state = self._delta_book(clob_id, conn_id, generation)
            if state and ts is not None and ts > 0.0:
                state.tick_size = ts
                if self.on_depth:
                    self._emit_book_update(state, ev_type, event, recv_ts_ns, conn_id)
            return

        # 6. market_resolved: notify callback first (so caller can capture final snapshot),
        # then immediately unsubscribe resolved tokens on the wire & evict their books.
        if ev_type == "market_resolved":
            cond_id = str(event.get("market") or event.get("condition_id") or "")
            if self.on_market_resolved is not None:
                self.on_market_resolved(cond_id, event, recv_ts_ns)
            resolved_clob_ids: list[str] = []
            raw_assets = event.get("assets_ids")
            if isinstance(raw_assets, list):
                resolved_clob_ids.extend(str(a) for a in raw_assets if a)
            for k in ("asset_id", "winning_asset_id"):
                val = event.get(k)
                if val:
                    resolved_clob_ids.append(str(val))
            if cond_id:
                for pid in self.catalog.get_positions_for_condition(cond_id):
                    resolved_clob_ids.append(self.catalog.get_clob_token_id(pid))
            if resolved_clob_ids:
                self.unsubscribe_clob_tokens(
                    list(dict.fromkeys(resolved_clob_ids)), mark_resolved=True
                )
