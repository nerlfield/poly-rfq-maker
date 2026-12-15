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
from typing import Any

import websockets
from websockets.exceptions import ConnectionClosed

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None  # type: ignore[assignment]

from poly_rfq.config import FeedsConfig
from poly_rfq.feeds.catalog import MarketCatalog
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

        self.bids = new_bids
        self.asks = new_asks
        self.best_bid = max(self.bids.keys()) if self.bids else None
        self.best_ask = min(self.asks.keys()) if self.asks else None
        self.exchange_ts_ms = exchange_ts_ms
        self.recv_ts_ns = recv_ts_ns
        self.conn_id = conn_id
        self.dirty = True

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
                if size <= 1e-12:
                    book.pop(price, None)
                else:
                    book[price] = size

        if best_bid is not None and 0.0 < best_bid < 1.0:
            self.best_bid = best_bid
            for p in [lvl_p for lvl_p in self.bids if lvl_p > best_bid + 1e-9]:
                self.bids.pop(p, None)
        elif self.bids:
            self.best_bid = max(self.bids.keys())
        else:
            self.best_bid = None

        if best_ask is not None and 0.0 < best_ask < 1.0:
            self.best_ask = best_ask
            for p in [lvl_p for lvl_p in self.asks if lvl_p < best_ask - 1e-9]:
                self.asks.pop(p, None)
        elif self.asks:
            self.best_ask = min(self.asks.keys())
        else:
            self.best_ask = None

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
        if best_bid is not None and 0.0 < best_bid < 1.0:
            self.best_bid = best_bid
            # Prune stale bid levels strictly above the authoritative venue best bid
            for p in [lvl_p for lvl_p in self.bids if lvl_p > best_bid + 1e-9]:
                self.bids.pop(p, None)
        if best_ask is not None and 0.0 < best_ask < 1.0:
            self.best_ask = best_ask
            # Prune stale ask levels strictly below the authoritative venue best ask
            for p in [lvl_p for lvl_p in self.asks if lvl_p < best_ask - 1e-9]:
                self.asks.pop(p, None)
        self.exchange_ts_ms = exchange_ts_ms
        self.recv_ts_ns = recv_ts_ns
        self.conn_id = conn_id
        self.dirty = True

    def to_leg_book(self, top_n: int = 10) -> LegBook:
        sorted_bids = sorted(self.bids.items(), key=lambda kv: kv[0], reverse=True)
        sorted_asks = sorted(self.asks.items(), key=lambda kv: kv[0])
        bid_lvls = tuple(BookLevel(price=p, size=s) for p, s in sorted_bids[:top_n])
        ask_lvls = tuple(BookLevel(price=p, size=s) for p, s in sorted_asks[:top_n])

        l2_bb = sorted_bids[0][0] if sorted_bids else None
        l2_ba = sorted_asks[0][0] if sorted_asks else None
        # Authoritative best_bid / best_ask always takes precedence over lagging L2 levels
        bb = self.best_bid if self.best_bid is not None else l2_bb
        ba = self.best_ask if self.best_ask is not None else l2_ba
        l2_bid_synced = l2_bb is not None and bb is not None and abs(l2_bb - bb) <= 1e-6
        l2_ask_synced = l2_ba is not None and ba is not None and abs(l2_ba - ba) <= 1e-6
        bb_sz = sorted_bids[0][1] if l2_bid_synced else 0.0
        ba_sz = sorted_asks[0][1] if l2_ask_synced else 0.0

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

        return LegBook(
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


def mirror_leg_book(book: LegBook, target_position_id: str) -> LegBook:
    """Exact Polymarket CTF binary complement mirror: NO_bid = 1 - YES_ask, NO_ask = 1 - YES_bid."""

    def _inv(val: float | None) -> float | None:
        if val is None or not math.isfinite(val):
            return None
        v = round(1.0 - float(val), 6)
        return v if 0.0 < v < 1.0 else None

    bb = _inv(book.best_ask)
    ba = _inv(book.best_bid)
    # Mirror full L2 levels when present (live WS), preserving descending bids / ascending asks
    bids = tuple(
        BookLevel(price=p, size=lvl.size)
        for lvl in book.asks
        if (p := _inv(lvl.price)) is not None
    )
    asks = tuple(
        BookLevel(price=p, size=lvl.size)
        for lvl in book.bids
        if (p := _inv(lvl.price)) is not None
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
        self.tokens: OrderedDict[str, None] = OrderedDict()
        self.pending_sub: asyncio.Queue[str] = asyncio.Queue(maxsize=4096)
        self.pending_unsub: asyncio.Queue[str] = asyncio.Queue(maxsize=4096)
        self.task: asyncio.Task[None] | None = None


class ClobMarketListener:
    """Async multi-socket sharded CLOB Market WS client tracking bounded L2 orderbooks."""

    def __init__(
        self,
        config: FeedsConfig,
        catalog: MarketCatalog,
        *,
        on_raw_message: RawClobCallback | None = None,
        on_book_update: Callable[[LegBook], None] | None = None,
        on_market_resolved: Callable[[str, dict[str, Any], int], None] | None = None,
    ) -> None:
        self.config = config
        self.catalog = catalog
        self.on_raw_message = on_raw_message
        self.on_book_update = on_book_update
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

    def _spawn_shard_if_running(self, shard: _ClobShard) -> None:
        if self._running and shard.task is None and not self._stop_event.is_set():
            shard.task = asyncio.create_task(self._shard_loop(shard), name=shard.conn_id)

    def _assign_token_to_shard(self, clob_id: str) -> bool:
        if not clob_id or clob_id in self._resolved_tokens:
            return False
        if clob_id in self._token_to_shard:
            self._token_to_shard.move_to_end(clob_id)
            return False

        # Find an existing shard with free capacity
        target_shard: _ClobShard | None = None
        for sh in self._shards:
            if len(sh.tokens) < self._tokens_per_socket:
                target_shard = sh
                break

        # Or spawn a new shard up to `_max_sockets`
        if (
            target_shard is None
            and len(self._shards) < self._max_sockets
            and len(self._token_to_shard) < self._max_capacity
        ):
            target_shard = _ClobShard(len(self._shards))
            self._shards.append(target_shard)
            self._spawn_shard_if_running(target_shard)

        # At full multi-socket capacity: LRU-evict oldest token ONLY if it has dwelled >= 120s
        # (prevents continuous subscribe/unsubscribe cache-thrashing storms during peak hours!)
        now_m = time.monotonic()
        if target_shard is None:
            if not self._token_to_shard:
                return False
            oldest_tok = next(iter(self._token_to_shard))
            if (now_m - self._token_sub_mono.get(oldest_tok, 0.0)) < self._min_evict_dwell_s:
                return False
            evict_tok, evict_shard_idx = self._token_to_shard.popitem(last=False)
            self._token_sub_mono.pop(evict_tok, None)
            evict_pid = self.catalog.get_position_id_for_clob(evict_tok)
            if evict_pid:
                self._books.pop(evict_pid, None)
            self._books.pop(evict_tok, None)
            target_shard = self._shards[evict_shard_idx]
            target_shard.tokens.pop(evict_tok, None)
            with contextlib.suppress(asyncio.QueueFull):
                target_shard.pending_unsub.put_nowait(evict_tok)

        target_shard.tokens[clob_id] = None
        self._token_to_shard[clob_id] = target_shard.shard_idx
        self._token_sub_mono[clob_id] = now_m
        with contextlib.suppress(asyncio.QueueFull):
            target_shard.pending_sub.put_nowait(clob_id)
        return True

    def request_subscribe_position_ids(self, position_ids: Sequence[str]) -> int:
        """Schedule CLOB WS subscriptions for active (unresolved) leg position IDs."""
        added = 0
        dedup = bool(self.config.clob_ws_dedup_complements)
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
                        self._token_to_shard.move_to_end(comp_clob)
                        continue
                    if direct_clob not in self._token_to_shard:
                        # Pick deterministic canonical token per binary market -> 2x effective socket capacity
                        target_pid = pid_s if pid_s <= comp_pid else comp_pid
            clob_id = self.catalog.get_clob_token_id(target_pid)
            if self._assign_token_to_shard(clob_id):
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
            pid = self.catalog.get_position_id_for_clob(clob_id)
            self._books.pop(pid, None)
            self._books.pop(clob_id, None)
            shard_idx = self._token_to_shard.pop(clob_id, None)
            self._token_sub_mono.pop(clob_id, None)
            if shard_idx is None:
                continue
            shard = self._shards[shard_idx]
            shard.tokens.pop(clob_id, None)
            with contextlib.suppress(asyncio.QueueFull):
                shard.pending_unsub.put_nowait(clob_id)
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
            self._books.pop(pid_s, None)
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
        pid_s = str(leg_position_id)
        direct = self._books.get(pid_s)
        comp_pid = self.catalog.get_complement_position_id(pid_s)
        comp = self._books.get(comp_pid) if comp_pid is not None else None
        if direct is not None and (comp is None or direct.recv_ts_ns >= comp.recv_ts_ns):
            self._books.move_to_end(pid_s)
            return direct.to_leg_book()
        if comp is not None and comp_pid is not None:
            self._books.move_to_end(comp_pid)
            return mirror_leg_book(comp.to_leg_book(), pid_s)
        return None

    def get_dirty_books(self, *, clear_dirty: bool = True) -> list[LegBook]:
        out: list[LegBook] = []
        for state in self._books.values():
            if state.dirty:
                out.append(state.to_leg_book())
                if clear_dirty:
                    state.dirty = False
        return out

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
        # Drain any queued sub/unsub into shard.tokens before opening socket
        while not shard.pending_unsub.empty():
            try:
                shard.tokens.pop(shard.pending_unsub.get_nowait(), None)
            except asyncio.QueueEmpty:
                break
        while not shard.pending_sub.empty():
            try:
                tok = shard.pending_sub.get_nowait()
                if tok not in self._resolved_tokens:
                    shard.tokens[tok] = None
            except asyncio.QueueEmpty:
                break

        if not shard.tokens:
            try:
                first_tok = await asyncio.wait_for(shard.pending_sub.get(), timeout=2.0)
                shard.tokens[first_tok] = None
            except TimeoutError:
                pass

        async def _safe_send(ws_sock: Any, payload_str: str) -> None:
            async with send_lock:
                await ws_sock.send(payload_str)

        async with websockets.connect(
            self.config.clob_ws_url,
            ping_interval=None,
            close_timeout=5.0,
            max_size=8 * 1024 * 1024,
        ) as ws:
            # Subscribe in chunks BEFORE starting periodic text "PING":
            # chunk 0 initializes the market channel (`type: "market"`);
            # subsequent chunks MUST use `operation: "subscribe"` (paced slightly to avoid snapshot burst).
            initial_tokens = list(shard.tokens.keys())[: self._tokens_per_socket]
            batch_sz = max(1, self.config.clob_ws_subscribe_batch_size)
            sent_initial = False
            for i in range(0, len(initial_tokens), batch_sz):
                chunk = initial_tokens[i : i + batch_sz]
                if not sent_initial:
                    sub_msg: dict[str, Any] = {
                        "assets_ids": chunk,
                        "type": "market",
                        "custom_feature_enabled": True,
                    }
                    sent_initial = True
                else:
                    await asyncio.sleep(0.05)
                    sub_msg = {
                        "assets_ids": chunk,
                        "operation": "subscribe",
                        "custom_feature_enabled": True,
                    }
                await _safe_send(ws, json.dumps(sub_msg, separators=(",", ":")))
            log.info("[%s] Subscribed to %d CLOB leg tokens", conn_id, len(initial_tokens))

            ping_task = asyncio.create_task(self._ping_loop(ws, conn_id, _safe_send))
            sub_task = asyncio.create_task(
                self._dynamic_subscribe_loop(
                    ws, shard, _safe_send, already_initialized=sent_initial
                )
            )
            try:
                # Expect at least a text "PONG" within 35s since we send text "PING" every 10s
                recv_timeout = max(25.0, self.config.clob_ws_ping_interval_s * 3.5)
                while not self._stop_event.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=recv_timeout)
                    except TimeoutError as exc:
                        raise ConnectionError(
                            f"CLOB WS silent freeze (no PONG/data in {recv_timeout:.0f}s)"
                        ) from exc
                    except ConnectionClosed as exc:
                        code = exc.rcvd.code if exc.rcvd else None
                        raise ConnectionError(f"CLOB WS closed: code={code}") from exc

                    recv_ts_ns = time.time_ns()
                    self.last_msg_ts_ns = recv_ts_ns
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    if raw == "PONG" or raw == "PING":
                        continue
                    self._handle_raw_text(raw, recv_ts_ns, conn_id)
            finally:
                ping_task.cancel()
                sub_task.cancel()
                await asyncio.gather(ping_task, sub_task, return_exceptions=True)

    async def _ping_loop(
        self,
        ws: Any,
        conn_id: str,
        safe_send: Callable[[Any, str], Any],
    ) -> None:
        """Application-level text 'PING' every 10s per Polymarket CLOB WS spec (serialized via send_lock)."""
        try:
            while not self._stop_event.is_set():
                await asyncio.sleep(self.config.clob_ws_ping_interval_s)
                try:
                    await safe_send(ws, "PING")
                except ConnectionClosed:
                    return
                except Exception as exc:
                    log.warning("[%s] CLOB text PING send error (%s); forcing reconnect", conn_id, exc)
                    with contextlib.suppress(Exception):
                        await ws.close(code=1011, reason="ping send failed")
                    return
        except asyncio.CancelledError:
            return

    async def _dynamic_subscribe_loop(
        self,
        ws: Any,
        shard: _ClobShard,
        safe_send: Callable[[Any, str], Any],
        *,
        already_initialized: bool,
    ) -> None:
        conn_id = shard.conn_id
        initialized = already_initialized
        try:
            while not self._stop_event.is_set():
                # 1. Flush any pending unsubscriptions first to keep socket within venue limits
                unsub_batch: list[str] = []
                while len(unsub_batch) < self.config.clob_ws_subscribe_batch_size:
                    try:
                        unsub_batch.append(shard.pending_unsub.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                if unsub_batch and initialized:
                    await safe_send(
                        ws,
                        json.dumps(
                            {
                                "assets_ids": list(dict.fromkeys(unsub_batch)),
                                "operation": "unsubscribe",
                            },
                            separators=(",", ":"),
                        ),
                    )

                # 2. Wait for new subscription tokens and coalesce bursts over 0.25s
                try:
                    tok = await asyncio.wait_for(shard.pending_sub.get(), timeout=0.5)
                except TimeoutError:
                    continue
                batch = [tok]
                await asyncio.sleep(0.25)
                while len(batch) < self.config.clob_ws_subscribe_batch_size:
                    try:
                        batch.append(shard.pending_sub.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                new_toks = list(dict.fromkeys(batch))
                if not new_toks:
                    continue
                if not initialized:
                    msg: dict[str, Any] = {
                        "assets_ids": new_toks,
                        "type": "market",
                        "custom_feature_enabled": True,
                    }
                    initialized = True
                else:
                    msg = {
                        "assets_ids": new_toks,
                        "operation": "subscribe",
                        "custom_feature_enabled": True,
                    }
                await safe_send(ws, json.dumps(msg, separators=(",", ":")))
                log.debug(
                    "[%s] Dynamically subscribed %d CLOB tokens (shard_total=%d)",
                    conn_id,
                    len(new_toks),
                    len(shard.tokens),
                )
        except asyncio.CancelledError:
            return
        except ConnectionClosed:
            return
        except Exception as exc:
            log.warning("[%s] Dynamic subscribe loop error: %s", conn_id, exc)

    def _get_or_create_book(self, clob_token_id: str) -> OrderBookState:
        pid = self.catalog.get_position_id_for_clob(clob_token_id)
        state = self._books.get(pid)
        if state is None:
            state = OrderBookState(leg_position_id=pid, clob_token_id=clob_token_id)
            self._books[pid] = state
            while len(self._books) > self.config.clob_ws_max_tracked_legs:
                self._books.popitem(last=False)
        else:
            self._books.move_to_end(pid)
        return state

    def _handle_raw_text(self, raw_text: str, recv_ts_ns: int, conn_id: str) -> None:
        try:
            payload = _orjson.loads(raw_text) if _orjson is not None else json.loads(raw_text)
        except ValueError:
            return
        self.frames_received += 1

        if self.on_raw_message is not None:
            msg_type = self._classify_clob_msg_type(payload)
            exch_ms = self._extract_exchange_ts_ms(payload)
            self.on_raw_message("clob_ws", conn_id, msg_type, payload, recv_ts_ns, exch_ms, "")

        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict):
                    self._apply_event_dict(item, recv_ts_ns, conn_id)
        elif isinstance(payload, dict):
            self._apply_event_dict(payload, recv_ts_ns, conn_id)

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
        try:
            return int(raw_ts) if raw_ts is not None else 0
        except (TypeError, ValueError):
            return 0

    def _emit_book_update(self, state: OrderBookState) -> None:
        if self.on_book_update is None:
            return
        book = state.to_leg_book()
        self.on_book_update(book)
        comp_pid = self.catalog.get_complement_position_id(state.leg_position_id)
        if comp_pid is not None:
            comp_state = self._books.get(comp_pid)
            if comp_state is None or state.recv_ts_ns > comp_state.recv_ts_ns:
                self.on_book_update(mirror_leg_book(book, comp_pid))

    def _apply_event_dict(self, event: dict[str, Any], recv_ts_ns: int, conn_id: str) -> None:
        exch_ms = self._extract_exchange_ts_ms(event)
        ev_type = str(event.get("event_type") or "").lower()

        # 1. Full L2 book snapshot
        if ev_type == "book" or ("bids" in event and "asks" in event and "asset_id" in event):
            clob_id = str(event.get("asset_id") or "")
            if not clob_id:
                return
            state = self._get_or_create_book(clob_id)
            state.apply_book_snapshot(
                event.get("bids") or [],
                event.get("asks") or [],
                exchange_ts_ms=exch_ms,
                recv_ts_ns=recv_ts_ns,
                conn_id=conn_id,
            )
            self._emit_book_update(state)
            return

        # 2. Incremental price_changes array
        if "price_changes" in event and isinstance(event["price_changes"], list):
            for ch in event["price_changes"]:
                if not isinstance(ch, dict):
                    continue
                clob_id = str(ch.get("asset_id") or "")
                if not clob_id:
                    continue
                state = self._get_or_create_book(clob_id)
                state.apply_price_change(
                    side=str(ch.get("side") or ""),
                    price=_safe_float(ch.get("price")),
                    size=_safe_float(ch.get("size")),
                    best_bid=_safe_float(ch.get("best_bid")),
                    best_ask=_safe_float(ch.get("best_ask")),
                    exchange_ts_ms=exch_ms,
                    recv_ts_ns=recv_ts_ns,
                    conn_id=conn_id,
                )
                self._emit_book_update(state)
            return

        # 3. best_bid_ask event
        if ev_type == "best_bid_ask" or (
            "best_bid" in event and "best_ask" in event and "asset_id" in event
        ):
            clob_id = str(event.get("asset_id") or "")
            if not clob_id:
                return
            state = self._get_or_create_book(clob_id)
            state.apply_best_bid_ask(
                _safe_float(event.get("best_bid")),
                _safe_float(event.get("best_ask")),
                exchange_ts_ms=exch_ms,
                recv_ts_ns=recv_ts_ns,
                conn_id=conn_id,
            )
            self._emit_book_update(state)
            return

        # 4. last_trade_price
        if ev_type == "last_trade_price" and "asset_id" in event:
            clob_id = str(event["asset_id"])
            p = _safe_float(event.get("price"))
            if p is not None and 0.0 < p < 1.0:
                state = self._get_or_create_book(clob_id)
                state.last_trade_price = p
                state.recv_ts_ns = recv_ts_ns
                state.dirty = True
            return

        # 5. tick_size_change
        if ev_type == "tick_size_change" and "asset_id" in event:
            clob_id = str(event["asset_id"])
            ts = _safe_float(event.get("new_tick_size") or event.get("tick_size"))
            if ts is not None and ts > 0.0:
                state = self._get_or_create_book(clob_id)
                state.tick_size = ts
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
