"""Polymarket Combos Quoter WebSocket listener (read-only recording & live/paper quoting).

Strictly implements polymarket_combos_rfq_spec.md:
- Endpoint: wss://combos-rfq-gateway-quoter.polymarket.com/ws/rfq
- Auth sent immediately on connect (within 30s); fatal exit on UNAUTHORIZED_ROLE / ADDRESS_MISMATCH.
- Protocol-level WebSocket PING (b"rfq") echoed with PONG (b"rfq"); < 2 min idle watchdog.
- Handles all 13 documented message types defensively (`submission_deadline` as int | str,
  `RFQ_ERROR.code` as open string, `RFQ_TRADE` dedup by `rfq_id`).
- Exponential reconnect backoff 1s -> 30s with jitter; optional dual staggered connections
  with bounded-LRU first-copy-wins dedup on `rfq_id`.
- Unconditionally archives all raw wire frames (excluding outbound auth credentials; redacting
  inbound auth identity) via `on_raw_message` callback.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

import websockets
from websockets.exceptions import ConnectionClosed

from poly_rfq.config import FeedsConfig, PolymarketCredentials
from poly_rfq.execution.rate_limit import RequesterBotFilter
from poly_rfq.feeds.health import FeedHealth
from poly_rfq.fixed_point import decimal_str_to_e6
from poly_rfq.types import RFQRequest, RFQTrade

log = logging.getLogger(__name__)

FATAL_AUTH_ERROR_CODES = frozenset({"UNAUTHORIZED_ROLE", "ADDRESS_MISMATCH"})


class FatalAuthError(RuntimeError):
    """Raised when the Combos Quoter WS rejects credentials with a terminal auth error."""


class BoundedLRU:
    """Fixed-capacity LRU set for bounded-memory deduplication."""

    def __init__(self, maxsize: int = 50_000) -> None:
        self.maxsize = max(1, maxsize)
        self._data: OrderedDict[str, None] = OrderedDict()

    def add_if_absent(self, key: str) -> bool:
        """Return True if key was unseen and inserted; False if already present."""
        if key in self._data:
            self._data.move_to_end(key)
            return False
        self._data[key] = None
        if len(self._data) > self.maxsize:
            self._data.popitem(last=False)
        return True

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)


def _parse_int_ms(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        try:
            return int(float(val))
        except (TypeError, ValueError):
            return default


def parse_rfq_request(
    msg: dict[str, Any],
    *,
    recv_ts_ns: int,
    conn_id: str,
    session_id: str,
) -> RFQRequest | None:
    rfq_id = str(msg.get("rfq_id") or "")
    if not rfq_id or str(msg.get("side", "YES")).upper() != "YES":
        return None
    req_size = msg.get("requested_size") or {}
    if isinstance(req_size, dict):
        unit = str(req_size.get("unit") or "notional").lower()
        val_e6 = decimal_str_to_e6(req_size.get("value_e6", 0))
    else:
        unit = "notional"
        val_e6 = decimal_str_to_e6(req_size)
    direction = str(msg.get("direction") or "BUY").upper()
    if direction not in ("BUY", "SELL"):
        return None
    legs = tuple(str(x) for x in (msg.get("leg_position_ids") or []))
    deadline_ms = _parse_int_ms(msg.get("submission_deadline"))
    exch_ms = _parse_int_ms(
        msg.get("timestamp") or msg.get("created_at"), default=max(0, deadline_ms - 400)
    )
    return RFQRequest(
        rfq_id=rfq_id,
        requestor_public_id=str(msg.get("requestor_public_id") or ""),
        condition_id=str(msg.get("condition_id") or ""),
        yes_position_id=str(msg.get("yes_position_id") or ""),
        no_position_id=str(msg.get("no_position_id") or ""),
        leg_position_ids=legs,
        direction="BUY" if direction == "BUY" else "SELL",
        side="YES",
        size_unit="shares" if unit == "shares" else "notional",
        requested_value_e6=val_e6,
        submission_deadline_ms=deadline_ms,
        exchange_ts_ms=exch_ms,
        recv_ts_ns=recv_ts_ns,
        conn_id=conn_id,
        session_id=session_id,
    )


def parse_rfq_trade(
    msg: dict[str, Any],
    *,
    recv_ts_ns: int,
    conn_id: str,
    session_id: str,
) -> RFQTrade | None:
    rfq_id = str(msg.get("rfq_id") or "")
    if not rfq_id or str(msg.get("side", "YES")).upper() != "YES":
        return None
    direction = str(msg.get("direction") or "BUY").upper()
    if direction not in ("BUY", "SELL"):
        return None
    price_e6 = decimal_str_to_e6(msg.get("price_e6") or msg.get("blended_price_e6") or 0)
    size_e6 = decimal_str_to_e6(msg.get("size_e6") or 0)
    exec_ms = _parse_int_ms(msg.get("executed_at"), default=recv_ts_ns // 1_000_000)
    return RFQTrade(
        rfq_id=rfq_id,
        requester_id=str(msg.get("requester_id") or msg.get("requestor_public_id") or ""),
        condition_id=str(msg.get("condition_id") or ""),
        leg_position_ids=tuple(str(x) for x in (msg.get("leg_position_ids") or [])),
        direction="BUY" if direction == "BUY" else "SELL",
        side="YES",
        blended_price_e6=price_e6,
        size_e6=size_e6,
        executed_at_ms=exec_ms,
        recv_ts_ns=recv_ts_ns,
        conn_id=conn_id,
        session_id=session_id,
    )


RawCallback = Callable[[str, str, str, dict[str, Any], int, int, str], None]
AsyncMsgCallback = Callable[[dict[str, Any], int, str], Awaitable[None] | None]


class CombosRFQListener:
    """Manages 1+ resilient Combos Quoter WebSocket connections with protocol ping/pong & dedup."""

    def __init__(
        self,
        config: FeedsConfig,
        credentials: PolymarketCredentials,
        *,
        session_id: str = "session",
        on_rfq_request: Callable[[RFQRequest], Awaitable[None] | None] | None = None,
        on_rfq_trade: Callable[[RFQTrade], Awaitable[None] | None] | None = None,
        on_message: AsyncMsgCallback | None = None,
        health: FeedHealth | None = None,
        on_gap: Callable[[int], None] | None = None,
        on_raw_message: RawCallback | None = None,
        bot_filter: RequesterBotFilter | None = None,
        on_filtered: Callable[[RFQRequest, str], None] | None = None,
        on_invalid: Callable[[str, str, int], None] | None = None,
    ) -> None:
        self.config = config
        self.credentials = credentials
        self.session_id = session_id
        self.on_rfq_request = on_rfq_request
        self.on_rfq_trade = on_rfq_trade
        self.on_message = on_message
        self.health = health
        self.on_gap = on_gap
        self.on_raw_message = on_raw_message
        self.bot_filter = bot_filter
        self.on_filtered = on_filtered
        self.on_invalid = on_invalid

        self._seen_rfq_ids = BoundedLRU(config.seen_rfq_cache_max)
        self._seen_trade_rfq_ids = BoundedLRU(config.seen_rfq_cache_max)
        self._stop_event = asyncio.Event()
        self._active_sockets: dict[str, Any] = {}
        self._primary_send_lock = asyncio.Lock()

        # Telemetry counters
        self.rfq_received: int = 0
        self.rfq_deduped: int = 0
        self.rfq_dropped_bot: int = 0
        self.trades_received: int = 0
        self.trades_deduped: int = 0
        self.reconnects: int = 0
        self.errors_received: int = 0
        self.last_msg_ts_ns: int = 0

    @property
    def active_connection_count(self) -> int:
        return len(self._active_sockets)

    @property
    def bot_active_bans(self) -> int:
        if self.bot_filter is None:
            return 0
        return self.bot_filter.active_bans_count()

    def stop(self) -> None:
        self._stop_event.set()

    async def send_json(self, payload: dict[str, Any]) -> None:
        """Send a JSON command frame over the primary active authenticated WebSocket."""
        if not self._active_sockets:
            raise ConnectionError("No active Combos RFQ WebSocket connection")
        async with self._primary_send_lock:
            ws = next(iter(self._active_sockets.values()))
            await ws.send(json.dumps(payload, separators=(",", ":")))

    async def run(self) -> None:
        """Run configured number of staggered Quoter WS connections until stopped."""
        n_conns = max(1, self.config.rfq_ws_connections)
        tasks = [
            asyncio.create_task(self._connection_loop(f"rfq-{i}", stagger_s=i * 1.5))
            for i in range(n_conns)
        ]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for t in tasks:
                t.cancel()
            raise

    async def _connection_loop(self, conn_id: str, stagger_s: float) -> None:
        if stagger_s > 0:
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=stagger_s)
                return
            except TimeoutError:
                pass

        backoff = self.config.reconnect_min_backoff_s
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                if self.health:
                    self.health.attempt(conn_id)
                await self._run_single_connection(conn_id)
                backoff = self.config.reconnect_min_backoff_s
            except FatalAuthError as exc:
                if self.health:
                    self.health.disconnected(conn_id, exc, None)
                self._stop_event.set()
                raise
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if (time.monotonic() - t0) >= 30.0:
                    backoff = self.config.reconnect_min_backoff_s
                self.reconnects += 1
                jitter = random.uniform(0.0, min(1.0, backoff * 0.25))
                delay = min(self.config.reconnect_max_backoff_s, backoff) + jitter
                if self.health:
                    self.health.disconnected(conn_id, exc, delay)
                log.warning(
                    "[%s] Combos WS disconnected (%s); reconnecting in %.2fs",
                    conn_id,
                    exc,
                    delay,
                )
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                    return
                except TimeoutError:
                    pass
                backoff = min(self.config.reconnect_max_backoff_s, backoff * 2.0)

    async def _run_single_connection(self, conn_id: str) -> None:
        # Disable automatic unsolicited client pings; we respond automatically to server PING
        # frames (b"rfq") via websockets' protocol handler AND send proactive b"rfq" keepalive
        # pings if the socket approaches idle timeout so the 2-minute server cutoff never triggers.
        async with websockets.connect(
            self.config.rfq_ws_url,
            ping_interval=None,
            close_timeout=5.0,
            max_size=4 * 1024 * 1024,
        ) as ws:
            if self.health:
                self.health.record("connected", conn_id)
            # Send auth immediately (must be first message within 30s; NEVER logged/spooled).
            auth_frame = {
                "type": "auth",
                "auth": {
                    "apiKey": self.credentials.api_key,
                    "secret": self.credentials.api_secret,
                    "passphrase": self.credentials.api_passphrase,
                },
                "identity": {
                    "signer_address": self.credentials.signer_address,
                    "maker_address": self.credentials.maker_address,
                    "signature_type": self.credentials.signature_type,
                },
            }
            await ws.send(json.dumps(auth_frame, separators=(",", ":")))
            log.info("[%s] Connected and sent auth to %s", conn_id, self.config.rfq_ws_url)

            # Wait for auth confirmation within rfq_ws_auth_timeout_s BEFORE exposing socket to send_json
            authed = False
            auth_deadline = time.monotonic() + max(1.0, self.config.rfq_ws_auth_timeout_s)
            while not authed and not self._stop_event.is_set():
                rem = auth_deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(
                        f"[{conn_id}] Combos WS auth handshake timed out after "
                        f"{self.config.rfq_ws_auth_timeout_s:.1f}s"
                    )
                try:
                    raw_auth = await asyncio.wait_for(ws.recv(), timeout=rem)
                except ConnectionClosed as exc:
                    code = exc.rcvd.code if exc.rcvd else None
                    reason = exc.rcvd.reason if exc.rcvd else ""
                    raise ConnectionError(
                        f"WS closed during auth: code={code} reason={reason}"
                    ) from exc
                recv_ts_ns = time.time_ns()
                self.last_msg_ts_ns = recv_ts_ns
                if isinstance(raw_auth, bytes):
                    raw_auth = raw_auth.decode("utf-8", errors="replace")
                msg_type = await self._handle_raw_text(raw_auth, recv_ts_ns, conn_id)
                if msg_type == "auth":
                    authed = True

            if self._stop_event.is_set():
                return

            if self.health:
                self.health.ready(conn_id, "authenticated")
            self._active_sockets[conn_id] = ws
            keepalive_task = asyncio.create_task(self._keepalive_loop(ws, conn_id))
            try:
                while not self._stop_event.is_set():
                    try:
                        raw = await asyncio.wait_for(
                            ws.recv(),
                            timeout=self.config.rfq_ws_idle_timeout_s,
                        )
                    except TimeoutError:
                        # Send explicit protocol ping with b"rfq" payload and verify liveness
                        await self._probe(ws, conn_id)
                        continue
                    except ConnectionClosed as exc:
                        code = exc.rcvd.code if exc.rcvd else None
                        reason = exc.rcvd.reason if exc.rcvd else ""
                        raise ConnectionError(f"WS closed: code={code} reason={reason}") from exc

                    recv_ts_ns = time.time_ns()
                    self.last_msg_ts_ns = recv_ts_ns
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    await self._handle_raw_text(raw, recv_ts_ns, conn_id)
            finally:
                keepalive_task.cancel()
                self._active_sockets.pop(conn_id, None)
                if self.on_gap and not self._active_sockets and not self._stop_event.is_set():
                    self.on_gap(time.time_ns())

    async def _probe(self, ws: Any, conn_id: str) -> None:
        if self.health:
            self.health.ping(conn_id)
        try:
            pong_waiter = await ws.ping(b"rfq")
            await asyncio.wait_for(pong_waiter, timeout=10.0)
        except Exception as exc:
            if self.health:
                self.health.record("ping_failed", conn_id, error=type(exc).__name__)
            raise
        if self.health:
            self.health.pong(conn_id)

    async def _keepalive_loop(self, ws: Any, conn_id: str) -> None:
        """Send periodic protocol-level PING(b'rfq') every 30s to stay well under 2m idle close."""
        try:
            while not self._stop_event.is_set():
                await asyncio.sleep(30.0)
                await self._probe(ws, conn_id)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            log.warning(
                "[%s] Keepalive ping failed (%s); closing socket to reconnect", conn_id, exc
            )
            with contextlib.suppress(Exception):
                await ws.close(code=1011, reason="keepalive timeout")

    async def _handle_raw_text(self, raw_text: str, recv_ts_ns: int, conn_id: str) -> str:
        try:
            msg = json.loads(raw_text)
        except json.JSONDecodeError:
            if self.on_invalid:
                self.on_invalid(conn_id, "malformed_frame", recv_ts_ns)
            log.warning("[%s] Ignoring non-JSON frame (%d bytes)", conn_id, len(raw_text))
            return ""
        if not isinstance(msg, dict):
            if self.on_invalid:
                self.on_invalid(conn_id, "unexpected_frame", recv_ts_ns)
            return ""

        msg_type = str(msg.get("type") or "UNKNOWN")
        rfq_id = str(msg.get("rfq_id") or "")
        exch_ms = _parse_int_ms(
            msg.get("executed_at") or msg.get("submission_deadline") or msg.get("confirm_by"),
            default=0,
        )

        def filtered(reason: str) -> None:
            # Only the journaled collector needs the pre-admission identity. Never
            # forward auth frames or arbitrary raw payloads to this callback.
            if self.on_filtered is not None:
                req = parse_rfq_request(
                    msg, recv_ts_ns=recv_ts_ns, conn_id=conn_id, session_id=self.session_id
                )
                if req is not None:
                    self.on_filtered(req, reason)
                elif self.on_invalid:
                    self.on_invalid(conn_id, "unparseable_request", recv_ts_ns)

        # Anti-bot gate: drop RFQ_REQUEST from rate-limit-violating / banned requesters BEFORE
        # raw archival, normalized logging, or quoting dispatch (zero processing/logging).
        if msg_type == "RFQ_REQUEST" and self.bot_filter is not None:
            requestor_id = str(msg.get("requestor_public_id") or "")
            if requestor_id:
                now_s = recv_ts_ns / 1e9
                if self.bot_filter.is_banned(requestor_id, now_s=now_s):
                    self.bot_filter.record_dropped_banned(requestor_id, now_s=now_s)
                    self.rfq_dropped_bot += 1
                    filtered("banned")
                    return msg_type
                # Only count unseen rfq_ids so dual-connection duplicates never double-penalize
                if (not rfq_id or rfq_id not in self._seen_rfq_ids) and not self.bot_filter.allow(
                    requestor_id, now_s=now_s
                ):
                    self.rfq_dropped_bot += 1
                    filtered("rate_limit")
                    return msg_type

        # Archive raw frame (spool redacts inbound auth address/fields)
        if self.on_raw_message is not None:
            self.on_raw_message(
                "rfq_ws",
                conn_id,
                msg_type,
                msg,
                recv_ts_ns,
                exch_ms,
                rfq_id,
            )

        if msg_type == "auth":
            if msg.get("success") is False:
                err = str(msg.get("error") or "auth failed")
                raise FatalAuthError(f"Combos WS auth rejected: {err}")
            log.info("[%s] Combos WS auth confirmed (role=%s)", conn_id, msg.get("role"))
        elif msg_type == "RFQ_ERROR":
            self.errors_received += 1
            code = str(msg.get("code") or "")
            if code in FATAL_AUTH_ERROR_CODES:
                raise FatalAuthError(f"Fatal Combos WS error {code}: {msg.get('error')}")
            log.warning(
                "[%s] RFQ_ERROR code=%s rfq_id=%s error=%s",
                conn_id,
                code,
                rfq_id,
                msg.get("error"),
            )
        elif msg_type == "RFQ_REQUEST":
            req = parse_rfq_request(
                msg,
                recv_ts_ns=recv_ts_ns,
                conn_id=conn_id,
                session_id=self.session_id,
            )
            if req is not None:
                if self._seen_rfq_ids.add_if_absent(req.rfq_id):
                    self.rfq_received += 1
                    if self.on_rfq_request is not None:
                        res = self.on_rfq_request(req)
                        if asyncio.iscoroutine(res):
                            await res
                else:
                    self.rfq_deduped += 1
            elif self.on_invalid:
                self.on_invalid(conn_id, "unparseable_request", recv_ts_ns)
        elif msg_type == "RFQ_TRADE":
            trade = parse_rfq_trade(
                msg,
                recv_ts_ns=recv_ts_ns,
                conn_id=conn_id,
                session_id=self.session_id,
            )
            if trade is not None:
                if self._seen_trade_rfq_ids.add_if_absent(trade.rfq_id):
                    self.trades_received += 1
                    if self.bot_filter is not None and trade.requester_id:
                        self.bot_filter.record_trade(trade.requester_id, now_s=recv_ts_ns / 1e9)
                    if self.on_rfq_trade is not None:
                        res = self.on_rfq_trade(trade)
                        if asyncio.iscoroutine(res):
                            await res
                else:
                    self.trades_deduped += 1
            elif self.on_invalid:
                self.on_invalid(conn_id, "unparseable_trade", recv_ts_ns)

        if self.on_message is not None:
            res = self.on_message(msg, recv_ts_ns, conn_id)
            if asyncio.iscoroutine(res):
                await res
        return msg_type
