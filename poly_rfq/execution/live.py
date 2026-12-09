"""Live Polymarket Combos RFQ executor strictly gated behind `--i-understand-live`.

Safety invariants:
- Refuses to initialize unless `i_understand_live=True` and `private_key` is present.
- Acquires an exclusive OS-level `fcntl.flock` one-writer lock per wallet.
- Watches `KILL` file off the hot path; halts quoting and cancels open quotes immediately if present.
- Runs read-only Polygon RPC allowance/balance preflight via `web3` before enabling live quoting.
- Executes CPU-bound copula pricing + Exchange v3/ERC-7739 signing off the asyncio WS loop via
  a bounded `ThreadPoolExecutor`, aborting if deadline slack `< min_deadline_slack_ms` (40 ms).
- Enforces local token-bucket rate limits and rolling 1h Last Look decline guard (< 15%).
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from poly_rfq.config import AppConfig, PolymarketCredentials
from poly_rfq.execution.rate_limit import LastLookMonitor, TokenBucketLimiter
from poly_rfq.execution.signing import (
    WalletPreflightStatus,
    build_ws_confirmation_payload,
    build_ws_rfq_cancel_payload,
    build_ws_rfq_quote_payload,
    check_polygon_wallet_preflight,
    sign_exchange_v3_order,
)
from poly_rfq.fixed_point import compute_maker_order_amounts, decimal_str_to_e6, e6_to_float
from poly_rfq.pricing.quoter import QuoteEngine
from poly_rfq.risk.limits import RiskManager
from poly_rfq.risk.portfolio import Portfolio
from poly_rfq.types import (
    Fill,
    LegBook,
    LegMeta,
    PendingQuote,
    QuoteDecision,
    QuoteLifecycleEvent,
    RFQRequest,
)

log = logging.getLogger(__name__)


class LiveSafetyError(RuntimeError):
    """Raised when live safety gates (opt-in flag, lock, KILL file, preflight) fail."""


class LiveExecutor:
    """Production async Combos RFQ live executor with strict safety and latency guards."""

    def __init__(
        self,
        config: AppConfig,
        credentials: PolymarketCredentials,
        quote_engine: QuoteEngine,
        risk_manager: RiskManager,
        portfolio: Portfolio,
        send_ws_json: Callable[[dict[str, Any]], Awaitable[None]],
        *,
        i_understand_live: bool = False,
        session_id: str = "live",
        on_lifecycle: Callable[[QuoteLifecycleEvent], None] | None = None,
        on_execution: Callable[[Fill], None] | None = None,
    ) -> None:
        if not i_understand_live:
            raise LiveSafetyError(
                "Live execution requires explicit opt-in (`i_understand_live=True` / `--i-understand-live`)."
            )
        if not credentials.private_key or not credentials.has_l2_auth:
            raise LiveSafetyError(
                "Live execution requires PRIVATE_KEY and full CLOB L2 credentials."
            )

        self.cfg = config
        self.creds = credentials
        self.quoter = quote_engine
        self.risk = risk_manager
        self.portfolio = portfolio
        self.send_ws_json = send_ws_json
        self.session_id = session_id
        self.on_lifecycle = on_lifecycle
        self.on_execution = on_execution

        self.quote_limiter = TokenBucketLimiter(
            config.execution.quote_rate_per_s,
            config.execution.quote_burst,
        )
        self.cancel_limiter = TokenBucketLimiter(
            config.execution.cancel_rate_per_s,
            config.execution.cancel_burst,
        )
        self.last_look_monitor = LastLookMonitor(
            window_s=config.execution.last_look_window_s,
            warn_rate=config.execution.last_look_decline_warn_rate,
            hard_rate=config.execution.last_look_decline_hard_rate,
        )
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, config.execution.worker_threads),
            thread_name_prefix="live-sign",
        )
        self._lock_fh: Any = None
        self._halted = False
        self._decision_lock = asyncio.Lock()
        self._pending_by_rfq: dict[
            str, tuple[str, RFQRequest, tuple[LegMeta, ...], QuoteDecision]
        ] = {}
        self._quote_id_by_rfq: dict[str, str] = {}
        self._confirmed_fill_by_rfq: dict[str, tuple[int, int]] = {}  # (fill_size_e6, price_e6)

    def acquire_one_writer_lock(self) -> None:
        lock_path = Path(self.cfg.execution.lock_file_path)
        fh = lock_path.open("a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.close()
            raise LiveSafetyError(
                f"Another live instance already holds lock {lock_path}; refusing dual writer."
            ) from exc
        self._lock_fh = fh

    def run_preflight(self) -> WalletPreflightStatus:
        if self.is_kill_file_present():
            raise LiveSafetyError(f"KILL file exists at {self.cfg.execution.kill_file_path}")
        status = check_polygon_wallet_preflight(
            self.creds.maker_address,
            rpc_url=self.creds.polygon_rpc_url or self.cfg.feeds.polygon_rpc_url,
        )
        for w in status.warnings:
            log.warning("PREFLIGHT WARNING: %s", w)
        if not status.ready_for_live:
            raise LiveSafetyError(f"Wallet preflight failed: {'; '.join(status.warnings)}")
        return status

    def is_kill_file_present(self) -> bool:
        return Path(self.cfg.execution.kill_file_path).exists()

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        if self._lock_fh is not None:
            try:
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
                self._lock_fh.close()
            except OSError:
                pass
            self._lock_fh = None

    def _emit_lifecycle(
        self,
        *,
        rfq_id: str,
        quote_id: str,
        stage: str,
        fair_price: float,
        quoted_price_e6: int,
        size_e6: int,
        expected_edge_bps: float,
        reason: str,
        ts_ns: int,
    ) -> None:
        if self.on_lifecycle is None:
            return
        self.on_lifecycle(
            QuoteLifecycleEvent(
                rfq_id=rfq_id,
                quote_id=quote_id,
                revision=1,
                stage=stage,
                fair_price=fair_price,
                quoted_price_e6=quoted_price_e6,
                size_e6=size_e6,
                expected_edge_bps=expected_edge_bps,
                reason=reason,
                explanation_json=json.dumps({"reason": reason}),
                ts_ns=ts_ns,
                session_id=self.session_id,
            )
        )

    def _evaluate_and_sign_sync(
        self,
        rfq: RFQRequest,
        leg_books: Mapping[str, LegBook | None],
        legs_meta: Sequence[LegMeta],
        now_ns: int,
    ) -> tuple[QuoteDecision, dict[str, Any] | None]:
        decision = self.quoter.evaluate(
            rfq=rfq,
            leg_books=leg_books,
            legs_meta=legs_meta,
            now_ns=now_ns,
            risk_provider=self.risk,
        )
        if not decision.accepted:
            return decision, None

        amounts = compute_maker_order_amounts(
            direction=rfq.direction,
            funding_source=decision.funding_source,
            price_e6=decision.quoted_price_e6,
            size_e6=decision.size_e6,
            yes_position_id=rfq.yes_position_id,
            no_position_id=rfq.no_position_id,
        )
        signed_order = sign_exchange_v3_order(
            amounts=amounts,
            maker_address=self.creds.maker_address,
            signer_address=self.creds.signer_address,
            signature_type=self.creds.signature_type,
            private_key=self.creds.private_key,
        )
        ws_payload = build_ws_rfq_quote_payload(
            rfq_id=rfq.rfq_id,
            price_e6=decision.quoted_price_e6,
            size_e6=decision.size_e6,
            signed_order=signed_order,
        )
        return decision, ws_payload

    def _cleanup_expired_pending(self, now_ns: int) -> list[PendingQuote]:
        """Release expired pending reservations and prune auxiliary lookup maps to keep RSS flat."""
        expired = self.portfolio.expire_stale_pending(now_ns)
        for pq in expired:
            entry = self._pending_by_rfq.pop(pq.rfq_id, None)
            qid = self._quote_id_by_rfq.pop(pq.rfq_id, pq.quote_id)
            self._confirmed_fill_by_rfq.pop(pq.rfq_id, None)
            self._emit_lifecycle(
                rfq_id=pq.rfq_id,
                quote_id=qid,
                stage="EXPIRED",
                fair_price=entry[3].fair_price if entry else pq.fair_price,
                quoted_price_e6=pq.price_e6,
                size_e6=pq.size_e6,
                expected_edge_bps=0.0,
                reason="PENDING_QUOTE_EXPIRED",
                ts_ns=now_ns,
            )
        # Keep auxiliary maps strictly bounded even if server ACKs arrived for unmapped RFQs
        if len(self._quote_id_by_rfq) > 10_000:
            active_rfqs = set(self._pending_by_rfq.keys())
            self._quote_id_by_rfq = {
                k: v for k, v in self._quote_id_by_rfq.items() if k in active_rfqs
            }
        return expired

    async def handle_rfq_request(
        self,
        rfq: RFQRequest,
        leg_books: Mapping[str, LegBook | None],
        legs_meta: Sequence[LegMeta],
    ) -> QuoteDecision | None:
        if self._halted or self.is_kill_file_present():
            self._halted = True
            return None

        if not self.quote_limiter.allow():
            return None

        books_snap = dict(leg_books)
        legs_snap = tuple(legs_meta)

        # Serialize risk evaluation + pending reservation across concurrent RFQs while executing
        # CPU-bound copula pricing + EIP-712/ERC-7739 signing off the asyncio event loop.
        async with self._decision_lock:
            now_ns = time.time_ns()
            self._cleanup_expired_pending(now_ns)

            loop = asyncio.get_running_loop()
            decision, ws_payload = await loop.run_in_executor(
                self._pool,
                self._evaluate_and_sign_sync,
                rfq,
                books_snap,
                legs_snap,
                now_ns,
            )

            if not decision.accepted or ws_payload is None:
                self._emit_lifecycle(
                    rfq_id=rfq.rfq_id,
                    quote_id="",
                    stage="REJECTED_LOCAL",
                    fair_price=decision.fair_price,
                    quoted_price_e6=0,
                    size_e6=0,
                    expected_edge_bps=0.0,
                    reason=decision.reason,
                    ts_ns=time.time_ns(),
                )
                return decision

            # Strict deadline slack check (< 40 ms remaining -> abort before sending)
            now_ms = time.time_ns() / 1e6
            remaining_ms = rfq.submission_deadline_ms - now_ms
            if (
                rfq.submission_deadline_ms > 0
                and remaining_ms < self.cfg.execution.min_deadline_slack_ms
            ):
                self._emit_lifecycle(
                    rfq_id=rfq.rfq_id,
                    quote_id="",
                    stage="TIMED_OUT",
                    fair_price=decision.fair_price,
                    quoted_price_e6=decision.quoted_price_e6,
                    size_e6=decision.size_e6,
                    expected_edge_bps=decision.expected_edge_bps,
                    reason=f"DEADLINE_SLACK_LOW:{remaining_ms:.1f}ms",
                    ts_ns=time.time_ns(),
                )
                return decision

            temp_qid = f"pending:{rfq.rfq_id}"
            pq = PendingQuote(
                rfq_id=rfq.rfq_id,
                quote_id=temp_qid,
                condition_id=rfq.condition_id,
                direction=rfq.direction,
                price_e6=decision.quoted_price_e6,
                size_e6=decision.size_e6,
                funding_source=decision.funding_source,
                reserved_collateral_usd=0.0,
                leg_position_ids=rfq.leg_position_ids,
                legs_meta=legs_snap,
                fair_price=decision.fair_price,
                created_ts_ns=time.time_ns(),
                expires_ts_ns=time.time_ns() + 12_000_000_000,
                leg_sensitivities=decision.breakdown.leg_sensitivities
                if decision.breakdown
                else (),
            )
            self.portfolio.reserve_pending(pq)
            self._pending_by_rfq[rfq.rfq_id] = (temp_qid, rfq, legs_snap, decision)

        try:
            await self.send_ws_json(ws_payload)
        except Exception:
            # Roll back reservation deterministically if WS send fails mid-flight
            self.portfolio.release_pending(temp_qid)
            self._pending_by_rfq.pop(rfq.rfq_id, None)
            self._quote_id_by_rfq.pop(rfq.rfq_id, None)
            self._emit_lifecycle(
                rfq_id=rfq.rfq_id,
                quote_id=temp_qid,
                stage="REJECTED_LOCAL",
                fair_price=decision.fair_price,
                quoted_price_e6=decision.quoted_price_e6,
                size_e6=decision.size_e6,
                expected_edge_bps=0.0,
                reason="WS_SEND_FAILED",
                ts_ns=time.time_ns(),
            )
            raise

        self._emit_lifecycle(
            rfq_id=rfq.rfq_id,
            quote_id=temp_qid,
            stage="SUBMITTED",
            fair_price=decision.fair_price,
            quoted_price_e6=decision.quoted_price_e6,
            size_e6=decision.size_e6,
            expected_edge_bps=decision.expected_edge_bps,
            reason="LIVE_WS_SENT",
            ts_ns=time.time_ns(),
        )
        return decision

    async def handle_ws_message(
        self,
        msg: dict[str, Any],
        recv_ts_ns: int,
        leg_books: Mapping[str, LegBook | None],
    ) -> None:
        mtype = str(msg.get("type") or "")
        rfq_id = str(msg.get("rfq_id") or "")

        if mtype == "ACK_RFQ_QUOTE":
            server_qid = str(msg.get("quote_id") or "")
            if rfq_id and server_qid:
                self._quote_id_by_rfq[rfq_id] = server_qid
                self._emit_lifecycle(
                    rfq_id=rfq_id,
                    quote_id=server_qid,
                    stage="ACKED",
                    fair_price=0.0,
                    quoted_price_e6=0,
                    size_e6=0,
                    expected_edge_bps=0.0,
                    reason="VENUE_ACK",
                    ts_ns=recv_ts_ns,
                )

        elif mtype == "RFQ_ERROR":
            code = str(msg.get("code") or "")
            if code in ("MAKER_QUOTE_LIMITED", "RATE_LIMITED"):
                self.quote_limiter.trigger_backoff(5.0)
            entry = self._pending_by_rfq.pop(rfq_id, None)
            if entry is not None:
                self.portfolio.release_pending(entry[0])
                self._emit_lifecycle(
                    rfq_id=rfq_id,
                    quote_id=self._quote_id_by_rfq.get(rfq_id, entry[0]),
                    stage="REJECTED_VENUE",
                    fair_price=entry[3].fair_price,
                    quoted_price_e6=entry[3].quoted_price_e6,
                    size_e6=entry[3].size_e6,
                    expected_edge_bps=0.0,
                    reason=f"VENUE_ERROR:{code}",
                    ts_ns=recv_ts_ns,
                )

        elif mtype == "RFQ_CONFIRMATION_REQUEST":
            # 1-second Last Look window (`confirm_by` Unix ms)
            quote_id = str(msg.get("quote_id") or self._quote_id_by_rfq.get(rfq_id, ""))
            entry = self._pending_by_rfq.get(rfq_id)
            req_fill_size_e6 = (
                decimal_str_to_e6(msg["fill_size_e6"])
                if msg.get("fill_size_e6") is not None
                else (entry[3].size_e6 if entry else 0)
            )
            req_price_e6 = (
                decimal_str_to_e6(msg["price_e6"])
                if msg.get("price_e6") is not None
                else (entry[3].quoted_price_e6 if entry else 0)
            )
            decision_str = "CONFIRM"
            if entry is not None:
                _, rfq, legs_meta, prev_dec = entry
                loop = asyncio.get_running_loop()
                fresh = await loop.run_in_executor(
                    self._pool,
                    lambda: self.quoter.evaluate(
                        rfq, dict(leg_books), legs_meta, recv_ts_ns, risk_provider=None
                    ),
                )
                adv_move = (
                    (fresh.fair_price - prev_dec.fair_price)
                    if rfq.direction == "BUY"
                    else (prev_dec.fair_price - fresh.fair_price)
                )
                if (
                    fresh.accepted
                    and adv_move > self.cfg.execution.last_look_adverse_move_bps / 10_000.0
                    and self.last_look_monitor.can_decline(recv_ts_ns)
                ):
                    decision_str = "DECLINE"
            self.last_look_monitor.record(decision_str == "DECLINE", recv_ts_ns)
            if self.last_look_monitor.is_warning(recv_ts_ns):
                log.warning(
                    "Last Look decline rate %.1f%% approaching 15%%/1h Polymarket cap!",
                    self.last_look_monitor.decline_rate(recv_ts_ns) * 100.0,
                )
            resp_payload = build_ws_confirmation_payload(
                rfq_id=rfq_id,
                quote_id=quote_id,
                decision=decision_str,
            )
            await self.send_ws_json(resp_payload)
            if decision_str == "DECLINE" and entry is not None:
                self._pending_by_rfq.pop(rfq_id, None)
                self._quote_id_by_rfq.pop(rfq_id, None)
                self._confirmed_fill_by_rfq.pop(rfq_id, None)
                self.portfolio.release_pending(entry[0])
            elif decision_str == "CONFIRM" and rfq_id and req_fill_size_e6 > 0:
                self._confirmed_fill_by_rfq[rfq_id] = (req_fill_size_e6, req_price_e6)
            self._emit_lifecycle(
                rfq_id=rfq_id,
                quote_id=quote_id,
                stage="DECLINED" if decision_str == "DECLINE" else "CONFIRMED",
                fair_price=entry[3].fair_price if entry else 0.0,
                quoted_price_e6=req_price_e6,
                size_e6=req_fill_size_e6,
                expected_edge_bps=entry[3].expected_edge_bps if entry else 0.0,
                reason=f"LAST_LOOK_{decision_str}",
                ts_ns=recv_ts_ns,
            )

        elif mtype == "RFQ_EXECUTION_UPDATE":
            status = str(msg.get("status") or "").upper()
            tx_hash = str(msg.get("tx_hash") or "")
            if status == "CONFIRMED":
                entry = self._pending_by_rfq.pop(rfq_id, None)
                confirmed_pair = self._confirmed_fill_by_rfq.pop(rfq_id, None)
                server_qid = self._quote_id_by_rfq.pop(rfq_id, "")
                if entry is not None:
                    temp_qid, rfq, legs_meta, dec = entry
                    if msg.get("fill_size_e6") is not None:
                        actual_size_e6 = decimal_str_to_e6(msg["fill_size_e6"])
                    elif msg.get("size_e6") is not None:
                        actual_size_e6 = decimal_str_to_e6(msg["size_e6"])
                    elif confirmed_pair is not None and confirmed_pair[0] > 0:
                        actual_size_e6 = min(dec.size_e6, confirmed_pair[0])
                    else:
                        actual_size_e6 = dec.size_e6

                    if msg.get("price_e6") is not None:
                        actual_price_e6 = decimal_str_to_e6(msg["price_e6"])
                    elif confirmed_pair is not None and confirmed_pair[1] > 0:
                        actual_price_e6 = confirmed_pair[1]
                    else:
                        actual_price_e6 = dec.quoted_price_e6

                    fill_sh = e6_to_float(actual_size_e6)
                    fill = Fill(
                        rfq_id=rfq.rfq_id,
                        quote_id=server_qid or temp_qid,
                        condition_id=rfq.condition_id,
                        yes_position_id=rfq.yes_position_id,
                        no_position_id=rfq.no_position_id,
                        direction=rfq.direction,
                        fill_price_e6=actual_price_e6,
                        fill_size_e6=actual_size_e6,
                        fair_price=dec.fair_price,
                        expected_edge_usd=dec.expected_edge_per_share * fill_sh,
                        funding_source=dec.funding_source,
                        leg_position_ids=rfq.leg_position_ids,
                        legs_meta=legs_meta,
                        mode="live",
                        status="CONFIRMED",
                        tx_hash=tx_hash,
                        ts_ns=recv_ts_ns,
                    )
                    self.portfolio.apply_fill(fill, release_quote_id=temp_qid)
                    if self.on_execution is not None:
                        self.on_execution(fill)
            elif status == "FAILED":
                entry = self._pending_by_rfq.pop(rfq_id, None)
                self._confirmed_fill_by_rfq.pop(rfq_id, None)
                self._quote_id_by_rfq.pop(rfq_id, None)
                if entry is not None:
                    self.portfolio.release_pending(entry[0])

    async def cancel_all_open_quotes(self) -> int:
        canceled = 0
        for rfq_id, (temp_qid, _rfq, _legs, dec) in list(self._pending_by_rfq.items()):
            qid = self._quote_id_by_rfq.get(rfq_id)
            if qid and self.cancel_limiter.allow():
                payload = build_ws_rfq_cancel_payload(
                    rfq_id=rfq_id,
                    quote_id=qid,
                    signer_address=self.creds.signer_address,
                    maker_address=self.creds.maker_address,
                )
                try:
                    await self.send_ws_json(payload)
                    canceled += 1
                except Exception as exc:
                    log.warning("Failed to send cancel for %s: %s", qid, exc)
            self.portfolio.release_pending(temp_qid)
            self._pending_by_rfq.pop(rfq_id, None)
            self._emit_lifecycle(
                rfq_id=rfq_id,
                quote_id=qid or temp_qid,
                stage="CANCEL_SENT",
                fair_price=dec.fair_price,
                quoted_price_e6=dec.quoted_price_e6,
                size_e6=dec.size_e6,
                expected_edge_bps=0.0,
                reason="HALT_CANCEL_ALL",
                ts_ns=time.time_ns(),
            )
        return canceled
