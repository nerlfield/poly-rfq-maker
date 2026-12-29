#!/usr/bin/env python3
"""Process 1: Read-only Polymarket Combos RFQ + CLOB Market WS listener -> rotating JSONL spool.

Maintains live CLOB L2 orderbooks in memory over sharded WebSockets and persists orderbook
snapshots strictly on demand when relevant events occur (`rfq_arrival`, `rfq_trade`,
`market_resolved`, `settlement_poll`) rather than dumping every continuous tick across all
markets. Automatically unsubscribes tokens from CLOB WS as soon as markets resolve.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import queue
import resource
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import contextlib

from poly_rfq.config import AppConfig, load_config, load_credentials
from poly_rfq.execution.rate_limit import build_requester_bot_filter
from poly_rfq.feeds.catalog import CatalogClient, MarketCatalog
from poly_rfq.feeds.clob_ws import ClobMarketListener, leg_book_to_snapshot_record
from poly_rfq.feeds.health import FeedHealth, WriteQueue, fresh_book
from poly_rfq.feeds.recovery import ContinuousJumps
from poly_rfq.feeds.rfq_ws import CombosRFQListener, FatalAuthError
from poly_rfq.storage.spool import RotatingJsonlSpool
from poly_rfq.types import LegMeta, RFQRequest, RFQTrade, Settlement

log = logging.getLogger("poly_rfq.listener")


class AsyncSpoolSink:
    """Dedicated background-thread JSONL spool sink so disk I/O never stalls WS coroutines."""

    def __init__(self, spool: RotatingJsonlSpool, max_queue: int = 50_000) -> None:
        self.spool = spool
        self._q = WriteQueue(maxsize=max_queue)
        self.write_errors = 0
        self.dropped_queue_full: int = 0
        self._thread = threading.Thread(target=self._worker, name="spool-writer", daemon=True)
        self._thread.start()

    def enqueue(self, table: str, record: dict[str, Any], ts_ns: int | None = None) -> None:
        try:
            self._q.put_nowait((table, record, ts_ns))
        except queue.Full:
            self.dropped_queue_full += 1

    def enqueue_raw(
        self,
        stream: str,
        conn_id: str,
        session_id: str,
        msg_type: str,
        payload: Any,
        recv_ts_ns: int,
        exchange_ts_ms: int,
        rfq_id: str,
    ) -> None:
        self.enqueue(
            "__raw__",
            {
                "stream": stream,
                "conn_id": conn_id,
                "session_id": session_id,
                "msg_type": msg_type,
                "payload": payload,
                "recv_ts_ns": recv_ts_ns,
                "exchange_ts_ms": exchange_ts_ms,
                "rfq_id": rfq_id,
            },
            ts_ns=recv_ts_ns,
        )

    def _worker(self) -> None:
        last_rotate_check = time.monotonic()
        while True:
            try:
                item = self._q.get(timeout=1.0)
            except queue.Empty:
                if time.monotonic() - last_rotate_check >= 2.0:
                    self.spool.close_stale_handles()
                    last_rotate_check = time.monotonic()
                continue
            if item is None:
                self.spool.close()
                return
            table, rec, ts_ns = item
            try:
                if table == "__raw__":
                    self.spool.write_raw_frame(
                        stream=rec["stream"],
                        conn_id=rec["conn_id"],
                        session_id=rec["session_id"],
                        msg_type=rec["msg_type"],
                        payload=rec["payload"],
                        recv_ts_ns=rec["recv_ts_ns"],
                        exchange_ts_ms=rec["exchange_ts_ms"],
                        rfq_id=rec["rfq_id"],
                        is_outbound_auth=False,
                    )
                else:
                    self.spool.write(table, rec, ts_ns=ts_ns)
            except Exception as exc:
                self.write_errors += 1
                log.error("Spool write failed for table=%s: %s", table, exc)

            if time.monotonic() - last_rotate_check >= 2.0:
                self.spool.close_stale_handles()
                last_rotate_check = time.monotonic()

    def queue_metrics(self) -> dict[str, int | float]:
        return {
            "write_depth": self.queue_size(),
            "oldest_write_ms": round(self._q.oldest_ms(), 3),
            "write_queue_drops": self.dropped_queue_full,
            "write_errors": self.write_errors,
        }

    def queue_size(self) -> int:
        return self._q.qsize()

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=10.0)


def _rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


async def run_listener(
    cfg: AppConfig, env_path: str, data_dir: str, duration_s: float = 0.0
) -> None:
    creds = load_credentials(env_path)
    if not creds.has_l2_auth:
        raise RuntimeError(
            f"Missing Polymarket L2 credentials in environment or {env_path}. "
            "Set POLY_API_KEY, POLY_API_SECRET, POLY_API_PASSPHRASE, POLY_SIGNER_ADDRESS, POLY_MAKER_ADDRESS."
        )

    session_id = f"lst-{uuid.uuid4().hex[:8]}"
    spool = RotatingJsonlSpool(
        data_dir=data_dir,
        rotate_minutes=cfg.storage.rotate_minutes,
        min_free_gib=cfg.storage.min_free_gib,
        disk_check_interval_s=cfg.storage.disk_check_interval_s,
        writer_tag=f"lst_{os.getpid()}",
    )
    sink = AsyncSpoolSink(spool)
    catalog = MarketCatalog(max_legs=250_000)

    def on_leg_metadata(meta: LegMeta, recv_ts_ns: int) -> None:
        sink.enqueue(
            "leg_metadata",
            {
                "leg_position_id": meta.leg_position_id,
                "leg_condition_id": meta.leg_condition_id,
                "outcome_side": meta.outcome_side,
                "event_id": meta.event_id,
                "neg_risk_market_id": meta.neg_risk_market_id,
                "category": meta.category,
                "subtype": meta.subtype,
                "entity": meta.entity,
                "direction_sign": meta.direction_sign,
                "line_value": meta.line_value,
                "slug": meta.slug,
                "title": meta.title,
                "tags_json": json.dumps(list(meta.tags)),
                "combo_status": meta.combo_status,
                "end_ts_ms": meta.end_ts_ms,
                "is_live": meta.is_live,
                "half_split_prob": meta.half_split_prob,
                "recv_ts_ns": recv_ts_ns,
            },
            ts_ns=recv_ts_ns,
        )

    def on_settlement(st: Settlement) -> None:
        sink.enqueue(
            "settlements",
            {
                "condition_id": st.condition_id,
                "rfq_id": st.rfq_id,
                "leg_position_ids_json": json.dumps(list(st.leg_position_ids)),
                "leg_outcomes_json": json.dumps(list(st.leg_outcomes)),
                "payout_yes": st.payout_yes,
                "payout_no": st.payout_no,
                "settlement_mode": st.settlement_mode,
                "resolved_at_ms": st.resolved_at_ms,
                "recv_ts_ns": st.recv_ts_ns,
            },
            ts_ns=st.recv_ts_ns,
        )

    clob_listener_ref: list[ClobMarketListener] = []

    def _emit_on_demand_snapshot(pid: str, now_ns: int, trigger: str) -> None:
        if not clob_listener_ref:
            return
        book = clob_listener_ref[0].get_leg_book(pid)
        if book is not None:
            snap = leg_book_to_snapshot_record(book, now_ns=now_ns, trigger=trigger)
            sink.enqueue("leg_snapshots", snap, ts_ns=now_ns)

    def on_leg_resolved_from_poll(pid: str, _outcome: float) -> None:
        now_ns = time.time_ns()
        _emit_on_demand_snapshot(pid, now_ns, trigger="settlement_poll")
        if clob_listener_ref:
            clob_listener_ref[0].unsubscribe_position_ids([pid], mark_resolved=True)

    catalog_client = CatalogClient(
        cfg.feeds,
        catalog,
        on_leg_metadata=on_leg_metadata,
        on_settlement=on_settlement,
        on_leg_resolved=on_leg_resolved_from_poll,
    )

    def on_raw(
        stream: str,
        conn_id: str,
        msg_type: str,
        payload: Any,
        recv_ts_ns: int,
        exch_ms: int,
        rfq_id: str,
    ) -> None:
        sink.enqueue_raw(
            stream, conn_id, session_id, msg_type, payload, recv_ts_ns, exch_ms, rfq_id
        )

    def on_clob_market_resolved(cond_id: str, event: dict[str, Any], recv_ts_ns: int) -> None:
        # Archive the market_resolved wire event and capture final on-demand leg book snapshots
        # BEFORE ClobMarketListener evicts & unsubscribes the resolved tokens.
        on_raw("clob_ws", "clob-resolved", "market_resolved", event, recv_ts_ns, 0, "")
        pids_to_snap: list[str] = []
        if cond_id:
            pids_to_snap.extend(catalog.get_positions_for_condition(cond_id))
        raw_assets = event.get("assets_ids")
        if isinstance(raw_assets, list):
            for cid_tok in raw_assets:
                if cid_tok:
                    pids_to_snap.append(catalog.get_position_id_for_clob(str(cid_tok)))
        for k in ("asset_id", "winning_asset_id"):
            if event.get(k):
                pids_to_snap.append(catalog.get_position_id_for_clob(str(event[k])))
        for pid in dict.fromkeys(pids_to_snap):
            _emit_on_demand_snapshot(pid, recv_ts_ns, trigger="market_resolved")

        emitted = catalog_client.record_clob_market_resolved(event, recv_ts_ns)
        if emitted:
            log.info("Recorded %d real-time combo settlement(s) from CLOB WS", len(emitted))

    # Keep CLOB L2 books hot in memory without dumping raw CLOB ticks to disk;
    # snapshots are persisted strictly on demand (rfq_arrival, rfq_trade, market_resolved, settlement).
    health = FeedHealth(session_id)
    jumps = ContinuousJumps()

    def record_gap(kind: str, now_ns: int, reason: str, positions: tuple[str, ...] = ()) -> None:
        sink.enqueue(
            "feed_gaps",
            {
                "kind": kind,
                "recv_ts_ns": now_ns,
                "reason": reason,
                "session_id": session_id,
                "leg_position_ids_json": json.dumps(positions),
            },
            ts_ns=now_ns,
        )

    # A subscription eviction triggered by an RFQ happens before that RFQ's
    # decision, even though the local wall clock is already slightly later.
    subscription_cut_ns: int | None = None

    def on_book_gap(positions: tuple[str, ...], now_ns: int, reason: str) -> None:
        jumps.invalidate(positions)
        now_ns = subscription_cut_ns or now_ns
        record_gap("book", now_ns, reason, positions)
        # If the other token is still healthy, restore that independently sourced
        # view AFTER the gap. Preserve its true depth time for the 15s age test.
        for pid in positions:
            _emit_on_demand_snapshot(pid, now_ns, trigger="gap_fallback")

    record_gap("session", time.time_ns(), "capture_start")
    clob_listener = ClobMarketListener(
        cfg.feeds,
        catalog,
        health=health,
        on_raw_message=None,
        on_market_resolved=on_clob_market_resolved,
        on_book_update=jumps.update,
        on_book_gap=on_book_gap,
    )
    clob_listener_ref.append(clob_listener)

    resolve_queue: asyncio.Queue[tuple[str, ...]] = asyncio.Queue(maxsize=4096)

    def on_rfq_request(req: RFQRequest) -> None:
        catalog.register_combo(req.condition_id, req.leg_position_ids)
        # Resolve desired subscriptions before freezing the request's inputs. LRU
        # evictions must not occur halfway through a multi-leg snapshot.
        nonlocal subscription_cut_ns
        subscription_cut_ns = req.recv_ts_ns
        try:
            clob_listener.request_subscribe_position_ids(req.leg_position_ids)
        finally:
            subscription_cut_ns = None
        jump, complete = jumps.ticket(req.leg_position_ids, req.recv_ts_ns)
        checked = {p: clob_listener.quote_book(p, req.recv_ts_ns)[1] for p in req.leg_position_ids}
        ws_healthy = bool(checked) and all(
            b and b.ws_verified_ns == req.recv_ts_ns for b in checked.values()
        )
        sink.enqueue(
            "rfq_requests",
            {
                "rfq_id": req.rfq_id,
                "requestor_public_id": req.requestor_public_id,
                "condition_id": req.condition_id,
                "yes_position_id": req.yes_position_id,
                "no_position_id": req.no_position_id,
                "leg_position_ids_json": json.dumps(list(req.leg_position_ids)),
                "direction": req.direction,
                "side": req.side,
                "size_unit": req.size_unit,
                "requested_value_e6": req.requested_value_e6,
                "n_legs": len(req.leg_position_ids),
                "observed_jump_3m": jump,
                "jump_history_complete": complete,
                "ws_healthy": ws_healthy,
                "submission_deadline_ms": req.submission_deadline_ms,
                "exchange_ts_ms": req.exchange_ts_ms,
                "recv_ts_ns": req.recv_ts_ns,
                "conn_id": req.conn_id,
                "session_id": req.session_id,
            },
            ts_ns=req.recv_ts_ns,
        )

        missing_pids: list[str] = []
        all_fresh = bool(req.leg_position_ids)
        for idx, pid in enumerate(req.leg_position_ids):
            meta = catalog.get_leg(pid)
            if meta is None:
                missing_pids.append(pid)
                sink.enqueue(
                    "rfq_legs",
                    {
                        "rfq_id": req.rfq_id,
                        "leg_idx": idx,
                        "leg_position_id": pid,
                        "leg_condition_id": "",
                        "outcome_side": "",
                        "event_id": "",
                        "neg_risk_market_id": "",
                        "category": "unknown",
                        "subtype": "unknown",
                        "entity": "",
                        "direction_sign": 1,
                        "slug": "",
                        "title": "",
                        "tags_json": "[]",
                        "combo_status": "pending",
                        "end_ts_ms": 0,
                        "recv_ts_ns": req.recv_ts_ns,
                    },
                    ts_ns=req.recv_ts_ns,
                )
            else:
                sink.enqueue(
                    "rfq_legs",
                    {
                        "rfq_id": req.rfq_id,
                        "leg_idx": idx,
                        "leg_position_id": pid,
                        "leg_condition_id": meta.leg_condition_id,
                        "outcome_side": meta.outcome_side,
                        "event_id": meta.event_id,
                        "neg_risk_market_id": meta.neg_risk_market_id,
                        "category": meta.category,
                        "subtype": meta.subtype,
                        "entity": meta.entity,
                        "direction_sign": meta.direction_sign,
                        "slug": meta.slug,
                        "title": meta.title,
                        "tags_json": json.dumps(list(meta.tags)),
                        "combo_status": meta.combo_status,
                        "end_ts_ms": meta.end_ts_ms,
                        "recv_ts_ns": req.recv_ts_ns,
                    },
                    ts_ns=req.recv_ts_ns,
                )

            # Emit exact point-in-time leg snapshot at RFQ arrival if book exists
            book = checked[pid]
            all_fresh = all_fresh and meta is not None and fresh_book(book, req.recv_ts_ns)
            if book is not None:
                snap = leg_book_to_snapshot_record(
                    book, now_ns=req.recv_ts_ns, trigger="rfq_arrival"
                )
                sink.enqueue("leg_snapshots", snap, ts_ns=req.recv_ts_ns)

        health.request(req.submission_deadline_ms, req.recv_ts_ns, all_fresh)
        if missing_pids:
            health.resolve(resolve_queue, tuple(missing_pids))

    def on_rfq_trade(tr: RFQTrade) -> None:
        catalog.register_combo(tr.condition_id, tr.leg_position_ids, priority=True)
        sink.enqueue(
            "rfq_trades",
            {
                "rfq_id": tr.rfq_id,
                "requester_id": tr.requester_id,
                "condition_id": tr.condition_id,
                "leg_position_ids_json": json.dumps(list(tr.leg_position_ids)),
                "direction": tr.direction,
                "side": tr.side,
                "blended_price_e6": tr.blended_price_e6,
                "size_e6": tr.size_e6,
                "executed_at_ms": tr.executed_at_ms,
                "recv_ts_ns": tr.recv_ts_ns,
                "conn_id": tr.conn_id,
                "session_id": tr.session_id,
            },
            ts_ns=tr.recv_ts_ns,
        )
        missing_trade_pids: list[str] = []
        for pid in tr.leg_position_ids:
            if catalog.get_leg(pid) is None:
                missing_trade_pids.append(pid)
            else:
                clob_listener.request_subscribe_position_ids([pid])
            # On-demand point-in-time leg book snapshot aligned with confirmed RFQ_TRADE clearing
            _emit_on_demand_snapshot(pid, tr.recv_ts_ns, trigger="rfq_trade")
        if missing_trade_pids:
            health.resolve(resolve_queue, tuple(missing_trade_pids))

    bot_filter = build_requester_bot_filter(cfg.feeds, data_dir)
    if bot_filter is not None:
        log.info(
            "RequesterBotFilter active: max=%d req/%.0fs, ban=%.0fs..%.0fs (loaded %d persisted bans from %s)",
            bot_filter.max_requests_per_window,
            bot_filter.window_s,
            bot_filter.initial_ban_s,
            bot_filter.max_ban_s,
            bot_filter.active_bans_count(),
            bot_filter.state_path,
        )

    rfq_listener = CombosRFQListener(
        cfg.feeds,
        creds,
        session_id=session_id,
        on_rfq_request=on_rfq_request,
        on_gap=lambda now: record_gap("rfq", now, "last_socket_lost"),
        on_rfq_trade=on_rfq_trade,
        on_raw_message=on_raw,
        health=health,
        bot_filter=bot_filter,
    )

    stop_event = asyncio.Event()

    def _request_stop() -> None:
        log.info("Shutdown signal received; stopping listener cleanly...")
        stop_event.set()
        rfq_listener.stop()
        clob_listener.stop()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, _request_stop)

    # Pre-index active combo markets via Gamma + Combos REST before opening CLOB WS
    log.info("Bootstrapping active combo market catalog via Gamma & Combos REST...")
    try:
        gamma_legs = await catalog_client.fetch_gamma_combo_markets(max_pages=8)
        combo_legs = await catalog_client.fetch_combo_catalog(max_pages=6)
        log.info(
            "Catalog bootstrapped: %d legs indexed (gamma=%d, combo_catalog=%d)",
            len(catalog),
            len(gamma_legs),
            len(combo_legs),
        )
        # Subscribe initial high-activity catalog legs (up to 400 initially; dynamic RFQ legs added on demand)
        initial_pids = [m.leg_position_id for m, _ in gamma_legs[:400]]
        clob_listener.request_subscribe_position_ids(initial_pids)
    except Exception as exc:
        log.warning(
            "Initial catalog bootstrap partial/failed (%s); dynamic resolution still active.", exc
        )

    async def background_resolver_loop() -> None:
        while not stop_event.is_set():
            try:
                pids = await asyncio.wait_for(resolve_queue.get(), timeout=1.0)
            except TimeoutError:
                continue
            batch = list(pids)
            # Drain coalesced burst up to 40 ids
            while len(batch) < 40 and not resolve_queue.empty():
                try:
                    batch.extend(resolve_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            resolved = await catalog_client.resolve_position_ids(batch)
            if resolved:
                clob_listener.request_subscribe_position_ids(
                    [m.leg_position_id for m, _ in resolved]
                )

    async def periodic_catalog_and_settlement_loop() -> None:
        last_cat = time.monotonic()
        last_settle = time.monotonic()
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=10.0)
                return
            except TimeoutError:
                pass
            now_m = time.monotonic()
            if now_m - last_cat >= cfg.feeds.catalog_refresh_interval_s:
                last_cat = now_m
                try:
                    await catalog_client.fetch_gamma_combo_markets(max_pages=4)
                except Exception as exc:
                    log.warning("Periodic catalog refresh failed: %s", exc)
            if now_m - last_settle >= cfg.feeds.settlement_poll_interval_s:
                last_settle = now_m
                try:
                    emitted = await catalog_client.poll_settlements()
                    if emitted:
                        log.info("Recorded %d combo settlement(s)", len(emitted))
                except Exception as exc:
                    log.warning("Settlement poll failed: %s", exc)

    async def telemetry_loop() -> None:
        prev_rfq = 0
        prev_trades = 0
        prev_t = time.monotonic()
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=cfg.feeds.telemetry_interval_s)
                return
            except TimeoutError:
                pass
            now_m = time.monotonic()
            dt = max(1e-3, now_m - prev_t)
            prev_t = now_m
            rfq_rate = (rfq_listener.rfq_received - prev_rfq) / dt
            tr_rate = (rfq_listener.trades_received - prev_trades) / dt
            prev_rfq = rfq_listener.rfq_received
            prev_trades = rfq_listener.trades_received
            now_ns = time.time_ns()
            if bot_filter is not None:
                bot_filter.flush_if_dirty(now_s=now_ns / 1e9)
            stale = clob_listener.count_stale_legs(now_ns, stale_ms=15_000.0)
            backlog = sum(1 for _ in (Path(data_dir) / "_live").glob("*/*.jsonl"))
            log.info(
                "TELEMETRY rss_mb=%.1f rfq_conns=%d rfq_tot=%d (%.2f/s) bot_drop=%d bot_bans=%d "
                "trades=%d (%.2f/s) clob_shards=%d clob_subs=%d unsub_res=%d clob_frames=%d books=%d "
                "stale_legs=%d catalog=%d spool_q=%d spool_rows=%d backlog=%d free_gib=%.2f",
                _rss_mb(),
                rfq_listener.active_connection_count,
                rfq_listener.rfq_received,
                rfq_rate,
                rfq_listener.rfq_dropped_bot,
                rfq_listener.bot_active_bans,
                rfq_listener.trades_received,
                tr_rate,
                clob_listener.active_shard_count,
                clob_listener.subscribed_token_count,
                clob_listener.unsubscribed_resolved,
                clob_listener.frames_received,
                clob_listener.tracked_book_count,
                stale,
                len(catalog),
                sink.queue_size(),
                spool.records_written,
                backlog,
                spool.last_free_gib,
            )

    async def duration_timer() -> None:
        if duration_s > 0:
            await asyncio.sleep(duration_s)
            _request_stop()

    def health_counters() -> dict[str, Any]:
        return {
            **sink.queue_metrics(),
            "disk_drops": spool.records_dropped_low_disk,
            "book_invalidations": clob_listener.book_invalidations,
            "ignored_before_snapshot": clob_listener.ignored_before_snapshot,
            "rss_mb": round(_rss_mb(), 1),
            "resolve_depth": resolve_queue.qsize(),
            "rfq_reconnects": rfq_listener.reconnects,
            "clob_reconnects": clob_listener.reconnects,
            "rfq_trades": rfq_listener.trades_received,
            "clob_frames": clob_listener.frames_received,
            "clob_shards": clob_listener.active_shard_count,
            "bot_dropped": rfq_listener.rfq_dropped_bot,
        }

    monitor_stop = asyncio.Event()
    monitor_path = Path(data_dir) / "diagnostics" / f"{session_id}.jsonl"
    monitor = asyncio.create_task(
        health.monitor(monitor_stop, monitor_path, cfg.feeds, health_counters), name="feed-health"
    )
    tasks = [
        asyncio.create_task(rfq_listener.run(), name="rfq-ws"),
        asyncio.create_task(clob_listener.run(), name="clob-ws"),
        asyncio.create_task(background_resolver_loop(), name="gamma-resolver"),
        asyncio.create_task(periodic_catalog_and_settlement_loop(), name="catalog-settle"),
        asyncio.create_task(telemetry_loop(), name="telemetry"),
    ]
    if duration_s > 0:
        tasks.append(asyncio.create_task(duration_timer(), name="duration-timer"))

    try:
        await asyncio.gather(*tasks)
    except FatalAuthError as exc:
        log.critical("FATAL AUTH ERROR: %s", exc)
        sys.exit(2)
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if bot_filter is not None:
            bot_filter.save()
        await catalog_client.close()
        sink.close()
        monitor_stop.set()
        await monitor
        log.info(
            "Listener stopped cleanly. total_rfqs=%d bot_dropped=%d active_bans=%d "
            "total_trades=%d total_clob_frames=%d spool_rows=%d",
            rfq_listener.rfq_received,
            rfq_listener.rfq_dropped_bot,
            rfq_listener.bot_active_bans,
            rfq_listener.trades_received,
            clob_listener.frames_received,
            spool.records_written,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Polymarket Combos RFQ + CLOB read-only listener.")
    parser.add_argument("--config", default="config/default.toml", help="TOML config path.")
    parser.add_argument("--env", default=".env", help="Path to .env credentials file.")
    parser.add_argument("--data-dir", default=None, help="Override storage data directory.")
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=0.0,
        help="Optional bounded runtime in seconds (0 = run indefinitely).",
    )
    parser.add_argument(
        "--disable-bot-filter",
        action="store_true",
        help="Disable per-requester RPS anti-bot filter (default: enabled per config).",
    )
    parser.add_argument(
        "--journal",
        type=Path,
        help="Read-only v2: start a NEW journal in this directory; skip legacy spool",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    parser.add_argument("--decision-only", action="store_true",help="Journal: keep scalar book and continuous jump features at RFQ time, not between-request depth events")
    args = parser.parse_args()
    if args.decision_only and not args.journal:
        parser.error("--decision-only requires --journal")

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    if args.disable_bot_filter:
        cfg.feeds.bot_filter_enabled = False
    if args.journal is not None:
        if args.data_dir:
            parser.error("--data-dir is legacy-only")
        from poly_rfq.feeds.collector import run_capture

        asyncio.run(
            run_capture(
                cfg, load_credentials(args.env), args.journal, duration_s=args.duration_seconds,decision_only=args.decision_only
            )
        )
        return
    data_dir = args.data_dir or cfg.storage.data_dir
    asyncio.run(run_listener(cfg, args.env, data_dir, duration_s=args.duration_seconds))


if __name__ == "__main__":
    main()
