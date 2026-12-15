"""Unified Paper / Live RFQ market-making bot wiring feeds -> QuoteEngine -> RiskManager -> Executor."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import uuid
from typing import Any

from poly_rfq.config import AppConfig, PolymarketCredentials
from poly_rfq.execution.live import LiveExecutor
from poly_rfq.execution.paper import PaperExecutor
from poly_rfq.execution.rate_limit import build_requester_bot_filter
from poly_rfq.feeds.catalog import CatalogClient, MarketCatalog
from poly_rfq.feeds.clob_ws import ClobMarketListener
from poly_rfq.feeds.rfq_ws import CombosRFQListener
from poly_rfq.pricing.correlation import CorrelationEstimator
from poly_rfq.pricing.leg_fair import bounded_book_mid
from poly_rfq.pricing.quoter import QuoteEngine
from poly_rfq.risk.limits import RiskManager
from poly_rfq.risk.portfolio import Portfolio
from poly_rfq.storage.spool import RotatingJsonlSpool
from poly_rfq.types import (
    Fill,
    LegBook,
    LegMeta,
    QuoteLifecycleEvent,
    RFQRequest,
    RFQTrade,
    Settlement,
)

log = logging.getLogger("poly_rfq.bot")


async def run_bot(
    cfg: AppConfig,
    creds: PolymarketCredentials,
    *,
    mode: str = "paper",
    i_understand_live: bool = False,
    data_dir: str | None = None,
    duration_s: float = 0.0,
) -> dict[str, Any]:
    """Run the unified Paper or Live Polymarket Combos RFQ quoting bot."""
    if mode not in ("paper", "live"):
        raise ValueError(f"Unsupported bot mode: {mode!r}")
    if mode == "live" and not i_understand_live:
        raise RuntimeError("Refusing to run in live mode without explicit `--i-understand-live`.")

    session_id = f"{mode}-{uuid.uuid4().hex[:8]}"
    resolved_data_dir = data_dir or cfg.storage.data_dir
    spool = RotatingJsonlSpool(
        data_dir=resolved_data_dir,
        rotate_minutes=cfg.storage.rotate_minutes,
        min_free_gib=cfg.storage.min_free_gib,
        writer_tag=session_id,
    )
    bot_filter = build_requester_bot_filter(cfg.feeds, resolved_data_dir)

    corr = CorrelationEstimator(cfg.correlation, cfg.pricing)
    quoter = QuoteEngine(cfg, corr)
    portfolio = Portfolio(
        initial_capital_usd=cfg.risk.initial_capital_usd,
        pending_reserve_factor=cfg.risk.pending_reserve_factor,
    )
    risk_mgr = RiskManager(cfg.risk, portfolio, corr)
    catalog = MarketCatalog(max_legs=250_000)

    def on_lifecycle(ev: QuoteLifecycleEvent) -> None:
        spool.write(
            "quote_lifecycle",
            {
                "rfq_id": ev.rfq_id,
                "quote_id": ev.quote_id,
                "revision": ev.revision,
                "stage": ev.stage,
                "fair_price": ev.fair_price,
                "quoted_price_e6": ev.quoted_price_e6,
                "size_e6": ev.size_e6,
                "expected_edge_bps": ev.expected_edge_bps,
                "reason": ev.reason,
                "explanation_json": ev.explanation_json,
                "ts_ns": ev.ts_ns,
                "session_id": ev.session_id,
            },
            ts_ns=ev.ts_ns,
        )

    def on_execution(fill: Fill) -> None:
        spool.write(
            "executions",
            {
                "rfq_id": fill.rfq_id,
                "quote_id": fill.quote_id,
                "condition_id": fill.condition_id,
                "direction": fill.direction,
                "status": fill.status,
                "fill_price_e6": fill.fill_price_e6,
                "fill_size_e6": fill.fill_size_e6,
                "fair_price": fill.fair_price,
                "expected_edge_usd": fill.expected_edge_usd,
                "funding_source": fill.funding_source,
                "tx_hash": fill.tx_hash,
                "mode": fill.mode,
                "ts_ns": fill.ts_ns,
                "session_id": session_id,
            },
            ts_ns=fill.ts_ns,
        )

    def on_book_update(book: LegBook) -> None:
        p = bounded_book_mid(book)
        if p is not None and 0.0 < p < 1.0:
            corr.update_leg_price(book.leg_position_id, p, book.recv_ts_ns)

    def on_settlement(st: Settlement) -> None:
        leg_meta_map = {
            pid: m for pid in st.leg_position_ids if (m := catalog.get_leg(pid)) is not None
        }
        if paper_exec is not None:
            paper_exec.on_settlement(st, leg_meta_map=leg_meta_map)
        else:
            corr.record_settlement(st, leg_meta_map)
            portfolio.apply_settlement(st)

    clob_holder: list[ClobMarketListener] = []

    def on_leg_resolved_from_poll(pid: str, _outcome: float) -> None:
        if clob_holder:
            clob_holder[0].unsubscribe_position_ids([pid], mark_resolved=True)

    catalog_client = CatalogClient(
        cfg.feeds,
        catalog,
        on_settlement=on_settlement,
        on_leg_resolved=on_leg_resolved_from_poll,
    )

    def on_clob_market_resolved(_cond_id: str, event: dict[str, Any], recv_ts_ns: int) -> None:
        catalog_client.record_clob_market_resolved(event, recv_ts_ns)

    clob_listener = ClobMarketListener(
        cfg.feeds,
        catalog,
        on_book_update=on_book_update,
        on_market_resolved=on_clob_market_resolved,
    )
    clob_holder.append(clob_listener)

    paper_exec: PaperExecutor | None = None
    live_exec: LiveExecutor | None = None
    rfq_listener_holder: list[CombosRFQListener] = []

    async def _send_ws(payload: dict[str, Any]) -> None:
        await rfq_listener_holder[0].send_json(payload)

    if mode == "paper":
        paper_exec = PaperExecutor(
            cfg,
            quoter,
            risk_mgr,
            portfolio,
            session_id=session_id,
            on_lifecycle=on_lifecycle,
            on_execution=on_execution,
        )
    else:
        live_exec = LiveExecutor(
            cfg,
            creds,
            quoter,
            risk_mgr,
            portfolio,
            _send_ws,
            i_understand_live=True,
            session_id=session_id,
            on_lifecycle=on_lifecycle,
            on_execution=on_execution,
        )
        live_exec.acquire_one_writer_lock()
        live_exec.run_preflight()

    resolve_queue: asyncio.Queue[tuple[str, ...]] = asyncio.Queue(maxsize=2048)

    async def on_rfq_request(req: RFQRequest) -> None:
        catalog.register_combo(req.condition_id, req.leg_position_ids)
        legs_meta: list[LegMeta] = []
        missing: list[str] = []
        books: dict[str, LegBook | None] = {}
        for pid in req.leg_position_ids:
            m = catalog.get_leg(pid)
            if m is None:
                missing.append(pid)
                legs_meta.append(LegMeta(leg_position_id=pid))
            else:
                legs_meta.append(m)
                clob_listener.request_subscribe_position_ids([pid])
            books[pid] = clob_listener.get_leg_book(pid)
        if missing:
            with contextlib.suppress(asyncio.QueueFull):
                resolve_queue.put_nowait(tuple(missing))
        if paper_exec is not None:
            paper_exec.on_rfq(req, books, legs_meta)
        elif live_exec is not None:
            await live_exec.handle_rfq_request(req, books, legs_meta)

    async def on_rfq_trade(tr: RFQTrade) -> None:
        catalog.register_combo(tr.condition_id, tr.leg_position_ids, priority=True)
        if paper_exec is not None:
            books = {pid: clob_listener.get_leg_book(pid) for pid in tr.leg_position_ids}
            paper_exec.on_rfq_trade(tr, leg_books=books, now_ns=tr.recv_ts_ns)

    async def on_ws_msg(msg: dict[str, Any], recv_ts_ns: int, _conn_id: str) -> None:
        if live_exec is not None:
            pids = msg.get("leg_position_ids") or []
            books = {str(pid): clob_listener.get_leg_book(str(pid)) for pid in pids}
            await live_exec.handle_ws_message(msg, recv_ts_ns, books)

    rfq_listener = CombosRFQListener(
        cfg.feeds,
        creds,
        session_id=session_id,
        on_rfq_request=on_rfq_request,
        on_rfq_trade=on_rfq_trade,
        on_message=on_ws_msg,
        bot_filter=bot_filter,
    )
    rfq_listener_holder.append(rfq_listener)

    stop_event = asyncio.Event()

    def _stop() -> None:
        stop_event.set()
        rfq_listener.stop()
        clob_listener.stop()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, _stop)

    try:
        gamma_legs = await catalog_client.fetch_gamma_combo_markets(max_pages=6)
        clob_listener.request_subscribe_position_ids(
            [m.leg_position_id for m, _ in gamma_legs[:400]]
        )
    except Exception as exc:
        log.warning("Initial catalog load warning: %s", exc)

    async def resolver_loop() -> None:
        while not stop_event.is_set():
            try:
                pids = await asyncio.wait_for(resolve_queue.get(), timeout=1.0)
            except TimeoutError:
                continue
            resolved = await catalog_client.resolve_position_ids(pids)
            if resolved:
                clob_listener.request_subscribe_position_ids(
                    [m.leg_position_id for m, _ in resolved]
                )

    async def settlement_loop() -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(
                    stop_event.wait(), timeout=cfg.feeds.settlement_poll_interval_s
                )
                return
            except TimeoutError:
                pass
            try:
                await catalog_client.poll_settlements()
            except Exception as exc:
                log.warning("Bot settlement poll failed: %s", exc)

    async def telemetry_loop() -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=cfg.feeds.telemetry_interval_s)
                return
            except TimeoutError:
                pass
            spool.close_stale_handles()
            if bot_filter is not None:
                bot_filter.flush_if_dirty()
            if live_exec is not None and live_exec.is_kill_file_present():
                log.critical("KILL file detected! Canceling open quotes and halting.")
                await live_exec.cancel_all_open_quotes()
                _stop()
                return
            log.info(
                "BOT[%s] rfq_in=%d bot_drop=%d bot_bans=%d fills=%d equity=$%.2f free=$%.2f locked=$%.2f pending=%d books=%d",
                mode,
                rfq_listener.rfq_received,
                rfq_listener.rfq_dropped_bot,
                rfq_listener.bot_active_bans,
                portfolio.n_fills,
                portfolio.equity_mtm_usd,
                portfolio.free_pusd,
                portfolio.executed_locked_cost_usd,
                len(portfolio.pending),
                clob_listener.tracked_book_count,
            )

    tasks = [
        asyncio.create_task(rfq_listener.run()),
        asyncio.create_task(clob_listener.run()),
        asyncio.create_task(resolver_loop()),
        asyncio.create_task(settlement_loop()),
        asyncio.create_task(telemetry_loop()),
    ]
    if duration_s > 0:

        async def _timer() -> None:
            await asyncio.sleep(duration_s)
            _stop()

        tasks.append(asyncio.create_task(_timer()))

    try:
        await asyncio.gather(*tasks)
    finally:
        # Cancel open live quotes BEFORE stopping rfq_listener so cancel frames go out over live WS
        if live_exec is not None:
            with contextlib.suppress(Exception):
                await live_exec.cancel_all_open_quotes()
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if bot_filter is not None:
            bot_filter.save()
        if live_exec is not None:
            live_exec.close()
        await catalog_client.close()
        spool.close()

    return {
        "mode": mode,
        "session_id": session_id,
        "rfq_received": rfq_listener.rfq_received,
        "rfq_dropped_bot": rfq_listener.rfq_dropped_bot,
        "bot_active_bans": rfq_listener.bot_active_bans,
        "fills": portfolio.n_fills,
        "equity_mtm_usd": portfolio.equity_mtm_usd,
        "realized_pnl_usd": portfolio.realized_pnl_usd,
    }
