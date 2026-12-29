"""Standalone read-only v2 capture supervisor. No paper, UI, or trade execution path."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import gc
import logging
import signal
import time
import uuid
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

from poly_rfq.config import AppConfig, PolymarketCredentials
from poly_rfq.execution.rate_limit import build_requester_bot_filter
from poly_rfq.feeds.capture import MarketCapture
from poly_rfq.storage.capture_worker import metrics
from poly_rfq.storage.ingress import CaptureWriter
from poly_rfq.storage.journal import JournalError
from poly_rfq.storage.journal_events import Kind

log = logging.getLogger(__name__)


async def run_capture(
    cfg: AppConfig,
    creds: PolymarketCredentials,
    root: Path,
    *,
    duration_s: float = 0,
    decision_only: bool = False,
):
    if not creds.has_l2_auth:
        raise ValueError("Missing read-only feed credentials")
    if not 0 <= duration_s < float("inf"):
        raise ValueError("Invalid duration")
    # The legacy filter can synchronously autosave in allow(). Move v2 writes
    # off-loop instead, retaining only detached ban records in the save task.
    feeds = replace(cfg.feeds, bot_filter_autosave_interval_s=float("inf"))
    state = root.parent / "filter-state"
    bot = build_requester_bot_filter(feeds, state)
    sink = CaptureWriter(root, min_free_gib=cfg.storage.min_free_gib)
    session = f"feed-{uuid.uuid4().hex[:12]}"
    stop = asyncio.Event()
    monitor_stop = asyncio.Event()
    tasks = []
    signals = []
    complete = False
    sealed = False
    capture = None
    monitor = None
    loop = asyncio.get_running_loop()
    # gc callbacks can run on a worker thread. Only accumulate monotonic
    # process-wide high-water marks; do not touch the sequencer from here.
    gc_start = 0
    gc_max_ns = [0, 0, 0]

    def measure_gc(phase, info):
        nonlocal gc_start
        if phase == "start":
            gc_start = time.monotonic_ns()
        elif gc_start:
            gen = info["generation"]
            gc_max_ns[gen] = max(gc_max_ns[gen], time.monotonic_ns() - gc_start)
            gc_start = 0

    gc.callbacks.append(measure_gc)
    try:
        capture = MarketCapture(session, feeds, creds, bot, sink.emit, decision_only=decision_only)
        clob, rfq, client = capture.clob, capture.rfq, capture.client
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.add_signal_handler(sig, stop.set)
                signals.append(sig)

        async def initial_catalog():
            for call, pages in [
                (client.fetch_gamma_combo_markets, 8),
                (client.fetch_combo_catalog, 6),
            ]:
                try:
                    items = await call(max_pages=pages)
                    if call == client.fetch_gamma_combo_markets:
                        clob.request_subscribe_position_ids(
                            [m.leg_position_id for m, _ in items[:400]], prefetch=True
                        )
                except Exception as exc:
                    capture.health.record("catalog_failure", error=type(exc).__name__)
                    log.warning("Catalog bootstrap unavailable (%s)", type(exc).__name__)

        async def periodic(interval, action, label):
            while True:
                await asyncio.sleep(max(0.1, interval))
                try:
                    await action()
                except Exception as exc:
                    capture.health.record(label + "_failure", error=type(exc).__name__)
                    log.warning("%s failed: %s", label, type(exc).__name__)

        async def watchdog():
            tick = 0
            while True:
                sink.check()
                if capture.failure:
                    raise JournalError("Market callback failed") from capture.failure
                tick += 1
                capture.publish(Kind.CLOCK, "clock", time.time_ns(), tick=tick)
                await asyncio.sleep(0.25)

        async def telemetry():
            while True:
                await asyncio.sleep(max(0.25, feeds.telemetry_interval_s))
                info = await asyncio.to_thread(metrics, root, cfg.storage.min_free_gib)
                capture.health.record("storage", **info)
                log.info(
                    "Capture high=%s archive_lag=%s free_bytes=%s hot_headroom_s=%s",
                    info["high"],
                    info["archive_lag_events"],
                    info["free_bytes"],
                    info["hot_headroom_s"],
                )
                if bot and bot._dirty:
                    snapshot = copy.copy(bot)
                    snapshot._bans = OrderedDict(
                        (rid, replace(value)) for rid, value in bot._bans.items()
                    )
                    bot._dirty = False
                    if not await asyncio.to_thread(snapshot.save):
                        bot._dirty = True

        def counters():
            return dict(
                **sink.metrics(),
                capture_sealed=sealed,
                capture_failed=(capture.failure is not None or sink.abort_event.is_set()),
                resolve_depth=capture.pending.qsize(),
                clob_frames=clob.frames_received,
                market_delivery=clob.delivery_sample(),
                clob_shards=clob.active_shard_count,
                clob_subs=clob.subscribed_token_count,
                rfq_trades=rfq.trades_received,
                rfq_reconnects=rfq.reconnects,
                clob_reconnects=clob.reconnects,
                ignored_before_snapshot=clob.ignored_before_snapshot,
                book_invalidations=clob.book_invalidations,
                evictions=clob.evictions,
                prefetch_skipped=clob.prefetch_skipped,
                dwell_skipped=clob.dwell_skipped,
                rerouted=clob.rerouted,
                forced_rotations=clob.forced_rotations,
                ticket_books=dict(capture.ticket_books),
                gc_max_ms_by_generation=[round(t / 1e6, 3) for t in gc_max_ns],
                depth_seen=capture.depth_seen,
                empty_side_updates=clob.empty_side_updates,
                two_sided_recoveries=clob.two_sided_recoveries,
                one_sided_books=len(clob._one_sided),
                bot_dropped=rfq.rfq_dropped_bot,
                duplicate_requests=rfq.rfq_deduped,
                duplicate_trades=rfq.trades_deduped,
            )

        monitor = asyncio.create_task(
            capture.health.monitor(
                monitor_stop, root / "diagnostics" / f"{session}.jsonl", feeds, counters
            )
        )
        stopping = asyncio.create_task(stop.wait())
        tasks = [
            stopping,
            asyncio.create_task(rfq.run()),
            asyncio.create_task(clob.run()),
            asyncio.create_task(capture.resolver()),
            asyncio.create_task(watchdog()),
            asyncio.create_task(telemetry()),
            asyncio.create_task(
                periodic(
                    feeds.catalog_refresh_interval_s,
                    lambda: client.fetch_gamma_combo_markets(max_pages=4),
                    "refresh",
                )
            ),
            asyncio.create_task(
                periodic(feeds.settlement_poll_interval_s, client.poll_settlements, "settlements")
            ),
        ]
        initial = asyncio.create_task(initial_catalog())
        try:
            done, _ = await asyncio.wait(
                [*tasks, monitor], timeout=duration_s or None, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                task.result()
                if task is not stopping:
                    raise JournalError("A feed task exited early")
            complete = True
        finally:
            tasks.append(initial)
    finally:
        gc.callbacks.remove(measure_gc)
        for sig in signals:
            loop.remove_signal_handler(sig)
        clean = False
        try:
            if capture:
                capture.rfq.stop()
                capture.clob.stop()
                for task in tasks:
                    task.cancel()
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for result in results:
                    if isinstance(result, Exception):
                        raise result
                if capture.failure:
                    raise JournalError("Capture failure") from capture.failure
                if complete:
                    capture.publish(
                        Kind.CONNECTION,
                        "session",
                        time.time_ns(),
                        action="end",
                        depth_seen=capture.depth_seen,
                    )
                    clean = True
        finally:
            try:
                # Cancel the loop timer before final delivery on a worker thread.
                # close() owns the last batch and always joins even on overflow.
                if sink.timer is not None:
                    sink.timer.cancel()
                    sink.timer = None
                await asyncio.to_thread(sink.close, complete=clean)
                sealed = clean
                if clean:
                    capture.health.record(
                        "storage",
                        **await asyncio.to_thread(metrics, root, cfg.storage.min_free_gib),
                    )
            finally:
                if capture:
                    await capture.client.close()
                monitor_stop.set()
                if monitor:
                    await monitor
                if bot:
                    await asyncio.to_thread(bot.save)
    return sink.metrics()
