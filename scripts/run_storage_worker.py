#!/usr/bin/env python3
"""Process 2: Independent Zstd-3 Parquet compaction worker (runs at low CPU priority `nice 10`).

Watches `<data_dir>/_live/<table>/*.jsonl`, compacts closed UTC rotation buckets into
Zstd level-3 Parquet via atomic `.tmp -> os.replace()`, preserves truncated crash tails
as `.partial`, and pauses gracefully if free disk space drops below `min_free_gib`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import resource
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import contextlib

from poly_rfq.config import load_config
from poly_rfq.storage.parquet_worker import ParquetCompactionWorker

log = logging.getLogger("poly_rfq.storage_worker")


def _rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate-process Zstd Parquet compaction worker.")
    parser.add_argument("--config", default="config/default.toml", help="TOML config path.")
    parser.add_argument("--data-dir", default=None, help="Override data directory.")
    parser.add_argument(
        "--once", action="store_true", help="Run a single compaction pass and exit."
    )
    parser.add_argument(
        "--include-current",
        action="store_true",
        help="Also compact active current-bucket files (use only when writers are stopped).",
    )
    parser.add_argument(
        "--journal", type=Path, help="V2 journal directory instead of legacy JSONL compaction"
    )
    parser.add_argument(
        "--retire-after-seconds",
        type=float,
        help="V2 only: remove verified hot segments after this grace period and all consumer acknowledgements",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    with contextlib.suppress(OSError):
        os.nice(10)

    cfg = load_config(args.config)
    data_dir = args.data_dir or cfg.storage.data_dir

    if args.journal is None and args.retire_after_seconds is not None:
        parser.error("--retire-after-seconds requires --journal")
    if args.journal is not None and (args.include_current or args.data_dir):
        parser.error("--data-dir and --include-current are legacy-only")
    if args.journal:
        from poly_rfq.storage.capture_worker import ArchiveWorker

        worker = ArchiveWorker(
            args.journal,
            min_free_gib=cfg.storage.min_free_gib,
            retire_after_s=args.retire_after_seconds,
        )
    else:
        worker = ParquetCompactionWorker(
            data_dir=data_dir,
            rotate_minutes=cfg.storage.rotate_minutes,
            batch_rows=cfg.storage.batch_rows,
            zstd_level=cfg.storage.zstd_level,
            min_free_gib=cfg.storage.min_free_gib,
            close_grace_seconds=cfg.storage.close_grace_seconds,
        )

    stop_requested = False

    def _handle_stop(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        log.info("Received signal %d; finishing current pass and exiting...", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    if args.journal:
        while not stop_requested:
            report = worker.run_once()
            print(json.dumps(report), flush=True)
            if args.once:
                break
            time.sleep(max(0.1, cfg.storage.worker_poll_interval_s))
        return

    log.info(
        "Parquet worker started: data_dir=%s rotate=%dm batch=%d zstd=%d min_free=%.1fGiB",
        data_dir,
        cfg.storage.rotate_minutes,
        cfg.storage.batch_rows,
        cfg.storage.zstd_level,
        cfg.storage.min_free_gib,
    )

    last_heartbeat = time.monotonic()
    while not stop_requested:
        stats = worker.compact_once(include_current=args.include_current)
        if stats.files_processed > 0 or stats.partial_tails_saved > 0 or stats.paused_low_disk:
            rss_mb = _rss_mb()
            log.info(
                "Compacted files=%d rows=%d deduped=%d partials=%d skipped_active=%d "
                "backlog=%d free_gib=%.2f rss_mb=%.1f paused=%s",
                stats.files_processed,
                stats.rows_written,
                stats.rows_deduped,
                stats.partial_tails_saved,
                stats.files_skipped_active,
                worker.pending_backlog_count(),
                worker.free_gib(),
                rss_mb,
                stats.paused_low_disk,
            )
        elif time.monotonic() - last_heartbeat >= 60.0:
            last_heartbeat = time.monotonic()
            rss_mb = _rss_mb()
            log.info(
                "Worker idle: active_files=%d free_gib=%.2f rss_mb=%.1f",
                stats.files_skipped_active,
                worker.free_gib(),
                rss_mb,
            )

        if args.once:
            break
        time.sleep(cfg.storage.worker_poll_interval_s)

    log.info("Parquet worker exited cleanly.")


if __name__ == "__main__":
    main()
