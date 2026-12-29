#!/usr/bin/env python3
"""One-second RFQ bursts or paced sustained fixture. No credentials or sockets."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from poly_rfq.config import FeedsConfig, PolymarketCredentials
from poly_rfq.execution.rate_limit import RequesterBotFilter
from poly_rfq.feeds.capture import MarketCapture
from poly_rfq.feeds.health import percentiles
from poly_rfq.storage.capture_worker import ArchiveWorker
from poly_rfq.storage.ingress import CaptureWriter
from poly_rfq.types import LegMeta
from scripts.journal import verify


async def run(root, rate, seconds, updates):
    writer = CaptureWriter(root, min_free_gib=0)
    feed = MarketCapture(
        "fixture",
        FeedsConfig(clob_ws_max_sockets=1),
        PolymarketCredentials(),
        RequesterBotFilter(),
        writer.emit,
    )
    try:
        for pid in ("a", "b"):
            meta = LegMeta(pid, "cond-" + pid, event_id="game-" + pid)
            feed.catalog.upsert_leg(meta)
            feed.meta(meta, time.time_ns())
            feed.clob.request_subscribe_position_ids([pid])
            feed.clob._apply_event_dict(
                dict(
                    event_type="book",
                    asset_id=pid,
                    bids=[dict(price=".49", size="200")],
                    asks=[dict(price=".51", size="300")],
                ),
                time.time_ns(),
                "clob-0",
            )
        request = json.dumps(
            dict(
                type="RFQ_REQUEST",
                rfq_id="IDENTITY",
                condition_id="combo",
                requestor_public_id="PUBLIC",
                leg_position_ids=["a", "b"],
                direction="BUY",
                requested_size=dict(unit="notional", value_e6=20000000),
            )
        )
        delta = '{"event_type":"price_change","price_changes":[{"asset_id":"a","price":"0.49","size":"SIZE","side":"BUY"}]}'
        lag = []
        start = time.perf_counter()
        for i in range(rate * seconds):
            if i % 10 == 0:
                target = start + i / rate
                await asyncio.sleep(max(0, target - time.perf_counter()))
                lag.append((time.perf_counter() - target) * 1000)
            for j in range(updates):
                feed.clob._handle_raw_text(
                    delta.replace("SIZE", str(200 + (i * updates + j) % 500)),
                    time.time_ns(),
                    "clob-0",
                )
            await feed.rfq._handle_raw_text(
                request.replace("IDENTITY", str(i)).replace("PUBLIC", str(i)),
                time.time_ns(),
                "rfq-0",
            )
        ingest = time.perf_counter() - start
        before_close = writer.metrics()
        if feed.failure:
            raise feed.failure
        assert feed.rfq.rfq_received == rate * seconds
        assert feed.clob.frames_received == rate * seconds * updates
        assert writer.submitted == 5 + rate * seconds * (updates + 1)
    except BaseException:
        writer.close(complete=False)
        raise
    finally:
        await feed.client.close()
    writer.close()
    drain = time.perf_counter() - start - ingest
    t = time.perf_counter()
    archive = ArchiveWorker(root, min_free_gib=0).run_once()
    archive_seconds = time.perf_counter() - t
    check = verify(root, archive=True)
    if (
        check != verify(root)
        or check["events"] != writer.submitted
        or archive["archive_lag_events"]
    ):
        raise RuntimeError("Count, watermark or replay digest mismatch")
    return dict(
        rate=rate,
        seconds=seconds,
        updates=updates,
        rfqs=feed.rfq.rfq_received,
        producer_s=round(ingest, 3),
        end_backlog=before_close["ipc_pending"],
        drain_and_stop_s=round(drain, 3),
        archive_s=round(archive_seconds, 3),
        batch_lag_ms=percentiles(lag),
        **writer.metrics(),
        parquet_bytes=archive["archive_bytes"],
        index_bytes=archive["index_bytes"],
        hot_bytes=archive["hot_bytes"],
        verified=check,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=1)
    parser.add_argument("--rate", type=int, required=True)
    parser.add_argument("--updates", type=int, default=1)
    args = parser.parse_args()
    if args.rate <= 0 or args.seconds <= 0 or args.updates < 0:
        parser.error("Invalid rate or duration")
    with tempfile.TemporaryDirectory() as td:
        print(
            json.dumps(
                asyncio.run(run(Path(td) / "capture", args.rate, args.seconds, args.updates)),
                indent=2,
            )
        )
