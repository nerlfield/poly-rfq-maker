#!/usr/bin/env python3
"""Paced, synthetic journal capacity and retention fixture. Deletes only its own temporary capture."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poly_rfq.feeds.health import percentiles
from poly_rfq.storage.journal import Consumer, JournalWriter
from poly_rfq.storage.journal_archive import archive_closed
from poly_rfq.storage.journal_events import Kind, LegView, Packet, Stamp
from poly_rfq.types import BookLevel, LegBook, LegMeta, RFQRequest
from scripts.journal import verify


def exercise(root: Path, rate: int, seconds: int, updates: int) -> dict:
    if min(rate, seconds, updates) < 1:
        raise ValueError("Positive fixture sizes required")
    n = rate * seconds
    lateness = []
    peak = 0
    peak_bytes = 0
    counter = 0
    bytes_per_second = [0] * seconds
    with JournalWriter(root, segment_bytes=4 << 20) as writer:
        # The desk is intentionally paused: writes must never wait for its offset.
        consumer = Consumer(root, "lagging-desk", "fixture-v1")
        start = time.monotonic()
        ts0 = time.time_ns()
        for i in range(n):
            if i % 10 == 0:
                due = start + i / rate
                delay = due - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                lateness.append(max(0, time.monotonic() - due) * 1000)
            now = ts0 + i * 10**9 // rate
            for j in range(updates):
                counter += 1
                packet = Packet.observation(
                    Stamp("clob-1", 1, counter, now, now),
                    Kind.DELTA,
                    pid=str(j % 2),
                    version=counter,
                    side="BUY",
                    price=0.49,
                    size=200 + counter % 500,
                )
                writer.offer(packet)
                bytes_per_second[i // rate] += len(packet.body)
            ids = ("0", "1")
            views = []
            for pid in ids:
                book = LegBook(
                    pid,
                    bids=(BookLevel(0.49, 500.0),),
                    asks=(BookLevel(0.51, 500.0),),
                    best_bid=0.49,
                    best_ask=0.51,
                    vwap_mid_100=0.5,
                    recv_ts_ns=now,
                )
                meta = LegMeta(pid, "condition-" + pid, slug="fixture-" + pid)
                views.append(
                    LegView(
                        pid,
                        book,
                        meta,
                        counter - 1 + int(pid) if counter > 1 else 1,
                        1,
                        ts0,
                        0.001,
                        True,
                    )
                )
            req = RFQRequest(
                f"fixture-{i}",
                "synthetic",
                "combo",
                "yes",
                "no",
                ids,
                "BUY",
                requested_value_e6=20000000,
                recv_ts_ns=now,
            )
            packet = Packet.request(
                Stamp("rfq-0", 1, i + 1, now, now),
                req,
                admitted=True,
                reason="pass",
                policy="fixture",
                legs=tuple(views),
            )
            writer.offer(packet)
            bytes_per_second[i // rate] += len(packet.body)
            m = writer.metrics()
            peak = max(peak, m["pending_events"])
            peak_bytes = max(peak_bytes, m["pending_bytes"])
        high = writer.flush()
        dedup_bytes = writer.metrics()["dedup_bytes"]
        elapsed = time.monotonic() - start
    if high != n * (updates + 1):
        raise RuntimeError("Wrong committed watermark")
    while rows := consumer.poll(4096):
        consumer.checkpoint(str(rows[-1].seq).encode())
    if consumer.offset != high:
        raise RuntimeError("Incomplete catch-up")
    a = time.monotonic()
    segments = archive_closed(root)
    archive_seconds = time.monotonic() - a
    check = verify(root)
    if check != verify(root, archive=True) or check["events"] != high:
        raise RuntimeError("Journal and Parquet differ")
    segbytes = sum(p.stat().st_size for p in root.glob("*.seg"))
    parquet = sum(p.stat().st_size for p in (root / "archive").glob("*.parquet"))
    import pyarrow.parquet as pq

    groups = footer = 0
    for path in (root / "archive").glob("*.parquet"):
        metadata = pq.read_metadata(path)
        groups += metadata.num_row_groups
        footer += metadata.serialized_size
    db = sqlite3.connect(root / "index.sqlite")
    try:
        commits = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    finally:
        db.close()
    index_size = (root / "index.sqlite").stat().st_size
    day_scale = 86400 / seconds / 2**30
    return dict(
        rate=rate,
        rfqs=n,
        updates_per_request=updates,
        seconds_to_commit=round(elapsed, 3),
        producer_lateness_ms=percentiles(lateness),
        peak_pending=peak,
        peak_pending_bytes=peak_bytes,
        peak_payload_bytes_per_s=max(bytes_per_second),
        segments=segments,
        segment_bytes=segbytes,
        commits=commits,
        parquet_groups=groups,
        parquet_footer_bytes=footer,
        temporary_dedup_bytes=dedup_bytes,
        index_bytes=index_size,
        parquet_GiB_per_day_at_target=round(parquet * day_scale, 3),
        retained_GiB_per_day_at_target=round((parquet + index_size) * day_scale, 3),
        parquet_bytes=parquet,
        archive_seconds=round(archive_seconds, 3),
        segment_GiB_per_hour_at_target=round(segbytes * 3600 / seconds / 2**30, 3),
        resumed_through=consumer.offset,
        verified=check,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rate", type=int, default=400)
    ap.add_argument("--seconds", type=int, default=5)
    ap.add_argument("--updates", type=int, default=10)
    ap.add_argument(
        "--temp-dir", type=Path, default=None, help="Parent directory on the filesystem to measure"
    )
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=args.temp_dir) as tmp:
        print(
            json.dumps(
                exercise(Path(tmp) / "tape", args.rate, args.seconds, args.updates), indent=2
            )
        )
