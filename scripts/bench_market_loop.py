"""Offline 12-shard depth/jump stress test. Use PYTHONPATH to select a frozen build.

No sockets or disk capture: a unit is one decoded price-change frame applied
through the real CLOB reader. Batch latency is not RFQ or network latency.
"""

import argparse
import asyncio
import gc
import hashlib
import json
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from poly_rfq.config import FeedsConfig, PolymarketCredentials
from poly_rfq.feeds.capture import MarketCapture
from poly_rfq.feeds.health import percentiles
from poly_rfq.types import LegMeta

N = 12000
T = 1_800_000_000_000_000_000


def seed(feed):
    listener = feed.clob
    for i in range(N):
        for side in "ab":
            pid = str(i) + side
            feed.catalog.upsert_leg(
                LegMeta(pid, str(i), outcome_side="Yes" if side == "a" else "No")
            )
        listener.request_subscribe_position_ids([str(i) + "a"])

    def levels(direction):
        return [dict(price=str(0.5 + j * direction * 0.01), size=str(j * 8)) for j in range(1, 21)]

    snapshot = dict(bids=levels(-1), asks=levels(1))
    for shard in listener._shards:
        shard.connected = True
        shard.generation = 1
        shard.wired.update(shard.tokens)
        for pid in shard.tokens:
            listener._apply_event_dict(dict(snapshot, asset_id=pid), T, shard.conn_id, generation=1)
    if listener.tracked_book_count != N:
        raise RuntimeError("Incomplete fixture")
    return [
        json.dumps(
            dict(
                event_type="price_change",
                price_changes=[
                    dict(
                        asset_id=str((i * 31) % N) + "a",
                        price=str(0.49 - 0.01 * (i % 18)),
                        size=str(4 + i % 15),
                        side="BUY",
                        best_bid="0.49",
                        best_ask="0.51",
                    )
                ],
            )
        )
        for i in range(N)
    ]


async def exercise(updates):
    if updates < 100 or updates % 100:
        raise ValueError("Use complete batches of 100 frames")
    feed = MarketCapture(
        "bench",
        FeedsConfig(clob_ws_dedup_complements=True),
        PolymarketCredentials(),
        None,
        lambda event: None,
        decision_only=True,
    )
    listener = feed.clob
    before = {}
    pauses = defaultdict(list)

    def trace(stage, stats):
        generation = stats["generation"]
        now = time.monotonic()
        if stage == "start":
            before[generation] = now
        elif generation in before:
            pauses[generation].append((now - before[generation]) * 1000)

    gc.callbacks.append(trace)
    try:
        payloads = seed(feed)
        durations = []
        digest = hashlib.sha256()
        start = previous = time.perf_counter()
        for j in range(updates):
            i = j % N
            pid = str((i * 31) % N) + "a"
            conn = listener._shards[listener._token_to_shard[pid]].conn_id
            ts = T + j * 73000
            listener._handle_raw_text(payloads[i], ts, conn, generation=1)
            if j % 50 == 0:
                view = feed.view(pid[:-1] + "b", ts)
                digest.update(repr(view).encode())
            if j % 100 == 99:
                await asyncio.sleep(0)
                now = time.perf_counter()
                durations.append((now - previous) * 1000)
                previous = now
        elapsed = time.perf_counter() - start
        if listener.frames_received != updates or feed.depth_seen != N + updates or feed.failure:
            raise RuntimeError("Lost a market update")
        return dict(
            tokens=N,
            frames=updates,
            views=updates // 50,
            views_sha256=digest.hexdigest(),
            frames_per_second=round(updates / elapsed),
            batch_100_ms=percentiles(durations),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gc_max_ms={k: round(max(v), 2) for k, v in pauses.items()},
        )
    finally:
        gc.callbacks.remove(trace)
        await feed.client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=2400000)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(exercise(args.updates)), indent=2))
