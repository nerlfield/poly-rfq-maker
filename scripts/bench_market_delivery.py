"""Offline loopback probe: real WS queues, subscriptions, depth, jumps and quote cuts.

Use a separate sender process so slow ingestion cannot quietly slow the producer.
No RFQ stream, strategy, storage, external listener or credential loading.
"""

import argparse
import asyncio
import json
import multiprocessing
import sys
import time
from pathlib import Path

import websockets
from websockets.exceptions import ConnectionClosedError

sys.path.append(str(Path(__file__).resolve().parents[1]))
from poly_rfq.config import FeedsConfig, PolymarketCredentials
from poly_rfq.feeds.capture import MarketCapture
from poly_rfq.feeds.health import percentiles
from poly_rfq.types import LegMeta

SOCKETS, TOKENS = 12, 12_000


async def receive(pipe):
    while not pipe.poll():
        await asyncio.sleep(0.002)
    return pipe.recv()


async def send_load(pipe, seconds, rate, batch_size):
    peers = {}
    finished = False
    levels = dict(bids=[dict(price=0.49, size=400)], asks=[dict(price=0.51, size=400)])

    async def serve(ws):
        tokens = peers[ws] = []
        try:
            async for text in ws:
                if text == "PING":
                    await ws.send("PONG")
                    continue
                batch = json.loads(text)["assets_ids"]
                tokens.extend(batch)
                stamp = time.time_ns() // 10**6 - 600_000  # old quiet snapshot
                await ws.send(
                    json.dumps([dict(asset_id=t, timestamp=stamp, **levels) for t in batch])
                )
        except ConnectionClosedError as exc:
            # Cancellation in ClientConnection.__aexit__ closes with 1011.
            if not finished or exc.rcvd is None or exc.rcvd.code != 1011:
                raise

    async with websockets.serve(serve, "127.0.0.1", 0) as server:
        pipe.send(server.sockets[0].getsockname()[1])
        if await receive(pipe) != "ready":
            return
        if sorted(map(len, peers.values())) != [TOKENS // SOCKETS] * SOCKETS:
            raise RuntimeError("Unexpected subscription distribution")
        frames = {}
        for ws, tokens in peers.items():
            frames[ws] = [
                json.dumps(
                    [
                        dict(
                            timestamp="STAMP",
                            price_changes=[
                                dict(asset_id=t, side="BUY", price=0.49, size=400 + j % 2)
                            ],
                        )
                        for j, t in enumerate(tokens[i : i + batch_size])
                    ]
                )
                for i in range(0, len(tokens), batch_size)
            ]
        turns = rate // (SOCKETS * batch_size)
        start = time.monotonic()
        max_slip = 0
        for j in range(seconds * turns):
            target = start + j / turns
            await asyncio.sleep(max(0, target - time.monotonic()))
            max_slip = max(max_slip, time.monotonic() - target)
            stamp = str(time.time_ns() // 10**6)
            for ws, messages in frames.items():
                await ws.send(messages[j % len(messages)].replace("STAMP", stamp))
        finished = True
        pipe.send((start, time.monotonic() - start, max_slip))
        await receive(pipe)  # keep answering heartbeats through the last delivery


def producer(*args):
    asyncio.run(send_load(*args))


async def measure(pipe, seconds, rate, batch_size):
    port = await receive(pipe)
    cfg = FeedsConfig(
        clob_ws_url=f"ws://127.0.0.1:{port}",
        clob_ws_dedup_complements=True,
        clob_ws_ping_interval_s=1,
    )
    feed = MarketCapture(
        "loopback", cfg, PolymarketCredentials(), None, lambda _: None, decision_only=True
    )
    clob, h = feed.clob, feed.health
    for i in range(TOKENS):
        for suffix, side in (("a", "Yes"), ("b", "No")):
            feed.catalog.upsert_leg(LegMeta(f"{i}{suffix}", str(i), outcome_side=side))
    clob.request_subscribe_position_ids([f"{i}a" for i in range(TOKENS)])
    ticks = []
    checks = verified = 0

    async def monitor():
        nonlocal checks, verified
        while True:
            target = time.monotonic() + 0.1
            await asyncio.sleep(0.1)
            ticks.append((time.monotonic() - target) * 1000)
            h._tick()
            now = time.time_ns()
            for sh in clob._shards:
                pid = next(iter(sh.tokens))
                for name in (pid, pid[:-1] + "b"):
                    checked = feed.view(name, now).book
                    checks += 1
                    verified += int(checked is not None and checked.ws_verified_ns == now)

    task = asyncio.create_task(clob.run())
    watchdog = asyncio.create_task(monitor())
    try:
        async with asyncio.timeout(15):
            while clob.tracked_book_count < TOKENS or not all(
                h.connections[sh.conn_id].pong_ns for sh in clob._shards
            ):
                await asyncio.sleep(0.02)
        warmup = clob.delivery_sample()
        checks = verified = 0
        ticks.clear()
        pipe.send("ready")
        async with asyncio.timeout(seconds + 15):
            while feed.depth_seen < TOKENS + rate * seconds:
                await asyncio.sleep(0.001)
            end = time.monotonic()
            start, send_s, slip = await receive(pipe)
        stats = clob.delivery_sample()
        increments = [r["increment_skew"] for r in stats.values()]
        if (
            not checks
            or watchdog.done()
            or feed.failure
            or clob.reconnects
            or sum(i["events"] for i in increments) != rate * seconds
        ):
            raise RuntimeError("Discontinuity or incorrect update count")
        return dict(
            sockets=len(stats),
            updates_per_message=batch_size,
            subscriptions=sum(r["wired"] for r in stats.values()),
            old_snapshots=sum(r["snapshot_skew"]["ge_5s"] for r in warmup.values()),
            updates=rate * seconds,
            target_updates_s=rate,
            sent_updates_s=round(rate * seconds / send_s),
            sender_slip_ms=round(slip * 1000, 3),
            delivered_updates_s=round(rate * seconds / (end - start)),
            queue_max_ms=max(r["max_wait_ms"] for r in stats.values()),
            peak_pending=max(r["peak_pending"] for r in stats.values()),
            max_increment_skew_ms=max(i["max_ms"] for i in increments),
            late_increments=sum(i["ge_5s"] for i in increments),
            delivery_blocks=sum(r["event"] == "delivery_block" for r in h.events),
            loop_lag_ms=percentiles(ticks),
            checks=checks,
            verified=verified,
            reconnects=clob.reconnects,
        )
    finally:
        watchdog.cancel()
        clob.stop()
        await asyncio.gather(watchdog, return_exceptions=True)
        await task
        await feed.client.close()


def exercise(seconds, rate, batch_size):
    if seconds <= 0 or rate <= 0 or rate % (batch_size * SOCKETS):
        raise ValueError("Use positive seconds and a rate divisible by batch size * sockets")
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe()
    process = ctx.Process(target=producer, args=(writer, seconds, rate, batch_size))
    process.start()
    writer.close()
    try:
        result = asyncio.run(measure(reader, seconds, rate, batch_size))
        reader.send("stop")
    finally:
        reader.close()
        process.join(3)
        if process.is_alive():
            process.terminate()
            process.join()
    if process.exitcode != 0:
        raise RuntimeError("Loopback producer failed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--rate", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, choices=(1, 10), default=10)
    args = parser.parse_args()
    print(json.dumps(exercise(args.seconds, args.rate, args.batch_size), indent=2))
