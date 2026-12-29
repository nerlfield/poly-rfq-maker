"""Offline RFQ/CLOB callback stress fixture. No sockets, credentials, or production data."""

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
from poly_rfq.execution.paper_desk import StrategyTracker
from poly_rfq.feeds.catalog import MarketCatalog
from poly_rfq.feeds.clob_ws import ClobMarketListener
from poly_rfq.feeds.health import FeedHealth, ProcessCPU, fresh_book, percentiles
from poly_rfq.feeds.rfq_ws import CombosRFQListener
from poly_rfq.pricing.physics import Soccer4DCalibrator
from poly_rfq.storage.spool import RotatingJsonlSpool
from poly_rfq.types import LegMeta, RFQRequest
from scripts.run_listener import AsyncSpoolSink


async def exercise(
    mode: str, root: Path, *, count: int, rate: int, burst: int, updates: int
) -> dict:
    """Pace bursts by scheduled arrival, not completion. Report backlog even when the loop stalls."""
    if mode not in ("reader", "record", "paper") or min(count, rate, burst, updates) < 1:
        raise ValueError("Unknown mode or non-positive load")
    cfg = FeedsConfig(clob_ws_max_sockets=1)  # fixture injects all frames on clob-0
    health = FeedHealth(mode)
    catalog = MarketCatalog()
    metas = [
        LegMeta(str(i), f"condition-{i}", event_id=f"event-{i}", slug=f"fixture-{i}")
        for i in range(32)
    ]
    for m in metas:
        catalog.upsert_leg(m, clob_token_id=m.leg_position_id)
    clob = ClobMarketListener(cfg, catalog, health=health)
    clob.request_subscribe_position_ids([m.leg_position_id for m in metas])
    health.attempt("clob-0")
    health.subscribed("clob-0", [m.leg_position_id for m in metas])
    snapshots = [
        json.dumps(
            dict(
                event_type="book",
                asset_id=m.leg_position_id,
                bids=[dict(price="0.49", size="500")],
                asks=[dict(price="0.51", size="500")],
            )
        )
        for m in metas
    ]
    for frame in snapshots:
        clob._handle_raw_text(frame, time.time_ns(), "clob-0")
    trackers = (
        [
            StrategyTracker(f"fixture-{i}", mode="naive" if i == 1 else "m7", corr_shock=shock)
            for i, shock in enumerate((0, 0, -0.15, 0.15))
        ]
        if mode == "paper"
        else []
    )
    calibrator = Soccer4DCalibrator(bucket_seconds=120)
    spool = RotatingJsonlSpool(root, min_free_gib=0.25) if mode != "reader" else None
    sink = AsyncSpoolSink(spool) if spool else None

    def on_request(req: RFQRequest) -> None:
        ids = req.leg_position_ids
        books = {pid: clob.get_leg_book(pid) for pid in ids}
        health.request(
            0, req.recv_ts_ns, all(fresh_book(b, req.recv_ts_ns) for b in books.values())
        )
        if trackers:
            legs = [metas[int(pid)] for pid in ids]
            phys = None
            for tracker in trackers:
                row = tracker.evaluate_rfq(
                    req,
                    legs,
                    [0.5, 0.5],
                    [0.02, 0.02],
                    [0.0, 0.0],
                    calibrator=calibrator,
                    match_legs_provider=catalog.get_legs_for_match,
                    leg_books=books,
                    now_ns=req.recv_ts_ns,
                    precomputed_phys=phys,
                )
                phys = phys or row.get("_phys")

    def raw(stream, conn, msg_type, payload, ts_ns, exch_ms, rid):
        if sink:
            sink.enqueue_raw(stream, conn, mode, msg_type, payload, ts_ns, exch_ms, rid)

    rfq = CombosRFQListener(
        cfg,
        PolymarketCredentials(),
        health=health,
        on_rfq_request=on_request,
        on_raw_message=raw if sink else None,
    )
    # Pre-serialize a small cyclic workload. Format only the unique ID in the measured loop.
    requests = [
        json.dumps(
            dict(
                type="RFQ_REQUEST",
                rfq_id="fixture-NUMBER",
                leg_position_ids=[str(i), str((i + 1) % 32)],
                requestor_public_id="fixture",
                condition_id=f"combo-{i}",
                direction="BUY",
                side="YES",
                requested_size=dict(unit="notional", value_e6="5000000"),
            )
        )
        for i in range(32)
    ]
    cpu = ProcessCPU()
    start = time.monotonic()
    lag = []
    peak_queue = 0
    try:
        for i in range(0, count, burst):
            due = start + i / rate
            await asyncio.sleep(max(0, due - time.monotonic()))
            lag.append(max(0, time.monotonic() - due) * 1000)
            for j in range(i, min(count, i + burst)):
                for k in range(updates):
                    clob._handle_raw_text(
                        snapshots[(j * updates + k) % 32], time.time_ns(), "clob-0"
                    )
                await rfq._handle_raw_text(
                    requests[j % 32].replace("NUMBER", str(j)), time.time_ns(), "rfq-0"
                )
            if sink:
                peak_queue = max(peak_queue, sink.queue_size())
        elapsed = time.monotonic() - start
    finally:
        if sink:
            sink.close()
    if health.requests != count or (spool and spool.records_written != count):
        raise RuntimeError("Missing callbacks or writes in local load fixture")
    return dict(
        mode=mode,
        requests=count,
        rate=rate,
        burst=burst,
        market_updates=updates * count,
        batch_lateness_ms=percentiles(lag),
        elapsed_s=round(elapsed, 4),
        cpu_pct=cpu.sample(),
        peak_queue=peak_queue,
        rows=spool.records_written if spool else 0,
        fresh=health.fresh,
        quotes=[t.counts["quoted"] for t in trackers],
    )


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rate", type=int, default=400, help="Scheduled requests per second")
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--burst", type=int, default=20)
    ap.add_argument("--updates", type=int, default=10, help="CLOB snapshots per RFQ")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        results = [
            await exercise(mode, Path(temp) / mode, **vars(args))
            for mode in ("reader", "record", "paper")
        ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
