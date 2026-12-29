#!/usr/bin/env python3
"""Storage-only fixture for one pre-journal recorder partition. Never use for pricing."""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import tempfile
from collections import Counter
from dataclasses import fields
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poly_rfq.storage.journal import JournalWriter, status
from poly_rfq.storage.journal_archive import archive_closed
from poly_rfq.storage.journal_events import Kind, LegView, Packet, Stamp
from poly_rfq.types import LegBook, LegMeta, RFQRequest, RFQTrade
from scripts.journal import verify


def _rows(path):
    with pq.ParquetFile(path) as f:
        for batch in f.iter_batches(batch_size=4096):
            yield from batch.to_pylist()


def _events(path):
    table = path.parent.parent.name
    for row in _rows(path):
        clock = row["recv_ts_ns"]
        if table in ("leg_snapshots", "leg_metadata"):
            clock = max(clock, row["write_ts_ns"])
        yield clock, table, row


def _legs(path):
    # Keep the recorded labels, not later metadata. Intern repeated versions.
    cache = {}
    legs = {}
    names = {f.name for f in fields(LegMeta)}
    for row in _rows(path):
        pid = row["leg_position_id"]
        if row["leg_condition_id"]:
            values = {k: v for k, v in row.items() if k in names}
            meta = LegMeta(**values, tags=tuple(json.loads(row["tags_json"])))
            if pid not in cache or cache[pid][0] != meta:
                cache[pid] = (meta, cache[pid][1] + 1 if pid in cache else 1)
            meta, version = cache[pid]
        else:
            meta, version = None, None
        key = row["rfq_id"], row["leg_idx"]
        if key in legs:
            raise ValueError("Duplicate historical leg")
        legs[key] = (pid, meta, version)
    return legs


def exercise(source: Path, target: Path):
    # One contiguous 5-minute window. Require matching table partitions and no orphan legs.
    folder = source.parent.name
    bucket = source.name.split("_")[1]
    paths = {}
    for table in ["rfq_requests", "rfq_legs", "leg_metadata", "leg_snapshots", "rfq_trades"]:
        matches = list((source.parents[2] / table / folder).glob(f"part_{bucket}_*.parquet"))
        if len(matches) != 1:
            raise ValueError(f"Expected one {table} partition; found {len(matches)}")
        paths[table] = matches[0]
    if source != paths["rfq_requests"]:
        raise ValueError("Expected an RFQ requests part")
    original = {k: p.stat().st_size for k, p in paths.items()}
    legs = _legs(paths.pop("rfq_legs"))
    streams = [sorted(_events(path), key=lambda x: x[0]) for path in paths.values()]
    books = {}
    book_names = {f.name for f in fields(LegBook)}
    started = None
    counts = Counter()
    with JournalWriter(target) as writer:
        for i, (now, table, row) in enumerate(heapq.merge(*streams, key=lambda x: x[0]), 1):
            if started is None:
                started = now
            counts[table] += 1
            stamp = Stamp(
                table, 1, counts[table], row["recv_ts_ns"], now, row.get("exchange_ts_ms", 0)
            )
            if table in ("leg_snapshots", "leg_metadata"):
                pid = row["leg_position_id"]
                kind = Kind.META
                if table == "leg_snapshots":
                    kind = Kind.SNAPSHOT
                    book = LegBook(
                        **{k: v for k, v in row.items() if k in book_names}, observed_ts_ns=now
                    )
                    books[pid] = (book, i)
                packet = Packet.observation(stamp, kind, pid=pid, version=i, record=row)
            else:
                row["leg_position_ids"] = tuple(json.loads(row.pop("leg_position_ids_json")))
                row.pop("write_ts_ns")
                if table == "rfq_trades":
                    packet = Packet.confirmation(stamp, RFQTrade(**row))
                else:
                    row.pop("n_legs")
                    req = RFQRequest(**row)
                    views = []
                    for idx, pid in enumerate(req.leg_position_ids):
                        leg_pid, meta, v = legs.pop((req.rfq_id, idx))
                        if leg_pid != pid:
                            raise ValueError("Leg position mismatch")
                        b, bv = books.get(pid, (None, None))
                        counts["leg_views"] += 1
                        counts["with_metadata"] += int(meta is not None)
                        counts["with_book"] += int(b is not None)
                        views.append(
                            LegView(
                                pid,
                                b,
                                meta,
                                bv,
                                v,
                                now if meta else None,
                                0.0,
                                False,
                                missing_book="" if b else "unavailable",
                                missing_metadata="" if meta else "unavailable",
                            )
                        )
                    packet = Packet.request(
                        stamp,
                        req,
                        admitted=bool(views),
                        reason="size-only",
                        policy="historical",
                        legs=tuple(views),
                    )
            writer.offer(packet)
            if i % 4096 == 0:
                writer.flush()
        if legs:
            raise ValueError("Unmatched RFQ leg rows")
        writer.flush()
        metrics = writer.metrics()
    archive_closed(target)
    check = verify(target)
    if check != verify(target, archive=True):
        raise RuntimeError("Historical archive differs")
    return dict(
        partition=folder + " " + bucket,
        counts=counts,
        elapsed_market_s=(now - started) / 1e9,
        original_tables=original,
        original_bytes=sum(original.values()),
        compressed_hot_bytes=status(target)["hot_bytes"],
        index_bytes=(target / "index.sqlite").stat().st_size,
        temporary_dedup_bytes=metrics["dedup_bytes"],
        parquet_bytes=sum(p.stat().st_size for p in (target / "archive").glob("*.parquet")),
        verified=check,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests_part", type=Path)
    parser.add_argument("--temp-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.temp_dir) as tmp:
        print(json.dumps(exercise(args.requests_part, Path(tmp) / "journal"), indent=2))
