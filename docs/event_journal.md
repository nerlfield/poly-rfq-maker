# Phase 3 — local v2 market event journal

**Implemented; not deployed permanently.** The [Phase 4 recorder](independent_capture.md) connects ingestion and archiving and documents the optional decision-view packing format. The paper desk remains on separate sockets until Phase 5. The journal itself never connects to a venue, requests credentials, prices a ticket or submits an order.

## Guarantees and boundaries

- A new capture is an exclusively created directory with a unique capture ID. One sequencer publishes normalized observations. One background worker assigns a global sequence, beginning at one, to every accepted event in FIFO order. The order is not derived by sorting timestamps.
- `Stamp(source, generation, counter, recv_ns, available_ns, exchange_ms)` uses UTC nanoseconds for receive/availability and milliseconds for the optional exchange time. Within each source generation, counters start at 1 and must be contiguous. A generation change restarts that counter. This detects loss **between the producer and journal**, not undelivered venue messages. Emit explicit lifecycle and gap events for source outages.
- Call `Packet.request` immediately at the RFQ cutoff, using only as-observed versions. Record the admission result and policy once. No second requester filter in exact replay. Include a `LegView` per admitted leg in request order, relevant calibration siblings, kickoff provenance, jump range and completeness. Give missing inputs reasons. Freeze calibration inputs with `available_ns` if present. The factory rejects future observation timestamps and copies values into immutable bytes. The producer must still supply valid timestamps and all relevant inputs; the journal cannot detect mislabeled future data.
- Submit normalized public data only, never auth messages. The raw envelope carries the schema version, capture ID, sequence, source clocks, event kind and full-precision JSON bytes. Duplicate requests and trade confirmations become `duplicate` events referencing the first `(kind, rfq_id)` in the same capture. The first decision wins even if the initial RFQ was filtered. This assumes one venue confirmation per RFQ, matching existing feed semantics. Settlements must still be applied idempotently by downstream portfolio logic.
- `offer` queues a frozen packet without waiting for disk space or a slow consumer. Its returned sequence is **provisional**. Readers only see records through the committed watermark. Default limits: 8,192 queued packets, 64 MiB in-flight payloads, 8 MiB per packet. Default group commit: 256 events or 5 ms, plus actual IO time. Segments target 16 MiB; a batch can exceed the target. Payload serialization takes place before enqueue. Do not block a socket callback with `flush`, checkpoint, recovery or Parquet work.
- The worker packs each committed batch of length-framed events with Zstd level 1 when smaller (otherwise plain), flushes and syncs the segment, then publishes offsets, count boundaries, SHA-256 and high watermark in one SQLite WAL transaction with `synchronous=FULL`. A packed block has an expanded length limit and CRC; the original SHA-256 checks the exact uncompressed event bytes. Existing plain segments are still readable. The exact deduplication lookup is a temporary SQLite table on the single writer connection: captures are never reopened for writing. The duplicate markers and original sequence references remain durable. Readers verify chunk digest, capture identity and sequence continuity. This design targets **one host with local POSIX storage**, not shared network mounts.
- An outstanding delivery repeats after a consumer crash unless its checkpoint committed. The checkpoint stores **both** the sequence and opaque application state. A stale concurrent acknowledgement cannot overwrite newer state. The caller must still make external effects idempotent by `(capture_id, seq)`. Do not use a checkpoint as evidence that a venue filled an order.

## Minimal use

Run from the project root in the project Python environment. Each new capture needs a path that does not already exist.

```python
from pathlib import Path
from poly_rfq.storage.journal import Consumer, JournalWriter
from poly_rfq.storage.journal_events import Kind, Packet, Stamp

root = Path('data/journal-demo')
with JournalWriter(root) as writer:
    stamp = Stamp('clock', 1, 1, 1_800_000_000_000_000_000, 1_800_000_000_000_000_000)
    writer.offer(Packet.observation(stamp, Kind.CLOCK, now_ns=stamp.recv_ns))
    writer.flush()  # wait for all preceding offers, for testing only

reader = Consumer(root, 'demo', 'counter-v1')
count = int(reader.state or b'0')
while events := reader.poll(limit=1024):
    count += len(events)
    reader.checkpoint(str(count).encode())
```

Use a separate consumer name and a stable profile fingerprint for each application/portfolio. `poll()` returns a bounded batch or an empty list when caught up; poll again later if the capture is open. Restore state from `reader.state` before applying events. Never skip to the latest watermark on startup. A changed profile needs a separate consumer. Use `writer.metrics()` for in-flight queue pressure and `status()` for durable progress.

## Archive, recovery and retention

```sh
python scripts/journal.py data/journal-demo status
python scripts/journal.py data/journal-demo verify
python scripts/journal.py data/journal-demo archive
python scripts/journal.py data/journal-demo verify --archive
```

- Archiving only includes closed segments. During recording, verify a common prefix with `--through SEQ`. Parquet groups accumulate whole commits (target 32 MiB uncompressed or 32,768 rows, whichever comes first; one commit may be larger). Delta encoding preserves all integer clocks and sequences. The separate archiver uses Zstd level 16 on payloads, 9 on other columns. The reader locates the appropriate group by sequence, slices it to each original commit and verifies its original hash. The archiver checks all commits before publication. Old one-commit groups remain readable. Upgrade readers first: older readers do not recognize packed segments or shared row groups. The archive and index belong together; preserve the index and SQLite WAL during backup, or use a consistent SQLite backup after stopping the writer.
- `retire FIRST_SEQ` is explicit and destructive. It re-verifies the archived segment and requires at least one registered consumer and all registered offsets beyond the segment. Register every required consumer before retirement. A new consumer can still replay retired segments from Parquet. There is no automated deletion or deletion of archives.
- An overflow, failed sync, source-counter discontinuity or detected broken primary segment blocks further normal delivery. A dead writer with an open capture is reported as `unclean`. Stop dependent decisions. Run `python scripts/journal.py CAPTURE recover` **offline**. It discards only uncommitted tails, never lowers the committed watermark, and records an unknown gap after a crash. A damaged committed prefix is an error, not silently repaired. Preserve the affected directory and start a new capture. `read(path, audit=True)` is for investigation only. A known venue outage inside an otherwise complete tape is a `gap` event, not equivalent to an incomplete journal.

## Offline verification and sizing after compaction

```sh
python -m pytest -q tests/test_journal.py
python scripts/bench_journal.py --temp-dir data --rate 400 --seconds 5 --updates 10
python scripts/bench_journal.py --temp-dir data --rate 800 --seconds 5 --updates 10
python scripts/bench_journal_history.py data/replay-124h/normalized/rfq_requests/date=2026-12-09/part_1900_*.parquet
```

The 26 journal tests cover hard process kills between fsync and publication, rollover, ENOSPC, overflow, corruption, consumer restarts, ack races, immutable inputs, verified archives and retirement. They also exercise mixed blocks, one-group-per-commit legacy files, restart inside a shared group and a size regression bound.

### Synthetic fixture (not a production forecast)

Five seconds, ten deltas per two-leg RFQ. Same rates and fixture as Phase 3. Producers never wait on the paused consumer. Catch-up, event counts and ordered digests were checked. Extrapolations use bytes divided by scheduled seconds, including fixed SQLite page costs; index growth varies with commit frequency. No raw input filtering, clock rounding, field deletion or changes to the 5 ms group commit target. The synthetic deltas repeat two leg IDs and one price; live IDs, sibling sets and clocks have different entropy.

| RFQs/s | Verified events | Original Parquet GiB/day | New Parquet GiB/day | New Parquet + index GiB/day | Hot segments before → after GiB/h | Archive + read-back seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 400 | 22,000 | 30.31 | 1.18 | 1.91 | 5.75 → 0.29 | 1.36 |
| 800 | 44,000 | 54.72 | 2.14 | 3.13 | 11.53 → 0.60 | 2.55 |

A separate paired comparison using **the exact same 44,000 event bytes** reduced Parquet from 3,426,478 to 131,047 bytes (96.2%). The old layout wrote 358 row groups because it coupled disk commits to Parquet row groups. Five seconds in the new 800 fixture used 372 commits and only two Parquet groups. At 800, scheduled producer batch start lateness p99 was 0.329 ms, not venue or end-to-end latency. Stronger archive compression consumes CPU: archive and read-back was 1.54 s before vs 2.55 s after on these short runs. Keep that work off ingestion.

### Historical sizing fixture

This is a **storage test only**, not a recovered strategy session. The five-minute window includes request IDs and labels, all recorded per-request leg rows, on-demand books (available at write time), metadata and trades. It does not reproduce unrecorded market deltas, sibling sets or historical bot decisions. All nonempty requests get fixture admission and incomplete jump histories. Writer-generated columns are not recreated as historical desk inputs. The benchmark uses accelerated ingestion, so its index size is not a projection of live batching. No historical capture is rewritten.

December 9, 19:00 UTC, 299.95 seconds: 83,054 RFQs with 297,486 recorded leg rows (297,228 labeled), 32,048 snapshots, 1,106 metadata rows and 51 trades. The original five Parquet tables used **20,749,842 bytes**. The compact fixture used **20,134,658 bytes of Parquet + 77,824 bytes of index = 20,212,482 bytes**. Rewriting the identical 116,259 journal events preserved their ordered digest. Archive creation including initial verification took 49.1 seconds for this five-minute sample. This validates a storage layout; a 24-hour live recorder test is still needed.

### Temporary headroom

- At 800 synthetic requests/s, ten minutes of packed hot segments project to **103 MiB**. This assumes prompt retirement after all consumer checkpoints; retirement is still explicit. Live rolling deletion is not enabled by this change.
- The writer's lookup table grows with unique IDs until the writer closes. It used 135,168 bytes for 4,000 synthetic IDs, and 4,173,824 bytes in the accelerated historical run. At the synthetic rate and ID length that is about **2.18 GiB for a single 24-hour session**, not a recurring archive cost; longer real IDs can cost more. Monitor `writer.metrics()['dedup_bytes']` and budget the temporary volume, SQLite WAL, writer output, consumer state and margin. Do not plan a multi-day session assuming constant scratch usage.
- Confirm throughput and headroom for actual live IDs, continuous market updates, changing prices and sibling counts before deployment. Historical and synthetic rates are separate scenarios, not additive. No automatic purge is performed.
