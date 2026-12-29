# Phase 4 — independent v2 market capture

**Implemented. Two five-minute read-only pilots completed; 24-hour validation still required.** Obtain operator approval before using live credentials, starting a live feed or changing the production recorder. No paper desk, quotes, wallet transaction, or pricing process is required. Without `--journal` the original listener and compactor continue to use their legacy paths.

## Process boundaries

1. `scripts/run_listener.py --journal NEW_DIR` runs one read-only market service. Its RFQ and CLOB sockets share a sequencer with admission, metadata discovery, depth validity and settlement tracking. It never starts paper or the UI. Catalog lookups run asynchronously; large catalog refreshes and full snapshot bursts still need observation in the pilot.
2. `CaptureWriter` spawns a required encoder and journal writer child. The listener batches up to 32 detached observations or about 2 ms per handoff. IPC capacity is 32,768 observations, **not** a byte guarantee. The child checks contiguous counts and submits to a separate bounded commit queue. Only the durable committed sequence is readable. Do not restart the encoder separately. If either member of this pair fails, preserve the directory, inspect its state, and start a **new** interval. Never append to an earlier capture.
3. `scripts/run_storage_worker.py --journal DIR` is a separate, restartable Parquet archive process. `poly_rfq/storage/capture_worker.py` handles v2 instead of changing the legacy JSONL compactor. It checks every published segment before advancing its durable `archive-v2` checkpoint. Temporary segments rotate at 16 MiB or the next commit after 60 seconds. During capture one open segment is expected to lag. With a stopped worker the journal continues until its own capacity or free-space reserve is reached. After restart the worker catches up without replaying network subscriptions.

The stream records **normalized observations, not every raw frame**. Includes admission decisions even for filtered RFQs, ordered per-leg and relevant same-game soccer sibling views (including missing inputs), metadata versions, depth changes, midpoint and 180-second coverage, subscriptions, lifecycle events, invalidations, trades, outcomes, combo settlements and clock ticks. Duplicate socket deliveries can be suppressed before sequencing; journal duplicate IDs cannot create a second actionable request or fill. `scripts/verify_desk_fills.py` reads independent evidence from the journal or retired archives using the usual data directory argument. Keep `index.sqlite` and the whole capture together. This is not yet a strategy replay input mode for either existing desk.

## Decision capture and full depth

Use `--decision-only` **with** `--journal` on the listener to select `decisions-v1`. The worker detects this mode from the begin event. Both profiles maintain continuous books and 180-second ranges, capture all ordered requests (including filter outcomes), trades, settlements, connection gaps, and admission-time metadata and sibling views. Missing/expired data is never backfilled. An empty bid (0) or ask (1) cannot supply a fair midpoint. Empty sides reset history but retain the subscription; true invalidations still require a new snapshot. `all_books_fresh` measures age, not priceability.

The decision profile records scalar views **after** mirroring, VWAP, spread, microprice and depth calculations. Book version is a local counter, not a journal reference. It omits intervening depth events and individual bid/ask arrays. Use the default depth profile for different depth models, alternate jump windows, re-estimating marks between requests or full market microstructure research. Decision archives are not interchangeable with those datasets. They do not by themselves demonstrate paper/replay parity.

Read using `poly_rfq.storage.journal.read(..., archive=True)` rather than parsing Parquet JSON directly. `packed_body_v1` references a group-local `view_pool_v1` of exact serialized views, with receipt timestamps substituted losslessly. Reconstruction is checked against the original journal hash **before** publication. The reader supports both old files and packed groups. Upgrade readers before archiving; test recovery, partial reads and retirement with `tests/test_capture_iterations.py`.

### Pilot comparison, 2026-12-21 UTC

| Metric | Depth pilot 20:06 | Decisions pilot 20:25 |
|---|---:|---:|
| Received requests / admitted | 101,094 / 26,137 | 100,532 / 24,074 |
| Age-fresh among admitted | 56.0% | 58.3% |
| RFQ / market reconnects | 0 / 0 | 0 / 1 |
| Past deadline on receipt | 5.12% | 1.47% |
| Largest sampled loop delay | 827 ms | 333 ms |
| Archive + index, short-window estimate | 17.92 GiB/day | 7.66 before pooling, 5.58 after |

Different traffic windows, not a paired throughput experiment. The second pilot had 970,865 depth observations and 112,476 committed events. Its one market gap recovered to a first snapshot in 2.887s. Within the 180s recovery window 417 affected leg views were missing and 22,940 had newer books, with none marked ready too early. In the second pilot 899 two-sided recoveries occurred. This is not proof venue messages never went missing. In the first pilot the 4-cent rule rejected 3,102 of 3,573 history-complete fresh tickets vs 2,964 approximating sampling at RFQs; another timing window gave very different traffic. No tuning based on these pilots.

The 5.58 figure comes from a **separate repacked copy** of the entire second pilot: 19,634,499 Parquet + 1,531,904 index bytes over 305.23 session seconds; its digest and partial reads match. Neither original pilot was rewritten. Allow for ~30 GiB/day of temporary segment writes without retirement, ID dedup scratch and reserve space. Projected storage and CPU must be rechecked with more shards and sustained traffic.

## Offline checks

Run at repository root in the project environment. Local socket tests bind loopback only and use fake auth; the load fixture uses no sockets. Do not use live credentials for these tests.

```bash
.venv/bin/python -m pytest -q tests/test_capture.py tests/test_journal.py tests/test_feed_recovery.py tests/test_feed_health.py
.venv/bin/python scripts/bench_capture.py --rate 4731 --seconds 1 --updates 1
.venv/bin/python scripts/bench_capture.py --rate 9462 --seconds 1 --updates 1
.venv/bin/python scripts/bench_capture.py --rate 800 --seconds 30 --updates 10
```

The historical 124-hour request table had 107,220,594 rows in the measured UTC seconds, p99 446 and peak 4,731 per second. That is **recorded** volume, not a guarantee about unseen venue traffic. Peak and 2× tests schedule one synthetic market delta per RFQ. The sustained test schedules ten per RFQ. All use repeated two-leg metadata and no real reconnect storms. They exercise parsing, market state, jump and bot filters, IPC and persistence. The benchmark runs archival **after** capture and compares full ordered checksums. Separate tests cover concurrent capture and worker restart, low disk, unclean writer death, queue overflow, failed authentication, independent fill accounting and safe retirement.

| Scheduled requests | Duration | All events matched | Reader time | p99 batch lateness | IPC peak | Drain + stop | Archive pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,731/s | 1 s | 9,467 | 1.000 s | 57.64 ms | 1,042 | 0.367 s | 1.549 s |
| 9,462/s | 1 s | 18,929 | 1.001 s | 44.764 ms | 10,281 | 1.158 s | 3.042 s |
| 800/s + 8,000 deltas/s | 30 s | 264,005 | 29.992 s | 1.100 ms | 564 | 0.257 s | 17.254 s |

Earlier double-peak attempts were slow or failed closed on overflow. The final implementation uses bounded batches, encoder-side backpressure and a cached jump range checked against the original window. At double peak, 10,268 observations still awaited the encoder at the end of the burst. This **is not sustained capacity or end-to-end quoting latency**. No live RFQ coverage is inferred from the digest tests.

The 30 s fixture produced 2,897,202 Parquet bytes + 233,472 index bytes (~8.40 GiB/day if repeated) and 7,721,542 temporary segment bytes (~147 MiB/10 min). The temporary ID table also grew by 577,536 bytes; reserve space for it, diagnostics, SQLite WAL, archive staging and consumer outages. The earlier ~5.42 GiB/day normalized historical slice did not observe continuous deltas. **The ~6 GiB/day target is unverified over a full day.** Forecast from the actual pilot, not from the old snapshot-only recording. The headroom estimate is a hot-only extrapolation, not a forecast of all filesystems or possible venue bursts.

## Operator-only pilot

Start with a short, bounded, read-only smoke test before approving a full 24-hour run. Verify configuration, provider connection policy, credentials, free space on both the journal and temporary-file filesystems, and a supervisor that preserves logs. Do not run a second production connection set without authorization. Each interval needs a fresh directory. Adjacent captures share the parent `filter-state` ban file; isolate experiment parents if that is not desired. Do not share a state file between active collectors.

```bash
# Shell A: set RUN to an unused location. Example only.
RUN=data/v2-pilot/smoke-001
.venv/bin/python scripts/run_listener.py --journal "$RUN" --duration-seconds 300
# Shell B: set the SAME RUN after listener initialization and its first commit.
RUN=data/v2-pilot/smoke-001
.venv/bin/python scripts/journal.py "$RUN" status
.venv/bin/python scripts/run_storage_worker.py --journal "$RUN"
```

For an approved production rehearsal use a new RUN and `--decision-only --duration-seconds 86520` (extra time for authentication and the first and last delivery). After verifying the archive, opt into `--retire-after-seconds 600` on the worker if desired. Retirement is **off by default** and needs successful cold readback plus every registered consumer's checkpoint. A stopped consumer can prevent removal. Do not remove files manually. Retain the original recorder and historical captures for rollback.

- Watch `offered`, `committed`, `ipc_peak`, `writer_pending_bytes`, `archive_lag_events`, `free_bytes`, `hot_headroom_s` and `archived_bytes_per_day`. Compare RFQ and CLOB disconnects/hour, recovery times, coverage and loop delays against Phase 1. Diagnose reconnects or sustained backlog before promotion.
- Rehearse stopping **only** the archive process, observing increasing high watermark, then restarting with the same path and confirming checkpoint catch-up. Never treat a bad interval as complete. If the listener or required writer fails, start a new RUN after diagnosis.
- Stop the listener gracefully (SIGINT/SIGTERM or duration), then let the worker finish and stop it before the final pass. The session report reflects storage at listener exit; use the final worker report for catch-up.

```bash
.venv/bin/python scripts/run_storage_worker.py --journal "$RUN" --once
.venv/bin/python scripts/journal.py "$RUN" status
.venv/bin/python scripts/journal.py "$RUN" verify
.venv/bin/python scripts/journal.py "$RUN" verify --archive
.venv/bin/python scripts/feed_health_report.py "$RUN"/diagnostics/*.jsonl
```

For a short session run `.venv/bin/python scripts/capture_report.py "$RUN"`. For the 24-hour check:

```bash
.venv/bin/python scripts/capture_report.py "$RUN" --min-rfq-span-s 86400 > "$RUN/postflight.json"
```

An insufficient first-to-last delivered RFQ span (including filtered traffic) sets `insufficient_rfq_span` and returns nonzero, even for an intact archive. Inspect `longest_rfq_silence_s`, feed health and gaps separately: elapsed span does not establish uninterrupted coverage. After retirement the primary reader falls back to the same archived data; per-commit checks still apply but there are not two independent copies. No test result starts or promotes a service.

**Release A gate:** 24 hours of authenticated data without a desk, `sealed`, final archive checkpoint = committed high, no unexplained gaps or silent loss, matching digests, usable fresh books and no uninvestigated coverage warnings. A clean stop or matching local hashes alone do not prove complete venue coverage. Examine market disconnects, capture duration, catalog success, freshness, storage and actual recovery under comparable loads before promotion. No service cutover is automatic. See `docs/event_journal.md` for recovery and integrity behavior.
