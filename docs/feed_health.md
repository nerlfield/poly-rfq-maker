# Feed diagnostics and frozen S0 control

**2026-12-21 · Steps 0–1, offline results.** No production restart, no order submission and no change to quote selection, deadlines or reconnect policy. The two existing launchers still have **independent** connections. These measurements precede unified ingestion, generation-based book invalidation and the journal. This is not a certification of paper/replay parity.

## Preserve and verify the reference

The private, ignored baseline directory `data/baselines/s0-20261221/` contains the pre-edit working source archive (including local study changes), existing release binary, dependency inventory, revision/status, study and control ledgers, resolution cache, Ubuntu code inventory and checksums. No credentials are needed. The input inventory references the read-only mount, not a second physical copy. It covers the kickoff lookup and all 13,529 Parquet files available at capture time, including the extension beyond the S0 cutoff. Never publish the directory.

From the project root with the project Python environment active:

```sh
base=data/baselines/s0-20261221
(cd "$base" && sha256sum -c files.sha256)
# Optional: re-read the full mounted archive; this takes several minutes.
(cd data/replay-124h && sha256sum -c ../baselines/s0-20261221/inputs.sha256 --quiet)
python scripts/verify_s0_reference.py "$base/ledger.json"
python scripts/verify_desk_fills.py "$base/ledger.json" --data-dir data/replay-124h
```

- S0 stored reference: 40,910,368 admitted requests, 820,940 quotes, 150 fills, 99 settled, +$1,873.36. The verifier compares window, settings, counts, prefix digest, ordered fills, settlement totals and cash conservation. It does not recompute the decision stream.
- Independent request/trade/outcome audit: **912 simulated portfolio fills, 168 distinct RFQs across six portfolios**, including all 150 S0 fills. Minimum S0 submission slack was −180.91 ms. This is intentional price-match research, not a claim of feasible execution.
- The offline locked Rust release build and one-hour `--fair-value-study` sample ending Dec 9 16:14:31 UTC passed. That sample had 59 S0 quotes, no fills. A separate S0-only replay through 19:20 UTC received 1,834,651 requests after filtering, quoted 8,096 and matched the first frozen execution on RFQ, submission and fill times, fair, quote, trade, shares and collateral. The full 124-hour study was **not** regenerated.
- Two separate historical issues remain. The published M7 digest check is still false even though the archived ledger matched. Independently, the HTML baseline test reads an old 27.59-hour local `desk_backtest.json` rather than the expected 124-hour report. The assertion also fails with the untouched source. Neither gate has been disabled or rewritten.

## Local load fixture

```sh
python scripts/bench_feed_health.py --count 4000 --rate 400 --burst 20 --updates 10
python scripts/bench_feed_health.py --count 4000 --rate 800 --burst 20 --updates 10
python -m pytest -q tests/test_feed_health.py tests/test_storage_and_recovery.py
```

Each mode receives 4,000 synthetic two-leg requests and 40,000 snapshot callbacks. The recorder writes raw RFQ rows to a temporary spool. Paper mode adds four actual `StrategyTracker` instances with fixed leg inputs and simple independent events. The test measures **lateness of batch start vs. schedule**, not quote latency, network RTT or actual capacity. It exercises no remote sockets, discovery, real-time calibration, settlement or Parquet compaction. In particular, a successful burst cannot rule out heartbeat starvation under live conditions.

| Scheduled RFQ/s | Reader p99 | + recording p99 | + four portfolios p99 | Four-portfolio maximum |
|---:|---:|---:|---:|---:|
| 400 | 1.11 ms | 1.11 ms | 1.13 ms | 4.46 ms |
| 800 | 1.11 ms | 1.11 ms | 2.10 ms | 35.66 ms |

Single runs on the development host. All intended writes completed. Local WebSocket fixtures test reconnect, duplicate suppression and snapshot events separately. Both launcher smoke tests mock all feed, metadata and web server connections and write only to temporary storage.

## Read a session

On an approved future run of the updated recorder or paper launcher, each process writes its own `<data-dir>/diagnostics/<session-id>.jsonl` in batches, with a final sample after sink shutdown. The health stream has a bounded, best-effort buffer, not a durable journal. Unclean exit can lose the latest interval. Do not combine sessions.

```sh
python scripts/feed_health_report.py "$SESSION_JSONL"
```

1. Check the `start` settings, `stopped_cleanly`, dropped rows, write errors and unresolved gaps before comparing sessions. Counters are cumulative; depth and oldest queued-write age are sampled, not continuous maxima. Missing or mixed sessions and malformed records should be investigated rather than silently discarded.
2. `detected_gap_seconds_per_connection_hour` counts from observed disconnect to successful RFQ authentication or the first requested CLOB snapshot. Retries extend the same interval. Unresolved gaps end at the last recorded event and are excluded from completed recovery percentiles. This understates outage time before detection. It is per connection, not the union of all outages. Watch `snapshots_complete` and `awaiting_snapshots` for partial recovery.
3. `fresh_fraction` counts admitted RFQs with metadata and a book timestamp no more than 15 seconds old for every leg. It does **not** guarantee a complete book, recent connectivity, positive depth, a complete jump window or eligibility. `slack_ms` measures deadline minus local receipt on the most recent 8,192 deadline-bearing requests per sample; it is not one-way transport latency.
4. Compare interval maxima of 100 ms timer lag with intervals containing `ping_failed`. CLOB text PONGs have no correlation ID, so elapsed time since last ping is only a proxy. Check CPU, RSS, queue age, shard count and receiver traffic alongside it. Simultaneous activity does not establish causality.

The last archived paper process had 244 RFQ disconnects with no received close code, 236 keepalive failures with empty exception text, and 513 market disconnects (469 without close codes; 44 with code 1001). Next live diagnostic gate: a bounded, operator-approved read-only capture with effective settings, measured downtime, coverage and loss counts. Keep existing data untouched. Do not promote a new paper ledger before the book-recovery and event-ordering gates in the development plan.
