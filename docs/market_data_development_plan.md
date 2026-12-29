# RFQ market data, paper trading and replay — development plan

**Status:** Steps 0–4 implemented; bounded read-only recorder pilots completed, 2026-12-21. See [diagnostics](feed_health.md), [recovery](feed_recovery.md) and the [event journal](event_journal.md). 24-hour validation pending. Paper-only research. No live orders or signing.

**Goal:** collect market data continuously, even with the desk stopped. Given the same delivered events, strategy version and initial state, offline replay must reproduce every paper decision, fill and settlement. Separately measure what the feed missed: matching two consumers of a broken feed is not a success.

## Decisions to make up front

- One service owns RFQ and CLOB connections, subscriptions, metadata, deduplication and requester admission. The recorder and each paper portfolio are **independently restartable consumers**. They never open their own market sockets.
- Keep price-match research mode. Log the 400 ms deadline, local receipt and decision completion; **do not enforce it** or add a latency penalty. Reproduction is not proof of venue allocation.
- Start with the existing Python listeners and `StrategyTracker`, process isolation, a local ordered journal and the existing Parquet worker. Keep Rust replay as an independent parity check. Benchmark before rewriting ingestion in Rust or introducing a broker.
- Preserve the existing archive and scripts behind a legacy mode. Use new directories for v2 data, per-run state and parity reports. Do not merge the separate bet-builder changes or tune M7 while validating infrastructure.

```text
RFQ reader     CLOB shard readers     Gamma / resolutions
     └───────────────┬──────────────────────┘
               sequencer + market state
           (versions, validity, admission)
                       │
              committed event journal
               ┌───────┴─────────┐
        recorder + compactor   paper consumer(s)
               │                 │
        versioned Parquet     decision + portfolio logs
               │                 │
         Python / Rust replay ── parity report
```

## Roadmap

Estimates are engineering days for one developer, not measured runtimes. Add observation windows and time for defects found in testing. Each row is a reviewable change with its own tests.

| Step | Deliverable | Depends on | Estimate |
|---|---|---|---:|
| 0 | Frozen control and experiment manifest | — | 1–2 days |
| 1 | Connection diagnostics and repeatable load test | 0 | 2–3 days |
| 2 | Safe book recovery and gap handling | 1 | 2–3 days |
| 3 | Ordered event contract, journal and crash recovery | 0–1 | 3–5 days |
| 4 | Isolated ingestion and standalone recorder (**Release A**) | 2–3 | 3–5 days |
| 5 | Journal-driven paper desk and reproducible strategy settings | 0, 4 | 3–4 days |
| 6 | Exact replay, fill audit and first-difference report | 5 | 3–5 days |
| 7 | Failure drills, monitored cutover and rollback (**Release B**) | 6 | 2–3 days |

**Total:** 19–30 engineering days, plus soak tests. Earliest useful deployment is Release A: start accumulating new data without waiting for a new paper desk.

## Release A — trustworthy capture without the desk

### 0. Freeze the reference

- [ ] Inventory the two working trees separately. Both share `1daf7c1` but have different uncommitted changes. Preserve the local [S0 study](fair_value_study.md) source, dependency versions, build flags, input manifest and settings by content hash, not Git HEAD alone. Keep private data out of Git.
- [ ] Give every experiment a run ID, capture ID, first sequence, initial portfolio, effective feed/strategy configuration hash and build identifier. A changed strategy starts a new ledger. Previous positions stay in their original ledger for settlement.
- [ ] Pin the historical regression fixture: Dec 9 15:14:31 → Dec 14 19:15 UTC exclusive, 2026. S0: **820,940 quotes, 150 fills, 99 settled, +$1,873.36 realized**. Preserve ordered fill details, not just totals. Document the existing archived control decision-hash mismatch separately; do not bypass the failing check or overwrite its evidence.

**Gate:** a short frozen real slice runs in Python and Rust before full regression. Legacy S0 stays reproducible; v2 is not expected to match history that lacks continuous updates, gap records or as-observed kickoffs.

### 1. Measure before changing reconnect policy

Starting points: `poly_rfq/feeds/{rfq_ws,clob_ws}.py`, `scripts/{run_listener,run_paper_desk}.py`.

- [ ] Emit structured events per session, connection, shard and generation: connect/authenticate, subscription sent, ping sent, pong received, close code, exception type, retry, first new snapshot and return to usable coverage. Record monotonic durations and UTC timestamps. Redact authentication and requester data.
- [ ] Measure event-loop lag, socket-to-reader delay proxies, queue depth/oldest age, drops, CPU/RSS, disk pressure, recorder offset and rate of RFQs with **all** requested books valid. Print effective settings after overrides: the launcher and default TOML currently differ.
- [ ] Reproduce normal and burst traffic with a local fixture. Compare reader alone, reader plus recorder, then reader plus paper/shadows. Correlate heartbeat failures with stalls, backlog and simultaneous failures across shards. Do not assume venue disconnects or CPU starvation without evidence.

**Gate:** produce a baseline with denominators: RFQ downtime per hour, CLOB downtime per shard-hour, p50/p95/p99 recovery, valid-leg coverage and observed peak throughput. The last observed session had 244 RFQ and 513 aggregate CLOB reconnects in 26h 36m across 28 market shards; these counts do not measure downtime.

### 2. Make a broken connection ineligible for quoting

- [ ] Assign connection generations and subscription versions. A detected disconnect, unsubscribe, eviction or continuity failure invalidates dependent books immediately. Resubscription alone is not recovery. Require a full post-reconnect snapshot per token before applying deltas; ignore old-generation updates. Last trades and heartbeats must not refresh depth timestamps.
- [ ] Permit YES/NO mirroring only from an independently valid, fresh source. Apply the same rules to sibling books and invalidate affected calibration caches. Unaffected shards continue normally.
- [ ] Track `history_complete` independently of book freshness. For the initial v2 reference, require 180 seconds of uninterrupted observation after cold start or a gap before trusting the jump filter. Log rejections separately. Treat immediate resumption after a snapshot as a separate experiment, not a silent fallback.
- [ ] During RFQ outages record the unknown interval. Mark pending offers whose trade confirmation could have been missed as uncertain; do not count those as proven losses to competitors. Preserve settlement processing and make reconciliation idempotent.

**Gate:** force a disconnect with a five-second-old book, stale generation updates, partial resubscription, missed midpoint excursion and a duplicate trade. No invalid quote, no double fill, no double settlement. Replay must observe the same availability transitions.

### 3. Specify and test the journal before moving traffic

**Offline gate passed.** See [v2 runbook and capacity findings](event_journal.md). Production wiring and soak are not part of this gate.

- [x] Define schema v2 in `poly_rfq/storage/`. Each record carries `capture_id`, global `seq`, event type, source identity/generation, source counter, exchange time if available, local receive time, availability time and schema version. Use one sequencer, preserve per-source order and replay by sequence, never by exchange timestamp alone.
- [x] Record lifecycle/gap events, pre-filter RFQ identity, admission outcome/reason, confirmed trades, versioned metadata/kickoffs, subscriptions, snapshots, depth changes needed for pricing, midpoint changes, outcomes and deterministic clock events. Deduplicate once; exact replay consumes the recorded admission flag and does not run a second bot filter.
- [x] At each RFQ freeze the observable state: leg and sibling book versions or missing reasons, metadata versions, jump range/coverage and calibration inputs. Keep full precision. Only data already available by that RFQ may be used. Never fetch a newer mutable book while processing queued work. No retrospective Gamma backfill in exact mode.
- [x] Use append-only segments, bounded queues, checksums, group commit and durable offsets per consumer. Publish through the committed sequence. Recover a truncated tail, detect holes, and verify counts before retiring a segment. Retain until durable archive verification and safe recovery for lagging consumers. Size retention from measured peak bytes/s and required outage tolerance.
- [x] A full queue, disk exhaustion or missing segment must raise an alert and mark the interval incomplete. Stop new paper decisions if continuity cannot be proven. Never silently skip to the latest offset. Record an unknown gap on an unclean restart if the lost interval cannot be enumerated.

**Gate:** round-trip journal → Parquet → reader gives identical ordered events and full-precision inputs. Kill at segment rollover, simulate a full disk, truncate the tail and restart consumers independently. Each test either recovers exactly or explicitly marks an unusable interval.

### 4. Deploy capture independently

- [x] Extract socket reads and keepalives from pricing, UI, logging and compaction. Keep admission, subscription discovery, sibling coverage and settlement tracking active with no desk running. Move expensive encoding off the receive loop.
- [x] Adapt `scripts/run_listener.py`, `scripts/run_storage_worker.py` and a separate `poly_rfq/storage/capture_worker.py` to write and consume v2 segments. Keep the legacy reader. Maintain request/trade/settlement projections for independent fill verification.
- [x] Publish journal/archive lag, bytes per day and remaining retention. Rehearse stopping the recorder, continuing capture within journal capacity, then catching up without duplication. Test at recorded peak and a proposed 2× burst; document sustainable throughput, headroom and any loss explicitly.

[Independent capture runbook](independent_capture.md) — tested offline and in two bounded live pilots. The 24-hour gate remains outstanding.

**Release A gate:** 24-hour capture with no desk, zero unexplained sequence gaps, no silent write failures and successful archive verification. Compare downtime and RFQ coverage against Step 1 on comparable loads. Investigate degradation before promotion. If a live credential or capture change is needed, obtain operator approval first.

## Release B — paper and replay from the same events

### 5. Make the desk an independent consumer

- [x] Move effective S0 settings into one versioned specification used by both languages. Keep feed-health policy separately versioned. Validate resolved values at startup; reject unknown fields and mismatched resumes.
- [x] Add a journal input mode to `scripts/run_paper_desk.py` with no socket clients. Extract a deterministic `apply_event` path shared with `poly_rfq/backtest/desk_replay.py`. Drive expiry, settlement and marks by recorded time, not machine speed. Keep dashboards and shadow portfolios outside the primary path.
- [x] Atomically checkpoint the last applied sequence, pending offers, open positions, inventory, cash, deduplication state, calibration caches and necessary market-state history, or restore the latter from a verified snapshot plus journal. Restart without duplicating decisions. Mark catch-up separately from real-time operation.

The [journal paper guide](journal_paper_desk.md) covers the new H60 consumer, restart and cutoff checks. Table below is the frozen historical control; the new feed contract permits a pregame age of at most 60s only with per-ticket socket evidence. Deduplication and jump history are recorded upstream; calibration uses only the current ticket.

| Reference S0 parameter | Value |
|---|---|
| Pricing | Frozen M7; cross-game base 0.75¢, same-game base 1.50¢ plus 1.20¢ charge |
| Leg gates | Book age ≤15s, spread ≤25¢, no live or unknown-start sports, no unmodeled same-game dependence |
| Jump / kickoff | Reject range ≥4¢ in 180s; decision + 25s TTL + 30min ≤ earliest sports kickoff |
| Capital | $50k cash and portfolio, $3k/match, $1.5k/leg, $500/trade, five shares minimum |
| Pending / fills | Pending weight 15% for pricing, 100% for caps; fill at own price up to min(offer, trade) before expiry |

**Gate:** kill and restore with pending offers and an unresolved position. Ordered decisions, confirmations, exposures and end balances match an uninterrupted run. Changing the configuration cannot append to the original ledger.

### 6. Prove parity and explain failures

- [ ] Add a sequence-driven v2 reader in Python and `rust_replay/src/`. Compare paper against Python first, then Rust. Exact replay uses the same capture, starting state, consumer delivery history and cutoff. Research replays may vary policies but require distinct run IDs.
- [ ] Record compact decision and state fingerprints per interval. On disagreement, locate the first sequence and print both sides: source versions, validity, jumps, guard reason, fair, spread adjustments, pending exposure, quote, shares and execution. Flag missing decisions as failures, not excluded rows.
- [ ] Gate changes with `pytest -q`, `cargo build --release --manifest-path rust_replay/Cargo.toml`, a real short slice, future-input perturbation, full replay and independent `scripts/verify_desk_fills.py` checks. Add sequence-aware audit support for v2. Include exact age, jump, kickoff and expiry boundary tests.

**Gate:** 100% of admitted RFQs accounted for. On complete input, bit-identical decision traces, prices/sizes in fixed-point units, fill IDs, settlements and final state; cash conservation within $0.000001. Changing future records cannot affect any earlier decision. Report feed gaps even if parity is perfect.

### 7. Roll out and rehearse rollback

- [ ] Run a new $50k paper ledger on the verified capture. Reconcile at 5 minutes, 1 hour, then hourly for a proposed 48-hour soak. Include peak activity, multiple shards, at least one restart and verified recovery. Exercise injected faults in isolated fixtures, not against the live service.
- [ ] Stop promotion on an invalid-book quote, missing sequence, unexplained parity difference, unsupported resume or cash mismatch. Pause only the affected portfolio where possible, keep recording, preserve evidence and replay from the last verified checkpoint.
- [ ] Keep the old launch mode available until sign-off. If ingestion itself must roll back, close the v2 segment, start a separate legacy capture and mark the boundary. Do not mix data formats, reopen older experiment ledgers or run duplicate authenticated feeds without approval.

**Release B gate:** verified paper and replay reports, measured coverage and downtime, successful failure drills, and an operator runbook covering start, stop, restart, gap handling and rollback. Profit is not a release criterion.

## After parity — research queue

1. Run a fixed 2×2 comparison: jump off/on × kickoff buffer off/on with identical validity rules and separate portfolios. Score the ~50-hour historical extension separately from fresh forward data. Do not describe the old archive as exact v2 input.
2. Compare conservative and relaxed post-reconnect jump-history policies. Report excluded RFQs, changed fills, settlement coverage and concentration by match, not just P&L.
3. Test a second RFQ connection only after confirming venue permission and delivery semantics. Measure first-copy latency, missing IDs and incremental coverage before enabling redundancy. Expand CLOB capacity based on requested-leg coverage.
4. Evaluate the alternate physics upgrades and deadline-aware execution as separately versioned experiments. Neither belongs in the infrastructure control.
