# H60: pre-game book age and WebSocket health

The paper launcher uses `h60-v1` for its primary and shadows. It is enabled with or without `--guarded-s0`. The latter still selects the S0 jump and kickoff rules; H60 does not switch those rules or submission-deadline enforcement on or off.

**Eligibility at RFQ receipt.** Each requested leg must have a complete book on the current physical market socket and the active token subscription version. Mirrored views use their actual source. A qualifying application PONG must correspond to a PING on this connection attempt, be no older than 20 seconds, and have a round-trip time strictly below 5 seconds. A still-unanswered PING at 5 seconds blocks quoting. The 100 ms loop monitor must have ticked in the preceding second; after a stall of at least 1 second the source needs a new qualifying PONG. Reconnects also need fresh full snapshots. The initial warm-up before the first PONG deliberately cannot quote.

`UNHEALTHY_LEG_WS` blocks a ticket before a new pending reservation. Healthy pre-game books are eligible through **60 seconds inclusive** from their actual depth receipt; older books fail `STALE_LEG`. Heartbeats do not refresh receipt time. Missing, crossed, one-sided, wide-spread, live and otherwise ineligible markets are not enabled by this change. Unverified soccer calibration inputs are excluded. A PONG is evidence of transport responsiveness, not proof of economic fair value.

**Paper.** Use a new `--data-dir` for H60, e.g. `--guarded-s0 --data-dir data/paper-s0-h60`. Never reuse the earlier paper ledger. The launcher writes `quote-policy.json` and refuses a different policy or an unmarked, populated directory. No service is restarted by installing the change.

**Capture and replay.** New normalized Parquet requests carry `ws_healthy` and books carry `ws_verified_ns` (RFQ receipt time on success, 0 on failure). A prior RFQ's verification does not count, even for identical depth. Python and Rust normalized replay use the recorded check, not future WebSocket events. Older data without either field retains the 15-second control. To prohibit legacy fallback, set `require_ws_health=True` on the primary Python `StrategyTracker`, or pass `--require-ws-health` to the Rust binary. This will reject missing evidence, not manufacture heartbeat history.

Journal captures record the same fields on frozen views and tag the session `health_policy=h60-v1`. The postflight `first_filter` distinguishes `unhealthy_leg_ws` and `stale`. Its `fresh` and `all_books_fresh` telemetry remain explicit 15-second age-only comparisons. Journal recording does not itself launch the paper desk or replace the normalized replay reader. A running, pinned pre-H60 capture cannot retrospectively prove this exact eligibility decision.

Offline tests: `tests/test_ws_quote_guard.py`, `tests/test_capture.py::test_local_collector_and_archive`, `tests/test_feed_recovery.py`. Build Rust release first for cross-engine tests.

## Market delivery v1 — next capture only

The capture header adds `delivery_policy=market-delivery-v1` alongside the existing
`health_policy=h60-v1`. This is a stricter **source of the same frozen proof**, not a
change to pricing, sizing, 60-second depth age, the 180-second jump window, or the
paper fill model. No new proof can be inferred for a legacy capture. Separate validation
windows by capture ID and header, and compare forward activity only. The running pinned
recorder does not pick up changes to the working tree.

**Admission.** Only validated depth events for an active token on its current socket and
subscription count. For a `price_change` or `best_bid_ask`, require a usable positive
integer exchange timestamp in milliseconds. Receipt minus exchange time must be in
**[−1,000 ms, 5,000 ms)**. A missing, malformed, too-far-ahead or late increment blocks
the affected physical book and its **whole socket**, including quiet and mirrored quotes.
An old or absent full `book` timestamp alone is not a fault: it can refer to the last change
on an otherwise quiet market. Snapshot skew is measured separately. Neither a snapshot
nor a heartbeat proves timely incremental delivery after a fault.

**Local timing.** A `websockets.asyncio` connection subclass records a monotonic stamp
on the first parsed text/binary frame of each message, including application PING/PONG.
It consumes one stamp at `recv()` completion, not one per fragment, token, or JSON event.
Native protocol control frames and the handshake don't use stamps. A pending oldest
message aged **≥1 second** blocks at the quote cut, even before processing its payload.
A dequeued message at that boundary or later blocks the socket; its depth updates cannot
supply fresh evidence. Broken timestamp accounting is a continuity failure. No extra
payload copies or unbounded per-event log are needed. The measured interval includes
message assembly and local scheduling after parsing starts. It excludes time waiting on
the venue, network, OS buffers, TLS, or the event loop *before* frame processing.
Exchange skew includes the local queue interval and clock differences; don't add the two
or label their difference network latency. Monitor host clock sync independently.

**Recovery.** Continue consuming data and updating jump history without rotating a socket,
clearing depth, or creating a fake gap. Require a timely accepted increment after the
latest fault, then a qualifying PONG for a PING started strictly after that evidence.
Any intervening fault cancels it. The affected book also needs its own timely incremental
update or locally timely full snapshot; another token cannot repair that book. A quiet
sibling that never received a suspect update can resume after socket recovery, still
subject to its original depth receipt time. There is no timeout-only recovery. On
reconnect discard old queue and recovery state; require the usual new subscription,
snapshot and PONG. Record failed proof as `ws_verified_ns=0`, reject required legs as
`UNHEALTHY_LEG_WS`, and preserve the existing checks on optional inputs. Replay never
uses a later recovery to rewrite earlier decisions.

**Load distribution.** Assign new tokens to the least-populated eligible socket, treating
unopened slots as empty. Existing owners, global and per-socket ceilings, LRU protection,
dwell time, optional prefetch and reuse fences remain in force. This stripes the first
cohort over all available sockets rather than concentrating it on `clob-0`. Equal token
counts do not guarantee equal traffic. The reader uses a direct `recv()` with an asyncio
timeout and keeps the existing 2 ms cooperative yield budget between messages.

**Diagnostics.** For a new session, run `python scripts/feed_health_report.py <diagnostics.jsonl>`.
`market_delivery` reports counts and peaks by physical socket. Inspect interval `health`
rows for `generation`, `wired`, `blocked`, message rate, pending count and oldest age,
max dequeued wait, `wait_ge_1s`, and separate snapshot/increment skew. `delivery_final`
flushes the last partial interval on disconnect. `delivery_block` records the first cause;
`delivery_recovered` includes same-generation blocked duration. Use the original
`pong` RTTs and global loop lag alongside these. No per-token names or wire payloads are
logged. No new field on an old capture means **unknown**, not zero delays.

**Offline checks** (from repo root):

```bash
.venv/bin/python -B -m pytest -q tests/test_market_delivery.py tests/test_ws_quote_guard.py \
  tests/test_feed_recovery.py tests/test_capture.py tests/test_sizing_paper.py
.venv/bin/python -B scripts/bench_market_delivery.py --rate 12000 --batch-size 1
.venv/bin/python -B scripts/bench_market_delivery.py --rate 12000 --batch-size 10
```

The probe runs a separate sender process on loopback, 12 sockets, 12,000 tokens,
10-minute-old initial snapshots, shallow synthetic updates, real depth and jump callbacks,
and sampled direct/mirrored proof checks. Its heartbeat interval is 1 s to allow short
tests. It has no external subscriptions, RFQs, persistent storage or orders. Check the
actual sender and receiver rates and final drain, not just the requested rate.
On the development host (2026-12-26 UTC), each 10 s run consumed all 120,000 increments:

| Events/message | Sent/s | Received/s incl. drain | Peak local wait | Verified checks | Reconnects |
|---:|---:|---:|---:|---:|---:|
| 1 | 12,000 | 11,953 | 198.482 ms | 1,968/1,968 | 0 |
| 10 | 12,009 | 12,000 | 14.652 ms | 2,304/2,304 | 0 |

These are synthetic samples, not evidence that live quote coverage or latency has improved.
At an approved cutover use a new sealed boundary and new capture ID, keep all four policies
unchanged, preserve prior journals/ledgers and account separately for outstanding positions.
Compare rejection rates, duration blocked, skew, queue waits and reconnects at similar feed
rates and RFQ mixes, and check Python/Rust parity before relying on any post-fix results.

**Overload is still possible.** A separate 10-second stress run at 18,000 one-event
messages/s (while offline tests were also running) delivered all 180,000 updates at
12,133/s including drain. The peak local wait reached 4,725 ms. The largest incremental
skew was 4,961 ms, below the exchange-skew guard, but the independent local check
recorded 13 socket blocks and only 596 of 2,088 sampled book checks passed. No
reconnects. This demonstrates fail-closed behavior under synthetic contention, not an
estimate of venue-side delay, a guaranteed sustainable throughput, or an RFQ rejection rate.

**Cutover blocker — paired saturation check.** With the test suite finished, an offline
comparison ran the same separate-process sender against a read-only import of the pinned
build and then against the working code. The harness limited its assertions and metrics to
fields both readers expose. Each received 144,000 one-event messages at a target of 18,000/s
for 8 s. The old reader drained at 13,638 updates/s (2.56 s to finish after sender), the new
reader 12,752/s (3.29 s to finish). Peak heartbeat RTT was 1.51 s and 1.78 s respectively;
the old reader verified 1,536/1,536 sampled books while the new reader verified 696/1,680.
No reconnects. These are different sample counts, not paired RFQs. Both readers fell behind,
and the new reader was ~6.5% slower in this single pair. Do not infer a throughput gain.
Profile on an isolated machine with representative message sizes, full RFQ/capture work and
bursts before deploying. Do not bypass the guard to improve the participation number.

**Live overlap (unchanged pre-fix capture).** Flag the development and benchmark period on
2026-12-26, especially 21:47–21:50 UTC, as potentially affected by shared-host load. The
21:48 forward minute had 3,260/4,508 `UNHEALTHY_LEG_WS` rejects with no additional reconnects.
The first >5 s PONG in this burst was recorded at 21:47:53, before the paired trial but
during regression testing. The old build has no local WS queue timestamps. Neither the venue
nor host contention can be assigned causality from this observation.
