# Recorder: 12,000-subscription soak investigation (2026-12-22 UTC)

The running 24-hour capture is pinned to the old build. These changes are for the next collector only. No pricing, capital, deadline, age or jump threshold changed. Do not hot-patch the pinned copy or start a concurrent listener.

## Observations, not projections

One 66-minute sample of 66 published decision archive segments, 15:57:01 to 17:03:01 UTC, first sequence 22,819,405. Only admitted tickets are in the denominator. Check missing depth first, then missing/crossed touch, then age. `all_books_fresh` remains an age-only counter for compatibility. A ticket with a two-sided book for every leg is not necessarily eligible for a quote.

| Mutually exclusive reason | Tickets | Fraction | Confirmations matched by RFQ ID |
|---|---:|---:|---:|
| Missing book | 1,612 | 1.2% | 2 |
| One-sided, crossed or otherwise unusable touch | 26,119 | 19.3% | 21 |
| Two-sided but at least one leg over 15s old | 61,104 | 45.2% | 227 |
| All legs two-sided and fresh | 46,472 | 34.3% | 132 |
| **Total** | **135,307** | **100%** | **382** |

Four other confirmations had no matched admission in this window. These are venue trades, not simulated maker fills. `ticket_books` and `fresh_two_sided_fraction` now distinguish these cases in the diagnostics summary. Missing *metadata* is distinct from a missing *book*. No inference of coverage over the whole day. A small public snapshot check returned the same old exchange timestamps on repeat, some over four minutes old. Neither repeated polling nor a healthy heartbeat proves a new price. No synthetic timestamp refresh, stale-book exemption or increase to the subscription limit.

## What changed

- 62 of 129 market disconnects were preceded by a local attempt to re-use a subscription on its old socket. No subscription-version tags exist on incoming frames. Check pending, sent and retired tokens before assigning a slot and prefer a clean shard; scan up to 128 LRU candidates, protecting the whole requested ticket. Keep the original socket rotation if reuse cannot be avoided. Optional catalog and soccer prefetch can no longer promote or evict demand subscriptions. Soccer sibling prefetch requires a repeated match on the ticket. Track reroutes, forced rotations, evictions and skipped requests via `subscription_pressure`.
- 305 of 342 intervals with at least 12,000 depth observations/s had maximum sampled lag ≥900 ms (120 of 4,485 below that rate), based on the first 4,828 health samples. This is correlation, not attribution of all outages. Bound busy-shard turns between frames. Compute the mirrored $100 jump midpoint without building a full mirrored book per update, retaining full fallback for lagging depth. Pricing views continue through the original full mirror. Use a growing binary64 live-tick buffer to cut GC traversal without altering timestamps, extrema or the 180s window. Backward time resets live history as before. `gc_max_ms_by_generation` is an observation of process-wide GC maxima, not an event-loop latency percentile.

## Offline evidence

Run `PYTHONPATH=. .venv/bin/python -B scripts/bench_market_loop.py --updates 2400000` for the new code; replace `.` in `PYTHONPATH` with the absolute pinned `build` directory for comparison. The same synthetic workload goes through the real CLOB parser and jump monitor, without network, disk, RFQ processing or strategy execution. One update per frame, 12,000 tokens, full physical and complementary jump histories, one mirrored pricing view sampled every 50 frames. Timings below are one paired run on the development host, not live SLAs.

| Measurement | Pinned | Updated |
|---|---:|---:|
| Updates/s | 14,405 | 21,901 |
| p99 per 100 frames, ms | 13.606 | 6.758 |
| Max per 100 frames, ms | 446.419 | 117.070 |
| Peak RSS, KiB | 916,436 | 431,624 |
| Max generation-2 GC pause, ms | 439.98 | 108.74 |

48,000 sampled views matched via SHA-256 `d49bebdbdd0cdb545db23b489a7fec23750fddc8976a319f36d56783be498c61`. Tests in `tests/test_soak_fixes.py` cover wire-version fencing, in-flight changes, prefetch behavior, age boundary, jump expiry, overflow and 3,000 reference mirrors.

**Next validation:** after the pinned soak finishes and with an approved new capture, compare at similar depth rates, socket counts and ticket mixes. Check `scripts/feed_health_report.py` for forced rotations vs reroutes, GC pause maxima, fresh two-sided fraction, queue loss and reconnects. Run the standard sealed `scripts/capture_report.py` audit. Do not interpret reduced offline batch time as a measured live coverage gain, or the presence of genuinely stale/empty books as proof of a socket outage.
