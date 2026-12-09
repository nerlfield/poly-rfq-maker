# Infrastructure, Latency & Backtest Calibration Learnings

> Distilled, generalizable engineering and quantitative research principles derived from building and operating live low-latency prediction-market trading systems and forensic simulators.

---

## 1. Real-Time Ingestion & Storage Engineering

1. **Decouple WebSocket Receipt from Storage & Compaction.**
   - Never run Parquet encoding, heavy JSON normalization, or synchronous disk flushes on the WebSocket receive coroutine.
   - Even a tiny 60-byte synchronous disk append can stall `50+ ms` under host I/O pressure (and `stdout` redirected to a file suffers the same stalls!).
   - **Pattern:** Listener stamps `recv_ts_ns` immediately -> appends to an unbuffered rotating JSONL spool (`data/_live/`, rotated on UTC 5-minute boundaries) -> a **separate OS process** (`nice 10`, `ionice -c 3`) deduplicates, normalizes, compresses to **Zstd level-3 Parquet** in bounded row batches (`8,192` rows), writes to `.tmp`, and atomically renames (`os.replace`) before deleting the closed JSONL.
2. **Preserve Crash Fragments Instead of Crashing.**
   - On restart after an unclean kill, a JSONL spool may end with a truncated final line. Save any non-newline-terminated tail to `.partial`, log a warning, and convert all valid preceding lines cleanly.
3. **Three Timestamps + Connection Identity on Every Row.**
   - Store `exchange_ts_ms` (venue clock), `recv_ts_ns` (host WS receive clock), `write_ts_ns` (storage write clock), and `conn_id`. This cleanly separates network lag, venue queuing, and local process stalls.
4. **Redundant Connections & Occurrence-Safe Deduplication.**
   - WebSocket servers periodically drop individual sockets ("slow consumer" or rolling restarts). Running staggered redundant connections with first-copy-wins deduplication eliminates data gaps without losing late out-of-order updates.
   - Deduplicate `RFQ_TRADE` broadcasts by `rfq_id` (the venue may replay them on reconnect).
5. **Disk Space & Memory Discipline.**
   - **Bounded Memory:** Pre-cap every in-memory map/deque (`seen_rfq_ids`, rolling leg return buffers, active quote maps, closed-market metadata) with TTL eviction so RSS never creeps over multi-day runs.
   - **Disk Space Guard:** Periodically check `shutil.disk_usage()`; if free space drops below `MIN_FREE_GIB`, gracefully pause new spooling/writes rather than crashing with `ENOSPC` or corrupting files. Never auto-delete recorded raw data.
   - **Host Isolation:** Heavy backtests or notebook runs should never share CPU/RAM uncapped with a live quoting process (uncapped research jobs can OOM-stall live feeds for seconds).

---

## 2. Live Quoting & Execution Resilience

1. **Defend Against Silent Staleness and `NaN`/`Inf` Poisoning.**
   - Mid-session WebSocket disconnects on a single leg or feed can leave stale prices looking like huge "arbitrage" or fake correlation breaks.
   - Enforce explicit per-leg staleness timeouts (`book_age_ms > max_stale_ms`) and `math.isfinite()` + range clamps `(0, 1)` on every incoming price and size before updating pricing or correlation state.
2. **Local Rate-Limit Mirrors & Last-Look Budget.**
   - Mirror venue rate limits locally with token buckets rather than relying on `429` rejections (and remember Cloudflare/edge throttling can manifest as hidden latency rather than 429s).
   - On Combos RFQ, track rolling 1-hour Last Look decline rate proactively so the bot tightens upfront quotes *before* approaching Polymarket's `15%/1h` pause threshold.
3. **Strict Pending Exposure Reservation.**
   - Never count only settled/confirmed fills against risk caps. Multiple concurrent RFQs arriving inside a single `400 ms` burst (or partial-fill remainders) can blow past single-leg or portfolio limits if pending quotes don't reserve collateral immediately.
4. **Integer Fixed-Point Wire Math.**
   - Floating-point rounding mismatches (`floor(size * 100)` or `price * size` drift) cause silent order rejections (`SIGNED_ORDER_SIZE_DOES_NOT_COVER_QUOTE`, `SIGNED_ORDER_PRICE_WORSE_THAN_QUOTE`). Perform all wire `*_e6`, `makerAmount`, and `takerAmount` calculations in exact Python `int` arithmetic.
5. **Operational Safety Gates.**
   - One-writer lock per wallet; explicit opt-in flag (`--i-understand-live`) for live mode; kill-file watcher (`KILL` file checked off the hot path) that halts quoting cleanly; session loss stop; fatal stop on unexpected auth/address mismatch or changed venue fee rules.

---

## 3. Forensic Backtesting & Anti-Self-Deception

1. **Assume Every Simulator Has Bugs Until Proven Otherwise.**
   - Real-world trading backtests routinely overstate EV by 30–300% due to subtle timing bugs: naive 100% fill assumptions, processing events in wrong same-timestamp priority order, using post-event book snapshots, ignoring latency spikes during volatile shocks, or leaking future metadata/resolutions.
2. **Mandatory Invariant Suite (Run on Every Change):**
   - **Zero-Lookahead Causal Future-Tamper Test:** Truncate or randomize all market data, RFQs, trades, and resolutions strictly after cut time `t_cut` and assert **bit-identical (`0.0` diff)** pre-cut fair probabilities, correlation estimates, quotes, inventory, and fills.
   - **Accounting Conservation Test:** Verify `free_cash + locked_collateral_mtm == initial_capital + realized_pnl + unrealized_pnl` at every step, and exact reconciliation at terminal settlement.
   - **Synthetic Ground-Truth Calibration:** Test on a controlled synthetic world with known true probabilities and correlations to prove the pricer recovers true fair values and the backtest doesn't hallucinate edge.
3. **Report Reality & Sensitivity Curves Side-by-Side (Never One Cherry-Picked Number).**
   - Always report: **Expected P&L vs. Realized P&L** (the gap diagnoses model misspecification and adverse selection / winner's curse!), **volume / fill rate** alongside dollars, **tails (`p50/p99/p99.9/max`)** for latency and losses, **block-bootstrap 95% CIs** over correlated time/event blocks, and full **sensitivity curves** across latency (`50–420 ms`) and correlation misspecification (`rho = 0`, `rho +/- 0.15`, fat-tail Student-$t$).
4. **Exact Code Parity Between Backtest & Live/Paper.**
   - Backtest and paper/live bot MUST import and execute the exact same pure decision functions. Never maintain separate "research" and "production" pricing formulas.
5. **Inspect Individual Trades, Not Just Summary Tables.**
   - Always inspect concrete individual RFQs (both top winners and worst losers) with full pricing adjustment waterfalls and leg-level outcomes — anomalies in individual trades reveal bugs and real mechanisms faster than aggregate metrics.
