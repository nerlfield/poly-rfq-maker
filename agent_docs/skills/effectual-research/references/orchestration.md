# Orchestrating Multi-Stream Work & Critics

## Decompose by Question, Not by Tool
When building or auditing a trading system, split independent streams cleanly:
1. **Venue & Protocol Truth:** Verify exact endpoints, schemas, fixed-point rounding, fees, and footguns from primary docs.
2. **Ingest & Storage Reliability:** Decoupled listeners, reconnect/dedup, separate Parquet compactor, crash recovery, disk guard.
3. **Pricing & Correlation Math:** Leg VWAP/staleness, hierarchical shrinkage correlation, fast copula evaluation, explanation waterfall.
4. **Inventory & Tail Risk:** Pending + executed exposure across combo/leg/event/portfolio VaR99, smooth skew/widen/reduce/reject controls.
5. **Backtest Fidelity & Critic Audit:** Causal future-tamper tests, cash conservation, calibrated fill models, sensitivity sweeps, and worst-trade inspection.

## Adversarial Critic Checklist
Before signing off on any pricing model or backtest report, run an independent critic pass that checks:
- **Information timing:** Could any leg price, correlation, or market metadata peek past `t_RFQ`?
- **Exact fixed-point & venue rules:** Are `*_e6` conversions, `0.90909` cap, 0% maker rebates, and `0.5`/LFMP payouts handled properly?
- **Fill realism:** Does the simulator fill quotes that would miss the `400 ms` deadline or lose to `RFQ_TRADE` clearing prices?
- **Worst cases:** Open and inspect the 5 worst losing RFQs and peak drawdown episodes.
- **Public showcase hygiene:** Zero committed secrets, private keys, wallet addresses, or brittle hardcoded local paths.

## Resource & Safety Discipline
- Keep memory bounded in listeners, storage workers, and backtests (batched PyArrow reads/writes, TTL-evicted caches).
- Guard disk space (`MIN_FREE_GIB`) and never auto-delete recorded data.
- Live order execution must always require explicit user confirmation and explicit runtime opt-in flags.
