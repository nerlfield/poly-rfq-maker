# Soccer fair value study

The question is whether pricing a whole soccer ticket can improve M7's fair probability while holding the rest of the trading strategy constant. The historical reference and S0 have different eligibility rules. Compare every candidate to S0.

## Run

Build from the repository root using the project Python environment and Rust.

```sh
cargo build --release --manifest-path rust_replay/Cargo.toml
python scripts/check_soccer_study.py
python scripts/run_desk_backtest_rust.py --fair-value-study --data-dir data/live
```

The capture needs the normalized Parquet tables, raw CLOB resolutions and kickoff_times.json. The default end is 2026-12-14 19:15 UTC, exclusive. For a shorter diagnostic run append an explicit earlier cutoff such as `--until 2026-12-09T16:14:31+00:00`. Samples are labeled separately and need events after the midpoint for the tamper check.

The default output is `reports/fair_value_study/full/` or a separate sample folder. Set `--study-dir` to keep different runs separate. Rerunning the same window replaces study artifacts in that folder. The command leaves the live desk, published HTML, sweeps and report ledger unchanged.

## Predictions and controls

The historical M7 reference covers 124.008 hours starting 2026-12-09 15:14:31 UTC. It has the original 25-second guard and no jump filter. The full study requires 40,910,368 filtered requests, 1,001,260 quotes, 286 fills, 175 settlements, $723.42 expected settled P&L and −$2,242.60 realized. It checks the archived first-half decision hash and the ordered fingerprint of all filled trades, including prices, sizes, timing and payouts.

S0 through S5 reject any leg with a trailing 180-second range of at least 4¢. A quote must expire at or before the earliest sports kickoff minus 30 minutes. With the 25-second TTL, the last eligible decision is 30 minutes and 25 seconds before kickoff. A trade at expiry is too late. Unknown sports start times and live legs remain blocked.

All six desks use the M7 requester filter, YES requests, 15-second books, 25¢ maximum spread, no latency or submission-deadline penalty, 0.75¢ cross-game edge, 1.50¢ same-game edge and 1.20¢ same-game charge. Every desk has independent cash and inventory. Limits remain $50,000 cash and portfolio, $3,000 per match, $1,500 per leg, $500 per trade and five shares minimum. Pending quotes count at 15% for pricing and 100% against hard limits.

| Desk | Pricing hypothesis |
| --- | --- |
| S0 | Guarded M7 provides the comparison for all pricing changes. |
| S1 | Whole-ticket logic should remove impossible outcomes and redundant legs that pairwise checks miss. Price the remaining legs with M7. |
| S2 | Sum the intersection of the masks on M7's four-dimensional Dixon–Coles score grid. This should capture higher-order dependence but can shift away from quoted marginals. |
| S3 | Fit one distribution to eligible fixture markets. Expect smaller marginal errors. Test whether that improves actual settlement forecasts. |
| S4 | Replicate a ticket with an equivalent liquid market, disjoint sum or nested difference. Expect narrower coverage and less dependence on the score model. |
| S5 | Apply structural logic, then replication, then the market fit. Fall back to S1 when neither is available. |

For example, Arsenal winning and both teams scoring implies at least three goals. Adding over 2.5 is redundant. Adding under 2.5 is impossible. Both teams scoring and under 2.5 alone is the 1–1 exact score.

Binary score markets use full-time or half-time masks. Half-goal lines up to 9.5 and exact scores up to nine goals per team allow a separate finite check of logical feasibility beyond the pricing grid. A feasible tail with no grid support cannot justify declaring an impossible outcome. Unsupported or split-payout markets retain M7. Other independent matches retain their own pricing. Open positions use their desk's model.

S3 starts with the existing 120-second M7 prior. It minimizes KL divergence from that prior plus squared errors against current leg fair probabilities. The weight is 2 for main full-time moneylines, both teams to score and the full match 2.5 total, and 0.5 otherwise, divided by squared half-spread with a 0.5¢ floor. Markets are deduplicated by condition and limited to 15 seconds of age and 12¢ spread. The dual optimizer has a 50-iteration limit. Failed fits fall back to S1. S4 requires the same period, a combined spread no greater than 5¢ and a result inside the ticket's Fréchet bounds. Current sibling books are checked even when the requested legs have unchanged prices.

## Evaluation

The runner checks independent Python and Rust portfolios on the first five minutes, compares grouped and standalone Rust results, audits simulated fills against the source tables and checks cash to $0.000001. It perturbs future inputs and compares the historical decision hashes for all six desks. Correlation shocks of ±0.15 apply to the M7 copula portions only.

- Read `report.md` for validation scores, coverage, timing, portfolio results and sensitivity.
- `control.json` contains the reference. `ledger.json` contains six independently replayed portfolios, the fill audit and verification. `shocks.json` contains stress summaries.
- `decisions.jsonl` records jointly priced requests before the pricing bounds and risk filters. Each price entry contains fair probability, source, decision reason, elapsed nanoseconds and per-match diagnostics, ordered S0 to S5. Keep these files private.
- `metrics.json` includes RFQ-weighted scores, calibration by decile, venue clearing deviations, worst disagreements, shared and exclusive fills, daily realized P&L and leave-one-match-out P&L. Fixed-fill expected edge uses S0 quote prices and sizes for every desk. Removing a match subtracts its settled trades without replaying inventory.

Primary evaluation uses binary settled tickets containing a repeated soccer fixture. Retain the first observation per sorted set of leg IDs in each UTC five-minute bucket. Reserve the final quarter of elapsed time for validation and remove earlier tickets sharing a fixture with validation. Paired 95% intervals use 5,000 resamples of connected fixture groups. Log loss has a probability floor of 1e-12. Fractional outcomes have separate payout errors. Missing outcomes remain unscored.

A candidate should improve both held-out Brier score and log loss with adequate independent fixtures. Review the paired intervals, calibration, coverage, p99 latency, high-impact fills and concentration before drawing conclusions. The intervals are pointwise across five comparisons. Clearing prices are a secondary benchmark. Neither a lower in-sample fitting error nor simulated profit alone establishes a better forecast.

## Verification scope

The deterministic structural test uses 100,000 two-to-eight-leg tickets across five scoring-rate pairs. It checks complements, permutation invariance, bounds, monotonicity and agreement with direct grid enumeration under coherent marginals. Separate replay tests cover the six strategies, sibling changes, jump and expiry boundaries, replication, partial payouts, fixture purging and paired resampling. These tests provide no evidence of a trading advantage. Historical comparisons require the raw capture.
