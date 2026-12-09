# Evidence: From Replay Numbers to Results That Hold

## 1. Pre-Registration & Prediction-First Ledger
Before running an experiment or parameter sweep, record:
- The dataset, split, and fill model;
- Your quantitative prediction (direction and rough magnitude);
- The pass/fail rule.
Afterward, log the actual outcome and note plainly where the prediction was wrong.

## 2. Splits, Holdouts & Selection Discipline
- Keep chronological splits (`train` / `validation` / `holdout`) with non-overlapping embargoes so multi-leg settlements do not leak across boundaries.
- Count every variant tested; when comparing many configurations, check sensitivity across regimes and report block-bootstrap 95% confidence intervals rather than naive i.i.d. standard errors (combos sharing legs or games are cross-sectionally correlated!).

## 3. The Fidelity Ladder
State explicitly which rung every reported metric comes from:

| Rung | What It Proves | What It Cannot Prove |
|---|---|---|
| **1. Synthetic Ground-Truth Replay** | Pricer recovers true correlated probabilities; zero lookahead; accounting exact; risk limits work | Real market RFQ flow, real competitor spreads, real adverse selection |
| **2. Recorded Historical Replay (`RFQ_TRADE`-calibrated)** | Strategy behavior on real Polymarket RFQs & leg books under realistic clearing competition | Unobserved losing quotes, exact latency queue behavior, live settlement/balance failures |
| **3. Live Paper Mode (Live Quoter WS)** | End-to-end live ingestion, latency budget (`<400 ms`), staleness & disconnect resilience | Live signing/allowance checks, Last Look round-trips, real counterparty response |
| **4. Minimum-Size Live Pilot** | Real EIP-712/ERC-7739 fills, real Last Look & onchain settlement, real Collateral Return | Long-run Sharpe until sufficient independent resolved events accumulate |

## 4. Mandatory Sensitivity Axes
Never report a single point estimate without its stress curves:
1. **Correlation sensitivity:** Independent (`rho=0`) vs Shrinkage Copula vs Misspecified (`rho +/- 0.15, +0.30`) vs Student-$t$ fat tails (`df=5`).
2. **Latency sensitivity:** `10 ms`, `100 ms`, `250 ms`, `380 ms`, `420 ms` (deadline misses inside the `400 ms` window).
3. **Fill / Adverse-selection sensitivity:** Empirical `RFQ_TRADE` clearing match vs stricter competition / winner's curse penalty.

## 5. Expected vs. Realized P&L Calibration
- In an unbiased, well-calibrated pricing engine without severe adverse selection, `Realized P&L` should track `Expected P&L` within binomial/correlated-portfolio sampling error.
- A persistent gap `Realized P&L << Expected P&L` immediately signals either **underestimated positive correlation**, **stale leg fair values**, or **winner's curse** (getting filled disproportionately when our price is mispriced relative to sharper competitors).
