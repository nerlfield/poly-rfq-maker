# `poly-rfq-maker` — Quantitative Market Making for Polymarket Combos RFQ

> **Public showcase & reference template** for quantitative market making, causal correlation modeling, `$50,000` portfolio risk management, and forensic historical backtesting on **Polymarket Combos (multi-leg Request-for-Quote markets)**.

Built in flat, readable **Python 3.11+** (plain `dataclasses`, pure functions, exact `*_e6` integer wire arithmetic — zero DI frameworks, ORMs, or message brokers), strictly anchored to Polymarket's verified Combos protocol ([`agent_docs/library/polymarket_combos_rfq_spec.md`](agent_docs/library/polymarket_combos_rfq_spec.md)), fee/settlement economics ([`agent_docs/library/polymarket_economics.md`](agent_docs/library/polymarket_economics.md)), and quantitative research strategy ([`docs/RESEARCH_STRATEGY_SPEC.md`](docs/RESEARCH_STRATEGY_SPEC.md)).

---

## Core Design Principles

1. **One decision engine everywhere (`0.0` drift):** Historical replay (`ReplayEngine`), paper trading (`PaperExecutor`), and live execution (`LiveExecutor`) import and run the **exact same pure `QuoteEngine` and `RiskManager`** — verified by automated `0.0`-diff parity tests.
2. **Decoupled, anti-bot-filtered, on-demand book ingestion:** Live Polymarket Combos Quoter WS + sharded CLOB Market WS listeners maintain hot L2 orderbooks in RAM, enforce **`RequesterBotFilter`** (sliding 60s window; `> 50 req/min` per `requestor_public_id` triggers exponentially growing bans up to 3 days / 72h persisted inside `data/`, dropping bot floods *before* logging or processing without losing active human bettors or `RFQ_TRADE` fills), archive all non-bot RFQ WS frames + `market_resolved` frames (redacting auth secrets), persist **on-demand** point-in-time `leg_snapshots` strictly on relevant events (`rfq_arrival`, `rfq_trade`, `market_resolved`, `settlement_poll`), and **automatically unsubscribe resolved tokens** from CLOB WS. A separate OS process (`nice 10`) compacts closed 5-minute UTC buckets into Zstd-3 Parquet using atomic `.tmp -> os.replace()`, `.partial` crash-tail recovery, and a low-disk safety pause.
3. **Venue truth & competing-MM probing:** Exact 6-decimal `*_e6` integer rounding for all 4 Collateral/Inventory × BUY/SELL `ExchangeV3Order` modes, `0.90909` BUY safety cap, `0.05` Combos taker fee override, **0% maker rebates / 0 weighted volume on Combos**, multiplicative `0`/`1`/`0.5`/`LFMP` settlement, protocol-level `b"rfq"` WS ping/pong, Exchange v3 EIP-712 + **ERC-7739 Deposit Wallet (`signature_type=3`)** signing, plus a strictly **non-executing probe taker bot** (`poly_rfq/feeds/taker_probe.py`) staying `< 15/min` to sample competing MM quotes (`probe_quotes`) aligned with exact CLOB L2 leg books.
4. **Forensic backtest honesty & regional latency:** Automated **zero-lookahead causal future-tamper tests** (`0.0` pre-cut diff when all post-cut books, RFQs, trades, and settlements are corrupted), `$1e-6` terminal cash conservation checks, block-bootstrap 95% confidence intervals, empirical `RFQ_TRADE` clearing match with winner's-curse diagnostics, **Three-Way Market Benchmarking** (Naive Multiplication vs. Improved Copula vs. `RFQ_TRADE` + `probe_quotes`), 7-scenario correlation + fat-tail sweeps, and **Regional Deployment Latency Sweeps** (Local Colo / London / US-East / Tokyo).
5. **Works out of the box:** Connects seamlessly to live Polymarket endpoints with `.env` credentials (read-only recording by default), **and** includes a schema-identical deterministic synthetic dataset generator so any public reviewer can run the full pipeline, test suite, and all 3 Plotly notebooks without private API keys.

---

## Architecture & Process Separation

```text
  Polymarket Combos Quoter WS (wss://combos-rfq-gateway-quoter.polymarket.com/ws/rfq)
  Polymarket CLOB Market WS   (wss://ws-subscriptions-clob.polymarket.com/ws/market)
  Combos Catalog / Gamma / Data API REST
                         │
                         ▼  (recv_ts_ns stamped immediately; auth secrets redacted)
  ┌──────────────────────────────────────────────────────────────────┐
  │ Process 1: scripts/run_listener.py (Read-Only Live Capture)      │
  │ - Non-blocking asyncio WS loops + auto-unsub on market_resolved  │
  │ - On-demand book snapshots (RFQ/trade/resolve) -> 5m JSONL spool │
  └──────────────────────┬───────────────────────────────────────────┘
                         │ data/_live/<table>/*.jsonl
         ┌───────────────┴───────────────────────┐
         ▼                                       ▼
  ┌───────────────────────────────────┐   ┌───────────────────────────────────┐
  │ Process 2: run_storage_worker.py  │   │ Process 3: run_bot.py             │
  │ (separate OS process, nice 10)    │   │ (--mode paper | live)             │
  │ - 8,192-row PyArrow streaming     │   │ - Shared QuoteEngine + RiskManager│
  │ - Hash dedup + .partial recovery  │   │ - Off-loop signing (<400ms guard) │
  │ - Zstd-3 Parquet (.tmp -> rename) │   │ - Live gated: --i-understand-live │
  └──────────────────┬────────────────┘   │   + web3 preflight + KILL + flock │
                     │                    └───────────────────────────────────┘
                     ▼ data/raw/*.parquet & data/normalized/*.parquet
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ Offline Causal Replay & Research: scripts/run_backtest.py + notebooks/    │
  │ - Exact same QuoteEngine & RiskManager | Future-tamper & conservation QA  │
  └───────────────────────────────────────────────────────────────────────────┘
```

---

## Headline Empirical Findings & Showcase Visuals

### 1. Real Live Polymarket Combos Microstructure (`notebooks/01_rfq_microstructure_eda.ipynb`)

Live read-only capture against production Polymarket endpoints revealed concrete venue dynamics that directly shaped our model:
- **High-cadence preview & bot flow:** Production Quoter WS streams **~386 RFQs/sec** (~1.16M RFQs in 50 minutes), heavily skewed by automated pollers: **1.7% of unique requesters (`> 5 req/min`) generate 71.0% of all RFQ traffic** while converting at `~10×` lower rate (`0.014%` vs. `0.134%`). Wiring `RequesterBotFilter` directly into `rfq_ws.py` strips this spam before processing or logging.
- **Sports-dominated order flow & non-sports spread opportunity:** **>98%** of organic live combo-enabled legs are **Sports & Soccer** markets, where live non-executing probe quotes show razor-thin competing MM spreads (`±0.03–0.08¢` around $\prod p_i$ on uncorrelated sports parlays), whereas **Geopolitics and Mixed Cross-Category combos** carry **`+2¢` to `+7¢` spreads** — confirming non-sports / cross-category correlation pricing as the key greenfield differentiator ([`docs/RESEARCH_STRATEGY_SPEC.md`](docs/RESEARCH_STRATEGY_SPEC.md)).
- **Live correlation pricing in the wild:** On real recorded same-game parlays (`RFQ_TRADE` + `probe_quotes`), competing MM prices diverge dramatically from naive independence — e.g., *Rayo Vallecano vs. Athletic Club (BTTS Yes + O/U 2.5)* probed at **`0.3251`** vs. independent `0.1566` (**`+16.85¢`**, implied $\hat{\rho}=+0.92$), *PSV vs. Atlético Madrid (BTTS Yes + Over 2.5)* cleared at **`0.5567`** vs. `0.4356` (**`+12.1¢`**), and *SC Freiburg vs. Panathinaikós (BTTS No + Over 2.5)* cleared at **`0.1086 / 0.1211`** vs. `0.2439` (**`-13.5¢`**).

![RFQ Cadence and Combo Size Distribution](docs/figures/01_rfq_cadence_and_size.png)
![Venue Clearing Price vs Independent Product and CLOB Liquidity](docs/figures/01_clearing_spread_and_latency.png)

---

### 2. 3-Layer Causal Correlation & 8-Term Pricing Waterfall (`notebooks/02_pricing_and_correlation_analysis.ipynb`)

Our strictly causal 3-layer estimator combines:
- **Layer A (Structural Prior & Traps):** Hard rejection of duplicate-event traps (Polymarket Footgun #1) and Neg-Risk mutually exclusive pairs ($P = 0$), same-event sports/crypto/politics domain priors (including soccer `BTTS + Total` and same-game totals), and non-sports cross-event thematic Jaccard priors — while preserving strict independence across distinct sports fixtures.
- **Layer B (Causal Logit-Return Empirical Correlation):** Online EWMA Pearson correlation on synchronized non-stale logit-transformed leg VWAP mids strictly `< t_RFQ` with Kish effective sample size $n_{\text{eff}}$.
- **Layer C (Empirical-Bayes Shrinkage & Uncertainty):** $\hat{\rho}_{ij} = w \hat{\rho}^{\text{emp}}_{ij} + (1 - w)\rho^{\text{prior}}_{ij}$ with volatility-scaled uncertainty $\Delta\rho_{ij}$, PSD nearest-correlation projection ($\lambda_{\min} \ge 10^{-6}$), and fast connected-component Gaussian / Student-$t$ copula evaluation (`< 2 ms` p99 via exact 16-point Gauss-Legendre bivariate quadrature + antithetic Sobol QMC).

On combined live recorded Polymarket market quotes (`n=35`: 21 confirmed `RFQ_TRADE` fills + 14 live non-executing `probe_quotes` across NBA, NFL, NHL, Soccer, Esports, Geopolitics, and Mixed 2–4 leg combos), our 3-layer causal copula cut overall fair-value MAE by **49%** (**`4.38¢` $\rightarrow$ `2.24¢`**), and on correlated same-event SGPs (`n=12`) slashed MAE by **77%** (**`8.04¢` $\rightarrow$ `1.82¢`**) with market-implied net correlation magnitude **`|ρ| = 0.46`** closely tracking our model's **`|ρ| = 0.50`** (versus **`0.04`** on uncorrelated parlays). Honest gap attribution shows our copula fair value sits within **`-0.39¢`** of live market prices on average, while on waterfall-attributed `RFQ_TRADE` executions (`60%` coverage) the widening gap is driven primarily by resting CLOB leg liquidity (`+1.89¢`) and correlation parameter uncertainty (`+1.44¢`), followed by 0%-rebate margin/lockup (`+0.97¢`) and adverse selection (`+0.33¢`).

![Copula Error Surface and Student-t Tail Dependence](docs/figures/02_copula_vs_independent_surface.png)
![8-Term Quote Pricing Waterfalls Across Concrete RFQs](docs/figures/02_rfq_pricing_waterfalls.png)
![Three-Way Market Benchmark and Competing-MM Correlation Explanation](docs/figures/02_three_way_market_benchmark.png)

---

### 3. `$50,000` Backtest Performance, Risk & Correlation Sensitivity (`notebooks/03_backtest_performance_and_risk.ipynb`)

Full-cycle settled `$50,000` backtest (`data/synthetic`, 300 RFQs across sports, crypto, politics, geopolitics, and mixed combos with exact binary/`0.5`/`LFMP` settlements and `0.0` pre-cut lookahead diff):

| Correlation Scenario | Quoted | Executed | Expected P&L | Realized P&L | Residual (R − E) | Max Downswing | Peak VaR99 | Winner's Curse % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Naive Independent (`rho = 0`)** | 176 | 72 | $694.56 | **-$4,735.49** | -$5,430.05 | -$5,766.97 | $5,984.82 | 48.6% |
| **Correlation Shock (`rho - 0.15`)** | 247 | 59 | $955.46 | **-$1,958.91** | -$2,914.37 | -$3,531.56 | $5,045.94 | 16.9% |
| **Shrinkage Copula (Default)** | 252 | 53 | $831.72 | **+$175.77** | -$655.95 | -$2,441.69 | $4,320.26 | 34.0% |
| **Student-$t$ Fat-Tail (`df = 5`)** | 265 | 55 | $831.93 | **+$179.64** | -$652.29 | -$2,444.07 | $3,913.91 | 32.7% |

Ignoring positive correlation (`rho = 0`) produces illusory expected edge (`+$695`) while getting adversely selected into a **`-$4,735`** realized loss and **`-$5,767`** drawdown. Enforcing causal correlation pricing + uncertainty widening + multi-level `$50k` exposure caps cuts maximum drawdown by **58%** while preserving positive realized P&L.

![Backtest Equity Trajectory and Expected vs Realized P&L](docs/figures/03_equity_and_excursions.png)
![Locked Collateral and Correlated VaR99 Over Time](docs/figures/03_risk_and_var99_timeseries.png)
![Correlation and Tail-Dependence Sensitivity Sweep](docs/figures/03_correlation_sensitivity_sweep.png)
![Regional Deployment Latency Evaluation](docs/figures/03_regional_latency_sweep.png)

---

### 4. Official Polymarket 1-Minute Candles & Real 2026 Gamma Settlement Calibration (`notebooks/04_historical_1m_settlement_calibration.ipynb`)

Using **strictly official Polymarket public APIs** (`gamma-api.polymarket.com/events?closed=true` + `clob.polymarket.com/prices-history?fidelity=1`, zero third-party archives or PMXT), we ingested **`110` resolved multi-market 2026 events (`539` legs across NBA, NFL, Soccer, Crypto, Politics, and Geopolitics; `2.51M` official 1-minute CLOB bars; `359` strictly pre-outcome combos)**:
- **Proper Scoring Rules vs. Realized Gamma Settlements:** The 3-layer shrinkage copula improved overall Joint Log-Loss by **`-0.0211`** (95% event-clustered bootstrap CI **`[-0.0345, -0.0079]`**, strictly statistically significant) and Brier Skill Score by **`+3.18%`** (`+3.91%` at `15m` bars / `n0 = 48`), cutting `same_event` Log-Loss by **`8.2%`** (`0.4006 -> 0.3676`, realized `19.09%` vs. copula `19.16%`) while holding `cross_event_independent` control pairs at `0.00` spurious correlation.
- **Two Real-Data Model Upgrades Unlocked:** (1) Dropping flat zero-move bars and undefined zero-variance pairs (`n_eff = 0`) eliminated discrete-tick **Epps Effect attenuation** that previously erased accurate structural priors on pre-game sports; (2) detecting **exact mathematical subset containment ($A \subset B$)** for nested geopolitical deadlines, same-direction crypto strike ladders, and favorite negative-spread + moneyline pairs nearly doubled overall Log-Loss lift.
- **5-Month Real-Settlement `$50k` Correlation Sensitivity Sweep:** On the exact same 359 real 2026 resolved combos, Naive Independence (`rho = 0`) lost **`-$3,696.69`** (`-$9,053.53` max downswing, `$12,900.61` peak VaR99), whereas our calibrated models delivered **`+$1,872.05`** (Shrinkage Copula, `-64%` max downswing) to **`+$2,840.15`** (Structural Prior, `+$68.74` residual, `-75%` max downswing).

![Official Polymarket 1m Candle & Gamma Settlement Calibration](docs/figures/04_historical_1m_copula_calibration.png)
![Stratified Correlation Lift and Real 2026 Settled $50k Replay Sweep](docs/figures/04_historical_1m_settled_backtest.png)

---

## Quickstart

### 1. Install (Python 3.11+)
```bash
pip install -e ".[dev]"
```

### 2. Run Out-of-the-Box Offline Pipeline (No API Keys Needed)
```bash
# Generate deterministic synthetic Parquet dataset (identical schemas to live feeds)
python scripts/generate_synthetic_data.py --data-dir data/synthetic --n-rfqs 300 --duration-hours 6.0

# Run strictly causal backtest + full correlation & latency sensitivity sweeps
python scripts/run_backtest.py --data-dir data/synthetic --stress-sweep

# Pull official Polymarket 1m CLOB candles + resolved 2026 Gamma settlements & run causal calibration (zero API keys, zero PMXT)
python scripts/ingest_polymarket_1m_history.py --data-dir data/historical_1m

# Run full pytest invariant suite (fixed-point, ERC-7739 signing, WS/Parquet recovery, zero-lookahead tamper tests)
pytest -v
```

### 3. Record Live Polymarket Data (Read-Only, Decoupled 2-Process Pipeline)
Copy `.env.example` to `.env` with your Polymarket CLOB L2 credentials, then launch both processes independently:
```bash
# Terminal 1 — Process 1: Live Combos RFQ WS + CLOB Market WS + Catalog -> JSONL spool (read-only)
python scripts/run_listener.py --config config/default.toml --env .env --data-dir data/live

# Terminal 2 — Process 2: Separate Zstd-3 Parquet compaction worker (nice 10, atomic rename, .partial recovery)
python scripts/run_storage_worker.py --config config/default.toml --data-dir data/live

# Replay recorded live Parquet data through the exact production decision core
python scripts/run_backtest.py --data-dir data/live --only-with-books --include-all-traded --max-rfqs 2000 --stress-sweep

# Non-executing competing-MM quote probe (strictly < 15/min, default <= 6/min; NEVER accepts/executes;
# requires Proxy=1, Safe=2, or Deposit=3 wallet in .env — rejects EOA=0 cleanly; use --dry-run offline)
python scripts/run_taker_probe.py --data-dir data/live --max-probes 18 --max-rpm 6 --notional-usd 10.0
```

### 4. Paper / Live Quoting Bot
```bash
# Default paper mode (zero wire orders, zero wallet/Last-Look penalty risk)
python scripts/run_bot.py --mode paper --config config/default.toml --env .env

# Live mode requires explicit opt-in, runs read-only web3 allowance/balance preflight,
# acquires exclusive file lock, and watches KILL file for immediate halt + cancel-all
python scripts/run_bot.py --mode live --i-understand-live --config config/default.toml --env .env
```

---

## Repository Map

| Path | Responsibility |
|---|---|
| [`poly_rfq/fixed_point.py`](poly_rfq/fixed_point.py) | Exact `*_e6` integer math, 4 maker/taker amount modes, `0.90909` BUY cap, `0.05` taker fee, `0%` maker rebates, multiplicative `0/1/0.5/LFMP` settlement |
| [`poly_rfq/feeds/`](poly_rfq/feeds/) | Live Polymarket Combos Quoter WS (`rfq_ws.py` with `RequesterBotFilter`), CLOB Market WS (`clob_ws.py`), Combos/Gamma/Data REST (`catalog.py`), official 1m CLOB history + Gamma settlement ingestor (`history.py`), and non-executing probe taker (`taker_probe.py`) |
| [`poly_rfq/storage/`](poly_rfq/storage/) | Explicit PyArrow schemas (`schemas.py`, including `probe_quotes`), auth-redacting rotating JSONL spool (`spool.py`), and separate Zstd-3 Parquet compactor (`parquet_worker.py`) |
| [`poly_rfq/pricing/`](poly_rfq/pricing/) | Depth-weighted VWAP/microprice leg pricer (`leg_fair.py`), 3-layer causal correlation + Gaussian/Student-$t$ copula + implied $\hat{\rho}$ recovery + `RecurrentEventCorrelationTracker` (`correlation.py`), and pure `QuoteEngine` (`quoter.py`) |
| [`poly_rfq/risk/`](poly_rfq/risk/) | `$50k` Executed + Pending portfolio accounting (`portfolio.py`), multi-level + Monte Carlo `VaR99` limits (`limits.py`), and Collateral Return netting (`collateral_return.py`) |
| [`poly_rfq/execution/`](poly_rfq/execution/) | Exchange v3 EIP-712 + ERC-7739 signing & read-only `web3` preflight (`signing.py`), token buckets + 15%/1h Last Look guard + `RequesterBotFilter` (`rate_limit.py`), `PaperExecutor`, `LiveExecutor`, unified `bot.py` |
| [`poly_rfq/backtest/`](poly_rfq/backtest/) | Strictly causal discrete-event `ReplayEngine` (streaming low-RAM Parquet loader), empirical `RFQ_TRADE` & logistic fill models, `BacktestReport` + 3-way market benchmark + regional latency & correlation sweeps (`metrics.py`), synthetic generator |
| [`docs/RESEARCH_STRATEGY_SPEC.md`](docs/RESEARCH_STRATEGY_SPEC.md) | Quantitative research spec covering 4-surface scraping, anti-bot filtering, external 1s/bar historical archives, 3-way benchmarking, regional latency, and cross-category non-sports correlation roadmap |
| [`notebooks/`](notebooks/) | Interactive Plotly research notebooks (`00_data_overview_and_live_stats.ipynb`, `01_rfq_microstructure_eda.ipynb`, `02_pricing_and_correlation_analysis.ipynb`, `03_backtest_performance_and_risk.ipynb`, `04_historical_1m_settlement_calibration.ipynb`) |
| [`agent_docs/INDEX.md`](agent_docs/INDEX.md) | Curated AI-agent knowledge library covering exact venue endpoints, economics, infra learnings, and the Effectual Research method |

---

## Phase 2 Roadmap (Next Steps): OpticOdds (Sports) & Cross-Category Expansion (Non-Sports)

See [`docs/RESEARCH_STRATEGY_SPEC.md`](docs/RESEARCH_STRATEGY_SPEC.md) and [`agent_docs/library/opticodds_next_steps.md`](agent_docs/library/opticodds_next_steps.md) for the complete dual-track roadmap:

1. **Sports — OpticOdds Sharp Consensus & SGP Correlation (Outline Only):** Stream sharp reference books (Pinnacle, Circa, Bookmaker, OpticOdds Consensus) via SSE, strip vig via Power/Shin devigging through `FairProbProvider`, invert SGP implied correlations $\hat{\rho}^{\text{SGP}}_{ij}$, and gate in-play quotes on live game clock / `suspended` state (eliminating Footgun #6).
2. **Non-Sports & Cross-Category Greenfield Differentiation:** Sports already have mature external feeds, whereas our live probe quotes show competing MMs charge `2–7¢` spreads on geopolitics and mixed combos. Expand horizontally across crypto + macro + politics + geopolitics by: (a) plugging external 1s/bar-level historical orderbook archives + Gamma settlements directly into our normalized Parquet schemas, (b) estimating causal post-factum conditional correlations across recurrent events via `RecurrentEventCorrelationTracker`, and (c) adding audited semantic/LLM correlation discovery for novel non-sports pairs with conservative $\Delta\rho_{ij}$ uncertainty bounds.
