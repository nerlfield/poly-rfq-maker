# Research & Strategy Specification (`poly-rfq-maker`)

> Clean technical & quantitative research guide for Polymarket Combos RFQ data collection, anti-bot filtering, non-executing market-maker probing, three-way pricing benchmarking, regional latency evaluation, and horizontal cross-category correlation modeling.

---

## 1. Strategic Objective & Core Research Questions

Polymarket Combos lets requesters construct arbitrary 2–50 leg parlay instruments priced on demand via a 400 ms Request-for-Quote (RFQ) auction. Because multi-leg outcomes share latent risk factors — same-game sports mechanics, crypto strike ladders, macro/policy regimes, and thematic geopolitical linkages — naive odds multiplication ($\prod_i p_i$) systematically misprices correlated combos and exposes market makers to severe adverse selection.

This research program is organized around four concrete quantitative questions:

1. **How do competing Polymarket MMs price combos relative to naive odds multiplication ($\prod_i p_i$)?**
   Quantify exact price divergence across correlated (`same_event`, `shared_theme`) vs. uncorrelated (`cross_event_independent`) 2–4 leg combos across sports, crypto, politics, geopolitics, and mixed cross-category instruments.
2. **How do competing MMs beat simple multiplication, and how much of that gap does our 3-layer causal copula close?**
   Recover market-implied correlations ($\hat{\rho}_{\text{implied}}$) from competing MM quotes and confirmed `RFQ_TRADE` clearing fills, separate competitor spread from correlation lift, and benchmark Baseline vs. Improved Model vs. Live Market Quotes.
3. **What accounts for any remaining price gap vs. top live quotes — and what fill rate does our model imply?**
   Decompose `(our_quote - best_market_quote)` term-by-term into fair-value/correlation differences, correlation uncertainty, leg liquidity, adverse selection, base margin/lockup (with 0% maker rebates on Combos), and inventory skew/widening, alongside implied fill rates.
4. **How do deployment region latency and horizontal cross-category coverage change competitiveness and edge?**
   Parameterize end-to-end execution latency by cloud region (Local / London `eu-west-2` / US-East `us-east-1` / Tokyo `ap-northeast-1`) and extend correlation discovery horizontally beyond sports (where mature external odds feeds already exist) into crypto, macro/finance, politics, and geopolitics.

---

## 2. Immediate Data Scraping, Anti-Bot Hygiene & Strict Time Alignment

### 2.1 Four-Surface Market Data Capture

| Surface | Endpoint / Module | Purpose & Strategic Value |
|---|---|---|
| **1. Combos Quoter WS** | `wss://combos-rfq-gateway-quoter.polymarket.com/ws/rfq` (`poly_rfq/feeds/rfq_ws.py`) | Captures incoming `RFQ_REQUEST` flow and confirmed `RFQ_TRADE` venue clearing broadcasts. Subscribing to `RFQ_TRADE` immediately reveals the winning blended clearing price paired with point-in-time CLOB books **without** consuming the 15/min Requester API rate limit. |
| **2. CLOB Market WS & REST** | `wss://ws-subscriptions-clob.polymarket.com/ws/market` + `GET https://clob.polymarket.com/book` (`clob_ws.py`, `taker_probe.py`) | Tracks depth-weighted VWAP mids ($100 / $250), top-of-book microprices, spreads, depth, and real-time `market_resolved` frames for every underlying combo leg. |
| **3. Non-Executing Probe Taker** | `POST https://combos-rfq-gateway-requester-api.polymarket.com/v1/requester/rfq/requests` (`taker_probe.py`, `scripts/run_taker_probe.py`) | Periodically pings diverse 2–4 leg combos across sports/crypto/politics & correlated/uncorrelated structures strictly below the 15/min limit (default `<= 6/min`), **never** accepting/executing fills, to observe competing MM offered quotes (`probe_quotes`) even on combos that do not trade organically. |
| **4. Catalog & Settlements** | Combos Catalog (`/v1/rfq/combo-markets`) + Gamma API (`/markets/keyset`) (`catalog.py`) | Resolves leg metadata (`clobTokenIds`, `event_id`, `negRiskMarketID`, `sportsMarketType`, tags, `endDate`) and polls resolved legs to record exact multiplicative (`0` / `1` / `0.5` / `LFMP`) settlements. |

### 2.2 Anti-Bot Request Filtering (`RequesterBotFilter`)

Live capture on Polymarket's Combos Quoter WS reveals intense automated quote-preview polling: **~1.7% of unique `requestor_public_id` accounts averaging >5 requests/minute generate >70% of all RFQ volume** while exhibiting roughly **10× lower conversion to real `RFQ_TRADE` fills** than normal requesters.

To prevent spam bots from saturating pricing CPU, polluting raw/normalized Parquet storage, or adversarially probing our quotes:

- **Module:** `RequesterBotFilter` in `poly_rfq/execution/rate_limit.py`, wired directly into `CombosRFQListener` (`rfq_ws.py`), `scripts/run_listener.py`, and `poly_rfq/execution/bot.py`.
- **Rule:** Maintain a bounded sliding 60-second window per `requestor_public_id` (counting only unseen `rfq_id`s so dual-connection deduplication never double-penalizes legitimate requesters).
- **Exponential Ban up to 3 Days (72h):** If a requester exceeds **50 requests/minute** (chosen softer than 5/min so active human UI bettors adjusting multi-leg slips are never dropped alongside real trades), that request and all subsequent `RFQ_REQUEST` frames from that requester are rejected immediately with exponentially escalating cooldown:
  $$\text{ban\_duration}(k) = \min\!\big(259{,}200\text{ s},\; 300\text{ s} \times 2^{k-1}\big) \quad (5\text{m} \to 10\text{m} \to 20\text{m} \to \dots \to 72\text{h})$$
- **Zero Processing & Zero Logging:** Requests from banned requesters are dropped inside `CombosRFQListener` **before** `on_raw_message`, `on_rfq_request`, and `on_message` callbacks — neither raw frames nor normalized rows are written to disk. Confirmed `RFQ_TRADE` broadcasts remain preserved unconditionally as market-clearing benchmarks.
- **Persistence & Telemetry:** Ban and strike state persists atomically (`tmp -> os.replace()`) inside `<data_dir>/requester_bot_bans.json` across restarts; lightweight drop and active-ban counters are reported in listener/bot telemetry.

### 2.3 Non-Executing Probe Taker Safeguards

- **Non-Executing by Construction:** `poly_rfq/feeds/taker_probe.py` contains **zero** Exchange v3 order-signing code and **zero** `/accept` calls. Every probed RFQ expires harmlessly after the 5-second acceptance window.
- **Wallet `signature_type` Eligibility Guard:** Polymarket's Combos Requester API requires a **Proxy (`1`)**, **Safe (`2`)**, or **Deposit Wallet (`3`, POLY_1271)** and rejects EOA (`0`) wallets with `UNSUPPORTED_REQUESTER_SIGNATURE_TYPE`. The probe client checks eligibility before sending any HTTP request and fails/warns gracefully with actionable setup guidance if misconfigured.
- **Strict `< 15/min` Rate Compliance:** Hard-clamps probe throughput to `<= 14/min` (default `6/min`) with a rolling 60s window, minimum inter-request spacing, and exponential backoff on HTTP `429 RATE_LIMITED`.
- **Point-in-Time CLOB Alignment:** Fetches fresh L2 orderbooks for every leg right before each probe ping and logs exact `book_alignment_ms` and `ping_rtt_ms` alongside the competing MM's `mm_blended_price_e6` and our local `QuoteEngine` outputs in the normalized `probe_quotes` Parquet table.

### 2.4 Strict 3-Clock Time Alignment & Parameterized Regional Latency

Backtests become misleadingly optimistic if they peek at future leg prices or ignore network flight time, and misleadingly pessimistic if they fail to align orderbook updates with request timestamps.

- **Three Clocks Everywhere:** Every market record carries `exchange_ts_ms` (venue timestamp), `recv_ts_ns` (local UTC receive time), and `write_ts_ns` (spool write time). Causal replay (`ReplayEngine`) strictly orders events at identical timestamps (`SETTLEMENT < LEG_META < LEG_BOOK < RFQ_REQUEST < FILL_RESOLUTION < QUOTE_EXPIRY`) and is proven zero-lookahead (`0.0` pre-cut diff) under automated future-tampering tests.
- **Regional Deployment Latency Evaluation:** Polymarket's primary matching infrastructure runs in **AWS `eu-west-2` (London)**. `config/stress_scenarios.toml` and `run_regional_latency_sweep()` parameterize end-to-end latency across concrete deployment regions:
  - **Local / Co-located (`eu-west-2` AZ):** ~4 ms RTT, 2 ms p95 jitter, 12 ms eval+sign, 2 ms one-way book lag.
  - **London (`eu-west-2` Public / Cloudflare):** ~18 ms RTT, 12 ms p95 jitter, 15 ms eval+sign, 9 ms one-way book lag.
  - **US-East (`us-east-1` Virginia):** ~85 ms RTT, 25 ms p95 jitter, 15 ms eval+sign, 42.5 ms one-way book lag.
  - **Tokyo (`ap-northeast-1`):** ~235 ms RTT, 55 ms p95 jitter, 15 ms eval+sign, 117.5 ms one-way book lag.
  - **Tokyo Congested Peak:** ~315 ms RTT, 125 ms p95 jitter, 20 ms eval+sign, 157.5 ms one-way book lag.
  Each scenario quantifies exact p50/p95 response latency against the 400 ms quote competition deadline, deadline miss rate, stale-leg rejection rate, implied execution rate, and realized/MTM P&L impact.

---

## 3. External Historical Data Extensibility (Broad Coverage & Bar-Level Resolution)

Short live scraping windows capture hundreds of thousands of RFQs quickly, but only a small number of underlying events reach final settlement within a few hours. Reliable correlation calibration and P&L validation therefore require plugging in **external historical CLOB orderbook archives** paired with **Gamma API settlement outcomes**.

### 3.1 Horizontal Breadth Over Microsecond Density

For multi-leg correlation pricing, **breadth across markets, categories, and settled event cycles** is far more informative than sub-millisecond tick density:
- **1-second or bar-level snapshots** (e.g., 1s–300s synchronized bars) are fully sufficient to estimate causal logit-return co-movement (`CorrelationEstimator` Layer B), test structural priors (Layer A), and evaluate settlement calibration across hundreds of resolved events.
- **Event-Window Subsampling:** Rather than archiving idle multi-week history for every market, external loaders should subsample active windows around each event's trading lifecycle (e.g., pre-event liquidity build-up through resolution) and keep settled outcomes from Gamma.

### 3.2 Normalized Parquet Drop-In Contract

Any external historical dataset (public orderbook archives, internal market-data dumps, or bar-level CSV/Parquet exports) plugs directly into `ReplayEngine`, `run_backtest.py`, and Notebooks 01–03 via `ingest_external_bar_archive()` and the schema-tolerant `load_parquet_table()` / O(1)-RAM `count_parquet_rows()` helpers in `poly_rfq/storage/parquet_worker.py` (backed by the exact PyArrow schemas in `poly_rfq/storage/schemas.py`):

| Table (`<data_dir>/normalized/<table>/date=YYYY-MM-DD/*.parquet`) | Required Columns for Historical Backtesting |
|---|---|
| `leg_metadata` | `leg_position_id`, `leg_condition_id`, `outcome_side`, `event_id`, `neg_risk_market_id`, `category`, `subtype`, `entity`, `direction_sign`, `tags_json`, `end_ts_ms`, `recv_ts_ns` |
| `leg_snapshots` | `leg_position_id`, `best_bid`, `best_ask`, `vwap_mid_100`, `vwap_mid_250`, `microprice`, `bid_depth_100`, `ask_depth_100`, `spread`, `recv_ts_ns`, `trigger` (1s or bar-level resolution supported directly) |
| `settlements` | `condition_id`, `leg_position_ids_json`, `leg_outcomes_json`, `payout_yes`, `payout_no`, `settlement_mode` (`BINARY`/`PARTIAL_50_50`/`LFMP`), `resolved_at_ms`, `recv_ts_ns` |
| `rfq_requests` & `rfq_trades` | Real captured RFQ requests and clearing trades — or synthetically constructed combo evaluation grids paired with historical leg snapshots & settlements |
| `probe_quotes` | Competing MM offered quotes from `scripts/run_taker_probe.py` aligned with pre-ping CLOB leg books |

---

## 4. Three-Way Benchmarking & Competing-MM Gap Explanation

Every model iteration is judged inside a transparent **three-way benchmark** (`build_three_way_benchmark()` in `poly_rfq/backtest/metrics.py`):

1. **Baseline Model (Naive Odds Multiplication + Flat Margin):**
   $$P_{\text{naive}} = \prod_{i=1}^{k} p_i, \qquad Q_{\text{baseline}} = P_{\text{naive}} \pm m_{\text{flat}}$$
   Fast and simple, but systematically underprices positive correlation on BUY YES combos (getting picked off by sharp requesters) and overprices negative correlation (losing all fills).
2. **Market Benchmark (Competing MM Offered Quotes + Confirmed Clearing Prices):**
   Combines live `probe_quotes` (offered competing MM quotes across diverse correlated & uncorrelated combos) with confirmed `RFQ_TRADE` venue clearing prices.
   - On **uncorrelated** combos, competing MM prices anchor tightly near $\prod_i p_i + s_{\text{MM}}$, letting us calibrate the typical competing MM spread $s_{\text{MM}}$ empirically.
   - On **correlated** combos (e.g., same-game soccer `BTTS + Over 2.5`, NBA `ML + Spread`, crypto strike ladders), competing MM quotes diverge sharply (`±8¢` to `±15¢+`) from $\prod_i p_i$.
3. **Improved Model (3-Layer Empirical-Bayes Shrinkage Copula + Recurrent Empirical Priors):**
   - **Layer A (Structural Prior & Traps):** Hard rejection of duplicate-event traps and Neg-Risk mutually exclusive pairs ($P = 0$), domain-specific same-event priors, and non-sports cross-event thematic Jaccard priors.
   - **Layer B (Causal Logit-Return Empirical Correlation):** Online EWMA Pearson correlation on synchronized active bars strictly `< t_RFQ` with Kish effective sample size $n_{\text{eff}}$.
   - **Layer C (Empirical-Bayes Shrinkage & Uncertainty):** $\hat{\rho}_{ij} = w\hat{\rho}^{\text{emp}}_{ij} + (1 - w)\rho^{\text{prior}}_{ij}$, PSD projection, Gaussian / Student-$t$ copula evaluation, and volatility-scaled uncertainty widening $\Delta\rho_{ij}$.
   - **Recurrent-Event Post-Factum Conditional Correlation (`RecurrentEventCorrelationTracker`):** Strictly causal shrunk Pearson/Phi correlation $\hat{\rho}_\phi$ and conditional lift $P(B \mid A)/P(B)$ estimated from resolved historical instances of recurring market templates (`extract_recurrent_template()`), wired directly into `CorrelationEstimator.record_settlement()` across `ReplayEngine`, `PaperExecutor`, and `bot.py`.

### 4.1 Explaining How Competing MMs Beat Naive Multiplication — & Any Remaining Gap

For every benchmarked market quote, we compute and report:
- **MAE Reduction vs. Naive Baseline:** Fair-value MAE against live market prices (`naive_mae_cents` vs. `copula_fair_mae_cents`), stratified by `correlated` (`same_event`, `shared_theme`) vs. `uncorrelated` and market category.
- **Implied Correlation Recovery ($\hat{\rho}_{\text{implied}}$):** Inverting the Gaussian equicorrelation copula $P_{\text{Gaussian}}(\mathbf{p}; R(\rho)) = P_{\text{MM}}^{\text{net}}$ (both raw and net of empirically estimated uncorrelated MM spread $s_{\text{MM}}$) directly reveals the correlation competing MMs embed in their quotes — proving quantitatively that competing MMs price structural & empirical dependence rather than multiplying leg odds.
- **Implied Fill Rate:** Fraction of benchmarked combos where our Baseline vs. Improved Model quote beats or matches the live market quote (`our_ask <= market_ask` on BUY, `our_bid >= market_bid` on SELL).
- **Waterfall Gap Attribution:** Exact cent-level attribution of `(our_quote - best_market_quote)` across:
  1. Remaining fair-value / correlation model difference (`copula_fair - market_fair`) — primarily driven on sports by external sharp sportsbook SGP feeds (e.g., OpticOdds) vs. CLOB-only mids;
  2. Correlation parameter uncertainty charge ($\Delta\rho_{ij}$);
  3. Leg CLOB half-spread & staleness charge (higher when quoting off resting CLOB books rather than sharp external references);
  4. Adverse selection & jump protection charge;
  5. Base profit margin + collateral lockup charge (compensating for 0% Combos maker rebates);
  6. Inventory skew & utilization widening.

---

## 5. Horizontal Cross-Category Scope & Multi-Stage Research Roadmap

### Stage 1 — Active Polymarket Combos Benchmarking (Current)
- Focus initial live scraping (`run_listener.py`) and probe-taker pings (`run_taker_probe.py`) on active Polymarket Combos markets (currently sports-heavy) so every pricing change is measured directly against real `RFQ_TRADE` fills and competing MM `probe_quotes`.
- Enforce `RequesterBotFilter` to strip spam/preview noise and measure exact regional latency trade-offs.

### Stage 2 — Broad Settled Historical Backtesting & Calibration
- Ingest external historical CLOB orderbook archives (1s or bar-level resolution) + Gamma settlement events across broad multi-category market coverage.
- Validate out-of-sample realized P&L, block-bootstrap 95% CIs, max downswing/upswing, correlated `VaR99`, and sensitivity to correlation misspecification ($\pm 0.15, +0.30$) and fat-tail dependence (Student-$t$, $\nu = 5$).

### Stage 3 — Horizontal Cross-Category Differentiation (Beyond Sports)
- **Sports (`Phase 2 External Feed Outline`):** Mature sportsbook odds and bet-builder correlation feeds (e.g., **OpticOdds**, outlined in `agent_docs/library/opticodds_next_steps.md`, no live vendor code in v1) already commoditize single-game sports SGP pricing.
- **Cross-Category & Non-Sports Greenfield Edge:** True differentiation in multi-leg prediction markets lies in **cross-category and non-sports combos** — combining crypto, macro/finance, politics, and geopolitics (e.g., *BTC price ladder + S&P 500 direction + policy/election outcome*), where no sportsbook feed exists:
  1. **Recurrent-Event Post-Factum Conditional Correlation:** Build long historical settlement series of recurring market families (weekly/monthly crypto strikes, FOMC/CPI macro prints, recurring policy checkpoints) and feed strictly causal post-factum conditional probabilities $P(B \mid A)$ and shrunk Phi correlations (`RecurrentEventCorrelationTracker`) into the correlation prior layer.
  2. **Future Roadmap — Semantic & LLM-Assisted Correlation Discovery:** For novel, non-recurrent political or geopolitical event pairs (where neither sportsbook odds nor multi-cycle settlement histories exist), introduce an offline, human-audited semantic graph / LLM prior estimator that extracts structured causal linkages (shared actors, policy dependencies, mutual exclusions, sign of co-movement) with conservative uncertainty bounds $\Delta\rho_{ij}$ verified causally in historical replay before live deployment.
