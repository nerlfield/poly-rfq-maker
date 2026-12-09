# Implementation Specification: `poly-rfq-maker`

> **Status:** Draft Architecture & Implementation Spec (pre-implementation)  
> **Target Repo:** `nerlfield/poly-rfq-maker` (Public Showcase & Reference Template)  
> **Primary Language:** Python 3.11+ (clean, readable, low-abstraction, production-minded)  
> **Capital Assumption:** `$50,000` pUSD initial capital  
> **Reference Library:** See [`agent_docs/INDEX.md`](../agent_docs/INDEX.md) for the exact Polymarket Combos RFQ wire protocol, Polymarket fee/rebate economics, engineering & backtest lessons, the Effectual Research skill, and the OpticOdds roadmap.

---

## 1. Purpose, Design Ethos & Showcase Bar

`poly-rfq-maker` is a **public showcase and reference template** for quantitative market making on **Polymarket Combos (multi-leg Request-for-Quote markets)**. It demonstrates how a disciplined quant team builds, calibrates, backtests, and presents an RFQ market-making system end-to-end:

1. **Simple, readable Python — never simplistic modeling or execution.**  
   No enterprise abstraction layers, DI containers, message brokers (Kafka/Redis), ORMs, or deep inheritance hierarchies. Flat modules, plain `dataclasses`, explicit pure functions, integer `*_e6` fixed-point wire math where precision matters, and thorough edge-case coverage.
2. **Same decision engine in live/paper and replay.**  
   The backtester and the live/paper bot import and execute the exact same pure `QuoteEngine` and `RiskManager` functions. Zero research-to-production drift.
3. **Venue truth over folklore.**  
   Every endpoint, WebSocket message, fixed-point field, fee formula, settlement rule, and Exchange v3 / ERC-7739 signing nuance is anchored to Polymarket's official Combos documentation ([`agent_docs/library/polymarket_combos_rfq_spec.md`](../agent_docs/library/polymarket_combos_rfq_spec.md) and [`agent_docs/library/polymarket_economics.md`](../agent_docs/library/polymarket_economics.md)).
4. **Forensic backtest honesty.**  
   Borrows hard-won simulation and infrastructure rigor (see [`agent_docs/library/infra_and_backtest_learnings.md`](../agent_docs/library/infra_and_backtest_learnings.md)): strict causal future-tamper invariance tests, multi-clock timestamping (`exchange_ts_ms`, `recv_ts_ns`, `write_ts_ns`), calibrated fill assumptions (using real `RFQ_TRADE` clearing broadcasts rather than naive 100% fill assumptions), correlation misspecification sweeps, and expected-vs-realized P&L reconciliation.
5. **Works out of the box for any public reviewer.**  
   Includes a realistic **synthetic RFQ + leg-book + settlement generator** using the exact same Parquet schemas as live recorded data, so anyone cloning the repo can run the storage pipeline, backtester, invariant tests, and all Jupyter showcase notebooks locally without private API keys — and switch seamlessly to live Polymarket feeds with `.env` credentials.

---

## 2. Repository Structure

Flat, self-documenting layout where every directory has one clear responsibility:

```text
poly-rfq-maker/
├── README.md                          # Executive overview, architecture diagram, quickstart, headline results
├── AGENTS.md                          # Entry point for AI coding/research agents -> points to agent_docs/INDEX.md
├── pyproject.toml                     # Python 3.11+, deps, pytest/ruff config
├── .env.example                       # Documented env vars (never commit .env)
├── config/
│   ├── default.toml                   # Pricing, correlation, $50k risk limits, latency/fee/replay params
│   └── stress_scenarios.toml          # Correlation & latency sensitivity presets
├── docs/
│   └── IMPLEMENTATION_SPEC.md         # This specification
├── agent_docs/                        # Curated AI-agent knowledge library & skills
│   ├── INDEX.md                       # Fast navigation map for agents
│   ├── skills/
│   │   └── effectual-research/        # Operating method for hypothesis-driven quant research
│   └── library/
│       ├── polymarket_combos_rfq_spec.md
│       ├── polymarket_economics.md
│       ├── infra_and_backtest_learnings.md
│       └── opticodds_next_steps.md
├── poly_rfq/                          # Core Python package (flat, readable, zero bloat)
│   ├── __init__.py
│   ├── types.py                       # Plain dataclasses: RFQ, Leg, LegBook, QuoteDraft, QuoteDecision, Fill, Settlement
│   ├── config.py                      # Typed config loader from TOML
│   ├── fixed_point.py                 # Exact 6-decimal *_e6 int math, YES/NO makerAmount/takerAmount, fee formulas
│   ├── feeds/
│   │   ├── rfq_ws.py                  # Polymarket Combos Quoter WS listener (auth, b"rfq" ping/pong, reconnect, dedup)
│   │   ├── clob_ws.py                 # Polymarket CLOB Market WS listener for underlying leg L2 books & BBO
│   │   └── catalog.py                 # REST discovery: /v1/rfq/combo-markets, Gamma /markets/keyset, settlement poller
│   ├── storage/
│   │   ├── spool.py                   # Unbuffered crash-safe JSONL rotating spool writer (used by listener)
│   │   ├── parquet_worker.py          # Separate process: JSONL -> Zstd-3 Parquet (.tmp atomic rename), dedup, space guard
│   │   └── schemas.py                 # Explicit PyArrow schemas (raw + normalized tables)
│   ├── pricing/
│   │   ├── leg_fair.py                # Depth-weighted VWAP mid, microprice, staleness/spread/resolution-mode checks
│   │   ├── correlation.py             # Hierarchical structural + causal empirical logit-return correlation + Gaussian/t copula
│   │   └── quoter.py                  # Fair combo price, adjustment waterfall, sizing, human-readable explanation
│   ├── risk/
│   │   ├── portfolio.py               # $50k capital tracker, pending vs executed exposure, leg/event/factor attribution
│   │   ├── limits.py                  # Skew, widen, partial-fill sizing, hard reject gates, Monte Carlo VaR/CVaR
│   │   └── collateral_return.py       # Pre-resolution cross-combo netting tracker + live Collateral Return API client
│   ├── execution/
│   │   ├── signing.py                 # Exchange v3 EIP-712 + ERC-7739 Deposit Wallet signing & CLOB L2 HMAC headers
│   │   ├── rate_limit.py              # Local token-bucket limiter + Last Look rejection rate monitor (15%/1h guard)
│   │   ├── paper.py                   # Paper executor: draft revisions, cancellations, expirations, simulated/RFQ_TRADE fills
│   │   ├── live.py                    # Live executor: async off-loop WS/REST quoting (<400ms), Last Look (<1s), KILL file
│   │   └── bot.py                     # Main paper/live event loop wiring feeds -> QuoteEngine -> Executor -> telemetry
│   └── backtest/
│       ├── synthetic.py               # Ground-truth synthetic RFQ + correlated leg-book + resolution generator
│       ├── fill_model.py              # Empirical RFQ_TRADE clearing match + logistic competition + latency/Last-Look stress
│       ├── replay.py                  # Strictly causal discrete-event historical replay engine
│       └── metrics.py                 # Full reporting: funnel, rates, exp vs realized PnL, max upswing/downswing, breakdowns, corr sensitivity
├── scripts/
│   ├── run_listener.py                # Process 1: live WS + catalog listener -> JSONL spool
│   ├── run_storage_worker.py          # Process 2: separate Parquet compactor + disk-space guard
│   ├── run_bot.py                     # Process 3: paper or live quoting bot (--mode paper|live)
│   ├── generate_synthetic_data.py     # Builds reproducible synthetic Parquet dataset for local showcase & testing
│   └── run_backtest.py                # CLI backtest runner -> JSON/Markdown summary + plots
├── notebooks/
│   ├── 01_rfq_microstructure_eda.ipynb
│   ├── 02_pricing_and_correlation_analysis.ipynb
│   └── 03_backtest_performance_and_risk.ipynb
└── tests/
    ├── test_fixed_point_and_signing.py
    ├── test_correlation_and_pricing.py
    ├── test_risk_and_inventory.py
    ├── test_storage_and_recovery.py
    └── test_backtest_invariants.py    # Mandatory causal future-tamper, conservation, symmetry & ground-truth checks
```

---

## 3. Process Architecture & Infrastructure Discipline

Applying hard-won operational lessons from high-frequency prediction-market systems ([`agent_docs/library/infra_and_backtest_learnings.md`](../agent_docs/library/infra_and_backtest_learnings.md)):

```text
                  ┌──────────────────────────────────────┐
                  │  Polymarket Combos Quoter WS         │
                  │  Polymarket CLOB Market WS (legs)    │
                  │  Gamma / Combo Catalog REST          │
                  └──────────────────┬───────────────────┘
                                     │ (recv_ts_ns stamped immediately)
                                     ▼
                  ┌──────────────────────────────────────┐
                  │  Process 1: run_listener.py          │
                  │  - Non-blocking WS receive loops     │
                  │  - Bounded asyncio queues            │
                  │  - Unbuffered rotating JSONL spool   │
                  └──────────────────┬───────────────────┘
                                     │ data/_live/<stream>/*.jsonl
                   ┌─────────────────┴───────────────────┐
                   ▼                                     ▼
┌────────────────────────────────────┐   ┌───────────────────────────────────┐
│ Process 2: run_storage_worker.py   │   │ Process 3: run_bot.py             │
│ (separate OS process, nice 10)     │   │ (--mode paper | live)             │
│ - Watches closed 5m JSONL files    │   │ - Reads live WS feeds directly    │
│ - Dedup + schema normalize         │   │ - Off-loop pricing/signing <400ms │
│ - Zstd-3 Parquet (.tmp -> rename)  │   │ - Paper/Live executor + KILL file │
│ - Space guard (pause < MIN_FREE)   │   │ - Journals decisions to _live/    │
└──────────────────┬─────────────────┘   └───────────────────────────────────┘
                   │ data/raw/*.parquet & data/normalized/*.parquet
                   ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Offline Research & Replay: run_backtest.py + notebooks/*.ipynb             │
│ - Imports identical QuoteEngine + RiskManager                              │
│ - Strictly causal discrete-event replay + future-tamper tests              │
└────────────────────────────────────────────────────────────────────────────┘
```

### Non-Negotiable Infra Rules
1. **Zero blocking I/O on the hot WS/quoting loop**: Pricing, copula Monte Carlo, EIP-712 signing, and disk writes never stall the WebSocket ping/pong or message receiver. In Python `asyncio`, CPU-bound copula/signing work runs in a small bounded `ThreadPoolExecutor` / fast vectorized NumPy path (`< 2 ms` target, well inside the `400 ms` RFQ submission window), and disk persistence appends to an unbuffered rotating spool drained by the separate storage process.
2. **Three timestamps on every record**: `exchange_ts_ms` (venue timestamp, Unix ms), `recv_ts_ns` (host receive UTC ns), `write_ts_ns` (storage write UTC ns), plus `conn_id` and `session_id`.
3. **Defend against silent staleness & NaNs**: Track per-leg `last_update_ts_ns`, per-connection idle timeouts, and `math.isfinite()` guards on every parsed price/size so a dropped WS or corrupt frame never poisons pricing or correlation accumulators.
4. **Bounded memory**: Every in-memory cache (`seen_rfq_ids`, rolling leg return rings, active order/quote maps, closed market metadata) has explicit max capacity or TTL eviction so RSS stays flat over multi-day runs.
5. **Atomic Parquet publishing & crash recovery**: Write Parquet to `<name>.parquet.tmp` and `os.replace()` on completion; keep truncated crash-tail JSONL lines as `.partial` instead of crashing; verify free disk space before writing (`MIN_FREE_GIB`, never delete recorded data).
6. **Latency & health telemetry**: Print a compact periodic stats block every 15s (`rss_mb`, `ws_conns`, `rfq_in/s`, `quoted/s`, `eval_ms p50/p99/p99.9/max`, `deadline_slack_ms p10/p50`, `stale_legs`, `parquet_backlog`, `free_gib`).

---

## 4. Detailed Component Specifications

### Component 1: RFQ Listener & Storage (`poly_rfq/feeds/`, `poly_rfq/storage/`)

#### 1.1 Feeds & Protocol Handling
- **Combos Quoter WebSocket (`rfq_ws.py`)**:
  - URL: `wss://combos-rfq-gateway-quoter.polymarket.com/ws/rfq`.
  - Send `auth` message (CLOB L2 `apiKey`/`secret`/`passphrase` + `identity`) as the first frame within 30s; verify `success: true`.
  - Protocol-level WebSocket `PING` (every 30s, payload `b"rfq"`) -> echo `PONG` with payload `b"rfq"` (server disconnects after 2 min idle).
  - Handle all 13 documented message types (`auth`, `RFQ_REQUEST`, `RFQ_QUOTE`, `ACK_RFQ_QUOTE`, `RFQ_QUOTE_CANCEL`, `ACK_RFQ_QUOTE_CANCEL`, `RFQ_CONFIRMATION_REQUEST`, `RFQ_CONFIRMATION_RESPONSE`, `ACK_RFQ_CONFIRMATION_RESPONSE`, `RFQ_EXECUTION_UPDATE`, `RFQ_TRADE`, `RFQ_ERROR`).
  - Reconnection: exponential backoff `1s -> 30s` with jitter; optional dual connections (staggered) with first-copy-wins deduplication on `rfq_id`; immediate fatal exit on `UNAUTHORIZED_ROLE` / `ADDRESS_MISMATCH` / `ENOSPC`.
  - Defensive parsing: handle `submission_deadline` as either `int` or numeric `str`; treat `RFQ_ERROR.code` as an open string.
- **Underlying Leg Market Data (`clob_ws.py` + `catalog.py`)**:
  - Pre-index active combo-enabled markets via `GET https://combos-rfq-api.polymarket.com/v1/rfq/combo-markets` (paginated `cursor`) and `GET https://gamma-api.polymarket.com/markets/keyset?closed=false&combo_status=enabled`.
  - Dynamically resolve unknown or `"pending"` leg `position_ids` outside the 400 ms hot path via background Gamma lookup (`position_ids=...`), caching immediately for subsequent RFQs.
  - Subscribe to active leg token IDs on `wss://ws-subscriptions-clob.polymarket.com/ws/market` (application-level text `"PING"` every 10s; subscribe before first ping; handle `book`, `price_change`, `best_bid_ask`, `last_trade_price`, `tick_size_change`, `market_resolved`).
  - Settlement poller (`catalog.py`): periodically checks resolved underlying markets via Gamma and Data API (`/v2/positions/combos`) to capture exact leg payout (`0`, `1`, `0.5`, or `LFMP`) and compute multiplicative Combo settlement (`payout_YES = prod(outcome_i)`, `payout_NO = 1 - payout_YES`).

#### 1.2 Lifecycle Capture (Reconciling Spec & Wire Reality)
Polymarket's Combos wire protocol does not expose an on-wire "draft quote" RPC — every `RFQ_QUOTE` sent over WS is a live signed Exchange v3 order inside the 400 ms window. We explicitly capture **both** internal quote revisions and wire events in a unified normalized lifecycle model:

| Normalized Table | Key Fields | Captures |
|---|---|---|
| `raw_messages` | `recv_ts_ns`, `write_ts_ns`, `stream`, `conn_id`, `msg_type`, `rfq_id`, `payload_json` | 100% lossless raw wire frames from RFQ WS & CLOB WS |
| `rfq_requests` | `rfq_id`, `requestor_public_id`, `condition_id`, `yes_position_id`, `no_position_id`, `direction`, `side`, `size_unit`, `requested_value_e6`, `n_legs`, `submission_deadline_ms`, `recv_ts_ns` | Every incoming RFQ |
| `rfq_legs` | `rfq_id`, `leg_idx`, `leg_position_id`, `leg_condition_id`, `outcome_side`, `event_id`, `category`, `slug`, `title`, `tags`, `combo_status` | Normalized leg rows (2–50 legs per RFQ) |
| `quote_lifecycle` | `rfq_id`, `quote_id`, `revision`, `stage` (`DRAFT`, `REVISED`, `SUBMITTED`, `ACKED`, `CANCEL_SENT`, `CANCELED`, `EXPIRED`, `LAST_LOOK_REQ`, `CONFIRMED`, `DECLINED`, `TIMED_OUT`, `REJECTED_LOCAL`, `REJECTED_VENUE`), `fair_price`, `quoted_price_e6`, `size_e6`, `expected_edge_bps`, `reason`, `explanation_json`, `ts_ns` | Draft quote revisions (pre-send reprices or cancel-replace updates), local rejections, cancellations, expirations, Last Look decisions |
| `rfq_trades` | `rfq_id`, `requester_id`, `condition_id`, `direction`, `side`, `blended_price_e6`, `size_e6`, `executed_at_ms`, `recv_ts_ns` | Deduplicated venue-wide confirmed `RFQ_TRADE` broadcasts |
| `executions` | `rfq_id`, `quote_id`, `status` (`MATCHED`, `MINED`, `RETRYING`, `CONFIRMED`, `FAILED`), `fill_price_e6`, `fill_size_e6`, `tx_hash`, `mode` (`paper`/`live`), `ts_ns` | Bot's own execution lifecycle |
| `settlements` | `condition_id`, `rfq_id` (nullable), `leg_outcomes_json`, `payout_yes`, `payout_no`, `settlement_mode` (`BINARY`, `PARTIAL_50_50`, `LFMP`), `resolved_at_ms`, `recv_ts_ns` | Leg & combo settlements |
| `leg_snapshots` | `leg_position_id`, `best_bid`, `best_ask`, `vwap_mid_100`, `vwap_mid_250`, `microprice`, `bid_depth_100`, `ask_depth_100`, `spread`, `book_age_ms`, `recv_ts_ns` | Point-in-time leg book state at RFQ arrival & periodic bars for causal correlation estimation |

#### 1.3 Separate Parquet Compactor Process (`storage/parquet_worker.py`)
- Runs independently of the listener and bot (`python scripts/run_storage_worker.py`).
- Rotates JSONL files every `ROTATE_MINUTES` (default `5` min, UTC-aligned).
- Reads closed JSONLs in bounded PyArrow batches (`8,192` rows -> low steady RSS), deduplicates (by `rfq_id` for `rfq_trades`; semantic key for book/RFQ messages), writes Zstd level-3 Parquet to `data/<raw|normalized>/<table>/date=YYYY-MM-DD/part_HHMM.parquet.tmp`, atomically renames to `.parquet`, and deletes the processed JSONL only after rename succeeds.
- Checks free disk space every 30s (`MIN_FREE_GIB=5` default configurable); pauses new writes gracefully rather than corrupting files.

---

### Component 2: Pricing & Correlation Engine (`poly_rfq/pricing/`)

#### 2.1 Per-Leg Fair Probability (`leg_fair.py`)
For each leg $i \in \{1, \dots, k\}$ at decision time $t$:
1. **Book-Derived Fair Probability (Never raw touch midpoint alone)**:
   - Compute `$100` and `$250` depth-weighted **VWAP mid** (walking L2 bids/asks; falls back to microprice when book is thin) and **top-of-book microprice** $p_{\text{micro}} = \frac{b \cdot q_a + a \cdot q_b}{q_a + q_b}$.
   - Blend based on leg liquidity (`w_vwap` higher on liquid books, shrunk gently toward 0.50 when spread is wide or depth is thin).
   - Clamp strictly to $[\epsilon, 1 - \epsilon]$ ($\epsilon = 10^{-4}$) for numerical stability in probit/logit space.
2. **Leg Data Quality & Resolution-Mode Adjustments**:
   - Compute `book_age_ms = (now_ns - leg_book.recv_ts_ns) / 1e6`. If `book_age_ms > max_leg_stale_ms` (e.g., `15,000 ms` on live sports / `60,000 ms` on slow politics) or book is one-sided/non-finite -> flag `STALE_LEG` (either widen leg uncertainty charge or reject).
   - Estimate leg probability uncertainty $\sigma_{p_i}$ from half-spread, recent realized leg volatility, and quote staleness.
   - Support non-binary expected settlement adjustment when a market has material 50-50 / push / LFMP risk (`E[X_i] = p_win * 1.0 + p_half * 0.5`).
3. **External Oracle Extension Point**:
   - Clean `FairProbProvider` protocol allowing an optional external feed (e.g., **OpticOdds** consensus devigged fair odds) to override or Bayesian-blend with the Polymarket CLOB leg estimate.

#### 2.2 Dependence & Correlation Modeling (`correlation.py`)
Naive independence ($P_{\text{ind}} = \prod_{i=1}^k p_i$) fails badly on correlated legs (same-game sports, linked geopolitics/elections, crypto price ladders, or duplicate-event feed bugs).

1. **Joint Probability via Copula**:
   - Transform marginals $p_i$ to standard normal quantiles $z_i = \Phi^{-1}(p_i)$.
   - Given PSD correlation matrix $\Sigma \in \mathbb{R}^{k \times k}$ (enforced via Higham nearest-correlation projection / eigenvalue flooring $\lambda_{\min} \ge 10^{-6}$):
     $$P_{\text{fair}} = \Phi_k(z_1, \dots, z_k; \Sigma)$$
   - **Fast deterministic evaluation** (strictly `< 1–2 ms` per RFQ):
     - Partition legs into connected components of non-zero correlation (blocks). Independent blocks factorize exactly: $P = \prod_b P(\text{block } b)$.
     - Block size $m = 1$: exact $p_1$.
     - Block size $m = 2$: exact bivariate normal CDF (vectorized Gauss-Legendre quadrature over the correlation integral / `scipy.stats.multivariate_normal`, `< 0.1 ms`).
     - Block size $m \ge 3$: deterministic **Sobol Quasi-Monte Carlo** with antithetic variates (`N = 4096` fixed-seed draws via Cholesky factor $L$ of $\Sigma_b$, `< 0.5 ms`, standard error `< 0.0005`).
   - **Optional Student-$t$ Copula ($\nu$ degrees of freedom)** for tail-dependence stress testing and correlation sensitivity analysis in backtest (`nu = inf` recovers Gaussian copula; `nu = 4..8` captures extreme co-movement in tails).
   - **Hard Mathematical Guards**:
     - Mutually exclusive legs (same Neg-Risk event, different winning outcomes) -> $P_{\text{joint}} = 0$ (reject or detect `CONTRADICTORY_LEGS`).
     - Duplicate-event trap (Polymarket Footgun #1: $\hat{\rho}_{ij} \ge 0.98$ or high normalized title/condition similarity on same date) -> clamp $\rho = 1.0$ ($P = \min(p_i, p_j)$) and **hard-reject** by default with `DUPLICATE_OR_PERFECTLY_CORRELATED_LEGS`.
     - Assert Fréchet-Hoeffding bounds: $\max(0, \sum p_i - (k-1)) \le P_{\text{fair}} \le \min_i p_i$.

2. **How Correlations Are Estimated (Transparent, Strictly Causal 3-Layer Estimator)**:
   - **Layer A — Structural / Taxonomy Prior $\rho^{\text{prior}}_{ij}$**:
     - Same `condition_id` / duplicate fingerprint -> $+1.0$ (same outcome) or $-1.0$ (opposite outcome).
     - Same Neg-Risk mutually exclusive group -> exact structural exclusion.
     - Same `event_id` (same game / match / election race): configurable domain prior table keyed by `(category, market_subtype_i, market_subtype_j, same_entity_sign)` (e.g., Sports Moneyline + Spread same team $\rho = +0.75$; Moneyline + Game Total $\rho = +0.15$; Player Prop Over + Team Win $\rho = +0.35$; Crypto Strike A + Higher Strike B same expiry $\rho = +0.85$ / monotonic containment!).
     - Different events, shared thematic tags/entities (e.g., both tagged `middle-east` + `iran`, or both `btc` / `fed-rates`): Jaccard-weighted theme prior $\rho \in [0.10, 0.35]$.
     - Unrelated events & disjoint categories: $\rho^{\text{prior}} = 0.0$.
   - **Layer B — Empirical Co-Movement $\hat{\rho}^{\text{emp}}_{ij}$ (Strictly Causal `< t_RFQ`)**:
     - Computed online from synchronized rolling bars (e.g., 5-minute / 15-minute buckets over lookback window $W$) of logit-transformed leg VWAP mids: $r_i(\tau) = \operatorname{logit}(p_i(\tau)) - \operatorname{logit}(p_i(\tau - \Delta))$.
     - Uses only intervals where both legs had active (non-stale) quotes to avoid zero-return attenuation; exponentially weighted Pearson correlation with sample count $n_{\text{eff}}$ (effective Kish sample size).
   - **Layer C — Empirical-Bayes Shrinkage & Uncertainty $\Delta\rho_{ij}$**:
     $$\hat{\rho}_{ij} = w \cdot \hat{\rho}^{\text{emp}}_{ij} + (1 - w) \cdot \rho^{\text{prior}}_{ij}, \qquad w = \frac{n_{\text{eff}}}{n_{\text{eff}} + n_0}$$
     - Pairwise correlation uncertainty: $\Delta\rho_{ij} = \text{clip}\!\left(\frac{\sigma_{\text{prior}}}{\sqrt{1 + n_{\text{eff}}/n_0}}, \Delta\rho_{\min}, \Delta\rho_{\max}\right)$.
     - Evaluates conservative boundary probabilities $P_{\text{fair}}(\hat{\Sigma} + \Delta\Sigma)$ and $P_{\text{fair}}(\hat{\Sigma} - \Delta\Sigma)$ so the quoter automatically charges a larger **correlation-uncertainty buffer** when quoting unfamiliar same-event pairs and tightens as empirical data accumulates!

#### 2.3 Quote Pricing Waterfall, Sizing & Explanations (`quoter.py`)
All prices are expressed in **YES Combo share terms** (`p_yes in (0, 1)`), matching Polymarket's wire convention:
- When requester is **`BUY` YES**, the maker is **selling YES** (quoting an **ask** `q_ask >= p_fair`, funding NO at `1 - q_ask` or selling YES inventory).
- When requester is **`SELL` YES**, the maker is **buying YES** (quoting a **bid** `q_bid <= p_fair`, funding YES at `q_bid` or selling NO inventory).

Explicit adjustment breakdown (every term recorded in bps/cents and surfaced in `explanation`):

| # | Term | Sign (Maker Sell YES / Buy YES) | Mechanism |
|---|---|---|---|
| 0 | `independent_prob` | Reference | $\prod_i p_i$ (shown for transparency) |
| 1 | `correlation_adj` | Signed | $P_{\text{copula}}(\hat{\Sigma}) - \prod_i p_i$ |
| 2 | `corr_uncertainty_charge` | Widen (`+` / `-`) | $\max(0, \pm(P(\hat{\Sigma}_{\text{adv}}) - P(\hat{\Sigma})))$ scaled by `corr_uncertainty_mult` |
| 3 | `leg_liquidity_charge` | Widen (`+` / `-`) | Sum of sensitivity-weighted leg half-spreads + staleness penalty: $\sum_i \left|\frac{\partial P}{\partial p_i}\right| (\frac{1}{2} s_i + \lambda_{\text{stale}} \cdot \text{age}_i)$ |
| 4 | `adverse_selection_charge` | Widen (`+` / `-`) | Scales with combo size, same-event correlation magnitude, recent pre-RFQ leg jump (`|dp_i|` over last 60s), and notional size |
| 5 | `base_margin` | Widen (`+` / `-`) | Base profit target (e.g., `50–150 bps` of payout scaled by $\sqrt{p(1-p)}$, remembering **0% maker rebates** on Combos!) |
| 6 | `capital_lockup_charge` | Widen (`+` / `-`) | Annualized hurdle rate × collateral required × days to max leg expiry (discounted if Collateral Return netting applies) |
| 7 | `inventory_skew` | Signed | Shifts quote to discourage risk-increasing fills and attract risk-reducing fills (`gamma_risk * marginal_portfolio_risk`) |
| 8 | `inventory_widen` | Widen (`+` / `-`) | Convex widening as utilization approaches per-leg, per-event, or portfolio VaR cap |

- **Exact Venue Guards & Fixed-Point Conversion**:
  - Requester `BUY` (`notional`): enforce `q_ask <= 0.909090` (`QUOTED_PRICE_ABOVE_SAFETY_THRESHOLD`); compute max requested shares `floor(requested_notional_e6 * 1_000_000 / price_e6)`.
  - Requester `SELL` (`shares`): enforce `q_bid >= 0.001000`; requested shares = `requested_size.value_e6`.
  - Cap quoted `size_e6` by risk manager's allowed partial-fill size (`<= requested_shares`).
  - Compute `expected_edge_per_share = (q_ask - p_fair)` (for BUY RFQ) or `(p_fair - q_bid)` (for SELL RFQ), and `expected_edge_usd = expected_edge_per_share * size_shares`.
  - Emit concise human-readable `explanation` string, e.g.:  
    `"3-leg NBA+NFL combo | ind=0.182 + corr(+0.031, same-game ML+Spread rho=0.72) -> fair=0.213 | +0.011 corr_unc +0.008 leg_liq +0.006 adv_sel +0.012 margin +0.005 inv_skew (LAL_ML util 48%) -> ask=0.255 for 1,200 sh (exp edge +4.2c/sh, +$50.40)"`.

---

### Component 3: Inventory & Risk Management (`poly_rfq/risk/`) — `$50,000` Capital

#### 3.1 Portfolio State & Accounting (`portfolio.py`)
- Initial equity: **`$50,000.00` pUSD**.
- Tracks **two explicit books** simultaneously:
  1. **Executed Book**: confirmed fills (`combo_condition_id`, `side` YES/NO, `shares`, `entry_price`, `locked_collateral`, `legs[]`, `expected_expiry_ts`).
  2. **Pending Book**: active submitted quotes (awaiting selection/acceptance) + quotes in Last Look confirmation (`expires_at_ms`), reserving collateral at `pending_reserve_factor = 1.0` so burst RFQs cannot over-allocate cash or breach caps before fills settle. Pending reservations release deterministically on cancel ack, expiration, decline, or execution transition.
- **Exact Collateral Accounting**:
  - Maker sells YES (takes NO from collateral): locks `(1 - price) * shares` pUSD; max gain `price * shares`, max loss `(1 - price) * shares`.
  - Maker buys YES (takes YES from collateral): locks `price * shares` pUSD; max gain `(1 - price) * shares`, max loss `price * shares`.
  - Maker fills from existing YES/NO inventory: releases cash immediately instead of locking collateral!
  - Exact invariant verified on every state transition: `equity_mtm = free_pusd + mtm_value(executed_positions) + locked_pending_collateral`.

#### 3.2 Multi-Level Exposure & Correlated Portfolio Risk (`limits.py`)
Because different Combos share underlying legs and correlated events, tracking only per-combo exposure is fatally blind:

| Risk Dimension | Metric Tracked | Default Limit (`$50k` Capital) | Action as Utilization Grows |
|---|---|---|---|
| **Single Combo** | Max loss & net shares per `combo_condition_id` | `$2,500` (5%) | Skew -> Widen -> Partial-size -> Reject |
| **Underlying Market (Leg)** | Delta $\frac{\partial V}{\partial p_i}$ & worst-case single-leg binary shock across **all** combos containing leg $i$ | `$3,500` (7%) | Skew -> Widen -> Partial-size -> Reject |
| **Event / Game / Theme** | Correlated worst-case & event-group delta across all legs sharing `event_id` or strong factor cluster | `$5,000` (10%) | Skew -> Widen -> Partial-size -> Reject |
| **Total Portfolio Tail Risk** | Correlated **99% VaR / CVaR** from fast 5,000-draw Gaussian-copula binary portfolio simulation | VaR99 ≤ `$10,000` (20%) | Widen globally -> Partial-size -> Reject |
| **Free Collateral / Cash Buffer** | `free_pusd` after executed + pending locks | Keep ≥ `$5,000` (10%) free | Downsize `size_e6` -> Reject |
| **Concurrent Pending Quotes** | Count & total pending locked collateral | Max 15 pending / `$10,000` pending lock | Reject new non-risk-reducing RFQs |
| **Session Loss Stop** | Realized + MTM drawdown from session start | Halt at `-$2,500` (-5%) | Hard HALT + cancel open quotes |

- **Smooth Quote Adaptation Schedule** (utilization $u = \max_d (\text{exposure}_d / \text{limit}_d)$):
  - $u \in [0, 0.30)$: normal sizing, linear inventory skew only.
  - $u \in [0.30, 0.70)$: quadratic widening + steeper skew on risk-increasing side; keep tight/incentivized on risk-reducing side!
  - $u \in [0.70, 1.00)$: proportional **partial-fill size reduction** (`size_mult = (1 - u) / 0.30`) for risk-increasing quotes, while allowing full size on risk-reducing quotes.
  - $u \ge 1.00$ (or marginal VaR exceeds cap): **reject** risk-increasing quote (`RISK_LIMIT_BREACH:<dimension>`); still allow strictly risk-reducing quotes!
- **Collateral Return Integration (`collateral_return.py`)**:
  - Offline/paper: identifies compatible overlapping combos (e.g., same-leg YES/NO complements) and reports releasable collateral capital efficiency.
  - Live: client wrapper for `POST /v1/collateral-return/plan` -> inspect residuals & `estimated_cost` -> Relayer `submit` -> loop if `truncated: true`.

---

### Component 4: Paper / Live Execution Bot (`poly_rfq/execution/`)

- **Single CLI (`scripts/run_bot.py --mode paper|live --config config/default.toml`)**:
  - **Paper Mode (`paper.py`)**: Authenticates to live Quoter WS (or replays live spool) without sending signed `RFQ_QUOTE` frames. Records full draft quote revisions, local rejections, simulated cancellations (if leg fair value moves adversely during the acceptance window), simulated expirations, Last Look re-checks, and fills matched against live `RFQ_TRADE` broadcasts + settlement polling. Zero wallet risk, zero Last Look penalty risk!
  - **Live Mode (`live.py`, guarded behind explicit `--i-understand-live` flag + preflight checks)**:
    - Validates wallet approvals (`pUSD` & `PositionManager` on `ExchangeV3` and `Router`), checks balance, checks `KILL` file absence, checks one-writer lock.
    - Exact Exchange v3 EIP-712 signing (EOA/Proxy/Safe) + ERC-7739 `TypedDataSign` wrapper for Deposit Wallets (`signature_type=3`), tested against official Polymarket docs test vectors (`tests/test_fixed_point_and_signing.py`).
    - Submits `RFQ_QUOTE` over WS strictly **without** `quote_id`/`signer_address`/`maker_address`/`signature_type` (per `asyncapi-rfq.json`), tracks `ACK_RFQ_QUOTE`, and guards deadline (`abort if remaining < 40 ms`).
    - Handles `RFQ_CONFIRMATION_REQUEST` (Last Look `<1 s`) with a rolling 1-hour decline-rate monitor warning/tightening before hitting Polymarket's **15% / 1h throttle threshold**!
    - Tracks `RFQ_EXECUTION_UPDATE` (`MATCHED -> MINED/RETRYING -> CONFIRMED/FAILED`) and local token buckets (`429` / `MAKER_QUOTE_LIMITED` backoff).

---

### Component 5: Causal Historical Replay & Backtest (`poly_rfq/backtest/`)

#### 5.1 Replay Semantics & Anti-Lookahead Guarantees (`replay.py`)
- Event-driven timeline sorted strictly by `(ts_ns, event_priority)` where:
  `SETTLEMENT (0) < LEG_BOOK (1) < RFQ_REQUEST (2) < FILL_RESOLUTION (3) < QUOTE_EXPIRY (4)`.
- At every `RFQ_REQUEST` at timestamp $t$:
  - `LegFairEstimator` sees ONLY `leg_snapshots` with `recv_ts_ns <= t`.
  - `CorrelationEstimator` sees ONLY historical leg bars ending strictly `<= t` (plus static market metadata available at/before `t`).
  - `RiskManager` sees ONLY executed fills confirmed `<= t`, settlements finalized `<= t`, and active pending quotes created `<= t`.
- **Mandatory Automated Invariant Suite (`tests/test_backtest_invariants.py`)**:
  1. **Zero-Lookahead Future-Tamper Test**: Pick multiple cut timestamps `t_cut`; arbitrarily corrupt/randomize ALL leg books, RFQs, trades, and settlements strictly after `t_cut`; re-run full backtest -> assert **0.0 diff** on every pre-cut fair price, correlation matrix, quote price/size, inventory, and fill!
  2. **Capital Conservation Test**: At every event and at terminal settlement, `realized_pnl == final_cash - 50_000` (with zero open positions) to `$1e-6` precision.
  3. **Fréchet-Hoeffding & Monotonicity Tests**: `P_copula` strictly respects bounds, is monotonically non-decreasing in positive pairwise correlation $\rho$, and handles duplicate/contradictory legs safely.

#### 5.2 Calibrated Execution / Fill Models (`fill_model.py`)
To avoid the classic backtest trap of assuming every quote fills at face value, the backtest supports and compares:
1. **Empirical `RFQ_TRADE` Clearing Match (Primary on live-recorded & realistic synthetic datasets)**:
   - Checks `eval_latency_ms <= (submission_deadline_ms - recv_ts_ms)` (simulates missed 400 ms deadlines!).
   - If the historical RFQ executed (`RFQ_TRADE` exists at `p_mkt`, `q_mkt`), our quote fills iff our price beats or matches `p_mkt` (`our_ask <= p_mkt` on BUY RFQ; `our_bid >= p_mkt` on SELL RFQ), sized at `min(our_size, q_mkt)`.
   - Also flags **winner's curse** fills where our quote is far better than `p_mkt`, diagnosing whether we mispriced correlation or beat a wide market cleanly!
2. **Logistic Competition Curve (Parametric / Counterfactual)**:
   - Models competing makers' best quote as `p_comp = p_true_or_mkt + spread_comp + eps`, calibrated to observed `RFQ_TRADE` clearing spreads, plus requester abandonment/expiration rate during the 5–10s acceptance window.
3. **Last-Look & Latency Stress Modes**:
   - Sweep evaluation latency (`10 ms`, `100 ms`, `250 ms`, `380 ms`, `420 ms`) and optional Last Look filter (decline if leg fair value moves adversely by `> X bps` between quote submission and requester acceptance, tracking whether Last Look decline rate stays `< 15%`).

#### 5.3 Mandatory Backtest Metrics (`metrics.py`)
Every run outputs a structured `BacktestReport` (JSON + Markdown tables + Matplotlib/Plotly charts) containing:
1. **RFQ Funnel**: `received`, `quoted`, `rejected` (with breakdown by reject reason), `canceled`, `expired`, `executed`.
2. **Rates**: `quote_rate = quoted / received`, `exec_rate_of_quoted = executed / quoted`, `exec_rate_overall = executed / received`, `deadline_miss_rate`, `last_look_decline_rate`.
3. **P&L & Calibration**:
   - `expected_pnl_usd` (sum of `expected_edge_per_share * fill_shares` at execution time),
   - `realized_pnl_usd` (exact settlement payout minus cost, including 0/1/0.5/LFMP resolutions),
   - `realized_vs_expected_ratio` & residual `realized - expected` (with block-bootstrap 95% CI across time/event blocks!),
   - `return_on_50k_pct`, `return_on_avg_locked_capital_pct`, `sharpe_ratio` (daily/block).
4. **Excursion / Path Risk**:
   - **Maximum Downswing** (max peak-to-trough drawdown in USD and % of `$50k`, reported on both realized and mark-to-market equity curves),
   - **Maximum Upswing** (max trough-to-peak run-up in USD and %).
5. **Inventory & Correlated Exposure Over Time**:
   - Time series of locked collateral, free cash, gross/net combo notional, top-5 single-leg exposures, max event exposure, and portfolio correlated `VaR99` / `CVaR99` / `portfolio_std`.
6. **Stratified Breakdowns**:
   - By **market type / category** (`sports`, `politics`, `crypto`, `geopolitics`, `mixed_cross_category`),
   - By **combo size** (`2-leg`, `3-leg`, `4-leg`, `5+ legs`),
   - By **dependence class** (`same_event`, `shared_theme`, `cross_event_independent`),
   - By **direction** (`BUY` vs `SELL`).
7. **Correlation Sensitivity Analysis**:
   - Side-by-side table & plots replaying the exact same dataset under:
     - `Naive Independent (rho = 0)`
     - `Structural Prior Only`
     - `Shrinkage Copula (Default)`
     - `Correlation Shock: rho - 0.15`, `rho + 0.15`, `rho + 0.30`
     - `Student-t Fat-Tail Copula (df = 5)`
   - Quantifies exact P&L leakage, adverse-selection fill rate jump, and max-downswing blowup when dependence is ignored or underestimated!

---

## 5. Showcase Jupyter Notebooks (`notebooks/`)

Three clean, reproducible, narrative-driven notebooks (executed and verified cleanly via `nbconvert --execute` during CI/verification):
1. **`01_rfq_microstructure_eda.ipynb`**: RFQ arrival cadence, leg categories, combo size distribution, notional distribution, clearing spread vs leg-mid product, latency tail diagnostics (`p50/p99/p99.9/max`).
2. **`02_pricing_and_correlation_analysis.ipynb`**: Copula vs independent pricing error surfaces, duplicate-leg & mutually-exclusive traps, empirical logit-return correlation estimation vs shrinkage prior, step-by-step waterfall walkthrough of 5 concrete RFQs (winners & losers), and correlation sensitivity curves.
3. **`03_backtest_performance_and_risk.ipynb`**: Complete `$50k` historical replay report — funnel sankey/bars, expected vs realized P&L + bootstrap CIs, equity curve highlighting max upswing & max downswing, locked collateral & correlated VaR99 time series, category & combo-size heatmaps, inventory skew/reject behavior under stress, and simulated **OpticOdds** fair-value & SGP correlation uplift!

---

## 6. Next Steps: OpticOdds Integration Roadmap

Documented in detail in [`agent_docs/library/opticodds_next_steps.md`](../agent_docs/library/opticodds_next_steps.md) (no OpticOdds vendor code in `poly_rfq/feeds/`; external fair probabilities plug in via the generic `FairProbProvider` protocol in `poly_rfq/pricing/leg_fair.py`):
1. **Sharp Sportsbook Consensus & Devigging**: Ingest real-time multi-book odds (Pinnacle, Circa, Bookmaker, consensus) via OpticOdds SSE/REST, apply power/Shin devigging to obtain sharper true leg probabilities than illiquid Polymarket sports CLOB books.
2. **SGP / Bet-Builder Correlation Upgrade**: Use OpticOdds SGP joint pricing to back out implied same-game correlations $\rho^{\text{SGP}}_{ij}$, replacing rough structural priors for sports combos (moneyline + spread + total + player props).
3. **Live Score & Home/Away Verification**: Eliminate Polymarket Footgun #6 (home/away flips & stale in-play CLOB quotes) by gating quotes on live game clock / score freshness from OpticOdds.
4. **Quantified Uplift Evaluation**: Evaluate OpticOdds integration inside the exact same causal backtest framework (comparing CLOB-only vs OpticOdds-enhanced fair value on Brier/log-loss, adverse-selection rate, expected vs realized P&L, and max downswing — before paying for live API seats!).

---

## 7. Implementation Milestones & Verification Gates

| Milestone | Scope | Verification Gate |
|---|---|---|
| **M1 — Foundation & Synthetic Data** | `pyproject.toml`, `types.py`, `fixed_point.py`, `config.py`, `storage/`, `synthetic.py`, `agent_docs/` | Unit tests for `*_e6` rounding, YES/NO maker/taker amounts, `0.90909` ceiling, atomic Zstd Parquet round-trip & `.partial` crash recovery |
| **M2 — Feeds & Separate Storage Worker** | `rfq_ws.py`, `clob_ws.py`, `catalog.py`, `run_listener.py`, `run_storage_worker.py` | Mock WS server tests: auth, `b"rfq"` ping/pong, reconnect backoff, `RFQ_TRADE` dedup, pending-leg resolution, separate process Parquet compaction + disk guard |
| **M3 — Pricing & Correlation Engine** | `leg_fair.py`, `correlation.py`, `quoter.py` | Exact bivariate & Sobol copula accuracy tests, Fréchet bounds, duplicate/contradictory leg rejection, PSD projection, latency benchmark `< 2 ms` p99, waterfall explanation completeness |
| **M4 — $50k Inventory & Risk Manager** | `portfolio.py`, `limits.py`, `collateral_return.py` | Pending vs executed conservation tests, leg/event/VaR99 cap enforcement, smooth skew -> widen -> partial-fill -> reject transitions |
| **M5 — Causal Backtest & Invariants** | `fill_model.py`, `replay.py`, `metrics.py`, `run_backtest.py` | **Zero-lookahead future-tamper test (`0.0` pre-cut diff)**, terminal cash reconciliation (`$1e-6`), full required metrics + correlation sensitivity sweep |
| **M6 — Paper/Live Bot & Signing** | `signing.py`, `rate_limit.py`, `paper.py`, `live.py`, `bot.py`, `run_bot.py` | Exchange v3 EIP-712 + ERC-7739 signing vector tests, WS-vs-REST field-omission tests, paper-mode parity vs replay (`0.0` decision diff), Last Look 15% monitor |
| **M7 — Showcase Notebooks & Public Polish** | `notebooks/01..03`, `README.md`, `AGENTS.md`, secret/hygiene audit | All 3 notebooks execute end-to-end cleanly with charts; `pytest` 100% green; `ruff` clean; zero secrets or private paths anywhere in repo |
