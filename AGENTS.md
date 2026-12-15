# Agent Instructions (`poly-rfq-maker`)

Read this file and [`agent_docs/INDEX.md`](agent_docs/INDEX.md) before modifying code, running backtests, or editing the report.

---

## 1. Current vs. Outdated Map (Read First)

This repo evolved from an early v1 prototype (synthetic replay + EWMA copula) into the current `M7` physics + `StrategyTracker` + Rust causal replay + live paper desk stack. **Do not build new features on legacy v1 files.**

### Up to Date (Source of Truth)

| Area | Active Files | Role |
|---|---|---|
| **Fair-Value Model (`M7`)** | `poly_rfq/pricing/physics.py`, `poly_rfq/pricing/leg_fair.py`, `poly_rfq/backtest/empirical_copula.py` | 4D latent-score physics (Soccer Dixon-Coles, Esports BO3 sim, NBA/NFL Probit), exact subset/contradiction checks, strict `15s` book-age check, empirical copula benchmark |
| **Quoting, Risk & Paper Ledger** | `poly_rfq/execution/paper_desk.py` (`StrategyTracker`), `poly_rfq/config.py` (`configure_desk_pricing`) | Shared 1:1 across replay and live paper trading: `$50k` bankroll/portfolio cap, `$3k` match cap, `$1.5k` leg cap, `$500` single-trade cap, asymmetric `0.75c` CG / `1.50c` SG base edge, zero-live + `25s` TTL kickoff guard |
| **Live Feeds & Storage** | `poly_rfq/feeds/{rfq_ws,clob_ws,catalog}.py`, `poly_rfq/storage/`, `poly_rfq/fixed_point.py` | Combos Quoter WS + `RequesterBotFilter` (`30 req/min`, `<0.2%` conversion), sharded CLOB WS + exact YES/NO complement mirroring + LRU book eviction, Gamma causal `gameStartTime` kickoff parsing, 5m JSONL -> Zstd-3 Parquet compactor |
| **Causal Replay (Python & Rust)** | `poly_rfq/backtest/{desk_replay,desk_analysis,leg_resolutions}.py`, `rust_replay/`, `scripts/{physics_bridge,run_desk_backtest_rust,run_desk_backtest,run_desk_sweeps,verify_desk_fills,backfill_kickoff_times}.py` | Streaming replay over `data/live/` with strict `<= 15s` book age, `data/live/kickoff_times.json`, SHA-256 future-tamper proof, and `$1e-6` cash conservation |
| **Live Paper Desk & Ingestion** | `scripts/{run_listener,run_storage_worker,run_paper_desk,desk_status}.py`, `poly_rfq/execution/desk_ui.py` | Live read-only capture daemons and paper-trading desk (`:8787` UI, 30m reports, hourly Parquet compaction) |
| **EDA & HTML Report Pipeline** | `scripts/{compute_live_eda,build_html_report,desk_backtest_report,desk_backtest_charts,verify_html_report}.py`, `reports/{poly_rfq_report.html,live_eda_summary.json,desk_backtest_summary.csv,desk_sweeps.json}`, `docs/figures/report_figs/` | Full `145.51h` streaming EDA, 7-tab dark-mode HTML report, and automated de-slop / parity verifier |
| **Active Research Notebooks** | `notebooks/day1_research_and_model.ipynb`, `notebooks/day2_replay_and_risk.ipynb` | 5m sports archive modeling (`M7` vs. baselines) and 124h replay/risk analysis |
| **Venue Protocol Docs** | `agent_docs/library/{polymarket_combos_rfq_spec,polymarket_economics,infra_and_backtest_learnings,opticodds_next_steps}.md` | Still valid venue specifications (always verify against live API responses if behavior changes) |

### Outdated / Legacy (Kept for Compatibility & History — Do NOT Treat as Active)

| Outdated Files | Why Outdated |
|---|---|
| `poly_rfq/pricing/{correlation,quoter}.py`, `poly_rfq/risk/{limits,portfolio}.py`, `poly_rfq/backtest/{replay,fill_model,metrics}.py`, `poly_rfq/execution/{paper,bot}.py` | Early v1 3-layer EWMA copula & `QuoteEngine`/`RiskManager` stack; kept because older unit tests still cover them, superseded by `physics.py` + `paper_desk.py` + `desk_replay.py` |
| `scripts/{run_backtest,run_bot,generate_synthetic_data,ingest_polymarket_1m_history,run_taker_probe}.py` | v1 synthetic/1m CLI entrypoints; active pipeline uses `run_listener.py`, `run_paper_desk.py`, `run_desk_backtest_rust.py`, and `compute_live_eda.py` |
| `notebooks/00_*.ipynb` .. `notebooks/04_*.ipynb` & `docs/figures/00_*.png` .. `04_*.png` | Early Dec 9 exploration (50-minute capture, synthetic backtests, 1m calibration); superseded by `day1_research_and_model.ipynb`, `day2_replay_and_risk.ipynb`, and `reports/poly_rfq_report.html` |
| `docs/IMPLEMENTATION_SPEC.md`, `docs/RESEARCH_STRATEGY_SPEC.md` | Initial v1 architecture specs written before `M7` physics, Rust replay, strict `15s` staleness, and causal Gamma kickoff parsing |
| `poly_rfq/execution/live.py` | Live order-signing scaffold tested offline only; never deployed with real funds |

---

## 2. Hard Engineering Rules & Invariants

1. **Python ↔ Rust bit-for-bit parity is mandatory.** Any change to pricing, risk caps, book staleness, complement mirroring, bot filtering, or live guards MUST be applied identically in both Python (`poly_rfq/backtest/desk_replay.py`, `poly_rfq/execution/paper_desk.py`) and Rust (`rust_replay/src/{main,tracker,types,bot_filter}.rs`), compiled (`cargo build --release`), and parity-tested on a real `data/live` slice before running a full replay.
2. **Never mutate cached `ParsedLeg` objects.** `parse_leg_meta` uses `@lru_cache(maxsize=65536)` and `ParsedLeg` is frozen (`@dataclass(frozen=True, slots=True)`). Use `dataclasses.replace(...)` for any derived copy.
3. **Strict `15s` book freshness & zero live matches.**
   - `max_leg_stale_ms_default = 15_000.0` and `max_leg_stale_ms_live_sports = 15_000.0` (including `Soccer4DCalibrator.get_or_fit(..., max_stale_ms=15_000.0)`).
   - Gamma's `endDate` is `+6h` after kickoff on esports and `+7d` on tennis; always resolve causal kickoff from `gameStartTime` / `eventStartTime` / `events[0].startTime` (using `min(raw_start, endDate - 7d)` on tennis `+7d` schedules to avoid post-delay lookahead).
   - Reject any leg with `is_live=True`, any sports leg with unknown kickoff (`end_ts_ms <= 0`), or any sports leg kicking off within `quote_ttl_s = 25s`.
4. **Never trust single metrics or unverified scripts.** Audit raw Parquet/JSON data first, check worst fills and z-scores, and run:
   - `pytest -q` (full invariant suite)
   - `python scripts/verify_desk_fills.py reports/desk_backtest.json` (after any replay)
   - `python scripts/verify_html_report.py --json` (after any HTML report edit)
5. **Report hygiene (`reports/poly_rfq_report.html`).**
   - Human-first, scannable, visual-first, zero AI slop or hype.
   - No standalone first-person pronouns (`we`, `our`, `I`) and no internal/stale labels (`Day 1`, `Day 2`, `post-fix`, `pre-fix`).
   - Never silently drop existing plots or sections without explicit user approval.
6. **Public repo safety.** Never commit `.env`, `data/`, `notes.md`, `rust_replay/target/`, private keys, wallet addresses, raw credentials, or machine-specific paths (`/home/...`).
