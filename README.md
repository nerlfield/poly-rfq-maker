# poly-rfq-maker

Market-making research toolkit, causal Rust+Python backtester, and live paper-trading desk for **Polymarket Combos** (multi-leg Request-for-Quote parlays).

> **Interactive report:** view it live at **https://nerlfield.github.io/poly-rfq-maker/** (or open [`reports/poly_rfq_report.html`](reports/poly_rfq_report.html) locally — dark mode, 7 tabs, self-contained HTML with all charts, Mermaid diagrams, and interactive correlation widgets).

---

## What This Repo Does (TL;DR)

1. **Captures live Polymarket Combos flow (`145.5h` scraped):** records RFQ requests, venue trades, Gamma metadata, resolutions, and on-demand CLOB L2 books across `113.92M` RFQs, `75,788` trades (`$7.70M` notional), `46,123` settled combos, and `158,088` legs (`reports/live_eda_summary.json`).
2. **Prices correlated combos (`M7` latent-score physics):** models dependence instead of multiplying leg odds — causal 4D Dixon-Coles for soccer, BO3 map simulation for esports, bivariate Probit for NBA/NFL, plus exact subset/contradiction checks and binary YES/NO book mirroring.
3. **Runs bit-for-bit causal replay (`124.0h`, `170.0M` events):** a Rust replay engine (`rust_replay/`) paired with the exact Python pricing/risk ledger (`StrategyTracker`), verified with a SHA-256 future-tamper proof (`20.92M` pre-cut decisions) and `$1e-6` cash conservation.
4. **Runs a live paper desk (`scripts/run_paper_desk.py`):** quotes live RFQs against a `$50,000` paper bankroll with an HTTP monitoring panel (`:8787`), 30-minute markdown summaries, and hourly Parquet log compaction.

---

## Headline Results (`$50,000` Bankroll, Strict `<= 15s` Books, Zero Live Matches)

Verified `124.0h` causal replay (`Dec 9 15:14` → `Dec 14 19:15 UTC`, `170.0M` events, `0` stale-book leaks `> 15s`, `0` live-match leaks via causal Gamma `gameStartTime`):

| Strategy | Fills (Settled) | Volume (sh) | EV / sh | Realized P&L | Same-Game | Max DD | ROI | Sharpe / fill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M7 (baseline, no jump guard)** | 286 (175) | 48,594 | +1.88¢ | **-$2,242.60** | -$278.22 | -$2,677 | -4.49% | -0.08 |
| **M7, with 4¢ jump guard** | 215 (151) | 44,679 | +1.78¢ | **-$594.06** | -$201.41 | -$1,666 | -1.19% | -0.02 |
| Naive (independent, guarded) | 641 (498) | 79,801 | +2.48¢ | -$4,236.92 | -$2,220.49 | -$5,565 | -8.47% | -0.08 |
| Empirical copula | 607 (453) | 82,203 | +1.75¢ | -$3,782.51 | -$516.60 | -$4,632 | -7.57% | -0.07 |
| M7, no live guard *(ablation)* | 1,969 (1,676) | 259,422 | +2.06¢ | **+$3,111.08** | +$414.90 | -$5,795 | +6.22% | +0.02 |
| Naive, no guards *(ablation)* | 2,345 (2,022) | 281,925 | +2.25¢ | -$3,669.32 | -$3,116.40 | -$10,675 | -7.34% | -0.02 |

**Honest takeaways:**
- **M7 beats Naive by `+$1,994`** on pre-match flow (cutting same-game losses from `-$2,220` to `-$278`), and by **`+$6,780`** when live games are included (`+$3,111` vs. `-$3,669`).
- **Net pre-match P&L is still negative (`-$2,243`)**, and forensic attribution points directly to two leaks:
  1. **Final `25s–5 min` before kickoff:** `24` fills lost **`-$2,957`** (`z = -2.36σ`). All `151` fills `>= 5 min` before kickoff made **`+$714`**.
  2. **Fast `>= 4¢` leg jumps (3m window):** `27` fills lost **`-$1,610`** (`z = -3.03σ`). Turning on the `4¢` jump guard alone cut baseline loss to `-$594` (exact replay); combining `>= 5 min` cutoff + `4¢` jump yields `+$1,395` post-hoc (`+$554` expected edge, needs out-of-sample verification).
- **Even winning real Polymarket MMs lost `-$1,656`** on those exact `175` fills (their clearing price averaged `1.6¢` wider than M7, yet actual BUY win rate hit `44.4%` vs. `41.0%` market).

![M7 vs Naive Replay P&L](docs/figures/report_figs/desk_comparison.png)
![Where M7 Loses Money and Post-Fix Counterfactuals](docs/figures/report_figs/desk_loss_forensics.png)
![Capital Scaling and Saturation ($10k to $500k)](docs/figures/report_figs/fig_capital_saturation.png)

---

## Known Gaps & Next Steps

- **Full market-leg coverage:** expand CLOB WebSocket subscription capacity beyond the current 10k-token pool so active legs are not evicted.
- **Hot-path RFQ filtering & queue discipline:** drop high-rate bot pollers before the async queue backs up (backlog delayed `recv_ts_ns` and caused valid trader RFQs to look late).
- **Relocate paper/live host to London:** Polymarket's quote competition window is `400 ms`; running from Tokyo pushed `9.92%` of live paper decisions past deadline vs. `5.56%` counterfactual in London.
- **Close replay-vs-paper divergence:** reconcile reconnect gaps, catalog coverage, and pre-kickoff cutoffs (`5–60 min` + `4¢` jump guard) before considering any live capital.
- **More data & longer out-of-sample runs:** `175` pre-match settlements carry `±$2,313` (`1σ`) binomial noise at `$500` max ticket risk.

---

## Repository Structure (Current vs. Legacy)

### Current (Active Code & Artifacts)
```text
poly_rfq/
  pricing/
    physics.py              # M7 4D latent-score physics (Soccer DC-4D, Esports BO3, NBA/NFL Probit)
    leg_fair.py             # Per-leg fair prob & strict 15s book-age guard
  execution/
    paper_desk.py           # StrategyTracker (shared 1:1 by replay & live paper desk), $50k risk caps
    desk_ui.py              # Live HTTP monitoring panel (:8787)
  feeds/
    rfq_ws.py               # Combos Quoter WS + RequesterBotFilter
    clob_ws.py              # Sharded CLOB WS + exact YES/NO complement mirroring
    catalog.py              # Gamma catalog + causal gameStartTime kickoff parser + settlements
  storage/                  # 5-minute JSONL spool + Zstd-3 Parquet compactor
  backtest/
    desk_replay.py          # Python reference streaming replay (strict 15s + kickoff_times.json)
    desk_analysis.py        # Scenario orchestration, sweeps & SHA-256 tamper verification
    empirical_copula.py     # Historical empirical copula benchmark
    leg_resolutions.py      # Causal CLOB market_resolved settlement extractor
  fixed_point.py            # Exact 6-decimal *_e6 integer wire math
rust_replay/                # Rust streaming replay engine (bit-for-bit parity with desk_replay.py)
scripts/
  run_listener.py           # Live read-only RFQ + CLOB recorder -> JSONL spool
  run_storage_worker.py     # Separate OS process (nice 10) JSONL -> Zstd-3 Parquet compactor
  run_paper_desk.py         # Live paper-trading bot + :8787 UI + 30m reports + hourly compaction
  desk_status.py            # Terminal snapshot for the running paper desk
  backfill_kickoff_times.py # Backfills causal Gamma gameStartTime into data/live/kickoff_times.json
  run_desk_backtest_rust.py # Runs 2-core Rust replay + 18 sweeps + tamper proof + fill audit
  verify_desk_fills.py      # Independent fill, collateral, settlement & chronology auditor
  compute_live_eda.py       # Fast streaming EDA over full data/live/ -> reports/live_eda_summary.json
  build_html_report.py      # Builds standalone reports/poly_rfq_report.html
  desk_backtest_report.py   # Tab 6 Backtesting + Loss Forensics HTML renderer
  desk_backtest_charts.py   # Tab 6 Matplotlib chart builder
  verify_html_report.py     # Automated HTML report gate (de-slop, cross-tab parity, PNG integrity)
notebooks/
  day1_research_and_model.ipynb  # 5m sports archive EDA, combinatorics, model benchmarks (M7)
  day2_replay_and_risk.ipynb     # 124h verified replay, risk caps, sensitivity
reports/
  poly_rfq_report.html           # Main standalone 7-tab interactive report
  live_eda_summary.json          # 145.51h live EDA + Tokyo-vs-London + mirror audit JSON
  desk_backtest_summary.csv      # 124.0h verified replay scenario table
  desk_sweeps.json               # Base-edge and $10k-$500k capital saturation sweeps
docs/figures/report_figs/        # Current PNG charts embedded in poly_rfq_report.html
```

### Legacy / Outdated (Kept for History & Test Compatibility)
See [`AGENTS.md`](AGENTS.md) for the full current-vs-outdated file matrix. In short:
- **v1 Quoter / Synthetic Replay:** `poly_rfq/pricing/{correlation,quoter}.py`, `poly_rfq/risk/{limits,portfolio}.py`, `poly_rfq/backtest/{replay,fill_model,metrics}.py`, `poly_rfq/execution/{paper,bot}.py`, `scripts/{run_backtest,run_bot,generate_synthetic_data}.py`.
- **v1 Notebooks & Early Figures:** `notebooks/00_*.ipynb` through `notebooks/04_*.ipynb` and `docs/figures/00_*.png` through `04_*.png`.
- **v1 Planning Docs:** `docs/IMPLEMENTATION_SPEC.md` and `docs/RESEARCH_STRATEGY_SPEC.md` (early Dec 9 blueprints before M7 physics and Rust replay).
- **Live Signing Scaffold:** `poly_rfq/execution/live.py` (EIP-712 / ERC-7739 signing tested offline; never run with real capital).

---

## Quickstart

### 1. Install & Run Tests (No API Keys Needed)
```bash
pip install -e ".[dev]"
pytest -q
```

### 2. Verify the HTML Report Gate
```bash
python scripts/verify_html_report.py --json
```

### 3. Record Live Data & Run Paper Desk (Requires `.env` Polymarket L2 Credentials)
Copy `.env.example` to `.env`, then run each process independently:
```bash
# Terminal 1: Read-only RFQ + CLOB listener -> JSONL spool
python scripts/run_listener.py --config config/default.toml --env .env --data-dir data/live

# Terminal 2: Separate Zstd-3 Parquet compaction worker
python scripts/run_storage_worker.py --config config/default.toml --data-dir data/live

# Terminal 3: Live paper-trading desk + HTTP panel on http://127.0.0.1:8787
python scripts/run_paper_desk.py --config config/default.toml --env .env --data-dir data/paper_live --port 8787

# Terminal 4: Live CLI status check
python scripts/desk_status.py
```

### 4. Re-Run Fast Causal Replay & Rebuild Report (After Recording Data)
```bash
# Build Rust replay engine (requires Rust toolchain)
cd rust_replay && cargo build --release && cd ..

# Backfill causal match kickoffs from Gamma
python scripts/backfill_kickoff_times.py

# Run 2-core verified Rust replay + sweeps + SHA-256 tamper proof + fill audit
python scripts/run_desk_backtest_rust.py --split-workers

# Refresh live EDA JSON & rebuild standalone HTML report
python scripts/compute_live_eda.py
python scripts/build_html_report.py
python scripts/verify_html_report.py --json
```

---

## For AI Agents

Read [`AGENTS.md`](AGENTS.md) and [`agent_docs/INDEX.md`](agent_docs/INDEX.md) before editing code or running experiments. They document the exact active vs. outdated module boundary, Rust/Python parity rules, and Polymarket Combos protocol details.

## License

MIT — see [`LICENSE`](LICENSE).
