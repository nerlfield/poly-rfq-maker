# Agent Knowledge Library (`agent_docs/`)

Quick navigation for AI coding and research agents. Read [`../AGENTS.md`](../AGENTS.md) first for the full **Current vs. Outdated** module map.

## Navigation

### Active References (Current)

| File | Category | Read When... |
|---|---|---|
| [`../AGENTS.md`](../AGENTS.md) | Repo Map & Rules | Starting any task — lists active vs. legacy modules, Rust/Python parity rules, and verification gates |
| [`library/polymarket_combos_rfq_spec.md`](library/polymarket_combos_rfq_spec.md) | Venue Protocol | Working on RFQ WS, REST endpoints, Exchange v3 / ERC-7739 signing, Collateral Return, or Data API |
| [`library/polymarket_economics.md`](library/polymarket_economics.md) | Venue Economics | Pricing combos, modeling fees/rebates, collateral lockup, or `0`/`1`/`0.5`/`LFMP` settlement |
| [`library/infra_and_backtest_learnings.md`](library/infra_and_backtest_learnings.md) | Infra & Sim Rigor | Modifying listeners, Parquet workers, memory/disk guards, fill rules, or anti-lookahead proofs |
| [`library/opticodds_next_steps.md`](library/opticodds_next_steps.md) | External Feed Roadmap | Integrating external sportsbook fair probabilities or sharp devigging |
| [`skills/effectual-research/SKILL.md`](skills/effectual-research/SKILL.md) | Research Discipline | Running strategy research, pricing experiments, backtest forensics, or adversarial reviews |

### Legacy Blueprints (Historical Context Only — Superseded)

| File | Status |
|---|---|
| [`../docs/IMPLEMENTATION_SPEC.md`](../docs/IMPLEMENTATION_SPEC.md) | **Outdated (v1 blueprint)** — written before `M7` physics, `StrategyTracker`, Rust replay, strict `15s` staleness, and causal Gamma kickoff parsing |
| [`../docs/RESEARCH_STRATEGY_SPEC.md`](../docs/RESEARCH_STRATEGY_SPEC.md) | **Outdated (v1 research plan)** — superseded by `notebooks/day1_research_and_model.ipynb`, `notebooks/day2_replay_and_risk.ipynb`, and `reports/poly_rfq_report.html` |

## Skills Index
- **`effectual-research`** ([`skills/effectual-research/SKILL.md`](skills/effectual-research/SKILL.md)):
  - [`references/divergence.md`](skills/effectual-research/references/divergence.md) — perturbation questions & counterparty checks
  - [`references/attractors.md`](skills/effectual-research/references/attractors.md) — cognitive/modeling bias tripwires & counter-moves
  - [`references/evidence.md`](skills/effectual-research/references/evidence.md) — pre-registration, holdouts, selection correction, fidelity ladder
  - [`references/orchestration.md`](skills/effectual-research/references/orchestration.md) — subagent briefs, adversarial critics, resource discipline
  - [`assets/operating_manual.md`](skills/effectual-research/assets/operating_manual.md) — template for tracking intent, means, streams, ideas, and ledger

## Critical Venue & System Fast Facts
- **Combos Quoter WS:** `wss://combos-rfq-gateway-quoter.polymarket.com/ws/rfq` (send `auth` within 30s; echo protocol-level `PING` payload `b"rfq"` every 30s; 2-min idle close; `RequesterBotFilter` default drops `> 30 req/min` with `< 0.2%` causal trade conversion and exponential bans up to 72h).
- **CLOB Market WS:** `wss://ws-subscriptions-clob.polymarket.com/ws/market` (application-level text `"PING"` every 10s, 35s PONG watchdog; binary complements mirrored exactly via `NO_bid = 1 - YES_ask`, `NO_ask = 1 - YES_bid`; LRU shard eviction clears `self._books`).
- **Combos REST APIs:** `https://combos-rfq-api.polymarket.com` (`GET /v1/rfq/combo-markets`, `POST /v1/maker/quotes`, `/quotes/cancel`, `/confirmations`); Requester API `https://combos-rfq-gateway-requester-api.polymarket.com/v1/requester/rfq/requests` (`15/min` cap per `maker_address`; requires Proxy=1, Safe=2, or Deposit=3 — rejects EOA=0).
- **Timing Windows:** `400 ms` quote competition (`submission_deadline`), `5–10 s` requester acceptance (`expires_at`), `1 s` Last Look (`confirm_by`, penalty if decline rate `> 15%` over 1h).
- **Fees & Rebates:** Combos taker fee = `C * 0.05 * p * (1 - p)` regardless of leg category; maker fee = `0`; **Combos earn 0 maker weighted volume and 0 maker rebates**.
- **Wire Precision & Settlement:** All `*_e6` fields are 6-decimal fixed-point integer strings; BUY quote price capped at `0.90909`; YES payout = `prod(outcome_i)` (including `0.5` and `LFMP` legs), NO payout = `1 - YES`; settles on **Exchange v3** (`0xe3333700cA9d93003F00f0F71f8515005F6c00Aa`), NOT CLOB v2.
- **Gamma Kickoff Caveat:** `endDate` is `+6h` after kickoff on esports and `+7d` on tennis; always use `gameStartTime` / `eventStartTime` / `events[0].startTime` (capped at `min(raw_start, endDate - 7d)` on tennis `+7d` markets for zero lookahead).
