# Agent Knowledge Library (`agent_docs/`)

This folder is structured so AI coding and research agents can quickly locate authoritative venue rules, quantitative methodology, engineering constraints, and next-step roadmaps without re-discovering them from scratch.

## Quick Navigation

| File | Category | Read When... |
|---|---|---|
| [`../docs/IMPLEMENTATION_SPEC.md`](../docs/IMPLEMENTATION_SPEC.md) | Architecture Spec | Planning, implementing, or reviewing any module, schema, risk limit, backtest metric, or notebook |
| [`../docs/RESEARCH_STRATEGY_SPEC.md`](../docs/RESEARCH_STRATEGY_SPEC.md) | Research & Strategy Spec | Designing scraping/anti-bot filters, non-executing MM quote probes, three-way benchmarking, regional latency sweeps, external 1s/bar historical archives, or cross-category non-sports correlation models |
| [`library/polymarket_combos_rfq_spec.md`](library/polymarket_combos_rfq_spec.md) | Venue Protocol | Building/debugging the RFQ WebSocket listener, REST client, Exchange v3 / ERC-7739 signing, Collateral Return, or Data API sync |
| [`library/polymarket_economics.md`](library/polymarket_economics.md) | Venue Economics | Pricing combos, modeling fees/rebates, collateral lockup, 50-50/LFMP settlement, or capital efficiency |
| [`library/infra_and_backtest_learnings.md`](library/infra_and_backtest_learnings.md) | Engineering & Sim Rigor | Designing listeners, Parquet storage workers, memory/disk guards, fill models, or anti-lookahead verification tests |
| [`library/opticodds_next_steps.md`](library/opticodds_next_steps.md) | Phase 2 Roadmap | Designing the external fair-value interface or planning sharp sportsbook devigging & SGP correlation upgrades |
| [`skills/effectual-research/SKILL.md`](skills/effectual-research/SKILL.md) | Research Skill | Doing open-ended strategy research, pricing model iteration, backtest forensics, or reviewing hypotheses |

## Skills Index
- **`effectual-research`** ([`skills/effectual-research/SKILL.md`](skills/effectual-research/SKILL.md)):
  - [`references/divergence.md`](skills/effectual-research/references/divergence.md) — perturbation questions & counterparty checks
  - [`references/attractors.md`](skills/effectual-research/references/attractors.md) — cognitive/modeling bias tripwires & counter-moves
  - [`references/evidence.md`](skills/effectual-research/references/evidence.md) — pre-registration, holdouts, selection correction, fidelity ladder
  - [`references/orchestration.md`](skills/effectual-research/references/orchestration.md) — subagent briefs, adversarial critics, resource discipline
  - [`assets/operating_manual.md`](skills/effectual-research/assets/operating_manual.md) — template for tracking intent, means, streams, ideas, and ledger

## Critical Fast Facts (Always True)
- **Combos Quoter WS:** `wss://combos-rfq-gateway-quoter.polymarket.com/ws/rfq` (send `auth` within 30s; echo protocol-level `PING` payload `b"rfq"` every 30s; 2-min idle close; `RequesterBotFilter` drops >50 req/min bot spam with exponential bans up to 72h before raw/normalized logging).
- **Combos REST APIs:** `https://combos-rfq-api.polymarket.com` (`GET /v1/rfq/combo-markets`, `POST /v1/maker/quotes`, `/quotes/cancel`, `/confirmations`); Requester API `https://combos-rfq-gateway-requester-api.polymarket.com/v1/requester/rfq/requests` (15/min cap per `maker_address`; requires Proxy=1, Safe=2, or Deposit=3 — rejects EOA=0).
- **Windows:** `400 ms` quote competition (`submission_deadline`), `5–10 s` requester acceptance (`expires_at`), `1 s` Last Look (`confirm_by`, penalty if decline rate `> 15%` over 1h).
- **Fees & Rebates:** Combos taker fee = `C * 0.05 * p * (1 - p)` regardless of underlying leg categories; maker fee = `0`; **Combos earn 0 maker weighted volume and 0 maker rebates**.
- **Wire Precision & Ceilings:** All `*_e6` fields are 6-decimal fixed-point integer strings; BUY quote price capped at `0.90909`; YES payout = `prod(outcome_i)` (including `0.5` and `LFMP` legs), NO payout = `1 - YES`.
- **Settlement Exchange:** Combos settle on **Exchange v3** (`0xe3333700cA9d93003F00f0F71f8515005F6c00Aa`), NOT CLOB v2.
