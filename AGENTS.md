# Agent Entry Point (`poly-rfq-maker`)

Read [`agent_docs/INDEX.md`](agent_docs/INDEX.md) before modifying code, running research, or changing pricing/execution logic.

## Core Principles
1. **Simple, readable Python — never simplistic modeling or execution.** Keep flat modules, plain dataclasses, explicit pure functions, and thorough edge-case coverage.
2. **Venue truth over assumptions.** Every Polymarket Combos endpoint, fixed-point field, fee rate, signing struct, and footgun is documented in [`agent_docs/library/polymarket_combos_rfq_spec.md`](agent_docs/library/polymarket_combos_rfq_spec.md) and [`agent_docs/library/polymarket_economics.md`](agent_docs/library/polymarket_economics.md).
3. **One decision engine everywhere.** Paper/live execution and historical backtesting must call the exact same pure pricing and risk functions.
4. **Prove invariants before trusting results.** Zero-lookahead future-tamper tests, cash conservation checks, and correlation stress sweeps are mandatory before reporting performance.
5. **Public showcase hygiene.** Never commit `.env`, private keys, wallet addresses, internal hostnames, or raw credentials.
