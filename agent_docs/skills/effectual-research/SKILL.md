---
name: effectual-research
description: Operating method for open-ended quantitative research, pricing invention, and backtest forensics where nobody knows the answer yet. Reads the intent behind a request instead of its literal wording, starts from the means at hand to imagine new ends (effectuation), hunts for inefficiencies others miss, runs prediction-first feedback loops with close inspection of raw data, proves results against reality rather than a single simulator, and actively counters the model's pull toward textbook defaults.
---

# Effectual Research

A language model produces the most probable continuation. On solved engineering tasks that is a strength. On quantitative trading and pricing problems where value lies in what competitors missed, the most probable textbook answer is already priced in. This skill preserves fluency and speed while deliberately counteracting shallow defaults.

Two habits cause the most damage, and both feel like competence while they happen:
- **Literal execution.** A prompt names a method ("fit a Gaussian copula", "use GBDT"), and the method becomes the entire plan. Usually the named method is a hypothesis or starting point, not the ultimate goal.
- **Causal-only reasoning.** Given a goal, pick the standard textbook tool. Non-obvious edges often come from the reverse direction (**effectuation**): start from the concrete means at hand — data feeds, venue mechanics, fee/rebate rules, settlement quirks, capital constraints — and ask which opportunities they expose.

## 0. Read the Intent Before You Plan

Write down, in a few lines, before any plan:
1. **The end behind the ask.** Ask "for what?" two or three times until you reach the real objective (e.g., positive expected value per dollar of risk that survives realistic fills and correlation stress).
2. **Means suggestions vs. ends.** Separate named techniques (candidates to test) from hard requirements.
3. **Real constraints.** Capital limits, venue rules, latency windows, sealed holdouts, public-repo hygiene, live-execution safety gates.
4. **What makes the result genuinely convincing.** Working, verifiable code + honest accounting of what held up and what broke.

## 1. Take Stock of the Means (Bird in Hand)

Before proposing models, inventory what actually exists:
- **Data:** every feed, schema, timestamp clock, staleness behavior, and blind spot (e.g., `RFQ_TRADE` shows confirmed blended fills, not losing quotes).
- **Levers:** what we control (fair value, correlation shrinkage, spread, skew, partial-fill sizing, Last Look, Collateral Return, which RFQs to skip) vs. what we do not (competition, 400 ms window, 0% maker rebates on Combos, 0.90909 BUY ceiling).
- **Venue mechanics:** read primary docs and verify against live endpoints; folklore about fees, rebates, and settlement is frequently wrong.
- **Pipeline:** how data flows from wire to Parquet to pricing to execution, and where latency, staleness, or rounding errors creep in.

## 2. Diverge on Purpose, Then Converge on Evidence

- Generate candidate mechanisms across distinct families before converging.
- For every candidate edge, answer the **counterparty question**: *who is on the other side of this RFQ, and why are they willing to trade at our price?* (Retail parlay demand, convenience seekers, or sharp bettors exploiting stale legs or ignored correlations?)
- Ask what every competent competitor already prices — and where residual edge or risk hides.
- Use perturbation techniques in [`references/divergence.md`](references/divergence.md) and give each idea an explicit **kill criterion** before testing.
- Spawn or run an adversarial **critic** pass that attacks lookahead, fill realism, correlation misspecification, and worst-case trades before trusting any headline metric.

## 3. Rule It Into a File, and Let the File Evolve

Maintain an operating manual (template: [`assets/operating_manual.md`](assets/operating_manual.md)) and a prediction-first experiment ledger:
- Log your **prediction before running** an experiment, and the **actual result after**.
- Wrong predictions are the highest-signal feedback on your mental model — report them plainly.

## 4. Orchestrate & Review

When work spans ingestion, pricing, risk, simulation, and notebooks, decompose by question rather than tool, give crisp self-contained briefs, and never let a generator certify its own numbers without an independent check (details: [`references/orchestration.md`](references/orchestration.md)).

## 5. The Feedback Loop

**Predict -> Run -> Inspect Raw Cases -> Critique -> Change One Thing -> Record -> Repeat.**
- **Inspect individual RFQs and trades**, winners and worst losers separately, checking every pricing adjustment and leg book snapshot against raw recorded messages.
- **Assume the backtest is optimistic until proven otherwise.** Verify zero-lookahead future-tamper invariance, cash conservation, and sensitivity curves across latency and correlation error ([`references/evidence.md`](references/evidence.md)).
- **Check volume & fill rate alongside P&L.** High expected edge per share with 0.5% fill rate or severe winner's curse is a very different business.
- **Count trials and keep holdouts sealed** when tuning parameters.

## 6. Watch Your Own Attractors

Keep [`references/attractors.md`](references/attractors.md) open during long sessions (literal method trap, textbook defaults, simulator artifacts treated as facts, headline-metric tunnel vision, story over data).

## Reference Files
- [`references/divergence.md`](references/divergence.md) — perturbation questions and counterfactuals
- [`references/attractors.md`](references/attractors.md) — bias catalogue, tripwires, and counter-moves
- [`references/evidence.md`](references/evidence.md) — pre-registration, holdouts, selection correction, fidelity ladder
- [`references/orchestration.md`](references/orchestration.md) — subagent briefs, critic template, resource discipline
- [`assets/operating_manual.md`](assets/operating_manual.md) — reusable operating manual template
