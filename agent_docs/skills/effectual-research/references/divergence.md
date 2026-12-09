# Leaving the Typical Answer: Perturbation Questions & Techniques

Use these when generating pricing, risk, or backtest hypotheses and whenever research stalls.

## Effectuation Principles (Sarasvathy)
- **Bird in hand — start from means:** List available feeds, venue rules, and capabilities, then ask what becomes possible (e.g., "`RFQ_TRADE` broadcasts give venue-wide clearing prices even in paper mode -> we can calibrate competitive fill curves and detect winner's curse without risking capital").
- **Affordable loss:** Prefer cheap, informative experiments with bounded downside over big bets on a single untested model.
- **Crazy quilt:** Whose constraints create an opening? (e.g., Retail combo takers pay for single-ticket convenience; competing makers may underprice cross-combo collateral lockup or fail to use Collateral Return).
- **Lemonade — surprises are information:** An unexpected drawdown, weird fill cluster, or large gap between Expected and Realized P&L is a pointer to an unmodeled mechanism (such as duplicate legs, stale books, or correlated event clusters), never mere "noise".
- **Pilot in the plane — control over prediction:** Focus first on controllable levers (which RFQs to reject, partial-fill sizing, correlation uncertainty buffers, Last Look rules, collateral velocity) rather than assuming you can out-forecast every leg outcome.

## The Counterparty Question
For every quoted RFQ: **who is on the other side, and why did they accept our price?**
- Retail convenience flow (willing to pay a spread for multi-leg execution)?
- A sharp trader who noticed a stale CLOB leg or ignored same-game correlation?
- If the only answer is "they're wrong," inspect the data harder — usually the adverse selection is on us.

## What Is Left After Everyone Does the Obvious?
Assume every competent maker multiplies leg mids and adds a flat spread. What fails?
- Correlated same-game or thematic combos (positive correlation kills naive YES sellers).
- Thin/stale leg books where touch mid is manipulated or outdated.
- Portfolio-level shared-leg concentration across dozens of distinct combos.
- Long-dated combos that tie up `$50k` collateral for weeks at low annualized yield.

## Inversion & Pre-Mortem
- What would guarantee blowing up `$50,000` in one weekend? (Selling 10 different 3-leg parlays all containing the same favorite or same correlated game without leg/event caps or correlation modeling.)
- Before running a backtest, write down the #1 reason the model could look falsely profitable — then write a test specifically designed to catch it.

## Constraint & Scale Flips
- What happens if we quote only `2-leg` vs `3–5+ leg` combos? Only near-expiry vs long-dated? Only partial fills vs full requested notional?
- What survives when latency jumps from `50 ms` to `350 ms`, or when true correlation is `+0.20` higher than estimated?

## Rules as Edges
Read the venue spec as a map of real economic forces: `0.05` Combos taker fee override, `0%` maker rebates, `0.90909` BUY safety cap, `50-50 / LFMP` multiplicative settlements, `15% / 1h` Last Look decline throttle, and pre-resolution Collateral Return netting.
