# Attractors: Cognitive & Modeling Tripwires

| Attractor | Tripwire (what you notice) | Counter-move |
|---|---|---|
| **Literal method** | The plan's first step blindly implements a named formula without checking venue physics. | Write the intent chain first; verify against primary venue rules and raw data. |
| **Textbook default** | Reaching for naive independence (`prod p_i`) or raw touch midpoints because they are standard. | Compare against depth-weighted VWAP, copula dependence, and actual clearing prices. |
| **Simulator artifact as fact** | A backtest shows huge Sharpe under a naive 100% fill assumption without checking who fills you. | Calibrate fill assumptions against `RFQ_TRADE` clearing prices; report Realized vs Expected P&L side by side. |
| **Hidden lookahead** | Empirical correlations, volatility, or market metadata accidentally peek across the RFQ timestamp. | Run automated zero-lookahead future-tamper tests (`t_cut` mutation must yield `0.0` pre-cut diff). |
| **Headline metric tunnel vision** | Reporting total P&L without checking fill rate, max downswing, capital lockup, or worst-case correlated tail risk. | Always show funnel rates, Expected vs Realized P&L, Max Downswing/Upswing, and VaR99 next to headline P&L. |
| **Always-on quoting** | Quoting every incoming RFQ regardless of leg staleness, correlation uncertainty, or concentration. | Treat selective rejection and partial-fill sizing as primary profit levers. |
| **Story over data** | Explaining a backtest win or loss with a clean narrative without inspecting the actual RFQs. | Inspect top-5 winning and worst-5 losing RFQs with full pricing waterfalls and leg outcomes. |
| **Few samples, many sweeps** | Tuning 20 spread/correlation knobs on one small dataset until backtest P&L looks pretty. | Count trials, keep chronological train/validation splits, and report sensitivity tables instead of single tuned points. |
| **Over-engineering abstractions** | Building deep class hierarchies, registries, or broker infrastructure for a clean Python quant repo. | Keep modules flat, functions pure, types simple dataclasses, and complexity strictly in the math and edge cases. |
| **Over-claiming live readiness** | Treating a clean paper backtest as proof of live profitability. | Label synthetic, recorded-replay, paper-live, and real-money results explicitly; never conflate rungs of the fidelity ladder. |

## Quick Self-Check Questions
- *Under which fill model, latency assumption, and correlation regime is this number true?*
- *If I mutate every record after `t_cut`, does anything before `t_cut` change by even `1e-12`?*
- *What happens to this portfolio if the single largest shared underlying leg resolves against us?*
