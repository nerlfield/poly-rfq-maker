# Phase 2 Roadmap: Integrating OpticOdds for Sharper Fair Values & SGP Correlations

> How `poly-rfq-maker` cleanly evolves from Polymarket-CLOB-only leg pricing to institutional-grade sports & cross-market RFQ pricing via **OpticOdds**.

---

## 1. Why Polymarket CLOB Alone Leaves Edge on the Table (Especially in Sports Combos)

1. **Thin & Lagging Sports CLOB Books:** Many combo-enabled sports props, alternates, and pre-game/in-play lines on Polymarket have wide spreads (`2–8¢`) or stale resting orders. As Polymarket's own docs warn (Footgun #2), raw CLOB midpoints can lag sharp global liquidity by seconds or minutes.
2. **Hard-to-Estimate Same-Game Parlay (SGP) Correlations:** Empirical Polymarket leg price history is often too sparse or short-lived before tip-off to estimate pairwise correlations accurately for niche combinations (e.g., *Player Over 25.5 Points + Team Moneyline + Game Total Over*).
3. **In-Play & Operational Traps (Footgun #6):** Reschedules, home/away swaps, injuries, and rapid scoring events cause stale Polymarket quotes to get picked off violently by sharp bettors submitting RFQs.

---

## 2. What OpticOdds Provides & How It Plugs In

OpticOdds supplies real-time normalized odds across 200+ sportsbooks, sharp consensus lines, live game state/scores, and an algorithmic **SGP / Bet-Builder correlation engine** over REST, Server-Sent Events (SSE), and push queues.

Our architecture keeps `poly_rfq/feeds/` free of vendor-specific OpticOdds code in v1 and isolates any future external pricing behind the generic `FairProbProvider` protocol in `poly_rfq/pricing/leg_fair.py`:

```python
class ExternalPricingProvider(Protocol):
    def get_leg_fair(self, leg: LegMeta, now_ns: int) -> ExternalLegFair | None: ...
    def get_combo_joint_prob(self, legs: Sequence[LegMeta], now_ns: int) -> ExternalJointEstimate | None: ...
```

### Four Concrete Upgrades

#### Upgrade 1: Multi-Book Sharp Consensus & Power/Shin Devigging
- Ingest real-time odds for sharp reference books (e.g., **Pinnacle, Circa, Bookmaker, OpticOdds Consensus**) mapped to Polymarket legs.
- Remove sportsbook vig using **Power devig** (solve $\sum_j p_j^k = 1$ for $k$) or **Shin devig** (explicitly accounts for favorite-longshot bias — critical for extreme-probability parlay legs where multiplicative devigging distorts longshots!).
- **Bayesian Fusion with Polymarket CLOB:** Combine OpticOdds sharp fair probability $p_{\text{optic}}$ with Polymarket VWAP mid $p_{\text{clob}}$ weighted by inverse variance (book tightness, liquidity, freshness):
  $$p_{\text{fused}} = \frac{p_{\text{optic}}/\sigma_{\text{optic}}^2 + p_{\text{clob}}/\sigma_{\text{clob}}^2}{1/\sigma_{\text{optic}}^2 + 1/\sigma_{\text{clob}}^2}$$
  - When Polymarket CLOB diverges sharply from Pinnacle/OpticOdds Consensus by `> threshold`, automatically widen **adverse-selection charge** or skew toward the sharp price so toxic sharp requesters cannot pick off stale Polymarket legs!

#### Upgrade 2: Implied SGP Correlation Extraction
- For Same-Game Parlay legs on the same fixture, query or stream OpticOdds' Bet-Builder / SGP joint odds $P_{\text{SGP}}(A_1 \cap \dots \cap A_k)$ (devigged).
- Either use the devigged SGP joint probability directly as the anchor for the within-game block (factorizing across independent games!) OR invert the Gaussian copula to extract the market-implied correlation $\hat{\rho}^{\text{SGP}}_{ij}$ and feed it straight into `CorrelationEstimator` as a high-confidence prior (`n_eff_prior` high)!
- This directly replaces hand-crafted sports taxonomy priors while preserving full portfolio-level correlated VaR/CVaR accounting across *different* RFQs that share the same game or player.

#### Upgrade 3: Entity / Fixture Mapping & Home-Away Sanity Gate
- Maintain an offline + periodic mapping table (`data/mappings/poly_to_opticodds.parquet`) linking Polymarket `condition_id` / `leg_position_id` -> `(optic_fixture_id, market_type, selection_key, line_value, home_away_flag)`.
- **Pre-quote verification:** Cross-check team names, spread signs (`-3.5` vs `+3.5`), total lines (`O/U 224.5`), and home/away designation against OpticOdds fixture metadata to eliminate Polymarket Footgun #6.
- **In-play staleness & state gate:** Subscribe to OpticOdds live score/clock status; automatically widen or reject RFQs during scoring plays, timeouts, or suspended-market states (`status == "suspended"`).

#### Upgrade 4: Latency Budget Inside the 400 ms RFQ Window
- **Never call OpticOdds REST synchronously inside the 400 ms RFQ handler!**
- Run a dedicated async SSE / stream listener (`opticodds_ws` / `opticodds_sse`) updating an in-memory lock-free/dict cache of sharp devigged leg marginals and pre-computed fixture correlation matrices.
- At RFQ arrival, lookup is `O(1)` (`< 0.1 ms`), keeping total end-to-end quote evaluation `< 5 ms`.

---

## 3. Disciplined Evaluation Plan (Before Paying for Live Seats)

Follow the Effectual Research method (`agent_docs/skills/effectual-research/SKILL.md`):
1. **Record synchronized data** (Polymarket RFQ + CLOB books + OpticOdds trial/historical snapshot timestamps strictly aligned on UTC `recv_ts_ns`).
2. **Pre-register hypothesis:** Does OpticOdds fusion reduce per-leg Brier / log-loss against settlement AND improve `Realized / Expected P&L` ratio (fewer toxic fills) on sports combos under the exact same causal backtester?
3. **Ablate cleanly in `notebooks/03_backtest_performance_and_risk.ipynb`:**
   - Baseline: CLOB VWAP + Hierarchical Shrinkage Copula
   - + OpticOdds Devigged Leg Fair Only (isolates marginal accuracy uplift)
   - + OpticOdds SGP Correlation Only (isolates dependence accuracy uplift)
   - + OpticOdds In-Play Toxicity / Suspension Gate (isolates adverse-selection avoidance)
4. **Verify unit economics:** Measure incremental realized P&L per `$50k` capital vs. monthly OpticOdds API subscription cost to verify positive net ROI before scaling live.
