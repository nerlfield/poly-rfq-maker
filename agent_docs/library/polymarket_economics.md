# Polymarket Economics: Combos RFQ vs. CLOB Markets

> Ground-truth economic rules verified from `docs.polymarket.com` (`trading/fees.md`, `programs/maker-rebates.md`, `trading/combos/market-makers.md`, `trading/combos/collateral-return.md`). Always re-verify fee parameters against live market metadata before live trading.

---

## 1. Fee Formula & Category Schedule

Polymarket computes taker fees at match time using:

```text
fee = C * feeRate * p * (1 - p)
```

where `C` = number of shares traded and `p` = share price in dollars `(0, 1)`.
- Fees are **symmetric around `p = 0.50`** (a trade at `0.30` pays the same USDC fee per share as `0.70`), rounded to 5 decimal places (minimum `0.00001` pUSD; smaller rounds to `0`).
- **Makers are never charged platform trading fees (`makerFeeRate = 0`).**

| Market Category | Taker `feeRate` | Peak Fee per 100 Shares (`p = 0.50`) | Maker Rebate Eligible? |
|---|---:|---:|:---:|
| **Combos (all legs, any category)** | **0.05** | **$1.25** | **NO (0% rebate, 0 weighted vol)** |
| Crypto — BTC 5m / 15m up/down | 0.05 | $1.25 | Yes (tiered) |
| Crypto — all other markets | 0.01 | $0.25 | Yes (tiered) |
| Sports (incl. NFL, NCAA, NBA, etc.) | 0.05 | $1.25 | Yes (tiered) |
| Finance / Tech / Politics (elections) / General | 0.05 | $1.25 | Yes (tiered) |
| Economics / Culture / Weather / Mentions / Other Politics | 0.01 | $0.25 | Yes (tiered) |
| Geopolitics | 0.00 | $0.00 | No |

### Critical Combos Fee Implications for Makers
1. **Category Override:** Every Combo incurs the `0.05` Combos taker fee regardless of underlying leg categories — even if every leg is a 0%-fee Geopolitics market or 0.01-fee Economics market.
2. **Zero Maker Rebates:** Unlike CLOB markets (where makers with `>= $200k` 30-day weighted volume `wV = C * p * (1 - p)` earn `3%` to `15%` of generated taker fees daily in pUSD), **Combos earn 0 maker weighted volume and 0 maker rebates**.
3. **Pure Pricing Economics:** 100% of a Combo maker's expected profit must come from **accurate joint fair value + disciplined spread/skew + avoiding adverse selection and correlation blowups + efficient capital recycling**. Rebates cannot bail out marginal quoting.
4. **Requester Fee Inclusion:** On requester `BUY` RFQs (`unit = "notional"`), `requested_size.value_e6` is the requester's total pUSD budget *including* taker fees.

---

## 2. Exact YES / NO Complement & Order Math (6-Decimal `*_e6`)

All prices on Polymarket Combos are quoted as **pUSD per YES Combo share** (`1.0 = 1,000,000`), and requesters currently only trade `side = "YES"`.

- **Full Request Share Count:**
  - Requester `BUY` (`unit = "notional"`): `max_shares_e6 = floor(requested_notional_e6 * 1_000_000 / price_e6)`
  - Requester `SELL` (`unit = "shares"`): `max_shares_e6 = requested_size_e6`

- **Maker Signed `ExchangeV3Order` Amounts (Exact Integer Rounding):**

| Funding Source | Requester Direction | Maker `tokenId` | Maker `side` | `makerAmount` (pays) | `takerAmount` (receives) | Collateral Locked |
|---|---|---|---|---|---|---|
| **Collateral** | `BUY` YES | `no_position_id` | `0` (BUY) | `ceil((1_000_000 - price_e6) * size_e6 / 1_000_000)` pUSD | `size_e6` NO shares | `(1 - p) * size` |
| **Collateral** | `SELL` YES | `yes_position_id` | `0` (BUY) | `ceil(price_e6 * size_e6 / 1_000_000)` pUSD | `size_e6` YES shares | `p * size` |
| **Inventory** | `BUY` YES | `yes_position_id` | `1` (SELL) | `size_e6` YES shares | `floor(price_e6 * size_e6 / 1_000_000)` pUSD | Frees cash! |
| **Inventory** | `SELL` YES | `no_position_id` | `1` (SELL) | `size_e6` NO shares | `floor((1_000_000 - price_e6) * size_e6 / 1_000_000)` pUSD | Frees cash! |

- **Hard Safety Cap:** Requester `BUY` quotes strictly require `0 < price <= 0.90909` (`price_e6 <= 909_090`).

---

## 3. Payoff & Settlement Mechanics (Including Non-Binary Legs)

A Combo bundles `2 <= k <= 50` mutually compatible outcome legs into one YES/NO pair:
- Let leg $i$ settle at $x_i \in [0, 1]$ (typically `0` or `1`, but under Polymarket rules/clarifications a leg may resolve at **`0.5`** for 50-50 splits or at its **Last Fair Market Price (LFMP)**).
- **YES Combo Payout:**
  $$\text{payout}_{\text{YES}} = \prod_{i=1}^{k} x_i$$
- **NO Combo Payout:**
  $$\text{payout}_{\text{NO}} = 1 - \prod_{i=1}^{k} x_i$$

**Maker P&L at Settlement (per share):**
- Maker sold YES at $q$ (holds NO costing $1 - q$): $\text{PnL} = \text{payout}_{\text{NO}} - (1 - q) = q - \prod x_i$.
- Maker bought YES at $q$ (holds YES costing $q$): $\text{PnL} = \prod x_i - q$.

**Tail-Risk Asymmetry (Why Sizing & Correlation Matter So Much):**
- Selling a 5-leg longshot Combo YES at `p = 0.05` earns at most `+$0.05/share` (95% of the time) while risking `-$0.95/share` (**19:1 payoff skew**!).
- If true joint probability is `0.10` instead of `0.05` because of ignored positive correlation, selling at `0.06` looks like `+1¢` expected edge under independence but has **true EV `-4¢/share`** and massive tail drawdowns!

---

## 4. Capital Efficiency & Collateral Return

For a `$50,000` capital maker, **collateral velocity** is a first-order driver of annualized return:
1. **Capital Lockup Cost:** Selling a `p = 0.15` YES combo locks `$0.85/share` of pUSD until the *latest* resolving leg settles (which for politics/geopolitics may be weeks or months away!). Pricing MUST include a time-to-expiry capital charge so long-dated low-margin RFQs don't starve high-turnover sports/near-expiry RFQs.
2. **Inventory Reuse:** Holding YES/NO Combo tokens allows quoting the opposite direction from inventory (`source="inventory"`), immediately unlocking pUSD instead of locking fresh collateral.
3. **Direct Split / Merge:** Matching YES + NO of the exact same `condition_id` merges back to `1 pUSD` via `Router.merge`.
4. **Cross-Combo Collateral Return (`combos-rfq-collateral-return.polymarket.com`):** Decomposes compatible combos across shared legs (e.g., `NO(A & B)` + `NO(not A & B)` releases common risk via 13 algebraic operations) and returns freed pUSD *before resolution* (Deposit, Safe, and Proxy wallets only; EOA unsupported).
5. **CLOB Cross-Hedging Nuance:** Single-leg CLOB hedging incurs CLOB taker fees (`0.05 * p * (1 - p)` on sports/elections) + crossing spread, AND hedging a multi-leg combo with linear single-leg positions creates **gamma / cross-term mismatch** unless rebalanced dynamically (static leg hedges do not replicate a product payoff!). Therefore, for a `$50k` RFQ maker, **portfolio-level diversification + inventory skew + Collateral Return** is far cleaner than naive leg-by-leg CLOB taker hedging.
