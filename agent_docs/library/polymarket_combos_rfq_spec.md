# Polymarket Combos RFQ Protocol Specification (Reference)

> Distilled from Polymarket's official Combos documentation (`overview.md`, `market-makers.md`, `requesters.md`, `collateral-return.md`, `combos-rfq-openapi.yaml`, `asyncapi-rfq.json`). Polygon mainnet (`chainId: 137`; no public testnet/sandbox documented).

---

## 1. Endpoints & Authentication

### Production Surfaces

| Surface | Method / URL | Auth |
|---|---|---|
| Quoter WebSocket | `wss://combos-rfq-gateway-quoter.polymarket.com/ws/rfq` | WS `auth` frame (CLOB L2 creds + identity) |
| Combo Markets Catalog | `GET https://combos-rfq-api.polymarket.com/v1/rfq/combo-markets?limit=50&cursor=...&exclude=...` | Public (`limit <= 100`) |
| Maker Submit Quote | `POST https://combos-rfq-api.polymarket.com/v1/maker/quotes` | CLOB L2 REST headers |
| Maker Cancel Quote | `POST https://combos-rfq-api.polymarket.com/v1/maker/quotes/cancel` | CLOB L2 REST headers |
| Maker Last Look | `POST https://combos-rfq-api.polymarket.com/v1/maker/confirmations` | CLOB L2 REST headers |
| Gamma Leg Metadata | `GET https://gamma-api.polymarket.com/markets/keyset?closed=false&combo_status=enabled&limit=100` (or repeated `position_ids=...`) | Public |
| Collateral Return Plan | `POST https://combos-rfq-collateral-return.polymarket.com/v1/collateral-return/plan` | None (`{"wallet": "0x..."}`) |
| Collateral Return Submit | `POST https://combos-rfq-collateral-return.polymarket.com/v1/collateral-return/submit` | Relayer headers |
| Relayer Params / Submit / Status | `https://relayer-v2.polymarket.com/v1/account/transactions/params`, `/submit`, `/v1/account/transactions/<id>` | `RELAYER_API_KEY`, `RELAYER_API_KEY_ADDRESS` |
| Data API Positions & Activity | `GET https://data-api.polymarket.com/v2/positions/combos`, `/v2/activity/combos` | Public (by `user`) |

### Authentication Details
1. **Quoter WebSocket `auth` (must be first message within 30s):**
   ```json
   {
     "type": "auth",
     "auth": { "apiKey": "...", "secret": "...", "passphrase": "..." },
     "identity": { "signer_address": "0x...", "maker_address": "0x...", "signature_type": 0 }
   }
   ```
   Success returns `{"type": "auth", "success": true, "address": "0x...", "role": "maker"}`.
2. **CLOB L2 REST Auth Headers:** `POLY_ADDRESS`, `POLY_API_KEY`, `POLY_PASSPHRASE`, `POLY_TIMESTAMP` (Unix **seconds**), `POLY_SIGNATURE`:
   ```text
   POLY_SIGNATURE = base64url_padded(HMAC_SHA256(base64_decode(secret), timestamp + METHOD + PATH_NO_QUERY + EXACT_BODY))
   ```
3. **Wallet Signature Types (`signature_type`):**
   - `0` (`EOA`): `signer = maker = EOA`. Supports maker quoting; does **not** support Requester API or Collateral Return.
   - `1` (`POLY_PROXY`): `signer = account signer`, `maker = derived Proxy Wallet`. Supports all surfaces.
   - `2` (`GNOSIS_SAFE`): `signer = account signer`, `maker = derived Safe Wallet`. Supports all surfaces.
   - `3` (`POLY_1271` Deposit Wallet): `signer = maker = Deposit Wallet address`. Requires **ERC-7739 signature wrapping** for Exchange v3 orders. Supports all surfaces.

### Heartbeats, Pings & Reconnection
- **Server protocol-level PING** (WS control frame, NOT JSON) every **30s** with payload `b"rfq"`.
- Client MUST reply with WS `PONG` echoing `b"rfq"`. Gateway closes idle connections after **2 minutes** without an inbound message or pong.
- Terminal WS errors `UNAUTHORIZED_ROLE` and `ADDRESS_MISMATCH` close the socket; all other `RFQ_ERROR` frames reject only the referenced command.
- `RFQ_TRADE` broadcasts are **best-effort and may replay after reconnects** -> always deduplicate by `rfq_id`.

---

## 2. Lifecycle, Timing Windows & 13 WebSocket Messages

### State Machine & Windows
`CREATED -> COLLECTING_QUOTES (400 ms) -> AWAITING_REQUESTER_ACCEPTANCE (5–10 s) -> AWAITING_MAKER_CONFIRMATION (1 s Last Look, if enabled) -> EXECUTING -> FILLED` (or terminal `FAILED`, `EXPIRED`, `CANCELED`, `REJECTED`).

- **Quote Competition Window:** `400 ms` (`submission_deadline`, Unix ms). Skipping a request is normal and unpenalized (ideal for paper-trading listener!).
- **Draft Quotes / Revisions:** Not an on-wire RPC; every `RFQ_QUOTE` is a firm signed Exchange v3 order. Cancel via `RFQ_QUOTE_CANCEL` (or REST cancel). Paper/internal bots should track internal draft revisions separately before submission.
- **Partial Fills & Bundling:** Makers may quote any positive `size_e6 <= requested_shares`. The engine blends multiple makers into a `FillBundle` (`blended_price_e6`, `allocations[]`).
- **Last Look (`1 s`, `confirm_by` Unix ms):** Requires eligibility (~$2,500 volume + approval). Declining **> 15% of selected quotes over a rolling 1-hour window** may pause quoting for several minutes.
- **Execution Progress (`RFQ_EXECUTION_UPDATE`):** `MATCHED -> MINED / RETRYING -> CONFIRMED | FAILED` (terminal).

### All 13 Quoter WebSocket Message Types

| Message `type` | Direction | Critical Fields & Wire Traps |
|---|---|---|
| `auth` | C -> S | `auth.{apiKey,secret,passphrase}`, `identity.{signer_address,maker_address,signature_type}` |
| `auth` | S -> C | `success`, `address?`, `role?`, `error?` |
| `RFQ_REQUEST` | S -> C | `rfq_id`, `requestor_public_id`, `leg_position_ids[]`, `condition_id`, `yes_position_id`, `no_position_id`, `direction` (`BUY`\|`SELL`), `side` (`YES`), `requested_size.{unit,value_e6}`, `submission_deadline` (ms) |
| `RFQ_QUOTE` | C -> S | `rfq_id`, `price_e6`, `size_e6`, `signed_order`. **OMIT** `quote_id`, `signer_address`, `maker_address`, `signature_type` at top level on WS (REST **requires** all 4!) |
| `ACK_RFQ_QUOTE` | S -> C | `rfq_id`, `quote_id` (server-generated on WS) |
| `RFQ_QUOTE_CANCEL` | C -> S | `rfq_id`, `quote_id`, `signer_address`, `maker_address` (**include** addresses on WS, omit `signature_type`; REST requires `signature_type`) |
| `ACK_RFQ_QUOTE_CANCEL` | S -> C | `rfq_id`, `quote_id` (processed ack only — does NOT guarantee quote wasn't already selected!) |
| `RFQ_CONFIRMATION_REQUEST` | S -> C | `rfq_id`, `quote_id`, `leg_position_ids[]`, `condition_id`, `yes_position_id`, `no_position_id`, `direction`, `side`, `fill_size_e6`, `price_e6`, `confirm_by` (ms) |
| `RFQ_CONFIRMATION_RESPONSE` | C -> S | `rfq_id`, `quote_id`, `decision` (`CONFIRM`\|`DECLINE`). **OMIT** identity fields on WS (REST requires them!) |
| `ACK_RFQ_CONFIRMATION_RESPONSE` | S -> C | `rfq_id`, `quote_id`, `decision` |
| `RFQ_EXECUTION_UPDATE` | S -> C | `rfq_id`, `status` (`MATCHED`\|`MINED`\|`RETRYING`\|`CONFIRMED`\|`FAILED`), `tx_hash?` |
| `RFQ_TRADE` | S -> C | `rfq_id`, `requester_id`, `condition_id`, `leg_position_ids[]`, `direction`, `side`, `price_e6` (blended), `size_e6`, `executed_at` (ms). Deduplicate by `rfq_id` |
| `RFQ_ERROR` | S -> C | `request_type?`, `rfq_id?`, `quote_id?`, `code` (open string), `error` |

---

## 3. Contracts & Exchange v3 Signing (Polygon `chainId: 137`)

| Contract | Address |
|---|---|
| `pUSD` Collateral | `0xC011a7E12a19f7B1f670d46F03B03f3342E82DFB` |
| `ExchangeV3` | `0xe3333700cA9d93003F00f0F71f8515005F6c00Aa` |
| `Router` / Collateral Return | `0x12121212006e4CD160D18e3f00711DA5c3372600` |
| `PositionManager` (ERC-1155) | `0x006F54F7f9A22e0000CC2AB60031000000ae9fEF` |
| `AutoRedeemer` | `0xa1200000d0002264C9a1698e001292D00E1b00af` |
| `CombinatorialModule` | `0x30000034706c7d8e12009dab006be20000c031a8` |
| `DepositWalletFactory` | `0x00000000000Fb5C9ADea0298D729A0CB3823Cc07` |
| `ProxyWalletFactory` | `0xaB45c5A4B0c941a2F231C04C3f49182e1A254052` |
| `RelayHub` | `0xD216153c06E857cD7f72665E0aF1d7D82172F494` |

### Exchange v3 EIP-712 Struct
- **Domain:** `{ name: "Polymarket CTF Exchange", version: "3", chainId: 137, verifyingContract: ExchangeV3 }`.
- **Type:** `Order(uint256 salt,address maker,address signer,uint256 tokenId,uint256 makerAmount,uint256 takerAmount,uint8 side,uint8 signatureType,uint256 timestamp,bytes32 metadata,bytes32 builder)`
  - `side`: `0 = BUY`, `1 = SELL`; `timestamp`: Unix **seconds** string; `metadata`/`builder`: 32-byte zero hex default.
- **EOA / Proxy / Safe (`0, 1, 2`):** Sign `Order` directly -> 65-byte EVM signature.
- **Deposit Wallet (`3` / `POLY_1271`):** Sign `TypedDataSign` wrapper over `Order` with `maker = signer = depositWallet`, then **ERC-7739 wrap**: `concat(innerSig, appDomainSeparator, contentsHash, utf8(ORDER_TYPE), uint16_be(len(ORDER_TYPE)))`.

---

## 4. Documented Footguns & Operational Edge Cases

1. **Duplicate / 100%-correlated events:** Upstream feed issues can create duplicate markets with 100% true correlation — pricing must detect and reject/clamp.
2. **CLOB midpoint trap:** Raw orderbook touch midpoint is easily skewed in thin markets; prefer depth-weighted VWAP mid / external feeds.
3. **50-50 & LFMP leg settlement:** Multiplicative payout (`payout_YES = prod(outcome_i)`, `payout_NO = 1 - payout_YES`).
4. **Cross-combo leg concentration:** Bound aggregate exposure per underlying leg across *all* combos.
5. **Pending legs in live RFQs:** Markets with `comboStatus == "pending"` can appear in `RFQ_REQUEST` before becoming `"enabled"`; resolve off the 400 ms hot path.
6. **Sports home/away flips:** Assignments can flip after creation on venue changes/reschedules; verify against external feeds before quoting live sports.
7. **BUY safety cap (`0.90909`):** Rejects BUY quotes above `0.90909` (`QUOTED_PRICE_ABOVE_SAFETY_THRESHOLD`).
8. **Zero maker rebates on Combos:** See `polymarket_economics.md`.
9. **Mixed timestamp units:** WS/RFQ deadlines (`submission_deadline`, `confirm_by`, `executed_at`) are **Unix ms**; `ExchangeV3Order.timestamp`, `POLY_TIMESTAMP`, Data API `updated_after` are **Unix seconds**. Handle `submission_deadline` defensively as int or string.
10. **Mixed Collateral Return amount formats:** Top-level `starting_pusd`/`net_pusd_out`/`final_pusd` are decimal strings (`"5.000000"`), whereas nested `operations[].amount` & `position_summary.*[].amount` are 6-decimal integer strings (`"1000000"`).
11. **Truncated Collateral Return plans:** If `truncated: true`, wait for Relayer `STATE_CONFIRMED`, then request a fresh plan and loop.
12. **Off-loop pricing & signing:** Never run heavy pricing/signing/disk I/O inline on the WS coroutine; ping/pong and concurrent RFQs will stall.
13. **Data API sync quirks:** Default `/v2/positions/combos` hides open dust `< 0.001` shares; `status=REDEEMABLE` cannot combine with other statuses; `updated_after` is inclusive (upsert by `(combo_condition_id, combo_position_id)`); `activity` `condition` filter maxes at 20 IDs.
14. **Exact basis calculation:** Use `gross_entry_cost_usdc` (fee-inclusive) or `gross_entry_cost_usdc - entry_fees_usdc` (fee-exclusive) — do NOT sum separately rounded `entry_cost_usdc + entry_fees_usdc`.
15. **Paper-mode blind spots:** `RFQ_TRADE` broadcasts show only confirmed blended trades (no losing quotes, no rejected/expired RFQs, no per-maker allocations, and no live EIP-712/balance checks).
