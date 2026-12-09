"""Exact 6-decimal fixed-point (*_e6) integer math and Polymarket Combos economic rules.

All venue math follows agent_docs/library/polymarket_economics.md strictly:
- SCALE = 1_000_000 (1.000000 pUSD or share)
- Requester BUY safety cap: price_e6 <= 909_090 (0.90909)
- Combos taker fee: C * 0.05 * p * (1 - p), rounded to 5 decimals, min 0.00001
- Maker fee: 0.0; Combos maker rebates & weighted volume: 0.0
- Multiplicative settlement: payout_YES = prod(outcome_i), payout_NO = 1 - payout_YES
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from typing import Literal

from poly_rfq.types import Direction, FundingSource, SettlementMode, SizeUnit

SCALE = 1_000_000
BUY_SAFETY_CAP_E6 = 909_090
MIN_BID_E6 = 1_000
COMBOS_TAKER_FEE_RATE = 0.05
MAKER_FEE_RATE = 0.0
MAKER_REBATE_RATE = 0.0
MIN_TAKER_FEE_USD = 0.00001


@dataclass(frozen=True, slots=True)
class MakerOrderAmounts:
    token_id: str
    maker_side: int  # 0 = BUY, 1 = SELL
    maker_amount: int  # 6-decimal integer
    taker_amount: int  # 6-decimal integer
    locked_collateral_e6: int  # positive if cash locked; negative if cash freed from inventory


def ceil_div(numerator: int, denominator: int) -> int:
    """Exact integer ceiling division for non-negative numerator and positive denominator."""
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    if numerator < 0:
        raise ValueError("numerator must be non-negative")
    return (numerator + denominator - 1) // denominator


def floor_div(numerator: int, denominator: int) -> int:
    """Exact integer floor division for non-negative numerator and positive denominator."""
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    if numerator < 0:
        raise ValueError("numerator must be non-negative")
    return numerator // denominator


def float_to_e6(
    value: float,
    rounding: Literal["nearest", "floor", "ceil"] = "nearest",
) -> int:
    """Convert float to 6-decimal integer without binary float rounding drift."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value for e6 conversion: {value}")
    dec = Decimal(str(value)) * Decimal(SCALE)
    if rounding == "floor":
        return int(dec.to_integral_value(rounding=ROUND_FLOOR))
    if rounding == "ceil":
        return int(dec.to_integral_value(rounding=ROUND_CEILING))
    return int(dec.to_integral_value(rounding=ROUND_HALF_UP))


def decimal_str_to_e6(value: str | int) -> int:
    """Parse either an integer *_e6 string (e.g. '1000000') or decimal USD string ('5.000000')."""
    if isinstance(value, int):
        return value
    s = str(value).strip()
    if "." not in s and "e" not in s.lower():
        return int(s)
    dec = Decimal(s) * Decimal(SCALE)
    return int(dec.to_integral_value(rounding=ROUND_HALF_UP))


def usd_decimal_to_e6(value: str | int | float) -> int:
    """Convert a pUSD decimal value (e.g. '5', '5.000000', 12.5) unconditionally into *_e6 int.

    Use this for fields that are ALWAYS decimal USD (such as Collateral Return top-level
    `starting_pusd`, `net_pusd_out`, `final_pusd`, `estimated_cost`) so an integer string
    like `"5"` is parsed as `5_000_000` (5 pUSD) rather than `5` micro-pUSD.
    """
    dec = Decimal(str(value).strip()) * Decimal(SCALE)
    return int(dec.to_integral_value(rounding=ROUND_HALF_UP))


def e6_to_float(value_e6: int) -> float:
    return value_e6 / SCALE


def e6_to_decimal_str(value_e6: int) -> str:
    sign = "-" if value_e6 < 0 else ""
    abs_v = abs(value_e6)
    whole, frac = divmod(abs_v, SCALE)
    return f"{sign}{whole}.{frac:06d}"


def validate_quote_price_e6(direction: Direction, price_e6: int) -> None:
    """Enforce Polymarket Combos price range & 0.90909 BUY safety ceiling."""
    if price_e6 <= 0 or price_e6 >= SCALE:
        raise ValueError(f"price_e6 must be strictly in (0, {SCALE}), got {price_e6}")
    if direction == "BUY" and price_e6 > BUY_SAFETY_CAP_E6:
        raise ValueError(
            f"QUOTED_PRICE_ABOVE_SAFETY_THRESHOLD: BUY price_e6={price_e6} > {BUY_SAFETY_CAP_E6}"
        )
    if direction == "SELL" and price_e6 < MIN_BID_E6:
        raise ValueError(f"SELL price_e6={price_e6} < minimum {MIN_BID_E6}")


def max_shares_e6_for_request(
    direction: Direction,
    size_unit: SizeUnit,
    requested_value_e6: int,
    price_e6: int,
) -> int:
    """Compute maximum full-request share count in *_e6 integer units.

    - Requester BUY (unit='notional'): floor(requested_notional_e6 * 1_000_000 / price_e6)
    - Requester SELL (unit='shares'): requested_value_e6
    """
    if requested_value_e6 <= 0:
        raise ValueError(f"requested_value_e6 must be positive, got {requested_value_e6}")
    validate_quote_price_e6(direction, price_e6)
    if size_unit == "notional":
        return floor_div(requested_value_e6 * SCALE, price_e6)
    if size_unit == "shares":
        return requested_value_e6
    raise ValueError(f"Unsupported size_unit: {size_unit!r}")


def compute_maker_order_amounts(
    direction: Direction,
    funding_source: FundingSource,
    price_e6: int,
    size_e6: int,
    yes_position_id: str,
    no_position_id: str,
) -> MakerOrderAmounts:
    """Compute exact Exchange v3 makerAmount & takerAmount for all 4 funding/direction modes.

    Follows polymarket_economics.md Section 2 table verbatim:
    - Collateral + BUY YES:  token=NO,  side=0 (BUY),  maker=ceil((1e6-p)*s/1e6), taker=s
    - Collateral + SELL YES: token=YES, side=0 (BUY),  maker=ceil(p*s/1e6),       taker=s
    - Inventory  + BUY YES:  token=YES, side=1 (SELL), maker=s,                   taker=floor(p*s/1e6)
    - Inventory  + SELL YES: token=NO,  side=1 (SELL), maker=s,                   taker=floor((1e6-p)*s/1e6)
    """
    validate_quote_price_e6(direction, price_e6)
    if size_e6 <= 0:
        raise ValueError(f"size_e6 must be positive, got {size_e6}")

    complement_e6 = SCALE - price_e6

    if funding_source == "collateral":
        if direction == "BUY":
            maker_amount = ceil_div(complement_e6 * size_e6, SCALE)
            return MakerOrderAmounts(
                token_id=no_position_id,
                maker_side=0,
                maker_amount=maker_amount,
                taker_amount=size_e6,
                locked_collateral_e6=maker_amount,
            )
        # direction == "SELL"
        maker_amount = ceil_div(price_e6 * size_e6, SCALE)
        return MakerOrderAmounts(
            token_id=yes_position_id,
            maker_side=0,
            maker_amount=maker_amount,
            taker_amount=size_e6,
            locked_collateral_e6=maker_amount,
        )

    if funding_source == "inventory":
        if direction == "BUY":
            taker_amount = floor_div(price_e6 * size_e6, SCALE)
            return MakerOrderAmounts(
                token_id=yes_position_id,
                maker_side=1,
                maker_amount=size_e6,
                taker_amount=taker_amount,
                locked_collateral_e6=-taker_amount,
            )
        # direction == "SELL"
        taker_amount = floor_div(complement_e6 * size_e6, SCALE)
        return MakerOrderAmounts(
            token_id=no_position_id,
            maker_side=1,
            maker_amount=size_e6,
            taker_amount=taker_amount,
            locked_collateral_e6=-taker_amount,
        )

    raise ValueError(f"Unsupported funding_source: {funding_source!r}")


def combos_taker_fee_usd(
    shares: float,
    price: float,
    fee_rate: float = COMBOS_TAKER_FEE_RATE,
) -> float:
    """Polymarket Combos taker fee: C * 0.05 * p * (1 - p), rounded to 5 decimals (min 0.00001)."""
    if shares <= 0.0 or price <= 0.0 or price >= 1.0 or fee_rate <= 0.0:
        return 0.0
    if not (math.isfinite(shares) and math.isfinite(price) and math.isfinite(fee_rate)):
        raise ValueError("Non-finite inputs to combos_taker_fee_usd")
    raw = (
        Decimal(str(shares))
        * Decimal(str(fee_rate))
        * Decimal(str(price))
        * (Decimal("1") - Decimal(str(price)))
    )
    rounded = raw.quantize(Decimal("0.00001"), rounding=ROUND_HALF_UP)
    if rounded < Decimal("0.00001"):
        return 0.0
    return float(rounded)


def maker_fee_usd(shares: float, price: float) -> float:
    """Makers are never charged platform trading fees on Polymarket Combos."""
    _ = (shares, price)
    return 0.0


def maker_rebate_usd(shares: float, price: float) -> float:
    """Combos earn 0 maker weighted volume and 0% maker rebates."""
    _ = (shares, price)
    return 0.0


def multiplicative_settlement(
    leg_outcomes: Sequence[float],
) -> tuple[float, float, SettlementMode]:
    """Compute exact multiplicative Combo payout across k legs in [0, 1].

    Supports binary (0, 1), 50-50 split (0.5), and arbitrary LFMP in [0, 1].
    Returns (payout_yes, payout_no, settlement_mode).
    """
    if len(leg_outcomes) == 0:
        raise ValueError("leg_outcomes must not be empty")
    payout_yes = 1.0
    has_half = False
    has_lfmp = False
    for x in leg_outcomes:
        if not math.isfinite(x) or x < 0.0 or x > 1.0:
            raise ValueError(f"Leg outcome must be in [0, 1], got {x}")
        payout_yes *= x
        if abs(x) > 1e-12 and abs(x - 1.0) > 1e-12:
            if abs(x - 0.5) <= 1e-12:
                has_half = True
            else:
                has_lfmp = True
    payout_yes = min(1.0, max(0.0, payout_yes))
    payout_no = 1.0 - payout_yes
    if has_lfmp:
        mode: SettlementMode = "LFMP"
    elif has_half:
        mode = "PARTIAL_50_50"
    else:
        mode = "BINARY"
    return payout_yes, payout_no, mode


def maker_settlement_pnl_usd(
    direction: Direction,
    fill_price_e6: int,
    fill_size_e6: int,
    payout_yes: float,
) -> float:
    """Exact maker settlement P&L in USD.

    - Requester BUY YES => maker sold YES at q (holds NO): PnL = (q - payout_yes) * shares
    - Requester SELL YES => maker bought YES at q (holds YES): PnL = (payout_yes - q) * shares
    """
    q = e6_to_float(fill_price_e6)
    shares = e6_to_float(fill_size_e6)
    if direction == "BUY":
        return (q - payout_yes) * shares
    return (payout_yes - q) * shares
