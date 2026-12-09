"""Pre-resolution cross-combo Collateral Return netting analyzer and live HTTP/Relayer client.

Adheres strictly to polymarket_combos_rfq_spec.md Footguns #10 & #11:
- Top-level `starting_pusd`, `net_pusd_out`, `final_pusd` are decimal strings ("5.000000"),
  whereas nested `operations[].amount` and `position_summary.*[].amount` are 6-decimal
  integer strings ("1000000").
- If `truncated: true`, wait for Relayer `STATE_CONFIRMED`, then request a fresh plan and loop.
- EOA (`signature_type == 0`) is NOT supported for Collateral Return (Proxy/Safe/Deposit only).
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from poly_rfq.fixed_point import decimal_str_to_e6, e6_to_float, usd_decimal_to_e6
from poly_rfq.risk.portfolio import Portfolio

log = logging.getLogger(__name__)


@dataclass(slots=True)
class NettingOpportunity:
    kind: str  # "SAME_CONDITION_MERGE" | "COMPLEMENTARY_LEG_NETTING"
    condition_ids: tuple[str, ...]
    shares_matched: float
    releasable_pusd: float
    description: str


@dataclass(slots=True)
class CollateralReturnOperation:
    op_type: str
    amount_e6: int
    raw: dict[str, Any]


@dataclass(slots=True)
class CollateralReturnPlan:
    wallet: str
    starting_pusd_e6: int
    net_pusd_out_e6: int
    final_pusd_e6: int
    estimated_cost_e6: int
    truncated: bool
    operations: tuple[CollateralReturnOperation, ...]
    raw_plan: dict[str, Any]

    @property
    def net_pusd_out(self) -> float:
        return e6_to_float(self.net_pusd_out_e6)


def analyze_cross_combo_netting(portfolio: Portfolio) -> list[NettingOpportunity]:
    """Identify pre-resolution collateral release opportunities in a paper/backtest portfolio.

    Detects:
    1. Direct same-condition YES + NO merges (1 pUSD released per matched share pair).
    2. Cross-combo complementary leg pairs where two combos share k-1 legs and hold opposite
       outcomes on the remaining leg (same `leg_condition_id`, different `leg_position_id`):
       holding NO(A & B) + NO(not A & B) guarantees at least 1 share pays $1 regardless of A,
       releasing collateral pre-resolution via Polymarket's Router / Collateral Return engine.
    """
    opportunities: list[NettingOpportunity] = []

    # 1. Direct same-condition YES + NO pairs
    for cid, pos in portfolio.positions.items():
        matched = min(pos.yes_shares, pos.no_shares)
        if matched > 1e-6:
            opportunities.append(
                NettingOpportunity(
                    kind="SAME_CONDITION_MERGE",
                    condition_ids=(cid,),
                    shares_matched=matched,
                    releasable_pusd=matched * 1.0,
                    description=f"Direct YES+NO merge on {cid}: {matched:.2f} shares -> ${matched:.2f} pUSD",
                )
            )

    # 2. Cross-combo complementary NO+NO pairs sharing k-1 legs and opposite outcomes on 1 leg
    no_positions = [p for p in portfolio.positions.values() if p.no_shares > 1e-6 and p.legs_meta]
    n = len(no_positions)
    for i in range(n):
        for j in range(i + 1, n):
            pa = no_positions[i]
            pb = no_positions[j]
            if len(pa.legs_meta) != len(pb.legs_meta):
                continue
            set_a = set(pa.leg_position_ids)
            set_b = set(pb.leg_position_ids)
            diff_a = set_a - set_b
            diff_b = set_b - set_a
            if len(diff_a) != 1 or len(diff_b) != 1:
                continue
            pid_a = next(iter(diff_a))
            pid_b = next(iter(diff_b))
            meta_a = next((m for m in pa.legs_meta if m.leg_position_id == pid_a), None)
            meta_b = next((m for m in pb.legs_meta if m.leg_position_id == pid_b), None)
            if (
                meta_a is not None
                and meta_b is not None
                and meta_a.leg_condition_id
                and meta_a.leg_condition_id == meta_b.leg_condition_id
            ):
                matched = min(pa.no_shares, pb.no_shares)
                # NO(A & B) + NO(~A & B) = 1 + NO(B) -> guaranteed $1.00 pUSD release per matched share!
                opportunities.append(
                    NettingOpportunity(
                        kind="COMPLEMENTARY_LEG_NETTING",
                        condition_ids=(pa.condition_id, pb.condition_id),
                        shares_matched=matched,
                        releasable_pusd=matched * 1.0,
                        description=(
                            f"Complementary NO+NO netting ({pa.condition_id} + {pb.condition_id}) "
                            f"across opposite legs of {meta_a.leg_condition_id}: "
                            f"{matched:.2f} sh -> ${matched:.2f} pUSD releasable"
                        ),
                    )
                )
    return opportunities


def parse_collateral_return_plan(wallet: str, payload: dict[str, Any]) -> CollateralReturnPlan:
    """Parse `/v1/collateral-return/plan` handling mixed decimal-string vs *_e6 fields."""
    starting_e6 = usd_decimal_to_e6(payload.get("starting_pusd", "0"))
    net_out_e6 = usd_decimal_to_e6(payload.get("net_pusd_out", "0"))
    final_e6 = usd_decimal_to_e6(payload.get("final_pusd", "0"))
    est_cost_e6 = usd_decimal_to_e6(payload.get("estimated_cost", "0"))
    truncated = bool(payload.get("truncated", False))

    ops: list[CollateralReturnOperation] = []
    for op in payload.get("operations") or []:
        if not isinstance(op, dict):
            continue
        raw_amt = op.get("amount", "0")
        amt_e6 = (
            int(raw_amt)
            if isinstance(raw_amt, int) or (isinstance(raw_amt, str) and "." not in raw_amt)
            else decimal_str_to_e6(raw_amt)
        )
        ops.append(
            CollateralReturnOperation(
                op_type=str(op.get("type") or op.get("op") or "UNKNOWN"),
                amount_e6=amt_e6,
                raw=dict(op),
            )
        )

    return CollateralReturnPlan(
        wallet=wallet,
        starting_pusd_e6=starting_e6,
        net_pusd_out_e6=net_out_e6,
        final_pusd_e6=final_e6,
        estimated_cost_e6=est_cost_e6,
        truncated=truncated,
        operations=tuple(ops),
        raw_plan=dict(payload),
    )


class CollateralReturnClient:
    """Async client for Polymarket Collateral Return planning & Relayer submission."""

    def __init__(
        self,
        base_url: str = "https://combos-rfq-collateral-return.polymarket.com",
        *,
        relayer_api_key: str = "",
        relayer_api_key_address: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.relayer_api_key = relayer_api_key
        self.relayer_api_key_address = relayer_api_key_address
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(timeout=20.0)

    async def close(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    async def request_plan(
        self, wallet_address: str, signature_type: int = 3
    ) -> CollateralReturnPlan:
        if signature_type == 0:
            raise ValueError("EOA (signature_type=0) does not support Polymarket Collateral Return")
        resp = await self._client.post(
            f"{self.base_url}/v1/collateral-return/plan",
            json={"wallet": wallet_address},
        )
        resp.raise_for_status()
        return parse_collateral_return_plan(wallet_address, resp.json())

    async def submit_plan(self, submit_payload: dict[str, Any]) -> dict[str, Any]:
        headers: dict[str, str] = {}
        if self.relayer_api_key:
            headers["RELAYER_API_KEY"] = self.relayer_api_key
        if self.relayer_api_key_address:
            headers["RELAYER_API_KEY_ADDRESS"] = self.relayer_api_key_address
        resp = await self._client.post(
            f"{self.base_url}/v1/collateral-return/submit",
            json=submit_payload,
            headers=headers,
        )
        resp.raise_for_status()
        return dict(resp.json())

    async def execute_truncated_loop(
        self,
        wallet_address: str,
        *,
        signature_type: int,
        build_and_submit: Callable[[CollateralReturnPlan], Awaitable[str]],
        wait_confirmed: Callable[[str], Awaitable[bool]],
        min_net_pusd: float = 1.0,
        max_rounds: int = 5,
    ) -> list[CollateralReturnPlan]:
        """Execute Collateral Return rounds until `truncated == False` or no net pUSD remains."""
        completed: list[CollateralReturnPlan] = []
        for _ in range(max_rounds):
            plan = await self.request_plan(wallet_address, signature_type=signature_type)
            if plan.net_pusd_out < min_net_pusd or not plan.operations:
                break
            tx_id = await build_and_submit(plan)
            ok = await wait_confirmed(tx_id)
            completed.append(plan)
            if not ok or not plan.truncated:
                break
        return completed
