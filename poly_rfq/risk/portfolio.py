"""$50,000 pUSD portfolio state tracking Executed Book and Pending Book with exact conservation."""

from __future__ import annotations

import math
from collections.abc import Mapping

from poly_rfq.fixed_point import e6_to_float
from poly_rfq.types import Fill, PendingQuote, Position, Settlement


class Portfolio:
    """Exact cash, collateral, inventory, and MTM equity tracker for a Combos RFQ maker.

    Invariant verified on every transition:
        equity_mtm == free_pusd + pending_locked_usd + sum(pos.mtm_value_usd())
        equity_mtm == initial_capital_usd + realized_pnl_usd + unrealized_pnl_usd
    """

    def __init__(
        self, initial_capital_usd: float = 50_000.0, pending_reserve_factor: float = 1.0
    ) -> None:
        self.initial_capital_usd = float(initial_capital_usd)
        self.pending_reserve_factor = float(pending_reserve_factor)
        self.free_pusd: float = float(initial_capital_usd)
        self.realized_pnl_usd: float = 0.0
        self.positions: dict[str, Position] = {}
        self.pending: dict[str, PendingQuote] = {}
        self._reserved_yes_shares: dict[str, float] = {}
        self._reserved_no_shares: dict[str, float] = {}
        self.session_start_equity_usd: float = float(initial_capital_usd)
        self.n_fills: int = 0
        self.n_settlements: int = 0

    @property
    def pending_locked_usd(self) -> float:
        return sum(pq.reserved_collateral_usd for pq in self.pending.values())

    @property
    def executed_locked_cost_usd(self) -> float:
        return sum(pos.locked_cost_usd for pos in self.positions.values())

    @property
    def total_locked_collateral_usd(self) -> float:
        return self.executed_locked_cost_usd + self.pending_locked_usd

    @property
    def mtm_positions_value_usd(self) -> float:
        return sum(pos.mtm_value_usd() for pos in self.positions.values())

    @property
    def unrealized_pnl_usd(self) -> float:
        return self.mtm_positions_value_usd - self.executed_locked_cost_usd

    @property
    def equity_mtm_usd(self) -> float:
        return self.free_pusd + self.pending_locked_usd + self.mtm_positions_value_usd

    @property
    def session_pnl_mtm_usd(self) -> float:
        return self.equity_mtm_usd - self.session_start_equity_usd

    def available_inventory_yes(self, condition_id: str) -> float:
        pos = self.positions.get(condition_id)
        if pos is None:
            return 0.0
        return max(0.0, pos.yes_shares - self._reserved_yes_shares.get(condition_id, 0.0))

    def available_inventory_no(self, condition_id: str) -> float:
        pos = self.positions.get(condition_id)
        if pos is None:
            return 0.0
        return max(0.0, pos.no_shares - self._reserved_no_shares.get(condition_id, 0.0))

    def update_mark_prices(self, fair_by_condition: Mapping[str, float]) -> None:
        for cid, fair in fair_by_condition.items():
            pos = self.positions.get(cid)
            if pos is not None and math.isfinite(fair):
                pos.last_fair_yes = min(1.0, max(0.0, float(fair)))

    def reserve_pending(self, pq: PendingQuote) -> None:
        """Reserve cash (for collateral-funded) or shares (for inventory-funded) when quoting."""
        if pq.quote_id in self.pending:
            raise ValueError(f"Duplicate pending quote_id: {pq.quote_id}")

        shares = e6_to_float(pq.size_e6)
        price = e6_to_float(pq.price_e6)
        if pq.funding_source == "inventory":
            pq.reserved_collateral_usd = 0.0
            if pq.direction == "BUY":
                avail = self.available_inventory_yes(pq.condition_id)
                if shares > avail + 1e-6:
                    raise ValueError(f"Insufficient YES inventory for pending quote {pq.quote_id}")
                self._reserved_yes_shares[pq.condition_id] = (
                    self._reserved_yes_shares.get(pq.condition_id, 0.0) + shares
                )
            else:
                avail = self.available_inventory_no(pq.condition_id)
                if shares > avail + 1e-6:
                    raise ValueError(f"Insufficient NO inventory for pending quote {pq.quote_id}")
                self._reserved_no_shares[pq.condition_id] = (
                    self._reserved_no_shares.get(pq.condition_id, 0.0) + shares
                )
        else:
            raw_collat = ((1.0 - price) * shares) if pq.direction == "BUY" else (price * shares)
            reserve = raw_collat * self.pending_reserve_factor
            if reserve > self.free_pusd + 1e-6:
                raise ValueError(
                    f"Insufficient free pUSD ({self.free_pusd:.2f}) to reserve {reserve:.2f}"
                )
            pq.reserved_collateral_usd = reserve
            self.free_pusd -= reserve

        self.pending[pq.quote_id] = pq
        self.assert_conservation()

    def release_pending(self, quote_id: str) -> PendingQuote | None:
        """Deterministically release cash/share reservation on cancel, expiry, decline, or fill."""
        pq = self.pending.pop(quote_id, None)
        if pq is None:
            return None
        if pq.funding_source == "inventory":
            shares = e6_to_float(pq.size_e6)
            if pq.direction == "BUY":
                rem = max(0.0, self._reserved_yes_shares.get(pq.condition_id, 0.0) - shares)
                if rem <= 1e-9:
                    self._reserved_yes_shares.pop(pq.condition_id, None)
                else:
                    self._reserved_yes_shares[pq.condition_id] = rem
            else:
                rem = max(0.0, self._reserved_no_shares.get(pq.condition_id, 0.0) - shares)
                if rem <= 1e-9:
                    self._reserved_no_shares.pop(pq.condition_id, None)
                else:
                    self._reserved_no_shares[pq.condition_id] = rem
        else:
            self.free_pusd += pq.reserved_collateral_usd
        self.assert_conservation()
        return pq

    def expire_stale_pending(self, now_ns: int) -> list[PendingQuote]:
        expired_ids = [
            qid
            for qid, pq in self.pending.items()
            if pq.expires_ts_ns > 0 and pq.expires_ts_ns <= now_ns
        ]
        released: list[PendingQuote] = []
        for qid in expired_ids:
            pq = self.release_pending(qid)
            if pq is not None:
                released.append(pq)
        return released

    def apply_fill(self, fill: Fill, *, release_quote_id: str | None = None) -> float:
        """Transition a confirmed fill into the Executed Book with exact collateral accounting.

        Returns realized P&L delta in USD (non-zero when closing from existing inventory).
        """
        if release_quote_id is not None:
            self.release_pending(release_quote_id)

        shares = e6_to_float(fill.fill_size_e6)
        price = e6_to_float(fill.fill_price_e6)
        if shares <= 0.0:
            return 0.0
        realized_before = self.realized_pnl_usd

        pos = self.positions.get(fill.condition_id)
        if pos is None:
            max_end = max((m.end_ts_ms for m in fill.legs_meta), default=0)
            pos = Position(
                condition_id=fill.condition_id,
                yes_position_id=fill.yes_position_id,
                no_position_id=fill.no_position_id,
                leg_position_ids=fill.leg_position_ids,
                legs_meta=fill.legs_meta,
                end_ts_ms=max_end,
                last_fair_yes=fill.fair_price,
            )
            self.positions[fill.condition_id] = pos
        else:
            pos.last_fair_yes = fill.fair_price
            if fill.legs_meta and not pos.legs_meta:
                pos.legs_meta = fill.legs_meta

        if fill.direction == "BUY":
            # Requester BUY YES => Maker sells YES
            if fill.funding_source == "inventory" and pos.yes_shares >= shares - 1e-6:
                sell_sh = min(shares, pos.yes_shares)
                avg_cost = pos.yes_cost_basis_usd / max(1e-12, pos.yes_shares)
                basis_out = avg_cost * sell_sh
                proceeds = price * sell_sh
                pos.yes_shares = max(0.0, pos.yes_shares - sell_sh)
                pos.yes_cost_basis_usd = max(0.0, pos.yes_cost_basis_usd - basis_out)
                self.free_pusd += proceeds
                self.realized_pnl_usd += proceeds - basis_out
            else:
                # Collateral-funded: Maker buys NO at (1 - price)
                cost = (1.0 - price) * shares
                self.free_pusd -= cost
                pos.no_shares += shares
                pos.no_cost_basis_usd += cost
        else:
            # Requester SELL YES => Maker buys YES
            if fill.funding_source == "inventory" and pos.no_shares >= shares - 1e-6:
                sell_sh = min(shares, pos.no_shares)
                avg_cost = pos.no_cost_basis_usd / max(1e-12, pos.no_shares)
                basis_out = avg_cost * sell_sh
                proceeds = (1.0 - price) * sell_sh
                pos.no_shares = max(0.0, pos.no_shares - sell_sh)
                pos.no_cost_basis_usd = max(0.0, pos.no_cost_basis_usd - basis_out)
                self.free_pusd += proceeds
                self.realized_pnl_usd += proceeds - basis_out
            else:
                # Collateral-funded: Maker buys YES at price
                cost = price * shares
                self.free_pusd -= cost
                pos.yes_shares += shares
                pos.yes_cost_basis_usd += cost

        if pos.yes_shares <= 1e-9 and pos.no_shares <= 1e-9:
            self.positions.pop(fill.condition_id, None)

        self.n_fills += 1
        self.assert_conservation()
        return self.realized_pnl_usd - realized_before

    def merge_same_condition_pairs(self) -> float:
        """Directly merge overlapping YES + NO shares of identical `condition_id` into $1 pUSD/share."""
        freed_usd = 0.0
        for cid in list(self.positions.keys()):
            pos = self.positions[cid]
            avail_y = self.available_inventory_yes(cid)
            avail_n = self.available_inventory_no(cid)
            merge_sh = min(avail_y, avail_n)
            if merge_sh <= 1e-9:
                continue
            avg_y = pos.yes_cost_basis_usd / max(1e-12, pos.yes_shares)
            avg_n = pos.no_cost_basis_usd / max(1e-12, pos.no_shares)
            basis_out = (avg_y + avg_n) * merge_sh
            pos.yes_shares = max(0.0, pos.yes_shares - merge_sh)
            pos.no_shares = max(0.0, pos.no_shares - merge_sh)
            pos.yes_cost_basis_usd = max(0.0, pos.yes_cost_basis_usd - avg_y * merge_sh)
            pos.no_cost_basis_usd = max(0.0, pos.no_cost_basis_usd - avg_n * merge_sh)
            payout = merge_sh * 1.0
            self.free_pusd += payout
            self.realized_pnl_usd += payout - basis_out
            freed_usd += payout
            if pos.yes_shares <= 1e-9 and pos.no_shares <= 1e-9:
                self.positions.pop(cid, None)
        if freed_usd > 0.0:
            self.assert_conservation()
        return freed_usd

    def apply_settlement(self, settlement: Settlement) -> float:
        """Settle a resolved combo using exact multiplicative payout (`0`/`1`/`0.5`/`LFMP`)."""
        # Release any lingering pending quotes on the settled condition
        for qid in [
            k for k, pq in self.pending.items() if pq.condition_id == settlement.condition_id
        ]:
            self.release_pending(qid)

        pos = self.positions.pop(settlement.condition_id, None)
        if pos is None:
            return 0.0

        payout = pos.yes_shares * settlement.payout_yes + pos.no_shares * settlement.payout_no
        cost = pos.yes_cost_basis_usd + pos.no_cost_basis_usd
        pnl = payout - cost
        self.free_pusd += payout
        self.realized_pnl_usd += pnl
        self.n_settlements += 1
        self.assert_conservation()
        return pnl

    def assert_conservation(self, tol: float = 1e-5) -> None:
        """Verify exact double-entry equity conservation on every state transition."""
        lhs = self.equity_mtm_usd
        rhs = self.initial_capital_usd + self.realized_pnl_usd + self.unrealized_pnl_usd
        if abs(lhs - rhs) > tol:
            raise AssertionError(
                f"Portfolio conservation violated: equity={lhs:.6f} vs "
                f"init+real+unreal={rhs:.6f} (diff={lhs - rhs:.6e})"
            )
