"""Core flat domain dataclasses for poly-rfq-maker.

Every market and wire record carries three clocks where applicable:
- exchange_ts_ms: venue timestamp (Unix ms, 0 if venue does not provide one)
- recv_ts_ns: host receive timestamp (UTC ns)
- write_ts_ns: storage write timestamp (UTC ns)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Direction = Literal["BUY", "SELL"]
ComboSide = Literal["YES", "NO"]
SizeUnit = Literal["notional", "shares"]
FundingSource = Literal["collateral", "inventory"]
SettlementMode = Literal["BINARY", "PARTIAL_50_50", "LFMP"]


@dataclass(slots=True)
class BookLevel:
    price: float
    size: float


@dataclass(slots=True)
class LegMeta:
    leg_position_id: str
    leg_condition_id: str = ""
    outcome_side: str = "YES"  # YES | NO | team/outcome label
    event_id: str = ""
    neg_risk_market_id: str = ""
    category: str = "unknown"
    subtype: str = "unknown"  # moneyline | spread | total | prop | strike | binary | unknown
    entity: str = ""  # normalized team/player/asset/candidate token
    direction_sign: int = 1  # +1 / -1 for same-entity alignment checks
    line_value: float | None = None
    slug: str = ""
    title: str = ""
    tags: tuple[str, ...] = ()
    combo_status: str = "enabled"
    end_ts_ms: int = 0
    is_live: bool = False
    half_split_prob: float = 0.0  # probability of 0.5 / push resolution


@dataclass(slots=True)
class LegBook:
    leg_position_id: str
    bids: tuple[BookLevel, ...] = ()
    asks: tuple[BookLevel, ...] = ()
    best_bid: float | None = None
    best_ask: float | None = None
    vwap_mid_100: float | None = None
    vwap_mid_250: float | None = None
    microprice: float | None = None
    bid_depth_100: float = 0.0
    ask_depth_100: float = 0.0
    spread: float | None = None
    last_trade_price: float | None = None
    tick_size: float = 0.01
    exchange_ts_ms: int = 0
    recv_ts_ns: int = 0
    conn_id: str = ""
    # On-demand snapshots can first be observed long after the book last changed.
    observed_ts_ns: int = 0
    # H60 attestation at the RFQ cut. Zero is failed, None is pre-H60 data.
    ws_verified_ns: int | None = None


@dataclass(frozen=True, slots=True)
class FeedGap:
    kind: Literal["book", "rfq", "session"]
    positions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("book", "rfq", "session") or (self.kind == "book") != bool(self.positions):
            raise ValueError("Invalid feed gap")


@dataclass(slots=True)
class RFQRequest:
    rfq_id: str
    requestor_public_id: str
    condition_id: str
    yes_position_id: str
    no_position_id: str
    leg_position_ids: tuple[str, ...]
    direction: Direction  # Requester direction: BUY or SELL YES combo
    side: Literal["YES"] = "YES"
    size_unit: SizeUnit = "notional"
    requested_value_e6: int = 0
    submission_deadline_ms: int = 0
    exchange_ts_ms: int = 0
    recv_ts_ns: int = 0
    conn_id: str = ""
    session_id: str = ""
    legs_meta: tuple[LegMeta, ...] = ()
    # Both absent on old captures: preserve legacy on-demand snapshot reconstruction.
    observed_jump_3m: float | None = None
    jump_history_complete: bool | None = None
    # All physical CLOB sources verified at receipt. None = archived age-only policy.
    ws_healthy: bool | None = None

    def submission_slack_ns(self, ready_ns: int) -> int:
        """Time left to reach the venue. An absent or expired deadline gives no window."""
        return self.submission_deadline_ms * 1_000_000 - max(self.recv_ts_ns, ready_ns)

    def can_submit(self, ready_ns: int, guard_ns: int) -> bool:
        return self.submission_slack_ns(ready_ns) > max(0, guard_ns)


@dataclass(slots=True)
class RFQTrade:
    rfq_id: str
    requester_id: str
    condition_id: str
    leg_position_ids: tuple[str, ...]
    direction: Direction
    side: Literal["YES"]
    blended_price_e6: int
    size_e6: int
    executed_at_ms: int
    recv_ts_ns: int
    conn_id: str = ""
    session_id: str = ""

    def matches_quote(
        self,
        rfq_id: str,
        condition_id: str,
        direction: str,
        leg_ids: tuple[str, ...],
        earliest_ns: int,
    ) -> bool:
        """Require the exact request and a trade that could follow submission."""
        return (
            bool(rfq_id)
            and self.rfq_id == rfq_id
            and self.condition_id == condition_id
            and self.direction == direction
            and self.side == "YES"
            and sorted(self.leg_position_ids) == sorted(leg_ids)
            and 0 < self.blended_price_e6 < 1_000_000
            and self.size_e6 > 0
            and self.recv_ts_ns >= earliest_ns
            and (not self.executed_at_ms or self.executed_at_ms >= earliest_ns // 1_000_000)
        )


@dataclass(slots=True)
class PricingBreakdown:
    independent_prob: float
    copula_fair_prob: float
    correlation_adj: float
    corr_uncertainty_charge: float
    leg_liquidity_charge: float
    adverse_selection_charge: float
    base_margin: float
    capital_lockup_charge: float
    inventory_skew: float
    inventory_widen: float
    raw_quote_price: float
    final_quote_price: float
    max_abs_corr: float = 0.0
    avg_corr_uncertainty: float = 0.0
    leg_probs: tuple[float, ...] = ()
    leg_sensitivities: tuple[float, ...] = ()
    correlation_matrix: tuple[tuple[float, ...], ...] = ()
    dependence_class: str = "cross_event_independent"
    eval_ms: float = 0.0


@dataclass(slots=True)
class QuoteDecision:
    rfq_id: str
    accepted: bool
    reason: str
    direction: Direction
    fair_price: float
    quoted_price_e6: int = 0
    size_e6: int = 0
    requested_max_shares_e6: int = 0
    funding_source: FundingSource = "collateral"
    expected_edge_per_share: float = 0.0
    expected_edge_usd: float = 0.0
    expected_edge_bps: float = 0.0
    breakdown: PricingBreakdown | None = None
    explanation: str = ""
    ts_ns: int = 0

    def check_submission(self, request: RFQRequest, ready_ns: int, guard_ms: float) -> QuoteDecision:
        if not self.accepted or request.can_submit(ready_ns, int(guard_ms * 1_000_000)):
            return self
        return self.deadline_rejection(ready_ns)

    def deadline_rejection(self, ready_ns: int) -> QuoteDecision:
        return QuoteDecision(
            rfq_id=self.rfq_id,
            accepted=False,
            reason="MISSED_DEADLINE",
            direction=self.direction,
            fair_price=self.fair_price,
            explanation="Insufficient time left to submit this quote",
            ts_ns=ready_ns,
        )


@dataclass(slots=True)
class QuoteLifecycleEvent:
    rfq_id: str
    quote_id: str
    revision: int
    stage: str  # DRAFT, REVISED, SUBMITTED, ACKED, CANCEL_SENT, CANCELED, EXPIRED, LAST_LOOK_REQ, CONFIRMED, DECLINED, TIMED_OUT, REJECTED_LOCAL, REJECTED_VENUE
    fair_price: float
    quoted_price_e6: int
    size_e6: int
    expected_edge_bps: float
    reason: str
    explanation_json: str
    ts_ns: int
    session_id: str = ""


@dataclass(slots=True)
class Fill:
    rfq_id: str
    quote_id: str
    condition_id: str
    yes_position_id: str
    no_position_id: str
    direction: Direction  # Requester direction: BUY => maker sold YES (holds NO); SELL => maker bought YES (holds YES)
    fill_price_e6: int
    fill_size_e6: int
    fair_price: float
    expected_edge_usd: float
    funding_source: FundingSource
    leg_position_ids: tuple[str, ...]
    legs_meta: tuple[LegMeta, ...] = ()
    mode: str = "backtest"
    status: str = "CONFIRMED"
    tx_hash: str = ""
    market_clearing_price_e6: int = 0
    winners_curse_flag: bool = False
    ts_ns: int = 0


@dataclass(slots=True)
class Settlement:
    condition_id: str
    leg_position_ids: tuple[str, ...]
    leg_outcomes: tuple[float, ...]
    payout_yes: float
    payout_no: float
    settlement_mode: SettlementMode
    resolved_at_ms: int
    recv_ts_ns: int
    rfq_id: str | None = None


@dataclass(slots=True)
class Position:
    condition_id: str
    yes_position_id: str
    no_position_id: str
    leg_position_ids: tuple[str, ...]
    legs_meta: tuple[LegMeta, ...] = ()
    yes_shares: float = 0.0
    no_shares: float = 0.0
    yes_cost_basis_usd: float = 0.0
    no_cost_basis_usd: float = 0.0
    end_ts_ms: int = 0
    last_fair_yes: float = 0.5

    @property
    def net_yes_shares(self) -> float:
        return self.yes_shares - self.no_shares

    @property
    def locked_cost_usd(self) -> float:
        return self.yes_cost_basis_usd + self.no_cost_basis_usd

    def mtm_value_usd(self, fair_yes: float | None = None) -> float:
        p = self.last_fair_yes if fair_yes is None else fair_yes
        return self.yes_shares * p + self.no_shares * (1.0 - p)


@dataclass(slots=True)
class PendingQuote:
    rfq_id: str
    quote_id: str
    condition_id: str
    direction: Direction
    price_e6: int
    size_e6: int
    funding_source: FundingSource
    reserved_collateral_usd: float
    leg_position_ids: tuple[str, ...]
    legs_meta: tuple[LegMeta, ...] = ()
    fair_price: float = 0.5
    created_ts_ns: int = 0
    expires_ts_ns: int = 0
    leg_sensitivities: tuple[float, ...] = ()
    extra: dict[str, object] = field(default_factory=dict)
