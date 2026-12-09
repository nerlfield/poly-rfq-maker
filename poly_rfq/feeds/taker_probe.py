"""Non-executing Polymarket Combos Requester probe bot for competing-MM price discovery.

PURPOSE & HARD SAFETY GUARANTEES:
- Strictly NON-EXECUTING: only calls `POST /v1/requester/rfq/requests` to observe competing
  market makers' offered quotes (`quote.blended_price_e6`). This module NEVER signs an
  Exchange v3 order and NEVER calls `/accept` — every probed RFQ expires harmlessly after 5s.
- Strictly respects Polymarket's Requester API cap of 15 create requests per rolling minute
  per `maker_address` (`429 RATE_LIMITED`), hard-clamping local probe throughput to `<= 14/min`
  (default `6/min`) with exponential backoff on HTTP 429.
- Validates wallet `signature_type` eligibility before any network call: Polymarket Requester
  API requires Proxy (`1`), Safe (`2`), or Deposit Wallet (`3`) and rejects EOA (`0`) with
  `UNSUPPORTED_REQUESTER_SIGNATURE_TYPE`.
- Time-aligns each competing MM quote with exact point-in-time CLOB L2 leg orderbooks and our
  shared `QuoteEngine` / 3-layer shrinkage copula, recovering implied correlation `rho` and
  persisting normalized records to the `probe_quotes` Parquet table.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from poly_rfq.backtest.replay import classify_combo_category
from poly_rfq.config import AppConfig, PolymarketCredentials
from poly_rfq.execution.signing import build_l2_rest_headers
from poly_rfq.feeds.catalog import CatalogClient, MarketCatalog
from poly_rfq.feeds.clob_ws import OrderBookState, leg_book_to_snapshot_record
from poly_rfq.fixed_point import decimal_str_to_e6, e6_to_float, float_to_e6
from poly_rfq.pricing.correlation import (
    CorrelationEstimator,
    recover_implied_correlation,
    structural_pair_prior,
)
from poly_rfq.pricing.leg_fair import estimate_leg_fair
from poly_rfq.pricing.quoter import QuoteEngine
from poly_rfq.storage.parquet_worker import ParquetCompactionWorker
from poly_rfq.storage.spool import RotatingJsonlSpool
from poly_rfq.types import Direction, LegBook, LegMeta, RFQRequest

log = logging.getLogger(__name__)

POLYMARKET_REQUESTER_HARD_LIMIT_RPM = 15
SAFE_MAX_PROBE_RPM = 14
REQUESTER_CREATE_PATH = "/v1/requester/rfq/requests"
ALLOWED_REQUESTER_SIG_TYPES = frozenset({1, 2, 3})


class RequesterEligibilityError(RuntimeError):
    """Raised when wallet credentials are ineligible for Polymarket's Combos Requester API."""


def validate_requester_eligibility(creds: PolymarketCredentials) -> tuple[bool, str]:
    """Verify credentials & wallet `signature_type` eligibility for Polymarket Requester API.

    Per Polymarket `requesters.md`:
    - `signature_type == 0` (EOA) is NOT supported (`UNSUPPORTED_REQUESTER_SIGNATURE_TYPE`).
    - `signature_type == 1` (Proxy), `2` (Safe), and `3` (Deposit Wallet / POLY_1271) are supported.
    - CLOB L2 API credentials (`api_key`, `api_secret`, `api_passphrase`, `address`) are required.
    """
    if creds.signature_type not in ALLOWED_REQUESTER_SIG_TYPES:
        return (
            False,
            f"Unsupported wallet signature_type={creds.signature_type} for Polymarket Combos "
            "Requester API (venue returns UNSUPPORTED_REQUESTER_SIGNATURE_TYPE for EOA=0). "
            "Configure a Proxy Wallet (POLY_SIGNATURE_TYPE=1), Safe Wallet (2), or Deposit "
            "Wallet (3) with CLOB L2 credentials in .env, or run with --dry-run for offline checks.",
        )
    if not creds.has_l2_auth:
        return (
            False,
            "Missing CLOB L2 API credentials (POLY_API_KEY, POLY_API_SECRET, POLY_API_PASSPHRASE, "
            "POLY_SIGNER_ADDRESS, POLY_MAKER_ADDRESS) required for Polymarket Requester API.",
        )
    if not (creds.address or creds.signer_address):
        return False, "Missing POLY_ADDRESS for CLOB L2 HMAC authentication header."
    return True, "eligible"


def build_requester_create_payload(
    creds: PolymarketCredentials,
    *,
    leg_position_ids: Sequence[str],
    direction: Direction = "BUY",
    notional_usd: float = 10.0,
    shares: float | None = None,
) -> dict[str, Any]:
    """Construct the exact `POST /v1/requester/rfq/requests` JSON body per Polymarket spec."""
    ok, msg = validate_requester_eligibility(creds)
    if not ok:
        raise RequesterEligibilityError(msg)
    if not (2 <= len(leg_position_ids) <= 50):
        raise ValueError(f"Combo must have 2..50 legs, got {len(leg_position_ids)}")

    # Deposit Wallet (3) requires signer_address == maker_address == deposit wallet address
    if creds.signature_type == 3:
        signer_addr = creds.maker_address
        maker_addr = creds.maker_address
    else:
        signer_addr = creds.signer_address
        maker_addr = creds.maker_address

    if direction == "BUY":
        unit = "notional"
        val_e6 = float_to_e6(max(1.0, float(notional_usd)))
    else:
        unit = "shares"
        val_e6 = float_to_e6(max(1.0, float(shares if shares is not None else notional_usd)))

    return {
        "signer_address": signer_addr,
        "maker_address": maker_addr,
        "signature_type": int(creds.signature_type),
        "leg_position_ids": [str(x) for x in leg_position_ids],
        "direction": direction,
        "side": "YES",
        "requested_size": {
            "unit": unit,
            "value_e6": str(val_e6),
        },
    }


class RequesterRateLimiter:
    """Strict sliding-60s rate limiter staying well below Polymarket's 15/min Requester API cap."""

    def __init__(
        self,
        max_requests_per_min: int = 6,
        *,
        window_s: float = 60.0,
    ) -> None:
        clamped = min(SAFE_MAX_PROBE_RPM, max(1, int(max_requests_per_min)))
        if int(max_requests_per_min) >= POLYMARKET_REQUESTER_HARD_LIMIT_RPM:
            log.warning(
                "Requested probe rate %d/min >= Polymarket 15/min cap; hard-clamping to %d/min.",
                max_requests_per_min,
                clamped,
            )
        self.max_requests_per_min = clamped
        self.window_s = max(1.0, float(window_s))
        self.min_spacing_s = self.window_s / float(self.max_requests_per_min)
        self._timestamps: deque[float] = deque()
        self._backoff_until: float = 0.0
        self._consecutive_429: int = 0

    def _evict(self, now_mono: float) -> None:
        cutoff = now_mono - self.window_s
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def time_until_ready(self, now_mono: float | None = None) -> float:
        """Seconds to wait before the next requester ping is permitted."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        self._evict(now)
        wait_s = max(0.0, self._backoff_until - now)
        if self._timestamps:
            spacing_wait = (self._timestamps[-1] + self.min_spacing_s) - now
            wait_s = max(wait_s, spacing_wait)
        if len(self._timestamps) >= self.max_requests_per_min:
            window_wait = (self._timestamps[0] + self.window_s + 0.05) - now
            wait_s = max(wait_s, window_wait)
        return max(0.0, wait_s)

    def record_request(self, now_mono: float | None = None) -> None:
        now = time.monotonic() if now_mono is None else float(now_mono)
        self._evict(now)
        self._timestamps.append(now)

    def record_success(self) -> None:
        self._consecutive_429 = 0

    def record_rate_limited(
        self, retry_after_s: float | None = None, now_mono: float | None = None
    ) -> float:
        now = time.monotonic() if now_mono is None else float(now_mono)
        self._consecutive_429 += 1
        exp_wait = min(120.0, 10.0 * (2.0 ** (self._consecutive_429 - 1)))
        wait = max(exp_wait, float(retry_after_s) if retry_after_s is not None else 0.0)
        self._backoff_until = max(self._backoff_until, now + wait)
        return wait

    async def acquire(self) -> None:
        """Sleep asynchronously until strictly inside both spacing and 60s rolling-window caps."""
        while True:
            wait = self.time_until_ready()
            if wait <= 1e-4:
                self.record_request()
                return
            await asyncio.sleep(wait)


@dataclass(slots=True)
class ComboProbeSpec:
    """One planned non-executing probe combo across target category/dependence/leg-count bucket."""

    probe_group: str
    category_bucket: str
    dependence_class: str
    legs: tuple[LegMeta, ...]
    clob_token_ids: tuple[str, ...]
    direction: Direction = "BUY"
    notional_usd: float = 10.0


@dataclass(slots=True)
class ProbeQuoteResult:
    """Structured outcome of a single non-executing probe ping aligned with CLOB L2 books."""

    probe_id: str
    probe_group: str
    rfq_id: str
    condition_id: str
    leg_position_ids: tuple[str, ...]
    leg_titles: tuple[str, ...]
    leg_categories: tuple[str, ...]
    leg_event_ids: tuple[str, ...]
    n_legs: int
    category_bucket: str
    dependence_class: str
    direction: Direction
    requested_value_e6: int
    status: str  # QUOTED | NO_QUOTES | FAILED | ERROR | DRY_RUN
    error_code: str
    mm_blended_price_e6: int
    mm_maker_amount_e6: int
    mm_taker_amount_e6: int
    mm_total_required_e6: int
    mm_net_receive_e6: int
    leg_probs: tuple[float, ...]
    leg_spreads: tuple[float, ...]
    leg_depths_100: tuple[float, ...]
    leg_book_ages_ms: tuple[float, ...]
    naive_indep_prob: float
    copula_fair_prob: float
    model_quote_price: float
    model_max_abs_corr: float
    implied_corr_rho: float | None
    mm_vs_indep_diff: float
    mm_vs_copula_diff: float
    ping_rtt_ms: float
    book_alignment_ms: float
    exchange_ts_ms: int
    recv_ts_ns: int
    session_id: str
    corr_uncertainty_charge: float = 0.0
    leg_liquidity_charge: float = 0.0
    adverse_selection_charge: float = 0.0
    base_margin_and_lockup: float = 0.0
    inventory_adj: float = 0.0
    has_waterfall_breakdown: bool = False

    def to_benchmark_row(self) -> dict[str, Any]:
        """Return record including exact in-memory waterfall charges for `build_three_way_benchmark`."""
        rec = self.to_parquet_record()
        rec["corr_uncertainty_charge"] = self.corr_uncertainty_charge
        rec["leg_liquidity_charge"] = self.leg_liquidity_charge
        rec["adverse_selection_charge"] = self.adverse_selection_charge
        rec["base_margin_and_lockup"] = self.base_margin_and_lockup
        rec["inventory_adj"] = self.inventory_adj
        rec["has_waterfall_breakdown"] = self.has_waterfall_breakdown
        return rec

    def to_parquet_record(self, *, write_ts_ns: int | None = None) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "rfq_id": self.rfq_id,
            "condition_id": self.condition_id,
            "leg_position_ids_json": json.dumps(list(self.leg_position_ids)),
            "leg_titles_json": json.dumps(list(self.leg_titles), ensure_ascii=False),
            "leg_categories_json": json.dumps(list(self.leg_categories)),
            "leg_event_ids_json": json.dumps(list(self.leg_event_ids)),
            "n_legs": self.n_legs,
            "category_bucket": self.category_bucket,
            "dependence_class": self.dependence_class,
            "direction": self.direction,
            "requested_value_e6": self.requested_value_e6,
            "status": self.status,
            "error_code": self.error_code,
            "mm_blended_price_e6": self.mm_blended_price_e6,
            "mm_maker_amount_e6": self.mm_maker_amount_e6,
            "mm_taker_amount_e6": self.mm_taker_amount_e6,
            "mm_total_required_e6": self.mm_total_required_e6,
            "mm_net_receive_e6": self.mm_net_receive_e6,
            "leg_probs_json": json.dumps([round(x, 6) for x in self.leg_probs]),
            "leg_spreads_json": json.dumps([round(x, 6) for x in self.leg_spreads]),
            "leg_depths_100_json": json.dumps([round(x, 2) for x in self.leg_depths_100]),
            "leg_book_ages_ms_json": json.dumps([round(x, 2) for x in self.leg_book_ages_ms]),
            "naive_indep_prob": self.naive_indep_prob,
            "copula_fair_prob": self.copula_fair_prob,
            "model_quote_price": self.model_quote_price,
            "model_max_abs_corr": self.model_max_abs_corr,
            "implied_corr_rho": self.implied_corr_rho,
            "mm_vs_indep_diff": self.mm_vs_indep_diff,
            "mm_vs_copula_diff": self.mm_vs_copula_diff,
            "ping_rtt_ms": self.ping_rtt_ms,
            "book_alignment_ms": self.book_alignment_ms,
            "exchange_ts_ms": self.exchange_ts_ms,
            "recv_ts_ns": self.recv_ts_ns,
            "write_ts_ns": time.time_ns() if write_ts_ns is None else write_ts_ns,
            "session_id": self.session_id,
        }


def _infer_sport_subleague(meta: LegMeta) -> str:
    hay = f"{meta.slug} {meta.title} {' '.join(meta.tags)}".lower()
    for league, keys in (
        (
            "soccer",
            ("soccer", "epl", "ucl", "uefa", "la-liga", "bundesliga", "serie-a", "mls", "btts"),
        ),
        ("nba", ("nba", "basketball", "ncaa")),
        ("nfl", ("nfl", "football", "super-bowl")),
        ("nhl", ("nhl", "hockey")),
        ("mlb", ("mlb", "baseball")),
        ("tennis", ("tennis", "atp", "wta")),
        ("esports", ("cs2", "dota", "valorant", "lol", "esports")),
        ("mma", ("ufc", "mma", "boxing")),
    ):
        if any(k in hay for k in keys):
            return league
    return meta.category or "other"


def _pair_is_valid_combo(a: LegMeta, b: LegMeta, cfg: AppConfig) -> tuple[bool, str]:
    if a.leg_position_id == b.leg_position_id:
        return False, "duplicate"
    if a.leg_condition_id and a.leg_condition_id == b.leg_condition_id:
        return False, "same_condition"
    st = structural_pair_prior(a, b, cfg.correlation, cfg.pricing)
    if st.is_duplicate or st.is_mutually_exclusive:
        return False, st.relation
    # Additional venue-specific Polymarket Combos CONTRADICTORY_LEGS guards observed in live probing
    if a.event_id and a.event_id == b.event_id:
        subs = {a.subtype, b.subtype}
        if a.category == "sports" and b.category == "sports":
            # Same-game ML + Spread is rejected by Polymarket as logically entailing
            if subs == {"moneyline", "spread"}:
                return False, "entailing_ml_spread"
            # Full-game BTTS + 1H BTTS is logically entailing
            if a.subtype == "both_teams_to_score" and b.subtype == "both_teams_to_score":
                return False, "entailing_btts_half"
            # BTTS implies >= 2 total goals, logically entailing O/U 0.5 or O/U 1.5
            if "both_teams_to_score" in subs and "total" in subs:
                tot_leg = a if a.subtype == "total" else b
                if tot_leg.line_value is not None and tot_leg.line_value <= 1.5:
                    return False, "entailing_btts_low_total"
        elif (
            a.category != "sports"
            and a.outcome_side.upper() != "NO"
            and b.outcome_side.upper() != "NO"
            and a.title
            and b.title
        ):
            # Single-winner race inside same event lacking negRiskMarketID (e.g., "Will X be leader of Y?")
            ta = a.title.lower()
            tb = b.title.lower()
            for marker in ("be the leader of", "be the next", "win the", "be president of"):
                if marker in ta and marker in tb:
                    return False, "same_event_competing_winner"
    return True, st.relation


def _combo_is_valid(legs: Sequence[LegMeta], cfg: AppConfig) -> tuple[bool, str]:
    has_same_event = False
    has_shared_theme = False
    for i in range(len(legs)):
        for j in range(i + 1, len(legs)):
            ok, rel = _pair_is_valid_combo(legs[i], legs[j], cfg)
            if not ok:
                return False, rel
            if rel == "same_event":
                has_same_event = True
            elif rel == "shared_theme":
                has_shared_theme = True
    if has_same_event:
        return True, "same_event"
    if has_shared_theme:
        return True, "shared_theme"
    return True, "cross_event_independent"


def _book_has_usable_liquidity(book: LegBook | None, max_spread: float = 0.22) -> bool:
    if book is None or book.best_bid is None or book.best_ask is None:
        return False
    if not (0.0 < book.best_bid < book.best_ask < 1.0):
        return False
    if (book.best_ask - book.best_bid) > max_spread:
        return False
    mid = 0.5 * (book.best_bid + book.best_ask)
    return 0.04 <= mid <= 0.96


def build_diverse_probe_plan(
    catalog: MarketCatalog,
    books_by_pid: dict[str, LegBook],
    cfg: AppConfig,
    *,
    max_probes: int = 24,
    notional_usd: float = 10.0,
    seed: int = 42,
) -> list[ComboProbeSpec]:
    """Construct a stratified slate of 2-4 leg combos across sports, non-sports & correlation classes.

    Ensures broad coverage across:
    - Correlated same-event 2-leg & 3-leg combos across distinct sports/leagues & non-sports events
    - Thematic cross-event non-sports combos (shared_theme)
    - Uncorrelated cross-event 2-leg, 3-leg, and 4-leg combos (same-category & mixed-category)
    """
    rng = np.random.default_rng(seed)
    usable_legs: list[LegMeta] = []
    seen_conds: set[str] = set()
    # Keep up to 1 YES-like outcome per condition_id where possible to keep combos clean,
    # while allowing multiple outcomes across distinct markets inside the same event_id.
    for meta in catalog.all_legs():
        if meta.combo_status == "disabled":
            continue
        if not _book_has_usable_liquidity(books_by_pid.get(meta.leg_position_id)):
            continue
        if meta.leg_condition_id:
            if meta.leg_condition_id in seen_conds:
                continue
            seen_conds.add(meta.leg_condition_id)
        usable_legs.append(meta)

    if len(usable_legs) < 2:
        return []

    by_event: dict[str, list[LegMeta]] = defaultdict(list)
    by_category: dict[str, list[LegMeta]] = defaultdict(list)
    by_subleague: dict[str, list[LegMeta]] = defaultdict(list)
    for m in usable_legs:
        if m.event_id:
            by_event[m.event_id].append(m)
        by_category[m.category or "other"].append(m)
        by_subleague[_infer_sport_subleague(m)].append(m)

    candidates: dict[str, list[ComboProbeSpec]] = defaultdict(list)
    used_combos: set[tuple[str, ...]] = set()

    def _add_candidate(group: str, legs: Sequence[LegMeta]) -> bool:
        key = tuple(sorted(m.leg_position_id for m in legs))
        if key in used_combos or len(key) != len(legs):
            return False
        ok, dep_cls = _combo_is_valid(legs, cfg)
        if not ok:
            return False
        used_combos.add(key)
        spec = ComboProbeSpec(
            probe_group=group,
            category_bucket=classify_combo_category(legs),
            dependence_class=dep_cls,
            legs=tuple(legs),
            clob_token_ids=tuple(catalog.get_clob_token_id(m.leg_position_id) for m in legs),
            direction="BUY",
            notional_usd=notional_usd,
        )
        candidates[group].append(spec)
        return True

    # 1. Correlated same-event 2-leg & 3-leg combos across diverse sports & non-sports events
    # Note: Polymarket Combos rejects logically entailing pairs (e.g. ML + same-team -spread, or
    # BTTS 1H + BTTS full) with CONTRADICTORY_LEGS; prioritize compatible correlated subtype pairs
    # such as (both_teams_to_score, total), (moneyline, total), and (spread, total)!
    preferred_sports_pairs: tuple[frozenset[str], ...] = (
        frozenset({"both_teams_to_score", "total"}),
        frozenset({"moneyline", "total"}),
        frozenset({"spread", "total"}),
        frozenset({"moneyline", "prop"}),
        frozenset({"spread", "prop"}),
    )
    multi_leg_events = [ev_legs for ev_legs in by_event.values() if len(ev_legs) >= 2]
    rng.shuffle(multi_leg_events)  # type: ignore[arg-type]
    for ev_legs in multi_leg_events:
        ev_sorted = sorted(ev_legs, key=lambda m: (m.subtype, m.leg_position_id))
        subleague = _infer_sport_subleague(ev_sorted[0])
        cat = ev_sorted[0].category
        picked_2: list[LegMeta] = []
        if cat == "sports":
            for pref_pair in preferred_sports_pairs:
                for i in range(len(ev_sorted)):
                    for j in range(i + 1, len(ev_sorted)):
                        a, b = ev_sorted[i], ev_sorted[j]
                        if frozenset({a.subtype, b.subtype}) == pref_pair:
                            ok, _ = _pair_is_valid_combo(a, b, cfg)
                            if ok:
                                picked_2 = [a, b]
                                break
                    if picked_2:
                        break
                if picked_2:
                    break
        if len(picked_2) < 2:
            picked_2 = [ev_sorted[0]]
            for cand in ev_sorted[1:]:
                if cand.subtype != picked_2[0].subtype:
                    ok, _ = _pair_is_valid_combo(picked_2[0], cand, cfg)
                    if ok:
                        picked_2.append(cand)
                        break
        if len(picked_2) < 2:
            for cand in ev_sorted[1:]:
                ok, _ = _pair_is_valid_combo(picked_2[0], cand, cfg)
                if ok:
                    picked_2.append(cand)
                    break
        if len(picked_2) == 2:
            grp = f"corr_2L_{subleague}" if cat == "sports" else f"corr_2L_{cat}"
            _add_candidate(grp, picked_2)
            # Also try a 3-leg same-event combo if >= 3 compatible legs exist
            for third in ev_sorted:
                if third.leg_position_id in {x.leg_position_id for x in picked_2}:
                    continue
                if _add_candidate(f"corr_3L_{cat}", [*picked_2, third]):
                    break

    # 2. Shared-theme non-sports 2-leg combos (cross-event)
    non_sports = [m for m in usable_legs if m.category != "sports"]
    if len(non_sports) >= 2:
        rng.shuffle(non_sports)  # type: ignore[arg-type]
        for i in range(min(len(non_sports), 60)):
            for j in range(i + 1, min(len(non_sports), 60)):
                a, b = non_sports[i], non_sports[j]
                if a.event_id and a.event_id == b.event_id:
                    continue
                st = structural_pair_prior(a, b, cfg.correlation, cfg.pricing)
                if st.relation == "shared_theme" and _add_candidate(
                    f"theme_2L_{a.category}", [a, b]
                ):
                    break

    # 3. Uncorrelated cross-event 2-leg, 3-leg, and 4-leg combos (per sport, non-sports, & mixed)
    # Pick 1 representative leg per distinct event_id for clean cross-event combos
    rep_per_event: list[LegMeta] = []
    for ev_legs in by_event.values():
        rep_per_event.append(ev_legs[0])
    # Include legs with empty event_id
    for m in usable_legs:
        if not m.event_id:
            rep_per_event.append(m)
    rng.shuffle(rep_per_event)  # type: ignore[arg-type]

    sports_reps = [m for m in rep_per_event if m.category == "sports"]
    non_sports_reps = [m for m in rep_per_event if m.category != "sports"]

    # 3a. Cross-game sports (2L, 3L, 4L)
    for k_legs in (2, 3, 4):
        idx = 0
        made = 0
        while idx + k_legs <= len(sports_reps) and made < 6:
            chunk = sports_reps[idx : idx + k_legs]
            idx += k_legs
            if _add_candidate(f"uncorr_{k_legs}L_sports", chunk):
                made += 1

    # 3b. Cross-event non-sports (crypto / politics / geopolitics 2L & 3L)
    for cat in ("crypto", "politics", "geopolitics", "finance"):
        cat_reps = [m for m in non_sports_reps if m.category == cat]
        for k_legs in (2, 3):
            idx = 0
            made = 0
            while idx + k_legs <= len(cat_reps) and made < 4:
                chunk = cat_reps[idx : idx + k_legs]
                idx += k_legs
                if _add_candidate(f"uncorr_{k_legs}L_{cat}", chunk):
                    made += 1

    # 3c. Mixed cross-category (2L, 3L, 4L combining sports + non-sports)
    if sports_reps and non_sports_reps:
        for m_idx in range(min(len(sports_reps), len(non_sports_reps), 6)):
            _add_candidate("mixed_2L", [sports_reps[m_idx], non_sports_reps[m_idx]])
        if len(sports_reps) >= 2 and len(non_sports_reps) >= 2:
            for m_idx in range(min(4, len(sports_reps) - 1, len(non_sports_reps) - 1)):
                _add_candidate(
                    "mixed_3L",
                    [sports_reps[m_idx], sports_reps[m_idx + 1], non_sports_reps[m_idx]],
                )
                _add_candidate(
                    "mixed_4L",
                    [
                        sports_reps[m_idx],
                        sports_reps[m_idx + 1],
                        non_sports_reps[m_idx],
                        non_sports_reps[m_idx + 1],
                    ],
                )

    # Round-robin across all candidate buckets for maximum diversity within `max_probes`
    plan: list[ComboProbeSpec] = []
    group_names = sorted(candidates.keys())
    cursors = {g: 0 for g in group_names}
    while len(plan) < max_probes:
        added_any = False
        for g in group_names:
            c_idx = cursors[g]
            if c_idx < len(candidates[g]):
                plan.append(candidates[g][c_idx])
                cursors[g] = c_idx + 1
                added_any = True
                if len(plan) >= max_probes:
                    break
        if not added_any:
            break
    return plan


async def fetch_clob_leg_book_rest(
    http_client: httpx.AsyncClient,
    clob_rest_url: str,
    leg_position_id: str,
    clob_token_id: str,
) -> LegBook | None:
    """Fetch a point-in-time L2 CLOB orderbook snapshot for one leg via CLOB REST `/book`."""
    url = f"{clob_rest_url.rstrip('/')}/book"
    try:
        resp = await http_client.get(url, params={"token_id": clob_token_id})
        if resp.status_code != 200:
            return None
        recv_ns = time.time_ns()
        data = resp.json()
        if not isinstance(data, dict):
            return None
        ob = OrderBookState(leg_position_id=leg_position_id, clob_token_id=clob_token_id)
        try:
            exch_ms = int(data.get("timestamp") or 0)
        except (TypeError, ValueError):
            exch_ms = 0
        ob.apply_book_snapshot(
            data.get("bids") or [],
            data.get("asks") or [],
            exchange_ts_ms=exch_ms,
            recv_ts_ns=recv_ns,
            conn_id="clob-rest-probe",
        )
        raw_ltp = data.get("last_trade_price")
        if raw_ltp is not None:
            try:
                ltp = float(raw_ltp)
                if math.isfinite(ltp) and 0.0 < ltp < 1.0:
                    ob.last_trade_price = ltp
            except (TypeError, ValueError):
                pass
        raw_tick = data.get("tick_size")
        if raw_tick is not None:
            try:
                ts = float(raw_tick)
                if math.isfinite(ts) and ts > 0.0:
                    ob.tick_size = ts
            except (TypeError, ValueError):
                pass
        return ob.to_leg_book()
    except Exception as exc:
        log.debug("CLOB /book fetch failed for %s: %s", clob_token_id, exc)
        return None


async def fetch_clob_books_batch(
    http_client: httpx.AsyncClient,
    clob_rest_url: str,
    legs: Sequence[tuple[str, str]],
    *,
    max_concurrency: int = 12,
) -> dict[str, LegBook]:
    """Fetch point-in-time CLOB L2 orderbooks concurrently for `(leg_position_id, clob_token_id)` pairs."""
    sem = asyncio.Semaphore(max(1, max_concurrency))
    out: dict[str, LegBook] = {}

    async def _one(pid: str, cid: str) -> None:
        async with sem:
            lb = await fetch_clob_leg_book_rest(http_client, clob_rest_url, pid, cid)
            if lb is not None:
                out[pid] = lb

    await asyncio.gather(*(_one(pid, cid) for pid, cid in legs))
    return out


class TakerProbeClient:
    """Non-executing Combos Requester probe client logging time-aligned competing MM quotes.

    Intentionally implements ONLY quote discovery (`POST /v1/requester/rfq/requests`) —
    it has NO order signing and NO `/accept` call path, so it can never execute a trade.
    """

    def __init__(
        self,
        cfg: AppConfig,
        creds: PolymarketCredentials,
        *,
        max_requests_per_min: int = 6,
        session_id: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        rate_limiter: RequesterRateLimiter | None = None,
    ) -> None:
        self.cfg = cfg
        self.creds = creds
        self.session_id = session_id or f"probe-{uuid.uuid4().hex[:8]}"
        self.rate_limiter = rate_limiter or RequesterRateLimiter(
            max_requests_per_min=max_requests_per_min
        )
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(12.0, connect=8.0),
            headers={"User-Agent": "poly-rfq-maker-probe/0.1"},
        )
        self.corr = CorrelationEstimator(cfg.correlation, cfg.pricing)
        self.quoter = QuoteEngine(cfg, self.corr)

    async def close(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    def _evaluate_local_model(
        self,
        spec: ComboProbeSpec,
        leg_books: dict[str, LegBook],
        now_ns: int,
    ) -> tuple[
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...],
        float,
        float,
        float,
        float,
        str,
        dict[str, float | bool],
    ]:
        leg_probs: list[float] = []
        leg_spreads: list[float] = []
        leg_depths: list[float] = []
        leg_ages: list[float] = []
        for meta in spec.legs:
            book = leg_books.get(meta.leg_position_id)
            est = estimate_leg_fair(book, meta, now_ns, self.cfg.pricing)
            leg_probs.append(est.fair_prob)
            leg_spreads.append(est.spread)
            leg_depths.append(est.depth_100_min)
            leg_ages.append(est.book_age_ms if math.isfinite(est.book_age_ms) else -1.0)

        synth_rfq = RFQRequest(
            rfq_id=f"local-{uuid.uuid4().hex[:8]}",
            requestor_public_id="probe_local",
            condition_id="0xprobe",
            yes_position_id="1",
            no_position_id="2",
            leg_position_ids=tuple(m.leg_position_id for m in spec.legs),
            direction=spec.direction,
            side="YES",
            size_unit="notional" if spec.direction == "BUY" else "shares",
            requested_value_e6=float_to_e6(max(1.0, float(spec.notional_usd))),
            submission_deadline_ms=(now_ns // 1_000_000) + 400,
            exchange_ts_ms=now_ns // 1_000_000,
            recv_ts_ns=now_ns,
        )
        dec = self.quoter.evaluate(
            rfq=synth_rfq,
            leg_books=leg_books,
            legs_meta=spec.legs,
            now_ns=now_ns,
        )
        if dec.breakdown is not None:
            ind_p = dec.breakdown.independent_prob
            cop_p = dec.breakdown.copula_fair_prob
            mod_q = dec.breakdown.final_quote_price
            max_rho = dec.breakdown.max_abs_corr
            dep_cls = dec.breakdown.dependence_class
            wf_info: dict[str, float | bool] = {
                "corr_uncertainty_charge": dec.breakdown.corr_uncertainty_charge,
                "leg_liquidity_charge": dec.breakdown.leg_liquidity_charge,
                "adverse_selection_charge": dec.breakdown.adverse_selection_charge,
                "base_margin_and_lockup": (
                    dec.breakdown.base_margin + dec.breakdown.capital_lockup_charge
                ),
                "inventory_adj": dec.breakdown.inventory_widen
                + (
                    dec.breakdown.inventory_skew
                    if spec.direction == "BUY"
                    else -dec.breakdown.inventory_skew
                ),
                "has_waterfall_breakdown": True,
            }
        else:
            ind_p = float(np.prod(leg_probs)) if leg_probs else 0.0
            c_est = self.corr.estimate_matrix(spec.legs, now_ns)
            cop_p = (
                0.0
                if c_est.has_mutually_exclusive_legs
                else (
                    self.corr.evaluate_joint(leg_probs, c_est.corr_matrix)
                    if len(leg_probs) >= 2
                    else ind_p
                )
            )
            mod_q = cop_p
            max_rho = c_est.max_abs_corr
            dep_cls = c_est.dependence_class
            wf_info = {
                "corr_uncertainty_charge": 0.0,
                "leg_liquidity_charge": 0.0,
                "adverse_selection_charge": 0.0,
                "base_margin_and_lockup": 0.0,
                "inventory_adj": 0.0,
                "has_waterfall_breakdown": False,
            }

        return (
            tuple(leg_probs),
            tuple(leg_spreads),
            tuple(leg_depths),
            tuple(leg_ages),
            ind_p,
            cop_p,
            mod_q,
            max_rho,
            dep_cls,
            wf_info,
        )

    async def probe_combo(
        self,
        spec: ComboProbeSpec,
        *,
        dry_run: bool = False,
        pre_fetched_books: dict[str, LegBook] | None = None,
    ) -> tuple[ProbeQuoteResult, dict[str, LegBook]]:
        """Ping one combo against Polymarket Requester API (or dry-run) with exact L2 book alignment."""
        probe_id = f"prb-{uuid.uuid4().hex[:12]}"
        leg_pairs = [
            (m.leg_position_id, cid) for m, cid in zip(spec.legs, spec.clob_token_ids, strict=True)
        ]
        req_val_e6 = float_to_e6(max(1.0, float(spec.notional_usd)))

        # 1. Enforce wallet eligibility & strict < 15/min rate-limit wait BEFORE fetching CLOB books
        # so CLOB orderbooks are NEVER stale by the 10s pacing sleep or 429 backoff duration!
        payload: dict[str, Any] | None = None
        if not dry_run:
            payload = build_requester_create_payload(
                self.creds,
                leg_position_ids=[m.leg_position_id for m in spec.legs],
                direction=spec.direction,
                notional_usd=spec.notional_usd,
            )
            await self.rate_limiter.acquire()

        # 2. Fetch exact point-in-time CLOB L2 books IMMEDIATELY before sending the RFQ ping
        if pre_fetched_books is not None:
            leg_books = pre_fetched_books
        else:
            leg_books = await fetch_clob_books_batch(
                self._client,
                self.cfg.feeds.clob_rest_url,
                leg_pairs,
                max_concurrency=len(leg_pairs),
            )

        t_pre_ns = time.time_ns()
        book_ts = [b.recv_ts_ns for b in leg_books.values() if b.recv_ts_ns > 0]

        (
            leg_probs,
            leg_spreads,
            leg_depths,
            leg_ages,
            ind_p,
            cop_p,
            mod_q,
            max_rho,
            dep_cls,
            wf_info,
        ) = self._evaluate_local_model(spec, leg_books, t_pre_ns)

        if dry_run:
            book_align_ms = max(0.0, (t_pre_ns - min(book_ts)) / 1e6) if book_ts else -1.0
            return (
                ProbeQuoteResult(
                    probe_id=probe_id,
                    probe_group=spec.probe_group,
                    rfq_id="",
                    condition_id="",
                    leg_position_ids=tuple(m.leg_position_id for m in spec.legs),
                    leg_titles=tuple(m.title for m in spec.legs),
                    leg_categories=tuple(m.category for m in spec.legs),
                    leg_event_ids=tuple(m.event_id for m in spec.legs),
                    n_legs=len(spec.legs),
                    category_bucket=spec.category_bucket,
                    dependence_class=dep_cls,
                    direction=spec.direction,
                    requested_value_e6=req_val_e6,
                    status="DRY_RUN",
                    error_code="",
                    mm_blended_price_e6=0,
                    mm_maker_amount_e6=0,
                    mm_taker_amount_e6=0,
                    mm_total_required_e6=0,
                    mm_net_receive_e6=0,
                    leg_probs=leg_probs,
                    leg_spreads=leg_spreads,
                    leg_depths_100=leg_depths,
                    leg_book_ages_ms=leg_ages,
                    naive_indep_prob=ind_p,
                    copula_fair_prob=cop_p,
                    model_quote_price=mod_q,
                    model_max_abs_corr=max_rho,
                    implied_corr_rho=None,
                    mm_vs_indep_diff=0.0,
                    mm_vs_copula_diff=0.0,
                    ping_rtt_ms=0.0,
                    book_alignment_ms=book_align_ms,
                    exchange_ts_ms=t_pre_ns // 1_000_000,
                    recv_ts_ns=t_pre_ns,
                    session_id=self.session_id,
                    corr_uncertainty_charge=float(wf_info["corr_uncertainty_charge"]),
                    leg_liquidity_charge=float(wf_info["leg_liquidity_charge"]),
                    adverse_selection_charge=float(wf_info["adverse_selection_charge"]),
                    base_margin_and_lockup=float(wf_info["base_margin_and_lockup"]),
                    inventory_adj=float(wf_info["inventory_adj"]),
                    has_waterfall_breakdown=bool(wf_info["has_waterfall_breakdown"]),
                ),
                leg_books,
            )

        assert payload is not None
        body = json.dumps(payload, separators=(",", ":"))
        headers = build_l2_rest_headers(
            self.creds,
            method="POST",
            path_no_query=REQUESTER_CREATE_PATH,
            body=body,
        )
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json"
        url = f"{self.cfg.feeds.requester_rest_url.rstrip('/')}{REQUESTER_CREATE_PATH}"

        t_send_ns = time.time_ns()
        book_align_ms = max(0.0, (t_send_ns - min(book_ts)) / 1e6) if book_ts else -1.0
        t0_mono = time.perf_counter()
        status = "ERROR"
        err_code = ""
        rfq_id = ""
        cond_id = ""
        exch_ms = 0
        mm_price_e6 = 0
        mm_maker_e6 = 0
        mm_taker_e6 = 0
        mm_req_e6 = 0
        mm_net_e6 = 0

        try:
            resp = await self._client.post(url, content=body.encode("utf-8"), headers=headers)
            rtt_ms = (time.perf_counter() - t0_mono) * 1000.0
            recv_ns = time.time_ns()

            data: dict[str, Any] = {}
            try:
                parsed = resp.json()
                if isinstance(parsed, dict):
                    data = parsed
            except ValueError:
                data = {}

            if resp.status_code == 429:
                retry_hdr = resp.headers.get("Retry-After")
                retry_s = float(retry_hdr) if retry_hdr and retry_hdr.isdigit() else None
                backoff_s = self.rate_limiter.record_rate_limited(retry_after_s=retry_s)
                err_code = str(data.get("code") or "RATE_LIMITED")
                status = "ERROR"
                log.warning(
                    "Probe hit HTTP 429 (%s); backing off %.1fs to stay under 15/min cap.",
                    err_code,
                    backoff_s,
                )
            elif resp.status_code != 200:
                err_code = str(data.get("code") or f"HTTP_{resp.status_code}")
                status = "ERROR"
                log.warning(
                    "Probe HTTP %d code=%s error=%s",
                    resp.status_code,
                    err_code,
                    data.get("error") or resp.text[:200],
                )
            else:
                self.rate_limiter.record_success()
                rfq_id = str(data.get("rfq_id") or "")
                req_obj = data.get("request") if isinstance(data.get("request"), dict) else {}
                cond_id = str(req_obj.get("condition_id") or "")
                try:
                    exch_ms = int(req_obj.get("created_at") or 0)
                except (TypeError, ValueError):
                    exch_ms = 0

                api_status = str(data.get("status") or "").upper()
                quote_obj = data.get("quote") if isinstance(data.get("quote"), dict) else None
                err_obj = data.get("error") if isinstance(data.get("error"), dict) else None

                if api_status == "AWAITING_REQUESTER_ACCEPTANCE" and quote_obj is not None:
                    mm_price_e6 = decimal_str_to_e6(quote_obj.get("blended_price_e6") or 0)
                    mm_maker_e6 = decimal_str_to_e6(quote_obj.get("maker_amount_e6") or 0)
                    mm_taker_e6 = decimal_str_to_e6(quote_obj.get("taker_amount_e6") or 0)
                    mm_req_e6 = decimal_str_to_e6(quote_obj.get("total_required_e6") or 0)
                    mm_net_e6 = decimal_str_to_e6(quote_obj.get("net_receive_e6") or 0)
                    status = "QUOTED" if mm_price_e6 > 0 else "NO_QUOTES"
                else:
                    err_code = str((err_obj or {}).get("code") or api_status or "FAILED")
                    status = "NO_QUOTES" if err_code == "NO_QUOTES" else "FAILED"
        except Exception as exc:
            rtt_ms = (time.perf_counter() - t0_mono) * 1000.0
            recv_ns = time.time_ns()
            status = "ERROR"
            err_code = type(exc).__name__
            log.warning("Probe request exception: %s", exc)

        # 3. Compute competing MM comparison metrics & implied correlation recovery
        implied_rho: float | None = None
        mm_vs_indep = 0.0
        mm_vs_copula = 0.0
        if status == "QUOTED" and mm_price_e6 > 0:
            mm_p = e6_to_float(mm_price_e6)
            mm_vs_indep = mm_p - ind_p
            mm_vs_copula = mm_p - cop_p
            if len(leg_probs) >= 2:
                implied_rho = recover_implied_correlation(leg_probs, mm_p)

        return (
            ProbeQuoteResult(
                probe_id=probe_id,
                probe_group=spec.probe_group,
                rfq_id=rfq_id,
                condition_id=cond_id,
                leg_position_ids=tuple(m.leg_position_id for m in spec.legs),
                leg_titles=tuple(m.title for m in spec.legs),
                leg_categories=tuple(m.category for m in spec.legs),
                leg_event_ids=tuple(m.event_id for m in spec.legs),
                n_legs=len(spec.legs),
                category_bucket=spec.category_bucket,
                dependence_class=dep_cls,
                direction=spec.direction,
                requested_value_e6=req_val_e6,
                status=status,
                error_code=err_code,
                mm_blended_price_e6=mm_price_e6,
                mm_maker_amount_e6=mm_maker_e6,
                mm_taker_amount_e6=mm_taker_e6,
                mm_total_required_e6=mm_req_e6,
                mm_net_receive_e6=mm_net_e6,
                leg_probs=leg_probs,
                leg_spreads=leg_spreads,
                leg_depths_100=leg_depths,
                leg_book_ages_ms=leg_ages,
                naive_indep_prob=ind_p,
                copula_fair_prob=cop_p,
                model_quote_price=mod_q,
                model_max_abs_corr=max_rho,
                implied_corr_rho=implied_rho,
                mm_vs_indep_diff=mm_vs_indep,
                mm_vs_copula_diff=mm_vs_copula,
                ping_rtt_ms=rtt_ms,
                book_alignment_ms=book_align_ms,
                exchange_ts_ms=exch_ms or (recv_ns // 1_000_000),
                recv_ts_ns=recv_ns,
                session_id=self.session_id,
                corr_uncertainty_charge=float(wf_info["corr_uncertainty_charge"]),
                leg_liquidity_charge=float(wf_info["leg_liquidity_charge"]),
                adverse_selection_charge=float(wf_info["adverse_selection_charge"]),
                base_margin_and_lockup=float(wf_info["base_margin_and_lockup"]),
                inventory_adj=float(wf_info["inventory_adj"]),
                has_waterfall_breakdown=bool(wf_info["has_waterfall_breakdown"]),
            ),
            leg_books,
        )

    async def run_probe_session(
        self,
        *,
        data_dir: str | Path,
        max_probes: int = 20,
        notional_usd: float = 10.0,
        dry_run: bool = False,
        catalog_pages: int = 8,
        seed: int = 42,
        plan: Sequence[ComboProbeSpec] | None = None,
    ) -> list[ProbeQuoteResult]:
        """Discover diverse combos, ping Polymarket Requester API (non-executing), and persist Parquet."""
        if not dry_run:
            ok, msg = validate_requester_eligibility(self.creds)
            if not ok:
                raise RequesterEligibilityError(msg)

        if plan is None:
            from poly_rfq.feeds.catalog import parse_gamma_market_legs

            catalog = MarketCatalog(max_legs=25_000)
            cat_client = CatalogClient(self.cfg.feeds, catalog, http_client=self._client)

            # 1. Fetch highest-volume active Gamma events (includes ALL sibling markets per event
            #    for real correlated SGPs: moneyline + spread + total + BTTS + crypto/politics!)
            ev_url = f"{self.cfg.feeds.gamma_rest_url.rstrip('/')}/events"
            n_ev_pages = min(3, max(1, catalog_pages // 3))
            for pg in range(n_ev_pages):
                try:
                    resp = await self._client.get(
                        ev_url,
                        params={
                            "active": "true",
                            "closed": "false",
                            "limit": 100,
                            "offset": pg * 100,
                            "order": "volume24hr",
                            "ascending": "false",
                        },
                    )
                    resp.raise_for_status()
                    events_list = resp.json()
                    if not isinstance(events_list, list) or not events_list:
                        break
                    for ev in events_list:
                        if not isinstance(ev, dict):
                            continue
                        ev_stub = {
                            "id": ev.get("id"),
                            "seriesSlug": ev.get("seriesSlug") or ev.get("slug"),
                            "category": ev.get("category"),
                            "tags": ev.get("tags") or [],
                            "endDate": ev.get("endDate"),
                            "live": ev.get("live", False),
                        }
                        for m in ev.get("markets") or []:
                            if not isinstance(m, dict):
                                continue
                            if m.get("closed") or str(m.get("comboStatus") or "") != "enabled":
                                continue
                            raw_ps = m.get("outcomePrices")
                            try:
                                ps = (
                                    json.loads(raw_ps)
                                    if isinstance(raw_ps, str)
                                    else (raw_ps or [])
                                )
                                p0 = float(ps[0]) if ps else 0.5
                            except (ValueError, TypeError, json.JSONDecodeError):
                                p0 = 0.5
                            if not (0.06 <= p0 <= 0.94):
                                continue
                            m_copy = dict(m)
                            if not m_copy.get("events"):
                                m_copy["events"] = [ev_stub]
                            for meta, clob_id in parse_gamma_market_legs(m_copy):
                                catalog.upsert_leg(meta, clob_token_id=clob_id)
                except Exception as exc:
                    log.warning("Gamma /events page %d fetch failed (%s)", pg, exc)
                    break

            # 2. Supplement with non-sports & active markets from `/v1/rfq/combo-markets`
            cm_url = f"{self.cfg.feeds.combos_rest_url.rstrip('/')}/v1/rfq/combo-markets"
            extra_pids: list[str] = []
            cursor: str | None = None
            for _ in range(min(4, max(1, catalog_pages))):
                params: dict[str, Any] = {"limit": 100}
                if cursor:
                    params["cursor"] = cursor
                try:
                    resp = await self._client.get(cm_url, params=params)
                    resp.raise_for_status()
                    payload_cm = resp.json()
                    batch_m = payload_cm.get("markets", []) if isinstance(payload_cm, dict) else []
                    for m in batch_m:
                        if m.get("pending"):
                            continue
                        pids = [str(x) for x in (m.get("position_ids") or [])]
                        prices = m.get("outcome_prices") or []
                        try:
                            p0 = float(prices[0]) if prices else 0.5
                        except (TypeError, ValueError):
                            p0 = 0.5
                        if pids and 0.06 <= p0 <= 0.94 and catalog.get_leg(pids[0]) is None:
                            extra_pids.append(pids[0])
                    nxt = payload_cm.get("next_cursor") if isinstance(payload_cm, dict) else None
                    if not nxt or nxt == cursor or not batch_m:
                        break
                    cursor = str(nxt)
                except Exception as exc:
                    log.debug("Supplementary combo-markets scan failed (%s)", exc)
                    break
            if extra_pids:
                await cat_client.resolve_position_ids(extra_pids[:80])

            # 3. Sample a category-balanced pool of resolved legs to fetch live CLOB REST books
            all_legs = catalog.all_legs()
            by_ev_all: dict[str, list[LegMeta]] = defaultdict(list)
            by_cat_all: dict[str, list[LegMeta]] = defaultdict(list)
            for lm in all_legs:
                if lm.event_id:
                    by_ev_all[lm.event_id].append(lm)
                by_cat_all[lm.category or "other"].append(lm)

            pool_legs: list[LegMeta] = []
            # Multi-subtype same-event clusters first (real correlated SGPs!)
            for ev_legs in by_ev_all.values():
                if len({m.subtype for m in ev_legs}) >= 2 and len(pool_legs) < 120:
                    # Pick 1 leg per distinct subtype inside the event (up to 4)
                    seen_sub: set[str] = set()
                    for m in ev_legs:
                        if m.subtype not in seen_sub:
                            seen_sub.add(m.subtype)
                            pool_legs.append(m)
                            if len(seen_sub) >= 4:
                                break
            for cat in ("crypto", "politics", "geopolitics", "finance", "sports", "other"):
                pool_legs.extend(by_cat_all.get(cat, [])[:35])

            cand_pairs = list(
                dict.fromkeys(
                    (m.leg_position_id, catalog.get_clob_token_id(m.leg_position_id))
                    for m in pool_legs
                    if catalog.has_clob_mapping(m.leg_position_id)
                )
            )[:200]
            initial_books = await fetch_clob_books_batch(
                self._client,
                self.cfg.feeds.clob_rest_url,
                cand_pairs,
                max_concurrency=16,
            )
            plan_list = build_diverse_probe_plan(
                catalog,
                initial_books,
                self.cfg,
                max_probes=max_probes,
                notional_usd=notional_usd,
                seed=seed,
            )
        else:
            plan_list = list(plan)[:max_probes]

        if not plan_list:
            log.warning("No eligible combos found to probe.")
            return []

        spool = RotatingJsonlSpool(
            data_dir=data_dir,
            rotate_minutes=self.cfg.storage.rotate_minutes,
            min_free_gib=self.cfg.storage.min_free_gib,
            writer_tag=f"prb_{uuid.uuid4().hex[:6]}",
            spool_subdir="_probe_live",
        )
        results: list[ProbeQuoteResult] = []
        try:
            for idx, spec in enumerate(plan_list, 1):
                res, books = await self.probe_combo(spec, dry_run=dry_run)
                results.append(res)
                if not dry_run:
                    spool.write("probe_quotes", res.to_parquet_record(), ts_ns=res.recv_ts_ns)
                    for book in books.values():
                        snap = leg_book_to_snapshot_record(
                            book, now_ns=res.recv_ts_ns, trigger="probe_ping"
                        )
                        spool.write("leg_snapshots", snap, ts_ns=res.recv_ts_ns)
                mm_str = (
                    f"{e6_to_float(res.mm_blended_price_e6):.4f}"
                    if res.mm_blended_price_e6 > 0
                    else res.error_code or res.status
                )
                rho_str = (
                    f"{res.implied_corr_rho:+.2f}" if res.implied_corr_rho is not None else "n/a"
                )
                log.info(
                    "[%d/%d] %s (%s, %s, %dL): indep=%.4f copula=%.4f mm=%s (Δind=%+.2f¢) imp_rho=%s rtt=%.0fms",
                    idx,
                    len(plan_list),
                    spec.probe_group,
                    res.category_bucket,
                    res.dependence_class,
                    res.n_legs,
                    res.naive_indep_prob,
                    res.copula_fair_prob,
                    mm_str,
                    res.mm_vs_indep_diff * 100.0 if res.status == "QUOTED" else 0.0,
                    rho_str,
                    res.ping_rtt_ms,
                )
                # Abort early if venue rejects credentials or wallet signature type fatally
                if res.error_code in (
                    "UNSUPPORTED_REQUESTER_SIGNATURE_TYPE",
                    "UNAUTHENTICATED",
                    "ADDRESS_MISMATCH",
                ):
                    log.error(
                        "Stopping probe session early due to terminal requester auth/wallet error: %s",
                        res.error_code,
                    )
                    break
        finally:
            spool.close()

        if not dry_run:
            worker = ParquetCompactionWorker(
                data_dir=data_dir,
                rotate_minutes=self.cfg.storage.rotate_minutes,
                batch_rows=self.cfg.storage.batch_rows,
                zstd_level=self.cfg.storage.zstd_level,
                min_free_gib=self.cfg.storage.min_free_gib,
                close_grace_seconds=0.0,
                spool_subdir="_probe_live",
            )
            stats = worker.compact_once(include_current=True)
            log.info(
                "Compacted probe session Parquet into %s/normalized/probe_quotes (rows=%d).",
                data_dir,
                stats.rows_written,
            )
        return results
