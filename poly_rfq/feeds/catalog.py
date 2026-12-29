"""Polymarket Combos Catalog, Gamma leg metadata, settlement poller, and Data API client.

Maintains a bounded in-memory index mapping Exchange v3 `leg_position_id` <-> CLOB `clob_token_id`
and normalized `LegMeta` (category, subtype, entity, event_id, neg_risk_market_id, tags, end_ts_ms).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any

import httpx

from poly_rfq.config import FeedsConfig
from poly_rfq.fixed_point import multiplicative_settlement
from poly_rfq.pricing.physics import extract_match_key, parse_clean_line
from poly_rfq.types import LegMeta, Settlement

log = logging.getLogger(__name__)

_SPORTS_KEYWORDS = (
    "nba",
    "nfl",
    "nhl",
    "mlb",
    "ncaa",
    "cfb",
    "soccer",
    "epl",
    "ucl",
    "mls",
    "ufc",
    "mma",
    "tennis",
    "atp",
    "wta",
    "itf",
    "golf",
    "pga",
    "cs2",
    "counter-strike",
    "dota",
    "lol",
    "valorant",
    "rocket-league",
    "esports",
    "basketball",
    "football",
    "baseball",
    "hockey",
    "boxing",
    "f1",
    "formula-1",
    "cricket",
    "rugby",
)
_CRYPTO_KEYWORDS = (
    "bitcoin",
    "btc",
    "ethereum",
    "eth",
    "solana",
    "sol",
    "crypto",
    "xrp",
    "doge",
    "bnb",
    "token",
    "coinbase",
    "microstrategy",
)
_GEOPOLITICS_KEYWORDS = (
    "iran",
    "israel",
    "ukraine",
    "russia",
    "china",
    "taiwan",
    "nato",
    "ceasefire",
    "invade",
    "military",
    "war",
    "strike",
    "geopolitics",
    "middle-east",
    "north-korea",
    "tariff",
    "sanction",
)
_POLITICS_KEYWORDS = (
    "election",
    "president",
    "senate",
    "house",
    "congress",
    "trump",
    "biden",
    "democrat",
    "republican",
    "governor",
    "mayor",
    "prime-minister",
    "parliament",
    "vote",
    "nominee",
    "fed",
    "fomc",
    "rate-cut",
    "cabinet",
)


def _parse_json_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            return [s]
    return [val]


def _parse_iso_ms(val: Any) -> int:
    if not val:
        return 0
    if isinstance(val, (int, float)):
        v = int(val)
        return v * 1000 if v < 10_000_000_000 else v
    s = str(val).strip()
    if not s:
        return 0
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        elif s.endswith("+00"):
            s = s + ":00"
        return int(datetime.fromisoformat(s).timestamp() * 1000)
    except ValueError:
        return 0


_SEVEN_DAYS_MS = 7 * 86_400_000
_TENNIS_SHIFT_MIN_MS = int(5.5 * 86_400_000)
_TENNIS_SHIFT_MAX_MS = int(8.5 * 86_400_000)


def _compute_causal_kickoff_ms(market: dict[str, Any], ev0: dict[str, Any], category: str) -> int:
    """Resolve causal match kickoff time for sports legs (Gamma's `endDate` is +6h esports / +7d tennis)."""
    end_date_ms = _parse_iso_ms(market.get("endDate") or ev0.get("endDate"))
    if category != "sports":
        return end_date_ms
    starts = [
        ts
        for ts in (
            _parse_iso_ms(market.get("gameStartTime")),
            _parse_iso_ms(market.get("eventStartTime")),
            _parse_iso_ms(ev0.get("startTime")),
        )
        if ts > 0
    ]
    if not starts:
        return end_date_ms
    raw_start = min(starts)
    if end_date_ms > 0:
        diff = end_date_ms - raw_start
        if _TENNIS_SHIFT_MIN_MS <= diff <= _TENNIS_SHIFT_MAX_MS:
            # Tennis markets set endDate = scheduled_start + 7d; min avoids post-delay lookahead.
            return min(raw_start, end_date_ms - _SEVEN_DAYS_MS)
        if end_date_ms < raw_start:
            return end_date_ms
    return raw_start


def infer_category(
    *,
    raw_category: str = "",
    sports_market_type: str = "",
    slug: str = "",
    title: str = "",
    tags: Sequence[str] = (),
    series_slug: str = "",
) -> str:
    """Classify market into canonical categories: sports, crypto, geopolitics, politics, finance, other."""
    if sports_market_type:
        return "sports"
    haystack = " ".join(
        [raw_category, slug, title, series_slug, " ".join(str(t) for t in tags)]
    ).lower()
    if any(k in haystack for k in _SPORTS_KEYWORDS):
        return "sports"
    if any(k in haystack for k in _CRYPTO_KEYWORDS):
        return "crypto"
    if any(k in haystack for k in _GEOPOLITICS_KEYWORDS):
        return "geopolitics"
    if any(k in haystack for k in _POLITICS_KEYWORDS):
        return "politics"
    if any(k in haystack for k in ("stock", "s&p", "nasdaq", "earnings", "ipo", "gdp", "cpi")):
        return "finance"
    return raw_category.lower().strip() or "other"


def infer_subtype_and_line(
    *,
    sports_market_type: str = "",
    slug: str = "",
    title: str = "",
    category: str = "",
) -> tuple[str, float | None]:
    """Infer market subtype (moneyline/spread/total/prop/strike/binary) and numeric line if any."""
    smt = sports_market_type.lower().strip()
    text = f"{slug} {title}".lower()
    # Clean line parser: avoids '1st Half' -> 1.0 and team years like 'Como 1907' -> 1907.0
    line_val: float | None = parse_clean_line(title, slug)
    if line_val is None and category != "sports":
        m_line = re.search(r"([+-]?\d+(?:\.\d+)?)", title)
        if m_line:
            try:
                line_val = float(m_line.group(1))
            except ValueError:
                line_val = None

    if "odd/even" in text:
        return "odd_even", None
    if "corner" in text and category == "sports":
        return "corners", line_val

    if smt:
        if "spread" in smt or "handicap" in smt:
            return "spread", line_val
        if "total" in smt or "over_under" in smt:
            return "total", line_val
        if "moneyline" in smt or "winner" in smt or smt == "moneyline":
            return "moneyline", None
        if "prop" in smt or "player" in smt or "kills" in smt or "points" in smt:
            return "prop", line_val
        return smt, line_val

    if category == "sports":
        if "both teams to score" in text or "btts" in text:
            return (
                "both_teams_to_score_first_half"
                if ("1st half" in text or "first half" in text)
                else "both_teams_to_score"
            ), None
        if (
            "spread:" in text
            or "-spread-" in slug.lower()
            or "handicap" in text
            or re.search(r"\([+-]\d+(?:\.\d+)?\)", title)
        ):
            return "spread", line_val
        if any(k in text for k in ("o/u", "over/under", "total", "over ", "under ")):
            if any(
                k in title.lower()
                for k in (": points", ": rebounds", ": assists", ": threes", ": yards")
            ):
                return "prop", line_val
            return "total", line_val
        if any(k in text for k in ("win", "beat", " vs ", " vs.", "moneyline", "draw")):
            return "moneyline", None
        return "prop", line_val

    if category == "crypto":
        if any(k in text for k in ("above", "below", "reach", "hit", "price", "$")):
            return "strike", line_val
        return "binary", line_val

    return "binary", line_val


def infer_entity(outcome_side: str, title: str, slug: str, category: str) -> tuple[str, int]:
    """Extract normalized entity token and alignment sign (+1 / -1)."""
    # Strip trailing spread/line numbers like "Lakers -4.5" or "Celtics +3.5" before normalizing
    cleaned_out = re.sub(r"\s*[+-]?\d+(?:\.\d+)?\s*$", "", outcome_side.strip())
    out_norm = re.sub(r"[^a-z0-9]+", "_", (cleaned_out or outcome_side).lower()).strip("_")
    sign = -1 if out_norm in ("no", "under", "even") else 1
    if out_norm and out_norm not in ("yes", "no", "over", "under", "odd", "even"):
        return out_norm, sign
    if category == "crypto":
        low = f"{slug} {title}".lower()
        for coin in ("btc", "bitcoin", "eth", "ethereum", "sol", "solana", "xrp", "doge"):
            if coin in low:
                canonical = {"bitcoin": "btc", "ethereum": "eth", "solana": "sol"}.get(coin, coin)
                return canonical, sign
    slug_tokens = [tok for tok in re.split(r"[^a-z0-9]+", slug.lower()) if len(tok) > 2]
    entity = "_".join(slug_tokens[:3]) if slug_tokens else out_norm or "unknown"
    return entity, sign


def _extract_tags(market: dict[str, Any]) -> tuple[str, ...]:
    tags: set[str] = set()
    for t in _parse_json_list(market.get("tags")):
        if isinstance(t, dict):
            val = t.get("slug") or t.get("label") or t.get("name")
            if val:
                tags.add(str(val).lower().strip())
        elif t:
            tags.add(str(t).lower().strip())
    events = market.get("events") or []
    if isinstance(events, list):
        for ev in events:
            if not isinstance(ev, dict):
                continue
            for key in ("seriesSlug", "category"):
                if ev.get(key):
                    tags.add(str(ev[key]).lower().strip())
            for t in _parse_json_list(ev.get("tags")):
                if isinstance(t, dict):
                    val = t.get("slug") or t.get("label")
                    if val:
                        tags.add(str(val).lower().strip())
                elif t:
                    tags.add(str(t).lower().strip())
    return tuple(sorted(tags))


class MarketCatalog:
    """Bounded in-memory cache of `LegMeta` and `position_id <-> clob_token_id` mappings."""

    def __init__(
        self,
        max_legs: int = 250_000,
        max_tracked_combos: int = 4_000,
        max_priority_combos: int = 10_000,
        max_resolved_legs: int = 150_000,
    ) -> None:
        self.max_legs = max_legs
        self.max_tracked_combos = max_tracked_combos
        self.max_priority_combos = max_priority_combos
        self.max_resolved_legs = max_resolved_legs
        self._legs: OrderedDict[str, LegMeta] = OrderedDict()
        self._pos_to_clob: dict[str, str] = {}
        self._clob_to_pos: dict[str, str] = {}
        self._condition_to_positions: dict[str, list[str]] = {}
        self._match_to_positions: dict[str, set[str]] = {}
        self._resolved_leg_outcomes: OrderedDict[str, float] = OrderedDict()
        self._tracked_combos: OrderedDict[str, tuple[str, ...]] = OrderedDict()
        self._priority_combos: OrderedDict[str, tuple[str, ...]] = OrderedDict()

    def upsert_leg(self, meta: LegMeta, clob_token_id: str = "") -> None:
        pid = str(meta.leg_position_id)
        if pid in self._legs:
            self._legs.move_to_end(pid)
        self._legs[pid] = meta
        clob_id = str(clob_token_id or pid)
        self._pos_to_clob[pid] = clob_id
        self._clob_to_pos[clob_id] = pid
        if meta.leg_condition_id:
            lst = self._condition_to_positions.setdefault(meta.leg_condition_id, [])
            if pid not in lst:
                lst.append(pid)
        mk = extract_match_key(meta)
        self._match_to_positions.setdefault(mk, set()).add(pid)

        while len(self._legs) > self.max_legs:
            old_pid, old_meta = self._legs.popitem(last=False)
            old_mk = extract_match_key(old_meta)
            mset = self._match_to_positions.get(old_mk)
            if mset is not None:
                mset.discard(old_pid)
                if not mset:
                    self._match_to_positions.pop(old_mk, None)
            old_clob = self._pos_to_clob.pop(old_pid, None)
            if old_clob is not None and self._clob_to_pos.get(old_clob) == old_pid:
                self._clob_to_pos.pop(old_clob, None)
            if old_meta.leg_condition_id:
                lst_old = self._condition_to_positions.get(old_meta.leg_condition_id)
                if lst_old is not None:
                    with_removed = [x for x in lst_old if x != old_pid]
                    if with_removed:
                        self._condition_to_positions[old_meta.leg_condition_id] = with_removed
                    else:
                        self._condition_to_positions.pop(old_meta.leg_condition_id, None)

    def get_leg(self, leg_position_id: str) -> LegMeta | None:
        meta = self._legs.get(str(leg_position_id))
        if meta is not None:
            self._legs.move_to_end(str(leg_position_id))
        return meta

    def has_clob_mapping(self, leg_position_id: str) -> bool:
        return str(leg_position_id) in self._pos_to_clob

    def get_clob_token_id(self, leg_position_id: str) -> str:
        return self._pos_to_clob.get(str(leg_position_id), str(leg_position_id))

    def get_position_id_for_clob(self, clob_token_id: str) -> str:
        return self._clob_to_pos.get(str(clob_token_id), str(clob_token_id))

    def all_clob_token_ids(self) -> list[str]:
        return list(self._clob_to_pos.keys())

    def all_legs(self) -> list[LegMeta]:
        return list(self._legs.values())

    def register_combo(
        self,
        condition_id: str,
        leg_position_ids: Sequence[str],
        *,
        priority: bool = False,
    ) -> None:
        if not condition_id or not leg_position_ids:
            return
        legs_t = tuple(str(x) for x in leg_position_ids)
        if priority:
            if condition_id in self._priority_combos:
                self._priority_combos.move_to_end(condition_id)
            self._priority_combos[condition_id] = legs_t
            self._tracked_combos.pop(condition_id, None)
            while len(self._priority_combos) > self.max_priority_combos:
                self._priority_combos.popitem(last=False)
            return

        if condition_id in self._priority_combos:
            return
        if condition_id in self._tracked_combos:
            self._tracked_combos.move_to_end(condition_id)
        self._tracked_combos[condition_id] = legs_t
        while len(self._tracked_combos) > self.max_tracked_combos:
            self._tracked_combos.popitem(last=False)

    def tracked_combos(self) -> dict[str, tuple[str, ...]]:
        # Priority (traded) combos come first so settlement polling always checks them first
        out = dict(self._priority_combos)
        out.update(self._tracked_combos)
        return out

    def record_leg_resolution(self, leg_position_id: str, outcome: float) -> None:
        pid = str(leg_position_id)
        if pid in self._resolved_leg_outcomes:
            self._resolved_leg_outcomes.move_to_end(pid)
        self._resolved_leg_outcomes[pid] = float(outcome)
        while len(self._resolved_leg_outcomes) > self.max_resolved_legs:
            self._resolved_leg_outcomes.popitem(last=False)

    def get_positions_for_condition(self, condition_id: str) -> list[str]:
        return list(self._condition_to_positions.get(str(condition_id), ()))

    def get_complement_position_id(self, leg_position_id: str) -> str | None:
        """Return the opposite outcome token ID for a binary market condition (exact 2-token pair)."""
        pid = str(leg_position_id)
        meta = self._legs.get(pid)
        if meta is None or not meta.leg_condition_id:
            return None
        lst = self._condition_to_positions.get(meta.leg_condition_id)
        if lst is None or len(lst) != 2:
            return None
        other = lst[1] if lst[0] == pid else (lst[0] if lst[1] == pid else None)
        return other if (other and other in self._legs) else None

    def get_legs_for_match(self, match_key: str) -> list[LegMeta]:
        pids = self._match_to_positions.get(match_key)
        if not pids:
            return []
        return [self._legs[p] for p in pids if p in self._legs]

    def get_leg_resolution(self, leg_position_id: str) -> float | None:
        return self._resolved_leg_outcomes.get(str(leg_position_id))

    def __len__(self) -> int:
        return len(self._legs)


def parse_gamma_market_legs(market: dict[str, Any]) -> list[tuple[LegMeta, str]]:
    """Parse one Gamma market payload into `(LegMeta, clob_token_id)` pairs (one per outcome)."""
    pos_ids = [
        str(x) for x in _parse_json_list(market.get("positionIds") or market.get("position_ids"))
    ]
    clob_ids = [str(x) for x in _parse_json_list(market.get("clobTokenIds"))]
    outcomes = [str(x) for x in _parse_json_list(market.get("outcomes"))]
    if not pos_ids and clob_ids:
        pos_ids = list(clob_ids)
    if not pos_ids:
        return []

    events = market.get("events") or []
    ev0 = events[0] if isinstance(events, list) and events and isinstance(events[0], dict) else {}
    event_id = str(ev0.get("id") or market.get("onchainEventId") or market.get("conditionId") or "")
    series_slug = str(ev0.get("seriesSlug") or "")
    neg_risk_id = str(market.get("negRiskMarketID") or market.get("neg_risk_market_id") or "")
    slug = str(market.get("slug") or "")
    title = str(market.get("question") or market.get("title") or slug)
    smt = str(market.get("sportsMarketType") or "")
    tags = _extract_tags(market)
    category = infer_category(
        raw_category=str(market.get("category") or ev0.get("category") or ""),
        sports_market_type=smt,
        slug=slug,
        title=title,
        tags=tags,
        series_slug=series_slug,
    )
    subtype, line_val = infer_subtype_and_line(
        sports_market_type=smt,
        slug=slug,
        title=title,
        category=category,
    )
    end_ts_ms = _compute_causal_kickoff_ms(market, ev0, category)
    combo_status = str(
        market.get("comboStatus") or ("pending" if market.get("pending") else "enabled")
    )
    # Only mark live when Gamma explicitly flags the event as live in-play (pre-game sports have gameId days ahead)
    is_live = bool(ev0.get("live"))
    cond_id = str(market.get("conditionId") or market.get("condition_id") or "")

    out: list[tuple[LegMeta, str]] = []
    for idx, pid in enumerate(pos_ids):
        clob_id = clob_ids[idx] if idx < len(clob_ids) else pid
        outcome_label = outcomes[idx] if idx < len(outcomes) else ("YES" if idx == 0 else "NO")
        entity, sign = infer_entity(outcome_label, title, slug, category)
        meta = LegMeta(
            leg_position_id=pid,
            leg_condition_id=cond_id,
            outcome_side=outcome_label,
            event_id=event_id,
            neg_risk_market_id=neg_risk_id,
            category=category,
            subtype=subtype,
            entity=entity,
            direction_sign=sign,
            line_value=line_val,
            slug=slug,
            title=title,
            tags=tags,
            combo_status=combo_status,
            end_ts_ms=end_ts_ms,
            is_live=is_live,
            half_split_prob=0.0,
        )
        out.append((meta, clob_id))
    return out


def parse_combo_catalog_market_legs(market: dict[str, Any]) -> list[tuple[LegMeta, str]]:
    """Parse one `/v1/rfq/combo-markets` entry (fallback before Gamma enrichment)."""
    pos_ids = [str(x) for x in _parse_json_list(market.get("position_ids"))]
    outcomes = [str(x) for x in _parse_json_list(market.get("outcomes"))]
    if not pos_ids:
        return []
    cond_id = str(market.get("condition_id") or "")
    slug = str(market.get("slug") or "")
    title = str(market.get("title") or slug)
    tags = tuple(sorted(str(t).lower().strip() for t in _parse_json_list(market.get("tags")) if t))
    category = infer_category(slug=slug, title=title, tags=tags)
    subtype, line_val = infer_subtype_and_line(slug=slug, title=title, category=category)
    combo_status = "pending" if market.get("pending") else "enabled"
    event_id = str(market.get("event_id") or cond_id or slug)
    out: list[tuple[LegMeta, str]] = []
    for idx, pid in enumerate(pos_ids):
        outcome_label = outcomes[idx] if idx < len(outcomes) else ("YES" if idx == 0 else "NO")
        entity, sign = infer_entity(outcome_label, title, slug, category)
        meta = LegMeta(
            leg_position_id=pid,
            leg_condition_id=cond_id,
            outcome_side=outcome_label,
            event_id=event_id,
            category=category,
            subtype=subtype,
            entity=entity,
            direction_sign=sign,
            line_value=line_val,
            slug=slug,
            title=title,
            tags=tags,
            combo_status=combo_status,
        )
        out.append((meta, pid))
    return out


def extract_gamma_resolution(market: dict[str, Any]) -> dict[str, float]:
    """Extract resolved leg outcomes (0, 1, 0.5, or LFMP in [0, 1]) from a closed Gamma market."""
    if not market.get("closed"):
        return {}
    pos_ids = [
        str(x) for x in _parse_json_list(market.get("positionIds") or market.get("position_ids"))
    ]
    if not pos_ids:
        pos_ids = [str(x) for x in _parse_json_list(market.get("clobTokenIds"))]
    raw_prices = _parse_json_list(market.get("outcomePrices"))
    if len(pos_ids) != len(raw_prices) or not pos_ids:
        return {}
    resolved: dict[str, float] = {}
    parsed_vals: list[float] = []
    for p in raw_prices:
        try:
            v = float(p)
        except (TypeError, ValueError):
            return {}
        if not (0.0 <= v <= 1.0):
            return {}
        parsed_vals.append(v)

    # Confirm settlement has finalized (binary 0/1, 0.5/0.5 split, or explicit resolved status)
    uma_status = str(market.get("umaResolutionStatus") or "").lower()
    is_final_binary = all(v <= 1e-6 or v >= 1.0 - 1e-6 for v in parsed_vals)
    is_final_half = all(abs(v - 0.5) <= 1e-4 for v in parsed_vals)
    if not (is_final_binary or is_final_half or uma_status == "resolved"):
        return {}

    for pid, v in zip(pos_ids, parsed_vals, strict=True):
        if v <= 1e-6:
            resolved[pid] = 0.0
        elif v >= 1.0 - 1e-6:
            resolved[pid] = 1.0
        elif abs(v - 0.5) <= 1e-4:
            resolved[pid] = 0.5
        else:
            resolved[pid] = round(v, 6)
    return resolved


def extract_clob_resolution(event: dict[str, Any]) -> dict[str, float]:
    """Map CLOB asset IDs to exact payouts without guessing an outcome order."""
    assets_ids = [str(x) for x in _parse_json_list(event.get("assets_ids"))]
    winning_id = str(event.get("winning_asset_id") or "")
    # A voided market can have an empty winning_asset_id and a message such
    # as "Over: 0.5, Under: 0.5". Unequal fractions require Gamma's ID mapping.
    split = (
        not winning_id
        and len(set(assets_ids)) == len(assets_ids) == 2
        and re.fullmatch(
            r"[^,]+:\s*0\.50*\s*,\s*[^,]+:\s*0\.50*",
            str(event.get("winning_outcome") or "").strip(),
        )
        is not None
    )
    if not split and (not winning_id or winning_id not in assets_ids):
        return {}
    return {asset: 0.5 if split else float(asset == winning_id) for asset in assets_ids}


class CatalogClient:
    """Async REST client for Combos Catalog, Gamma keyset discovery, settlement polling, and Data API."""

    def __init__(
        self,
        config: FeedsConfig,
        catalog: MarketCatalog,
        *,
        on_leg_metadata: Callable[[LegMeta, int], None] | None = None,
        on_settlement: Callable[[Settlement], None] | None = None,
        on_leg_resolved: Callable[[str, float], None] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.catalog = catalog
        self.on_leg_metadata = on_leg_metadata
        self.on_settlement = on_settlement
        self.on_leg_resolved = on_leg_resolved
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(15.0, connect=10.0),
            headers={"User-Agent": "poly-rfq-maker/0.1"},
        )
        self._in_flight_resolve: set[str] = set()
        self._not_found_until: dict[str, float] = {}
        self._emitted_settlements: OrderedDict[str, None] = OrderedDict()
        self._poll_cursor: int = 0
        self._open_poll_cursor: int = 0

    def _record_resolution(self, pid: str, outcome: float) -> bool:
        """Deliver a known leg once, regardless of which feed learned it first."""
        previous = self.catalog.get_leg_resolution(pid)
        if previous is not None:
            if previous != outcome:
                log.warning("Conflicting settlement for leg %s, retaining original outcome", pid)
            return False
        self.catalog.record_leg_resolution(pid, outcome)
        if self.on_leg_resolved is not None:
            self.on_leg_resolved(pid, outcome)
        return True

    async def close(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    async def fetch_gamma_combo_markets(self, max_pages: int = 25) -> list[tuple[LegMeta, str]]:
        """Paginate Gamma `/markets/keyset?closed=false&combo_status=enabled&limit=100`."""
        discovered: list[tuple[LegMeta, str]] = []
        cursor: str | None = None
        url = f"{self.config.gamma_rest_url.rstrip('/')}/markets/keyset"
        for _ in range(max_pages):
            params: dict[str, Any] = {
                "closed": "false",
                "combo_status": "enabled",
                "limit": 100,
            }
            if cursor:
                params["after_cursor"] = cursor
            resp = await self._client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            markets = data.get("markets", []) if isinstance(data, dict) else []
            now_ns = time.time_ns()
            for m in markets:
                for meta, clob_id in parse_gamma_market_legs(m):
                    self.catalog.upsert_leg(meta, clob_token_id=clob_id)
                    discovered.append((meta, clob_id))
                    if self.on_leg_metadata is not None:
                        self.on_leg_metadata(meta, now_ns)
            next_cursor = data.get("next_cursor") if isinstance(data, dict) else None
            if not next_cursor or next_cursor == cursor or not markets:
                break
            cursor = str(next_cursor)
        return discovered

    async def fetch_combo_catalog(self, max_pages: int = 20) -> list[tuple[LegMeta, str]]:
        """Paginate `GET /v1/rfq/combo-markets` (`limit <= 100`) for tags/titles/status."""
        discovered: list[tuple[LegMeta, str]] = []
        cursor: str | None = None
        url = f"{self.config.combos_rest_url.rstrip('/')}/v1/rfq/combo-markets"
        for _ in range(max_pages):
            params: dict[str, Any] = {"limit": 100}
            if cursor:
                params["cursor"] = cursor
            resp = await self._client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            markets = data.get("markets", []) if isinstance(data, dict) else []
            now_ns = time.time_ns()
            for m in markets:
                for meta, clob_id in parse_combo_catalog_market_legs(m):
                    existing = self.catalog.get_leg(meta.leg_position_id)
                    if existing is not None:
                        # Merge richer tags from combo-markets while preserving Gamma clob_token_id/event_id
                        merged_tags = tuple(sorted(set(existing.tags) | set(meta.tags)))
                        category = (
                            meta.category if existing.category == "other" else existing.category
                        )
                        if merged_tags != existing.tags or category != existing.category:
                            updated = replace(existing, tags=merged_tags, category=category)
                            self.catalog.upsert_leg(
                                updated, self.catalog.get_clob_token_id(updated.leg_position_id)
                            )
                            if self.on_leg_metadata:
                                self.on_leg_metadata(updated, now_ns)
                        continue
                    self.catalog.upsert_leg(meta, clob_token_id=clob_id)
                    discovered.append((meta, clob_id))
                    if self.on_leg_metadata is not None:
                        self.on_leg_metadata(meta, now_ns)
            next_cursor = data.get("next_cursor") if isinstance(data, dict) else None
            if not next_cursor or next_cursor == cursor or not markets:
                break
            cursor = str(next_cursor)
        return discovered

    async def resolve_position_ids(self, position_ids: Sequence[str]) -> list[tuple[LegMeta, str]]:
        """Off-hot-path Gamma lookup for unseen or pending `leg_position_ids`."""
        now_m = time.monotonic()
        to_fetch = list(
            dict.fromkeys(
                str(pid)
                for pid in position_ids
                if str(pid) not in self._in_flight_resolve
                and self.catalog.get_leg(str(pid)) is None
                and self._not_found_until.get(str(pid), 0.0) <= now_m
            )
        )
        if not to_fetch:
            return []

        for pid in to_fetch:
            self._in_flight_resolve.add(pid)

        resolved: list[tuple[LegMeta, str]] = []
        found_pids: set[str] = set()
        has_new_outcomes = False
        url = f"{self.config.gamma_rest_url.rstrip('/')}/markets/keyset"
        try:
            # Batch up to 20 unique position_ids per Gamma query
            for i in range(0, len(to_fetch), 20):
                chunk = to_fetch[i : i + 20]
                params = [("position_ids", pid) for pid in chunk]
                resp = await self._client.get(url, params=params)
                resp.raise_for_status()
                data = resp.json()
                markets = data.get("markets", []) if isinstance(data, dict) else []
                now_ns = time.time_ns()
                for m in markets:
                    for meta, clob_id in parse_gamma_market_legs(m):
                        self.catalog.upsert_leg(meta, clob_token_id=clob_id)
                        resolved.append((meta, clob_id))
                        found_pids.add(meta.leg_position_id)
                        if self.on_leg_metadata is not None:
                            self.on_leg_metadata(meta, now_ns)
                    for rpid, outcome in extract_gamma_resolution(m).items():
                        has_new_outcomes |= self._record_resolution(rpid, outcome)
            # Suppress repeated Gamma queries for unfound IDs for 10 minutes (bounded cache)
            if len(self._not_found_until) > 20_000:
                self._not_found_until.clear()
            for pid in to_fetch:
                if pid not in found_pids:
                    self._not_found_until[pid] = now_m + 600.0
        except Exception as exc:
            log.warning("Background Gamma resolution failed for %d ids: %s", len(to_fetch), exc)
        finally:
            for pid in to_fetch:
                self._in_flight_resolve.discard(pid)
        if has_new_outcomes:
            self.emit_ready_settlements()
        return resolved

    def emit_ready_settlements(
        self,
        *,
        now_ns: int | None = None,
        open_combos: Mapping[str, tuple[str, ...]] | None = None,
    ) -> list[Settlement]:
        """Emit multiplicative Settlements for any tracked combos whose legs have all resolved."""
        tracked = self.catalog.tracked_combos()
        if open_combos:
            tracked.update(open_combos)
        emitted: list[Settlement] = []
        ts_ns = time.time_ns() if now_ns is None else now_ns
        ts_ms = ts_ns // 1_000_000
        for cond_id, leg_ids in tracked.items():
            if cond_id in self._emitted_settlements:
                continue
            outcomes = [self.catalog.get_leg_resolution(pid) for pid in leg_ids]
            if any(o is None for o in outcomes):
                continue
            concrete = [float(o) for o in outcomes if o is not None]
            payout_yes, payout_no, mode = multiplicative_settlement(concrete)
            settlement = Settlement(
                condition_id=cond_id,
                leg_position_ids=leg_ids,
                leg_outcomes=tuple(concrete),
                payout_yes=payout_yes,
                payout_no=payout_no,
                settlement_mode=mode,
                resolved_at_ms=ts_ms,
                recv_ts_ns=ts_ns,
            )
            self._emitted_settlements[cond_id] = None
            while len(self._emitted_settlements) > 20_000:
                self._emitted_settlements.popitem(last=False)
            emitted.append(settlement)
            if self.on_settlement is not None:
                self.on_settlement(settlement)
        return emitted

    def record_clob_market_resolved(
        self, event: dict[str, Any], recv_ts_ns: int
    ) -> list[Settlement]:
        """Record binary wins and explicit equal splits from CLOB resolution frames."""
        outcomes = extract_clob_resolution(event)
        if not outcomes:
            return []
        for clob_id, outcome in outcomes.items():
            pid = self.catalog.get_position_id_for_clob(clob_id)
            self._record_resolution(pid, outcome)
            if clob_id != pid:
                self.catalog.record_leg_resolution(clob_id, outcome)
        return self.emit_ready_settlements(now_ns=recv_ts_ns)

    async def poll_settlements(
        self,
        *,
        max_batches: int = 40,
        open_combos: Mapping[str, tuple[str, ...]] | None = None,
    ) -> list[Settlement]:
        """Poll held positions before the rotating sample of market-wide requests."""
        tracked = self.catalog.tracked_combos()
        if not tracked and not open_combos:
            return []

        now_ms = time.time_ns() // 1_000_000
        held = dict.fromkeys(
            pid
            for ids in (open_combos or {}).values()
            for pid in ids
            if self.catalog.get_leg_resolution(pid) is None
        )
        due_pids: list[str] = []
        other_pids: list[str] = []
        for cond_id, leg_ids in tracked.items():
            if cond_id in self._emitted_settlements:
                continue
            for pid in leg_ids:
                if pid in held or self.catalog.get_leg_resolution(pid) is not None:
                    continue
                meta = self.catalog.get_leg(pid)
                # Prioritize legs already past scheduled endDate or with unknown expiry
                if meta is None or meta.end_ts_ms == 0 or meta.end_ts_ms <= now_ms + 300_000:
                    due_pids.append(pid)
                else:
                    other_pids.append(pid)

        unique_due = list(dict.fromkeys(due_pids))
        unique_other = list(dict.fromkeys(other_pids))
        budget = max(0, max_batches * 20)
        # Traded combos can be evicted from the catalog before the final leg resolves.
        # Keep the snapshot of open fills separate and rotate if it exceeds one poll.
        held_pids = list(held)
        if len(held_pids) > budget:
            start = self._open_poll_cursor % len(held_pids)
            held_pids = (held_pids[start:] + held_pids[:start])[:budget]
            self._open_poll_cursor = (start + budget) % len(held)
        max_pids = budget - len(held_pids)
        if not max_pids:
            unique_pids = []
        elif len(unique_due) >= max_pids:
            start = self._poll_cursor % len(unique_due)
            rotated = unique_due[start:] + unique_due[:start]
            unique_pids = rotated[:max_pids]
            self._poll_cursor = (start + max_pids) % len(unique_due)
        else:
            rem = max_pids - len(unique_due)
            unique_pids = unique_due + unique_other[:rem]

        unique_pids = held_pids + unique_pids
        url = f"{self.config.gamma_rest_url.rstrip('/')}/markets/keyset"
        for i in range(0, len(unique_pids), 20):
            chunk = unique_pids[i : i + 20]
            try:
                params = [("closed", "true"), ("limit", "100")]
                params.extend(("position_ids", p) for p in chunk)
                resp = await self._client.get(url, params=params)
                resp.raise_for_status()
                data = resp.json()
                markets = data.get("markets", []) if isinstance(data, dict) else []
                for m in markets:
                    for pid, outcome in extract_gamma_resolution(m).items():
                        self._record_resolution(pid, outcome)
            except Exception as exc:
                log.warning("Settlement poll batch failed: %s", exc)
                await asyncio.sleep(0.2)

        return self.emit_ready_settlements(open_combos=open_combos)

    async def fetch_data_api_positions(
        self,
        user_address: str,
        *,
        status: str | None = None,
        updated_after_s: int | None = None,
        size_threshold: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Query Data API `/v2/positions/combos` respecting venue quirks (Footgun #13).

        - `status=REDEEMABLE` cannot be combined with other statuses.
        - `updated_after` is inclusive Unix seconds (callers must upsert by `(combo_condition_id, combo_position_id)`).
        - `sizeThreshold=0` prevents hiding open dust `< 0.001` shares.
        """
        url = f"{self.config.data_api_url.rstrip('/')}/v2/positions/combos"
        params: dict[str, Any] = {"user": user_address, "sizeThreshold": size_threshold}
        if status:
            params["status"] = status
        if updated_after_s is not None:
            params["updated_after"] = int(updated_after_s)
        resp = await self._client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return list(data.get("positions", data.get("data", [])))
        return []

    async def fetch_data_api_activity(
        self,
        user_address: str,
        condition_ids: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Query Data API `/v2/activity/combos` respecting the 20-condition batch limit."""
        url = f"{self.config.data_api_url.rstrip('/')}/v2/activity/combos"
        if not condition_ids:
            resp = await self._client.get(url, params={"user": user_address})
            resp.raise_for_status()
            data = resp.json()
            return (
                data if isinstance(data, list) else list(data.get("activity", data.get("data", [])))
            )

        results: list[dict[str, Any]] = []
        for i in range(0, len(condition_ids), 20):
            chunk = list(condition_ids[i : i + 20])
            params: list[tuple[str, str]] = [("user", user_address)] + [
                ("condition", cid) for cid in chunk
            ]
            resp = await self._client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            batch = (
                data if isinstance(data, list) else list(data.get("activity", data.get("data", [])))
            )
            results.extend(batch)
        return results
