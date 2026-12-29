"""Official Polymarket historical CLOB candle (1m / 5m) & Gamma settlement ingestor (zero third-party vendors).

Uses strictly official Polymarket public REST APIs:
  - Gamma API (`https://gamma-api.polymarket.com/events?closed=true`) for resolved multi-market
    events, leg metadata, Exchange v3 `positionIds`, Soccer `-more-markets` sibling markets, and
    exact binary / 0.5 / LFMP settlements.
  - CLOB API (`https://clob.polymarket.com/prices-history?fidelity=5` or `fidelity=1`) for
    historical mid-price bars strictly prior to event resolution.

Outputs directly into `poly-rfq-maker`'s normalized Parquet tables (`leg_metadata`, `leg_snapshots`,
`settlements`, `rfq_requests`, `rfq_legs`, `rfq_trades`) via `ingest_external_bar_archive()` so the
exact same pure `QuoteEngine`, `CorrelationEstimator`, `RiskManager`, and `ReplayEngine` execute on
100% real historical Polymarket prices and realized settlements.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import gc
import hashlib
import json
import logging
import math
import os
import random
import shutil
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from poly_rfq.feeds.catalog import (
    _parse_iso_ms,
    _parse_json_list,
    extract_gamma_resolution,
    parse_gamma_market_legs,
)
from poly_rfq.fixed_point import float_to_e6, multiplicative_settlement
from poly_rfq.storage.parquet_worker import (
    CompactionStats,
    ingest_external_bar_archive,
    load_parquet_table,
)
from poly_rfq.types import LegMeta

log = logging.getLogger(__name__)

GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
CLOB_PRICES_HISTORY_URL = "https://clob.polymarket.com/prices-history"
MAX_1M_CHUNK_SECONDS = 13 * 86_400  # Official CLOB 1m endpoint handles <=14d cleanly per request

# Default category-level empirical half-spreads & $100 depths (overridden from data/live if present)
DEFAULT_SPREAD_PRIORS: dict[str, tuple[float, float]] = {
    "sports": (0.020, 400.0),
    "crypto": (0.022, 350.0),
    "politics": (0.025, 300.0),
    "geopolitics": (0.030, 250.0),
    "other": (0.030, 250.0),
}

# Sports market subtypes prioritized for same-game multi-leg parlay structure
SPORTS_PRIORITY_SUBTYPES = (
    "moneyline",
    "spread",
    "total",
    "btts",
    "both_teams_to_score",
    "first_half_moneyline",
    "first_half_spread",
    "first_half_total",
    "team_total",
    "prop",
    "player_prop",
)

# Priority order for mainstream liquid sports (Gamma API tag slugs)
NORMAL_SPORTS_TAGS: tuple[str, ...] = ("nba", "soccer", "nfl")
SPORT_TAG_ALIASES: dict[str, str] = {
    "football": "nfl",
    "american_football": "nfl",
    "american-football": "nfl",
    "basketball": "nba",
    "epl": "soccer",
}
_SIBLING_EVENT_SUFFIXES: tuple[str, ...] = ("-more-markets", "-exact-score")


def normalize_sport_tags(sports: Sequence[str]) -> tuple[str, ...]:
    """Normalize sport names/aliases (e.g. 'football' -> 'nfl') preserving priority order."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in sports:
        key = str(raw).strip().lower()
        if not key:
            continue
        canonical = SPORT_TAG_ALIASES.get(key, key)
        if canonical not in seen:
            seen.add(canonical)
            out.append(canonical)
    return tuple(out)


@dataclass(slots=True)
class SportsIngestStats:
    """Summary counters for official Polymarket sports 5m historical ingestion."""

    fidelity_min: int = 5
    sports_priority: list[str] = field(default_factory=list)
    max_events_per_day: int = 500
    min_event_volume_usd: float = 250_000.0
    min_market_volume_usd: float = 20_000.0
    events_selected_by_sport: dict[str, int] = field(default_factory=dict)
    events_populated_by_sport: dict[str, int] = field(default_factory=dict)
    legs_selected_by_sport: dict[str, int] = field(default_factory=dict)
    legs_populated_by_sport: dict[str, int] = field(default_factory=dict)
    bars_populated_by_sport: dict[str, int] = field(default_factory=dict)
    soccer_more_markets_merged: int = 0
    events_skipped_illiquid: int = 0
    events_skipped_non_game: int = 0
    events_skipped_daily_cap: int = 0
    legs_filtered_illiquid: int = 0
    unique_utc_days: int = 0
    max_events_single_day: int = 0
    total_events_populated: int = 0
    total_legs_populated: int = 0
    total_bars_populated: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class HistoricalLegSeries:
    """One resolved Polymarket leg with official 1m CLOB bars and realized Gamma outcome."""

    meta: LegMeta
    clob_token_id: str
    event_title: str
    event_volume_usd: float
    market_volume_usd: float
    closed_ts_s: int
    start_ts_s: int  # Game start / event end reference prior to UMA settlement
    resolved_outcome: float  # 0.0, 1.0, 0.5, or LFMP in [0, 1]
    # Sorted list of (unix_sec, mid_price) from official clob.polymarket.com/prices-history
    bars_1m: list[tuple[int, float]] = field(default_factory=list)


@dataclass(slots=True)
class HistoricalComboSpec:
    """Strictly pre-outcome multi-leg evaluation combo built from real resolved Polymarket legs."""

    combo_id: str
    rfq_id: str
    condition_id: str
    legs: tuple[HistoricalLegSeries, ...]
    eval_ts_s: int  # Strictly pre-outcome decision cutoff
    resolved_ts_s: int
    dependence_class: str  # same_event | shared_theme | cross_event_independent
    category_bucket: str
    direction: str  # BUY | SELL
    notional_usd: float
    leg_eval_probs: tuple[float, ...]
    payout_yes: float
    payout_no: float
    settlement_mode: str


def _parse_iso_seconds(val: Any) -> int:
    ms = _parse_iso_ms(val)
    if ms > 0:
        return ms // 1000
    if not val:
        return 0
    s = str(val).strip()
    if not s:
        return 0
    try:
        # Handle Gamma strings like "2026-07-20 01:14:28+00"
        if s.endswith("+00"):
            s = s + ":00"
        s = s.replace("Z", "+00:00")
        return int(dt.datetime.fromisoformat(s).timestamp())
    except ValueError:
        return 0


def estimate_live_spread_priors(
    live_data_dir: str | Path = "data/live",
) -> dict[str, tuple[float, float]]:
    """Measure median CLOB spread and $100 depth by category from local live capture if available."""
    priors = dict(DEFAULT_SPREAD_PRIORS)
    base = Path(live_data_dir)
    if not (base / "normalized" / "leg_snapshots").exists():
        return priors

    try:
        meta_tbl = load_parquet_table(base, "leg_metadata", columns=["leg_position_id", "category"])
        snap_tbl = load_parquet_table(
            base,
            "leg_snapshots",
            columns=["leg_position_id", "spread", "bid_depth_100", "ask_depth_100"],
        )
    except Exception as exc:
        log.debug("Could not load live spread priors from %s: %s", live_data_dir, exc)
        return priors

    if snap_tbl.num_rows == 0:
        return priors

    cat_by_pid: dict[str, str] = {}
    if meta_tbl.num_rows > 0:
        for pid, cat in zip(
            meta_tbl["leg_position_id"].to_pylist(),
            meta_tbl["category"].to_pylist(),
            strict=True,
        ):
            if pid:
                cat_by_pid[str(pid)] = str(cat or "other")

    spreads_by_cat: dict[str, list[float]] = defaultdict(list)
    depths_by_cat: dict[str, list[float]] = defaultdict(list)
    # Sample bounded slice so memory stays tiny even on multi-day live captures
    step = max(1, snap_tbl.num_rows // 25_000)
    pids = snap_tbl["leg_position_id"].to_pylist()[::step]
    spreads = snap_tbl["spread"].to_pylist()[::step]
    bdeps = snap_tbl["bid_depth_100"].to_pylist()[::step]
    adeps = snap_tbl["ask_depth_100"].to_pylist()[::step]
    for pid, sp, bd, ad in zip(pids, spreads, bdeps, adeps, strict=True):
        if sp is None or not math.isfinite(float(sp)) or not (0.001 <= float(sp) <= 0.25):
            continue
        cat = cat_by_pid.get(str(pid), "other")
        spreads_by_cat[cat].append(float(sp))
        d_val = 0.5 * (float(bd or 0.0) + float(ad or 0.0))
        if math.isfinite(d_val) and d_val > 0:
            depths_by_cat[cat].append(d_val)

    for cat, vals in spreads_by_cat.items():
        if len(vals) >= 20:
            med_sp = float(np.median(vals))
            med_dep = float(np.median(depths_by_cat[cat])) if depths_by_cat[cat] else 300.0
            priors[cat] = (
                round(min(0.08, max(0.01, med_sp)), 4),
                round(max(100.0, med_dep), 1),
            )
    return priors


def _enrich_nested_market(
    ev: dict[str, Any],
    m: dict[str, Any],
    *,
    force_parent_event: bool = False,
) -> dict[str, Any]:
    """Attach parent Gamma event fields onto a nested market dict so parse_gamma_market_legs works identically."""
    ev_stub = {
        "id": ev.get("id"),
        "seriesSlug": ev.get("seriesSlug"),
        "category": ev.get("category"),
        "endDate": ev.get("endDate"),
        "tags": ev.get("tags"),
        "live": False,
    }
    enriched = dict(m)
    if force_parent_event or not enriched.get("events"):
        enriched["events"] = [ev_stub]
    if force_parent_event and ev.get("tags"):
        existing_tags = list(_parse_json_list(enriched.get("tags")))
        parent_tags = list(_parse_json_list(ev.get("tags")))
        enriched["tags"] = parent_tags + existing_tags
    elif not enriched.get("tags") and ev.get("tags"):
        enriched["tags"] = ev.get("tags")
    if (force_parent_event or not enriched.get("category")) and ev.get("category"):
        enriched["category"] = ev.get("category")
    return enriched


def is_sports_game_event(event: dict[str, Any]) -> bool:
    """Return True if a Gamma event is an actual sports match (not futures, -more-markets, or -exact-score)."""
    slug = str(event.get("slug") or "").strip().lower()
    if slug.endswith(_SIBLING_EVENT_SUFFIXES):
        return False
    raw_markets = event.get("markets") or []
    return any(isinstance(m, dict) and bool(m.get("sportsMarketType")) for m in raw_markets)


def select_resolved_event_legs(
    event: dict[str, Any],
    *,
    max_markets_per_event: int | None = 5,
    min_market_volume_usd: float = 5_000.0,
    keep_all_neg_risk: bool = False,
    require_sports_game: bool = False,
    extra_markets: Sequence[dict[str, Any]] | None = None,
) -> list[HistoricalLegSeries]:
    """Select resolved YES/primary legs from one closed Gamma event (plus optional sibling markets).

    When `keep_all_neg_risk=False` (default), enforces at most ONE market per `negRiskMarketID` so
    within-event multi-leg subsets are pre-filtered for compatibility.
    When `keep_all_neg_risk=True` and `max_markets_per_event=None` (used for sports 5m all-legs
    archival), retains EVERY liquid resolved leg of the match — including all 3 outcomes of Soccer
    3-way Moneyline and all merged `-more-markets` legs — while downstream combo construction still
    strictly prevents pairing mutually exclusive legs sharing `negRiskMarketID`.
    """
    raw_markets = event.get("markets") or []
    extra_list = list(extra_markets) if extra_markets else []
    if require_sports_game and not is_sports_game_event(event):
        return []
    if len(raw_markets) + len(extra_list) < 2:
        return []

    ev_title = str(event.get("title") or event.get("slug") or "")
    ev_vol = float(event.get("volume") or 0.0)
    ev_closed_s = _parse_iso_seconds(event.get("closedTime") or event.get("endDate"))
    ev_start_s = _parse_iso_seconds(event.get("startTime") or event.get("gameStartTime"))

    candidates: list[tuple[int, float, HistoricalLegSeries]] = []
    seen_neg_risk: dict[str, tuple[float, int]] = {}

    tagged_markets: list[tuple[dict[str, Any], bool]] = [
        (m, False) for m in raw_markets if isinstance(m, dict)
    ] + [(m, True) for m in extra_list if isinstance(m, dict)]

    for m, is_extra in tagged_markets:
        if not m.get("closed"):
            continue
        m_enriched = _enrich_nested_market(event, m, force_parent_event=is_extra)
        res = extract_gamma_resolution(m_enriched)
        if not res:
            continue
        vol = float(m.get("volume") or m.get("volumeNum") or 0.0)
        if vol < min_market_volume_usd:
            continue

        parsed = parse_gamma_market_legs(m_enriched)
        if not parsed:
            continue
        # Use primary outcome leg (index 0, typically YES / Team A / Over); complement is 1 - p(t)
        meta, clob_id = parsed[0]
        if meta.leg_position_id not in res or not clob_id:
            continue
        outcome_val = float(res[meta.leg_position_id])

        m_closed_s = _parse_iso_seconds(m.get("closedTime") or m.get("endDate")) or ev_closed_s
        if m_closed_s <= 0:
            continue
        m_start_s = (
            _parse_iso_seconds(m.get("gameStartTime") or m.get("startTime"))
            or ev_start_s
            or _parse_iso_seconds(m.get("endDate"))
            or m_closed_s
        )
        # Keep only markets with valid pre-close timestamps
        ref_start_s = min(m_start_s, m_closed_s) if m_start_s > 0 else m_closed_s

        if not keep_all_neg_risk and meta.neg_risk_market_id:
            prev = seen_neg_risk.get(meta.neg_risk_market_id)
            if prev is not None and prev[0] >= vol:
                continue
            seen_neg_risk[meta.neg_risk_market_id] = (vol, len(candidates))

        if meta.category == "sports":
            try:
                prio = SPORTS_PRIORITY_SUBTYPES.index(meta.subtype)
            except ValueError:
                prio = len(SPORTS_PRIORITY_SUBTYPES)
        else:
            prio = 0

        candidates.append(
            (
                prio,
                -vol,
                HistoricalLegSeries(
                    meta=meta,
                    clob_token_id=clob_id,
                    event_title=ev_title,
                    event_volume_usd=ev_vol,
                    market_volume_usd=vol,
                    closed_ts_s=m_closed_s,
                    start_ts_s=ref_start_s,
                    resolved_outcome=outcome_val,
                ),
            )
        )

    if keep_all_neg_risk:
        filtered = candidates
    else:
        kept_indices = {idx for _, idx in seen_neg_risk.values()}
        filtered = [
            item
            for i, item in enumerate(candidates)
            if not (item[2].meta.neg_risk_market_id and i not in kept_indices)
        ]

    if len(filtered) < 2:
        return []

    filtered.sort(key=lambda x: (x[0], x[1]))

    # Unlimited mode: return every liquid resolved leg deduplicated by condition_id
    if max_markets_per_event is None or max_markets_per_event <= 0:
        selected_all: list[HistoricalLegSeries] = []
        seen_conds_all: set[str] = set()
        for _, _, leg in filtered:
            if leg.meta.leg_condition_id in seen_conds_all:
                continue
            seen_conds_all.add(leg.meta.leg_condition_id)
            selected_all.append(leg)
        return selected_all if len(selected_all) >= 2 else []

    # Capped mode: for sports, pick at most 1 market per subtype first to span ML + spread + total + BTTS + prop
    selected: list[HistoricalLegSeries] = []
    seen_subtypes: set[str] = set()
    seen_conds: set[str] = set()
    is_sports = filtered[0][2].meta.category == "sports"

    for _, _, leg in filtered:
        if leg.meta.leg_condition_id in seen_conds:
            continue
        if (
            is_sports
            and leg.meta.subtype in seen_subtypes
            and len(selected) < max_markets_per_event
        ):
            continue
        selected.append(leg)
        seen_conds.add(leg.meta.leg_condition_id)
        seen_subtypes.add(leg.meta.subtype)
        if len(selected) >= max_markets_per_event:
            break

    # If sports subtype diversity yielded < max_markets_per_event, fill remaining by volume
    if len(selected) < max_markets_per_event:
        for _, _, leg in sorted(filtered, key=lambda x: x[1]):
            if leg.meta.leg_condition_id in seen_conds:
                continue
            selected.append(leg)
            seen_conds.add(leg.meta.leg_condition_id)
            if len(selected) >= max_markets_per_event:
                break

    return selected if len(selected) >= 2 else []


class OfficialHistoryClient:
    """Async REST client for official Polymarket Gamma events & CLOB 1m prices-history."""

    def __init__(
        self,
        *,
        gamma_url: str = GAMMA_EVENTS_URL,
        prices_history_url: str = CLOB_PRICES_HISTORY_URL,
        max_concurrency: int = 8,
        timeout_s: float = 20.0,
    ) -> None:
        self.gamma_url = gamma_url
        self.prices_history_url = prices_history_url
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self._client = httpx.AsyncClient(
            timeout=timeout_s,
            headers={"User-Agent": "poly-rfq-maker/0.1 (official-history-research)"},
            limits=httpx.Limits(max_connections=max_concurrency * 2),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _get_json(self, url: str, params: dict[str, Any], retries: int = 4) -> Any:
        for attempt in range(retries):
            async with self._sem:
                try:
                    resp = await self._client.get(url, params=params)
                except httpx.HTTPError as exc:
                    if attempt == retries - 1:
                        log.warning("HTTP error fetching %s: %s", url, exc)
                        return None
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue

            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    return None
            if resp.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(8.0, 0.75 * (2**attempt)))
                continue
            return None
        return None

    async def fetch_closed_events(
        self,
        *,
        tag_slug: str,
        end_date_min: str = "2026-06-01T00:00:00Z",
        end_date_max: str | None = None,
        limit: int = 50,
        offset: int = 0,
        order: str = "volume",
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "closed": "true",
            "tag_slug": tag_slug,
            "end_date_min": end_date_min,
            "order": order,
            "ascending": "false",
            "limit": min(100, max(1, limit)),
            "offset": max(0, offset),
        }
        if end_date_max:
            params["end_date_max"] = end_date_max
        data = await self._get_json(self.gamma_url, params)
        if not isinstance(data, list):
            return []
        return [e for e in data if isinstance(e, dict)]

    async def fetch_event_by_slug(self, slug: str) -> dict[str, Any] | None:
        """Fetch a single Gamma event by exact slug (used to merge Soccer `<slug>-more-markets`)."""
        if not slug:
            return None
        data = await self._get_json(self.gamma_url, {"slug": slug})
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return data[0]
        return None

    async def fetch_price_candles(
        self,
        clob_token_id: str,
        *,
        start_ts: int,
        end_ts: int,
        fidelity: int = 5,
    ) -> list[tuple[int, float]]:
        """Fetch official CLOB price candles (`fidelity` minutes) in `[start_ts, end_ts]`."""
        if not clob_token_id or end_ts <= start_ts:
            return []
        step_s = max(60, int(fidelity) * 60)
        by_ts: dict[int, float] = {}
        cur = start_ts
        while cur < end_ts:
            chunk_end = min(end_ts, cur + MAX_1M_CHUNK_SECONDS)
            payload = await self._get_json(
                self.prices_history_url,
                {
                    "market": clob_token_id,
                    "startTs": int(cur),
                    "endTs": int(chunk_end),
                    "fidelity": int(fidelity),
                },
            )
            if isinstance(payload, dict):
                for pt in payload.get("history") or []:
                    if not isinstance(pt, dict):
                        continue
                    try:
                        t_val = int(pt["t"])
                        p_val = float(pt["p"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if math.isfinite(p_val) and 0.0 <= p_val <= 1.0 and start_ts <= t_val <= end_ts:
                        by_ts[t_val] = p_val
            cur = chunk_end + step_s
        return sorted(by_ts.items(), key=lambda x: x[0])

    async def fetch_1m_candles(
        self,
        clob_token_id: str,
        *,
        start_ts: int,
        end_ts: int,
        fidelity: int = 1,
    ) -> list[tuple[int, float]]:
        """Backward-compatible wrapper around `fetch_price_candles(..., fidelity=1)`."""
        return await self.fetch_price_candles(
            clob_token_id,
            start_ts=start_ts,
            end_ts=end_ts,
            fidelity=fidelity,
        )


def _event_closed_utc_day(event: dict[str, Any]) -> str:
    ts_s = _parse_iso_seconds(event.get("closedTime") or event.get("endDate"))
    if ts_s <= 0:
        return "unknown"
    return dt.datetime.fromtimestamp(ts_s, tz=dt.UTC).strftime("%Y-%m-%d")


async def collect_official_sports_5m_dataset(
    *,
    sports: Sequence[str] = NORMAL_SPORTS_TAGS,
    end_date_min: str = "2026-10-01T00:00:00Z",
    fidelity: int = 5,
    lookback_hours: float = 72.0,
    max_events_per_day: int = 500,
    max_events_per_sport: int | None = 50,
    min_event_volume_usd: float = 250_000.0,
    min_market_volume_usd: float = 20_000.0,
    min_bars_per_leg: int = 24,
    max_pages_per_sport: int = 15,
    max_concurrency: int = 12,
    client: OfficialHistoryClient | None = None,
) -> tuple[list[HistoricalLegSeries], SportsIngestStats]:
    """Collect ALL liquid resolved legs & official 5-minute CLOB candles for mainstream sports.

    Prioritizes normal sports in order (default: `nba`, `soccer`, `nfl`; `'football'` maps to `'nfl'`),
    filters out non-game futures and illiquid events/legs, enforces a strict UTC daily event cap
    (`max_events_per_day`, default `500`), and merges Soccer `<slug>-more-markets` sibling events
    under the parent match's `event_id`.
    """
    sport_order = normalize_sport_tags(sports) or NORMAL_SPORTS_TAGS
    stats = SportsIngestStats(
        fidelity_min=int(fidelity),
        sports_priority=list(sport_order),
        max_events_per_day=int(max_events_per_day),
        min_event_volume_usd=float(min_event_volume_usd),
        min_market_volume_usd=float(min_market_volume_usd),
    )

    owns_client = client is None
    active_client = client or OfficialHistoryClient(max_concurrency=max_concurrency)
    try:
        seen_event_ids: set[str] = set()
        events_per_day: dict[str, int] = defaultdict(int)
        admitted_events: list[tuple[str, dict[str, Any]]] = []

        for sport in sport_order:
            sport_cap = (
                int(max_events_per_sport)
                if max_events_per_sport is not None and max_events_per_sport > 0
                else None
            )
            sport_selected = 0
            offset = 0
            for _page in range(max(1, max_pages_per_sport)):
                if sport_cap is not None and sport_selected >= sport_cap:
                    break
                events = await active_client.fetch_closed_events(
                    tag_slug=sport,
                    end_date_min=end_date_min,
                    limit=100,
                    offset=offset,
                    order="volume",
                )
                if not events:
                    break
                offset += len(events)
                reached_illiquid_tail = False
                for ev in events:
                    ev_id = str(ev.get("id") or "")
                    if not ev_id or ev_id in seen_event_ids:
                        continue
                    ev_vol = float(ev.get("volume") or 0.0)
                    if ev_vol < min_event_volume_usd:
                        stats.events_skipped_illiquid += 1
                        reached_illiquid_tail = True
                        break
                    if not is_sports_game_event(ev):
                        stats.events_skipped_non_game += 1
                        continue
                    day_utc = _event_closed_utc_day(ev)
                    if max_events_per_day > 0 and events_per_day[day_utc] >= max_events_per_day:
                        stats.events_skipped_daily_cap += 1
                        continue
                    seen_event_ids.add(ev_id)
                    events_per_day[day_utc] += 1
                    admitted_events.append((sport, ev))
                    sport_selected += 1
                    if sport_cap is not None and sport_selected >= sport_cap:
                        break
                if reached_illiquid_tail or len(events) < 100:
                    break

        # Concurrently fetch Soccer sibling `<slug>-more-markets` events so each match includes BTTS/O-U/Spreads
        async def _load_extra_markets(sport: str, ev: dict[str, Any]) -> list[dict[str, Any]]:
            if sport != "soccer":
                return []
            slug = str(ev.get("slug") or "").strip()
            if not slug or slug.endswith(_SIBLING_EVENT_SUFFIXES):
                return []
            sibling = await active_client.fetch_event_by_slug(f"{slug}-more-markets")
            if sibling and isinstance(sibling.get("markets"), list):
                return [m for m in sibling["markets"] if isinstance(m, dict)]
            return []

        extra_lists = await asyncio.gather(
            *(_load_extra_markets(sport, ev) for sport, ev in admitted_events)
        )

        selected_legs: list[HistoricalLegSeries] = []
        sport_by_event_id: dict[str, str] = {}
        day_by_event_id: dict[str, str] = {}

        for (sport, ev), extra_mkts in zip(admitted_events, extra_lists, strict=True):
            if extra_mkts:
                stats.soccer_more_markets_merged += 1
            raw_total = len(ev.get("markets") or []) + len(extra_mkts)
            legs = select_resolved_event_legs(
                ev,
                max_markets_per_event=None,
                min_market_volume_usd=min_market_volume_usd,
                keep_all_neg_risk=True,
                require_sports_game=True,
                extra_markets=extra_mkts,
            )
            stats.legs_filtered_illiquid += max(0, raw_total - len(legs))
            if len(legs) < 2:
                continue
            ev_id = str(ev.get("id") or "")
            sport_by_event_id[ev_id] = sport
            day_by_event_id[ev_id] = _event_closed_utc_day(ev)
            stats.events_selected_by_sport[sport] = stats.events_selected_by_sport.get(sport, 0) + 1
            stats.legs_selected_by_sport[sport] = stats.legs_selected_by_sport.get(sport, 0) + len(
                legs
            )
            selected_legs.extend(legs)

        log.info(
            "Selected %d liquid sports legs across %d games (soccer -more-markets merged=%d): %s",
            len(selected_legs),
            sum(stats.events_selected_by_sport.values()),
            stats.soccer_more_markets_merged,
            dict(stats.events_selected_by_sport),
        )

        async def _populate_leg(leg: HistoricalLegSeries) -> HistoricalLegSeries | None:
            end_ts = leg.closed_ts_s
            start_ts = max(0, end_ts - int(lookback_hours * 3600))
            bars = await active_client.fetch_price_candles(
                leg.clob_token_id,
                start_ts=start_ts,
                end_ts=end_ts,
                fidelity=fidelity,
            )
            if len(bars) < min_bars_per_leg:
                return None
            leg.bars_1m = bars
            return leg

        results = await asyncio.gather(*(_populate_leg(leg) for leg in selected_legs))
        populated_raw = [leg for leg in results if leg is not None]

        # Retain only games that kept >= 2 populated liquid legs
        by_event: dict[str, list[HistoricalLegSeries]] = defaultdict(list)
        for leg in populated_raw:
            by_event[leg.meta.event_id].append(leg)

        populated: list[HistoricalLegSeries] = []
        pop_days: dict[str, int] = defaultdict(int)
        for ev_id, ev_legs in by_event.items():
            if len(ev_legs) < 2:
                continue
            sport = sport_by_event_id.get(ev_id, "sports")
            populated.extend(ev_legs)
            stats.events_populated_by_sport[sport] = (
                stats.events_populated_by_sport.get(sport, 0) + 1
            )
            stats.legs_populated_by_sport[sport] = stats.legs_populated_by_sport.get(
                sport, 0
            ) + len(ev_legs)
            stats.bars_populated_by_sport[sport] = stats.bars_populated_by_sport.get(
                sport, 0
            ) + sum(len(leg.bars_1m) for leg in ev_legs)
            pop_days[day_by_event_id.get(ev_id, "unknown")] += 1

        stats.unique_utc_days = len(pop_days)
        stats.max_events_single_day = max(pop_days.values()) if pop_days else 0
        stats.total_events_populated = sum(stats.events_populated_by_sport.values())
        stats.total_legs_populated = len(populated)
        stats.total_bars_populated = sum(len(leg.bars_1m) for leg in populated)

        log.info(
            "Populated official %dm candles: %d games | %d legs | %d bars (max %d games/day)",
            fidelity,
            stats.total_events_populated,
            stats.total_legs_populated,
            stats.total_bars_populated,
            stats.max_events_single_day,
        )
        return populated, stats
    finally:
        if owns_client:
            await active_client.close()


async def collect_official_1m_dataset(
    *,
    tag_quotas: dict[str, int],
    end_date_min: str = "2026-07-01T00:00:00Z",
    lookback_hours_sports: float = 48.0,
    lookback_hours_non_sports: float = 120.0,
    max_markets_per_event: int = 5,
    min_market_volume_usd: float = 5_000.0,
    min_bars_per_leg: int = 60,
    max_concurrency: int = 8,
) -> list[HistoricalLegSeries]:
    """Collect multi-category resolved Polymarket legs + official 1m pre-close CLOB candles."""
    client = OfficialHistoryClient(max_concurrency=max_concurrency)
    try:
        seen_event_ids: set[str] = set()
        selected_legs: list[HistoricalLegSeries] = []
        event_counts_by_tag: dict[str, int] = defaultdict(int)

        for tag_slug, target_events in tag_quotas.items():
            if target_events <= 0:
                continue
            offset = 0
            fetched_for_tag = 0
            while fetched_for_tag < target_events and offset < 300:
                events = await client.fetch_closed_events(
                    tag_slug=tag_slug,
                    end_date_min=end_date_min,
                    limit=50,
                    offset=offset,
                )
                if not events:
                    break
                offset += len(events)
                for ev in events:
                    ev_id = str(ev.get("id") or "")
                    if not ev_id or ev_id in seen_event_ids:
                        continue
                    legs = select_resolved_event_legs(
                        ev,
                        max_markets_per_event=max_markets_per_event,
                        min_market_volume_usd=min_market_volume_usd,
                    )
                    if len(legs) < 2:
                        continue
                    seen_event_ids.add(ev_id)
                    selected_legs.extend(legs)
                    fetched_for_tag += 1
                    event_counts_by_tag[tag_slug] += 1
                    if fetched_for_tag >= target_events:
                        break

        log.info(
            "Selected %d resolved legs across %d events: %s",
            len(selected_legs),
            len(seen_event_ids),
            dict(event_counts_by_tag),
        )

        # Fetch official 1m CLOB bars concurrently for every selected leg
        async def _populate_leg(leg: HistoricalLegSeries) -> HistoricalLegSeries | None:
            lb_h = (
                lookback_hours_sports
                if leg.meta.category == "sports"
                else lookback_hours_non_sports
            )
            end_ts = leg.closed_ts_s
            start_ts = max(0, end_ts - int(lb_h * 3600))
            bars = await client.fetch_1m_candles(
                leg.clob_token_id,
                start_ts=start_ts,
                end_ts=end_ts,
                fidelity=1,
            )
            if len(bars) < min_bars_per_leg:
                return None
            leg.bars_1m = bars
            return leg

        results = await asyncio.gather(*(_populate_leg(leg) for leg in selected_legs))
        populated = [leg for leg in results if leg is not None]
        # Keep only events that retained >=2 populated legs (or still useful for cross-event combos)
        log.info(
            "Populated official 1m candles for %d/%d legs (total bars=%d)",
            len(populated),
            len(selected_legs),
            sum(len(leg.bars_1m) for leg in populated),
        )
        return populated
    finally:
        await client.close()


def _lookup_causal_price(bars: list[tuple[int, float]], cutoff_ts_s: int) -> float | None:
    """Return latest bar price strictly <= cutoff_ts_s (binary search; None if none exists)."""
    lo, hi = 0, len(bars) - 1
    ans = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        if bars[mid][0] <= cutoff_ts_s:
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if ans < 0:
        return None
    return bars[ans][1]


def _pick_pre_outcome_eval_ts(
    legs: tuple[HistoricalLegSeries, ...],
    *,
    sports_lead_hours: float = 4.0,
    non_sports_lead_hours: float = 24.0,
    prob_min: float = 0.06,
    prob_max: float = 0.94,
    min_pre_bars: int = 30,
) -> tuple[int, tuple[float, ...]] | None:
    """Select an honest strictly pre-outcome evaluation timestamp shared across all legs.

    Ensures:
      1. `t_eval` strictly precedes every leg's start/resolution cutoff by a clean lead time.
      2. Every leg already has >= `min_pre_bars` causal 1m bars at or before `t_eval`.
      3. Every leg's causal price at `t_eval` is genuinely uncertain (`prob_min <= p <= prob_max`),
         eliminating post-game / already-decided tail leakage.
    """
    is_sports = all(leg.meta.category == "sports" for leg in legs)
    lead_s = int((sports_lead_hours if is_sports else non_sports_lead_hours) * 3600)

    earliest_start = min(leg.start_ts_s for leg in legs)
    earliest_close = min(leg.closed_ts_s for leg in legs)
    anchor_end = min(earliest_start, earliest_close)

    # Candidate evaluation cutoffs walking backward from anchor_end - lead_s
    earliest_valid = max(
        leg.bars_1m[min(min_pre_bars - 1, len(leg.bars_1m) - 1)][0] for leg in legs
    )
    latest_valid = min(leg.bars_1m[-1][0] for leg in legs)
    target_hi = min(latest_valid, anchor_end - lead_s)
    if target_hi < earliest_valid:
        # Try slightly tighter lead (minimum 1h before start/close) only if bars exist
        target_hi = min(latest_valid, anchor_end - 3600)
    if target_hi < earliest_valid:
        return None

    # Walk a small set of candidate timestamps in [earliest_valid, target_hi] from latest backward
    span = max(60, target_hi - earliest_valid)
    step = max(300, span // 12)
    cand_ts = target_hi
    while cand_ts >= earliest_valid:
        probs: list[float] = []
        ok = True
        for leg in legs:
            p = _lookup_causal_price(leg.bars_1m, cand_ts)
            if p is None or not (prob_min <= p <= prob_max):
                ok = False
                break
            probs.append(p)
        if ok:
            return cand_ts, tuple(probs)
        cand_ts -= step
    return None


def _shared_theme_overlap(leg_a: HistoricalLegSeries, leg_b: HistoricalLegSeries) -> bool:
    if leg_a.meta.event_id == leg_b.meta.event_id:
        return False
    if leg_a.meta.category == "sports" and leg_b.meta.category == "sports":
        return False
    if leg_a.meta.category == leg_b.meta.category and leg_a.meta.category in (
        "crypto",
        "politics",
        "geopolitics",
    ):
        # Check overlapping tags or entity
        t_a = set(leg_a.meta.tags)
        t_b = set(leg_b.meta.tags)
        if (leg_a.meta.entity and leg_a.meta.entity == leg_b.meta.entity) or len(t_a & t_b) >= 1:
            return True
    return False


def _combo_category_bucket(legs: tuple[HistoricalLegSeries, ...]) -> str:
    cats = {leg.meta.category for leg in legs}
    if len(cats) == 1:
        return next(iter(cats))
    return "mixed_cross_category"


def build_historical_combo_grid(
    legs: list[HistoricalLegSeries],
    *,
    max_same_event_combos: int = 180,
    max_shared_theme_combos: int = 80,
    max_cross_event_combos: int = 100,
    min_pre_bars: int = 20,
    max_pairs_per_event: int = 4,
    seed: int = 42,
) -> list[HistoricalComboSpec]:
    """Construct balanced, strictly pre-outcome 2-leg & 3-leg combos across all dependence classes."""
    rng = random.Random(seed)
    by_event: dict[str, list[HistoricalLegSeries]] = defaultdict(list)
    for leg in legs:
        by_event[leg.meta.event_id].append(leg)

    combos: list[HistoricalComboSpec] = []
    seen_keys: set[tuple[str, ...]] = set()

    def _try_add(
        combo_legs: tuple[HistoricalLegSeries, ...],
        dep_class: str,
        idx_tag: str,
    ) -> bool:
        key = tuple(sorted(leg.meta.leg_position_id for leg in combo_legs))
        if key in seen_keys or len(set(key)) != len(combo_legs):
            return False
        # Never pair legs sharing the same condition_id or same neg_risk_market_id
        conds = {leg.meta.leg_condition_id for leg in combo_legs}
        if len(conds) != len(combo_legs):
            return False
        neg_ids = [leg.meta.neg_risk_market_id for leg in combo_legs if leg.meta.neg_risk_market_id]
        if len(neg_ids) != len(set(neg_ids)):
            return False

        eval_res = _pick_pre_outcome_eval_ts(combo_legs, min_pre_bars=min_pre_bars)
        if eval_res is None:
            return False
        eval_ts_s, eval_probs = eval_res

        outcomes = [leg.resolved_outcome for leg in combo_legs]
        pay_yes, pay_no, mode = multiplicative_settlement(outcomes)
        resolved_ts_s = max(leg.closed_ts_s for leg in combo_legs)
        if resolved_ts_s <= eval_ts_s:
            return False

        digest = hashlib.sha1("|".join(key).encode("utf-8")).hexdigest()[:12]
        direction = "BUY" if rng.random() < 0.72 else "SELL"
        notional = round(float(rng.choice([75.0, 125.0, 200.0, 350.0, 500.0])), 2)

        combos.append(
            HistoricalComboSpec(
                combo_id=f"hist-{idx_tag}-{digest}",
                rfq_id=f"rfq-hist-{idx_tag}-{digest}",
                condition_id=f"0xhist{digest}",
                legs=combo_legs,
                eval_ts_s=eval_ts_s,
                resolved_ts_s=resolved_ts_s,
                dependence_class=dep_class,
                category_bucket=_combo_category_bucket(combo_legs),
                direction=direction,
                notional_usd=notional,
                leg_eval_probs=eval_probs,
                payout_yes=pay_yes,
                payout_no=pay_no,
                settlement_mode=mode,
            )
        )
        seen_keys.add(key)
        return True

    # 1. Same-event 2-leg and 3-leg combos across every event with >= 2 legs
    same_event_count = 0
    ev_items = list(by_event.items())
    rng.shuffle(ev_items)
    for _ev_id, ev_legs in ev_items:
        if len(ev_legs) < 2:
            continue
        # Prioritize subtype-diverse pairs (e.g. ML + spread, ML + total, spread + total, ML + BTTS)
        # while avoiding mutually exclusive legs sharing the same negRiskMarketID.
        ev_ordered = list(ev_legs)
        rng.shuffle(ev_ordered)
        ev_ordered.sort(key=lambda leg: -leg.market_volume_usd)
        pair_candidates: list[tuple[int, HistoricalLegSeries, HistoricalLegSeries]] = []
        for i in range(len(ev_ordered)):
            for j in range(i + 1, len(ev_ordered)):
                a, b = ev_ordered[i], ev_ordered[j]
                if (
                    a.meta.neg_risk_market_id
                    and a.meta.neg_risk_market_id == b.meta.neg_risk_market_id
                ):
                    continue
                same_sub = 1 if a.meta.subtype == b.meta.subtype else 0
                pair_candidates.append((same_sub, a, b))
        pair_candidates.sort(key=lambda item: item[0])

        per_ev = 0
        for _, a, b in pair_candidates:
            if same_event_count >= max_same_event_combos or per_ev >= max_pairs_per_event:
                break
            if _try_add((a, b), "same_event", "se2"):
                same_event_count += 1
                per_ev += 1

        # Add one valid 3-leg same-event combo spanning compatible legs if available
        if len(ev_ordered) >= 3 and same_event_count < max_same_event_combos:
            triple_added = False
            reps: list[HistoricalLegSeries] = []
            seen_sub: set[str] = set()
            seen_neg: set[str] = set()
            for leg in ev_ordered:
                if leg.meta.neg_risk_market_id and leg.meta.neg_risk_market_id in seen_neg:
                    continue
                if leg.meta.subtype not in seen_sub:
                    reps.append(leg)
                    seen_sub.add(leg.meta.subtype)
                    if leg.meta.neg_risk_market_id:
                        seen_neg.add(leg.meta.neg_risk_market_id)
            if len(reps) < 3:
                for leg in ev_ordered:
                    if leg in reps:
                        continue
                    if leg.meta.neg_risk_market_id and leg.meta.neg_risk_market_id in seen_neg:
                        continue
                    reps.append(leg)
                    if leg.meta.neg_risk_market_id:
                        seen_neg.add(leg.meta.neg_risk_market_id)
                    if len(reps) >= 5:
                        break
            for i in range(min(len(reps), 5)):
                for j in range(i + 1, min(len(reps), 5)):
                    for k in range(j + 1, min(len(reps), 5)):
                        if _try_add((reps[i], reps[j], reps[k]), "same_event", "se3"):
                            same_event_count += 1
                            triple_added = True
                            break
                    if triple_added:
                        break
                if triple_added:
                    break

    # 2. Shared-theme cross-event combos (overlapping non-sports events sharing category/tags)
    shared_count = 0
    non_sports = [leg for leg in legs if leg.meta.category != "sports"]
    rng.shuffle(non_sports)
    for i in range(len(non_sports)):
        if shared_count >= max_shared_theme_combos:
            break
        a = non_sports[i]
        for j in range(i + 1, len(non_sports)):
            if shared_count >= max_shared_theme_combos:
                break
            b = non_sports[j]
            if not _shared_theme_overlap(a, b):
                continue
            # Quick time-window overlap precheck
            if min(a.bars_1m[-1][0], b.bars_1m[-1][0]) <= max(a.bars_1m[0][0], b.bars_1m[0][0]):
                continue
            if _try_add((a, b), "shared_theme", "st2"):
                shared_count += 1

    # 3. Cross-event independent combos (different events & non-overlapping themes / cross-category)
    cross_count = 0
    shuffled = list(legs)
    rng.shuffle(shuffled)
    attempts = 0
    max_attempts = max(2000, max_cross_event_combos * 40)
    while cross_count < max_cross_event_combos and attempts < max_attempts and len(shuffled) >= 2:
        attempts += 1
        a = rng.choice(shuffled)
        b = rng.choice(shuffled)
        if a.meta.event_id == b.meta.event_id or _shared_theme_overlap(a, b):
            continue
        if min(a.bars_1m[-1][0], b.bars_1m[-1][0]) <= max(a.bars_1m[0][0], b.bars_1m[0][0]):
            continue
        if rng.random() < 0.28 and len(shuffled) >= 3:
            c = rng.choice(shuffled)
            if (
                c.meta.event_id in (a.meta.event_id, b.meta.event_id)
                or _shared_theme_overlap(a, c)
                or _shared_theme_overlap(b, c)
            ):
                continue
            if _try_add((a, b, c), "cross_event_independent", "ce3"):
                cross_count += 1
        else:
            if _try_add((a, b), "cross_event_independent", "ce2"):
                cross_count += 1

    combos.sort(key=lambda c: (c.eval_ts_s, c.rfq_id))
    return combos


def _write_leg_snapshots_daily_parquet(
    base: Path,
    legs: list[HistoricalLegSeries],
    *,
    priors: dict[str, tuple[float, float]],
    fidelity_min: int = 1,
    batch_idx: int = 0,
) -> tuple[int, int]:
    """Stream official CLOB bars for `legs` into daily-partitioned atomic Zstd-3 Parquet files."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from poly_rfq.storage.schemas import TABLE_SCHEMAS

    cadence_tag = f"{int(fidelity_min)}m"
    trigger_label = f"official_{cadence_tag}_candle"
    conn_label = f"polymarket_official_clob_{cadence_tag}"
    snap_schema = TABLE_SCHEMAS["leg_snapshots"]

    day_pids: dict[str, list[str]] = defaultdict(list)
    day_ts: dict[str, list[int]] = defaultdict(list)
    day_mid: dict[str, list[float]] = defaultdict(list)
    day_sp: dict[str, list[float]] = defaultdict(list)
    day_dep: dict[str, list[float]] = defaultdict(list)

    day_cache: dict[int, str] = {}
    for leg in legs:
        pid = leg.meta.leg_position_id
        sp, dep = priors.get(leg.meta.category, priors.get("other", (0.025, 300.0)))
        for ts_s, mid in leg.bars_1m:
            day_idx = ts_s // 86_400
            d_str = day_cache.get(day_idx)
            if d_str is None:
                d_str = dt.datetime.fromtimestamp(day_idx * 86_400, tz=dt.UTC).strftime("%Y-%m-%d")
                day_cache[day_idx] = d_str
            day_pids[d_str].append(pid)
            day_ts[d_str].append(ts_s)
            day_mid[d_str].append(mid)
            day_sp[d_str].append(sp)
            day_dep[d_str].append(dep)

    files_written = 0
    rows_written = 0
    for d_str in sorted(day_pids.keys()):
        n = len(day_pids[d_str])
        ts_arr = np.asarray(day_ts.pop(d_str), dtype=np.int64)
        mid_arr = np.clip(np.asarray(day_mid.pop(d_str), dtype=np.float64), 0.001, 0.999)
        sp_arr = np.asarray(day_sp.pop(d_str), dtype=np.float64)
        dep_arr = np.asarray(day_dep.pop(d_str), dtype=np.float64)
        bid_arr = np.maximum(0.001, mid_arr - 0.5 * sp_arr)
        ask_arr = np.minimum(0.999, mid_arr + 0.5 * sp_arr)
        real_sp_arr = ask_arr - bid_arr
        ts_ms_arr = ts_arr * 1000
        ts_ns_arr = ts_arr * 1_000_000_000
        pids_list = day_pids.pop(d_str)

        tbl = pa.Table.from_arrays(
            [
                pa.array(pids_list, type=pa.string()),
                pa.array(bid_arr, type=pa.float64()),
                pa.array(ask_arr, type=pa.float64()),
                pa.array(mid_arr, type=pa.float64()),
                pa.array(mid_arr, type=pa.float64()),
                pa.array(mid_arr, type=pa.float64()),
                pa.array(dep_arr, type=pa.float64()),
                pa.array(dep_arr, type=pa.float64()),
                pa.array(real_sp_arr, type=pa.float64()),
                pa.array(mid_arr, type=pa.float64()),
                pa.array(np.full(n, 0.01, dtype=np.float64), type=pa.float64()),
                pa.array(np.zeros(n, dtype=np.float64), type=pa.float64()),
                pa.nulls(n, type=pa.int64()),  # No socket-health evidence for historical candles.
                pa.array([trigger_label] * n, type=pa.string()),
                pa.array(ts_ms_arr, type=pa.int64()),
                pa.array(ts_ns_arr, type=pa.int64()),
                pa.array(ts_ns_arr, type=pa.int64()),
                pa.array([conn_label] * n, type=pa.string()),
            ],
            schema=snap_schema,
        )
        dest_dir = base / "normalized" / "leg_snapshots" / f"date={d_str}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        tag = hashlib.blake2b(
            f"{d_str}:{batch_idx}:{n}:{time.time_ns()}".encode(), digest_size=4
        ).hexdigest()
        tmp_path = dest_dir / f"part_{batch_idx:04d}_{cadence_tag}_{tag}.parquet.tmp"
        final_path = dest_dir / f"part_{batch_idx:04d}_{cadence_tag}_{tag}.parquet"
        pq.write_table(tbl, tmp_path, compression="zstd", compression_level=3)
        os.replace(tmp_path, final_path)
        files_written += 1
        rows_written += n

    return files_written, rows_written


def _write_metadata_and_combos_parquet(
    base: Path,
    legs: list[HistoricalLegSeries],
    combos: list[HistoricalComboSpec],
    *,
    earliest_bar_ns: int,
    fidelity_min: int = 1,
) -> CompactionStats:
    cadence_tag = f"{int(fidelity_min)}m"
    trigger_label = f"official_{cadence_tag}_candle"
    session_label = f"official_{cadence_tag}_history"

    leg_meta_rows: list[dict[str, Any]] = []
    for leg in legs:
        m = leg.meta
        leg_meta_rows.append(
            {
                "leg_position_id": m.leg_position_id,
                "leg_condition_id": m.leg_condition_id,
                "clob_token_id": leg.clob_token_id,
                "outcome_side": m.outcome_side,
                "event_id": m.event_id,
                "neg_risk_market_id": m.neg_risk_market_id,
                "category": m.category,
                "subtype": m.subtype,
                "entity": m.entity,
                "direction_sign": m.direction_sign,
                "line_value": m.line_value,
                "slug": m.slug,
                "title": m.title,
                "tags_json": json.dumps(list(m.tags)),
                "combo_status": "enabled",
                "end_ts_ms": leg.closed_ts_s * 1000,
                "is_live": False,
                "half_split_prob": 0.0,
                "recv_ts_ns": earliest_bar_ns - 1_000_000,
            }
        )

    settlement_rows: list[dict[str, Any]] = []
    rfq_req_rows: list[dict[str, Any]] = []
    rfq_leg_rows: list[dict[str, Any]] = []

    for c in combos:
        eval_ms = c.eval_ts_s * 1000
        eval_ns = c.eval_ts_s * 1_000_000_000
        yes_pos = f"{c.condition_id}_yes"
        no_pos = f"{c.condition_id}_no"
        indep = float(np.prod(c.leg_eval_probs))
        if c.direction == "BUY":
            req_unit = "notional"
            req_val_e6 = float_to_e6(c.notional_usd)
        else:
            req_unit = "shares"
            est_shares = c.notional_usd / max(0.05, indep)
            req_val_e6 = float_to_e6(est_shares)

        rfq_req_rows.append(
            {
                "rfq_id": c.rfq_id,
                "requestor_public_id": f"hist_req_{c.category_bucket}",
                "condition_id": c.condition_id,
                "yes_position_id": yes_pos,
                "no_position_id": no_pos,
                "direction": c.direction,
                "side": "YES",
                "size_unit": req_unit,
                "requested_value_e6": req_val_e6,
                "n_legs": len(c.legs),
                "leg_position_ids_json": json.dumps([leg.meta.leg_position_id for leg in c.legs]),
                "submission_deadline_ms": eval_ms + 400,
                "exchange_ts_ms": eval_ms,
                "recv_ts_ns": eval_ns,
                "write_ts_ns": eval_ns,
                "conn_id": session_label,
                "session_id": session_label,
            }
        )
        for idx, leg in enumerate(c.legs):
            rfq_leg_rows.append(
                {
                    "rfq_id": c.rfq_id,
                    "leg_idx": idx,
                    "leg_position_id": leg.meta.leg_position_id,
                    "leg_condition_id": leg.meta.leg_condition_id,
                    "outcome_side": leg.meta.outcome_side,
                    "event_id": leg.meta.event_id,
                    "category": leg.meta.category,
                    "slug": leg.meta.slug,
                    "title": leg.meta.title,
                    "tags_json": json.dumps(list(leg.meta.tags)),
                    "combo_status": "enabled",
                    "recv_ts_ns": eval_ns,
                }
            )
        settlement_rows.append(
            {
                "condition_id": c.condition_id,
                "rfq_id": c.rfq_id,
                "leg_position_ids_json": json.dumps([leg.meta.leg_position_id for leg in c.legs]),
                "leg_outcomes_json": json.dumps([leg.resolved_outcome for leg in c.legs]),
                "payout_yes": c.payout_yes,
                "payout_no": c.payout_no,
                "settlement_mode": c.settlement_mode,
                "resolved_at_ms": c.resolved_ts_s * 1000,
                "recv_ts_ns": c.resolved_ts_s * 1_000_000_000,
            }
        )

    return ingest_external_bar_archive(
        data_dir=base,
        leg_metadata_rows=leg_meta_rows,
        bar_snapshot_rows=(),
        settlement_rows=settlement_rows,
        rfq_request_rows=rfq_req_rows,
        rfq_legs_rows=rfq_leg_rows,
        rfq_trade_rows=(),
        bar_resolution_label=trigger_label,
    )


def write_historical_1m_parquet(
    data_dir: str | Path,
    legs: list[HistoricalLegSeries],
    combos: list[HistoricalComboSpec],
    *,
    spread_priors: dict[str, tuple[float, float]] | None = None,
    market_clearing_spread: float = 0.025,
    fidelity_min: int = 1,
) -> CompactionStats:
    """Persist official historical CLOB candles (1m or 5m), Gamma metadata/settlements, and combo grid to Parquet.

    Uses columnar PyArrow arrays partitioned by UTC date for `leg_snapshots` so millions of official
    candles write in seconds and <150 MB RAM (zero multi-million Python dict allocation).
    """
    _ = market_clearing_spread
    priors = spread_priors or DEFAULT_SPREAD_PRIORS
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(base).free / (1024**3) < 0.2:
        return CompactionStats(paused_low_disk=True)

    earliest_bar_ns = (
        min(leg.bars_1m[0][0] for leg in legs if leg.bars_1m) * 1_000_000_000
        if legs and any(leg.bars_1m for leg in legs)
        else 1_700_000_000_000_000_000
    )

    stats = _write_metadata_and_combos_parquet(
        base,
        legs,
        combos,
        earliest_bar_ns=earliest_bar_ns,
        fidelity_min=fidelity_min,
    )
    f_snap, r_snap = _write_leg_snapshots_daily_parquet(
        base,
        legs,
        priors=priors,
        fidelity_min=fidelity_min,
        batch_idx=0,
    )
    stats.files_processed += f_snap
    stats.rows_written += r_snap
    return stats


write_historical_candles_parquet = write_historical_1m_parquet


async def stream_official_sports_5m_to_parquet(
    data_dir: str | Path,
    *,
    sports: Sequence[str] = NORMAL_SPORTS_TAGS,
    end_date_min: str = "2026-06-01T00:00:00Z",
    end_date_max: str | None = None,
    fidelity: int = 5,
    lookback_hours: float = 72.0,
    max_events_per_day: int = 500,
    max_events_per_sport: int | None = None,
    min_event_volume_usd: float = 250_000.0,
    min_market_volume_usd: float = 20_000.0,
    min_bars_per_leg: int = 24,
    max_pages_per_sport: int = 80,
    max_concurrency: int = 16,
    batch_games: int = 50,
    spread_priors: dict[str, tuple[float, float]] | None = None,
    max_same_event_combos: int = 600,
    max_cross_event_combos: int = 200,
    max_pairs_per_event: int = 2,
    clean_existing: bool = True,
    seed: int = 42,
    client: OfficialHistoryClient | None = None,
) -> tuple[SportsIngestStats, CompactionStats, list[HistoricalComboSpec]]:
    """Stream ALL liquid sports legs & 5m candles page-by-page to daily Parquet (<180 MB peak RSS).

    Never accumulates raw Gamma event JSON dicts in RAM: fetches one page (`<= batch_games` events),
    parses liquid legs (merging Soccer `<slug>-more-markets`), discards raw JSON immediately, fetches
    official 5m CLOB candles, flushes daily Zstd-3 Parquet, frees bar arrays, and calls `gc.collect()`.
    """
    sport_order = normalize_sport_tags(sports) or NORMAL_SPORTS_TAGS
    stats = SportsIngestStats(
        fidelity_min=int(fidelity),
        sports_priority=list(sport_order),
        max_events_per_day=int(max_events_per_day),
        min_event_volume_usd=float(min_event_volume_usd),
        min_market_volume_usd=float(min_market_volume_usd),
    )
    priors = spread_priors or DEFAULT_SPREAD_PRIORS
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(base).free / (1024**3) < 0.5:
        return stats, CompactionStats(paused_low_disk=True), []

    min_closed_s = _parse_iso_seconds(end_date_min)
    max_closed_s = _parse_iso_seconds(end_date_max) if end_date_max else 0
    page_limit = min(50, max(10, int(batch_games)))
    owns_client = client is None
    active_client = client or OfficialHistoryClient(max_concurrency=max_concurrency)

    try:
        seen_event_ids: set[str] = set()
        events_per_day: dict[str, int] = defaultdict(int)
        all_leg_stubs: list[HistoricalLegSeries] = []
        same_event_combos: list[HistoricalComboSpec] = []
        cross_reservoir: list[HistoricalLegSeries] = []
        pop_days: dict[str, int] = defaultdict(int)
        earliest_bar_s = 0
        total_snap_files = 0
        total_snap_rows = 0
        cleaned_dir = False
        batch_idx = 0
        games_seen_counter = 0

        async def _load_extra(sport: str, ev: dict[str, Any]) -> list[dict[str, Any]]:
            if sport != "soccer":
                return []
            slug = str(ev.get("slug") or "").strip()
            if not slug or slug.endswith(_SIBLING_EVENT_SUFFIXES):
                return []
            sibling = await active_client.fetch_event_by_slug(f"{slug}-more-markets")
            if sibling and isinstance(sibling.get("markets"), list):
                return [m for m in sibling["markets"] if isinstance(m, dict)]
            return []

        async def _populate(leg: HistoricalLegSeries) -> HistoricalLegSeries | None:
            end_ts = leg.closed_ts_s
            start_ts = max(0, end_ts - int(lookback_hours * 3600))
            bars = await active_client.fetch_price_candles(
                leg.clob_token_id,
                start_ts=start_ts,
                end_ts=end_ts,
                fidelity=fidelity,
            )
            if len(bars) < min_bars_per_leg:
                return None
            leg.bars_1m = bars
            return leg

        for sport in sport_order:
            sport_cap = (
                int(max_events_per_sport)
                if max_events_per_sport is not None and max_events_per_sport > 0
                else None
            )
            sport_selected = 0
            offset = 0

            for page_num in range(1, max(1, max_pages_per_sport) + 1):
                if sport_cap is not None and sport_selected >= sport_cap:
                    break
                fetch_kwargs: dict[str, Any] = {
                    "tag_slug": sport,
                    "end_date_min": end_date_min,
                    "limit": page_limit,
                    "offset": offset,
                    "order": "volume",
                }
                if end_date_max is not None:
                    fetch_kwargs["end_date_max"] = end_date_max
                events = await active_client.fetch_closed_events(**fetch_kwargs)
                if not events:
                    break
                n_raw_page = len(events)
                offset += n_raw_page

                page_admitted: list[dict[str, Any]] = []
                reached_illiquid_tail = False
                for ev in events:
                    ev_id = str(ev.get("id") or "")
                    if not ev_id or ev_id in seen_event_ids:
                        continue
                    ev_vol = float(ev.get("volume") or 0.0)
                    if ev_vol < min_event_volume_usd:
                        stats.events_skipped_illiquid += 1
                        reached_illiquid_tail = True
                        break
                    if not is_sports_game_event(ev):
                        stats.events_skipped_non_game += 1
                        continue
                    ev_closed_s = _parse_iso_seconds(ev.get("closedTime") or ev.get("endDate"))
                    if min_closed_s > 0 and 0 < ev_closed_s < min_closed_s:
                        continue
                    if max_closed_s > 0 and ev_closed_s >= max_closed_s:
                        continue
                    day_utc = _event_closed_utc_day(ev)
                    if max_events_per_day > 0 and events_per_day[day_utc] >= max_events_per_day:
                        stats.events_skipped_daily_cap += 1
                        continue
                    seen_event_ids.add(ev_id)
                    events_per_day[day_utc] += 1
                    page_admitted.append(ev)
                    sport_selected += 1
                    if sport_cap is not None and sport_selected >= sport_cap:
                        break
                del events

                if page_admitted:
                    if clean_existing and not cleaned_dir:
                        norm_dir = base / "normalized"
                        if norm_dir.exists():
                            shutil.rmtree(norm_dir)
                        cleaned_dir = True

                    extra_lists = await asyncio.gather(
                        *(_load_extra(sport, ev) for ev in page_admitted)
                    )
                    batch_selected: list[HistoricalLegSeries] = []
                    day_by_ev: dict[str, str] = {}
                    for ev, extra_mkts in zip(page_admitted, extra_lists, strict=True):
                        if extra_mkts:
                            stats.soccer_more_markets_merged += 1
                        raw_total = len(ev.get("markets") or []) + len(extra_mkts)
                        legs = select_resolved_event_legs(
                            ev,
                            max_markets_per_event=None,
                            min_market_volume_usd=min_market_volume_usd,
                            keep_all_neg_risk=True,
                            require_sports_game=True,
                            extra_markets=extra_mkts,
                        )
                        stats.legs_filtered_illiquid += max(0, raw_total - len(legs))
                        if len(legs) < 2:
                            continue
                        ev_id = str(ev.get("id") or "")
                        day_by_ev[ev_id] = _event_closed_utc_day(ev)
                        stats.events_selected_by_sport[sport] = (
                            stats.events_selected_by_sport.get(sport, 0) + 1
                        )
                        stats.legs_selected_by_sport[sport] = stats.legs_selected_by_sport.get(
                            sport, 0
                        ) + len(legs)
                        batch_selected.extend(legs)
                    # Free raw Gamma event dicts immediately before fetching CLOB bars
                    del page_admitted, extra_lists
                    gc.collect()

                    pop_res = await asyncio.gather(*(_populate(leg) for leg in batch_selected))
                    del batch_selected
                    by_ev: dict[str, list[HistoricalLegSeries]] = defaultdict(list)
                    for leg in pop_res:
                        if leg is not None:
                            by_ev[leg.meta.event_id].append(leg)
                    del pop_res

                    batch_pop: list[HistoricalLegSeries] = []
                    for ev_id, ev_legs in by_ev.items():
                        if len(ev_legs) < 2:
                            continue
                        games_seen_counter += 1
                        batch_pop.extend(ev_legs)
                        stats.events_populated_by_sport[sport] = (
                            stats.events_populated_by_sport.get(sport, 0) + 1
                        )
                        stats.legs_populated_by_sport[sport] = stats.legs_populated_by_sport.get(
                            sport, 0
                        ) + len(ev_legs)
                        b_cnt = sum(len(leg.bars_1m) for leg in ev_legs)
                        stats.bars_populated_by_sport[sport] = (
                            stats.bars_populated_by_sport.get(sport, 0) + b_cnt
                        )
                        pop_days[day_by_ev.get(ev_id, "unknown")] += 1
                        for leg in ev_legs:
                            if leg.bars_1m and (
                                earliest_bar_s == 0 or leg.bars_1m[0][0] < earliest_bar_s
                            ):
                                earliest_bar_s = leg.bars_1m[0][0]
                        if games_seen_counter % 4 == 1 and len(cross_reservoir) < 300:
                            cross_reservoir.append(
                                max(ev_legs, key=lambda item: item.market_volume_usd)
                            )

                    if batch_pop:
                        f_b, r_b = _write_leg_snapshots_daily_parquet(
                            base,
                            batch_pop,
                            priors=priors,
                            fidelity_min=fidelity,
                            batch_idx=batch_idx,
                        )
                        total_snap_files += f_b
                        total_snap_rows += r_b

                        # Sample same-event combos across every page so all months are represented
                        batch_combos = build_historical_combo_grid(
                            batch_pop,
                            max_same_event_combos=max(12, max_same_event_combos // 15),
                            max_shared_theme_combos=0,
                            max_cross_event_combos=0,
                            min_pre_bars=18,
                            max_pairs_per_event=max_pairs_per_event,
                            seed=seed + batch_idx,
                        )
                        same_event_combos.extend(batch_combos)

                        res_ids = {id(leg) for leg in cross_reservoir}
                        for leg in batch_pop:
                            if id(leg) not in res_ids:
                                leg.bars_1m = []
                            all_leg_stubs.append(leg)

                    batch_idx += 1
                    gc.collect()
                    log.info(
                        "[%s page %d] flushed -> totals: %d games | %d legs | %d 5m bars",
                        sport,
                        page_num,
                        sum(stats.events_populated_by_sport.values()),
                        len(all_leg_stubs),
                        total_snap_rows,
                    )

                if reached_illiquid_tail or n_raw_page < page_limit:
                    break

        if not all_leg_stubs:
            return stats, CompactionStats(), []

        rng = random.Random(seed)
        if len(same_event_combos) > max_same_event_combos:
            rng.shuffle(same_event_combos)
            same_event_combos = same_event_combos[:max_same_event_combos]

        cross_combos = build_historical_combo_grid(
            cross_reservoir,
            max_same_event_combos=0,
            max_shared_theme_combos=0,
            max_cross_event_combos=max_cross_event_combos,
            min_pre_bars=18,
            seed=seed + 999,
        )
        for leg in cross_reservoir:
            leg.bars_1m = []

        combos = same_event_combos + cross_combos
        combos.sort(key=lambda c: (c.eval_ts_s, c.rfq_id))

        stats.unique_utc_days = len(pop_days)
        stats.max_events_single_day = max(pop_days.values()) if pop_days else 0
        stats.total_events_populated = sum(stats.events_populated_by_sport.values())
        stats.total_legs_populated = len(all_leg_stubs)
        stats.total_bars_populated = total_snap_rows

        earliest_ns = (
            earliest_bar_s * 1_000_000_000 if earliest_bar_s > 0 else 1_700_000_000_000_000_000
        )
        comp_stats = _write_metadata_and_combos_parquet(
            base,
            all_leg_stubs,
            combos,
            earliest_bar_ns=earliest_ns,
            fidelity_min=fidelity,
        )
        comp_stats.files_processed += total_snap_files
        comp_stats.rows_written += total_snap_rows
        return stats, comp_stats, combos
    finally:
        if owns_client:
            await active_client.close()


def load_historical_combos_from_parquet(
    data_dir: str | Path,
) -> tuple[dict[str, LegMeta], dict[str, list[tuple[int, float]]], list[dict[str, Any]]]:
    """Load persisted official 1m Parquet dataset back cleanly in low memory."""
    import pyarrow.parquet as pq

    base = Path(data_dir)
    meta_tbl = load_parquet_table(base, "leg_metadata")
    rfq_tbl = load_parquet_table(base, "rfq_requests")
    settle_tbl = load_parquet_table(base, "settlements")

    leg_metas: dict[str, LegMeta] = {}
    for r in meta_tbl.to_pylist():
        pid = str(r["leg_position_id"])
        tags = tuple(str(t) for t in _parse_json_list(r.get("tags_json")))
        leg_metas[pid] = LegMeta(
            leg_position_id=pid,
            leg_condition_id=str(r.get("leg_condition_id") or ""),
            outcome_side=str(r.get("outcome_side") or "YES"),
            event_id=str(r.get("event_id") or ""),
            neg_risk_market_id=str(r.get("neg_risk_market_id") or ""),
            category=str(r.get("category") or "other"),
            subtype=str(r.get("subtype") or "binary"),
            entity=str(r.get("entity") or ""),
            direction_sign=int(r.get("direction_sign") or 1),
            line_value=r.get("line_value"),
            slug=str(r.get("slug") or ""),
            title=str(r.get("title") or ""),
            tags=tags,
            combo_status=str(r.get("combo_status") or "enabled"),
            end_ts_ms=int(r.get("end_ts_ms") or 0),
            is_live=bool(r.get("is_live") or False),
            half_split_prob=float(r.get("half_split_prob") or 0.0),
        )

    settle_by_cond: dict[str, dict[str, Any]] = {}
    for s in settle_tbl.to_pylist():
        settle_by_cond[str(s["condition_id"])] = s

    # Identify active legs referenced by combos first so we stream ONLY needed snapshots
    needed_legs: set[str] = set()
    raw_combos: list[dict[str, Any]] = []
    for req in rfq_tbl.to_pylist():
        cid = str(req["condition_id"])
        s = settle_by_cond.get(cid)
        if not s:
            continue
        leg_ids = [str(x) for x in _parse_json_list(req.get("leg_position_ids_json"))]
        if len(leg_ids) < 2 or not all(pid in leg_metas for pid in leg_ids):
            continue
        needed_legs.update(leg_ids)
        eval_ts_s = int(req["recv_ts_ns"]) // 1_000_000_000
        resolved_ts_s = int(s["resolved_at_ms"]) // 1000
        outcomes_raw = json.loads(s["leg_outcomes_json"]) if s.get("leg_outcomes_json") else []
        if isinstance(outcomes_raw, dict):
            leg_outcomes_map = {str(k): float(v) for k, v in outcomes_raw.items()}
        elif isinstance(outcomes_raw, list):
            leg_outcomes_map = {
                pid: float(outcomes_raw[i])
                for i, pid in enumerate(leg_ids)
                if i < len(outcomes_raw)
            }
        else:
            leg_outcomes_map = {}
        raw_combos.append(
            {
                "rfq_id": str(req["rfq_id"]),
                "condition_id": cid,
                "leg_ids": leg_ids,
                "eval_ts_s": eval_ts_s,
                "resolved_ts_s": resolved_ts_s,
                "payout_yes": float(s["payout_yes"]),
                "payout_no": float(s["payout_no"]),
                "settlement_mode": str(s.get("settlement_mode") or "BINARY"),
                "leg_outcomes": leg_outcomes_map,
                "direction": str(req.get("direction") or "BUY"),
            }
        )

    # Stream leg_snapshots file-by-file so peak RAM stays tiny
    bars_by_leg: dict[str, list[tuple[int, float]]] = defaultdict(list)
    snap_dir = base / "normalized" / "leg_snapshots"
    if snap_dir.exists():
        for pf in sorted(snap_dir.rglob("*.parquet")):
            tbl = pq.read_table(pf, columns=["leg_position_id", "vwap_mid_100", "recv_ts_ns"])
            pids_col = tbl["leg_position_id"].to_pylist()
            mids_col = tbl["vwap_mid_100"].to_numpy(zero_copy_only=False)
            ts_col = tbl["recv_ts_ns"].to_numpy(zero_copy_only=False) // 1_000_000_000
            for i in range(len(pids_col)):
                pid = pids_col[i]
                if pid in needed_legs:
                    m_val = float(mids_col[i])
                    if math.isfinite(m_val):
                        bars_by_leg[pid].append((int(ts_col[i]), m_val))

    for pid in bars_by_leg:
        bars_by_leg[pid].sort(key=lambda x: x[0])

    combos = [c for c in raw_combos if all(pid in bars_by_leg for pid in c["leg_ids"])]
    combos.sort(key=lambda c: (c["eval_ts_s"], c["rfq_id"]))
    return leg_metas, dict(bars_by_leg), combos
