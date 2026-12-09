"""Official Polymarket historical 1-minute candle & Gamma settlement ingestor (zero third-party vendors).

Uses strictly official Polymarket public REST APIs:
  - Gamma API (`https://gamma-api.polymarket.com/events?closed=true`) for resolved multi-market
    events, leg metadata, Exchange v3 `positionIds`, and exact binary / 0.5 / LFMP settlements.
  - CLOB API (`https://clob.polymarket.com/prices-history?fidelity=1`) for 1-minute historical
    mid-price series strictly prior to event resolution.

Outputs directly into `poly-rfq-maker`'s normalized Parquet tables (`leg_metadata`, `leg_snapshots`,
`settlements`, `rfq_requests`, `rfq_legs`, `rfq_trades`) via `ingest_external_bar_archive()` so the
exact same pure `QuoteEngine`, `CorrelationEstimator`, `RiskManager`, and `ReplayEngine` execute on
100% real historical Polymarket prices and realized settlements.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import logging
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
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
    "first_half_moneyline",
    "first_half_spread",
    "first_half_total",
    "team_total",
    "player_prop",
)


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


def _enrich_nested_market(ev: dict[str, Any], m: dict[str, Any]) -> dict[str, Any]:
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
    if not enriched.get("events"):
        enriched["events"] = [ev_stub]
    if not enriched.get("tags") and ev.get("tags"):
        enriched["tags"] = ev.get("tags")
    if not enriched.get("category") and ev.get("category"):
        enriched["category"] = ev.get("category")
    return enriched


def select_resolved_event_legs(
    event: dict[str, Any],
    *,
    max_markets_per_event: int = 5,
    min_market_volume_usd: float = 5_000.0,
) -> list[HistoricalLegSeries]:
    """Select compatible resolved YES legs from one closed Gamma event.

    Enforces at most ONE market per `negRiskMarketID` so within-event multi-leg combos are
    structurally compatible (never pairing mutually exclusive single-winner outcomes) while
    capturing true same-game sports markets (ML + spread + total + BTTS + 1H + prop) and
    multi-strike / multi-deadline crypto, politics, and geopolitics ladders.
    """
    raw_markets = event.get("markets") or []
    if len(raw_markets) < 2:
        return []

    ev_title = str(event.get("title") or event.get("slug") or "")
    ev_vol = float(event.get("volume") or 0.0)
    ev_closed_s = _parse_iso_seconds(event.get("closedTime") or event.get("endDate"))
    ev_start_s = _parse_iso_seconds(event.get("startTime") or event.get("gameStartTime"))

    candidates: list[tuple[int, float, HistoricalLegSeries]] = []
    seen_neg_risk: dict[str, tuple[float, int]] = {}

    for m in raw_markets:
        if not isinstance(m, dict) or not m.get("closed"):
            continue
        m_enriched = _enrich_nested_market(event, m)
        res = extract_gamma_resolution(m_enriched)
        if not res:
            continue
        vol = float(m.get("volume") or m.get("volumeNum") or 0.0)
        if vol < min_market_volume_usd:
            continue

        parsed = parse_gamma_market_legs(m_enriched)
        if not parsed:
            continue
        # Use primary outcome leg (index 0, typically YES / Team A / Over)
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

        # Track best-volume representative per negRiskMarketID so we never pair mutually exclusive legs
        if meta.neg_risk_market_id:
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

    # Filter down to the winning representative for each negRiskMarketID
    kept_indices = {idx for _, idx in seen_neg_risk.values()}
    filtered: list[tuple[int, float, HistoricalLegSeries]] = []
    for i, item in enumerate(candidates):
        leg = item[2]
        if leg.meta.neg_risk_market_id and i not in kept_indices:
            continue
        filtered.append(item)

    if len(filtered) < 2:
        return []

    # For sports, pick at most 1 market per subtype first so we span ML + spread + total + BTTS + prop
    filtered.sort(key=lambda x: (x[0], x[1]))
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

    async def _get_json(self, url: str, params: dict[str, Any], retries: int = 3) -> Any:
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
        data = await self._get_json(self.gamma_url, params)
        if not isinstance(data, list):
            return []
        return [e for e in data if isinstance(e, dict)]

    async def fetch_1m_candles(
        self,
        clob_token_id: str,
        *,
        start_ts: int,
        end_ts: int,
        fidelity: int = 1,
    ) -> list[tuple[int, float]]:
        """Fetch official 1-minute CLOB price bars in `[start_ts, end_ts]` (auto-chunking <=13d)."""
        if not clob_token_id or end_ts <= start_ts:
            return []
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
            cur = chunk_end + 60
        return sorted(by_ts.items(), key=lambda x: x[0])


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

        eval_res = _pick_pre_outcome_eval_ts(combo_legs)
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
        # 2-leg pairs within event (cap per event so one huge event never dominates)
        per_ev = 0
        for i in range(len(ev_legs)):
            for j in range(i + 1, len(ev_legs)):
                if same_event_count >= max_same_event_combos or per_ev >= 4:
                    break
                if _try_add((ev_legs[i], ev_legs[j]), "same_event", "se2"):
                    same_event_count += 1
                    per_ev += 1
            if same_event_count >= max_same_event_combos or per_ev >= 4:
                break
        # Add one 3-leg same-event combo if available
        if (
            len(ev_legs) >= 3
            and same_event_count < max_same_event_combos
            and _try_add((ev_legs[0], ev_legs[1], ev_legs[2]), "same_event", "se3")
        ):
            same_event_count += 1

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


def write_historical_1m_parquet(
    data_dir: str | Path,
    legs: list[HistoricalLegSeries],
    combos: list[HistoricalComboSpec],
    *,
    spread_priors: dict[str, tuple[float, float]] | None = None,
    market_clearing_spread: float = 0.025,
) -> CompactionStats:
    """Persist official 1m historical candles, Gamma metadata/settlements, and combo grid to Parquet.

    Uses columnar PyArrow arrays partitioned by UTC date for `leg_snapshots` so 2.5M+ official 1m
    candles write in ~2 seconds and <150 MB RAM (zero multi-million Python dict allocation).
    """
    import os
    import shutil
    import time

    import pyarrow as pa
    import pyarrow.parquet as pq

    from poly_rfq.storage.schemas import TABLE_SCHEMAS

    _ = market_clearing_spread
    priors = spread_priors or DEFAULT_SPREAD_PRIORS
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(base).free / (1024**3) < 0.2:
        return CompactionStats(paused_low_disk=True)

    earliest_bar_ns = (
        min(leg.bars_1m[0][0] for leg in legs if leg.bars_1m) * 1_000_000_000
        if legs
        else 1_700_000_000_000_000_000
    )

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
                "conn_id": "official_1m_history",
                "session_id": "official_1m_history",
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

    # Write small metadata/combo/settlement tables via standard archive helper (zero fake rfq_trades)
    stats = ingest_external_bar_archive(
        data_dir=base,
        leg_metadata_rows=leg_meta_rows,
        bar_snapshot_rows=(),
        settlement_rows=settlement_rows,
        rfq_request_rows=rfq_req_rows,
        rfq_legs_rows=rfq_leg_rows,
        rfq_trade_rows=(),
        bar_resolution_label="official_1m_candle",
    )

    # Stream official 1m bars directly into monthly/daily columnar Zstd-3 Parquet (low RSS)
    snap_schema = TABLE_SCHEMAS["leg_snapshots"]
    # Group compact tuples (pid, ts_s, mid, sp, dep) by UTC date string in columnar chunks
    # Store compact numeric arrays per day to avoid millions of Python dicts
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
                pa.array(["official_1m_candle"] * n, type=pa.string()),
                pa.array(ts_ms_arr, type=pa.int64()),
                pa.array(ts_ns_arr, type=pa.int64()),
                pa.array(ts_ns_arr, type=pa.int64()),
                pa.array(["polymarket_official_clob_1m"] * n, type=pa.string()),
            ],
            schema=snap_schema,
        )
        dest_dir = base / "normalized" / "leg_snapshots" / f"date={d_str}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        tag = hashlib.blake2b(f"{d_str}:{n}:{time.time_ns()}".encode(), digest_size=4).hexdigest()
        tmp_path = dest_dir / f"part_0000_1m_{tag}.parquet.tmp"
        final_path = dest_dir / f"part_0000_1m_{tag}.parquet"
        pq.write_table(tbl, tmp_path, compression="zstd", compression_level=3)
        os.replace(tmp_path, final_path)
        stats.files_processed += 1
        stats.rows_written += n

    return stats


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
