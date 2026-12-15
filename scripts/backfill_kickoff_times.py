#!/usr/bin/env python3
"""Backfill exact causal match kickoff timestamps from Gamma API for all recorded events.

Gamma's `endDate` is +6h after kickoff on esports (Dota 2, Valorant, LoL) and +7d after
kickoff on tennis (ITF, ATP, WTA), while `gameStartTime` / `eventStartTime` / `events[0].startTime`
gives the actual match kickoff time.

Causality rule (zero lookahead):
- On tennis (and any market where `endDate - gameStartTime` is in [5.5d, 8.5d]), Gamma sometimes
  overwrites `gameStartTime` after a court delay with the *actual* court start timestamp (often
  carrying fractional seconds, e.g. `06:12:49.33+00`, while `endDate - 7d` is the original
  scheduled `04:30:00+00` slot).
- Taking `min(game_start_ms, end_date_ms - 7d)` whenever `endDate - gameStartTime` is ~7 days
  (and `min(game_start_ms, end_date_ms)` otherwise) guarantees we NEVER use a post-delay future
  timestamp to stay open longer than scheduled kickoff, AND we block every match once it hits
  its earliest known start time.
"""

from __future__ import annotations

import asyncio
import glob
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq

SEVEN_DAYS_MS = 7 * 86_400_000
FIVE_HALF_DAYS_MS = int(5.5 * 86_400_000)
EIGHT_HALF_DAYS_MS = int(8.5 * 86_400_000)


def parse_iso_ms(val: Any) -> int:
    if not val:
        return 0
    s = str(val).strip()
    if not s:
        return 0
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    elif s.endswith("+00"):
        s = s + ":00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return int(dt.timestamp() * 1000)
    except ValueError:
        return 0


def compute_causal_kickoff_ms(
    *,
    game_start_ms: int,
    event_start_ms: int,
    ev0_start_ms: int,
    end_date_ms: int,
) -> tuple[int, str]:
    """Return `(causal_kickoff_ms, rule_tag)` without lookahead."""
    starts = [x for x in (game_start_ms, event_start_ms, ev0_start_ms) if x > 0]
    raw_start = min(starts) if starts else 0
    if raw_start > 0:
        if end_date_ms > 0:
            diff = end_date_ms - raw_start
            if FIVE_HALF_DAYS_MS <= diff <= EIGHT_HALF_DAYS_MS:
                # Tennis +7d pattern: original scheduled slot is `endDate - 7d`.
                # Taking min(raw_start, endDate - 7d) avoids post-delay lookahead.
                sched_ms = end_date_ms - SEVEN_DAYS_MS
                if sched_ms < raw_start:
                    return sched_ms, "tennis_end_minus_7d"
                return raw_start, "tennis_game_start"
            if end_date_ms < raw_start:
                return end_date_ms, "min_end_date"
        return raw_start, "game_start"
    if end_date_ms > 0:
        return end_date_ms, "end_date_fallback"
    return 0, "none"


async def fetch_chunk(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    pids: list[str],
    closed: str,
) -> list[dict[str, Any]]:
    url = "https://gamma-api.polymarket.com/markets/keyset"
    params = [("position_ids", p) for p in pids] + [("closed", closed)]
    async with sem:
        for attempt in range(4):
            try:
                resp = await client.get(url, params=params)
                if resp.status_code == 429:
                    await asyncio.sleep(1.0 + attempt * 1.5)
                    continue
                resp.raise_for_status()
                data = resp.json()
                return data.get("markets", []) if isinstance(data, dict) else []
            except Exception:
                if attempt == 3:
                    return []
                await asyncio.sleep(0.5 + attempt * 1.0)
    return []


async def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_path = root / "data/live/kickoff_times.json"

    t0 = time.monotonic()
    files = sorted(glob.glob(str(root / "data/live/normalized/leg_metadata/**/*.parquet"), recursive=True))
    # Map unique event_id -> representative (pid, slug, category, end_ts_ms)
    # Also track all (pid -> event_id) for zero-end fallback legs where event_id is a hex conditionId
    ev_rep: dict[str, tuple[str, str, str, int]] = {}
    for p in files:
        t = pq.read_table(
            p,
            columns=["leg_position_id", "event_id", "category", "slug", "end_ts_ms"],
            use_threads=False,
        )
        for pid, ev, cat, slug, end_ms in zip(
            t["leg_position_id"].to_pylist(),
            t["event_id"].to_pylist(),
            t["category"].to_pylist(),
            t["slug"].to_pylist(),
            t["end_ts_ms"].to_pylist(),
            strict=True,
        ):
            if not pid or not ev:
                continue
            prev = ev_rep.get(ev)
            if prev is None or (prev[3] == 0 and end_ms):
                ev_rep[ev] = (pid, slug or "", cat or "", int(end_ms or 0))

    print(f"Found {len(ev_rep):,} unique event_ids across {len(files)} files ({time.monotonic()-t0:.1f}s)", flush=True)

    rep_pid_to_evs: dict[str, list[str]] = {}
    for ev, (pid, _, _, _) in ev_rep.items():
        rep_pid_to_evs.setdefault(pid, []).append(ev)

    all_pids = list(rep_pid_to_evs.keys())
    found_by_pid: dict[str, dict[str, Any]] = {}

    sem = asyncio.Semaphore(12)
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(20.0, connect=10.0),
        headers={"User-Agent": "poly-rfq-maker/kickoff-backfill"},
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=16),
    ) as client:
        # Pass 1: closed=true (most Dec 9-14 matches are already closed)
        chunks = [all_pids[i : i + 20] for i in range(0, len(all_pids), 20)]
        t1 = time.monotonic()
        res1 = await asyncio.gather(*(fetch_chunk(client, sem, ch, "true") for ch in chunks))
        for mkts in res1:
            for m in mkts:
                raw_pids = m.get("positionIds") or m.get("position_ids") or m.get("clobTokenIds") or "[]"
                if isinstance(raw_pids, str):
                    try:
                        raw_pids = json.loads(raw_pids)
                    except Exception:
                        raw_pids = []
                for rp in raw_pids:
                    rps = str(rp)
                    if rps in rep_pid_to_evs:
                        found_by_pid[rps] = m
        print(f"Pass 1 (closed=true): matched {len(found_by_pid):,}/{len(all_pids):,} rep pids in {time.monotonic()-t1:.1f}s", flush=True)

        # Pass 2: closed=false for remaining open markets
        rem_pids = [p for p in all_pids if p not in found_by_pid]
        if rem_pids:
            t2 = time.monotonic()
            chunks2 = [rem_pids[i : i + 20] for i in range(0, len(rem_pids), 20)]
            res2 = await asyncio.gather(*(fetch_chunk(client, sem, ch, "false") for ch in chunks2))
            for mkts in res2:
                for m in mkts:
                    raw_pids = m.get("positionIds") or m.get("position_ids") or m.get("clobTokenIds") or "[]"
                    if isinstance(raw_pids, str):
                        try:
                            raw_pids = json.loads(raw_pids)
                        except Exception:
                            raw_pids = []
                    for rp in raw_pids:
                        rps = str(rp)
                        if rps in rep_pid_to_evs and rps not in found_by_pid:
                            found_by_pid[rps] = m
            print(f"Pass 2 (closed=false): matched {len(found_by_pid):,}/{len(all_pids):,} rep pids total in {time.monotonic()-t2:.1f}s", flush=True)

    # Build event_id -> causal kickoff_ms AND condition_id -> causal kickoff_ms
    event_kickoff: dict[str, int] = {}
    cond_kickoff: dict[str, int] = {}
    pid_kickoff: dict[str, int] = {}
    rules = Counter()
    frac_count = 0
    shifted_esports = 0
    shifted_tennis = 0

    for pid, m in found_by_pid.items():
        ev0 = (m.get("events") or [{}])[0] if isinstance(m.get("events"), list) and m.get("events") else {}
        gs_raw = str(m.get("gameStartTime") or "")
        if "." in gs_raw:
            frac_count += 1
        gs_ms = parse_iso_ms(m.get("gameStartTime"))
        es_ms = parse_iso_ms(m.get("eventStartTime"))
        ev0_ms = parse_iso_ms(ev0.get("startTime"))
        ed_ms = parse_iso_ms(m.get("endDate") or ev0.get("endDate"))
        k_ms, tag = compute_causal_kickoff_ms(
            game_start_ms=gs_ms,
            event_start_ms=es_ms,
            ev0_start_ms=ev0_ms,
            end_date_ms=ed_ms,
        )
        rules[tag] += 1
        if k_ms > 0 and ed_ms > 0:
            diff_h = (ed_ms - k_ms) / 3_600_000.0
            if 4.0 <= diff_h <= 12.0:
                shifted_esports += 1
            elif diff_h >= 100.0:
                shifted_tennis += 1
        if k_ms <= 0:
            continue
        # Record under both the historical event_id(s) AND the Gamma event_id AND conditionId AND positionIds
        for ev in rep_pid_to_evs.get(pid, ()):
            event_kickoff[ev] = min(event_kickoff[ev], k_ms) if ev in event_kickoff else k_ms
        g_ev = str(ev0.get("id") or "")
        if g_ev:
            event_kickoff[g_ev] = min(event_kickoff[g_ev], k_ms) if g_ev in event_kickoff else k_ms
        cid = str(m.get("conditionId") or m.get("condition_id") or "")
        if cid:
            cond_kickoff[cid] = min(cond_kickoff[cid], k_ms) if cid in cond_kickoff else k_ms
        raw_pids = m.get("positionIds") or m.get("position_ids") or []
        if isinstance(raw_pids, str):
            try:
                raw_pids = json.loads(raw_pids)
            except Exception:
                raw_pids = []
        for rp in raw_pids:
            pid_kickoff[str(rp)] = k_ms

    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "stats": {
            "unique_events_scanned": len(ev_rep),
            "rep_pids_matched": len(found_by_pid),
            "event_kickoffs": len(event_kickoff),
            "cond_kickoffs": len(cond_kickoff),
            "pid_kickoffs": len(pid_kickoff),
            "rules": dict(rules),
            "fractional_game_start_count": frac_count,
            "shifted_4h_to_12h_esports": shifted_esports,
            "shifted_gt_100h_tennis_cs2": shifted_tennis,
        },
        "event_kickoff_ms": event_kickoff,
        "cond_kickoff_ms": cond_kickoff,
        "pid_kickoff_ms": pid_kickoff,
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")))
    print("\n=== BACKFILL SUMMARY ===")
    print(json.dumps(payload["stats"], indent=2))
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    # Audit against previous 1,437 M7 fills!
    bt_path = root / "reports/desk_backtest.json"
    if bt_path.exists():
        db = json.loads(bt_path.read_text())
        fills = db["strategies"]["m7"]["fills"]
        # Load leg -> (event_id, condition_id, category, end_ts_ms)
        leg_info = {}
        for p in files:
            t = pq.read_table(p, columns=["leg_position_id", "leg_condition_id", "event_id", "category", "end_ts_ms"], use_threads=False)
            for pid, cid, ev, cat, em in zip(
                t["leg_position_id"].to_pylist(),
                t["leg_condition_id"].to_pylist(),
                t["event_id"].to_pylist(),
                t["category"].to_pylist(),
                t["end_ts_ms"].to_pylist(),
                strict=True,
            ):
                if pid not in leg_info or (leg_info[pid][3] == 0 and em):
                    leg_info[pid] = (ev or "", cid or "", cat or "", int(em or 0))
        live_leaked = []
        clean_pre = []
        unknown_k = []
        for x in fills:
            sub_ms = x["submitted_ns"] // 1_000_000
            is_leaked = False
            is_unk = False
            for pid in x["leg_ids"]:
                ev, cid, cat, em = leg_info.get(pid, ("", "", "sports", 0))
                if cat != "sports":
                    continue
                k_ms = event_kickoff.get(ev) or cond_kickoff.get(cid) or pid_kickoff.get(pid) or em
                if k_ms <= 0:
                    is_unk = True
                elif sub_ms >= k_ms:
                    is_leaked = True
            if is_leaked:
                live_leaked.append(x)
            elif is_unk:
                unknown_k.append(x)
            else:
                clean_pre.append(x)
        def pstat(name, arr):
            s = [x for x in arr if x["settled"]]
            real = sum(x["realized_pnl"] for x in s)
            by_t = Counter(x["market_type"] for x in arr)
            print(f"  {name:24s}: fills={len(arr):4d} (settled={len(s):4d}) | real=${real:+8.2f} | top={by_t.most_common(5)}")
        print("\n=== AUDIT OF PREVIOUS 1,437 M7 FILLS AGAINST REAL GAMMA KICKOFFS ===")
        pstat("LIVE LEAKED (sub>=kick)", live_leaked)
        pstat("UNKNOWN KICKOFF (k==0)", unknown_k)
        pstat("CLEAN PRE-MATCH", clean_pre)


if __name__ == "__main__":
    asyncio.run(main())
