#!/usr/bin/env python3
"""Live Paper-Trading Desk Runner (M7 4D Physics + $50k Risk + Hourly Parquet + 30m Reports + Web UI).

Use --journal CAPTURE --data-dir EXPERIMENT for the independent, credential-free
S0-H60 paper consumer (docs/journal_paper_desk.md). All descriptions below
refer to the older, independently connected mode, not --journal.

Runs cleanly alongside existing `data/live` listeners into its own isolated `--data-dir` (default: `data/paper_live`):
  1. Listens to live Polymarket Combos RFQ WS & sharded CLOB Market WS (auto-reconnecting safely).
  2. Prices every non-bot RFQ with M7 4D Latent-Score Physics + causal live/jump toxicity guard +
     unmodeled same-game guard + $50k match_key-unified risk controls, plus 3 parallel shadow
     counterfactuals (`naive_rho0`, `m7_shock_-0.15`, `m7_shock_+0.15`) for live correlation sensitivity.
  3. Writes complete logs to hourly UTC JSONL files (`jsonl/<stream>/YYYY-MM-DD_HH.jsonl`),
     auto-compresses closed hours into verified Zstd-3 Parquet (`parquet/<stream>/date=.../hour=....parquet`),
     and removes the compressed JSONL only after row-count verification passes.
  4. Writes concise, plain-English 30-minute reports matching replay metrics (`reports/`).
  5. Hosts a calm, ADHD/BPD-friendly live Web Desk on `http://127.0.0.1:8787`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import resource
import signal
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poly_rfq.config import AppConfig, configure_desk_pricing, load_config, load_credentials
from poly_rfq.execution.desk_ui import DeskWebServer
from poly_rfq.execution.paper_desk import (
    AsyncHourlyLogSink,
    CompactionEvent,
    HourlyParquetLogger,
    ReportEngine,
    StrategyTracker,
    reconstruct_checkpoint_from_logs,
    utc_hour_key,
    utc_iso,
)
from poly_rfq.execution.rate_limit import build_requester_bot_filter
from poly_rfq.feeds.catalog import CatalogClient, MarketCatalog
from poly_rfq.feeds.clob_ws import ClobMarketListener
from poly_rfq.feeds.health import FeedHealth, ProcessCPU, fresh_book
from poly_rfq.feeds.recovery import ContinuousJumps
from poly_rfq.feeds.rfq_ws import CombosRFQListener, FatalAuthError
from poly_rfq.fixed_point import e6_to_float, multiplicative_settlement
from poly_rfq.pricing.leg_fair import estimate_leg_fair
from poly_rfq.pricing.physics import Soccer4DCalibrator, extract_match_key, parse_sport_from_meta
from poly_rfq.types import LegBook, LegMeta, RFQRequest, RFQTrade, Settlement

log = logging.getLogger("poly_rfq.paper_desk_runner")

_REDACT_KEYS = frozenset(
    {"apiKey", "secret", "passphrase", "signer_address", "maker_address", "address", "auth", "identity"}
)


def _redact_payload(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: ("<redacted>" if k in _REDACT_KEYS else _redact_payload(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_redact_payload(x) for x in obj]
    return obj


def _rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _fmt_uptime(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def _short_leg_summary(metas: list[LegMeta | None], pids: tuple[str, ...]) -> str:
    parts = []
    for meta, pid in zip(metas, pids, strict=False):
        if meta is None:
            parts.append(f"unresolved:{pid[:8]}")
        else:
            title = (meta.title or meta.slug or pid[:8]).strip()
            if len(title) > 46:
                title = title[:43] + "..."
            side_tag = f"[{meta.outcome_side}]" if meta.outcome_side else ""
            parts.append(f"{title} {side_tag}".strip())
    return " + ".join(parts)


def _open_combos(trackers: list[StrategyTracker]) -> dict[str, tuple[str, ...]]:
    return {
        f.condition_id: f.leg_ids
        for tracker in trackers
        for f in tracker.open_fills
        if f.condition_id and f.leg_ids
    }


def _recover_outcomes(
    directory: Path, trackers: list[StrategyTracker], *, now_ns: int
) -> dict[str, float]:
    """Read the listener's normalized settlements for held combos as of this restart."""
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    expected = _open_combos(trackers)
    if not expected:
        return {}
    latest_fill: dict[str, int] = {}
    for tracker in trackers:
        for f in tracker.open_fills:
            latest_fill[f.condition_id] = max(latest_fill.get(f.condition_id, 0), f.filled_ts_ns)
    columns = [
        "condition_id",
        "leg_position_ids_json",
        "leg_outcomes_json",
        "payout_yes",
        "payout_no",
        "recv_ts_ns",
        "resolved_at_ms",
    ]
    known: dict[str, float] = {}
    for path in sorted(directory.rglob("*.parquet")):
        with pq.ParquetFile(path) as reader:
            for batch in reader.iter_batches(columns=columns, batch_size=2048, use_threads=False):
                for row in batch.to_pylist():
                    cid = row.get("condition_id")
                    if cid not in expected:
                        continue
                    ts = int(row["recv_ts_ns"])
                    if not latest_fill[cid] <= ts <= now_ns:
                        continue
                    if row["resolved_at_ms"] * 1_000_000 > now_ns:
                        continue
                    ids = json.loads(row["leg_position_ids_json"])
                    if sorted(ids) != sorted(expected[cid]):
                        continue
                    outcomes = json.loads(row["leg_outcomes_json"])
                    yes, no, _ = multiplicative_settlement(outcomes)
                    if (
                        len(ids) != len(outcomes)
                        or not abs(yes - row["payout_yes"]) <= 1e-9
                        or not abs(no - row["payout_no"]) <= 1e-9
                    ):
                        raise ValueError(f"Inconsistent payout in {path.name} for {cid}")
                    for lid, value in zip(ids, outcomes, strict=True):
                        if known.setdefault(lid, value) != value:
                            raise ValueError(f"Conflicting settlements for leg {lid}")
    return known


def _guard_profile(data_path: Path, guarded_s0: bool, cutoff_min: float, fresh: bool) -> dict:
    """Fail closed across strategy changes, including legacy directories without a marker."""
    marker = data_path / "guarded-s0.json"
    if not guarded_s0:
        if marker.exists():
            raise ValueError("Guarded S0 directory; select --guarded-s0 or a separate --data-dir")
        return dict(max_trailing_jump=0.0, pre_kickoff_cutoff_s=max(0.0, cutoff_min*60.0))
    if cutoff_min != 30.0:
        raise ValueError("Guarded S0 requires a 30-minute expiry buffer")
    guards = dict(max_trailing_jump=0.04, expiry_buffer_s=1800.0)
    expected = dict(profile="m7_s0_continuous_v1", history_s=180, quote_ttl_s=25, **guards)
    if marker.exists():
        if fresh or json.loads(marker.read_text()) != expected:
            raise ValueError("Profile mismatch or fresh run: choose an empty --data-dir")
    else:
        if any(data_path.iterdir()):
            raise ValueError("Guarded S0 requires an empty --data-dir, not an existing legacy ledger")
        with marker.open("x", encoding="utf-8") as out:
            json.dump(expected, out, sort_keys=True)
    return guards


async def run_paper_desk(
    cfg: AppConfig,
    *,
    env_path: str,
    data_dir: str,
    host: str = "127.0.0.1",
    port: int = 8787,
    duration_s: float = 0.0,
    report_interval_min: float = 30.0,
    compact_check_s: float = 60.0,
    print_quotes: bool = False,
    test_reconnect_after_s: float = 0.0,
    pre_kickoff_cutoff_min: float = 30.0,
    guarded_s0: bool = False,
    fresh: bool = False,
    settlement_dir: Path | None = None,
) -> None:
    creds = load_credentials(env_path)
    if not creds.has_l2_auth:
        raise RuntimeError(
            f"Missing Polymarket L2 credentials in environment or {env_path}. "
            "Set POLY_API_KEY, POLY_API_SECRET, POLY_API_PASSPHRASE, POLY_SIGNER_ADDRESS, POLY_MAKER_ADDRESS."
        )

    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    # A change of eligibility must never inherit a pre-H60 portfolio.
    marker = data_path / "quote-policy.json"
    policy = {"policy": "h60-v1", "guarded_s0": guarded_s0, "cutoff_min": pre_kickoff_cutoff_min}
    if marker.exists():
        if json.loads(marker.read_text()) != policy:
            raise ValueError("Quote policy mismatch; use an empty --data-dir")
    elif any(data_path.iterdir()):
        raise ValueError("H60 requires an empty --data-dir, not an older paper portfolio")
    guards = _guard_profile(data_path, guarded_s0, pre_kickoff_cutoff_min, fresh)
    if not marker.exists():
        with marker.open("x", encoding="utf-8") as out:
            json.dump(policy, out, sort_keys=True)
    state_dir = data_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    session_id = f"desk-{uuid.uuid4().hex[:8]}"
    started_ts_ns = time.time_ns()
    started_mono = time.monotonic()

    configure_desk_pricing(cfg.pricing)
    # Follow Polymarket CLOB WS guidance (~500 tokens/socket) across up to 28 shards
    # With binary YES/NO complement deduplication, 14,000 subscribed tokens cover up to 28,000 legs.
    cfg.feeds.clob_ws_tokens_per_socket = 500
    cfg.feeds.clob_ws_max_sockets = 28
    cfg.feeds.clob_ws_max_tracked_legs = 14_000
    cfg.feeds.clob_ws_dedup_complements = True

    # Core components
    logger = HourlyParquetLogger(
        data_path,
        zstd_level=cfg.storage.zstd_level,
        min_free_gib=cfg.storage.min_free_gib,
    )
    sink = AsyncHourlyLogSink(logger, max_queue=20_000)
    report_engine = ReportEngine(data_path)
    catalog = MarketCatalog(max_legs=250_000)
    jumps = ContinuousJumps()
    calibrator = Soccer4DCalibrator(bucket_seconds=120)
    proc = ProcessCPU()

    # All four trackers see identical admission settings, independent portfolios.
    options = dict(
        reject_live_toxicity=True, latency_guard_ms=0.0, enforce_deadline=False,
        quote_ttl_s=25.0, require_ws_health=True, **guards,
    )
    primary = StrategyTracker(
        "m7_s0_continuous_v1" if guarded_s0 else "m7_default", mode="m7", is_primary=True, **options,
    )
    shadows = [
        StrategyTracker("naive_rho0", mode="naive", reject_unmodeled_se=False, **options),
        StrategyTracker("m7_shock_-0.15", mode="m7", corr_shock=-0.15, **options),
        StrategyTracker("m7_shock_+0.15", mode="m7", corr_shock=+0.15, **options),
    ]
    shadow_naive, shadow_lo, shadow_hi = shadows
    all_trackers = [primary, *shadows]
    shadow_calibrators = {sh.name: Soccer4DCalibrator(bucket_seconds=120) for sh in shadows}

    # Bounded live UI ring buffers (keeps RAM lean even over multi-day runs)
    recent_decisions: deque[dict[str, Any]] = deque(maxlen=150)
    recent_fills: deque[dict[str, Any]] = deque(maxlen=100)
    infra_events: deque[dict[str, Any]] = deque(maxlen=100)
    eval_lat_ms: deque[float] = deque(maxlen=2000)
    leg_resolutions: dict[str, float] = {}

    def push_infra_event(level: str, message: str) -> None:
        ev = {"ts_utc": utc_iso(), "level": level, "message": message}
        infra_events.appendleft(ev)
        sink.write("infra_health", {"event_type": "event", **ev})
        log.info("[INFRA %s] %s", level, message)

    checkpoint_path = state_dir / "checkpoint.json"

    def save_checkpoint_atomic() -> None:
        payload = {
            "version": 1,
            "saved_ts_ns": time.time_ns(),
            "started_ts_ns": started_ts_ns,
            "primary": primary.to_checkpoint(),
            "shadows": {sh.name: sh.to_checkpoint() for sh in shadows},
            "storage": logger.to_checkpoint(),
            "recent_decisions": list(recent_decisions)[:150],
            "recent_fills": list(recent_fills)[:100],
            "infra_events": list(infra_events)[:60],
            "leg_resolutions": dict(leg_resolutions),
        }
        tmp_cp = state_dir / f".checkpoint.{os.getpid()}.tmp"
        tmp_cp.write_text(json.dumps(payload, separators=(",", ":"), default=str), encoding="utf-8")
        os.replace(tmp_cp, checkpoint_path)

    # Restore previous checkpoint (or stream-reconstruct from existing Parquets/JSONL if upgrading)
    if not fresh:
        ckpt: dict[str, Any] | None = None
        ckpt_src = ""
        if checkpoint_path.exists():
            with contextlib.suppress(Exception):
                ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                ckpt_src = "checkpoint.json"
        if ckpt is None:
            ckpt = reconstruct_checkpoint_from_logs(data_path)
            ckpt_src = "historical Parquet/JSONL logs"
            if ckpt is None and checkpoint_path.exists():
                raise ValueError("Cannot restore unreadable checkpoint without execution logs")
        if isinstance(ckpt, dict):
            if ckpt.get("started_ts_ns"):
                started_ts_ns = int(ckpt["started_ts_ns"])
            primary.load_checkpoint(ckpt.get("primary") or {})
            sh_map = ckpt.get("shadows") or {}
            for sh in shadows:
                if sh.name in sh_map:
                    sh.load_checkpoint(sh_map[sh.name])
            logger.load_checkpoint(ckpt.get("storage") or {})
            for item in reversed(ckpt.get("recent_decisions") or []):
                if isinstance(item, dict):
                    recent_decisions.appendleft(item)
            for item in reversed(ckpt.get("recent_fills") or []):
                if isinstance(item, dict):
                    recent_fills.appendleft(item)
            for item in reversed(ckpt.get("infra_events") or []):
                if isinstance(item, dict):
                    infra_events.appendleft(item)
            for k, v in (ckpt.get("leg_resolutions") or {}).items():
                leg_resolutions[str(k)] = float(v)
            # Book recovered outcomes now, never backdate them into previous risk decisions.
            restore_ns = time.time_ns()
            if settlement_dir is not None:
                recovered = _recover_outcomes(settlement_dir, all_trackers, now_ns=restore_ns)
                for pid, value in recovered.items():
                    if leg_resolutions.setdefault(pid, value) != value:
                        raise ValueError(f"Checkpoint conflicts with settlement for leg {pid}")
            for pid, value in leg_resolutions.items():
                catalog.record_leg_resolution(pid, value)
            for tracker in all_trackers:
                tracker.settle_resolved_legs(leg_resolutions, now_ns=restore_ns)
                tracker.update_open_marks({}, leg_resolutions=leg_resolutions)
            push_infra_event(
                "RESTORE",
                f"Restored state from {ckpt_src}: {primary.counts['quoted']:,} quotes, "
                f"{len(primary.open_fills)} open / {len(primary.settled_fills)} settled fills, "
                f"locked=${primary.exec_locked:,.2f}, realized=${primary.realized_pnl:+,.2f}, "
                f"parquets={logger.total_compacted_files}",
            )
            save_checkpoint_atomic()

    push_infra_event("INFO", f"Paper Desk session {session_id} starting (data_dir={data_path})")

    # --- Catalog & Settlement Callbacks (deduplicated leg_metadata writes) ---
    seen_leg_sig: dict[str, tuple[bool, str]] = {}

    def on_leg_metadata(meta: LegMeta, recv_ts_ns: int) -> None:
        sig = (bool(meta.is_live), str(meta.combo_status), int(meta.end_ts_ms))
        if seen_leg_sig.get(meta.leg_position_id) == sig:
            return
        if len(seen_leg_sig) > 30_000:
            seen_leg_sig.clear()
        seen_leg_sig[meta.leg_position_id] = sig
        match_key = extract_match_key(meta)
        for tracker in all_trackers:
            tracker.restore_match_key(meta.leg_position_id, match_key)
        sink.write(
            "leg_metadata",
            {
                "leg_position_id": meta.leg_position_id,
                "leg_condition_id": meta.leg_condition_id,
                "outcome_side": meta.outcome_side,
                "event_id": meta.event_id,
                "match_key": match_key,
                "neg_risk_market_id": meta.neg_risk_market_id,
                "category": meta.category,
                "subtype": meta.subtype,
                "entity": meta.entity,
                "direction_sign": meta.direction_sign,
                "line_value": meta.line_value,
                "slug": meta.slug,
                "title": meta.title,
                "tags_json": json.dumps(list(meta.tags)),
                "combo_status": meta.combo_status,
                "end_ts_ms": meta.end_ts_ms,
                "is_live": meta.is_live,
                "ts_ns": recv_ts_ns,
            },
            ts_ns=recv_ts_ns,
        )

    def _apply_settlement(st: Settlement) -> None:
        now_ns = st.recv_ts_ns or time.time_ns()
        for pid, out_v in zip(st.leg_position_ids, st.leg_outcomes, strict=False):
            leg_resolutions[str(pid)] = float(out_v)
        settled_primary = primary.on_settlement(st, leg_resolutions=leg_resolutions, now_ns=now_ns)
        for sh in shadows:
            sh.on_settlement(st, leg_resolutions=leg_resolutions, now_ns=now_ns)
        sink.write(
            "settlements",
            {
                "condition_id": st.condition_id,
                "rfq_id": st.rfq_id,
                "leg_position_ids_json": json.dumps(list(st.leg_position_ids)),
                "leg_outcomes_json": json.dumps(list(st.leg_outcomes)),
                "payout_yes": st.payout_yes,
                "payout_no": st.payout_no,
                "settlement_mode": st.settlement_mode,
                "resolved_at_ms": st.resolved_at_ms,
                "primary_fills_settled": len(settled_primary),
                "primary_realized_delta": round(sum(f.realized_pnl for f in settled_primary), 4),
                "primary_cum_realized": round(primary.realized_pnl, 4),
                "ts_ns": now_ns,
            },
            ts_ns=now_ns,
        )
        if settled_primary:
            delta = sum(f.realized_pnl for f in settled_primary)
            push_infra_event(
                "SETTLE",
                f"Settled {len(settled_primary)} fill(s) on {st.condition_id[:10]}: "
                f"PnL {delta:+.2f} (cum {primary.realized_pnl:+.2f})",
            )

    clob_listener_ref: list[ClobMarketListener] = []

    def on_leg_resolved(pid: str, outcome: float) -> None:
        leg_resolutions[str(pid)] = float(outcome)
        if clob_listener_ref:
            clob_listener_ref[0].unsubscribe_position_ids([pid], mark_resolved=True)

    catalog_client = CatalogClient(
        cfg.feeds,
        catalog,
        on_leg_metadata=on_leg_metadata,
        on_settlement=_apply_settlement,
        on_leg_resolved=on_leg_resolved,
    )

    # --- CLOB WS Callbacks (live orderbook updates -> 3m jump tracker!) ---
    def on_book_gap(positions: tuple[str, ...], now_ns: int, reason: str) -> None:
        jumps.invalidate(positions)
        metas = [catalog.get_leg(pid) for pid in positions]
        matches = {extract_match_key(m) for m in metas if m is not None}
        for cal in (calibrator, mark_calibrator, *shadow_calibrators.values()):
            cal.invalidate(None if None in metas else matches)

    def on_rfq_gap(now_ns: int) -> None:
        marked = [tracker.mark_confirmation_gap(now_ns) for tracker in all_trackers]
        health.record("confirmation_gap", pending_primary=marked[0], pending_shadows=sum(marked[1:]))

    def on_clob_market_resolved(cond_id: str, event: dict[str, Any], recv_ts_ns: int) -> None:
        sink.write(
            "raw_rfq_ws",
            {
                "stream": "clob_ws",
                "conn_id": "clob-resolved",
                "msg_type": "market_resolved",
                "condition_id": cond_id,
                "payload_json": json.dumps(event, separators=(",", ":"), default=str),
                "ts_ns": recv_ts_ns,
            },
            ts_ns=recv_ts_ns,
        )
        catalog_client.record_clob_market_resolved(event, recv_ts_ns)

    health = FeedHealth(session_id)
    clob_listener = ClobMarketListener(
        cfg.feeds,
        catalog,
        health=health,
        on_raw_message=None,
        on_book_update=jumps.update,
        on_book_gap=on_book_gap,
        on_market_resolved=on_clob_market_resolved,
    )
    clob_listener_ref.append(clob_listener)

    resolve_queue: asyncio.Queue[tuple[str, ...]] = asyncio.Queue(maxsize=4096)

    # Re-register restored open fills for priority settlement polling & CLOB tracking
    restored_combos = _open_combos(all_trackers)
    mark_calibrator = Soccer4DCalibrator(bucket_seconds=120)
    if restored_combos:
        for cid, ids in restored_combos.items():
            catalog.register_combo(cid, ids, priority=True)
        uniq_pids = list(
            dict.fromkeys(
                lid for ids in restored_combos.values() for lid in ids if lid not in leg_resolutions
            )
        )
        for i in range(0, len(uniq_pids), 40):
            health.resolve(resolve_queue, tuple(uniq_pids[i : i + 40]))
    subscribed_matches: deque[str] = deque(maxlen=1500)
    subscribed_matches_set: set[str] = set()

    def _subscribe_sibling_match_legs(meta: LegMeta) -> None:
        """Subscribe positive-side sibling legs ONLY for soccer matches (needed for Soccer 4D calibration)."""
        if parse_sport_from_meta(meta) != "soccer":
            return
        mk = extract_match_key(meta)
        if mk in subscribed_matches_set:
            return
        sibs = catalog.get_legs_for_match(mk)
        if not sibs:
            return
        if len(subscribed_matches) >= 1500:
            old = subscribed_matches.popleft()
            subscribed_matches_set.discard(old)
        subscribed_matches.append(mk)
        subscribed_matches_set.add(mk)
        # Prioritize positive-side legs needed for 4D soccer calibration (ML, Draw, O/U 2.5, BTTS)
        pids = [m.leg_position_id for m in sibs if m.direction_sign >= 0][:10]
        if pids:
            clob_listener.request_subscribe_position_ids(pids)

    def _build_leg_books_for_matches(metas: list[LegMeta], now_ns: int | None = None) -> dict[str, LegBook | None]:
        """Fetch live CLOB books for combo legs; only load sibling match books for same-game soccer combos!"""
        def lookup(pid: str) -> LegBook | None:
            # Portfolio marks have no corresponding RFQ; do not revoke open positions.
            if now_ns is None:
                return clob_listener.get_leg_book(pid)
            return clob_listener.quote_book(pid, now_ns)[1]

        out: dict[str, LegBook | None] = {}
        mk_counts: dict[str, int] = {}
        for m in metas:
            out[m.leg_position_id] = lookup(m.leg_position_id)
            mk = extract_match_key(m)
            mk_counts[mk] = mk_counts.get(mk, 0) + 1

        # Only fetch sibling books when >=2 legs share a SOCCER match_key (avoids ~120 book sorts on cross-game combos!)
        for m in metas:
            mk = extract_match_key(m)
            if mk_counts.get(mk, 0) >= 2 and parse_sport_from_meta(m) == "soccer":
                mk_counts[mk] = 0  # fetch once per match_key
                for sib in catalog.get_legs_for_match(mk):
                    if sib.leg_position_id not in out:
                        out[sib.leg_position_id] = lookup(sib.leg_position_id)
        return out

    # --- Raw RFQ WS Archival (lifecycle/trade/error frames; RFQ_REQUEST already stored cleanly in rfq_decisions) ---
    def on_raw_rfq(
        stream: str,
        conn_id: str,
        msg_type: str,
        payload: dict[str, Any],
        recv_ts_ns: int,
        exch_ms: int,
        rfq_id: str,
    ) -> None:
        if msg_type == "RFQ_REQUEST":
            return
        safe_payload = _redact_payload(payload) if msg_type == "auth" else payload
        sink.write(
            "raw_rfq_ws",
            {
                "stream": stream,
                "conn_id": conn_id,
                "session_id": session_id,
                "msg_type": msg_type,
                "rfq_id": rfq_id,
                "exchange_ts_ms": exch_ms,
                "payload_json": json.dumps(safe_payload, separators=(",", ":"), default=str),
                "ts_ns": recv_ts_ns,
            },
            ts_ns=recv_ts_ns,
        )

    # --- Core Live RFQ Quoting Handler ---
    last_print_mono = 0.0
    printed_quotes_count = 0

    def on_rfq_request(req: RFQRequest) -> None:
        try:
            _handle_rfq_request(req)
        except Exception as exc:
            log.exception("Unexpected error evaluating RFQ %s: %s", req.rfq_id, exc)

    def _handle_rfq_request(req: RFQRequest) -> None:
        nonlocal last_print_mono, printed_quotes_count
        t0_ns = time.perf_counter_ns()
        now_ns = req.recv_ts_ns or time.time_ns()
        catalog.register_combo(req.condition_id, req.leg_position_ids)

        metas_opt: list[LegMeta | None] = []
        missing_pids: list[str] = []
        for pid in req.leg_position_ids:
            m = catalog.get_leg(pid)
            metas_opt.append(m)
            if m is None:
                missing_pids.append(pid)
            else:
                clob_listener.request_subscribe_position_ids([pid])
                _subscribe_sibling_match_legs(m)

        if missing_pids:
            health.resolve(resolve_queue, tuple(missing_pids))

        legs_summary = _short_leg_summary(metas_opt, req.leg_position_ids)

        # Pre-check 1: All legs must have resolved metadata
        if missing_pids or any(m is None for m in metas_opt):
            health.request(req.submission_deadline_ms, now_ns, False)
            res_p = primary.record_precheck_reject("MISSING_LEG_META", now_ns=now_ns)
            for sh in shadows:
                sh.record_precheck_reject("MISSING_LEG_META", now_ns=now_ns)
            eval_ms = (time.perf_counter_ns() - t0_ns) / 1e6
            eval_lat_ms.append(eval_ms)
            _log_decision(req, metas_opt, [], res_p, {}, legs_summary, eval_ms, now_ns)
            return

        metas = [m for m in metas_opt if m is not None]
        leg_books_map = _build_leg_books_for_matches(metas, now_ns)
        req.ws_healthy = bool(metas) and all(
            leg_books_map[pid] and leg_books_map[pid].ws_verified_ns == now_ns
            for pid in req.leg_position_ids
        )
        health.request(
            req.submission_deadline_ms, now_ns,
            bool(metas) and all(fresh_book(leg_books_map.get(pid), now_ns) for pid in req.leg_position_ids),
        )

        # Pre-check 2: Estimate per-leg fair probability & trailing 3m jump range
        leg_probs: list[float] = []
        leg_spreads: list[float] = []
        trailing_jumps: list[float] = []
        leg_snap_rows: list[dict[str, Any]] = []
        precheck_reject: str | None = None
        req.jump_history_complete = True

        for m in metas:
            book = leg_books_map.get(m.leg_position_id)
            jump_3m, complete = jumps.read(m.leg_position_id, now_ns)
            req.jump_history_complete &= complete
            est = estimate_leg_fair(book, m, now_ns, cfg.pricing, recent_jump_abs=jump_3m)
            reject = est.reject_reason
            if book is not None and book.ws_verified_ns != now_ns:
                reject = "UNHEALTHY_LEG_WS"
            leg_snap_rows.append(
                {
                    "pid": m.leg_position_id,
                    "mk": extract_match_key(m),
                    "subtype": m.subtype,
                    "line": m.line_value,
                    "side": m.outcome_side,
                    "is_live": m.is_live,
                    "bid": book.best_bid if book else None,
                    "ask": book.best_ask if book else None,
                    "fair": round(est.fair_prob, 5) if est.is_valid else None,
                    "spread": round(est.spread, 5) if est.is_valid else None,
                    "age_ms": round(est.book_age_ms, 1) if np.isfinite(est.book_age_ms) else None,
                    "jump_3m": round(jump_3m, 4),
                    "jump_history_complete": complete,
                    "ws_source": book.conn_id if book else None,
                    "ws_verified_ns": book.ws_verified_ns if book else None,
                    "reject": reject,
                }
            )
            if (not est.is_valid or reject == "UNHEALTHY_LEG_WS") and precheck_reject is None:
                precheck_reject = reject
            leg_probs.append(est.fair_prob)
            leg_spreads.append(est.spread)
            trailing_jumps.append(jump_3m)

        if precheck_reject is not None:
            res_p = primary.record_precheck_reject(precheck_reject, now_ns=now_ns)
            for sh in shadows:
                sh.record_precheck_reject(precheck_reject, now_ns=now_ns)
            eval_ms = (time.perf_counter_ns() - t0_ns) / 1e6
            eval_lat_ms.append(eval_ms)
            _log_decision(req, metas_opt, leg_snap_rows, res_p, {}, legs_summary, eval_ms, now_ns)
            return

        # Evaluate active M7 4D Physics ONCE + reuse across 3 parallel shadow trackers on the exact same clock
        res_p = primary.evaluate_rfq(
            req,
            metas,
            leg_probs,
            leg_spreads,
            trailing_jumps,
            calibrator=calibrator,
            match_legs_provider=catalog.get_legs_for_match,
            leg_books=leg_books_map,
            now_ns=now_ns,
        )
        base_phys = res_p.get("_phys")
        shadow_res: dict[str, dict[str, Any]] = {}
        for sh in shadows:
            sr = sh.evaluate_rfq(
                req,
                metas,
                leg_probs,
                leg_spreads,
                trailing_jumps,
                calibrator=shadow_calibrators[sh.name],
                match_legs_provider=catalog.get_legs_for_match,
                leg_books=leg_books_map,
                now_ns=now_ns,
                precomputed_phys=base_phys,
            )
            shadow_res[sh.name] = {
                "accepted": sr.get("accepted"),
                "reason": sr.get("reason"),
                "fair_p": sr.get("fair_p"),
                "quote_p": sr.get("quote_p"),
            }

        eval_ms = (time.perf_counter_ns() - t0_ns) / 1e6
        eval_lat_ms.append(eval_ms)
        _log_decision(req, metas_opt, leg_snap_rows, res_p, shadow_res, legs_summary, eval_ms, now_ns)

        # Print short human-friendly pricing adjustment explanation for quoted RFQs
        if res_p.get("accepted"):
            now_m = time.monotonic()
            should_print = print_quotes or (
                res_p.get("has_se") and (now_m - last_print_mono >= 1.0)
            ) or (now_m - last_print_mono >= 5.0)
            if should_print:
                last_print_mono = now_m
                printed_quotes_count += 1
                sg_flag = "SAME-GAME " if res_p.get("has_se") else ""
                log.info(
                    "[QUOTE #%d] %s%s %s (%d-leg) | %s | eval=%.2fms | %s",
                    printed_quotes_count,
                    sg_flag,
                    req.direction,
                    res_p.get("market_type", "other"),
                    len(req.leg_position_ids),
                    res_p.get("explanation", ""),
                    eval_ms,
                    legs_summary[:95],
                )

    def _log_decision(
        req: RFQRequest,
        metas_opt: list[LegMeta | None],
        leg_snap_rows: list[dict[str, Any]],
        res_p: dict[str, Any],
        shadow_res: dict[str, dict[str, Any]],
        legs_summary: str,
        eval_ms: float,
        now_ns: int,
    ) -> None:
        mtype = res_p.get("market_type") or (
            metas_opt[0].category if (metas_opt and metas_opt[0] is not None) else "unknown"
        )
        rec = {
            "ts_ns": now_ns,
            "ts_utc": utc_iso(now_ns),
            "session_id": session_id,
            "rfq_id": req.rfq_id,
            "condition_id": req.condition_id,
            "requestor_public_id": req.requestor_public_id,
            "direction": req.direction,
            "size_unit": req.size_unit,
            "requested_value": e6_to_float(req.requested_value_e6),
            "submission_deadline_ms": req.submission_deadline_ms,
            "ready_ts_ns": res_p.get("ready_ts_ns"),
            "arrival_slack_ms": req.submission_slack_ns(now_ns) / 1e6,
            "n_legs": len(req.leg_position_ids),
            "leg_position_ids_json": json.dumps(list(req.leg_position_ids)),
            "market_type": mtype,
            "has_se": bool(res_p.get("has_se", False)),
            "accepted": bool(res_p.get("accepted", False)),
            "reason": str(res_p.get("reason", "")),
            "quote_id": str(res_p.get("quote_id", "")),
            "model_tag": str(res_p.get("model_tag", "")),
            "p_naive": res_p.get("p_naive"),
            "fair_p": res_p.get("fair_p"),
            "rho_max": res_p.get("rho_max"),
            "adj_base": res_p.get("adj_base"),
            "adj_liq": res_p.get("adj_liq"),
            "adj_corr": res_p.get("adj_corr"),
            "adj_widen": res_p.get("adj_widen"),
            "adj_skew": res_p.get("adj_skew"),
            "quote_p": res_p.get("quote_p"),
            "shares": res_p.get("shares"),
            "coll_usd": res_p.get("coll"),
            "exp_edge_usd": res_p.get("exp_edge"),
            "explanation": str(res_p.get("explanation", "")),
            "dc_params_json": json.dumps(res_p["dc_params"], separators=(",", ":")) if res_p.get("dc_params") else "",
            "legs_snapshot_json": json.dumps(leg_snap_rows, separators=(",", ":")) if leg_snap_rows else "",
            "shadows_json": json.dumps(shadow_res, separators=(",", ":")) if shadow_res else "",
            "eval_ms": round(eval_ms, 3),
            "primary_exec_locked": round(primary.exec_locked, 2),
            "primary_pend_locked": round(primary.pend_coll, 2),
            "primary_cash": round(primary.cash, 2),
        }
        sink.write("rfq_decisions", rec, ts_ns=now_ns)

        recent_decisions.appendleft(
            {
                "ts_utc": rec["ts_utc"][11:19],
                "rfq_id": req.rfq_id,
                "direction": req.direction,
                "market_type": mtype,
                "n_legs": len(req.leg_position_ids),
                "has_se": rec["has_se"],
                "accepted": rec["accepted"],
                "reason": rec["reason"],
                "legs_summary": legs_summary,
                "explanation": rec["explanation"] or rec["reason"],
                "eval_ms": rec["eval_ms"],
            }
        )

    # --- Core Live RFQ_TRADE Fill Matching Handler ---
    def on_rfq_trade(tr: RFQTrade) -> None:
        try:
            _handle_rfq_trade(tr)
        except Exception as exc:
            log.exception("Unexpected error processing RFQ_TRADE %s: %s", tr.rfq_id, exc)

    def _handle_rfq_trade(tr: RFQTrade) -> None:
        now_ns = tr.recv_ts_ns or time.time_ns()
        catalog.register_combo(tr.condition_id, tr.leg_position_ids, priority=True)
        missing_pids = []
        trade_leg_snaps = []
        for pid in tr.leg_position_ids:
            if catalog.get_leg(pid) is None:
                missing_pids.append(pid)
            else:
                clob_listener.request_subscribe_position_ids([pid])
            b = clob_listener.get_leg_book(pid)
            if b is not None:
                trade_leg_snaps.append(
                    {"pid": pid, "bid": b.best_bid, "ask": b.best_ask, "vwap100": b.vwap_mid_100}
                )
        if missing_pids:
            health.resolve(resolve_queue, tuple(missing_pids))

        p_fill = primary.on_rfq_trade(tr, now_ns=now_ns)
        sh_fills = {}
        sh_positions = {}
        for sh in shadows:
            sf = sh.on_rfq_trade(tr, now_ns=now_ns)
            sh_fills[sh.name] = sf is not None
            if sf is not None:
                sh_positions[sh.name] = sf.to_dict()

        rec = {
            "ts_ns": now_ns,
            "ts_utc": utc_iso(now_ns),
            "session_id": session_id,
            "rfq_id": tr.rfq_id,
            "condition_id": tr.condition_id,
            "direction": tr.direction,
            "n_legs": len(tr.leg_position_ids),
            "leg_position_ids_json": json.dumps(p_fill.leg_ids if p_fill else tr.leg_position_ids),
            "trade_p": e6_to_float(tr.blended_price_e6),
            "trade_shares": e6_to_float(tr.size_e6),
            "executed_at_ms": tr.executed_at_ms,
            "primary_filled": p_fill is not None,
            "fill_id": p_fill.fill_id if p_fill else "",
            "quote_id": p_fill.quote_id if p_fill else "",
            "match_keys_json": json.dumps(p_fill.match_keys) if p_fill else "",
            "shadow_positions_json": json.dumps(sh_positions, separators=(",", ":")),
            "market_type": p_fill.market_type if p_fill else "",
            "has_se": p_fill.has_se if p_fill else False,
            "model_tag": p_fill.model_tag if p_fill else "",
            "fair_p": p_fill.fair_p if p_fill else None,
            "quote_p": p_fill.quote_p if p_fill else None,
            "winner_curse_gap": p_fill.winner_curse_gap if p_fill else None,
            "fill_latency_ms": p_fill.fill_latency_ms if p_fill else None,
            "fill_shares": p_fill.shares if p_fill else None,
            "fill_coll_usd": p_fill.coll if p_fill else None,
            "fill_exp_edge_usd": p_fill.exp_edge if p_fill else None,
            "shadow_fills_json": json.dumps(sh_fills, separators=(",", ":")),
            "leg_books_at_trade_json": json.dumps(trade_leg_snaps, separators=(",", ":")),
        }
        sink.write("paper_executions", rec, ts_ns=now_ns)
        if p_fill is not None or sh_positions:
            for tracker in all_trackers:
                tracker.settle_resolved_legs(leg_resolutions, now_ns=now_ns)

        if p_fill is not None:
            recent_fills.appendleft(
                {
                    "ts_utc": rec["ts_utc"][11:19],
                    "fill_id": p_fill.fill_id,
                    "direction": p_fill.direction,
                    "market_type": p_fill.market_type,
                    "n_legs": p_fill.n_legs,
                    "has_se": p_fill.has_se,
                    "fair_p": p_fill.fair_p,
                    "quote_p": p_fill.quote_p,
                    "trade_p": p_fill.trade_p,
                    "fill_latency_ms": p_fill.fill_latency_ms,
                    "shares": p_fill.shares,
                    "coll": p_fill.coll,
                    "exp_edge": p_fill.exp_edge,
                    "explanation": p_fill.explanation,
                }
            )
            log.info(
                "[PAPER FILL] %s %s (%d-leg%s) quote=%.3f <= trade=%.3f | fair=%.3f | %.0fsh ($%.2f locked, exp=$%+.2f, lat=%.0fms)",
                p_fill.direction,
                p_fill.market_type,
                p_fill.n_legs,
                " SAME-GAME" if p_fill.has_se else "",
                p_fill.quote_p,
                p_fill.trade_p,
                p_fill.fair_p,
                p_fill.shares,
                p_fill.coll,
                p_fill.exp_edge,
                p_fill.fill_latency_ms,
            )

    # --- Bot Filter & RFQ WS Listener ---
    bot_filter = build_requester_bot_filter(cfg.feeds, data_path)
    rfq_listener = CombosRFQListener(
        cfg.feeds,
        creds,
        session_id=session_id,
        on_rfq_request=on_rfq_request,
        on_gap=on_rfq_gap,
        on_rfq_trade=on_rfq_trade,
        on_raw_message=on_raw_rfq,
        health=health,
        bot_filter=bot_filter,
    )

    # --- Live State Builder (shared by Web Desk UI, Reports & CLI status) ---
    rfq_rate_state = {"prev_rfq": 0, "prev_t": time.monotonic(), "rate_s": 0.0}

    def build_infra_dict() -> dict[str, Any]:
        now_ns = time.time_ns()
        uptime_s = max(0.1, time.monotonic() - started_mono)
        lats = list(eval_lat_ms)
        if lats:
            arr = np.asarray(lats, dtype=float)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            p99 = float(np.percentile(arr, 99))
        else:
            p50 = p95 = p99 = 0.0
        return {
            "session_id": session_id,
            "ts_utc": utc_iso(now_ns),
            "uptime_s": round(uptime_s, 1),
            "uptime_str": _fmt_uptime(uptime_s),
            "rfq_ws_conns": rfq_listener.active_connection_count,
            "rfq_reconnects": rfq_listener.reconnects,
            "rfq_rate_s": round(rfq_rate_state["rate_s"], 2),
            "rfq_received_ws": rfq_listener.rfq_received,
            "bot_dropped": rfq_listener.rfq_dropped_bot,
            "bot_bans": rfq_listener.bot_active_bans,
            "trades_seen": rfq_listener.trades_received,
            "clob_shards": clob_listener.active_shard_count,
            "clob_subs": clob_listener.subscribed_token_count,
            "clob_books": clob_listener.tracked_book_count,
            "clob_stale": clob_listener.count_stale_legs(now_ns, stale_ms=cfg.pricing.max_leg_stale_ms_default),
            "clob_frames": clob_listener.frames_received,
            "clob_reconnects": clob_listener.reconnects,
            "catalog_legs": len(catalog),
            "eval_p50_ms": round(p50, 3),
            "eval_p95_ms": round(p95, 3),
            "eval_p99_ms": round(p99, 3),
            **sink.queue_metrics(),
            "cpu_pct": proc.sample(),
            "ram_mb": round(_rss_mb(), 1),
            "disk_free_gib": round(logger.check_free_gib(force=False), 2),
            "disk_paused": logger.paused_low_disk,
            "compacted_files": logger.total_compacted_files,
            "compacted_rows": logger.total_compacted_rows,
        }

    def build_state_snapshot() -> dict[str, Any]:
        now_ns = time.time_ns()
        for trk in all_trackers:
            trk.expire_pending(now_ns)
        ps = primary.summary_dict()
        inf = build_infra_dict()
        c = ps["counts"]
        if inf["rfq_ws_conns"] == 0:
            headline = "Connecting to Polymarket Combos RFQ WebSocket..."
        elif c["executed"] == 0:
            headline = (
                f"Live & healthy ({c['quoted']:,} quotes / {ps['quote_rate_pct']:.1f}% quote rate, "
                f"eval p50 {inf['eval_p50_ms']:.2f}ms). Waiting for first real market price-match fill."
            )
        else:
            headline = (
                f"Active M7 desk: {c['quoted']:,} quotes, {c['executed']:,} fills "
                f"({ps['total_volume_shares']:,.0f} sh / ${ps['total_volume_notional_usd']:,.0f} notional | "
                f"EV {ps['ev_per_share_all_cents']:+.2f}c/sh | Realized ${ps['realized_pnl_usd']:+,.2f} | "
                f"ROI {ps['roi_realized_bankroll_pct']:+.2f}% | Sharpe {ps['sharpe_per_fill']:+.2f}/fill)."
            )
        sens = [s.summary_dict() for s in [shadow_naive, shadow_lo, primary, shadow_hi]]
        return {
            "headline": headline,
            "primary": ps,
            "sensitivity": sens,
            "infra": inf,
            "exposure_series": list(primary.exposure_series)[-120:],
            "recent_decisions": list(recent_decisions)[:80],
            "recent_fills": list(recent_fills)[:50],
            "open_fills": [
                {
                    "fill_id": f.fill_id,
                    "market_type": f.market_type,
                    "direction": f.direction,
                    "has_se": f.has_se,
                    "quote_p": f.quote_p,
                    "trade_p": f.trade_p,
                    "coll": f.coll,
                    "exp_edge": f.exp_edge,
                }
                for f in primary.open_fills[-25:]
            ],
            "storage": {
                "current_utc_hour": utc_hour_key(now_ns),
                "active_files": logger.active_files_info(),
                "total_compacted_files": logger.total_compacted_files,
                "total_compacted_rows": logger.total_compacted_rows,
                "total_saved_bytes": logger.total_saved_bytes,
                "recent_compactions": [
                    {
                        "ts_iso": e.ts_iso,
                        "stream": e.stream,
                        "hour_key": e.hour_key,
                        "rows": e.rows,
                        "jsonl_bytes": e.jsonl_bytes,
                        "parquet_bytes": e.parquet_bytes,
                        "ratio": e.ratio,
                    }
                    for e in reversed(logger.compaction_history)
                ][:15],
            },
            "infra_events": list(infra_events)[:30],
        }

    def generate_report_now(label: str = "manual") -> dict[str, Any]:
        inf = build_infra_dict()
        rec = report_engine.generate(
            primary=primary,
            shadows=shadows,
            infra=inf,
            started_ts_ns=started_ts_ns,
            label=label,
        )
        push_infra_event("REPORT", f"Generated {label} report -> {rec['filename']}")
        return rec

    # --- Start Web Desk Server ---
    desk_server = DeskWebServer(
        host=host,
        port=port,
        get_state=build_state_snapshot,
        get_reports=lambda: list(report_engine.history),
        trigger_report=lambda: generate_report_now("manual"),
    )
    await desk_server.start()
    push_infra_event("INFO", f"Live Web Desk UI listening on http://{host}:{port}")

    # --- Stop Signal Handling ---
    stop_event = asyncio.Event()

    def _request_stop() -> None:
        log.info("Shutdown signal received; stopping paper desk cleanly...")
        stop_event.set()
        rfq_listener.stop()
        clob_listener.stop()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, _request_stop)

    # --- Bootstrap Catalog via Gamma + Combos REST ---
    log.info("Bootstrapping active combo market catalog via Gamma & Combos REST...")
    try:
        gamma_legs = await catalog_client.fetch_gamma_combo_markets(max_pages=12)
        combo_legs = await catalog_client.fetch_combo_catalog(max_pages=8)
        push_infra_event(
            "INFO",
            f"Catalog bootstrapped: {len(catalog):,} legs indexed (gamma={len(gamma_legs)}, combo={len(combo_legs)})",
        )
        initial_pids = [m.leg_position_id for m, _ in gamma_legs[:600]]
        clob_listener.request_subscribe_position_ids(initial_pids)
    except Exception as exc:
        push_infra_event("WARN", f"Initial catalog bootstrap partial/failed: {exc}")

    # --- Background Loops ---
    async def background_resolver_loop() -> None:
        while not stop_event.is_set():
            try:
                pids = await asyncio.wait_for(resolve_queue.get(), timeout=1.0)
            except TimeoutError:
                continue
            batch = list(pids)
            while len(batch) < 80 and not resolve_queue.empty():
                try:
                    batch.extend(resolve_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            try:
                resolved = await catalog_client.resolve_position_ids(batch)
                if resolved:
                    clob_listener.request_subscribe_position_ids(
                        [m.leg_position_id for m, _ in resolved]
                    )
                    for m, _ in resolved:
                        _subscribe_sibling_match_legs(m)
            except Exception as exc:
                log.debug("Resolver batch error: %s", exc)

    async def periodic_catalog_and_settlement_loop() -> None:
        last_cat = time.monotonic()
        last_settle = time.monotonic() - (cfg.feeds.settlement_poll_interval_s if restored_combos else 0)
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=10.0)
                return
            except TimeoutError:
                pass
            now_m = time.monotonic()
            if now_m - last_cat >= cfg.feeds.catalog_refresh_interval_s:
                last_cat = now_m
                try:
                    await catalog_client.fetch_gamma_combo_markets(max_pages=4)
                except Exception as exc:
                    log.warning("Periodic catalog refresh failed: %s", exc)
            if now_m - last_settle >= cfg.feeds.settlement_poll_interval_s:
                last_settle = now_m
                try:
                    await catalog_client.poll_settlements(open_combos=_open_combos(all_trackers))
                except Exception as exc:
                    log.warning("Settlement poll failed: %s", exc)

    async def _run_subprocess_compaction(cur_hk: str) -> list[CompactionEvent]:
        """Close old hour file handles and run Parquet compaction in a short-lived subprocess
        so PyArrow RAM is 100% reclaimed by the OS on exit with zero GIL impact on live WS loops.
        """
        logger.close_stream_if_old(cur_hk)
        # Skip spawning subprocess if no closed .jsonl files exist
        has_closed = any(
            fp.stem < cur_hk
            for fp in (data_path / "jsonl").glob("*/*.jsonl")
        )
        if not has_closed:
            return []
        proc_sub = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "poly_rfq.execution.paper_desk",
            "--data-dir",
            str(data_path),
            "--current-hour",
            cur_hk,
            "--zstd-level",
            str(cfg.storage.zstd_level),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(ROOT),
        )
        stdout, stderr = await proc_sub.communicate()
        if proc_sub.returncode != 0:
            err_txt = stderr.decode("utf-8", errors="replace").strip()[-300:]
            raise RuntimeError(f"Compaction subprocess exited {proc_sub.returncode}: {err_txt}")
        raw_out = stdout.decode("utf-8", errors="replace").strip()
        if not raw_out:
            return []
        last_line = raw_out.splitlines()[-1]
        parsed = json.loads(last_line)
        evs: list[CompactionEvent] = []
        for item in parsed:
            ev = CompactionEvent(**item)
            logger.compaction_history.append(ev)
            logger.total_compacted_files += 1
            logger.total_compacted_rows += ev.rows
            logger.total_saved_bytes += max(0, ev.jsonl_bytes - ev.parquet_bytes)
            evs.append(ev)
        return evs

    async def hourly_compaction_loop() -> None:
        # Compact any closed hours left behind from a prior run immediately at startup (isolated subprocess!)
        last_hk = utc_hour_key()
        try:
            startup_evs = await _run_subprocess_compaction(last_hk)
            for ev in startup_evs:
                push_infra_event(
                    "COMPACT",
                    f"{ev.stream}/{ev.hour_key} -> Parquet ({ev.rows:,} rows, "
                    f"{ev.jsonl_bytes/1024:.1f}KB -> {ev.parquet_bytes/1024:.1f}KB, {ev.ratio}x)",
                )
        except Exception as exc:
            push_infra_event("ERROR", f"Startup compaction error: {exc}")

        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=max(5.0, compact_check_s))
                return
            except TimeoutError:
                pass
            cur_hk = utc_hour_key()
            if cur_hk != last_hk:
                push_infra_event("INFO", f"UTC hour rolled {last_hk} -> {cur_hk}; compacting closed JSONLs in subprocess")
                last_hk = cur_hk
            try:
                events = await _run_subprocess_compaction(cur_hk)
                for ev in events:
                    push_infra_event(
                        "COMPACT",
                        f"{ev.stream}/{ev.hour_key} -> Parquet ({ev.rows:,} rows, "
                        f"{ev.jsonl_bytes/1024:.1f}KB -> {ev.parquet_bytes/1024:.1f}KB, {ev.ratio}x)",
                    )
            except Exception as exc:
                push_infra_event("ERROR", f"Hourly compaction error: {exc}")

    async def periodic_report_loop() -> None:
        interval_s = max(30.0, report_interval_min * 60.0)
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
                return
            except TimeoutError:
                pass
            try:
                generate_report_now(label=f"{int(round(report_interval_min))}m")
            except Exception as exc:
                push_infra_event("ERROR", f"Report generation failed: {exc}")

    async def telemetry_and_state_loop() -> None:
        prev_rfq_conns = 0
        prev_rfq_rec = 0
        prev_clob_rec = 0
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=10.0)
                return
            except TimeoutError:
                pass
            now_m = time.monotonic()
            dt = max(1e-3, now_m - rfq_rate_state["prev_t"])
            rfq_rate_state["rate_s"] = (rfq_listener.rfq_received - rfq_rate_state["prev_rfq"]) / dt
            rfq_rate_state["prev_rfq"] = rfq_listener.rfq_received
            rfq_rate_state["prev_t"] = now_m

            now_ns = time.time_ns()
            if bot_filter is not None:
                bot_filter.flush_if_dirty(now_s=now_ns / 1e9)

            # Detect WS state transitions & reconnects cleanly
            cur_conns = rfq_listener.active_connection_count
            if cur_conns > 0 and prev_rfq_conns == 0:
                push_infra_event("INFO", f"Combos RFQ WS connected & authenticated ({cur_conns} active)")
            elif cur_conns == 0 and prev_rfq_conns > 0:
                push_infra_event("WARN", "Combos RFQ WS disconnected; automatic reconnect active")
            prev_rfq_conns = cur_conns

            if rfq_listener.reconnects > prev_rfq_rec:
                push_infra_event("RECONNECT", f"Combos RFQ WS reconnect count -> {rfq_listener.reconnects}")
                prev_rfq_rec = rfq_listener.reconnects
            if clob_listener.reconnects > prev_clob_rec:
                push_infra_event("RECONNECT", f"CLOB WS reconnect count -> {clob_listener.reconnects}")
                prev_clob_rec = clob_listener.reconnects

            # Refresh MTM marks & record exposure time-series point
            # A late trade or a catalog eviction can miss the one-time combo callback.
            for trk in all_trackers:
                trk.settle_resolved_legs(leg_resolutions, now_ns=now_ns)
            open_ids = {
                lid
                for ids in _open_combos(all_trackers).values()
                for lid in ids
                if lid not in leg_resolutions
            }
            open_metas = {lid: m for lid in open_ids if (m := catalog.get_leg(lid)) is not None}
            clob_listener.request_subscribe_position_ids(list(open_metas))
            open_books = _build_leg_books_for_matches(list(open_metas.values()))
            for lid in open_ids - open_metas.keys():
                open_books[lid] = clob_listener.get_leg_book(lid)
            for trk in all_trackers:
                trk.update_open_marks(
                    open_books,
                    leg_resolutions=leg_resolutions,
                    leg_metas=open_metas,
                    calibrator=mark_calibrator,
                    match_legs_provider=catalog.get_legs_for_match,
                    now_ns=now_ns,
                )
            primary.record_snapshot(now_ns)

            # Persist live state snapshot atomically for CLI `scripts/desk_status.py`
            snap = build_state_snapshot()
            sink.write(
                "infra_health",
                {
                    "event_type": "heartbeat",
                    "ts_ns": now_ns,
                    **snap["infra"],
                    "quoted": snap["primary"]["counts"]["quoted"],
                    "executed": snap["primary"]["counts"]["executed"],
                    "realized_pnl": snap["primary"]["realized_pnl_usd"],
                    "exec_locked": snap["primary"]["exec_locked_usd"],
                    "corr_locked": snap["primary"]["corr_locked_usd"],
                },
                ts_ns=now_ns,
            )
            tmp_st = state_dir / f".desk_state.{os.getpid()}.tmp"
            tmp_st.write_text(json.dumps(snap, separators=(",", ":"), default=str), encoding="utf-8")
            os.replace(tmp_st, state_dir / "desk_state.json")
            with contextlib.suppress(Exception):
                save_checkpoint_atomic()

            inf = snap["infra"]
            c = snap["primary"]["counts"]
            log.info(
                "DESK up=%s rfq_conns=%d(rec=%d) clob_books=%d(rec=%d) rfqs=%d(bot_drop=%d) "
                "quoted=%d(%.1f%%) fills=%d exp=$%+.2f real=$%+.2f lock=$%.0f eval_p50=%.2fms ram=%.0fMB disk=%.1fGB",
                inf["uptime_str"],
                inf["rfq_ws_conns"],
                inf["rfq_reconnects"],
                inf["clob_books"],
                inf["clob_reconnects"],
                c["received"],
                inf["bot_dropped"],
                c["quoted"],
                snap["primary"]["quote_rate_pct"],
                c["executed"],
                snap["primary"]["exp_pnl_all_usd"],
                snap["primary"]["realized_pnl_usd"],
                snap["primary"]["exec_locked_usd"],
                inf["eval_p50_ms"],
                inf["ram_mb"],
                inf["disk_free_gib"],
            )

    async def optional_reconnect_drill() -> None:
        """Verification-only drill: cleanly drops one active RFQ WS socket after N seconds to prove live recovery."""
        if test_reconnect_after_s <= 0:
            return
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=test_reconnect_after_s)
            return
        except TimeoutError:
            pass
        if rfq_listener._active_sockets:
            cid, ws = next(iter(rfq_listener._active_sockets.items()))
            push_infra_event("DRILL", f"Closing {cid} socket once to verify live automatic reconnect...")
            with contextlib.suppress(Exception):
                await ws.close(code=1012, reason="reconnect_verification_drill")

    async def duration_timer() -> None:
        if duration_s > 0:
            await asyncio.sleep(duration_s)
            _request_stop()

    def health_counters() -> dict[str, Any]:
        return {
            **sink.queue_metrics(), "disk_drops": logger.records_dropped_low_disk,
            "book_invalidations": clob_listener.book_invalidations,
            "ignored_before_snapshot": clob_listener.ignored_before_snapshot,
            "rss_mb": round(_rss_mb(), 1), "resolve_depth": resolve_queue.qsize(),
            "rfq_reconnects": rfq_listener.reconnects, "clob_reconnects": clob_listener.reconnects,
            "rfq_trades": rfq_listener.trades_received, "clob_frames": clob_listener.frames_received,
            "clob_shards": clob_listener.active_shard_count, "bot_dropped": rfq_listener.rfq_dropped_bot,
        }

    monitor_stop = asyncio.Event()
    monitor_path = Path(data_dir) / "diagnostics" / f"{session_id}.jsonl"
    monitor = asyncio.create_task(
        health.monitor(monitor_stop, monitor_path, cfg.feeds, health_counters), name="feed-health"
    )
    tasks = [
        asyncio.create_task(rfq_listener.run(), name="rfq-ws"),
        asyncio.create_task(clob_listener.run(), name="clob-ws"),
        asyncio.create_task(background_resolver_loop(), name="gamma-resolver"),
        asyncio.create_task(periodic_catalog_and_settlement_loop(), name="catalog-settle"),
        asyncio.create_task(hourly_compaction_loop(), name="hourly-compactor"),
        asyncio.create_task(periodic_report_loop(), name="report-30m"),
        asyncio.create_task(telemetry_and_state_loop(), name="telemetry"),
    ]
    if test_reconnect_after_s > 0:
        tasks.append(asyncio.create_task(optional_reconnect_drill(), name="reconnect-drill"))
    if duration_s > 0:
        tasks.append(asyncio.create_task(duration_timer(), name="duration-timer"))

    try:
        await asyncio.gather(*tasks)
    except FatalAuthError as exc:
        log.critical("FATAL AUTH ERROR: %s", exc)
        sys.exit(2)
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        # Write final state + checkpoint + final report on bounded run shutdown
        with contextlib.suppress(Exception):
            save_checkpoint_atomic()
            final_snap = build_state_snapshot()
            (state_dir / "desk_state.json").write_text(
                json.dumps(final_snap, separators=(",", ":"), default=str), encoding="utf-8"
            )
            if duration_s > 0 or not report_engine.history:
                generate_report_now(label="shutdown")
        if bot_filter is not None:
            bot_filter.save()
        await desk_server.stop()
        await catalog_client.close()
        sink.close()
        monitor_stop.set()
        await monitor
        log.info("Paper Desk stopped cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Polymarket Combos Live Paper Desk (M7 4D Physics + Hourly Parquet + 30m Reports + Web UI)."
    )
    parser.add_argument(
        "--journal",
        type=Path,
        help="H60 v2 capture root. No sockets or credentials; follow until stopped or sealed.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--through-seq",
        type=int,
        help="Journal only: replay through this committed sequence and exit.",
    )
    mode.add_argument(
        "--once", action="store_true", help="Journal only: replay to the current head and exit."
    )
    parser.add_argument("--config", default="config/default.toml", help="TOML config path.")
    parser.add_argument("--env", default=".env", help="Path to .env credentials file.")
    parser.add_argument(
        "--data-dir", default="data/paper_live", help="Isolated paper desk data directory."
    )
    parser.add_argument(
        "--settlement-dir",
        type=Path,
        help="On restore, reconcile held positions against normalized listener settlements (read-only Parquet directory).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Web Desk UI bind host.")
    parser.add_argument("--port", type=int, default=8787, help="Web Desk UI bind port.")
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=0.0,
        help="Optional bounded runtime in seconds (0 = run indefinitely).",
    )
    parser.add_argument(
        "--report-interval-min",
        type=float,
        default=30.0,
        help="Minutes between automatic explanatory reports (default: 30).",
    )
    parser.add_argument(
        "--compact-check-s",
        type=float,
        default=60.0,
        help="Seconds between closed-hour JSONL -> Parquet compaction checks (default: 60).",
    )
    parser.add_argument(
        "--print-quotes",
        action="store_true",
        help="Print every quoted RFQ's short pricing explanation to stdout/log.",
    )
    parser.add_argument(
        "--test-reconnect-after-s",
        type=float,
        default=0.0,
        help="Verification-only: close RFQ WS once after N seconds to verify live reconnect recovery.",
    )
    parser.add_argument(
        "--guarded-s0",
        action="store_true",
        help="Guarded S0: 4-cent jump over 180s continuous history and 30m expiry buffer. Use an isolated data directory.",
    )
    parser.add_argument(
        "--pre-kickoff-cutoff-min",
        type=float,
        default=30.0,
        help="Stop quoting sports legs within N minutes of scheduled kickoff (default: 30).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore existing checkpoint/logs and start counters & fills fresh from $50,000.",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    args = parser.parse_args()
    if args.journal is not None:
        from poly_rfq.execution.journal_runner import launch

        if Path(args.data_dir).resolve() == Path("data/paper_live").resolve():
            parser.error("Journal requires an isolated --data-dir")
        if any(
            getattr(args, key) != parser.get_default(key)
            for key in vars(args)
            if key not in {"data_dir", "journal", "through_seq", "once", "duration_seconds"}
        ):
            parser.error('Journal uses the versioned S0-H60 policy; legacy settings cannot be combined with --journal')
        launch(args.journal,Path(args.data_dir),once=args.once,through=args.through_seq,duration_s=args.duration_seconds)
        return
    if args.once or args.through_seq is not None:
        parser.error('--once and --through-seq require --journal')
    if args.guarded_s0 and Path(args.data_dir).resolve() == Path("data/paper_live").resolve():
        parser.error("--guarded-s0 requires an isolated --data-dir")

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)

    cfg = load_config(args.config)
    asyncio.run(
        run_paper_desk(
            cfg,
            env_path=args.env,
            data_dir=args.data_dir,
            settlement_dir=args.settlement_dir,
            host=args.host,
            port=args.port,
            duration_s=args.duration_seconds,
            report_interval_min=args.report_interval_min,
            compact_check_s=args.compact_check_s,
            print_quotes=args.print_quotes,
            test_reconnect_after_s=args.test_reconnect_after_s,
            pre_kickoff_cutoff_min=args.pre_kickoff_cutoff_min,
            fresh=args.fresh,
            guarded_s0=args.guarded_s0,
        )
    )


if __name__ == "__main__":
    main()
