"""Measured summaries and correlation controls for the request-time M7 replay."""

from __future__ import annotations

import csv
import heapq
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
from itertools import chain
from pathlib import Path
from typing import Any

from poly_rfq.backtest.desk_replay import iter_desk_events, replay_desk
from poly_rfq.backtest.empirical_copula import price_empirical_copula
from poly_rfq.backtest.leg_resolutions import iter_leg_resolutions
from poly_rfq.execution.paper_desk import StrategyTracker
from poly_rfq.execution.rate_limit import RequesterBotFilter
from poly_rfq.types import RFQTrade


def make_replay_bot_filter() -> RequesterBotFilter:
    """Causal 30 rpm low-conversion bot filter matching live run_paper_desk.py 1:1."""
    return RequesterBotFilter(
        max_requests_per_window=30,
        window_s=60.0,
        initial_ban_s=300.0,
        backoff_base=2.0,
        max_ban_s=259_200.0,
        max_tracked_requesters=50_000,
        min_trade_conversion=0.002,
    )

# Matches the full 124.0-hour audited capture window (Dec 9 15:14 UTC -> Dec 14 19:15 UTC).
END_NS = int(datetime(2026, 12, 14, 19, 15, tzinfo=UTC).timestamp()) * 10**9 - 1
SCENARIOS = {
    "m7": ("M7", {"is_primary": True}),
    "naive": ("Naive", {"mode": "naive", "reject_unmodeled_se": False}),
    "naive_unguarded": (
        "Naive, no guards",
        {"mode": "naive", "reject_unmodeled_se": False, "reject_live_toxicity": False},
    ),
    "no_live": ("M7, no live guard", {"reject_live_toxicity": False}),
    "with_jump": ("M7, with 4¢ jump", {"max_trailing_jump": 0.04}),
    "no_model_guard": ("M7, allow unmodeled", {"reject_unmodeled_se": False}),
    "empirical": ("Empirical copula", {"mode": "empirical"}),
    "shock_low": ("M7, ρ −0.15", {"corr_shock": -0.15}),
    "shock_high": ("M7, ρ +0.15", {"corr_shock": 0.15}),
}


class AnalysisDesk(StrategyTracker):
    """Observe the desk's decisions without changing its fill or accounting logic."""

    def __init__(self, name: str, *, scenario=None):
        label, options = SCENARIOS[name] if scenario is None else scenario
        super().__init__(name, **options)
        self.label = label
        self.outbid_gaps = {"BUY": [], "SELL": []}
        self.trade_count = 0
        self.raw_settled = 0
        self.fill_details = {}

    def on_rfq_trade(self, trade: RFQTrade, *, now_ns: int):
        self.trade_count += 1
        qid = self.pending_by_rfq.get(trade.rfq_id)
        quote = self.pending.get(qid)
        fill = super().on_rfq_trade(trade, now_ns=now_ns)
        if quote is not None and quote.expires_ts_ns > now_ns:
            if fill is not None:
                self.fill_details[fill.rfq_id] = {
                    "submitted_ns": quote.created_ts_ns,
                    "offered_shares": quote.shares,
                    "trade_shares": trade.size_e6 / 1e6,
                    "executed_at_ms": trade.executed_at_ms,
                }
            elif qid not in self.pending:
                gap = abs(quote.quote_p - trade.blended_price_e6 / 1e6)
                self.outbid_gaps[trade.direction].append(gap)
        return fill

    def on_settlement(self, settlement, **kwargs):
        settled = super().on_settlement(settlement, **kwargs)
        if settlement.condition_id.startswith("leg:"):
            self.raw_settled += len(settled)
        return settled

    def as_result(self):
        n_outbid = sum(map(len, self.outbid_gaps.values()))
        c = self.counts
        if c["received"] != c["quoted"] + c["rejected"] or c["rejected"] != sum(
            self.rejects.values()
        ):
            raise AssertionError("Request funnel mismatch")
        if c["quoted"] != c["expired"] + c["executed"] + len(self.pending):
            raise AssertionError("Quote funnel mismatch")
        error = self.cash + self.exec_locked - self.initial_cash - self.realized_pnl
        if abs(error) > 1e-6 or not math.isfinite(error):
            raise AssertionError("Cash conservation failed")
        for peak, limit in (
            (self.peak_total_locked, self.max_port_locked),
            (self.peak_match_exp, self.max_match_risk),
            (self.peak_leg_exp, self.max_leg_risk),
        ):
            if peak > limit + 1e-6:
                raise AssertionError(f"Exposure {peak} exceeded limit {limit}")
        return {
            "label": self.label,
            "summary": self.summary_dict(),
            "pending": len(self.pending),
            "outbid": n_outbid,
            "timed_out": c["expired"] - n_outbid - c.get("uncertain_expired", 0),
            "outbid_gaps": self.outbid_gaps,
            "trades": self.trade_count,
            "raw_settled": self.raw_settled,
            "cash_error_usd": error,
            "cash": self.cash,
            "realized_pnl": self.realized_pnl,
            "fills": [dict(f.to_dict(), **self.fill_details[f.rfq_id]) for f in self.all_fills],
        }


SWEEP_BASE_EDGE_SPECS: list[tuple[str, str, dict[str, Any]]] = [
    ("base_050", "0.50¢", {"base_edge": 0.005, "cross_game_base_edge": 0.005}),
    ("base_075", "0.75¢", {"base_edge": 0.0075, "cross_game_base_edge": 0.0075}),
    ("base_100", "1.00¢", {"base_edge": 0.010, "cross_game_base_edge": 0.010}),
    ("base_150", "1.50¢ Flat", {"base_edge": 0.015, "cross_game_base_edge": 0.015}),
    ("base_200", "2.00¢", {"base_edge": 0.020, "cross_game_base_edge": 0.020}),
    ("asym_075_150", "Asym .75/1.5 (Def)", {"base_edge": 0.015, "cross_game_base_edge": 0.0075}),
]
SWEEP_BANKROLLS: list[float] = [10_000.0, 25_000.0, 50_000.0, 100_000.0, 250_000.0, 500_000.0]


def make_unique_sweep_trackers(*, reuse_m7_default: bool = True) -> list[tuple[str, str, StrategyTracker]]:
    """Build only the unique M7 sweep trackers (reusing m7 for $50k asym and base_150 for $50k flat)."""
    out: list[tuple[str, str, StrategyTracker]] = []
    for key, label, opts in SWEEP_BASE_EDGE_SPECS:
        if reuse_m7_default and key == "asym_075_150":
            continue
        out.append((key, label, StrategyTracker(key, mode="m7", is_primary=False, **opts)))
    for prefix, be, cbe in (("cap_flat", 0.015, 0.015), ("cap_asym", 0.015, 0.0075)):
        for b in SWEEP_BANKROLLS:
            if abs(b - 50_000.0) < 1.0:
                continue
            key = f"{prefix}_{int(b)}"
            lbl = f"${int(b // 1000)}k"
            out.append(
                (
                    key,
                    lbl,
                    StrategyTracker(
                        key,
                        mode="m7",
                        is_primary=False,
                        base_edge=be,
                        cross_game_base_edge=cbe,
                        initial_cash=b,
                        max_port_locked=1.0 * b,
                        max_match_risk=0.06 * b,
                        max_leg_risk=0.03 * b,
                        max_single_coll=0.01 * b,
                    ),
                )
            )
    return out


def _sweep_entry(key: str, label: str, trk: StrategyTracker) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "initial_cash": trk.initial_cash,
        "max_port_locked": trk.max_port_locked,
        "max_match_risk": trk.max_match_risk,
        "max_leg_risk": trk.max_leg_risk,
        "base_edge": trk.base_edge,
        "cross_game_base_edge": trk.cross_game_base_edge,
        "summary": trk.summary_dict(),
    }


def assemble_sweeps_result(
    start_ns: int, end_ns: int, trackers: dict[str, StrategyTracker]
) -> dict[str, Any]:
    duration_h = (end_ns + 1 - start_ns) / 3.6e12
    base_rows = [
        _sweep_entry(
            key,
            label,
            trackers["m7" if (key == "asym_075_150" and "asym_075_150" not in trackers) else key],
        )
        for key, label, _ in SWEEP_BASE_EDGE_SPECS
    ]
    cap_flat = []
    cap_asym = []
    for b in SWEEP_BANKROLLS:
        lbl = f"${int(b // 1000)}k"
        kf = f"cap_flat_{int(b)}"
        ka = f"cap_asym_{int(b)}"
        tf = trackers.get(kf) or trackers["base_150"]
        ta = trackers.get(ka) or trackers.get("asym_075_150") or trackers["m7"]
        cap_flat.append(_sweep_entry(kf, lbl, tf))
        cap_asym.append(_sweep_entry(ka, lbl, ta))
    return {
        "start_ns": start_ns,
        "end_ns": end_ns,
        "duration_hours": round(duration_h, 3),
        "base_edge_sweep": base_rows,
        "capital_saturation_flat": cap_flat,
        "capital_saturation_asym": cap_asym,
    }


class EmpiricalDesk(AnalysisDesk):
    def evaluate_rfq(self, request, metas, probs, spreads, ranges, **kwargs):
        if self.reject_live_toxicity:
            now_ns = kwargs.get("now_ns") or request.recv_ts_ns
            now_ms = now_ns // 1_000_000
            cutoff_ms = max(self.quote_ttl_ns // 1_000_000, self.pre_kickoff_cutoff_ms)
            for m in metas:
                if m.is_live or (
                    m.category == "sports"
                    and (m.end_ts_ms <= 0 or (now_ms + cutoff_ms) >= m.end_ts_ms)
                ):
                    return super().evaluate_rfq(request, metas, probs, spreads, ranges, **kwargs)
            if self.max_trailing_jump > 0.0:
                for r in ranges:
                    if r >= self.max_trailing_jump - 1e-12:
                        return super().evaluate_rfq(request, metas, probs, spreads, ranges, **kwargs)
        kwargs["precomputed_phys"] = price_empirical_copula(
            metas, probs, compute_sensitivities=False
        )
        return super().evaluate_rfq(request, metas, probs, spreads, ranges, **kwargs)

    def _price_open_same_game(
        self,
        unresolved_metas,
        probs,
        *,
        calibrator,
        match_legs_provider,
        leg_books,
        now_ns,
    ):
        phys = price_empirical_copula(unresolved_metas, probs, compute_sensitivities=False)
        if phys.has_unmodeled_se:
            return None
        return phys.fair_prob


def make_desk(name):
    return EmpiricalDesk(name) if name == "empirical" else AnalysisDesk(name)


class Trace:
    def __init__(self, desk, cut_ns):
        self.desk = desk
        self.cut_ns = cut_ns
        self.digest = sha256()
        self.exposure = []
        self.prefix_counts = Counter()
        self.example = None

    def observe(self, ts, rid, decision):
        desk = self.desk
        if not self.exposure or ts >= self.exposure[-1][0] + 30_000_000_000:
            self.exposure.append(
                [
                    ts,
                    desk.exec_locked,
                    desk.exec_locked + desk.pend_coll,
                    max(desk.mk_exp.values(), default=0),
                    desk.corr_locked,
                ]
            )
        if ts > self.cut_ns:
            return
        self.prefix_counts["requests"] += 1
        if isinstance(decision, str):
            reason = decision
        else:
            reason = decision["reason"]
        self.digest.update((rid + "|" + reason + "\n").encode())
        if reason == "QUOTED":
            self.prefix_counts["quotes"] += 1
            phys = decision["_phys"]
            state = (
                ts,
                phys.fair_prob,
                decision["quote_p"],
                decision["shares"],
                desk.cash,
                desk.exec_locked,
                desk.pend_coll,
                len(desk.all_fills),
            )
            self.digest.update(repr(state).encode())
            self.digest.update(phys.corr_matrix.tobytes())
            self.example = {
                "id": rid[:12],
                "ts_ns": ts,
                "fair": phys.fair_prob,
                "quote": decision["quote_p"],
                "shares": decision["shares"],
            }

    def __call__(self, req, decision):
        self.observe(req.recv_ts_ns, req.rfq_id, decision)

    def prefix(self):
        return dict(
            self.prefix_counts,
            digest=self.digest.hexdigest(),
            example=self.example,
            cut_ns=self.cut_ns,
        )


def observed_events(data_dir, end_ns, *, resolutions=None):
    res_list = list(iter_leg_resolutions(data_dir, end_ns=end_ns)) if resolutions is None else resolutions
    desk_stream = iter_desk_events(data_dir, end_ns=end_ns)
    if not res_list:
        yield from desk_stream
        return
    r_idx = 0
    n_res = len(res_list)
    for ts, ev in desk_stream:
        while r_idx < n_res and res_list[r_idx][0] <= ts:
            yield res_list[r_idx]
            r_idx += 1
        yield ts, ev
    while r_idx < n_res:
        yield res_list[r_idx]
        r_idx += 1


def verify_prefix(data_dir, *, start_ns, end_ns, resolutions=None):
    """Replay from raw inputs to just beyond halfway and perturb every later input in that check."""
    from dataclasses import replace

    from poly_rfq.types import LegBook, LegMeta, RFQRequest, Settlement

    cut_ns = (start_ns + end_ns) // 2
    check_end = min(end_ns, cut_ns + 300 * 10**9)
    desk = make_desk("m7")
    trace = Trace(desk, cut_ns)
    changed = Counter()
    res_slice = (
        [r for r in resolutions if r[0] <= check_end]
        if resolutions is not None
        else None
    )

    def altered():
        stream = (
            observed_events(data_dir, check_end)
            if res_slice is None
            else observed_events(data_dir, check_end, resolutions=res_slice)
        )
        for ts, event in stream:
            if ts > cut_ns:
                changed[type(event).__name__] += 1
                if isinstance(event, LegBook):
                    event = replace(
                        event,
                        best_bid=0.98,
                        best_ask=0.99,
                        microprice=0.985,
                        vwap_mid_100=0.985,
                        vwap_mid_250=0.985,
                    )
                elif isinstance(event, RFQRequest):
                    event = replace(event, requested_value_e6=1)
                elif isinstance(event, LegMeta):
                    event = replace(event, is_live=not event.is_live)
                elif isinstance(event, RFQTrade):
                    event = replace(event, blended_price_e6=1, size_e6=1)
                elif isinstance(event, Settlement):
                    event = replace(
                        event,
                        leg_outcomes=(0.0,) * len(event.leg_position_ids),
                        payout_yes=0.0,
                        payout_no=1.0,
                    )
            yield ts, event

    bot_filter = make_replay_bot_filter()
    replay_desk(altered(), tracker=desk, on_decision=trace, bot_filter=bot_filter)
    return dict(prefix=trace.prefix(), changed=dict(changed), check_end_ns=check_end)


def assemble_result(*, start_ns, end_ns, last_ns, raw, strategies, prefix, verification, exposure):
    if prefix != verification["prefix"] or not prefix.get("quotes") or not verification["changed"]:
        raise AssertionError("Failed the future-tamper check or the check lacks observations")
    primary = make_desk("m7")
    # The live dashboard rounds to two decimals, which can erase small fill rates.
    for strategy in strategies.values():
        summary = strategy["summary"]
        counts = summary["counts"]
        for metric, numerator, denominator in (
            ("quote_rate_pct", "quoted", "received"),
            ("exec_rate_of_quoted_pct", "executed", "quoted"),
            ("exec_rate_of_received_pct", "executed", "received"),
        ):
            summary[metric] = 100 * counts[numerator] / max(1, counts[denominator])
    result = {
        "schema_version": 1,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "last_ns": last_ns,
        "raw": dict(raw),
        "verification": verification,
        "initial_cash": primary.initial_cash,
        "max_match_risk": primary.max_match_risk,
        "max_port_locked": primary.max_port_locked,
        "max_leg_risk": primary.max_leg_risk,
        "strategies": {name: strategies[name] for name in SCENARIOS},
        "exposure": exposure,
    }
    validate_result(result)
    return result


def validate_result(result: dict[str, Any]) -> None:
    """Reject incomplete runs, inconsistent counts and invalid account balances before rendering."""
    if result.get("schema_version") != 1 or not set(SCENARIOS).issubset(result["strategies"]):
        raise ValueError("Expected all eight replay scenarios")
    primary = result["strategies"]["m7"]
    received = primary["summary"]["counts"]["received"]
    checked = result["verification"]
    if not checked["prefix"].get("quotes") or not checked["changed"] or not received:
        raise ValueError("Missing pre-cut decisions or future perturbations")
    if (
        not result["start_ns"]
        <= checked["prefix"]["cut_ns"]
        <= result["last_ns"]
        <= result["end_ns"]
    ):
        raise ValueError("Invalid capture timestamps")
    validate_ledgers(result, received)


def validate_ledgers(result, received):
    """Check accounting for each portfolio, independent of the scenario set."""
    for name, strategy in result["strategies"].items():
        summary = strategy["summary"]
        c = summary["counts"]
        fills = strategy["fills"]
        settled = [f for f in fills if f["settled"]]
        if (
            c["received"] != received
            or c["received"] != c["quoted"] + c["rejected"]
            or c["quoted"]
            != c["expired"] + strategy["pending"] + len(fills)
            or c["rejected"] != sum(summary["rejects"].values())
            or c["expired"] != strategy["timed_out"] + strategy["outbid"] + c.get("uncertain_expired", 0)
            or c["executed"] != len(fills)
            or summary["settled_fills"] != len(settled)
            or summary["open_fills"] != len(fills) - len(settled)
            or len(set(f["rfq_id"] for f in fills)) != len(fills)
        ):
            raise ValueError(f"Invalid fill counts for {name}")
        realized = peak = drawdown = 0.0
        for fill in sorted(settled, key=lambda f: f["settled_ts_ns"]):
            realized += fill["realized_pnl"]
            peak = max(peak, realized)
            drawdown = min(drawdown, realized - peak)
        locked = sum(f["coll"] for f in fills if not f["settled"])
        if not math.isclose(
            strategy["cash"] + locked, result["initial_cash"] + realized, rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError(f"Invalid ending cash for {name}")
        tot_shares = sum(f["shares"] for f in fills)
        set_shares = sum(f["shares"] for f in settled)
        tot_notional = sum(f["shares"] * f["quote_p"] for f in fills)
        tot_coll = sum(f["coll"] for f in fills)
        for metric, amount in (
            ("realized_pnl_usd", realized),
            ("max_upswing_usd", peak),
            ("max_downswing_usd", drawdown),
            ("cash_usd", strategy["cash"]),
            ("exec_locked_usd", locked),
            ("exp_pnl_all_usd", sum(f["exp_edge"] for f in fills)),
            ("exp_pnl_settled_usd", sum(f["exp_edge"] for f in settled)),
            ("same_game_realized_usd", sum(f["realized_pnl"] for f in settled if f["has_se"])),
            ("total_volume_shares", tot_shares),
            ("settled_volume_shares", set_shares),
            ("total_volume_notional_usd", tot_notional),
            ("total_collateral_usd", tot_coll),
        ):
            if not math.isclose(summary[metric], amount, rel_tol=0, abs_tol=0.005001):
                raise ValueError(f"{name} {metric} disagrees with ledger")
        for f in fills:
            if not result["start_ns"] <= f["submitted_ns"] <= f["filled_ts_ns"] <= result["end_ns"]:
                raise ValueError(f"Out-of-window execution for {name}")
            if f["settled"] and not f["filled_ts_ns"] <= f["settled_ts_ns"] <= result["end_ns"]:
                raise ValueError(f"Out-of-window settlement for {name}")


def _run_scenario_group(
    data_dir_str: str,
    names: tuple[str, ...],
    end_ns: int,
    with_trace: bool,
    resolutions: list[tuple[int, Any]],
    include_sweeps: bool = False,
) -> dict[str, Any]:
    stream = observed_events(data_dir_str, end_ns, resolutions=resolutions)
    first = next(stream)
    start_ns = first[0]
    last_ns = start_ns
    raw = Counter()
    desks = [make_desk(name) for name in names]
    sweep_specs = make_unique_sweep_trackers(reuse_m7_default=True) if include_sweeps else []
    sweep_trackers = [t for _, _, t in sweep_specs]
    trace = Trace(desks[0], (start_ns + end_ns) // 2) if with_trace else None

    def count_events():
        nonlocal last_ns
        for ts, event in chain((first,), stream):
            last_ns = ts
            if with_trace:
                raw[type(event).__name__] += 1
            yield ts, event

    bot_filter = make_replay_bot_filter()
    replay_desk(
        count_events(),
        tracker=desks[0],
        shadows=[*desks[1:], *sweep_trackers],
        on_decision=trace,
        end_ns=end_ns,
        bot_filter=bot_filter,
    )
    out: dict[str, Any] = {
        "strategies": {d.name: d.as_result() for d in desks},
    }
    if include_sweeps:
        tmap: dict[str, StrategyTracker] = {"m7": desks[0]}
        for key, _lbl, trk in sweep_specs:
            tmap[key] = trk
        out["sweeps"] = assemble_sweeps_result(start_ns, end_ns, tmap)
    if with_trace and trace is not None:
        raw["BotDropped"] = bot_filter.requests_dropped
        out.update(
            start_ns=start_ns,
            last_ns=last_ns,
            raw=dict(raw),
            prefix=trace.prefix(),
            exposure=trace.exposure,
        )
    return out


def _run_verify_prefix(
    data_dir_str: str, start_ns: int, end_ns: int, resolutions: list[tuple[int, Any]]
) -> dict[str, Any]:
    return verify_prefix(data_dir_str, start_ns=start_ns, end_ns=end_ns, resolutions=resolutions)


def run_analysis(
    data_dir: str | Path,
    *,
    end_ns: int = END_NS,
    workers: int = 1,
    sweeps_out: Path | None = None,
) -> dict[str, Any]:
    """Stream all observations in a single pass, then verify the first half with future damage."""
    include_sweeps = sweeps_out is not None
    if workers <= 1:
        stream = observed_events(data_dir, end_ns)
        first = next(stream)
        start_ns = first[0]
        last_ns = start_ns
        raw = Counter()
        desks = [make_desk(name) for name in SCENARIOS]
        sweep_specs = make_unique_sweep_trackers(reuse_m7_default=True) if include_sweeps else []
        sweep_trackers = [t for _, _, t in sweep_specs]
        trace = Trace(desks[0], (start_ns + end_ns) // 2)

        def count_events():
            nonlocal last_ns
            for ts, event in chain((first,), stream):
                last_ns = ts
                raw[type(event).__name__] += 1
                yield ts, event

        bot_filter = make_replay_bot_filter()
        replay_desk(
            count_events(),
            tracker=desks[0],
            shadows=[*desks[1:], *sweep_trackers],
            on_decision=trace,
            end_ns=end_ns,
            bot_filter=bot_filter,
        )
        raw["BotDropped"] = bot_filter.requests_dropped
        verified = verify_prefix(data_dir, start_ns=start_ns, end_ns=end_ns)
        if sweeps_out is not None:
            tmap: dict[str, StrategyTracker] = {"m7": desks[0]}
            for key, _lbl, trk in sweep_specs:
                tmap[key] = trk
            save_sweeps(assemble_sweeps_result(start_ns, end_ns, tmap), sweeps_out)
        return assemble_result(
            start_ns=start_ns,
            end_ns=end_ns,
            last_ns=last_ns,
            raw=raw,
            strategies={d.name: d.as_result() for d in desks},
            prefix=trace.prefix(),
            verification=verified,
            exposure=trace.exposure,
        )

    # Low-RAM 2-process design:
    #   Worker 1: ALL 8 scenarios (+ optional 15 unique M7 sweeps) in ONE single streaming pass (~0.85 GB RAM)
    #   Worker 2: Future-tamper prefix check over first half + 5m (~0.70 GB RAM)
    resolutions = list(iter_leg_resolutions(data_dir, end_ns=end_ns))
    first_ts = next(observed_events(data_dir, end_ns, resolutions=resolutions))[0]
    names = tuple(SCENARIOS)
    data_dir_str = str(data_dir)

    with ProcessPoolExecutor(max_workers=2) as pool:
        f_verify = pool.submit(_run_verify_prefix, data_dir_str, first_ts, end_ns, resolutions)
        f_main = pool.submit(
            _run_scenario_group, data_dir_str, names, end_ns, True, resolutions, include_sweeps
        )
        primary_meta = f_main.result()
        verified = f_verify.result()

    if sweeps_out is not None and "sweeps" in primary_meta:
        save_sweeps(primary_meta["sweeps"], sweeps_out)

    return assemble_result(
        start_ns=primary_meta["start_ns"],
        end_ns=end_ns,
        last_ns=primary_meta["last_ns"],
        raw=primary_meta["raw"],
        strategies=primary_meta["strategies"],
        prefix=primary_meta["prefix"],
        verification=verified,
        exposure=primary_meta["exposure"],
    )


def save_sweeps(sweeps: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sweeps, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(output)


def export_desk_csvs(result: dict[str, Any], out_json: Path) -> tuple[Path, Path]:
    """Export unified summary and M7 fills CSVs alongside the verified JSON ledger."""
    sum_path = out_json.with_name(f"{out_json.stem}_summary.csv")
    fills_path = out_json.with_name(f"{out_json.stem}_fills.csv")

    sum_cols = [
        "strategy", "received", "quoted", "rejected", "expired", "executed", "outbid", "timed_out",
        "pending", "settled_fills", "open_fills", "total_volume_shares", "settled_volume_shares",
        "total_volume_notional_usd", "settled_volume_notional_usd", "total_collateral_usd",
        "ev_per_share_all_cents", "ev_per_share_settled_cents", "realized_pnl_per_share_cents",
        "exp_pnl_all_usd", "exp_pnl_settled_usd", "realized_pnl_usd", "unrealized_mtm_usd",
        "total_mtm_pnl_usd", "same_game_settled", "same_game_realized_usd",
        "roi_realized_bankroll_pct", "roi_total_mtm_bankroll_pct", "roi_expected_all_bankroll_pct",
        "roi_realized_collateral_pct", "roi_expected_collateral_pct",
        "sharpe_per_fill", "sharpe_run", "sharpe_expected_per_fill", "sharpe_expected_run",
        "max_downswing_usd", "max_upswing_usd", "peak_total_locked_usd", "peak_exec_locked_usd",
        "peak_match_exp_usd", "peak_leg_exp_usd", "exec_locked_usd",
    ]
    with sum_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sum_cols)
        w.writeheader()
        for strat in result["strategies"].values():
            s = strat["summary"]
            c = s["counts"]
            w.writerow(
                {
                    "strategy": strat["label"],
                    "received": c["received"],
                    "quoted": c["quoted"],
                    "rejected": c["rejected"],
                    "expired": c["expired"],
                    "executed": c["executed"],
                    "outbid": strat["outbid"],
                    "timed_out": strat["timed_out"],
                    "pending": strat["pending"],
                    **{k: s[k] for k in sum_cols[9:]},
                }
            )

    def _iso(ns: int | None) -> str:
        if not ns:
            return ""
        dt = datetime.fromtimestamp(ns / 1e9, tz=UTC)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ns % 1_000_000_000:09d}Z"

    fill_cols = [
        "id", "request_utc", "trade_received_utc", "settlement_utc", "market_type", "n_legs",
        "direction", "has_se", "model_tag", "fair_p", "quote_p", "trade_p", "offered_shares",
        "trade_shares", "shares", "notional_usd", "coll", "exp_edge", "fill_latency_ms",
        "payout_yes", "settled", "realized_pnl",
    ]
    with fills_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fill_cols)
        w.writeheader()
        for f in result["strategies"]["m7"]["fills"]:
            w.writerow(
                {
                    "id": f["rfq_id"][:12],
                    "request_utc": _iso(f.get("submitted_ns")),
                    "trade_received_utc": _iso(f.get("filled_ts_ns")),
                    "settlement_utc": _iso(f.get("settled_ts_ns")) if f.get("settled") else "",
                    "market_type": f["market_type"],
                    "n_legs": f["n_legs"],
                    "direction": f["direction"],
                    "has_se": f["has_se"],
                    "model_tag": f["model_tag"],
                    "fair_p": f["fair_p"],
                    "quote_p": f["quote_p"],
                    "trade_p": f["trade_p"],
                    "offered_shares": f.get("offered_shares", ""),
                    "trade_shares": f.get("trade_shares", ""),
                    "shares": f["shares"],
                    "notional_usd": round(f["shares"] * f["quote_p"], 6),
                    "coll": f["coll"],
                    "exp_edge": f["exp_edge"],
                    "fill_latency_ms": f["fill_latency_ms"],
                    "payout_yes": f["payout_yes"] if f.get("settled") else "",
                    "settled": f["settled"],
                    "realized_pnl": f["realized_pnl"] if f.get("settled") else "",
                }
            )
    return sum_path, fills_path


def save_result(result: dict, output: Path) -> None:
    """Only replace the most recent report once the run has passed validation."""
    validate_result(result)
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(output)
