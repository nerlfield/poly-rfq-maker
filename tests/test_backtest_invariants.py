"""Mandatory forensic backtest invariant suite: zero-lookahead future-tamper, conservation & ground-truth."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import numpy as np

from poly_rfq.backtest.metrics import build_backtest_report, run_stress_sweeps
from poly_rfq.backtest.replay import ReplayDataset, ReplayEngine, load_replay_dataset
from poly_rfq.backtest.synthetic import generate_synthetic_dataset
from poly_rfq.config import load_config, load_stress_scenarios
from poly_rfq.types import LegBook, RFQTrade, Settlement


def _tamper_after_cut(dataset: ReplayDataset, t_cut_ns: int, seed: int) -> ReplayDataset:
    """Arbitrarily corrupt ALL leg books, RFQs, trades, and settlements strictly after `t_cut_ns`."""
    rng = np.random.default_rng(seed)
    tampered = copy.deepcopy(dataset)

    for snap in tampered.leg_snapshots:
        if snap.recv_ts_ns > t_cut_ns:
            p = float(rng.uniform(0.05, 0.95))
            snap.best_bid = max(0.01, p - 0.02)
            snap.best_ask = min(0.99, p + 0.02)
            snap.vwap_mid_100 = p
            snap.vwap_mid_250 = p
            snap.microprice = p
            snap.spread = snap.best_ask - snap.best_bid

    for rfq in tampered.rfq_requests:
        if rfq.recv_ts_ns > t_cut_ns:
            rfq.requested_value_e6 = int(rng.integers(5_000_000, 900_000_000))
            rfq.direction = "BUY" if rng.random() < 0.5 else "SELL"

    for rid, tr in list(tampered.rfq_trades_map.items()):
        # Tamper EVERY trade occurring strictly after t_cut_ns (even if its RFQ arrived before t_cut_ns!)
        tr_ts_ns = tr.executed_at_ms * 1_000_000 if tr.executed_at_ms > 0 else tr.recv_ts_ns
        if tr_ts_ns > t_cut_ns:
            tampered.rfq_trades_map[rid] = RFQTrade(
                rfq_id=tr.rfq_id,
                requester_id=tr.requester_id,
                condition_id=tr.condition_id,
                leg_position_ids=tr.leg_position_ids,
                direction=tr.direction,
                side="YES",
                blended_price_e6=int(rng.integers(20_000, 880_000)),
                size_e6=int(rng.integers(1_000_000, 500_000_000)),
                executed_at_ms=tr.executed_at_ms,
                recv_ts_ns=tr.recv_ts_ns,
            )

    # Also inject a post-cut leg_metadata mutation (e.g. flipping is_live=True/False after t_cut_ns)
    if tampered.leg_metadata:
        sample_meta = copy.deepcopy(next(iter(tampered.leg_metadata.values())))
        sample_meta.is_live = not sample_meta.is_live
        sample_meta.half_split_prob = 0.25
        tampered.leg_metadata_events.append((t_cut_ns + 1_000_000_000, sample_meta))

    new_settlements: list[Settlement] = []
    for st in tampered.settlements:
        st_ts = st.recv_ts_ns if st.recv_ts_ns > 0 else st.resolved_at_ms * 1_000_000
        if st_ts > t_cut_ns:
            flipped_yes = 1.0 - st.payout_yes
            new_settlements.append(
                Settlement(
                    condition_id=st.condition_id,
                    leg_position_ids=st.leg_position_ids,
                    leg_outcomes=tuple(1.0 - x for x in st.leg_outcomes),
                    payout_yes=flipped_yes,
                    payout_no=1.0 - flipped_yes,
                    settlement_mode=st.settlement_mode,
                    resolved_at_ms=st.resolved_at_ms,
                    recv_ts_ns=st.recv_ts_ns,
                )
            )
        else:
            new_settlements.append(st)
    tampered.settlements = new_settlements

    # Also inject extra wild post-cut snapshots
    if tampered.leg_snapshots:
        sample_pid = tampered.leg_snapshots[0].leg_position_id
        tampered.leg_snapshots.append(
            LegBook(
                leg_position_id=sample_pid,
                best_bid=0.91,
                best_ask=0.93,
                vwap_mid_100=0.92,
                vwap_mid_250=0.92,
                microprice=0.92,
                bid_depth_100=500.0,
                ask_depth_100=500.0,
                spread=0.02,
                recv_ts_ns=t_cut_ns + 5_000_000_000,
            )
        )
    return tampered


def test_mandatory_zero_lookahead_future_tamper_invariance(tmp_path: Path) -> None:
    """Corrupting ALL data strictly after t_cut must yield EXACT 0.0 diff on every pre-cut decision.

    Tests BOTH empirical and logistic fill models with ZERO pre-cut guard hack: every RFQ at
    `<= t_cut_ns` must produce bit-identical fair_price, correlation_matrix, quoted_price_e6,
    and size_e6 even when trades, snapshots, metadata, and settlements strictly `> t_cut_ns`
    are arbitrarily randomized.
    """
    generate_synthetic_dataset(tmp_path, seed=17, n_rfqs=90, duration_hours=3.0)
    dataset = load_replay_dataset(tmp_path)

    for fill_model in ("empirical_rfq_trade", "logistic"):
        cfg = load_config("config/default.toml")
        cfg.backtest.fill_model = fill_model
        base_res = ReplayEngine(cfg).run(dataset, seed=42)
        rfq_times = [r.rfq.recv_ts_ns for r in base_res.records]
        assert len(rfq_times) == 90

        for frac, tamper_seed in [(0.30, 101), (0.60, 202), (0.80, 303)]:
            t_cut_ns = rfq_times[int(len(rfq_times) * frac)]
            tampered_ds = _tamper_after_cut(dataset, t_cut_ns, seed=tamper_seed)
            tampered_res = ReplayEngine(cfg).run(tampered_ds, seed=42)

            base_pre = [r for r in base_res.records if r.rfq.recv_ts_ns <= t_cut_ns]
            tamp_pre = [r for r in tampered_res.records if r.rfq.recv_ts_ns <= t_cut_ns]
            assert len(base_pre) > 5
            assert len(base_pre) == len(tamp_pre)

            for rb, rt in zip(base_pre, tamp_pre, strict=True):
                assert rb.rfq.rfq_id == rt.rfq.rfq_id
                assert rb.decision.accepted == rt.decision.accepted
                assert rb.decision.reason == rt.decision.reason
                assert rb.decision.fair_price - rt.decision.fair_price == 0.0
                assert rb.decision.quoted_price_e6 == rt.decision.quoted_price_e6
                assert rb.decision.size_e6 == rt.decision.size_e6
                if rb.decision.breakdown is not None and rt.decision.breakdown is not None:
                    assert (
                        rb.decision.breakdown.correlation_matrix
                        == rt.decision.breakdown.correlation_matrix
                    )
                    assert (
                        rb.decision.breakdown.copula_fair_prob
                        - rt.decision.breakdown.copula_fair_prob
                        == 0.0
                    )
                # For fills strictly completed <= t_cut_ns, outcomes & fills must also be bit-identical
                if rb.fill is not None and rb.fill.ts_ns <= t_cut_ns:
                    assert rt.fill is not None
                    assert rb.outcome == rt.outcome
                    assert rb.fill.fill_price_e6 == rt.fill.fill_price_e6
                    assert rb.fill.fill_size_e6 == rt.fill.fill_size_e6


def test_capital_conservation_ground_truth_calibration_and_stress_sweeps(tmp_path: Path) -> None:
    summary = generate_synthetic_dataset(tmp_path, seed=42, n_rfqs=140, duration_hours=4.0)
    cfg = load_config("config/default.toml")
    scenarios = load_stress_scenarios("config/stress_scenarios.toml")
    dataset = load_replay_dataset(tmp_path)

    res = ReplayEngine(cfg).run(dataset, seed=42)
    port = res.final_portfolio

    # 1. Exact terminal cash conservation (all synthetic combos settle before end)
    assert len(port.positions) == 0
    assert len(port.pending) == 0
    assert abs((port.free_pusd - cfg.risk.initial_capital_usd) - port.realized_pnl_usd) < 1e-6

    # 2. Report completeness
    report = build_backtest_report(res)
    assert report.rfqs_received == 140
    assert report.rfqs_quoted > 50
    assert report.rfqs_executed > 10
    assert report.reject_reasons.get("DUPLICATE_OR_PERFECTLY_CORRELATED_LEGS", 0) >= 1
    assert report.reject_reasons.get("CONTRADICTORY_LEGS", 0) >= 1
    assert report.by_category and report.by_combo_size and report.by_dependence_class

    # 3. Ground-truth calibration: shrinkage copula beats naive independence on correlated RFQs
    copula_errs = []
    ind_errs = []
    for rec in res.records:
        if rec.decision.accepted and rec.decision.breakdown is not None:
            true_p = summary.true_rfq_probs.get(rec.rfq.rfq_id)
            if true_p is not None and rec.dependence_class != "cross_event_independent":
                copula_errs.append(abs(rec.decision.breakdown.copula_fair_prob - true_p))
                ind_errs.append(abs(rec.decision.breakdown.independent_prob - true_p))
    assert len(copula_errs) >= 10
    assert float(np.mean(copula_errs)) < float(np.mean(ind_errs))

    # 4. Full correlation + latency sensitivity sweeps execute cleanly
    corr_sw, lat_sw = run_stress_sweeps(cfg, dataset, scenarios, seed=42)
    assert len(corr_sw) == 7
    assert len(lat_sw) == 5
    # 420 ms latency exceeds 400 ms submission window -> 0 executed fills
    lat_420 = next(x for x in lat_sw if x.scenario_key == "latency_420ms")
    assert lat_420.executed == 0


def test_paper_executor_vs_replay_engine_zero_decision_parity(tmp_path: Path) -> None:
    """Prove PaperExecutor and ReplayEngine produce bit-identical (0.0 diff) decisions & fills."""
    import heapq
    import math

    from poly_rfq.backtest.replay import (
        PRIO_FILL_RESOLUTION,
        PRIO_LEG_BOOK,
        PRIO_LEG_META,
        PRIO_RFQ_REQUEST,
        PRIO_SETTLEMENT,
        resolve_causal_legs_meta,
    )
    from poly_rfq.execution.paper import PaperExecutor
    from poly_rfq.pricing.correlation import CorrelationEstimator
    from poly_rfq.pricing.quoter import QuoteEngine
    from poly_rfq.risk.limits import RiskManager
    from poly_rfq.risk.portfolio import Portfolio
    from poly_rfq.types import LegMeta

    generate_synthetic_dataset(tmp_path, seed=99, n_rfqs=70, duration_hours=3.0)
    cfg = load_config("config/default.toml")
    dataset = load_replay_dataset(tmp_path)

    # 1. Run ReplayEngine
    replay_res = ReplayEngine(cfg).run(dataset, seed=42)

    # 2. Drive the exact same causal event stream into PaperExecutor
    corr = CorrelationEstimator(cfg.correlation, cfg.pricing)
    quoter = QuoteEngine(cfg, corr)
    port = Portfolio(
        initial_capital_usd=cfg.risk.initial_capital_usd,
        pending_reserve_factor=cfg.risk.pending_reserve_factor,
    )
    rm = RiskManager(cfg.risk, port, corr)
    paper = PaperExecutor(cfg, quoter, rm, port, session_id="parity-test")

    events: list[tuple[int, int, int, object]] = []
    seq = 0
    for st in dataset.settlements:
        ts = st.recv_ts_ns if st.recv_ts_ns > 0 else st.resolved_at_ms * 1_000_000
        heapq.heappush(events, (ts, PRIO_SETTLEMENT, seq, st))
        seq += 1
    for meta_ts_ns, meta_obj in dataset.leg_metadata_events:
        heapq.heappush(events, (meta_ts_ns, PRIO_LEG_META, seq, meta_obj))
        seq += 1
    for snap in dataset.leg_snapshots:
        heapq.heappush(events, (snap.recv_ts_ns, PRIO_LEG_BOOK, seq, snap))
        seq += 1
    for req in dataset.rfq_requests:
        heapq.heappush(events, (req.recv_ts_ns, PRIO_RFQ_REQUEST, seq, req))
        seq += 1
        tr = dataset.rfq_trades_map.get(req.rfq_id)
        if tr is not None:
            tr_ts = max(tr.recv_ts_ns, tr.executed_at_ms * 1_000_000)
            heapq.heappush(events, (tr_ts, PRIO_FILL_RESOLUTION, seq, tr))
            seq += 1

    books: dict[str, LegBook] = {}
    causal_meta: dict[str, LegMeta] = {}
    paper_decisions = {}
    while events:
        ts_ns, prio, _, payload = heapq.heappop(events)
        if prio == PRIO_SETTLEMENT:
            paper.on_settlement(payload)  # type: ignore[arg-type]
        elif prio == PRIO_LEG_META:
            m: LegMeta = payload  # type: ignore[assignment]
            causal_meta[m.leg_position_id] = m
        elif prio == PRIO_LEG_BOOK:
            b: LegBook = payload  # type: ignore[assignment]
            books[b.leg_position_id] = b
            p = b.vwap_mid_100 or b.microprice
            if p is not None and math.isfinite(p) and 0.0 < p < 1.0:
                corr.update_leg_price(b.leg_position_id, p, ts_ns)
        elif prio == PRIO_RFQ_REQUEST:
            req = payload  # type: ignore[assignment]
            legs_meta = resolve_causal_legs_meta(req, dataset.rfq_legs_map, causal_meta)
            dec = paper.on_rfq(req, books, legs_meta, now_ns=ts_ns)
            paper_decisions[req.rfq_id] = dec
        elif prio == PRIO_FILL_RESOLUTION:
            tr = payload  # type: ignore[assignment]
            paper.on_rfq_trade(tr, leg_books=books, now_ns=ts_ns)

    assert len(paper_decisions) == len(replay_res.records)
    for rec in replay_res.records:
        pdec = paper_decisions[rec.rfq.rfq_id]
        assert pdec.accepted == rec.decision.accepted
        assert pdec.reason == rec.decision.reason
        assert pdec.fair_price - rec.decision.fair_price == 0.0
        assert pdec.quoted_price_e6 == rec.decision.quoted_price_e6
        assert pdec.size_e6 == rec.decision.size_e6

    assert len(paper.fills) == len(replay_res.fills)
    assert abs(port.realized_pnl_usd - replay_res.final_portfolio.realized_pnl_usd) < 1e-6


def test_replay_inventory_close_pnl_reconciliation_last_look_cap_and_paper_revise() -> None:
    """Verify exact group P&L conservation on inventory closes, Last Look <= 14% cap, and Paper revise cap."""
    from poly_rfq.config import AppConfig
    from poly_rfq.execution.paper import PaperExecutor
    from poly_rfq.fixed_point import SCALE
    from poly_rfq.pricing.correlation import CorrelationEstimator
    from poly_rfq.pricing.quoter import QuoteEngine
    from poly_rfq.risk.limits import RiskManager
    from poly_rfq.risk.portfolio import Portfolio
    from poly_rfq.types import LegMeta, RFQRequest

    t0 = 1_760_000_000_000_000_000
    lm1 = LegMeta(leg_position_id="p1", event_id="e1", category="sports", title="Team A win")
    lm2 = LegMeta(leg_position_id="p2", event_id="e2", category="sports", title="Team B win")

    # 1. Inventory-funded close WITHOUT settlement must reconcile 100% across all breakdowns
    snaps = [
        LegBook(
            "p1",
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=300,
            ask_depth_100=300,
            spread=0.02,
            recv_ts_ns=t0,
        ),
        LegBook(
            "p2",
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=300,
            ask_depth_100=300,
            spread=0.02,
            recv_ts_ns=t0,
        ),
        LegBook(
            "p1",
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=300,
            ask_depth_100=300,
            spread=0.02,
            recv_ts_ns=t0 + 20_000_000_000,
        ),
        LegBook(
            "p2",
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=300,
            ask_depth_100=300,
            spread=0.02,
            recv_ts_ns=t0 + 20_000_000_000,
        ),
    ]
    r1 = RFQRequest(
        "r1",
        "u",
        "0xc",
        "9001",
        "9002",
        ("p1", "p2"),
        "BUY",
        "YES",
        "notional",
        300 * SCALE,
        (t0 // 1_000_000) + 1400,
        t0 // 1_000_000,
        t0 + 1_000_000_000,
    )
    r2 = RFQRequest(
        "r2",
        "u",
        "0xc",
        "9001",
        "9002",
        ("p1", "p2"),
        "SELL",
        "YES",
        "shares",
        2000 * SCALE,
        ((t0 + 21_000_000_000) // 1_000_000) + 400,
        (t0 + 21_000_000_000) // 1_000_000,
        t0 + 21_000_000_000,
    )
    tr1 = RFQTrade(
        "r1",
        "u",
        "0xc",
        ("p1", "p2"),
        "BUY",
        "YES",
        450_000,
        1000 * SCALE,
        (t0 // 1_000_000) + 2000,
        t0 + 2_000_000_000,
    )
    tr2 = RFQTrade(
        "r2",
        "u",
        "0xc",
        ("p1", "p2"),
        "SELL",
        "YES",
        100_000,
        2000 * SCALE,
        (t0 // 1_000_000) + 22000,
        t0 + 22_000_000_000,
    )
    ds = ReplayDataset({"p1": lm1, "p2": lm2}, snaps, [r1, r2], {}, {"r1": tr1, "r2": tr2}, [])
    res = ReplayEngine(AppConfig()).run(ds)
    rep = build_backtest_report(res)
    assert rep.realized_pnl_usd > 0.0
    assert abs(sum(g.total_pnl_usd for g in rep.by_category) - rep.total_mtm_pnl_usd) < 1e-6
    assert abs(sum(g.total_pnl_usd for g in rep.by_combo_size) - rep.total_mtm_pnl_usd) < 1e-6
    assert abs(sum(g.total_pnl_usd for g in rep.by_direction) - rep.total_mtm_pnl_usd) < 1e-6

    # 2. Replay Last Look stays strictly within <= 14% cap (never violates 15% venue throttle)
    cfg_ll = AppConfig()
    cfg_ll.backtest.enable_last_look = True
    cfg_ll.execution.last_look_adverse_move_bps = 50.0
    snaps_ll, rfqs_ll, trades_ll = [], [], {}
    for i in range(10):
        base = t0 + i * 20_000_000_000
        snaps_ll.append(
            LegBook(
                "p1",
                best_bid=0.49,
                best_ask=0.51,
                vwap_mid_100=0.50,
                vwap_mid_250=0.50,
                microprice=0.50,
                bid_depth_100=500,
                ask_depth_100=500,
                spread=0.02,
                recv_ts_ns=base,
            )
        )
        snaps_ll.append(
            LegBook(
                "p2",
                best_bid=0.49,
                best_ask=0.51,
                vwap_mid_100=0.50,
                vwap_mid_250=0.50,
                microprice=0.50,
                bid_depth_100=500,
                ask_depth_100=500,
                spread=0.02,
                recv_ts_ns=base,
            )
        )
        snaps_ll.append(
            LegBook(
                "p1",
                best_bid=0.59,
                best_ask=0.61,
                vwap_mid_100=0.60,
                vwap_mid_250=0.60,
                microprice=0.60,
                bid_depth_100=500,
                ask_depth_100=500,
                spread=0.02,
                recv_ts_ns=base + 1_000_000_000,
            )
        )
        rfqs_ll.append(
            RFQRequest(
                f"ll-{i}",
                "u",
                f"0xc{i}",
                "9001",
                "9002",
                ("p1", "p2"),
                "BUY",
                "YES",
                "notional",
                50 * SCALE,
                (base // 1_000_000) + 500,
                base // 1_000_000,
                base + 100_000_000,
            )
        )
        trades_ll[f"ll-{i}"] = RFQTrade(
            f"ll-{i}",
            "u",
            f"0xc{i}",
            ("p1", "p2"),
            "BUY",
            "YES",
            450_000,
            100 * SCALE,
            (base // 1_000_000) + 2000,
            base + 2_000_000_000,
        )
    res_ll = ReplayEngine(cfg_ll).run(
        ReplayDataset({"p1": lm1, "p2": lm2}, snaps_ll, rfqs_ll, {}, trades_ll, [])
    )
    assert res_ll.last_look_requests == 10
    assert (res_ll.last_look_declines / res_ll.last_look_requests) <= 0.14 + 1e-9

    # 3. PaperExecutor.revise_or_cancel_if_moved must strictly enforce RiskManager caps
    cfg_p = AppConfig()
    port_p = Portfolio(50_000.0)
    corr_p = CorrelationEstimator(cfg_p.correlation, cfg_p.pricing)
    rm_p = RiskManager(cfg_p.risk, port_p, corr_p)
    qe_p = QuoteEngine(cfg_p, corr_p)
    paper = PaperExecutor(cfg_p, qe_p, rm_p, port_p)
    rfq_big = RFQRequest(
        "r-big",
        "u",
        "0xcbig",
        "9001",
        "9002",
        ("p1", "p2"),
        "BUY",
        "YES",
        "notional",
        10_000 * SCALE,
        (t0 // 1_000_000) + 400,
        t0 // 1_000_000,
        t0,
    )
    b_init = {"p1": snaps[0], "p2": snaps[1]}
    late = dataclasses.replace(rfq_big, rfq_id="late", submission_deadline_ms=t0 // 1_000_000 + 5)
    assert paper.on_rfq(late, b_init, [lm1, lm2], now_ns=t0).reason == "MISSED_DEADLINE"
    assert not port_p.pending
    paper.on_rfq(rfq_big, b_init, [lm1, lm2], now_ns=t0)
    b_rev = dict(b_init)
    b_rev["p1"] = LegBook(
        "p1",
        best_bid=0.47,
        best_ask=0.49,
        vwap_mid_100=0.48,
        vwap_mid_250=0.48,
        microprice=0.48,
        bid_depth_100=500,
        ask_depth_100=500,
        spread=0.02,
        recv_ts_ns=t0 + 100_000_000,
    )
    stage = paper.revise_or_cancel_if_moved("r-big", b_rev, now_ns=t0 + 100_000_000)
    assert stage == "REVISED"
    # A better price after the submission window cannot replace the accepted revision.
    b_late = dict(b_rev)
    b_late["p1"] = dataclasses.replace(
        b_rev["p1"], best_bid=0.44, best_ask=0.46, vwap_mid_100=0.45,
        microprice=0.45, recv_ts_ns=t0 + 500_000_000,
    )
    assert paper.revise_or_cancel_if_moved("r-big", b_late, now_ns=t0 + 500_000_000) is None
    assert len(port_p.pending) == 1
    assert port_p.pending_locked_usd <= cfg_p.risk.single_combo_max_loss_usd + 0.01
    port_p.assert_conservation()
