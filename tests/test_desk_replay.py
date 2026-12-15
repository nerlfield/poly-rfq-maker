"""Regression checks for the paper desk's recorded-request replay."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from poly_rfq.backtest.desk_replay import DeskEvent, iter_desk_events, replay_desk
from poly_rfq.execution.paper_desk import StrategyTracker
from poly_rfq.storage.schemas import TABLE_SCHEMAS
from poly_rfq.types import LegBook, LegMeta, RFQRequest, RFQTrade, Settlement

MS = 1_000_000
T = 1_800_000_000_000_000_000
LEGS = ("a", "b")


def _request(rid="r1", ts=T):
    return RFQRequest(
        rid,
        "requester",
        "combo",
        "yes",
        "no",
        LEGS,
        "BUY",
        requested_value_e6=20_000_000,
        submission_deadline_ms=ts // MS + 300,
        recv_ts_ns=ts,
    )


def _trade():
    ts = T + 11_000 * MS
    return RFQTrade(
        "r1",
        "requester",
        "combo",
        LEGS,
        "BUY",
        "YES",
        800_000,
        2_000_000,
        executed_at_ms=ts // MS - 100,
        recv_ts_ns=ts,
    )


def _book(pid, value=0.5, ts=T):
    return LegBook(
        pid,
        best_bid=value - 0.01,
        best_ask=value + 0.01,
        spread=0.02,
        bid_depth_100=200,
        ask_depth_100=200,
        vwap_mid_100=value,
        recv_ts_ns=ts,
    )


def _start() -> list[DeskEvent]:
    return [(T - MS, LegMeta(pid, "condition-" + pid, event_id="event-" + pid)) for pid in LEGS] + [
        (T, _book(pid)) for pid in LEGS
    ]


def _settlement():
    ts = T + 60_000 * MS
    return Settlement(
        "combo",
        LEGS,
        (1.0, 0.5),
        0.5,
        0.5,
        "PARTIAL_50_50",
        resolved_at_ms=ts // MS - 10_000,
        recv_ts_ns=ts,
    )


def _write(root: Path, table: str, rows: list[dict]) -> None:
    part = root / "normalized" / table / "date=2026-12-10" / "part_0010_test.parquet"
    part.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS[table]), part)


def test_recorded_clocks_and_metadata_as_of_each_request(tmp_path):
    requests = [_request(), _request("r2", T + 100 * MS), _request("r3", T + 200 * MS)]
    _write(
        tmp_path,
        "rfq_requests",
        [
            dict(asdict(r), leg_position_ids_json=json.dumps(LEGS), write_ts_ns=r.recv_ts_ns + MS)
            for r in reversed(requests)
        ],
    )
    # Metadata in keep-last Parquet parts can be out of receive order.
    metas = [(T + 150 * MS, LegMeta("a", is_live=True)), *_start()[:2]]
    _write(
        tmp_path,
        "leg_metadata",
        [dict(asdict(meta), recv_ts_ns=ts, tags_json="[]") for ts, meta in metas],
    )
    _write(
        tmp_path,
        "leg_snapshots",
        [
            dict(asdict(_book("a")), write_ts_ns=T, trigger="rfq_arrival"),
            # A trade-triggered book with an old underlying CLOB timestamp is unavailable to r1.
            dict(asdict(_book("b", ts=T - MS)), write_ts_ns=T + 50 * MS, trigger="rfq_trade"),
        ],
    )
    _write(
        tmp_path,
        "rfq_trades",
        [dict(asdict(replace(_trade(), rfq_id="r2")), leg_position_ids_json=json.dumps(LEGS))],
    )
    st = _settlement()
    _write(
        tmp_path,
        "settlements",
        [dict(asdict(st), leg_position_ids_json=json.dumps(LEGS), leg_outcomes_json="[1, 0.5]")],
    )

    events = list(iter_desk_events(tmp_path, end_ns=st.recv_ts_ns - 1))
    seen = []
    desk = replay_desk(events, on_decision=lambda r, d: seen.append((r.rfq_id, d["reason"])))
    assert seen == [
        ("r1", "MISSING_LEG_BOOK"),
        ("r2", "QUOTED"),
        ("r3", "LIVE_IN_PLAY_TOXICITY"),
    ]
    assert len(desk.open_fills) == 1
    assert desk.open_fills[0].rfq_id == "r2"
    assert desk.open_fills[0].filled_ts_ns == _trade().recv_ts_ns
    assert desk.cash + desk.exec_locked == pytest.approx(desk.initial_cash)
    full = replay_desk(iter_desk_events(tmp_path))
    assert full.settled_fills[0].settled_ts_ns == st.recv_ts_ns
    assert full.cash == pytest.approx(full.initial_cash + full.realized_pnl)


def test_future_tamper_does_not_change_pending_quotes_or_pre_cut_inventory():
    trade = _trade()
    st = _settlement()
    cut = T + 12_000 * MS
    prefix = _start() + [
        (T, _request()),
        (trade.recv_ts_ns, trade),
        (trade.recv_ts_ns, trade),  # repeated confirmation
        (cut, _request("r2", cut)),
    ]

    def run(tamper):
        desk = StrategyTracker("test")
        observed = []

        def observe(r, d):
            if r.recv_ts_ns <= cut:
                observed.append(
                    (
                        r.rfq_id,
                        d["reason"],
                        d["_phys"].corr_matrix.tobytes(),
                        [asdict(q) for q in desk.pending.values()],
                        [asdict(f) for f in desk.all_fills],
                        desk.cash,
                        desk.pend_coll,
                        desk.exec_locked,
                    )
                )

        future = [
            (cut + MS, LegMeta("a", "condition-a", event_id="event-a", is_live=tamper)),
            (cut + MS, _book("a", 0.9 if tamper else 0.5, cut + MS)),
            (cut + 2 * MS, _request("changed" if tamper else "r3", cut + 2 * MS)),
            (
                cut + 100 * MS,
                replace(
                    trade,
                    rfq_id="r2",
                    recv_ts_ns=cut + 100 * MS,
                    executed_at_ms=cut // MS + 90,
                    size_e6=1_000_000 if tamper else 3_000_000,
                    blended_price_e6=5_000 if tamper else 800_000,
                ),
            ),
            (
                st.recv_ts_ns,
                replace(st, leg_outcomes=(1.0, 1.0), payout_yes=1, payout_no=0) if tamper else st,
            ),
        ]
        replay_desk(prefix + future, tracker=desk, on_decision=observe)
        return observed, desk

    clean, baseline = run(False)
    changed, altered = run(True)
    assert clean == changed
    assert len(clean) == 2 and len(clean[1][4]) == 1
    assert len(baseline.settled_fills) == 2 and len(altered.settled_fills) == 1
    assert altered.realized_pnl != baseline.realized_pnl


def test_quote_uses_request_budget_before_any_trade_and_deduplicates_requests():
    req = _request()
    events = _start() + [(T, req), (T, req)]
    desk = replay_desk(events)
    assert desk.counts["received"] == 1
    quote = next(iter(desk.pending.values()))
    assert quote.created_ts_ns == req.recv_ts_ns
    assert quote.fair_p == pytest.approx(0.25)
    assert quote.shares * quote.quote_p == pytest.approx(20, abs=1e-6)
    trade = _trade()
    filled = replay_desk(events + [(trade.recv_ts_ns, trade)])
    assert filled.open_fills[0].shares == 2
    assert filled.open_fills[0].quote_p == quote.quote_p
    assert filled.cash + filled.exec_locked == pytest.approx(filled.initial_cash)
    # Untraded requests must still reserve pending collateral.
    assert desk.pend_coll > 0
    timed_out = replay_desk(events + [(T + 30_000 * MS, _book("b"))])
    assert not timed_out.pending and timed_out.pend_coll == 0


def test_replay_checks_submission_window_and_all_prior_jumps():
    req = replace(_request(), submission_deadline_ms=T // MS + 25)
    # Default location-agnostic replay does NOT reject on artificial Tokyo deadline slack
    assert replay_desk(_start() + [(T, req)]).rejects == {}
    # Opt-in deadline enforcement still rejects insufficient slack cleanly
    strict = StrategyTracker("strict", latency_guard_ms=50.0, enforce_deadline=True)
    assert replay_desk(_start() + [(T, req)], tracker=strict).rejects == {"MISSED_DEADLINE": 1}
    events = [(T - 170_000 * MS, _book("a", 0.57, T - 170_000 * MS))]
    events.extend(_start() + [(T, _request())])
    # Default replay disables jump guard; opt-in 4c/3m jump guard rejects cleanly
    assert replay_desk(events).rejects == {}
    jump_trk = StrategyTracker("with_jump", max_trailing_jump=0.04)
    assert replay_desk(events, tracker=jump_trk).rejects == {"FAST_JUMP_TOXICITY": 1}
    with pytest.raises(ValueError, match="order"):
        replay_desk(list(reversed(events)))


def test_iter_desk_events_handles_cross_bucket_timestamps(tmp_path):
    # Bucket 0005 contains a trade snapshot whose write_ts_ns crosses into bucket 0010.
    p1 = tmp_path / "normalized" / "leg_snapshots" / "date=2026-12-10" / "part_0005_test.parquet"
    p1.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(
            [dict(asdict(_book("a", ts=T)), write_ts_ns=T + 400_000 * MS, trigger="rfq_trade")],
            schema=TABLE_SCHEMAS["leg_snapshots"],
        ),
        p1,
    )
    p2 = tmp_path / "normalized" / "rfq_requests" / "date=2026-12-10" / "part_0010_test.parquet"
    p2.parent.mkdir(parents=True, exist_ok=True)
    r = _request(ts=T + 300_000 * MS)
    pq.write_table(
        pa.Table.from_pylist(
            [dict(asdict(r), leg_position_ids_json=json.dumps(LEGS), write_ts_ns=r.recv_ts_ns)],
            schema=TABLE_SCHEMAS["rfq_requests"],
        ),
        p2,
    )
    ts_list = [ts for ts, _ in iter_desk_events(tmp_path)]
    assert ts_list == sorted(ts_list)
    assert ts_list == [T + 300_000 * MS, T + 400_000 * MS]


def test_naive_does_not_inherit_m7_contradiction_from_precomputed_phys():
    # Two mutually exclusive legs (same neg_risk_market_id, both positive)
    m1 = LegMeta("a", "c1", outcome_side="Yes", event_id="e1", neg_risk_market_id="nr1", direction_sign=1)
    m2 = LegMeta("b", "c2", outcome_side="Yes", event_id="e1", neg_risk_market_id="nr1", direction_sign=1)
    events = [(T - MS, m1), (T - MS, m2), (T, _book("a")), (T, _book("b")), (T, _request())]
    m7 = StrategyTracker("m7", mode="m7", is_primary=True)
    naive = StrategyTracker("naive", mode="naive", reject_unmodeled_se=False)
    replay_desk(events, tracker=m7, shadows=(naive,))
    assert m7.rejects == {"CONTRADICTORY_LEGS": 1}
    assert naive.rejects == {}
    assert naive.counts["quoted"] == 1


def test_terminal_book_cannot_reopen_resolved_market():
    st = _settlement()
    ts = st.recv_ts_ns
    replay = replay_desk(_start() + [(ts, st), (ts, _book("a", ts=ts)), (ts, _request(ts=ts))])
    assert replay.rejects == {"MISSING_LEG_BOOK": 1}
    assert not replay.pending


def test_shocks_use_independent_trackers_and_conserve_cash():
    events = [
        (
            T - MS,
            LegMeta(
                pid,
                "condition-" + pid,
                outcome_side="FaZe",
                event_id="same",
                category="sports",
                subtype="moneyline",
                tags=("esports",),
                title="Counter-Strike: FaZe vs NaVi (BO3)"
                + (" - Map 1 Winner" if pid == "a" else ""),
                slug="cs2-faze-navi-2026-12-10-" + ("map1" if pid == "a" else "match"),
                end_ts_ms=(T // MS) + 3_600_000,
            ),
        )
        for pid in LEGS
    ]
    trade, st = _trade(), _settlement()
    events.extend(_start()[2:] + [(T, _request()), (trade.recv_ts_ns, trade), (st.recv_ts_ns, st)])
    low, high = [StrategyTracker(str(delta), corr_shock=delta) for delta in (-0.15, 0.15)]
    default = replay_desk(events, shadows=(low, high))
    assert low.all_fills[0].fair_p < default.all_fills[0].fair_p < high.all_fills[0].fair_p
    for desk in (low, default, high):
        assert not desk.open_fills and not desk.pending
        assert desk.exec_locked == 0
        assert desk.cash == pytest.approx(desk.initial_cash + desk.realized_pnl, abs=1e-6)
        assert desk.realized_pnl == pytest.approx(1.0 - desk.all_fills[0].coll)
