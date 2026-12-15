"""Raw CLOB resolutions must close held combos before the normalized feed catches up."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from poly_rfq.backtest.leg_resolutions import iter_leg_resolutions
from poly_rfq.execution.paper_desk import StrategyTracker


def _event(ts: int, market: str, winner: str = "") -> dict:
    body = {
        "market": market,
        "assets_ids": [market + "-yes", market + "-no"],
        "winning_asset_id": winner,
        "winning_outcome": "" if winner else "Over: 0.5, Under: 0.5",
        "timestamp": "1",
    }
    return {"recv_ts_ns": ts, "msg_type": "market_resolved", "payload_json": json.dumps(body)}


def test_observation_clock_exact_assets_duplicate_and_partial_payout(tmp_path: Path):
    root = tmp_path / "raw" / "raw_messages"
    root.mkdir(parents=True)
    first = _event(10_000_000, "a", "a-yes")
    second = _event(20_000_000, "b")
    invalid_payload = {"recv_ts_ns": 8_000_000, "msg_type": "RFQ_REQUEST", "payload_json": "x"}
    pq.write_table(pa.Table.from_pylist([invalid_payload, second]), root / "01.parquet")
    pq.write_table(
        pa.Table.from_pylist([dict(first, recv_ts_ns=15_000_000), first]),
        root / "02.parquet",
        row_group_size=1,
    )
    prior = list(iter_leg_resolutions(tmp_path, end_ns=19_999_999))
    assert len(prior) == 1
    assert prior[0][0] == 10_000_000
    assert prior[0][1].leg_position_ids == ("a-yes", "a-no")
    assert prior[0][1].leg_outcomes == (1.0, 0.0)

    # A raw single-market condition must never directly settle the whole position.
    tracker = StrategyTracker("test")
    fill = {
        "fill_id": "f",
        "rfq_id": "r",
        "condition_id": "a",
        "leg_ids": ["a-yes", "b-no"],
        "match_keys": ["m1", "m2"],
        "filled_ts_ns": 5_000_000,
        "direction": "BUY",
        "shares": 100,
        "coll": 40,
    }
    tracker.load_checkpoint({"all_fills": [fill], "cash": 49_960.0})
    all_events = list(iter_leg_resolutions(tmp_path, end_ns=20_000_000))
    assert all_events[:1] == prior
    assert len(all_events) == 2
    known = {}
    for ts, event in all_events:
        assert event.recv_ts_ns == ts
        known.update(zip(event.leg_position_ids, event.leg_outcomes, strict=True))
        tracker.on_settlement(event, leg_resolutions=known, now_ns=ts)
        assert tracker.cash + tracker.exec_locked == tracker.initial_cash + tracker.realized_pnl
    assert tracker.settled_fills[0].settled_ts_ns == 20_000_000
    assert tracker.settled_fills[0].payout_yes == 0.5
    assert tracker.realized_pnl == 10


def test_later_conflict_does_not_change_prior_observation(tmp_path: Path):
    root = tmp_path / "raw" / "raw_messages"
    root.mkdir(parents=True)
    rows = [_event(10, "a", "a-no"), _event(11, "a", "a-yes")]
    pq.write_table(pa.Table.from_pylist(rows), root / "one.parquet")
    assert len(list(iter_leg_resolutions(tmp_path, end_ns=10))) == 1
    with pytest.raises(ValueError, match="Conflicting CLOB settlements"):
        list(iter_leg_resolutions(tmp_path))


def test_legacy_clob_tokens_require_two_prior_positions_and_a_unique_winner(tmp_path: Path):
    raw = tmp_path / "raw" / "raw_messages"
    meta = tmp_path / "normalized" / "leg_metadata"
    raw.mkdir(parents=True)
    meta.mkdir(parents=True)
    rows, positions = [], []
    for market, second_label, observed_at in (
        ("valid", "Away", 1),
        ("ambiguous", "Home", 1),
        ("future", "Away", 11),
    ):
        row = _event(10, market, market + "-no")
        body = json.loads(row["payload_json"])
        body["winning_outcome"] = "Home"
        row["payload_json"] = json.dumps(body)
        rows.append(row)
        for suffix, side, clock in (("1", "Home", 1), ("2", second_label, observed_at)):
            positions.append(
                {
                    "leg_condition_id": market,
                    "leg_position_id": market + suffix,
                    "outcome_side": side,
                    "recv_ts_ns": clock,
                }
            )
    pq.write_table(pa.Table.from_pylist(rows), raw / "one.parquet")
    pq.write_table(pa.Table.from_pylist(positions), meta / "one.parquet")
    early = list(iter_leg_resolutions(tmp_path, end_ns=10))
    assert len(early) == 3
    assert early == list(iter_leg_resolutions(tmp_path))
    assert early[0][1].leg_position_ids == ("valid1", "valid2")
    assert early[0][1].leg_outcomes == (1.0, 0.0)
    assert early[1][1].leg_position_ids == ("ambiguous-yes", "ambiguous-no")
    assert early[2][1].leg_position_ids == ("future-yes", "future-no")
