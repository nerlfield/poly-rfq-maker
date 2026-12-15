"""Small recorded-feed fixtures for the independent report audit."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.verify_desk_fills import verify_desk_fills

MS = 1_000_000


def _sample(root, *, deadline=1251, direction="BUY"):
    def save(folder, *rows):
        path = root / folder
        path.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), path / "test.parquet", row_group_size=1)

    common = dict(
        rfq_id="a",
        condition_id="c",
        side="YES",
        direction=direction,
        leg_position_ids_json='["one", "two"]',
    )
    request = dict(
        common,
        recv_ts_ns=1000 * MS,
        exchange_ts_ms=900,
        submission_deadline_ms=deadline,
        size_unit="notional" if direction == "BUY" else "shares",
        requested_value_e6=4_000_000 if direction == "BUY" else 10_000_000,
    )
    save("normalized/rfq_requests", dict(request, rfq_id="b"), request)
    trade = dict(
        common,
        recv_ts_ns=1600 * MS,
        executed_at_ms=1500,
        blended_price_e6=400_000,
        size_e6=7_000_000,
    )
    save("normalized/rfq_trades", trade)
    save(
        "raw/raw_messages",
        dict(
            recv_ts_ns=1800 * MS,
            msg_type="market_resolved",
            payload_json=json.dumps(
                dict(market="m", assets_ids=["one", "other"], winning_asset_id="one")
            ),
        ),
    )
    other_combo = dict(
        recv_ts_ns=1900 * MS,
        resolved_at_ms=2000,
        leg_outcomes_json="[0.5, 0.0]",
        leg_position_ids_json='["two", "three"]',
        payout_yes=0.0,
    )
    save(
        "normalized/settlements",
        other_combo,
        dict(other_combo, resolved_at_ms=2001, leg_outcomes_json="[1.0, 0.0]"),
    )
    fill = dict(
        rfq_id="a",
        condition_id="c",
        direction=direction,
        leg_ids=["one", "two"],
        submitted_ns=1000 * MS,
        filled_ts_ns=1600 * MS,
        executed_at_ms=1500,
        quote_p=0.4,
        trade_p=0.4,
        shares=7,
        offered_shares=10,
        trade_shares=7,
        settled=True,
        settled_ts_ns=2000 * MS,
        payout_yes=0.5,
        coll=4.2 if direction == "BUY" else 2.8,
        realized_pnl=-0.7 if direction == "BUY" else 0.7,
    )
    return dict(
        start_ns=1000 * MS,
        end_ns=2000 * MS,
        strategies={"m7": {"fills": [fill]}, "latency_250": {"fills": [fill.copy()]}},
    )


@pytest.mark.parametrize("direction", ["BUY", "SELL"])
def test_independent_blend_partial_size_and_settlement(tmp_path, direction):
    report = _sample(tmp_path, direction=direction)
    result = verify_desk_fills(report, tmp_path)
    assert result["verified_fills"] == 2 and result["unique_rfqs"] == 1
    assert result["strategies"]["m7"]["min_deadline_ms"] == 251
    report["end_ns"] -= 1
    with pytest.raises(ValueError, match="Settlement status"):
        verify_desk_fills(report, tmp_path)
    for strategy in report["strategies"].values():
        strategy["fills"][0].update(
            settled=False, settled_ts_ns=None, payout_yes=None, realized_pnl=0
        )
    assert verify_desk_fills(report, tmp_path)["strategies"]["m7"]["settled"] == 0


def test_strict_latency_and_identity(tmp_path):
    report = _sample(tmp_path, deadline=1250)
    with pytest.raises(ValueError, match="latency_250.*deadline"):
        verify_desk_fills(report, tmp_path)
    del report["strategies"]["latency_250"]
    fill = report["strategies"]["m7"]["fills"][0]
    for field, value, message in [
        ("rfq_id", "b", "Missing request or venue trade"),
        ("condition_id", "wrong", "Condition"),
        ("leg_ids", ["different"], "Leg"),
        ("direction", "SELL", "Direction"),
        ("submitted_ns", 1000 * MS + 1, "clock"),
        ("executed_at_ms", 1499, "execution"),
        ("offered_shares", 10.000001, "request size"),
        ("shares", 7.000001, "Fill size"),
        ("quote_p", 0.400001, "BUY quote"),
        ("trade_p", 0.400001, "Blended price"),
        ("settled_ts_ns", 1900 * MS, "Settlement time"),
        ("payout_yes", 1.0, "Settlement payout"),
        ("realized_pnl", 1.0, "Realized P&L"),
    ]:
        original, fill[field] = fill[field], value
        with pytest.raises(ValueError, match=message):
            verify_desk_fills(report, tmp_path)
        fill[field] = original
