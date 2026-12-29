#!/usr/bin/env python3
"""Check simulated fills against captured requests, venue trades and observed outcomes."""

from __future__ import annotations

import argparse
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poly_rfq.backtest.leg_resolutions import iter_leg_resolutions

MS = 1_000_000
SCALE = 1_000_000


def _require(valid: bool, message: str) -> None:
    if not valid:
        raise ValueError(message)


def _e6(value: float) -> int:
    exact = Decimal(str(value)) * SCALE
    _require(exact.is_finite() and exact == int(exact), f"Invalid six-decimal amount {value}")
    return int(exact)


def _first_records(folder: Path, ids: pa.Array, start: int, end: int) -> dict[str, dict]:
    """Project only RFQ IDs until a row group actually contains a reported fill."""
    records = {}
    fields = ["recv_ts_ns", "direction", "side", "condition_id", "leg_position_ids_json"]
    if folder.name == "rfq_requests":
        fields += ["size_unit", "requested_value_e6", "submission_deadline_ms", "exchange_ts_ms"]
    else:
        fields += ["blended_price_e6", "size_e6", "executed_at_ms"]
    for path in sorted(folder.rglob("*.parquet")):
        with pq.ParquetFile(path) as reader:
            clock = reader.schema_arrow.names.index("recv_ts_ns")
            for i in range(reader.num_row_groups):
                stats = reader.metadata.row_group(i).column(clock).statistics
                if stats and stats.has_min_max and (stats.min > end or stats.max < start):
                    continue
                keys = reader.read_row_group(i, columns=["rfq_id"], use_threads=False)["rfq_id"]
                mask = pc.is_in(keys, value_set=ids)
                if not pc.any(mask).as_py():
                    continue
                data = reader.read_row_group(i, columns=fields, use_threads=False).filter(mask)
                for rid, row in zip(keys.filter(mask).to_pylist(), data.to_pylist(), strict=True):
                    ts = row["recv_ts_ns"]
                    if start <= ts <= end and (
                        rid not in records or ts < records[rid]["recv_ts_ns"]
                    ):
                        records[rid] = row
    return records


def _first_outcomes(root: Path, end: int) -> dict[str, tuple[int, float]]:
    """Independently reconstruct each leg's earliest observable payout across both feeds."""
    known = {}

    def record(ts, legs, values):
        for pid, value in zip(legs, values, strict=True):
            _require(0 <= value <= 1, "Invalid leg payout")
            if pid in known:
                previous, prior = known[pid]
                _require(value == prior, f"Conflicting settlements for {pid}")
                ts_seen = min(previous, ts)
            else:
                ts_seen = ts
            known[pid] = (ts_seen, value)

    for ts, event in iter_leg_resolutions(root, end_ns=end):
        record(ts, event.leg_position_ids, event.leg_outcomes)
    for path in sorted((root / "normalized" / "settlements").rglob("*.parquet")):
        with pq.ParquetFile(path) as reader:
            for row in reader.read(use_threads=False).to_pylist():
                ts = max(row["recv_ts_ns"], row["resolved_at_ms"] * MS)
                if ts <= end:
                    legs = json.loads(row["leg_position_ids_json"])
                    values = json.loads(row["leg_outcomes_json"])
                    _require(
                        legs and math.prod(values) == row["payout_yes"], "Invalid combo payout"
                    )
                    record(ts, legs, values)
    return known


def _verify_fill(
    fill: dict, req: dict, trade: dict, known: dict, guard: int = 0, enforce_deadline: bool = False
) -> int:
    legs, direction = fill["leg_ids"], fill["direction"]
    _require(direction in ("BUY", "SELL") and legs, "Invalid direction or legs")
    for row in (req, trade):
        _require(row["side"] == "YES" and row["direction"] == direction, "Direction mismatch")
        _require(row["condition_id"] == fill["condition_id"], "Condition mismatch")
        _require(sorted(json.loads(row["leg_position_ids_json"])) == sorted(legs), "Leg mismatch")

    sent, received = fill["submitted_ns"], fill["filled_ts_ns"]
    slack = req["submission_deadline_ms"] * MS - sent
    _require(req["exchange_ts_ms"] * MS <= req["recv_ts_ns"] == sent, "Request clock mismatch")
    if enforce_deadline:
        _require(slack > guard, "Missed submission deadline")
    _require(
        all(pid not in known or known[pid][0] > sent for pid in legs),
        "Quoted an already resolved leg",
    )
    _require(trade["recv_ts_ns"] == received, "Trade receipt mismatch")
    _require(sent + guard <= received < sent + 25_000 * MS, "Outside quote lifetime")
    executed = trade["executed_at_ms"]
    _require(executed == fill["executed_at_ms"], "Trade execution mismatch")
    _require((sent + guard) // MS <= executed <= received // MS, "Impossible execution chronology")

    quote, blend = _e6(fill["quote_p"]), trade["blended_price_e6"]
    _require(_e6(fill["trade_p"]) == blend and 0 < blend < SCALE, "Blended price mismatch")
    if direction == "BUY":
        _require(0 < quote <= min(blend, 909_090), "Invalid BUY quote")
        cost = SCALE - quote
    else:
        _require(max(1_000, blend) <= quote < SCALE, "Invalid SELL quote")
        cost = quote
    unit, requested = req["size_unit"], req["requested_value_e6"]
    _require(unit in ("shares", "notional"), "Bad request unit")
    limit = requested if unit == "shares" else requested * SCALE // quote
    offered, traded, filled = map(
        _e6, (fill["offered_shares"], fill["trade_shares"], fill["shares"])
    )
    _require(5 * SCALE <= offered <= limit, "Quote outside request size")
    _require(
        traded == trade["size_e6"] and 0 < filled == min(offered, traded), "Fill size mismatch"
    )
    collateral = (cost * filled + SCALE - 1) // SCALE
    _require(_e6(fill["coll"]) == collateral, "Collateral mismatch")

    done = all(pid in known for pid in legs)
    _require(fill["settled"] == done, "Settlement status mismatch")
    pnl = 0.0
    if done:
        last_leg = max(known[pid][0] for pid in legs)
        # Raw receipt is still required above for execution chronology. A delayed
        # confirmation can only settle at its journal clock, after all legs are known.
        confirmed = trade.get("journal_ns", received)
        _require(confirmed >= received, "Invalid confirmation clock")
        _require(fill["settled_ts_ns"] == max(confirmed, last_leg), "Settlement time mismatch")
        yes = math.prod(known[pid][1] for pid in legs)
        _require(fill["payout_yes"] == yes, "Settlement payout mismatch")
        pnl = ((1 - yes if direction == "BUY" else yes) * filled - collateral) / SCALE
    else:
        _require(fill["settled_ts_ns"] is None and fill["payout_yes"] is None, "Premature payout")
    _require(abs(pnl - fill["realized_pnl"]) < 1e-8, "Realized P&L mismatch")
    return slack


def verify_desk_fills(report: dict, data_dir: str | Path = "data/live") -> dict:
    """Fail on the first discrepancy. A competitive quote is still a simulated allocation."""
    root = Path(data_dir)
    start, end = report["start_ns"], report["end_ns"]
    strategies = report["strategies"]
    unique = {f["rfq_id"] for s in strategies.values() for f in s["fills"]}
    _require(unique and all(unique), "No fills or empty RFQ ID")
    if (root / "index.sqlite").is_file():
        from poly_rfq.storage.audit import evidence

        if "capture_id" in report:
            from poly_rfq.storage.journal import status

            _require(report["capture_id"] == status(root)["id"], "Capture ID mismatch")
        requests, trades, known = evidence(
            root, unique, start, end, through=report.get("through_seq")
        )
    else:
        ids = pa.array(sorted(unique))
        requests = _first_records(root / "normalized" / "rfq_requests", ids, start, end)
        trades = _first_records(root / "normalized" / "rfq_trades", ids, start, end)
        known = _first_outcomes(root, end)
    _require(requests.keys() == trades.keys() == unique, "Missing request or venue trade in window")
    counts = {}
    for name, strategy in strategies.items():
        guard = 250 * MS if name == "latency_250" else 0
        enforce_dl = guard > 0
        fills = strategy["fills"]
        seen = set()
        slacks = []
        for f in fills:
            rid = f["rfq_id"]
            _require(rid not in seen, f"{name} duplicate fill on {rid}")
            seen.add(rid)
            try:
                slacks.append(
                    _verify_fill(
                        f, requests[rid], trades[rid], known, guard, enforce_deadline=enforce_dl
                    )
                )
            except ValueError as exc:
                raise ValueError(f"{name} {rid}: {exc}") from exc
        expected = strategy.get("summary", {}).get("counts", {}).get("executed", len(fills))
        _require(len(fills) == expected, f"{name} executed count mismatch")
        counts[name] = dict(
            fills=len(fills),
            settled=sum(f["settled"] for f in fills),
            min_deadline_ms=min(slacks) / MS if slacks else None,
        )
    return dict(
        verified_fills=sum(c["fills"] for c in counts.values()),
        unique_rfqs=len(unique),
        strategies=counts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Desk replay JSON with all simulated fills")
    parser.add_argument("--data-dir", type=Path, default=Path("data/live"))
    args = parser.parse_args()
    print(
        json.dumps(verify_desk_fills(json.loads(args.report.read_text()), args.data_dir), indent=2)
    )
