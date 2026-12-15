"""Clock raw CLOB leg outcomes independently of normalized combo settlements."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

from poly_rfq.feeds.catalog import extract_clob_resolution
from poly_rfq.fixed_point import multiplicative_settlement
from poly_rfq.types import Settlement


def _file_min_recv_ns(reader: pq.ParquetFile) -> int | None:
    if "recv_ts_ns" not in reader.schema_arrow.names or reader.num_row_groups == 0:
        return None
    col = reader.schema_arrow.names.index("recv_ts_ns")
    mins: list[int] = []
    for i in range(reader.num_row_groups):
        stats = reader.metadata.row_group(i).column(col).statistics
        if stats is None or not stats.has_min_max:
            return None
        mins.append(int(stats.min))
    return min(mins) if mins else None


def _skip_date_dir(path: Path, max_date_str: str | None) -> bool:
    if max_date_str is None:
        return False
    name = path.parent.name
    return name.startswith("date=") and name[5:] > max_date_str


def _position_labels(root: Path, end_ns: int | None) -> dict[str, dict[str, tuple[int, str]]]:
    """Store the first observed identity for each labeled Exchange position."""
    labels: dict[str, dict[str, tuple[int, str]]] = defaultdict(dict)
    columns = ["leg_condition_id", "leg_position_id", "outcome_side", "recv_ts_ns"]
    max_date = (
        (datetime.fromtimestamp(end_ns / 1e9, tz=UTC) + timedelta(days=1)).strftime("%Y-%m-%d")
        if end_ns is not None
        else None
    )
    for path in sorted((root / "normalized" / "leg_metadata").rglob("*.parquet")):
        if _skip_date_dir(path, max_date):
            continue
        with pq.ParquetFile(path) as reader:
            if end_ns is not None:
                min_ts = _file_min_recv_ns(reader)
                if min_ts is not None and min_ts > end_ns:
                    continue
            for batch in reader.iter_batches(columns=columns, use_threads=False):
                for row in batch.to_pylist():
                    ts, label = row["recv_ts_ns"], row["outcome_side"]
                    cid, pid = row["leg_condition_id"], row["leg_position_id"]
                    if not ts or not cid or not pid or not label or (end_ns is not None and ts > end_ns):
                        continue
                    previous = labels[cid].get(pid)
                    if previous is None or ts < previous[0]:
                        labels[cid][pid] = (ts, label)
    return labels


def iter_leg_resolutions(
    data_dir: str | Path, *, end_ns: int | None = None
) -> Iterator[tuple[int, Settlement]]:
    """Yield individual market outcomes at first receipt, with an inclusive cutoff.

    For legacy CLOB tokens, require a matching condition and an unambiguous
    outcome label observed by this point. The synthetic condition cannot match a combo.
    """
    root = Path(data_dir) / "raw" / "raw_messages"
    if not root.is_dir():
        return
    labels = _position_labels(Path(data_dir), end_ns)
    max_date = (
        (datetime.fromtimestamp(end_ns / 1e9, tz=UTC) + timedelta(days=1)).strftime("%Y-%m-%d")
        if end_ns is not None
        else None
    )
    events: list[tuple[int, Settlement]] = []
    for path in sorted(root.rglob("*.parquet")):
        if _skip_date_dir(path, max_date):
            continue
        with pq.ParquetFile(path) as reader:
            if end_ns is not None:
                min_ts = _file_min_recv_ns(reader)
                if min_ts is not None and min_ts > end_ns:
                    continue
            clock = reader.schema_arrow.names.index("recv_ts_ns")
            for i in range(reader.num_row_groups):
                stats = reader.metadata.row_group(i).column(clock).statistics
                if end_ns is not None and stats and stats.has_min_max and stats.min > end_ns:
                    continue
                # The raw stream is mostly RFQ bodies. Only decompress payloads
                # for groups containing at least one resolution.
                keys = reader.read_row_group(i, columns=["msg_type", "recv_ts_ns"], use_threads=False)
                mask = pc.equal(keys["msg_type"], "market_resolved")
                if end_ns is not None:
                    mask = pc.and_(mask, pc.less_equal(keys["recv_ts_ns"], end_ns))
                if not pc.any(mask).as_py():
                    continue
                rows = reader.read_row_group(
                    i, columns=["recv_ts_ns", "payload_json"], use_threads=False
                ).filter(mask)
                for row in rows.to_pylist():
                    ts = row["recv_ts_ns"]
                    event = json.loads(row["payload_json"])
                    observed = extract_clob_resolution(event)
                    if not observed:
                        continue
                    cid = event.get("market") or event.get("condition_id")
                    positions = {
                        pid: side
                        for pid, (received, side) in labels.get(cid, {}).items()
                        if received <= ts
                    }
                    if len(positions) == 2 and positions.keys().isdisjoint(observed):
                        winner = event.get("winning_outcome")
                        if all(v == 0.5 for v in observed.values()):
                            observed = dict.fromkeys(positions, 0.5)
                        elif list(positions.values()).count(winner) == 1:
                            observed = {pid: float(side == winner) for pid, side in positions.items()}
                    outcomes = tuple(observed.values())
                    yes, no, mode = multiplicative_settlement(outcomes)
                    st = Settlement(
                        condition_id=f"leg:{cid or next(iter(observed))}",
                        leg_position_ids=tuple(observed),
                        leg_outcomes=outcomes,
                        payout_yes=yes,
                        payout_no=no,
                        settlement_mode=mode,
                        resolved_at_ms=ts // 1_000_000,
                        recv_ts_ns=ts,
                    )
                    events.append((ts, st))
    seen: dict[str, float] = {}
    for ts, st in sorted(events, key=lambda item: item[0]):
        fresh = False
        for lid, value in zip(st.leg_position_ids, st.leg_outcomes, strict=True):
            fresh |= lid not in seen
            if seen.setdefault(lid, value) != value:
                raise ValueError(f"Conflicting CLOB settlements for {lid}")
        if fresh:
            yield ts, st
