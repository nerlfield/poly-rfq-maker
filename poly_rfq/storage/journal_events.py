"""v2 feed contract. Freeze values at observation, never in the disk worker."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import Any

from poly_rfq.storage.spool import redact_payload_for_storage
from poly_rfq.types import LegBook, LegMeta, RFQRequest, RFQTrade, Settlement

VERSION = 2
MAX_PACKET = 8 * 1024 * 1024


class Kind(StrEnum):
    CONNECTION = "connection"
    GAP = "gap"
    SUBSCRIPTION = "subscription"
    META = "metadata"
    SNAPSHOT = "snapshot"
    DELTA = "delta"
    MID = "midpoint"
    REQUEST = "request"
    TRADE = "trade"
    SETTLEMENT = "settlement"
    LEG_OUTCOME = "leg_outcome"
    CLOCK = "clock"
    DUPLICATE = "duplicate"


def encode(obj: Any) -> bytes:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()


def check_int(value: int, minimum: int = 0) -> None:
    if type(value) is not int or not minimum <= value < 2**63:
        raise ValueError("Invalid clock, sequence or generation")


@dataclass(frozen=True, slots=True)
class Stamp:
    source: str
    generation: int
    counter: int
    recv_ns: int
    available_ns: int
    exchange_ms: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not 0 < len(self.source) <= 128:
            raise ValueError("Invalid feed source")
        check_int(self.generation)
        check_int(self.counter, 1)
        check_int(self.recv_ns, 1)
        check_int(self.available_ns, self.recv_ns)
        check_int(self.exchange_ms)


@dataclass(frozen=True, slots=True)
class LegView:
    """One leg or calibration sibling exactly as it was visible to the sequencer."""

    pid: str
    book: LegBook | None
    metadata: LegMeta | None
    book_version: int | None
    metadata_version: int | None
    metadata_available_ns: int | None
    jump_3m: float
    history_complete: bool
    missing_book: str = ""
    missing_metadata: str = ""
    kickoff_source: str = "unknown"
    jump_observed_ns: int | None = None

    def freeze(self, cutoff_ns: int) -> dict:
        if not self.pid or not 0 <= self.jump_3m <= 1 or type(self.history_complete) is not bool:
            raise ValueError("Invalid leg or jump coverage")
        if self.jump_observed_ns is not None:
            check_int(self.jump_observed_ns, 1)
            if self.jump_observed_ns > cutoff_ns:
                raise ValueError("Future jump history")
        for obj, version, reason in (
            (self.book, self.book_version, self.missing_book),
            (self.metadata, self.metadata_version, self.missing_metadata),
        ):
            if obj is None:
                if not reason or version is not None:
                    raise ValueError("Missing input requires a reason, not a version")
            else:
                check_int(version, 1)
                if obj.leg_position_id != self.pid or reason:
                    raise ValueError("Input version/leg mismatch")
        if self.metadata is not None:
            check_int(self.metadata_available_ns, 1)
            if self.metadata_available_ns > cutoff_ns:
                raise ValueError("Future metadata")
        elif self.metadata_available_ns is not None:
            raise ValueError("Missing metadata cannot have an observation time")
        if self.book:
            if self.book.ws_verified_ns not in (None, 0, cutoff_ns):
                raise ValueError("Invalid WS verification clock")
            check_int(self.book.recv_ts_ns, 1)
            check_int(self.book.observed_ts_ns)
            if max(self.book.recv_ts_ns, self.book.observed_ts_ns) > cutoff_ns:
                raise ValueError("Future book")
        elif self.history_complete:
            raise ValueError("Missing book cannot have uninterrupted coverage")
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Packet:
    stamp: Stamp
    kind: Kind
    body: bytes = field(repr=False)
    identity: str = ""

    def __post_init__(self) -> None:
        if (
            not isinstance(self.kind, Kind)
            or not isinstance(self.body, bytes)
            or not 0 < len(self.body) <= MAX_PACKET
        ):
            raise ValueError("Invalid event type or payload size")
        if (self.kind in (Kind.REQUEST, Kind.TRADE)) != bool(self.identity):
            raise ValueError("Requests and confirmed trades require an RFQ ID")

    @classmethod
    def observation(cls, stamp: Stamp, kind: Kind, **fields: Any) -> Packet:
        """Normalized public fields only. Never pass an auth or raw wire frame."""
        if kind in (Kind.REQUEST, Kind.TRADE, Kind.DUPLICATE, Kind.SETTLEMENT):
            raise ValueError("Use the typed factory for this event")
        if kind == Kind.GAP and not fields.get("reason"):
            raise ValueError("Gap needs a reason")
        if kind in (Kind.SNAPSHOT, Kind.DELTA, Kind.META, Kind.MID):
            if not fields.get("pid"):
                raise ValueError("Market observation needs a leg position")
            check_int(fields.get("version"), 1)
        return cls(stamp, kind, encode(redact_payload_for_storage(fields)))

    @classmethod
    def request(
        cls,
        stamp: Stamp,
        req: RFQRequest,
        *,
        admitted: bool,
        reason: str,
        policy: str,
        legs: tuple[LegView, ...] = (),
        siblings: tuple[LegView, ...] = (),
        calibration: dict | None = None,
    ) -> Packet:
        if (
            stamp.recv_ns != req.recv_ts_ns
            or type(admitted) is not bool
            or not reason
            or not policy
        ):
            raise ValueError("Require arrival time and recorded admission decision")
        if admitted and (not legs or tuple(x.pid for x in legs) != tuple(req.leg_position_ids)):
            raise ValueError("Each admitted leg must have a matching view in request order")
        if req.ws_healthy is True and not all(
            v.book and v.book.ws_verified_ns == stamp.recv_ns for v in legs
        ):
            raise ValueError("Missing per-leg WS verification")
        if not admitted and (legs or siblings or calibration is not None):
            raise ValueError("Rejected RFQs should not be priced")
        if calibration is not None:
            check_int(calibration.get("available_ns"), 1)
            if calibration["available_ns"] > stamp.recv_ns:
                raise ValueError("Future calibration")
        # Do not let cached lookups attached to the original request bypass the cutoff.
        request = asdict(
            replace(
                req,
                legs_meta=(),
                observed_jump_3m=max((x.jump_3m for x in legs), default=None),
                jump_history_complete=all(x.history_complete for x in legs) if legs else None,
            )
        )
        inputs = {
            "request": request,
            "admitted": admitted,
            "reason": reason,
            "policy": policy,
            "legs": [x.freeze(stamp.recv_ns) for x in legs],
            "siblings": [x.freeze(stamp.recv_ns) for x in siblings],
            "calibration": calibration or {},
        }
        return cls(stamp, Kind.REQUEST, encode(redact_payload_for_storage(inputs)), req.rfq_id)

    @classmethod
    def confirmation(cls, stamp: Stamp, value: RFQTrade | Settlement) -> Packet:
        if stamp.recv_ns != value.recv_ts_ns:
            raise ValueError("Wrong event clock")
        if isinstance(value, RFQTrade):
            return cls(stamp, Kind.TRADE, encode(asdict(value)), value.rfq_id)
        if not isinstance(value, Settlement):
            raise TypeError("Expected settlement or trade")
        return cls(stamp, Kind.SETTLEMENT, encode(asdict(value)))


@dataclass(frozen=True, slots=True)
class Event:
    capture_id: str
    seq: int
    stamp: Stamp
    kind: Kind
    body: bytes = field(repr=False)

    @property
    def data(self) -> dict:
        # Materialize a private copy for each caller, never a shared mutable book.
        return json.loads(self.body)

    @property
    def admitted(self) -> bool:
        return self.kind == Kind.REQUEST and self.data["admitted"] is True

    def row(self) -> dict:
        return dict(
            version=VERSION,
            capture_id=self.capture_id,
            seq=self.seq,
            kind=self.kind.value,
            **asdict(self.stamp),
            body=self.body,
        )

    def wire(self) -> bytes:
        s = self.stamp
        # Binary-safe length framing; JSON numbers round-trip to binary64 and int64.
        header = encode(
            [
                VERSION,
                self.capture_id,
                self.seq,
                self.kind.value,
                s.source,
                s.generation,
                s.counter,
                s.recv_ns,
                s.available_ns,
                s.exchange_ms,
            ]
        )
        return header + b"\n" + self.body

    @classmethod
    def from_wire(cls, wire: bytes) -> Event:
        header, body = wire.split(b"\n", 1)
        version, capture, seq, kind, *clock = json.loads(header)
        if version != VERSION:
            raise ValueError("Unexpected journal schema")
        return cls(capture, seq, Stamp(*clock), Kind(kind), body)
