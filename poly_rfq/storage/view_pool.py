"""Reversible decision-archive encoding. A fresh dictionary per Parquet row group.

The unit of sharing is the *entire serialized view* (not a PID or a price).
Substitute the row clock before lookup; identical views at two different RFQs
can then share bytes without backdating an observation. No parsing or rounding.
"""

from __future__ import annotations

import re

from poly_rfq.storage.journal import JournalError
from poly_rfq.storage.journal_events import MAX_PACKET

# Canonical JSON contains no literal control characters. Keep a raw escape for
# opaque packets and future layouts. Delimiters control efficiency, not correctness.
_REF = re.compile(rb"\x01([0-9]{1,8})\x02")
_VIEW = b'{"book":'
_LAST = b',"pid":"'


def pack(body: bytes, recv_ns: int, views: dict[bytes, int]) -> bytes:
    if not body.startswith(b'{"admitted":true,') or any(
        c in body for c in (b"\0", b"\1", b"\2", b"\3", b"\n")
    ):
        return b"\3" + body
    chunks = body.replace(str(recv_ns).encode(), b"\0").split(_VIEW)
    out = bytearray(chunks[0])
    for chunk in chunks[1:]:
        pid = chunk.find(_LAST)
        stop = chunk.find(b"}", pid + len(_LAST)) if pid >= 0 else -1
        if stop < 0:
            out.extend(_VIEW + chunk)
            continue
        view = chunk[: stop + 1]
        index = views.setdefault(view, len(views))
        out.extend(b"\1" + str(index).encode() + b"\2")
        out.extend(chunk[stop + 1 :])
    return bytes(out)


def unpack(body: bytes, recv_ns: int, views: list[bytes]) -> bytes:
    if body.startswith(b"\3"):
        return body[1:]
    clock = str(recv_ns).encode()
    size = len(body) + body.count(b"\0") * (len(clock) - 1)

    def expand(match):
        nonlocal size
        index = int(match[1])
        if index >= len(views):
            raise JournalError("Invalid archive view reference")
        view = views[index]
        size += len(_VIEW) + len(view) - len(match[0]) + view.count(b"\0") * (len(clock) - 1)
        if size > MAX_PACKET:
            raise JournalError("Oversized archive view expansion")
        return _VIEW + view

    if size > MAX_PACKET:
        raise JournalError("Oversized archive body")
    return _REF.sub(expand, body).replace(b"\0", clock)
