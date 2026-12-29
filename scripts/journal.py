#!/usr/bin/env python3
"""Inspect and maintain one local v2 capture. No credentials, sockets or live desk."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poly_rfq.storage.journal import read, recover, status
from poly_rfq.storage.journal_archive import archive_closed, retire


def verify(root: Path, *, archive: bool = False, through: int | None = None) -> dict:
    digest = hashlib.sha256()
    count = 0
    for event in read(root, archive=archive, through=through):
        raw = event.wire()
        digest.update(len(raw).to_bytes(4, "big"))
        digest.update(raw)
        count += 1
    return dict(events=count, sha256=digest.hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser(
        "status", help="Show status (including damage), high watermark and consumer offsets"
    )
    check = sub.add_parser("verify", help="Verify committed sequence, checksums and count")
    check.add_argument(
        "--archive",
        action="store_true",
        help="Read back the Parquet copy instead of local segments",
    )
    check.add_argument("--through", type=int, help="Last sequence to verify, inclusive")
    sub.add_parser("archive", help="Publish and verify closed segments only")
    sub.add_parser("recover", help="Offline only: discard uncommitted tails, mark unknown gaps")
    prune = sub.add_parser(
        "retire", help="Remove a verified archived segment after all consumer acknowledgements"
    )
    prune.add_argument("first", type=int, help="First sequence of the segment")
    args = parser.parse_args()
    root = args.capture
    if args.cmd == "verify":
        result = verify(root, archive=args.archive, through=args.through)
    elif args.cmd == "recover":
        result = recover(root)
    elif args.cmd == "archive":
        result = {"archived_segments": archive_closed(root)}
    elif args.cmd == "retire":
        retire(root, args.first)
        result = {"retired": args.first}
    else:
        result = status(root, audit=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
