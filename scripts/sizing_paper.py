#!/usr/bin/env python3
"""Independent local-only S0 sizing desks and verified archive checks."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path

BUILD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUILD))
from poly_rfq.execution.journal_runner import run
from poly_rfq.execution.s0 import S0, SIZING
from scripts.continuous_paper import location
from scripts.reconcile_journal_paper import reconcile


def paths(repo, session, profile):
    if profile not in SIZING:
        raise ValueError("Invalid sizing profile")
    data = repo / "data"
    return (
        data / "sizing-v1" / profile / session.name,
        data / "sizing-audits-v1" / profile / session.name,
    )


def follow(repo, profile):
    # The supervisor restarts after a seal. Never migrate exposure between captures.
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    session, control = location(repo)
    ledger, _ = paths(repo, session, profile)
    if not (session / "state").read_text().strip().endswith(" recording"):
        print("Waiting for an active capture")
        return
    if (ledger / "manifest.json").exists() and not (ledger / "paper.sqlite").exists():
        raise ValueError("Refusing to reset missing sizing ledger")
    manifest = json.loads((control / "manifest.json").read_bytes())
    if manifest["strategy"] != "s0-h60" or manifest["strategy_settings"] != asdict(S0.load()):
        raise ValueError("Control profile has changed")
    next_check = 0

    def halt():
        nonlocal next_check
        if time.monotonic() >= next_check:
            next_check = time.monotonic() + 10
            if shutil.disk_usage(repo / "data").free < 20 * 2**30:
                print("Pausing sizing desk to protect recorder storage", flush=True)
                return True
        return stopping

    if not halt():
        print(f"{session.name} {profile} simulated only", flush=True)
        run(session / "capture", ledger, follow=True, sizing=profile, stop=halt, batch_size=16384)


def audit(repo, profile):
    session, _ = location(repo)
    ledger, out = paths(repo, session, profile)
    result = reconcile(
        session / "capture", ledger, out, wait_s=300, rust=BUILD / "journal_audit", sizing=profile
    )
    print(json.dumps(result), flush=True)
    return int(result["status"] != "pass")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("follow", "audit"))
    parser.add_argument("profile", choices=SIZING)
    parser.add_argument("--repo", type=Path, default=BUILD)
    args = parser.parse_args()
    main = follow if args.command == "follow" else audit
    sys.exit(main(args.repo.resolve(), args.profile))
