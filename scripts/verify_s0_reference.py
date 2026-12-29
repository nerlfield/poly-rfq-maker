"""Check a full legacy S0 ledger against the pre-infrastructure reference (no replay)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

# Only aggregate counts and fingerprints belong in the repository, not the tape.
REFERENCE = {
    "start_ns": 1796829271979827329,
    "end_ns": 1797275699999999999,
    "initial_cash": 50_000,
    "settings": {
        "jump_window_s": 180,
        "jump_threshold": 0.04,
        "quote_ttl_s": 25,
        "expiry_buffer_s": 1800,
        "book_age_s": 15,
        "calibration_bucket_s": 120,
    },
    "received": 40_910_368,
    "quoted": 820_940,
    "executed": 150,
    "settled": 99,
    "realized_usd": 1873.36,
    "prefix_cut_ns": 1797052485989913664,
    "prefix_requests": 20_924_228,
    "prefix_digest": "a988be2c67ae32d5a391e099dd9e8fefde3c852960930e44b45ea2644cb6520e",
    "ordered_fills": "91ba6d5d9d000c24796c98a45b984860f7c5b5a561337d683e4d62e9295968b8",
}


def fingerprint(ledger: dict) -> dict:
    s0 = ledger["strategies"]["s0"]
    counts = s0["summary"]["counts"]
    fills = s0["fills"]
    prefix = ledger["verification"]["prefixes"][0]
    if not abs(s0["cash_error_usd"]) <= 1e-6:
        raise ValueError("S0 cash conservation failed")
    if len(fills) != counts["executed"] or len({f["rfq_id"] for f in fills}) != len(fills):
        raise ValueError("Missing or duplicate S0 fills")
    settled = [f for f in fills if f["settled"]]
    realized = math.fsum(f["realized_pnl"] for f in settled)
    if (
        len(settled) != s0["summary"]["settled_fills"]
        or round(realized, 2) != s0["summary"]["realized_pnl_usd"]
    ):
        raise ValueError("S0 settlement totals disagree")
    raw = json.dumps(fills, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {
        **{k: ledger[k] for k in ("start_ns", "end_ns", "initial_cash", "settings")},
        **{k: counts[k] for k in ("received", "quoted", "executed")},
        "settled": len(settled),
        "realized_usd": round(realized, 2),
        "prefix_cut_ns": prefix["cut_ns"],
        "prefix_requests": prefix["requests"],
        "prefix_digest": prefix["digest"],
        "ordered_fills": hashlib.sha256(raw).hexdigest(),
    }


def verify(ledger: dict) -> None:
    actual = fingerprint(ledger)
    mismatches = [k for k, expected in REFERENCE.items() if actual[k] != expected]
    if mismatches:
        raise ValueError("S0 reference mismatch: " + ", ".join(mismatches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    data = json.loads(parser.parse_args().ledger.read_text())
    verify(data)
    print("S0 reference matched (stored ledger only).")
    if not data.get("published_control_matched"):
        print(
            "Separate published M7 control NOT verified; the historical digest gate still applies."
        )
