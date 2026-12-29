"""Feed only archived observations to a separate Rust process and compare its answers."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from poly_rfq.backtest.paper_audit import Divergence, require
from poly_rfq.storage.journal_events import Kind

BRIDGE = Path(__file__).resolve().parents[2] / "scripts/physics_bridge.py"


def check_decision(seq, phase, row, result):
    d = row.get("decision")
    if d is None:
        fields = dict(seq=seq, rfq_id=row["rfq_id"], kind="trade", filled=row["fill"] is not None)
    else:
        fields = dict(
            seq=seq,
            rfq_id=d["rfq_id"],
            reason=d["reason"],
            fair_p=d["fair_p"],
            price_e6=d.get("price_e6", 0),
            size_e6=d.get("size_e6", 0),
        )
    for (name, expected), actual in zip(fields.items(), result, strict=True):
        if name == "fair_p":
            # Two paper rejection paths persist a five-decimal value; accepted quotes are full precision.
            if fields["reason"] in ("UNMODELED_SAME_GAME", "OUT_OF_PRICE_BOUNDS"):
                actual = round(actual, 5)
            if math.isclose(expected, actual, rel_tol=0, abs_tol=1e-12):
                continue
        if expected != actual:
            raise Divergence(seq, phase, "rust." + name, expected, actual, fields["rfq_id"])


def check_state(paper, state):
    """Check balances, reservations, exposure maps, individual fills and payouts."""

    def check(name, expected, actual, atol=0):
        if expected == actual:
            return
        if (
            atol
            and expected is not None
            and actual is not None
            and math.isclose(expected, actual, abs_tol=atol, rel_tol=0)
        ):
            return
        raise Divergence(paper.seq, "checkpoint", "rust." + name, expected, actual)

    check("seq", paper.seq, state["seq"])
    check("clock", paper.now, state["now"])
    check("resolved", paper.outcomes, state["resolved"])
    py = paper.desk
    rs = state["desk"]
    check("profile", py.name, rs["spec"]["key"])
    check("single_cap", py.max_single_coll, rs["spec"]["max_single_coll"])
    check("parlay_cap", getattr(py, "max_parlay_coll", None), rs["spec"].get("max_parlay_coll"))
    for name in ("received", "quoted", "rejected", "expired", "executed"):
        check(name, py.counts[name], rs["c_" + name])
    check("uncertain_expired", py.counts.get("uncertain_expired", 0), rs["uncertain_expired"])
    check("rejects", dict(py.rejects), rs["rejects"])
    check("exec_locked", py.exec_locked, rs["exec_locked_cache"], 1e-6)
    for name in ("cash", "pend_coll", "realized_pnl"):
        check(name, getattr(py, name), rs[name], 1e-6)
    for name in ("leg_exp", "leg_gross", "mk_exp", "pend_leg", "pend_leg_gross", "pend_mk"):
        expected = getattr(py, name)
        for k in expected.keys() | rs[name].keys():
            check(name + "." + k, expected.get(k, 0), rs[name].get(k, 0), 1e-6)
    check("pending", list(py.pending), list(rs["pending"]))
    for key, q in py.pending.items():
        for field in (
            "rfq_id",
            "quote_id",
            "quote_p",
            "shares",
            "coll",
            "expires_ts_ns",
            "confirmation_uncertain",
        ):
            check(key + "." + field, getattr(q, field), rs["pending"][key][field])
    fills = py.as_result()["fills"]
    check("fills", len(fills), len(rs["all_fills"]))
    for f, other in zip(fills, rs["all_fills"], strict=True):
        for field in (
            "rfq_id",
            "quote_id",
            "fill_id",
            "direction",
            "condition_id",
            "leg_ids",
            "quote_p",
            "trade_p",
            "shares",
            "coll",
            "filled_ts_ns",
            "executed_at_ms",
            "settled",
            "payout_yes",
            "settled_ts_ns",
            "realized_pnl",
        ):
            check(
                f["rfq_id"] + "." + field,
                f[field],
                other[field],
                1e-6 if field == "realized_pnl" else 0,
            )
    check(
        "open_fill_ids",
        [f.fill_id for f in py.open_fills],
        [rs["all_fills"][i]["fill_id"] for i in rs["open_indices"]],
    )


class RustCheck:
    def __init__(self, child, identity, prior):
        self.child = child
        self.identity = identity
        self.frames = []
        self.expected = []
        self.size = 0
        self.decisions = self.trades = 0
        child.stdin.write((prior or "null").encode() + b"\n")

    def observe(self, event, phase, row):
        # The binary sees no quotes, fills or strategy state from the paper desk.
        # Non-trading events still move the expiry and deferred-settlement clocks.
        kind = event.kind
        body = (
            event.body
            if kind in (Kind.REQUEST, Kind.TRADE, Kind.GAP, Kind.LEG_OUTCOME, Kind.SETTLEMENT)
            else b"null"
        )
        self.seq = event.seq
        frame = b'[%d,%d,"%s",%s]' % (event.seq, event.stamp.recv_ns, kind.value.encode(), body)
        self.frames.append(frame)
        self.size += len(frame)
        if row and ("decision" in row or "fill" in row):
            self.expected.append((event.seq, phase, row))
            self.decisions += int("decision" in row)
            self.trades += int("fill" in row)
        if len(self.frames) >= 512 or self.size >= 2**20:
            self.flush()

    def flush(self):
        if not self.frames:
            return
        self.child.stdin.write(b"[" + b",".join(self.frames) + b"]\n")
        self.child.stdin.flush()
        reply = self.child.stdout.readline()
        require(reply, f"Rust process exited before sequence {self.seq}")
        seq, rows = json.loads(reply)
        require(seq == self.seq, "Rust replay cutoff mismatch")
        for args, actual in zip(self.expected, rows, strict=True):
            check_decision(*args, actual)
        self.frames.clear()
        self.expected.clear()
        self.size = 0

    def finish(self, paper):
        self.flush()
        self.child.stdin.write(b"finish\n")
        self.child.stdin.flush()
        raw = self.child.stdout.readline().decode().strip()
        require(self.child.wait(timeout=15) == 0 and raw, "Rust verification did not finish")
        check_state(paper, json.loads(raw))
        # Keep Rust JSON verbatim: sorting the pending order would change future expiries.
        return dict(
            status="pass",
            through_seq=paper.seq,
            decisions_checked=self.decisions,
            trades_checked=self.trades,
            build=self.identity,
        ), dict(build=self.identity, state=raw)


@contextmanager
def rust_check(binary, resume, replay):
    if not binary:
        require(not resume or "rust" not in resume, "Refusing to drop Rust verification")
        yield None
        return
    binary = Path(binary).resolve(strict=True)
    identity = hashlib.sha256(binary.read_bytes() + BRIDGE.read_bytes()).hexdigest()
    prior = None
    if resume:
        require(resume.get("rust", {}).get("build") == identity, "New Rust verifier: use --full")
        prior = resume["rust"]["state"]
        check_state(replay, json.loads(prior))
    with subprocess.Popen(
        [binary, sys.executable, BRIDGE, replay.desk.name],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as child:
        try:
            yield RustCheck(child, identity, prior)
        finally:
            if child.poll() is None:
                child.terminate()
