"""Isolated study orchestration used by run_desk_backtest_rust --fair-value-study."""

import hashlib
import json
import struct
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from poly_rfq.backtest.desk_analysis import (
    END_NS,
    AnalysisDesk,
    make_replay_bot_filter,
    observed_events,
    validate_ledgers,
)
from poly_rfq.backtest.desk_replay import replay_desk
from poly_rfq.backtest.fair_value_report import report
from poly_rfq.backtest.leg_resolutions import iter_leg_resolutions
from scripts.run_desk_backtest_rust import (
    BRIDGE_SCRIPT,
    RUST_BIN,
    _analysis_result_from_export,
    _hydrate_tracker,
)
from poly_rfq.execution.s0 import S0
from scripts.verify_desk_fills import verify_desk_fills

START_NS = 1796829271979827329
CONTROL_DIGEST = "ac5781730aebe8b9a10440a6dceb104d6eb3ef6547c1792a94798c4e216c4a11"
CONTROL_FILLS = "96ca56f921a87b80111df99d1dd47622897c5628286d7156f6979b9c0d09d816"
NAMES = ("M7 guarded", "Exact", "Score grid", "Market fit", "Replication", "Hybrid")
SCENARIOS = {
    f"s{i}": (name, {**S0.load().options(), "mode": f"s{i}" if i else "m7"})
    for i, name in enumerate(NAMES)
}


def _save(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def _ledger(run, root):
    strategies = {}
    for exp in run["trackers"]:
        desk = _hydrate_tracker(exp, scenario=SCENARIOS.get(exp["key"]))
        strategies[exp["key"]] = _analysis_result_from_export(exp, desk)
    result = dict(
        start_ns=run["start_ns"],
        end_ns=run["end_ns"],
        strategies=strategies,
        raw=run["raw"],
        stats=run["stats"],
        initial_cash=50_000,
    )
    validate_ledgers(result, run["trackers"][0]["counts"]["received"])
    if any(s["fills"] for s in strategies.values()):
        result["audit"] = verify_desk_fills(result, root)
    return result


def _check_control(run, ledger):
    summary = ledger["strategies"]["m7"]["summary"]
    counts = summary["counts"]
    actual = (
        run["start_ns"],
        run["end_ns"],
        run["prefix"]["digest"],
        counts["received"],
        counts["quoted"],
        counts["executed"],
        summary["settled_fills"],
        summary["exp_pnl_settled_usd"],
        summary["realized_pnl_usd"],
    )
    expected = (START_NS, END_NS, CONTROL_DIGEST, 40910368, 1001260, 286, 175, 723.42, -2242.60)
    if actual != expected:
        raise AssertionError(f"Published M7 control mismatch {actual} vs {expected}")
    fields = (
        "rfq_id",
        "submitted_ns",
        "filled_ts_ns",
        "quote_p",
        "trade_p",
        "shares",
        "coll",
        "settled_ts_ns",
        "payout_yes",
    )
    rows = [[fill[field] for field in fields] for fill in ledger["strategies"]["m7"]["fills"]]
    digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    if digest != CONTROL_FILLS:
        raise AssertionError("Published M7 fill fingerprint mismatch")
    ledger["fill_digest"] = digest


def _prefixes(run):
    return [run["prefix"], *run.get("study_prefixes", [])]


def _python_parity(root, resolutions, end, run, ledger):
    """Recompute Rust Trace::observe byte for byte using independent Python portfolios."""
    for key, prefix in zip(SCENARIOS, _prefixes(run), strict=True):
        desk = AnalysisDesk(key, scenario=SCENARIOS[key])
        digest = hashlib.sha256()

        def observe(req, decision, desk=desk, prefix=prefix, digest=digest):
            if req.recv_ts_ns > prefix["cut_ns"]:
                return
            digest.update(f"{req.rfq_id}|{decision['reason']}\n".encode())
            if decision["reason"] != "QUOTED":
                p = decision["_phys"].fair_prob if "_phys" in decision else 0.0
                digest.update(struct.pack("<d", p))
            else:
                phys = decision["_phys"]
                digest.update(
                    struct.pack(
                        "<q6dQ",
                        req.recv_ts_ns,
                        phys.fair_prob,
                        decision["quote_p"],
                        decision["shares"],
                        desk.cash,
                        desk.exec_locked,
                        desk.pend_coll,
                        len(desk.all_fills),
                    )
                )
                digest.update(phys.corr_matrix.tobytes())

        events = observed_events(root, end, resolutions=[r for r in resolutions if r[0] <= end])
        replay_desk(
            events,
            tracker=desk,
            end_ns=end,
            on_decision=observe,
            bot_filter=make_replay_bot_filter(),
        )
        rust = ledger["strategies"][key]
        if digest.hexdigest() != prefix["digest"] or desk.counts != rust["summary"]["counts"]:
            raise AssertionError(
                f"{key} Python/Rust decision mismatch {desk.counts} vs {rust['summary']['counts']}"
            )
        fields = (
            "rfq_id",
            "fair_p",
            "quote_p",
            "shares",
            "coll",
            "trade_p",
            "realized_pnl",
            "last_mark_yes",
            "filled_ts_ns",
            "settled_ts_ns",
        )
        for py, other in zip(desk.all_fills, rust["fills"], strict=True):
            for field in fields:
                if getattr(py, field) != other[field]:
                    raise AssertionError(f"{key} {py.rfq_id} Python/Rust fill mismatch on {field}")


def run_study(root, output, *, end_ns=END_NS):

    kickoff = root / "kickoff_times.json"
    if not kickoff.is_file() or not (root / "normalized").is_dir():
        raise FileNotFoundError(
            f"Expected normalized Parquet capture and kickoff_times.json in {root}"
        )
    if not RUST_BIN.is_file():
        raise FileNotFoundError("Build rust_replay in release mode first")
    full = end_ns == END_NS
    output = output / ("full" if full else f"sample-{end_ns}")
    output.mkdir(parents=True, exist_ok=True)
    resolutions = list(iter_leg_resolutions(root, end_ns=end_ns))
    start = next(observed_events(root, end_ns, resolutions=resolutions))[0]
    if full and start != START_NS:
        raise ValueError("Incorrect capture start for published control. Use --until for samples.")
    with TemporaryDirectory(prefix="rfq-study-") as dirname:
        tmp = Path(dirname)
        res = tmp / "resolutions.json"
        res.write_text(
            json.dumps([[t, {**asdict(s), "rfq_id": s.rfq_id or ""}] for t, s in resolutions])
        )

        def replay(mode, end, *options):
            path = tmp / "export.json"
            subprocess.run(
                [
                    str(RUST_BIN),
                    "--data-dir",
                    str(root),
                    "--resolutions-json",
                    str(res),
                    "--kickoffs-json",
                    str(kickoff),
                    "--python",
                    sys.executable,
                    "--bridge-script",
                    str(BRIDGE_SCRIPT),
                    "--end-ns",
                    str(end),
                    "--out-json",
                    str(path),
                    "--study",
                    mode,
                    *options,
                ],
                check=True,
            )
            return json.loads(path.read_text())

        # Always test an independent, bounded slice before a long pass.
        short = min(end_ns, start + 300_000_000_000)
        grouped = replay("all", short)
        check = _ledger(grouped, root)
        _python_parity(root, resolutions, short, grouped, check)
        for key, prefix, exp in zip(
            SCENARIOS, _prefixes(grouped), grouped["trackers"], strict=True
        ):
            solo = replay(key, short)
            if solo["prefix"] != prefix or solo["trackers"][0] != exp:
                raise AssertionError(f"{key} solo and grouped ledgers disagree")
        if full and any(not p["quotes"] for p in _prefixes(grouped)):
            raise AssertionError("Insufficient parity slice coverage")
        control = replay("control", end_ns)
        reference = _ledger(control, root)
        reference["prefix"] = control["prefix"]
        if full:
            _check_control(control, reference)
        _save(output / "control.json", reference)

        tape = output / "decisions.jsonl"
        run = replay("all", end_ns, "--observations", str(tape))
        cut = run["prefix"]["cut_ns"]
        tamper = replay("all", end_ns, "--tamper-cut-ns", str(cut))
        if _prefixes(run) != _prefixes(tamper) or not tamper["changed"]:
            raise AssertionError("Future-tamper verification failed")
        if full and any(not p["quotes"] for p in _prefixes(run)):
            raise AssertionError("Missing prefix quotes for tamper verification")
        ledger = _ledger(run, root)
        ledger.update(
            published_control_matched=full,
            settings=dict(
                jump_window_s=180,
                jump_threshold=0.04,
                quote_ttl_s=25,
                expiry_buffer_s=1800,
                book_age_s=15,
                calibration_bucket_s=120,
            ),
            verification=dict(
                prefixes=_prefixes(run),
                changed=tamper["changed"],
                parity_until_ns=short,
                solo_matches_grouped=True,
            ),
        )
        _save(output / "ledger.json", ledger)
        shocks = {}
        for shock in (-0.15, 0.15):
            stressed = _ledger(replay("all", end_ns, "--study-shock", str(shock)), root)
            for item in stressed["strategies"].values():
                item["summary"]["corr_shock"] = shock
            shocks[str(shock)] = {k: v["summary"] for k, v in stressed["strategies"].items()}
        _save(output / "shocks.json", shocks)
        report(root, output, ledger, tape, shocks)
        print(f"Verified {'full study' if full else 'sample only'} at {output / 'report.md'}")
