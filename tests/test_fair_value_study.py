"""Deterministic study checks, including a complete normalized replay."""

import json
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import UTC, datetime

import pytest

from poly_rfq.backtest.desk_analysis import AnalysisDesk
from poly_rfq.pricing.physics import Soccer4DCalibrator, price_combo_m7
from scripts.fair_value_study import RUST_BIN, SCENARIOS
from tests.test_desk_replay import MS, T, _request, _settlement, _trade, _write
from tests.test_paper_desk_and_physics import _make_book, _make_leg


def _market(pid, title, subtype="total", outcome="Yes"):
    return _make_leg(
        pid, title=title, outcome=outcome, subtype=subtype, slug=f"epl-ars-che-2026-12-10-{pid}"
    )


WIN = _market("win", "Will Arsenal win on 2026-12-10?", "moneyline")
BTTS = _make_leg("btts")
OVER = _market("over", "Arsenal vs Chelsea: O/U 2.5", outcome="Over")
UNDER = _market("under", "Arsenal vs Chelsea: O/U 2.5", outcome="Under")
ONE = _market("one", "Arsenal vs Chelsea: Exact Score 1-1", "exact_score")
MARKETS = [WIN, BTTS, OVER, UNDER, ONE]
PROBS = dict(win=0.45, btts=0.55, over=0.53, under=0.47, one=0.13)


def _books():
    return {k: _make_book(k, v, now_ns=T) for k, v in PROBS.items()}


def _price(mode, legs, books=None, now=T, cal=None):
    return price_combo_m7(
        legs,
        [PROBS[m.leg_position_id] for m in legs],
        mode=mode,
        calibrator=cal or Soccer4DCalibrator(120),
        match_legs_provider=lambda _: MARKETS,
        leg_books=_books() if books is None else books,
        now_ns=now,
        compute_sensitivities=False,
    )


@pytest.mark.parametrize("mode", list(SCENARIOS)[1:])
def test_three_way_logic(mode):
    impossible = _price(mode, [WIN, BTTS, UNDER])
    assert impossible.has_contradiction and impossible.fair_prob == 0
    assert _price(mode, [WIN, BTTS, OVER]).fair_prob == pytest.approx(
        _price(mode, [WIN, BTTS]).fair_prob
    )
    assert _price(mode, [ONE, UNDER]).fair_prob == PROBS["one"]
    assert _price(mode, [UNDER, OVER]).has_contradiction
    assert _price(mode, [WIN, BTTS]).fair_prob == pytest.approx(_price(mode, [BTTS, WIN]).fair_prob)


def test_replication_and_causal_sibling_changes():
    books, cal = _books(), Soccer4DCalibrator(120)
    for mode in ("s4", "s5"):
        assert _price(mode, [BTTS, UNDER], books, cal=cal).fair_prob == pytest.approx(0.13)
        assert _price(mode, [BTTS, OVER], books, cal=cal).fair_prob == pytest.approx(0.42)
    p = _price("s3", [BTTS, UNDER], books, cal=cal)
    assert p.model_tags == ("fit",)
    info = p.study_diagnostics[0]
    assert info["fit_mae"] < info["prior_mae"]
    books["one"] = _make_book("one", 0.16, now_ns=T + MS)
    assert _price("s4", [BTTS, UNDER], books, cal=cal).fair_prob == pytest.approx(0.16)
    assert _price("s3", [BTTS, UNDER], books, cal=cal).fair_prob > p.fair_prob
    for bad in (
        dict(observed_ts_ns=T + 1),
        dict(recv_ts_ns=T - 15_000 * MS - 1),
        dict(best_ask=0.22),
    ):
        books["one"] = replace(_books()["one"], **bad)
        assert (
            _price("s4", [BTTS, UNDER], books, cal=cal).fair_prob
            == _price("s1", [BTTS, UNDER]).fair_prob
        )


def test_unsupported_and_fractional_keep_m7():
    for leg in (
        replace(UNDER, half_split_prob=0.1),
        replace(UNDER, title="Arsenal vs Chelsea: O/U 3.0"),
        replace(UNDER, title="Arsenal vs Chelsea: Corners"),
    ):
        base = _price("m7", [BTTS, leg])
        for mode in list(SCENARIOS)[1:]:
            result = _price(mode, [BTTS, leg])
            assert (result.fair_prob, result.has_unmodeled_se) == (
                base.fair_prob,
                base.has_unmodeled_se,
            )


def test_expiry_and_jump_boundary():
    legs = [replace(m, end_ts_ms=T // MS + 1_825_000) for m in [BTTS, UNDER]]
    req = replace(_request(), leg_position_ids=("btts", "under"))
    for key, scenario in SCENARIOS.items():
        for delta, jump, expected in [
            (0, 0.039, "QUOTED"),
            (1, 0, "PRE_KICKOFF_CUTOFF"),
            (0, 0.04, "FAST_JUMP_TOXICITY"),
        ]:
            desk = AnalysisDesk(key, scenario=scenario)
            result = desk.evaluate_rfq(
                req,
                legs,
                [0.55, 0.47],
                [0.02, 0.02],
                [jump, 0],
                calibrator=Soccer4DCalibrator(120),
                match_legs_provider=lambda _: MARKETS,
                leg_books=_books(),
                now_ns=T + delta,
            )
            assert result["reason"] == expected
            if expected == "QUOTED":
                assert (
                    desk.on_rfq_trade(
                        replace(
                            _trade(),
                            leg_position_ids=req.leg_position_ids,
                            recv_ts_ns=T + 25_000 * MS,
                        ),
                        now_ns=T + 25_000 * MS,
                    )
                    is None
                )


def _capture(root):
    root.mkdir()
    (root / "kickoff_times.json").write_text("{}")
    _write(
        root,
        "leg_metadata",
        [dict(asdict(m), recv_ts_ns=T - 1000 * MS, tags_json="[]") for m in MARKETS],
    )
    books = [
        *_books().values(),
        _make_book("one", 0.16, now_ns=T + 1_000 * MS),
        _make_book("btts", 0.59, now_ns=T + 3_000 * MS),
    ]
    _write(
        root,
        "leg_snapshots",
        [dict(asdict(b), write_ts_ns=b.recv_ts_ns, trigger="rfq_arrival") for b in books],
    )
    legs = ("btts", "under")
    req = replace(_request(), leg_position_ids=legs)
    requests = [
        req,
        replace(_request("r2", T + 1000 * MS), leg_position_ids=legs),
        replace(_request("r3", T + 3000 * MS), leg_position_ids=legs),
    ]
    _write(
        root,
        "rfq_requests",
        [
            dict(asdict(r), leg_position_ids_json=json.dumps(legs), write_ts_ns=r.recv_ts_ns)
            for r in requests
        ],
    )
    _write(
        root,
        "rfq_trades",
        [
            dict(
                asdict(replace(_trade(), leg_position_ids=legs)),
                leg_position_ids_json=json.dumps(legs),
            )
        ],
    )
    st = replace(
        _settlement(), leg_position_ids=legs, leg_outcomes=(1.0, 1.0), payout_yes=1, payout_no=0
    )
    _write(
        root,
        "settlements",
        [dict(asdict(st), leg_position_ids_json=json.dumps(legs), leg_outcomes_json="[1,1]")],
    )


@pytest.mark.skipif(not RUST_BIN.exists(), reason="build release replay first")
def test_study_end_to_end(tmp_path):
    root = tmp_path / "capture"
    _capture(root)
    end = T + 61_000 * MS
    until = datetime.fromtimestamp((end + 1) / 1e9, UTC).isoformat()
    end = int(datetime.fromisoformat(until).timestamp() * 1e6) * 1000 - 1
    subprocess.run(
        [
            sys.executable,
            "scripts/run_desk_backtest_rust.py",
            "--fair-value-study",
            "--data-dir",
            str(root),
            "--study-dir",
            str(tmp_path),
            "--until",
            until,
        ],
        check=True,
    )
    out = tmp_path / f"sample-{end}"
    ledger = json.loads((out / "ledger.json").read_text())
    assert ledger["audit"]["verified_fills"] == 6
    for s in ledger["strategies"].values():
        assert s["summary"]["counts"]["quoted"] == 2
        assert s["summary"]["rejects"]["FAST_JUMP_TOXICITY"] == 1
    assert ledger["strategies"]["s4"]["fills"][0]["fair_p"] == pytest.approx(0.13)
    assert not ledger["published_control_matched"]
    assert (out / "report.md").exists()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["strategies"]["s4"]["scores"]["clearing"]["n"] == 1
    assert metrics["strategies"]["s4"]["scores"]["development"]["n"] == 1
    assert metrics["strategies"]["s4"]["scores"]["soccer_rfq"]["n"] == 2
    rows = [json.loads(line) for line in (out / "decisions.jsonl").read_text().splitlines()]
    assert rows[1]["prices"][4][0] == pytest.approx(0.16)
    assert rows[1]["prices"][3][0] > rows[0]["prices"][3][0]


def test_grid_truncation_is_not_a_logical_zero():
    high = _market(
        "over", "Arsenal vs Chelsea: First Half Arsenal Team Total O/U 5.5", outcome="Over"
    )
    for mode in list(SCENARIOS)[1:]:
        tail = _price(mode, [high, BTTS])
        assert not tail.has_contradiction
        assert tail.has_unmodeled_se


def test_cross_game_and_non_soccer_keep_their_marginals():
    other = replace(
        WIN,
        slug="epl-liv-tot-2026-12-10-win",
        event_id="different",
        title="Will Liverpool win on 2026-12-10?",
    )
    for mode in list(SCENARIOS)[1:]:
        assert _price(mode, [other, BTTS]).fair_prob == _price("m7", [other, BTTS]).fair_prob
        assert _price(mode, [other, BTTS, UNDER]).fair_prob == pytest.approx(
            PROBS["win"] * _price(mode, [BTTS, UNDER]).fair_prob
        )


def test_replication_sums_bands_and_frechet():
    from poly_rfq.pricing.physics import parse_leg_meta
    from poly_rfq.pricing.soccer_study import Market, _reduce, _replicate

    teams = ("arsenal", "chelsea")

    def price(ticket, sibling_prices, ps=(0.46, 0.47)):
        legs = list(map(parse_leg_meta, ticket))
        markets = [Market(parse_leg_meta(m), p, 0.02, T) for m, p in sibling_prices]
        return _replicate(legs, teams, _reduce(legs, teams)[1], markets, ps)

    one_zero = _market("a", "Arsenal vs Chelsea: Exact score 1-0", "exact_score")
    two_zero = _market("b", "Arsenal vs Chelsea: Exact score 2-0", "exact_score")
    assert price([WIN, UNDER], [(one_zero, 0.1), (two_zero, 0.07)]) == pytest.approx(0.17)
    assert price([WIN, UNDER], [(one_zero, 0.3), (two_zero, 0.3)]) is None
    under35 = _market("u", "Arsenal vs Chelsea: O/U 3.5", outcome="Under")
    over35 = _market("o", "Arsenal vs Chelsea: O/U 3.5", outcome="Over")
    assert price([OVER, under35], [(OVER, 0.53), (over35, 0.31)], (0.53, 0.69)) == pytest.approx(
        0.22
    )


def test_matched_validation_and_purge(tmp_path, monkeypatch):
    import poly_rfq.backtest.fair_value_report as analysis

    monkeypatch.setattr(
        analysis,
        "_first_outcomes",
        lambda *_: {str(i): (T + 1_000_000 * MS, 0.5 if i == 6 else 1.0) for i in range(8)},
    )
    monkeypatch.setattr(analysis, "_markdown", lambda *_: None)
    ledger = dict(
        start_ns=T,
        end_ns=T + 1_000_000 * MS,
        strategies={k: dict(fills=[], realized_pnl=0) for k in SCENARIOS},
    )
    tape = tmp_path / "observations"
    with tape.open("w") as f:
        for i, (seconds, first, fixture) in enumerate(
            [(10, 0, "a"), (11, 2, "b"), (755, 0, "a"), (756, 0, "a"), (757, 4, "c"), (758, 6, "d")]
        ):
            row = dict(
                legs=[str(first), str(first + 1)],
                matches=[fixture] * 2,
                markets=["total"] * 2,
                kickoff=None,
                ts=T + seconds * 1000 * MS,
                id=str(i),
                soccer=[True] * 2,
                buy=True,
                spread=0.01,
                prices=[
                    [0.25 if k == "s0" else 0.75, "test", "QUOTED", 1, None] for k in SCENARIOS
                ],
            )
            print(json.dumps(row), file=f)
    analysis.report(tmp_path, tmp_path, ledger, tape, {})
    report = json.loads((tmp_path / "metrics.json").read_text())
    assert report["counts"]["validation"] == 2
    assert report["counts"]["development"] == report["counts"]["purged"] == 1
    assert report["strategies"]["s1"]["paired_delta_ci95"]["brier"] == [-0.5, -0.5]
    assert "brier" not in report["strategies"]["s1"]["scores"]["fractional"]
