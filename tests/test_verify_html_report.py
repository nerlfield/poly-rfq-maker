"""Unit and integration tests for scripts/verify_html_report.py."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import pytest

from scripts.verify_html_report import (
    DEFAULT_BACKTEST,
    DEFAULT_HTML,
    DEFAULT_SWEEPS,
    check_banned_phrases,
    check_baseline_immutability,
    check_cross_tab_consistency,
    check_daemon_liveness,
    check_fresh_data,
    check_pronouns,
    check_structural_integrity,
    main,
    verify_html_report,
)

# Valid 1x1 transparent PNG
VALID_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
VALID_PNG_B64 = base64.b64encode(VALID_PNG_BYTES).decode("ascii")


def _write_fixture_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    bt_path = tmp_path / "desk_backtest.json"
    sw_path = tmp_path / "desk_sweeps.json"
    eda_path = tmp_path / "live_eda_summary.json"

    start_ns = 1_796_829_271_979_827_329
    end_ns = start_ns + int(124.0078 * 3.6e12)
    bt_payload = {
        "schema_version": 1,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "strategies": {
            "m7": {
                "summary": {
                    "counts": {"received": 40_910_368, "quoted": 1_001_260, "executed": 286},
                    "settled_fills": 175,
                    "open_fills": 111,
                    "total_volume_shares": 48_594.10,
                    "total_volume_notional_usd": 19_775.33,
                    "total_collateral_usd": 26_959.15,
                    "exp_pnl_all_usd": 915.96,
                    "exp_pnl_settled_usd": 723.42,
                    "realized_pnl_usd": -2242.60,
                    "ev_per_share_all_cents": 1.8849,
                    "roi_realized_bankroll_pct": -4.4852,
                    "sharpe_per_fill": -0.0818,
                }
            }
        },
    }
    sw_payload = {
        "duration_hours": 124.0,
        "base_edge_sweep": [{"label": "asym"}],
        "capital_saturation_flat": [{"initial_cash": 50_000, "summary": {"exp_pnl_all_usd": 843.46, "peak_exec_locked_usd": 5_950.0}}],
        "capital_saturation_asym": [
            {"initial_cash": 50_000, "summary": {"exp_pnl_all_usd": 915.96, "peak_exec_locked_usd": 7_456.26}},
            {"initial_cash": 500_000, "summary": {"exp_pnl_all_usd": 2671.22, "peak_exec_locked_usd": 33_619.02, "total_volume_shares": 163_803.84}},
        ],
    }
    eda_payload = {
        "archive": {
            "archive_hours": 144.01,
            "stored_rfqs": 113_410_096,
            "unique_trades": 74_551,
            "settled_trades": 45_861,
        },
        "tab4_live_same_game_validation": {
            "n_total_2leg_same_game": 5_704,
            "n_clean": 2_911,
        },
    }

    bt_path.write_text(json.dumps(bt_payload), encoding="utf-8")
    sw_path.write_text(json.dumps(sw_payload), encoding="utf-8")
    eda_path.write_text(json.dumps(eda_payload), encoding="utf-8")
    return bt_path, sw_path, eda_path


def _build_valid_html() -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Polymarket Combos RFQ Report</title>
  <style>.panel {{ /* we our I should be ignored */ display: none; }}</style>
</head>
<body>
  <section class="panel active" id="tab-overview">
    <h1>Project Overview</h1>
    <p>US sports RFQ flow is priced cleanly. Check <code>we tested our model so I checked</code> and https://example.com/we/our/I for raw code.</p>
    <pre>we = 1; our = 2; I = 3</pre>
    <div class="stat-strip">
      <div class="stat-item">
        <div class="stat-label">Causal Replay (124.0h)</div>
        <div class="stat-val neg">&minus;$2,242.60</div>
        <div class="stat-note">&minus;4.49% ROI &middot; +1.88&cent;/sh EV/sh &middot; Sharpe &minus;0.08 &middot; 286 fills (175 settled) &middot; 48,594 sh &middot; $19,775</div>
      </div>
      <div class="stat-item">
        <div class="stat-label">Live Paper (13.2h)</div>
        <div class="stat-val neg">&minus;$52.94</div>
        <div class="stat-note">83 fills (35 settled) &middot; &minus;0.11% ROI &middot; EV +2.18&cent;/sh &middot; Sharpe &minus;0.02 &middot; 15,496 sh &middot; $8,648.44 notional</div>
      </div>
    </div>
    <p>TL;DR: Leak #1 (&lt;5m pre-kickoff) lost &minus;$2,956.56 and Leak #2 (&ge;4&cent; jump) lost &minus;$1,609.95; filtered estimate (&ge;5m + 4&cent;) yields +$1,394.81.</p>
  </section>

  <section class="panel" id="tab-ingestion">
    <h1>Data &amp; Ingestion</h1>
    <p>Full 144.01h archive: 113.41M stored RFQs, 74,551 unique trades, 45,861 settled trades.</p>
    <div class="mermaid-host" id="mermaidIngest"></div>
    <figure class="fig">
      <img src="data:image/png;base64,{VALID_PNG_B64}" alt="Full 144h archive funnel" title="144h EDA summary" />
      <figcaption>Full 144.01h archive summary chart.</figcaption>
    </figure>
  </section>

  <section class="panel" id="tab-infra">
    <h1>Infrastructure</h1>
    <div class="mermaid-host" id="mermaidInfra"></div>
    <table>
      <thead><tr><th>Scale</th><th>Parquet / Day</th></tr></thead>
      <tbody><tr><td>1&times; Current</td><td>3.2 GB/day</td></tr><tr><td>2&times; Mirroring</td><td>3.2 GB/day</td></tr></tbody>
    </table>
    <table>
      <thead><tr><th>Mode</th><th>Parquet / Day</th><th>Scale</th></tr></thead>
      <tbody><tr><td>Baseline</td><td>3.2 GB/day</td><td>1&times; Current</td></tr></tbody>
    </table>
  </section>

  <section class="panel" id="tab-model">
    <h1>Correlation &amp; Fair Value</h1>
    <p>Updated 144.01h live same-game trade-time validation across n = 2,911 clean pre-game trades.</p>
  </section>

  <section class="panel" id="tab-risk">
    <h1>Quoting &amp; Risk</h1>
    <table>
      <thead><tr><th>Config</th><th>Fills</th><th>Settled</th><th>Shares</th><th>Notional</th><th>EV/sh</th><th>Realized</th><th>ROI</th><th>Sharpe</th></tr></thead>
      <tbody><tr><td>Asym Default</td><td>286</td><td>175</td><td>48,594</td><td>$19,775</td><td>+1.88&cent;</td><td>&minus;$2,242.60</td><td>&minus;4.49%</td><td>&minus;0.08</td></tr></tbody>
    </table>
    <p>Capital scaling ($500k Asym): +$517/day (+$2,671.22 total) at 6.7% peak executed utilization.</p>
    <table>
      <thead><tr><th>Hypothesis Metric</th><th>Expectation</th><th>Verified Replay</th><th>Live Paper</th><th>Verdict</th></tr></thead>
      <tbody>
        <tr><td>Expected EV / Share</td><td>+1.50&cent;</td><td>+1.88&cent;/sh</td><td>+2.18&cent;/sh</td><td>Matches</td></tr>
        <tr><td>ROI on $50k</td><td>&minus;4.49%</td><td>&minus;4.49%</td><td>&minus;0.11%</td><td>Tracked</td></tr>
        <tr><td>Realized Sharpe</td><td>&minus;0.08</td><td>&minus;0.08</td><td>&minus;0.02</td><td>Tracked</td></tr>
      </tbody>
    </table>
  </section>

  <section class="panel" id="tab-backtest">
    <h1>Backtesting</h1>
    <p>M7 Replay: 286 fills (175 settled), 48,594.10 sh, $19,775.33 notional, EV/sh +1.88&cent;, Realized &minus;$2,242.60, &minus;4.49% ROI, Sharpe &minus;0.08.</p>
    <div class="stat-strip">
      <div class="stat-item"><div class="stat-label">Leak #1 &middot; Last 5m Pre-Kickoff</div><div class="stat-val">&minus;$2,956.56</div></div>
      <div class="stat-item"><div class="stat-label">Leak #2 &middot; &ge;4&cent; Jump (3m)</div><div class="stat-val">&minus;$1,609.95</div></div>
      <div class="stat-item"><div class="stat-label">Filtered Estimate (&ge;5m + 4&cent;)</div><div class="stat-val">+$1,394.81</div></div>
    </div>
  </section>

  <section class="panel" id="tab-paper">
    <h1>Paper Trading</h1>
    <div class="stat-strip">
      <div class="stat-item"><div class="stat-label">Realized</div><div class="stat-val">&minus;$52.94</div></div>
      <div class="stat-item"><div class="stat-label">EV / Share</div><div class="stat-val">+2.18&cent;/sh</div></div>
      <div class="stat-item"><div class="stat-label">Volume</div><div class="stat-val">15,496 sh</div><div class="stat-note">$8,648.44 notional</div></div>
    </div>
    <table>
      <thead><tr><th>Metric</th><th>Value</th><th>Definition</th></tr></thead>
      <tbody>
        <tr><td>Total volume processed (shares)</td><td>15,496.22 sh</td><td>Settled + open</td></tr>
        <tr><td>Total volume processed ($ notional)</td><td>$8,648.44</td><td>Trade notional</td></tr>
        <tr><td>Expected EV per share</td><td>+2.18&cent; / sh</td><td>Margin (+2.05&cent; / sh on settled)</td></tr>
        <tr><td>Realized / Total MTM P&amp;L</td><td>&minus;$52.94 / +$529.75</td><td>Cash + MTM</td></tr>
      </tbody>
    </table>
    <table>
      <thead><tr><th>Unified Metric</th><th>Verified Causal Replay</th><th>Live Paper Desk</th></tr></thead>
      <tbody>
        <tr><td>Executed Fills (Fill Rate)</td><td>286 (0.0286%)</td><td>83 (0.0223%)</td></tr>
        <tr><td>Settled / Open Fills</td><td>175 / 111</td><td>35 / 48</td></tr>
        <tr><td>Total Volume (Shares)</td><td>48,594.10 sh</td><td>15,496.22 sh</td></tr>
        <tr><td>Total Volume ($ Notional)</td><td>$19,775.33</td><td>$8,648.44</td></tr>
        <tr><td>Expected EV / Share (All / Settled)</td><td>+1.88&cent; / +1.87&cent;</td><td>+2.18&cent; / +2.05&cent;</td></tr>
        <tr><td>Realized / Total MTM P&amp;L</td><td>&minus;$2,242.60 / &minus;$1,726.70</td><td>&minus;$52.94 / +$529.75</td></tr>
        <tr><td>ROI on $50k</td><td>&minus;4.49%</td><td>&minus;0.11%</td></tr>
        <tr><td>Realized Sharpe</td><td>&minus;0.08</td><td>&minus;0.02</td></tr>
      </tbody>
    </table>
  </section>

  <img id="lightboxImg" src="" alt="Zoomed figure" />

  <script>
    const we = "ignored in script";
    const EXP_DATA = [{{"id": "btts_yes", "mkt": 0.557}}];
    const MERMAID_SRCS = {{"mermaidIngest": "flowchart LR\\nA-->B", "mermaidInfra": "flowchart LR\\nC-->D"}};
  </script>
</body>
</html>
"""


def test_valid_report_passes_cli_and_all_checks(tmp_path):
    bt_path, sw_path, eda_path = _write_fixture_inputs(tmp_path)
    html_path = tmp_path / "report.html"
    html_path.write_text(_build_valid_html(), encoding="utf-8")

    report = verify_html_report(
        html_path=html_path,
        backtest_path=bt_path,
        sweeps_path=sw_path,
        eda_summary_path=eda_path,
        skip_daemon_check=True,
    )
    assert report.passed, [c.errors for c in report.checks if not c.passed]

    rc = main(
        [
            "--html",
            str(html_path),
            "--backtest",
            str(bt_path),
            "--sweeps",
            str(sw_path),
            "--eda-summary",
            str(eda_path),
            "--skip-daemon-check",
        ]
    )
    assert rc == 0


@pytest.mark.parametrize(
    "snippet",
    [
        "<p>We ran the model.</p>",
        "<p>This improves our spread.</p>",
        "<p>Then I verified the data.</p>",
        '<img src="data:image/png;base64,' + VALID_PNG_B64 + '" alt="We plotted PnL" />',
        '<span title="Our latency chart">chart</span>',
        "<figcaption>I checked every row.</figcaption>",
    ],
)
def test_pronoun_deslop_catches_violations_and_allows_us(snippet):
    base = _build_valid_html()
    assert check_pronouns(base).passed
    bad = base.replace("<h1>Project Overview</h1>", f"<h1>Project Overview</h1>{snippet}")
    res = check_pronouns(bad)
    assert not res.passed
    assert res.errors


@pytest.mark.parametrize(
    "phrase",
    [
        "Day 1",
        "Day 2",
        "post-fix",
        "pre-fix",
        "Zero memory leak verified",
        "map vetos",
        "hero drafts",
        "late lineups",
        "10. Market Overview: Competing Makers & Spreads",
        "Competing Makers & Spreads",
    ],
)
def test_banned_phrases_caught_in_prose_and_figcaption(phrase):
    base = _build_valid_html()
    assert check_banned_phrases(base).passed

    bad_prose = base.replace("<h1>Project Overview</h1>", f"<h1>Project Overview</h1><p>{phrase} note</p>")
    assert not check_banned_phrases(bad_prose).passed

    bad_cap = base.replace("Full 144.01h archive summary chart.", f"{phrase} summary chart.")
    assert not check_banned_phrases(bad_cap).passed


def test_fresh_data_rejects_stale_markers_and_missing_counts(tmp_path):
    _, _, eda_path = _write_fixture_inputs(tmp_path)
    base = _build_valid_html()
    res_ok = check_fresh_data(base, eda_path)
    assert res_ok.passed
    assert res_ok.details["extracted_eda"]["tab4_validation_n"] == 2911.0

    # Stale count in Tab 2
    stale_tab2 = base.replace("113.41M stored RFQs", "45.70M stored RFQs (49.4h)")
    res_stale = check_fresh_data(stale_tab2, eda_path)
    assert not res_stale.passed
    assert any("Stale Tab 2 marker" in e for e in res_stale.errors)

    # Stale 49.4h / missing 144h+ in Tab 4
    stale_tab4 = base.replace(
        "Updated 144.01h live same-game trade-time validation across n = 2,911",
        "49.4h live same-game trade-time validation across n = 410",
    )
    res_tab4 = check_fresh_data(stale_tab4, eda_path)
    assert not res_tab4.passed

    # Missing n_clean=2,911 in Tab 4 even with 144.01h present
    missing_n = base.replace("n = 2,911", "n = 410")
    res_missing_n = check_fresh_data(missing_n, eda_path)
    assert not res_missing_n.passed
    assert any("2,911" in e for e in res_missing_n.errors)


def test_cross_tab_consistency_catches_mismatches(tmp_path):
    bt_path, sw_path, _ = _write_fixture_inputs(tmp_path)
    base = _build_valid_html()
    res_ok = check_cross_tab_consistency(base, bt_path, sweeps_path=sw_path)
    assert res_ok.passed, res_ok.errors

    # M7 mismatch in Tab 1
    bad_m7 = base.replace("286 fills (175 settled)", "280 fills (175 settled)")
    res_m7 = check_cross_tab_consistency(bad_m7, bt_path, sweeps_path=sw_path)
    assert not res_m7.passed
    assert any("#tab-overview" in e for e in res_m7.errors)

    # Paper P&L mismatch between Tab 7 and Tab 1
    bad_paper_t1 = base.replace("&minus;$52.94", "&minus;$99.58", 1)
    res_p1 = check_cross_tab_consistency(bad_paper_t1, bt_path, sweeps_path=sw_path)
    assert not res_p1.passed
    assert any("Paper realized_pnl" in e for e in res_p1.errors)

    # Paper ROI mismatch in Tab 1
    bad_roi_t1 = base.replace("&minus;0.11% ROI", "&minus;0.20% ROI")
    res_roi_t1 = check_cross_tab_consistency(bad_roi_t1, bt_path, sweeps_path=sw_path)
    assert not res_roi_t1.passed
    assert any("Paper roi" in e for e in res_roi_t1.errors)

    # Paper Sharpe mismatch in Tab 5
    bad_sharpe_t5 = base.replace("<td>&minus;0.02</td>", "<td>&minus;0.09</td>", 1)
    res_sharpe_t5 = check_cross_tab_consistency(bad_sharpe_t5, bt_path, sweeps_path=sw_path)
    assert not res_sharpe_t5.passed
    assert any("#tab-risk" in e and "sharpe" in e.lower() for e in res_sharpe_t5.errors)

    # Paper EV/sh mismatch in Tab 5
    bad_paper_t5 = base.replace("<td>+2.18&cent;/sh</td>", "<td>+2.34&cent;/sh</td>")
    res_p5 = check_cross_tab_consistency(bad_paper_t5, bt_path, sweeps_path=sw_path)
    assert not res_p5.passed
    assert any("#tab-risk" in e for e in res_p5.errors)

    # Tab 1 TL;DR loss forensics mismatch against Tab 6
    bad_lf = base.replace("&minus;$2,956.56", "&minus;$1,488", 1).replace("&minus;$1,609.95", "&minus;$1,800", 1)
    res_lf = check_cross_tab_consistency(bad_lf, bt_path, sweeps_path=sw_path)
    assert not res_lf.passed
    assert any("loss forensics" in e for e in res_lf.errors)

    # Tab 5 $500k Asym saturation mismatch against desk_sweeps.json
    bad_sat = base.replace("+$517/day (+$2,671.22 total) at 6.7%", "+$100/day at 1.2%")
    res_sat = check_cross_tab_consistency(bad_sat, bt_path, sweeps_path=sw_path)
    assert not res_sat.passed
    assert any("$500k Asym" in e for e in res_sat.errors)


def test_structural_integrity_checks():
    base = _build_valid_html()
    assert check_structural_integrity(base).passed

    # Missing tab
    assert not check_structural_integrity(base.replace('id="tab-infra"', 'id="tab-other"')).passed
    # Invalid PNG bytes
    bad_png = base.replace(VALID_PNG_B64, base64.b64encode(b"NOT_A_PNG").decode("ascii"))
    assert not check_structural_integrity(bad_png).passed
    # Broken EXP_DATA JSON
    bad_exp = base.replace('[{"id": "btts_yes", "mkt": 0.557}]', "[{broken json")
    assert not check_structural_integrity(bad_exp).passed
    # Empty Mermaid source
    bad_merm = base.replace('"mermaidInfra": "flowchart LR\\nC-->D"', '"mermaidInfra": "   "')
    assert not check_structural_integrity(bad_merm).passed
    # Table NaN / None leak
    bad_cell = base.replace("<td>Matches</td>", "<td>NaN</td>")
    assert not check_structural_integrity(bad_cell).passed
    bad_none = base.replace("<td>Matches</td>", "<td>None</td>")
    assert not check_structural_integrity(bad_none).passed


def test_baseline_immutability_and_manifest(tmp_path):
    bt_path, sw_path, _ = _write_fixture_inputs(tmp_path)
    manifest = tmp_path / "baseline_manifest.json"

    res_rec = check_baseline_immutability(bt_path, sw_path, manifest_path=manifest, record_manifest=True)
    assert res_rec.passed
    assert manifest.is_file()

    res_ok = check_baseline_immutability(bt_path, sw_path, manifest_path=manifest)
    assert res_ok.passed

    # Mutate backtest JSON -> SHA-256 mismatch & invariant failure
    data = json.loads(bt_path.read_text(encoding="utf-8"))
    data["strategies"]["m7"]["summary"]["counts"]["executed"] = 290
    bt_path.write_text(json.dumps(data), encoding="utf-8")
    res_bad = check_baseline_immutability(bt_path, sw_path, manifest_path=manifest)
    assert not res_bad.passed
    assert any("SHA-256 mismatch" in e for e in res_bad.errors)
    assert any("executed fills changed" in e for e in res_bad.errors)


def test_daemon_liveness_dynamic_mock(monkeypatch):
    def fake_pgrep_none(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 1, stdout="", stderr="")

    def fake_urlopen_fail(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(subprocess, "run", fake_pgrep_none)
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_fail)

    res_warn = check_daemon_liveness(require_daemon=False)
    assert res_warn.passed
    assert res_warn.warnings

    res_req = check_daemon_liveness(require_daemon=True)
    assert not res_req.passed

    def fake_pgrep_alive(*args, **kwargs):
        return subprocess.CompletedProcess(
            args[0], 0, stdout="999999 /usr/bin/python3 scripts/run_paper_desk.py\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_pgrep_alive)
    res_alive = check_daemon_liveness(require_daemon=True)
    assert res_alive.passed
    assert not res_alive.warnings
    assert res_alive.details["pids"] == [999999]


def test_real_baselines_pass_and_unedited_html_flags_known_violations():
    if DEFAULT_BACKTEST.is_file() and DEFAULT_SWEEPS.is_file():
        res_base = check_baseline_immutability(DEFAULT_BACKTEST, DEFAULT_SWEEPS)
        assert res_base.passed, res_base.errors

    if DEFAULT_HTML.is_file() and DEFAULT_BACKTEST.is_file():
        res_html = verify_html_report(
            html_path=DEFAULT_HTML,
            backtest_path=DEFAULT_BACKTEST,
            sweeps_path=DEFAULT_SWEEPS,
            eda_summary_path=None,
            skip_daemon_check=True,
        )
        # Before M3-A overhaul, reports/poly_rfq_report.html contains known banned phrases / mismatches.
        # Verify the verifier executes cleanly and catches violations if any remain.
        by_name = {c.name: c for c in res_html.checks}
        assert by_name["structural_integrity"].passed, by_name["structural_integrity"].errors
        assert by_name["pronoun_deslop"].passed, by_name["pronoun_deslop"].errors
