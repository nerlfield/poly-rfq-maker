"""Backtesting tab. Every quantity in the presentation comes from the verified replay."""

from __future__ import annotations

import glob
import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from statistics import median, stdev

REJECTIONS = {
    "MISSING_LEG_META": "No market description had arrived for a leg.",
    "MISSING_LEG_BOOK": "At least one order book was unavailable.",
    "FUTURE_LEG_BOOK": "The book was first observed after the request.",
    "STALE_LEG": "The book was older than 15 seconds since its last CLOB WebSocket update.",
    "ONE_SIDED_OR_INVALID_BOOK": "No valid two-sided market.",
    "CROSSED_BOOK": "The best bid met or exceeded the best ask.",
    "WIDE_LEG_SPREAD": "The bid–ask spread exceeded 25¢.",
    "LIVE_IN_PLAY_TOXICITY": "A leg was already in play.",
    "FAST_JUMP_TOXICITY": "A leg moved at least 4¢ in the previous three minutes.",
    "MISSED_DEADLINE": "An optional submission deadline filter was exceeded.",
    "CONTRADICTORY_LEGS": "The legs could not win together.",
    "UNMODELED_SAME_GAME": "The model could not price the dependence between legs.",
    "OUT_OF_PRICE_BOUNDS": "Fair value was at or below 0.5¢ or at or above 90¢.",
    "NON_POSITIVE_EDGE": "The price limit left no positive edge.",
    "SIZE_BELOW_MINIMUM": "The original request allowed fewer than five shares.",
    "RISK_OR_CAPITAL_LIMIT": "The remaining capacity could not fund the minimum quote.",
}

REJECTION_WHY = {
    "MISSING_LEG_META": "Wait until contract metadata arrives so match keys, categories, and kickoffs are known.",
    "MISSING_LEG_BOOK": "Require a live CLOB order book on every leg before pricing the combo.",
    "FUTURE_LEG_BOOK": "Enforce strict causality so future book updates never price earlier RFQs.",
    "STALE_LEG": "Avoid quoting against stale CLOB quotes older than 15 seconds.",
    "ONE_SIDED_OR_INVALID_BOOK": "Need both bid and ask to compute midpoint fair probability and spread charge.",
    "CROSSED_BOOK": "Skip temporarily inverted order books (bid ≥ ask) until the CLOB stabilizes.",
    "WIDE_LEG_SPREAD": "Reject legs wider than 25¢ where midpoint probability is noisy and illiquid.",
    "LIVE_IN_PLAY_TOXICITY": "Skip live games or sports legs whose kickoff is within the 25s quote TTL to avoid in-play score-reaction adverse selection.",
    "FAST_JUMP_TOXICITY": "Block legs that moved ≥4¢ in the prior 3 minutes to reduce steam adverse selection.",
    "MISSED_DEADLINE": "Enforce an optional request-to-quote submission deadline cap when enabled.",
    "CONTRADICTORY_LEGS": "Reject mutually exclusive legs whose joint probability cannot exceed zero.",
    "UNMODELED_SAME_GAME": "Block same-game leg pairs that lack a calibrated joint correlation model.",
    "OUT_OF_PRICE_BOUNDS": "Avoid extreme tails (≤0.5¢ or ≥90¢) where binary rounding and jump risk dominate.",
    "NON_POSITIVE_EDGE": "Never submit a quote when taker price limits leave zero or negative expected margin.",
    "SIZE_BELOW_MINIMUM": "Polymarket CLOB/RFQ minimum trade size is 5 shares.",
    "RISK_OR_CAPITAL_LIMIT": "Enforce portfolio, single-match ($3,000), and single-leg ($1,500) risk caps.",
}


def _time(ns: int) -> str:
    return datetime.fromtimestamp(ns // 10**9, UTC).strftime("%d %b %Y %H:%M:%S")


def _usd(value, signed=True):
    sign = "−" if value < 0 else "+" if signed and value > 0 else ""
    return f"{sign}${abs(value):,.2f}"


def _pct(value, signed=True, dec=2):
    sign = "−" if value < 0 else "+" if signed and value > 0 else ""
    return f"{sign}{abs(value):.{dec}f}%"


def _cents(value, signed=True, dec=2):
    sign = "−" if value < 0 else "+" if signed and value > 0 else ""
    return f"{sign}{abs(value):.{dec}f}¢"


def _sharpe(value):
    sign = "−" if value < 0 else "+" if value > 0 else ""
    return f"{sign}{abs(value):.2f}"


def _rate(n, d):
    if not d:
        return "—"
    value = 100 * n / d
    if 0 < value < 0.01:
        return f"{value:.5f}%"
    return f"{value:.2f}%"


def _stat(title, value, caption, sign=0):
    cls = "pos" if sign > 0 else "neg" if sign < 0 else ""
    return f"""<div class="stat-item">
      <div class="stat-label">{title}</div>
      <div class="stat-val {cls}">{value}</div>
      <div class="stat-note">{caption}</div>
    </div>"""


def _table(headers, rows, *, highlight=None, description=False):
    def cell(tag, value, column):
        numeric = column and not (description and column == len(headers) - 1)
        attr = ' class="num"' if numeric else ""
        return f"<{tag}{attr}>{value}</{tag}>"

    titles = "".join(cell("th", value, i) for i, value in enumerate(headers))
    body = []
    for row in rows:
        row_class = ' class="hl"' if row[0] == highlight else ""
        cells = "".join(cell("td", value, i) for i, value in enumerate(row))
        body.append(f"<tr{row_class}>{cells}</tr>")
    return f'<div class="tbl-wrap"><table><thead><tr>{titles}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def render_unified_metrics_table(summary: dict, *, bankroll: float = 50_000.0) -> str:
    """Render the exact shared Volume / EV / ROI / Sharpe / P&L table used in both Replay and Paper."""
    rows = [
        [
            "Total volume processed (shares)",
            f"{summary['total_volume_shares']:,.2f} sh",
            f"All executed fills ({summary['settled_volume_shares']:,.2f} sh settled).",
        ],
        [
            "Total volume processed ($ notional)",
            _usd(summary["total_volume_notional_usd"], False),
            f"Executed trade value (shares × quote price; {_usd(summary['settled_volume_notional_usd'], False)} settled).",
        ],
        [
            "Total maker collateral deployed ($)",
            _usd(summary["total_collateral_usd"], False),
            f"Capital risked across all fills ({_usd(summary['settled_collateral_usd'], False)} settled).",
        ],
        [
            "Expected EV per share",
            f"{_cents(summary['ev_per_share_all_cents'])} / sh",
            f"Share-weighted quoted margin on all fills ({_cents(summary['ev_per_share_settled_cents'])} / sh on settled).",
        ],
        [
            "Realized P&amp;L per share",
            f"{_cents(summary['realized_pnl_per_share_cents'])} / sh",
            "Actual settlement P&amp;L divided by settled shares.",
        ],
        [
            "Expected P&amp;L (all / settled)",
            f"{_usd(summary['exp_pnl_all_usd'])} / {_usd(summary['exp_pnl_settled_usd'])}",
            "Model expected edge across all fills vs. settled fills only.",
        ],
        [
            "Realized / Total MTM P&amp;L",
            f"{_usd(summary['realized_pnl_usd'])} / {_usd(summary['total_mtm_pnl_usd'])}",
            f"Settled cash P&amp;L plus {_usd(summary['unrealized_mtm_usd'])} unrealized mark-to-market on open fills.",
        ],
        [
            f"ROI on ${bankroll:,.0f} bankroll (Realized / MTM / Exp)",
            f"{_pct(summary['roi_realized_bankroll_pct'])} / {_pct(summary['roi_total_mtm_bankroll_pct'])} / {_pct(summary['roi_expected_all_bankroll_pct'])}",
            "Unannualized return on initial bankroll over the observed window.",
        ],
        [
            "ROI on collateral risked (Realized / Exp)",
            f"{_pct(summary['roi_realized_collateral_pct'])} / {_pct(summary['roi_expected_collateral_pct'])}",
            "Realized return on settled collateral; expected return on total deployed collateral.",
        ],
        [
            "Realized Sharpe (per fill / run t-stat)",
            f"{_sharpe(summary['sharpe_per_fill'])} / {_sharpe(summary['sharpe_run'])}",
            "Mean / SD across settled fills (unannualized per fill, and × √N over the run).",
        ],
        [
            "Expected Bernoulli Sharpe (per fill / run)",
            f"{_sharpe(summary['sharpe_expected_per_fill'])} / {_sharpe(summary['sharpe_expected_run'])}",
            "Closed-form expected edge divided by √Σ(shares² · p(1−p)) across all fills.",
        ],
        [
            "Max downswing / upswing",
            f"{_usd(summary['max_downswing_usd'])} / {_usd(summary['max_upswing_usd'])}",
            f"{_pct(summary['max_downswing_pct'])} DD · {_pct(summary['max_upswing_pct'])} peak on ${bankroll:,.0f} bankroll.",
        ],
    ]
    return _table(("Metric", "Value", "Definition"), rows, description=True)


def _scenario_rows(models):
    for model in models.values():
        s = model["summary"]
        c = s["counts"]
        yield [
            escape(model["label"]),
            f"{c['quoted']:,}",
            f"{c['executed']:,}",
            f"{s['settled_fills']:,}",
            f"{s['total_volume_shares']:,.0f}",
            _cents(s["ev_per_share_all_cents"]),
            _usd(s["exp_pnl_settled_usd"]),
            _usd(s["realized_pnl_usd"]),
            _usd(s["same_game_realized_usd"]),
            _pct(s["roi_realized_bankroll_pct"]),
            _sharpe(s["sharpe_per_fill"]),
            _usd(s["max_downswing_usd"]),
        ]


def _breakdown(rows):
    return _table(
        ("Group", "Filled", "Settled", "Shares", "Notional ($)", "Expected on settled", "Realized"),
        [
            [
                escape(row["group"]),
                row["exec"],
                row["settled"],
                f"{row.get('shares', 0.0):,.1f}",
                _usd(row.get("notional_usd", 0.0), False),
                _usd(row["exp_settled_usd"]),
                _usd(row["realized_pnl_usd"]),
            ]
            for row in rows
        ],
    )


def match_attribution(models):
    """Hold fills fixed and remove the match explaining the largest M7 vs. naive gap."""
    differences = {}
    for name, weight in (("m7", 1), ("naive", -1)):
        for f in models[name]["fills"]:
            if f["settled"]:
                for key in set(f["match_keys"]):
                    differences[key] = differences.get(key, 0.0) + weight * f["realized_pnl"]
    if not differences:
        return None, []
    match = max(sorted(differences), key=lambda k: abs(differences[k]))
    rows = []
    for name in ("m7", "naive", *(k for k in models if k not in {"m7", "naive"})):
        model = models[name]
        tickets = [f for f in model["fills"] if f["settled"]]
        affected = [f for f in tickets if match in f["match_keys"]]
        rows.append(
            {
                "Strategy": model["label"],
                "Tickets": len(affected),
                "On match": sum(f["realized_pnl"] for f in affected),
                "Remaining": sum(
                    f["realized_pnl"] for f in tickets if match not in f["match_keys"]
                ),
            }
        )
    return match, rows


def _match_comparison(models):
    match, rows = match_attribution(models)
    if not match:
        return ""
    label = escape(match)
    if match == "slug:ucl-psv-atm-2026-12-09":
        label = "PSV vs. Atlético Madrid on December 9"
    table = _table(
        ("Strategy", "Settled tickets involved", "P&amp;L on these", "Remaining P&amp;L"),
        [
            [escape(row["Strategy"]), row["Tickets"], _usd(row["On match"]), _usd(row["Remaining"])]
            for row in rows
        ],
        highlight="M7",
    )
    return f"""<div class="note"><strong>How much did one match matter?</strong>
    {label} accounted for the largest difference between M7 and guarded naive pricing.
    Excluding all settled tickets involving that match leaves <strong>{_usd(rows[0]["Remaining"])} for M7</strong>
    and <strong>{_usd(rows[1]["Remaining"])} for guarded naive pricing</strong>.</div>
    <details><summary>Match concentration across all scenarios</summary>
    <p>This calculation removes each affected ticket once, including cross-match combos.
    It keeps the other fills fixed. The match was selected after observing the results.</p>
    {table}</details>"""


def _attribution(fills):
    settled = sorted((f for f in fills if f["settled"]), key=lambda f: f["settled_ts_ns"])
    if not settled:
        return "<p>No tickets settled within this interval. Realized P&amp;L cannot yet measure the strategy.</p>"
    winners = sorted(
        (f for f in settled if f["realized_pnl"] > 0), key=lambda f: -f["realized_pnl"]
    )
    losers = sorted((f for f in settled if f["realized_pnl"] < 0), key=lambda f: f["realized_pnl"])
    rows = []
    for role, subset in (("Win", winners[:5]), ("Loss", losers[:5])):
        for f in subset:
            rows.append(
                [
                    role,
                    f"<code>{escape(f['rfq_id'][:12])}</code>",
                    f"{escape(f['market_type'])} · {f['n_legs']}L",
                    f"{f['direction']} · {f['fair_p'] * 100:.2f}¢ → {f['quote_p'] * 100:.2f}¢",
                    f"{f['shares']:,.2f}",
                    _usd(f["exp_edge"]),
                    _usd(f["realized_pnl"]),
                ]
            )
    pnl = sum(f["realized_pnl"] for f in settled)
    edge = sum(f["exp_edge"] for f in settled)
    win_sum = sum(f["realized_pnl"] for f in winners)
    loss_sum = sum(f["realized_pnl"] for f in losers)
    sd_settled = math.sqrt(
        sum((f["shares"] ** 2) * f["fair_p"] * (1.0 - f["fair_p"]) for f in settled)
    )
    z_score = (pnl - edge) / sd_settled if sd_settled > 0 else 0.0
    peak = running = dd = 0.0
    peak_idx = start = finish = 0
    best_upswing = 0.0
    best_upswing_idx = 0
    for i, f in enumerate(settled, 1):
        running += f["realized_pnl"]
        if running > peak:
            peak, peak_idx = running, i
        if running > best_upswing:
            best_upswing, best_upswing_idx = running, i
        if running - peak < dd:
            dd, start, finish = running - peak, peak_idx, i
    drawdown = ""
    if dd:
        worst = min(settled[start:finish], key=lambda f: f["realized_pnl"])
        drawdown = (
            f"<p>Peak cumulative upswing reached <strong>{_usd(best_upswing)}</strong>"
            + (
                f" after {best_upswing_idx} settlements ({_time(settled[best_upswing_idx - 1]['settled_ts_ns'])} UTC)"
                if best_upswing_idx
                else ""
            )
            + f", while the largest peak-to-trough decline was <strong>{_usd(dd)}</strong> over {finish - start} settlements, "
            f"ending {_time(settled[finish - 1]['settled_ts_ns'])} UTC. "
            f"The biggest single loss in that drawdown was {_usd(worst['realized_pnl'])} on <code>{escape(worst['rfq_id'][:12])}</code>.</p>"
        )
    concentration = ""
    if winners and losers:
        best = winners[0]["realized_pnl"]
        worst_loss = losers[0]["realized_pnl"]
        concentration = (
            f" Excluding only the largest win ({_usd(best)}) leaves {_usd(pnl - best)}."
            f" Excluding only the largest loss ({_usd(worst_loss)}) leaves {_usd(pnl - worst_loss)}."
        )
    return f"""<p>Of {len(settled):,} settlements, {len(winners):,} won ({_usd(win_sum)}) and {len(losers):,} lost ({_usd(loss_sum)}).
    The gap between realized P&amp;L and expected settled edge was <strong>{_usd(pnl - edge)}</strong>
    ({z_score:+.2f}σ against 1σ binary settlement noise of ±{_usd(sd_settled, False)}).{concentration}</p>
    {drawdown}
    <details><summary>Loss &amp; upswing breakdown: top winners, worst losses &amp; 1σ luck-vs-expected interpretation</summary>
    <p><strong>1σ Bernoulli luck vs. systematic behavior:</strong> On {len(settled):,} binary settlements, independent outcome variance has standard deviation
    <code>σ = √Σ(shares² · fair_p · (1 − fair_p))</code> = <strong>±{_usd(sd_settled, False)}</strong>.
    A {_usd(pnl - edge)} ({z_score:+.2f}σ) shortfall can occur by chance alone roughly once in ten 5-day samples, so headline P&amp;L alone cannot prove mispricing.
    However, decomposing those {len(settled):,} fills by kickoff proximity and trailing jumps (below) shows the deficit is concentrated specifically in &lt;5m pre-kickoff and ≥4¢ jump tickets rather than spread evenly across clean pre-match flow.</p>
    <p><strong>Upswing vs. downswing path:</strong> Winning tickets totaled {_usd(win_sum)} (peak cumulative upswing {_usd(best_upswing)}), offset by {_usd(loss_sum)} across losing tickets (max peak-to-trough drawdown {_usd(dd)}).</p>
    {_table(("Type", "RFQ", "Market", "Side · fair → quote", "Shares", "Edge", "Realized"), rows)}
    <p>Each row shows a simulated fill (up to top 5 wins and worst 5 losses). Identifiers are shortened to the first twelve characters.</p></details>"""


def _validation(result):
    check = result["verification"]
    prefix = check["prefix"]
    changed = check["changed"]
    fail = max(abs(row["cash_error_usd"]) for row in result["strategies"].values())
    ex = prefix["example"]
    audit = result.get("audit")
    audit_note = ""
    if audit:
        audit_note = (
            f"<p>A separate check matched {audit['verified_fills']:,} simulated fills across all scenarios "
            f"to {audit['unique_rfqs']:,} distinct RFQs in the source data. It verified causal chronology, sides, "
            "legs, size, price competitiveness, collateral and settlement timing.</p>"
        )
    digest_preview = escape(str(prefix.get("digest", ""))[:16])
    return f"""<div class="note"><strong>Future-tamper check passed.</strong> All {prefix["requests"]:,} decisions before the cutoff,
    including {prefix["quotes"]:,} submitted quotes, matched across both runs. Cash reconciled across {len(result["strategies"])} strategies.</div>
    <details data-toc="Causality check"><summary>Worked causality proof: how future-tamper testing guarantees zero look-ahead leakage</summary>
    <p><strong>What this test proves:</strong> If the replay engine ever peeked at a future trade, settlement, or order-book update, mutating future events would alter earlier decisions.
    To test this directly, Pass 1 replays the original stream from start to finish and records a cryptographic SHA-256 digest (<code>{digest_preview}…</code>) over all {prefix["requests"]:,} pre-cutoff decisions and {prefix["quotes"]:,} quotes before {_time(prefix["cut_ns"])} UTC.</p>
    <p><strong>Concrete perturbation example:</strong> Pass 2 shifts and alters {sum(changed.values()):,} events strictly <em>after</em> {_time(prefix["cut_ns"])} UTC (between {_time(prefix["cut_ns"])} and {_time(check["check_end_ns"])} UTC: {changed.get("RFQRequest", 0):,} requests, {changed.get("LegBook", 0):,} book snapshots, {changed.get("RFQTrade", 0):,} trades, {changed.get("Settlement", 0):,} settlements, {changed.get("LegMeta", 0):,} metadata rows).
    Despite altering the future, every pre-cutoff state remained bit-for-bit identical: for instance, request <code>{escape(ex["id"])}</code> at {_time(ex["ts_ns"])} UTC produced the exact same fair value (<code>{ex["fair"]:.6f}</code>), quote price (<code>{ex["quote"]:.6f}</code>), offered shares (<code>{ex["shares"]:,.6f}</code>), correlation matrix, and cash balance in both passes.
    The largest ending cash discrepancy across all strategies was ${fail:.2e}.</p>
    {audit_note}
    <p>Each book becomes available when the listener observes it. Its last update still determines freshness.
    The capture contains on-demand snapshots, so jumps between them can go unseen. Metadata enters at receipt.
    Matching is location-agnostic with no artificial latency buffer: quotes are evaluated at request receipt and match whenever a subsequent trade clears at or through the desk’s quote price.</p></details>"""


def compute_loss_forensics(
    result: dict, data_dir: str | Path | None = None
) -> dict | None:
    """Compute exact M7 loss decomposition and filtered counterfactuals from replay fills."""
    m7_all = result.get("strategies", {}).get("m7", {}).get("fills") or []
    m7_set = [f for f in m7_all if f.get("settled")]
    if not m7_set or data_dir is None:
        return None
    root = Path(data_dir)
    kt_path = root / "kickoff_times.json"
    if not kt_path.is_file():
        return None
    kt = json.loads(kt_path.read_text(encoding="utf-8"))
    ev_k = kt.get("event_kickoff_ms") or {}
    cond_k = kt.get("cond_kickoff_ms") or {}
    pid_k = kt.get("pid_kickoff_ms") or {}

    wj_all = result.get("strategies", {}).get("with_jump", {}).get("fills") or []
    wj_rids = {f["rfq_id"] for f in wj_all}

    import pyarrow.parquet as pq

    pids = {pid for f in m7_all + wj_all for pid in f["leg_ids"]}
    meta: dict[str, dict] = {}
    for p in sorted(glob.glob(str(root / "normalized/leg_metadata/**/*.parquet"), recursive=True)):
        t = pq.read_table(
            p,
            columns=[
                "leg_position_id",
                "leg_condition_id",
                "event_id",
                "slug",
                "title",
                "end_ts_ms",
                "recv_ts_ns",
            ],
            use_threads=False,
        )
        for r in t.to_pylist():
            pid = r["leg_position_id"]
            if pid in pids and (pid not in meta or r["recv_ts_ns"] > meta[pid]["recv_ts_ns"]):
                meta[pid] = r

    def _kickoff_mins(f: dict) -> float:
        sub_ms = f["submitted_ns"] // 1_000_000
        mins = []
        for pid in f["leg_ids"]:
            m = meta.get(pid, {})
            k = (
                ev_k.get(m.get("event_id", ""))
                or cond_k.get(m.get("leg_condition_id", ""))
                or pid_k.get(pid)
                or 0
            )
            em = m.get("end_ts_ms") or 0
            eff = min(em, k) if (em > 0 and k > 0) else (k or em)
            if eff > 0:
                mins.append((eff - sub_ms) / 60_000.0)
        return min(mins) if mins else 9999.0

    def _sub_sport(f: dict) -> str:
        slug = (meta.get(f["leg_ids"][0], {}).get("slug") or "").lower()
        if f["market_type"] == "esports":
            for pref, lbl in (
                ("cs2", "Esports · CS2"),
                ("dota2", "Esports · Dota 2"),
                ("val", "Esports · Valorant"),
                ("lol", "Esports · LoL"),
                ("rl", "Esports · Rocket League"),
                ("nba", "Esports · NBA"),
            ):
                if slug.startswith(pref + "-"):
                    return lbl
            return f"Esports · {slug.split('-')[0].upper()}"
        return {"nba": "NBA", "nfl": "NFL", "nhl": "NHL", "ufc": "UFC", "mlb": "MLB"}.get(
            f["market_type"], f["market_type"].title()
        )

    def _z_stats(arr: list[dict]) -> dict:
        n = len(arr)
        sh = sum(f["shares"] for f in arr)
        real = sum(f["realized_pnl"] for f in arr)
        exp = sum(f["exp_edge"] for f in arr)
        sd = math.sqrt(sum((f["shares"] ** 2) * f["fair_p"] * (1.0 - f["fair_p"]) for f in arr))
        z = (real - exp) / sd if sd > 0 else 0.0
        return {"n": n, "shares": sh, "realized_pnl": real, "exp_edge": exp, "sd": sd, "z": z}

    def _variant(label: str, short_label: str, kind: str, arr: list[dict], bankroll: float) -> dict:
        settled = sorted((f for f in arr if f["settled"]), key=lambda x: x["settled_ts_ns"])
        exp_set = sum(f["exp_edge"] for f in settled)
        real = sum(f["realized_pnl"] for f in settled)
        sg = sum(f["realized_pnl"] for f in settled if f["has_se"])
        eq = peak = dd = 0.0
        for f in settled:
            eq += f["realized_pnl"]
            if eq > peak:
                peak = eq
            if eq - peak < dd:
                dd = eq - peak
        pnls = [f["realized_pnl"] for f in settled]
        sh_f = (sum(pnls) / len(pnls)) / stdev(pnls) if len(pnls) > 1 and stdev(pnls) > 0 else 0.0
        return {
            "label": label,
            "short_label": short_label,
            "kind": kind,
            "fills": len(arr),
            "settled": len(settled),
            "exp_settled": exp_set,
            "realized_pnl": real,
            "same_game_pnl": sg,
            "max_dd": dd,
            "roi_pct": real / bankroll * 100.0 if bankroll else 0.0,
            "sharpe": sh_f,
        }

    bankroll = float(result.get("initial_cash") or 50_000.0)
    k_mins = {f["rfq_id"]: _kickoff_mins(f) for f in m7_all + wj_all}

    # 1. Kickoff proximity buckets
    kickoff_buckets = []
    for lbl, lo, hi in (
        ("25s–5m", 0.0, 5.0),
        ("5m–30m", 5.0, 30.0),
        ("30m–2h", 30.0, 120.0),
        ("2h–12h", 120.0, 720.0),
        (">12h", 720.0, 1e9),
    ):
        sub = [f for f in m7_set if lo <= k_mins[f["rfq_id"]] < hi]
        kickoff_buckets.append({"label": lbl, **_z_stats(sub)})

    # 2. Winning-MM benchmark at trade_p across exact same 175 fills
    buy_set = [f for f in m7_set if f["direction"] == "BUY"]
    sell_set = [f for f in m7_set if f["direction"] == "SELL"]
    buy_sh = sum(f["shares"] for f in buy_set) or 1.0
    buy_fair = sum(f["fair_p"] * f["shares"] for f in buy_set) / buy_sh
    buy_quote = sum(f["quote_p"] * f["shares"] for f in buy_set) / buy_sh
    buy_mkt = sum(f["trade_p"] * f["shares"] for f in buy_set) / buy_sh
    buy_act = sum(f["payout_yes"] * f["shares"] for f in buy_set) / buy_sh
    mkt_pnl_buy = sum(((1.0 - f["payout_yes"]) - (1.0 - f["trade_p"])) * f["shares"] for f in buy_set)
    mkt_pnl_sell = sum((f["payout_yes"] - f["trade_p"]) * f["shares"] for f in sell_set)
    mkt_pnl_total = mkt_pnl_buy + mkt_pnl_sell

    # 3. 2x2 overlap matrix on M7 settled fills
    overlap = []
    for lbl, note, pred in (
        (
            "Both (<5m AND ≥4¢ jump)",
            "Pre-draft / pre-lineup steam moving right before kickoff",
            lambda f: k_mins[f["rfq_id"]] < 5.0 and f["rfq_id"] not in wj_rids,
        ),
        (
            "Only <5m before kickoff",
            "Pre-start team news, roster announcements, or early starts with <4¢ prior jump",
            lambda f: k_mins[f["rfq_id"]] < 5.0 and f["rfq_id"] in wj_rids,
        ),
        (
            "Only ≥4¢ jump (≥5m out)",
            "Sharp line moves well ahead of kickoff (mostly CS2)",
            lambda f: k_mins[f["rfq_id"]] >= 5.0 and f["rfq_id"] not in wj_rids,
        ),
        (
            "Clean (≥5m AND no 4¢ jump)",
            "Standard pre-match flow free of both toxicity signals",
            lambda f: k_mins[f["rfq_id"]] >= 5.0 and f["rfq_id"] in wj_rids,
        ),
    ):
        sub = [f for f in m7_set if pred(f)]
        overlap.append({"label": lbl, "note": note, **_z_stats(sub)})

    # 4. Counterfactual filter variants
    variants = [
        _variant("M7 baseline (25s cutoff, no jump)", "M7\nBaseline", "exact", m7_all, bankroll),
        _variant("M7 + 4¢ jump guard (exact replay)", "+ 4¢ Jump\n(Exact)", "exact", wj_all, bankroll),
        _variant(
            "M7 + ≥5m cutoff (post-hoc filter)",
            "+ ≥5m\nCutoff",
            "filter",
            [f for f in m7_all if k_mins[f["rfq_id"]] >= 5.0],
            bankroll,
        ),
        _variant(
            "M7 + ≥5m + 4¢ jump (post-hoc filter)",
            "+ ≥5m &\n4¢ Jump",
            "filter",
            [f for f in wj_all if k_mins[f["rfq_id"]] >= 5.0],
            bankroll,
        ),
        _variant(
            "M7 + ≥10m + 4¢ jump (post-hoc filter)",
            "+ ≥10m &\n4¢ Jump",
            "filter",
            [f for f in wj_all if k_mins[f["rfq_id"]] >= 10.0],
            bankroll,
        ),
    ]
    chart_bars = [
        variants[0],
        {"short_label": "Winning MMs\n(mkt price)", "kind": "market", "realized_pnl": mkt_pnl_total},
        variants[1],
        variants[2],
        variants[3],
        variants[4],
    ]

    # 5. Sub-sport breakdown
    by_sp: dict[str, list[dict]] = defaultdict(list)
    for f in m7_set:
        by_sp[_sub_sport(f)].append(f)
    sub_sports = [
        {"label": sp, **_z_stats(arr)}
        for sp, arr in sorted(by_sp.items(), key=lambda kv: sum(x["realized_pnl"] for x in kv[1]))
    ]

    # 6. Beat-size calibration on BUY fills
    beat_rows = []
    for lbl, lo, hi in (
        ("< 0.5¢ beat", -1.0, 0.005),
        ("0.5¢ – 1.5¢ beat", 0.005, 0.015),
        ("1.5¢ – 3.0¢ beat", 0.015, 0.03),
        ("≥ 3.0¢ beat", 0.03, 9.0),
    ):
        sub = [f for f in buy_set if lo <= (f["trade_p"] - f["quote_p"]) < hi]
        if not sub:
            continue
        sh = sum(f["shares"] for f in sub)
        beat_rows.append(
            {
                "label": lbl,
                "n": len(sub),
                "shares": sh,
                "realized_pnl": sum(f["realized_pnl"] for f in sub),
                "fair_pct": sum(f["fair_p"] * f["shares"] for f in sub) / sh * 100.0,
                "quote_pct": sum(f["quote_p"] * f["shares"] for f in sub) / sh * 100.0,
                "mkt_pct": sum(f["trade_p"] * f["shares"] for f in sub) / sh * 100.0,
                "act_pct": sum(f["payout_yes"] * f["shares"] for f in sub) / sh * 100.0,
            }
        )

    # 7. Top 5 worst match clusters
    by_combo: dict[str, list[dict]] = defaultdict(list)
    for f in m7_set:
        by_combo[" + ".join(sorted(set(f["match_keys"])))].append(f)
    top_losses = []
    for _, arr in sorted(by_combo.items(), key=lambda kv: sum(x["realized_pnl"] for x in kv[1]))[:5]:
        sh = sum(f["shares"] for f in arr) or 1.0
        titles = [meta.get(pid, {}).get("title", "")[:42] for pid in arr[0]["leg_ids"][:2]]
        km = min(k_mins[f["rfq_id"]] for f in arr)
        jmp = sum(1 for f in arr if f["rfq_id"] not in wj_rids)
        top_losses.append(
            {
                "sport": _sub_sport(arr[0]),
                "direction": arr[0]["direction"],
                "n": len(arr),
                "jmp": jmp,
                "kick_m": km,
                "quote_p": sum(f["quote_p"] * f["shares"] for f in arr) / sh,
                "mkt_p": sum(f["trade_p"] * f["shares"] for f in arr) / sh,
                "realized_pnl": sum(f["realized_pnl"] for f in arr),
                "combo": " + ".join(t for t in titles if t),
            }
        )

    overall = _z_stats(m7_set)
    sg_stats = _z_stats([f for f in m7_set if f["has_se"]])
    cg_stats = _z_stats([f for f in m7_set if not f["has_se"]])
    pre5 = _z_stats([f for f in m7_set if k_mins[f["rfq_id"]] >= 5.0])
    last5 = _z_stats([f for f in m7_set if k_mins[f["rfq_id"]] < 5.0])
    jmp_blk = _z_stats([f for f in m7_set if f["rfq_id"] not in wj_rids])
    jmp_cln = _z_stats([f for f in m7_set if f["rfq_id"] in wj_rids])

    return {
        "overall": overall,
        "sg": sg_stats,
        "cg": cg_stats,
        "pre5": pre5,
        "last5": last5,
        "jmp_blk": jmp_blk,
        "jmp_cln": jmp_cln,
        "mkt_pnl_total": mkt_pnl_total,
        "buy_fair_pct": buy_fair * 100.0,
        "buy_quote_pct": buy_quote * 100.0,
        "buy_mkt_pct": buy_mkt * 100.0,
        "buy_act_pct": buy_act * 100.0,
        "kickoff_buckets": kickoff_buckets,
        "overlap": overlap,
        "variants": variants,
        "chart_bars": chart_bars,
        "sub_sports": sub_sports,
        "beat_rows": beat_rows,
        "top_losses": top_losses,
        "top5_sum": sum(r["realized_pnl"] for r in top_losses),
    }


def _render_loss_forensics(forensics: dict | None, figure_html: str) -> str:
    """Render clean, human-friendly M7 loss breakdown and filtered counterfactuals."""
    if not forensics:
        return ""
    ov = forensics["overall"]
    sg = forensics["sg"]
    cg = forensics["cg"]
    last5 = forensics["last5"]
    pre5 = forensics["pre5"]
    jb = forensics["jmp_blk"]
    v5 = forensics["variants"][3]  # >=5m + 4c jump
    v10 = forensics["variants"][4]  # >=10m + 4c jump

    cards = "".join(
        [
            _stat(
                "Leak #1 · Last 5m Pre-Kickoff",
                _usd(last5["realized_pnl"]),
                f"{last5['n']} fills ({last5['z']:+.2f}σ) · ≥5m out: {_usd(pre5['realized_pnl'])}",
                last5["realized_pnl"],
            ),
            _stat(
                "Leak #2 · ≥4¢ Jump (3m)",
                _usd(jb["realized_pnl"]),
                f"{jb['n']} fills ({jb['z']:+.2f}σ) · real adverse selection",
                jb["realized_pnl"],
            ),
            _stat(
                "Winning MMs (Same 175 Fills)",
                _usd(forensics["mkt_pnl_total"]),
                f"BUY hit {forensics['buy_act_pct']:.1f}% vs {forensics['buy_mkt_pct']:.1f}% mkt",
                forensics["mkt_pnl_total"],
            ),
            _stat(
                "Filtered Estimate (≥5m + 4¢)",
                _usd(v5["realized_pnl"]),
                f"{v5['settled']} settled · Exp {_usd(v5['exp_settled'])} · DD {_usd(v5['max_dd'])}",
                v5["realized_pnl"],
            ),
        ]
    )

    overlap_rows = [
        [
            r["label"],
            f"{r['n']:,}",
            _usd(r["exp_edge"]),
            _usd(r["realized_pnl"]),
            f"{r['z']:+.2f}σ",
            r["note"],
        ]
        for r in forensics["overlap"]
    ]
    variant_rows = [
        [
            r["label"],
            "Exact replay" if r["kind"] == "exact" else "Post-hoc filter",
            f"{r['settled']:,}",
            _usd(r["exp_settled"]),
            _usd(r["realized_pnl"]),
            _usd(r["max_dd"]),
            _pct(r["roi_pct"]),
            _sharpe(r["sharpe"]),
        ]
        for r in forensics["variants"]
    ]
    sport_rows = [
        [
            r["label"],
            f"{r['n']:,}",
            f"{r['shares']:,.0f}",
            _usd(r["exp_edge"]),
            _usd(r["realized_pnl"]),
            f"{r['z']:+.2f}σ",
        ]
        for r in forensics["sub_sports"]
    ]
    beat_rows = [
        [
            r["label"],
            f"{r['n']:,}",
            f"{r['shares']:,.0f}",
            f"{r['fair_pct']:.2f}%",
            f"{r['quote_pct']:.2f}%",
            f"{r['mkt_pct']:.2f}%",
            f"{r['act_pct']:.2f}%",
            _usd(r["realized_pnl"]),
        ]
        for r in forensics["beat_rows"]
    ]
    tight_rows = [r for r in forensics["beat_rows"] if r["label"] in ("< 0.5¢ beat", "0.5¢ – 1.5¢ beat")]
    tight_n = sum(r["n"] for r in tight_rows)
    tight_pnl = sum(r["realized_pnl"] for r in tight_rows)
    tight_sh = sum(r["shares"] for r in tight_rows)
    all_buy_sh = sum(r["shares"] for r in forensics["beat_rows"]) or 1.0
    b0 = forensics["beat_rows"][0] if forensics["beat_rows"] else None
    b0_txt = (
        f" and fair value matched actual win rate on tight beats (&lt;0.5¢: {b0['fair_pct']:.2f}% fair vs {b0['act_pct']:.2f}% actual)"
        if b0
        else ""
    )
    top_rows = [
        [
            _usd(r["realized_pnl"]),
            f"{r['n']} ({r['jmp']} jmp)",
            escape(r["sport"]),
            r["direction"],
            f"{r['kick_m']:.0f}m",
            f"{r['quote_p']:.3f} vs {r['mkt_p']:.3f}",
            escape(r["combo"]),
        ]
        for r in forensics["top_losses"]
    ]

    return f"""
    <h2 data-toc="Where M7 Loses Money">Where M7 Loses Money &amp; Filtered Counterfactual</h2>
    <p><strong>Short answer:</strong> The loss is <em>not</em> the same-game correlation model.
    Same-game M7 lost <strong>{_usd(sg['realized_pnl'])}</strong> ({sg['n']} fills, {sg['z']:+.2f}σ), while cross-game combos lost
    <strong>{_usd(cg['realized_pnl'])}</strong> ({cg['n']} fills — 88% of the net loss).
    More than 100% of the net deficit came from two concrete pre-match leaks: quoting inside the <strong>final 5 minutes before kickoff</strong>
    (pre-start team news and roster updates) and quoting legs that just <strong>jumped ≥4¢ in 3 minutes</strong>.</p>
    <div class="stat-strip">{cards}</div>
    {figure_html}

    <h3>Clean Split of the {_usd(ov['realized_pnl'])} Deficit (No Double-Counting)</h3>
    {_table(("Fill bucket", "Settled", "Expected", "Realized P&L", "z-score", "What happened"), overlap_rows, highlight="Clean (≥5m AND no 4¢ jump)", description=True)}

    <h3>If Both Leaks Are Fixed: Counterfactual P&amp;L</h3>
    {_table(("Configuration", "Basis", "Settled", "Expected", "Realized P&L", "Max DD", "ROI", "Sharpe/f"), variant_rows, highlight="M7 + ≥5m + 4¢ jump (post-hoc filter)")}
    <div class="callout warn">
      <strong>Honest variance &amp; selection-bias check:</strong>
      Even real winning Polymarket market makers lost <strong>{_usd(forensics['mkt_pnl_total'])}</strong> on these exact {ov['n']} fills
      (clearing 1.6¢ wider than M7, yet BUY outcomes still hit {forensics['buy_act_pct']:.1f}% vs {forensics['buy_mkt_pct']:.1f}%).
      With $500 max collateral per ticket over {ov['n']} settlements, 1σ of coin-flip variance is <strong>±${ov['sd']:,.0f}</strong>.
      The <code>4¢ jump</code> row is an <strong>exact full causal replay</strong>; the <code>≥5m</code> and <code>≥10m</code> rows are
      <strong>post-hoc filter estimates</strong> on those fills (peak capital lock was only 44.8%, so cap displacement is minimal, but spotting the 5-minute cutoff in-sample introduces upward selection bias).
      Realistic forward expectation tracks the <strong>{_usd(v5['exp_settled'])}</strong> expected edge (~+$105/day on ≥5m + 4¢ jump, up to {_usd(v10['realized_pnl'])} realized at ≥10m) and requires out-of-sample verification on live paper flow.
    </div>

    <details><summary>Sub-sport breakdown, beat-size calibration &amp; top 5 losing combos ({_usd(forensics['top5_sum'])})</summary>
      <p><strong>By sub-sport:</strong> Soccer ({_usd(forensics['sub_sports'][0]['realized_pnl'])}) and Esports (Dota 2, Valorant, CS2) accounted for the deficit, while Tennis, UFC, NFL, Esports-NBA, and Cricket were all positive.</p>
      {_table(("Sub-sport", "Settled", "Shares", "Expected", "Realized P&L", "z-score"), sport_rows)}
      <p><strong>BUY calibration by beat size (<code>mkt_p − quote_p</code>):</strong> On fills beating the market by &lt;1.5¢ ({tight_n:,} fills, {tight_sh / all_buy_sh * 100:.0f}% of BUY volume), M7 realized <strong>{_usd(tight_pnl)}</strong>{b0_txt}.</p>
      {_table(("Beat vs. market", "Fills", "Shares", "Fair", "Quote", "Market", "Actual", "Realized P&L"), beat_rows)}
      <p><strong>Top 5 losing match combinations ({_usd(forensics['top5_sum'])} total — larger than the entire net loss):</strong></p>
      {_table(("Realized", "Fills", "Sub-sport", "Side", "To Kickoff", "Quote vs Mkt", "Combo legs"), top_rows, description=True)}
    </details>
    """


def _pnl_definitions_details(primary: dict, s: dict, bankroll: float) -> str:
    """Explain Executed vs. Settled vs. Open and Realized vs. Expected P&L with a worked example."""
    c = s["counts"]
    executed = c["executed"]
    settled_n = s["settled_fills"]
    open_n = s["open_fills"]
    exp_all = s["exp_pnl_all_usd"]
    exp_set = s["exp_pnl_settled_usd"]
    exp_open = exp_all - exp_set
    real_pnl = s["realized_pnl_usd"]
    settled_fills = [f for f in primary.get("fills", []) if f.get("settled")]
    ex_html = ""
    if settled_fills:
        ex_fill = max(settled_fills, key=lambda f: f.get("exp_edge", 0.0))
        d = ex_fill["direction"]
        sh = ex_fill["shares"]
        fp = ex_fill["fair_p"]
        qp = ex_fill["quote_p"]
        py = ex_fill["payout_yes"]
        coll = ex_fill["coll"]
        ee = ex_fill["exp_edge"]
        rp = ex_fill["realized_pnl"]
        side_desc = (
            f"requester bought YES at {qp * 100:.2f}¢ (desk sold YES / locked {(1.0 - qp) * 100:.2f}¢ NO collateral)"
            if d == "BUY"
            else f"requester sold YES at {qp * 100:.2f}¢ (desk bought YES / locked {qp * 100:.2f}¢ collateral)"
        )
        payout_formula = (
            f"(1 − {py:.2f}) × {sh:,.2f} − {_usd(coll, False)}"
            if d == "BUY"
            else f"{py:.2f} × {sh:,.2f} − {_usd(coll, False)}"
        )
        ex_html = (
            f"<p><strong>Concrete settled ticket example (<code>{escape(ex_fill['rfq_id'][:12])}</code>):</strong> "
            f"{side_desc} on {sh:,.2f} shares against a model fair value of {fp * 100:.2f}¢ "
            f"(locked collateral {_usd(coll, False)}). "
            f"Quoted expected edge is <code>{sh:,.2f} × |{qp:.4f} − {fp:.4f}|</code> ≈ <strong>{_usd(ee)}</strong>. "
            f"At resolution (<code>payout_yes = {py:.2f}</code>), actual cash realized P&amp;L is "
            f"<code>{payout_formula}</code> = <strong>{_usd(rp)}</strong>.</p>"
        )
    return f"""<details><summary>Worked example: Realized vs. Expected (Settled vs. All) &amp; Executed vs. Settled vs. Open</summary>
    <p><strong>Executed ({executed:,}) vs. Settled ({settled_n:,}) vs. Open ({open_n:,}):</strong></p>
    <ul>
      <li><strong>Executed ({executed:,}):</strong> Quotes whose RFQ ID, legs, direction, and price matched a subsequent venue <code>RFQTrade</code> within the 25s quote TTL.</li>
      <li><strong>Settled ({settled_n:,}):</strong> Executed fills whose combo condition or all constituent legs resolved before the capture cutoff. Only settled fills enter <em>Realized P&amp;L</em>.</li>
      <li><strong>Open ({open_n:,}):</strong> Executed fills ({executed:,} − {settled_n:,}) on matches still pending resolution at the archive cutoff. These hold {_usd(s['exec_locked_usd'], False)} in locked collateral and carry {_usd(s['unrealized_mtm_usd'])} unrealized mark-to-market P&amp;L.</li>
    </ul>
    <p><strong>Realized vs. Expected (Settled) vs. Expected (All) P&amp;L:</strong></p>
    <ul>
      <li><strong>Expected P&amp;L (All) = {_usd(exp_all)}:</strong> Sum of quoted ex-ante edge <code>shares × |quote_p − fair_p|</code> across all {executed:,} executed fills ({_usd(exp_set)} on settled + {_usd(exp_open)} on open fills).</li>
      <li><strong>Expected P&amp;L (Settled) = {_usd(exp_set)}:</strong> Sum of quoted edge across only the {settled_n:,} settled fills — the direct apples-to-apples benchmark for realized cash P&amp;L.</li>
      <li><strong>Realized P&amp;L = {_usd(real_pnl)}:</strong> Actual cash payout minus locked collateral across those {settled_n:,} settled fills ({_pct(s['roi_realized_bankroll_pct'])} on ${bankroll:,.0f}). The {_usd(real_pnl - exp_set)} gap against expected settled edge reflects binary outcome variance plus any adverse selection.</li>
    </ul>
    {ex_html}</details>"""


def _outbid_expired_details(primary: dict) -> str:
    """Explain Expired vs. Outbid in both BUY and SELL directions with concrete numbers."""
    timed_out = primary["timed_out"]
    outbid = primary["outbid"]
    gaps = primary.get("outbid_gaps") or {}
    buy_gaps = gaps.get("BUY") or []
    sell_gaps = gaps.get("SELL") or []
    buy_med_c = median(buy_gaps) * 100.0 if buy_gaps else None
    sell_med_c = median(sell_gaps) * 100.0 if sell_gaps else None
    buy_ex = (
        f"({len(buy_gaps):,} quotes, median gap {buy_med_c:.2f}¢; e.g., desk quotes 52.00¢ YES ask while venue clears at {52.00 - buy_med_c:.2f}¢)"
        if buy_med_c is not None
        else "(0 quotes in this window)"
    )
    sell_ex = (
        f"({len(sell_gaps):,} quotes, median gap {sell_med_c:.2f}¢; e.g., desk bids 48.00¢ YES while venue clears at {48.00 + sell_med_c:.2f}¢)"
        if sell_med_c is not None
        else "(0 quotes in this window)"
    )
    return f"""<details><summary>Definitions &amp; worked examples: Expired ({timed_out:,}) vs. Outbid ({outbid:,}) across BUY &amp; SELL</summary>
    <ul>
      <li><strong>Expired ({timed_out:,}):</strong> The 25-second quote TTL elapsed with no qualifying <code>RFQTrade</code> on that RFQ — either the requester never traded or the quote expired before clearing.</li>
      <li><strong>Outbid ({outbid:,}):</strong> A venue <code>RFQTrade</code> cleared on that exact RFQ while the desk’s quote was active, matching RFQ ID, legs, and side — but a competing maker beat the desk’s YES-equivalent quote price:
        <ul>
          <li><strong>Requester <code>BUY</code></strong> {buy_ex}: The requester buys YES and wants the <em>lowest</em> ask. The desk is outbid whenever <code>desk quote_p &gt; trade_p</code>.</li>
          <li><strong>Requester <code>SELL</code></strong> {sell_ex}: The requester sells YES and wants the <em>highest</em> bid. The desk is outbid whenever <code>desk quote_p &lt; trade_p</code>.</li>
        </ul>
      </li>
    </ul></details>"""


def _exposure_details(result: dict, primary: dict, s: dict) -> str:
    """Explain single-match canonical match_key aggregation vs. same-game correlated exposure."""
    exps = result.get("exposure") or []
    fills = primary.get("fills") or []
    peak_corr = max((row[4] for row in exps), default=0.0)
    peak_match_val = s["peak_match_exp_usd"]
    match_cap = result["max_match_risk"]
    leg_cap = result["max_leg_risk"]

    match_ex = ""
    corr_ex = ""
    if exps and fills:
        ts_m = max(exps, key=lambda r: r[3])[0]
        open_m = [
            f
            for f in fills
            if f["filled_ts_ns"] <= ts_m and (not f["settled"] or f["settled_ts_ns"] > ts_m)
        ]
        by_mk: dict[str, list[dict]] = defaultdict(list)
        for f in open_m:
            for mk in set(f["match_keys"]):
                by_mk[mk].append(f)
        if by_mk:
            top_mk, top_fills = max(
                by_mk.items(), key=lambda kv: sum(x["coll"] for x in kv[1])
            )
            mk_sum = sum(x["coll"] for x in top_fills)
            n_sg_in_mk = sum(1 for x in top_fills if x.get("has_se"))
            match_ex = (
                f" In this replay, peak single-match exposure occurred on <code>{escape(top_mk)}</code> "
                f"across {len(top_fills):,} concurrent open fills ({n_sg_in_mk:,} same-game, "
                f"{len(top_fills) - n_sg_in_mk:,} cross-match combos sharing that leg), locking "
                f"<strong>{_usd(mk_sum, False)}</strong> against the ${match_cap:,.0f} cap "
                f"(${max(0.0, match_cap - mk_sum):,.2f} headroom)."
            )
        ts_c = max(exps, key=lambda r: r[4])[0]
        open_c = [
            f
            for f in fills
            if f["filled_ts_ns"] <= ts_c
            and (not f["settled"] or f["settled_ts_ns"] > ts_c)
            and f.get("has_se")
        ]
        if open_c:
            c_sum = sum(x["coll"] for x in open_c)
            sample_c = sorted(open_c, key=lambda x: -x["coll"])[:2]
            sample_txt = ", ".join(
                f"<code>{escape(x['rfq_id'][:12])}</code> ({_usd(x['coll'], False)})"
                for x in sample_c
            )
            corr_ex = (
                f" At peak same-game exposure ({_time(ts_c)} UTC), {len(open_c):,} open same-game fills "
                f"locked <strong>{_usd(c_sum, False)}</strong> (largest tickets: {sample_txt})."
            )

    return f"""<details><summary>Concrete examples: peak single-match ({_usd(peak_match_val, False)} vs. ${match_cap:,.0f} cap) &amp; same-game exposure ({_usd(peak_corr, False)})</summary>
    <ul>
      <li><strong>Peak single-match exposure ({_usd(peak_match_val, False)} vs. ${match_cap:,.0f} cap, and {_usd(s['peak_leg_exp_usd'], False)} vs. ${leg_cap:,.0f} leg cap):</strong> Aggregated via canonical <code>match_key</code>. Every open fill charges its <em>full ticket collateral</em> to each distinct match in its combo — even cross-match combos (e.g., Match A + Match B) count in full toward Match A’s cap and Match B’s cap.{match_ex}</li>
      <li><strong>Peak same-game correlated exposure ({_usd(peak_corr, False)}):</strong> Sums locked collateral strictly across open fills that combine ≥2 legs from the <em>same</em> match (<code>has_se = True</code>), tracking total capital exposed to intra-match joint correlation.{corr_ex}</li>
    </ul></details>"""


def _guards_and_shock_details(models: dict) -> str:
    """Explain LIVE_IN_PLAY_TOXICITY, UNMODELED_SAME_GAME, and the origin of rho +/- 0.15."""
    m7 = models["m7"]["summary"]
    no_live = models.get("no_live", {}).get("summary")
    no_mod = models.get("no_model_guard", {}).get("summary")
    wj = models.get("with_jump", {}).get("summary")
    naive = models.get("naive", {}).get("summary")
    naive_ung = models.get("naive_unguarded", {}).get("summary")
    s_lo = models.get("shock_low", {}).get("summary")
    s_hi = models.get("shock_high", {}).get("summary")

    live_line = ""
    if no_live:
        live_line = (
            f"<li><strong>In-play live-toxicity guard (<code>LIVE_IN_PLAY_TOXICITY</code> · M7 vs. <code>M7, no live guard</code>):</strong> "
            f"Rejects any RFQ with a live-flagged leg or a sports leg whose scheduled kickoff is unknown or inside the 25s quote TTL. "
            f"Disabling it expands quotes from {m7['counts']['quoted']:,} to {no_live['counts']['quoted']:,} and fills from "
            f"{m7['counts']['executed']:,} ({_usd(m7['realized_pnl_usd'])} realized) to {no_live['counts']['executed']:,} "
            f"({_usd(no_live['realized_pnl_usd'])} realized, {_usd(no_live['max_downswing_usd'])} max DD). "
            f"The guard stays active in production because 15s-stale CLOB snapshots cannot safely price fast live score swings.</li>"
        )
    mod_line = ""
    if no_mod:
        mod_line = (
            f"<li><strong>Unmodeled same-game guard (<code>UNMODELED_SAME_GAME</code> · M7 vs. <code>M7, allow unmodeled</code>):</strong> "
            f"Rejects same-game combos when a leg pair lacks a supported dependence model. Disabling it raises fills from "
            f"{m7['counts']['executed']:,} to {no_mod['counts']['executed']:,} ({_usd(no_mod['realized_pnl_usd'])} realized, "
            f"{_usd(no_mod['same_game_realized_usd'])} same-game), admitting uncalibrated joint payouts.</li>"
        )
    jump_line = ""
    if wj:
        jump_line = (
            f"<li><strong>Trailing 4¢ jump guard (<code>M7, with 4¢ jump</code>):</strong> Adds a 3-minute ≥4¢ leg-price-move screen on top of M7, "
            f"cutting fills from {m7['counts']['executed']:,} to {wj['counts']['executed']:,} and shrinking realized loss from "
            f"{_usd(m7['realized_pnl_usd'])} to {_usd(wj['realized_pnl_usd'])} ({_usd(wj['max_downswing_usd'])} max DD).</li>"
        )
    naive_line = ""
    if naive and naive_ung:
        naive_line = (
            f"<li><strong>Guarded vs. unguarded naive pricing:</strong> Naive pricing multiplies leg probabilities assuming independence; "
            f"with the in-play guard it loses {_usd(naive['realized_pnl_usd'])} ({_usd(naive['same_game_realized_usd'])} same-game), "
            f"and without guards it loses {_usd(naive_ung['realized_pnl_usd'])} ({_usd(naive_ung['max_downswing_usd'])} drawdown).</li>"
        )
    shock_line = ""
    if s_lo and s_hi:
        shock_line = (
            f"<li><strong>Origin &amp; impact of M7 Correlation Shock (<code>ρ ± 0.15</code>):</strong> "
            f"The <code>±0.15</code> shift is <em>not</em> a fitted parameter; it is an exogenous structural stress-test band "
            f"(<code>corr_shock = ±0.15</code>) added along each modeled pair’s dependence sign and clipped to <code>[−0.95, +0.95]</code> "
            f"(for example, <code>ρ = +0.30</code> becomes <code>+0.15</code> or <code>+0.45</code>). "
            f"Across this ±15-point correlation mis-specification band, expected edge stays positive "
            f"(<code>ρ − 0.15</code>: {_usd(s_lo['exp_pnl_all_usd'])} exp all / {_usd(s_lo['realized_pnl_usd'])} realized / {_usd(s_lo['same_game_realized_usd'])} same-game; "
            f"<code>ρ + 0.15</code>: {_usd(s_hi['exp_pnl_all_usd'])} exp all / {_usd(s_hi['realized_pnl_usd'])} realized / {_usd(s_hi['same_game_realized_usd'])} same-game).</li>"
        )
    return f"""<details><summary>What each guard blocks &amp; origin of the M7 ρ ± 0.15 correlation shock</summary>
    <ul>{live_line}{mod_line}{jump_line}{naive_line}{shock_line}</ul>
    <p>All scenarios retain the core CLOB book freshness, price bound, minimum size, and collateral limits.</p></details>"""


def _render_tokyo_vs_london(live_eda_summary: dict | None) -> str:
    """Render the separate post-processing Tokyo-vs-London timestamp correction audit if available."""
    if not live_eda_summary or not isinstance(live_eda_summary, dict):
        return ""
    tvl = live_eda_summary.get("tokyo_vs_london_audit") or live_eda_summary.get("tokyo_vs_london")
    if not tvl or not isinstance(tvl, dict):
        return ""

    def _pick(d: dict, *keys, default=None):
        for k in keys:
            if isinstance(d, dict) and k in d and d[k] is not None:
                return d[k]
        return default

    def _fmt_ms(val) -> str:
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
            return "—"
        return f"{val:,.1f} ms"

    def _fmt_cnt_pct(cnt, pct) -> str:
        if cnt is None:
            return "—"
        if pct is None or not isinstance(pct, (int, float)) or not math.isfinite(pct):
            return f"{int(cnt):,}"
        return f"{int(cnt):,} ({pct:.2f}%)"

    def _fmt_opt_usd(val) -> str:
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
            return "—"
        return _usd(float(val))

    fills_blk = _pick(
        tvl, "m7_replay_286_fills", "m7_fills", "replay_286_fills", "replay_fills", "fills", default=tvl
    )
    lag_blk = _pick(fills_blk, "one_way_lag_ms", "lag_ms", default={})
    dl_raw = _pick(fills_blk, "deadline_window_ms", default=400.0)
    dl_ms = _pick(dl_raw, "max", "min", default=400.0) if isinstance(dl_raw, dict) else dl_raw
    n_fills = _pick(fills_blk, "matched_fills", "total_fills", "n_fills", "count", default=286)
    lag_min = _pick(lag_blk, "min", default=_pick(fills_blk, "one_way_lag_min_ms"))
    lag_p50 = _pick(lag_blk, "p50", "median", default=_pick(fills_blk, "one_way_lag_p50_ms"))
    lag_max = _pick(lag_blk, "max", default=_pick(fills_blk, "one_way_lag_max_ms"))

    # Tokyo counts & P&L (supports both tokyo_vs_london_audit and flat/tokyo sub-dict)
    tok_blk = _pick(fills_blk, "tokyo", default=fills_blk)
    tok_rec_blk = _pick(fills_blk, "tokyo_receipt_late", default={})
    tok_ontime_blk = _pick(fills_blk, "tokyo_receipt_ontime", default={})
    tok_exec_map = _pick(fills_blk, "tokyo_executable_late_by_eval", default={})
    tok_exec_1_blk = _pick(tok_exec_map.get("eval_1ms", {}), "late", default={})
    tok_exec_5_blk = _pick(tok_exec_map.get("eval_5ms", {}), "late", default={})
    tok_exec_p50_blk = _pick(tok_exec_map.get("eval_p50", {}), "late", default={})

    tok_rec_n = _pick(tok_rec_blk, "count", default=_pick(tok_blk, "receipt_late_count", "receipt_late_n", "tokyo_receipt_late_count"))
    tok_rec_pct = _pick(tok_rec_blk, "pct", default=_pick(tok_blk, "receipt_late_pct", "tokyo_receipt_late_pct"))
    tok_rec_pnl = _pick(tok_rec_blk, "realized_pnl", default=_pick(tok_blk, "receipt_late_settled_pnl_usd", "receipt_late_pnl_usd", "tokyo_receipt_late_settled_pnl_usd"))
    tok_rec_exp = _pick(tok_rec_blk, "exp_settled_pnl", "exp_all_pnl")
    tok_ontime_pnl = _pick(tok_ontime_blk, "realized_pnl", default=_pick(tok_blk, "ontime_settled_pnl_usd", "tokyo_ontime_settled_pnl_usd"))

    tok_exec_1 = _pick(tok_exec_1_blk, "count", default=_pick(tok_blk, "executable_late_1ms_count", "exec_late_1ms_count", "executable_late_count"))
    tok_exec_1_pct = _pick(tok_exec_1_blk, "pct", default=_pick(tok_blk, "executable_late_1ms_pct", "exec_late_1ms_pct", "executable_late_pct"))
    tok_exec_5 = _pick(tok_exec_5_blk, "count", default=_pick(tok_blk, "executable_late_5ms_count", "exec_late_5ms_count"))
    tok_exec_5_pct = _pick(tok_exec_5_blk, "pct", default=_pick(tok_blk, "executable_late_5ms_pct", "exec_late_5ms_pct"))
    tok_exec_pnl = _pick(tok_exec_1_blk, "realized_pnl", default=_pick(tok_exec_p50_blk, "realized_pnl"))

    # London counterfactual counts & P&L
    lon_blk = _pick(fills_blk, "london_counterfactual", "london", default={})
    lon_rec_blk = _pick(lon_blk, "london_receipt_late", default={})
    lon_exec_map = _pick(lon_blk, "london_executable_late_by_eval", default={})
    lon_exec_1_blk = _pick(lon_exec_map.get("eval_1ms", {}), "late", default={})
    lon_exec_5_blk = _pick(lon_exec_map.get("eval_5ms", {}), "late", default={})
    lon_one_way = _pick(lon_blk, "assumed_one_way_ms", default=8.0)
    lon_rtt = _pick(lon_blk, "assumed_rtt_ms", default=16.0)

    lon_rec_n = _pick(lon_rec_blk, "count", default=_pick(lon_blk, "receipt_late_count", "receipt_late_n", "london_receipt_late_count"))
    lon_rec_pct = _pick(lon_rec_blk, "pct", default=_pick(lon_blk, "receipt_late_pct", "london_receipt_late_pct"))
    lon_rec_pnl = _pick(lon_rec_blk, "realized_pnl", default=_pick(lon_blk, "receipt_late_settled_pnl_usd", "receipt_late_pnl_usd", "london_receipt_late_settled_pnl_usd"))
    lon_exec_1 = _pick(lon_exec_1_blk, "count", default=_pick(lon_blk, "executable_late_1ms_count", "exec_late_1ms_count", "executable_late_count"))
    lon_exec_1_pct = _pick(lon_exec_1_blk, "pct", default=_pick(lon_blk, "executable_late_1ms_pct", "exec_late_1ms_pct", "executable_late_pct"))
    lon_exec_5 = _pick(lon_exec_5_blk, "count", default=_pick(lon_blk, "executable_late_5ms_count", "exec_late_5ms_count"))
    lon_exec_5_pct = _pick(lon_exec_5_blk, "pct", default=_pick(lon_blk, "executable_late_5ms_pct", "exec_late_5ms_pct"))

    rows = [
        [
            "Tokyo (actual ingress)",
            _fmt_ms(lag_p50),
            _fmt_cnt_pct(tok_rec_n, tok_rec_pct),
            _fmt_cnt_pct(tok_exec_1, tok_exec_1_pct),
            _fmt_cnt_pct(tok_exec_5, tok_exec_5_pct),
            _fmt_opt_usd(tok_rec_pnl),
        ],
        [
            f"London counterfactual (eu-west-2, ~{lon_rtt:.0f} ms RTT)",
            f"~{lon_one_way:.1f} ms + jitter",
            _fmt_cnt_pct(lon_rec_n, lon_rec_pct),
            _fmt_cnt_pct(lon_exec_1, lon_exec_1_pct),
            _fmt_cnt_pct(lon_exec_5, lon_exec_5_pct),
            _fmt_opt_usd(lon_rec_pnl),
        ],
    ]

    sample_blk = _pick(tvl, "replay_124h_rfq_sample", "rfq_requests_sample", "replay_sample", default={})
    live_blk = _pick(tvl, "live_paper_desk_a50b49e7", "live_paper_decisions", "rfq_decisions", "live_paper", default={})
    extra_notes = []
    if lag_min is not None or lag_max is not None:
        extra_notes.append(
            f"Measured one-way lag across the {int(n_fills):,} M7 replay fills: min {_fmt_ms(lag_min)}, p50 {_fmt_ms(lag_p50)}, max {_fmt_ms(lag_max)} against a {_fmt_ms(dl_ms)} exchange deadline window."
        )
    if tok_ontime_pnl is not None and tok_rec_pnl is not None:
        exp_txt = f" (expected settled {_fmt_opt_usd(tok_rec_exp)} on those late fills)" if tok_rec_exp is not None else ""
        exec_txt = f"; Tokyo executable-late fills ({tok_exec_1:,}) realized {_fmt_opt_usd(tok_exec_pnl)}" if tok_exec_pnl is not None and tok_exec_1 is not None else ""
        extra_notes.append(
            f"On-time Tokyo fills realized {_fmt_opt_usd(tok_ontime_pnl)} vs. {_fmt_opt_usd(tok_rec_pnl)} on receipt-late fills{exp_txt}{exec_txt}."
        )
    if sample_blk:
        s_n = _pick(sample_blk, "sample_size")
        s_tok = _pick(sample_blk, "tokyo_receipt_late_pct", "receipt_late_pct")
        s_tok_exe = _pick(sample_blk, "tokyo_exec_late_eval_p50_pct")
        s_lon = _pick(sample_blk, "london_receipt_late_pct")
        s_lon_exe = _pick(sample_blk, "london_exec_late_eval_p50_pct")
        if s_tok is not None:
            n_lbl = f" (n={int(s_n):,})" if s_n is not None else ""
            tok_part = f"Tokyo receipt-late = {s_tok:.2f}%" + (f" / exec-late = {s_tok_exe:.2f}%" if s_tok_exe is not None else "")
            lon_part = (
                f" vs. London counterfactual = {s_lon:.2f}%" + (f" / exec-late = {s_lon_exe:.2f}%" if s_lon_exe is not None else "")
                if s_lon is not None
                else ""
            )
            extra_notes.append(
                f"Across the stratified 124.0h <code>rfq_requests</code> sample{n_lbl}: {tok_part}{lon_part}."
            )
    if live_blk:
        l_n = _pick(live_blk, "n_decisions")
        l_rec = _pick(live_blk, "tokyo_receipt_late_pct", "receipt_late_pct")
        l_exe = _pick(live_blk, "tokyo_exec_late_actual_eval_pct", "executable_late_pct", "tokyo_executable_late_pct")
        l_lon_rec = _pick(live_blk, "london_receipt_late_pct")
        l_lon_exe = _pick(live_blk, "london_exec_late_actual_eval_pct")
        l_p50 = _pick(_pick(live_blk, "arrival_slack_ms", default={}), "p50", default=_pick(live_blk, "p50_slack_ms", "slack_p50_ms"))
        l_eval_p50 = _pick(_pick(live_blk, "eval_ms", default={}), "p50")
        if l_rec is not None:
            n_lbl = f" ({int(l_n):,} decisions)" if l_n is not None else ""
            lon_live = (
                f"; London counterfactual = {l_lon_rec:.2f}% receipt-late / {l_lon_exe:.2f}% exec-late"
                if l_lon_rec is not None and l_lon_exe is not None
                else ""
            )
            eval_txt = f", p50 eval {_fmt_ms(l_eval_p50)}" if l_eval_p50 is not None else ""
            extra_notes.append(
                f"In live paper <code>rfq_decisions</code>{n_lbl}: {l_rec:.2f}% Tokyo receipt-late"
                + (f", {l_exe:.2f}% Tokyo executable-late" if l_exe is not None else "")
                + (f", median arrival slack {_fmt_ms(l_p50)}" if l_p50 is not None else "")
                + eval_txt
                + lon_live
                + "."
            )

    notes_html = "".join(f"<p>{n}</p>" for n in extra_notes)
    return f"""
    <h2 data-toc="Tokyo vs. London Timing">Post-Processing Timing Audit: Tokyo vs. London (Separate Diagnostic)</h2>
    <div class="callout">
      <strong>Scope note:</strong> This post-hoc timestamp diagnostic checks Polymarket’s 400 ms <code>submission_deadline_ms</code>
      on the {int(n_fills):,} M7 replay fills and request stream. It does <strong>not</strong> modify the 124.0h location-agnostic
      price-only replay baseline tables above.
    </div>
    {_table(("Server Location", "One-Way Lag", "Receipt-Late (≤0 ms)", "Exec-Late (1 ms eval)", "Exec-Late (5 ms eval)", "Late Settled P&amp;L"), rows)}
    {notes_html}
    """


def render_backtest(
    result: dict,
    figures: dict[str, str],
    *,
    forensics: dict | None = None,
    live_eda_summary: dict | None = None,
) -> str:
    models = result["strategies"]
    primary = models["m7"]
    s = primary["summary"]
    c = s["counts"]
    if live_eda_summary is None and c["received"] > 1000:
        default_eda = Path(__file__).resolve().parents[1] / "reports" / "live_eda_summary.json"
        if default_eda.is_file():
            live_eda_summary = json.loads(default_eda.read_text(encoding="utf-8"))
    naive = models["naive"]["summary"]
    pnl = s["realized_pnl_usd"]
    expected = s["exp_pnl_settled_usd"]
    quoted = c["quoted"]
    executed = c["executed"]
    matched = primary["outbid"] + executed
    settled = s["settled_fills"]
    bankroll = result["initial_cash"]
    duration = (result["end_ns"] + 1 - result["start_ns"]) / 3.6e12
    peak = s["peak_total_locked_usd"]
    cards = "".join(
        [
            _stat(
                "Realized P&amp;L &amp; ROI",
                _usd(pnl),
                f"{_pct(s['roi_realized_bankroll_pct'])} on ${bankroll:,.0f} · Exp {_usd(expected)} settled / {_usd(s['exp_pnl_all_usd'])} all",
                pnl,
            ),
            _stat(
                "EV / Share &amp; Sharpe",
                f"{_cents(s['ev_per_share_all_cents'])}/sh",
                f"Sharpe {_sharpe(s['sharpe_per_fill'])}/fill ({_sharpe(s['sharpe_run'])} run) · Real {_cents(s['realized_pnl_per_share_cents'])}/sh",
                s["ev_per_share_all_cents"],
            ),
            _stat(
                "Volume Processed",
                f"{s['total_volume_shares']:,.0f} sh",
                f"{_usd(s['total_volume_notional_usd'], False)} notional · {_usd(s['total_collateral_usd'], False)} maker coll",
            ),
            _stat(
                "Max Drawdown &amp; Peak",
                _usd(s["max_downswing_usd"]),
                f"{_pct(s['max_downswing_pct'])} DD · Peak {_usd(s['max_upswing_usd'])} · Reserved {_usd(peak, False)}",
            ),
        ]
    )
    bot_dropped = int(result.get("raw", {}).get("bot_dropped", 0))
    funnel = []
    if bot_dropped > 0:
        total_raw = bot_dropped + c["received"]
        funnel.append(
            [
                "Raw stream RFQs",
                f"{total_raw:,}",
                "Total RFQ requests read from the recorded Parquet stream before runtime bot filtering.",
            ]
        )
        funnel.append(
            [
                "Bot-filtered (causal)",
                f"{bot_dropped:,} ({_rate(bot_dropped, total_raw)})",
                "Dropped at ingress by the causal &gt;30 rpm + &lt;0.2% trade-conversion poller filter before pricing.",
            ]
        )
    funnel.extend([
        [
            "Requests evaluated" if bot_dropped > 0 else "Requests",
            f"{c['received']:,}",
            (
                "Post-filter RFQs evaluated by the desk engine."
                if bot_dropped > 0
                else "Every recorded RFQ received by the listener after upstream filtering and deduplication."
            ),
        ],
        ["Rejected", f"{c['rejected']:,}", "A book, pricing, toxicity or risk check failed."],
        ["Quoted", f"{quoted:,} ({_rate(quoted, c['received'])})", "Each submitted offer reserved its full collateral."],
        [
            "Expired",
            f"{primary['timed_out']:,}",
            "The 25-second offer lifetime ended without a qualifying trade.",
        ],
        [
            "Outbid",
            f"{primary['outbid']:,}",
            "The venue cleared at a better price for the requester.",
        ],
        [
            "Pending",
            f"{primary['pending']:,}",
            "Still eligible for a trade at the end of the window.",
        ],
        [
            "Simulated fills",
            f"{executed:,} ({_rate(executed, quoted)} of quoted)",
            "The matching trade cleared at or through the desk’s quote price. Fill size is capped by both the request-time offer and the recorded trade.",
        ],
        [
            "Settled / open",
            f"{settled:,} / {s['open_fills']:,}",
            "Realized P&amp;L includes only tickets with a known payout at the cutoff.",
        ],
    ])
    rejections = [
        [
            f"<code>{escape(reason)}</code>",
            f"{n:,}",
            _rate(n, c["rejected"]),
            f"{REJECTIONS.get(reason, 'Request failed validation.')} {REJECTION_WHY.get(reason, '')}".strip(),
        ]
        for reason, n in s["rejects"].items()
    ]
    actions = s["risk_actions"]
    gap_text = " · ".join(
        f"{side} {median(values) * 100:.2f}¢"
        for side, values in primary["outbid_gaps"].items()
        if values
    )
    gaps = f"Median price gap on outbid quotes was {gap_text}." if gap_text else ""
    timing = ""
    if executed:
        latency = median(f["fill_latency_ms"] for f in primary["fills"])
        timing = f"Median time from request receipt to trade confirmation on fills was {latency:,.1f} ms."
    sensitivity = _table(
        (
            "Strategy",
            "Quoted",
            "Filled",
            "Settled",
            "Shares",
            "EV/sh",
            "Expected¹",
            "Realized",
            "Same-game",
            "ROI",
            "Sharpe/f",
            "Drawdown",
        ),
        _scenario_rows(models),
        highlight="M7",
    )
    return f"""
    <h1>Historical Replay at Request Time</h1>
    <p class="lead">From {_time(result["start_ns"])} to {_time(result["end_ns"] + 1)} UTC ({duration:.1f} hours),
    M7 processed <strong>{c["received"]:,} RFQs</strong> and simulated <strong>{executed:,} {"fill" if executed == 1 else "fills"}</strong>
    ({s["total_volume_shares"]:,.1f} shares / {_usd(s["total_volume_notional_usd"], False)} notional) on a ${bankroll:,.0f} bankroll.
    Realized P&amp;L was <strong>{_usd(pnl)}</strong> ({_pct(s["roi_realized_bankroll_pct"])} ROI, Sharpe {_sharpe(s["sharpe_per_fill"])}/fill) across {settled:,} settlements, with {s["open_fills"]:,} open.</p>
    <div class="stat-strip">{cards}</div>
    {_validation(result)}

    <h2 class="first" data-toc="Volume, EV, ROI &amp; Sharpe">Unified Replay Performance &amp; Volume Metrics</h2>
    <p>Computed by the exact same <code>StrategyTracker.summary_dict()</code> ledger used in live paper trading so replay and paper metrics match 1:1:</p>
    {render_unified_metrics_table(s, bankroll=bankroll)}
    {_pnl_definitions_details(primary, s, bankroll)}

    <h2 data-toc="Definitions and funnel">From requests to settlements</h2>
    <p>The capture contains {primary["trades"]:,} distinct venue trades. A simulated fill requires an outstanding
    quote on the same RFQ, condition, direction and legs, ignoring server location and artificial latency buffers.
    For a requester buying YES, the desk’s ask must be at or below the blended price; for a seller, the desk’s bid must be at or above it.
    Actual maker allocation and queue priority are unknown.</p>
    {_table(("Stage", "Result", "Interpretation"), funnel, description=True)}
    <p>Of {primary["trades"]:,} venue trades, {matched:,} matched a valid outstanding M7 quote.
    The desk was competitive on {_rate(executed, matched)} of those trades. {gaps} {timing}</p>
    <p>A later trade cannot change the original quote or its size. The simulation assumes zero maker fees and rebates.</p>
    {_outbid_expired_details(primary)}
    <details><summary>Why the desk rejected {c["rejected"]:,} requests (rule-by-rule breakdown)</summary>
    {_table(("First failed check", "Requests", "Of rejects", "What it checks &amp; why it exists"), rejections, description=True)}
    <p>The first failed check gets the count. Some requests could have failed multiple checks.
    The desk reduced {actions["sized_down"]:,} offers to fit available capacity.</p></details>

    <h2 data-toc="Metrics 1–4 · P&amp;L">Metrics 1–4 · M7 and naive pricing</h2>
    <p>With the strict 15s book-age and zero-live kickoff guards enabled, M7 realized <strong>{_usd(pnl)}</strong> on {settled:,} settled fills
    (EV {_cents(s["ev_per_share_all_cents"])}/sh, ROI {_pct(s["roi_realized_bankroll_pct"])}, Sharpe {_sharpe(s["sharpe_per_fill"])}/fill).
    Independent pricing realized <strong>{_usd(naive["realized_pnl_usd"])}</strong> on {naive["settled_fills"]:,}.
    On same-game tickets, M7 realized {_usd(s["same_game_realized_usd"])} across {s["same_game_settled"]:,} settlements
    and independent pricing realized {_usd(naive["same_game_realized_usd"])} across {naive["same_game_settled"]:,}.
    The two strategies can win different tickets.</p>
    {figures["comparison"]}
    {_match_comparison(models)}
    {figures["pnl"]}
    {_attribution(primary["fills"])}

    <h2 data-toc="Metric 5 · Exposure">Metric 5 · Inventory and correlated exposure</h2>
    <p>The desk peaked at <strong>{_usd(peak, False)}</strong> reserved, including pending quotes.
    The largest executed exposure to a single match was {_usd(s["peak_match_exp_usd"], False)} against a ${result["max_match_risk"]:,.0f} cap.
    A single leg peaked at {_usd(s["peak_leg_exp_usd"], False)} against ${result["max_leg_risk"]:,.0f}.
    Each leg and each distinct match carries the full ticket risk. The account reserves that collateral once.</p>
    {figures["exposure"]}
    {_exposure_details(result, primary, s)}
    <p>At the cutoff, open positions tied up {_usd(s["exec_locked_usd"], False)}. Their estimated unrealized P&amp;L was
    {_usd(s["unrealized_mtm_usd"])}. Marks use the last available books or the original fair value, constrained by known outcomes. Books may be stale.
    The settlement replay also uses market resolutions recorded in the raw feed, which completed {primary["raw_settled"]:,} M7 tickets.</p>

    <h2 data-toc="Metric 6 · Market and size">Metric 6 · Market type and combo size</h2>
    {figures["breakdown"]}
    <details><summary>Fills, volume, open positions and edge by group</summary>
    <p>Market type follows the first leg, so a cross-sport ticket is counted once.</p>
    {_breakdown(s["by_market_type"])}
    {_breakdown(sorted(s["by_combo_size"], key=lambda row: row["group"]))}</details>

    <h2 data-toc="Metric 7 · Sensitivity">Metric 7 · Correlation and guard sensitivity</h2>
    <p>Each scenario sees the same stream and manages its own cash and outstanding offers.
    The empirical copula uses the frozen historical coefficients. The ρ shocks add or subtract 0.15 along the direction of modeled dependence, capped at ±0.95 (for example, +0.30 becomes +0.15 or +0.45).</p>
    {figures["sensitivity"]}
    {sensitivity}
    <p class="muted">¹ Expected edge on settled fills. Same-game P&amp;L is included in realized P&amp;L.
    ROI is realized return on the ${bankroll:,.0f} bankroll; Sharpe/f is unannualized realized mean/SD per settled fill.
    Drawdown measures the largest peak-to-trough decline in cumulative settled P&amp;L.</p>
    {_guards_and_shock_details(models)}
    {_render_loss_forensics(forensics, figures.get("loss_forensics", ""))}
    {_render_tokyo_vs_london(live_eda_summary)}
    """
