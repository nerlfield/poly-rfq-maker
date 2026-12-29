"""Score paired forecasts after replay, keeping future labels out of the decision path."""

import heapq
import json
import math
from array import array
from collections import Counter, defaultdict
from datetime import UTC, datetime

import numpy as np
import pyarrow.parquet as pq

from scripts.verify_desk_fills import _first_outcomes


def _loss(p, y):
    return -math.log(max(1e-12, p if y else 1 - p))


class Scores:
    def __init__(self):
        self.n = self.brier = self.loss = self.bias = self.absolute = 0
        self.binary = False

    def add(self, p, y, binary=True):
        self.n += 1
        self.bias += p - y
        self.absolute += abs(p - y)
        if binary:
            self.binary = True
            self.brier += (p - y) ** 2
            self.loss += _loss(p, y)

    def result(self):
        out = dict(n=self.n, bias=self.bias / self.n, mae=self.absolute / self.n)
        if self.binary:
            out.update(brier=self.brier / self.n, log_loss=self.loss / self.n)
        return out


def _bootstrap(clusters):
    """Sample complete connected fixtures, retaining paired scores and ticket weights."""
    if len(clusters) < 2:
        return None
    data = np.array(list(clusters.values()))
    rng = np.random.default_rng(71215)
    samples = []
    for _ in range(100):
        totals = data[rng.integers(len(data), size=(50, len(data)))].sum(axis=1)
        samples.extend(totals[:, 1:] / totals[:, :1])
    limits = np.quantile(samples, [0.025, 0.975], axis=0).T.tolist()
    return dict(zip(("brier", "log_loss"), limits, strict=True))


def _trades(root, start, end):
    trades = {}
    for file in sorted((root / "normalized/rfq_trades").rglob("*.parquet")):
        with pq.ParquetFile(file) as reader:
            for batch in reader.iter_batches(
                columns=[
                    "rfq_id",
                    "recv_ts_ns",
                    "blended_price_e6",
                    "size_e6",
                    "side",
                    "direction",
                    "condition_id",
                    "leg_position_ids_json",
                    "executed_at_ms",
                ]
            ):
                for r in batch.to_pylist():
                    t, rid = r["recv_ts_ns"], r["rfq_id"]
                    if (
                        start <= t <= end
                        and r["side"] == "YES"
                        and r["size_e6"] > 0
                        and 0 < r["blended_price_e6"] < 1_000_000
                        and (rid not in trades or trades[rid][0] > t)
                    ):
                        trades[rid] = (
                            t,
                            r["blended_price_e6"] / 1e6,
                            r["direction"] == "BUY",
                            r["condition_id"],
                            r["leg_position_ids_json"],
                            r["executed_at_ms"],
                        )
    return trades


def _repeated(row):
    counts = Counter(m for m, soccer in zip(row["matches"], row["soccer"], strict=True) if soccer)
    return [m for m, n in counts.items() if n >= 2]


def _split(tape, cut):
    # Purge development tickets sharing any event with final-quarter soccer tickets.
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    with tape.open() as source:
        for line in source:
            r = json.loads(line)
            if r["ts"] < cut or not _repeated(r):
                continue
            first = r["matches"][0]
            for m in r["matches"]:
                parent.setdefault(m, m)
                parent[find(m)] = find(first)
    return {m: find(m) for m in parent}


def _portfolio(strategy, baseline):
    own = {f["rfq_id"]: f for f in strategy["fills"]}
    base = {f["rfq_id"]: f for f in baseline["fills"]}
    by_day, by_match = Counter(), Counter()
    for f in own.values():
        if f["settled"]:
            day = datetime.fromtimestamp(f["settled_ts_ns"] / 1e9, UTC).date().isoformat()
            by_day[day] += f["realized_pnl"]
            for m in set(f["match_keys"]):
                by_match[m] += f["realized_pnl"]
    result = {
        "daily_pnl": by_day,
        "pnl_without_match": {m: strategy["realized_pnl"] - value for m, value in by_match.items()},
    }
    for name, fills, ids in (
        ("shared", own, own.keys() & base.keys()),
        ("shared_s0", base, own.keys() & base.keys()),
        ("added", own, own.keys() - base.keys()),
        ("lost_s0", base, base.keys() - own.keys()),
    ):
        result[name] = dict(
            n=len(ids),
            realized=sum(fills[i]["realized_pnl"] for i in ids),
            expected=sum(fills[i]["exp_edge"] for i in ids),
        )
    return result


def _quantiles(values):
    if not values:
        return {}
    return dict(
        zip(("p50", "p95", "p99"), np.quantile(values, [0.5, 0.95, 0.99]).tolist(), strict=True)
    )


def _segments(r, repeated):
    coverage = max((d.get("markets", 0) for d in r["prices"][3][4] or []), default=0)
    minutes = ((r["kickoff"] or 0) - r["ts"] / 1e6) / 60_000
    return [
        "market/" + "+".join(sorted(set(r["markets"]))),
        f"sg_legs/{sum(m in repeated for m in r['matches'])}",
        "minutes/" + ("30-60" if minutes < 60 else "60-180" if minutes < 180 else "180+"),
        "spread/"
        + ("<=2c" if r["spread"] <= 0.0200001 else "<=5c" if r["spread"] <= 0.0500001 else ">5c"),
        f"markets/{coverage}",
        *("match/" + m for m in repeated),
    ]


def report(root, output, ledger, tape, shocks):
    start, end = ledger["start_ns"], ledger["end_ns"]
    cut = start + (end - start + 1) * 3 // 4
    known = _first_outcomes(root, end)
    trades = _trades(root, start, end)
    holdout = _split(tape, cut)
    desks = ledger["strategies"]
    baseline = {f["rfq_id"]: f for f in desks["s0"]["fills"]}
    actual = {k: {f["rfq_id"] for f in v["fills"]} for k, v in desks.items()}
    scores = {k: defaultdict(Scores) for k in desks}
    clusters = {k: defaultdict(lambda: [0, 0.0, 0.0]) for k in desks}
    sources = {k: Counter() for k in desks}
    latency = {k: array("d") for k in desks}
    gaps = {k: array("d") for k in desks}
    fixed = {k: [] for k in desks}
    worst = []
    counts = Counter()
    seen, bucket = set(), None
    with tape.open() as stream:
        for seq, line in enumerate(stream):
            r = json.loads(line)
            rid, ts, legs = r["id"], r["ts"], r["legs"]
            if r["kickoff"] and ts + 1_825_000_000_000 > r["kickoff"] * 1_000_000:
                raise AssertionError("A decision crosses the 30-minute boundary")
            counts["priced"] += 1
            repeated = _repeated(r)
            if repeated:
                counts["soccer"] += 1
            predictions = r["prices"]
            if any(p[2] == "UNMODELED_SAME_GAME" for p in predictions):
                counts["unmodeled"] += 1
                continue
            if not repeated and any(p[0] != predictions[0][0] for p in predictions):
                raise AssertionError("Study changed a ticket without repeated soccer legs")
            if any(not 0 <= p[0] <= 1 for p in predictions):
                raise AssertionError("Probability outside [0, 1]")
            if ts // 300_000_000_000 != bucket:
                bucket = ts // 300_000_000_000
                seen.clear()
            ticket = tuple(sorted(legs))
            unique = ticket not in seen
            seen.add(ticket)
            outcomes = [known.get(i) for i in legs]
            resolved = all(o and o[0] > ts for o in outcomes)
            binary = resolved and all(o[1] in (0, 1) for o in outcomes)
            if resolved:
                counts["binary" if binary else "fractional"] += 1
                y = math.prod(o[1] for o in outcomes)
            trade = trades.get(rid)
            valid_trade = (
                trade
                and trade[0] >= ts
                and trade[2] == r["buy"]
                and trade[3] == r["condition"]
                and json.loads(trade[4]) == legs
                and ts // 1_000_000 <= trade[5] <= trade[0] // 1_000_000
            )
            primary = repeated and unique and binary
            if primary:
                split = (
                    "validation"
                    if ts >= cut
                    else ("purged" if any(m in holdout for m in r["matches"]) else "development")
                )
                counts[split] += 1
                segments = _segments(r, repeated)
            base = predictions[0][0]
            if repeated:
                delta = max(abs(p[0] - base) for p in predictions)
                if delta:
                    heapq.heappush(worst, (delta, seq, r))
                    if len(worst) > 25:
                        heapq.heappop(worst)
            for k, (p, source, _reason, ns, details) in zip(desks, predictions, strict=True):
                s = scores[k]
                if repeated:
                    latency[k].append(ns / 1e6)
                    sources[k][source] += 1
                    sources[k]["fallback_s1"] += int(any(d.get("fallback") for d in details or []))
                    for d in details or []:
                        if "fit_mae" in d:
                            for metric in ("prior_mae", "fit_mae"):
                                s[metric].add(d[metric], 0, False)
                if rid in baseline:
                    fill = baseline[rid]
                    edge = (fill["quote_p"] - p) * (1 if r["buy"] else -1)
                    fixed[k].append(dict(id=rid, fair=p, expected=edge * fill["shares"]))
                if valid_trade:
                    price = trade[1]
                    s["clearing"].add(p, price, False)
                    s["clearing_buy" if r["buy"] else "clearing_sell"].add(p, price, False)
                    if repeated:
                        gaps[k].append(abs(p - price))
                        s["clearing_soccer"].add(p, price, False)
                if not resolved:
                    continue
                if not binary:
                    s["fractional"].add(p, y, False)
                    continue
                s["all_rfq"].add(p, y)
                if unique:
                    s["all_unique"].add(p, y)
                if rid in actual[k]:
                    s["fills"].add(p, y)
                if rid in baseline:
                    s["fixed_s0"].add(p, y)
                if repeated:
                    s["soccer_rfq"].add(p, y)
                if not primary:
                    continue
                s[split].add(p, y)
                if split == "validation":
                    s[f"calibration/{min(int(10 * p), 9)}"].add(p, y)
                    for segment in segments:
                        s[segment].add(p, y)
                    c = clusters[k][holdout[repeated[0]]]
                    c[0] += 1
                    c[1] += (p - y) ** 2 - (base - y) ** 2
                    c[2] += _loss(p, y) - _loss(base, y)
    results = {}
    for k, strategy in desks.items():
        if {f["id"] for f in fixed[k]} != baseline.keys():
            raise AssertionError("Missing S0 fill in decision tape")
        results[k] = dict(
            scores={name: v.result() for name, v in scores[k].items()},
            validation_clusters=len(clusters[k]),
            paired_delta_ci95=_bootstrap(clusters[k]),
            soccer_decision_ms=_quantiles(latency[k]),
            soccer_abs_clearing_gap=_quantiles(gaps[k]),
            sources=sources[k],
            fallback_rate=sources[k]["fallback_s1"] / max(1, len(latency[k])),
            fixed_s0_fills=fixed[k],
            fixed_s0_expected=sum(f["expected"] for f in fixed[k]),
            portfolio=_portfolio(strategy, desks["s0"]),
        )
    payload = dict(
        counts=counts,
        validation_start_ns=cut,
        strategies=results,
        disagreements=[r for _, _, r in sorted(worst, reverse=True)],
    )
    (output / "metrics.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    _markdown(output, ledger, results, counts, shocks)


def _markdown(output, ledger, results, counts, shocks):
    desks = ledger["strategies"]
    title = "Full capture" if ledger["published_control_matched"] else "Sample only"
    lines = [
        f"# Soccer fair value study · {title}",
        "",
        "S0 includes the 4¢ jump filter and requires every quote to expire by 30 minutes before kickoff.",
        "All comparisons use the same requester filter and execution rules. Fills are simulated.",
        "",
        "## Final quarter of the capture",
        "",
        f"Scored {counts['validation']} distinct five-minute tickets with a repeated soccer fixture. "
        f"Purged {counts['purged']} earlier observations with overlapping fixtures.",
        "Intervals show paired changes relative to S0 over 5,000 fixture cluster resamples. Lower is better.",
        "",
        "| Desk | Brier | Log loss | Δ Brier 95% | Δ log loss 95% | p99 ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, r in results.items():
        val = r["scores"].get("validation", {})
        ci = r["paired_delta_ci95"] or {}
        cells = [f"{val[x]:.6f}" if val else "—" for x in ("brier", "log_loss")]
        cells += [f"{lo:+.5f} to {hi:+.5f}" for lo, hi in ci.values()] if ci else ["—", "—"]
        cells.append(
            str(round(r["soccer_decision_ms"]["p99"], 3)) if r["soccer_decision_ms"] else "—"
        )
        lines.append(f"| {k.upper()} {desks[k]['label']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Soccer coverage",
        "",
        f"Pricing reached {counts['soccer']:,} requests with repeated soccer legs. "
        f"Validation contains {results['s0']['validation_clusters']} independent fixture groups.",
        "",
        "| Desk | S1 fallback | Clearing MAE | Clearing p99 error | Fit MAE before | Fit MAE after |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, r in results.items():
        s = r["scores"]
        values = [
            s.get("clearing_soccer", {}).get("mae"),
            r["soccer_abs_clearing_gap"].get("p99"),
            s.get("prior_mae", {}).get("mae"),
            s.get("fit_mae", {}).get("mae"),
        ]
        cells = [f"{100 * x:.3f}¢" if x is not None else "—" for x in values]
        lines.append(f"| {k.upper()} | {r['fallback_rate']:.2%} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Portfolio replay",
        "",
        "| Desk | Quotes | Fills | Settled | Expected on S0 fills USD | Realized USD | Drawdown USD | ROI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, desk in desks.items():
        s = desk["summary"]
        lines.append(
            f"| {k.upper()} | {s['counts']['quoted']:,} | {len(desk['fills'])} | "
            f"{s['settled_fills']} | {results[k]['fixed_s0_expected']:,.2f} | "
            f"{s['realized_pnl_usd']:,.2f} | {s['max_downswing_usd']:,.2f} | "
            f"{s['roi_realized_bankroll_pct']:.2f}% |"
        )
    lines += ["", "## Sensitivity", ""]
    for shock, data in shocks.items():
        lines.append(
            f"- M7 correlation shock {shock} gives realized P&L in USD of "
            + ", ".join(k.upper() + f" {v['realized_pnl_usd']:,.2f}" for k, v in data.items())
            + "."
        )
    lines += [
        "",
        "See metrics.json for calibration, coverage, clearing prices, fixed fills and match exclusions.",
        "Each strategy keeps independent inventory. Estimated edge on fixed fills uses the same S0 prices and sizes.",
        "A missing interval indicates fewer than two independent clusters. No strategy is promoted automatically.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
