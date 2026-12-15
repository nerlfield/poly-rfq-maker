"""Causal request-time replay figures, shared by the replay notebook and standalone report."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC
from math import ceil

import matplotlib.dates as mdates
import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

GREEN = "#3a8f5e"
BLUE = "#4682b4"
AMBER = "#dd8019"
RED = "#d33649"
INK = "#1f2937"
NAVY = "#1c426b"

# Keep scenario order, colors and line styles consistent in both comparisons.
_SCENARIOS = {
    "m7": (GREEN, "-"),
    "naive": (AMBER, "-."),
    "naive_unguarded": (RED, "--"),
    "no_live": ("#9354a8", "-"),
    "with_jump": ("#0ea5e9", "--"),
    "no_model_guard": ("#007f86", ":"),
    "empirical": ("#64748b", "--"),
    "shock_low": (BLUE, "-."),
    "shock_high": (NAVY, "--"),
}


def _money(value: float) -> str:
    sign = "−" if value < 0 else "+" if value > 0 else ""
    return f"{sign}${abs(value):,.2f}"


def _bar_value(value: float) -> str:
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}k"
    return f"{value:.2f}" if 0 < abs(value) < 1 else f"{value:.0f}"


def _heading(ax: Axes, title: str, columns: int, rows: int = 1) -> None:
    """Place the key above the plot so it cannot obscure a drawdown."""
    ax.set_title(title, pad=16 * rows + 6)
    handles, _ = ax.get_legend_handles_labels()
    if not handles:
        return
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncols=columns,
        borderaxespad=0.9 * (rows - ceil(len(handles) / columns)),
        columnspacing=1.1,
        handletextpad=0.5,
        frameon=False,
    )


def _dates(times_ns: Sequence[int]) -> np.ndarray:
    return mdates.date2num(np.asarray(times_ns, dtype="datetime64[ns]"))


def _utc_axis(ax: Axes, result: dict, label: str) -> None:
    ax.set_xlim(*_dates([result["start_ns"], result["end_ns"]]))
    locator = mdates.AutoDateLocator(tz=UTC, minticks=5, maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=UTC))
    ax.set_xlabel(f"{label} (UTC)")


def _fill_curves(ax: Axes, models: dict, curves: dict, *, comparison: bool) -> None:
    for key, model in models.items():
        color, style = _SCENARIOS[key]
        values = curves[key]
        label = model["label"]
        if comparison:
            label += f"  {_money(values[-1])}"
        ax.step(
            np.arange(len(values)),
            values,
            where="post",
            color=color,
            ls=style,
            lw=2.4 if key == "m7" else 1.5,
            label=label,
        )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    count = max(len(curves[k]) - 1 for k in models)
    ax.set_xlim(left=0, right=max(1, count))
    if not count:
        ax.text(0.5, 0.6, "No settled fills", transform=ax.transAxes, ha="center")
        ax.set_xticks([0])
        ax.set_yticks([0])
    ax.set_xlabel("Settled fill number, in settlement order")
    ax.set_ylabel("Cumulative P&L (USD)")
    ax.axhline(0, color=INK, lw=0.8, zorder=1)


def _grouped_bars(ax: Axes, models: dict, *, comparison: bool) -> None:
    metrics = [
        ("realized_pnl_usd", "Realized P&L", GREEN),
        ("max_downswing_usd", "Max drawdown", RED),
    ]
    if comparison:
        metrics.insert(1, ("same_game_realized_usd", "Same-game", BLUE))
    x = np.arange(len(models))
    width = 0.80 / len(metrics)
    for index, (field, label, color) in enumerate(metrics):
        values = [model["summary"][field] for model in models.values()]
        offset = width * (index - (len(metrics) - 1) / 2)
        bars = ax.bar(x + offset, values, width, color=color, label=label)
        if comparison:
            ax.bar_label(bars, labels=[_bar_value(v) for v in values], fontsize=8, padding=3)
    ax.set_ylabel("USD")
    ax.axhline(0, color=INK, lw=0.8)
    ax.margins(y=0.15)
    labels = [model["label"] for model in models.values()]
    if comparison:
        ax.set_xticks(x, [label.replace(", ", "\n") for label in labels])
    else:
        ax.set_xticks(x, labels, rotation=40, ha="right", rotation_mode="anchor")


def _comparison(models: dict, curves: dict, edge: np.ndarray) -> Figure:
    fig = Figure(figsize=(11, 4.5), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=(1.4, 1))
    baseline = {key: models[key] for key in ("m7", "naive", "naive_unguarded")}
    _fill_curves(left, baseline, curves, comparison=True)
    left.step(
        np.arange(len(edge)),
        edge,
        where="post",
        color=BLUE,
        ls=":",
        lw=1.8,
        label=f"M7 expected edge  {_money(edge[-1])}",
    )
    _heading(left, "M7 (4D physics) vs. naive pricing on settled fills", columns=2, rows=2)
    _grouped_bars(right, dict(reversed(baseline.items())), comparison=True)
    _heading(right, "M7 vs. naive: P&L & drawdown", columns=3, rows=2)
    return fig


def _pnl(result: dict, fills: list[dict], pnl: np.ndarray, edge: np.ndarray) -> Figure:
    fig = Figure(figsize=(10.5, 4.1), layout="constrained")
    ax = fig.subplots()
    times = _dates([result["start_ns"], *(f["settled_ts_ns"] for f in fills), result["end_ns"]])
    for values, label, color, style in (
        (pnl, "Realized P&L", GREEN, "-"),
        (edge, "Expected edge", BLUE, "--"),
    ):
        # Hold the final settlement value through the end of the capture.
        ax.step(
            times,
            np.append(values, values[-1]),
            where="post",
            color=color,
            ls=style,
            lw=2,
            label=f"{label}  {_money(values[-1])}",
        )
    summary = result["strategies"]["m7"]["summary"]
    _heading(
        ax,
        f"M7  ·  {len(fills):,} settled fills"
        f"  ·  Max drawdown  {_money(summary['max_downswing_usd'])}"
        f"  ·  Peak P&L  {_money(summary['max_upswing_usd'])}",
        columns=2,
    )
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    ax.set_ylabel("Cumulative P&L (USD)")
    _utc_axis(ax, result, "Settlement time")
    return fig


def _exposure(result: dict) -> Figure:
    fig = Figure(figsize=(10.5, 6.2), layout="constrained")
    capital, risk = fig.subplots(2, 1, sharex=True)
    if result["exposure"]:
        times, locked, reserved, match, correlated = zip(*result["exposure"], strict=True)
        t = _dates(times)
        capital.fill_between(t, 0, locked, step="post", color=BLUE, alpha=0.5, label="Executed")
        capital.step(t, reserved, where="post", color=NAVY, lw=1.2, label="Executed + pending")
        risk.step(t, match, where="post", color=AMBER, lw=1.7, label="Largest single match")
        risk.step(t, correlated, where="post", color=RED, lw=1.5, label="All same-game fills")
    else:
        for ax in (capital, risk):
            ax.text(0.5, 0.5, "No exposure samples", transform=ax.transAxes, ha="center")

    for ax, field, label, color, title in (
        (capital, "max_port_locked", "Portfolio", RED, "M7 portfolio collateral"),
        (risk, "max_match_risk", "Single-match", AMBER, "M7 executed exposure"),
    ):
        if field in result:
            limit = result[field]
            ax.axhline(limit, color=color, ls="--", lw=1.3, label=f"{label} cap  ${limit:,.0f}")
        ax.set_ylim(bottom=0)
        ax.set_ylabel("USD")
        _heading(ax, title, columns=3)
    _utc_axis(risk, result, "Snapshot time")
    return fig


def _breakdown(summary: dict) -> Figure:
    fig = Figure(figsize=(11, 4), layout="constrained")
    market, size = fig.subplots(1, 2, width_ratios=(1.5, 1))
    for ax, rows, title in (
        (market, summary["by_market_type"], "M7 realized P&L by first leg’s market type"),
        (
            size,
            sorted(summary["by_combo_size"], key=lambda row: row["group"]),
            "M7 realized P&L by combo size",
        ),
    ):
        ax.set_title(title, pad=10)
        if not rows:
            ax.text(0.5, 0.5, "No fills", transform=ax.transAxes, ha="center")
            ax.set_axis_off()
            continue
        labels = []
        for row in rows:
            group = row["group"]
            if ax is market:
                group = group.upper() if len(group) <= 3 else group.title()
            labels.append(f"{group}\n({row['settled']:,})")
        values = [r["realized_pnl_usd"] for r in rows]
        bars = ax.bar(
            np.arange(len(rows)),
            values,
            width=0.68,
            color=[GREEN if value >= 0 else RED for value in values],
        )
        ax.bar_label(
            bars,
            labels=[_bar_value(r["realized_pnl_usd"]) if r["settled"] else "—" for r in rows],
            padding=3,
            fontsize=8.5,
        )
        ax.set_xticks(np.arange(len(rows)), labels, rotation=30 if len(rows) > 7 else 0)
        ax.set_ylabel("USD")
        ax.set_xlabel("Settled fills in parentheses")
        ax.axhline(0, color=INK, lw=0.8)
        ax.margins(y=0.15)
    return fig


def _sensitivity(models: dict, curves: dict) -> Figure:
    count = max((len(curves[k]) - 1 for k in models), default=0)
    if count <= 320:
        fig = Figure(figsize=(11.5, 5.6), layout="constrained")
        left, right = fig.subplots(1, 2)
        _grouped_bars(left, models, comparison=False)
        _heading(left, "Pricing, guard and correlation sensitivity", columns=2, rows=3)
        _fill_curves(right, models, curves, comparison=False)
        _heading(right, "Realized P&L by scenario", columns=3, rows=3)
        return fig

    fig = Figure(figsize=(12.2, 6.8), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.25), height_ratios=(1.0, 1.08))
    left = fig.add_subplot(gs[:, 0])
    top_right = fig.add_subplot(gs[0, 1])
    bot_right = fig.add_subplot(gs[1, 1])

    _grouped_bars(left, models, comparison=False)
    _heading(left, "Pricing, guard and correlation sensitivity", columns=2, rows=3)

    _fill_curves(top_right, models, curves, comparison=False)
    top_right.axvspan(0, 320, color="#94a3b8", alpha=0.16, zorder=0)
    top_right.set_xlabel("")
    _heading(top_right, "All scenarios (shaded: first 320 fills)", columns=3, rows=3)

    guarded = {k: m for k, m in models.items() if k not in {"naive_unguarded", "no_live"}}
    for key, model in guarded.items():
        color, style = _SCENARIOS[key]
        values = curves[key][:321]
        bot_right.step(
            np.arange(len(values)),
            values,
            where="post",
            color=color,
            ls=style,
            lw=2.5 if key == "m7" else 1.5,
            label=f"{model['label']}  {_money(curves[key][-1])}",
        )
    bot_right.set_xlim(0, 320)
    bot_right.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    bot_right.axhline(0, color=INK, lw=0.8, zorder=1)
    bot_right.set_xlabel("Settled fill number, in settlement order (zoom 0–320)")
    bot_right.set_ylabel("Cumulative P&L (USD)")
    _heading(bot_right, "Guarded counterfactuals zoom (x = 0..320; labels = final P&L)", columns=2, rows=4)
    return fig


def make_loss_forensics_figure(forensics: dict) -> Figure:
    """Two-panel M7 loss forensics chart: kickoff-proximity cliff & filtered counterfactuals."""
    with rc_context(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": "#e5e7eb",
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.2,
            "text.parse_math": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.family": "DejaVu Sans",
        }
    ):
        fig = Figure(figsize=(11.5, 4.6), layout="constrained")
        left, right = fig.subplots(1, 2)

        # Left panel: Realized P&L by time before kickoff
        kb = forensics["kickoff_buckets"]
        x_l = np.arange(len(kb))
        vals_l = [r["realized_pnl"] for r in kb]
        cols_l = [RED if v < 0 else GREEN for v in vals_l]
        bars_l = left.bar(x_l, vals_l, width=0.58, color=cols_l)
        lo_l = min(vals_l + [0.0])
        hi_l = max(vals_l + [0.0])
        span_l = max(500.0, hi_l - lo_l)
        left.set_ylim(lo_l - 0.22 * span_l, hi_l + 0.22 * span_l)
        for bar, row in zip(bars_l, kb, strict=True):
            v = row["realized_pnl"]
            lbl = f"{_bar_value(v)}\n({row['z']:+.1f}σ)"
            offset = 4 if v >= 0 else -4
            va = "bottom" if v >= 0 else "top"
            left.annotate(
                lbl,
                (bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=8,
                fontweight="semibold" if abs(row["z"]) >= 2.0 else "normal",
            )
        left.set_xticks(x_l, [f"{r['label']}\n({r['n']}f)" for r in kb])
        left.set_ylabel("Realized P&L (USD)")
        left.set_xlabel("Time before scheduled kickoff (settled fills)")
        left.axhline(0, color=INK, lw=0.8)
        left.set_title("Where M7 loses: final 5 minutes before kickoff", pad=12)

        # Right panel: Baseline vs Winning MMs vs Filtered Counterfactuals
        cf = forensics["chart_bars"]
        x_r = np.arange(len(cf))
        vals_r = [r["realized_pnl"] for r in cf]
        cols_r = []
        hatches_r = []
        for r in cf:
            if r["kind"] == "market":
                cols_r.append("#64748b")
                hatches_r.append("")
            elif r["kind"] == "exact":
                cols_r.append(RED if r["realized_pnl"] < 0 else GREEN)
                hatches_r.append("")
            else:
                cols_r.append(BLUE if r["realized_pnl"] >= 0 else AMBER)
                hatches_r.append("//")
        bars_r = right.bar(x_r, vals_r, width=0.58, color=cols_r, edgecolor="white", lw=0.8)
        for bar, h in zip(bars_r, hatches_r, strict=True):
            if h:
                bar.set_hatch(h)
        lo_r = min(vals_r + [0.0])
        hi_r = max(vals_r + [0.0])
        span_r = max(500.0, hi_r - lo_r)
        right.set_ylim(lo_r - 0.22 * span_r, hi_r + 0.22 * span_r)
        for bar, row in zip(bars_r, cf, strict=True):
            v = row["realized_pnl"]
            offset = 4 if v >= 0 else -4
            va = "bottom" if v >= 0 else "top"
            right.annotate(
                _bar_value(v),
                (bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=8.2,
                fontweight="semibold",
            )
        right.set_xticks(x_r, [r["short_label"] for r in cf])
        right.set_ylabel("Realized P&L (USD)")
        right.set_xlabel("Solid = exact replay / venue · Hatched = post-hoc filter estimate")
        right.axhline(0, color=INK, lw=0.8)
        right.set_title("Baseline vs. winning MMs vs. filtered estimate", pad=12)
        return fig


def make_figures(result: dict) -> dict[str, Figure]:
    """Build standalone figures without registering pyplot windows or changing global style."""
    models = {key: result["strategies"][key] for key in _SCENARIOS if result["strategies"].get(key)}
    # Stable sort preserves fill order when several contracts resolve simultaneously.
    settled = {
        key: sorted((f for f in model["fills"] if f["settled"]), key=lambda f: f["settled_ts_ns"])
        for key, model in models.items()
    }
    curves = {
        key: np.cumsum([0.0, *(f["realized_pnl"] for f in rows)]) for key, rows in settled.items()
    }
    expected = np.cumsum([0.0, *(f["exp_edge"] for f in settled["m7"])])
    with rc_context(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": "#e5e7eb",
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "text.parse_math": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.family": "DejaVu Sans",
        }
    ):
        return {
            "comparison": _comparison(models, curves, expected),
            "pnl": _pnl(result, settled["m7"], curves["m7"], expected),
            "exposure": _exposure(result),
            "breakdown": _breakdown(models["m7"]["summary"]),
            "sensitivity": _sensitivity(models, curves),
        }
