"""Replay-only soccer fair values. Preserve M7 guards, charge class and other fixtures."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache, reduce
from operator import and_

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from poly_rfq.config import PricingConfig, configure_desk_pricing
from poly_rfq.pricing.leg_fair import estimate_leg_fair
from poly_rfq.pricing.physics import (
    ParsedLeg,
    _soccer_mask_on_grid,
    fit_soccer_4d_from_quotes,
    parse_leg_meta,
    price_combo_m7,
    soccer_mask_4d,
)

_CONFIG = PricingConfig()
configure_desk_pricing(_CONFIG, legacy_15s=True)
_H60 = PricingConfig()
configure_desk_pricing(_H60)


def _supported(leg):
    if leg.sport != "soccer" or leg.period not in ("full", "1h", "2h"):
        return False
    if leg.clean_st in ("total", "spread"):
        return leg.true_line is not None and abs(leg.true_line) < 10 and leg.true_line % 1 == 0.5
    if leg.clean_st == "exact_score":
        return bool(re.search(r"\b\d\s*-\s*\d\b", leg.title))
    return leg.clean_st in ("moneyline", "soccer_halftime_result", "btts", "btts_1h")


def _period(leg):
    return "1h" if leg.clean_st in ("soccer_halftime_result", "btts_1h") else leg.period


@lru_cache(maxsize=512)
def _logic(leg, teams, mixed):
    """Exact support for the restricted lines, independent of the 6^4 pricing truncation.

    For one period cap common goals and the absolute margin at 10. For two halves,
    cap each common part at 10. For opposite margins preserve their ordering by
    capping the smaller magnitude and their difference separately at 10. This
    preserves every supported threshold in both halves and the final score.
    Hence no representative needs more than 30 goals per team per half.
    """
    if mixed:
        h, a, x, y = np.ogrid[:31, :31, :31, :31]
        period = _period(leg)
        if period == "full":
            h, a = h + x, a + y
        elif period == "2h":
            h, a = x, y
        shape = (31,) * 4
    else:
        h, a = np.ogrid[:21, :21]
        shape = (21, 21)
    mask = _soccer_mask_on_grid(leg, *teams, h, a)
    if mask is None:
        return None
    return int.from_bytes(np.packbits(np.broadcast_to(mask, shape)).tobytes(), "little")


def _reduce(legs, teams):
    mixed = len({_period(p) for p in legs}) > 1
    masks = [_logic(p, teams, mixed) for p in legs]
    if None in masks:
        return None
    joint = reduce(and_, masks)
    keep = sorted(range(len(legs)), key=lambda i: legs[i].leg_position_id)
    if not joint:
        return [], 0
    for i in reversed(keep.copy()):
        if len(keep) > 1 and reduce(and_, (masks[j] for j in keep if i != j)) == joint:
            keep.remove(i)
    return keep, joint


@dataclass(frozen=True)
class Market:
    leg: ParsedLeg
    p: float
    spread: float
    received: int


def _snapshot(candidates, books, now, teams, match):
    markets = {}
    checked = any((b := books.get(m.leg_position_id)) is not None and b.ws_verified_ns is not None for m in candidates)
    for m in sorted(candidates, key=lambda m: m.leg_position_id):
        if m.half_split_prob or m.is_live or m.end_ts_ms * 1_000_000 <= now:
            continue
        leg = parse_leg_meta(m)
        if leg.match_key != match or not _supported(leg):
            continue
        book = books.get(m.leg_position_id)
        if checked and (book is None or book.ws_verified_ns != now):
            continue
        fair = estimate_leg_fair(book, m, now, _H60 if checked else _CONFIG)
        if not fair.is_valid or fair.spread > 0.12 + 1e-12:
            continue
        if soccer_mask_4d(leg, *teams) is None:
            continue
        key = m.leg_condition_id or m.leg_position_id
        market = Market(leg, fair.binary_prob, fair.spread, book.recv_ts_ns)
        if key not in markets or market.spread < markets[key].spread:
            markets[key] = market
    return tuple(markets.values())


def _replicate(legs, teams, joint, markets, ps):
    periods = {_period(p) for p in legs}
    if len(periods) != 1:
        return None
    lower, upper = max(0.0, math.fsum(ps) - len(ps) + 1), min(ps)
    options = []
    # Include both sides of each deduplicated binary condition.
    universe = int.from_bytes(np.packbits(np.ones(441, dtype=bool)).tobytes(), "little")
    for m in markets:
        if _period(m.leg) in periods and m.spread <= 0.05 + 1e-12:
            mask = _logic(m.leg, teams, False)
            options.extend(((mask, m.p, m.spread), (universe ^ mask, 1 - m.p, m.spread)))
    valid = []
    for a, p, width in options:
        if a == joint and lower <= p <= upper:
            valid.append((width, 1, p))
        for b, q, other in options:
            if width + other > 0.05 + 1e-12:
                continue
            if not a & b and a | b == joint:
                price = p + q
            elif b & a == b and a ^ b == joint:
                price = p - q
            else:
                continue
            if lower - 1e-12 <= price <= upper + 1e-12:
                valid.append((width + other, 2, min(upper, max(lower, price))))
    return min(valid)[2] if valid else None


def _weight(leg):
    main = _period(leg) == "full" and (
        leg.clean_st in ("moneyline", "btts")
        or (leg.clean_st == "total" and not leg.is_team_tot and leg.true_line == 2.5)
    )
    return 2.0 if main else 0.5


@lru_cache(maxsize=256)
def _fit(teams, prior_bytes, markets):
    """Dual of KL(q || prior) + sum w_i (M_i q - p_i)^2 with bounded iterations."""
    if len(markets) < 2:
        return None
    prior = np.frombuffer(prior_bytes, dtype=np.float64)
    positive = prior > 0
    logp = np.log(prior[positive])
    masks = np.stack([soccer_mask_4d(m.leg, *teams).ravel() for m in markets])
    matrix = np.ascontiguousarray(masks[:, positive], dtype=float)
    target = np.array([m.p for m in markets])
    weight = np.array([_weight(m.leg) / max(0.005, m.spread / 2) ** 2 for m in markets])

    def objective(theta):
        logits = logp + theta @ matrix
        norm = logsumexp(logits)
        gradient = matrix @ np.exp(logits - norm) - target + theta / (2 * weight)
        return norm - theta @ target + (theta**2 / (4 * weight)).sum(), gradient

    result = minimize(
        objective,
        np.zeros(len(markets)),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 50, "gtol": 1e-7, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.fun) or max(abs(result.jac)) > 1e-4:
        return None
    logits = logp + result.x @ matrix
    q = np.zeros_like(prior)
    q[positive] = np.exp(logits - logsumexp(logits))
    if not np.isfinite(q).all() or abs(q.sum() - 1) > 1e-9:
        return None
    before = float(abs(masks @ prior - target).mean())
    after = float(abs(masks @ q - target).mean())
    return q, before, after


def _fixture(mode, metas, legs, ps, model, candidates, context):
    """Return (probability or None for unchanged M7, diagnostic)."""
    info = {"source": "m7", "match": legs[0].match_key}
    if model is None or any(m.half_split_prob for m in metas) or not all(map(_supported, legs)):
        return None, info
    teams = model.team_a, model.team_b
    reduced = _reduce(legs, teams)
    if reduced is None:
        return None, info
    keep, support = reduced
    if not keep:
        return 0.0, dict(info, source="impossible")
    if len(keep) == 1:
        return ps[keep[0]], dict(info, source="subset")
    grid = model.grid_4d
    joint = reduce(and_, (soccer_mask_4d(legs[i], *teams) for i in keep))
    if not joint.any():
        return None, dict(info, source="m7_tail")
    if mode == "s2":
        return float(grid[joint].sum()), dict(info, source="grid")
    if mode in ("s3", "s4", "s5"):
        markets = _snapshot(
            candidates, context["leg_books"] or {}, context["now_ns"], teams, legs[0].match_key
        )
        info["markets"] = len(markets)
        if mode in ("s4", "s5"):
            price = _replicate(legs, teams, support, markets, ps)
            if price is not None:
                return price, dict(info, source="replication")
        if mode in ("s3", "s5"):
            fitted = _fit(teams, np.asarray(grid, dtype=np.float64).tobytes(), markets)
            if fitted is not None:
                q, prior_mae, fit_mae = fitted
                return float(q[joint.ravel()].sum()), dict(
                    info, source="fit", prior_mae=prior_mae, fit_mae=fit_mae
                )
        info["fallback"] = "s1"
    if len(keep) == len(legs):
        return None, info
    reduced_price = price_combo_m7([metas[i] for i in keep], [ps[i] for i in keep], **context)
    if reduced_price.has_unmodeled_se:
        return None, info
    return reduced_price.fair_prob, dict(info, source="reduced")


def price_study(metas, probs, *, mode, **context):
    context["compute_sensitivities"] = False
    base = price_combo_m7(metas, probs, **context)
    if not base.has_same_game or base.has_unmodeled_se:
        return base
    groups = defaultdict(list)
    events = {}
    for i, leg in enumerate(base.parsed_legs):
        # M7 also joins event IDs when slugs disagree. Never split such an
        # event into independent blocks or override protocol-level exclusions.
        if leg.event_id and events.setdefault(leg.event_id, leg.match_key) != leg.match_key:
            return base
        for j in groups[leg.match_key]:
            other = base.parsed_legs[j]
            if (
                leg.leg_condition_id
                and leg.leg_condition_id == other.leg_condition_id
                and leg.sign != other.sign
            ):
                return base
            if (
                leg.neg_risk_market_id
                and leg.neg_risk_market_id == other.neg_risk_market_id
                and leg.sign == other.sign == 1
            ):
                return base
        groups[leg.match_key].append(i)
    parts, diagnostics = [], []
    provider, cal = context["match_legs_provider"], context["calibrator"]
    books, now = context["leg_books"], context["now_ns"]
    for key, indexes in groups.items():
        ps = [min(1 - 1e-4, max(1e-4, probs[i])) for i in indexes]
        if len(ps) == 1:
            parts.append(ps[0])
            continue
        ms = [metas[i] for i in indexes]
        legs = [base.parsed_legs[i] for i in indexes]
        value = None
        if all(p.sport == "soccer" for p in legs):
            candidates = provider(key) if provider else ()
            model = (
                cal.get_or_fit(key, now, candidates, books)
                if cal and provider and books is not None
                else None
            )
            if model is None:
                model = fit_soccer_4d_from_quotes(legs, ps)
            value, info = _fixture(mode, ms, legs, ps, model, candidates, context)
            diagnostics.append(info)
            if info["source"] == "m7_tail" and base.has_contradiction:
                # No mass on the pricing grid is different from no feasible score.
                return replace(
                    base,
                    has_contradiction=False,
                    has_unmodeled_se=True,
                    model_tags=("tail_unsupported",),
                    study_diagnostics=diagnostics,
                )
        if value is None:
            original = base if len(groups) == 1 else price_combo_m7(ms, ps, **context)
            if original.has_unmodeled_se or original.has_contradiction:
                return replace(base, study_diagnostics=diagnostics)
            value = original.fair_prob
        parts.append(value)
    sources = tuple(d["source"] for d in diagnostics)
    if all(s.startswith("m7") for s in sources):
        return replace(base, study_diagnostics=diagnostics)
    return replace(
        base,
        fair_prob=math.prod(parts),
        has_contradiction="impossible" in sources,
        model_tags=sources,
        study_diagnostics=diagnostics,
        sensitivities=(),
    )
