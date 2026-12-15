"""Frozen Day 2 notebook `day1_old` benchmark. Never refit on the replay stream."""

from collections.abc import Sequence
from dataclasses import replace
from itertools import combinations

import numpy as np

from poly_rfq.pricing.physics import (
    ComboPhysicsResult,
    ParsedLeg,
    _eval_reduced_joint,
    fuzzy_same_team,
    price_combo_m7,
)
from poly_rfq.types import LegMeta

# Day 1 used an event-date training cutoff of 2026-11-15 UTC. Keep the exact
# Day 2 replay table, including explicitly modeled zero correlations.
_RHO = {
    "soccer:btts+total": 0.688,
    "soccer:btts+draw": 0.438,
    "soccer:spread+match_tot": 0.466,
    "soccer:btts+spread": -0.353,
    "soccer:btts+ml_fav": -0.440,
    "soccer:total_1h+full": 0.621,
    "soccer:btts+total_1h": 0.390,
    "soccer:team_tot+match_tot": 0.576,
    "soccer:spread+team_tot": 0.250,
    "soccer:ml+match_tot": 0.0,
    "soccer:btts+ml_dog": 0.0,
    "soccer:ml+team_tot": 0.0,
    "nba:spread+match_tot": 0.0,
    "nba:ml+match_tot": 0.0,
    "nfl:spread+match_tot": 0.0,
    "nfl:ml+match_tot": 0.0,
}


def _sport(meta: LegMeta) -> str:
    # The old parser did not treat all remaining sports as soccer.
    text = f"{' '.join(meta.tags)} {meta.title} {meta.slug} {meta.category}".lower()
    for sport, keys in (
        (
            "esports",
            (
                "counter-strike",
                "cs2",
                "dota 2",
                "league of legends",
                "valorant",
                "esports",
                "map 1",
                "map 2",
                "(bo3)",
                "(bo5)",
            ),
        ),
        ("nba", ("nba", "basketball", "cbb", "ncaa")),
        ("nfl", ("nfl", "football", "cfb")),
        ("nhl", ("nhl", "hockey")),
        ("tennis", ("tennis", "atp", "wta")),
        ("ufc", ("ufc", "mma")),
        ("cricket", ("cricket",)),
        ("crypto", ("crypto", "btc", "eth")),
        ("politics", ("politic", "trump", "election")),
        ("soccer", ("soccer", "fc", "vs.")),
    ):
        if any(key in text for key in keys):
            return sport
    return meta.category or "other"


def _classify(a: ParsedLeg, b: ParsedLeg, sa: str, sb: str, pa: float, pb: float) -> str:
    """Day 2's classifier deliberately keys on the raw catalog subtypes."""
    if a.leg_condition_id == b.leg_condition_id:
        return "CONTRADICTION"
    sport = a.sport
    same_period = a.period == b.period
    if sa == sb == "moneyline":
        return "CONTRADICTION" if same_period else f"{sport}:ml_multi"
    if sa == sb == "spread" and same_period:
        if fuzzy_same_team(a.team, b.team) and a.is_fav_spread == b.is_fav_spread:
            return "SUBSET"
        if a.is_fav_spread and b.is_fav_spread:
            return "CONTRADICTION"
        return f"{sport}:spread+spread"
    if sa == sb == "total":
        if (
            same_period
            and "O/U" in a.title
            and "O/U" in b.title
            and a.title.split("O/U")[0] == b.title.split("O/U")[0]
        ):
            return "SUBSET" if a.sign == b.sign else f"{sport}:total_interval"
        if {a.period, b.period} == {"1h", "full"} and not (a.is_team_tot or b.is_team_tot):
            return f"{sport}:total_1h+full"
        if a.is_team_tot != b.is_team_tot:
            return f"{sport}:team_tot+match_tot"
        return f"{sport}:total+total_other"

    if sa > sb:
        sa, sb, a, b, pb = sb, sa, b, a, pa
    if sa == "moneyline" and sb == "spread" and same_period and b.is_fav_spread:
        return "SUBSET" if fuzzy_same_team(a.team, b.team) else "CONTRADICTION"
    if sa == "both_teams_to_score":
        if sb == "total":
            return f"{sport}:btts+total_1h" if b.period == "1h" else f"{sport}:btts+total"
        if sb == "moneyline":
            if b.team == "__draw__":
                return f"{sport}:btts+draw"
            return f"{sport}:btts+ml_fav" if pb >= 0.5 else f"{sport}:btts+ml_dog"
        if sb == "spread":
            return f"{sport}:btts+spread"
    if sa in ("moneyline", "spread") and sb == "total":
        side = "ml" if sa == "moneyline" else "spread"
        total = "team_tot" if b.is_team_tot else "match_tot"
        return f"{sport}:{side}+{total}"
    return f"{sport}:{sa}+{sb}"


def price_empirical_copula(
    legs_meta: Sequence[LegMeta], leg_probs: Sequence[float], *, compute_sensitivities: bool = True
) -> ComboPhysicsResult:
    """Apply the frozen benchmark to the same causal inputs as the desk."""
    if not legs_meta or len(legs_meta) != len(leg_probs):
        raise ValueError("Expected one probability per leg and at least one leg")
    result = price_combo_m7(legs_meta, leg_probs, mode="naive")
    if not compute_sensitivities:
        result.sensitivities = ()
    legs = result.parsed_legs
    # Replay the original event_id grouping even when match_key would join more legs.
    events = [leg.event_id for leg in legs if leg.event_id]
    result.has_same_game = len(set(events)) < len(events)
    result.model_tags = ("indep",)
    if not result.has_same_game:
        return result
    updated_legs: list[ParsedLeg] = []
    for leg, meta in zip(legs, legs_meta, strict=True):
        sp = _sport(meta)
        # In Day 2 a "Game Handicap: ... vs ..." title alone was insufficient
        # to identify a favorite. Later parsers recognize these as spreads.
        title = leg.title.lower()
        if (
            meta.subtype == "spread"
            and "handicap" in title
            and "vs" in title
            and "spread" not in title
            and "-spread-" not in meta.slug.lower()
        ):
            updated_legs.append(replace(leg, sport=sp, clean_st="moneyline", is_fav_spread=False))
        else:
            updated_legs.append(replace(leg, sport=sp))
    legs = tuple(updated_legs)
    result.parsed_legs = legs

    active = list(range(len(legs)))
    corr = result.corr_matrix
    while True:
        pairs = []
        for i, j in combinations(active, 2):
            a, b = legs[i], legs[j]
            if not a.event_id or a.event_id != b.event_id:
                continue
            family = _classify(
                a, b, legs_meta[i].subtype, legs_meta[j].subtype, leg_probs[i], leg_probs[j]
            )
            if family == "CONTRADICTION":
                corr[i, j] = corr[j, i] = -1.0
                result.fair_prob = 0.0
                result.max_abs_rho = 1.0
                result.has_contradiction = True
                result.sensitivities = (0.0,) * len(legs) if compute_sensitivities else ()
                result.model_tags = ("exact_zero",)
                return result
            if family == "SUBSET":
                corr[i, j] = corr[j, i] = 0.99
                active.remove(j if leg_probs[i] <= leg_probs[j] else i)
                break  # restart with the tighter leg
            pairs.append((i, j, family))
        else:
            break

    if len(active) == 1:
        result.model_tags = ("exact_subset",)
        result.max_abs_rho = 0.95
    elif pairs:
        result.model_tags = ("day1_copula",)
    for i, j, family in pairs:
        if family not in _RHO:
            result.has_unmodeled_se = True
            continue
        rho = _RHO[family] * legs[i].sign * legs[j].sign
        for k in (i, j):
            if legs_meta[k].subtype == "spread" and not legs[k].is_fav_spread:
                rho = -rho
        corr[i, j] = corr[j, i] = rho
        result.max_abs_rho = max(result.max_abs_rho, abs(rho))

    # Share M7's connected-component Gaussian integration and deterministic MVN seed.
    probs = [min(1.0 - 1e-4, max(1e-4, float(leg_probs[i]))) for i in active]
    sub_corr = corr[np.ix_(active, active)]
    result.fair_prob = _eval_reduced_joint(probs, sub_corr, set())
    if not compute_sensitivities:
        return result
    sensitivities = [0.0] * len(legs)
    for pos, i in enumerate(active):
        lo, hi = probs.copy(), probs.copy()
        lo[pos] = max(1e-4, probs[pos] - 0.005)
        hi[pos] = min(1.0 - 1e-4, probs[pos] + 0.005)
        delta = _eval_reduced_joint(hi, sub_corr, set()) - _eval_reduced_joint(lo, sub_corr, set())
        sensitivities[i] = max(0.0, delta / (hi[pos] - lo[pos]))
    result.sensitivities = tuple(sensitivities)
    return result
