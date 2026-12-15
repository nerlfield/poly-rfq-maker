"""Reference outputs of the original Day 2 notebook's day1_old pricer."""

from dataclasses import replace

import pytest

from poly_rfq.backtest.empirical_copula import price_empirical_copula
from poly_rfq.types import LegMeta


def _leg(key: str, subtype: str, title: str, side: str = "Yes") -> LegMeta:
    return LegMeta(
        leg_position_id=key,
        leg_condition_id=key,
        event_id="game",
        slug="epl-che-ars-2026-12-01",
        category="sports",
        tags=("soccer",),
        subtype=subtype,
        title=title,
        outcome_side=side,
    )


BTTS = _leg("a", "both_teams_to_score", "Both teams to score?")
TOTAL = _leg("b", "total", "Chelsea vs. Arsenal: O/U 2.5", "Over")
SPREAD = _leg("c", "spread", "Spread: Arsenal (-1.5)", "Arsenal")
WIN = _leg("d", "moneyline", "Will Arsenal win on Saturday?")
HIGHER = _leg("e", "total", "Chelsea vs. Arsenal: O/U 3.5", "Over")


@pytest.mark.parametrize(
    "first,second,rho,expected",
    [
        (BTTS, TOTAL, 0.688, 0.4559763994701436),
        (replace(BTTS, outcome_side="No"), TOTAL, -0.688, 0.2302974570429157),
        (BTTS, replace(TOTAL, outcome_side="Under"), -0.688, 0.2302974570429157),
        (BTTS, SPREAD, -0.353, 0.2871593636571904),
        (BTTS, replace(SPREAD, outcome_side="Chelsea"), 0.353, 0.39563370754798577),
        (WIN, BTTS, -0.440, 0.2732692514000488),
        (BTTS, replace(WIN, title="Will the match end in a draw?"), 0.438, 0.40969851641598987),
        (
            TOTAL,
            replace(HIGHER, title="Chelsea vs. Arsenal: Arsenal O/U 1.5"),
            0.576,
            0.4340539152175178,
        ),
        (
            TOTAL,
            replace(HIGHER, title="Chelsea vs. Arsenal: 1st half O/U 0.5"),
            0.621,
            0.4425673459440863,
        ),
    ],
)
def test_frozen_day1_pairs(first, second, rho, expected):
    result = price_empirical_copula([first, second], [0.55, 0.62])
    assert result.fair_prob == pytest.approx(expected, abs=1e-12)
    assert result.independent_prob == pytest.approx(0.55 * 0.62)
    assert result.max_abs_rho == abs(rho)
    assert result.corr_matrix[0, 1] == rho
    assert result.has_same_game and not result.has_unmodeled_se
    assert result.model_tags == ("day1_copula",)


def test_old_model_deliberately_uses_raw_event_ids_and_subtypes():
    split = price_empirical_copula([BTTS, replace(TOTAL, event_id="more")], [0.55, 0.62])
    assert split.fair_prob == split.independent_prob
    assert not split.has_same_game and split.model_tags == ("indep",)
    unknown = price_empirical_copula([replace(BTTS, subtype="prop"), TOTAL], [0.55, 0.62])
    assert unknown.has_unmodeled_se
    # Explicit zero in the table is a modeled pair and must survive the desk's guard.
    dog = price_empirical_copula([WIN, BTTS], [0.49, 0.62])
    assert not dog.has_unmodeled_se and dog.max_abs_rho == 0.0
    assert dog.fair_prob == dog.independent_prob


def test_day2_handicap_was_not_a_favorite_spread():
    handicap = replace(SPREAD, title="Game Handicap: Arsenal (-1.5) vs Chelsea (+1.5)")
    result = price_empirical_copula([WIN, handicap], [0.6, 0.5])
    assert result.has_unmodeled_se and result.fair_prob == 0.3


def test_subset_reduction_and_contradiction():
    subset = price_empirical_copula([TOTAL, HIGHER], [0.62, 0.40])
    assert subset.fair_prob == 0.4 and subset.model_tags == ("exact_subset",)
    assert subset.sensitivities == (0.0, 1.0)
    reduced = price_empirical_copula([BTTS, TOTAL, HIGHER], [0.55, 0.62, 0.40])
    assert reduced.fair_prob == pytest.approx(0.3330882903244594, abs=1e-12)
    assert reduced.sensitivities[1] == 0.0
    duplicate = replace(SPREAD, leg_condition_id=WIN.leg_condition_id)
    contradiction = price_empirical_copula([WIN, duplicate], [0.62, 0.4])
    assert contradiction.has_contradiction and contradiction.fair_prob == 0.0
    assert contradiction.model_tags == ("exact_zero",)


def test_three_way_copula_is_deterministic_and_has_no_future_state():
    legs = [BTTS, TOTAL, SPREAD]
    result = price_empirical_copula(legs, [0.55, 0.62, 0.4])
    assert result.fair_prob == pytest.approx(0.1658812072450231, abs=1e-5)
    price_empirical_copula(legs, [0.91, 0.06, 0.12])
    replay = price_empirical_copula(legs, [0.55, 0.62, 0.4], compute_sensitivities=False)
    assert replay.fair_prob == result.fair_prob and replay.sensitivities == ()


def test_m7_quote_only_mode_matches_full_multivariate_price():
    from poly_rfq.pricing.physics import _component_cdf, price_combo_m7

    legs = [BTTS, TOTAL, SPREAD]
    ps = [0.55, 0.62, 0.4]
    _component_cdf.cache_clear()
    priced = price_combo_m7(legs, ps)
    assert _component_cdf.cache_info().misses > 0
    lean = price_combo_m7(legs, ps, compute_sensitivities=False)
    assert _component_cdf.cache_info().hits > 0
    assert len(priced.sensitivities) == 3 and lean.sensitivities == ()
    assert priced.fair_prob == lean.fair_prob
    assert priced.corr_matrix.tobytes() == lean.corr_matrix.tobytes()
