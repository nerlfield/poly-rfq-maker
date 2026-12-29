"""Unified M7 4D Latent-Score Physics Engine & clean market-metadata parser.

Zero historical training parameters — cannot overfit single-leg calibration drift:
  1. Canonical `match_key` (slug prefix -> 'Team A vs Team B' -> event_id fallback),
     closing the Polymarket split-event bug that hides ~69% of live same-game combos.
  2. Tier 1 (Exact Logic / Score-Polytope Frechet Bounds):
     - Duplicate/contradictory condition_id, protocol `neg_risk_market_id`, knockout chains
     - Exact boolean polytope checks on 4D integer goals (H1, A1, H2, A2):
       A ∩ B = ∅ -> ZERO (0.0), A ⊆ B -> UPPER (min), A ∪ B = Ω -> LOWER (max(0, p1+p2-1)).
  3. Tier 2 (Marginal-Anchored Generative Latent-Factor Physics):
     - Soccer: Fast 2D+1D 4D half-by-half Dixon-Coles calibrated causally per match from live CLOB.
     - NBA / NFL / NHL: Analytical 4D Bivariate Gaussian score arithmetic (0, +-1/sqrt(2)).
     - Esports BO3: Hierarchical Beta-Binomial 3-map combinatorics.
  4. Exact negation symmetry for No/Under legs + explicit `unmodeled_se` flag for corners / props.
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import gammaln, ndtr, ndtri
from scipy.stats import beta as beta_dist
from scipy.stats import multivariate_normal

from poly_rfq.config import DESK_BOOK_AGE_MS, LEGACY_BOOK_AGE_MS
from poly_rfq.pricing.leg_fair import bounded_book_mid
from poly_rfq.types import LegBook, LegMeta

# 12-point Gauss-Legendre quadrature for fast exact 2D Gaussian copula CDF
_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)
_INV_2PI = 1.0 / (2.0 * math.pi)

# Precomputed 2D (9x9) and 4D (6x6x6x6) integer soccer score grids
_G2D = 9
_H2D = np.broadcast_to(np.arange(_G2D)[:, None], (_G2D, _G2D))
_A2D = np.broadcast_to(np.arange(_G2D)[None, :], (_G2D, _G2D))
_LG2D = gammaln(np.arange(_G2D) + 1)

_G1, _G2 = 6, 6
_SH4 = (_G1, _G1, _G2, _G2)
_H1_G = np.broadcast_to(np.arange(_G1)[:, None, None, None], _SH4)
_A1_G = np.broadcast_to(np.arange(_G1)[None, :, None, None], _SH4)
_H2_G = np.broadcast_to(np.arange(_G2)[None, None, :, None], _SH4)
_A2_G = np.broadcast_to(np.arange(_G2)[None, None, None, :], _SH4)
_HF_G = _H1_G + _H2_G
_AF_G = _A1_G + _A2_G
_LG1 = gammaln(np.arange(_G1) + 1)

_TEAM_STOPWORDS = frozenset(
    {
        "fc",
        "cf",
        "sc",
        "ac",
        "club",
        "city",
        "united",
        "real",
        "de",
        "la",
        "as",
        "fk",
        "sk",
        "bk",
        "if",
        "sv",
        "afc",
    }
)
_PLAYER_PROP_SUBTYPES = frozenset({"prop", "assists", "rebounds", "threes", "steals", "blocks"})


# ---------------------------------------------------------------------------
# Clean Metadata Parsers (immune to broken catalog line_value / event_id / subtype)
# ---------------------------------------------------------------------------


def extract_match_key(meta: LegMeta) -> str:
    """Canonical match identifier grouping main + More Markets + hex fallback event_ids."""
    sl = (meta.slug or "").lower().strip()
    m = re.match(r"^([a-z0-9]+-[a-z0-9]+-[a-z0-9]+-\d{4}-\d{2}-\d{2})", sl)
    if m:
        return f"slug:{m.group(1)}"
    t = (meta.title or "").lower().strip()
    m2 = re.search(r"([a-z0-9 .'-]{3,40})\s+vs\.?\s+([a-z0-9 .'-]{3,40}?)(?::|\s*-|\s*\(|$)", t)
    if m2:
        a, b = sorted((m2.group(1).strip(), m2.group(2).strip()))
        return f"vs:{a}|{b}"
    return f"ev:{meta.event_id}" if meta.event_id else f"pid:{meta.leg_position_id}"


def parse_sport_from_meta(meta: LegMeta) -> str:
    tags_s = " ".join(meta.tags) if meta.tags else ""
    t = f"{tags_s} {meta.title} {meta.slug} {meta.category}".lower()
    if any(
        k in t
        for k in (
            "counter-strike",
            "cs2",
            "dota 2",
            "dota2",
            "league of legends",
            "lol-",
            "valorant",
            "rocket league",
            "rl-",
            "esports",
            "map 1",
            "map 2",
            "(bo3)",
            "(bo5)",
        )
    ):
        return "esports"
    if any(k in t for k in ("nba", "basketball", "cbb", "ncaa")):
        return "nba"
    if any(k in t for k in ("nfl", "football", "cfb")):
        return "nfl"
    if any(k in t for k in ("nhl", "hockey")):
        return "nhl"
    if any(k in t for k in ("tennis", "atp", "wta", "itf")):
        return "tennis"
    if any(k in t for k in ("ufc", "mma")):
        return "ufc"
    if "cricket" in t:
        return "cricket"
    if any(k in t for k in ("crypto", "btc", "bitcoin", "eth", "ethereum", "sol", "solana")):
        return "crypto"
    if any(k in t for k in ("politic", "trump", "election", "senate", "president")):
        return "politics"
    if meta.category == "sports" or any(k in t for k in ("soccer", " fc", "vs.")):
        return "soccer"
    return (meta.category or "other").lower()


def parse_period_str(title: str, slug: str = "") -> str:
    tl = f"{title} {slug}".lower()
    if any(k in tl for k in ("1st half", "first half", " 1h", "-1h", "halftime")):
        return "1h"
    if any(k in tl for k in ("2nd half", "second half", " 2h", "-2h")):
        return "2h"
    m = re.search(r"(?:map|game)\s*(\d)", tl)
    if m:
        return f"map{m.group(1)}"
    m2 = re.search(r"\b([1-4]q|quarter\s*[1-4])\b", tl)
    if m2:
        return m2.group(1).replace(" ", "")
    return "full"


def parse_clean_line(title: str, slug: str = "") -> float | None:
    """Extract real betting line (after O/U, inside (-X.5), or from slug) — never team years or '1st Half'."""
    t = str(title or "")
    m = re.search(r"(?:O/U|Over/Under)\s*(\d+(?:\.\d+)?)", t, re.I)
    if m:
        return float(m.group(1))
    m2 = re.search(r"\(([+-]?\d+(?:\.\d+)?)\)", t)
    if m2:
        return float(m2.group(1))
    ms = re.search(r"(?:total|spread-[a-z]+)-(\d+)(?:pt(\d+))?", str(slug or "").lower())
    if ms:
        return float(f"{ms.group(1)}.{ms.group(2) or '0'}")
    return None


def parse_clean_subtype_from_meta(meta: LegMeta) -> str:
    t = (meta.title or "").lower()
    sl = (meta.slug or "").lower()
    st = (meta.subtype or "").lower()
    os_l = (meta.outcome_side or "").strip().lower()
    if os_l in ("odd", "even") or "odd/even" in t:
        return "odd_even"
    if "corner" in t or "corner" in sl:
        return "corners"
    if "both teams to score" in t or "-btts" in sl:
        return "btts_1h" if ("first half" in t or "1st half" in t or "1h" in sl) else "btts"
    if "exact score" in t:
        return "exact_score"
    if "exact margin" in t:
        return "exact_margin"
    if "games total" in t:
        return "esports_games_total"
    if "total rounds" in t:
        return "esports_rounds_total"
    if "total kills" in t:
        return "esports_kills_total"
    if "spread:" in t or "-spread-" in sl or "handicap" in t:
        return "spread"
    if "o/u" in t or "over/under" in t:
        if st in _PLAYER_PROP_SUBTYPES:
            return st
        if any(k in t for k in (": points", ": rebounds", ": assists", ": threes", ": yards")):
            return "prop"
        return "total"
    if (
        any(k in t for k in ("win on", "winner", "vs.", " vs ", "end in a draw"))
        and st in ("moneyline", "spread")
        and "spread" not in t
        and "handicap" not in t
    ):
        return "moneyline"
    return st or "unknown"


def parse_outcome_sign(outcome_side: str) -> int:
    return -1 if str(outcome_side or "").strip().lower() in ("no", "under", "even") else 1


def extract_team_name(meta: LegMeta, clean_st: str) -> str:
    t = str(meta.title or "")
    tl = t.lower()
    if clean_st == "moneyline":
        if "will " in tl and " win " in tl:
            idx_w = tl.find("will ") + 5
            idx_e = tl.find(" win ", idx_w)
            if idx_e > idx_w:
                return t[idx_w:idx_e].strip().lower()
        if "draw" in tl:
            return "__draw__"
        return str(meta.outcome_side or "").strip().lower()
    if clean_st in ("spread", "soccer_team_to_advance"):
        return str(meta.outcome_side or "").strip().lower()
    if clean_st == "soccer_halftime_result":
        if " leading at halftime" in tl:
            return tl.split(" leading at halftime", 1)[0].strip()
        if "draw" in tl or "tied" in tl:
            return "__draw__"
    if clean_st == "total" and ":" in t and re.search(r"O/U|Over/Under", t, re.I):
        mid = re.split(r"O/U|Over/Under", t.split(":", 1)[1], flags=re.I)[0]
        mid = re.sub(
            r"\b(1h|2h|1st half|first half|2nd half|second half|team total)\b",
            "",
            mid,
            flags=re.I,
        ).strip().lower()
        if len(mid) > 1:
            return mid
    if clean_st in _PLAYER_PROP_SUBTYPES and ":" in t:
        return "player:" + t.split(":", 1)[0].strip().lower()
    return ""


def fuzzy_same_team(t1: str, t2: str) -> bool:
    if not t1 or not t2 or t1 == "__draw__" or t2 == "__draw__":
        return False
    if t1 == t2 or t1 in t2 or t2 in t1:
        return True
    w1 = {w for w in re.split(r"\W+", t1) if len(w) >= 3 and w not in _TEAM_STOPWORDS}
    w2 = {w for w in re.split(r"\W+", t2) if len(w) >= 3 and w not in _TEAM_STOPWORDS}
    return bool(w1 & w2)


@dataclass(frozen=True, slots=True)
class ParsedLeg:
    leg_position_id: str
    leg_condition_id: str
    event_id: str
    neg_risk_market_id: str
    match_key: str
    sport: str
    period: str
    true_line: float | None
    clean_st: str
    sign: int
    team: str
    is_team_tot: bool
    is_fav_spread: bool
    is_live: bool
    title: str
    outcome_side: str
    category: str


@lru_cache(maxsize=65536)
def _parse_leg_meta_cached(
    leg_position_id: str,
    leg_condition_id: str,
    outcome_side: str,
    event_id: str,
    neg_risk_market_id: str,
    category: str,
    subtype: str,
    entity: str,
    direction_sign: int,
    line_value: float | None,
    slug: str,
    title: str,
    tags: tuple[str, ...],
    is_live: bool,
) -> ParsedLeg:
    meta = LegMeta(
        leg_position_id=leg_position_id,
        leg_condition_id=leg_condition_id,
        outcome_side=outcome_side,
        event_id=event_id,
        neg_risk_market_id=neg_risk_market_id,
        category=category,
        subtype=subtype,
        entity=entity,
        direction_sign=direction_sign,
        line_value=line_value,
        slug=slug,
        title=title,
        tags=tags,
        is_live=is_live,
    )
    clean_st = parse_clean_subtype_from_meta(meta)
    true_line = parse_clean_line(title, slug)
    team = extract_team_name(meta, clean_st)
    is_team_tot = clean_st == "total" and bool(team) and not team.startswith("player:")
    is_fav_spread = (
        clean_st == "spread"
        and true_line is not None
        and true_line < 0.0
        and bool(team)
        and team in (title or "").lower()
    )
    return ParsedLeg(
        leg_position_id=leg_position_id,
        leg_condition_id=leg_condition_id,
        event_id=event_id,
        neg_risk_market_id=neg_risk_market_id,
        match_key=extract_match_key(meta),
        sport=parse_sport_from_meta(meta),
        period=parse_period_str(title, slug),
        true_line=true_line,
        clean_st=clean_st,
        sign=parse_outcome_sign(outcome_side),
        team=team,
        is_team_tot=is_team_tot,
        is_fav_spread=is_fav_spread,
        is_live=is_live,
        title=title,
        outcome_side=outcome_side,
        category=category,
    )


def parse_leg_meta(meta: LegMeta) -> ParsedLeg:
    return _parse_leg_meta_cached(
        meta.leg_position_id,
        meta.leg_condition_id,
        meta.outcome_side,
        meta.event_id,
        meta.neg_risk_market_id,
        meta.category,
        meta.subtype,
        meta.entity,
        int(meta.direction_sign),
        meta.line_value,
        meta.slug,
        meta.title,
        meta.tags if isinstance(meta.tags, tuple) else tuple(meta.tags),
        bool(meta.is_live),
    )


# ---------------------------------------------------------------------------
# Fast Gaussian Copula + Implied Rho Inversion
# ---------------------------------------------------------------------------


def gaussian_pair_cdf(p1: float, p2: float, rho: float) -> float:
    p1 = min(1.0 - 1e-4, max(1e-4, float(p1)))
    p2 = min(1.0 - 1e-4, max(1e-4, float(p2)))
    rho = min(0.98, max(-0.98, float(rho)))
    if abs(rho) < 1e-4:
        return p1 * p2
    z1 = float(ndtri(p1))
    z2 = float(ndtri(p2))
    ha = 0.5 * math.asin(rho)
    th = ha * (_GL_X + 1.0)
    sin_t = np.sin(th)
    cos2_t = np.maximum(1e-12, np.cos(th) ** 2)
    ex = -(z1 * z1 - 2.0 * sin_t * z1 * z2 + z2 * z2) / (2.0 * cos2_t)
    val = p1 * p2 + ha * _INV_2PI * float(np.dot(np.exp(ex), _GL_W))
    return float(min(min(p1, p2), max(max(0.0, p1 + p2 - 1.0), val)))


def invert_implied_rho(p1: float, p2: float, p_joint: float) -> float:
    lo = max(0.0, p1 + p2 - 1.0)
    hi = min(p1, p2)
    if hi - lo < 1e-6:
        return 0.0
    if p_joint >= hi - 1e-5:
        return 0.95
    if p_joint <= lo + 1e-5:
        return -0.95
    if abs(p_joint - p1 * p2) < 1e-6:
        return 0.0
    try:
        return float(brentq(lambda r: gaussian_pair_cdf(p1, p2, r) - p_joint, -0.95, 0.95, xtol=1e-4))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Fast 2D+1D Soccer 4D Half-by-Half Dixon-Coles Calibrator
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Soccer4DModel:
    team_a: str
    team_b: str
    lam_h: float
    lam_a: float
    alpha_1h: float
    grid_4d: np.ndarray


def _dc_grid_2d(lh: float, la: float, tau: float = -0.06) -> np.ndarray:
    ph = np.exp(-lh + np.arange(_G2D) * math.log(max(lh, 1e-5)) - _LG2D)
    pa = np.exp(-la + np.arange(_G2D) * math.log(max(la, 1e-5)) - _LG2D)
    mat = ph[:, None] * pa[None, :]
    mat[0, 0] *= max(0.05, 1.0 - lh * la * tau)
    mat[0, 1] *= max(0.05, 1.0 + lh * tau)
    mat[1, 0] *= max(0.05, 1.0 + la * tau)
    mat[1, 1] *= max(0.05, 1.0 - tau)
    return mat / mat.sum()


def _dc_grid_4d(lh: float, la: float, alp: float = 0.44, tau: float = -0.06) -> np.ndarray:
    lh1, la1 = max(1e-4, lh * alp), max(1e-4, la * alp)
    lh2, la2 = max(1e-4, lh * (1.0 - alp)), max(1e-4, la * (1.0 - alp))
    ph1 = np.exp(-lh1 + np.arange(_G1) * math.log(lh1) - _LG1)
    pa1 = np.exp(-la1 + np.arange(_G1) * math.log(la1) - _LG1)
    ph2 = np.exp(-lh2 + np.arange(_G2) * math.log(lh2) - _LG1)
    pa2 = np.exp(-la2 + np.arange(_G2) * math.log(la2) - _LG1)
    mat = (
        ph1[:, None, None, None]
        * pa1[None, :, None, None]
        * ph2[None, None, :, None]
        * pa2[None, None, None, :]
    )
    mat[(_HF_G == 0) & (_AF_G == 0)] *= max(0.05, 1.0 - lh * la * tau)
    mat[(_HF_G == 0) & (_AF_G == 1)] *= max(0.05, 1.0 + lh * tau)
    mat[(_HF_G == 1) & (_AF_G == 0)] *= max(0.05, 1.0 + la * tau)
    mat[(_HF_G == 1) & (_AF_G == 1)] *= max(0.05, 1.0 - tau)
    return (mat / mat.sum()).astype(np.float32)


def _soccer_mask_on_grid(
    leg: ParsedLeg, team_a: str, team_b: str, H: np.ndarray, A: np.ndarray
) -> np.ndarray | None:
    st, line, sign, tm = leg.clean_st, leg.true_line, leg.sign, leg.team
    mask: np.ndarray | None = None
    if st in ("moneyline", "soccer_halftime_result"):
        if tm == "__draw__":
            mask = H == A
        elif fuzzy_same_team(tm, team_a):
            mask = H > A
        elif fuzzy_same_team(tm, team_b):
            mask = A > H
    elif st in ("btts", "btts_1h"):
        mask = (H >= 1) & (A >= 1)
    elif st == "total" and line is not None:
        if leg.is_team_tot:
            if fuzzy_same_team(tm, team_a):
                mask = H > line
            elif fuzzy_same_team(tm, team_b):
                mask = A > line
        else:
            mask = (H + A) > line
    elif st == "spread" and line is not None:
        eff = line if leg.is_fav_spread else abs(line)
        if fuzzy_same_team(tm, team_a):
            mask = (H - A) + eff > 0
        elif fuzzy_same_team(tm, team_b):
            mask = (A - H) + eff > 0
    elif st == "exact_score":
        m = re.search(r"(\d+)\s*-\s*(\d+)", leg.title)
        if m:
            sh, sa = int(m.group(1)), int(m.group(2))
            tl = leg.title.lower()
            pa = tl.find(team_a.split()[0]) if team_a else -1
            pb = tl.find(team_b.split()[0]) if team_b else -1
            if pa >= 0 and pb >= 0 and pb < pa:
                sh, sa = sa, sh
            mask = (H == sh) & (A == sa)
    if mask is None:
        return None
    return (~mask) if sign == -1 else mask


def soccer_mask_4d(leg: ParsedLeg, team_a: str, team_b: str) -> np.ndarray | None:
    if leg.sport != "soccer":
        return None
    if leg.period == "1h" or leg.clean_st in ("btts_1h", "soccer_halftime_result"):
        return _soccer_mask_on_grid(leg, team_a, team_b, _H1_G, _A1_G)
    if leg.period == "2h":
        return _soccer_mask_on_grid(leg, team_a, team_b, _H2_G, _A2_G)
    if leg.period == "full":
        return _soccer_mask_on_grid(leg, team_a, team_b, _HF_G, _AF_G)
    return None


def fit_soccer_4d_from_quotes(
    parsed_legs: Sequence[ParsedLeg], probs: Sequence[float]
) -> Soccer4DModel | None:
    """Fast 2-stage match calibration strictly from live CLOB marginals of one match."""
    teams: list[str] = []
    for leg in parsed_legs:
        if (
            leg.clean_st == "moneyline"
            and leg.period == "full"
            and leg.team
            and leg.team != "__draw__"
            and leg.team not in teams
        ):
            teams.append(leg.team)
        if len(teams) == 2:
            break
    if len(teams) < 2:
        for leg in parsed_legs:
            m = re.search(r"^(.+?)\s+vs\.?\s+([^:]+)", leg.title)
            if m:
                teams = [m.group(1).strip().lower(), m.group(2).strip().lower()]
                break
    if len(teams) < 2:
        return None
    ta, tb = teams[0], teams[1]

    cal_full: list[tuple[np.ndarray, float, float]] = []
    cal_1h: list[tuple[np.ndarray, float]] = []
    seen_conds: set[str] = set()
    for leg, p in zip(parsed_legs, probs, strict=True):
        if not (0.01 < p < 0.99):
            continue
        if leg.leg_condition_id and leg.leg_condition_id in seen_conds:
            continue
        if leg.leg_condition_id:
            seen_conds.add(leg.leg_condition_id)
        if leg.period == "1h" or leg.clean_st in ("btts_1h", "soccer_halftime_result"):
            m1 = _soccer_mask_on_grid(leg, ta, tb, _H2D[:_G1, :_G1], _A2D[:_G1, :_G1])
            if m1 is not None:
                cal_1h.append((m1, float(p)))
        elif leg.period == "full":
            m2 = _soccer_mask_on_grid(leg, ta, tb, _H2D, _A2D)
            if m2 is not None:
                w = (
                    2.0
                    if leg.clean_st in ("moneyline", "btts")
                    or (leg.clean_st == "total" and not leg.is_team_tot and leg.true_line == 2.5)
                    else 0.5
                )
                cal_full.append((m2, float(p), w))
    if len(cal_full) < 2:
        return None

    def loss_2d(x: np.ndarray) -> float:
        lh = math.exp(float(np.clip(x[0], -2.0, 1.5)))
        la = math.exp(float(np.clip(x[1], -2.0, 1.5)))
        mat2 = _dc_grid_2d(lh, la)
        return sum(w * (float(mat2[m].sum()) - p) ** 2 for m, p, w in cal_full)

    res = minimize(
        loss_2d,
        np.array([0.3, 0.1]),
        method="Nelder-Mead",
        options={"maxiter": 55, "xatol": 2e-2, "fatol": 2e-4},
    )
    lh = math.exp(float(np.clip(res.x[0], -2.0, 1.5)))
    la = math.exp(float(np.clip(res.x[1], -2.0, 1.5)))

    alp = 0.44
    if cal_1h:

        def loss_1h(av: float) -> float:
            lh1, la1 = max(1e-4, lh * av), max(1e-4, la * av)
            ph1 = np.exp(-lh1 + np.arange(_G1) * math.log(lh1) - _LG1)
            pa1 = np.exp(-la1 + np.arange(_G1) * math.log(la1) - _LG1)
            mat1 = ph1[:, None] * pa1[None, :]
            mat1 /= mat1.sum()
            return sum((float(mat1[m].sum()) - p) ** 2 for m, p in cal_1h) + 0.15 * (av - 0.44) ** 2

        alp = float(minimize_scalar(loss_1h, bounds=(0.25, 0.65), method="bounded").x)

    return Soccer4DModel(
        team_a=ta,
        team_b=tb,
        lam_h=lh,
        lam_a=la,
        alpha_1h=alp,
        grid_4d=_dc_grid_4d(lh, la, alp=alp),
    )


class Soccer4DCalibrator:
    """Bounded LRU cache of strictly causal per-match 4D Dixon-Coles models."""

    def __init__(self, bucket_seconds: int = 600, max_entries: int = 1024) -> None:
        self.bucket_ns = max(1, bucket_seconds) * 1_000_000_000
        self.max_entries = max(16, max_entries)
        self._cache: OrderedDict[tuple[str, int], tuple[int, Soccer4DModel | None]] = OrderedDict()

    def invalidate(self, matches: set[str] | None = None) -> None:
        """Invalidate fitted AND negative entries; missing siblings may change the fit."""
        if matches is None:
            self._cache.clear()
        elif matches:
            for key in list(self._cache):
                if key[0] in matches:
                    self._cache.pop(key)

    def get_or_fit(
        self,
        match_key: str,
        now_ns: int,
        candidate_legs: Sequence[LegMeta],
        leg_books: Mapping[str, LegBook | None],
        *,
        max_stale_ms: float | None = None,
    ) -> Soccer4DModel | None:
        bucket = now_ns // self.bucket_ns if now_ns > 0 else 0
        # New captures require proof at *this* request, including calibration
        # siblings. A cached fit must not reintroduce a now-unhealthy source.
        checked = any(
            (b := leg_books.get(m.leg_position_id)) is not None and b.ws_verified_ns is not None
            for m in candidate_legs
        )
        if max_stale_ms is None:
            max_stale_ms = DESK_BOOK_AGE_MS if checked else LEGACY_BOOK_AGE_MS
        key = (match_key, bucket)
        cached = None if checked else self._cache.get(key)
        if cached is not None and cached[0] <= now_ns:
            self._cache.move_to_end(key)
            return cached[1]

        parsed_list: list[ParsedLeg] = []
        prob_list: list[float] = []
        for meta in candidate_legs:
            book = leg_books.get(meta.leg_position_id)
            if book is None or book.recv_ts_ns <= 0:
                continue
            if checked and book.ws_verified_ns != now_ns:
                continue
            if now_ns > 0 and (
                book.observed_ts_ns > now_ns or not 0 <= now_ns - book.recv_ts_ns <= max_stale_ms * 1e6
            ):
                continue
            p = bounded_book_mid(book)
            if p is None or not (0.01 < p < 0.99):
                continue
            if book.best_ask - book.best_bid > 0.12:
                continue
            pl = parse_leg_meta(meta)
            if pl.sport != "soccer":
                continue
            parsed_list.append(pl)
            prob_list.append(float(p))

        model = fit_soccer_4d_from_quotes(parsed_list, prob_list) if len(parsed_list) >= 2 else None
        if cached is None and not checked:
            self._cache[key] = (now_ns, model)
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
        return model


# ---------------------------------------------------------------------------
# NBA / NFL / NHL 4D Gaussian & Esports BO3 Beta-Binomial
# ---------------------------------------------------------------------------


def _gaussian_score_rho(a: ParsedLeg, b: ParsedLeg) -> tuple[str | None, float]:
    same_p = a.period == b.period
    same_t = fuzzy_same_team(a.team, b.team)
    opp_t = bool(a.team and b.team and a.team != "__draw__" and b.team != "__draw__" and not same_t)
    sa, sb, sprod = a.clean_st, b.clean_st, a.sign * b.sign

    if sa == "total" and sb == "total":
        if same_p and a.is_team_tot == b.is_team_tot:
            if (not a.is_team_tot) or same_t:
                return ("UPPER" if sprod > 0 else "LOWER"), (0.95 if sprod > 0 else -0.95)
            return None, 0.0
        if {a.period, b.period} == {"1h", "full"} and (not a.is_team_tot) and (not b.is_team_tot):
            return None, float(sprod * 0.707)
        if a.is_team_tot != b.is_team_tot and same_p:
            return None, float(sprod * 0.707)
        return None, 0.0

    if sa in ("moneyline", "spread") and sb in ("moneyline", "spread"):
        if same_p:
            if same_t:
                return ("UPPER" if sprod > 0 else "LOWER"), (0.95 if sprod > 0 else -0.95)
            if opp_t:
                return ("LOWER" if sprod > 0 else "UPPER"), (-0.95 if sprod > 0 else 0.95)
        if {a.period, b.period} == {"1h", "full"}:
            if same_t:
                return None, float(sprod * 0.707)
            if opp_t:
                return None, float(-sprod * 0.707)
        return None, 0.0

    (s1, _r1), (s2, r2) = sorted([(sa, a), (sb, b)], key=lambda x: x[0])
    if s1 in ("moneyline", "spread") and s2 == "total" and same_p:
        if not r2.is_team_tot:
            return None, 0.0
        if same_t:
            return None, float(sprod * 0.707)
        if opp_t:
            return None, float(-sprod * 0.707)
    return None, 0.0


def _bo3_implied_rho(
    a: ParsedLeg, b: ParsedLeg, p1: float, p2: float, kappa: float = 16.0
) -> float | None:
    sa, sb, pa, pb = a.clean_st, b.clean_st, a.period, b.period
    same_t = fuzzy_same_team(a.team, b.team)
    u = (np.arange(25) + 0.5) / 25.0

    if sa == "moneyline" and sb == "moneyline":
        if {pa, pb} in ({"map1", "full"}, {"map2", "full"}):
            p_map = p1 if pa != "full" else p2
            q0 = float(np.clip(p_map if same_t else (1.0 - p_map), 0.05, 0.95))
            qs = beta_dist.ppf(u, kappa * q0, kappa * (1.0 - q0))
            rho = invert_implied_rho(
                float(np.mean(qs)),
                float(np.mean(qs**2 * (3.0 - 2.0 * qs))),
                float(np.mean(qs * (2.0 * qs - qs**2))),
            )
            return rho if same_t else -rho
        if {pa, pb} == {"map1", "map2"}:
            q0 = float(np.clip(0.5 * (p1 + (p2 if same_t else (1.0 - p2))), 0.05, 0.95))
            qs = beta_dist.ppf(u, kappa * q0, kappa * (1.0 - q0))
            rho = invert_implied_rho(float(np.mean(qs)), float(np.mean(qs)), float(np.mean(qs**2)))
            return rho if same_t else -rho

    (s1, r1, _), (s2, r2, p_2) = sorted([(sa, a, p1), (sb, b, p2)], key=lambda x: x[0])
    if s1 == "esports_games_total" and s2 == "moneyline":
        sgn_tot = r1.sign
        if r2.period in ("map1", "map2"):
            q0 = float(np.clip(p_2, 0.05, 0.95))
            qs = beta_dist.ppf(u, kappa * q0, kappa * (1.0 - q0))
            return (
                invert_implied_rho(
                    float(np.mean(qs)),
                    float(np.mean(2.0 * qs * (1.0 - qs))),
                    float(np.mean(qs * (1.0 - qs))),
                )
                * sgn_tot
            )
        if r2.period == "full":
            q0 = float(
                brentq(lambda q: q**2 * (3.0 - 2.0 * q) - float(np.clip(p_2, 0.02, 0.98)), 0.01, 0.99)
            )
            qs = beta_dist.ppf(u, kappa * q0, kappa * (1.0 - q0))
            return (
                invert_implied_rho(
                    float(np.mean(qs**2 * (3.0 - 2.0 * qs))),
                    float(np.mean(2.0 * qs * (1.0 - qs))),
                    float(np.mean(2.0 * qs**2 * (1.0 - qs))),
                )
                * sgn_tot
            )

    if sa == "esports_rounds_total" and sb == "esports_rounds_total" and pa != pb:
        return float(0.18 * a.sign * b.sign)
    return None


@dataclass(slots=True)
class PairPhysicsResult:
    exact_mode: str | None  # None | 'ZERO' | 'UPPER' | 'LOWER'
    rho: float
    source: str
    is_same_game: bool
    is_unmodeled_se: bool = False


def eval_pair_physics(
    a: ParsedLeg,
    b: ParsedLeg,
    p_a: float,
    p_b: float,
    s4d: Soccer4DModel | None,
) -> PairPhysicsResult:
    same_game = a.match_key == b.match_key or (bool(a.event_id) and a.event_id == b.event_id)
    if not same_game:
        return PairPhysicsResult(None, 0.0, "independent", False, False)

    if a.leg_condition_id and a.leg_condition_id == b.leg_condition_id:
        if a.sign == b.sign:
            return PairPhysicsResult("UPPER", 0.95, "exact_cond", True, False)
        return PairPhysicsResult("ZERO", -0.95, "exact_cond", True, False)

    if a.neg_risk_market_id and a.neg_risk_market_id == b.neg_risk_market_id:
        if a.sign == 1 and b.sign == 1:
            return PairPhysicsResult("ZERO", -0.95, "exact_negrisk", True, False)
        if a.sign != b.sign:
            return PairPhysicsResult("UPPER", 0.95, "exact_negrisk", True, False)
        return PairPhysicsResult("LOWER", -0.95, "exact_negrisk", True, False)

    sp = a.sport
    if sp == "soccer":
        sts = {a.clean_st, b.clean_st}
        sprod = a.sign * b.sign
        if "soccer_extra_time" in sts and "soccer_penalty_shootout" in sts:
            return PairPhysicsResult("UPPER" if sprod > 0 else "LOWER", 0.95 * sprod, "exact_ko", True)
        if "soccer_extra_time" in sts and "moneyline" in sts:
            ml = a if a.clean_st == "moneyline" else b
            if ml.team == "__draw__":
                return PairPhysicsResult("UPPER" if sprod > 0 else "LOWER", 0.95 * sprod, "exact_ko", True)
            if a.sign == 1 and b.sign == 1:
                return PairPhysicsResult("ZERO", -0.95, "exact_ko", True)
            return PairPhysicsResult("UPPER", 0.95, "exact_ko", True)
        if "soccer_team_to_advance" in sts and "moneyline" in sts:
            same_t = fuzzy_same_team(a.team, b.team)
            opp_t = bool(a.team and b.team and a.team != "__draw__" and b.team != "__draw__" and not same_t)
            if same_t:
                return PairPhysicsResult("UPPER" if sprod > 0 else "LOWER", 0.95 * sprod, "exact_ko", True)
            if opp_t and a.sign == 1 and b.sign == 1:
                return PairPhysicsResult("ZERO", -0.95, "exact_ko", True)

        if s4d is not None:
            ma = soccer_mask_4d(a, s4d.team_a, s4d.team_b)
            mb = soccer_mask_4d(b, s4d.team_a, s4d.team_b)
            if ma is not None and mb is not None:
                if not np.any(ma & mb):
                    return PairPhysicsResult("ZERO", -0.95, "polytope_zero", True)
                if np.all(ma <= mb) or np.all(mb <= ma):
                    return PairPhysicsResult("UPPER", 0.95, "polytope_upper", True)
                if np.all(ma | mb):
                    return PairPhysicsResult("LOWER", -0.95, "polytope_lower", True)
                rho = invert_implied_rho(
                    float(s4d.grid_4d[ma].sum()),
                    float(s4d.grid_4d[mb].sum()),
                    float(s4d.grid_4d[ma & mb].sum()),
                )
                return PairPhysicsResult(None, rho, "dc_4d", True)
        return PairPhysicsResult(None, 0.0, "unmodeled_se", True, True)

    if sp in ("nba", "nfl", "nhl"):
        if a.clean_st in _PLAYER_PROP_SUBTYPES or b.clean_st in _PLAYER_PROP_SUBTYPES:
            return PairPhysicsResult(None, 0.0, "unmodeled_se", True, True)
        ex, rho = _gaussian_score_rho(a, b)
        return PairPhysicsResult(ex, rho, "gauss_exact" if ex else "gauss_4d", True, False)

    if sp == "esports":
        rho_e = _bo3_implied_rho(a, b, p_a, p_b)
        if rho_e is not None:
            return PairPhysicsResult(None, rho_e, "bo3_sim", True, False)
        return PairPhysicsResult(None, 0.0, "unmodeled_se", True, True)

    return PairPhysicsResult(None, 0.0, "unmodeled_se", True, True)


@dataclass(slots=True)
class ComboPhysicsResult:
    fair_prob: float
    independent_prob: float
    max_abs_rho: float
    corr_matrix: np.ndarray
    sensitivities: tuple[float, ...]
    has_same_game: bool
    has_contradiction: bool
    has_unmodeled_se: bool
    model_tags: tuple[str, ...]
    parsed_legs: tuple[ParsedLeg, ...]
    dc_params: dict[str, dict[str, float]] = field(default_factory=dict)
    study_diagnostics: list[dict] | None = None


@lru_cache(maxsize=8192)
def _component_cdf(zs: tuple[float, ...], covariance: bytes) -> float:
    """Memoize the seeded integral only when every input is bit-for-bit the same."""
    n = len(zs)
    sc = np.frombuffer(covariance, dtype=np.float64).reshape(n, n)
    return float(multivariate_normal.cdf(
        list(zs),
        mean=np.zeros(n),
        cov=sc,
        abseps=1e-4,
        maxpts=4000 * n,
        rng=np.random.default_rng(42),
    ))


def _eval_reduced_joint(
    probs: list[float], corr: np.ndarray, lower_pairs: set[tuple[int, int]]
) -> float:
    m = len(probs)
    if m == 1:
        return probs[0]
    visited = [False] * m
    total_p = 1.0
    for start in range(m):
        if visited[start]:
            continue
        comp: list[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in range(m):
                if not visited[v] and abs(corr[u, v]) > 1e-4:
                    visited[v] = True
                    stack.append(v)
        if len(comp) == 1:
            total_p *= probs[comp[0]]
        elif len(comp) == 2:
            i, j = min(comp), max(comp)
            if (i, j) in lower_pairs:
                total_p *= max(0.0, probs[i] + probs[j] - 1.0)
            else:
                total_p *= gaussian_pair_cdf(probs[i], probs[j], float(corr[i, j]))
        else:
            sc = corr[np.ix_(comp, comp)].copy()
            ev, evec = np.linalg.eigh(sc)
            if float(ev.min()) < 1e-4:
                sc = (evec * np.maximum(ev, 1e-3)) @ evec.T
                d = np.sqrt(np.maximum(np.diag(sc), 1e-12))
                sc = sc / np.outer(d, d)
            zs = tuple(float(ndtri(probs[idx])) for idx in comp)
            cdf_val = _component_cdf(zs, sc.astype(np.float64, copy=False).tobytes())
            lo = max(0.0, sum(probs[idx] for idx in comp) - (len(comp) - 1))
            hi = min(probs[idx] for idx in comp)
            total_p *= min(hi, max(lo, cdf_val))
    return float(min(min(probs), max(0.0, total_p)))


def _identity_matrix(n: int) -> np.ndarray:
    """Leak-free identity matrix (avoids numpy 2.4.0 flatiter C-memory leak in np.eye/fill_diagonal)."""
    a = np.zeros((n, n), dtype=float)
    for idx in range(n):
        a[idx, idx] = 1.0
    return a


def price_combo_m7(
    legs_meta: Sequence[LegMeta],
    leg_probs: Sequence[float],
    *,
    calibrator: Soccer4DCalibrator | None = None,
    match_legs_provider: Any = None,  # Callable[[str], Sequence[LegMeta]] | None
    leg_books: Mapping[str, LegBook | None] | None = None,
    now_ns: int = 0,
    corr_shock: float = 0.0,
    mode: str = "m7",
    compute_sensitivities: bool = True,
) -> ComboPhysicsResult:
    """Price any 2..50-leg combo with M7 4D Physics (or `mode='naive'`)."""
    if mode in ("s1", "s2", "s3", "s4", "s5"):
        from poly_rfq.pricing.soccer_study import price_study

        return price_study(
            legs_meta, leg_probs, mode=mode, calibrator=calibrator,
            match_legs_provider=match_legs_provider, leg_books=leg_books,
            now_ns=now_ns, corr_shock=corr_shock,
        )
    parsed = tuple(parse_leg_meta(m) for m in legs_meta)
    k = len(parsed)
    ps_orig = [min(1.0 - 1e-4, max(1e-4, float(p))) for p in leg_probs]
    ind_prob = float(np.prod(ps_orig))
    full_corr = _identity_matrix(k)

    if mode == "naive":
        se_flag = len({pl.match_key for pl in parsed}) < k
        sens = tuple(
            ind_prob / max(1e-4, ps_orig[i]) for i in range(k)
        )
        return ComboPhysicsResult(
            fair_prob=ind_prob,
            independent_prob=ind_prob,
            max_abs_rho=0.0,
            corr_matrix=full_corr,
            sensitivities=sens,
            has_same_game=se_flag,
            has_contradiction=False,
            has_unmodeled_se=False,
            model_tags=("naive",),
            parsed_legs=parsed,
        )

    # Calibrate 4D Dixon-Coles for any soccer match appearing >=2 times in this combo
    mk_counts: dict[str, int] = {}
    for pl in parsed:
        mk_counts[pl.match_key] = mk_counts.get(pl.match_key, 0) + 1

    s4d_by_mk: dict[str, Soccer4DModel | None] = {}
    dc_params: dict[str, dict[str, float]] = {}
    for pl in parsed:
        mk = pl.match_key
        if mk_counts[mk] >= 2 and pl.sport == "soccer" and mk not in s4d_by_mk:
            model: Soccer4DModel | None = None
            if calibrator is not None and match_legs_provider is not None and leg_books is not None:
                cands = match_legs_provider(mk)
                model = calibrator.get_or_fit(mk, now_ns, cands, leg_books)
            if model is None:
                # Fallback: fit from combo legs themselves if enough soccer legs present
                same_pl = [x for x in parsed if x.match_key == mk]
                same_ps = [ps_orig[idx] for idx, x in enumerate(parsed) if x.match_key == mk]
                model = fit_soccer_4d_from_quotes(same_pl, same_ps)
            s4d_by_mk[mk] = model
            if model is not None:
                dc_params[mk] = {
                    "lam_h": round(model.lam_h, 4),
                    "lam_a": round(model.lam_a, 4),
                    "alpha_1h": round(model.alpha_1h, 4),
                }

    # Build full pairwise audit + track active non-redundant indices
    has_se = False
    has_unm = False
    tags: set[str] = set()
    active_idxs = list(range(k))

    # 1. Exact contradiction & subset reduction
    changed = True
    while changed and len(active_idxs) > 1:
        changed = False
        for ai in range(len(active_idxs)):
            for aj in range(ai + 1, len(active_idxs)):
                i, j = active_idxs[ai], active_idxs[aj]
                pr = eval_pair_physics(
                    parsed[i], parsed[j], ps_orig[i], ps_orig[j], s4d_by_mk.get(parsed[i].match_key)
                )
                if pr.is_same_game:
                    has_se = True
                    tags.add(pr.source)
                if pr.exact_mode == "ZERO":
                    full_corr[i, j] = full_corr[j, i] = -1.0
                    return ComboPhysicsResult(
                        fair_prob=0.0,
                        independent_prob=ind_prob,
                        max_abs_rho=1.0,
                        corr_matrix=full_corr,
                        sensitivities=tuple(0.0 for _ in range(k)),
                        has_same_game=True,
                        has_contradiction=True,
                        has_unmodeled_se=False,
                        model_tags=("exact_zero",),
                        parsed_legs=parsed,
                        dc_params=dc_params,
                    )
                if pr.exact_mode == "UPPER":
                    full_corr[i, j] = full_corr[j, i] = 0.99
                    drop_pos = aj if ps_orig[i] <= ps_orig[j] else ai
                    active_idxs.pop(drop_pos)
                    changed = True
                    break
            if changed:
                break

    m = len(active_idxs)
    ps_act = [ps_orig[i] for i in active_idxs]
    if m == 1:
        keep_idx = active_idxs[0]
        sens = tuple(1.0 if i == keep_idx else 0.0 for i in range(k))
        return ComboPhysicsResult(
            fair_prob=ps_act[0],
            independent_prob=ind_prob,
            max_abs_rho=0.95,
            corr_matrix=full_corr,
            sensitivities=sens,
            has_same_game=has_se,
            has_contradiction=False,
            has_unmodeled_se=False,
            model_tags=tuple(sorted(tags)) or ("exact_subset",),
            parsed_legs=parsed,
            dc_params=dc_params,
        )

    # 2. Pairwise correlation matrix over active legs
    sub_corr = _identity_matrix(m)
    lower_pairs: set[tuple[int, int]] = set()
    max_rho = 0.0
    for ai in range(m):
        for aj in range(ai + 1, m):
            i, j = active_idxs[ai], active_idxs[aj]
            pr = eval_pair_physics(
                parsed[i], parsed[j], ps_orig[i], ps_orig[j], s4d_by_mk.get(parsed[i].match_key)
            )
            if not pr.is_same_game:
                continue
            has_se = True
            tags.add(pr.source)
            if pr.is_unmodeled_se:
                has_unm = True
            if pr.exact_mode == "LOWER":
                lower_pairs.add((ai, aj))
                rho = -0.98
            else:
                sgn_sh = 1.0 if pr.rho >= 0.0 else -1.0
                shock = corr_shock * sgn_sh if (pr.rho != 0.0 or pr.source == "dc_4d") else 0.0
                rho = float(np.clip(pr.rho + shock, -0.95, 0.95))
            sub_corr[ai, aj] = sub_corr[aj, ai] = rho
            full_corr[i, j] = full_corr[j, i] = rho
            max_rho = max(max_rho, abs(rho))

    fair_p = _eval_reduced_joint(ps_act, sub_corr, lower_pairs)

    # 3. Leg sensitivities dP / dp_i via fast central differences on active legs
    dp = 0.005
    # Desk collateral caps use the full ticket and never consume numerical derivatives.
    sens_arr = [0.0] * k if compute_sensitivities else []
    for ai, orig_i in enumerate(active_idxs if compute_sensitivities else ()):
        p0 = ps_act[ai]
        p_hi = min(1.0 - 1e-4, p0 + dp)
        p_lo = max(1e-4, p0 - dp)
        if p_hi <= p_lo + 1e-9:
            continue
        ps_hi = list(ps_act)
        ps_hi[ai] = p_hi
        ps_lo = list(ps_act)
        ps_lo[ai] = p_lo
        sens_arr[orig_i] = max(
            0.0,
            (_eval_reduced_joint(ps_hi, sub_corr, lower_pairs) - _eval_reduced_joint(ps_lo, sub_corr, lower_pairs))
            / (p_hi - p_lo),
        )

    return ComboPhysicsResult(
        fair_prob=fair_p,
        independent_prob=ind_prob,
        max_abs_rho=max_rho,
        corr_matrix=full_corr,
        sensitivities=tuple(sens_arr),
        has_same_game=has_se,
        has_contradiction=False,
        has_unmodeled_se=has_unm,
        model_tags=tuple(sorted(tags)) if tags else ("indep",),
        parsed_legs=parsed,
        dc_params=dc_params,
    )
