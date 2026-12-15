"""Strictly causal 3-layer correlation estimator and fast Gaussian / Student-t copula pricer.

Layers:
  A. Structural / Taxonomy Prior: duplicate-leg & Neg-Risk mutual-exclusion guards, same-event
     domain prior table, and cross-event Jaccard thematic prior.
  B. Empirical Co-Movement (< t_RFQ): synchronized active-bar exponentially weighted Pearson
     correlation on logit-transformed leg VWAP mids with Kish effective sample size n_eff.
  C. Empirical-Bayes Shrinkage & Uncertainty: rho_hat = w*rho_emp + (1-w)*rho_prior with
     volatility-scaled pairwise uncertainty delta_rho and PSD nearest-correlation projection.

Copula evaluation (< 2 ms p99):
  - Connected-component factorization across independent leg blocks.
  - m = 1: exact marginal p_1.
  - m = 2 (Gaussian): exact 16-point Gauss-Legendre bivariate normal CDF (< 0.05 ms).
  - m >= 3 (or Student-t): precomputed deterministic antithetic Sobol QMC (N = 4096, < 0.5 ms).
"""

from __future__ import annotations

import math
import re
from bisect import insort_right
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit, ndtr, ndtri
from scipy.stats import qmc
from scipy.stats import t as student_t

from poly_rfq.config import CorrelationConfig, PricingConfig
from poly_rfq.types import LegMeta, Settlement

# 16-point Gauss-Legendre nodes/weights on [-1, 1] for exact bivariate normal CDF integration
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)
_INV_2PI = 1.0 / (2.0 * math.pi)

# Generic high-level tags excluded from cross-event Jaccard thematic correlation
_GENERIC_TAGS = frozenset(
    {
        "sports",
        "politics",
        "crypto",
        "geopolitics",
        "finance",
        "world",
        "general",
        "other",
        "yes",
        "no",
        "2025",
        "2026",
        "2027",
    }
)

# Precomputed deterministic antithetic Sobol normal variates cached by (n_samples, max_dim, seed)
_SOBOL_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _get_sobol_normals(n_samples: int, dim: int, seed: int) -> np.ndarray:
    """Return deterministic `(n_samples, dim)` standard normal antithetic Sobol QMC draws."""
    cache_dim = max(dim, 16)
    if cache_dim > 64:
        cache_dim = dim
    key = (n_samples, cache_dim, seed)
    arr = _SOBOL_CACHE.get(key)
    if arr is None:
        half = max(64, n_samples // 2)
        # Round half up to power of 2 for optimal Sobol balance property
        pow2 = 1 << (half - 1).bit_length()
        sampler = qmc.Sobol(d=cache_dim, scramble=True, seed=seed)
        u = sampler.random(pow2)
        u = np.clip(u, 1e-7, 1.0 - 1e-7)
        z_half = ndtri(u)
        # Antithetic pairing cuts variance drastically and preserves exact zero mean
        arr = np.vstack([z_half, -z_half])[:n_samples]
        _SOBOL_CACHE[key] = arr
    return arr[:, :dim]


def _title_tokens(title: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9]+", title.lower()) if len(tok) > 2}


def _identity_matrix(n: int) -> np.ndarray:
    """Leak-free identity matrix (avoids numpy 2.4.0 flatiter C-memory leak in np.eye/fill_diagonal)."""
    a = np.zeros((n, n), dtype=float)
    for idx in range(n):
        a[idx, idx] = 1.0
    return a


def _set_unit_diagonal(mat: np.ndarray) -> None:
    """Leak-free unit diagonal assignment (avoids numpy 2.4.0 flatiter leak in np.fill_diagonal)."""
    n = min(mat.shape[0], mat.shape[1])
    for idx in range(n):
        mat[idx, idx] = 1.0


def ensure_psd_correlation(corr: np.ndarray, min_eig: float = 1e-6) -> np.ndarray:
    """Project a symmetric matrix onto a unit-diagonal PSD correlation matrix with lambda_min >= min_eig."""
    mat = 0.5 * (corr + corr.T)
    _set_unit_diagonal(mat)
    eigvals, eigvecs = np.linalg.eigh(mat)
    if float(np.min(eigvals)) >= min_eig:
        return np.clip(mat, -1.0, 1.0)

    # Project onto PSD cone and rescale to unit diagonal
    eigvals_clipped = np.maximum(eigvals, min_eig * 2.0)
    psd = (eigvecs * eigvals_clipped) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(psd), 1e-12))
    psd = psd / np.outer(d, d)
    psd = 0.5 * (psd + psd.T)
    _set_unit_diagonal(psd)

    # Diagonal rescaling can slightly lower the minimum eigenvalue; blend toward I if needed
    # (convex combination of correlation matrix and I preserves exact unit diagonal).
    min_after = float(np.min(np.linalg.eigvalsh(psd)))
    if min_after < min_eig:
        alpha = (min_eig - min_after) / max(1e-12, 1.0 - min_after)
        alpha = min(1.0, max(0.0, alpha + 1e-9))
        psd = (1.0 - alpha) * psd + alpha * _identity_matrix(psd.shape[0])
        _set_unit_diagonal(psd)
    return np.clip(psd, -1.0, 1.0)


def bivariate_normal_cdf(z1: float, z2: float, rho: float) -> float:
    """Exact bivariate normal CDF Phi_2(z1, z2; rho) via 16-point Gauss-Legendre in theta = asin(r)."""
    p1 = float(ndtr(z1))
    p2 = float(ndtr(z2))
    if abs(rho) < 1e-12:
        return p1 * p2
    if rho >= 1.0 - 1e-12:
        return min(p1, p2)
    if rho <= -1.0 + 1e-12:
        return max(0.0, p1 + p2 - 1.0)

    # Substitute r = sin(theta) so dr / sqrt(1 - r^2) = d(theta), completely eliminating the
    # integrable endpoint singularity as |rho| -> 1 (< 2e-6 max error across [-0.9999, +0.9999]).
    asin_r = math.asin(rho)
    half_a = 0.5 * asin_r
    theta = half_a * (_GL_NODES + 1.0)
    sin_t = np.sin(theta)
    cos2_t = np.maximum(1e-15, np.cos(theta) ** 2)
    exponent = -(z1 * z1 - 2.0 * sin_t * z1 * z2 + z2 * z2) / (2.0 * cos2_t)
    val = p1 * p2 + half_a * _INV_2PI * float(np.dot(_GL_WEIGHTS, np.exp(exponent)))
    # Enforce exact Fréchet-Hoeffding bounds
    lo = max(0.0, p1 + p2 - 1.0)
    hi = min(p1, p2)
    return float(min(hi, max(lo, val)))


def _connected_components(corr: np.ndarray, tol: float = 1e-6) -> list[list[int]]:
    k = corr.shape[0]
    visited = [False] * k
    comps: list[list[int]] = []
    for start in range(k):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in range(k):
                if not visited[v] and abs(corr[u, v]) > tol:
                    visited[v] = True
                    stack.append(v)
        comp.sort()
        comps.append(comp)
    return comps


def _eval_block_prob(
    probs: np.ndarray,
    block_corr: np.ndarray,
    *,
    copula_family: str,
    student_t_df: float,
    sobol_samples: int,
    sobol_seed: int,
    min_eig: float,
) -> float:
    m = len(probs)
    if m == 1:
        return float(probs[0])

    # Fréchet bounds for this block
    lo = max(0.0, float(np.sum(probs)) - (m - 1))
    hi = float(np.min(probs))
    if hi <= 0.0:
        return 0.0
    if lo >= 1.0 - 1e-12:
        return 1.0

    psd = ensure_psd_correlation(block_corr, min_eig=min_eig)

    if copula_family == "gaussian" and m == 2:
        z1 = float(ndtri(np.clip(probs[0], 1e-6, 1.0 - 1e-6)))
        z2 = float(ndtri(np.clip(probs[1], 1e-6, 1.0 - 1e-6)))
        return bivariate_normal_cdf(z1, z2, float(psd[0, 1]))

    chol = np.linalg.cholesky(psd)
    if copula_family == "student_t":
        df = max(2.1, float(student_t_df))
        # Use dim + 1 Sobol dimensions: first m for correlated normals, last 1 for chi2 radial scale
        z_ext = _get_sobol_normals(sobol_samples, m + 1, sobol_seed)
        z_norm = z_ext[:, :m] @ chol.T
        # Map final Sobol normal through chi2 inverse CDF via ndtr -> chi2.ppf
        from scipy.stats import chi2

        u_rad = np.clip(ndtr(z_ext[:, m]), 1e-7, 1.0 - 1e-7)
        scale = np.sqrt(df / chi2.ppf(u_rad, df))
        t_draws = z_norm * scale[:, None]
        thresh = student_t.ppf(np.clip(probs, 1e-6, 1.0 - 1e-6), df)
        prob = float(np.mean(np.all(t_draws <= thresh, axis=1)))
    else:
        z_base = _get_sobol_normals(sobol_samples, m, sobol_seed)
        z_corr = z_base @ chol.T
        thresh = ndtri(np.clip(probs, 1e-6, 1.0 - 1e-6))
        prob = float(np.mean(np.all(z_corr <= thresh, axis=1)))

    return float(min(hi, max(lo, prob)))


def copula_joint_probability(
    probs: Sequence[float],
    corr: np.ndarray,
    *,
    copula_family: str = "gaussian",
    student_t_df: float = 5.0,
    sobol_samples: int = 4096,
    sobol_seed: int = 42,
    min_eig: float = 1e-6,
) -> float:
    """Fast connected-component Gaussian / Student-t copula joint probability with Fréchet guard."""
    p_arr = np.asarray(probs, dtype=float)
    k = len(p_arr)
    if k == 0:
        raise ValueError("probs must not be empty")
    if k == 1:
        return float(np.clip(p_arr[0], 0.0, 1.0))

    lo_all = max(0.0, float(np.sum(p_arr)) - (k - 1))
    hi_all = float(np.min(p_arr))

    # Student-t copula is NOT factorizable across independent zero-correlation blocks because
    # the shared chi-squared radial variable induces tail dependence even when rho=0.
    if copula_family == "student_t":
        val = _eval_block_prob(
            p_arr,
            corr,
            copula_family="student_t",
            student_t_df=student_t_df,
            sobol_samples=sobol_samples,
            sobol_seed=sobol_seed,
            min_eig=min_eig,
        )
        return float(min(hi_all, max(lo_all, val)))

    comps = _connected_components(corr)
    joint = 1.0
    for comp in comps:
        sub_p = p_arr[comp]
        sub_c = corr[np.ix_(comp, comp)]
        joint *= _eval_block_prob(
            sub_p,
            sub_c,
            copula_family="gaussian",
            student_t_df=student_t_df,
            sobol_samples=sobol_samples,
            sobol_seed=sobol_seed,
            min_eig=min_eig,
        )
    return float(min(hi_all, max(lo_all, joint)))


def copula_leg_sensitivities(
    probs: Sequence[float],
    corr: np.ndarray,
    *,
    base_prob: float,
    copula_family: str = "gaussian",
    student_t_df: float = 5.0,
    sobol_samples: int = 4096,
    sobol_seed: int = 42,
    min_eig: float = 1e-6,
    dp: float = 0.005,
) -> tuple[float, ...]:
    """Compute partial derivatives dP / dp_i >= 0 via block-factored central differences."""
    p_arr = np.asarray(probs, dtype=float)
    k = len(p_arr)
    if k == 1:
        return (1.0,)

    # Fast exact path for Gaussian independent blocks
    if copula_family == "gaussian":
        comps = _connected_components(corr)
        block_probs: list[float] = []
        for comp in comps:
            bp = _eval_block_prob(
                p_arr[comp],
                corr[np.ix_(comp, comp)],
                copula_family="gaussian",
                student_t_df=student_t_df,
                sobol_samples=sobol_samples,
                sobol_seed=sobol_seed,
                min_eig=min_eig,
            )
            block_probs.append(bp)

        sens = np.zeros(k, dtype=float)
        for b_idx, comp in enumerate(comps):
            other_prod = 1.0
            for j, bp in enumerate(block_probs):
                if j != b_idx:
                    other_prod *= bp
            if len(comp) == 1:
                sens[comp[0]] = other_prod
                continue
            sub_c = corr[np.ix_(comp, comp)]
            sub_p = p_arr[comp].copy()
            m_blk = len(comp)
            if m_blk == 2:
                rho_blk = float(ensure_psd_correlation(sub_c, min_eig=min_eig)[0, 1])
                for loc_i, orig_i in enumerate(comp):
                    p0 = sub_p[loc_i]
                    hi_p = min(1.0 - 1e-5, p0 + dp)
                    lo_p = max(1e-5, p0 - dp)
                    if hi_p <= lo_p + 1e-9:
                        sens[orig_i] = 0.0
                        continue
                    other_z = float(ndtri(np.clip(sub_p[1 - loc_i], 1e-6, 1.0 - 1e-6)))
                    v_hi = bivariate_normal_cdf(float(ndtri(hi_p)), other_z, rho_blk)
                    v_lo = bivariate_normal_cdf(float(ndtri(lo_p)), other_z, rho_blk)
                    sens[orig_i] = max(0.0, other_prod * (v_hi - v_lo) / (hi_p - lo_p))
            else:
                # Factor Cholesky & Sobol matrix ONCE for the entire block and reuse across all 2*m shifts
                psd_blk = ensure_psd_correlation(sub_c, min_eig=min_eig)
                chol_blk = np.linalg.cholesky(psd_blk)
                z_corr = _get_sobol_normals(sobol_samples, m_blk, sobol_seed) @ chol_blk.T
                base_thresh = ndtri(np.clip(sub_p, 1e-6, 1.0 - 1e-6))
                base_mask = z_corr <= base_thresh
                for loc_i, orig_i in enumerate(comp):
                    p0 = sub_p[loc_i]
                    hi_p = min(1.0 - 1e-5, p0 + dp)
                    lo_p = max(1e-5, p0 - dp)
                    if hi_p <= lo_p + 1e-9:
                        sens[orig_i] = 0.0
                        continue
                    # Joint event mask of all OTHER legs in this block (pre-reduced!)
                    other_ok = np.ones(z_corr.shape[0], dtype=bool)
                    for j_loc in range(m_blk):
                        if j_loc != loc_i:
                            other_ok &= base_mask[:, j_loc]
                    v_hi = float(np.mean(other_ok & (z_corr[:, loc_i] <= float(ndtri(hi_p)))))
                    v_lo = float(np.mean(other_ok & (z_corr[:, loc_i] <= float(ndtri(lo_p)))))
                    sens[orig_i] = max(0.0, other_prod * (v_hi - v_lo) / (hi_p - lo_p))
        return tuple(float(x) for x in sens)

    # General path (Student-t)
    sens = np.zeros(k, dtype=float)
    work = p_arr.copy()
    for i in range(k):
        p0 = work[i]
        hi_p = min(1.0 - 1e-5, p0 + dp)
        lo_p = max(1e-5, p0 - dp)
        if hi_p <= lo_p + 1e-9:
            continue
        work[i] = hi_p
        v_hi = copula_joint_probability(
            work,
            corr,
            copula_family=copula_family,
            student_t_df=student_t_df,
            sobol_samples=sobol_samples,
            sobol_seed=sobol_seed,
            min_eig=min_eig,
        )
        work[i] = lo_p
        v_lo = copula_joint_probability(
            work,
            corr,
            copula_family=copula_family,
            student_t_df=student_t_df,
            sobol_samples=sobol_samples,
            sobol_seed=sobol_seed,
            min_eig=min_eig,
        )
        work[i] = p0
        sens[i] = max(0.0, (v_hi - v_lo) / (hi_p - lo_p))
    _ = base_prob
    return tuple(float(x) for x in sens)


@dataclass(slots=True)
class StructuralPairResult:
    prior_rho: float
    is_duplicate: bool = False
    is_mutually_exclusive: bool = False
    relation: str = (
        "independent"  # duplicate | mutually_exclusive | same_event | shared_theme | independent
    )


_DEADLINE_RE = re.compile(r"\b(?:by|through|before|on|in)\b", re.IGNORECASE)
_DAY_NUM_RE = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?\b")


def _is_nested_deadline_pair(a: LegMeta, b: LegMeta) -> bool:
    """Detect same-event nested deadline questions (A: 'X by Date 1' subset of B: 'X by Date 2')."""
    if not (a.title and b.title) or a.title.strip().lower() == b.title.strip().lower():
        return False
    if not (_DEADLINE_RE.search(a.title) and _DEADLINE_RE.search(b.title)):
        return False
    if not (
        _RECURRENT_DATE_RE.search(a.title.lower()) and _RECURRENT_DATE_RE.search(b.title.lower())
    ):
        return False

    def _stem(txt: str) -> set[str]:
        s = _RECURRENT_DATE_RE.sub(" ", txt.lower())
        s = _DAY_NUM_RE.sub(" ", s)
        return {tok for tok in re.split(r"[^a-z0-9]+", s) if len(tok) > 1}

    sa = _stem(a.title)
    sb = _stem(b.title)
    if len(sa) < 3 or len(sb) < 3:
        return False
    return (len(sa & sb) / len(sa | sb)) >= 0.85


def _crypto_ladder_direction(meta: LegMeta) -> int:
    """Return +1 for upside ('reach'/'above'/'>'), -1 for downside ('dip'/'below'/'<'), 0 otherwise."""
    txt = f"{meta.title} {meta.slug}".lower()
    if any(w in txt for w in ("dip", "below", "under", "drop", "fall", "less than")):
        return -1
    if any(w in txt for w in ("reach", "above", "over", "hit", "exceed", "more than")):
        return 1
    return 0


def structural_pair_prior(
    a: LegMeta,
    b: LegMeta,
    corr_cfg: CorrelationConfig,
    pricing_cfg: PricingConfig,
) -> StructuralPairResult:
    """Layer A: Structural / taxonomy prior + duplicate/contradictory leg detection."""
    # 1. Identical position_id or same condition_id
    if a.leg_position_id == b.leg_position_id:
        return StructuralPairResult(prior_rho=1.0, is_duplicate=True, relation="duplicate")

    if a.leg_condition_id and a.leg_condition_id == b.leg_condition_id:
        if a.outcome_side.lower() == b.outcome_side.lower():
            return StructuralPairResult(prior_rho=1.0, is_duplicate=True, relation="duplicate")
        return StructuralPairResult(
            prior_rho=-1.0, is_mutually_exclusive=True, relation="mutually_exclusive"
        )

    # 2. Neg-Risk mutually exclusive market group (different winning outcomes of same race)
    if (
        a.neg_risk_market_id
        and a.neg_risk_market_id == b.neg_risk_market_id
        and a.outcome_side.upper() != "NO"
        and b.outcome_side.upper() != "NO"
    ):
        return StructuralPairResult(
            prior_rho=-1.0, is_mutually_exclusive=True, relation="mutually_exclusive"
        )

    # 3. Duplicate-event feed bug detection (Polymarket Footgun #1: duplicate upstream markets)
    if a.title and b.title:
        ta = _title_tokens(a.title)
        tb = _title_tokens(b.title)
        if len(ta) >= 3 and len(tb) >= 3:
            jaccard = len(ta & tb) / len(ta | tb)
            same_line = (a.line_value is None and b.line_value is None) or (
                a.line_value is not None
                and b.line_value is not None
                and abs(a.line_value - b.line_value) < 1e-6
            )
            near_end = (
                a.end_ts_ms == 0
                or b.end_ts_ms == 0
                or abs(a.end_ts_ms - b.end_ts_ms) <= 48 * 3600 * 1000
            )
            if (
                jaccard >= pricing_cfg.duplicate_title_jaccard
                and same_line
                and near_end
                and a.outcome_side.lower() == b.outcome_side.lower()
            ):
                return StructuralPairResult(prior_rho=1.0, is_duplicate=True, relation="duplicate")

    # 4. Same event_id domain prior table
    if a.event_id and a.event_id == b.event_id:
        cat = a.category if a.category == b.category else "other"
        sub_pair = {a.subtype, b.subtype}
        same_entity = bool(a.entity and a.entity == b.entity)
        sign_prod = 1 if (a.direction_sign * b.direction_sign) >= 0 else -1

        if cat == "sports":
            if (
                a.subtype == "moneyline"
                and b.subtype == "moneyline"
                and a.direction_sign > 0
                and b.direction_sign > 0
                and a.entity
                and b.entity
                and a.entity != b.entity
            ):
                # 3-way / 2-way competing match winners in the same fixture cannot both win
                # (Polymarket Combos rejects these with CONTRADICTORY_LEGS even without negRiskMarketID).
                return StructuralPairResult(
                    prior_rho=-1.0, is_mutually_exclusive=True, relation="mutually_exclusive"
                )
            if sub_pair == {"moneyline", "spread"}:
                if same_entity:
                    spread_leg = a if a.subtype == "spread" else b
                    if (
                        sign_prod > 0
                        and spread_leg.line_value is not None
                        and spread_leg.line_value < 0
                    ):
                        # Favorite covering negative spread (-X.5) mathematically implies winning ML (A ⊂ B)
                        rho = 0.95
                    else:
                        rho = (
                            corr_cfg.prior_sports_ml_spread_same
                            if sign_prod > 0
                            else corr_cfg.prior_sports_ml_spread_opp
                        )
                elif a.entity and b.entity and a.entity != b.entity:
                    # Opposite teams in the same game: Team A win conflicts with Team B covering spread
                    rho = corr_cfg.prior_sports_ml_spread_opp * sign_prod
                else:
                    rho = corr_cfg.prior_sports_same_game_default * sign_prod
                return StructuralPairResult(prior_rho=rho, relation="same_event")
            if "both_teams_to_score" in sub_pair and "total" in sub_pair:
                # BTTS Yes + Over -> strong positive (+0.70); BTTS No + Over -> strong negative (-0.70)
                return StructuralPairResult(
                    prior_rho=corr_cfg.prior_sports_btts_total * sign_prod,
                    relation="same_event",
                )
            if a.subtype == "total" and b.subtype == "total":
                # Same-game overlapping totals (e.g. Team O0.5 + Game O1.5)
                return StructuralPairResult(
                    prior_rho=corr_cfg.prior_sports_same_game_totals * sign_prod,
                    relation="same_event",
                )
            if "total" in sub_pair and ({"moneyline", "spread"} & sub_pair):
                return StructuralPairResult(
                    prior_rho=corr_cfg.prior_sports_ml_total * sign_prod,
                    relation="same_event",
                )
            if "prop" in sub_pair and ({"moneyline", "spread"} & sub_pair):
                rho = (
                    corr_cfg.prior_sports_prop_team_win
                    if same_entity
                    else corr_cfg.prior_sports_same_game_default
                )
                return StructuralPairResult(prior_rho=rho * sign_prod, relation="same_event")
            return StructuralPairResult(
                prior_rho=corr_cfg.prior_sports_same_game_default * sign_prod,
                relation="same_event",
            )

        if cat == "crypto":
            if a.subtype == "strike" and b.subtype == "strike" and same_entity:
                dir_a = _crypto_ladder_direction(a)
                dir_b = _crypto_ladder_direction(b)
                if dir_a != 0 and dir_a == dir_b and sign_prod > 0:
                    # Same-direction price ladder (e.g. BTC dip $50k + BTC dip $46k): strict subset A ⊂ B
                    return StructuralPairResult(prior_rho=0.95, relation="same_event")
                if dir_a != 0 and dir_b != 0 and dir_a == -dir_b and sign_prod > 0:
                    # Opposite-direction reach vs. dip within same period: negative correlation
                    return StructuralPairResult(prior_rho=-0.45, relation="same_event")
                return StructuralPairResult(
                    prior_rho=corr_cfg.prior_crypto_same_asset_ladder * sign_prod,
                    relation="same_event",
                )
            if _is_nested_deadline_pair(a, b):
                return StructuralPairResult(prior_rho=0.96 * sign_prod, relation="same_event")
            return StructuralPairResult(
                prior_rho=corr_cfg.prior_crypto_same_asset_other * sign_prod,
                relation="same_event",
            )

        # Nested same-event deadlines across politics, geopolitics, macro (A: by Date 1 ⊂ B: by Date 2)
        if _is_nested_deadline_pair(a, b):
            return StructuralPairResult(prior_rho=0.96 * sign_prod, relation="same_event")

        if cat == "politics":
            return StructuralPairResult(
                prior_rho=corr_cfg.prior_politics_same_event * sign_prod,
                relation="same_event",
            )

        return StructuralPairResult(
            prior_rho=corr_cfg.prior_same_event_default * sign_prod,
            relation="same_event",
        )

    # 5. Cross-event shared specific theme tags (non-sports macro/thematic categories only:
    # distinct sports fixtures in the same league like UCL/NBA are structurally independent!)
    if a.category != "sports" and b.category != "sports":
        tags_a = {t.lower() for t in a.tags if t.lower() not in _GENERIC_TAGS}
        tags_b = {t.lower() for t in b.tags if t.lower() not in _GENERIC_TAGS}
        if tags_a and tags_b:
            inter = tags_a & tags_b
            if inter:
                jaccard = len(inter) / len(tags_a | tags_b)
                rho = corr_cfg.prior_shared_theme_min + jaccard * (
                    corr_cfg.prior_shared_theme_max - corr_cfg.prior_shared_theme_min
                )
                rho = min(
                    corr_cfg.prior_shared_theme_max, max(corr_cfg.prior_shared_theme_min, rho)
                )
                return StructuralPairResult(prior_rho=rho, relation="shared_theme")

    return StructuralPairResult(prior_rho=0.0, relation="independent")


@dataclass(slots=True)
class CorrelationEstimate:
    corr_matrix: np.ndarray
    prior_matrix: np.ndarray
    empirical_matrix: np.ndarray
    uncertainty_matrix: np.ndarray
    n_eff_matrix: np.ndarray
    has_duplicate_legs: bool
    has_mutually_exclusive_legs: bool
    duplicate_pairs: tuple[tuple[int, int], ...]
    exclusive_pairs: tuple[tuple[int, int], ...]
    dependence_class: str  # same_event | shared_theme | cross_event_independent
    max_abs_corr: float
    avg_uncertainty: float


_RECURRENT_DATE_RE = re.compile(
    r"(?:\b20\d{2}[-_/]\d{1,2}[-_/]\d{1,2}\b"
    r"|\b20\d{2}[-_/]?q[1-4]\b|\bq[1-4][-_/]?20\d{2}\b|\bq[1-4]\b"
    r"|\b20\d{2}[-_/]?w\d{1,2}\b|\bw\d{1,2}\b"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b"
    r"|\b20\d{2}\b)"
)


def extract_recurrent_template(meta: LegMeta) -> str:
    """Derive a stable recurring market series template ID from `LegMeta` (empty if non-recurring)."""
    base_text = (meta.slug or meta.title or "").lower().strip()
    if not base_text or meta.category in ("", "unknown"):
        return ""
    stripped = _RECURRENT_DATE_RE.sub(" ", base_text)
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", stripped) if len(tok) > 1]
    if not tokens:
        return ""
    stem = "_".join(tokens[:6])
    ent = (meta.entity or "").lower().strip()
    side = (meta.outcome_side or "yes").lower().strip()
    return f"{meta.category}:{meta.subtype}:{ent}:{side}:{stem}"


class _JumpWindow:
    """Keep suffix extrema of older ticks as they leave the bounded raw tick buffer."""

    __slots__ = ("highs", "lows", "overflow_ns", "ticks")

    def __init__(self) -> None:
        self.ticks: deque[tuple[int, float]] = deque(maxlen=2048)
        self.lows: deque[tuple[int, float]] = deque(maxlen=4096)
        self.highs: deque[tuple[int, float]] = deque(maxlen=4096)
        self.overflow_ns = 0

    def add(self, ts_ns: int, price: float, horizon_ns: int) -> None:
        latest = max(ts_ns, self.ticks[-1][0]) if self.ticks else ts_ns
        cutoff = latest - horizon_ns
        if ts_ns < cutoff:
            return
        tick = (ts_ns, price)
        for queue in (self.ticks, self.lows, self.highs):
            while queue and queue[0][0] < cutoff:
                queue.popleft()

        if len(self.ticks) == self.ticks.maxlen:
            # Out-of-order ticks older than the raw buffer cannot be folded in safely.
            if ts_ns < self.ticks[0][0]:
                self.overflow_ns = max(self.overflow_ns, ts_ns)
                return
            old = self.ticks.popleft()
            # A newer, more extreme price outlives the previous one in every trailing window.
            for queue, sign in ((self.lows, 1), (self.highs, -1)):
                while queue and sign * queue[-1][1] >= sign * old[1]:
                    queue.pop()
                if len(queue) == queue.maxlen:
                    self.overflow_ns = max(self.overflow_ns, queue[0][0])
                queue.append(old)
        if ts_ns < latest:
            insort_right(self.ticks, tick, key=lambda x: x[0])
        else:
            self.ticks.append(tick)

    def range_abs(self, cutoff_ns: int, now_ns: int) -> float:
        if self.overflow_ns and cutoff_ns <= self.overflow_ns <= now_ns:
            # Extreme monotonic bursts can exhaust even the extrema buffers. Fail closed.
            return 1.0
        lo = 2.0
        hi = -1.0
        for ts, p in self.ticks:
            if cutoff_ns <= ts <= now_ns:
                if p < lo:
                    lo = p
                if p > hi:
                    hi = p
        if self.lows:
            for ts, p in self.lows:
                if cutoff_ns <= ts <= now_ns:
                    if p < lo:
                        lo = p
                    if p > hi:
                        hi = p
                    break
        if self.highs:
            for ts, p in self.highs:
                if cutoff_ns <= ts <= now_ns:
                    if p < lo:
                        lo = p
                    if p > hi:
                        hi = p
                    break
        # Keep a 57¢ to 53¢ move on the inclusive 4¢ rejection boundary.
        return round(hi - lo, 12) if hi >= 0.0 else 0.0


class CorrelationEstimator:
    """Strictly causal 3-layer correlation estimator with bounded per-leg rolling bar memory."""

    def __init__(
        self,
        corr_cfg: CorrelationConfig,
        pricing_cfg: PricingConfig,
        *,
        recurrent_tracker: RecurrentEventCorrelationTracker | None = None,
    ) -> None:
        self.cfg = corr_cfg
        self.pricing_cfg = pricing_cfg
        self._bar_ns = max(1, corr_cfg.bar_interval_s) * 1_000_000_000
        # leg_position_id -> deque of (bar_idx, logit_p, last_ts_ns)
        self._bars: OrderedDict[str, deque[tuple[int, float, int]]] = OrderedDict()
        self._recent_probs: dict[str, _JumpWindow] = {}
        self._horizon_ns = int(max(180.0, pricing_cfg.trailing_jump_window_s) * 1e9)
        # Cover the entire 14k-book desk plus recently unsubscribed legs during churn.
        self._max_legs_tracked = 20_000
        self.recurrent_tracker = (
            recurrent_tracker
            if recurrent_tracker is not None
            else RecurrentEventCorrelationTracker()
        )

    def record_settlement(
        self,
        settlement: Settlement,
        leg_meta_map: Mapping[str, LegMeta] | Sequence[LegMeta] | None = None,
    ) -> int:
        """Strictly causally ingest resolved leg outcomes into `RecurrentEventCorrelationTracker`."""
        pids = settlement.leg_position_ids
        outs = settlement.leg_outcomes
        if len(pids) < 2 or len(pids) != len(outs):
            return 0
        resolved_ts_ns = (
            settlement.recv_ts_ns
            if settlement.recv_ts_ns > 0
            else settlement.resolved_at_ms * 1_000_000
        )
        if resolved_ts_ns <= 0:
            return 0

        if isinstance(leg_meta_map, Mapping):
            metas = [leg_meta_map.get(pid) for pid in pids]
        elif leg_meta_map is not None:
            by_pid = {m.leg_position_id: m for m in leg_meta_map}
            metas = [by_pid.get(pid) for pid in pids]
        else:
            return 0

        templates = [extract_recurrent_template(m) if m is not None else "" for m in metas]
        recorded = 0
        for i in range(len(pids)):
            if not templates[i]:
                continue
            for j in range(i + 1, len(pids)):
                if not templates[j] or templates[i] == templates[j]:
                    continue
                self.recurrent_tracker.record_pair_outcome(
                    templates[i],
                    templates[j],
                    outs[i],
                    outs[j],
                    resolved_ts_ns,
                )
                recorded += 1
        return recorded

    def update_leg_price(self, leg_position_id: str, prob: float, ts_ns: int) -> None:
        """Ingest a strictly causal leg probability observation at `ts_ns`."""
        if not (math.isfinite(prob) and 0.0 < prob < 1.0) or ts_ns <= 0:
            return
        pid = str(leg_position_id)
        eps = self.pricing_cfg.prob_clip_eps
        p_clip = min(1.0 - eps, max(eps, prob))
        lv = float(logit(p_clip))
        bar_idx = ts_ns // self._bar_ns

        ring = self._bars.get(pid)
        if ring is None:
            if len(self._bars) >= self._max_legs_tracked:
                oldest_key, _ = self._bars.popitem(last=False)
                self._recent_probs.pop(oldest_key, None)
            ring = deque(maxlen=self.cfg.max_bars_per_leg)
            self._bars[pid] = ring
            self._recent_probs[pid] = _JumpWindow()
        else:
            self._bars.move_to_end(pid)

        if ring and ring[-1][0] == bar_idx:
            # Update latest observation within current bar
            if ts_ns >= ring[-1][2]:
                ring[-1] = (bar_idx, lv, ts_ns)
        elif not ring or bar_idx > ring[-1][0]:
            ring.append((bar_idx, lv, ts_ns))

        self._recent_probs[pid].add(ts_ns, p_clip, self._horizon_ns)

    def latest_leg_probs(self, now_ns: int) -> dict[str, float]:
        """Return latest strictly causal (`ts <= now_ns`) probability for every tracked leg."""
        out: dict[str, float] = {}
        for pid, rec in self._recent_probs.items():
            for ts, p in reversed(rec.ticks):
                if ts <= now_ns:
                    out[pid] = p
                    break
        for pid, ring in self._bars.items():
            if pid in out:
                continue
            for _, lv, ts in reversed(ring):
                if ts <= now_ns:
                    out[pid] = float(expit(lv))
                    break
        return out

    def recent_jump_abs(self, leg_position_id: str, now_ns: int, window_s: float = 60.0) -> float:
        """Endpoint move, using the full range conservatively if a burst displaced the start."""
        rec = self._recent_probs.get(str(leg_position_id))
        if not rec or len(rec.ticks) < 2:
            return 0.0
        cutoff_ns = now_ns - int(window_s * 1_000_000_000)
        if rec.lows and cutoff_ns <= rec.lows[-1][0] <= now_ns:
            return rec.range_abs(cutoff_ns, now_ns)
        p_latest = None
        p_earliest = None
        for ts, p in rec.ticks:
            if ts > now_ns:
                continue
            if ts >= cutoff_ns:
                if p_earliest is None:
                    p_earliest = p
                p_latest = p
        if p_latest is None or p_earliest is None:
            return 0.0
        return abs(p_latest - p_earliest)

    def recent_range_abs(self, leg_position_id: str, now_ns: int, window_s: float = 180.0) -> float:
        """Max minus min leg probability over trailing `window_s` seconds (<= now_ns)."""
        rec = self._recent_probs.get(str(leg_position_id))
        if not rec:
            return 0.0
        cutoff_ns = now_ns - int(window_s * 1_000_000_000)
        return rec.range_abs(cutoff_ns, now_ns)

    def _empirical_pair_corr(
        self,
        pid_a: str,
        pid_b: str,
        now_ns: int,
    ) -> tuple[float, float, float]:
        """Layer B: Causal EWMA Pearson correlation on synchronized active logit returns.

        Returns `(rho_emp, n_eff, avg_return_vol)`.
        """
        ring_a = self._bars.get(pid_a)
        ring_b = self._bars.get(pid_b)
        if not ring_a or not ring_b:
            return 0.0, 0.0, 0.0

        now_bar = now_ns // self._bar_ns
        # Build maps strictly <= now_ns
        map_a = {b: lv for b, lv, ts in ring_a if ts <= now_ns}
        map_b = {b: lv for b, lv, ts in ring_b if ts <= now_ns}
        common_bars = sorted(set(map_a.keys()) & set(map_b.keys()))
        if len(common_bars) < 3:
            return 0.0, 0.0, 0.0

        # Compute active synchronized returns between consecutive common bars (gap <= 3 bars)
        ra_list: list[float] = []
        rb_list: list[float] = []
        w_list: list[float] = []
        decay = math.log(2.0) / max(1.0, self.cfg.ewma_halflife_bars)

        for prev_b, cur_b in zip(common_bars[:-1], common_bars[1:], strict=True):
            gap = cur_b - prev_b
            if gap <= 0 or gap > 3:
                continue
            scale = 1.0 / math.sqrt(gap)
            r_a = (map_a[cur_b] - map_a[prev_b]) * scale
            r_b = (map_b[cur_b] - map_b[prev_b]) * scale
            # Skip zero-information flat bars (Epps attenuation guard: neither leg traded/moved)
            if abs(r_a) <= 1e-6 and abs(r_b) <= 1e-6:
                continue
            ra_list.append(r_a)
            rb_list.append(r_b)
            age_bars = max(0, now_bar - cur_b)
            w_list.append(math.exp(-decay * age_bars))

        if len(ra_list) < 2:
            return 0.0, 0.0, 0.0

        ra = np.asarray(ra_list, dtype=float)
        rb = np.asarray(rb_list, dtype=float)
        w = np.asarray(w_list, dtype=float)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            return 0.0, 0.0, 0.0
        w_norm = w / w_sum
        n_eff = 1.0 / float(np.sum(w_norm * w_norm))

        ma = float(np.dot(w_norm, ra))
        mb = float(np.dot(w_norm, rb))
        da = ra - ma
        db = rb - mb
        var_a = float(np.dot(w_norm, da * da))
        var_b = float(np.dot(w_norm, db * db))
        # When either leg has zero return variance, empirical correlation is undefined (n_eff=0)
        if var_a <= 1e-12 or var_b <= 1e-12:
            return 0.0, 0.0, 0.0

        cov_ab = float(np.dot(w_norm, da * db))
        rho = float(np.clip(cov_ab / math.sqrt(var_a * var_b), -0.995, 0.995))
        avg_vol = 0.5 * (math.sqrt(var_a) + math.sqrt(var_b))
        return rho, n_eff, avg_vol

    def estimate_matrix(self, legs: Sequence[LegMeta], now_ns: int) -> CorrelationEstimate:
        """Build causal shrunk PSD correlation matrix + pairwise uncertainty matrix for `legs`."""
        k = len(legs)
        prior_mat = _identity_matrix(k)
        emp_mat = _identity_matrix(k)
        corr_mat = _identity_matrix(k)
        unc_mat = np.zeros((k, k), dtype=float)
        neff_mat = np.zeros((k, k), dtype=float)

        dup_pairs: list[tuple[int, int]] = []
        excl_pairs: list[tuple[int, int]] = []
        has_same_event = False
        has_shared_theme = False

        mode = self.cfg.mode.lower()
        n0 = max(1.0, self.cfg.shrinkage_n0)

        for i in range(k):
            for j in range(i + 1, k):
                st = structural_pair_prior(legs[i], legs[j], self.cfg, self.pricing_cfg)
                if st.is_duplicate:
                    dup_pairs.append((i, j))
                if st.is_mutually_exclusive:
                    excl_pairs.append((i, j))
                if st.relation in ("same_event", "duplicate", "mutually_exclusive"):
                    has_same_event = True
                elif st.relation == "shared_theme":
                    has_shared_theme = True

                prior_rho = st.prior_rho
                n_rec_obs = 0
                if mode != "independent" and not st.is_duplicate and not st.is_mutually_exclusive:
                    tpl_i = extract_recurrent_template(legs[i])
                    tpl_j = extract_recurrent_template(legs[j])
                    if tpl_i and tpl_j and tpl_i != tpl_j:
                        rec_est = self.recurrent_tracker.estimate_pair(
                            tpl_i,
                            tpl_j,
                            now_ns,
                            prior_rho=prior_rho,
                            shrinkage_n0=max(1.0, n0 * 0.5),
                        )
                        if rec_est.n_obs > 0:
                            prior_rho = rec_est.shrunk_rho
                            n_rec_obs = rec_est.n_obs
                prior_mat[i, j] = prior_mat[j, i] = prior_rho

                if mode == "independent":
                    rho_hat = 0.0
                    rho_emp = 0.0
                    n_eff = 0.0
                    delta_rho = 0.0
                else:
                    if st.is_duplicate:
                        rho_hat = 1.0
                        rho_emp = 1.0
                        n_eff = 0.0
                        delta_rho = 0.0
                    elif st.is_mutually_exclusive:
                        rho_hat = -1.0
                        rho_emp = -1.0
                        n_eff = 0.0
                        delta_rho = 0.0
                    else:
                        if mode == "prior_only":
                            rho_emp, n_eff, avg_vol = 0.0, 0.0, 0.0
                            rho_hat = prior_rho
                        else:
                            rho_emp, n_eff, avg_vol = self._empirical_pair_corr(
                                legs[i].leg_position_id,
                                legs[j].leg_position_id,
                                now_ns,
                            )
                            # Empirical duplicate detection (Polymarket Footgun #1)
                            if (
                                n_eff >= 12.0
                                and rho_emp >= self.pricing_cfg.duplicate_corr_threshold
                            ):
                                dup_pairs.append((i, j))
                                rho_hat = 1.0
                                delta_rho = 0.0
                            else:
                                w = n_eff / (n_eff + n0)
                                rho_hat = w * rho_emp + (1.0 - w) * prior_rho

                        # Apply correlation shock (stress sweep) if configured
                        if (
                            (i, j) not in dup_pairs
                            and abs(self.cfg.corr_shock) > 1e-12
                            and (st.relation != "independent" or self.cfg.corr_shock > 0)
                        ):
                            rho_hat = float(np.clip(rho_hat + self.cfg.corr_shock, -0.99, 0.99))

                        # Volatility-scaled correlation uncertainty delta_rho
                        if (i, j) in dup_pairs:
                            delta_rho = 0.0
                        else:
                            eff_samples = n_eff + float(n_rec_obs)
                            base_unc = self.cfg.prior_uncertainty_sigma / math.sqrt(
                                1.0 + eff_samples / n0
                            )
                            if avg_vol > 1e-6:
                                vol_mult = min(
                                    1.75,
                                    max(0.75, avg_vol / max(1e-4, self.cfg.vol_uncertainty_ref)),
                                )
                            else:
                                vol_mult = 1.0
                            if (
                                st.relation == "independent"
                                and eff_samples < 3.0
                                and abs(rho_hat) < 1e-6
                            ):
                                delta_rho = self.cfg.min_corr_uncertainty * 0.5
                            else:
                                delta_rho = float(
                                    np.clip(
                                        base_unc * vol_mult,
                                        self.cfg.min_corr_uncertainty,
                                        self.cfg.max_corr_uncertainty,
                                    )
                                )

                emp_mat[i, j] = emp_mat[j, i] = rho_emp
                corr_mat[i, j] = corr_mat[j, i] = rho_hat
                unc_mat[i, j] = unc_mat[j, i] = delta_rho
                neff_mat[i, j] = neff_mat[j, i] = n_eff

        # Ensure PSD on correlation matrix (skip if mutually exclusive already forces P=0)
        if not excl_pairs:
            corr_mat = ensure_psd_correlation(corr_mat, min_eig=self.cfg.min_eigenvalue)

        off_diag = [abs(corr_mat[i, j]) for i in range(k) for j in range(i + 1, k)]
        unc_vals = [unc_mat[i, j] for i in range(k) for j in range(i + 1, k)]

        if has_same_event:
            dep_class = "same_event"
        elif has_shared_theme:
            dep_class = "shared_theme"
        else:
            dep_class = "cross_event_independent"

        return CorrelationEstimate(
            corr_matrix=corr_mat,
            prior_matrix=prior_mat,
            empirical_matrix=emp_mat,
            uncertainty_matrix=unc_mat,
            n_eff_matrix=neff_mat,
            has_duplicate_legs=bool(dup_pairs),
            has_mutually_exclusive_legs=bool(excl_pairs),
            duplicate_pairs=tuple(sorted(set(dup_pairs))),
            exclusive_pairs=tuple(sorted(set(excl_pairs))),
            dependence_class=dep_class,
            max_abs_corr=max(off_diag) if off_diag else 0.0,
            avg_uncertainty=float(np.mean(unc_vals)) if unc_vals else 0.0,
        )

    def evaluate_joint(
        self,
        probs: Sequence[float],
        corr_matrix: np.ndarray,
    ) -> float:
        return copula_joint_probability(
            probs,
            corr_matrix,
            copula_family=self.cfg.copula_family,
            student_t_df=self.cfg.student_t_df,
            sobol_samples=self.cfg.sobol_samples,
            sobol_seed=self.cfg.sobol_seed,
            min_eig=self.cfg.min_eigenvalue,
        )

    def evaluate_sensitivities(
        self,
        probs: Sequence[float],
        corr_matrix: np.ndarray,
        base_prob: float,
    ) -> tuple[float, ...]:
        return copula_leg_sensitivities(
            probs,
            corr_matrix,
            base_prob=base_prob,
            copula_family=self.cfg.copula_family,
            student_t_df=self.cfg.student_t_df,
            sobol_samples=self.cfg.sobol_samples,
            sobol_seed=self.cfg.sobol_seed,
            min_eig=self.cfg.min_eigenvalue,
        )


def recover_implied_correlation(
    leg_probs: Sequence[float],
    target_joint_prob: float,
    *,
    copula_family: str = "gaussian",
    student_t_df: float = 5.0,
    sobol_samples: int = 4096,
    sobol_seed: int = 42,
    clamp_to_frechet: bool = False,
) -> float | None:
    """Invert an equicorrelation copula to recover the market-implied pairwise correlation rho.

    Given marginal leg probabilities `leg_probs` and an observed competing market quote (or
    margin-adjusted fair estimate) `target_joint_prob`, solves:
        P_copula(leg_probs; R(rho)) = target_joint_prob
    where R(rho) has 1s on the diagonal and `rho` off-diagonal.

    Returns `None` if inputs are invalid or `target_joint_prob` lies outside the achievable
    equicorrelation / Fréchet range (unless `clamp_to_frechet=True`).
    """
    k = len(leg_probs)
    if k < 2 or not math.isfinite(target_joint_prob):
        return None
    p_arr = np.asarray(leg_probs, dtype=float)
    if not np.all(np.isfinite(p_arr)) or np.any(p_arr <= 1e-6) or np.any(p_arr >= 1.0 - 1e-6):
        return None

    lo_frechet = max(0.0, float(np.sum(p_arr)) - (k - 1))
    hi_frechet = float(np.min(p_arr))
    target = float(target_joint_prob)
    if target < lo_frechet - 1e-6 or target > hi_frechet + 1e-6:
        if not clamp_to_frechet:
            return None
        target = min(hi_frechet, max(lo_frechet, target))

    # Exact fast root-find for k == 2 Gaussian via smooth sin(theta) Gauss-Legendre BVN CDF
    if k == 2 and copula_family == "gaussian":
        z1 = float(ndtri(np.clip(p_arr[0], 1e-6, 1.0 - 1e-6)))
        z2 = float(ndtri(np.clip(p_arr[1], 1e-6, 1.0 - 1e-6)))
        rho_bound = 0.99999
        f_lo = bivariate_normal_cdf(z1, z2, -rho_bound) - target
        f_hi = bivariate_normal_cdf(z1, z2, rho_bound) - target
        if f_lo >= 0.0:
            return -rho_bound if clamp_to_frechet or abs(f_lo) <= 1e-4 else None
        if f_hi <= 0.0:
            return rho_bound if clamp_to_frechet or abs(f_hi) <= 1e-4 else None
        return float(
            brentq(
                lambda r: bivariate_normal_cdf(z1, z2, r) - target,
                -rho_bound,
                rho_bound,
                xtol=1e-6,
            )
        )

    # Equicorrelation matrix R(rho) is PSD iff rho > -1/(k - 1)
    rho_lo = max(-0.999, -1.0 / (k - 1) + 1e-3)
    rho_hi = 0.999

    def _eval(r: float) -> float:
        mat = np.full((k, k), r, dtype=float)
        _set_unit_diagonal(mat)
        return copula_joint_probability(
            p_arr,
            mat,
            copula_family=copula_family,
            student_t_df=student_t_df,
            sobol_samples=sobol_samples,
            sobol_seed=sobol_seed,
        )

    v_lo = _eval(rho_lo)
    v_hi = _eval(rho_hi)
    if target <= v_lo:
        return rho_lo if clamp_to_frechet or abs(target - v_lo) <= 1e-3 else None
    if target >= v_hi:
        return rho_hi if clamp_to_frechet or abs(target - v_hi) <= 1e-3 else None

    # Deterministic bisection handles discrete QMC indicator step plateaus robustly
    a, b = rho_lo, rho_hi
    for _ in range(26):
        mid = 0.5 * (a + b)
        if _eval(mid) < target:
            a = mid
        else:
            b = mid
    return float(0.5 * (a + b))


@dataclass(slots=True)
class RecurrentPairEstimate:
    """Strictly causal post-factum empirical conditional correlation between two recurrent templates."""

    template_a: str
    template_b: str
    n_obs: int
    empirical_p_a: float
    empirical_p_b: float
    empirical_p_joint: float
    conditional_p_b_given_a: float
    conditional_lift: float
    empirical_phi_rho: float
    shrunk_rho: float


class RecurrentEventCorrelationTracker:
    """Estimates post-factum empirical conditional correlations across resolved recurrent events.

    Useful for non-sports / cross-category recurrent market series (e.g., weekly crypto strikes,
    macro releases, recurring geopolitical/policy checkpoints) where no external sportsbook SGP
    feed exists. Strictly causal: queries at `now_ns` inspect only outcomes resolved `<= now_ns`.
    """

    def __init__(self, max_pairs: int = 10_000, max_obs_per_pair: int = 512) -> None:
        self.max_pairs = max(10, int(max_pairs))
        self.max_obs_per_pair = max(4, int(max_obs_per_pair))
        # (template_lo, template_hi) -> deque of (resolved_ts_ns, outcome_lo, outcome_hi)
        self._history: dict[tuple[str, str], deque[tuple[int, float, float]]] = {}

    def record_pair_outcome(
        self,
        template_a: str,
        template_b: str,
        outcome_a: float,
        outcome_b: float,
        resolved_ts_ns: int,
    ) -> None:
        """Record a resolved joint outcome pair `(outcome_a, outcome_b) in [0, 1]^2`."""
        if not template_a or not template_b or template_a == template_b:
            return
        if not (math.isfinite(outcome_a) and math.isfinite(outcome_b)):
            return
        oa = min(1.0, max(0.0, float(outcome_a)))
        ob = min(1.0, max(0.0, float(outcome_b)))
        if template_a <= template_b:
            key = (template_a, template_b)
            vals = (int(resolved_ts_ns), oa, ob)
        else:
            key = (template_b, template_a)
            vals = (int(resolved_ts_ns), ob, oa)

        dq = self._history.get(key)
        if dq is None:
            if len(self._history) >= self.max_pairs:
                oldest = next(iter(self._history))
                self._history.pop(oldest, None)
            dq = deque(maxlen=self.max_obs_per_pair)
            self._history[key] = dq
        dq.append(vals)

    def estimate_pair(
        self,
        template_a: str,
        template_b: str,
        now_ns: int,
        *,
        prior_rho: float = 0.0,
        shrinkage_n0: float = 12.0,
    ) -> RecurrentPairEstimate:
        """Compute strictly causal shrunk Phi correlation and conditional lift up to `now_ns`."""
        swapped = template_a > template_b
        key = (template_b, template_a) if swapped else (template_a, template_b)
        dq = self._history.get(key)
        if not dq:
            return RecurrentPairEstimate(
                template_a=template_a,
                template_b=template_b,
                n_obs=0,
                empirical_p_a=0.5,
                empirical_p_b=0.5,
                empirical_p_joint=0.25,
                conditional_p_b_given_a=0.5,
                conditional_lift=1.0,
                empirical_phi_rho=0.0,
                shrunk_rho=float(np.clip(prior_rho, -0.95, 0.95)),
            )

        obs = [(o2, o1) if swapped else (o1, o2) for ts, o1, o2 in dq if ts <= now_ns]
        n = len(obs)
        if n == 0:
            return RecurrentPairEstimate(
                template_a=template_a,
                template_b=template_b,
                n_obs=0,
                empirical_p_a=0.5,
                empirical_p_b=0.5,
                empirical_p_joint=0.25,
                conditional_p_b_given_a=0.5,
                conditional_lift=1.0,
                empirical_phi_rho=0.0,
                shrunk_rho=float(np.clip(prior_rho, -0.95, 0.95)),
            )

        arr_a = np.asarray([x[0] for x in obs], dtype=float)
        arr_b = np.asarray([x[1] for x in obs], dtype=float)
        p_a = float(np.mean(arr_a))
        p_b = float(np.mean(arr_b))
        p_ab = float(np.mean(arr_a * arr_b))

        cond_b_given_a = p_ab / p_a if p_a > 1e-6 else p_b
        lift = p_ab / (p_a * p_b) if (p_a * p_b) > 1e-6 else 1.0

        da = arr_a - p_a
        db = arr_b - p_b
        var_a = float(np.mean(da * da))
        var_b = float(np.mean(db * db))
        denom = math.sqrt(max(0.0, var_a * var_b))
        cov_ab = float(np.mean(da * db))
        phi = float(np.clip(cov_ab / denom, -0.98, 0.98)) if denom > 1e-12 else 0.0
        w = n / (n + max(1.0, float(shrinkage_n0)))
        shrunk = float(np.clip(w * phi + (1.0 - w) * prior_rho, -0.95, 0.95))

        return RecurrentPairEstimate(
            template_a=template_a,
            template_b=template_b,
            n_obs=n,
            empirical_p_a=p_a,
            empirical_p_b=p_b,
            empirical_p_joint=p_ab,
            conditional_p_b_given_a=cond_b_given_a,
            conditional_lift=lift,
            empirical_phi_rho=phi,
            shrunk_rho=shrunk,
        )
