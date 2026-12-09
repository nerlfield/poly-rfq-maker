"""Deterministic synthetic Polymarket Combos RFQ + correlated leg-book + settlement generator.

Produces data using the exact same rotating JSONL -> Zstd Parquet compaction pipeline and
PyArrow schemas as live recorded Polymarket feeds so public cloners without API credentials
can execute the full backtest, invariant tests, and Jupyter notebooks out of the box.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

from poly_rfq.fixed_point import SCALE, float_to_e6, multiplicative_settlement
from poly_rfq.pricing.correlation import recover_implied_correlation
from poly_rfq.storage.parquet_worker import ParquetCompactionWorker
from poly_rfq.storage.spool import RotatingJsonlSpool


@dataclass(slots=True)
class SyntheticLegSpec:
    leg_position_id: str
    leg_condition_id: str
    outcome_side: str
    event_id: str
    neg_risk_market_id: str
    category: str
    subtype: str
    entity: str
    direction_sign: int
    slug: str
    title: str
    tags: tuple[str, ...]
    base_prob: float
    spread: float
    depth_100: float
    is_live: bool
    end_offset_s: int
    group_id: str
    factor_loading: float
    half_split_prob: float = 0.0
    lfmp_outcome: float | None = None


@dataclass(slots=True)
class SyntheticDatasetSummary:
    data_dir: str
    n_legs: int
    n_snapshots: int
    n_rfqs: int
    n_trades: int
    n_settlements: int
    true_rfq_probs: dict[str, float]
    n_probe_quotes: int = 0


def _build_leg_universe() -> list[SyntheticLegSpec]:
    """Construct a realistic multi-category universe of combo-enabled underlying legs."""
    legs: list[SyntheticLegSpec] = [
        # --- Sports Game 1: NBA LAL vs BOS (same-game correlated block) ---
        SyntheticLegSpec(
            leg_position_id="100101",
            leg_condition_id="0xcond_nba_lal_ml",
            outcome_side="YES",
            event_id="evt_nba_lal_bos",
            neg_risk_market_id="",
            category="sports",
            subtype="moneyline",
            entity="lal",
            direction_sign=1,
            slug="nba-lal-win-vs-bos",
            title="Lakers to win vs Celtics",
            tags=("nba", "basketball", "lal", "bos"),
            base_prob=0.54,
            spread=0.015,
            depth_100=450.0,
            is_live=True,
            end_offset_s=14400,
            group_id="grp_nba_1",
            factor_loading=0.86,
        ),
        SyntheticLegSpec(
            leg_position_id="100102",
            leg_condition_id="0xcond_nba_lal_sp",
            outcome_side="YES",
            event_id="evt_nba_lal_bos",
            neg_risk_market_id="",
            category="sports",
            subtype="spread",
            entity="lal",
            direction_sign=1,
            slug="nba-lal-minus-3-5-vs-bos",
            title="Lakers -3.5 spread vs Celtics",
            tags=("nba", "basketball", "lal", "bos"),
            base_prob=0.45,
            spread=0.020,
            depth_100=300.0,
            is_live=True,
            end_offset_s=14400,
            group_id="grp_nba_1",
            factor_loading=0.84,
        ),
        SyntheticLegSpec(
            leg_position_id="100103",
            leg_condition_id="0xcond_nba_lal_tot",
            outcome_side="YES",
            event_id="evt_nba_lal_bos",
            neg_risk_market_id="",
            category="sports",
            subtype="total",
            entity="game_total",
            direction_sign=1,
            slug="nba-lal-bos-over-224-5",
            title="Lakers vs Celtics Total Over 224.5",
            tags=("nba", "basketball", "lal", "bos"),
            base_prob=0.51,
            spread=0.020,
            depth_100=260.0,
            is_live=True,
            end_offset_s=14400,
            group_id="grp_nba_1",
            factor_loading=0.22,
        ),
        SyntheticLegSpec(
            leg_position_id="100104",
            leg_condition_id="0xcond_nba_lal_prop",
            outcome_side="YES",
            event_id="evt_nba_lal_bos",
            neg_risk_market_id="",
            category="sports",
            subtype="prop",
            entity="lal",
            direction_sign=1,
            slug="nba-lal-star-over-27-5-pts",
            title="Lakers Star Player Over 27.5 Points",
            tags=("nba", "basketball", "lal", "player-prop"),
            base_prob=0.48,
            spread=0.030,
            depth_100=140.0,
            is_live=True,
            end_offset_s=14400,
            group_id="grp_nba_1",
            factor_loading=0.45,
        ),
        # --- Sports Game 2: NFL KC vs BUF ---
        SyntheticLegSpec(
            leg_position_id="100201",
            leg_condition_id="0xcond_nfl_kc_ml",
            outcome_side="YES",
            event_id="evt_nfl_kc_buf",
            neg_risk_market_id="",
            category="sports",
            subtype="moneyline",
            entity="kc",
            direction_sign=1,
            slug="nfl-kc-win-vs-buf",
            title="Chiefs to win vs Bills",
            tags=("nfl", "football", "kc", "buf"),
            base_prob=0.58,
            spread=0.015,
            depth_100=520.0,
            is_live=True,
            end_offset_s=16200,
            group_id="grp_nfl_1",
            factor_loading=0.85,
        ),
        SyntheticLegSpec(
            leg_position_id="100202",
            leg_condition_id="0xcond_nfl_kc_sp",
            outcome_side="YES",
            event_id="evt_nfl_kc_buf",
            neg_risk_market_id="",
            category="sports",
            subtype="spread",
            entity="kc",
            direction_sign=1,
            slug="nfl-kc-minus-2-5-vs-buf",
            title="Chiefs -2.5 spread vs Bills",
            tags=("nfl", "football", "kc", "buf"),
            base_prob=0.49,
            spread=0.020,
            depth_100=380.0,
            is_live=True,
            end_offset_s=16200,
            group_id="grp_nfl_1",
            factor_loading=0.83,
        ),
        SyntheticLegSpec(
            leg_position_id="100203",
            leg_condition_id="0xcond_nfl_kc_tot",
            outcome_side="YES",
            event_id="evt_nfl_kc_buf",
            neg_risk_market_id="",
            category="sports",
            subtype="total",
            entity="game_total",
            direction_sign=1,
            slug="nfl-kc-buf-over-48-5",
            title="Chiefs vs Bills Over 48.5 Points",
            tags=("nfl", "football", "kc", "buf"),
            base_prob=0.52,
            spread=0.025,
            depth_100=220.0,
            is_live=True,
            end_offset_s=16200,
            group_id="grp_nfl_1",
            factor_loading=0.20,
            half_split_prob=0.05,  # exercise 50-50 push settlement
        ),
        # --- Sports Game 3: EPL Arsenal vs Liverpool ---
        SyntheticLegSpec(
            leg_position_id="100301",
            leg_condition_id="0xcond_epl_ars_ml",
            outcome_side="YES",
            event_id="evt_epl_ars_liv",
            neg_risk_market_id="",
            category="sports",
            subtype="moneyline",
            entity="arsenal",
            direction_sign=1,
            slug="epl-arsenal-win-vs-liverpool",
            title="Arsenal to beat Liverpool",
            tags=("soccer", "epl", "arsenal", "liverpool"),
            base_prob=0.44,
            spread=0.018,
            depth_100=340.0,
            is_live=False,
            end_offset_s=18000,
            group_id="grp_epl_1",
            factor_loading=0.78,
        ),
        # Duplicate-event feed bug clone (Polymarket Footgun #1)
        SyntheticLegSpec(
            leg_position_id="100302",
            leg_condition_id="0xcond_epl_ars_ml_dup",
            outcome_side="YES",
            event_id="evt_epl_ars_liv_dup",
            neg_risk_market_id="",
            category="sports",
            subtype="moneyline",
            entity="arsenal",
            direction_sign=1,
            slug="epl-arsenal-win-vs-liverpool-alt",
            title="Arsenal to beat Liverpool",
            tags=("soccer", "epl", "arsenal", "liverpool"),
            base_prob=0.44,
            spread=0.020,
            depth_100=180.0,
            is_live=False,
            end_offset_s=18000,
            group_id="grp_epl_1",
            factor_loading=0.995,
        ),
        # --- Crypto Strike Ladder & Shared Theme ---
        SyntheticLegSpec(
            leg_position_id="200101",
            leg_condition_id="0xcond_btc_100k",
            outcome_side="YES",
            event_id="evt_btc_weekly",
            neg_risk_market_id="",
            category="crypto",
            subtype="strike",
            entity="btc",
            direction_sign=1,
            slug="btc-above-100k-weekly",
            title="BTC above $100,000 by Friday",
            tags=("crypto", "btc", "bitcoin"),
            base_prob=0.62,
            spread=0.015,
            depth_100=600.0,
            is_live=False,
            end_offset_s=21600,
            group_id="grp_crypto_1",
            factor_loading=0.92,
        ),
        SyntheticLegSpec(
            leg_position_id="200102",
            leg_condition_id="0xcond_btc_105k",
            outcome_side="YES",
            event_id="evt_btc_weekly",
            neg_risk_market_id="",
            category="crypto",
            subtype="strike",
            entity="btc",
            direction_sign=1,
            slug="btc-above-105k-weekly",
            title="BTC above $105,000 by Friday",
            tags=("crypto", "btc", "bitcoin"),
            base_prob=0.38,
            spread=0.018,
            depth_100=420.0,
            is_live=False,
            end_offset_s=21600,
            group_id="grp_crypto_1",
            factor_loading=0.90,
        ),
        SyntheticLegSpec(
            leg_position_id="200201",
            leg_condition_id="0xcond_eth_4k",
            outcome_side="YES",
            event_id="evt_eth_weekly",
            neg_risk_market_id="",
            category="crypto",
            subtype="strike",
            entity="eth",
            direction_sign=1,
            slug="eth-above-4000-weekly",
            title="ETH above $4,000 by Friday",
            tags=("crypto", "eth", "btc", "macro-crypto"),
            base_prob=0.46,
            spread=0.022,
            depth_100=310.0,
            is_live=False,
            end_offset_s=21600,
            group_id="grp_crypto_1",
            factor_loading=0.58,
        ),
        # --- Politics (including Neg-Risk mutually exclusive pair) ---
        SyntheticLegSpec(
            leg_position_id="300101",
            leg_condition_id="0xcond_pol_cand_a",
            outcome_side="YES",
            event_id="evt_pol_race_1",
            neg_risk_market_id="negrisk_race_1",
            category="politics",
            subtype="binary",
            entity="candidate_a",
            direction_sign=1,
            slug="election-candidate-a-wins",
            title="Candidate A wins primary race",
            tags=("politics", "elections", "primary"),
            base_prob=0.47,
            spread=0.018,
            depth_100=400.0,
            is_live=False,
            end_offset_s=25200,
            group_id="grp_pol_1",
            factor_loading=0.65,
        ),
        SyntheticLegSpec(
            leg_position_id="300102",
            leg_condition_id="0xcond_pol_cand_b",
            outcome_side="YES",
            event_id="evt_pol_race_1",
            neg_risk_market_id="negrisk_race_1",
            category="politics",
            subtype="binary",
            entity="candidate_b",
            direction_sign=1,
            slug="election-candidate-b-wins",
            title="Candidate B wins primary race",
            tags=("politics", "elections", "primary"),
            base_prob=0.41,
            spread=0.018,
            depth_100=380.0,
            is_live=False,
            end_offset_s=25200,
            group_id="grp_pol_1",
            factor_loading=-0.65,
        ),
        SyntheticLegSpec(
            leg_position_id="300201",
            leg_condition_id="0xcond_pol_bill",
            outcome_side="YES",
            event_id="evt_pol_bill_2",
            neg_risk_market_id="",
            category="politics",
            subtype="binary",
            entity="budget_bill",
            direction_sign=1,
            slug="congress-passes-budget-bill",
            title="Congress passes budget bill before deadline",
            tags=("politics", "congress", "fiscal"),
            base_prob=0.64,
            spread=0.025,
            depth_100=250.0,
            is_live=False,
            end_offset_s=25200,
            group_id="grp_pol_2",
            factor_loading=0.45,
            lfmp_outcome=0.68,  # exercises LFMP non-binary settlement
        ),
        # --- Geopolitics (shared theme) ---
        SyntheticLegSpec(
            leg_position_id="400101",
            leg_condition_id="0xcond_geo_oil",
            outcome_side="YES",
            event_id="evt_geo_me_1",
            neg_risk_market_id="",
            category="geopolitics",
            subtype="binary",
            entity="strait_shipping",
            direction_sign=1,
            slug="middle-east-ceasefire-q2",
            title="Regional ceasefire agreement signed by month end",
            tags=("geopolitics", "middle-east", "diplomacy"),
            base_prob=0.35,
            spread=0.025,
            depth_100=220.0,
            is_live=False,
            end_offset_s=28800,
            group_id="grp_geo_1",
            factor_loading=0.55,
        ),
        SyntheticLegSpec(
            leg_position_id="400102",
            leg_condition_id="0xcond_geo_summit",
            outcome_side="YES",
            event_id="evt_geo_me_2",
            neg_risk_market_id="",
            category="geopolitics",
            subtype="binary",
            entity="regional_summit",
            direction_sign=1,
            slug="middle-east-diplomatic-summit",
            title="Diplomatic summit held with bilateral framework",
            tags=("geopolitics", "middle-east", "diplomacy"),
            base_prob=0.52,
            spread=0.028,
            depth_100=190.0,
            is_live=False,
            end_offset_s=28800,
            group_id="grp_geo_1",
            factor_loading=0.52,
        ),
    ]
    return legs


def _true_pairwise_corr(a: SyntheticLegSpec, b: SyntheticLegSpec) -> float:
    if a.leg_position_id == b.leg_position_id:
        return 1.0
    if a.neg_risk_market_id and a.neg_risk_market_id == b.neg_risk_market_id:
        return -0.99
    if a.group_id == b.group_id:
        return float(np.clip(a.factor_loading * b.factor_loading, -0.98, 0.995))
    return 0.0


def _mc_joint_prob(probs: list[float], corr: np.ndarray, rng: np.random.Generator) -> float:
    k = len(probs)
    if k == 1:
        return probs[0]
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-6)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(psd))
    psd = psd / np.outer(d, d)
    chol = np.linalg.cholesky(psd)
    z_thresh = norm.ppf(np.clip(probs, 1e-5, 1.0 - 1e-5))
    draws = rng.standard_normal((8192, k)) @ chol.T
    return float(np.mean(np.all(draws <= z_thresh, axis=1)))


def generate_synthetic_dataset(
    data_dir: str | Path,
    *,
    seed: int = 42,
    n_rfqs: int = 260,
    duration_hours: float = 6.0,
    bar_interval_s: int = 300,
    start_ts_s: int = 1_760_000_000,
) -> SyntheticDatasetSummary:
    """Generate a reproducible synthetic Polymarket Combos Parquet dataset."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    legs = _build_leg_universe()
    n_legs = len(legs)
    leg_by_id = {leg.leg_position_id: leg for leg in legs}

    # Build true correlation matrix across all legs
    true_corr = np.eye(n_legs, dtype=float)
    for i in range(n_legs):
        for j in range(i + 1, n_legs):
            rho = _true_pairwise_corr(legs[i], legs[j])
            true_corr[i, j] = rho
            true_corr[j, i] = rho
    eigvals, eigvecs = np.linalg.eigh(true_corr)
    eigvals = np.maximum(eigvals, 1e-5)
    true_corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(true_corr))
    true_corr = true_corr / np.outer(d, d)
    chol_all = np.linalg.cholesky(true_corr)

    spool = RotatingJsonlSpool(
        data_dir=out_dir, rotate_minutes=5, min_free_gib=0.1, writer_tag="syn"
    )

    start_ns = start_ts_s * 1_000_000_000
    duration_s = int(duration_hours * 3600)
    n_bars = max(24, duration_s // bar_interval_s)

    # 1. Write leg_metadata at start
    for leg in legs:
        spool.write(
            "leg_metadata",
            {
                "leg_position_id": leg.leg_position_id,
                "leg_condition_id": leg.leg_condition_id,
                "outcome_side": leg.outcome_side,
                "event_id": leg.event_id,
                "neg_risk_market_id": leg.neg_risk_market_id,
                "category": leg.category,
                "subtype": leg.subtype,
                "entity": leg.entity,
                "direction_sign": leg.direction_sign,
                "line_value": None,
                "slug": leg.slug,
                "title": leg.title,
                "tags_json": json.dumps(list(leg.tags)),
                "combo_status": "enabled",
                "end_ts_ms": (start_ts_s + leg.end_offset_s) * 1000,
                "is_live": leg.is_live,
                "half_split_prob": leg.half_split_prob,
                "recv_ts_ns": start_ns,
                "write_ts_ns": start_ns,
            },
            ts_ns=start_ns,
        )

    # 2. Simulate correlated logit-random-walk leg price paths
    logit_paths = np.zeros((n_bars + 1, n_legs), dtype=float)
    logit_paths[0] = logit(np.array([leg.base_prob for leg in legs]))
    step_vol = 0.08
    for b in range(1, n_bars + 1):
        shocks = chol_all @ rng.standard_normal(n_legs)
        # Gentle mean reversion around initial logit so probabilities stay realistic
        logit_paths[b] = (
            logit_paths[b - 1] + step_vol * shocks - 0.02 * (logit_paths[b - 1] - logit_paths[0])
        )
        logit_paths[b] = np.clip(logit_paths[b], -3.2, 3.2)

    prob_paths = expit(logit_paths)
    # Keep duplicate clone (100302) almost identical to 100301
    idx_ars = next(i for i, x in enumerate(legs) if x.leg_position_id == "100301")
    idx_ars_dup = next(i for i, x in enumerate(legs) if x.leg_position_id == "100302")
    prob_paths[:, idx_ars_dup] = np.clip(
        prob_paths[:, idx_ars] + rng.normal(0.0, 0.002, size=n_bars + 1), 0.05, 0.95
    )

    n_snapshots = 0
    for b in range(n_bars + 1):
        ts_s = start_ts_s + b * bar_interval_s
        ts_ns = ts_s * 1_000_000_000
        for i, leg in enumerate(legs):
            # Intentionally create a brief stale window for leg 100104 around bar n_bars//2
            if leg.leg_position_id == "100104" and (n_bars // 2 <= b <= n_bars // 2 + 1):
                continue
            mid = float(prob_paths[b, i])
            half_sp = leg.spread * 0.5
            bid = max(0.005, min(0.990, mid - half_sp))
            ask = min(0.995, max(bid + 0.002, mid + half_sp))
            micro = float(np.clip(mid + rng.normal(0.0, half_sp * 0.12), bid, ask))
            vwap100 = float(np.clip(mid + rng.normal(0.0, half_sp * 0.15), bid, ask))
            vwap250 = float(np.clip(mid + rng.normal(0.0, half_sp * 0.25), bid, ask))
            spool.write(
                "leg_snapshots",
                {
                    "leg_position_id": leg.leg_position_id,
                    "best_bid": round(bid, 6),
                    "best_ask": round(ask, 6),
                    "vwap_mid_100": round(vwap100, 6),
                    "vwap_mid_250": round(vwap250, 6),
                    "microprice": round(micro, 6),
                    "bid_depth_100": round(leg.depth_100 * float(rng.uniform(0.7, 1.3)), 2),
                    "ask_depth_100": round(leg.depth_100 * float(rng.uniform(0.7, 1.3)), 2),
                    "spread": round(ask - bid, 6),
                    "last_trade_price": round(mid, 6),
                    "tick_size": 0.01,
                    "book_age_ms": float(rng.uniform(50.0, 900.0)),
                    "trigger": "periodic",
                    "exchange_ts_ms": ts_s * 1000,
                    "recv_ts_ns": ts_ns,
                    "write_ts_ns": ts_ns,
                    "conn_id": "clob-syn-0",
                },
                ts_ns=ts_ns,
            )
            n_snapshots += 1

    # 3. Generate combo templates covering all categories, sizes (2..5), and edge cases
    combo_templates: list[tuple[str, tuple[str, ...]]] = [
        # Same-game NBA correlated parlays
        ("nba_sgp_2", ("100101", "100102")),
        ("nba_sgp_3", ("100101", "100102", "100103")),
        ("nba_sgp_prop", ("100101", "100104")),
        ("nba_sgp_4", ("100101", "100102", "100103", "100104")),
        # Same-game NFL correlated parlays
        ("nfl_sgp_2", ("100201", "100202")),
        ("nfl_sgp_3", ("100201", "100202", "100203")),
        # Cross-game sports parlays
        ("sports_cross_2", ("100101", "100201")),
        ("sports_cross_3", ("100101", "100201", "100301")),
        ("sports_cross_4", ("100101", "100103", "100201", "100301")),
        # Crypto strike ladder & cross-crypto
        ("crypto_ladder_2", ("200101", "200102")),
        ("crypto_theme_2", ("200101", "200201")),
        ("crypto_3", ("200101", "200102", "200201")),
        # Politics & geopolitics
        ("pol_2", ("300101", "300201")),
        ("geo_2", ("400101", "400102")),
        # Mixed cross-category (2..5 legs)
        ("mix_2", ("100101", "200101")),
        ("mix_3", ("100201", "300101", "400101")),
        ("mix_4", ("100101", "200101", "300201", "400102")),
        ("mix_5", ("100101", "100201", "200101", "300101", "400101")),
    ]
    special_templates: list[tuple[str, tuple[str, ...]]] = [
        ("dup_trap", ("100301", "100302")),  # duplicate-event Footgun #1
        ("mut_excl", ("300101", "300102")),  # mutually exclusive Neg-Risk pair
    ]

    # Sample latent terminal binary realizations from true correlation at final bar
    final_probs = prob_paths[-1]
    z_final = chol_all @ rng.standard_normal(n_legs)
    z_cut = norm.ppf(np.clip(final_probs, 1e-5, 1.0 - 1e-5))
    leg_terminal_outcomes: dict[str, float] = {}
    for i, leg in enumerate(legs):
        if leg.lfmp_outcome is not None:
            leg_terminal_outcomes[leg.leg_position_id] = leg.lfmp_outcome
        elif leg.half_split_prob > 0.0 and rng.random() < 0.35:
            leg_terminal_outcomes[leg.leg_position_id] = 0.5
        else:
            leg_terminal_outcomes[leg.leg_position_id] = 1.0 if z_final[i] <= z_cut[i] else 0.0
    # Enforce exact Neg-Risk mutual exclusion on terminal outcome
    if leg_terminal_outcomes["300101"] == 1.0 and leg_terminal_outcomes["300102"] == 1.0:
        leg_terminal_outcomes["300102"] = 0.0
    # Duplicate leg resolves identically
    leg_terminal_outcomes["100302"] = leg_terminal_outcomes["100301"]

    # 4. Generate RFQs + competing RFQ_TRADE clearing broadcasts after warmup bars
    warmup_bars = min(10, n_bars // 4)
    rfq_start_s = start_ts_s + warmup_bars * bar_interval_s
    rfq_end_s = start_ts_s + (n_bars - 1) * bar_interval_s
    rfq_times_s = np.sort(rng.uniform(rfq_start_s, rfq_end_s, size=n_rfqs))

    true_rfq_probs: dict[str, float] = {}
    seen_conditions: dict[str, tuple[str, ...]] = {}
    n_trades = 0

    for idx, t_rfq_s in enumerate(rfq_times_s):
        rfq_id = f"syn-rfq-{idx:05d}"
        if idx in (15, 75):
            tpl_name, leg_ids = special_templates[0]
        elif idx in (35, 95):
            tpl_name, leg_ids = special_templates[1]
        else:
            tpl_name, leg_ids = combo_templates[int(rng.integers(0, len(combo_templates)))]

        cond_id = f"0xcombo_{tpl_name}"
        cond_digest = int(hashlib.sha256(cond_id.encode("utf-8")).hexdigest()[:12], 16) % 10_000_000
        yes_pos = f"900{cond_digest:07d}1"
        no_pos = f"900{cond_digest:07d}2"
        seen_conditions[cond_id] = leg_ids

        # Exact bar <= t_rfq_s (strictly causal)
        bar_idx = min(n_bars, max(0, int((t_rfq_s - start_ts_s) // bar_interval_s)))
        leg_indices = [
            next(i for i, x in enumerate(legs) if x.leg_position_id == lid) for lid in leg_ids
        ]
        cur_probs = [float(prob_paths[bar_idx, i]) for i in leg_indices]
        sub_corr = true_corr[np.ix_(leg_indices, leg_indices)]

        recv_ts_ns = int(t_rfq_s * 1_000_000_000)
        exchange_ts_ms = int(t_rfq_s * 1000)
        deadline_ms = exchange_ts_ms + 400

        # Emit point-in-time leg snapshots just before RFQ arrival (matching run_listener.py),
        # except for leg 100104 during its deliberate stale-book outage window.
        snap_ts_ns = recv_ts_ns - int(rng.integers(50_000_000, 900_000_000))
        for leg_i, lid in zip(leg_indices, leg_ids, strict=True):
            lm = leg_by_id[lid]
            if lid == "100104" and (n_bars // 2 <= bar_idx <= n_bars // 2 + 1):
                continue
            mid = float(prob_paths[bar_idx, leg_i])
            half_sp = lm.spread * 0.5
            bid = max(0.005, min(0.990, mid - half_sp))
            ask = min(0.995, max(bid + 0.002, mid + half_sp))
            micro = float(np.clip(mid + rng.normal(0.0, half_sp * 0.08), bid, ask))
            vwap100 = float(np.clip(mid + rng.normal(0.0, half_sp * 0.10), bid, ask))
            vwap250 = float(np.clip(mid + rng.normal(0.0, half_sp * 0.18), bid, ask))
            spool.write(
                "leg_snapshots",
                {
                    "leg_position_id": lid,
                    "best_bid": round(bid, 6),
                    "best_ask": round(ask, 6),
                    "vwap_mid_100": round(vwap100, 6),
                    "vwap_mid_250": round(vwap250, 6),
                    "microprice": round(micro, 6),
                    "bid_depth_100": round(lm.depth_100 * float(rng.uniform(0.75, 1.25)), 2),
                    "ask_depth_100": round(lm.depth_100 * float(rng.uniform(0.75, 1.25)), 2),
                    "spread": round(ask - bid, 6),
                    "last_trade_price": round(mid, 6),
                    "tick_size": 0.01,
                    "book_age_ms": round((recv_ts_ns - snap_ts_ns) / 1e6, 2),
                    "trigger": "rfq_arrival",
                    "exchange_ts_ms": snap_ts_ns // 1_000_000,
                    "recv_ts_ns": snap_ts_ns,
                    "write_ts_ns": snap_ts_ns,
                    "conn_id": "clob-syn-0",
                },
                ts_ns=snap_ts_ns,
            )
            n_snapshots += 1

        if tpl_name == "mut_excl":
            true_joint = 0.0
        elif tpl_name == "dup_trap":
            true_joint = min(cur_probs)
        else:
            true_joint = _mc_joint_prob(cur_probs, sub_corr, rng)
        true_rfq_probs[rfq_id] = true_joint

        direction = "BUY" if rng.random() < 0.72 else "SELL"
        size_unit = "notional" if direction == "BUY" else "shares"
        if direction == "BUY":
            notional_usd = float(np.round(rng.lognormal(mean=4.8, sigma=0.75), 2))
            notional_usd = float(np.clip(notional_usd, 25.0, 2500.0))
            req_val_e6 = float_to_e6(notional_usd)
        else:
            shares = float(np.round(rng.lognormal(mean=5.4, sigma=0.7), 2))
            shares = float(np.clip(shares, 40.0, 4000.0))
            req_val_e6 = float_to_e6(shares)

        req_record: dict[str, Any] = {
            "rfq_id": rfq_id,
            "requestor_public_id": f"req_{int(rng.integers(1, 25)):03d}",
            "condition_id": cond_id,
            "yes_position_id": yes_pos,
            "no_position_id": no_pos,
            "leg_position_ids_json": json.dumps(list(leg_ids)),
            "direction": direction,
            "side": "YES",
            "size_unit": size_unit,
            "requested_value_e6": req_val_e6,
            "n_legs": len(leg_ids),
            "submission_deadline_ms": deadline_ms,
            "exchange_ts_ms": exchange_ts_ms,
            "recv_ts_ns": recv_ts_ns,
            "write_ts_ns": recv_ts_ns,
            "conn_id": "rfq-syn-0",
            "session_id": "synthetic",
        }
        spool.write("rfq_requests", req_record, ts_ns=recv_ts_ns)
        spool.write_raw_frame(
            stream="rfq_ws",
            conn_id="rfq-syn-0",
            session_id="synthetic",
            msg_type="RFQ_REQUEST",
            payload={
                "type": "RFQ_REQUEST",
                "rfq_id": rfq_id,
                "requestor_public_id": req_record["requestor_public_id"],
                "leg_position_ids": list(leg_ids),
                "condition_id": cond_id,
                "yes_position_id": yes_pos,
                "no_position_id": no_pos,
                "direction": direction,
                "side": "YES",
                "requested_size": {"unit": size_unit, "value_e6": str(req_val_e6)},
                "submission_deadline": deadline_ms,
            },
            recv_ts_ns=recv_ts_ns,
            exchange_ts_ms=exchange_ts_ms,
            rfq_id=rfq_id,
        )

        for leg_idx, lid in enumerate(leg_ids):
            lm = leg_by_id[lid]
            spool.write(
                "rfq_legs",
                {
                    "rfq_id": rfq_id,
                    "leg_idx": leg_idx,
                    "leg_position_id": lid,
                    "leg_condition_id": lm.leg_condition_id,
                    "outcome_side": lm.outcome_side,
                    "event_id": lm.event_id,
                    "neg_risk_market_id": lm.neg_risk_market_id,
                    "category": lm.category,
                    "subtype": lm.subtype,
                    "entity": lm.entity,
                    "direction_sign": lm.direction_sign,
                    "slug": lm.slug,
                    "title": lm.title,
                    "tags_json": json.dumps(list(lm.tags)),
                    "combo_status": "enabled",
                    "end_ts_ms": (start_ts_s + lm.end_offset_s) * 1000,
                    "recv_ts_ns": recv_ts_ns,
                    "write_ts_ns": recv_ts_ns,
                },
                ts_ns=recv_ts_ns,
            )

        # Simulate competing venue clearing trade (~72% of normal RFQs execute)
        if tpl_name in ("dup_trap", "mut_excl"):
            # Even traps sometimes get picked off by naive makers in the wild
            if tpl_name == "dup_trap":
                ind_p = float(np.prod(cur_probs))
                clearing_p = min(0.90909, max(0.01, ind_p + 0.03))
                clearing_e6 = float_to_e6(clearing_p)
                size_sh_e6 = (
                    (req_val_e6 * SCALE // clearing_e6) if size_unit == "notional" else req_val_e6
                )
                exec_ms = deadline_ms + int(rng.integers(800, 4500))
                spool.write(
                    "rfq_trades",
                    {
                        "rfq_id": rfq_id,
                        "requester_id": req_record["requestor_public_id"],
                        "condition_id": cond_id,
                        "leg_position_ids_json": json.dumps(list(leg_ids)),
                        "direction": direction,
                        "side": "YES",
                        "blended_price_e6": clearing_e6,
                        "size_e6": size_sh_e6,
                        "executed_at_ms": exec_ms,
                        "recv_ts_ns": exec_ms * 1_000_000,
                        "write_ts_ns": exec_ms * 1_000_000,
                        "conn_id": "rfq-syn-0",
                        "session_id": "synthetic",
                    },
                    ts_ns=exec_ms * 1_000_000,
                )
                n_trades += 1
            continue

        if rng.random() < 0.74:
            # Market clearing price reflects true correlated fair + realistic maker spread (3.5c..6.5c)
            # Some competing makers underprice correlation slightly, creating realistic competition.
            ind_p = float(np.prod(cur_probs))
            comp_fair = 0.80 * true_joint + 0.20 * ind_p
            comp_margin = float(rng.uniform(0.025, 0.070)) * max(
                0.35, math.sqrt(max(1e-4, true_joint * (1.0 - true_joint))) * 2.0
            )
            if direction == "BUY":
                clearing_p = min(
                    0.905, max(0.01, comp_fair + comp_margin + float(rng.normal(0.0, 0.012)))
                )
            else:
                clearing_p = max(
                    0.01, min(0.95, comp_fair - comp_margin + float(rng.normal(0.0, 0.012)))
                )
            clearing_e6 = float_to_e6(clearing_p)
            if size_unit == "notional":
                size_sh_e6 = max(SCALE, (req_val_e6 * SCALE) // max(1000, clearing_e6))
            else:
                size_sh_e6 = req_val_e6
            exec_ms = deadline_ms + int(rng.integers(900, 6500))
            spool.write(
                "rfq_trades",
                {
                    "rfq_id": rfq_id,
                    "requester_id": req_record["requestor_public_id"],
                    "condition_id": cond_id,
                    "leg_position_ids_json": json.dumps(list(leg_ids)),
                    "direction": direction,
                    "side": "YES",
                    "blended_price_e6": clearing_e6,
                    "size_e6": size_sh_e6,
                    "executed_at_ms": exec_ms,
                    "recv_ts_ns": exec_ms * 1_000_000,
                    "write_ts_ns": exec_ms * 1_000_000,
                    "conn_id": "rfq-syn-0",
                    "session_id": "synthetic",
                },
                ts_ns=exec_ms * 1_000_000,
            )
            n_trades += 1

    # 5. Write exact multiplicative settlements after all RFQs finish
    settle_base_s = start_ts_s + duration_s + 600
    n_settlements = 0
    for idx_c, (cond_id, leg_ids) in enumerate(sorted(seen_conditions.items())):
        outcomes = [leg_terminal_outcomes[lid] for lid in leg_ids]
        payout_yes, payout_no, mode = multiplicative_settlement(outcomes)
        resolved_ms = (settle_base_s + idx_c * 30) * 1000
        resolved_ns = resolved_ms * 1_000_000
        spool.write(
            "settlements",
            {
                "condition_id": cond_id,
                "rfq_id": None,
                "leg_position_ids_json": json.dumps(list(leg_ids)),
                "leg_outcomes_json": json.dumps(outcomes),
                "payout_yes": payout_yes,
                "payout_no": payout_no,
                "settlement_mode": mode,
                "resolved_at_ms": resolved_ms,
                "recv_ts_ns": resolved_ns,
                "write_ts_ns": resolved_ns,
            },
            ts_ns=resolved_ns,
        )
        n_settlements += 1

    # 6. Emit synthetic non-executing probe_quotes across all combo templates using an isolated RNG
    # so main RFQ/book/trade/settlement streams remain 100% bit-identical to prior seeds.
    probe_rng = np.random.default_rng(seed + 1009)
    n_probe_quotes = 0
    for p_idx, (tpl_name, leg_ids) in enumerate(combo_templates):
        # Sample 2 probes per template across distinct bars -> 36 diverse probes (2-5 legs)
        for rep in range(2):
            bar_idx = min(
                n_bars, max(warmup_bars, int(probe_rng.integers(warmup_bars, n_bars + 1)))
            )
            t_probe_s = start_ts_s + bar_idx * bar_interval_s + int(probe_rng.integers(1, 25))
            t_probe_ns = t_probe_s * 1_000_000_000
            leg_indices = [
                next(i for i, x in enumerate(legs) if x.leg_position_id == lid) for lid in leg_ids
            ]
            cur_probs = [float(prob_paths[bar_idx, i]) for i in leg_indices]
            sub_corr = true_corr[np.ix_(leg_indices, leg_indices)]
            true_joint = _mc_joint_prob(cur_probs, sub_corr, probe_rng)
            ind_p = float(np.prod(cur_probs))
            off_diag = [
                abs(float(sub_corr[i, j]))
                for i in range(len(leg_ids))
                for j in range(i + 1, len(leg_ids))
            ]
            max_rho = max(off_diag) if off_diag else 0.0
            ev_ids = [leg_by_id[lid].event_id for lid in leg_ids]
            cats = sorted({leg_by_id[lid].category for lid in leg_ids})
            cat_b = cats[0] if len(cats) == 1 else "mixed_cross_category"
            if len(set(ev_ids)) < len(ev_ids):
                dep_cls = "same_event"
            elif max_rho > 0.05:
                dep_cls = "shared_theme"
            else:
                dep_cls = "cross_event_independent"

            # Competing MM prices true correlated fair + realistic 1.8c..3.5c spread
            mm_spread = float(probe_rng.uniform(0.014, 0.032)) * max(
                0.35, 2.0 * math.sqrt(max(1e-4, true_joint * (1.0 - true_joint)))
            )
            mm_p = float(
                np.clip(true_joint + mm_spread + float(probe_rng.normal(0.0, 0.004)), 0.01, 0.905)
            )
            mm_e6 = float_to_e6(mm_p)
            # Local model quote slightly more conservative (includes uncertainty & liquidity terms)
            cop_fair = float(np.clip(true_joint + float(probe_rng.normal(0.0, 0.006)), 0.005, 0.95))
            mod_q = float(np.clip(cop_fair + mm_spread + 0.012, 0.01, 0.909))
            imp_rho = recover_implied_correlation(cur_probs, mm_p)
            notional_e6 = 10 * SCALE
            spool.write(
                "probe_quotes",
                {
                    "probe_id": f"syn-prb-{p_idx:02d}-{rep}",
                    "rfq_id": f"syn-prb-rfq-{p_idx:02d}-{rep}",
                    "condition_id": f"0xcombo_{tpl_name}",
                    "leg_position_ids_json": json.dumps(list(leg_ids)),
                    "leg_titles_json": json.dumps([leg_by_id[lid].title for lid in leg_ids]),
                    "leg_categories_json": json.dumps([leg_by_id[lid].category for lid in leg_ids]),
                    "leg_event_ids_json": json.dumps(ev_ids),
                    "n_legs": len(leg_ids),
                    "category_bucket": cat_b,
                    "dependence_class": dep_cls,
                    "direction": "BUY",
                    "requested_value_e6": notional_e6,
                    "status": "QUOTED",
                    "error_code": "",
                    "mm_blended_price_e6": mm_e6,
                    "mm_maker_amount_e6": notional_e6,
                    "mm_taker_amount_e6": max(SCALE, (notional_e6 * SCALE) // max(1000, mm_e6)),
                    "mm_total_required_e6": notional_e6,
                    "mm_net_receive_e6": max(SCALE, (notional_e6 * SCALE) // max(1000, mm_e6)),
                    "leg_probs_json": json.dumps([round(p, 6) for p in cur_probs]),
                    "leg_spreads_json": json.dumps(
                        [round(leg_by_id[lid].spread, 6) for lid in leg_ids]
                    ),
                    "leg_depths_100_json": json.dumps(
                        [round(leg_by_id[lid].depth_100, 2) for lid in leg_ids]
                    ),
                    "leg_book_ages_ms_json": json.dumps([150.0 for _ in leg_ids]),
                    "naive_indep_prob": ind_p,
                    "copula_fair_prob": cop_fair,
                    "model_quote_price": mod_q,
                    "model_max_abs_corr": max_rho,
                    "implied_corr_rho": imp_rho,
                    "mm_vs_indep_diff": mm_p - ind_p,
                    "mm_vs_copula_diff": mm_p - cop_fair,
                    "ping_rtt_ms": float(probe_rng.uniform(410.0, 490.0)),
                    "book_alignment_ms": float(probe_rng.uniform(40.0, 180.0)),
                    "exchange_ts_ms": t_probe_s * 1000,
                    "recv_ts_ns": t_probe_ns,
                    "write_ts_ns": t_probe_ns,
                    "session_id": "synthetic",
                },
                ts_ns=t_probe_ns,
            )
            n_probe_quotes += 1

    spool.close()

    # Compact everything into Zstd-3 Parquet via the exact production worker
    worker = ParquetCompactionWorker(data_dir=out_dir, rotate_minutes=5, min_free_gib=0.1)
    worker.compact_once(include_current=True)

    return SyntheticDatasetSummary(
        data_dir=str(out_dir),
        n_legs=n_legs,
        n_snapshots=n_snapshots,
        n_rfqs=n_rfqs,
        n_trades=n_trades,
        n_settlements=n_settlements,
        true_rfq_probs=true_rfq_probs,
        n_probe_quotes=n_probe_quotes,
    )
