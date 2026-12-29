"""Versioned S0 contract shared with Rust. Transport eligibility is a separate policy."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from poly_rfq.config import PricingConfig, configure_desk_pricing

SPEC = Path(__file__).resolve().parents[2] / "config/s0-v1.json"


@dataclass(frozen=True, slots=True)
class S0:
    version: str
    mode: str
    execution: str
    enforce_deadline: bool
    reject_live_toxicity: bool
    reject_unmodeled_se: bool
    base_edge: float
    cross_game_base_edge: float
    same_game_corr_charge: float
    quote_ttl_s: int
    expiry_buffer_s: int
    jump_window_s: int
    max_trailing_jump: float
    max_leg_spread: float
    min_shares: int
    pending_reserve_weight: float
    initial_cash: float
    max_port_locked: float
    max_match_risk: float
    max_leg_risk: float
    max_single_coll: float

    @classmethod
    def load(cls, path: Path = SPEC) -> S0:
        try:
            spec = cls(**json.loads(path.read_bytes()))
        except TypeError as exc:
            raise ValueError("Unexpected or missing S0 field") from exc
        if not (
            spec.version == "s0-v1"
            and spec.mode == "m7"
            and spec.execution == "price-match"
            and spec.enforce_deadline is False
            and spec.reject_live_toxicity is True
            and spec.reject_unmodeled_se is True
        ):
            raise ValueError("Unsupported S0 policy")
        for key, val in asdict(spec).items():
            if key in {
                "version",
                "mode",
                "execution",
                "enforce_deadline",
                "reject_live_toxicity",
                "reject_unmodeled_se",
            }:
                continue
            if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"Invalid S0 {key}")
        if not (
            spec.max_single_coll
            <= spec.max_leg_risk
            <= spec.max_match_risk
            <= spec.max_port_locked
            <= spec.initial_cash
            and max(
                spec.base_edge,
                spec.cross_game_base_edge,
                spec.same_game_corr_charge,
                spec.pending_reserve_weight,
                spec.max_trailing_jump,
            )
            < 1
            and spec.min_shares == 5
            and spec.max_leg_spread == 0.25
            and spec.quote_ttl_s == 25
            and spec.jump_window_s == 180
            and type(spec.expiry_buffer_s) is int
        ):
            raise ValueError("Incompatible S0 limits")
        return spec

    @property
    def paper_name(self) -> str:
        return "s0-h60"

    def options(self) -> dict:
        return {
            k: v
            for k, v in asdict(self).items()
            if k not in {"version", "execution", "jump_window_s", "max_leg_spread", "min_shares"}
        }

    def pricing(self) -> PricingConfig:
        cfg = PricingConfig()
        configure_desk_pricing(cfg)
        cfg.max_trailing_jump_reject = self.max_trailing_jump
        cfg.trailing_jump_window_s = self.jump_window_s
        cfg.max_leg_spread_reject = self.max_leg_spread
        cfg.min_quote_size_shares = self.min_shares
        return cfg


# Research-only overlays. The strict S0 JSON contract and its default do not change.
SIZING = {"cap10": None, "cap10g10": 10, "cap10g25": 25}


@dataclass(frozen=True, slots=True)
class SizedS0(S0):
    max_parlay_coll: int | None

    @property
    def paper_name(self) -> str:
        suffix = "" if self.max_parlay_coll is None else f"g{self.max_parlay_coll}"
        return f"s0-h60-cap{self.max_single_coll}{suffix}"


def paper_spec(sizing: str | None = None) -> S0:
    base = S0.load()
    if sizing is None:
        return base
    if sizing not in SIZING or base.max_single_coll < 10:
        raise ValueError("Unknown or incompatible sizing profile")
    return SizedS0(**(asdict(base) | dict(max_single_coll=10, max_parlay_coll=SIZING[sizing])))
