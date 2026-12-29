"""Typed configuration loader from TOML and safe .env credentials loader."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class FeedsConfig:
    rfq_ws_url: str = "wss://combos-rfq-gateway-quoter.polymarket.com/ws/rfq"
    clob_ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    combos_rest_url: str = "https://combos-rfq-api.polymarket.com"
    requester_rest_url: str = "https://combos-rfq-gateway-requester-api.polymarket.com"
    clob_rest_url: str = "https://clob.polymarket.com"
    gamma_rest_url: str = "https://gamma-api.polymarket.com"
    data_api_url: str = "https://data-api.polymarket.com"
    collateral_return_url: str = "https://combos-rfq-collateral-return.polymarket.com"
    relayer_url: str = "https://relayer-v2.polymarket.com"
    polygon_rpc_url: str = "https://polygon-bor-rpc.publicnode.com"

    rfq_ws_connections: int = 1
    rfq_ws_auth_timeout_s: float = 30.0
    rfq_ws_idle_timeout_s: float = 110.0
    clob_ws_ping_interval_s: float = 10.0
    clob_ws_subscribe_batch_size: int = 200
    clob_ws_tokens_per_socket: int = 1000
    clob_ws_max_sockets: int = 12
    clob_ws_max_tracked_legs: int = 12000
    clob_ws_dedup_complements: bool = False
    catalog_refresh_interval_s: float = 300.0
    settlement_poll_interval_s: float = 120.0
    snapshot_emit_interval_s: float = 15.0
    reconnect_min_backoff_s: float = 1.0
    reconnect_max_backoff_s: float = 30.0
    seen_rfq_cache_max: int = 50000
    telemetry_interval_s: float = 15.0

    # Anti-bot requester rate filter (sliding 60s window; exponential ban up to 3 days / 72h)
    bot_filter_enabled: bool = True
    bot_filter_max_requests_per_min: int = 30
    bot_filter_min_trade_conversion: float = 0.002
    bot_filter_window_s: float = 60.0
    bot_filter_initial_ban_s: float = 300.0
    bot_filter_backoff_base: float = 2.0
    bot_filter_max_ban_s: float = 259200.0
    bot_filter_max_tracked_requesters: int = 50000
    bot_filter_state_file: str = "requester_bot_bans.json"
    bot_filter_autosave_interval_s: float = 2.0


@dataclass(slots=True)
class StorageConfig:
    data_dir: str = "data"
    rotate_minutes: int = 5
    batch_rows: int = 8192
    zstd_level: int = 3
    min_free_gib: float = 5.0
    worker_poll_interval_s: float = 5.0
    disk_check_interval_s: float = 30.0
    close_grace_seconds: float = 20.0


@dataclass(slots=True)
class PricingConfig:
    prob_clip_eps: float = 1e-4
    max_leg_stale_ms_live_sports: float = 15000.0
    max_leg_stale_ms_default: float = 60000.0
    max_leg_spread_reject: float = 0.25
    vwap_depth_primary_usd: float = 100.0
    vwap_depth_secondary_usd: float = 250.0
    thin_book_depth_usd: float = 50.0
    thin_book_prior_shrink: float = 0.05

    base_margin_bps: float = 120.0
    corr_uncertainty_mult: float = 1.0
    leg_staleness_penalty_bps_per_s: float = 0.8
    adverse_selection_base_bps: float = 25.0
    adverse_selection_jump_mult: float = 0.50
    adverse_selection_same_event_bps: float = 45.0
    adverse_selection_size_ref_usd: float = 500.0
    adverse_selection_size_bps: float = 20.0
    annual_capital_hurdle_rate: float = 0.18
    default_days_to_expiry: float = 3.0
    min_quote_size_shares: float = 5.0
    min_expected_edge_bps: float = 20.0
    buy_safety_cap_e6: int = 909090
    min_bid_e6: int = 1000
    reject_duplicate_legs: bool = True
    duplicate_corr_threshold: float = 0.98
    duplicate_title_jaccard: float = 0.90
    # M7 4D Physics & Live Adverse-Selection Guards (opt-in defaults preserve existing unit tests)
    use_physics_m7: bool = False
    reject_live_sports: bool = False
    max_trailing_jump_reject: float = 0.0
    trailing_jump_window_s: float = 180.0
    reject_unmodeled_same_game: bool = False


DESK_BOOK_AGE_MS = 60_000
LEGACY_BOOK_AGE_MS = 15_000


def configure_desk_pricing(cfg: PricingConfig, *, legacy_15s: bool = False) -> None:
    """Use the same M7 settings in the streaming desk and recorded replay."""
    cfg.use_physics_m7 = True
    cfg.reject_live_sports = True
    cfg.max_trailing_jump_reject = 0.04
    cfg.trailing_jump_window_s = 180.0
    cfg.reject_unmodeled_same_game = True
    cfg.max_leg_stale_ms_live_sports = 15_000.0
    cfg.max_leg_stale_ms_default = LEGACY_BOOK_AGE_MS if legacy_15s else DESK_BOOK_AGE_MS


@dataclass(slots=True)
class CorrelationConfig:
    bar_interval_s: int = 300
    max_bars_per_leg: int = 288
    ewma_halflife_bars: float = 36.0
    shrinkage_n0: float = 24.0
    prior_uncertainty_sigma: float = 0.20
    min_corr_uncertainty: float = 0.03
    max_corr_uncertainty: float = 0.30
    vol_uncertainty_ref: float = 0.12
    min_eigenvalue: float = 1e-6
    sobol_samples: int = 4096
    sobol_seed: int = 42
    copula_family: str = "gaussian"  # gaussian | student_t
    student_t_df: float = 5.0
    corr_shock: float = 0.0
    mode: str = "shrinkage"  # independent | prior_only | shrinkage

    prior_sports_ml_spread_same: float = 0.75
    prior_sports_ml_spread_opp: float = -0.75
    prior_sports_ml_total: float = 0.15
    prior_sports_btts_total: float = 0.70
    prior_sports_same_game_totals: float = 0.60
    prior_sports_prop_team_win: float = 0.35
    prior_sports_same_game_default: float = 0.22
    prior_crypto_same_asset_ladder: float = 0.85
    prior_crypto_same_asset_other: float = 0.55
    prior_politics_same_event: float = 0.40
    prior_same_event_default: float = 0.30
    prior_shared_theme_max: float = 0.30
    prior_shared_theme_min: float = 0.10


@dataclass(slots=True)
class RiskConfig:
    initial_capital_usd: float = 50000.0
    pending_reserve_factor: float = 1.0
    single_combo_max_loss_usd: float = 2500.0
    single_leg_max_exposure_usd: float = 3500.0
    event_cluster_max_exposure_usd: float = 5000.0
    portfolio_var99_limit_usd: float = 10000.0
    min_free_cash_usd: float = 5000.0
    max_concurrent_pending: int = 15
    max_pending_locked_usd: float = 10000.0
    session_loss_stop_usd: float = 2500.0

    var_mc_draws: int = 5000
    var_mc_seed: int = 1337
    skew_gamma: float = 0.015
    widen_u_start: float = 0.30
    widen_u_partial: float = 0.70
    widen_max_add: float = 0.04


@dataclass(slots=True)
class ExecutionConfig:
    min_deadline_slack_ms: float = 40.0
    default_eval_latency_ms: float = 12.0
    quote_rate_per_s: float = 20.0
    quote_burst: float = 40.0
    cancel_rate_per_s: float = 30.0
    cancel_burst: float = 60.0
    last_look_window_s: float = 3600.0
    last_look_decline_warn_rate: float = 0.10
    last_look_decline_hard_rate: float = 0.14
    last_look_adverse_move_bps: float = 150.0
    worker_threads: int = 4
    kill_file_path: str = "KILL"
    lock_file_path: str = "poly_rfq_live.lock"


@dataclass(slots=True)
class BacktestConfig:
    fill_model: str = "empirical_rfq_trade"  # empirical_rfq_trade | logistic
    eval_latency_ms: float = 15.0
    network_rtt_ms: float = 0.0
    network_jitter_p95_ms: float = 0.0
    book_propagation_delay_ms: float = 0.0
    baseline_flat_margin_bps: float = 150.0
    enable_last_look: bool = False
    last_look_delay_ms: float = 3500.0
    logistic_spread_scale: float = 0.015
    logistic_base_abandon_rate: float = 0.25
    bootstrap_resamples: int = 500
    bootstrap_block_size: int = 10
    winners_curse_gap_threshold: float = 0.03


@dataclass(slots=True)
class AppConfig:
    feeds: FeedsConfig = field(default_factory=FeedsConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    correlation: CorrelationConfig = field(default_factory=CorrelationConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)


@dataclass(slots=True)
class PolymarketCredentials:
    api_key: str = ""
    api_secret: str = ""
    api_passphrase: str = ""
    address: str = ""
    signer_address: str = ""
    maker_address: str = ""
    signature_type: int = 0
    private_key: str = ""
    polygon_rpc_url: str = "https://polygon-bor-rpc.publicnode.com"
    relayer_api_key: str = ""
    relayer_api_key_address: str = ""

    def __repr__(self) -> str:
        return (
            f"PolymarketCredentials(signature_type={self.signature_type}, "
            f"has_l2={bool(self.api_key and self.api_secret and self.api_passphrase)}, "
            f"has_private_key={bool(self.private_key)})"
        )

    @property
    def has_l2_auth(self) -> bool:
        return bool(
            self.api_key
            and self.api_secret
            and self.api_passphrase
            and self.signer_address
            and self.maker_address
        )


def _populate_dataclass(cls: type[Any], section: dict[str, Any]) -> Any:
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(section.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**section)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load typed AppConfig from a TOML file (defaults if path is None)."""
    if path is None:
        return AppConfig()
    cfg_path = Path(path)
    with cfg_path.open("rb") as f:
        raw = tomllib.load(f)
    return AppConfig(
        feeds=_populate_dataclass(FeedsConfig, raw.get("feeds", {})),
        storage=_populate_dataclass(StorageConfig, raw.get("storage", {})),
        pricing=_populate_dataclass(PricingConfig, raw.get("pricing", {})),
        correlation=_populate_dataclass(CorrelationConfig, raw.get("correlation", {})),
        risk=_populate_dataclass(RiskConfig, raw.get("risk", {})),
        execution=_populate_dataclass(ExecutionConfig, raw.get("execution", {})),
        backtest=_populate_dataclass(BacktestConfig, raw.get("backtest", {})),
    )


def load_stress_scenarios(path: str | Path) -> dict[str, Any]:
    """Load correlation and latency stress scenario definitions from TOML."""
    with Path(path).open("rb") as f:
        return tomllib.load(f)


def parse_env_file(env_path: str | Path) -> dict[str, str]:
    """Minimal .env parser without external dependencies."""
    values: dict[str, str] = {}
    p = Path(env_path)
    if not p.exists():
        return values
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        values[key] = val
    return values


def load_credentials(env_path: str | Path | None = ".env") -> PolymarketCredentials:
    """Load Polymarket credentials from environment variables, falling back to .env."""
    file_vals = parse_env_file(env_path) if env_path else {}

    def _get(*names: str, default: str = "") -> str:
        for name in names:
            v = os.environ.get(name)
            if v is not None and v != "":
                return v
            v = file_vals.get(name)
            if v is not None and v != "":
                return v
        return default

    addr = _get("POLY_ADDRESS")
    signer = _get("POLY_SIGNER_ADDRESS") or addr
    maker = _get("POLY_MAKER_ADDRESS") or addr or signer
    sig_type_str = _get("POLY_SIGNATURE_TYPE", default="0")
    try:
        sig_type = int(sig_type_str)
    except ValueError as exc:
        raise ValueError(f"Invalid POLY_SIGNATURE_TYPE: {sig_type_str!r}") from exc

    return PolymarketCredentials(
        api_key=_get("POLY_API_KEY"),
        api_secret=_get("POLY_API_SECRET"),
        api_passphrase=_get("POLY_API_PASSPHRASE", "POLY_PASSPHRASE"),
        address=addr or signer,
        signer_address=signer,
        maker_address=maker,
        signature_type=sig_type,
        private_key=_get("PRIVATE_KEY", "POLY_PRIVATE_KEY"),
        polygon_rpc_url=_get("POLYGON_RPC_URL", default="https://polygon-bor-rpc.publicnode.com"),
        relayer_api_key=_get("RELAYER_API_KEY"),
        relayer_api_key_address=_get("RELAYER_API_KEY_ADDRESS"),
    )
