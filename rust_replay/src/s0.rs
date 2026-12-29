//! Same versioned S0 settings as the journal paper desk. Rebuild after a spec change.
use crate::tracker::StrategySpec;
use serde::Deserialize;
use std::sync::OnceLock;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    version: String,
    mode: String,
    execution: String,
    enforce_deadline: bool,
    reject_live_toxicity: bool,
    reject_unmodeled_se: bool,
    base_edge: f64,
    cross_game_base_edge: f64,
    same_game_corr_charge: f64,
    pub quote_ttl_s: i64,
    expiry_buffer_s: i64,
    jump_window_s: i64,
    max_trailing_jump: f64,
    max_leg_spread: f64,
    min_shares: i64,
    pub pending_reserve_weight: f64,
    initial_cash: f64,
    max_port_locked: f64,
    max_match_risk: f64,
    max_leg_risk: f64,
    max_single_coll: f64,
}

pub fn profile() -> &'static Profile {
    static SETTINGS: OnceLock<Profile> = OnceLock::new();
    SETTINGS.get_or_init(|| {
        let p: Profile = serde_json::from_str(include_str!("../../config/s0-v1.json")).expect("invalid S0 profile");
        assert!(p.version == "s0-v1" && p.mode == "m7" && p.execution == "price-match"
            && !p.enforce_deadline && p.reject_live_toxicity && p.reject_unmodeled_se);
        assert!(p.quote_ttl_s == 25 && p.expiry_buffer_s > 0 && p.jump_window_s == 180
            && p.max_leg_spread == 0.25 && p.min_shares == 5);
        assert!(p.initial_cash >= p.max_port_locked && p.max_port_locked >= p.max_match_risk
            && p.max_match_risk >= p.max_leg_risk && p.max_leg_risk >= p.max_single_coll && p.max_single_coll > 0.0);
        assert!([p.base_edge, p.cross_game_base_edge, p.same_game_corr_charge, p.max_trailing_jump,
            p.pending_reserve_weight].iter().all(|&x| x > 0.0 && x < 1.0));
        p
    })
}

impl Profile {
    pub fn configure(&self, spec: &mut StrategySpec) {
        spec.max_trailing_jump = self.max_trailing_jump;
        spec.expiry_buffer_ns = self.expiry_buffer_s.checked_mul(1_000_000_000).unwrap();
        spec.base_edge = self.base_edge;
        spec.cross_game_base_edge = self.cross_game_base_edge;
        spec.same_game_corr_charge = self.same_game_corr_charge;
        spec.max_single_coll = self.max_single_coll;
        spec.max_match_risk = self.max_match_risk;
        spec.max_leg_risk = self.max_leg_risk;
        spec.max_port_locked = self.max_port_locked;
        spec.initial_cash = self.initial_cash;
        spec.reject_unmodeled_se = self.reject_unmodeled_se;
        spec.reject_live_toxicity = self.reject_live_toxicity;
    }
}
