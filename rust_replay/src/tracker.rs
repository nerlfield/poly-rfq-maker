use crate::bridge::{PhysicsBridge, PhysicsResult};
use crate::fixed_point::{
    ceil_div, e6_to_float, float_to_e6, max_shares_e6_for_request, RoundMode, SCALE,
};
use crate::lru::LruMap;
use crate::types::{bounded_book_mid, CatalogEntry, LegBook, RfqRequest, RfqTrade, Settlement};
use indexmap::IndexMap;
use rustc_hash::FxHashMap;
use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Clone, Debug)]
#[cfg_attr(feature = "journal-audit", derive(serde::Deserialize, Serialize))]
pub struct StrategySpec {
    pub key: String,
    pub label: String,
    pub mode: String, // "m7", "naive", "empirical"
    pub cal_id: u8,
    pub corr_shock: f64,
    pub reject_unmodeled_se: bool,
    pub reject_live_toxicity: bool,
    pub max_trailing_jump: f64,
    pub expiry_buffer_ns: i64,
    pub base_edge: f64,
    pub cross_game_base_edge: f64,
    pub same_game_corr_charge: f64,
    pub initial_cash: f64,
    pub max_port_locked: f64,
    pub max_match_risk: f64,
    pub max_leg_risk: f64,
    pub max_single_coll: f64,
    pub max_parlay_coll: Option<i64>, // gross dollars across pending and open, both directions
    pub is_sweep: bool,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "journal-audit", derive(serde::Deserialize, Serialize))]
struct PendingQuote {
    quote_id: String,
    rfq_id: String,
    condition_id: String,
    is_buy: bool,
    leg_ids: Vec<String>,
    match_keys: Vec<String>,
    market_type: String,
    has_se: bool,
    model_tag: String,
    fair_p: f64,
    quote_p: f64,
    shares: f64,
    coll: f64,
    exp_edge: f64,
    created_ts_ns: i64,
    expires_ts_ns: i64,
    confirmation_uncertain: bool,
    l_map: Vec<(String, f64)>,
    m_map: Vec<(String, f64)>,
    explanation: String,
}

#[derive(Clone, Debug, Serialize)]
#[cfg_attr(feature = "journal-audit", derive(serde::Deserialize))]
pub struct FillRecord {
    pub fill_id: String,
    pub quote_id: String,
    pub rfq_id: String,
    pub condition_id: String,
    pub direction: String,
    pub leg_ids: Vec<String>,
    pub match_keys: Vec<String>,
    pub market_type: String,
    pub n_legs: usize,
    pub has_se: bool,
    pub model_tag: String,
    pub fair_p: f64,
    pub quote_p: f64,
    pub trade_p: f64,
    pub winner_curse_gap: f64,
    pub fill_latency_ms: f64,
    pub shares: f64,
    pub coll: f64,
    pub exp_edge: f64,
    pub filled_ts_ns: i64,
    pub l_map: FxHashMap<String, f64>,
    pub m_map: FxHashMap<String, f64>,
    pub settled: bool,
    pub payout_yes: Option<f64>,
    pub settled_ts_ns: Option<i64>,
    pub realized_pnl: f64,
    pub last_mark_yes: f64,
    pub explanation: String,
    // AnalysisDesk fill_details merged inline
    pub submitted_ns: i64,
    pub offered_shares: f64,
    pub trade_shares: f64,
    pub executed_at_ms: i64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TrackerExport {
    pub key: String,
    pub label: String,
    pub is_sweep: bool,
    pub initial_cash: f64,
    pub max_port_locked: f64,
    pub max_match_risk: f64,
    pub max_leg_risk: f64,
    pub base_edge: f64,
    pub cross_game_base_edge: f64,
    pub cash: f64,
    pub realized_pnl: f64,
    pub max_upswing: f64,
    pub max_downswing: f64,
    pub peak_exec_locked: f64,
    pub peak_total_locked: f64,
    pub peak_leg_exp: f64,
    pub peak_match_exp: f64,
    pub peak_corr_locked: f64,
    pub counts: FxHashMap<String, u64>,
    pub rejects: FxHashMap<String, u64>,
    pub risk_actions: FxHashMap<String, u64>,
    pub pending: usize,
    pub outbid_buy: Vec<f64>,
    pub outbid_sell: Vec<f64>,
    pub trades: u64,
    pub raw_settled: u64,
    pub fills: Vec<FillRecord>,
}

fn exposure_maps(
    legs: &[String],
    matches: &[String],
    is_buy: bool,
    collateral: f64,
) -> (Vec<(String, f64)>, Vec<(String, f64)>) {
    let signed = if is_buy { collateral } else { -collateral };
    let mut l_out: Vec<(String, f64)> = Vec::with_capacity(legs.len());
    for lid in legs {
        if !l_out.iter().any(|(k, _)| k == lid) {
            l_out.push((lid.clone(), signed));
        }
    }
    let mut m_out: Vec<(String, f64)> = Vec::with_capacity(matches.len());
    for mk in matches {
        if !m_out.iter().any(|(k, _)| k == mk) {
            m_out.push((mk.clone(), collateral));
        }
    }
    (l_out, m_out)
}

#[inline]
fn update_map(map: &mut FxHashMap<String, f64>, key: &str, delta: f64) {
    if let Some(v) = map.get_mut(key) {
        *v += delta;
        if v.abs() < 1e-9 {
            map.remove(key);
        }
    } else if delta.abs() >= 1e-9 {
        map.insert(key.to_string(), delta);
    }
}

#[cfg_attr(feature = "journal-audit", derive(serde::Deserialize, Serialize))]
pub struct StrategyTracker {
    pub spec: StrategySpec,
    quote_ttl_ns: i64,
    pending_reserve_weight: f64,
    max_trailing_jump: f64,

    pub cash: f64,
    pub realized_pnl: f64,
    cum_realized_peak: f64,
    pub max_downswing: f64,
    pub max_upswing: f64,

    pending: IndexMap<String, PendingQuote>,
    pending_by_rfq: FxHashMap<String, String>,
    pub next_expire_ns: i64,

    all_fills: Vec<FillRecord>,
    open_indices: Vec<usize>,
    exec_locked_cache: f64,
    corr_locked_cache: f64,

    leg_exp: FxHashMap<String, f64>,
    leg_gross: FxHashMap<String, f64>,
    mk_exp: FxHashMap<String, f64>,
    pend_leg: FxHashMap<String, f64>,
    pend_leg_gross: FxHashMap<String, f64>,
    pend_mk: FxHashMap<String, f64>,
    pub pend_coll: f64,

    peak_exec_locked: f64,
    peak_total_locked: f64,
    peak_leg_exp: f64,
    peak_match_exp: f64,
    peak_corr_locked: f64,

    pub c_received: u64,
    pub c_quoted: u64,
    pub c_rejected: u64,
    pub c_expired: u64,
    uncertain_expired: u64,
    pub c_executed: u64,
    pub rejects: FxHashMap<String, u64>,
    pub ra_widened: u64,
    pub ra_skewed: u64,
    pub ra_sized_down: u64,
    pub ra_risk_rejected: u64,

    pub outbid_buy: Vec<f64>,
    pub outbid_sell: Vec<f64>,
    pub trade_count: u64,
    pub raw_settled: u64,

    qseq: u64,
    fseq: u64,
}

#[derive(Clone, Debug)]
pub struct QuoteOutcome {
    pub reason: &'static str,
    pub fair_p: f64,
    pub quote_p: f64,
    pub shares: f64,
    pub corr_bytes: Vec<u8>,
}

impl StrategyTracker {
    pub fn new(spec: StrategySpec) -> Self {
        let init = spec.initial_cash;
        let jump_thr = spec.max_trailing_jump;
        let (quote_ttl_ns, pending_reserve_weight) = match spec.key.as_str() {
            name if name.starts_with("s0-h60-cap") => {
                let p = crate::s0::profile();
                (p.quote_ttl_s * 1_000_000_000, p.pending_reserve_weight)
            }
            "s0-h60" | "s0" | "s1" | "s2" | "s3" | "s4" | "s5" => {
                let p = crate::s0::profile();
                (p.quote_ttl_s * 1_000_000_000, p.pending_reserve_weight)
            }
            _ => (25_000_000_000, 0.15),
        };
        Self {
            spec,
            quote_ttl_ns,
            pending_reserve_weight,
            max_trailing_jump: jump_thr,
            cash: init,
            realized_pnl: 0.0,
            cum_realized_peak: 0.0,
            max_downswing: 0.0,
            max_upswing: 0.0,
            pending: IndexMap::new(),
            pending_by_rfq: FxHashMap::default(),
            next_expire_ns: 0,
            all_fills: Vec::new(),
            open_indices: Vec::new(),
            exec_locked_cache: 0.0,
            corr_locked_cache: 0.0,
            leg_exp: FxHashMap::default(),
            leg_gross: FxHashMap::default(),
            mk_exp: FxHashMap::default(),
            pend_leg: FxHashMap::default(),
            pend_leg_gross: FxHashMap::default(),
            pend_mk: FxHashMap::default(),
            pend_coll: 0.0,
            peak_exec_locked: 0.0,
            peak_total_locked: 0.0,
            peak_leg_exp: 0.0,
            peak_match_exp: 0.0,
            peak_corr_locked: 0.0,
            c_received: 0,
            c_quoted: 0,
            c_rejected: 0,
            c_expired: 0,
            uncertain_expired: 0,
            c_executed: 0,
            rejects: FxHashMap::default(),
            ra_widened: 0,
            ra_skewed: 0,
            ra_sized_down: 0,
            ra_risk_rejected: 0,
            outbid_buy: Vec::new(),
            outbid_sell: Vec::new(),
            trade_count: 0,
            raw_settled: 0,
            qseq: 0,
            fseq: 0,
        }
    }

    #[inline]
    pub fn exec_locked(&self) -> f64 {
        self.exec_locked_cache
    }

    #[inline]
    pub fn corr_locked(&self) -> f64 {
        self.corr_locked_cache
    }

    #[inline]
    pub fn max_mk_exp(&self) -> f64 {
        self.mk_exp.values().copied().fold(0.0_f64, f64::max)
    }

    #[inline]
    pub fn all_fills_len(&self) -> usize {
        self.all_fills.len()
    }

    #[inline]
    fn record_reject(&mut self, reason: &'static str) {
        self.c_rejected += 1;
        if let Some(count) = self.rejects.get_mut(reason) {
            *count += 1;
        } else {
            self.rejects.insert(reason.to_owned(), 1);
        }
    }

    #[inline]
    pub fn record_precheck_reject(&mut self, reason: &'static str, now_ns: i64) {
        if self.next_expire_ns != 0 && now_ns >= self.next_expire_ns {
            self.expire_pending(now_ns);
        }
        self.c_received += 1;
        self.record_reject(reason);
    }

    fn change_exposure_pending(&mut self, l_map: &[(String, f64)], m_map: &[(String, f64)], sign: f64) {
        for (k, v) in l_map {
            update_map(&mut self.pend_leg, k, sign * (*v));
            update_map(&mut self.pend_leg_gross, k, sign * v.abs());
        }
        for (k, v) in m_map {
            update_map(&mut self.pend_mk, k, sign * (*v));
        }
    }

    fn change_exposure_fill(&mut self, l_map: &FxHashMap<String, f64>, m_map: &FxHashMap<String, f64>, sign: f64) {
        for (k, v) in l_map {
            update_map(&mut self.leg_exp, k, sign * (*v));
            update_map(&mut self.leg_gross, k, sign * v.abs());
        }
        for (k, v) in m_map {
            update_map(&mut self.mk_exp, k, sign * (*v));
        }
    }

    fn remove_pending(&mut self, qid: &str) -> Option<PendingQuote> {
        let pq = self.pending.shift_remove(qid)?;
        self.pend_coll = (self.pend_coll - pq.coll).max(0.0);
        self.change_exposure_pending(&pq.l_map, &pq.m_map, -1.0);
        if self.pending_by_rfq.get(&pq.rfq_id).map(|s| s.as_str()) == Some(qid) {
            self.pending_by_rfq.remove(&pq.rfq_id);
        }
        self.next_expire_ns = self
            .pending
            .get_index(0)
            .map_or(0, |(_, first)| first.expires_ts_ns);
        Some(pq)
    }

    pub fn mark_confirmation_gap(&mut self, now_ns: i64) {
        self.expire_pending(now_ns);
        for pq in self.pending.values_mut() {
            if pq.created_ts_ns <= now_ns {
                pq.confirmation_uncertain = true;
            }
        }
    }

    pub fn expire_pending(&mut self, now_ns: i64) {
        if self.pending.is_empty() || (self.next_expire_ns != 0 && now_ns < self.next_expire_ns) {
            return;
        }
        while let Some((qid, pq)) = self.pending.get_index(0) {
            if pq.expires_ts_ns > now_ns {
                self.next_expire_ns = pq.expires_ts_ns;
                return;
            }
            if pq.confirmation_uncertain {
                self.uncertain_expired += 1;
            }
            let qid_owned = qid.clone();
            self.remove_pending(&qid_owned);
            self.c_expired += 1;
        }
        self.next_expire_ns = 0;
    }

    fn update_peaks(&mut self) {
        let el = self.exec_locked_cache;
        let tl = el + self.pend_coll;
        let pl = self.leg_gross.values().copied().fold(0.0_f64, f64::max);
        let pm = self
            .mk_exp
            .values()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let cl = self.corr_locked_cache;
        if el > self.peak_exec_locked {
            self.peak_exec_locked = el;
        }
        if tl > self.peak_total_locked {
            self.peak_total_locked = tl;
        }
        if pl > self.peak_leg_exp {
            self.peak_leg_exp = pl;
        }
        if pm > self.peak_match_exp {
            self.peak_match_exp = pm;
        }
        if cl > self.peak_corr_locked {
            self.peak_corr_locked = cl;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_rfq(
        &mut self,
        req: &RfqRequest,
        metas: &[&CatalogEntry],
        probs: &[f64],
        spreads: &[f64],
        jumps: &[f64],
        has_se_raw: bool,
        ind_prob: f64,
        precomputed: Option<&PhysicsResult>,
        bridge: &mut PhysicsBridge,
        match_legs: &FxHashMap<String, Vec<String>>,
        books: &LruMap<String, LegBook>,
        now_ns: i64,
        want_corr: bool,
    ) -> (QuoteOutcome, Option<PhysicsResult>) {
        if self.next_expire_ns != 0 && now_ns >= self.next_expire_ns {
            self.expire_pending(now_ns);
        }
        self.c_received += 1;

        if req.rfq_id.is_empty()
            || self.pending_by_rfq.contains_key(&req.rfq_id)
            || req.leg_position_ids.is_empty()
            || req.leg_position_ids.len() != metas.len()
            || !req.is_yes_side
        {
            self.record_reject("INVALID_OR_DUPLICATE_RFQ");
            return (
                QuoteOutcome {
                    reason: "INVALID_OR_DUPLICATE_RFQ",
                    fair_p: 0.0,
                    quote_p: 0.0,
                    shares: 0.0,
                    corr_bytes: Vec::new(),
                },
                None,
            );
        }

        if self.spec.reject_live_toxicity {
            let now_ms = now_ns / 1_000_000;
            let ttl_ms = self.quote_ttl_ns / 1_000_000;
            if metas.iter().any(|m| {
                m.is_live
                    || (m.category == "sports"
                        && (m.end_ts_ms <= 0 || now_ms + ttl_ms >= m.end_ts_ms))
            }) {
                self.record_reject("LIVE_IN_PLAY_TOXICITY");
                return (
                    QuoteOutcome {
                        reason: "LIVE_IN_PLAY_TOXICITY",
                        fair_p: 0.0,
                        quote_p: 0.0,
                        shares: 0.0,
                        corr_bytes: Vec::new(),
                    },
                    None,
                );
            }
            if self.spec.expiry_buffer_ns > 0 && metas.iter().any(|m| {
                m.category == "sports"
                    && now_ns + self.quote_ttl_ns + self.spec.expiry_buffer_ns
                        > m.end_ts_ms.saturating_mul(1_000_000)
            }) {
                self.record_reject("PRE_KICKOFF_CUTOFF");
                return (QuoteOutcome {
                    reason: "PRE_KICKOFF_CUTOFF",
                    fair_p: 0.0,
                    quote_p: 0.0,
                    shares: 0.0,
                    corr_bytes: Vec::new(),
                }, None);
            }
            if self.max_trailing_jump > 0.0 && req.jump_history_complete == Some(false) {
                self.record_reject("INCOMPLETE_JUMP_HISTORY");
                return (QuoteOutcome {
                    reason: "INCOMPLETE_JUMP_HISTORY", fair_p: 0.0, quote_p: 0.0,
                    shares: 0.0, corr_bytes: Vec::new(),
                }, None);
            }
            let max_j = req.observed_jump_3m.unwrap_or_else(|| jumps.iter().copied().fold(0.0_f64, f64::max));
            if self.max_trailing_jump > 0.0 && max_j >= self.max_trailing_jump - 1e-12 {
                self.record_reject("FAST_JUMP_TOXICITY");
                return (
                    QuoteOutcome {
                        reason: "FAST_JUMP_TOXICITY",
                        fair_p: 0.0,
                        quote_p: 0.0,
                        shares: 0.0,
                        corr_bytes: Vec::new(),
                    },
                    None,
                );
            }
        }

        // Compute or reuse physics
        let phys: PhysicsResult = if self.spec.mode == "naive" {
            let se_flag = if precomputed.is_some() {
                has_se_raw
            } else {
                // Exact mirror of price_combo_m7(..., mode="naive"): len({pl.match_key}) < k
                let mut same_mk = false;
                for i in 0..metas.len() {
                    for j in (i + 1)..metas.len() {
                        if metas[i].match_key == metas[j].match_key {
                            same_mk = true;
                            break;
                        }
                    }
                    if same_mk {
                        break;
                    }
                }
                same_mk
            };
            PhysicsResult {
                fair_prob: ind_prob,
                independent_prob: ind_prob,
                max_abs_rho: 0.0,
                has_contradiction: false,
                has_unmodeled_se: false,
                has_same_game: se_flag,
                model_tag: "naive".to_string(),
                diagnostics: None,
                corr_bytes: Vec::new(),
            }
        } else if !has_se_raw {
            // 100% independent cross-game combo: zero Python call needed!
            let corr_bytes = if want_corr {
                let m = probs.len();
                let mut buf = vec![0u8; m * m * 8];
                for i in 0..m {
                    let off = (i * m + i) * 8;
                    buf[off..off + 8].copy_from_slice(&1.0_f64.to_le_bytes());
                }
                buf
            } else {
                Vec::new()
            };
            PhysicsResult {
                fair_prob: ind_prob,
                independent_prob: ind_prob,
                max_abs_rho: 0.0,
                has_contradiction: false,
                has_unmodeled_se: false,
                has_same_game: false,
                model_tag: "indep".to_string(),
                diagnostics: None,
                corr_bytes,
            }
        } else if let Some(pre) = precomputed {
            pre.clone()
        } else {
            // Only soccer match_keys appearing >= 2 times in this combo use Soccer4DCalibrator & leg_books
            let mut soccer_sg_mkeys: Vec<&str> = Vec::new();
            for i in 0..metas.len() {
                if metas[i].sport != "soccer" {
                    continue;
                }
                let mk = metas[i].match_key.as_str();
                if soccer_sg_mkeys.contains(&mk) {
                    continue;
                }
                if metas[(i + 1)..].iter().any(|m| m.match_key.as_str() == mk) {
                    soccer_sg_mkeys.push(mk);
                }
            }
            let needs_soccer_books = !soccer_sg_mkeys.is_empty();
            bridge.price_same_game(
                self.spec.cal_id,
                &self.spec.mode,
                self.spec.corr_shock,
                now_ns,
                &req.leg_position_ids,
                probs,
                &soccer_sg_mkeys,
                match_legs,
                books,
                want_corr,
                needs_soccer_books,
            )
        };

        if phys.has_contradiction {
            self.record_reject("CONTRADICTORY_LEGS");
            return (
                QuoteOutcome {
                    reason: "CONTRADICTORY_LEGS",
                    fair_p: 0.0,
                    quote_p: 0.0,
                    shares: 0.0,
                    corr_bytes: Vec::new(),
                },
                Some(phys),
            );
        }
        if self.spec.reject_unmodeled_se && self.spec.mode != "naive" && phys.has_unmodeled_se {
            self.record_reject("UNMODELED_SAME_GAME");
            return (
                QuoteOutcome {
                    reason: "UNMODELED_SAME_GAME",
                    fair_p: phys.fair_prob,
                    quote_p: 0.0,
                    shares: 0.0,
                    corr_bytes: Vec::new(),
                },
                Some(phys),
            );
        }

        let fair_p = phys.fair_prob;
        if fair_p <= 0.005 || fair_p >= 0.90 {
            self.record_reject("OUT_OF_PRICE_BOUNDS");
            return (
                QuoteOutcome {
                    reason: "OUT_OF_PRICE_BOUNDS",
                    fair_p,
                    quote_p: 0.0,
                    shares: 0.0,
                    corr_bytes: Vec::new(),
                },
                Some(phys),
            );
        }

        // 5-term pricing waterfall
        let pw = self.pending_reserve_weight;
        let exec_l = self.exec_locked_cache;
        let tot_l = exec_l + pw * self.pend_coll;
        let util = (tot_l / self.spec.max_port_locked.max(1.0)).max(0.0);
        let sign_dir = if req.is_buy { 1.0 } else { -1.0 };

        let mut same_dir_u = 0.0_f64;
        if !self.leg_exp.is_empty() || !self.pend_leg.is_empty() {
            let inv_leg_risk = 1.0 / self.spec.max_leg_risk;
            for lid in &req.leg_position_ids {
                let le = self.leg_exp.get(lid.as_str()).copied().unwrap_or(0.0);
                let pl = self.pend_leg.get(lid.as_str()).copied().unwrap_or(0.0);
                let v = sign_dir * (le + pw * pl) * inv_leg_risk;
                if v > same_dir_u {
                    same_dir_u = v;
                }
            }
        }

        let adj_base = if phys.has_same_game {
            self.spec.base_edge
        } else {
            self.spec.cross_game_base_edge
        };
        let adj_liq = if !spreads.is_empty() {
            0.25 * (spreads.iter().sum::<f64>() / (spreads.len() as f64))
        } else {
            0.0
        };
        let adj_corr = if phys.has_same_game {
            self.spec.same_game_corr_charge
        } else {
            0.0
        };
        let adj_widen = 0.025 * (util - 0.25).max(0.0);
        let adj_skew = 0.030 * same_dir_u.max(0.0);
        let total_adj = adj_base + adj_liq + adj_corr + adj_widen + adj_skew;

        let (price_e6, unit_cost_e6) = if req.is_buy {
            let p_e6 = float_to_e6((fair_p + total_adj).min(0.909), RoundMode::Ceil);
            (p_e6, SCALE - p_e6)
        } else {
            let p_e6 = float_to_e6((fair_p - total_adj).max(0.01), RoundMode::Floor);
            (p_e6, p_e6)
        };
        let quote_p = e6_to_float(price_e6);
        let edge_per_sh = sign_dir * (quote_p - fair_p);
        if edge_per_sh <= 0.0 {
            self.record_reject("NON_POSITIVE_EDGE");
            return (
                QuoteOutcome {
                    reason: "NON_POSITIVE_EDGE",
                    fair_p,
                    quote_p: 0.0,
                    shares: 0.0,
                    corr_bytes: Vec::new(),
                },
                Some(phys),
            );
        }

        let requested_e6 = if req.requested_value_e6 > 0 {
            max_shares_e6_for_request(req.is_buy, req.is_notional, req.requested_value_e6, price_e6)
        } else {
            0
        };
        if requested_e6 < 5 * SCALE {
            self.record_reject("SIZE_BELOW_MINIMUM");
            return (
                QuoteOutcome {
                    reason: "SIZE_BELOW_MINIMUM",
                    fair_p,
                    quote_p: 0.0,
                    shares: 0.0,
                    corr_bytes: Vec::new(),
                },
                Some(phys),
            );
        }

        // Full pending collateral reservation on hard caps
        let free_cash = self.cash - self.pend_coll;
        let rem_port = self.spec.max_port_locked - exec_l - self.pend_coll;
        let mut rem_leg = f64::INFINITY;
        for lid in &req.leg_position_ids {
            let lg = self.leg_gross.get(lid.as_str()).copied().unwrap_or(0.0);
            let plg = self.pend_leg_gross.get(lid.as_str()).copied().unwrap_or(0.0);
            let r = self.spec.max_leg_risk - lg - plg;
            if r < rem_leg {
                rem_leg = r;
            }
        }
        let mut rem_mk = f64::INFINITY;
        for m in metas {
            let me = self.mk_exp.get(m.match_key.as_str()).copied().unwrap_or(0.0);
            let pme = self.pend_mk.get(m.match_key.as_str()).copied().unwrap_or(0.0);
            let r = self.spec.max_match_risk - me - pme;
            if r < rem_mk {
                rem_mk = r;
            }
        }
        let max_coll = self
            .spec
            .max_single_coll
            .min(free_cash)
            .min(rem_port)
            .min(rem_leg)
            .min(rem_mk)
            .max(0.0);
        let mut budget = float_to_e6(max_coll, RoundMode::Floor);
        if let Some(limit) = self.spec.max_parlay_coll {
            // Journal tickets contain distinct leg IDs. Neither the direction nor
            // the requester changes the gross budget of this unordered parlay.
            let same = |ids: &[String]| {
                ids.len() == req.leg_position_ids.len()
                    && ids.iter().all(|id| req.leg_position_ids.contains(id))
            };
            let reserved: i64 = self.pending.values().filter(|q| same(&q.leg_ids))
                .map(|q| float_to_e6(q.coll, RoundMode::Nearest)).sum();
            let held: i64 = self.open_indices.iter().map(|&i| &self.all_fills[i])
                .filter(|f| same(&f.leg_ids))
                .map(|f| float_to_e6(f.coll, RoundMode::Nearest)).sum();
            budget = budget.min((limit * SCALE - reserved - held).max(0));
        }
        let max_size_e6 =
            (((budget as i128) * (SCALE as i128)) / (unit_cost_e6 as i128)) as i64;
        if max_size_e6 < 5 * SCALE {
            self.ra_risk_rejected += 1;
            self.record_reject("RISK_OR_CAPITAL_LIMIT");
            return (
                QuoteOutcome {
                    reason: "RISK_OR_CAPITAL_LIMIT",
                    fair_p,
                    quote_p: 0.0,
                    shares: 0.0,
                    corr_bytes: Vec::new(),
                },
                Some(phys),
            );
        }

        let size_e6 = requested_e6.min(max_size_e6);
        let q_shares = e6_to_float(size_e6);
        let q_coll = e6_to_float(ceil_div(
            ((size_e6 as i128) * (unit_cost_e6 as i128)) as i64,
            SCALE,
        ));
        let exp_edge = q_shares * edge_per_sh;

        if adj_widen > 0.001 {
            self.ra_widened += 1;
        }
        if adj_skew > 0.001 {
            self.ra_skewed += 1;
        }
        if size_e6 < requested_e6 {
            self.ra_sized_down += 1;
        }

        let mkeys: Vec<String> = metas.iter().map(|m| m.match_key.clone()).collect();
        let sport = metas[0].sport.clone();
        let expl = format!(
            "[{}] ind={:.3} -> fair={:.3} (rho={:.2}) | +base={:.1}c +liq={:.1}c +corr={:.1}c +widen={:.1}c +skew={:.1}c -> quote={:.3} ({:.0}sh, edge=${:.2})",
            phys.model_tag,
            phys.independent_prob,
            fair_p,
            phys.max_abs_rho,
            adj_base * 100.0,
            adj_liq * 100.0,
            adj_corr * 100.0,
            adj_widen * 100.0,
            adj_skew * 100.0,
            quote_p,
            q_shares,
            exp_edge
        );

        self.qseq += 1;
        let qid = format!("{}-q-{:06}", self.spec.key, self.qseq);
        let (l_map, m_map) = exposure_maps(&req.leg_position_ids, &mkeys, req.is_buy, q_coll);
        let exp_ts = now_ns + self.quote_ttl_ns;

        let pq = PendingQuote {
            quote_id: qid.clone(),
            rfq_id: req.rfq_id.clone(),
            condition_id: req.condition_id.clone(),
            is_buy: req.is_buy,
            leg_ids: req.leg_position_ids.clone(),
            match_keys: mkeys,
            market_type: sport,
            has_se: phys.has_same_game,
            model_tag: phys.model_tag.clone(),
            fair_p,
            quote_p,
            shares: q_shares,
            coll: q_coll,
            exp_edge,
            created_ts_ns: now_ns,
            expires_ts_ns: exp_ts,
            confirmation_uncertain: false,
            l_map: l_map.clone(),
            m_map: m_map.clone(),
            explanation: expl,
        };

        self.pending.insert(qid.clone(), pq);
        if self.next_expire_ns == 0 || exp_ts < self.next_expire_ns {
            self.next_expire_ns = exp_ts;
        }
        self.pending_by_rfq.insert(req.rfq_id.clone(), qid);
        self.pend_coll += q_coll;
        self.change_exposure_pending(&l_map, &m_map, 1.0);
        self.c_quoted += 1;
        self.update_peaks();

        let corr_bytes = phys.corr_bytes.clone();
        (
            QuoteOutcome {
                reason: "QUOTED",
                fair_p,
                quote_p,
                shares: q_shares,
                corr_bytes,
            },
            Some(phys),
        )
    }

    pub fn on_rfq_trade(&mut self, trade: &RfqTrade, now_ns: i64) -> bool {
        self.trade_count += 1;
        let pre_qid = self.pending_by_rfq.get(&trade.rfq_id).cloned();
        let pre_active = pre_qid
            .as_ref()
            .and_then(|q| self.pending.get(q))
            .map(|pq| (pq.expires_ts_ns > now_ns, pq.quote_p, pq.shares, pq.created_ts_ns));

        if self.next_expire_ns != 0 && now_ns >= self.next_expire_ns {
            self.expire_pending(now_ns);
        }
        let Some(cand_qid) = self.pending_by_rfq.get(&trade.rfq_id).cloned() else {
            return false;
        };
        let pq_ref = self.pending.get(&cand_qid).unwrap();

        // Exact RFQTrade.matches_quote check
        let mut t_legs = trade.leg_position_ids.clone();
        let mut q_legs = pq_ref.leg_ids.clone();
        t_legs.sort();
        q_legs.sort();
        let earliest_ns = pq_ref.created_ts_ns;
        let matches = !pq_ref.rfq_id.is_empty()
            && trade.rfq_id == pq_ref.rfq_id
            && trade.condition_id == pq_ref.condition_id
            && trade.is_buy == pq_ref.is_buy
            && trade.is_yes_side
            && t_legs == q_legs
            && trade.blended_price_e6 > 0
            && trade.blended_price_e6 < SCALE
            && trade.size_e6 > 0
            && trade.recv_ts_ns <= now_ns
            && trade.recv_ts_ns >= earliest_ns
            && (trade.executed_at_ms == 0 || trade.executed_at_ms >= earliest_ns / 1_000_000);
        if !matches {
            return false;
        }

        let latency_ns = now_ns - pq_ref.created_ts_ns;
        let trade_p = e6_to_float(trade.blended_price_e6);
        let fills_price = if pq_ref.is_buy {
            pq_ref.quote_p <= trade_p + 1e-9
        } else {
            pq_ref.quote_p >= trade_p - 1e-9
        };
        let pq = self.remove_pending(&cand_qid).unwrap();
        if !fills_price {
            self.c_expired += 1;
            if let Some((true, q_p, _, _)) = pre_active {
                let gap = (q_p - trade_p).abs();
                if trade.is_buy {
                    self.outbid_buy.push(gap);
                } else {
                    self.outbid_sell.push(gap);
                }
            }
            return false;
        }

        let fill_e6 = float_to_e6(pq.shares, RoundMode::Nearest).min(trade.size_e6);
        let fill_sh = e6_to_float(fill_e6);
        let price_e6 = float_to_e6(pq.quote_p, RoundMode::Nearest);
        let unit_cost_e6 = if pq.is_buy { SCALE - price_e6 } else { price_e6 };
        let fill_coll = e6_to_float(ceil_div(
            ((fill_e6 as i128) * (unit_cost_e6 as i128)) as i64,
            SCALE,
        ));
        let fill_exp = pq.exp_edge * fill_sh / pq.shares;
        let (l_vec, m_vec) = exposure_maps(&pq.leg_ids, &pq.match_keys, pq.is_buy, fill_coll);
        let l_map: FxHashMap<String, f64> = l_vec.into_iter().collect();
        let m_map: FxHashMap<String, f64> = m_vec.into_iter().collect();
        let wc_gap = if pq.is_buy {
            trade_p - pq.fair_p
        } else {
            pq.fair_p - trade_p
        };

        self.fseq += 1;
        let fill = FillRecord {
            fill_id: format!("{}-f-{:06}", self.spec.key, self.fseq),
            quote_id: pq.quote_id,
            rfq_id: trade.rfq_id.clone(),
            condition_id: pq.condition_id,
            direction: if pq.is_buy { "BUY".to_string() } else { "SELL".to_string() },
            n_legs: pq.leg_ids.len(),
            leg_ids: pq.leg_ids,
            match_keys: pq.match_keys,
            market_type: pq.market_type,
            has_se: pq.has_se,
            model_tag: pq.model_tag,
            fair_p: pq.fair_p,
            quote_p: pq.quote_p,
            trade_p,
            winner_curse_gap: wc_gap,
            fill_latency_ms: (latency_ns as f64) / 1e6,
            shares: fill_sh,
            coll: fill_coll,
            exp_edge: fill_exp,
            filled_ts_ns: now_ns,
            l_map: l_map.clone(),
            m_map: m_map.clone(),
            settled: false,
            payout_yes: None,
            settled_ts_ns: None,
            realized_pnl: 0.0,
            last_mark_yes: pq.fair_p,
            explanation: pq.explanation,
            submitted_ns: pq.created_ts_ns,
            offered_shares: pq.shares,
            trade_shares: (trade.size_e6 as f64) / 1e6,
            executed_at_ms: trade.executed_at_ms,
        };

        self.cash -= fill_coll;
        self.exec_locked_cache += fill_coll;
        if fill.has_se {
            self.corr_locked_cache += fill_coll;
        }
        self.change_exposure_fill(&l_map, &m_map, 1.0);
        let f_idx = self.all_fills.len();
        self.all_fills.push(fill);
        self.open_indices.push(f_idx);
        self.c_executed += 1;
        self.update_peaks();
        true
    }

    pub fn on_settlement(
        &mut self,
        st: &Settlement,
        resolved: &FxHashMap<String, f64>,
        now_ns: i64,
    ) {
        if st.recv_ts_ns > now_ns || st.resolved_at_ms.saturating_mul(1_000_000) > now_ns {
            return;
        }
        if self.open_indices.is_empty() {
            return;
        }
        let is_raw_leg = st.condition_id.starts_with("leg:");
        let mut st_legs_sorted = st.leg_position_ids.clone();
        st_legs_sorted.sort();

        let mut keep: Vec<usize> = Vec::with_capacity(self.open_indices.len());
        let open_copy = std::mem::take(&mut self.open_indices);
        for idx in open_copy {
            let f = &self.all_fills[idx];
            if f.filled_ts_ns > now_ns {
                keep.push(idx);
                continue;
            }
            let mut pay_yes: Option<f64> = None;
            if f.condition_id == st.condition_id {
                let mut f_sorted = f.leg_ids.clone();
                f_sorted.sort();
                if st_legs_sorted.is_empty() || st_legs_sorted == f_sorted {
                    pay_yes = Some(st.payout_yes);
                }
            } else if !resolved.is_empty()
                && !f.leg_ids.is_empty()
                && f.leg_ids.iter().all(|lid| resolved.contains_key(lid))
            {
                let mut prod = 1.0_f64;
                for lid in &f.leg_ids {
                    prod *= resolved[lid];
                }
                pay_yes = Some(prod);
            }

            let Some(py) = pay_yes else {
                keep.push(idx);
                continue;
            };
            if !(0.0..=1.0).contains(&py) {
                keep.push(idx);
                continue;
            }

            let is_buy = f.direction == "BUY";
            let payout = (if is_buy { 1.0 - py } else { py }) * f.shares;
            let pnl = payout - f.coll;
            let coll = f.coll;
            let has_se = f.has_se;
            let l_map = f.l_map.clone();
            let m_map = f.m_map.clone();

            self.cash += payout;
            self.exec_locked_cache = (self.exec_locked_cache - coll).max(0.0);
            if has_se {
                self.corr_locked_cache = (self.corr_locked_cache - coll).max(0.0);
            }
            self.realized_pnl += pnl;
            if self.realized_pnl > self.cum_realized_peak {
                self.cum_realized_peak = self.realized_pnl;
            }
            if self.realized_pnl > self.max_upswing {
                self.max_upswing = self.realized_pnl;
            }
            let dd = self.realized_pnl - self.cum_realized_peak;
            if dd < self.max_downswing {
                self.max_downswing = dd;
            }
            self.change_exposure_fill(&l_map, &m_map, -1.0);

            let fm = &mut self.all_fills[idx];
            fm.settled = true;
            fm.payout_yes = Some(py);
            fm.settled_ts_ns = Some(now_ns);
            fm.realized_pnl = pnl;
            if is_raw_leg {
                self.raw_settled += 1;
            }
        }
        self.open_indices = keep;
    }

    pub fn settle_resolved_legs(&mut self, resolved: &FxHashMap<String, f64>, now_ns: i64) {
        if self.open_indices.is_empty() || resolved.is_empty() {
            return;
        }
        let dummy = Settlement {
            condition_id: "__leg_sweep__".to_string(),
            rfq_id: String::new(),
            leg_position_ids: Vec::new(),
            leg_outcomes: Vec::new(),
            payout_yes: 0.0,
            payout_no: 1.0,
            settlement_mode: "leg_sweep".to_string(),
            resolved_at_ms: 0,
            recv_ts_ns: now_ns,
        };
        self.on_settlement(&dummy, resolved, now_ns);
    }

    pub fn update_open_marks(
        &mut self,
        books: &LruMap<String, LegBook>,
        resolved: &FxHashMap<String, f64>,
        catalog: &LruMap<String, CatalogEntry>,
        match_legs: &FxHashMap<String, Vec<String>>,
        bridge: &mut PhysicsBridge,
        now_ns: i64,
    ) {
        for &idx in &self.open_indices {
            let leg_ids = self.all_fills[idx].leg_ids.clone();
            let has_se = self.all_fills[idx].has_se;
            if leg_ids.is_empty() {
                continue;
            }
            let mut known = 1.0_f64;
            let mut unresolved: Vec<String> = Vec::new();
            for lid in &leg_ids {
                if let Some(&out) = resolved.get(lid) {
                    known *= out;
                } else {
                    unresolved.push(lid.clone());
                }
            }
            if known == 0.0 || unresolved.is_empty() {
                self.all_fills[idx].last_mark_yes = known;
                continue;
            }
            if known < self.all_fills[idx].last_mark_yes {
                self.all_fills[idx].last_mark_yes = known;
            }
            let mut probs: Vec<f64> = Vec::with_capacity(unresolved.len());
            for lid in &unresolved {
                let Some(b) = books.peek(lid.as_str()) else {
                    break;
                };
                if now_ns != 0 && b.recv_ts_ns > now_ns {
                    break;
                }
                let Some(mid) = bounded_book_mid(b) else {
                    break;
                };
                probs.push(mid);
            }
            if probs.len() != unresolved.len() {
                continue;
            }
            let mark_opt: Option<f64> = if has_se && self.spec.mode != "naive" && unresolved.len() > 1
            {
                let mut mkeys: Vec<&str> = Vec::with_capacity(unresolved.len());
                let mut all_ok = true;
                for lid in &unresolved {
                    if let Some(m) = catalog.peek(lid.as_str()) {
                        mkeys.push(m.match_key.as_str());
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if !all_ok {
                    continue;
                }
                bridge.mark_open_same_game(
                    self.spec.cal_id,
                    &self.spec.mode,
                    self.spec.corr_shock,
                    now_ns,
                    &unresolved,
                    &probs,
                    &mkeys,
                    match_legs,
                    books,
                )
            } else {
                Some(probs.iter().product())
            };
            if let Some(mark) = mark_opt {
                if (0.0..=1.0).contains(&mark) {
                    self.all_fills[idx].last_mark_yes = known * mark;
                }
            }
        }
    }

    pub fn export(self) -> TrackerExport {
        let mut counts = FxHashMap::default();
        counts.insert("received".to_string(), self.c_received);
        counts.insert("quoted".to_string(), self.c_quoted);
        counts.insert("rejected".to_string(), self.c_rejected);
        counts.insert("expired".to_string(), self.c_expired);
        if self.uncertain_expired > 0 {
            counts.insert("uncertain_expired".to_string(), self.uncertain_expired);
        }
        counts.insert("executed".to_string(), self.c_executed);

        let rejects = self.rejects;

        let mut risk_actions = FxHashMap::default();
        risk_actions.insert("widened".to_string(), self.ra_widened);
        risk_actions.insert("skewed".to_string(), self.ra_skewed);
        risk_actions.insert("sized_down".to_string(), self.ra_sized_down);
        risk_actions.insert("risk_rejected".to_string(), self.ra_risk_rejected);

        TrackerExport {
            key: self.spec.key,
            label: self.spec.label,
            is_sweep: self.spec.is_sweep,
            initial_cash: self.spec.initial_cash,
            max_port_locked: self.spec.max_port_locked,
            max_match_risk: self.spec.max_match_risk,
            max_leg_risk: self.spec.max_leg_risk,
            base_edge: self.spec.base_edge,
            cross_game_base_edge: self.spec.cross_game_base_edge,
            cash: self.cash,
            realized_pnl: self.realized_pnl,
            max_upswing: self.max_upswing,
            max_downswing: self.max_downswing,
            peak_exec_locked: self.peak_exec_locked,
            peak_total_locked: self.peak_total_locked,
            peak_leg_exp: self.peak_leg_exp,
            peak_match_exp: self.peak_match_exp,
            peak_corr_locked: self.peak_corr_locked,
            counts,
            rejects,
            risk_actions,
            pending: self.pending.len(),
            outbid_buy: self.outbid_buy,
            outbid_sell: self.outbid_sell,
            trades: self.trade_count,
            raw_settled: self.raw_settled,
            fills: self.all_fills,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct TraceExample {
    pub id: String,
    pub ts_ns: i64,
    pub fair: f64,
    pub quote: f64,
    pub shares: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TracePrefix {
    pub requests: u64,
    pub quotes: u64,
    pub digest: String,
    pub example: Option<TraceExample>,
    pub cut_ns: i64,
}

pub struct Trace {
    cut_ns: i64,
    hasher: Sha256,
    pub exposure: Vec<(i64, f64, f64, f64, f64)>,
    requests: u64,
    quotes: u64,
    example: Option<TraceExample>,
}

impl Trace {
    pub fn new(cut_ns: i64) -> Self {
        Self {
            cut_ns,
            hasher: Sha256::new(),
            exposure: Vec::new(),
            requests: 0,
            quotes: 0,
            example: None,
        }
    }

    pub fn observe(&mut self, ts: i64, rid: &str, out: &QuoteOutcome, desk: &StrategyTracker) {
        if self.exposure.is_empty() || ts >= self.exposure.last().unwrap().0 + 30_000_000_000 {
            self.exposure.push((
                ts,
                desk.exec_locked(),
                desk.exec_locked() + desk.pend_coll,
                desk.max_mk_exp(),
                desk.corr_locked(),
            ));
        }
        if ts > self.cut_ns {
            return;
        }
        self.requests += 1;
        self.hasher.update(rid.as_bytes());
        self.hasher.update(b"|");
        self.hasher.update(out.reason.as_bytes());
        self.hasher.update(b"\n");
        // Include pre-quote fair values even when price bounds or risk reject.
        if desk.spec.expiry_buffer_ns > 0 && out.reason != "QUOTED" {
            self.hasher.update(out.fair_p.to_bits().to_le_bytes());
        }
        if out.reason == "QUOTED" {
            self.quotes += 1;
            self.hasher.update(ts.to_le_bytes());
            self.hasher.update(out.fair_p.to_bits().to_le_bytes());
            self.hasher.update(out.quote_p.to_bits().to_le_bytes());
            self.hasher.update(out.shares.to_bits().to_le_bytes());
            self.hasher.update(desk.cash.to_bits().to_le_bytes());
            self.hasher.update(desk.exec_locked().to_bits().to_le_bytes());
            self.hasher.update(desk.pend_coll.to_bits().to_le_bytes());
            self.hasher.update((desk.all_fills_len() as u64).to_le_bytes());
            self.hasher.update(&out.corr_bytes);
            self.example = Some(TraceExample {
                id: rid.chars().take(12).collect(),
                ts_ns: ts,
                fair: out.fair_p,
                quote: out.quote_p,
                shares: out.shares,
            });
        }
    }

    pub fn into_prefix(self) -> TracePrefix {
        TracePrefix {
            requests: self.requests,
            quotes: self.quotes,
            digest: hex::encode(self.hasher.finalize()),
            example: self.example,
            cut_ns: self.cut_ns,
        }
    }
}

pub fn build_all_specs(include_sweeps: bool, primary_only: bool, worker_group: &str) -> Vec<StrategySpec> {
    let base = |key: &str, label: &str| StrategySpec {
        key: key.to_string(),
        label: label.to_string(),
        mode: "m7".to_string(),
        cal_id: 0,
        expiry_buffer_ns: 0,
        corr_shock: 0.0,
        reject_unmodeled_se: true,
        reject_live_toxicity: true,
        max_trailing_jump: 0.0,
        base_edge: 0.015,
        cross_game_base_edge: 0.0075,
        same_game_corr_charge: 0.012,
        initial_cash: 50_000.0,
        max_port_locked: 50_000.0,
        max_match_risk: 3_000.0,
        max_leg_risk: 1_500.0,
        max_single_coll: 500.0,
        max_parlay_coll: None,
        is_sweep: false,
    };

    let m7 = base("m7", "M7");
    if primary_only {
        return vec![m7];
    }
    let mut specs = if worker_group == "b" {
        vec![
            StrategySpec {
                cal_id: 1,
                reject_live_toxicity: false,
                ..base("no_live", "M7, no live guard")
            },
            StrategySpec {
                mode: "naive".to_string(),
                reject_unmodeled_se: false,
                reject_live_toxicity: false,
                ..base("naive_unguarded", "Naive, no guards")
            },
            StrategySpec {
                cal_id: 5,
                max_trailing_jump: 0.04,
                ..base("with_jump", "M7, with 4¢ jump")
            },
        ]
    } else {
        let mut s = vec![
            m7,
            StrategySpec {
                mode: "naive".to_string(),
                reject_unmodeled_se: false,
                ..base("naive", "Naive")
            },
        ];
        if worker_group != "a" {
            s.push(StrategySpec {
                mode: "naive".to_string(),
                reject_unmodeled_se: false,
                reject_live_toxicity: false,
                ..base("naive_unguarded", "Naive, no guards")
            });
            s.push(StrategySpec {
                cal_id: 1,
                reject_live_toxicity: false,
                ..base("no_live", "M7, no live guard")
            });
            s.push(StrategySpec {
                cal_id: 5,
                max_trailing_jump: 0.04,
                ..base("with_jump", "M7, with 4¢ jump")
            });
        }
        s.extend([
            StrategySpec {
                cal_id: 0,
                reject_unmodeled_se: false,
                ..base("no_model_guard", "M7, allow unmodeled")
            },
            StrategySpec {
                mode: "empirical".to_string(),
                cal_id: 4,
                ..base("empirical", "Empirical copula")
            },
            StrategySpec {
                cal_id: 0,
                corr_shock: -0.15,
                ..base("shock_low", "M7, ρ −0.15")
            },
            StrategySpec {
                cal_id: 0,
                corr_shock: 0.15,
                ..base("shock_high", "M7, ρ +0.15")
            },
        ]);
        s
    };

    if include_sweeps && worker_group != "b" {
        let edge_sweeps = [
            ("base_050", "0.50¢", 0.005, 0.005),
            ("base_075", "0.75¢", 0.0075, 0.0075),
            ("base_100", "1.00¢", 0.010, 0.010),
            ("base_150", "1.50¢ Flat", 0.015, 0.015),
            ("base_200", "2.00¢", 0.020, 0.020),
        ];
        for (k, lbl, be, cbe) in edge_sweeps {
            specs.push(StrategySpec {
                base_edge: be,
                cross_game_base_edge: cbe,
                is_sweep: true,
                ..base(k, lbl)
            });
        }
        for (prefix, be, cbe) in [("cap_flat", 0.015, 0.015), ("cap_asym", 0.015, 0.0075)] {
            for b in [10_000.0_f64, 25_000.0, 100_000.0, 250_000.0, 500_000.0] {
                let k = format!("{}_{}", prefix, b as i64);
                let lbl = format!("${}k", (b as i64) / 1000);
                specs.push(StrategySpec {
                    base_edge: be,
                    cross_game_base_edge: cbe,
                    initial_cash: b,
                    max_port_locked: 1.0 * b,
                    max_match_risk: 0.06 * b,
                    max_leg_risk: 0.03 * b,
                    max_single_coll: 0.01 * b,
                    is_sweep: true,
                    ..base(&k, &lbl)
                });
            }
        }
    }
    specs
}
