use crate::lru::LruMap;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;

#[derive(Clone, Debug)]
struct BanRecord {
    ban_until_s: f64,
    strikes: u32,
    last_offense_s: f64,
    total_dropped: u64,
}

/// Exact Rust mirror of Python `RequesterBotFilter` (sliding 60s window, 30 rpm, 0.2% causal conversion, exponential ban).
pub struct RequesterBotFilter {
    max_requests_per_window: usize,
    window_s: f64,
    initial_ban_s: f64,
    backoff_base: f64,
    max_ban_s: f64,
    max_tracked: usize,
    min_trade_conversion: f64,
    strike_reset_s: f64,

    windows: LruMap<String, VecDeque<f64>>,
    bans: LruMap<String, BanRecord>,
    total_reqs: LruMap<String, u64>,
    total_trades: FxHashMap<String, u64>,

    pub requests_checked: u64,
    pub requests_dropped: u64,
    pub bans_triggered: u64,
}

impl RequesterBotFilter {
    pub fn new_default() -> Self {
        let max_ban_s = 259_200.0;
        Self {
            max_requests_per_window: 30,
            window_s: 60.0,
            initial_ban_s: 300.0,
            backoff_base: 2.0,
            max_ban_s,
            max_tracked: 50_000,
            min_trade_conversion: 0.002,
            strike_reset_s: (max_ban_s * 2.0_f64).max(7.0 * 86_400.0),
            windows: LruMap::with_capacity(50_000),
            bans: LruMap::with_capacity(8_192),
            total_reqs: LruMap::with_capacity(50_000),
            total_trades: FxHashMap::default(),
            requests_checked: 0,
            requests_dropped: 0,
            bans_triggered: 0,
        }
    }

    pub fn record_trade(&mut self, requester_id: &str) {
        if requester_id.is_empty() {
            return;
        }
        let key = requester_id.to_string();
        let trades = self.total_trades.entry(key.clone()).or_insert(0);
        *trades += 1;
        let t_val = *trades;
        if self.min_trade_conversion > 0.0 {
            let reqs = self.total_reqs.peek(&key).copied().unwrap_or(1).max(1);
            if (t_val as f64) / (reqs as f64) >= self.min_trade_conversion {
                self.bans.remove(&key);
            }
        }
    }

    pub fn allow(&mut self, requester_id: &str, ts: f64) -> bool {
        if requester_id.is_empty() {
            return true;
        }
        self.requests_checked += 1;
        if let Some(rec) = self.bans.peek(requester_id) {
            if ts < rec.ban_until_s {
                if let Some(r) = self.bans.get_mut_touch(requester_id) {
                    r.total_dropped += 1;
                }
                self.requests_dropped += 1;
                return false;
            }
        }

        let tot_r = if let Some(v) = self.total_reqs.get_mut_touch(requester_id) {
            *v += 1;
            *v
        } else {
            self.total_reqs.insert_touch(requester_id.to_string(), 1);
            if self.total_reqs.len() > self.max_tracked {
                if let Some((evicted_id, _)) = self.total_reqs.pop_oldest() {
                    self.total_trades.remove(&evicted_id);
                }
            }
            1
        };

        if !self.windows.contains_key(requester_id) {
            self.windows
                .insert_touch(requester_id.to_string(), VecDeque::with_capacity(32));
            while self.windows.len() > self.max_tracked {
                self.windows.pop_oldest();
            }
        }
        let dq = self.windows.get_mut_touch(requester_id).unwrap();
        let cutoff = ts - self.window_s;
        if let (Some(&front), Some(&back)) = (dq.front(), dq.back()) {
            if back > ts || front <= cutoff {
                let mut i = 0;
                while i < dq.len() {
                    let t = dq[i];
                    if t > cutoff && t <= ts + 1.0 {
                        i += 1;
                    } else {
                        dq.remove(i);
                    }
                }
            }
        }
        dq.push_back(ts);

        if dq.len() <= self.max_requests_per_window {
            return true;
        }

        if self.min_trade_conversion > 0.0 {
            let trades = self.total_trades.get(requester_id).copied().unwrap_or(0);
            if (trades as f64) / (tot_r.max(1) as f64) >= self.min_trade_conversion {
                return true;
            }
        }

        let (strikes, prev_dropped) = if let Some(ex) = self.bans.peek(requester_id) {
            if ts >= ex.last_offense_s - 60.0 && (ts - ex.last_offense_s) <= self.strike_reset_s {
                (ex.strikes + 1, ex.total_dropped)
            } else {
                (1, ex.total_dropped)
            }
        } else {
            (1, 0)
        };
        let exp_power = (strikes - 1).min(60) as i32;
        let ban_duration = self
            .max_ban_s
            .min(self.initial_ban_s * self.backoff_base.powi(exp_power));
        let rec = BanRecord {
            ban_until_s: ts + ban_duration,
            strikes,
            last_offense_s: ts,
            total_dropped: prev_dropped + 1,
        };
        self.bans.insert_touch(requester_id.to_string(), rec);
        self.evict_bans_if_needed(ts);

        if let Some(dq2) = self.windows.get_mut_touch(requester_id) {
            dq2.clear();
        }
        self.bans_triggered += 1;
        self.requests_dropped += 1;
        false
    }

    fn evict_bans_if_needed(&mut self, now_s: f64) {
        if self.bans.len() <= self.max_tracked {
            return;
        }
        let stale: Vec<String> = self
            .bans
            .iter_oldest_first()
            .filter(|(_, v)| now_s >= v.ban_until_s && (now_s - v.last_offense_s) > self.strike_reset_s)
            .map(|(k, _)| k.clone())
            .collect();
        for k in stale {
            self.bans.remove(&k);
            if self.bans.len() <= self.max_tracked {
                return;
            }
        }
        let expired: Vec<String> = self
            .bans
            .iter_oldest_first()
            .filter(|(_, v)| now_s >= v.ban_until_s)
            .map(|(k, _)| k.clone())
            .collect();
        for k in expired {
            self.bans.remove(&k);
            if self.bans.len() <= self.max_tracked {
                return;
            }
        }
        while self.bans.len() > self.max_tracked {
            self.bans.pop_oldest();
        }
    }
}
