use crate::lru::LruMap;
use std::collections::VecDeque;

const MAX_TICKS: usize = 2048;
const MAX_EXTREMA: usize = 4096;

/// Exact Rust mirror of Python `_JumpWindow` (suffix extrema + bounded raw tick buffer).
pub struct JumpWindow {
    ticks: VecDeque<(i64, f64)>,
    lows: VecDeque<(i64, f64)>,
    highs: VecDeque<(i64, f64)>,
    overflow_ns: i64,
}

impl JumpWindow {
    pub fn new() -> Self {
        Self {
            ticks: VecDeque::with_capacity(64),
            lows: VecDeque::new(),
            highs: VecDeque::new(),
            overflow_ns: 0,
        }
    }

    pub fn add(&mut self, ts_ns: i64, price: f64, horizon_ns: i64) {
        let latest = match self.ticks.back() {
            Some(&(last_ts, _)) => ts_ns.max(last_ts),
            None => ts_ns,
        };
        let cutoff = latest - horizon_ns;
        if ts_ns < cutoff {
            return;
        }
        while let Some(&(t, _)) = self.ticks.front() {
            if t < cutoff {
                self.ticks.pop_front();
            } else {
                break;
            }
        }
        while let Some(&(t, _)) = self.lows.front() {
            if t < cutoff {
                self.lows.pop_front();
            } else {
                break;
            }
        }
        while let Some(&(t, _)) = self.highs.front() {
            if t < cutoff {
                self.highs.pop_front();
            } else {
                break;
            }
        }

        if self.ticks.len() == MAX_TICKS {
            if ts_ns < self.ticks[0].0 {
                self.overflow_ns = self.overflow_ns.max(ts_ns);
                return;
            }
            let old = self.ticks.pop_front().unwrap();
            // lows (sign = +1): pop while back.1 >= old.1
            while let Some(&(_, p)) = self.lows.back() {
                if p >= old.1 {
                    self.lows.pop_back();
                } else {
                    break;
                }
            }
            if self.lows.len() == MAX_EXTREMA {
                self.overflow_ns = self.overflow_ns.max(self.lows[0].0);
                self.lows.pop_front();
            }
            self.lows.push_back(old);

            // highs (sign = -1): pop while back.1 <= old.1
            while let Some(&(_, p)) = self.highs.back() {
                if p <= old.1 {
                    self.highs.pop_back();
                } else {
                    break;
                }
            }
            if self.highs.len() == MAX_EXTREMA {
                self.overflow_ns = self.overflow_ns.max(self.highs[0].0);
                self.highs.pop_front();
            }
            self.highs.push_back(old);
        }

        if ts_ns < latest {
            // insort_right by ts_ns
            let mut pos = self.ticks.len();
            while pos > 0 && self.ticks[pos - 1].0 > ts_ns {
                pos -= 1;
            }
            self.ticks.insert(pos, (ts_ns, price));
        } else {
            self.ticks.push_back((ts_ns, price));
        }
    }

    pub fn range_abs(&self, cutoff_ns: i64, now_ns: i64) -> f64 {
        if self.overflow_ns != 0 && cutoff_ns <= self.overflow_ns && self.overflow_ns <= now_ns {
            return 1.0;
        }
        let mut lo = 2.0_f64;
        let mut hi = -1.0_f64;
        for &(ts, p) in &self.ticks {
            if cutoff_ns <= ts && ts <= now_ns {
                if p < lo {
                    lo = p;
                }
                if p > hi {
                    hi = p;
                }
            }
        }
        for &(ts, p) in &self.lows {
            if cutoff_ns <= ts && ts <= now_ns {
                if p < lo {
                    lo = p;
                }
                if p > hi {
                    hi = p;
                }
                break;
            }
        }
        for &(ts, p) in &self.highs {
            if cutoff_ns <= ts && ts <= now_ns {
                if p < lo {
                    lo = p;
                }
                if p > hi {
                    hi = p;
                }
                break;
            }
        }
        if hi >= 0.0 {
            ((hi - lo) * 1e12).round() / 1e12
        } else {
            0.0
        }
    }
}

pub struct ReplayJumpTracker {
    eps: f64,
    max_legs: usize,
    horizon_ns: i64,
    windows: LruMap<String, JumpWindow>,
}

impl ReplayJumpTracker {
    pub fn new(eps: f64, trailing_jump_window_s: f64, max_legs: usize) -> Self {
        let horizon_ns = (trailing_jump_window_s.max(180.0) as i64) * 1_000_000_000;
        Self {
            eps,
            max_legs,
            horizon_ns,
            windows: LruMap::with_capacity(max_legs),
        }
    }

    pub fn invalidate(&mut self, pid: &str) {
        self.windows.remove(pid);
    }

    pub fn update(&mut self, pid: &str, prob: f64, ts_ns: i64) {
        if !prob.is_finite() || prob <= 0.0 || prob >= 1.0 || ts_ns <= 0 {
            return;
        }
        let p_clip = prob.max(self.eps).min(1.0 - self.eps);
        if !self.windows.contains_key(pid) {
            if self.windows.len() >= self.max_legs {
                self.windows.pop_oldest();
            }
            self.windows.insert_touch(pid.to_string(), JumpWindow::new());
        }
        if let Some(w) = self.windows.get_mut_touch(pid) {
            w.add(ts_ns, p_clip, self.horizon_ns);
        }
    }

    pub fn recent_range_abs(&self, pid: &str, now_ns: i64, window_ns: i64) -> f64 {
        match self.windows.peek(pid) {
            Some(w) => w.range_abs(now_ns - window_ns, now_ns),
            None => 0.0,
        }
    }
}
