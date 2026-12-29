use crate::lru::LruMap;
use crate::types::{LegBook, RawLegMeta};
use base64::Engine;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

#[derive(Clone, Debug)]
pub struct PhysicsResult {
    pub fair_prob: f64,
    pub independent_prob: f64,
    pub max_abs_rho: f64,
    pub has_contradiction: bool,
    pub has_unmodeled_se: bool,
    pub has_same_game: bool,
    pub model_tag: String,
    pub diagnostics: Option<Value>,
    pub corr_bytes: Vec<u8>,
}

#[derive(Deserialize)]
struct MetaResp {
    mk: String,
    sport: String,
}

#[derive(Deserialize)]
struct PriceResp {
    fair_p: f64,
    fair_bits: u64,
    ind_p: f64,
    rho: f64,
    contra: bool,
    unmod: bool,
    has_se: bool,
    tags: String,
    diagnostics: Option<Value>,
    #[serde(default)]
    corr_b64: String,
}

#[derive(Deserialize)]
struct MarkResp {
    mark: Option<f64>,
    bits: Option<u64>,
}

/// Cache key for exact same-game physics memoization once a 120s soccer calibration bucket is frozen.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PhysCacheKey {
    cal_id: u8,
    mode_emp: bool,
    shock_bits: u64,
    bucket_120s: i64,
    want_corr: bool,
    legs_and_probs: Vec<(String, u64)>,
}

pub struct PhysicsBridge {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    line_buf: String,
    /// Tracks last book version synced to Python (`0` means deleted/missing in Python).
    py_book_ver: FxHashMap<String, u64>,
    pending_evict_meta: Vec<String>,
    /// Tracks which `(cal_id, match_key, bucket_120s)` have already been calibrated in Python
    /// (once calibrated, Python's `Soccer4DCalibrator` returns the frozen model for that bucket!).
    calibrated_buckets: FxHashSet<(u8, String, i64)>,
    phys_cache: FxHashMap<PhysCacheKey, PhysicsResult>,
    pub study: bool,
    pub meta_calls: u64,
    pub price_calls: u64,
    pub price_cache_hits: u64,
}

impl PhysicsBridge {
    pub fn spawn(python_bin: &Path, bridge_script: &Path) -> Self {
        let mut child = Command::new(python_bin)
            .arg("-u")
            .arg(bridge_script)
            .env("PYTHONHASHSEED", "0")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn physics_bridge.py");
        let stdin = BufWriter::new(child.stdin.take().unwrap());
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
            line_buf: String::with_capacity(4096),
            py_book_ver: FxHashMap::default(),
            pending_evict_meta: Vec::new(),
            calibrated_buckets: FxHashSet::default(),
            phys_cache: FxHashMap::default(),
            study: false,
            meta_calls: 0,
            price_calls: 0,
            price_cache_hits: 0,
        }
    }

    /// H60 receives a self-contained ticket, never a continuously updated catalog.
    #[cfg(feature = "journal-audit")]
    pub fn ticket(&mut self, legs: &[&RawLegMeta]) -> Vec<(String, String)> {
        self.py_book_ver.clear();
        self.phys_cache.clear();
        self.calibrated_buckets.clear();
        let raw = self.rpc_line(&json!({"op": "ticket", "legs": legs}));
        serde_json::from_str(raw).expect("invalid ticket match keys")
    }

    pub fn invalidate_books(&mut self, pids: Option<&[String]>) {
        // Force a fresh price RPC even for identical leg probabilities and bucket.
        self.phys_cache.clear();
        self.calibrated_buckets.clear();
        if let Some(ids) = pids {
            for pid in ids {
                self.py_book_ver.remove(pid.as_str());
            }
        } else {
            self.py_book_ver.clear();
        }
        assert_eq!(self.rpc_line(&json!({"op": "gap", "pids": pids})), "{}");
    }

    pub fn queue_evict_meta(&mut self, pid: String) {
        self.pending_evict_meta.push(pid);
    }

    fn rpc_line(&mut self, req: &Value) -> &str {
        serde_json::to_writer(&mut self.stdin, req).expect("write rpc json");
        self.stdin.write_all(b"\n").expect("write newline");
        self.stdin.flush().expect("flush rpc");
        self.line_buf.clear();
        let n = self.stdout.read_line(&mut self.line_buf).expect("read rpc");
        assert!(n > 0, "physics_bridge.py closed stdout unexpectedly");
        self.line_buf.trim_end()
    }

    pub fn upsert_meta(&mut self, meta: &RawLegMeta, existed: bool) -> (String, String) {
        self.meta_calls += 1;
        if existed {
            self.phys_cache.clear();
        }
        let evict = std::mem::take(&mut self.pending_evict_meta);
        let req = json!({
            "op": "meta",
            "evict_meta": evict,
            "leg": {
                "pid": meta.leg_position_id,
                "cid": meta.leg_condition_id,
                "side": meta.outcome_side,
                "ev": meta.event_id,
                "nr": meta.neg_risk_market_id,
                "cat": meta.category,
                "sub": meta.subtype,
                "ent": meta.entity,
                "sgn": meta.direction_sign,
                "line": meta.line_value,
                "slug": meta.slug,
                "title": meta.title,
                "tags": meta.tags,
                "stat": meta.combo_status,
                "end_ms": meta.end_ts_ms,
                "live": meta.is_live,
                "half": meta.half_split_prob,
            }
        });
        let raw = self.rpc_line(&req);
        let resp: MetaResp = serde_json::from_str(raw).expect("parse MetaResp");
        (resp.mk, resp.sport)
    }

    fn collect_changed_books(
        &mut self,
        match_keys: &[&str],
        match_legs: &FxHashMap<String, Vec<String>>,
        books: &LruMap<String, LegBook>,
    ) -> Vec<Value> {
        let mut updates: Vec<Value> = Vec::new();
        let mut seen: FxHashSet<&str> = FxHashSet::default();
        for &mk in match_keys {
            if let Some(pids) = match_legs.get(mk) {
                for pid in pids {
                    if !seen.insert(pid.as_str()) {
                        continue;
                    }
                    let cur_ver = books.peek(pid.as_str()).map_or(0, |b| b.ver);
                    let prev_ver = self.py_book_ver.get(pid.as_str()).copied().unwrap_or(0);
                    if cur_ver != prev_ver {
                        if let Some(b) = books.peek(pid.as_str()) {
                            updates.push(json!([
                                b.leg_position_id,
                                b.best_bid,
                                b.best_ask,
                                b.vwap_mid_100,
                                b.vwap_mid_250,
                                b.microprice,
                                b.bid_depth_100,
                                b.ask_depth_100,
                                b.recv_ts_ns,
                                b.ws_verified_ns
                            ]));
                        } else {
                            updates.push(json!([pid, null, null, null, null, null, 0.0, 0.0, -1]));
                        }
                        self.py_book_ver.insert(pid.clone(), cur_ver);
                    }
                }
            }
        }
        updates
    }

    pub fn price_same_game(
        &mut self,
        cal_id: u8,
        mode: &str,
        shock: f64,
        now_ns: i64,
        leg_ids: &[String],
        probs: &[f64],
        match_keys: &[&str],
        match_legs: &FxHashMap<String, Vec<String>>,
        books: &LruMap<String, LegBook>,
        want_corr: bool,
        needs_soccer_books: bool,
    ) -> PhysicsResult {
        let mode_emp = mode == "empirical";
        let use_books = !mode_emp && needs_soccer_books;
        let bucket = now_ns / 120_000_000_000;
        // A sibling can move or age out with unchanged ticket legs.
        let dynamic = use_books && (matches!(mode, "s3" | "s4" | "s5")
            || leg_ids.iter().any(|pid| books.peek(pid.as_str()).is_some_and(|b| b.ws_verified_ns.is_some())));
        let all_calibrated = !use_books
            || match_keys
                .iter()
                .all(|&mk| self.calibrated_buckets.contains(&(cal_id, mk.to_string(), bucket)));

        let key = PhysCacheKey {
            cal_id: if use_books { cal_id } else { 0 },
            mode_emp,
            shock_bits: shock.to_bits(),
            bucket_120s: if use_books { bucket } else { 0 },
            want_corr,
            legs_and_probs: leg_ids
                .iter()
                .zip(probs.iter())
                .map(|(l, p)| (l.clone(), p.to_bits()))
                .collect(),
        };

        if !dynamic && all_calibrated {
            if let Some(hit) = self.phys_cache.get(&key) {
                self.price_cache_hits += 1;
                return hit.clone();
            }
        }

        let book_updates = if use_books {
            self.collect_changed_books(match_keys, match_legs, books)
        } else {
            Vec::new()
        };
        let evict = std::mem::take(&mut self.pending_evict_meta);
        let req = json!({
            "op": "price",
            "evict_meta": evict,
            "cal_id": cal_id,
            "mode": mode,
            "shock": shock,
            "now_ns": now_ns,
            "leg_ids": leg_ids,
            "probs": probs,
            "books": book_updates,
            "want_corr": want_corr,
        });
        self.price_calls += 1;
        let raw = self.rpc_line(&req);
        let resp: PriceResp = serde_json::from_str(raw).expect("parse PriceResp");
        let corr_bytes = if !resp.corr_b64.is_empty() {
            base64::engine::general_purpose::STANDARD
                .decode(&resp.corr_b64)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let out = PhysicsResult {
            // Preserve Python IEEE-754 values in study traces. Legacy control
            // keeps the historical serde_json decimal conversion.
            fair_prob: if self.study { f64::from_bits(resp.fair_bits) } else { resp.fair_p },
            independent_prob: resp.ind_p,
            max_abs_rho: resp.rho,
            has_contradiction: resp.contra,
            has_unmodeled_se: resp.unmod,
            has_same_game: resp.has_se,
            model_tag: resp.tags,
            diagnostics: resp.diagnostics,
            corr_bytes,
        };
        if use_books {
            for &mk in match_keys {
                self.calibrated_buckets.insert((cal_id, mk.to_string(), bucket));
            }
        }
        if self.phys_cache.len() > 200_000 {
            self.phys_cache.clear();
        }
        if !dynamic {
            self.phys_cache.insert(key, out.clone());
        }
        out
    }

    pub fn mark_open_same_game(
        &mut self,
        cal_id: u8,
        mode: &str,
        shock: f64,
        now_ns: i64,
        leg_ids: &[String],
        probs: &[f64],
        match_keys: &[&str],
        match_legs: &FxHashMap<String, Vec<String>>,
        books: &LruMap<String, LegBook>,
    ) -> Option<f64> {
        let book_updates = if mode == "empirical" {
            Vec::new()
        } else {
            self.collect_changed_books(match_keys, match_legs, books)
        };
        let evict = std::mem::take(&mut self.pending_evict_meta);
        let req = json!({
            "op": "mark_open",
            "evict_meta": evict,
            "cal_id": cal_id,
            "mode": mode,
            "shock": shock,
            "now_ns": now_ns,
            "leg_ids": leg_ids,
            "probs": probs,
            "books": book_updates,
        });
        let raw = self.rpc_line(&req);
        let resp: MarkResp = serde_json::from_str(raw).expect("parse MarkResp");
        if self.study { resp.bits.map(f64::from_bits) } else { resp.mark }
    }

    pub fn close(mut self) {
        let _ = serde_json::to_writer(&mut self.stdin, &json!({"op": "quit"}));
        let _ = self.stdin.write_all(b"\n");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}
