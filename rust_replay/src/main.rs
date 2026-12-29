mod bot_filter;
mod bridge;
mod fixed_point;
mod jump_window;
mod lru;
mod parquet_stream;
mod s0;
mod tracker;
mod types;

use crate::bot_filter::RequesterBotFilter;
use crate::bridge::{PhysicsBridge, PhysicsResult};
use crate::jump_window::ReplayJumpTracker;
use crate::lru::LruMap;
use crate::parquet_stream::DeskEventStream;
use crate::tracker::{build_all_specs, QuoteOutcome, StrategyTracker, Trace, TracePrefix, TrackerExport};
use crate::types::{
    bounded_book_mid, mirror_leg_book, precompute_book_entry, BookPrecheck, CatalogEntry,
    DeskEvent, FeedGap, LegBook, Settlement,
};
use clap::Parser;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    data_dir: PathBuf,
    #[arg(long)]
    resolutions_json: Option<PathBuf>,
    #[arg(long)]
    kickoffs_json: Option<PathBuf>,
    #[arg(long)]
    end_ns: i64,
    #[arg(long)]
    python: PathBuf,
    #[arg(long)]
    bridge_script: PathBuf,
    #[arg(long)]
    out_json: PathBuf,
    #[arg(long, default_value_t = false)]
    include_sweeps: bool,
    /// If set, runs ONLY primary M7 up to min(end_ns, cut_ns + 300s) and perturbs all events > cut_ns.
    #[arg(long)]
    tamper_cut_ns: Option<i64>,
    #[arg(long, default_value_t = false)]
    no_bot_filter: bool,
    /// Require H60 observations, even for input with no WS columns.
    #[arg(long, default_value_t = false)]
    require_ws_health: bool,
    /// Optional worker split ("all", "a", "b") to run independent scenario groups across cores.
    #[arg(long, default_value = "all")]
    worker_group: String,
    /// Research only. Select the published control, all six desks, or one desk.
    #[arg(long, value_parser = ["control", "all", "s0", "s1", "s2", "s3", "s4", "s5"])]
    study: Option<String>,
    #[arg(long)]
    observations: Option<PathBuf>,
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    study_shock: f64,
}

#[derive(Deserialize)]
struct ResItem(i64, Settlement);

#[derive(Serialize)]
struct RunOutput {
    start_ns: i64,
    end_ns: i64,
    last_ns: i64,
    raw: FxHashMap<String, u64>,
    changed: FxHashMap<String, u64>,
    check_end_ns: i64,
    prefix: TracePrefix,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    study_prefixes: Vec<TracePrefix>,
    exposure: Vec<(i64, f64, f64, f64, f64)>,
    trackers: Vec<TrackerExport>,
    stats: BridgeStats,
}

#[derive(Serialize)]
struct BridgeStats {
    elapsed_s: f64,
    meta_calls: u64,
    price_calls: u64,
    price_cache_hits: u64,
    bot_dropped: u64,
    bot_bans: u64,
}

#[derive(Default, Deserialize)]
struct KickoffLookup {
    #[serde(default)]
    event_kickoff_ms: FxHashMap<String, i64>,
    #[serde(default)]
    cond_kickoff_ms: FxHashMap<String, i64>,
    #[serde(default)]
    pid_kickoff_ms: FxHashMap<String, i64>,
}

fn load_kickoffs(path: Option<&PathBuf>) -> KickoffLookup {
    let Some(p) = path else {
        return KickoffLookup::default();
    };
    let f = File::open(p).expect("open kickoffs json");
    serde_json::from_reader(BufReader::new(f)).expect("parse kickoffs json")
}

fn load_resolutions(path: Option<&PathBuf>, end_ns: i64) -> Vec<(i64, Settlement)> {
    let Some(p) = path else {
        return Vec::new();
    };
    let f = File::open(p).expect("open resolutions json");
    let items: Vec<ResItem> = serde_json::from_reader(BufReader::new(f)).expect("parse resolutions");
    items
        .into_iter()
        .filter(|r| r.0 <= end_ns)
        .map(|r| (r.0, r.1))
        .collect()
}

#[inline]
fn get_complement_pid(
    catalog: &LruMap<String, CatalogEntry>,
    cond_legs: &FxHashMap<String, Vec<String>>,
    pid: &str,
) -> Option<String> {
    let meta = catalog.peek(pid)?;
    if meta.leg_condition_id.is_empty() {
        return None;
    }
    let lst = cond_legs.get(&meta.leg_condition_id)?;
    if lst.len() != 2 {
        return None;
    }
    let other = if lst[0] == pid {
        &lst[1]
    } else if lst[1] == pid {
        &lst[0]
    } else {
        return None;
    };
    if !other.is_empty() && catalog.contains_key(other.as_str()) {
        Some(other.clone())
    } else {
        None
    }
}

fn store_book(
    pid: String,
    mut book: LegBook,
    books: &mut LruMap<String, LegBook>,
    book_cache: &mut FxHashMap<String, BookPrecheck>,
    jumps: &mut ReplayJumpTracker,
    book_ver_seq: &mut u64,
) {
    *book_ver_seq += 1;
    book.ver = *book_ver_seq;
    let mid = bounded_book_mid(&book);
    let recv_ts = book.recv_ts_ns;
    books.insert_touch(pid.clone(), book);
    book_cache.remove(pid.as_str());
    if books.len() > 250_000 {
        if let Some((ev_pid, _)) = books.pop_oldest() {
            book_cache.remove(ev_pid.as_str());
        }
    }
    if let Some(m) = mid {
        jumps.update(pid.as_str(), m, recv_ts);
    }
}

fn has_same_game_pair(metas: &[&CatalogEntry]) -> bool {
    let n = metas.len();
    for i in 0..n {
        for j in (i + 1)..n {
            if metas[i].match_key == metas[j].match_key
                || (!metas[i].event_id.is_empty() && metas[i].event_id == metas[j].event_id)
            {
                return true;
            }
        }
    }
    false
}

fn main() {
    let t0 = Instant::now();
    let args = Args::parse();
    let tamper_cut = args.tamper_cut_ns;
    let stream_end = match tamper_cut {
        Some(cut) => args.end_ns.min(cut + 300 * 1_000_000_000),
        None => args.end_ns,
    };

    let resolutions = load_resolutions(args.resolutions_json.as_ref(), stream_end);
    let kickoffs = load_kickoffs(args.kickoffs_json.as_ref());
    let mut stream = DeskEventStream::open(&args.data_dir, stream_end, resolutions);
    let Some((first_ts, first_ev)) = stream.next() else {
        panic!("Empty event stream");
    };
    let start_ns = first_ts;
    let cut_ns = tamper_cut.unwrap_or((start_ns + args.end_ns) / 2);

    let is_primary_worker = args.worker_group != "b";
    let study = args.study.as_deref();
    let research = study.is_some() && study != Some("control");
    let specs = if research {
        let labels = ["M7 guarded", "Exact", "Score grid", "Market fit", "Replication", "Hybrid"];
        labels.iter().enumerate().filter_map(|(i, label)| {
            let key = format!("s{i}");
            if study != Some("all") && study != Some(key.as_str()) {
                return None;
            }
            let mut spec = build_all_specs(false, true, "all").remove(0);
            spec.key = key.clone();
            spec.label = label.to_string();
            spec.mode = if i == 0 { "m7".to_string() } else { key };
            spec.cal_id = i as u8;
            spec.corr_shock = args.study_shock;
            s0::profile().configure(&mut spec);
            Some(spec)
        }).collect()
    } else {
        build_all_specs(args.include_sweeps, tamper_cut.is_some() || study.is_some(), &args.worker_group)
    };
    let mut extra_traces: Vec<_> = (1..specs.len()).filter(|_| research)
        .map(|_| Trace::new(cut_ns)).collect();
    let mut observations = args.observations.as_ref()
        .map(|p| BufWriter::new(File::create(p).expect("create observations")));
    let mut trackers: Vec<StrategyTracker> = specs.into_iter().map(StrategyTracker::new).collect();
    let mut trace = Trace::new(cut_ns);
    let mut bridge = PhysicsBridge::spawn(&args.python, &args.bridge_script);

    bridge.study = research;
    let mut bot_filter = if args.no_bot_filter {
        None
    } else {
        Some(RequesterBotFilter::new_default())
    };
    let mut catalog: LruMap<String, CatalogEntry> = LruMap::with_capacity(250_000);
    let mut raw_meta_cache: FxHashMap<String, crate::types::RawLegMeta> = FxHashMap::default();
    let mut match_legs: FxHashMap<String, Vec<String>> = FxHashMap::default();
    let mut cond_legs: FxHashMap<String, Vec<String>> = FxHashMap::default();
    let mut books: LruMap<String, LegBook> = LruMap::with_capacity(250_000);
    let mut book_cache: FxHashMap<String, BookPrecheck> = FxHashMap::default();
    let mut jumps = ReplayJumpTracker::new(1e-4, 180.0, 250_000);
    let mut seen_requests: LruMap<String, ()> = LruMap::with_capacity(50_000);
    let mut seen_trades: LruMap<String, ()> = LruMap::with_capacity(50_000);
    let mut resolved: FxHashMap<String, f64> = FxHashMap::default();

    let mut raw_counts: FxHashMap<String, u64> = FxHashMap::default();
    let mut changed_counts: FxHashMap<String, u64> = FxHashMap::default();

    const LIVE_STALE_NS: i64 = 15_000_000_000;
    const H60_STALE_NS: i64 = 60_000_000_000;
    const JUMP_WINDOW_NS: i64 = 180_000_000_000;

    let mut now: i64 = 0;
    let mut last_ns: i64 = start_ns;
    let mut book_ver_seq: u64 = 0;
    let mut processed_events: u64 = 0;

    let iter_all = std::iter::once((first_ts, first_ev)).chain(stream);
    for (ts_ns, mut event) in iter_all {
        assert!(ts_ns >= now && ts_ns > 0, "Non-monotonic event timestamp");
        now = ts_ns;
        last_ns = ts_ns;
        processed_events += 1;

        if tamper_cut.is_none() {
            *raw_counts.entry(event.kind_name().to_string()).or_insert(0) += 1;
        }
        if let Some(tcut) = tamper_cut {
            if ts_ns > tcut {
                *changed_counts
                    .entry(event.kind_name().to_string())
                    .or_insert(0) += 1;
                match &mut event {
                    DeskEvent::FeedGap(_) => {}
                    DeskEvent::LegBook(b) => {
                        b.best_bid = Some(0.98);
                        b.best_ask = Some(0.99);
                        b.microprice = Some(0.985);
                        b.vwap_mid_100 = Some(0.985);
                        b.vwap_mid_250 = Some(0.985);
                    }
                    DeskEvent::RfqRequest(r) => {
                        r.requested_value_e6 = 1;
                    }
                    DeskEvent::LegMeta(m) => {
                        m.is_live = !m.is_live;
                    }
                    DeskEvent::RfqTrade(t) => {
                        t.blended_price_e6 = 1;
                        t.size_e6 = 1;
                    }
                    DeskEvent::Settlement(s) => {
                        s.leg_outcomes = vec![0.0; s.leg_position_ids.len()];
                        s.payout_yes = 0.0;
                        s.payout_no = 1.0;
                    }
                }
            }
        }

        match event {
            DeskEvent::FeedGap(gap) => {
                if matches!(gap, FeedGap::Rfq | FeedGap::Session) {
                    for tracker in &mut trackers {
                        tracker.mark_confirmation_gap(now);
                    }
                }
                match gap {
                    FeedGap::Rfq => {}
                    FeedGap::Session => {
                        books = LruMap::with_capacity(250_000);
                        book_cache.clear();
                        jumps = ReplayJumpTracker::new(1e-4, 180.0, 250_000);
                        bridge.invalidate_books(None);
                    }
                    FeedGap::Book(pids) => {
                        for pid in &pids {
                            books.remove(pid.as_str());
                            book_cache.remove(pid.as_str());
                            jumps.invalidate(pid);
                        }
                        bridge.invalidate_books(Some(&pids));
                    }
                }
            }
            DeskEvent::RfqRequest(req) => {
                assert_eq!(req.recv_ts_ns, now, "Decision clock != RFQ_REQUEST receipt");
                if seen_requests.contains_key(req.rfq_id.as_str()) {
                    seen_requests.get_touch(req.rfq_id.as_str());
                    continue;
                }
                seen_requests.insert_touch(req.rfq_id.clone(), ());
                if seen_requests.len() > 50_000 {
                    seen_requests.pop_oldest();
                }

                if let Some(bf) = bot_filter.as_mut() {
                    if !req.requestor_public_id.is_empty()
                        && !bf.allow(&req.requestor_public_id, (now as f64) / 1e9)
                    {
                        continue;
                    }
                }

                // 1. Metadata + book precheck (shared across all trackers)
                let mut reject: &'static str = "";
                for pid in &req.leg_position_ids {
                    if catalog.get_touch(pid.as_str()).is_none() {
                        reject = "MISSING_LEG_META";
                        break;
                    }
                }

                let mut probs: Vec<f64> = Vec::new();
                let mut spreads: Vec<f64> = Vec::new();
                let mut jump_vals: Vec<f64> = Vec::new();

                if reject.is_empty() {
                    let n_legs = req.leg_position_ids.len();
                    probs.reserve(n_legs);
                    spreads.reserve(n_legs);
                    for pid in &req.leg_position_ids {
                        let meta = catalog.peek(pid.as_str()).unwrap();
                        if !book_cache.contains_key(pid.as_str()) {
                            let Some(b) = books.peek(pid.as_str()) else {
                                reject = "MISSING_LEG_BOOK";
                                break;
                            };
                            book_cache.insert(pid.clone(), precompute_book_entry(b));
                        }
                        let entry = book_cache.get(pid.as_str()).unwrap();
                        if entry.max_ts_ns > now {
                            reject = "FUTURE_LEG_BOOK";
                            break;
                        }
                        if entry.recv_ts_ns <= 0 {
                            reject = "MISSING_LEG_BOOK";
                            break;
                        }
                        let now_ms = now / 1_000_000;
                        let is_live_sports = meta.category == "sports"
                            && (meta.is_live || (meta.end_ts_ms > 0 && now_ms >= meta.end_ts_ms));
                        // Legacy captures have neither field. Never infer a healthy
                        // shard from recent depth, or carry a prior RFQ's proof forward.
                        let proof = books.peek(pid.as_str()).unwrap().ws_verified_ns;
                        let h60 = args.require_ws_health || req.ws_healthy.is_some() || proof.is_some();
                        if h60 && (req.ws_healthy != Some(true) || proof != Some(now)) {
                            reject = "UNHEALTHY_LEG_WS";
                            break;
                        }
                        let max_stale = if h60 && !is_live_sports { H60_STALE_NS } else { LIVE_STALE_NS };
                        if (now - entry.recv_ts_ns) > max_stale {
                            reject = "STALE_LEG";
                            break;
                        }
                        if !entry.static_reject.is_empty() {
                            reject = entry.static_reject;
                            break;
                        }
                        let p_half = meta.half_split_prob;
                        let fp = if p_half > 0.0 {
                            let ph = p_half.min(0.5);
                            (1.0 - ph) * entry.binary_prob + ph * 0.5
                        } else {
                            entry.binary_prob
                        };
                        probs.push(fp);
                        spreads.push(entry.spread);
                    }
                    if reject.is_empty() {
                        jump_vals.reserve(n_legs);
                        for pid in &req.leg_position_ids {
                            jump_vals.push(jumps.recent_range_abs(pid.as_str(), now, JUMP_WINDOW_NS));
                        }
                    }
                }

                if !reject.is_empty() {
                    for trk in &mut trackers {
                        trk.record_precheck_reject(reject, now);
                    }
                    let dummy_out = QuoteOutcome {
                        reason: reject,
                        fair_p: 0.0,
                        quote_p: 0.0,
                        shares: 0.0,
                        corr_bytes: Vec::new(),
                    };
                    for (tr, desk) in extra_traces.iter_mut().zip(&trackers[1..]) {
                        tr.observe(now, &req.rfq_id, &dummy_out, desk);
                    }
                    if is_primary_worker {
                        trace.observe(now, &req.rfq_id, &dummy_out, &trackers[0]);
                    }
                    continue;
                }

                // Collect &CatalogEntry refs cleanly
                let metas: Vec<&CatalogEntry> = req
                    .leg_position_ids
                    .iter()
                    .map(|pid| catalog.peek(pid.as_str()).unwrap())
                    .collect();
                let has_se_raw = has_same_game_pair(&metas);
                let ind_prob: f64 = probs.iter().map(|&p| p.max(1e-4).min(1.0 - 1e-4)).product();
                let need_corr = is_primary_worker && now <= cut_ns;

                if research {
                    let mut prices = Vec::new();
                    for (desk, tr) in trackers.iter_mut()
                        .zip(std::iter::once(&mut trace).chain(extra_traces.iter_mut()))
                    {
                        let started = Instant::now();
                        let (out, phys) = desk.evaluate_rfq(
                            &req, &metas, &probs, &spreads, &jump_vals, has_se_raw, ind_prob,
                            None, &mut bridge, &match_legs, &books, now, need_corr,
                        );
                        let elapsed = started.elapsed().as_nanos() as u64;
                        tr.observe(now, &req.rfq_id, &out, desk);
                        if observations.is_some() {
                            if let Some(p) = phys {
                                prices.push(serde_json::json!([
                                    p.fair_prob, p.model_tag, out.reason, elapsed, p.diagnostics
                                ]));
                            }
                        }
                    }
                    if !prices.is_empty() {
                        assert_eq!(prices.len(), trackers.len(), "inconsistent study guards");
                        let row = serde_json::json!({
                            "ts": now, "id": req.rfq_id, "legs": req.leg_position_ids,
                            "buy": req.is_buy, "prices": prices, "condition": req.condition_id,
                            "markets": metas.iter().map(|m| &raw_meta_cache[&m.leg_position_id].subtype).collect::<Vec<_>>(),
                            "matches": metas.iter().map(|m| &m.match_key).collect::<Vec<_>>(),
                            "soccer": metas.iter().map(|m| m.sport == "soccer").collect::<Vec<_>>(),
                            "kickoff": metas.iter().filter(|m| m.category == "sports").map(|m| m.end_ts_ms).min(),
                            "spread": spreads.iter().copied().fold(0.0_f64, f64::max),
                        });
                        let sink = observations.as_mut().unwrap();
                        serde_json::to_writer(&mut *sink, &row).expect("write observation");
                        writeln!(sink).expect("write newline");
                    }
                    continue;
                }
                let (out0, phys0) = trackers[0].evaluate_rfq(
                    &req,
                    &metas,
                    &probs,
                    &spreads,
                    &jump_vals,
                    has_se_raw,
                    ind_prob,
                    None,
                    &mut bridge,
                    &match_legs,
                    &books,
                    now,
                    need_corr,
                );
                if is_primary_worker {
                    trace.observe(now, &req.rfq_id, &out0, &trackers[0]);
                }

                let t0_live = trackers[0].spec.reject_live_toxicity;
                let t0_jump = trackers[0].spec.max_trailing_jump;
                let t0_base = trackers[0].spec.mode == "m7" && trackers[0].spec.corr_shock == 0.0;
                for trk in &mut trackers[1..] {
                    let pre_opt: Option<&PhysicsResult> = if t0_base
                        && (trk.spec.mode == "m7" || trk.spec.mode == "naive")
                        && trk.spec.corr_shock == 0.0
                        && trk.spec.reject_live_toxicity == t0_live
                        && (trk.spec.max_trailing_jump - t0_jump).abs() < 1e-12
                    {
                        phys0.as_ref()
                    } else {
                        None
                    };
                    let _ = trk.evaluate_rfq(
                        &req,
                        &metas,
                        &probs,
                        &spreads,
                        &jump_vals,
                        has_se_raw,
                        ind_prob,
                        pre_opt,
                        &mut bridge,
                        &match_legs,
                        &books,
                        now,
                        false,
                    );
                }
            }
            DeskEvent::LegBook(book) => {
                assert!(book.recv_ts_ns <= now, "Book receipt in future");
                let pid = book.leg_position_id.clone();
                if resolved.contains_key(pid.as_str()) {
                    continue;
                }
                if let Some(prev) = books.peek(pid.as_str()) {
                    // Quiet markets can be reverified without a new depth change.
                    if book.recv_ts_ns < prev.recv_ts_ns || (book.recv_ts_ns == prev.recv_ts_ns
                        && book.ws_verified_ns.is_none()) {
                        continue;
                    }
                }
                let comp_pid = get_complement_pid(&catalog, &cond_legs, pid.as_str());
                let recv_ts = book.recv_ts_ns;
                let mir_opt = comp_pid.as_ref().and_then(|cp| {
                    if resolved.contains_key(cp.as_str()) {
                        return None;
                    }
                    if let Some(prev_c) = books.peek(cp.as_str()) {
                        if recv_ts <= prev_c.recv_ts_ns {
                            return None;
                        }
                    }
                    Some((cp.clone(), mirror_leg_book(&book, cp.clone())))
                });
                store_book(
                    pid,
                    book,
                    &mut books,
                    &mut book_cache,
                    &mut jumps,
                    &mut book_ver_seq,
                );
                if let Some((cp, mbook)) = mir_opt {
                    store_book(
                        cp,
                        mbook,
                        &mut books,
                        &mut book_cache,
                        &mut jumps,
                        &mut book_ver_seq,
                    );
                }
            }
            DeskEvent::LegMeta(mut raw_meta) => {
                if raw_meta.slug.len() >= 4 && raw_meta.slug[..4].eq_ignore_ascii_case("cfb-") {
                    raw_meta.category = "sports".to_string();
                }
                if raw_meta.category == "sports" {
                    let k_ms = kickoffs
                        .event_kickoff_ms
                        .get(raw_meta.event_id.as_str())
                        .or_else(|| kickoffs.cond_kickoff_ms.get(raw_meta.leg_condition_id.as_str()))
                        .or_else(|| kickoffs.pid_kickoff_ms.get(raw_meta.leg_position_id.as_str()))
                        .copied()
                        .unwrap_or(0);
                    if k_ms > 0 {
                        raw_meta.end_ts_ms = if raw_meta.end_ts_ms > 0 {
                            raw_meta.end_ts_ms.min(k_ms)
                        } else {
                            k_ms
                        };
                    }
                }
                let pid = raw_meta.leg_position_id.clone();
                let existed = catalog.contains_key(pid.as_str());
                if existed && raw_meta_cache.get(pid.as_str()) == Some(&raw_meta) {
                    catalog.get_touch(pid.as_str());
                } else {
                    let (mk, sport) = bridge.upsert_meta(&raw_meta, existed);
                    raw_meta_cache.insert(pid.clone(), raw_meta.clone());
                    let cid = raw_meta.leg_condition_id.clone();
                    let entry = CatalogEntry {
                        leg_position_id: pid.clone(),
                        leg_condition_id: cid.clone(),
                        event_id: raw_meta.event_id,
                        category: raw_meta.category,
                        is_live: raw_meta.is_live,
                        end_ts_ms: raw_meta.end_ts_ms,
                        half_split_prob: raw_meta.half_split_prob,
                        match_key: mk.clone(),
                        sport,
                    };
                    catalog.insert_touch(pid.clone(), entry);
                    if !cid.is_empty() {
                        let cvec = cond_legs.entry(cid).or_default();
                        if !cvec.contains(&pid) {
                            cvec.push(pid.clone());
                        }
                    }
                    let mvec = match_legs.entry(mk).or_default();
                    if !mvec.contains(&pid) {
                        mvec.push(pid.clone());
                    }
                    while catalog.len() > 250_000 {
                        if let Some((old_pid, old_entry)) = catalog.pop_oldest() {
                            raw_meta_cache.remove(old_pid.as_str());
                            if let Some(v) = match_legs.get_mut(&old_entry.match_key) {
                                v.retain(|x| x != &old_pid);
                                if v.is_empty() {
                                    match_legs.remove(&old_entry.match_key);
                                }
                            }
                            if !old_entry.leg_condition_id.is_empty() {
                                if let Some(cv) = cond_legs.get_mut(&old_entry.leg_condition_id) {
                                    cv.retain(|x| x != &old_pid);
                                    if cv.is_empty() {
                                        cond_legs.remove(&old_entry.leg_condition_id);
                                    }
                                }
                            }
                            bridge.queue_evict_meta(old_pid);
                        }
                    }
                }
                if let Some(cp) = get_complement_pid(&catalog, &cond_legs, pid.as_str()) {
                    if !resolved.contains_key(pid.as_str()) {
                        let mir_from_cp = books.peek(cp.as_str()).and_then(|cb| {
                            let need = match books.peek(pid.as_str()) {
                                Some(pb) => cb.recv_ts_ns > pb.recv_ts_ns,
                                None => true,
                            };
                            if need {
                                let mut mb = mirror_leg_book(cb, pid.clone());
                                mb.observed_ts_ns = cb.observed_ts_ns.max(now);
                                Some(mb)
                            } else {
                                None
                            }
                        });
                        if let Some(mb) = mir_from_cp {
                            store_book(
                                pid.clone(),
                                mb,
                                &mut books,
                                &mut book_cache,
                                &mut jumps,
                                &mut book_ver_seq,
                            );
                        }
                    }
                    if !resolved.contains_key(cp.as_str()) {
                        let mir_from_p = books.peek(pid.as_str()).and_then(|pb| {
                            let need = match books.peek(cp.as_str()) {
                                Some(cb) => pb.recv_ts_ns > cb.recv_ts_ns,
                                None => true,
                            };
                            if need {
                                let mut mb = mirror_leg_book(pb, cp.clone());
                                mb.observed_ts_ns = pb.observed_ts_ns.max(now);
                                Some(mb)
                            } else {
                                None
                            }
                        });
                        if let Some(mb) = mir_from_p {
                            store_book(
                                cp,
                                mb,
                                &mut books,
                                &mut book_cache,
                                &mut jumps,
                                &mut book_ver_seq,
                            );
                        }
                    }
                }
            }
            DeskEvent::RfqTrade(trade) => {
                assert_eq!(trade.recv_ts_ns, now, "Execution clock != RFQ_TRADE receipt");
                if seen_trades.contains_key(trade.rfq_id.as_str()) {
                    seen_trades.get_touch(trade.rfq_id.as_str());
                    continue;
                }
                seen_trades.insert_touch(trade.rfq_id.clone(), ());
                if seen_trades.len() > 50_000 {
                    seen_trades.pop_oldest();
                }
                if let Some(bf) = bot_filter.as_mut() {
                    if !trade.requester_id.is_empty() {
                        bf.record_trade(&trade.requester_id);
                    }
                }
                for trk in &mut trackers {
                    if trk.on_rfq_trade(&trade, now) {
                        trk.settle_resolved_legs(&resolved, now);
                    }
                }
            }
            DeskEvent::Settlement(st) => {
                assert!(
                    st.recv_ts_ns.max(st.resolved_at_ms.saturating_mul(1_000_000)) <= now,
                    "Settlement in future"
                );
                for (pid, &out) in st.leg_position_ids.iter().zip(st.leg_outcomes.iter()) {
                    resolved.insert(pid.clone(), out);
                    books.remove(pid.as_str());
                    book_cache.remove(pid.as_str());
                }
                for trk in &mut trackers {
                    trk.expire_pending(now);
                    trk.on_settlement(&st, &resolved, now);
                }
            }
        }
    }

    let final_now = if tamper_cut.is_none() {
        assert!(args.end_ns >= now, "Received event beyond replay cutoff");
        args.end_ns
    } else {
        now
    };

    for trk in &mut trackers {
        trk.expire_pending(final_now);
        trk.update_open_marks(&books, &resolved, &catalog, &match_legs, &mut bridge, final_now);
    }

    let (bot_dropped, bot_bans) = match &bot_filter {
        Some(bf) => (bf.requests_dropped, bf.bans_triggered),
        None => (0, 0),
    };
    if tamper_cut.is_none() {
        raw_counts.insert("BotDropped".to_string(), bot_dropped);
    }

    let stats = BridgeStats {
        elapsed_s: t0.elapsed().as_secs_f64(),
        meta_calls: bridge.meta_calls,
        price_calls: bridge.price_calls,
        price_cache_hits: bridge.price_cache_hits,
        bot_dropped,
        bot_bans,
    };
    bridge.close();

    let exposure = std::mem::take(&mut trace.exposure);
    let prefix = trace.into_prefix();
    let exported: Vec<TrackerExport> = trackers.into_iter().map(|t| t.export()).collect();

    if let Some(mut sink) = observations {
        sink.flush().expect("flush observations");
    }
    let output = RunOutput {
        study_prefixes: extra_traces.into_iter().map(Trace::into_prefix).collect(),
        start_ns,
        end_ns: args.end_ns,
        last_ns,
        raw: raw_counts,
        changed: changed_counts,
        check_end_ns: stream_end,
        prefix,
        exposure,
        trackers: exported,
        stats,
    };

    if let Some(parent) = args.out_json.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let out_f = File::create(&args.out_json).expect("create out_json");
    serde_json::to_writer(BufWriter::new(out_f), &output).expect("write out_json");
    eprintln!(
        "rust_replay done in {:.2}s | events={} | bot_drop={} | meta_rpc={} | price_rpc={} (hits={})",
        output.stats.elapsed_s,
        processed_events,
        output.stats.bot_dropped,
        output.stats.meta_calls,
        output.stats.price_calls,
        output.stats.price_cache_hits
    );
}
