use crate::types::{DeskEvent, FeedGap, LegBook, RawLegMeta, RfqRequest, RfqTrade, Settlement};
use arrow::array::{Array, BooleanArray, Float64Array, Int32Array, Int64Array, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::statistics::Statistics;
use rustc_hash::FxHashMap;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::vec::IntoIter;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableKind {
    Settlements = 0,
    LegMetadata = 1,
    FeedGaps = 2,
    LegSnapshots = 3,
    RfqRequests = 4,
    RfqTrades = 5,
}

impl TableKind {
    fn dir_name(self) -> &'static str {
        match self {
            TableKind::FeedGaps => "feed_gaps",
            TableKind::Settlements => "settlements",
            TableKind::LegMetadata => "leg_metadata",
            TableKind::LegSnapshots => "leg_snapshots",
            TableKind::RfqRequests => "rfq_requests",
            TableKind::RfqTrades => "rfq_trades",
        }
    }

    fn needed_cols(self) -> &'static [&'static str] {
        match self {
            TableKind::FeedGaps => &["recv_ts_ns", "kind", "leg_position_ids_json"],
            TableKind::Settlements => &[
                "recv_ts_ns",
                "condition_id",
                "rfq_id",
                "leg_position_ids_json",
                "leg_outcomes_json",
                "payout_yes",
                "payout_no",
                "settlement_mode",
                "resolved_at_ms",
            ],
            TableKind::LegMetadata => &[
                "recv_ts_ns",
                "leg_position_id",
                "leg_condition_id",
                "outcome_side",
                "event_id",
                "neg_risk_market_id",
                "category",
                "subtype",
                "entity",
                "direction_sign",
                "line_value",
                "slug",
                "title",
                "tags_json",
                "combo_status",
                "end_ts_ms",
                "is_live",
                "half_split_prob",
            ],
            TableKind::LegSnapshots => &[
                "recv_ts_ns",
                "write_ts_ns",
                "ws_verified_ns",
                "trigger",
                "leg_position_id",
                "best_bid",
                "best_ask",
                "vwap_mid_100",
                "vwap_mid_250",
                "microprice",
                "bid_depth_100",
                "ask_depth_100",
            ],
            TableKind::RfqRequests => &[
                "recv_ts_ns",
                "rfq_id",
                "requestor_public_id",
                "condition_id",
                "leg_position_ids_json",
                "direction",
                "side",
                "size_unit",
                "requested_value_e6",
                "submission_deadline_ms",
                "observed_jump_3m",
                "jump_history_complete",
                "ws_healthy",
            ],
            TableKind::RfqTrades => &[
                "recv_ts_ns",
                "rfq_id",
                "requester_id",
                "condition_id",
                "leg_position_ids_json",
                "direction",
                "side",
                "blended_price_e6",
                "size_e6",
                "executed_at_ms",
            ],
        }
    }
}

struct PartSpec {
    min_ts: i64,
    priority: u8,
    path_str: String,
    path: PathBuf,
    kind: TableKind,
}

fn col_min_i64(reader: &SerializedFileReader<File>, col_name: &str) -> Option<i64> {
    let md = reader.metadata();
    let schema = md.file_metadata().schema_descr();
    let col_idx = (0..schema.num_columns()).find(|&i| schema.column(i).name() == col_name)?;
    let n_rg = md.num_row_groups();
    if n_rg == 0 {
        return None;
    }
    let mut best: Option<i64> = None;
    for rg in 0..n_rg {
        let stats = md.row_group(rg).column(col_idx).statistics()?;
        let val = match stats {
            Statistics::Int64(s) => *s.min_opt()?,
            _ => return None,
        };
        best = Some(match best {
            Some(b) => b.min(val),
            None => val,
        });
    }
    best
}

fn file_min_available_ns(path: &Path, kind: TableKind) -> i64 {
    let Ok(f) = File::open(path) else {
        return 1i64 << 62;
    };
    let Ok(reader) = SerializedFileReader::new(f) else {
        return 1i64 << 62;
    };
    if reader.metadata().file_metadata().num_rows() == 0 {
        return 1i64 << 62;
    }
    let Some(r_min) = col_min_i64(&reader, "recv_ts_ns") else {
        return 0;
    };
    match kind {
        TableKind::LegSnapshots => match col_min_i64(&reader, "write_ts_ns") {
            Some(w_min) => r_min.max(w_min),
            None => r_min,
        },
        TableKind::Settlements => match col_min_i64(&reader, "resolved_at_ms") {
            Some(res_min) => r_min.max(res_min.saturating_mul(1_000_000)),
            None => r_min,
        },
        _ => r_min,
    }
}

fn collect_parquet_files(dir: &Path, max_date: Option<&str>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    let mut dirs: Vec<PathBuf> = Vec::new();
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            if let (Some(md), Some(name)) = (max_date, p.file_name().and_then(|s| s.to_str())) {
                if let Some(d) = name.strip_prefix("date=") {
                    if d > md {
                        continue;
                    }
                }
            }
            dirs.push(p);
        } else if p.extension().and_then(|s| s.to_str()) == Some("parquet") {
            out.push(p);
        }
    }
    dirs.sort();
    for d in dirs {
        if let Ok(sub) = fs::read_dir(&d) {
            let mut files: Vec<PathBuf> = sub
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("parquet"))
                .collect();
            files.sort();
            out.extend(files);
        }
    }
    out.sort();
    out
}

fn parse_str_vec_cached(cache: &mut FxHashMap<String, Vec<String>>, raw: &str) -> Vec<String> {
    if raw.is_empty() {
        return Vec::new();
    }
    if let Some(v) = cache.get(raw) {
        return v.clone();
    }
    let parsed: Vec<String> = serde_json::from_str(raw).unwrap_or_default();
    if cache.len() < 65_536 {
        cache.insert(raw.to_string(), parsed.clone());
    }
    parsed
}

fn parse_f64_vec(raw: &str) -> Vec<f64> {
    if raw.is_empty() {
        return Vec::new();
    }
    serde_json::from_str(raw).unwrap_or_default()
}

fn str_col<'a>(batch: &'a arrow::record_batch::RecordBatch, name: &str) -> Option<&'a StringArray> {
    let idx = batch.schema().index_of(name).ok()?;
    batch.column(idx).as_any().downcast_ref::<StringArray>()
}

fn i64_col<'a>(batch: &'a arrow::record_batch::RecordBatch, name: &str) -> Option<&'a Int64Array> {
    let idx = batch.schema().index_of(name).ok()?;
    batch.column(idx).as_any().downcast_ref::<Int64Array>()
}

fn i32_col<'a>(batch: &'a arrow::record_batch::RecordBatch, name: &str) -> Option<&'a Int32Array> {
    let idx = batch.schema().index_of(name).ok()?;
    batch.column(idx).as_any().downcast_ref::<Int32Array>()
}

fn f64_col<'a>(batch: &'a arrow::record_batch::RecordBatch, name: &str) -> Option<&'a Float64Array> {
    let idx = batch.schema().index_of(name).ok()?;
    batch.column(idx).as_any().downcast_ref::<Float64Array>()
}

fn bool_col<'a>(batch: &'a arrow::record_batch::RecordBatch, name: &str) -> Option<&'a BooleanArray> {
    let idx = batch.schema().index_of(name).ok()?;
    batch.column(idx).as_any().downcast_ref::<BooleanArray>()
}

#[inline]
fn opt_f64(arr: Option<&Float64Array>, i: usize) -> Option<f64> {
    let a = arr?;
    if a.is_null(i) {
        None
    } else {
        Some(a.value(i))
    }
}

#[inline]
fn val_str<'a>(arr: Option<&'a StringArray>, i: usize) -> &'a str {
    match arr {
        Some(a) if !a.is_null(i) => a.value(i),
        _ => "",
    }
}

fn load_part(
    path: &Path,
    kind: TableKind,
    priority: u8,
    legs_cache: &mut FxHashMap<String, Vec<String>>,
) -> Vec<(i64, u8, DeskEvent)> {
    let file = File::open(path).expect("open parquet part");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("parquet builder");
    let pq_schema = builder.parquet_schema();
    let needed = kind.needed_cols();
    let mut root_indices: Vec<usize> = Vec::new();
    for (idx, field) in builder.schema().fields().iter().enumerate() {
        if needed.contains(&field.name().as_str()) {
            root_indices.push(idx);
        }
    }
    let mask = ProjectionMask::roots(pq_schema, root_indices);
    let reader = builder
        .with_projection(mask)
        .with_batch_size(16_384)
        .build()
        .expect("parquet reader");

    let mut rows: Vec<(i64, u8, DeskEvent)> = Vec::new();
    for batch_res in reader {
        let batch = batch_res.expect("read parquet batch");
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        let c_recv = i64_col(&batch, "recv_ts_ns").expect("recv_ts_ns");
        match kind {
            TableKind::FeedGaps => {
                let kind = str_col(&batch, "kind");
                let positions = str_col(&batch, "leg_position_ids_json");
                for i in 0..n {
                    let pids: Vec<String> = serde_json::from_str(val_str(positions, i)).expect("gap positions");
                    let gap = match val_str(kind, i) {
                        "rfq" if pids.is_empty() => FeedGap::Rfq,
                        "session" if pids.is_empty() => FeedGap::Session,
                        "book" if !pids.is_empty() => FeedGap::Book(pids),
                        _ => panic!("Invalid feed gap in {:?}", path),
                    };
                    rows.push((c_recv.value(i), priority, DeskEvent::FeedGap(gap)));
                }
            }
            TableKind::RfqRequests => {
                let c_rid = str_col(&batch, "rfq_id");
                let c_req_pub = str_col(&batch, "requestor_public_id");
                let c_cond = str_col(&batch, "condition_id");
                let c_legs = str_col(&batch, "leg_position_ids_json");
                let c_dir = str_col(&batch, "direction");
                let c_side = str_col(&batch, "side");
                let c_unit = str_col(&batch, "size_unit");
                let c_val = i64_col(&batch, "requested_value_e6");
                let c_dl = i64_col(&batch, "submission_deadline_ms");
                let c_jump = f64_col(&batch, "observed_jump_3m");
                let c_health = bool_col(&batch, "ws_healthy");
                let c_complete = bool_col(&batch, "jump_history_complete");
                rows.reserve(n);
                for i in 0..n {
                    let recv = c_recv.value(i);
                    let observed_jump_3m = opt_f64(c_jump, i);
                    let jump_history_complete = c_complete.filter(|a| !a.is_null(i)).map(|a| a.value(i));
                    assert_eq!(observed_jump_3m.is_some(), jump_history_complete.is_some());
                    if let Some(jump) = observed_jump_3m {
                        assert!((0.0..=1.0).contains(&jump), "Invalid observed jump");
                    }
                    let req = RfqRequest {
                        observed_jump_3m,
                        jump_history_complete,
                        ws_healthy: c_health.filter(|a| !a.is_null(i)).map(|a| a.value(i)),
                        rfq_id: val_str(c_rid, i).to_string(),
                        requestor_public_id: val_str(c_req_pub, i).to_string(),
                        condition_id: val_str(c_cond, i).to_string(),
                        leg_position_ids: parse_str_vec_cached(legs_cache, val_str(c_legs, i)),
                        is_buy: val_str(c_dir, i) == "BUY",
                        is_yes_side: val_str(c_side, i) == "YES",
                        is_notional: val_str(c_unit, i) == "notional",
                        requested_value_e6: c_val.map_or(0, |a| if a.is_null(i) { 0 } else { a.value(i) }),
                        submission_deadline_ms: c_dl.map_or(0, |a| if a.is_null(i) { 0 } else { a.value(i) }),
                        recv_ts_ns: recv,
                    };
                    rows.push((recv, priority, DeskEvent::RfqRequest(req)));
                }
            }
            TableKind::LegSnapshots => {
                let c_w = i64_col(&batch, "write_ts_ns").expect("write_ts_ns");
                let c_ws = i64_col(&batch, "ws_verified_ns");
                let c_trig = str_col(&batch, "trigger");
                let c_pid = str_col(&batch, "leg_position_id");
                let c_bid = f64_col(&batch, "best_bid");
                let c_ask = f64_col(&batch, "best_ask");
                let c_v100 = f64_col(&batch, "vwap_mid_100");
                let c_v250 = f64_col(&batch, "vwap_mid_250");
                let c_mic = f64_col(&batch, "microprice");
                let c_bd = f64_col(&batch, "bid_depth_100");
                let c_ad = f64_col(&batch, "ask_depth_100");
                rows.reserve(n);
                for i in 0..n {
                    let recv = c_recv.value(i);
                    let write_ts = if c_w.is_null(i) { 0 } else { c_w.value(i) };
                    assert!(write_ts > 0, "Missing snapshot observation time in {:?}", path);
                    let av = recv.max(write_ts);
                    let rank = if val_str(c_trig, i) == "rfq_trade" { 6 } else { priority };
                    let book = LegBook {
                        leg_position_id: val_str(c_pid, i).to_string(),
                        best_bid: opt_f64(c_bid, i),
                        best_ask: opt_f64(c_ask, i),
                        vwap_mid_100: opt_f64(c_v100, i),
                        vwap_mid_250: opt_f64(c_v250, i),
                        microprice: opt_f64(c_mic, i),
                        bid_depth_100: opt_f64(c_bd, i).unwrap_or(0.0),
                        ask_depth_100: opt_f64(c_ad, i).unwrap_or(0.0),
                        recv_ts_ns: recv,
                        observed_ts_ns: 0,
                        ws_verified_ns: c_ws.filter(|a| !a.is_null(i)).map(|a| {
                            let proof = a.value(i);
                            assert!(proof == 0 || proof == write_ts, "Invalid WS verification clock");
                            proof
                        }),
                        ver: 0,
                    };
                    rows.push((av, rank, DeskEvent::LegBook(book)));
                }
            }
            TableKind::LegMetadata => {
                let c_pid = str_col(&batch, "leg_position_id");
                let c_cid = str_col(&batch, "leg_condition_id");
                let c_side = str_col(&batch, "outcome_side");
                let c_ev = str_col(&batch, "event_id");
                let c_nr = str_col(&batch, "neg_risk_market_id");
                let c_cat = str_col(&batch, "category");
                let c_sub = str_col(&batch, "subtype");
                let c_ent = str_col(&batch, "entity");
                let c_sgn = i32_col(&batch, "direction_sign");
                let c_line = f64_col(&batch, "line_value");
                let c_slug = str_col(&batch, "slug");
                let c_title = str_col(&batch, "title");
                let c_tags = str_col(&batch, "tags_json");
                let c_stat = str_col(&batch, "combo_status");
                let c_end = i64_col(&batch, "end_ts_ms");
                let c_live = bool_col(&batch, "is_live");
                let c_half = f64_col(&batch, "half_split_prob");
                rows.reserve(n);
                for i in 0..n {
                    let recv = c_recv.value(i);
                    let meta = RawLegMeta {
                        leg_position_id: val_str(c_pid, i).to_string(),
                        leg_condition_id: val_str(c_cid, i).to_string(),
                        outcome_side: val_str(c_side, i).to_string(),
                        event_id: val_str(c_ev, i).to_string(),
                        neg_risk_market_id: val_str(c_nr, i).to_string(),
                        category: val_str(c_cat, i).to_string(),
                        subtype: val_str(c_sub, i).to_string(),
                        entity: val_str(c_ent, i).to_string(),
                        direction_sign: c_sgn.map_or(1, |a| if a.is_null(i) { 1 } else { a.value(i) }),
                        line_value: opt_f64(c_line, i),
                        slug: val_str(c_slug, i).to_string(),
                        title: val_str(c_title, i).to_string(),
                        tags: parse_str_vec_cached(legs_cache, val_str(c_tags, i)),
                        combo_status: val_str(c_stat, i).to_string(),
                        end_ts_ms: c_end.map_or(0, |a| if a.is_null(i) { 0 } else { a.value(i) }),
                        is_live: c_live.map_or(false, |a| !a.is_null(i) && a.value(i)),
                        half_split_prob: opt_f64(c_half, i).unwrap_or(0.0),
                    };
                    rows.push((recv, priority, DeskEvent::LegMeta(meta)));
                }
            }
            TableKind::RfqTrades => {
                let c_rid = str_col(&batch, "rfq_id");
                let c_req = str_col(&batch, "requester_id");
                let c_cond = str_col(&batch, "condition_id");
                let c_legs = str_col(&batch, "leg_position_ids_json");
                let c_dir = str_col(&batch, "direction");
                let c_side = str_col(&batch, "side");
                let c_px = i64_col(&batch, "blended_price_e6");
                let c_sz = i64_col(&batch, "size_e6");
                let c_ex = i64_col(&batch, "executed_at_ms");
                rows.reserve(n);
                for i in 0..n {
                    let recv = c_recv.value(i);
                    let trd = RfqTrade {
                        rfq_id: val_str(c_rid, i).to_string(),
                        requester_id: val_str(c_req, i).to_string(),
                        condition_id: val_str(c_cond, i).to_string(),
                        leg_position_ids: parse_str_vec_cached(legs_cache, val_str(c_legs, i)),
                        is_buy: val_str(c_dir, i) == "BUY",
                        is_yes_side: val_str(c_side, i) == "YES",
                        blended_price_e6: c_px.map_or(0, |a| if a.is_null(i) { 0 } else { a.value(i) }),
                        size_e6: c_sz.map_or(0, |a| if a.is_null(i) { 0 } else { a.value(i) }),
                        executed_at_ms: c_ex.map_or(0, |a| if a.is_null(i) { 0 } else { a.value(i) }),
                        recv_ts_ns: recv,
                    };
                    rows.push((recv, priority, DeskEvent::RfqTrade(trd)));
                }
            }
            TableKind::Settlements => {
                let c_cond = str_col(&batch, "condition_id");
                let c_rid = str_col(&batch, "rfq_id");
                let c_legs = str_col(&batch, "leg_position_ids_json");
                let c_out = str_col(&batch, "leg_outcomes_json");
                let c_yes = f64_col(&batch, "payout_yes");
                let c_no = f64_col(&batch, "payout_no");
                let c_mode = str_col(&batch, "settlement_mode");
                let c_res = i64_col(&batch, "resolved_at_ms");
                rows.reserve(n);
                for i in 0..n {
                    let recv = c_recv.value(i);
                    let res_ms = c_res.map_or(0, |a| if a.is_null(i) { 0 } else { a.value(i) });
                    let av = recv.max(res_ms.saturating_mul(1_000_000));
                    let st = Settlement {
                        condition_id: val_str(c_cond, i).to_string(),
                        rfq_id: val_str(c_rid, i).to_string(),
                        leg_position_ids: parse_str_vec_cached(legs_cache, val_str(c_legs, i)),
                        leg_outcomes: parse_f64_vec(val_str(c_out, i)),
                        payout_yes: opt_f64(c_yes, i).unwrap_or(0.0),
                        payout_no: opt_f64(c_no, i).unwrap_or(0.0),
                        settlement_mode: val_str(c_mode, i).to_string(),
                        resolved_at_ms: res_ms,
                        recv_ts_ns: recv,
                    };
                    rows.push((av, priority, DeskEvent::Settlement(st)));
                }
            }
        }
    }
    // Stable sort matching PyArrow sort_by([(available_ns, asc), (late, asc)])
    rows.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    rows
}

struct HeapItem {
    ts: i64,
    rank: u8,
    seq: u64,
    event: DeskEvent,
    iter: IntoIter<(i64, u8, DeskEvent)>,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.ts == other.ts && self.rank == other.rank && self.seq == other.seq
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse for min-heap
        other
            .ts
            .cmp(&self.ts)
            .then_with(|| other.rank.cmp(&self.rank))
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

pub struct DeskEventStream {
    parts: Vec<PartSpec>,
    next_idx: usize,
    seq: u64,
    end_ns: i64,
    heap: BinaryHeap<HeapItem>,
    legs_cache: FxHashMap<String, Vec<String>>,
    resolutions: Vec<(i64, Settlement)>,
    res_idx: usize,
    buffered_event: Option<(i64, DeskEvent)>,
}

fn utc_max_date_plus_1(end_ns: i64) -> String {
    // Civil date from Unix days (Howard Hinnant algorithm)
    let secs = end_ns / 1_000_000_000 + 86_400;
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if m <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02}", yr, m, d)
}

impl DeskEventStream {
    pub fn open(
        data_dir: &Path,
        end_ns: i64,
        resolutions: Vec<(i64, Settlement)>,
    ) -> Self {
        let norm = data_dir.join("normalized");
        let max_date = utc_max_date_plus_1(end_ns);
        let kinds = [
            TableKind::Settlements,
            TableKind::LegMetadata,
            TableKind::FeedGaps,
            TableKind::LegSnapshots,
            TableKind::RfqRequests,
            TableKind::RfqTrades,
        ];
        let mut parts: Vec<PartSpec> = Vec::new();
        for kind in kinds {
            let tdir = norm.join(kind.dir_name());
            if !tdir.is_dir() {
                continue;
            }
            let prio = kind as u8;
            for path in collect_parquet_files(&tdir, Some(&max_date)) {
                let min_ts = file_min_available_ns(&path, kind);
                if min_ts >= (1i64 << 62) || min_ts > end_ns {
                    continue;
                }
                parts.push(PartSpec {
                    min_ts,
                    priority: prio,
                    path_str: path.to_string_lossy().into_owned(),
                    path,
                    kind,
                });
            }
        }
        parts.sort_by(|a, b| {
            a.min_ts
                .cmp(&b.min_ts)
                .then_with(|| a.priority.cmp(&b.priority))
                .then_with(|| a.path_str.cmp(&b.path_str))
        });
        Self {
            parts,
            next_idx: 0,
            seq: 0,
            end_ns,
            heap: BinaryHeap::new(),
            legs_cache: FxHashMap::default(),
            resolutions,
            res_idx: 0,
            buffered_event: None,
        }
    }

    fn open_next_part(&mut self) {
        let p = &self.parts[self.next_idx];
        let path = p.path.clone();
        let kind = p.kind;
        let prio = p.priority;
        self.next_idx += 1;
        let rows = load_part(&path, kind, prio, &mut self.legs_cache);
        let mut it = rows.into_iter();
        if let Some((ts, rank, ev)) = it.next() {
            self.seq += 1;
            self.heap.push(HeapItem {
                ts,
                rank,
                seq: self.seq,
                event: ev,
                iter: it,
            });
        }
    }

    fn next_parquet_event(&mut self) -> Option<(i64, DeskEvent)> {
        while self.next_idx < self.parts.len() || !self.heap.is_empty() {
            if self.heap.is_empty() {
                self.open_next_part();
                continue;
            }
            while self.next_idx < self.parts.len()
                && self.parts[self.next_idx].min_ts <= self.heap.peek().unwrap().ts
            {
                self.open_next_part();
            }
            let mut top = self.heap.pop().unwrap();
            if top.ts > self.end_ns {
                return None;
            }
            let out = (top.ts, top.event);
            if let Some((nts, nrank, nev)) = top.iter.next() {
                self.seq += 1;
                self.heap.push(HeapItem {
                    ts: nts,
                    rank: nrank,
                    seq: self.seq,
                    event: nev,
                    iter: top.iter,
                });
            }
            return Some(out);
        }
        None
    }
}

impl Iterator for DeskEventStream {
    type Item = (i64, DeskEvent);

    fn next(&mut self) -> Option<Self::Item> {
        if self.buffered_event.is_none() {
            self.buffered_event = self.next_parquet_event();
        }
        match self.buffered_event.as_ref() {
            Some((ts, _)) => {
                if self.res_idx < self.resolutions.len() && self.resolutions[self.res_idx].0 <= *ts
                {
                    let (rts, st) = self.resolutions[self.res_idx].clone();
                    self.res_idx += 1;
                    return Some((rts, DeskEvent::Settlement(st)));
                }
                self.buffered_event.take()
            }
            None => {
                if self.res_idx < self.resolutions.len() {
                    let (rts, st) = self.resolutions[self.res_idx].clone();
                    self.res_idx += 1;
                    return Some((rts, DeskEvent::Settlement(st)));
                }
                None
            }
        }
    }
}
