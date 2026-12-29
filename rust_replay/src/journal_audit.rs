//! Incremental S0-H60 cross-check. Input: an optional prior Rust state and ordered
//! journal batches, never the paper decisions. Python owns archive verification and
//! comparison; this executable owns its own tracker, event clock and inventory.
#![allow(dead_code)]
mod bridge;
mod fixed_point;
mod lru;
mod s0;
mod tracker;
mod types;

use bridge::PhysicsBridge;
use fixed_point::{float_to_e6, RoundMode};
use lru::LruMap;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;
use tracker::{build_all_specs, QuoteOutcome, StrategyTracker};
use types::{precompute_book_entry, CatalogEntry, LegBook, RawLegMeta, RfqRequest, RfqTrade, Settlement};

#[derive(Deserialize)]
struct View {
    pid: String,
    metadata: Option<RawLegMeta>,
    book: Option<LegBook>,
    history_complete: bool,
    jump_3m: f64,
}

#[derive(Deserialize)]
struct Ticket {
    legs: Vec<View>,
    siblings: Vec<View>,
    request: Value,
}

fn string(d: &Value, name: &str) -> String {
    d[name].as_str().unwrap_or_else(|| panic!("missing string {name}")).to_owned()
}

fn number(d: &Value, name: &str) -> i64 {
    d[name].as_i64().unwrap_or_else(|| panic!("missing integer {name}"))
}

fn ids(d: &Value) -> Vec<String> {
    serde_json::from_value(d["leg_position_ids"].clone()).expect("missing legs")
}

#[derive(Serialize, Deserialize)]
struct Audit {
    seq: u64,
    now: i64,
    desk: StrategyTracker,
    resolved: FxHashMap<String, f64>,
    future: Vec<Settlement>,
}

impl Audit {
    fn new(name: &str) -> Self {
        let mut spec = build_all_specs(false, true, "all").remove(0);
        spec.key = name.into();
        s0::profile().configure(&mut spec);
        if name != "s0-h60" {
            spec.max_single_coll = 10.0;
            spec.max_parlay_coll = match name {
                "s0-h60-cap10" => None,
                "s0-h60-cap10g10" => Some(10),
                "s0-h60-cap10g25" => Some(25),
                _ => panic!("unknown sizing profile"),
            };
        }
        Self {
            seq: 0,
            now: 0,
            desk: StrategyTracker::new(spec),
            resolved: FxHashMap::default(),
            future: vec![],
        }
    }

    fn quote(&mut self, mut t: Ticket, now: i64, bridge: &mut PhysicsBridge) -> Result<QuoteOutcome, &'static str> {
        let d = t.request;
        let legs = ids(&d);
        assert_eq!(legs.len(), t.legs.len());
        assert_eq!(number(&d, "recv_ts_ns"), now);
        if legs.iter().any(|pid| self.resolved.contains_key(pid)) {
            return Err("RESOLVED_LEG");
        }
        if t.legs.iter().any(|v| v.metadata.is_none()) {
            return Err("MISSING_LEG_META");
        }
        let healthy = d["ws_healthy"].as_bool();
        let mut probs = Vec::new();
        let mut spreads = Vec::new();
        let mut jumps = Vec::new();
        for (pid, v) in legs.iter().zip(&t.legs) {
            let m = v.metadata.as_ref().unwrap();
            assert_eq!(pid, &v.pid);
            assert_eq!(pid, &m.leg_position_id);
            let b = v.book.as_ref().ok_or("MISSING_LEG_BOOK")?;
            assert_eq!(pid, &b.leg_position_id);
            let entry = precompute_book_entry(b);
            if entry.max_ts_ns > now { return Err("FUTURE_LEG_BOOK"); }
            if b.recv_ts_ns <= 0 { return Err("MISSING_LEG_BOOK"); }
            if healthy != Some(true) || b.ws_verified_ns != Some(now) {
                return Err("UNHEALTHY_LEG_WS");
            }
            let live = m.category == "sports" && (m.is_live || (m.end_ts_ms > 0 && now / 1_000_000 >= m.end_ts_ms));
            if now - b.recv_ts_ns > if live {15_000_000_000} else {60_000_000_000} {
                return Err("STALE_LEG");
            }
            if !entry.static_reject.is_empty() { return Err(entry.static_reject); }
            let half = m.half_split_prob.clamp(0., 0.5);
            probs.push((1. - half) * entry.binary_prob + half * 0.5);
            spreads.push(entry.spread);
            jumps.push(v.jump_3m);
        }
        let req = RfqRequest {
            rfq_id: string(&d,"rfq_id"), requestor_public_id: String::new(),
            condition_id: string(&d,"condition_id"), leg_position_ids: legs,
            is_buy: d["direction"] == "BUY", is_yes_side: d["side"] == "YES",
            is_notional: d["size_unit"] == "notional", requested_value_e6: number(&d,"requested_value_e6"),
            submission_deadline_ms: number(&d,"submission_deadline_ms"),
            observed_jump_3m: Some(jumps.iter().copied().fold(0., f64::max)),
            jump_history_complete: Some(t.legs.iter().all(|v| v.history_complete)),
            ws_healthy: healthy, recv_ts_ns: now,
        };
        // Metadata parsing and same-game physics use the project bridge. No prices,
        // decisions, historical siblings or inventory are imported from paper.
        let mut books = LruMap::with_capacity(t.legs.len() + t.siblings.len());
        let mut raw = Vec::new();
        for v in t.legs.iter_mut().chain(t.siblings.iter_mut()) {
            if let Some(m) = &v.metadata { raw.push(m); }
            if let Some(mut b) = v.book.take() {
                b.ver = self.seq;
                books.insert_touch(v.pid.clone(), b);
            }
        }
        let labels = bridge.ticket(&raw);
        assert_eq!(labels.len(), raw.len());
        let mut matches: FxHashMap<String, Vec<String>> = FxHashMap::default();
        let mut metas = Vec::new();
        for (m, (key, sport)) in raw.into_iter().zip(labels) {
            matches.entry(key.clone()).or_default().push(m.leg_position_id.clone());
            if metas.len() < probs.len() {
                metas.push(CatalogEntry {
                    leg_position_id: m.leg_position_id.clone(), leg_condition_id: m.leg_condition_id.clone(),
                    event_id: m.event_id.clone(), category: m.category.clone(), is_live: m.is_live,
                    end_ts_ms: m.end_ts_ms, half_split_prob: m.half_split_prob, match_key: key, sport,
                });
            }
        }
        let same = metas.iter().enumerate().any(|(i,m)| metas[..i].iter().any(|n|
            m.match_key == n.match_key || (!m.event_id.is_empty() && m.event_id == n.event_id)));
        let independent = probs.iter().map(|p| p.clamp(1e-4, 1.0 - 1e-4)).product();
        let refs: Vec<_> = metas.iter().collect();
        Ok(self.desk.evaluate_rfq(&req,&refs,&probs,&spreads,&jumps,same,independent,None,
            bridge,&matches,&books,now,false).0)
    }

    fn resolve(&mut self, id: String, payout: f64) {
        assert!((0.0..=1.0).contains(&payout));
        assert_eq!(*self.resolved.entry(id).or_insert(payout),payout);
    }

    fn settle(&mut self, s: Settlement) {
        if s.resolved_at_ms.saturating_mul(1_000_000) > self.now {
            self.future.push(s);
            return;
        }
        assert_eq!(s.leg_position_ids.len(),s.leg_outcomes.len());
        assert_eq!(s.leg_outcomes.iter().product::<f64>(),s.payout_yes);
        for (pid, value) in s.leg_position_ids.iter().zip(&s.leg_outcomes) {
            self.resolve(pid.clone(),*value);
        }
        self.desk.on_settlement(&s,&self.resolved,self.now);
    }

    fn step(&mut self, (seq,ts,kind,mut data): Frame, bridge: &mut PhysicsBridge) -> Option<Value> {
        assert_eq!(seq,self.seq+1,"non-contiguous archive");
        self.seq=seq;
        self.now=self.now.max(ts);
        self.desk.expire_pending(self.now);
        if !self.future.is_empty() {
            for row in std::mem::take(&mut self.future) { self.settle(row); }
        }
        match kind.as_str() {
            "request" if data["admitted"].as_bool().unwrap() => {
                let rid=string(&data["request"],"rfq_id");
                let t: Ticket=serde_json::from_value(data).unwrap();
                return Some(match self.quote(t,ts,bridge) {
                    Err(reason) => {
                        self.desk.record_precheck_reject(reason,ts);
                        json!([seq,rid,reason,0.0,0,0])
                    },
                    Ok(q) => json!([seq,rid,q.reason,q.fair_p,float_to_e6(q.quote_p,RoundMode::Nearest),
                                    float_to_e6(q.shares,RoundMode::Nearest)]),
                });
            }
            "trade" => {
                let trade=RfqTrade {
                    rfq_id:string(&data,"rfq_id"),requester_id:String::new(),condition_id:string(&data,"condition_id"),
                    leg_position_ids:ids(&data),is_buy:data["direction"]=="BUY",is_yes_side:data["side"]=="YES",
                    blended_price_e6:number(&data,"blended_price_e6"),size_e6:number(&data,"size_e6"),
                    executed_at_ms:number(&data,"executed_at_ms"),recv_ts_ns:number(&data,"recv_ts_ns"),
                };
                let filled=self.desk.on_rfq_trade(&trade,ts);
                if filled { self.desk.settle_resolved_legs(&self.resolved,self.now); }
                return Some(json!([seq,trade.rfq_id,"trade",filled]));
            }
            "gap" if data["scope"]=="rfq" => self.desk.mark_confirmation_gap(ts),
            "leg_outcome" => {
                self.resolve(string(&data,"pid"),data["payout"].as_f64().unwrap());
                self.desk.settle_resolved_legs(&self.resolved,self.now);
            }
            "settlement" => {
                if data["rfq_id"].is_null() { data["rfq_id"]=json!(""); }
                self.settle(serde_json::from_value(data).unwrap());
            }
            _ => (), // Clock-only events still expire pending reservations above.
        }
        None
    }
}

type Frame=(u64,i64,String,Value);

fn main() {
    let args: Vec<_>=std::env::args_os().collect();
    let mut bridge=PhysicsBridge::spawn(Path::new(&args[1]),Path::new(&args[2]));
    bridge.study=true;
    let mut input=io::stdin().lock().lines();
    let prior=input.next().unwrap().unwrap();
    let name = args.get(3).map(|s| s.to_str().unwrap()).unwrap_or("s0-h60");
    let mut audit: Audit = if prior == "null" { Audit::new(name) } else { serde_json::from_str(&prior).unwrap() };
    assert_eq!(audit.desk.spec.key, name, "wrong sizing profile");
    let mut out=io::stdout().lock();
    for line in input {
        let line=line.unwrap();
        if line=="finish" {
            // Stream directly, preserving the pending IndexMap's insertion order on restore.
            serde_json::to_writer(&mut out,&audit).unwrap();
            writeln!(out).unwrap();
            out.flush().unwrap();
            bridge.close();
            return;
        }
        let batch: Vec<Frame>=serde_json::from_str(&line).unwrap();
        let rows: Vec<_>=batch.into_iter().filter_map(|f| audit.step(f,&mut bridge)).collect();
        writeln!(out,"{}",json!([audit.seq,rows])).unwrap();
        out.flush().unwrap();
    }
    bridge.close();
}
