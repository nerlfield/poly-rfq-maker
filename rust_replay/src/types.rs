use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "journal-audit", derive(Deserialize, Serialize))]
pub struct RawLegMeta {
    pub leg_position_id: String,
    pub leg_condition_id: String,
    pub outcome_side: String,
    pub event_id: String,
    pub neg_risk_market_id: String,
    pub category: String,
    pub subtype: String,
    pub entity: String,
    pub direction_sign: i32,
    pub line_value: Option<f64>,
    pub slug: String,
    pub title: String,
    pub tags: Vec<String>,
    pub combo_status: String,
    pub end_ts_ms: i64,
    pub is_live: bool,
    pub half_split_prob: f64,
}

#[derive(Clone, Debug)]
pub struct CatalogEntry {
    pub leg_position_id: String,
    pub leg_condition_id: String,
    pub event_id: String,
    pub category: String,
    pub is_live: bool,
    pub end_ts_ms: i64,
    pub half_split_prob: f64,
    pub match_key: String,
    pub sport: String,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "journal-audit", derive(Deserialize))]
pub struct LegBook {
    pub leg_position_id: String,
    pub best_bid: Option<f64>,
    pub best_ask: Option<f64>,
    pub vwap_mid_100: Option<f64>,
    pub vwap_mid_250: Option<f64>,
    pub microprice: Option<f64>,
    pub bid_depth_100: f64,
    pub ask_depth_100: f64,
    pub recv_ts_ns: i64,
    pub observed_ts_ns: i64,
    pub ws_verified_ns: Option<i64>,
    #[cfg_attr(feature = "journal-audit", serde(default))]
    pub ver: u64,
}

#[derive(Clone, Debug)]
pub struct RfqRequest {
    pub rfq_id: String,
    pub requestor_public_id: String,
    pub condition_id: String,
    pub leg_position_ids: Vec<String>,
    pub is_buy: bool,
    pub is_yes_side: bool,
    pub is_notional: bool,
    pub requested_value_e6: i64,
    pub submission_deadline_ms: i64,
    pub observed_jump_3m: Option<f64>,
    pub jump_history_complete: Option<bool>,
    pub ws_healthy: Option<bool>,
    pub recv_ts_ns: i64,
}

#[derive(Clone, Debug)]
pub struct RfqTrade {
    pub rfq_id: String,
    pub requester_id: String,
    pub condition_id: String,
    pub leg_position_ids: Vec<String>,
    pub is_buy: bool,
    pub is_yes_side: bool,
    pub blended_price_e6: i64,
    pub size_e6: i64,
    pub executed_at_ms: i64,
    pub recv_ts_ns: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Settlement {
    pub condition_id: String,
    pub rfq_id: String,
    pub leg_position_ids: Vec<String>,
    pub leg_outcomes: Vec<f64>,
    pub payout_yes: f64,
    pub payout_no: f64,
    pub settlement_mode: String,
    pub resolved_at_ms: i64,
    pub recv_ts_ns: i64,
}

#[derive(Clone, Debug)]
pub enum FeedGap {
    Book(Vec<String>),
    Rfq,
    Session,
}

#[derive(Clone, Debug)]
pub enum DeskEvent {
    FeedGap(FeedGap),
    Settlement(Settlement),
    LegMeta(RawLegMeta),
    LegBook(LegBook),
    RfqRequest(RfqRequest),
    RfqTrade(RfqTrade),
}

impl DeskEvent {
    pub fn kind_name(&self) -> &'static str {
        match self {
            DeskEvent::FeedGap(_) => "FeedGap",
            DeskEvent::Settlement(_) => "Settlement",
            DeskEvent::LegMeta(_) => "LegMeta",
            DeskEvent::LegBook(_) => "LegBook",
            DeskEvent::RfqRequest(_) => "RFQRequest",
            DeskEvent::RfqTrade(_) => "RFQTrade",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BookPrecheck {
    pub recv_ts_ns: i64,
    pub max_ts_ns: i64,
    pub static_reject: &'static str,
    pub binary_prob: f64,
    pub spread: f64,
}

#[inline]
pub fn is_valid_prob(x: Option<f64>) -> bool {
    match x {
        Some(v) => v.is_finite() && v > 0.0 && v < 1.0,
        None => false,
    }
}

/// Exact mirror of `mirror_leg_book` in `poly_rfq/feeds/clob_ws.py` for Parquet summary books.
#[inline]
fn inv_prob_6(val: Option<f64>) -> Option<f64> {
    let v = val?;
    if !v.is_finite() {
        return None;
    }
    let r = ((1.0 - v) * 1_000_000.0).round_ties_even() / 1_000_000.0;
    if r > 0.0 && r < 1.0 {
        Some(r)
    } else {
        None
    }
}

pub fn mirror_leg_book(book: &LegBook, target_position_id: String) -> LegBook {
    LegBook {
        leg_position_id: target_position_id,
        best_bid: inv_prob_6(book.best_ask),
        best_ask: inv_prob_6(book.best_bid),
        vwap_mid_100: inv_prob_6(book.vwap_mid_100),
        vwap_mid_250: inv_prob_6(book.vwap_mid_250),
        microprice: inv_prob_6(book.microprice),
        bid_depth_100: book.ask_depth_100,
        ask_depth_100: book.bid_depth_100,
        recv_ts_ns: book.recv_ts_ns,
        observed_ts_ns: book.observed_ts_ns,
        ws_verified_ns: book.ws_verified_ns,
        ver: 0,
    }
}

/// Exact mirror of `bounded_book_mid` in `poly_rfq/pricing/leg_fair.py`.
#[inline]
pub fn bounded_book_mid(book: &LegBook) -> Option<f64> {
    let bid = book.best_bid?;
    let ask = book.best_ask?;
    if !(bid.is_finite() && ask.is_finite() && 0.0 < bid && bid < ask && ask < 1.0) {
        return None;
    }
    if let Some(p) = book.vwap_mid_100 {
        if p.is_finite() && p > 0.0 && p < 1.0 {
            return Some(p.max(bid).min(ask));
        }
    }
    if let Some(p) = book.microprice {
        if p.is_finite() && p > 0.0 && p < 1.0 {
            return Some(p.max(bid).min(ask));
        }
    }
    Some((bid + ask) / 2.0)
}

/// Exact mirror of `_precompute_book_entry` / `estimate_leg_fair` with `configure_desk_pricing` defaults.
pub fn precompute_book_entry(book: &LegBook) -> BookPrecheck {
    // AppConfig + configure_desk_pricing defaults:
    const MAX_LEG_SPREAD_REJECT: f64 = 0.25;
    const VWAP_DEPTH_PRIMARY_USD: f64 = 100.0;
    const THIN_BOOK_DEPTH_USD: f64 = 50.0;
    const THIN_BOOK_PRIOR_SHRINK: f64 = 0.05;
    const PROB_CLIP_EPS: f64 = 1e-4;

    let recv_ts = book.recv_ts_ns;
    let max_ts = recv_ts.max(book.observed_ts_ns);
    if !(is_valid_prob(book.best_bid) && is_valid_prob(book.best_ask)) {
        return BookPrecheck {
            recv_ts_ns: recv_ts,
            max_ts_ns: max_ts,
            static_reject: "ONE_SIDED_OR_INVALID_BOOK",
            binary_prob: 0.5,
            spread: 1.0,
        };
    }
    let bb = book.best_bid.unwrap();
    let ba = book.best_ask.unwrap();
    if ba <= bb {
        return BookPrecheck {
            recv_ts_ns: recv_ts,
            max_ts_ns: max_ts,
            static_reject: "CROSSED_BOOK",
            binary_prob: 0.5,
            spread: ba - bb,
        };
    }
    let spread = ba - bb;
    if spread > MAX_LEG_SPREAD_REJECT {
        return BookPrecheck {
            recv_ts_ns: recv_ts,
            max_ts_ns: max_ts,
            static_reject: "WIDE_LEG_SPREAD",
            binary_prob: 0.5 * (bb + ba),
            spread,
        };
    }
    let micro = if is_valid_prob(book.microprice) {
        book.microprice.unwrap()
    } else {
        0.5 * (bb + ba)
    };
    let vwap100 = if is_valid_prob(book.vwap_mid_100) {
        book.vwap_mid_100.unwrap()
    } else {
        micro
    };
    let vwap250 = if is_valid_prob(book.vwap_mid_250) {
        book.vwap_mid_250.unwrap()
    } else {
        vwap100
    };
    let min_depth = book.bid_depth_100.min(book.ask_depth_100).max(0.0);
    let liq_ratio = (min_depth / VWAP_DEPTH_PRIMARY_USD.max(1.0)).min(1.0);
    let w_vwap100 = 0.25 + 0.45 * liq_ratio;
    let w_vwap250 = 0.05 + 0.15 * liq_ratio;
    let w_micro = 1.0 - w_vwap100 - w_vwap250;
    let mut clob_prob = w_vwap100 * vwap100 + w_vwap250 * vwap250 + w_micro * micro;
    if min_depth < THIN_BOOK_DEPTH_USD && THIN_BOOK_PRIOR_SHRINK > 0.0 {
        let thin_frac = 1.0 - (min_depth / THIN_BOOK_DEPTH_USD.max(1.0));
        let shrink = THIN_BOOK_PRIOR_SHRINK * thin_frac;
        clob_prob = (1.0 - shrink) * clob_prob + shrink * 0.5;
    }
    let mut binary_prob = clob_prob.max(PROB_CLIP_EPS).min(1.0 - PROB_CLIP_EPS);
    binary_prob = binary_prob.max(bb).min(ba);
    BookPrecheck {
        recv_ts_ns: recv_ts,
        max_ts_ns: max_ts,
        static_reject: "",
        binary_prob,
        spread,
    }
}
