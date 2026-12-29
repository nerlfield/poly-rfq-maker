"""Explicit PyArrow schemas for all raw and normalized poly-rfq-maker Parquet tables."""

from __future__ import annotations

import pyarrow as pa

RAW_TABLES: frozenset[str] = frozenset({"raw_messages"})

RAW_MESSAGES_SCHEMA = pa.schema(
    [
        ("exchange_ts_ms", pa.int64()),
        ("recv_ts_ns", pa.int64()),
        ("write_ts_ns", pa.int64()),
        ("stream", pa.string()),
        ("conn_id", pa.string()),
        ("session_id", pa.string()),
        ("msg_type", pa.string()),
        ("rfq_id", pa.string()),
        ("payload_json", pa.string()),
    ]
)

FEED_GAPS_SCHEMA = pa.schema([
    ("recv_ts_ns", pa.int64()), ("session_id", pa.string()), ("kind", pa.string()),
    ("reason", pa.string()), ("leg_position_ids_json", pa.string()),
])

RFQ_REQUESTS_SCHEMA = pa.schema(
    [
        ("rfq_id", pa.string()),
        ("requestor_public_id", pa.string()),
        ("condition_id", pa.string()),
        ("yes_position_id", pa.string()),
        ("no_position_id", pa.string()),
        ("leg_position_ids_json", pa.string()),
        ("direction", pa.string()),
        ("side", pa.string()),
        ("size_unit", pa.string()),
        ("requested_value_e6", pa.int64()),
        ("n_legs", pa.int32()),
        ("observed_jump_3m", pa.float64()),
        ("jump_history_complete", pa.bool_()),
        ("ws_healthy", pa.bool_()),
        ("submission_deadline_ms", pa.int64()),
        ("exchange_ts_ms", pa.int64()),
        ("recv_ts_ns", pa.int64()),
        ("write_ts_ns", pa.int64()),
        ("conn_id", pa.string()),
        ("session_id", pa.string()),
    ]
)

RFQ_LEGS_SCHEMA = pa.schema(
    [
        ("rfq_id", pa.string()),
        ("leg_idx", pa.int32()),
        ("leg_position_id", pa.string()),
        ("leg_condition_id", pa.string()),
        ("outcome_side", pa.string()),
        ("event_id", pa.string()),
        ("neg_risk_market_id", pa.string()),
        ("category", pa.string()),
        ("subtype", pa.string()),
        ("entity", pa.string()),
        ("direction_sign", pa.int32()),
        ("slug", pa.string()),
        ("title", pa.string()),
        ("tags_json", pa.string()),
        ("combo_status", pa.string()),
        ("end_ts_ms", pa.int64()),
        ("recv_ts_ns", pa.int64()),
        ("write_ts_ns", pa.int64()),
    ]
)

LEG_METADATA_SCHEMA = pa.schema(
    [
        ("leg_position_id", pa.string()),
        ("leg_condition_id", pa.string()),
        ("outcome_side", pa.string()),
        ("event_id", pa.string()),
        ("neg_risk_market_id", pa.string()),
        ("category", pa.string()),
        ("subtype", pa.string()),
        ("entity", pa.string()),
        ("direction_sign", pa.int32()),
        ("line_value", pa.float64()),
        ("slug", pa.string()),
        ("title", pa.string()),
        ("tags_json", pa.string()),
        ("combo_status", pa.string()),
        ("end_ts_ms", pa.int64()),
        ("is_live", pa.bool_()),
        ("half_split_prob", pa.float64()),
        ("recv_ts_ns", pa.int64()),
        ("write_ts_ns", pa.int64()),
    ]
)

LEG_SNAPSHOTS_SCHEMA = pa.schema(
    [
        ("leg_position_id", pa.string()),
        ("best_bid", pa.float64()),
        ("best_ask", pa.float64()),
        ("vwap_mid_100", pa.float64()),
        ("vwap_mid_250", pa.float64()),
        ("microprice", pa.float64()),
        ("bid_depth_100", pa.float64()),
        ("ask_depth_100", pa.float64()),
        ("spread", pa.float64()),
        ("last_trade_price", pa.float64()),
        ("tick_size", pa.float64()),
        ("book_age_ms", pa.float64()),
        ("ws_verified_ns", pa.int64()),
        ("trigger", pa.string()),
        ("exchange_ts_ms", pa.int64()),
        ("recv_ts_ns", pa.int64()),
        ("write_ts_ns", pa.int64()),
        ("conn_id", pa.string()),
    ]
)

RFQ_TRADES_SCHEMA = pa.schema(
    [
        ("rfq_id", pa.string()),
        ("requester_id", pa.string()),
        ("condition_id", pa.string()),
        ("leg_position_ids_json", pa.string()),
        ("direction", pa.string()),
        ("side", pa.string()),
        ("blended_price_e6", pa.int64()),
        ("size_e6", pa.int64()),
        ("executed_at_ms", pa.int64()),
        ("recv_ts_ns", pa.int64()),
        ("write_ts_ns", pa.int64()),
        ("conn_id", pa.string()),
        ("session_id", pa.string()),
    ]
)

QUOTE_LIFECYCLE_SCHEMA = pa.schema(
    [
        ("rfq_id", pa.string()),
        ("quote_id", pa.string()),
        ("revision", pa.int32()),
        ("stage", pa.string()),
        ("fair_price", pa.float64()),
        ("quoted_price_e6", pa.int64()),
        ("size_e6", pa.int64()),
        ("expected_edge_bps", pa.float64()),
        ("reason", pa.string()),
        ("explanation_json", pa.string()),
        ("ts_ns", pa.int64()),
        ("write_ts_ns", pa.int64()),
        ("session_id", pa.string()),
    ]
)

EXECUTIONS_SCHEMA = pa.schema(
    [
        ("rfq_id", pa.string()),
        ("quote_id", pa.string()),
        ("condition_id", pa.string()),
        ("direction", pa.string()),
        ("status", pa.string()),
        ("fill_price_e6", pa.int64()),
        ("fill_size_e6", pa.int64()),
        ("fair_price", pa.float64()),
        ("expected_edge_usd", pa.float64()),
        ("funding_source", pa.string()),
        ("tx_hash", pa.string()),
        ("mode", pa.string()),
        ("ts_ns", pa.int64()),
        ("write_ts_ns", pa.int64()),
        ("session_id", pa.string()),
    ]
)

SETTLEMENTS_SCHEMA = pa.schema(
    [
        ("condition_id", pa.string()),
        ("rfq_id", pa.string()),
        ("leg_position_ids_json", pa.string()),
        ("leg_outcomes_json", pa.string()),
        ("payout_yes", pa.float64()),
        ("payout_no", pa.float64()),
        ("settlement_mode", pa.string()),
        ("resolved_at_ms", pa.int64()),
        ("recv_ts_ns", pa.int64()),
        ("write_ts_ns", pa.int64()),
    ]
)

PROBE_QUOTES_SCHEMA = pa.schema(
    [
        ("probe_id", pa.string()),
        ("rfq_id", pa.string()),
        ("condition_id", pa.string()),
        ("leg_position_ids_json", pa.string()),
        ("leg_titles_json", pa.string()),
        ("leg_categories_json", pa.string()),
        ("leg_event_ids_json", pa.string()),
        ("n_legs", pa.int32()),
        ("category_bucket", pa.string()),
        ("dependence_class", pa.string()),
        ("direction", pa.string()),
        ("requested_value_e6", pa.int64()),
        ("status", pa.string()),
        ("error_code", pa.string()),
        ("mm_blended_price_e6", pa.int64()),
        ("mm_maker_amount_e6", pa.int64()),
        ("mm_taker_amount_e6", pa.int64()),
        ("mm_total_required_e6", pa.int64()),
        ("mm_net_receive_e6", pa.int64()),
        ("leg_probs_json", pa.string()),
        ("leg_spreads_json", pa.string()),
        ("leg_depths_100_json", pa.string()),
        ("leg_book_ages_ms_json", pa.string()),
        ("naive_indep_prob", pa.float64()),
        ("copula_fair_prob", pa.float64()),
        ("model_quote_price", pa.float64()),
        ("model_max_abs_corr", pa.float64()),
        ("implied_corr_rho", pa.float64()),
        ("mm_vs_indep_diff", pa.float64()),
        ("mm_vs_copula_diff", pa.float64()),
        ("ping_rtt_ms", pa.float64()),
        ("book_alignment_ms", pa.float64()),
        ("exchange_ts_ms", pa.int64()),
        ("recv_ts_ns", pa.int64()),
        ("write_ts_ns", pa.int64()),
        ("session_id", pa.string()),
    ]
)

TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "raw_messages": RAW_MESSAGES_SCHEMA,
    "feed_gaps": FEED_GAPS_SCHEMA,
    "rfq_requests": RFQ_REQUESTS_SCHEMA,
    "rfq_legs": RFQ_LEGS_SCHEMA,
    "leg_metadata": LEG_METADATA_SCHEMA,
    "leg_snapshots": LEG_SNAPSHOTS_SCHEMA,
    "rfq_trades": RFQ_TRADES_SCHEMA,
    "quote_lifecycle": QUOTE_LIFECYCLE_SCHEMA,
    "executions": EXECUTIONS_SCHEMA,
    "settlements": SETTLEMENTS_SCHEMA,
    "probe_quotes": PROBE_QUOTES_SCHEMA,
}

# Deduplication key columns per table.
# Keep-first vs keep-last is controlled by DEDUP_KEEP_LAST.
DEDUP_KEYS: dict[str, tuple[str, ...]] = {
    "raw_messages": ("stream", "conn_id", "recv_ts_ns", "msg_type", "payload_json"),
    "feed_gaps": ("session_id", "recv_ts_ns", "kind", "leg_position_ids_json"),
    "rfq_requests": ("rfq_id",),
    "rfq_legs": ("rfq_id", "leg_idx"),
    "leg_metadata": ("leg_position_id",),
    "leg_snapshots": ("leg_position_id", "recv_ts_ns", "trigger", "ws_verified_ns"),
    "rfq_trades": ("rfq_id",),
    "quote_lifecycle": ("rfq_id", "quote_id", "revision", "stage", "ts_ns"),
    "executions": ("rfq_id", "quote_id", "status", "ts_ns"),
    "settlements": ("condition_id",),
    "probe_quotes": ("probe_id",),
}

DEDUP_KEEP_LAST: frozenset[str] = frozenset({"leg_metadata", "settlements"})


def get_table_schema(table_name: str) -> pa.Schema:
    if table_name not in TABLE_SCHEMAS:
        raise KeyError(f"Unknown storage table: {table_name!r}")
    return TABLE_SCHEMAS[table_name]


def table_output_root(data_dir: str, table_name: str) -> str:
    layer = "raw" if table_name in RAW_TABLES else "normalized"
    return f"{data_dir}/{layer}/{table_name}"
