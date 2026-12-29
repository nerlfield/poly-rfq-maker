"""Tests for rotating JSONL spool, auth redaction, atomic Zstd Parquet compaction & crash recovery."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from poly_rfq.backtest.synthetic import generate_synthetic_dataset
from poly_rfq.storage.parquet_worker import ParquetCompactionWorker, load_parquet_table
from poly_rfq.storage.spool import RotatingJsonlSpool, redact_payload_for_storage


def test_auth_frame_redaction_and_outbound_exclusion(tmp_path: Path) -> None:
    sample = {
        "type": "auth",
        "auth": {"apiKey": "k_secret", "secret": "s_secret", "passphrase": "p_secret"},
        "identity": {"signer_address": "0x1234", "maker_address": "0x5678", "signature_type": 0},
        "success": True,
        "address": "0x1234",
    }
    redacted = redact_payload_for_storage(sample)
    serialized = json.dumps(redacted)
    for leaked in ("k_secret", "s_secret", "p_secret", "0x1234", "0x5678"):
        assert leaked not in serialized

    spool = RotatingJsonlSpool(tmp_path, rotate_minutes=5, min_free_gib=0.01)
    # Outbound auth frame must be completely skipped
    assert not spool.write_raw_frame(
        stream="rfq_ws",
        conn_id="c0",
        session_id="s0",
        msg_type="auth",
        payload=sample,
        recv_ts_ns=1_760_000_000_000_000_000,
        is_outbound_auth=True,
    )
    # Inbound auth response is redacted before write
    assert spool.write_raw_frame(
        stream="rfq_ws",
        conn_id="c0",
        session_id="s0",
        msg_type="auth",
        payload={"type": "auth", "success": True, "address": "0x1234", "role": "maker"},
        recv_ts_ns=1_760_000_000_000_000_000,
        is_outbound_auth=False,
    )
    spool.close()

    worker = ParquetCompactionWorker(tmp_path, rotate_minutes=5, min_free_gib=0.01)
    stats = worker.compact_once(include_current=True)
    assert stats.rows_written == 1
    tbl = load_parquet_table(tmp_path, "raw_messages")
    assert tbl.num_rows == 1
    assert "0x1234" not in tbl["payload_json"][0].as_py()


def test_parquet_compaction_dedup_partial_crash_recovery_and_atomic_publish(tmp_path: Path) -> None:
    ts_old_ns = 1_760_000_000_000_000_000
    ts_now_ns = ts_old_ns + 600 * 1_000_000_000  # 10 minutes later

    spool = RotatingJsonlSpool(tmp_path, rotate_minutes=5, min_free_gib=0.01, writer_tag="t1")
    for dup in range(3):
        spool.write(
            "rfq_trades",
            {
                "rfq_id": "rfq-dup-1",
                "requester_id": "req-1",
                "condition_id": "0xcond1",
                "leg_position_ids_json": '["1","2"]',
                "direction": "BUY",
                "side": "YES",
                "blended_price_e6": 350_000,
                "size_e6": 100_000_000,
                "executed_at_ms": 1_760_000_001_000,
                "recv_ts_ns": ts_old_ns + dup,
                "conn_id": "c0",
                "session_id": "s0",
            },
            ts_ns=ts_old_ns,
        )
    spool.close()

    # Simulate an unclean crash leaving a truncated non-newline tail line in the spool file
    jsonl_files = list((tmp_path / "_live" / "rfq_trades").glob("*.jsonl"))
    assert len(jsonl_files) == 1
    with jsonl_files[0].open("ab") as fh:
        fh.write(b'{"rfq_id":"rfq-truncated-crash","blended_price_e6":12')  # no newline

    worker = ParquetCompactionWorker(tmp_path, rotate_minutes=5, batch_rows=2, min_free_gib=0.01)
    stats = worker.compact_once(include_current=False, now_ns=ts_now_ns)

    assert stats.files_processed == 1
    assert stats.rows_written == 1  # 3 duplicates collapsed to 1
    assert stats.rows_deduped == 2
    assert stats.partial_tails_saved == 1

    # Source .jsonl deleted, .partial crash tail preserved, no stray .tmp files
    assert not jsonl_files[0].exists()
    partial_files = list((tmp_path / "_live" / "rfq_trades").glob("*.partial"))
    assert len(partial_files) == 1
    assert b"rfq-truncated-crash" in partial_files[0].read_bytes()
    assert list(tmp_path.rglob("*.tmp")) == []

    # Parquet file is valid Zstd compressed and matches schema
    pq_files = list((tmp_path / "normalized" / "rfq_trades").rglob("*.parquet"))
    assert len(pq_files) == 1
    meta = pq.read_metadata(pq_files[0])
    assert meta.row_group(0).column(0).compression.upper() == "ZSTD"
    tbl = load_parquet_table(tmp_path, "rfq_trades")
    assert tbl.num_rows == 1
    assert tbl["rfq_id"][0].as_py() == "rfq-dup-1"


def test_disk_space_guard_pauses_gracefully(tmp_path: Path) -> None:
    # Absurdly high min_free_gib forces pause without deleting any data
    spool = RotatingJsonlSpool(tmp_path, rotate_minutes=5, min_free_gib=1e9)
    assert spool.paused_low_disk is True
    ok = spool.write(
        "rfq_trades",
        {
            "rfq_id": "rfq-1",
            "requester_id": "req-1",
            "condition_id": "0x1",
            "leg_position_ids_json": "[]",
            "direction": "BUY",
            "side": "YES",
            "blended_price_e6": 500_000,
            "size_e6": 1_000_000,
            "executed_at_ms": 1,
            "recv_ts_ns": 1,
            "conn_id": "c",
            "session_id": "s",
        },
        ts_ns=1_760_000_000_000_000_000,
    )
    assert not ok
    assert spool.records_dropped_low_disk == 1
    spool.close()

    worker = ParquetCompactionWorker(tmp_path, rotate_minutes=5, min_free_gib=1e9)
    stats = worker.compact_once(include_current=True)
    assert stats.paused_low_disk is True


def test_synthetic_generator_round_trip(tmp_path: Path) -> None:
    summary = generate_synthetic_dataset(tmp_path, seed=7, n_rfqs=40, duration_hours=2.0)
    assert summary.n_rfqs == 40
    assert summary.n_settlements > 0
    assert load_parquet_table(tmp_path, "rfq_requests").num_rows == 40
    assert load_parquet_table(tmp_path, "rfq_legs").num_rows >= 80
    assert load_parquet_table(tmp_path, "leg_snapshots").num_rows == summary.n_snapshots
    assert load_parquet_table(tmp_path, "settlements").num_rows == summary.n_settlements
    assert load_parquet_table(tmp_path, "raw_messages").num_rows == 40


async def test_rfq_ws_auth_ping_pong_dedup_and_reconnect() -> None:
    import asyncio

    import websockets

    from poly_rfq.config import FeedsConfig, PolymarketCredentials
    from poly_rfq.feeds.rfq_ws import CombosRFQListener
    from poly_rfq.types import RFQRequest, RFQTrade

    conn_attempts = 0
    pong_received = asyncio.Event()
    received_reqs: list[RFQRequest] = []
    received_trades: list[RFQTrade] = []

    async def mock_handler(ws: object) -> None:
        nonlocal conn_attempts
        conn_attempts += 1
        raw_auth = await asyncio.wait_for(ws.recv(), timeout=5.0)  # type: ignore[attr-defined]
        auth_msg = json.loads(raw_auth)
        assert auth_msg["type"] == "auth"
        await ws.send(json.dumps({"type": "auth", "success": True, "role": "maker"}))  # type: ignore[attr-defined]

        # Server protocol-level PING with b"rfq" payload -> client must echo PONG(b"rfq")
        pong_waiter = await ws.ping(b"rfq")  # type: ignore[attr-defined]
        await asyncio.wait_for(pong_waiter, timeout=3.0)
        pong_received.set()

        # Send RFQ_REQUEST (string submission_deadline on attempt 1; duplicate + new on attempt 2)
        await ws.send(  # type: ignore[attr-defined]
            json.dumps(
                {
                    "type": "RFQ_REQUEST",
                    "rfq_id": "rfq-1",
                    "requestor_public_id": "req-a",
                    "leg_position_ids": ["111", "222"],
                    "condition_id": "0xcombo1",
                    "yes_position_id": "901",
                    "no_position_id": "902",
                    "direction": "BUY",
                    "side": "YES",
                    "requested_size": {"unit": "notional", "value_e6": "50000000"},
                    "submission_deadline": "1760000000400",
                }
            )
        )
        # Replay duplicate RFQ_TRADE twice
        trade_msg = {
            "type": "RFQ_TRADE",
            "rfq_id": "rfq-1",
            "requester_id": "req-a",
            "condition_id": "0xcombo1",
            "leg_position_ids": ["111", "222"],
            "direction": "BUY",
            "side": "YES",
            "price_e6": "340000",
            "size_e6": "147058823",
            "executed_at": 1760000002000,
        }
        await ws.send(json.dumps(trade_msg))  # type: ignore[attr-defined]
        await ws.send(json.dumps(trade_msg))  # type: ignore[attr-defined]

        if conn_attempts == 1:
            await asyncio.sleep(0.05)
            await ws.close(code=1011, reason="simulated drop")  # type: ignore[attr-defined]
            return

        # Second connection sends a fresh RFQ_REQUEST
        await ws.send(  # type: ignore[attr-defined]
            json.dumps(
                {
                    "type": "RFQ_REQUEST",
                    "rfq_id": "rfq-2",
                    "requestor_public_id": "req-b",
                    "leg_position_ids": ["111", "333"],
                    "condition_id": "0xcombo2",
                    "yes_position_id": "903",
                    "no_position_id": "904",
                    "direction": "SELL",
                    "side": "YES",
                    "requested_size": {"unit": "shares", "value_e6": "20000000"},
                    "submission_deadline": 1760000005400,
                }
            )
        )
        await asyncio.sleep(0.2)

    async with websockets.serve(mock_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = FeedsConfig(
            rfq_ws_url=f"ws://127.0.0.1:{port}",
            reconnect_min_backoff_s=0.05,
            reconnect_max_backoff_s=0.1,
        )
        creds = PolymarketCredentials(
            api_key="k",
            api_secret="c2VjcmV0",
            api_passphrase="p",
            signer_address="0x0000000000000000000000000000000000000001",
            maker_address="0x0000000000000000000000000000000000000001",
        )
        done = asyncio.Event()

        def on_req(req: RFQRequest) -> None:
            received_reqs.append(req)
            if len(received_reqs) >= 2:
                done.set()

        from poly_rfq.feeds.health import FeedHealth

        gaps = []
        health = FeedHealth("local-rfq")
        listener = CombosRFQListener(
            cfg,
            creds,
            health=health,
            on_gap=gaps.append,
            on_rfq_request=on_req,
            on_rfq_trade=received_trades.append,
        )
        task = asyncio.create_task(listener.run())
        await asyncio.wait_for(done.wait(), timeout=5.0)
        listener.stop()
        await asyncio.wait_for(task, timeout=3.0)

    assert pong_received.is_set()
    restored = [row for row in health.events if row["event"] == "authenticated"]
    assert len(restored) >= 2 and restored[1]["gap_ms"] >= 0
    assert any(row.get("close_code") == 1011 for row in health.events)
    assert "c2VjcmV0" not in str(health.events)
    assert len(gaps) == 1
    assert conn_attempts >= 2
    assert [r.rfq_id for r in received_reqs] == ["rfq-1", "rfq-2"]
    assert received_reqs[0].submission_deadline_ms == 1760000000400
    assert len(received_trades) == 1
    assert listener.trades_deduped >= 2


async def test_rfq_ws_fatal_auth_error_exits() -> None:
    import asyncio

    import pytest
    import websockets

    from poly_rfq.config import FeedsConfig, PolymarketCredentials
    from poly_rfq.feeds.rfq_ws import CombosRFQListener, FatalAuthError

    async def reject_handler(ws: object) -> None:
        await ws.recv()  # type: ignore[attr-defined]
        await ws.send(  # type: ignore[attr-defined]
            json.dumps({"type": "RFQ_ERROR", "code": "UNAUTHORIZED_ROLE", "error": "not a maker"})
        )

    async with websockets.serve(reject_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = FeedsConfig(rfq_ws_url=f"ws://127.0.0.1:{port}")
        creds = PolymarketCredentials(
            api_key="k",
            api_secret="c2VjcmV0",
            api_passphrase="p",
            signer_address="0x0000000000000000000000000000000000000001",
            maker_address="0x0000000000000000000000000000000000000001",
        )
        listener = CombosRFQListener(cfg, creds)
        with pytest.raises(FatalAuthError):
            await asyncio.wait_for(listener.run(), timeout=3.0)


async def test_clob_ws_book_vwap_mapping_and_nan_guard() -> None:
    import asyncio

    import pytest
    import websockets

    from poly_rfq.config import FeedsConfig
    from poly_rfq.feeds.catalog import MarketCatalog
    from poly_rfq.feeds.clob_ws import ClobMarketListener
    from poly_rfq.types import LegMeta

    catalog = MarketCatalog()
    catalog.upsert_leg(
        LegMeta(leg_position_id="pos_v3_1", leg_condition_id="0xc1", title="Test Leg"),
        clob_token_id="clob_tok_1",
    )

    got_book = asyncio.Event()
    raw_frames: list[tuple[str, str]] = []

    async def clob_handler(ws: object) -> None:
        sub_raw = await asyncio.wait_for(ws.recv(), timeout=3.0)  # type: ignore[attr-defined]
        sub = json.loads(sub_raw)
        assert "clob_tok_1" in sub["assets_ids"]
        # Intentionally unsorted bids/asks plus a NaN poison entry
        await ws.send(  # type: ignore[attr-defined]
            json.dumps(
                [
                    {
                        "asset_id": "clob_tok_1",
                        "timestamp": "1760000000000",
                        "bids": [
                            {"price": "0.40", "size": "500"},
                            {"price": "0.49", "size": "300"},
                            {"price": "NaN", "size": "100"},
                        ],
                        "asks": [
                            {"price": "0.60", "size": "500"},
                            {"price": "0.51", "size": "300"},
                        ],
                    }
                ]
            )
        )
        await asyncio.sleep(0.2)

    async with websockets.serve(clob_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = FeedsConfig(clob_ws_url=f"ws://127.0.0.1:{port}", clob_ws_ping_interval_s=5.0)
        from poly_rfq.feeds.health import FeedHealth

        health = FeedHealth("local-clob")
        listener = ClobMarketListener(
            cfg,
            catalog,
            health=health,
            on_raw_message=lambda s, c, t, p, r, e, rfq: raw_frames.append((s, t)),
            on_book_update=lambda _b: got_book.set(),
        )
        listener.request_subscribe_position_ids(["pos_v3_1"])
        task = asyncio.create_task(listener.run())
        await asyncio.wait_for(got_book.wait(), timeout=3.0)
        book = listener.get_leg_book("pos_v3_1")
        listener.stop()
        await asyncio.wait_for(task, timeout=3.0)

    assert any(row["event"] == "snapshots_complete" for row in health.events)
    assert listener.get_leg_book("pos_v3_1") is None
    assert book is not None
    assert book.best_bid == pytest.approx(0.49)
    assert book.best_ask == pytest.approx(0.51)
    assert book.vwap_mid_100 == pytest.approx(0.50)
    assert book.microprice == pytest.approx(0.50)
    assert raw_frames and raw_frames[0][0] == "clob_ws"


async def test_catalog_pending_leg_resolution_and_settlement_poller() -> None:
    import httpx

    from poly_rfq.config import FeedsConfig
    from poly_rfq.feeds.catalog import CatalogClient, MarketCatalog
    from poly_rfq.types import LegMeta, Settlement

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "markets": [
                    {
                        "conditionId": "0xleg1",
                        "positionIds": ["p1_yes", "p1_no"],
                        "clobTokenIds": '["c1_yes", "c1_no"]',
                        "outcomes": '["Yes", "No"]',
                        "outcomePrices": '["0.5", "0.5"]',
                        "slug": "nfl-kc-buf-over-48-5",
                        "question": "Chiefs vs Bills Over 48.5",
                        "sportsMarketType": "totals",
                        "comboStatus": "pending",
                        "closed": True,
                        "events": [{"id": "evt_nfl_1", "seriesSlug": "nfl"}],
                    },
                    {
                        "conditionId": "0xleg2",
                        "positionIds": ["p2_yes", "p2_no"],
                        "clobTokenIds": '["c2_yes", "c2_no"]',
                        "outcomes": '["Yes", "No"]',
                        "outcomePrices": '["1", "0"]',
                        "slug": "nfl-kc-win",
                        "question": "Chiefs to win",
                        "sportsMarketType": "moneyline",
                        "comboStatus": "enabled",
                        "closed": True,
                        "events": [{"id": "evt_nfl_1", "seriesSlug": "nfl"}],
                    },
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        catalog = MarketCatalog()
        settlements: list[Settlement] = []
        client = CatalogClient(
            FeedsConfig(),
            catalog,
            on_settlement=settlements.append,
            http_client=http_client,
        )
        resolved = await client.resolve_position_ids(["p1_yes", "p2_yes"])
        assert len(resolved) == 4
        assert catalog.get_clob_token_id("p1_yes") == "c1_yes"
        assert catalog.get_leg("p1_yes") is not None
        assert catalog.get_leg("p1_yes").combo_status == "pending"  # type: ignore[union-attr]

        catalog.register_combo("0xcombo_half", ("p1_yes", "p2_yes"))
        emitted = await client.poll_settlements()
        assert len(emitted) == 1
        assert emitted[0].payout_yes == 0.5
        assert emitted[0].payout_no == 0.5
        assert emitted[0].settlement_mode == "PARTIAL_50_50"

        # Real-time CLOB WS market_resolved immediately settles tracked combo
        catalog.upsert_leg(
            LegMeta(leg_position_id="p3_yes", leg_condition_id="0xc3"), clob_token_id="c3_yes"
        )
        catalog.upsert_leg(
            LegMeta(leg_position_id="p3_no", leg_condition_id="0xc3"), clob_token_id="c3_no"
        )
        catalog.register_combo("0xcombo_rt", ("p2_yes", "p3_yes"), priority=True)
        rt_emitted = client.record_clob_market_resolved(
            {"assets_ids": ["c3_yes", "c3_no"], "winning_asset_id": "c3_yes"},
            recv_ts_ns=1_760_000_100_000_000_000,
        )
        assert len(rt_emitted) == 1
        assert rt_emitted[0].payout_yes == 1.0
        assert rt_emitted[0].settlement_mode == "BINARY"


async def test_clob_bbo_update_multi_socket_sharding_and_parquet_grace_period(
    tmp_path: Path,
) -> None:
    import asyncio

    import pytest
    import websockets

    from poly_rfq.config import FeedsConfig
    from poly_rfq.feeds.catalog import MarketCatalog
    from poly_rfq.feeds.clob_ws import ClobMarketListener, OrderBookState
    from poly_rfq.types import LegMeta

    # 1. OrderBookState honors best_bid_ask updates even after a full L2 book snapshot
    ob = OrderBookState("p1", "c1")
    ob.apply_book_snapshot(
        [{"price": "0.40", "size": "100"}],
        [{"price": "0.60", "size": "100"}],
        exchange_ts_ms=1000,
        recv_ts_ns=1_000_000_000,
        conn_id="c0",
    )
    ob.apply_best_bid_ask(0.48, 0.52, exchange_ts_ms=2000, recv_ts_ns=2_000_000_000, conn_id="c0")
    lb = ob.to_leg_book()
    assert lb.best_bid == pytest.approx(0.48)
    assert lb.best_ask == pytest.approx(0.52)
    assert lb.microprice == pytest.approx(0.50)

    # Unknown side in apply_price_change must NOT corrupt asks
    ob.apply_price_change(
        side="UNKNOWN",
        price=0.50,
        size=999.0,
        exchange_ts_ms=3000,
        recv_ts_ns=3_000_000_000,
        conn_id="c0",
    )
    assert 0.50 not in ob.asks

    # 2. Multi-socket sharding + chunk 0 uses type=market, chunk 1+ uses operation=subscribe
    catalog = MarketCatalog()
    for i in range(5):
        catalog.upsert_leg(
            LegMeta(leg_position_id=f"p_{i}", leg_condition_id=f"0xc{i}"),
            clob_token_id=f"tok_{i}",
        )

    sub_frames: list[dict[str, object]] = []
    got_all = asyncio.Event()

    async def sharded_handler(ws: object) -> None:
        try:
            async for raw in ws:  # type: ignore[attr-defined]
                if raw == "PING":
                    await ws.send("PONG")  # type: ignore[attr-defined]
                    continue
                msg = json.loads(raw)
                sub_frames.append(msg)
                if len(sub_frames) >= 3:
                    got_all.set()
        except Exception:
            pass

    async with websockets.serve(sharded_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = FeedsConfig(
            clob_ws_url=f"ws://127.0.0.1:{port}",
            clob_ws_tokens_per_socket=3,
            clob_ws_max_sockets=2,
            clob_ws_max_tracked_legs=6,
            clob_ws_subscribe_batch_size=2,
        )
        listener = ClobMarketListener(cfg, catalog)
        listener.request_subscribe_position_ids([f"p_{i}" for i in range(5)])
        assert listener.active_shard_count == 2
        task = asyncio.create_task(listener.run())
        await asyncio.wait_for(got_all.wait(), timeout=3.0)
        listener.stop()
        await asyncio.wait_for(task, timeout=3.0)

    # Verify shard 0 split 3 tokens into chunk0 (type="market") + chunk1 (operation="subscribe")
    assert any(m.get("type") == "market" for m in sub_frames)
    assert any(m.get("operation") == "subscribe" for m in sub_frames)

    # 3. ParquetCompactionWorker close_grace_seconds protects closed buckets during rotation boundary
    bucket_start_ns = 1_760_000_100_000_000_000  # inside 5m bucket
    spool = RotatingJsonlSpool(tmp_path, rotate_minutes=5, min_free_gib=0.01)
    spool.write(
        "rfq_trades",
        {
            "rfq_id": "grace-1",
            "requester_id": "u",
            "condition_id": "0x1",
            "leg_position_ids_json": "[]",
            "direction": "BUY",
            "side": "YES",
            "blended_price_e6": 300_000,
            "size_e6": 10_000_000,
            "executed_at_ms": 1_760_000_101_000,
            "recv_ts_ns": bucket_start_ns,
            "conn_id": "c",
            "session_id": "s",
        },
        ts_ns=bucket_start_ns,
    )
    spool.close()
    worker = ParquetCompactionWorker(
        tmp_path, rotate_minutes=5, min_free_gib=0.01, close_grace_seconds=20.0
    )
    # 5 seconds after bucket close (< 20s grace) -> skipped cleanly
    bucket_end_ns = ((bucket_start_ns // 1_000_000_000 // 300) + 1) * 300 * 1_000_000_000
    st_early = worker.compact_once(include_current=False, now_ns=bucket_end_ns + 5_000_000_000)
    assert st_early.files_processed == 0 and st_early.files_skipped_active == 1
    # 25 seconds after bucket close (> 20s grace) -> compacted cleanly
    st_ready = worker.compact_once(include_current=False, now_ns=bucket_end_ns + 25_000_000_000)
    assert st_ready.files_processed == 1 and st_ready.rows_written == 1


async def test_clob_ws_auto_unsubscribes_and_evicts_book_on_market_resolved() -> None:
    import asyncio

    import websockets

    from poly_rfq.config import FeedsConfig
    from poly_rfq.feeds.catalog import MarketCatalog
    from poly_rfq.feeds.clob_ws import ClobMarketListener
    from poly_rfq.types import LegMeta

    catalog = MarketCatalog()
    catalog.upsert_leg(
        LegMeta(leg_position_id="pos_res_yes", leg_condition_id="0xcond_res"),
        clob_token_id="tok_res_yes",
    )
    catalog.upsert_leg(
        LegMeta(leg_position_id="pos_res_no", leg_condition_id="0xcond_res"),
        clob_token_id="tok_res_no",
    )
    catalog.upsert_leg(
        LegMeta(leg_position_id="pos_live_yes", leg_condition_id="0xcond_live"),
        clob_token_id="tok_live_yes",
    )

    unsub_frames: list[dict[str, object]] = []
    got_unsub = asyncio.Event()
    snap_seen_before_evict: list[bool] = []

    async def ws_handler(ws: object) -> None:
        try:
            first = await ws.recv()  # type: ignore[attr-defined]
            assert "assets_ids" in first
            # Send active book snapshot first
            await ws.send(  # type: ignore[attr-defined]
                json.dumps(
                    {
                        "event_type": "book",
                        "asset_id": "tok_res_yes",
                        "timestamp": 1_760_000_000_000,
                        "bids": [{"price": "0.60", "size": "200"}],
                        "asks": [{"price": "0.62", "size": "200"}],
                    }
                )
            )
            await asyncio.sleep(0.05)
            # Then send market_resolved for 0xcond_res
            await ws.send(  # type: ignore[attr-defined]
                json.dumps(
                    {
                        "event_type": "market_resolved",
                        "market": "0xcond_res",
                        "assets_ids": ["tok_res_yes", "tok_res_no"],
                        "winning_asset_id": "tok_res_yes",
                        "timestamp": 1_760_000_005_000,
                    }
                )
            )
            async for raw in ws:  # type: ignore[attr-defined]
                if raw == "PING":
                    await ws.send("PONG")  # type: ignore[attr-defined]
                    continue
                msg = json.loads(raw)
                if msg.get("operation") == "unsubscribe":
                    unsub_frames.append(msg)
                    got_unsub.set()
        except Exception:
            pass

    async with websockets.serve(ws_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = FeedsConfig(
            clob_ws_url=f"ws://127.0.0.1:{port}",
            clob_ws_tokens_per_socket=10,
            clob_ws_max_sockets=1,
            clob_ws_max_tracked_legs=10,
        )

        listener_ref: list[ClobMarketListener] = []

        def on_resolved(_cond_id: str, _ev: dict[str, object], _ts: int) -> None:
            # Book MUST still be accessible inside callback for final on-demand snapshot!
            snap_seen_before_evict.append(listener_ref[0].get_leg_book("pos_res_yes") is not None)

        listener = ClobMarketListener(cfg, catalog, on_market_resolved=on_resolved)
        listener_ref.append(listener)
        listener.request_subscribe_position_ids(["pos_res_yes", "pos_res_no", "pos_live_yes"])
        assert listener.subscribed_token_count == 3

        task = asyncio.create_task(listener.run())
        await asyncio.wait_for(got_unsub.wait(), timeout=3.0)
        listener.stop()
        await asyncio.wait_for(task, timeout=3.0)

    assert snap_seen_before_evict == [True]
    unsub_ids = {t for frame in unsub_frames for t in frame.get("assets_ids", [])}  # type: ignore[union-attr]
    assert {"tok_res_yes", "tok_res_no"}.issubset(unsub_ids)
    assert listener.subscribed_token_count == 1  # Only pos_live_yes remains!
    assert listener.get_leg_book("pos_res_yes") is None  # Evicted from RAM!
    assert listener.unsubscribed_resolved == 2
    # Attempting to re-subscribe resolved tokens is permanently ignored
    assert listener.request_subscribe_position_ids(["pos_res_yes", "pos_res_no"]) == 0
