"""Tests for RequesterBotFilter, non-executing TakerProbeClient, implied correlation & regional latency."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import websockets

from poly_rfq.backtest.metrics import (
    build_three_way_benchmark,
    run_regional_latency_sweep,
)
from poly_rfq.backtest.replay import ReplayEngine, load_replay_dataset
from poly_rfq.backtest.synthetic import generate_synthetic_dataset
from poly_rfq.config import (
    AppConfig,
    FeedsConfig,
    PolymarketCredentials,
    load_config,
    load_stress_scenarios,
)
from poly_rfq.execution.rate_limit import RequesterBotFilter, build_requester_bot_filter
from poly_rfq.feeds.catalog import MarketCatalog
from poly_rfq.feeds.rfq_ws import CombosRFQListener
from poly_rfq.feeds.taker_probe import (
    ComboProbeSpec,
    RequesterEligibilityError,
    RequesterRateLimiter,
    TakerProbeClient,
    build_diverse_probe_plan,
    build_requester_create_payload,
    validate_requester_eligibility,
)
from poly_rfq.pricing.correlation import (
    CorrelationEstimator,
    RecurrentEventCorrelationTracker,
    copula_joint_probability,
    extract_recurrent_template,
    recover_implied_correlation,
)
from poly_rfq.storage.parquet_worker import (
    count_parquet_rows,
    ingest_external_bar_archive,
    load_parquet_table,
)
from poly_rfq.types import LegBook, LegMeta, RFQRequest, RFQTrade, Settlement


def test_requester_bot_filter_sliding_window_exp_backoff_cap_and_persistence(
    tmp_path: Path,
) -> None:
    state_file = tmp_path / "data" / "requester_bot_bans.json"
    bf = RequesterBotFilter(
        max_requests_per_window=5,
        window_s=60.0,
        initial_ban_s=300.0,
        backoff_base=2.0,
        max_ban_s=259_200.0,  # 3 days (72h)
        max_tracked_requesters=100,
        state_path=state_file,
        autosave_interval_s=0.0,
    )

    t0 = 1_760_000_000.0
    # Empty requester_id is never globally banned
    for i in range(10):
        assert bf.allow("", now_s=t0 + i) is True

    # Normal human: 5 requests within 60s -> all allowed; 6th at t0+60.0 evicts t0 -> still allowed
    for i in range(5):
        assert bf.allow("human_1", now_s=t0 + i * 10.0) is True
    assert bf.allow("human_1", now_s=t0 + 60.0) is True
    assert bf.is_banned("human_1", now_s=t0 + 60.0) is False

    # Bot: 5 requests allowed, 6th inside 60s triggers Strike 1 (300s ban)
    for i in range(5):
        assert bf.allow("bot_1", now_s=t0 + i * 2.0) is True
    assert bf.allow("bot_1", now_s=t0 + 10.0) is False
    rec1 = bf.get_ban_info("bot_1")
    assert rec1 is not None
    assert rec1.strikes == 1
    assert rec1.last_ban_duration_s == pytest.approx(300.0)
    assert bf.is_banned("bot_1", now_s=t0 + 100.0) is True

    # Spamming while already banned is dropped WITHOUT inflating strikes during the same ban
    for k in range(20):
        assert bf.allow("bot_1", now_s=t0 + 15.0 + k * 0.1) is False
    rec1_after = bf.get_ban_info("bot_1")
    assert rec1_after is not None and rec1_after.strikes == 1
    assert bf.requests_dropped == 21
    assert state_file.exists()

    # Restart persistence: reload in fresh instance; active ban & strike count preserved
    bf2 = RequesterBotFilter(
        max_requests_per_window=5,
        window_s=60.0,
        initial_ban_s=300.0,
        backoff_base=2.0,
        max_ban_s=259_200.0,
        state_path=state_file,
        autosave_interval_s=0.0,
        now_s=t0 + 150.0,
    )
    assert bf2.is_banned("bot_1", now_s=t0 + 200.0) is True
    assert bf2.allow("bot_1", now_s=t0 + 200.0) is False

    # Reload far past strike_reset_s prunes stale expired records cleanly
    bf_pruned = RequesterBotFilter(
        max_requests_per_window=5,
        window_s=60.0,
        initial_ban_s=300.0,
        backoff_base=2.0,
        max_ban_s=259_200.0,
        state_path=state_file,
        now_s=t0 + 30 * 86_400.0,
    )
    assert bf_pruned.get_ban_info("bot_1") is None

    # After Strike 1 expires (t0 + 311s), bot breaches again -> Strike 2 = 600s, Strike 3 = 1200s, ..., capped at 3 days!
    t_cur = t0 + 315.0
    expected_durations = [
        600.0,
        1200.0,
        2400.0,
        4800.0,
        9600.0,
        19200.0,
        38400.0,
        76800.0,
        153600.0,
        259200.0,
        259200.0,
    ]
    for exp_dur in expected_durations:
        for j in range(5):
            assert bf2.allow("bot_1", now_s=t_cur + j) is True
        assert bf2.allow("bot_1", now_s=t_cur + 5.0) is False
        rec = bf2.get_ban_info("bot_1")
        assert rec is not None
        assert rec.last_ban_duration_s == pytest.approx(exp_dur)
        t_cur = rec.ban_until_s + 5.0

    # Corrupt state file must load gracefully without crashing
    corrupt_path = tmp_path / "corrupt_bans.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    bf_corrupt = RequesterBotFilter(state_path=corrupt_path)
    assert bf_corrupt.active_bans_count() == 0

    # Config helper honors bot_filter_enabled=False
    fcfg = FeedsConfig(bot_filter_enabled=False)
    assert build_requester_bot_filter(fcfg, tmp_path) is None
    fcfg_on = FeedsConfig(bot_filter_enabled=True)
    bf_on = build_requester_bot_filter(fcfg_on, tmp_path)
    assert (
        bf_on is not None
        and bf_on.max_requests_per_window == 30
        and bf_on.min_trade_conversion == pytest.approx(0.002)
        and bf_on.max_ban_s == pytest.approx(259_200.0)
    )

    # Causal trade conversion protects active traders above 30 rpm while banning 0-trade scrapers
    bf_conv = RequesterBotFilter(max_requests_per_window=5, window_s=60.0, min_trade_conversion=0.05)
    for i in range(5):
        assert bf_conv.allow("real_trader", now_s=t0 + i) is True
    bf_conv.record_trade("real_trader", now_s=t0 + 5.0)
    assert bf_conv.allow("real_trader", now_s=t0 + 5.5) is True  # 1/6 = 16.7% >= 5% -> protected
    for i in range(5):
        assert bf_conv.allow("zero_trade_bot", now_s=t0 + i) is True
    assert bf_conv.allow("zero_trade_bot", now_s=t0 + 5.5) is False  # 0/6 < 5% -> banned


async def test_rfq_ws_bot_filter_drops_before_raw_and_normalized_logging(tmp_path: Path) -> None:
    """Banned requester's RFQ_REQUEST frames must NOT hit on_raw_message, on_rfq_request, or on_message."""
    raw_frames: list[tuple[str, str]] = []
    processed_reqs: list[RFQRequest] = []
    processed_trades: list[RFQTrade] = []
    all_msgs: list[dict[str, object]] = []

    done = asyncio.Event()

    async def mock_handler(ws: object) -> None:
        await asyncio.wait_for(ws.recv(), timeout=5.0)  # type: ignore[attr-defined]
        await ws.send(json.dumps({"type": "auth", "success": True, "role": "maker"}))  # type: ignore[attr-defined]

        # Bot sends 9 distinct RFQs in rapid succession: first 5 pass, 6..9 dropped completely!
        for i in range(9):
            await ws.send(  # type: ignore[attr-defined]
                json.dumps(
                    {
                        "type": "RFQ_REQUEST",
                        "rfq_id": f"bot-rfq-{i}",
                        "requestor_public_id": "spam_bot_99",
                        "leg_position_ids": ["111", "222"],
                        "condition_id": "0xcombo1",
                        "yes_position_id": "901",
                        "no_position_id": "902",
                        "direction": "BUY",
                        "side": "YES",
                        "requested_size": {"unit": "notional", "value_e6": "10000000"},
                        "submission_deadline": 1760000000400 + i * 100,
                    }
                )
            )

        # Legitimate requester sends 3 unique RFQs, with a duplicate rfq_id copy (dual-conn simulation)
        for rfq_id in ("legit-1", "legit-1", "legit-2", "legit-3"):
            await ws.send(  # type: ignore[attr-defined]
                json.dumps(
                    {
                        "type": "RFQ_REQUEST",
                        "rfq_id": rfq_id,
                        "requestor_public_id": "legit_user",
                        "leg_position_ids": ["111", "333"],
                        "condition_id": "0xcombo2",
                        "yes_position_id": "903",
                        "no_position_id": "904",
                        "direction": "BUY",
                        "side": "YES",
                        "requested_size": {"unit": "notional", "value_e6": "20000000"},
                        "submission_deadline": 1760000002400,
                    }
                )
            )

        # Confirmed RFQ_TRADE from even a banned requester MUST still be preserved for clearing benchmarks
        await ws.send(  # type: ignore[attr-defined]
            json.dumps(
                {
                    "type": "RFQ_TRADE",
                    "rfq_id": "bot-rfq-0",
                    "requester_id": "spam_bot_99",
                    "condition_id": "0xcombo1",
                    "leg_position_ids": ["111", "222"],
                    "direction": "BUY",
                    "side": "YES",
                    "price_e6": "345000",
                    "size_e6": "30000000",
                    "executed_at": 1760000003000,
                }
            )
        )
        await asyncio.sleep(0.2)

    bf = RequesterBotFilter(
        max_requests_per_window=5,
        window_s=60.0,
        initial_ban_s=300.0,
        max_ban_s=259_200.0,
        state_path=tmp_path / "bans.json",
    )

    async with websockets.serve(mock_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = FeedsConfig(rfq_ws_url=f"ws://127.0.0.1:{port}")
        creds = PolymarketCredentials(
            api_key="k",
            api_secret="c2VjcmV0",
            api_passphrase="p",
            signer_address="0x0000000000000000000000000000000000000001",
            maker_address="0x0000000000000000000000000000000000000001",
        )

        def on_trade(tr: RFQTrade) -> None:
            processed_trades.append(tr)
            done.set()

        listener = CombosRFQListener(
            cfg,
            creds,
            on_rfq_request=processed_reqs.append,
            on_rfq_trade=on_trade,
            on_raw_message=lambda _s, _c, mt, _p, _r, _e, rid: raw_frames.append((mt, rid)),
            on_message=lambda msg, _r, _c: all_msgs.append(msg),
            bot_filter=bf,
        )
        task = asyncio.create_task(listener.run())
        await asyncio.wait_for(done.wait(), timeout=5.0)
        listener.stop()
        await asyncio.wait_for(task, timeout=3.0)

    # Exactly 5 from bot + 3 unique from legit_user processed; 4 from bot dropped BEFORE raw & normalized logging
    assert [r.rfq_id for r in processed_reqs] == [
        "bot-rfq-0",
        "bot-rfq-1",
        "bot-rfq-2",
        "bot-rfq-3",
        "bot-rfq-4",
        "legit-1",
        "legit-2",
        "legit-3",
    ]
    assert listener.rfq_dropped_bot == 4
    assert listener.bot_active_bans == 1
    assert len(processed_trades) == 1
    # None of the dropped RFQs (bot-rfq-5..8) appear in raw_frames OR all_msgs!
    raw_rfq_ids = {rid for mt, rid in raw_frames if mt == "RFQ_REQUEST"}
    msg_rfq_ids = {str(m.get("rfq_id")) for m in all_msgs if m.get("type") == "RFQ_REQUEST"}
    for dropped_id in ("bot-rfq-5", "bot-rfq-6", "bot-rfq-7", "bot-rfq-8"):
        assert dropped_id not in raw_rfq_ids
        assert dropped_id not in msg_rfq_ids
    # Legitimate user's duplicate wire copy did NOT ban them
    assert bf.is_banned("legit_user") is False


async def test_taker_probe_eligibility_rate_limit_and_mocked_parquet_capture(
    tmp_path: Path,
) -> None:
    # 1. EOA (signature_type=0) rejected with actionable error before any HTTP call
    eoa_creds = PolymarketCredentials(
        api_key="k",
        api_secret="c2VjcmV0",
        api_passphrase="p",
        address="0x0000000000000000000000000000000000000001",
        signer_address="0x0000000000000000000000000000000000000001",
        maker_address="0x0000000000000000000000000000000000000001",
        signature_type=0,
    )
    ok_eoa, msg_eoa = validate_requester_eligibility(eoa_creds)
    assert ok_eoa is False
    assert "UNSUPPORTED_REQUESTER_SIGNATURE_TYPE" in msg_eoa
    with pytest.raises(RequesterEligibilityError):
        build_requester_create_payload(eoa_creds, leg_position_ids=["1", "2"])

    # 2. Deposit Wallet (signature_type=3) enforces signer == maker == deposit wallet
    dw_creds = PolymarketCredentials(
        api_key="k",
        api_secret="c2VjcmV0c2VjcmV0c2VjcmV0c2VjcmV0",
        api_passphrase="p",
        address="0x00000000000000000000000000000000000000AA",
        signer_address="0x00000000000000000000000000000000000000BB",
        maker_address="0x00000000000000000000000000000000000000CC",
        signature_type=3,
    )
    assert validate_requester_eligibility(dw_creds)[0] is True
    payload = build_requester_create_payload(
        dw_creds, leg_position_ids=["101", "102"], notional_usd=10.0
    )
    assert payload["signature_type"] == 3
    assert payload["signer_address"] == dw_creds.maker_address
    assert payload["maker_address"] == dw_creds.maker_address
    assert payload["requested_size"] == {"unit": "notional", "value_e6": "10000000"}

    # 3. Rate limiter strictly clamps >= 15/min to <= 14/min & backs off on 429
    rl = RequesterRateLimiter(max_requests_per_min=30)
    assert rl.max_requests_per_min == 14
    rl.record_request(now_mono=100.0)
    assert rl.time_until_ready(now_mono=100.5) > 3.0
    wait_429 = rl.record_rate_limited(retry_after_s=12.0, now_mono=101.0)
    assert wait_429 >= 12.0
    assert rl.time_until_ready(now_mono=105.0) >= 8.0

    # 4. Diverse combo plan builder covers correlated & uncorrelated 2-4 leg combos and rejects traps
    cfg = AppConfig()
    catalog = MarketCatalog()
    books: dict[str, LegBook] = {}
    sample_legs = [
        LegMeta(
            "s1",
            "c_s1",
            "YES",
            "evt_nba",
            "",
            "sports",
            "moneyline",
            "lal",
            1,
            None,
            "nba-lal",
            "Lakers Win",
            ("nba",),
        ),
        LegMeta(
            "s2",
            "c_s2",
            "YES",
            "evt_nba",
            "",
            "sports",
            "spread",
            "lal",
            1,
            -3.5,
            "nba-lal-sp",
            "Lakers -3.5",
            ("nba",),
        ),
        LegMeta(
            "s3",
            "c_s3",
            "YES",
            "evt_nba",
            "",
            "sports",
            "total",
            "tot",
            1,
            224.5,
            "nba-lal-tot",
            "Over 224.5",
            ("nba",),
        ),
        LegMeta(
            "s4",
            "c_s4",
            "YES",
            "evt_epl",
            "",
            "sports",
            "moneyline",
            "ars",
            1,
            None,
            "epl-ars",
            "Arsenal Win",
            ("soccer",),
        ),
        LegMeta(
            "c1",
            "c_c1",
            "YES",
            "evt_btc",
            "",
            "crypto",
            "strike",
            "btc",
            1,
            100000.0,
            "btc-100k",
            "BTC > 100k",
            ("btc", "macro"),
        ),
        LegMeta(
            "c2",
            "c_c2",
            "YES",
            "evt_btc",
            "",
            "crypto",
            "strike",
            "btc",
            1,
            105000.0,
            "btc-105k",
            "BTC > 105k",
            ("btc", "macro"),
        ),
        LegMeta(
            "p1",
            "c_p1",
            "YES",
            "evt_pol",
            "nr_1",
            "politics",
            "binary",
            "cand_a",
            1,
            None,
            "pol-a",
            "Cand A wins",
            ("election", "macro"),
        ),
        LegMeta(
            "p2",
            "c_p2",
            "YES",
            "evt_pol",
            "nr_1",
            "politics",
            "binary",
            "cand_b",
            1,
            None,
            "pol-b",
            "Cand B wins",
            ("election", "macro"),
        ),
    ]
    for lm in sample_legs:
        catalog.upsert_leg(lm, clob_token_id=f"tok_{lm.leg_position_id}")
        books[lm.leg_position_id] = LegBook(
            leg_position_id=lm.leg_position_id,
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=400.0,
            ask_depth_100=400.0,
            spread=0.02,
            recv_ts_ns=1_760_000_000_000_000_000,
        )
    plan = build_diverse_probe_plan(catalog, books, cfg, max_probes=12, notional_usd=10.0)
    assert len(plan) >= 4
    # Must NEVER combine mutually exclusive Neg-Risk legs p1 + p2
    for sp in plan:
        pids = {m.leg_position_id for m in sp.legs}
        assert not ({"p1", "p2"} <= pids)
    assert any(sp.dependence_class == "same_event" for sp in plan)
    assert any(sp.dependence_class == "cross_event_independent" for sp in plan)

    # 5. Full mocked non-executing probe session: verifies ZERO /accept calls & valid Parquet output
    seen_paths: list[str] = []
    call_idx = 0

    def mock_http(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        seen_paths.append(request.url.path)
        if request.url.path == "/book":
            return httpx.Response(
                200,
                json={
                    "timestamp": "1760000000000",
                    "bids": [{"price": "0.49", "size": "500"}],
                    "asks": [{"price": "0.51", "size": "500"}],
                    "tick_size": "0.01",
                    "last_trade_price": "0.50",
                },
            )
        if request.url.path == "/v1/requester/rfq/requests":
            assert "POLY_SIGNATURE" in request.headers
            assert request.headers["POLY_ADDRESS"] == dw_creds.address
            call_idx += 1
            if call_idx == 1:
                # Correlated SGP: MM prices 0.395 vs naive 0.25 -> strongly positive implied rho!
                return httpx.Response(
                    200,
                    json={
                        "rfq_id": "live-prb-1",
                        "status": "AWAITING_REQUESTER_ACCEPTANCE",
                        "expires_at": 1760000005000,
                        "request": {"condition_id": "0xcombo_sgp", "created_at": 1760000000000},
                        "quote": {
                            "quote_id": "q-1",
                            "blended_price_e6": "395000",
                            "maker_amount_e6": "9800000",
                            "taker_amount_e6": "24810126",
                            "total_required_e6": "10000000",
                            "net_receive_e6": "24810126",
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "rfq_id": f"live-prb-{call_idx}",
                    "status": "FAILED",
                    "error": {"code": "NO_QUOTES", "message": "no quotes"},
                },
            )
        return httpx.Response(404)

    fast_rl = RequesterRateLimiter(max_requests_per_min=14, window_s=0.05)
    test_plan = [
        ComboProbeSpec(
            "corr_2L_nba",
            "sports",
            "same_event",
            (sample_legs[0], sample_legs[1]),
            ("tok_s1", "tok_s2"),
        ),
        ComboProbeSpec(
            "uncorr_2L_mix",
            "mixed_cross_category",
            "cross_event_independent",
            (sample_legs[3], sample_legs[4]),
            ("tok_s4", "tok_c1"),
        ),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_http)) as http_client:
        probe_client = TakerProbeClient(
            cfg, dw_creds, http_client=http_client, rate_limiter=fast_rl
        )
        results = await probe_client.run_probe_session(
            data_dir=tmp_path, max_probes=2, dry_run=False, plan=test_plan
        )

    assert len(results) == 2
    assert results[0].status == "QUOTED"
    assert results[0].mm_blended_price_e6 == 395_000
    assert results[0].implied_corr_rho is not None and results[0].implied_corr_rho > 0.65
    assert results[1].status == "NO_QUOTES"
    assert not any("accept" in p for p in seen_paths)

    pq_tbl = load_parquet_table(tmp_path, "probe_quotes")
    assert pq_tbl.num_rows == 2
    snap_tbl = load_parquet_table(tmp_path, "leg_snapshots")
    assert snap_tbl.num_rows >= 4


def test_implied_correlation_recurrent_tracker_three_way_benchmark_and_regional_latency(
    tmp_path: Path,
) -> None:
    # 1. Implied correlation recovery exact round-trip (2-leg & 3-leg) + boundary guards
    for rho_true in (-0.65, 0.0, 0.45, 0.80):
        p2 = copula_joint_probability([0.55, 0.48], np.array([[1.0, rho_true], [rho_true, 1.0]]))
        rho_rec = recover_implied_correlation([0.55, 0.48], p2)
        assert rho_rec is not None and abs(rho_rec - rho_true) < 1e-3

    p3 = copula_joint_probability(
        [0.50, 0.55, 0.45],
        np.array([[1.0, 0.55, 0.55], [0.55, 1.0, 0.55], [0.55, 0.55, 1.0]]),
    )
    rho_rec3 = recover_implied_correlation([0.50, 0.55, 0.45], p3)
    assert rho_rec3 is not None and abs(rho_rec3 - 0.55) < 0.02

    # Above Fréchet upper bound returns None unless clamp_to_frechet=True
    assert recover_implied_correlation([0.40, 0.50], 0.48) is None
    assert recover_implied_correlation([0.40, 0.50], 0.48, clamp_to_frechet=True) is not None
    assert recover_implied_correlation([0.50], 0.50) is None

    # 2. Strictly causal recurrent-event post-factum conditional correlation tracker
    tracker = RecurrentEventCorrelationTracker()
    t0_ns = 1_760_000_000_000_000_000
    # 20 strongly positively correlated past realizations (t <= t0 + 20)
    for i in range(20):
        oa = 1.0 if i % 2 == 0 else 0.0
        ob = oa if i < 18 else (1.0 - oa)
        tracker.record_pair_outcome("btc_weekly_up", "eth_weekly_up", oa, ob, t0_ns + i * 1_000)
    # 20 future anti-correlated realizations strictly AFTER cutoff must NOT leak!
    for i in range(20):
        oa = 1.0 if i % 2 == 0 else 0.0
        ob = 1.0 - oa
        tracker.record_pair_outcome(
            "btc_weekly_up", "eth_weekly_up", oa, ob, t0_ns + 1_000_000 + i * 1_000
        )
    est_pre = tracker.estimate_pair("btc_weekly_up", "eth_weekly_up", now_ns=t0_ns + 50_000)
    assert est_pre.n_obs == 20
    assert est_pre.empirical_phi_rho > 0.70
    assert est_pre.shrunk_rho > 0.40
    assert est_pre.conditional_lift > 1.5

    # 3. Three-way benchmark + Regional latency sweep on synthetic dataset (includes probe_quotes!)
    summary = generate_synthetic_dataset(tmp_path, seed=42, n_rfqs=120, duration_hours=4.0)
    assert summary.n_probe_quotes > 0
    cfg = load_config("config/default.toml")
    scenarios = load_stress_scenarios("config/stress_scenarios.toml")
    ds = load_replay_dataset(tmp_path)
    res = ReplayEngine(cfg).run(ds, seed=42)

    bm = build_three_way_benchmark(res, ds, probe_quotes_dir=tmp_path)
    assert bm.n_rfq_trade_obs > 0
    assert bm.n_probe_quote_obs == summary.n_probe_quotes
    seg_map = {s.segment: s for s in bm.segments}
    assert "correlated_all" in seg_map and "uncorrelated" in seg_map
    # On correlated combos, 3-layer copula dramatically beats naive odds multiplication MAE!
    assert (
        seg_map["correlated_all"].copula_fair_mae_cents < seg_map["correlated_all"].naive_mae_cents
    )
    # Recovered net-of-spread implied correlation is clearly higher on correlated vs uncorrelated
    assert seg_map["correlated_all"].mean_implied_corr_net_spread is not None
    assert seg_map["uncorrelated"].mean_implied_corr_net_spread is not None
    assert (
        seg_map["correlated_all"].mean_implied_corr_net_spread
        > seg_map["uncorrelated"].mean_implied_corr_net_spread + 0.15
    )
    assert "total_model_minus_market_cents" in bm.gap_decomposition_cents

    # 4. Regional latency sweep: Local < London < US-East < Tokyo < Tokyo Tail
    reg_rows = run_regional_latency_sweep(cfg, ds, scenarios, seed=42)
    assert len(reg_rows) == 5
    by_key = {r.scenario_key: r for r in reg_rows}
    assert by_key["local_colo"].p50_response_ms < by_key["london"].p50_response_ms
    assert by_key["london"].p50_response_ms < by_key["us_east"].p50_response_ms
    assert by_key["us_east"].p50_response_ms < by_key["tokyo"].p50_response_ms
    assert by_key["tokyo"].p95_response_ms < by_key["tokyo_congested"].p95_response_ms
    assert by_key["tokyo_congested"].missed_deadline > by_key["local_colo"].missed_deadline


def test_bot_filter_adversarial_dirty_flush_active_eviction_clock_skew_nan_and_merge(
    tmp_path: Path,
) -> None:
    """Attack edge cases: dirty autosave, active-ban eviction, NTP backward jump, NaN JSON & sibling merge."""
    t0 = 1_760_000_000.0

    # 1. Dirty autosave flush: second ban inside debounce window MUST persist once interval elapses or flushed
    state_flush = tmp_path / "flush_bans.json"
    bf_flush = RequesterBotFilter(
        max_requests_per_window=2,
        window_s=60.0,
        initial_ban_s=300.0,
        state_path=state_flush,
        autosave_interval_s=3600.0,  # large interval forces second ban to stay dirty
    )
    for rid in ("bot_a", "bot_b"):
        for k in range(3):
            bf_flush.allow(rid, now_s=t0 + k)
    assert bf_flush._dirty is True
    # Simulating drop path after interval expires or explicit flush persists bot_b cleanly
    assert bf_flush.flush_if_dirty(now_s=t0 + 10.0) is True
    bf_reload = RequesterBotFilter(state_path=state_flush, now_s=t0 + 20.0)
    assert bf_reload.is_banned("bot_a", now_s=t0 + 20.0) is True
    assert bf_reload.is_banned("bot_b", now_s=t0 + 20.0) is True

    # 2. Active-ban preservation under LRU cap: expired bans MUST be evicted BEFORE active 72h bans!
    bf_lru = RequesterBotFilter(
        max_requests_per_window=2,
        window_s=60.0,
        initial_ban_s=300.0,
        max_ban_s=259_200.0,
        max_tracked_requesters=10,
    )
    # Ban bot_0 and escalate it to a long ban, then let bots 1..10 get 300s bans that expire by t0+400
    for k in range(3):
        bf_lru.allow("bot_0", now_s=t0 + k)
    bf_lru._bans["bot_0"].ban_until_s = t0 + 259_200.0  # active 72h ban sitting at LRU head
    for b_idx in range(1, 10):
        for k in range(3):
            bf_lru.allow(f"bot_{b_idx}", now_s=t0 + 10.0 + k)
    # At t0 + 400.0, bot_1..bot_9 are EXPIRED (still inside 7d strike_reset), while bot_0 is ACTIVE
    for k in range(3):
        bf_lru.allow("bot_new_10", now_s=t0 + 400.0 + k)
    assert bf_lru.is_banned("bot_0", now_s=t0 + 410.0) is True
    assert bf_lru.is_banned("bot_new_10", now_s=t0 + 410.0) is True
    assert len(bf_lru._bans) <= 10

    # 3. Backward NTP clock jump must not leave stale/future timestamps stuck inside sliding window
    bf_ntp = RequesterBotFilter(max_requests_per_window=5, window_s=60.0)
    for dt in (10.0, 20.0, 30.0, 40.0):
        assert bf_ntp.allow("ntp_user", now_s=t0 + dt) is True
    # Clock steps backwards to t0 + 5.0 (future timestamps 10..40 pruned), then jumps to t0 + 90.0
    assert bf_ntp.allow("ntp_user", now_s=t0 + 5.0) is True
    for dt in (90.0, 91.0, 92.0, 93.0, 94.0):
        assert bf_ntp.allow("ntp_user", now_s=t0 + dt) is True
    assert bf_ntp.is_banned("ntp_user", now_s=t0 + 95.0) is False

    # 4. Corrupted JSON containing Infinity / NaN must be ignored cleanly while loading valid bans
    nan_path = tmp_path / "nan_bans.json"
    nan_path.write_text(
        '{"version":1,"bans":{'
        '"inf_bot":{"ban_until_s":Infinity,"strikes":1,"last_ban_duration_s":300,"last_offense_s":1760000000},'
        '"nan_bot":{"ban_until_s":NaN,"strikes":1,"last_ban_duration_s":300,"last_offense_s":1760000000},'
        f'"ok_bot":{{"ban_until_s":{t0 + 500.0},"strikes":2,"last_ban_duration_s":600,"last_offense_s":{t0}}}'
        "}}",
        encoding="utf-8",
    )
    bf_nan = RequesterBotFilter(state_path=nan_path, now_s=t0 + 10.0)
    assert bf_nan.get_ban_info("inf_bot") is None
    assert bf_nan.get_ban_info("nan_bot") is None
    assert bf_nan.is_banned("ok_bot", now_s=t0 + 10.0) is True

    # 5. Concurrent sibling processes sharing one state_path merge bans instead of clobbering
    shared_path = tmp_path / "shared_bans.json"
    p1 = RequesterBotFilter(
        max_requests_per_window=2, state_path=shared_path, autosave_interval_s=0.0, now_s=t0
    )
    p2 = RequesterBotFilter(
        max_requests_per_window=2, state_path=shared_path, autosave_interval_s=0.0, now_s=t0
    )
    for k in range(3):
        p1.allow("bot_from_p1", now_s=t0 + k)
    for k in range(3):
        p2.allow("bot_from_p2", now_s=t0 + 5.0 + k)
    p3 = RequesterBotFilter(state_path=shared_path, now_s=t0 + 10.0)
    assert p3.is_banned("bot_from_p1", now_s=t0 + 10.0) is True
    assert p3.is_banned("bot_from_p2", now_s=t0 + 10.0) is True


async def test_taker_probe_rate_limit_before_book_fetch_and_contradictory_guards(
    tmp_path: Path,
) -> None:
    """CLOB books MUST be fetched AFTER rate-limiter sleep (never stale by 10s pacing), + venue guards."""
    import time as time_mod

    cfg = AppConfig()
    dw_creds = PolymarketCredentials(
        api_key="k",
        api_secret="c2VjcmV0c2VjcmV0c2VjcmV0c2VjcmV0",
        api_passphrase="p",
        address="0x00000000000000000000000000000000000000AA",
        signer_address="0x00000000000000000000000000000000000000CC",
        maker_address="0x00000000000000000000000000000000000000CC",
        signature_type=3,
    )

    # 1. Verify venue-specific CONTRADICTORY_LEGS guards in build_diverse_probe_plan
    catalog = MarketCatalog()
    books: dict[str, LegBook] = {}
    tricky_legs = [
        LegMeta(
            "ml1",
            "c1",
            "YES",
            "evt_g1",
            "",
            "sports",
            "moneyline",
            "knicks",
            1,
            None,
            "knicks-ml",
            "Knicks vs. Hornets",
        ),
        LegMeta(
            "sp1",
            "c2",
            "YES",
            "evt_g1",
            "",
            "sports",
            "spread",
            "knicks",
            1,
            -5.5,
            "knicks-sp",
            "Spread: Knicks (-5.5)",
        ),
        LegMeta(
            "bt1",
            "c3",
            "YES",
            "evt_g2",
            "",
            "sports",
            "both_teams_to_score",
            "btts",
            1,
            None,
            "g2-btts",
            "Team A vs B: Both Teams to Score",
        ),
        LegMeta(
            "ou05",
            "c4",
            "YES",
            "evt_g2",
            "",
            "sports",
            "total",
            "tot",
            1,
            0.5,
            "g2-ou05",
            "Team A vs B: O/U 0.5",
        ),
        LegMeta(
            "ou25",
            "c5",
            "YES",
            "evt_g2",
            "",
            "sports",
            "total",
            "tot",
            1,
            2.5,
            "g2-ou25",
            "Team A vs B: O/U 2.5",
        ),
        LegMeta(
            "geo1",
            "c6",
            "YES",
            "evt_ven",
            "",
            "geopolitics",
            "binary",
            "cand1",
            1,
            None,
            "ven-1",
            "Will Candidate A be the leader of Country X end of 2026?",
        ),
        LegMeta(
            "geo2",
            "c7",
            "YES",
            "evt_ven",
            "",
            "geopolitics",
            "binary",
            "cand2",
            1,
            None,
            "ven-2",
            "Will Candidate B be the leader of Country X end of 2026?",
        ),
    ]
    for lm in tricky_legs:
        catalog.upsert_leg(lm, clob_token_id=f"tok_{lm.leg_position_id}")
        books[lm.leg_position_id] = LegBook(
            lm.leg_position_id,
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=300.0,
            ask_depth_100=300.0,
            spread=0.02,
            recv_ts_ns=1_760_000_000_000_000_000,
        )
    plan = build_diverse_probe_plan(catalog, books, cfg, max_probes=20)
    for sp in plan:
        pids = {m.leg_position_id for m in sp.legs}
        assert not ({"ml1", "sp1"} <= pids), "Same-game ML+Spread should be filtered"
        assert not ({"bt1", "ou05"} <= pids), "Same-game BTTS+O/U 0.5 should be filtered"
        assert not ({"geo1", "geo2"} <= pids), "Same-event competing leaders should be filtered"
    assert any({"bt1", "ou25"} <= {m.leg_position_id for m in sp.legs} for sp in plan)

    # 2. Verify CLOB /book is fetched AFTER rate-limiter sleep (tight book_alignment_ms on probe #2!)
    events_log: list[tuple[str, float]] = []

    def mock_http(request: httpx.Request) -> httpx.Response:
        events_log.append((request.url.path, time_mod.perf_counter()))
        if request.url.path == "/book":
            return httpx.Response(
                200,
                json={
                    "timestamp": "1760000000000",
                    "bids": [{"price": "0.49", "size": "500"}],
                    "asks": [{"price": "0.51", "size": "500"}],
                    "tick_size": "0.01",
                    "last_trade_price": "0.50",
                },
            )
        if request.url.path == "/v1/requester/rfq/requests":
            return httpx.Response(
                200,
                json={
                    "rfq_id": "aligned-rfq",
                    "status": "AWAITING_REQUESTER_ACCEPTANCE",
                    "request": {"condition_id": "0xaligned", "created_at": 1760000000000},
                    "quote": {"blended_price_e6": "390000"},
                },
            )
        return httpx.Response(404)

    # Rate limiter with 0.20s spacing between probes (window_s=1.2, max=6 -> min_spacing=0.20s)
    paced_rl = RequesterRateLimiter(max_requests_per_min=6, window_s=1.2)
    spec_pair = ComboProbeSpec(
        "corr_2L_soccer",
        "sports",
        "same_event",
        (tricky_legs[2], tricky_legs[4]),
        ("tok_bt1", "tok_ou25"),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_http)) as http_client:
        client = TakerProbeClient(cfg, dw_creds, http_client=http_client, rate_limiter=paced_rl)
        res1, _ = await client.probe_combo(spec_pair, dry_run=False)
        res2, _ = await client.probe_combo(spec_pair, dry_run=False)

    # Probe #2 waited ~200ms in rate limiter, THEN fetched /book immediately before POST!
    assert res2.status == "QUOTED"
    assert res2.book_alignment_ms < 80.0
    # Verify chronological order: POST #1 occurred BEFORE Probe #2's /book calls!
    post_indices = [i for i, (p, _) in enumerate(events_log) if p == "/v1/requester/rfq/requests"]
    assert len(post_indices) == 2
    p2_books = [t for i, (p, t) in enumerate(events_log) if p == "/book" and i > post_indices[0]]
    p2_post_t = events_log[post_indices[1]][1]
    assert len(p2_books) == 2
    assert (p2_post_t - min(p2_books)) < 0.08
    # Verify exact waterfall breakdown populated in memory
    assert res1.has_waterfall_breakdown is True
    assert res1.corr_uncertainty_charge > 0.0 and res1.leg_liquidity_charge > 0.0
    bm_probe = build_three_way_benchmark(probe_rows=[res1.to_benchmark_row()])
    assert bm_probe.gap_decomposition_cents["waterfall_breakdown_coverage_pct"] == pytest.approx(
        100.0
    )
    assert bm_probe.gap_decomposition_cents["corr_uncertainty_charge_cents"] > 0.0
    _ = tmp_path


def test_replay_book_propagation_delay_withholds_unpropagated_updates_and_zero_lookahead() -> None:
    """`book_propagation_delay_ms` must genuinely delay CLOB updates rather than leaking future prices."""
    from poly_rfq.backtest.replay import ReplayDataset
    from poly_rfq.fixed_point import SCALE

    t0 = 1_760_000_000_000_000_000
    lm1 = LegMeta(
        "p1", "c1", "YES", "e1", "", "sports", "moneyline", "a", 1, None, "a-win", "Team A win"
    )
    lm2 = LegMeta(
        "p2", "c2", "YES", "e2", "", "sports", "moneyline", "b", 1, None, "b-win", "Team B win"
    )

    # Initial books at t0: both legs at 0.50
    # Shock update on p1 to 0.85 arrives at t0 + 9.950s (only 50ms BEFORE RFQ at t0 + 10.000s!)
    snaps = [
        LegBook(
            "p1",
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=400.0,
            ask_depth_100=400.0,
            spread=0.02,
            recv_ts_ns=t0,
        ),
        LegBook(
            "p2",
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=400.0,
            ask_depth_100=400.0,
            spread=0.02,
            recv_ts_ns=t0,
        ),
        LegBook(
            "p1",
            best_bid=0.84,
            best_ask=0.86,
            vwap_mid_100=0.85,
            vwap_mid_250=0.85,
            microprice=0.85,
            bid_depth_100=400.0,
            ask_depth_100=400.0,
            spread=0.02,
            recv_ts_ns=t0 + 9_950_000_000,
        ),
    ]
    rfq = RFQRequest(
        "rfq-lag-test",
        "u1",
        "0xcombo_lag",
        "9001",
        "9002",
        ("p1", "p2"),
        "BUY",
        "YES",
        "notional",
        100 * SCALE,
        (t0 // 1_000_000) + 10_400,
        (t0 // 1_000_000) + 10_000,
        t0 + 10_000_000_000,
    )
    ds = ReplayDataset({"p1": lm1, "p2": lm2}, snaps, [rfq], {}, {}, [])

    # Local (0 ms book lag): sees 0.85 * 0.50 = 0.425
    cfg_local = AppConfig()
    cfg_local.backtest.book_propagation_delay_ms = 0.0
    res_local = ReplayEngine(cfg_local).run(ds, seed=42)
    assert abs(res_local.records[0].decision.fair_price - 0.425) < 0.01

    # Tokyo (120 ms book lag): 0.85 update arrives at t0+10.070s (> RFQ at t0+10.000s) -> MUST see 0.50 * 0.50 = 0.25!
    cfg_tokyo = AppConfig()
    cfg_tokyo.backtest.book_propagation_delay_ms = 120.0
    res_tokyo = ReplayEngine(cfg_tokyo).run(ds, seed=42)
    assert abs(res_tokyo.records[0].decision.fair_price - 0.25) < 0.01

    # Tampering snapshots strictly after t0 + 10.000s must still give exact 0.0 diff under book lag
    ds_tamp = ReplayDataset(
        {"p1": lm1, "p2": lm2},
        snaps
        + [
            LegBook(
                "p2",
                best_bid=0.91,
                best_ask=0.93,
                vwap_mid_100=0.92,
                vwap_mid_250=0.92,
                microprice=0.92,
                bid_depth_100=400.0,
                ask_depth_100=400.0,
                spread=0.02,
                recv_ts_ns=t0 + 10_001_000_000,
            )
        ],
        [rfq],
        {},
        {},
        [],
    )
    res_tokyo_tamp = ReplayEngine(cfg_tokyo).run(ds_tamp, seed=42)
    assert (
        res_tokyo_tamp.records[0].decision.fair_price - res_tokyo.records[0].decision.fair_price
        == 0.0
    )
    assert (
        res_tokyo_tamp.records[0].decision.quoted_price_e6
        == res_tokyo.records[0].decision.quoted_price_e6
    )


def test_bvn_extreme_recovery_recurrent_wiring_external_bars_and_honest_gap_decomp(
    tmp_path: Path,
) -> None:
    """Verify extreme BVN recovery, recurrent settlement wiring, 1s/bar external archive & honest gap decomp."""
    from poly_rfq.fixed_point import SCALE

    # 1. Near-Fréchet 2-leg recovery (previously returned None due to 1/sqrt(1-r^2) singularity!)
    rho_ext = recover_implied_correlation([0.50, 0.50], 0.495)
    assert rho_ext is not None and 0.998 < rho_ext < 0.99999

    # 2. RecurrentEventCorrelationTracker exact variance on non-binary (0.5 push / LFMP) outcomes
    tr = RecurrentEventCorrelationTracker()
    t0_ns = 1_760_000_000_000_000_000
    for i in range(6):
        tr.record_pair_outcome("const_a", "const_b", 0.5, 0.5, t0_ns + i * 1000)
    est_const = tr.estimate_pair("const_a", "const_b", now_ns=t0_ns + 100_000)
    assert est_const.empirical_phi_rho == pytest.approx(0.0)
    for i in range(10):
        v = 0.2 if i % 2 == 0 else 0.8
        tr.record_pair_outcome("frac_a", "frac_b", v, v, t0_ns + i * 1000)
    est_frac = tr.estimate_pair("frac_a", "frac_b", now_ns=t0_ns + 100_000)
    assert est_frac.empirical_phi_rho > 0.95

    # 3. External 1s/60s-bar archive ingestion (minimal columns!) + causal recurrent settlement wiring
    arch_dir = tmp_path / "ext_archive"
    meta_rows = []
    snap_rows = []
    settle_rows = []
    rfq_rows = []
    # 8 weekly cycles: BTC & ETH weekly markets settle strongly positively correlated on cycles 0..6,
    # then cycle 7 receives an RFQ priced by ReplayEngine using causally learned recurrent correlation!
    for cyc in range(8):
        cyc_ts_s = 1_760_000_000 + cyc * 7200
        pid_btc = f"ext_btc_{cyc}"
        pid_eth = f"ext_eth_{cyc}"
        meta_rows.extend(
            [
                {
                    "leg_position_id": pid_btc,
                    "leg_condition_id": f"0xbtc_{cyc}",
                    "event_id": f"evt_btc_w{cyc}",
                    "category": "crypto",
                    "subtype": "strike",
                    "entity": "btc",
                    "slug": f"btc-above-target-2026-w{cyc + 1:02d}",
                    "title": f"BTC above weekly target W{cyc + 1}",
                    "end_ts_ms": (cyc_ts_s + 3600) * 1000,
                    "ts_s": cyc_ts_s,
                },
                {
                    "leg_position_id": pid_eth,
                    "leg_condition_id": f"0xeth_{cyc}",
                    "event_id": f"evt_eth_w{cyc}",
                    "category": "crypto",
                    "subtype": "strike",
                    "entity": "eth",
                    "slug": f"eth-above-target-2026-w{cyc + 1:02d}",
                    "title": f"ETH above weekly target W{cyc + 1}",
                    "end_ts_ms": (cyc_ts_s + 3600) * 1000,
                    "ts_s": cyc_ts_s,
                },
            ]
        )
        # Minimal bar snapshots (only leg_position_id, best_bid, best_ask, ts_s — NO vwap/conn_id!)
        snap_rows.extend(
            [
                {
                    "leg_position_id": pid_btc,
                    "best_bid": 0.49,
                    "best_ask": 0.51,
                    "ts_s": cyc_ts_s + 60,
                },
                {
                    "leg_position_id": pid_eth,
                    "best_bid": 0.49,
                    "best_ask": 0.51,
                    "ts_s": cyc_ts_s + 60,
                },
            ]
        )
        if cyc < 7:
            out = 1.0 if cyc % 2 == 0 else 0.0
            settle_rows.append(
                {
                    "condition_id": f"0xcombo_w{cyc}",
                    "leg_position_ids_json": json.dumps([pid_btc, pid_eth]),
                    "leg_outcomes_json": json.dumps([out, out]),
                    "payout_yes": out,
                    "payout_no": 1.0 - out,
                    "resolved_at_ms": (cyc_ts_s + 3600) * 1000,
                }
            )
        else:
            req_s = cyc_ts_s + 65
            rfq_rows.append(
                {
                    "rfq_id": "rfq-cycle-7",
                    "requestor_public_id": "u_ext",
                    "condition_id": "0xcombo_w7",
                    "yes_position_id": "9991",
                    "no_position_id": "9992",
                    "leg_position_ids_json": json.dumps([pid_btc, pid_eth]),
                    "direction": "BUY",
                    "side": "YES",
                    "size_unit": "notional",
                    "requested_value_e6": 100 * SCALE,
                    "n_legs": 2,
                    "submission_deadline_ms": req_s * 1000 + 400,
                    "exchange_ts_ms": req_s * 1000,
                    "recv_ts_ns": req_s * 1_000_000_000,
                    "conn_id": "ext",
                    "session_id": "ext",
                }
            )

    stats = ingest_external_bar_archive(
        arch_dir,
        leg_metadata_rows=meta_rows,
        bar_snapshot_rows=snap_rows,
        settlement_rows=settle_rows,
        rfq_request_rows=rfq_rows,
    )
    assert stats.rows_written > 0
    assert count_parquet_rows(arch_dir, "leg_snapshots") == 16
    assert count_parquet_rows(arch_dir, "settlements") == 7

    # Verify template extraction collapses weekly dates cleanly
    assert extract_recurrent_template(
        LegMeta(
            "a", category="crypto", subtype="strike", entity="btc", slug="btc-above-target-2026-w01"
        )
    ) == extract_recurrent_template(
        LegMeta(
            "b", category="crypto", subtype="strike", entity="btc", slug="btc-above-target-2026-w08"
        )
    )

    ext_ds = load_replay_dataset(arch_dir)
    res_ext = ReplayEngine(AppConfig()).run(ext_ds, seed=42)
    assert len(res_ext.records) == 1
    bd = res_ext.records[0].decision.breakdown
    assert bd is not None
    # Structural prior was 0.0 (cross-event, no shared tags), yet causal recurrent settlements lifted rho > 0.30!
    assert bd.max_abs_corr > 0.30
    assert bd.copula_fair_prob > bd.independent_prob + 0.04

    # 4. Honest gap attribution & unsigned |implied_rho| when positive + negative SGPs cancel in signed mean
    probe_parquet_like_rows = [
        {
            "probe_id": "p_pos",
            "status": "QUOTED",
            "direction": "BUY",
            "category_bucket": "sports",
            "dependence_class": "same_event",
            "n_legs": 2,
            "mm_blended_price_e6": 400_000,  # ~rho +0.81 on [0.5, 0.5]
            "leg_probs_json": "[0.5, 0.5]",
            "naive_indep_prob": 0.25,
            "copula_fair_prob": 0.39,
            "model_quote_price": 0.44,  # 5c widen, NO breakdown columns!
            "model_max_abs_corr": 0.70,
        },
        {
            "probe_id": "p_neg",
            "status": "QUOTED",
            "direction": "BUY",
            "category_bucket": "sports",
            "dependence_class": "same_event",
            "n_legs": 2,
            "mm_blended_price_e6": 100_000,  # ~rho -0.81 on [0.5, 0.5]
            "leg_probs_json": "[0.5, 0.5]",
            "naive_indep_prob": 0.25,
            "copula_fair_prob": 0.11,
            "model_quote_price": 0.16,
            "model_max_abs_corr": 0.70,
        },
    ]
    bm_honest = build_three_way_benchmark(probe_rows=probe_parquet_like_rows)
    seg_se = next(s for s in bm_honest.segments if s.segment == "same_event")
    # Signed mean cancels near ~0, while unsigned |rho| accurately reveals strong ~0.75+ correlation!
    assert seg_se.mean_abs_implied_corr_net_spread is not None
    assert seg_se.mean_abs_implied_corr_net_spread > 0.65
    # Must NOT mislabel unattributed probe widening as `base_margin_and_lockup_cents`!
    assert "base_margin_and_lockup_cents" not in bm_honest.gap_decomposition_cents
    assert bm_honest.gap_decomposition_cents["probe_unattributed_widen_cents"] == pytest.approx(5.0)
    assert bm_honest.gap_decomposition_cents["waterfall_breakdown_coverage_pct"] == pytest.approx(
        0.0
    )
    _ = CorrelationEstimator, Settlement
