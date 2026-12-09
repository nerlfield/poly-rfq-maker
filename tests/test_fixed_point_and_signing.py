"""Unit tests for fixed-point *_e6 wire math, economic formulas, and Exchange v3/ERC-7739 signing."""

from __future__ import annotations

import pytest

from poly_rfq.config import load_config
from poly_rfq.fixed_point import (
    BUY_SAFETY_CAP_E6,
    MIN_BID_E6,
    SCALE,
    ceil_div,
    combos_taker_fee_usd,
    compute_maker_order_amounts,
    decimal_str_to_e6,
    e6_to_decimal_str,
    float_to_e6,
    floor_div,
    maker_fee_usd,
    maker_rebate_usd,
    maker_settlement_pnl_usd,
    max_shares_e6_for_request,
    multiplicative_settlement,
    validate_quote_price_e6,
)


def test_config_loads_default_and_has_no_drop_flags() -> None:
    cfg = load_config("config/default.toml")
    assert cfg.risk.initial_capital_usd == 50000.0
    assert cfg.pricing.buy_safety_cap_e6 == 909090
    assert not hasattr(cfg.storage, "store_raw_clob")
    assert cfg.storage.rotate_minutes == 5
    assert cfg.storage.zstd_level == 3


def test_integer_div_and_e6_conversions() -> None:
    assert ceil_div(10, 3) == 4
    assert ceil_div(9, 3) == 3
    assert ceil_div(0, 3) == 0
    assert floor_div(10, 3) == 3
    assert float_to_e6(0.90909) == 909_090
    assert float_to_e6(0.1234567, rounding="floor") == 123_456
    assert float_to_e6(0.1234561, rounding="ceil") == 123_457
    assert decimal_str_to_e6("5.000000") == 5_000_000
    assert decimal_str_to_e6("1000000") == 1_000_000
    assert e6_to_decimal_str(909_090) == "0.909090"


def test_buy_safety_cap_and_bid_floor() -> None:
    validate_quote_price_e6("BUY", BUY_SAFETY_CAP_E6)
    with pytest.raises(ValueError, match="QUOTED_PRICE_ABOVE_SAFETY_THRESHOLD"):
        validate_quote_price_e6("BUY", BUY_SAFETY_CAP_E6 + 1)
    validate_quote_price_e6("SELL", MIN_BID_E6)
    with pytest.raises(ValueError):
        validate_quote_price_e6("SELL", MIN_BID_E6 - 1)


def test_max_shares_for_request() -> None:
    # BUY $100 notional at $0.300000 -> floor(100e6 * 1e6 / 300000) = 333.333333 shares
    sh = max_shares_e6_for_request("BUY", "notional", 100 * SCALE, 300_000)
    assert sh == 333_333_333
    # SELL 250 shares -> exact 250_000_000
    sh_sell = max_shares_e6_for_request("SELL", "shares", 250 * SCALE, 420_000)
    assert sh_sell == 250 * SCALE


def test_all_four_maker_order_amount_modes() -> None:
    price_e6 = 333_333
    size_e6 = 10_000_001  # intentionally non-round to test ceil/floor rounding

    # 1. Collateral + Requester BUY YES => maker buys NO, ceil((1e6-p)*s/1e6)
    m1 = compute_maker_order_amounts("BUY", "collateral", price_e6, size_e6, "YES_ID", "NO_ID")
    assert m1.token_id == "NO_ID"
    assert m1.maker_side == 0
    assert m1.taker_amount == size_e6
    assert m1.maker_amount == ceil_div((SCALE - price_e6) * size_e6, SCALE)
    assert m1.locked_collateral_e6 == m1.maker_amount

    # 2. Collateral + Requester SELL YES => maker buys YES, ceil(p*s/1e6)
    m2 = compute_maker_order_amounts("SELL", "collateral", price_e6, size_e6, "YES_ID", "NO_ID")
    assert m2.token_id == "YES_ID"
    assert m2.maker_side == 0
    assert m2.taker_amount == size_e6
    assert m2.maker_amount == ceil_div(price_e6 * size_e6, SCALE)
    assert m2.locked_collateral_e6 == m2.maker_amount

    # 3. Inventory + Requester BUY YES => maker sells YES, floor(p*s/1e6)
    m3 = compute_maker_order_amounts("BUY", "inventory", price_e6, size_e6, "YES_ID", "NO_ID")
    assert m3.token_id == "YES_ID"
    assert m3.maker_side == 1
    assert m3.maker_amount == size_e6
    assert m3.taker_amount == floor_div(price_e6 * size_e6, SCALE)
    assert m3.locked_collateral_e6 == -m3.taker_amount

    # 4. Inventory + Requester SELL YES => maker sells NO, floor((1e6-p)*s/1e6)
    m4 = compute_maker_order_amounts("SELL", "inventory", price_e6, size_e6, "YES_ID", "NO_ID")
    assert m4.token_id == "NO_ID"
    assert m4.maker_side == 1
    assert m4.maker_amount == size_e6
    assert m4.taker_amount == floor_div((SCALE - price_e6) * size_e6, SCALE)
    assert m4.locked_collateral_e6 == -m4.taker_amount


def test_combos_fee_and_zero_maker_rebates() -> None:
    # Peak fee per 100 shares at p=0.50 with 0.05 taker feeRate == $1.25
    assert combos_taker_fee_usd(100.0, 0.50) == pytest.approx(1.25, abs=1e-9)
    # Symmetric around p = 0.50
    assert combos_taker_fee_usd(100.0, 0.30) == combos_taker_fee_usd(100.0, 0.70)
    # Very tiny fee below 0.00001 rounds to 0
    assert combos_taker_fee_usd(0.0001, 0.01) == 0.0
    # Maker fees and Combos maker rebates are strictly 0
    assert maker_fee_usd(1000.0, 0.50) == 0.0
    assert maker_rebate_usd(1000.0, 0.50) == 0.0


def test_multiplicative_settlement_binary_half_and_lfmp() -> None:
    py, pn, mode = multiplicative_settlement([1.0, 1.0, 1.0])
    assert (py, pn, mode) == (1.0, 0.0, "BINARY")

    py, pn, mode = multiplicative_settlement([1.0, 0.0, 1.0])
    assert (py, pn, mode) == (0.0, 1.0, "BINARY")

    py, pn, mode = multiplicative_settlement([1.0, 0.5, 1.0])
    assert py == pytest.approx(0.5)
    assert pn == pytest.approx(0.5)
    assert mode == "PARTIAL_50_50"

    py, pn, mode = multiplicative_settlement([1.0, 0.5, 0.68])
    assert py == pytest.approx(0.34)
    assert pn == pytest.approx(0.66)
    assert mode == "LFMP"

    # Maker sold YES at 0.25 for 100 shares; payout_yes=0.34 => PnL = (0.25 - 0.34) * 100 = -9.0
    assert maker_settlement_pnl_usd("BUY", 250_000, 100 * SCALE, 0.34) == pytest.approx(-9.0)
    # Maker bought YES at 0.25 for 100 shares; payout_yes=0.34 => PnL = (0.34 - 0.25) * 100 = +9.0
    assert maker_settlement_pnl_usd("SELL", 250_000, 100 * SCALE, 0.34) == pytest.approx(9.0)


def test_exchange_v3_eip712_and_erc7739_signing_vectors() -> None:
    from eth_account import Account
    from eth_account.messages import encode_typed_data

    from poly_rfq.execution.signing import (
        EXCHANGE_V3_DOMAIN,
        ORDER_TYPE_FIELDS,
        ORDER_TYPE_STRING,
        TYPED_DATA_SIGN_TYPES,
        ZERO_BYTES32,
        sign_exchange_v3_order,
    )

    # Deterministic synthetic test key (NOT a real wallet)
    test_pk = "0x" + "11" * 32
    acct = Account.from_key(test_pk)
    deposit_wallet = "0x000000000000000000000000000000000000dEaD"

    amounts = compute_maker_order_amounts("BUY", "collateral", 400_000, 100 * SCALE, "101", "102")

    # 1. EOA (signature_type=0) direct Exchange v3 Order signature
    signed_eoa = sign_exchange_v3_order(
        amounts=amounts,
        maker_address=acct.address,
        signer_address=acct.address,
        signature_type=0,
        private_key=test_pk,
        salt=123456789,
        timestamp_s=1_760_000_000,
    )
    sig_bytes = bytes.fromhex(signed_eoa["signature"][2:])
    assert len(sig_bytes) == 65
    assert signed_eoa["makerAmount"] == str(amounts.maker_amount)
    assert signed_eoa["takerAmount"] == str(amounts.taker_amount)
    assert signed_eoa["timestamp"] == "1760000000"

    msg_eoa = encode_typed_data(
        domain_data=EXCHANGE_V3_DOMAIN,
        message_types={"Order": ORDER_TYPE_FIELDS},
        message_data={
            "salt": 123456789,
            "maker": acct.address,
            "signer": acct.address,
            "tokenId": 102,
            "makerAmount": amounts.maker_amount,
            "takerAmount": amounts.taker_amount,
            "side": 0,
            "signatureType": 0,
            "timestamp": 1_760_000_000,
            "metadata": bytes(32),
            "builder": bytes(32),
        },
    )
    recovered = Account.recover_message(msg_eoa, signature=sig_bytes)
    assert recovered.lower() == acct.address.lower()

    # 2. Deposit Wallet (signature_type=3) ERC-7739 TypedDataSign wrapped signature
    signed_dw = sign_exchange_v3_order(
        amounts=amounts,
        maker_address=deposit_wallet,
        signer_address=acct.address,
        signature_type=3,
        private_key=test_pk,
        salt=987654321,
        timestamp_s=1_760_000_000,
    )
    # Deposit Wallet enforces maker == signer == depositWallet
    assert signed_dw["maker"].lower() == deposit_wallet.lower()
    assert signed_dw["signer"].lower() == deposit_wallet.lower()
    assert signed_dw["metadata"] == ZERO_BYTES32

    raw_erc7739 = bytes.fromhex(signed_dw["signature"][2:])
    descr_len = int.from_bytes(raw_erc7739[-2:], byteorder="big")
    descr_bytes = raw_erc7739[-2 - descr_len : -2]
    assert descr_bytes.decode("utf-8") == ORDER_TYPE_STRING
    inner_sig = raw_erc7739[:65]
    app_dom_sep = raw_erc7739[65:97]
    contents_hash = raw_erc7739[97:129]
    assert len(raw_erc7739) == 65 + 32 + 32 + descr_len + 2

    # Independently verify appDomainSeparator, contentsHash & inner TypedDataSign recovery
    order_dw_vals = {
        "salt": 987654321,
        "maker": signed_dw["maker"],
        "signer": signed_dw["signer"],
        "tokenId": 102,
        "makerAmount": amounts.maker_amount,
        "takerAmount": amounts.taker_amount,
        "side": 0,
        "signatureType": 3,
        "timestamp": 1_760_000_000,
        "metadata": bytes(32),
        "builder": bytes(32),
    }
    app_msg = encode_typed_data(
        domain_data=EXCHANGE_V3_DOMAIN,
        message_types={"Order": ORDER_TYPE_FIELDS},
        message_data=order_dw_vals,
    )
    assert app_dom_sep == bytes(app_msg.header)
    assert contents_hash == bytes(app_msg.body)

    tds_msg = encode_typed_data(
        domain_data={
            "name": "DepositWallet",
            "version": "1",
            "chainId": 137,
            "verifyingContract": signed_dw["maker"],
        },
        message_types=TYPED_DATA_SIGN_TYPES,
        message_data={
            "contents": order_dw_vals,
            "name": EXCHANGE_V3_DOMAIN["name"],
            "version": EXCHANGE_V3_DOMAIN["version"],
            "chainId": EXCHANGE_V3_DOMAIN["chainId"],
            "verifyingContract": EXCHANGE_V3_DOMAIN["verifyingContract"],
            "salt": bytes(32),
        },
    )
    assert Account.recover_message(tds_msg, signature=inner_sig).lower() == acct.address.lower()


def test_l2_hmac_headers_and_ws_vs_rest_payload_differences() -> None:
    import base64
    import hashlib
    import hmac

    from poly_rfq.config import PolymarketCredentials
    from poly_rfq.execution.signing import (
        build_l2_rest_headers,
        build_rest_confirmation_payload,
        build_rest_rfq_cancel_payload,
        build_rest_rfq_quote_payload,
        build_ws_confirmation_payload,
        build_ws_rfq_cancel_payload,
        build_ws_rfq_quote_payload,
    )

    secret_b64 = base64.b64encode(b"super_secret_test_key_32_bytes!!").decode("ascii")
    creds = PolymarketCredentials(
        api_key="test-key",
        api_secret=secret_b64,
        api_passphrase="test-pass",
        address="0x0000000000000000000000000000000000000001",
    )
    body = '{"rfq_id":"rfq-1"}'
    hdrs = build_l2_rest_headers(
        creds,
        method="POST",
        path_no_query="/v1/maker/quotes",
        body=body,
        timestamp_s=1_760_000_000,
    )
    expected_digest = hmac.new(
        b"super_secret_test_key_32_bytes!!",
        f"1760000000POST/v1/maker/quotes{body}".encode(),
        hashlib.sha256,
    ).digest()
    assert hdrs["POLY_TIMESTAMP"] == "1760000000"
    assert hdrs["POLY_SIGNATURE"] == base64.urlsafe_b64encode(expected_digest).decode("ascii")

    # WS RFQ_QUOTE MUST OMIT quote_id, signer_address, maker_address, signature_type
    ws_q = build_ws_rfq_quote_payload(
        rfq_id="r1", price_e6=400_000, size_e6=10 * SCALE, signed_order={}
    )
    for forbidden in ("quote_id", "signer_address", "maker_address", "signature_type"):
        assert forbidden not in ws_q

    # REST RFQ_QUOTE REQUIRES all 4
    rest_q = build_rest_rfq_quote_payload(
        rfq_id="r1",
        quote_id="q1",
        price_e6=400_000,
        size_e6=10 * SCALE,
        signed_order={},
        signer_address="0x1",
        maker_address="0x2",
        signature_type=3,
    )
    for req_field in ("quote_id", "signer_address", "maker_address", "signature_type"):
        assert req_field in rest_q

    # WS cancel includes addresses, omits signature_type; REST includes signature_type
    ws_c = build_ws_rfq_cancel_payload(
        rfq_id="r1", quote_id="q1", signer_address="0x1", maker_address="0x2"
    )
    assert "signer_address" in ws_c and "maker_address" in ws_c and "signature_type" not in ws_c
    rest_c = build_rest_rfq_cancel_payload(
        rfq_id="r1", quote_id="q1", signer_address="0x1", maker_address="0x2", signature_type=3
    )
    assert rest_c["signature_type"] == 3

    # WS confirmation omits identity; REST includes it
    ws_cf = build_ws_confirmation_payload(rfq_id="r1", quote_id="q1", decision="CONFIRM")
    assert "signer_address" not in ws_cf and "maker_address" not in ws_cf
    rest_cf = build_rest_confirmation_payload(
        rfq_id="r1",
        quote_id="q1",
        decision="DECLINE",
        signer_address="0x1",
        maker_address="0x2",
        signature_type=3,
    )
    assert rest_cf["signature_type"] == 3 and rest_cf["decision"] == "DECLINE"


def test_web3_preflight_last_look_15pct_guard_and_live_safety_gate() -> None:
    from unittest.mock import MagicMock

    from poly_rfq.config import AppConfig, PolymarketCredentials
    from poly_rfq.execution.live import LiveExecutor, LiveSafetyError
    from poly_rfq.execution.rate_limit import LastLookMonitor, TokenBucketLimiter
    from poly_rfq.execution.signing import (
        EXCHANGE_V3_ADDRESS,
        POSITION_MANAGER_ADDRESS,
        PUSD_ADDRESS,
        check_polygon_wallet_preflight,
    )
    from poly_rfq.pricing.correlation import CorrelationEstimator
    from poly_rfq.pricing.quoter import QuoteEngine
    from poly_rfq.risk.limits import RiskManager
    from poly_rfq.risk.portfolio import Portfolio

    # 1. Mocked web3 read-only preflight check
    mock_w3 = MagicMock()
    mock_w3.eth.chain_id = 137

    pusd_contract = MagicMock()
    pusd_contract.functions.balanceOf.return_value.call.return_value = 50_000 * SCALE
    pusd_contract.functions.allowance.side_effect = lambda _o, sp: MagicMock(
        call=lambda: 100_000 * SCALE if sp.lower() == EXCHANGE_V3_ADDRESS.lower() else 0
    )

    pm_contract = MagicMock()
    pm_contract.functions.isApprovedForAll.return_value.call.return_value = True

    def contract_factory(address: str, abi: object) -> MagicMock:
        _ = abi
        if address.lower() == PUSD_ADDRESS.lower():
            return pusd_contract
        assert address.lower() == POSITION_MANAGER_ADDRESS.lower()
        return pm_contract

    mock_w3.eth.contract.side_effect = contract_factory
    st = check_polygon_wallet_preflight("0x0000000000000000000000000000000000000001", w3=mock_w3)
    assert st.ready_for_live is True
    assert st.pusd_balance_usd == pytest.approx(50_000.0)
    assert any("Router" in w for w in st.warnings)

    # 2. Rolling 1-hour Last Look monitor blocks declines before hitting 15% cap
    mon = LastLookMonitor(window_s=3600.0, warn_rate=0.10, hard_rate=0.14)
    base_ns = 1_760_000_000_000_000_000
    for i in range(10):
        mon.record(declined=(i == 0), now_ns=base_ns + i * 1_000_000_000)
    assert mon.decline_rate(base_ns + 20_000_000_000) == pytest.approx(0.10)
    assert mon.is_warning(base_ns + 20_000_000_000) is True
    # Adding a second decline would push rate to 2/11 = 18.2% > 14% -> blocked!
    assert mon.can_decline(base_ns + 20_000_000_000) is False

    # 3. Token bucket backoff
    tb = TokenBucketLimiter(rate_per_s=10.0, burst=2.0)
    assert tb.allow(now_mono=100.0) is True
    tb.trigger_backoff(5.0, now_mono=100.0)
    assert tb.allow(now_mono=102.0) is False
    assert tb.allow(now_mono=106.0) is True

    # 4. LiveExecutor refuses to instantiate without explicit i_understand_live=True
    cfg = AppConfig()
    corr = CorrelationEstimator(cfg.correlation, cfg.pricing)
    port = Portfolio()
    rm = RiskManager(cfg.risk, port, corr)
    qe = QuoteEngine(cfg, corr)
    creds = PolymarketCredentials(
        api_key="k",
        api_secret="c2VjcmV0",
        api_passphrase="p",
        signer_address="0x0000000000000000000000000000000000000001",
        maker_address="0x0000000000000000000000000000000000000001",
        private_key="0x" + "11" * 32,
    )

    async def _noop_send(_p: dict[str, object]) -> None:
        return None

    with pytest.raises(LiveSafetyError):
        LiveExecutor(cfg, creds, qe, rm, port, _noop_send, i_understand_live=False)

    # 5. Preflight enforces min_balance_usd cleanly
    pusd_contract.functions.balanceOf.return_value.call.return_value = 10 * SCALE
    st_low = check_polygon_wallet_preflight(
        "0x0000000000000000000000000000000000000001", min_balance_usd=100.0, w3=mock_w3
    )
    assert st_low.ready_for_live is False


async def test_live_executor_async_ws_lifecycle_concurrency_partial_fill_and_rollback() -> None:
    import asyncio
    import time

    from poly_rfq.config import AppConfig, PolymarketCredentials
    from poly_rfq.execution.live import LiveExecutor
    from poly_rfq.pricing.correlation import CorrelationEstimator
    from poly_rfq.pricing.quoter import QuoteEngine
    from poly_rfq.risk.limits import RiskManager
    from poly_rfq.risk.portfolio import Portfolio
    from poly_rfq.types import Fill, LegBook, LegMeta, RFQRequest

    cfg = AppConfig()
    cfg.risk.max_concurrent_pending = 1
    cfg.risk.single_combo_max_loss_usd = 1000.0
    port = Portfolio(50_000.0)
    corr = CorrelationEstimator(cfg.correlation, cfg.pricing)
    rm = RiskManager(cfg.risk, port, corr)
    qe = QuoteEngine(cfg, corr)
    creds = PolymarketCredentials(
        api_key="k",
        api_secret="c2VjcmV0",
        api_passphrase="p",
        signer_address="0x0000000000000000000000000000000000000001",
        maker_address="0x0000000000000000000000000000000000000001",
        private_key="0x" + "11" * 32,
    )

    sent_frames: list[dict[str, object]] = []
    fills: list[Fill] = []

    async def capture_send(payload: dict[str, object]) -> None:
        sent_frames.append(payload)

    live = LiveExecutor(
        cfg,
        creds,
        qe,
        rm,
        port,
        capture_send,
        i_understand_live=True,
        on_execution=fills.append,
    )
    now_ns = time.time_ns()
    now_ms = now_ns // 1_000_000
    l1 = LegMeta(leg_position_id="101", event_id="e1", category="sports")
    l2 = LegMeta(leg_position_id="102", event_id="e2", category="sports")
    books = {
        "101": LegBook(
            "101",
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=500,
            ask_depth_100=500,
            spread=0.02,
            recv_ts_ns=now_ns,
        ),
        "102": LegBook(
            "102",
            best_bid=0.49,
            best_ask=0.51,
            vwap_mid_100=0.50,
            vwap_mid_250=0.50,
            microprice=0.50,
            bid_depth_100=500,
            ask_depth_100=500,
            spread=0.02,
            recv_ts_ns=now_ns,
        ),
    }

    # 1. Concurrent RFQ burst must serialize and enforce max_concurrent_pending == 1
    rfqs = [
        RFQRequest(
            f"live-{i}",
            "u",
            "0xc_live",
            "9001",
            "9002",
            ("101", "102"),
            "BUY",
            "YES",
            "notional",
            400 * SCALE,
            now_ms + 400,
            now_ms,
            now_ns,
        )
        for i in range(4)
    ]
    decs = await asyncio.gather(*(live.handle_rfq_request(r, books, [l1, l2]) for r in rfqs))
    accepted = [d for d in decs if d is not None and d.accepted]
    assert len(accepted) == 1
    assert len(sent_frames) == 1
    assert sent_frames[0]["type"] == "RFQ_QUOTE"
    assert "quote_id" not in sent_frames[0]
    assert len(port.pending) == 1

    win_rfq_id = accepted[0].rfq_id
    # 2. ACK -> Last Look with 25% partial fill_size_e6 -> CONFIRMED execution
    await live.handle_ws_message(
        {"type": "ACK_RFQ_QUOTE", "rfq_id": win_rfq_id, "quote_id": "srv-q-1"},
        time.time_ns(),
        books,
    )
    partial_sz = accepted[0].size_e6 // 4
    await live.handle_ws_message(
        {
            "type": "RFQ_CONFIRMATION_REQUEST",
            "rfq_id": win_rfq_id,
            "quote_id": "srv-q-1",
            "fill_size_e6": str(partial_sz),
            "price_e6": str(accepted[0].quoted_price_e6),
            "confirm_by": now_ms + 1000,
        },
        time.time_ns(),
        books,
    )
    assert sent_frames[-1]["type"] == "RFQ_CONFIRMATION_RESPONSE"
    assert sent_frames[-1]["decision"] == "CONFIRM"
    assert "signer_address" not in sent_frames[-1]

    await live.handle_ws_message(
        {
            "type": "RFQ_EXECUTION_UPDATE",
            "rfq_id": win_rfq_id,
            "status": "CONFIRMED",
            "tx_hash": "0xtx1",
        },
        time.time_ns(),
        books,
    )
    assert len(fills) == 1
    assert fills[0].fill_size_e6 == partial_sz
    assert len(port.pending) == 0

    # 3. Cancel-all sends valid WS cancel payload (with addresses, without signature_type)
    rfq_cancel = RFQRequest(
        "live-cancel",
        "u",
        "0xc_cancel",
        "9003",
        "9004",
        ("101", "102"),
        "BUY",
        "YES",
        "notional",
        200 * SCALE,
        (time.time_ns() // 1_000_000) + 400,
        time.time_ns() // 1_000_000,
        time.time_ns(),
    )
    dec_c = await live.handle_rfq_request(rfq_cancel, books, [l1, l2])
    assert dec_c is not None and dec_c.accepted
    await live.handle_ws_message(
        {"type": "ACK_RFQ_QUOTE", "rfq_id": "live-cancel", "quote_id": "srv-q-2"},
        time.time_ns(),
        books,
    )
    n_canceled = await live.cancel_all_open_quotes()
    assert n_canceled == 1
    assert sent_frames[-1]["type"] == "RFQ_QUOTE_CANCEL"
    assert "signer_address" in sent_frames[-1] and "signature_type" not in sent_frames[-1]
    assert len(port.pending) == 0
    live.close()

    # 4. WS send failure deterministically rolls back pending reservation
    port_err = Portfolio(50_000.0)
    rm_err = RiskManager(cfg.risk, port_err, corr)

    async def broken_send(_p: dict[str, object]) -> None:
        raise ConnectionError("socket closed")

    live_err = LiveExecutor(cfg, creds, qe, rm_err, port_err, broken_send, i_understand_live=True)
    with pytest.raises(ConnectionError):
        await live_err.handle_rfq_request(rfq_cancel, books, [l1, l2])
    assert len(port_err.pending) == 0
    assert port_err.free_pusd == pytest.approx(50_000.0)
    live_err.close()
