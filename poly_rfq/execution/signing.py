"""Polymarket Exchange v3 EIP-712 + ERC-7739 signing, CLOB L2 HMAC headers & read-only web3 preflight.

Contract addresses & signing formats follow agent_docs/library/polymarket_combos_rfq_spec.md
(Polygon mainnet, chainId: 137).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from typing import Any

from eth_account import Account
from eth_account.messages import encode_typed_data
from web3 import Web3

from poly_rfq.config import PolymarketCredentials
from poly_rfq.fixed_point import MakerOrderAmounts, e6_to_float

# Official Polymarket Combos Polygon mainnet contracts (chainId: 137)
POLYGON_CHAIN_ID = 137
PUSD_ADDRESS = "0xC011a7E12a19f7B1f670d46F03B03f3342E82DFB"
EXCHANGE_V3_ADDRESS = "0xe3333700cA9d93003F00f0F71f8515005F6c00Aa"
ROUTER_ADDRESS = "0x12121212006e4CD160D18e3f00711DA5c3372600"
POSITION_MANAGER_ADDRESS = "0x006F54F7f9A22e0000CC2AB60031000000ae9fEF"
AUTO_REDEEMER_ADDRESS = "0xa1200000d0002264C9a1698e001292D00E1b00af"
COMBINATORIAL_MODULE_ADDRESS = "0x30000034706c7d8e12009dab006be20000c031a8"
DEPOSIT_WALLET_FACTORY = "0x00000000000Fb5C9ADea0298D729A0CB3823Cc07"
PROXY_WALLET_FACTORY = "0xaB45c5A4B0c941a2F231C04C3f49182e1A254052"
RELAY_HUB_ADDRESS = "0xD216153c06E857cD7f72665E0aF1d7D82172F494"

ZERO_BYTES32 = "0x" + ("00" * 32)

EXCHANGE_V3_DOMAIN: dict[str, Any] = {
    "name": "Polymarket CTF Exchange",
    "version": "3",
    "chainId": POLYGON_CHAIN_ID,
    "verifyingContract": EXCHANGE_V3_ADDRESS,
}

ORDER_TYPE_FIELDS: list[dict[str, str]] = [
    {"name": "salt", "type": "uint256"},
    {"name": "maker", "type": "address"},
    {"name": "signer", "type": "address"},
    {"name": "tokenId", "type": "uint256"},
    {"name": "makerAmount", "type": "uint256"},
    {"name": "takerAmount", "type": "uint256"},
    {"name": "side", "type": "uint8"},
    {"name": "signatureType", "type": "uint8"},
    {"name": "timestamp", "type": "uint256"},
    {"name": "metadata", "type": "bytes32"},
    {"name": "builder", "type": "bytes32"},
]

ORDER_TYPE_STRING = (
    "Order(uint256 salt,address maker,address signer,uint256 tokenId,"
    "uint256 makerAmount,uint256 takerAmount,uint8 side,uint8 signatureType,"
    "uint256 timestamp,bytes32 metadata,bytes32 builder)"
)

TYPED_DATA_SIGN_TYPES: dict[str, list[dict[str, str]]] = {
    "TypedDataSign": [
        {"name": "contents", "type": "Order"},
        {"name": "name", "type": "string"},
        {"name": "version", "type": "string"},
        {"name": "chainId", "type": "uint256"},
        {"name": "verifyingContract", "type": "address"},
        {"name": "salt", "type": "bytes32"},
    ],
    "Order": ORDER_TYPE_FIELDS,
}

# Minimal ABIs for read-only Polygon RPC allowance/balance preflight checks
_ERC20_ABI = [
    {
        "constant": True,
        "inputs": [{"name": "account", "type": "address"}],
        "name": "balanceOf",
        "outputs": [{"name": "", "type": "uint256"}],
        "type": "function",
    },
    {
        "constant": True,
        "inputs": [
            {"name": "owner", "type": "address"},
            {"name": "spender", "type": "address"},
        ],
        "name": "allowance",
        "outputs": [{"name": "", "type": "uint256"}],
        "type": "function",
    },
]

_ERC1155_ABI = [
    {
        "constant": True,
        "inputs": [
            {"name": "account", "type": "address"},
            {"name": "operator", "type": "address"},
        ],
        "name": "isApprovedForAll",
        "outputs": [{"name": "", "type": "bool"}],
        "type": "function",
    }
]


def _normalize_bytes32(hex_str: str) -> bytes:
    clean = hex_str[2:] if hex_str.startswith("0x") else hex_str
    raw = bytes.fromhex(clean)
    if len(raw) != 32:
        raise ValueError(f"Expected 32 bytes, got {len(raw)}")
    return raw


def build_exchange_v3_order_dict(
    *,
    amounts: MakerOrderAmounts,
    maker_address: str,
    signer_address: str,
    signature_type: int,
    salt: int | None = None,
    timestamp_s: int | None = None,
    metadata: str = ZERO_BYTES32,
    builder: str = ZERO_BYTES32,
) -> dict[str, Any]:
    """Build wire-format Exchange v3 Order dictionary with stringified integer fields."""
    if signature_type not in (0, 1, 2, 3):
        raise ValueError(f"signature_type must be 0..3, got {signature_type}")
    maker = Web3.to_checksum_address(maker_address)
    signer = Web3.to_checksum_address(signer_address)
    if signature_type == 3:
        # Deposit Wallet (POLY_1271) strictly requires maker == signer == depositWallet
        signer = maker

    order_salt = secrets.randbits(64) if salt is None else int(salt)
    ts_s = int(time.time()) if timestamp_s is None else int(timestamp_s)
    return {
        "salt": str(order_salt),
        "maker": maker,
        "signer": signer,
        "tokenId": str(amounts.token_id),
        "makerAmount": str(amounts.maker_amount),
        "takerAmount": str(amounts.taker_amount),
        "side": int(amounts.maker_side),
        "signatureType": int(signature_type),
        "timestamp": str(ts_s),
        "metadata": metadata,
        "builder": builder,
    }


def sign_exchange_v3_order(
    *,
    amounts: MakerOrderAmounts,
    maker_address: str,
    signer_address: str,
    signature_type: int,
    private_key: str,
    salt: int | None = None,
    timestamp_s: int | None = None,
    metadata: str = ZERO_BYTES32,
    builder: str = ZERO_BYTES32,
    deposit_wallet_domain_name: str = "DepositWallet",
    deposit_wallet_domain_version: str = "1",
) -> dict[str, Any]:
    """Sign an Exchange v3 Order for EOA/Proxy/Safe (0/1/2) or ERC-7739 Deposit Wallet (3).

    Returns the complete `signed_order` object ready for WS `RFQ_QUOTE` or REST `/v1/maker/quotes`.
    """
    order_wire = build_exchange_v3_order_dict(
        amounts=amounts,
        maker_address=maker_address,
        signer_address=signer_address,
        signature_type=signature_type,
        salt=salt,
        timestamp_s=timestamp_s,
        metadata=metadata,
        builder=builder,
    )
    typed_data_values: dict[str, Any] = {
        "salt": int(order_wire["salt"]),
        "maker": order_wire["maker"],
        "signer": order_wire["signer"],
        "tokenId": int(order_wire["tokenId"]),
        "makerAmount": int(order_wire["makerAmount"]),
        "takerAmount": int(order_wire["takerAmount"]),
        "side": int(order_wire["side"]),
        "signatureType": int(order_wire["signatureType"]),
        "timestamp": int(order_wire["timestamp"]),
        "metadata": _normalize_bytes32(order_wire["metadata"]),
        "builder": _normalize_bytes32(order_wire["builder"]),
    }

    app_signable = encode_typed_data(
        domain_data=EXCHANGE_V3_DOMAIN,
        message_types={"Order": ORDER_TYPE_FIELDS},
        message_data=typed_data_values,
    )

    if signature_type in (0, 1, 2):
        signed = Account.sign_message(app_signable, private_key=private_key)
        sig_hex = "0x" + bytes(signed.signature).hex()
    else:
        # Deposit Wallet (signature_type == 3, POLY_1271):
        # 1. Sign EIP-712 TypedDataSign over Order with Deposit Wallet domain
        # 2. Wrap per ERC-7739: concat(innerSig, appDomainSeparator, contentsHash, utf8(ORDER_TYPE), uint16_be(len))
        deposit_domain = {
            "name": deposit_wallet_domain_name,
            "version": deposit_wallet_domain_version,
            "chainId": POLYGON_CHAIN_ID,
            "verifyingContract": order_wire["maker"],
        }
        tds_message = {
            "contents": typed_data_values,
            "name": EXCHANGE_V3_DOMAIN["name"],
            "version": EXCHANGE_V3_DOMAIN["version"],
            "chainId": EXCHANGE_V3_DOMAIN["chainId"],
            "verifyingContract": EXCHANGE_V3_DOMAIN["verifyingContract"],
            "salt": bytes(32),
        }
        tds_signable = encode_typed_data(
            domain_data=deposit_domain,
            message_types=TYPED_DATA_SIGN_TYPES,
            message_data=tds_message,
        )
        inner_sig = bytes(Account.sign_message(tds_signable, private_key=private_key).signature)
        app_domain_separator = bytes(app_signable.header)
        contents_hash = bytes(app_signable.body)
        contents_descr = ORDER_TYPE_STRING.encode("utf-8")
        erc7739_sig = (
            inner_sig
            + app_domain_separator
            + contents_hash
            + contents_descr
            + len(contents_descr).to_bytes(2, byteorder="big")
        )
        sig_hex = "0x" + erc7739_sig.hex()

    return {**order_wire, "signature": sig_hex}


def build_l2_rest_headers(
    credentials: PolymarketCredentials,
    *,
    method: str,
    path_no_query: str,
    body: str = "",
    timestamp_s: int | None = None,
) -> dict[str, str]:
    """Compute exact Polymarket CLOB L2 HMAC-SHA256 REST authentication headers.

    POLY_SIGNATURE = base64url_padded(HMAC_SHA256(base64_decode(secret), ts + METHOD + PATH_NO_QUERY + BODY))
    """
    ts_str = str(int(time.time()) if timestamp_s is None else int(timestamp_s))
    msg = f"{ts_str}{method.upper()}{path_no_query}{body}".encode()
    # Support both standard base64 and base64url secrets gracefully
    secret_padded = credentials.api_secret + "=" * (-len(credentials.api_secret) % 4)
    secret_bytes = base64.urlsafe_b64decode(secret_padded)
    digest = hmac.new(secret_bytes, msg, hashlib.sha256).digest()
    sig_b64url = base64.urlsafe_b64encode(digest).decode("ascii")
    return {
        "POLY_ADDRESS": credentials.address or credentials.signer_address,
        "POLY_API_KEY": credentials.api_key,
        "POLY_PASSPHRASE": credentials.api_passphrase,
        "POLY_TIMESTAMP": ts_str,
        "POLY_SIGNATURE": sig_b64url,
    }


# ---------------------------------------------------------------------------
# Exact WS vs REST wire payload builders (enforcing asyncapi-rfq vs openapi differences)
# ---------------------------------------------------------------------------


def build_ws_rfq_quote_payload(
    *,
    rfq_id: str,
    price_e6: int,
    size_e6: int,
    signed_order: dict[str, Any],
) -> dict[str, Any]:
    """WS RFQ_QUOTE: MUST OMIT quote_id, signer_address, maker_address, signature_type at top level."""
    return {
        "type": "RFQ_QUOTE",
        "rfq_id": rfq_id,
        "price_e6": str(price_e6),
        "size_e6": str(size_e6),
        "signed_order": signed_order,
    }


def build_rest_rfq_quote_payload(
    *,
    rfq_id: str,
    quote_id: str,
    price_e6: int,
    size_e6: int,
    signed_order: dict[str, Any],
    signer_address: str,
    maker_address: str,
    signature_type: int,
) -> dict[str, Any]:
    """REST POST /v1/maker/quotes: REQUIRES quote_id, signer_address, maker_address, signature_type."""
    return {
        "rfq_id": rfq_id,
        "quote_id": quote_id,
        "price_e6": str(price_e6),
        "size_e6": str(size_e6),
        "signed_order": signed_order,
        "signer_address": signer_address,
        "maker_address": maker_address,
        "signature_type": int(signature_type),
    }


def build_ws_rfq_cancel_payload(
    *,
    rfq_id: str,
    quote_id: str,
    signer_address: str,
    maker_address: str,
) -> dict[str, Any]:
    """WS RFQ_QUOTE_CANCEL: INCLUDES signer_address & maker_address, OMITS signature_type."""
    return {
        "type": "RFQ_QUOTE_CANCEL",
        "rfq_id": rfq_id,
        "quote_id": quote_id,
        "signer_address": signer_address,
        "maker_address": maker_address,
    }


def build_rest_rfq_cancel_payload(
    *,
    rfq_id: str,
    quote_id: str,
    signer_address: str,
    maker_address: str,
    signature_type: int,
) -> dict[str, Any]:
    """REST POST /v1/maker/quotes/cancel: INCLUDES signer_address, maker_address & signature_type."""
    return {
        "rfq_id": rfq_id,
        "quote_id": quote_id,
        "signer_address": signer_address,
        "maker_address": maker_address,
        "signature_type": int(signature_type),
    }


def build_ws_confirmation_payload(
    *,
    rfq_id: str,
    quote_id: str,
    decision: str,
) -> dict[str, Any]:
    """WS RFQ_CONFIRMATION_RESPONSE: OMITS identity fields."""
    dec_u = decision.upper()
    if dec_u not in ("CONFIRM", "DECLINE"):
        raise ValueError(f"Invalid Last Look decision: {decision!r}")
    return {
        "type": "RFQ_CONFIRMATION_RESPONSE",
        "rfq_id": rfq_id,
        "quote_id": quote_id,
        "decision": dec_u,
    }


def build_rest_confirmation_payload(
    *,
    rfq_id: str,
    quote_id: str,
    decision: str,
    signer_address: str,
    maker_address: str,
    signature_type: int,
) -> dict[str, Any]:
    """REST POST /v1/maker/confirmations: INCLUDES identity fields."""
    dec_u = decision.upper()
    if dec_u not in ("CONFIRM", "DECLINE"):
        raise ValueError(f"Invalid Last Look decision: {decision!r}")
    return {
        "rfq_id": rfq_id,
        "quote_id": quote_id,
        "decision": dec_u,
        "signer_address": signer_address,
        "maker_address": maker_address,
        "signature_type": int(signature_type),
    }


# ---------------------------------------------------------------------------
# Read-only Polygon on-chain RPC preflight helper via web3
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class WalletPreflightStatus:
    maker_address: str
    chain_id: int
    pusd_balance_e6: int
    pusd_allowance_exchange_v3_e6: int
    pusd_allowance_router_e6: int
    position_manager_approved_exchange_v3: bool
    position_manager_approved_router: bool
    warnings: tuple[str, ...]
    min_balance_usd: float = 100.0

    @property
    def pusd_balance_usd(self) -> float:
        return e6_to_float(self.pusd_balance_e6)

    @property
    def ready_for_live(self) -> bool:
        return (
            self.chain_id == POLYGON_CHAIN_ID
            and self.pusd_balance_e6 > 0
            and self.pusd_balance_usd >= self.min_balance_usd
            and self.pusd_allowance_exchange_v3_e6 > 0
            and self.position_manager_approved_exchange_v3
        )


def check_polygon_wallet_preflight(
    maker_address: str,
    *,
    rpc_url: str = "https://polygon-bor-rpc.publicnode.com",
    min_balance_usd: float = 100.0,
    w3: Web3 | None = None,
) -> WalletPreflightStatus:
    """Read-only Polygon RPC check of pUSD balance and ExchangeV3 / Router approvals."""
    client = w3 or Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 10}))
    maker = Web3.to_checksum_address(maker_address)
    chain_id = int(client.eth.chain_id)

    pusd = client.eth.contract(address=Web3.to_checksum_address(PUSD_ADDRESS), abi=_ERC20_ABI)
    pos_mgr = client.eth.contract(
        address=Web3.to_checksum_address(POSITION_MANAGER_ADDRESS),
        abi=_ERC1155_ABI,
    )
    exch = Web3.to_checksum_address(EXCHANGE_V3_ADDRESS)
    router = Web3.to_checksum_address(ROUTER_ADDRESS)

    bal_e6 = int(pusd.functions.balanceOf(maker).call())
    allow_exch_e6 = int(pusd.functions.allowance(maker, exch).call())
    allow_router_e6 = int(pusd.functions.allowance(maker, router).call())
    pm_exch = bool(pos_mgr.functions.isApprovedForAll(maker, exch).call())
    pm_router = bool(pos_mgr.functions.isApprovedForAll(maker, router).call())

    warnings: list[str] = []
    if chain_id != POLYGON_CHAIN_ID:
        warnings.append(
            f"Unexpected chain_id={chain_id} (expected Polygon mainnet {POLYGON_CHAIN_ID})"
        )
    if e6_to_float(bal_e6) < min_balance_usd:
        warnings.append(f"pUSD balance ${e6_to_float(bal_e6):.2f} < minimum ${min_balance_usd:.2f}")
    if allow_exch_e6 <= 0:
        warnings.append("pUSD ERC-20 allowance for ExchangeV3 is 0")
    if allow_router_e6 <= 0:
        warnings.append(
            "pUSD ERC-20 allowance for Router is 0 (needed for Collateral Return / merge)"
        )
    if not pm_exch:
        warnings.append("PositionManager ERC-1155 isApprovedForAll(ExchangeV3) is False")
    if not pm_router:
        warnings.append("PositionManager ERC-1155 isApprovedForAll(Router) is False")

    return WalletPreflightStatus(
        maker_address=maker,
        chain_id=chain_id,
        pusd_balance_e6=bal_e6,
        pusd_allowance_exchange_v3_e6=allow_exch_e6,
        pusd_allowance_router_e6=allow_router_e6,
        position_manager_approved_exchange_v3=pm_exch,
        position_manager_approved_router=pm_router,
        warnings=tuple(warnings),
        min_balance_usd=min_balance_usd,
    )
