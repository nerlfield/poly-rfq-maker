"""Decision recording has the same scalar inputs, not fewer pricing observations."""

import json
import random

import pytest

from poly_rfq.config import AppConfig
from poly_rfq.feeds.capture import MarketCapture
from poly_rfq.feeds.clob_ws import OrderBookState
from poly_rfq.feeds.recovery import WINDOW_NS, ContinuousJumps
from poly_rfq.pricing.leg_fair import bounded_book_mid
from poly_rfq.types import LegMeta
from tests.test_capture import CREDS, request
from tests.test_feed_recovery import T, delta, markets, snapshot


def test_empty_side_has_no_fair_recovers_within_generation():
    reader, gaps = markets()
    sh = reader._shards[0]
    history = ContinuousJumps()
    reader.on_book_update = history.update
    history.update(reader.get_leg_book("a"))

    def apply(ev, t):
        reader._apply_event_dict(ev, t, sh.conn_id, generation=1)

    for i, (bb, ba) in enumerate([(0, 0.55), (0.40, 1), (0, 1)]):
        t = T + (i + 1) * 2 * WINDOW_NS
        apply(dict(asset_id="a", event_type="best_bid_ask", best_bid=bb, best_ask=ba), t)
        book = reader.get_leg_book("a")
        assert bounded_book_mid(book) is None
        assert not history.read("a", t)[1]
        if not bb:
            assert not book.bids
        if ba == 1:
            assert not book.asks
        update = delta()
        update["price_changes"][0].update(best_bid=".45", best_ask=".55")
        apply(update, t + 1)
        assert bounded_book_mid(reader.get_leg_book("a")) is not None
        assert not history.read("a", t + WINDOW_NS)[1]
    assert not gaps and reader.two_sided_recoveries == 3
    apply(dict(event_type="best_bid_ask", asset_id="a", best_bid="nan", best_ask=0.8), t + 2)
    assert gaps and reader.get_leg_book("a") is None


def test_cached_depth_matches_cold_reconstruction():
    state = OrderBookState("a", "a")
    rng = random.Random(9933)
    for i in range(1000):
        side = rng.choice(["BUY", "SELL"])
        price = rng.randrange(1, 50) / 100
        state.apply_price_change(
            price=price if side == "BUY" else 1 - price,
            size=rng.randrange(0, 5) * 120,
            side=side,
            best_bid=None,
            best_ask=None,
            exchange_ts_ms=i,
            recv_ts_ns=T + i,
            conn_id="x",
        )
        book = state.to_leg_book()
        cold = OrderBookState("a", "a")
        cold.bids = dict(state.bids)
        cold.asks = dict(state.asks)
        cold.best_bid = max(cold.bids, default=None)
        cold.best_ask = min(cold.asks, default=None)
        cold.recv_ts_ns = T + i
        cold.conn_id = "x"
        cold.exchange_ts_ms = i
        assert book == cold.to_leg_book()


@pytest.mark.asyncio
async def test_decision_projection_exact_scalar_inputs():
    async def run(compact):
        events = []
        cap = MarketCapture(
            "offline", AppConfig().feeds, CREDS, None, events.append, decision_only=compact
        )
        try:
            for pid in ("a", "b"):
                meta = LegMeta(pid, "pair", outcome_side="Yes" if pid == "a" else "No")
                cap.catalog.upsert_leg(meta)
                cap.meta(meta, T)
            cap.clob.request_subscribe_position_ids(["a"])
            cap.clob._apply_event_dict(snapshot(), T + 1, "clob-0")
            cap.clob._apply_event_dict(delta(), T + 2, "clob-0")
            cap.health.attempt("rfq-0")
            await cap.rfq._handle_raw_text(json.dumps(request()), T + 3, "rfq-0")
            frozen = events[-1]
            cap.clob._apply_event_dict(snapshot(price=".01"), T + 4, "clob-0")
            return json.loads(frozen.encode().body), events
        finally:
            await cap.client.close()

    a, ev = await run(False)
    b, compact = await run(True)
    assert len(ev) == len(compact) + 3
    for left, right in zip(a["legs"], b["legs"], strict=True):
        assert left["book"]["bids"] and left["book"]["asks"]
        assert right["book_version"] == 2
        left["book"]["bids"] = left["book"]["asks"] = []
        left["book_version"] = 2
    assert a == b


def test_archive_dictionary_exact_byte_recovery():
    from poly_rfq.storage.journal import JournalError
    from poly_rfq.storage.journal_events import MAX_PACKET
    from poly_rfq.storage.view_pool import pack, unpack

    views = {}
    for i in range(1, 8):
        stamp = T + i
        v = {
            "book": {"vwap": 0.5000000000000001},
            "jump_observed_ns": stamp,
            "metadata": {"title": "{} } \n café"},
            "pid": "abc",
        }
        raw = json.dumps(
            {"admitted": True, "legs": [v, v], "siblings": [v], "recv_ns": stamp},
            separators=(",", ":"),
        ).encode()
        body = pack(raw, stamp, views)
        assert len(views) == 1 and unpack(body, stamp, list(views)) == raw
        with pytest.raises(JournalError, match="reference"):
            unpack(body, stamp, [])
    for b in [
        b"\x01\x00\n",
        b"{}",
        b'{"admitted":true,"missing":{}}',
        b'{"admitted":true,"legs":[{"book":null}]}',
    ]:
        assert unpack(pack(b, T, views), T, list(views)) == b
    with pytest.raises(JournalError, match="Oversized"):
        unpack(b"\1" + b"0\2", T, [b"\0" * (MAX_PACKET // 8)])


def test_pooled_archive_random_access_restart_retire(tmp_path, monkeypatch):
    from dataclasses import replace

    from poly_rfq.storage import journal_archive
    from poly_rfq.storage.capture_worker import ArchiveWorker
    from poly_rfq.storage.journal import JournalWriter, read
    from poly_rfq.storage.journal_events import Kind, Packet, Stamp
    from tests.test_desk_replay import T as tick
    from tests.test_desk_replay import _request
    from tests.test_journal import leg

    root = tmp_path / "capture"
    monkeypatch.setattr(journal_archive, "_GROUP_ROWS", 4)
    with JournalWriter(root, batch_size=1, segment_bytes=1 << 20) as writer:
        writer.offer(
            Packet.observation(
                Stamp("session", 1, 1, tick - 1, tick - 1),
                Kind.CONNECTION,
                action="begin",
                capture_profile="decisions-v1",
            )
        )
        for n in range(1, 16):
            t = tick + n
            req = replace(_request(f"ticket-{n}"), recv_ts_ns=t)
            writer.offer(
                Packet.request(
                    Stamp("rfq", 1, n, t, t),
                    req,
                    admitted=True,
                    reason="ok",
                    policy="recorded",
                    legs=tuple(replace(leg(p), jump_observed_ns=t) for p in ("a", "b")),
                )
            )
    events = list(read(root))
    arch = ArchiveWorker(root, min_free_gib=0, retire_after_s=0)
    assert arch.run_once()["retired"] > 0
    assert list(read(root, archive=True, after=3, through=12)) == events[3:12]
    assert list(read(root)) == events
    assert arch.run_once()["published"] == 0


def test_duration_requires_delivered_rfqs_and_exact_span():
    from scripts.capture_report import duration_check

    end = T + 86_400 * 10**9
    assert not duration_check(None, None, 0, 86_400)["rfq_span_met"]
    assert not duration_check(T, end - 1, 0, 86_400)["rfq_span_met"]
    data = duration_check(T, end, 2 * 10**9, 86_400)
    assert data["rfq_span_met"] and data["longest_rfq_silence_s"] == 2
    with pytest.raises(ValueError):
        duration_check(T, end, 0, -1)
