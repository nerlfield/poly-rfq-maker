"""Delivery must be verified on the physical stream before freezing a quote."""

import asyncio

import pytest
import websockets
from websockets.asyncio.client import connect

from poly_rfq.config import FeedsConfig
from poly_rfq.feeds.catalog import MarketCatalog
from poly_rfq.feeds.clob_ws import ClobMarketListener
from poly_rfq.feeds.delivery import MarketDelivery, TimedMarketConnection
from poly_rfq.feeds.health import FeedHealth
from poly_rfq.types import LegMeta
from tests import test_ws_quote_guard as guard
from tests.test_feed_recovery import T, delta, markets, snapshot

MS, S, clock = guard.MS, guard.S, guard.clock

C = "clob-0"


def heartbeat(h, conn=C):
    h.ping(conn)
    h.pong(conn)


def ready(reader):
    h = reader.health = FeedHealth("test")
    for sh in reader._shards:
        h.attempt(sh.conn_id)
        h.subscribed(sh.conn_id, list(sh.tokens))
        for token in sh.tokens:
            h.snapshot(sh.conn_id, token)
        heartbeat(h, sh.conn_id)
    return h


def change(reader, ts, *, age=0, pid="a", conn=C, gen=1):
    event = dict(delta(pid), timestamp=str((ts - age) // MS))
    reader._apply_event_dict(event, ts, conn, generation=gen)


def proof(reader, pid, ts):
    return reader.quote_book(pid, ts)[1].ws_verified_ns


def test_delayed_price_change_despite_healthy_heartbeat(clock):
    reader, gaps = markets()
    h = ready(reader)
    now = clock[0]
    frozen = reader.quote_book("a", now)[1]
    assert frozen.ws_verified_ns == now
    change(reader, now, age=11 * S)
    assert proof(reader, "a", now) == 0
    assert proof(reader, "b", now) == now  # unaffected socket
    assert h.connections[C].pong_ns == now
    assert not gaps and not reader.reconnects
    assert frozen.best_bid == 0.4 and frozen.ws_verified_ns == now
    assert reader.get_leg_book("a").best_bid == 0.45  # still consume the stream


def test_shared_socket_quarantine(clock):
    reader, gaps = markets(per_socket=2)
    h = ready(reader)
    now = clock[0]
    assert all(proof(reader, p, now) == now for p in "ab")
    change(reader, now, age=11 * S)
    assert all(proof(reader, p, now) == 0 for p in "ab")
    clock[0] += MS
    heartbeat(h)
    assert proof(reader, "b", clock[0]) == 0
    h.ping(C)
    clock[0] += MS
    change(reader, clock[0])
    h.pong(C)  # PING went out before recovery evidence.
    assert proof(reader, "b", clock[0]) == 0
    clock[0] += MS
    heartbeat(h)
    assert all(proof(reader, p, clock[0]) == clock[0] for p in "ab")
    assert not gaps and reader.get_leg_book("b").recv_ts_ns == T
    assert proof(reader, "b", now) == 0  # no retroactive recovery


def test_repeated_fault_cancels_recovery_and_book_needs_own_evidence(clock):
    reader, _ = markets(per_socket=2)
    h = ready(reader)
    change(reader, clock[0], age=5 * S)
    change(reader, clock[0], pid="b")
    clock[0] += MS
    h.ping(C)
    change(reader, clock[0], age=6 * S)
    h.pong(C)
    assert proof(reader, "b", clock[0]) == 0
    change(reader, clock[0], pid="b")
    clock[0] += MS
    heartbeat(h)
    assert proof(reader, "b", clock[0]) == clock[0]
    assert proof(reader, "a", clock[0]) == 0
    change(reader, clock[0])
    assert proof(reader, "a", clock[0]) == clock[0]
    actions = [r["event"] for r in h.events if r["event"].startswith("delivery_")]
    assert actions == ["delivery_block", "delivery_recovered"]


def test_mirrored_quote_uses_actual_source(clock):
    reader, _ = markets(complement=True)
    ready(reader)
    now = clock[0]
    assert proof(reader, "b", now) == now
    change(reader, now, age=5 * S)
    physical, book = reader.quote_book("b", now)
    assert physical == "a" and book.conn_id == C and book.ws_verified_ns == 0


@pytest.mark.parametrize(
    "age,ok", [(4999 * MS, True), (5 * S, False), (-S, True), (-1001 * MS, False)]
)
@pytest.mark.parametrize("bbo", [False, True])
def test_increment_boundaries(clock, age, ok, bbo):
    reader, _ = markets()
    ready(reader)
    now = clock[0]
    event = (
        dict(event_type="best_bid_ask", asset_id="a", best_bid=0.4, best_ask=0.55)
        if bbo
        else delta()
    )
    reader._apply_event_dict(dict(event, timestamp=(now - age) // MS), now, C, generation=1)
    assert proof(reader, "a", now) == (now if ok else 0)


@pytest.mark.parametrize("stamp", [None, "bad", 0, -1, True, 1e100, "1" * 512])
def test_unusable_increment_timestamp_is_not_a_new_proof(clock, stamp):
    reader, _ = markets(per_socket=2)
    ready(reader)
    reader._apply_event_dict(dict(delta(), timestamp=stamp), clock[0], C, generation=1)
    assert all(proof(reader, p, clock[0]) == 0 for p in "ab")
    assert reader.delivery_sample()[C]["increment_skew"]["missing"] == 1


def test_old_snapshot_is_not_delay_and_cannot_lift_a_block(clock):
    reader, _ = markets(per_socket=2)
    h = ready(reader)
    now = clock[0]
    old = dict(snapshot("a"), timestamp=(now - 600 * S) // MS)
    reader._apply_event_dict(old, now, C, generation=1)
    assert proof(reader, "a", now) == now
    assert reader.get_leg_book("a").exchange_ts_ms == old["timestamp"]
    change(reader, now, age=9 * S)
    reader._apply_event_dict(old, now, C, generation=1)
    clock[0] += MS
    heartbeat(h)
    assert proof(reader, "b", clock[0]) == 0
    stats = reader.delivery_sample()[C]
    assert stats["snapshot_skew"]["ge_5s"] == 2 and stats["increment_skew"]["ge_5s"] == 1
    assert stats["blocked"] and reader.delivery_sample()[C]["snapshot_skew"]["events"] == 0
    assert proof(reader, "a", clock[0]) == 0


def test_disconnect_resets_only_this_generation(clock):
    reader, _ = markets()
    h = ready(reader)
    now = clock[0]
    sh = reader._shards[0]
    change(reader, now, age=7 * S)
    sh.delivery.pending_ns.append(now - S)
    reader._disconnect(sh, 1)
    sh.generation += 1
    sh.connected = True
    sh.wired.update(sh.tokens)
    h.attempt(C)
    h.subscribed(C, ["a"])
    heartbeat(h)
    assert reader.quote_book("a", now)[1] is None
    reader._apply_event_dict(snapshot(), now, C, generation=2)
    assert proof(reader, "a", now) == now
    change(reader, now, gen=1, age=10 * S)
    change(reader, now, pid="b", age=10 * S)  # wrong socket
    h.delivery_fault(C, 1, "old_generation")
    assert proof(reader, "a", now) == now and not sh.delivery.pending_ns
    change(reader, now, age=7 * S, gen=2)
    change(reader, now, gen=1)
    clock[0] += MS
    heartbeat(h)
    assert proof(reader, "a", clock[0]) == 0


def test_queue_blocks_before_consumption_without_exchange_clock(clock):
    reader, _ = markets(per_socket=2)
    ready(reader)
    now = clock[0]
    q = reader._shards[0].delivery
    q.pending_ns.append(now - S + 1)
    assert proof(reader, "b", now) == now
    clock[0] += 1
    assert proof(reader, "b", clock[0]) == 0
    assert reader.delivery_sample()[C]["oldest_ms"] == 1000
    assert not q.dequeue()
    assert q.sample()["wait_ge_1s"] == 1
    with pytest.raises(ConnectionError):
        q.dequeue()


async def test_fragmented_binary_and_text_arrival_accounting():
    async def send(ws):
        await ws.send(["hello", " world"])
        await ws.ping()
        await ws.send([b"binary", b" message"])
        await ws.send("PONG")
        await ws.wait_closed()

    async with websockets.serve(send, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with connect(f"ws://127.0.0.1:{port}", create_connection=TimedMarketConnection) as ws:
            q = MarketDelivery(ws.pending_ns)
            async with asyncio.timeout(3):
                while len(q.pending_ns) < 3:
                    await asyncio.sleep(0.001)
                assert len(q.pending_ns) == 3
                for msg in ("hello world", b"binary message", "PONG"):
                    assert await ws.recv() == msg
                    assert q.dequeue()
            assert not q.pending_ns
            data = q.sample()
            assert data["messages"] == data["peak_pending"] == 3


def test_balanced_admission_and_capacity_without_moving_owners():
    cfg = FeedsConfig(
        clob_ws_max_sockets=4, clob_ws_tokens_per_socket=10, clob_ws_max_tracked_legs=39
    )
    reader = ClobMarketListener(cfg, MarketCatalog())
    tokens = [str(i) for i in range(40)]
    for token in tokens:
        reader.catalog.upsert_leg(LegMeta(token, token))
    assert reader.request_subscribe_position_ids(tokens[:9]) == 9
    assert [len(sh.tokens) for sh in reader._shards] == [3, 2, 2, 2]
    owners = dict(reader._token_to_shard)
    assert reader.request_subscribe_position_ids(tokens, prefetch=True) == 30
    assert max(len(sh.tokens) for sh in reader._shards) == 10
    assert reader.subscribed_token_count == 39 and reader.evictions == 0
    assert owners.items() <= reader._token_to_shard.items()
    reader.unsubscribe_position_ids(["1", "5"], mark_resolved=True)
    assert reader.request_subscribe_position_ids(["39"]) == 1
    assert reader._token_to_shard["39"] == 1


def test_increment_counts_once_for_multiple_tokens_and_ignores_wrong_owner(clock):
    reader, _ = markets(per_socket=2)
    ready(reader)
    now = clock[0]
    change(reader, now, pid="not_subscribed", age=8 * S)
    assert all(proof(reader, p, now) == now for p in "ab")
    event = dict(delta(), timestamp=(now - 8 * S) // MS)
    event["price_changes"].extend(delta("b")["price_changes"])
    reader._apply_event_dict(event, now, C, generation=1)
    assert all(proof(reader, p, now) == 0 for p in "ab")
    assert all(reader.get_leg_book(p).best_bid == 0.45 for p in "ab")
    assert reader.delivery_sample()[C]["increment_skew"]["events"] == 1
