"""Regression tests for high-churn subscriptions and continuous observation costs."""

import random

import pytest

from poly_rfq.feeds.clob_ws import mirror_leg_book, mirrored_jump_mid
from poly_rfq.feeds.recovery import WINDOW_NS, ContinuousJumps
from poly_rfq.pricing.correlation import _JumpWindow
from poly_rfq.pricing.leg_fair import bounded_book_mid
from poly_rfq.types import BookLevel, LegBook, LegMeta
from tests.test_feed_recovery import T, markets, snapshot


def test_ticket_priority_and_no_prefetch_churn():
    reader, gaps = markets()
    reader.catalog.upsert_leg(LegMeta("c", "cond-c"))
    reader._min_evict_dwell_s = 0
    lru = list(reader._token_to_shard)
    assert reader.request_subscribe_position_ids(["a", "c"], prefetch=True) == 0
    assert list(reader._token_to_shard) == lru and not gaps
    assert reader.prefetch_skipped == 1
    # a is LRU, but needed later on this ticket.
    assert reader.request_subscribe_position_ids(["c", "a"]) == 1
    assert gaps == [(("b",), "eviction")]
    assert reader.subscribed_token_count == 2 and reader.get_leg_book("a")


@pytest.mark.parametrize("phase", ["wired", "subscribing", "retired"])
def test_late_snapshot_rejected_when_token_moves(phase):
    reader, gaps = markets()
    a, b = reader._shards
    reader._min_evict_dwell_s = 0
    reader.catalog.upsert_leg(LegMeta("c", "cond-c"))
    reader.request_subscribe_position_ids(["c"])  # a -> c
    assert reader._token_to_shard["c"] == 0
    reader.request_subscribe_position_ids(["b"])  # c is now LRU, on a's previous shard
    if phase == "retired":
        a.wired.clear()
        a.retired.add("a")
    elif phase == "subscribing":
        a.subscribing = dict(a.wired)
        a.wired.clear()
    assert reader.request_subscribe_position_ids(["a"]) == 1
    assert reader.rerouted == 1 and reader._token_to_shard["a"] == 1
    assert reader.forced_rotations == 0
    b.wired["a"] = b.tokens["a"]
    reader._apply_event_dict(snapshot("a"), T + 1, a.conn_id, generation=1)
    assert reader.get_leg_book("a") is None
    reader._apply_event_dict(snapshot("a"), T + 2, b.conn_id, generation=1)
    assert reader.get_leg_book("a").recv_ts_ns == T + 2


@pytest.mark.asyncio
async def test_unavoidable_reuse_still_requires_generation_change():
    reader, _ = markets(capacity=2, per_socket=2)
    reader._max_sockets = 1
    a = reader._shards[0]
    reader.unsubscribe_position_ids(["a"], mark_resolved=False)
    a.retired.add("a")
    del a.wired["a"]
    assert reader.request_subscribe_position_ids(["a"]) == 1
    with pytest.raises(ConnectionError, match="fresh socket"):
        await reader._subscribe(None, a, None, {"a": a.tokens["a"]}, True)
    assert reader.forced_rotations == 1
    assert reader.get_leg_book("a") is None


def test_exact_mirrored_jump_including_thin_depth_and_bbo_ahead_of_l2():
    rng = random.Random(21)
    for i in range(3000):
        bid = rng.randint(12, 850) / 1000
        ask = bid + rng.randint(1, 120) / 1000

        def levels(p, side):
            return tuple(
                BookLevel(p + side * k / 1000, rng.uniform(0.01, 300))
                for k in range(rng.randrange(11))
            )

        b = LegBook(
            "a",
            bids=levels(bid, -1),
            asks=levels(ask, 1),
            best_bid=bid if i % 4 else bid - 0.001,
            best_ask=ask if i % 7 else None,
        )
        assert mirrored_jump_mid(b) == bounded_book_mid(mirror_leg_book(b, "b"))


def test_packed_ticks_match_reference_through_growth_wrap_expiry_and_reset():
    actual = ContinuousJumps()
    oracle = _JumpWindow()
    rng = random.Random(11)
    for i in range(15000):
        ts = T + i * 20_000_000
        price = rng.randrange(1, 100) / 100 if i < 5000 else i / 16000
        oracle.add(ts, price, WINDOW_NS)
        actual.update_mid("a", ts, price)
        if i % 97 == 0 or i in (127, 128, 255, 256, 2048, 2049):
            for future in (0, WINDOW_NS - 40_000_000, WINDOW_NS + 1):
                now = ts + future
                assert actual.read("a", now) == (
                    oracle.range_abs(now - WINDOW_NS, now),
                    now - T >= WINDOW_NS,
                )
    actual.update_mid("a", T, 0.14)
    assert actual.read("a", T) == (0, False)


@pytest.mark.asyncio
async def test_live_coverage_separates_old_and_one_sided(tmp_path):
    import json

    from poly_rfq.config import FeedsConfig
    from poly_rfq.feeds.capture import MarketCapture
    from scripts.feed_health_report import summarize
    from tests.test_capture import CREDS, request

    cap = MarketCapture(
        "offline",
        FeedsConfig(clob_ws_max_sockets=1),
        CREDS,
        None,
        lambda _e: None,
        decision_only=True,
    )
    try:
        cap.health.record("start", settings={})
        cap.health.attempt("rfq-0")

        async def ticket(t):
            await cap.rfq._handle_raw_text(json.dumps(request(str(t))), t, "rfq-0")

        for pid in ("a", "b"):
            meta = LegMeta(pid, "cond-" + pid)
            cap.catalog.upsert_leg(meta)
            cap.meta(meta, T)
        await ticket(T + 1)
        for pid in ("a", "b"):
            cap.clob._apply_event_dict(snapshot(pid), T + 2, "clob-0")
        await ticket(T + 2 + 15_000_000_000)
        await ticket(T + 3 + 15_000_000_000)
        cap.clob._apply_event_dict(dict(snapshot("b"), asks=[]), T + 16_000_000_000, "clob-0")
        cap.clob._apply_event_dict(snapshot("a"), T + 16_000_000_000, "clob-0")
        await ticket(T + 16_000_000_001)
        assert cap.ticket_books == dict(
            missing=1, stale_two_sided=1, unusable_touch=1, fresh_two_sided=1
        )
        cap.health.sample({"ticket_books": dict(cap.ticket_books)})
        path = tmp_path / "health.jsonl"
        await cap.health.flush(path)
        info = summarize(path)
        assert sum(info["ticket_books"].values()) == info["requests"] == 4
        assert info["fresh_fraction"] == 0.5 and info["fresh_two_sided_fraction"] == 0.25
    finally:
        await cap.client.close()
