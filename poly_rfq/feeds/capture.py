"""Read-only v2 market sequencer. All methods run on the feed loop; no storage IO."""

from __future__ import annotations

import asyncio
import time
from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import replace

from poly_rfq.feeds.catalog import CatalogClient, MarketCatalog
from poly_rfq.feeds.clob_ws import ClobMarketListener
from poly_rfq.feeds.delivery import DELIVERY_POLICY
from poly_rfq.feeds.health import FeedHealth, fresh_book
from poly_rfq.feeds.recovery import ContinuousJumps
from poly_rfq.feeds.rfq_ws import CombosRFQListener
from poly_rfq.pricing.leg_fair import bounded_book_mid
from poly_rfq.pricing.physics import extract_match_key, parse_sport_from_meta
from poly_rfq.storage.ingress import Observation
from poly_rfq.storage.journal_events import Kind, LegView, Stamp


class CaptureHealth(FeedHealth):
    def __init__(self, session, lifecycle):
        super().__init__(session)
        self.lifecycle = lifecycle

    def record(self, event, conn_id="", **fields):
        super().record(event, conn_id, **fields)
        if conn_id and event in {
            "attempt",
            "connected",
            "authenticated",
            "first_snapshot",
            "disconnect",
            "ping_failed",
            "subscription_failed",
        }:
            self.lifecycle(
                Kind.CONNECTION, conn_id, self.events[-1]["ts_ns"], action=event, **fields
            )


class MarketCapture:
    """One independent market state and one requester admission policy per capture."""

    def __init__(
        self,
        session,
        config,
        creds,
        bot_filter,
        emit: Callable[[Observation], None],
        *,
        decision_only=False,
    ):
        self.emit = emit
        self.decision_only = decision_only
        self.depth_seen = 0
        self.ticket_books = Counter()
        self.failure = None
        self.health = CaptureHealth(session, self._guard(self.publish))
        self.counters = {}
        self.seq = 0
        self.jumps = ContinuousJumps()
        self.books = {}
        self.views = {}
        self.metadata = OrderedDict()
        self.catalog = MarketCatalog(max_legs=250_000)
        self.pending = asyncio.Queue(maxsize=4096)
        self.resolving = set()
        self.client = CatalogClient(
            config,
            self.catalog,
            on_leg_metadata=self._guard(self.meta),
            on_settlement=self._guard(self.settlement),
            on_leg_resolved=self._guard(self.resolved),
        )
        self.clob = ClobMarketListener(
            config,
            self.catalog,
            health=self.health,
            on_depth=self._guard(self.depth),
            on_book_update=self._guard(self.jumps.update),
            on_mirror_mid=self._guard(self.jumps.update_mid),
            on_book_gap=self._guard(self.gap),
            on_subscription=self._guard(self.subscription),
            on_market_resolved=self._guard(self.market_resolved),
        )
        self.rfq = CombosRFQListener(
            config,
            creds,
            session_id=session,
            health=self.health,
            bot_filter=bot_filter,
            on_rfq_request=self._guard(self.request),
            on_rfq_trade=self._guard(self.trade),
            on_filtered=self._guard(self.filtered),
            on_invalid=self._guard(self.invalid),
            on_gap=self._guard(
                lambda ts: self.publish(
                    Kind.GAP, "feed", ts, reason="last_socket_lost", scope="rfq"
                )
            ),
        )
        self.policy = "requester-v1" if bot_filter else "disabled"
        self.publish(
            Kind.CONNECTION,
            "session",
            time.time_ns(),
            action="begin",
            session=session,
            capture_profile="decisions-v1" if self.decision_only else "depth-v2",
            book_version_scope="depth-observation" if self.decision_only else "journal",
            jump_window_s=180,
            health_policy="h60-v1",
            delivery_policy=DELIVERY_POLICY,
            policy=self.policy,
            settings={
                k: getattr(config, k)
                for k in (
                    "bot_filter_max_requests_per_min",
                    "bot_filter_min_trade_conversion",
                    "bot_filter_window_s",
                    "bot_filter_initial_ban_s",
                    "bot_filter_max_ban_s",
                    "bot_filter_backoff_base",
                    "clob_ws_max_tracked_legs",
                    "clob_ws_max_sockets",
                    "clob_ws_tokens_per_socket",
                    "clob_ws_dedup_complements",
                    "rfq_ws_connections",
                )
            },
        )

    def _guard(self, func):
        # Existing clients retry socket errors. A collector callback error instead
        # poisons the session and must never be hidden by those retry loops.
        def guarded(*a, **kw):
            try:
                return func(*a, **kw)
            except Exception as exc:
                if self.failure is None:
                    self.failure = exc
                raise

        return guarded

    def publish(self, kind, source, recv_ns, exchange_ms=0, **fields):
        conn = self.health.connections.get(source)
        generation = conn.generation if conn else 1
        gen, n = self.counters.get(source, (generation, 0))
        counter = n + 1 if generation == gen else 1
        self.counters[source] = (generation, counter)
        self.seq += 1
        stamp = Stamp(
            source, generation, counter, recv_ns, max(time.time_ns(), recv_ns), max(0, exchange_ms)
        )
        self.emit(Observation(stamp, kind, fields))
        return self.seq

    def subscription(self, conn, action, tokens):
        self.publish(Kind.SUBSCRIPTION, conn, time.time_ns(), action=action, tokens=tokens)

    def invalid(self, source, reason, ts):
        self.publish(Kind.GAP, source, ts, reason=reason, scope="rfq")

    def meta(self, meta, ts):
        # Own a value, not a mutable pointer to the live catalog. Never mutate a
        # published instance; later updates install a new object and version.
        pid = meta.leg_position_id
        value = replace(meta)
        token = self.catalog.get_clob_token_id(pid)
        version = self.publish(
            Kind.META, "catalog", ts, pid=pid, version=self.seq + 1, token=token, value=value
        )
        self.metadata[pid] = (
            value,
            version,
            ts,
            extract_match_key(value) if parse_sport_from_meta(value) == "soccer" else None,
        )
        self.metadata.move_to_end(pid)
        if len(self.metadata) > self.catalog.max_legs:
            self.metadata.popitem(last=False)

    def depth(self, book, change, values, ts, conn):
        pid = book.leg_position_id
        self.depth_seen += 1
        if self.decision_only:
            # A dense, capture-local input version, not a pointer to an event.
            # Both direct and mirrored jumps are still observed on EVERY update.
            self.books[pid] = self.depth_seen
            self.views[pid] = book
            return
        kind = Kind.SNAPSHOT if change == "book" else Kind.DELTA
        if kind == Kind.SNAPSHOT:
            fields = {"value": book, "levels": values}
        else:
            fields = {
                key: values[key]
                for key in (
                    "price",
                    "side",
                    "size",
                    "best_bid",
                    "best_ask",
                    "new_tick_size",
                    "tick_size",
                )
                if key in values
            }
        # A midpoint is part of the same change, not a separately queued tick.
        version = self.publish(
            kind,
            conn,
            ts,
            book.exchange_ts_ms if change not in ("tick_size_change", "last_trade_price") else 0,
            pid=pid,
            version=self.seq + 1,
            change=change,
            mid=bounded_book_mid(book),
            **fields,
        )
        self.books[pid] = version
        self.views[pid] = book

    def gap(self, positions, ts, reason):
        self.jumps.invalidate(positions)
        for pid in positions:
            if not self.clob.has_direct_book(pid):
                self.books.pop(pid, None)
                self.views.pop(pid, None)
        self.publish(Kind.GAP, "feed", ts, scope="book", reason=reason, positions=positions)

    def market_resolved(self, condition, event, ts):
        self.client.record_clob_market_resolved(event, ts)

    def resolved(self, pid, payout):
        self.publish(Kind.LEG_OUTCOME, "outcomes", time.time_ns(), pid=pid, payout=payout)
        self.clob.unsubscribe_position_ids([pid], mark_resolved=True)

    def settlement(self, st):
        self.publish(
            Kind.SETTLEMENT, "settlement", st.recv_ts_ns, st.resolved_at_ms, value=replace(st)
        )

    def resolve(self, pids):
        new = tuple(
            dict.fromkeys(
                pid
                for pid in pids
                if pid not in self.resolving and self.catalog.get_leg(pid) is None
            )
        )
        if not new:
            return
        try:
            self.pending.put_nowait(new)
        except asyncio.QueueFull:
            self.health.resolver_drops += 1
            self.publish(
                Kind.GAP,
                "catalog",
                time.time_ns(),
                scope="discovery",
                reason="resolver_full",
                positions=new,
            )
        else:
            self.resolving.update(new)

    async def resolver(self):
        while True:
            batch = list(await self.pending.get())
            while len(batch) < 40 and not self.pending.empty():
                batch.extend(self.pending.get_nowait())
            try:
                resolved = await self.client.resolve_position_ids(batch)
                self.clob.request_subscribe_position_ids([m.leg_position_id for m, _ in resolved])
            finally:
                self.resolving.difference_update(batch)

    def view(self, pid, cut):
        m, mv, mt, _ = self.metadata.get(pid, (None, None, None, None))
        if m is not None and (mt > cut or self.catalog.get_leg(pid) is None):
            m = mv = mt = None
        physical, b = self.clob.quote_book(pid, cut, views=self.views)
        if b is not None and max(b.recv_ts_ns, b.observed_ts_ns) > cut:
            b = None
        bv = self.books[physical] if b else None
        if self.decision_only and b is not None:
            # Mirror full depth first. Never re-mirror this RFQ pricing projection.
            b = replace(b, bids=(), asks=())
        jump, complete = self.jumps.read(pid, cut)
        return LegView(
            pid,
            b,
            m,
            bv,
            mv,
            mt,
            jump,
            bool(complete and b),
            missing_book="" if b else "unavailable",
            missing_metadata="" if m else "unavailable",
            kickoff_source="catalog" if m and m.end_ts_ms else "unknown",
            jump_observed_ns=cut,
        )

    def request(self, req):
        if not req.leg_position_ids:
            self.filtered(req, "missing_legs")
            return
        pids = req.leg_position_ids
        ts = req.recv_ts_ns
        self.catalog.register_combo(req.condition_id, pids)
        self.resolve(pids)
        siblings = set()
        matches = Counter()
        for pid in pids:
            entry = self.metadata.get(pid)
            if entry and entry[3] and self.catalog.get_leg(pid):
                matches[entry[3]] += 1
        # Actual RFQ legs own the LRU. Optional calibration inputs only fill
        # unused slots, and only for a match appearing twice on this ticket.
        self.clob.request_subscribe_position_ids(pids)
        for mk, count in matches.items():
            if count < 2:
                continue
            group = sorted(self.catalog.get_legs_for_match(mk), key=lambda m: m.leg_position_id)
            self.clob.request_subscribe_position_ids(
                [m.leg_position_id for m in group if m.direction_sign >= 0][:10], prefetch=True
            )
            siblings.update(m.leg_position_id for m in group)
        legs = tuple(self.view(pid, ts) for pid in pids)
        siblings.difference_update(pids)
        # Retain the historical age-only metric. Report mutually exclusive
        # blockers as well: a recently received one-sided book is not usable.
        available = all(x.book is not None for x in legs)
        fresh = available and all(fresh_book(x.book, ts) for x in legs)
        if not available:
            quality = "missing"
        elif any(not 0 < (x.book.best_bid or 0) < (x.book.best_ask or 0) < 1 for x in legs):
            quality = "unusable_touch"
        elif not fresh:
            quality = "stale_two_sided"
        else:
            quality = "fresh_two_sided"
        self.ticket_books[quality] += 1
        healthy = all(x.book and x.book.ws_verified_ns == ts for x in legs)
        self.health.request(req.submission_deadline_ms, ts, fresh)
        self.publish(
            Kind.REQUEST,
            req.conn_id,
            ts,
            req.exchange_ts_ms,
            req=replace(req, legs_meta=(), ws_healthy=healthy),
            admitted=True,
            reason="pass",
            policy=self.policy,
            legs=legs,
            siblings=tuple(self.view(pid, ts) for pid in sorted(siblings)),
        )

    def filtered(self, req, reason):
        self.publish(
            Kind.REQUEST,
            req.conn_id,
            req.recv_ts_ns,
            req.exchange_ts_ms,
            req=replace(req, legs_meta=()),
            admitted=False,
            reason=reason,
            policy=self.policy,
        )

    def trade(self, trade):
        self.publish(
            Kind.TRADE, trade.conn_id, trade.recv_ts_ns, trade.executed_at_ms, value=replace(trade)
        )
        self.catalog.register_combo(trade.condition_id, trade.leg_position_ids, priority=True)
        self.resolve(trade.leg_position_ids)
        self.clob.request_subscribe_position_ids(trade.leg_position_ids)
