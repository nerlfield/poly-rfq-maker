"""Cash, valuation, and delivery of paper-desk settlements."""

import json
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from poly_rfq.config import FeedsConfig
from poly_rfq.execution.paper_desk import StrategyTracker, reconstruct_checkpoint_from_logs
from poly_rfq.feeds.catalog import CatalogClient, MarketCatalog
from poly_rfq.types import LegBook, LegMeta, Settlement
from scripts.run_paper_desk import _open_combos, _recover_outcomes


def _desk(direction: str = "BUY") -> StrategyTracker:
    tracker = StrategyTracker("m7_default")
    fill = {
        "fill_id": "f",
        "rfq_id": "r",
        "condition_id": "held",
        "leg_ids": ["a", "b"],
        "match_keys": ["game1", "game2"],
        "direction": direction,
        "shares": 100.0,
        "quote_p": 0.5,
        "coll": 50.0,
        "last_mark_yes": 0.41,
        "filled_ts_ns": 10_000_000,
    }
    tracker.load_checkpoint({"all_fills": [fill], "cash": 49_950.0})
    return tracker


@pytest.mark.parametrize(("direction", "pnl"), [("BUY", 50.0), ("SELL", -50.0)])
def test_zero_leg_marks_exactly_even_without_books_but_cash_waits(direction, pnl):
    desk = _desk(direction)
    outcomes = {"b": 0.0}
    desk.update_open_marks({}, leg_resolutions=outcomes)
    assert desk.unrealized_mtm_pnl == pnl
    assert not desk.settle_resolved_legs(outcomes)
    assert desk.cash == 49_950.0
    assert desk.exec_locked == 50.0
    assert desk.realized_pnl == 0.0
    outcomes["a"] = 0.5
    assert len(desk.settle_resolved_legs(outcomes)) == 1
    assert not desk.settle_resolved_legs(outcomes)
    assert desk.realized_pnl == pnl
    assert desk.cash == desk.initial_cash + pnl
    assert desk.exec_locked == desk.unrealized_mtm_pnl == 0


def test_known_lfmp_replaces_old_book_and_future_mark_cannot_leak():
    desk = _desk()
    books = {
        "a": LegBook("a", best_bid=0.9, best_ask=0.92),
        "b": LegBook("b", best_bid=0.2, best_ask=0.4, recv_ts_ns=20_000_000),
    }
    desk.update_open_marks(books, leg_resolutions={"a": 0.35}, now_ns=19_000_000)
    assert desk.open_fills[0].last_mark_yes == 0.35
    desk.update_open_marks(books, leg_resolutions={"a": 0.35}, now_ns=20_000_000)
    assert desk.open_fills[0].last_mark_yes == pytest.approx(0.35 * 0.3)
    books["b"].vwap_mid_100 = 0.99
    desk.update_open_marks(books, leg_resolutions={"a": 0.35}, now_ns=20_000_000)
    assert desk.open_fills[0].last_mark_yes == pytest.approx(0.35 * 0.4)


def test_same_game_marks_use_model_and_preserve_last_value_without_meta():
    desk = _desk()
    desk.open_fills[0].has_se = True
    books = {
        "a": LegBook("a", best_bid=0.54, best_ask=0.56),
        "b": LegBook("b", best_bid=0.57, best_ask=0.59),
    }
    desk.update_open_marks(books)
    assert desk.open_fills[0].last_mark_yes == 0.41
    metas = {
        "a": LegMeta(
            "a",
            category="sports",
            subtype="both_teams_to_score",
            slug="epl-ars-che-2026-12-10-btts",
            title="Arsenal vs Chelsea: Both Teams to Score",
        ),
        "b": LegMeta(
            "b",
            category="sports",
            subtype="total",
            line_value=2.5,
            outcome_side="Over",
            slug="epl-ars-che-2026-12-10-total-2pt5",
            title="Arsenal vs Chelsea: O/U 2.5",
        ),
    }
    desk.update_open_marks(books, leg_metas=metas)
    assert desk.open_fills[0].last_mark_yes > 0.55 * 0.58 + 0.05


def test_wrong_leg_set_and_future_settlement_do_not_close_position():
    desk = _desk()
    st = Settlement(
        "held",
        ("a", "other"),
        (0.5, 1.0),
        0.5,
        0.5,
        "PARTIAL_50_50",
        resolved_at_ms=20,
        recv_ts_ns=21_000_000,
    )
    assert not desk.on_settlement(st)
    st.leg_position_ids = ("b", "a")
    assert not desk.on_settlement(st, now_ns=20_999_999)
    assert len(desk.on_settlement(st, now_ns=21_000_000)) == 1
    assert desk.cash == desk.initial_cash
    assert not desk.on_settlement(st)


async def test_held_shadow_precedes_due_market_traffic_even_after_eviction():
    catalog = MarketCatalog(max_priority_combos=1)
    catalog.register_combo("held", ("a", "b"), priority=True)
    catalog.register_combo("other", tuple(str(i) for i in range(30)), priority=True)
    catalog.upsert_leg(LegMeta("a", end_ts_ms=10**14))
    catalog.record_leg_resolution("b", 0.5)
    assert "held" not in catalog.tracked_combos()
    shadow = _desk()
    held = _open_combos([StrategyTracker("empty"), shadow])
    requests = []

    def handler(request: httpx.Request):
        requests.append(request.url.params)
        return httpx.Response(
            200,
            json={
                "markets": [
                    {
                        "positionIds": ["a", "opp"],
                        "closed": True,
                        "outcomePrices": ["0.4", "0.6"],
                        "umaResolutionStatus": "resolved",
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        api = CatalogClient(
            FeedsConfig(), catalog, on_settlement=shadow.on_settlement, http_client=client
        )
        settled = await api.poll_settlements(open_combos=held, max_batches=1)
    assert len(requests) == 1
    assert requests[0]["closed"] == "true"
    assert requests[0].get_list("position_ids")[0] == "a"
    assert len(settled) == 1 and settled[0].payout_yes == 0.2
    assert shadow.cash == shadow.initial_cash + 30.0


async def test_poll_rotates_held_combos_that_exceed_one_batch():
    seen = set()

    def handler(request: httpx.Request):
        seen.update(request.url.params.get_list("position_ids"))
        return httpx.Response(200, json={"markets": []})

    held = {"held": tuple(str(i) for i in range(25))}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        api = CatalogClient(FeedsConfig(), MarketCatalog(), http_client=client)
        await api.poll_settlements(open_combos=held, max_batches=1)
        assert len(seen) == 20
        await api.poll_settlements(open_combos=held, max_batches=1)
        assert seen == set(held["held"])


async def test_void_market_frame_with_empty_winner_and_explicit_half_payout():
    catalog = MarketCatalog()
    catalog.register_combo("held", ("a", "b"))
    catalog.record_leg_resolution("a", 1.0)
    event = {"assets_ids": ["b", "b-opp"], "winning_asset_id": ""}
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: None)) as client:
        api = CatalogClient(FeedsConfig(), catalog, http_client=client)
        assert not api.record_clob_market_resolved(event, 20_000_000)
        event["winning_outcome"] = "Over: 0.3, Under: 0.7"
        assert not api.record_clob_market_resolved(event, 21_000_000)
        event["winning_outcome"] = "Over: 0.5, Under: 0.5"
        settled = api.record_clob_market_resolved(event, 22_000_000)
        assert settled[0].leg_outcomes == (1.0, 0.5)
        assert settled[0].payout_yes == 0.5
        assert catalog.get_leg_resolution("b-opp") == 0.5


async def test_metadata_and_websocket_resolutions_reach_leg_and_combo_callbacks_once():
    catalog = MarketCatalog()
    catalog.register_combo("held", ("a", "b"))
    catalog.upsert_leg(LegMeta("b"), clob_token_id="bc")
    legs, combos = [], []

    def handler(request: httpx.Request):
        return httpx.Response(
            200,
            json={
                "markets": [
                    {
                        "positionIds": ["a", "opp"],
                        "clobTokenIds": ["ac", "oc"],
                        "closed": True,
                        "outcomePrices": [0, 1],
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        api = CatalogClient(
            FeedsConfig(),
            catalog,
            http_client=client,
            on_leg_resolved=lambda *args: legs.append(args),
            on_settlement=combos.append,
        )
        await api.resolve_position_ids(["a"])
        assert legs == [("a", 0.0), ("opp", 1.0)]
        assert not combos
        event = {"assets_ids": ["bc", "b-opp"], "winning_asset_id": "bc"}
        api.record_clob_market_resolved(event, 25_000_000)
        api.record_clob_market_resolved(event, 26_000_000)
        assert legs.count(("b", 1.0)) == 1
        assert len(combos) == 1 and combos[0].payout_yes == 0.0


def test_restart_reconciles_exact_held_combos_as_of_recovery_only(tmp_path: Path):
    desk = _desk()
    row = {
        "condition_id": "held",
        "leg_position_ids_json": json.dumps(["b", "a"]),
        "leg_outcomes_json": json.dumps([0.5, 1.0]),
        "payout_yes": 0.5,
        "payout_no": 0.5,
        "resolved_at_ms": 19,
        "recv_ts_ns": 20_000_000,
    }
    rows = [
        row,
        row,
        dict(row, condition_id="unrelated", recv_ts_ns=15_000_000),
        dict(row, leg_position_ids_json='["a","other"]', recv_ts_ns=15_000_000),
        dict(row, recv_ts_ns=5_000_000, resolved_at_ms=4),
        dict(row, recv_ts_ns=15_000_000, resolved_at_ms=21),
    ]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "settlements.parquet")
    assert not _recover_outcomes(tmp_path, [desk], now_ns=19_999_999)
    outcomes = _recover_outcomes(tmp_path, [desk], now_ns=20_000_000)
    assert outcomes == {"a": 1.0, "b": 0.5}
    desk.settle_resolved_legs(outcomes, now_ns=20_000_000)
    assert desk.cash == desk.initial_cash
    assert not _recover_outcomes(tmp_path, [desk], now_ns=20_000_000)


def test_reconstruct_shadow_positions_and_legacy_counts_in_timestamp_order(tmp_path: Path):
    def write(stream, rows):
        folder = tmp_path / "jsonl" / stream
        folder.mkdir(parents=True)
        (folder / "hour.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    shadow = _desk("SELL").open_fills[0].to_dict()
    shadow["quote_id"] = "shadow-quote"
    shadow["match_keys"] = ["same", "same"]
    first = {
        "ts_ns": 10_000_000,
        "rfq_id": "r",
        "condition_id": "held",
        "direction": "BUY",
        "primary_filled": True,
        "fill_id": "original-fill",
        "quote_id": "original-quote",
        "leg_position_ids_json": '["a", "b"]',
        "match_keys_json": '["game1", "game2"]',
        "fill_coll_usd": 40.0,
        "fill_shares": 100.0,
        "shadow_fills_json": '{"naive_rho0": true, "m7_shock_-0.15": true}',
        "shadow_positions_json": json.dumps({"naive_rho0": shadow}),
    }
    # Legacy booleans can recover counts only. The prior fill settles before the next fill.
    second = {
        "ts_ns": 50_000_000,
        "rfq_id": "next",
        "condition_id": "held2",
        "primary_filled": True,
        "leg_position_ids_json": '["c", "d"]',
        "fill_coll_usd": 30.0,
        "fill_shares": 60.0,
        "shadow_fills_json": '{"naive_rho0": true}',
    }
    write("paper_executions", [second, first, first])
    # Both individual outcomes arrive on other combos. Only the later one can close the fill.
    write(
        "settlements",
        [
            {
                "condition_id": "half",
                "ts_ns": 40_000_000,
                "leg_position_ids_json": '["b", "y"]',
                "leg_outcomes_json": "[0.5, 1]",
                "payout_yes": 0.5,
            },
            {
                "condition_id": "earlier",
                "ts_ns": 20_000_000,
                "leg_position_ids_json": '["x", "a"]',
                "leg_outcomes_json": "[1, 1]",
                "payout_yes": 1,
            },
        ],
    )
    early = reconstruct_checkpoint_from_logs(tmp_path, as_of_ns=30_000_000)
    primary = early["primary"]
    naive = early["shadows"]["naive_rho0"]
    assert primary["counts"]["executed"] == naive["counts"]["executed"] == 1
    assert primary["cash"] == 49_960.0
    assert primary["mk_exp"] == {"game1": 40.0, "game2": 40.0}
    assert primary["leg_exp"] == {"a": 40.0, "b": 40.0}
    assert not primary["all_fills"][0]["settled"]
    assert naive["cash"] == 49_950.0
    assert naive["mk_exp"] == {"same": 50.0}
    assert naive["leg_exp"] == {"a": -50.0, "b": -50.0}
    assert "b" not in early["leg_resolutions"]

    late = reconstruct_checkpoint_from_logs(tmp_path, as_of_ns=60_000_000)
    primary = late["primary"]
    naive = late["shadows"]["naive_rho0"]
    assert primary["counts"]["executed"] == naive["counts"]["executed"] == 2
    assert late["shadows"]["m7_shock_-0.15"]["counts"]["executed"] == 1
    assert primary["all_fills"][0]["fill_id"] == "original-fill"
    assert primary["all_fills"][0]["quote_id"] == "original-quote"
    assert primary["all_fills"][0]["settled_ts_ns"] == 40_000_000
    assert primary["realized_pnl"] == 10.0
    assert primary["cash"] == 49_980.0
    assert primary["peak_exec_locked"] == 40.0
    assert primary["mk_exp"] == {"pid:c": 30.0, "pid:d": 30.0}
    assert len(naive["all_fills"]) == 1
    assert naive["all_fills"][0]["quote_id"] == "shadow-quote"
    assert naive["all_fills"][0]["settled_ts_ns"] == 40_000_000
    assert naive["cash"] == 50_000.0 and not naive["mk_exp"]
