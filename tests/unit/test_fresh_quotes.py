"""15-minute orders are priced off the live order book, not the polled list."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from kalshi_bot.exchange.models import Side
from kalshi_bot.weather.fifteen import Move, Plan, book_quotes
from tests.unit.test_fifteen import CLOSE, OPEN, TICKER, _eng15, mkt


def test_book_quotes_both_formats() -> None:
    book = {"yes": [[60, 10], [62, 5]], "no": [[30, 7], [33, 4]]}
    assert book_quotes(book, Side.YES) == (67, 4, 62, 5)  # ask = 100 - best NO bid 33
    assert book_quotes(book, Side.NO) == (38, 5, 33, 4)
    dollars = {"yes_dollars": [["0.62", "5"]], "no_dollars": [["0.33", "4.00"]]}
    assert book_quotes(dollars, Side.YES) == (67, 4, 62, 5)
    assert book_quotes({"yes": [[62, 5]], "no": []}, Side.YES) == (0, 0, 62, 5)
    assert book_quotes({}, Side.YES) is None and book_quotes(None, Side.YES) is None


class Resp:
    def __init__(self, n: int, price: int, order_id: str = "o1") -> None:
        self.order_id = order_id
        self.fill_count = n
        self.outcome_fill_price = price


class LiveFake:
    """Records the orders the bot would send to Kalshi."""

    authenticated = True

    def __init__(self, book: dict[str, Any]) -> None:
        self.book = book
        self.sent: list[Any] = []
        self.canceled: list[str] = []
        self.positions: list[Any] = []
        self.resting: list[Any] = []
        self.cancel_fails = 0  # how many cancels fail before one works

    async def get_orderbook(self, ticker: str, depth: int | None = None) -> dict[str, Any]:
        return self.book

    async def create_order(self, order: Any) -> Resp:
        self.sent.append(order)
        price = order.yes_price if order.yes_price is not None else order.no_price
        resting = order.time_in_force.value == "good_till_canceled"
        return Resp(0 if resting else order.count, price, f"o{len(self.sent)}")

    async def cancel_order(self, order_id: str, exchange_index: Any = None, ticker: Any = None) -> Any:
        assert ticker, "cancel must name the market"
        if self.cancel_fails > 0:
            self.cancel_fails -= 1
            raise RuntimeError("404 not found")
        self.canceled.append(order_id)

    async def get_orders(self, **params: Any) -> list[Any]:
        return list(self.resting)

    async def get_positions(self, **params: Any) -> list[Any]:
        return list(self.positions)


def _setup(tmp_path: Path, book: dict[str, Any], mode: str = "live"):  # type: ignore[no-untyped-def]
    eng = _eng15(tmp_path)
    eng.mode = mode
    eng.client = LiveFake(book)
    plan = Plan(TICKER, OPEN, CLOSE, "BTC")
    return eng, plan


def _go(eng: Any, plan: Plan, move: Move) -> None:
    asyncio.run(eng._fifteen_order(plan, mkt(60, 62), move, {}))


def test_buy_uses_the_fresh_ask_with_two_cents_room(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[60, 500]], "no": [[34, 500]]})  # ask now 66
    _go(eng, plan, Move(True, Side.YES, 68, 147, "trend dip: YES pulled back to 68c", leg="pullback"))
    o = eng.client.sent[0]
    assert o.yes_price == 68 and o.count == (68 * 147) // 68  # 66 + 2c room
    assert plan.entry == 68 and plan.count == o.count  # live: Kalshi's fill price
    tp = eng.client.sent[1]  # and a take-profit sell rests on Kalshi at +10c
    assert tp.action.value == "sell" and tp.yes_price == 78 and tp.count == o.count
    assert tp.time_in_force.value == "good_till_canceled" and plan.tp_order_id == "o2"


def test_buy_skipped_when_the_dip_is_gone(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[78, 500]], "no": [[20, 500]]})  # ask now 80
    _go(eng, plan, Move(True, Side.YES, 68, 147, "trend dip: YES pulled back to 68c", leg="pullback"))
    assert eng.client.sent == [] and "dip gone" in plan.note and plan.count == 0


def test_buy_limit_never_above_75(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[70, 500]], "no": [[26, 500]]})  # ask 74
    _go(eng, plan, Move(True, Side.YES, 73, 136, "trend dip: YES pulled back to 73c", leg="pullback"))
    assert eng.client.sent[0].yes_price == 75
    assert eng.client.sent[0].count * 75 <= 73 * 136  # never more money than planned


def _holding(plan: Plan, eng: Any = None) -> None:
    plan.leg, plan.side, plan.entry, plan.count, plan.bought = "pullback", Side.YES, 60, 160, 160
    if eng is not None:
        eng.client.positions = [Pos(TICKER, 160)]  # what Kalshi shows


def test_bail_sells_with_five_cents_room_take_profit_at_the_bid(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[29, 500]], "no": [[69, 500]]})  # bid 29
    _holding(plan, eng)
    _go(eng, plan, Move(False, Side.YES, 30, 160, "trend dip: bail at 30c (paid 60c)", leg="pullback"))
    assert eng.client.sent[-1].yes_price == 24 and eng.client.sent[-1].action.value == "sell"
    eng, plan = _setup(tmp_path, {"yes": [[71, 500]], "no": [[27, 500]]})  # bid 71
    _holding(plan, eng)
    _go(eng, plan, Move(False, Side.YES, 70, 160, "trend dip: took +10c (paid 60c)", leg="pullback"))
    assert eng.client.sent[-1].yes_price == 70  # the target (Kalshi fills at the 71c bid)


def test_paper_fills_at_the_book_price(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[60, 500]], "no": [[36, 90]]}, mode="paper")  # ask 64 x90
    _go(eng, plan, Move(True, Side.YES, 66, 151, "trend dip: YES pulled back to 66c", leg="pullback"))
    assert plan.entry == 64 and plan.count == 90  # real price, only what's offered


def test_no_book_falls_back_to_the_list_price(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {})
    _go(eng, plan, Move(True, Side.YES, 66, 151, "trend dip: YES pulled back to 66c", leg="pullback"))
    assert eng.client.sent[0].yes_price == 66 and eng.client.sent[0].count == 151


class Pos:
    def __init__(self, ticker: str, position: int) -> None:
        self.ticker, self.position = ticker, position


def test_resting_take_profit_fill_is_booked(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[60, 500]], "no": [[34, 500]]})
    _go(eng, plan, Move(True, Side.YES, 68, 147, "trend dip: YES pulled back", leg="pullback"))
    n = plan.count
    eng._sync_take_profit(plan, mkt(60, 62), n)  # Kalshi still holds all: nothing sold
    assert plan.count == n
    eng._sync_take_profit(plan, mkt(60, 62), 40)  # the resting order sold n - 40
    assert plan.count == 40
    eng._sync_take_profit(plan, mkt(60, 62), 0)  # and the rest
    assert plan.count == 0 and plan.tp_order_id is None
    settles = list(eng.datalog.rows("settle"))
    assert sum(int(r["pnl"]) for r in settles) == 10 * n  # +10c on every contract
    sells = [r for r in eng.datalog.rows("order") if r.get("action") == "sell"]
    assert sum(int(r["filled"]) for r in sells) == n
    assert all(int(r["fill_price"]) == 78 for r in sells)


def test_bail_cancels_the_resting_order_first(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[60, 500]], "no": [[34, 500]]})
    _go(eng, plan, Move(True, Side.YES, 68, 147, "trend dip: YES pulled back", leg="pullback"))
    n = plan.count
    eng.client.positions = [Pos(TICKER, n - 20)]  # 20 sold at the target just before
    eng.client.book = {"yes": [[37, 500]], "no": [[61, 500]]}
    _go(eng, plan, Move(False, Side.YES, 38, n, "trend dip: bail at 38c (paid 68c)", leg="pullback"))
    assert eng.client.canceled == ["o2"]
    bail = eng.client.sent[-1]
    assert bail.action.value == "sell" and bail.count == n - 20 and bail.yes_price == 32
    assert plan.count == 0


def test_take_profit_move_is_left_to_the_resting_order(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[60, 500]], "no": [[34, 500]]})
    _go(eng, plan, Move(True, Side.YES, 68, 147, "trend dip: YES pulled back", leg="pullback"))
    sent = len(eng.client.sent)
    _go(eng, plan, Move(False, Side.YES, 79, plan.count, "trend dip: took +11c", leg="pullback"))
    assert len(eng.client.sent) == sent  # no extra sell: the resting one handles it


def test_dipwatch_logs_buys_and_skips(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[78, 500]], "no": [[20, 500]]})  # ask 80: dip gone
    plan.chart = {"mood": "up", "trend": 1.5, "price": 100.0, "vwap": 99.0, "band": 0.5}
    plan.kind = "greater"
    mv = Move(True, Side.YES, 68, 147, "trend dip: YES pulled back to 68c", leg="pullback")
    _go(eng, plan, mv)
    _go(eng, plan, mv)  # the same skip twice is logged once
    eng.client.book = {"yes": [[60, 500]], "no": [[34, 500]]}
    _go(eng, plan, mv)
    rows = list(eng.datalog.rows("dipwatch"))
    assert [r["event"] for r in rows] == ["skip", "buy"]
    assert "dip gone" in rows[0]["why"] and rows[0]["ask"] == 80
    assert rows[1]["side"] == "up" and rows[1]["trend30"] == 1.5 and rows[1]["vs_vwap_bands"] == 2.0


def test_underdog_is_paper_only_while_live(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[64, 500]], "no": [[34, 500]]})
    plan.kind = "greater"
    mv = Move(True, Side.NO, 35, 285, "trend underdog: NO cheap at 35c", leg="underdog")
    _go(eng, plan, mv)
    assert eng.client.sent == [] and "paper-only" in plan.note
    rows = list(eng.datalog.rows("dipwatch"))
    assert rows and "would buy" in rows[-1]["why"]
    eng.ws = eng.ws.model_copy(update={"underdog_paper_only": False})
    _go(eng, plan, mv)
    assert eng.client.sent[0].action.value == "buy" and plan.leg == "underdog"
    tp = eng.client.sent[1]
    assert tp.action.value == "sell" and tp.no_price == plan.entry + 10


class Rest:
    def __init__(self, order_id: str, side: Side) -> None:
        from kalshi_bot.exchange.models import Action

        self.order_id, self.side, self.action = order_id, side, Action.SELL
        self.yes_price, self.no_price = 69, None


def test_bail_also_cancels_resting_sells_the_bot_lost_track_of(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[60, 500]], "no": [[34, 500]]})
    _go(eng, plan, Move(True, Side.YES, 68, 147, "trend dip: YES pulled back", leg="pullback"))
    n = plan.count
    eng.client.positions = [Pos(TICKER, n)]
    eng.client.resting = [Rest("o2", Side.YES), Rest("lost", Side.YES)]
    eng.client.book = {"yes": [[37, 500]], "no": [[61, 500]]}
    _go(eng, plan, Move(False, Side.YES, 38, n, "trend dip: bail", leg="pullback"))
    assert eng.client.canceled == ["o2", "lost"] and eng._orphan_watch == {}


def test_dec19_orphan_take_profit_is_cancelled_or_undone(tmp_path: Path) -> None:
    """Dec 19 2:45 PM: bought 81 Up @59, bailed @28, but the +10c sell order stayed
    on Kalshi, filled at 69 later and opened 81 Down @31 the bot never meant to own."""
    eng, plan = _setup(tmp_path, {"yes": [[58, 500]], "no": [[41, 500]]})
    _go(eng, plan, Move(True, Side.YES, 59, 81, "trend dip: YES pulled back", leg="pullback"))
    n = plan.count
    eng.client.positions = [Pos(TICKER, n)]
    eng.client.cancel_fails = 4  # both tries at the bail fail, and the first cycle too
    eng.client.book = {"yes": [[28, 500]], "no": [[70, 500]]}
    _go(eng, plan, Move(False, Side.YES, 28, n, "trend dip: bail at 28c", leg="pullback"))
    assert plan.count == 0 and "o2" in eng._stale_orders  # not cancelled yet: kept on a list
    m = mkt(28, 30)
    # next cycle: still can't cancel; Kalshi shows we're flat -> nothing to undo
    asyncio.run(eng._guard_positions({}, {TICKER: m}))
    assert "o2" in eng._stale_orders and len(eng.client.sent) == 3
    # the price comes back to 69 and the stuck order fills: now 81 Down are held
    eng.client.book = {"yes": [[68, 500]], "no": [[30, 500]]}
    asyncio.run(eng._guard_positions({TICKER: -n}, {TICKER: m}))
    assert eng.client.canceled == ["o2"] and eng._stale_orders == {}
    fix = eng.client.sent[-1]
    assert fix.action.value == "sell" and fix.side is Side.NO and fix.count == n
    assert fix.time_in_force.value == "immediate_or_cancel" and eng._orphan_watch == {}
    # a later manual Down trade by the owner is never touched
    asyncio.run(eng._guard_positions({TICKER: -50}, {TICKER: m}))
    assert eng.client.sent[-1] is fix
