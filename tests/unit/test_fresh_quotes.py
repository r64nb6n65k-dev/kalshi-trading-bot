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
    def __init__(self, n: int, price: int) -> None:
        self.fill_count = n
        self.outcome_fill_price = price


class LiveFake:
    """Records the orders the bot would send to Kalshi."""

    authenticated = True

    def __init__(self, book: dict[str, Any]) -> None:
        self.book = book
        self.sent: list[Any] = []

    async def get_orderbook(self, ticker: str, depth: int | None = None) -> dict[str, Any]:
        return self.book

    async def create_order(self, order: Any) -> Resp:
        self.sent.append(order)
        price = order.yes_price if order.yes_price is not None else order.no_price
        return Resp(order.count, price)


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


def test_buy_skipped_when_the_dip_is_gone(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[78, 500]], "no": [[20, 500]]})  # ask now 80
    _go(eng, plan, Move(True, Side.YES, 68, 147, "trend dip: YES pulled back to 68c", leg="pullback"))
    assert eng.client.sent == [] and "dip gone" in plan.note and plan.count == 0


def test_buy_limit_never_above_75(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[70, 500]], "no": [[26, 500]]})  # ask 74
    _go(eng, plan, Move(True, Side.YES, 73, 136, "trend dip: YES pulled back to 73c", leg="pullback"))
    assert eng.client.sent[0].yes_price == 75
    assert eng.client.sent[0].count * 75 <= 73 * 136  # never more money than planned


def _holding(plan: Plan) -> None:
    plan.leg, plan.side, plan.entry, plan.count, plan.bought = "pullback", Side.YES, 60, 160, 160


def test_bail_sells_with_five_cents_room_take_profit_at_the_bid(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[29, 500]], "no": [[69, 500]]})  # bid 29
    _holding(plan)
    _go(eng, plan, Move(False, Side.YES, 30, 160, "trend dip: bail at 30c (paid 60c)", leg="pullback"))
    assert eng.client.sent[-1].yes_price == 24 and eng.client.sent[-1].action.value == "sell"
    eng, plan = _setup(tmp_path, {"yes": [[71, 500]], "no": [[27, 500]]})  # bid 71
    _holding(plan)
    _go(eng, plan, Move(False, Side.YES, 70, 160, "trend dip: took +10c (paid 60c)", leg="pullback"))
    assert eng.client.sent[-1].yes_price == 71


def test_paper_fills_at_the_book_price(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {"yes": [[60, 500]], "no": [[36, 90]]}, mode="paper")  # ask 64 x90
    _go(eng, plan, Move(True, Side.YES, 66, 151, "trend dip: YES pulled back to 66c", leg="pullback"))
    assert plan.entry == 64 and plan.count == 90  # real price, only what's offered


def test_no_book_falls_back_to_the_list_price(tmp_path: Path) -> None:
    eng, plan = _setup(tmp_path, {})
    _go(eng, plan, Move(True, Side.YES, 66, 151, "trend dip: YES pulled back to 66c", leg="pullback"))
    assert eng.client.sent[0].yes_price == 66 and eng.client.sent[0].count == 151
