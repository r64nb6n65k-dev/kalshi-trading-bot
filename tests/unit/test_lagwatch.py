"""lagwatch: log-only speed test of Kalshi vs Bitcoin."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

from kalshi_bot.strategies.base import UnderlyingTick
from kalshi_bot.weather.lagwatch import LagWatch, fair_yes
from tests.unit.test_fifteen import CLOSE, OPEN, TICKER, _eng15, mkt


def _m(strike: float = 100_000.0):  # type: ignore[no-untyped-def]
    m = mkt(48, 52)
    return m.model_copy(update={"floor_strike": strike, "strike_type": "greater"})


def test_fair_value_moves_with_the_coin() -> None:
    m = _m()
    above = fair_yes(m, 100_200.0, 0.0001, 300)
    below = fair_yes(m, 99_800.0, 0.0001, 300)
    at = fair_yes(m, 100_000.0, 0.0001, 300)
    assert above and below and at
    assert above[0] > 60 and below[0] < 40 and abs(at[0] - 50) < 1
    assert fair_yes(m, 100_200.0, None, 300) is None  # no volatility yet


def test_due_jump_baseline_gap() -> None:
    w = LagWatch()
    assert w.due("T", 50.0, 100.0, 3, 30, 0.5) == "jump"  # first look
    w.state["T"].last_fair, w.state["T"].last_check, w.last_any = 50.0, 100.0, 100.0
    assert w.due("T", 51.0, 100.2, 3, 30, 0.5) is None  # too soon
    assert w.due("T", 51.0, 101.0, 3, 30, 0.5) is None  # small move
    assert w.due("T", 54.0, 101.0, 3, 30, 0.5) == "jump"
    assert w.due("T", 51.0, 131.0, 3, 30, 0.5) == "baseline"


class Fake:
    def __init__(self, book: dict[str, Any]) -> None:
        self.book = book
        self.reads = 0
        self.orders: list[Any] = []

    async def get_orderbook(self, ticker: str, depth: int | None = None) -> dict[str, Any]:
        self.reads += 1
        return self.book

    async def create_order(self, order: Any) -> Any:  # must never be called
        self.orders.append(order)
        raise AssertionError("lagwatch must not trade")


class Feed:
    def __init__(self, price: float, now: Any) -> None:
        self.price, self.now = price, now

    def snapshot(self, product: str) -> tuple[UnderlyingTick, ...]:
        return tuple(
            UnderlyingTick(self.price + (5 if i % 2 else -5), 1.0,
                           self.now - timedelta(seconds=600 - 10 * i), "cb")
            for i in range(60)
        )  # fmt: skip


def test_lag_tick_logs_book_and_follows_up(tmp_path: Path) -> None:
    eng = _eng15(tmp_path)
    now = OPEN + timedelta(minutes=5)
    eng.now_fn = lambda: now
    eng.price_feed = Feed(100_300.0, now)  # well above the line: YES fair high
    eng.client = Fake({"yes": [[50, 300]], "no": [[45, 200]]})  # YES ask 55: cheap vs fair
    eng.lag_markets[TICKER] = _m()
    asyncio.run(eng.lag_tick())
    rows = list(eng.datalog.rows("lagwatch"))
    assert len(rows) == 1 and rows[0]["trigger"] == "jump"
    r = rows[0]
    assert r["yes_ask"] == 55 and r["no_ask"] == 50 and r["edge_yes"] > 4 and r["ref"] == 1
    assert eng.client.orders == []
    # 3 s later the follow-up reads the book again
    st = eng.lag_watch.state[TICKER]
    assert [lbl for _, lbl, _ in st.followups] == ["+3s", "+10s"]
    eng.lag_watch.last_any = 0
    st.followups[0] = (0.0, "+3s", 1)
    asyncio.run(eng.lag_tick())
    rows = list(eng.datalog.rows("lagwatch"))
    assert rows[-1]["trigger"] == "+3s" and rows[-1]["ref"] == 1


def test_closed_markets_are_dropped(tmp_path: Path) -> None:
    eng = _eng15(tmp_path)
    eng.now_fn = lambda: CLOSE + timedelta(seconds=5)
    eng.price_feed = Feed(100_000.0, CLOSE)
    eng.client = Fake({})
    eng.lag_markets[TICKER] = _m()
    asyncio.run(eng.lag_tick())
    assert TICKER not in eng.lag_markets and eng.client.reads == 0
