"""Live positions show as open on the dashboard, and survive a restart at the right price."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from kalshi_bot.exchange.models import Order, Side
from kalshi_bot.weather.fifteen import Move, Plan
from kalshi_bot.weather.fifteen_dash import build_fifteen_data
from kalshi_bot.weather.setups import decide_setups
from tests.unit.test_fifteen import CLOSE, OPEN, TICKER, _eng15, _run, at, mkt


def _order(eng: Any) -> None:
    eng.datalog.write("order", mode="live", kind="entry", ticker=TICKER, action="buy", side="no",
                      count=82, filled=82, fill_price=58, reason="trend dip: x")  # fmt: skip


def test_live_position_is_open_not_a_loss(tmp_path: Path) -> None:
    eng = _eng15(tmp_path)
    eng.mode = "live"
    _order(eng)
    eng.live_account = {"positions": [{"ticker": TICKER, "count": -82, "cost_cents": 82 * 58}]}
    d = build_fifteen_data(eng)
    assert [(b["count"], b["paid"]) for b in d["open"]] == [(82, 58)]
    assert d["closed"] == []  # used to be listed as sold, losing its fee


def test_just_bought_shows_before_kalshi_lists_it(tmp_path: Path) -> None:
    eng = _eng15(tmp_path)
    eng.mode, eng.live_account = "live", {"positions": []}
    p = eng.fifteen_plans[TICKER] = Plan(TICKER, OPEN, CLOSE, "BTC")
    p.side, p.count, p.entry, p.leg = Side.NO, 82, 58, "pullback"
    assert build_fifteen_data(eng)["open"][0]["count"] == 82


def test_restart_uses_the_real_price_paid(tmp_path: Path) -> None:
    eng = _eng15(tmp_path)
    eng.ws = eng.ws.model_copy(update={"fifteen_dip": False, "fifteen_late": False})

    async def account() -> Any:
        eng.live_account = {"positions": [{"ticker": TICKER, "count": 80, "cost_cents": 4800}]}
        return {TICKER: 80}, None, 0

    eng._account = account
    _run(eng, at(3), 61, 62)
    assert eng.fifteen_plans[TICKER].entry == 60


def _restart(tmp_path: Path, orders: Any) -> Plan:
    eng = _eng15(tmp_path)
    eng.mode = "live"

    async def account() -> Any:
        eng.live_account = {"positions": []}
        return {}, None, 0

    async def get_orders(**_: Any) -> Any:
        if isinstance(orders, Exception):
            raise orders
        return orders

    eng._account, eng.client.get_orders = account, get_orders
    eng.ws = eng.ws.model_copy(update={"fifteen_dip": False, "fifteen_late": False})
    _run(eng, at(1), 59, 60)
    return eng.fifteen_plans[TICKER]


def test_one_trade_per_market_even_after_a_restart(tmp_path: Path) -> None:
    filled = Order(order_id="a", ticker=TICKER, fill_count=118)
    missed = Order(order_id="b", ticker=TICKER, fill_count=0)
    assert _restart(tmp_path / "1", [missed, filled]).done
    assert not _restart(tmp_path / "2", [missed]).done  # nothing filled: still allowed
    assert _restart(tmp_path / "3", RuntimeError("down")).done


def test_no_second_trade_in_the_same_market(tmp_path: Path) -> None:
    """Dec 19 8:30 PM: underdog sold at a profit, then the trend dip bought again."""
    eng = _eng15(tmp_path)
    assert eng.ws.setup_max_trades == 1
    plan = Plan(TICKER, OPEN, CLOSE, "BTC", kind="greater")
    plan.chart = {"mood": "up", "trend": 2.0, "why": "x"}
    ws = eng.ws.model_copy(update={"underdog": False, "chart": True})
    first = decide_setups(plan, mkt(59, 60), at(1), ws)
    assert first is not None and first.buy and first.leg == "pullback"
    asyncio.run(eng._fifteen_order(plan, mkt(39, 40), Move(
        True, Side.YES, 40, 100, "underdog: x", leg="underdog"), {}))  # fmt: skip
    asyncio.run(eng._fifteen_order(plan, mkt(50, 51), Move(
        False, Side.YES, 50, plan.count, "underdog: +10c", leg="underdog"), {}))  # fmt: skip
    assert plan.count == 0 and plan.done
    plan.chart = {"mood": "up", "trend": 2.0, "why": "x"}
    assert decide_setups(plan, mkt(59, 60), at(1), ws) is None
