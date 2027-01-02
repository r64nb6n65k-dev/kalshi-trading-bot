"""AI bot, free mode: Claude trades Bitcoin 15-minute markets with no rules (paper)."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from kalshi_bot.aibot.core import Log, Settings
from kalshi_bot.aibot.free import Account, FreeBot, fill
from kalshi_bot.exchange.models import Market

NOW = datetime(2027, 1, 1, 18, 3, tzinfo=UTC)
CLOSE = NOW + timedelta(minutes=12)
T = "KXBTC15M-27JAN011215-15"
MKT = Market.model_validate(
    {"ticker": T, "event_ticker": "KXBTC15M-27JAN011215", "strike_type": "greater",
     "floor_strike": 94000.0, "yes_ask": 56, "yes_bid": 54, "volume": 9000,
     "open_interest": 4000, "status": "active", "close_time": CLOSE.isoformat()}
)  # fmt: skip


class _Resp:
    def __init__(self, body: Any) -> None:
        self.status_code, self.body = 200, body

    def json(self) -> Any:
        return self.body

    def raise_for_status(self) -> None:
        pass


class FakeHttp:
    def __init__(self) -> None:
        self.replies: list[dict[str, Any]] = []
        self.prompts: list[str] = []

    async def get(self, url: str) -> Any:
        if url.endswith("/ticker"):
            return _Resp({"price": "94050"})
        start = int((NOW - timedelta(minutes=60)).timestamp())
        return _Resp([[start + 60 * i, 93950, 94010, 93960, 93990, 5.0] for i in range(60)][::-1])

    async def post(self, url: str, **kw: Any) -> Any:
        self.prompts.append(kw["json"]["messages"][0]["content"])
        r = self.replies.pop(0) if self.replies else {"action": "hold", "reasoning": "wait"}
        body = {"content": [{"type": "text", "text": json.dumps(r)}],
                "usage": {"input_tokens": 1800, "output_tokens": 120}}  # fmt: skip
        return _Resp(body)


class FakeK:
    def __init__(self) -> None:
        self.results: dict[str, str] = {}
        self.book: dict[str, Any] = {"yes": [[54, 40], [53, 100]], "no": [[44, 30], [43, 100]]}

    async def get_all_markets(self, **p: Any) -> list[Market]:
        return [MKT] if p.get("series_ticker") == "KXBTC15M" else []

    async def get_orderbook(self, t: str) -> dict[str, Any]:
        return self.book

    async def get_market(self, t: str) -> Market:
        return Market.model_validate({"ticker": t, "result": self.results.get(t, "")})


def make(tmp: Path) -> tuple[FreeBot, FakeK, FakeHttp, list]:
    os.environ["ANTHROPIC_API_KEY"] = "test"
    k, http, clock = FakeK(), FakeHttp(), [NOW]
    bot = FreeBot(k, Settings(market="free"), Log(tmp), http=http, now_fn=lambda: clock[0])
    return bot, k, http, clock


def test_fill_walks_levels() -> None:
    assert fill([(56, 30), (57, 100)], 50) == (50, 30 * 56 + 20 * 57)


def test_free_bot_buys_sells_and_settles_on_paper(tmp_path: Path) -> None:
    bot, k, http, clock = make(tmp_path)
    assert bot.live is False
    # buy 50 YES up to 57c: 56c x30 (100-44) then 57c x20
    http.replies = [{"action": "buy", "side": "yes", "contracts": 50, "price": 57,
                     "reasoning": "breaking up"}]  # fmt: skip
    asyncio.run(bot.step())
    p = http.prompts[0]
    assert "Buy YES at: 56c x30, 57c x100" in p and "Sell YES at: 54c x40" in p
    assert "cash $300.00" in p and "You hold: nothing" in p
    held = bot.acct.held[T]
    assert held["n"] == 50 and held["side"] == "yes"
    assert bot.acct.cash == 30000 - held["cost"]
    # inside the minute: no new ask
    clock[0] = NOW + timedelta(seconds=30)
    asyncio.run(bot.step())
    assert len(http.prompts) == 1
    # a minute later: sell 20 at 54c or better
    http.replies = [{"action": "sell", "side": "yes", "contracts": 20, "price": 54,
                     "reasoning": "take some off"}]  # fmt: skip
    clock[0] = NOW + timedelta(minutes=1, seconds=5)
    asyncio.run(bot.step())
    assert "You hold: 50 YES" in http.prompts[1]
    assert bot.acct.held[T]["n"] == 30 and bot.log.rows("exit")[0]["pnl"] < 0
    # settles YES: 30 x $1 back
    k.results[T] = "yes"
    before = bot.acct.cash
    clock[0] = CLOSE + timedelta(minutes=1)
    asyncio.run(bot.step())
    assert T not in bot.acct.held and bot.acct.cash == before + 3000
    assert bot.log.rows("settle")[0]["payout"] == 3000
    again = Account(tmp_path, 300)
    assert again.cash == bot.acct.cash and "paper account" in bot.status["scorecard"]


def test_free_bot_cant_spend_more_than_it_has(tmp_path: Path) -> None:
    bot, k, http, _ = make(tmp_path)
    k.book = {"yes": [[40, 100000]], "no": [[40, 100000]]}  # YES/NO asks at 60c, deep
    http.replies = [{"action": "buy", "side": "no", "contracts": 10000, "price": 99,
                     "reasoning": "all in"}]  # fmt: skip
    asyncio.run(bot.step())
    assert 0 <= bot.acct.cash < 100 and 480 <= bot.acct.held[T]["n"] < 500


def test_dashboard_works_with_free_mode_rows(tmp_path: Path) -> None:
    from kalshi_bot.aibot.bot import board

    bot, k, http, clock = make(tmp_path)
    http.replies = [{"action": "buy", "side": "yes", "contracts": 10, "price": 57,
                     "reasoning": "x"}]  # fmt: skip
    asyncio.run(bot.step())
    k.results[T] = "yes"
    clock[0] = CLOSE + timedelta(minutes=1)
    asyncio.run(bot.step())
    board(bot.log.rows())  # settle rows without an id must not crash the page


def test_dashboard_free_view_lists_every_trade(tmp_path: Path) -> None:
    from kalshi_bot.aibot.web import data

    bot, k, http, clock = make(tmp_path)
    http.replies = [
        {"action": "buy", "side": "yes", "contracts": 30, "price": 57, "reasoning": "going up"},
        {"action": "sell", "side": "yes", "contracts": 10, "price": 54, "reasoning": "trim"},
    ]
    asyncio.run(bot.step())
    clock[0] = NOW + timedelta(minutes=1, seconds=5)
    asyncio.run(bot.step())
    k.results[T] = "yes"
    clock[0] = CLOSE + timedelta(minutes=1)
    asyncio.run(bot.step())
    f = data(bot)["free"]
    kinds = [m["type"] for m in f["moves"]]
    assert kinds == ["settle", "exit", "trade"]  # newest first
    assert f["moves"][2]["reasoning"] == "going up" and f["moves"][1]["reasoning"] == "trim"
    total = f["moves"][1]["pnl"] + f["moves"][0]["pnl"]
    assert f["moves"][0]["market_total"] == total == f["realized"]
    assert f["markets"] == 1 and f["held"] == [] and f["cash"] == bot.acct.cash


def test_free_bot_trades_live_when_started_live(tmp_path: Path) -> None:
    os.environ["ANTHROPIC_API_KEY"] = "test"
    k, http, clock = FakeK(), FakeHttp(), [NOW]
    orders: list[Any] = []

    class Resp:
        def __init__(self, n: int, p: int) -> None:
            self.fill_count, self.outcome_fill_price, self.order_id = n, p, "o1"

    async def create_order(o: Any) -> Any:
        orders.append(o)
        price = o.yes_price or o.no_price
        return Resp(o.count, price)

    class Bal:
        balance = 50000  # $500 real balance

    async def get_balance() -> Any:
        return Bal()

    k.create_order = create_order  # type: ignore[attr-defined]
    k.get_balance = get_balance  # type: ignore[attr-defined]
    bot = FreeBot(k, Settings(market="free"), Log(tmp_path), live=True, http=http,
                  now_fn=lambda: clock[0])  # fmt: skip
    assert bot.mode == "live"
    http.replies = [
        {"action": "buy", "side": "yes", "contracts": 50, "price": 57, "reasoning": "x"},
        {"action": "sell", "side": "yes", "contracts": 20, "price": 53, "reasoning": "y"},
    ]
    asyncio.run(bot.step())
    assert "cash $500.00" in http.prompts[0]  # Claude sees the real balance
    buy = orders[0]
    assert buy.action.value == "buy" and buy.count == 50 and buy.yes_price == 57
    assert buy.time_in_force.value == "immediate_or_cancel"
    assert bot.acct.held[T]["n"] == 50 and bot.acct.start == 50000
    clock[0] = NOW + timedelta(minutes=1, seconds=5)
    asyncio.run(bot.step())
    sell = orders[1]
    assert sell.action.value == "sell" and sell.count == 20 and sell.yes_price == 54
    assert bot.acct.held[T]["n"] == 30
    assert bot.log.rows("trade")[0]["mode"] == "live"


def test_claude_gets_the_owners_goal() -> None:
    from kalshi_bot.aibot.free import FREE_SYSTEM

    assert "I want to see this account grow" in FREE_SYSTEM
    assert "Go easy with long shots" in FREE_SYSTEM and "not lose money" in FREE_SYSTEM


def test_claude_told_no_coin_flips_and_nothing_above_95c() -> None:
    from kalshi_bot.aibot.free import FREE_SYSTEM

    assert "sitting right on the target" in FREE_SYSTEM and "above about 95c" in FREE_SYSTEM


def test_every_buy_is_at_least_50_contracts(tmp_path: Path) -> None:
    assert Settings().free_min == 50
    bot, _, http, _ = make(tmp_path)
    http.replies = [{"action": "buy", "side": "yes", "contracts": 20, "price": 57,
                     "reasoning": "small"}]  # fmt: skip
    asyncio.run(bot.step())
    assert bot.acct.held[T]["n"] == 50
    assert "at least 50 contracts" in http.prompts[0]
