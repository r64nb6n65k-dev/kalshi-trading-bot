"""AI bot, Bitcoin mode: fake Kalshi + fake Coinbase + fake Claude."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from kalshi_bot.aibot.btc import BtcBot, candles_from, typical_move
from kalshi_bot.aibot.core import Log, Settings
from kalshi_bot.exchange.models import Market

NOW = datetime(2026, 12, 31, 3, 40, tzinfo=UTC)  # 9:40 PM CT
CLOSE = NOW + timedelta(minutes=4, seconds=30)
TICKER = "KXBTC15M-26DEC302245-45"
MKT = Market.model_validate(
    {"ticker": TICKER, "event_ticker": "KXBTC15M-26DEC302245", "strike_type": "greater",
     "floor_strike": 94000.0, "yes_ask": 64, "yes_bid": 62, "no_ask": 38, "volume": 5200,
     "open_interest": 3100, "status": "active", "close_time": CLOSE.isoformat()}
)  # fmt: skip


class _Resp:
    def __init__(self, body: Any) -> None:
        self.status_code, self.body = 200, body

    def json(self) -> Any:
        return self.body

    def raise_for_status(self) -> None:
        pass


class FakeHttp:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply, self.prompts, self.systems = reply, [], []

    async def get(self, url: str) -> Any:
        if url.endswith("/ticker"):
            return _Resp({"price": "94060.50"})
        start = int((NOW - timedelta(minutes=60)).timestamp())
        rows = [[start + 60 * i, 93950 + i, 93990 + i, 93960 + i, 93970 + i, 4.0 + (i % 5)]
                for i in range(60)]  # fmt: skip
        return _Resp(list(reversed(rows)))  # newest first, like Coinbase

    async def post(self, url: str, **kw: Any) -> Any:
        self.prompts.append(kw["json"]["messages"][0]["content"])
        self.systems.append(kw["json"]["system"])
        body = {"content": [{"type": "text", "text": json.dumps(self.reply)}],
                "usage": {"input_tokens": 1500, "output_tokens": 150}}  # fmt: skip
        return _Resp(body)


class FakeK:
    def __init__(self) -> None:
        self.results: dict[str, str] = {}

    async def get_all_markets(self, **p: Any) -> list[Market]:
        return [MKT] if p.get("series_ticker") == "KXBTC15M" else []

    async def get_orderbook(self, t: str) -> dict[str, Any]:
        return {"yes": [[62, 200]], "no": [[36, 200]]}

    async def get_market(self, t: str) -> Market:
        return Market.model_validate({"ticker": t, "result": self.results.get(t, "")})


def make(tmp: Path, reply: dict[str, Any], **kw: Any) -> tuple[BtcBot, FakeK, FakeHttp, list]:
    k, http, clock = FakeK(), FakeHttp(reply), [NOW]
    s = Settings(market="btc", **kw)
    bot = BtcBot(k, s, Log(tmp), http=http, now_fn=lambda: clock[0])
    return bot, k, http, clock


def test_candles_and_typical_move() -> None:
    c = candles_from([[120, 1, 3, 2, 2.5, 7], [60, 1, 2, 1.5, 1.8, 5]])
    assert [x[4] for x in c] == [1.8, 2.5] and c[0][5] == 5
    assert typical_move([1, 2, 3, 4, 5, 6]) == 0.0


def test_btc_paper_bet_with_everything_in_the_prompt(tmp_path: Path) -> None:
    os_key = "ANTHROPIC_API_KEY"
    import os

    os.environ[os_key] = "test"
    bot, k, http, clock = make(
        tmp_path, {"expect_f": 94080, "confidence": 78, "pick": "B1", "reasoning": "above, rising"}
    )
    asyncio.run(bot.step())
    p = http.prompts[0]
    assert "Target: $94,000.00" in p and "+60.50" in p and "x the typical move" in p
    assert "Volume:" in p and "Last 15 one-minute candles" in p and "Contracts traded 5200" in p
    assert "B1: YES above $94,000 @64c" in p and "B2: NO below $94,000 @38c" in p
    assert "PREDICT THE WINNER" in http.systems[0]
    o = bot.log.rows("open")[0]
    assert o["mode"] == "paper" and o["city"] == "BTC" and o["legs"][0]["side"] == "yes"
    # one look per market: no second ask
    clock[0] = NOW + timedelta(minutes=1)
    asyncio.run(bot.step())
    assert len(http.prompts) == 1
    k.results[TICKER] = "yes"
    clock[0] = CLOSE + timedelta(minutes=2)
    asyncio.run(bot.step())
    assert bot.log.rows("settle")[0]["pnl"] > 0


def test_btc_waits_until_5_min_left_and_skips_weak_picks(tmp_path: Path) -> None:
    import os

    os.environ["ANTHROPIC_API_KEY"] = "test"
    bot, _, http, clock = make(tmp_path, {"confidence": 66, "pick": "B1", "reasoning": "x"})
    clock[0] = CLOSE - timedelta(minutes=8)
    asyncio.run(bot.step())
    assert http.prompts == [] and "decides at 5 min left" in bot.status["cities"]["BTC"]
    clock[0] = NOW
    asyncio.run(bot.step())
    assert bot.log.rows("open") == []  # 66% doesn't beat ~65.6c + 5
    assert "doesn't beat" in bot.log.rows("ask")[0]["blocked"]


def test_btc_uses_its_own_folder() -> None:
    assert Settings(market="btc").path().name == "aibot-btc"
    assert Settings().path().name == "aibot"


def test_winner_mode_bets_the_predicted_winner_even_at_a_fair_price(tmp_path: Path) -> None:
    import os

    os.environ["ANTHROPIC_API_KEY"] = "test"
    # 66% on a ~65.6c side: normal mode skips it (no edge), winner mode bets it
    bot, _, http, _ = make(tmp_path, {"confidence": 66, "pick": "B1", "reasoning": "x"},
                           btc_winner=1, btc_min_conf=65)  # fmt: skip
    asyncio.run(bot.step())
    assert len(bot.log.rows("open")) == 1
    assert "The price doesn't matter here" in http.systems[0]
    bot2, _, _, _ = make(tmp_path / "b", {"confidence": 62, "pick": "B1", "reasoning": "x"},
                         btc_winner=1)  # fmt: skip
    asyncio.run(bot2.step())
    assert bot2.log.rows("open") == [] and "needs 65%" in bot2.log.rows("ask")[0]["blocked"]


def test_btc_uses_live_book_prices_not_the_lagging_market_list(tmp_path: Path) -> None:
    import os

    os.environ["ANTHROPIC_API_KEY"] = "test"
    bot, k, http, _ = make(tmp_path, {"confidence": 80, "pick": "B2", "reasoning": "x"},
                           btc_winner=1, max_price=95)  # fmt: skip

    async def book(t: str) -> dict[str, Any]:
        return {"yes": [[20, 300]], "no": [[70, 300]]}  # NO now 80c, YES 30c

    k.get_orderbook = book  # type: ignore[method-assign]
    asyncio.run(bot.step())
    p = http.prompts[0]
    assert "YES ask 30c / NO ask 80c" in p and "B2: NO below $94,000 @80c" in p
    assert bot.log.rows("open")[0]["legs"][0]["price"] == 80.0
