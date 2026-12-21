"""AI chart analyst: gathers 4 timeframes, asks Claude, logs, paper-bets on disagreement."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.weather import analyst
from kalshi_bot.weather.analyst import Candle, ai_scoreboard, group, parse_reply, swings
from kalshi_bot.weather.settings import WeatherSettings
from tests.unit.test_sure import FakeAll

NOW = datetime(2026, 12, 20, 18, 37, 30, tzinfo=UTC)


def test_group_hours_into_four_hours() -> None:
    h = [Candle(14400 * 10 + 3600 * i, 10 + i, 12 + i, 9 + i, 11 + i, 1) for i in range(8)]
    g = group(h, 14400)
    assert len(g) == 2 and g[0].o == 10 and g[0].c == 14 and g[0].h == 15 and g[0].v == 4


def test_swings_find_turning_points() -> None:
    prices = [1, 2, 3, 9, 3, 2, 1, 2, 3, 2, 0, 2, 3, 4]
    cs = [Candle(i, p, p, p, p, 1) for i, p in enumerate(prices)]
    s = swings(cs, k=3)
    assert 9 in s["swing_highs"] and 0 in s["swing_lows"]


def test_parse_reply_takes_json_even_with_words_around() -> None:
    d = parse_reply('Here: {"p_up": 72, "call": "up", "reasoning": "x"} ok')
    assert d["p_up"] == 72
    with pytest.raises(ValueError):
        parse_reply('{"p_up": 140}')


def test_scoreboard_compares_claude_with_kalshi() -> None:
    rows = [{"p_up": 80, "up_ask": 60, "result": "yes"},
            {"p_up": 30, "up_ask": 55, "result": "no"},
            {"p_up": 50, "up_ask": 50, "result": None}]  # fmt: skip
    b = ai_scoreboard(rows)
    assert b["calls"] == 3 and b["settled"] == 2 and b["ai_beats_kalshi"]
    assert b["ai_right_pct"] == 100.0


def _candles(granularity: int, n: int, start_price: float = 46_000.0) -> list[list[float]]:
    end = int(NOW.timestamp() // granularity) * granularity
    rows = []
    for i in range(n):
        t = end - (n - i) * granularity
        p = start_price + i
        rows.append([t, p - 5, p + 5, p - 1, p, 2.0])  # [time, low, high, open, close, vol]
    return rows[::-1]  # Coinbase sends newest first


class Resp:
    def __init__(self, data: Any, status: int = 200) -> None:
        self._data, self.status_code = data, status

    def json(self) -> Any:
        return self._data


class FakeHttp:
    def __init__(self, p_up: float) -> None:
        self.p_up = p_up
        self.prompts: list[str] = []

    async def get(self, url: str, params: dict[str, Any], timeout: float) -> Resp:
        g = int(params["granularity"])
        return Resp(_candles(g, 300))

    async def post(self, url: str, headers: dict[str, str], json: dict[str, Any],
                   timeout: float) -> Resp:  # fmt: skip
        assert headers["x-api-key"] == "k"
        self.prompts.append(json["messages"][0]["content"])
        reply = {"p_up": self.p_up, "call": "up", "key_levels": [46400],
                 "reasoning": "Higher lows on the 1-minute, volume building."}  # fmt: skip
        return Resp({"content": [{"type": "text", "text": __import__("json").dumps(reply)}],
                     "usage": {"input_tokens": 8000, "output_tokens": 300}})  # fmt: skip


def _market(mins_left: float = 7.5, yb: int = 58, ya: int = 60) -> Market:
    end = (NOW + timedelta(minutes=mins_left)).isoformat()
    return Market.model_validate({"ticker": "KXBTC15M-26DEC201345-45", "yes_bid": yb,
                                  "yes_ask": ya, "status": "active", "close_time": end,
                                  "floor_strike": 46398.53})  # fmt: skip


def _eng(tmp_path: Path):  # type: ignore[no-untyped-def]
    from tests.unit.test_sure import _eng as sure_eng

    eng = sure_eng(tmp_path, "paper", [])
    eng.now_fn = lambda: NOW

    async def get_markets(**params: Any) -> list[Market]:
        assert params["series_ticker"] == "KXBTC15M"
        return [eng.client.m15]

    eng.client.get_markets = get_markets  # type: ignore[attr-defined]
    eng.client.m15 = _market()  # type: ignore[attr-defined]
    return eng


def test_no_key_says_how_to_turn_it_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    eng = _eng(tmp_path)
    asyncio.run(eng.ai_cycle(FakeHttp(80)))
    assert "ANTHROPIC_API_KEY" in eng.ai_status["error"]


def test_claude_reads_all_timeframes_and_paper_bets_when_it_disagrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    http = FakeHttp(80)  # Claude 80% Up, Kalshi Up 60c -> 20c disagreement
    asyncio.run(eng.ai_cycle(http))
    p = http.prompts[0]
    for part in ("4-HOUR CANDLES", "1-HOUR CANDLES", "15-MINUTE CANDLES", "1-MINUTE CANDLES",
                 "VWAP", "Swing levels", "46398.53"):  # fmt: skip
        assert part in p
    calls = list(eng.datalog.rows("ai"))
    assert len(calls) == 1 and calls[0]["p_up"] == 80 and calls[0]["up_ask"] == 60
    assert calls[0]["cost_cents"] > 0
    assert eng.ledger.signed_positions() == {"KXBTC15M-26DEC201345-45": 10}
    order = [o for o in eng.datalog.rows("order") if o.get("kind") == "ai"][0]
    assert order["mode"] == "paper" and "[AI analyst]" in order["reason"]
    # same checkpoint again: no new call
    asyncio.run(eng.ai_cycle(http))
    assert len(http.prompts) == 1
    # next checkpoint (4 min left): new call, but still one bet per market
    eng.now_fn = lambda: NOW + timedelta(minutes=4)
    asyncio.run(eng.ai_cycle(http))
    assert len(http.prompts) == 2 and len(eng.ledger.signed_positions()) == 1
    # market finishes Up: result recorded for the scoreboard, bet settled
    eng.client.results = {"KXBTC15M-26DEC201345-45": "yes"}
    asyncio.run(eng.sure_cycle())
    eng._ai_tickers = {"KXBTC15M-26DEC201345-45": "BTC"}
    asyncio.run(eng.ai_cycle(http))
    assert [r["result"] for r in eng.datalog.rows("ai_result")] == ["yes"]
    s = [r for r in eng.datalog.rows("settle")]
    assert s and s[0]["pnl"] == 400


def test_edge_mode_skips_when_claude_agrees_with_kalshi(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.ws = eng.ws.model_copy(update={"ai_follow": False})
    asyncio.run(eng.ai_cycle(FakeHttp(63)))
    assert len(list(eng.datalog.rows("ai"))) == 1 and eng.ledger.signed_positions() == {}


def test_down_bet_and_daily_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    asyncio.run(eng.ai_cycle(FakeHttp(20)))  # Claude 80% Down vs Down 42c
    assert eng.ledger.signed_positions() == {"KXBTC15M-26DEC201345-45": -10}
    eng.ws = eng.ws.model_copy(update={"ai_daily_budget_cents": 1})
    eng._ai_spent_today = lambda now: 5.0  # type: ignore[method-assign]
    eng.now_fn = lambda: NOW + timedelta(minutes=4)
    asyncio.run(eng.ai_cycle(FakeHttp(20)))
    assert "budget" in eng.ai_status["error"] and len(list(eng.datalog.rows("ai"))) == 1


def test_defaults() -> None:
    ws = WeatherSettings()
    assert ws.ai and ws.ai_markets == ["BTC"] and ws.ai_check_minutes_left == [10.0, 7.0, 4.0]
    assert "AI analyst" not in ws.sure_live_categories  # paper until it proves itself
    assert Side.YES  # keep import used
    assert json.dumps(ws.ai_edge_cents) == "10"


def test_follow_mode_bets_claudes_pick_every_market(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    asyncio.run(eng.ai_cycle(FakeHttp(63)))  # agrees-ish with Kalshi (Up 60c): still bets Up
    assert eng.ledger.signed_positions() == {"KXBTC15M-26DEC201345-45": 10}
    order = [o for o in eng.datalog.rows("order") if o.get("kind") == "ai"][0]
    assert "Claude picks Up (63%)" in order["reason"]


def test_follow_mode_waits_on_coin_flips_and_overpriced_picks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    asyncio.run(eng.ai_cycle(FakeHttp(52)))  # no real read
    assert eng.ledger.signed_positions() == {}
    eng.client.m15 = _market(yb=93, ya=95)  # later: Claude says Up but Up costs 95c
    eng.now_fn = lambda: NOW + timedelta(minutes=4)
    asyncio.run(eng.ai_cycle(FakeHttp(90)))
    assert eng.ledger.signed_positions() == {}
    assert len(list(eng.datalog.rows("ai"))) == 2


class FlipHttp(FakeHttp):
    """Claude's read changes over time."""

    def __init__(self, reads: list[float]) -> None:
        super().__init__(reads[0])
        self.reads = reads

    async def post(self, url: str, headers: dict[str, str], json: dict[str, Any],
                   timeout: float) -> Resp:  # fmt: skip
        self.p_up = self.reads[min(len(self.prompts), len(self.reads) - 1)]
        return await super().post(url, headers, json, timeout)


def test_keeps_watching_and_exits_when_the_read_flips(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.client.m15 = _market(mins_left=7.5, yb=58, ya=60)
    http = FlipHttp([70, 66, 35])  # Up, still Up, then flips to Down
    t = NOW - timedelta(minutes=2)  # 9.5 min left
    eng.now_fn = lambda: t
    asyncio.run(eng.ai_cycle(http))
    assert eng.ledger.signed_positions() == {"KXBTC15M-26DEC201345-45": 10}
    eng.now_fn = lambda: t + timedelta(seconds=60)  # too soon to restudy
    asyncio.run(eng.ai_cycle(http))
    assert len(http.prompts) == 1
    eng.now_fn = lambda: t + timedelta(seconds=125)  # 2 min later: still Up -> hold
    asyncio.run(eng.ai_cycle(http))
    assert len(http.prompts) == 2 and eng.ledger.signed_positions()
    eng.client.m15 = _market(yb=40, ya=42)  # price fell
    eng.now_fn = lambda: t + timedelta(seconds=250)  # read flips -> sell at the bid
    asyncio.run(eng.ai_cycle(http))
    assert len(http.prompts) == 3 and not eng.ledger.signed_positions()
    sold = [o for o in eng.datalog.rows("order") if o.get("action") == "sell"][0]
    assert sold["fill_price"] == 40 and "read flipped" in sold["reason"]
    s = [r for r in eng.datalog.rows("settle")][0]
    assert s["result"] == "sold" and s["pnl"] == 400 - 600 - 17  # sell fee 17c
    # no new bet on this market after the exit, even at a later check
    eng.now_fn = lambda: t + timedelta(minutes=8)
    asyncio.run(eng.ai_cycle(FakeHttp(20)))
    assert not eng.ledger.signed_positions()


def test_ai_bets_settle_with_sure_bets_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.ws = eng.ws.model_copy(update={"sure": False})
    asyncio.run(eng.ai_cycle(FakeHttp(70)))  # Up at 60c
    assert eng.ledger.signed_positions()
    eng.client.results = {"KXBTC15M-26DEC201345-45": "no"}
    eng.client.m15 = _market(mins_left=-1)  # market over
    eng.now_fn = lambda: NOW + timedelta(minutes=9)
    asyncio.run(eng.ai_cycle(FakeHttp(70)))
    s = list(eng.datalog.rows("settle"))
    assert s and s[0]["result"] == "no" and s[0]["pnl"] == -600



def test_full_day_simulation_trades_settles_and_dashboard_adds_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three markets, run cycle by cycle like the real bot (every 15 s):
    A: Claude says Up, holds through rechecks, market finishes Up  -> win
    B: Claude says Down, read flips on a recheck                   -> sold early
    C: Claude says ~50/50 every time                               -> no bet
    plus a restart in the middle of market A."""
    from kalshi_bot.weather.ai_dash import ai_markets

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    base = datetime(2026, 12, 20, 19, 30, tzinfo=UTC)  # 1:30 PM CT

    def mk(i: int, yb: int, ya: int) -> Market:
        close = base + timedelta(minutes=15 * (i + 1))
        tk = f"KXBTC15M-26DEC20{(close - timedelta(hours=5)):%H%M}-{close:%M}"
        return Market.model_validate({"ticker": tk, "yes_bid": yb, "yes_ask": ya,
                                      "status": "active", "close_time": close.isoformat(),
                                      "floor_strike": 46800.0})  # fmt: skip

    reads = {0: 68.0, 1: 30.0, 2: 52.0}
    http = FlipHttp([0])

    async def post(url: str, headers: dict[str, str], json: dict[str, Any],
                   timeout: float) -> Resp:  # fmt: skip
        http.prompts.append("x")
        reply = {"p_up": http.p_up, "call": "", "reasoning": "chart read"}
        return Resp({"content": [{"type": "text", "text": __import__("json").dumps(reply)}],
                     "usage": {"input_tokens": 8000, "output_tokens": 300}})  # fmt: skip

    http.post = post  # type: ignore[method-assign]
    tickers = []
    for i in range(3):
        m = mk(i, 55, 57)
        tickers.append(m.ticker)
        start = base + timedelta(minutes=15 * i)
        for step in range(60):  # every 15 s through the market
            now = start + timedelta(seconds=15 * step)
            eng.now_fn = lambda now=now: now
            http.p_up = reads[i]
            if i == 1 and step >= 50:  # market B: the read flips late, price drops
                http.p_up = 70.0
                m = mk(i, 62, 64)
            if i == 0 and step == 30:  # restart in the middle of market A
                led = eng.ledger
                eng = _eng(tmp_path)
                eng.ledger = led
                eng.now_fn = lambda now=now: now
            eng.client.m15 = m
            asyncio.run(eng.ai_cycle(http))
        eng.client.results[m.ticker] = "yes" if i == 0 else "no"

    eng.client.m15 = mk(3, 50, 52)
    eng.now_fn = lambda: base + timedelta(minutes=46)
    asyncio.run(eng.ai_cycle(http))  # settles A (B was sold, C had no bet)

    calls = list(eng.datalog.rows("ai"))
    orders = list(eng.datalog.rows("order"))
    settles = list(eng.datalog.rows("settle"))
    results = {r["ticker"]: r["result"] for r in eng.datalog.rows("ai_result")}
    view = ai_markets(calls, orders, settles, results)
    by = {m["ticker"]: m for m in view["markets"]}
    a, b, c = (by[t] for t in tickers)
    # A: one buy, rechecks every ~2 min while holding, held, won after fees
    assert a["buy"]["side"] == "yes" and a["sell"] is None
    assert a["calls"][0]["step"] == "first look" and a["calls"][0]["action"] == "bought Up @57c"
    assert any(x["step"] == "recheck (holding)" for x in a["calls"])
    assert all(x["action"].startswith(("bought", "held")) for x in a["calls"])
    assert a["pnl_cents"] == 430 - 18 and a["how"] == "held to the end"
    # B: bought Down, sold when the read flipped, at the Down bid (100-64=36)
    assert b["buy"]["side"] == "no" and b["sell"]["fill_price"] == 36
    assert any(x["action"] == "SOLD @36c: read flipped" for x in b["calls"])
    assert b["how"] == "sold early" and b["pnl_cents"] < 0
    # C: looked at 12/8/4 min left, never bet
    assert c["buy"] is None and len(c["calls"]) == 3
    assert all(x["action"] == "no bet: about 50/50" for x in c["calls"])
    # one bet per market, nothing left open, summary adds up
    assert sum(1 for o in orders if o.get("action") == "buy") == 2
    assert not eng.ledger.signed_positions()
    s = view["summary"]
    assert (s["bets"], s["wins"], s["losses"], s["open"]) == (2, 1, 1, 0)
    assert s["pnl_cents"] == a["pnl_cents"] + b["pnl_cents"]


def test_waits_for_the_first_5_minutes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.client.m15 = _market(mins_left=12.0)
    http = FakeHttp(80)
    asyncio.run(eng.ai_cycle(http))  # 12 min left: still in the first 5 minutes
    assert http.prompts == [] and eng.ledger.signed_positions() == {}
    eng.now_fn = lambda: NOW + timedelta(minutes=2, seconds=5)  # 9.9 min left
    asyncio.run(eng.ai_cycle(http))
    assert len(http.prompts) == 1 and eng.ledger.signed_positions()


def test_live_buy_reads_the_order_book_and_allows_3c_so_it_fills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.mode = "live"
    eng.ws = eng.ws.model_copy(update={"sure_live_categories": ["AI analyst"]})
    eng.client.m15 = _market(yb=29, ya=31)  # snapshot: Down costs 71c

    async def get_orderbook(ticker: str) -> dict[str, Any]:
        return {"yes": [[27, 100]], "no": [[68, 100]]}  # moved: Down now 73c

    eng.client.get_orderbook = get_orderbook  # type: ignore[attr-defined]
    asyncio.run(eng.ai_cycle(FakeHttp(30)))  # Claude 70% Down
    o = eng.client.sent[0]
    assert o.side is Side.NO and o.no_price == 76 and o.count == 10  # 73 + 3
    assert o.time_in_force.value == "immediate_or_cancel"
    call = list(eng.datalog.rows("ai"))[0]
    assert call["action"].startswith("bought Down @")


def test_take_profit_at_95(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    http = FakeHttp(70)
    asyncio.run(eng.ai_cycle(http))  # bought Up @60
    assert eng.ledger.signed_positions()
    eng.client.m15 = _market(yb=94, ya=96)
    eng.now_fn = lambda: NOW + timedelta(seconds=15)
    asyncio.run(eng.ai_cycle(http))
    assert eng.ledger.signed_positions()  # 94c: not yet
    eng.client.m15 = _market(yb=95, ya=97)
    eng.now_fn = lambda: NOW + timedelta(seconds=30)
    asyncio.run(eng.ai_cycle(http))
    assert not eng.ledger.signed_positions()
    assert len(http.prompts) == 1  # no Claude call needed to take profit
    s = list(eng.datalog.rows("settle"))[0]
    assert s["result"] == "sold" and s["pnl"] == 950 - 600 - 4
    acts = [r["action"] for r in eng.datalog.rows("ai")]
    assert acts[-1] == "SOLD @95c: take profit"


def test_scoreboard_ignores_take_profit_price_checks() -> None:
    rows = [{"p_up": 70, "up_ask": 60, "result": "yes"},
            {"step": "price check", "up_ask": 99, "result": "yes",
             "action": "SOLD @98c: take profit"}]  # fmt: skip
    b = ai_scoreboard(rows)
    assert b["calls"] == 1 and b["settled"] == 1 and b["ai_right_pct"] == 100.0


def test_price_moved_while_claude_was_thinking_takes_a_fresh_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dec 20, 5:20 PM: Claude said Down when Down cost 59c, but by the time it answered
    Bitcoin had bounced and Down cost 38c. Don't buy on a stale read; look again."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.mode = "live"
    eng.ws = eng.ws.model_copy(update={"sure_live_categories": ["AI analyst"]})
    eng.client.m15 = _market(yb=41, ya=43)  # snapshot: Down 59c
    book = {"yes": [[60, 100]], "no": [[38, 100]]}  # live: Down 40c

    async def get_orderbook(ticker: str) -> dict[str, Any]:
        return book

    eng.client.get_orderbook = get_orderbook  # type: ignore[attr-defined]
    http = FlipHttp([44, 44, 44, 44])  # Claude keeps saying 56% Down
    asyncio.run(eng.ai_cycle(http))
    assert eng.client.sent == []
    assert "taking a fresh look" in list(eng.datalog.rows("ai"))[0]["action"]
    # next cycle (15 s later): fresh look right away, prices now match -> buys
    eng.client.m15 = _market(yb=60, ya=62)  # Down 40c
    eng.now_fn = lambda: NOW + timedelta(seconds=15)
    asyncio.run(eng.ai_cycle(http))
    rows = list(eng.datalog.rows("ai"))
    assert len(http.prompts) == 2 and rows[-1]["step"] == "fresh look"
    assert eng.client.sent and eng.client.sent[0].side is Side.NO
    assert eng.client.sent[0].no_price == 43  # 40 + 3


def test_at_most_two_fresh_looks_per_market(tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.client.m15 = _market(yb=41, ya=43)  # snapshot keeps saying Down 59c

    async def get_orderbook(ticker: str) -> dict[str, Any]:
        return {"yes": [[60, 100]], "no": [[38, 100]]}  # live keeps saying Down 40c

    eng.client.get_orderbook = get_orderbook  # type: ignore[attr-defined]
    http = FlipHttp([44])
    for i in range(6):
        eng.now_fn = lambda i=i: NOW + timedelta(seconds=15 * i)
        asyncio.run(eng.ai_cycle(http))
    assert len(http.prompts) == 3 and eng.ledger.signed_positions() == {}
    assert "fresh look" not in list(eng.datalog.rows("ai"))[-1]["action"]


def test_fast_recheck_when_our_price_falls_20c(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """Dec 20, 8:07-8:11 PM: Down went 95c -> 32c between 2-minute rechecks."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.client.m15 = _market(yb=30, ya=32)  # Down 70c
    http = FlipHttp([30, 30, 80])
    asyncio.run(eng.ai_cycle(http))  # bought Down
    assert eng.ledger.signed_positions()
    eng.client.m15 = _market(yb=6, ya=8)  # Down can be sold at 92c (under 95: no take profit)
    eng.now_fn = lambda: NOW + timedelta(seconds=15)
    asyncio.run(eng.ai_cycle(http))
    assert len(http.prompts) == 1  # no reason to look yet
    eng.client.m15 = _market(yb=67, ya=69)  # 15 s later Down sells for 31c: fell 61c
    eng.now_fn = lambda: NOW + timedelta(seconds=30)
    asyncio.run(eng.ai_cycle(http))
    assert len(http.prompts) == 2  # rechecked at once, not after 2 minutes
    row = list(eng.datalog.rows("ai"))[-1]
    assert row["step"] == "fast recheck (fell 61c)"


def test_claude_gets_the_live_price_not_a_minute_old_close(tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)

    class LiveHttp(FakeHttp):
        async def get(self, url: str, params: Any = None, timeout: float = 0) -> Resp:
            if url.endswith("/ticker"):
                return Resp({"price": "46170.61"})
            return await super().get(url, params, timeout)

    http = LiveHttp(50)
    asyncio.run(eng.ai_cycle(http))
    assert "LIVE price right now: 46170.61" in http.prompts[0]
    assert list(eng.datalog.rows("ai"))[0]["price"] == 46170.61


def _chop_eng(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, m1_volumes: list[float],
              p_up: float = 70, conditions: str = "trending",
              price_vs_target: float = 0) -> Any:  # fmt: skip
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)

    class ChopHttp(FakeHttp):
        async def get(self, url: str, params: Any = None, timeout: float = 0) -> Resp:
            if url.endswith("/ticker"):
                return Resp({"price": str(46398.53 + price_vs_target)})
            g = int(params["granularity"])
            rows = _candles(g, 300)
            if g == 60:  # newest first: set the last minutes' volume
                for i, v in enumerate(m1_volumes):
                    rows[i][5] = v
            return Resp(rows)

        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any],
                       timeout: float) -> Resp:  # fmt: skip
            r = await super().post(url, headers, json, timeout)
            body = r.json()
            data = __import__("json").loads(body["content"][0]["text"])
            data["conditions"] = conditions
            body["content"][0]["text"] = __import__("json").dumps(data)
            return Resp(body)

    eng._chop_http = ChopHttp(p_up)
    return eng


def test_quiet_and_near_the_target_is_a_coin_toss_no_bet(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _chop_eng(tmp_path, monkeypatch, [0.4] * 5, price_vs_target=12)  # 0.2x volume, $12 away
    asyncio.run(eng.ai_cycle(eng._chop_http))
    row = list(eng.datalog.rows("ai"))[0]
    assert row["action"].startswith("no bet: choppy (quiet") and not eng.ledger.signed_positions()
    assert row["volume_x"] == 0.2 and row["gap"] == 12.0


def test_quiet_but_far_from_target_still_bets(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _chop_eng(tmp_path, monkeypatch, [0.4] * 5, price_vs_target=150)
    asyncio.run(eng.ai_cycle(eng._chop_http))
    assert eng.ledger.signed_positions()


def test_claude_says_choppy_bets_when_switched_off(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _chop_eng(tmp_path, monkeypatch, [], conditions="choppy", price_vs_target=150)
    eng.ws = eng.ws.model_copy(update={"ai_skip_claude_choppy": False})
    asyncio.run(eng.ai_cycle(eng._chop_http))
    row = list(eng.datalog.rows("ai"))[0]
    assert row["conditions"] == "choppy" and row["action"].startswith("bought")


def test_claude_says_choppy_no_bet_by_default(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _chop_eng(tmp_path, monkeypatch, [], conditions="choppy", price_vs_target=150)
    asyncio.run(eng.ai_cycle(eng._chop_http))
    row = list(eng.datalog.rows("ai"))[0]
    assert row["action"] == "no bet: choppy (Claude says choppy)" and row["conditions"] == "choppy"
    assert not eng.ledger.signed_positions()


def test_going_nowhere_alone_does_not_block(tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    from kalshi_bot.weather.analyst import chop_stats

    flat = [Candle(i * 60, 100, 101, 99, 100 + (1 if i % 2 else -1), 1) for i in range(40)]
    assert chop_stats(flat, 100, 50)["efficiency"] < 0.1
    eng = _chop_eng(tmp_path, monkeypatch, [], price_vs_target=150)
    assert eng._ai_chop_reason("trending", {"efficiency": 0.02, "volume_x": 1.0, "gap": 150}) == ""


def _holding_eng(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.book = {"yes": [[58, 100]], "no": [[40, 100]]}

    async def get_orderbook(ticker: str) -> dict[str, Any]:
        return eng.book

    eng.client.get_orderbook = get_orderbook  # type: ignore[attr-defined]
    asyncio.run(eng.ai_cycle(FakeHttp(70)))  # bought Up @60
    assert eng.ledger.signed_positions()
    return eng


def test_watcher_takes_profit_from_the_live_book_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = _holding_eng(tmp_path, monkeypatch)
    eng.book = {"yes": [[94, 100]], "no": [[4, 100]]}
    asyncio.run(eng.ai_watch())
    assert eng.ledger.signed_positions()  # 94c: not yet
    eng.book = {"yes": [[95, 100]], "no": [[3, 100]]}  # market summary still says 58c
    asyncio.run(eng.ai_watch())
    assert not eng.ledger.signed_positions()
    s = list(eng.datalog.rows("settle"))[0]
    assert s["result"] == "sold" and s["pnl"] == 950 - 600 - 4
    assert list(eng.datalog.rows("ai"))[-1]["action"] == "SOLD @95c: take profit"
    # the main loop's own check can't sell it a second time
    eng.client.m15 = _market(yb=96, ya=97)
    eng.now_fn = lambda: NOW + timedelta(seconds=15)
    asyncio.run(eng.ai_cycle(FakeHttp(70)))
    assert len([o for o in eng.datalog.rows("order") if o.get("action") == "sell"]) == 1


def test_watcher_spots_a_fast_drop_and_wakes_claude(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _holding_eng(tmp_path, monkeypatch)
    eng.book = {"yes": [[85, 100]], "no": [[13, 100]]}
    asyncio.run(eng.ai_watch())
    eng.book = {"yes": [[60, 100]], "no": [[38, 100]]}  # fell 25c within seconds

    async def go() -> None:
        eng._ai_wake = asyncio.Event()
        await eng.ai_watch()
        assert eng._ai_wake.is_set()

    asyncio.run(go())
    assert "KXBTC15M-26DEC201345-45" in eng._ai_fast
    http = FakeHttp(70)
    eng.now_fn = lambda: NOW + timedelta(seconds=20)  # long before the 2-minute recheck
    asyncio.run(eng.ai_cycle(http))
    assert len(http.prompts) == 1
    assert list(eng.datalog.rows("ai"))[-1]["step"].startswith("fast recheck (fell 2")


def test_dec21_5am_sell_uses_the_live_book_and_fills_first_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dec 21, 5:07 AM: the summary said Down could be sold for ~61c, the real book was
    lower, five sells at 56c were rejected, and it finally sold at 47c."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.mode = "live"
    eng.ws = eng.ws.model_copy(update={"sure_live_categories": ["AI analyst"]})
    book = {"yes": [[18, 100]], "no": [[80, 100]]}

    async def get_orderbook(ticker: str) -> dict[str, Any]:
        return book

    eng.client.get_orderbook = get_orderbook  # type: ignore[attr-defined]
    eng.client.m15 = _market(yb=17, ya=19)
    asyncio.run(eng.ai_cycle(FakeHttp(22)))  # Claude 78% Down -> buys Down
    assert eng.client.sent[-1].side is Side.NO
    eng.client.m15 = _market(yb=37, ya=39)  # stale summary: Down sells for 61c
    book = {"yes": [[50, 100]], "no": [[50, 100]]}  # live: Down sells for 50c
    eng.now_fn = lambda: NOW + timedelta(minutes=2, seconds=5)
    asyncio.run(eng.ai_cycle(FakeHttp(70)))  # Claude now 70% Up: flip
    sell = eng.client.sent[-1]
    assert sell.action.value == "sell" and sell.no_price == 45  # live bid 50 - 5
    assert list(eng.datalog.rows("ai"))[-1]["action"].startswith("SOLD @")


def _live_down_holder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from kalshi_bot.exchange.models import Position

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.mode = "live"
    eng.ws = eng.ws.model_copy(update={"sure_live_categories": ["AI analyst"],
                                       "ai_sell_check_delay": 0})  # fmt: skip
    eng.book = {"yes": [[11, 100]], "no": [[87, 100]]}
    eng.kalshi_no = 0  # what Kalshi really holds (Down contracts)

    async def get_orderbook(ticker: str) -> dict[str, Any]:
        return eng.book

    async def get_positions(**params: Any) -> list[Any]:
        return [Position(ticker=params.get("ticker", ""), position=-eng.kalshi_no)]

    eng.client.get_orderbook = get_orderbook  # type: ignore[attr-defined]
    eng.client.get_positions = get_positions  # type: ignore[method-assign]
    eng.client.m15 = _market(yb=11, ya=13)
    asyncio.run(eng.ai_cycle(FakeHttp(16)))  # Claude 84% Down -> buys 10 Down
    eng.kalshi_no = 10
    assert eng.ledger.signed_positions() or eng._sure_open
    return eng


def test_sell_that_kalshi_did_not_really_fill_is_retried(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """Dec 21, 5:43 AM: the bot logged 'sold 25 @31c' but Kalshi shows the position rode
    to settlement. Now it checks Kalshi after selling and sells again if still held."""
    eng = _live_down_holder(tmp_path, monkeypatch)
    real_create = eng.client.create_order
    calls = []

    async def create_order(order: Any) -> Any:
        calls.append(order)
        r = await real_create(order)
        if order.action.value == "sell" and len([c for c in calls if c.action.value == "sell"]) > 1:
            eng.kalshi_no -= order.count  # only the 2nd sell really goes through
        return r  # the fake always *reports* a full fill

    eng.client.create_order = create_order  # type: ignore[method-assign]
    eng.book = {"yes": [[68, 100]], "no": [[31, 100]]}
    eng.client.m15 = _market(yb=68, ya=69)
    eng.now_fn = lambda: NOW + timedelta(minutes=2, seconds=5)
    asyncio.run(eng.ai_cycle(FakeHttp(70)))  # read flips -> sell
    sells = [c for c in calls if c.action.value == "sell"]
    assert len(sells) == 2 and eng.kalshi_no == 0
    assert sells[1].no_price < sells[0].no_price  # second try allows more room
    errs = list(eng.datalog.rows("order_error"))
    assert errs and "Kalshi shows 10 still held" in errs[0]["reason"]
    assert "KXBTC15M-26DEC201345-45" not in eng._sure_open


def test_sell_never_confirmed_keeps_the_bet_tracked(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _live_down_holder(tmp_path, monkeypatch)  # Kalshi never lets go of the 10
    eng.book = {"yes": [[68, 100]], "no": [[31, 100]]}
    eng.client.m15 = _market(yb=68, ya=69)
    eng.now_fn = lambda: NOW + timedelta(minutes=2, seconds=5)
    asyncio.run(eng.ai_cycle(FakeHttp(70)))
    sells = [o for o in eng.client.sent if o.action.value == "sell"]
    assert len(sells) == 4  # 4 tries
    assert eng._sure_open["KXBTC15M-26DEC201345-45"][2] == 10  # still tracked: exits keep working
    assert "still holding 10" in list(eng.datalog.rows("ai"))[-1]["action"]
    assert list(eng.datalog.rows("settle")) == []  # no fake 'sold' result logged


def test_good_sell_is_confirmed_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _live_down_holder(tmp_path, monkeypatch)
    real_create = eng.client.create_order

    async def create_order(order: Any) -> Any:
        if order.action.value == "sell":
            eng.kalshi_no -= order.count
        return await real_create(order)

    eng.client.create_order = create_order  # type: ignore[method-assign]
    eng.book = {"yes": [[68, 100]], "no": [[31, 100]]}
    eng.client.m15 = _market(yb=68, ya=69)
    eng.now_fn = lambda: NOW + timedelta(minutes=2, seconds=5)
    asyncio.run(eng.ai_cycle(FakeHttp(70)))
    assert len([o for o in eng.client.sent if o.action.value == "sell"]) == 1
    assert list(eng.datalog.rows("order_error")) == []
    assert list(eng.datalog.rows("ai"))[-1]["action"].startswith("SOLD @")


def test_kalshi_slow_to_update_is_not_a_failed_sell(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """Dec 21, 6:40 AM: the sell filled at 31c, Kalshi's position list hadn't caught up,
    the bot sent a pointless 2nd sell and logged 21c. Now it waits and logs 31c."""
    eng = _live_down_holder(tmp_path, monkeypatch)
    real_create = eng.client.create_order
    reads = {"n": 0}
    real_held = eng._ai_held

    async def lagging_held(ticker: str, side: Any) -> Any:
        reads["n"] += 1
        return 10 if reads["n"] == 1 else await real_held(ticker, side)  # 1st read is stale

    async def create_order(order: Any) -> Any:
        if order.action.value == "sell":
            eng.kalshi_no -= order.count
        return await real_create(order)

    eng._ai_held = lagging_held  # type: ignore[method-assign]
    eng.client.create_order = create_order  # type: ignore[method-assign]
    eng.book = {"yes": [[68, 100]], "no": [[31, 100]]}
    eng.client.m15 = _market(yb=68, ya=69)
    eng.now_fn = lambda: NOW + timedelta(minutes=2, seconds=5)
    asyncio.run(eng.ai_cycle(FakeHttp(70)))
    sells = [o for o in eng.client.sent if o.action.value == "sell"]
    assert len(sells) == 1 and list(eng.datalog.rows("order_error")) == []
    assert list(eng.datalog.rows("ai"))[-1]["action"] == "SOLD @26c: read flipped"
