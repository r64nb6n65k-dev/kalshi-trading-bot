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
    eng.now_fn = lambda: NOW + timedelta(minutes=4)
    asyncio.run(eng.ai_cycle(FakeHttp(20)))
    assert "budget" in eng.ai_status["error"] and len(list(eng.datalog.rows("ai"))) == 1


def test_defaults() -> None:
    ws = WeatherSettings()
    assert ws.ai and ws.ai_markets == ["BTC"] and ws.ai_check_minutes_left == [12.0, 8.0, 4.0]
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
    t = NOW - timedelta(minutes=4)  # 11.5 min left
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


def test_never_pays_more_than_claudes_confidence(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.client.m15 = _market(yb=24, ya=26)  # Down costs 76c
    asyncio.run(eng.ai_cycle(FakeHttp(38)))  # Claude 62% Down
    assert eng.ledger.signed_positions() == {}
