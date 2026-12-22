"""Weather Claude paper test: Claude trades every weather market itself."""

from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from kalshi_bot.weather import wxbot
from kalshi_bot.weather.nws import GridForecast
from kalshi_bot.weather.observations import ObsReading
from tests.unit.test_analyst import NOW, Resp, _eng

CLOSE = (NOW + timedelta(hours=8)).isoformat()


def _mk(ticker: str, sub: str) -> dict[str, Any]:
    return {"ticker": ticker, "event_ticker": "KXHIGHNY-26DEC20", "series_ticker": "KXHIGHNY",
            "status": "active", "close_time": CLOSE, "yes_sub_title": sub, "yes_bid": 10,
            "yes_ask": 12, "volume": 500,
            "rules_primary": "Settles on the NWS Daily Climate Report for Central Park."}  # fmt: skip


EVENTS = [
    {"event_ticker": "KXHIGHNY-26DEC20", "series_ticker": "KXHIGHNY", "category": "Climate and Weather",
     "title": "Highest temperature in NYC on Dec 20?",
     "markets": [_mk("KXHIGHNY-26DEC20-B44.5", "44° to 45°"), _mk("KXHIGHNY-26DEC20-B46.5", "46° to 47°")]},
    {"event_ticker": "KXNBA-X", "category": "Sports", "title": "Game", "markets": [_mk("KXNBA-X-A", "A")]},
]  # fmt: skip


class Http:
    """Fake Claude: answers with the next scripted decision."""

    def __init__(self, replies: list[dict[str, Any]], searches: int = 0) -> None:
        self.replies, self.searches = replies, searches
        self.bodies: list[dict[str, Any]] = []

    async def post(self, url: str, headers: dict[str, str], json: dict[str, Any],
                   timeout: float) -> Resp:  # fmt: skip
        self.bodies.append(json)
        r = self.replies[min(len(self.bodies) - 1, len(self.replies) - 1)]
        text = "Looking at the forecast... " + __import__("json").dumps(r) + " done."
        return Resp({"content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                     "usage": {"input_tokens": 4000, "output_tokens": 400,
                               "server_tool_use": {"web_search_requests": self.searches}}})  # fmt: skip


class Nws:
    async def observations_icao(self, icao: str, start: Any, end: Any) -> list[ObsReading]:
        assert icao == "KNYC"
        return [ObsReading(NOW - timedelta(hours=2), "inst", 43.0, 43.0),
                ObsReading(NOW - timedelta(minutes=30), "inst", 45.0, 45.0),
                ObsReading(NOW - timedelta(hours=1), "max6", 45.0, 45.0)]  # fmt: skip


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.books = {"KXHIGHNY-26DEC20-B44.5": {"yes": [[30, 100]], "no": [[66, 100]]},  # YES 34/30
                 "KXHIGHNY-26DEC20-B46.5": {"yes": [[20, 100]], "no": [[76, 100]]}}  # YES 24/20
    eng.results: dict[str, str] = {}

    async def get_all_events(**params: Any) -> list[dict[str, Any]]:
        assert params["status"] == "open"
        return EVENTS

    async def get_orderbook(ticker: str) -> dict[str, Any]:
        return eng.books[ticker]

    async def get_market(ticker: str) -> Any:
        from kalshi_bot.exchange.models import Market

        return Market.model_validate({"ticker": ticker, "result": eng.results.get(ticker, "")})

    async def nws_grid(place: Any) -> GridForecast:
        return GridForecast(highs={date(2026, 12, 20): 46.0}, lows={date(2026, 12, 20): 38.0},
                            temps=[(NOW + timedelta(hours=1), NOW + timedelta(hours=2), 46.0)],
                            pops=[(NOW, NOW + timedelta(hours=6), 0.1)])  # fmt: skip

    eng.client.get_all_events = get_all_events  # type: ignore[attr-defined]
    eng.client.get_orderbook = get_orderbook  # type: ignore[attr-defined]
    eng.client.get_market = get_market  # type: ignore[attr-defined]
    eng.nws_grid = nws_grid
    eng.nws = Nws()
    return eng


def _run(eng: Any, http: Http, at: timedelta = timedelta()) -> None:
    eng.now_fn = lambda: NOW + at
    asyncio.run(eng.wx.cycle(http, "k"))


def _buy(tk: str = "KXHIGHNY-26DEC20-B44.5", order: str = "now", price: int = 36,
         action: str = "buy", side: str = "yes", recheck: int = 60) -> dict[str, Any]:  # fmt: skip
    return {"trades": [{"ticker": tk, "action": action, "side": side, "order": order,
                        "price": price, "p_win": 55, "why": "forecast says 45"}],
            "recheck_minutes": recheck, "reasoning": "NWS says 46, station already 45."}  # fmt: skip


def test_looks_at_weather_only_with_live_prices_and_forecast(tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _setup(tmp_path, monkeypatch)
    http = Http([_buy()], searches=2)
    _run(eng, http)
    assert len(http.bodies) == 1  # one weather event; the sports one is ignored
    body = http.bodies[0]
    assert body["tools"][0]["type"] == "web_search_20250305" and body["tools"][0]["max_uses"] == 3
    facts = body["messages"][0]["content"]
    assert "Highest temperature in NYC" in facts and "Daily Climate Report" in facts
    assert "KXHIGHNY-26DEC20-B44.5: \"44° to 45°\" | YES 34c/30c, NO 70c/66c" in facts
    assert "high 46.0F low 38.0F" in facts and "station KNYC" in facts
    assert "Station KNYC readings" in facts and "max6 45" in facts
    assert "You hold nothing in this event." in facts and "no closed trades yet" in facts
    t = list(eng.datalog.rows("wx_trade"))[0]
    assert (t["kind"], t["side"], t["price"], t["n"]) == ("buy", "yes", 34, 10)
    assert t["fee"] > 0 and t["maker"] is False
    row = list(eng.datalog.rows("wx"))[0]
    assert row["did"].endswith("bought 10 @34c") and row["searches"] == 2
    assert row["cost_cents"] > 2  # tokens + 2 searches at 1c
    assert eng.client.sent == []  # paper only


def test_waits_until_claude_asks_to_look_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _setup(tmp_path, monkeypatch)
    http = Http([{"trades": [], "recheck_minutes": 90, "reasoning": "no edge"}])
    _run(eng, http)
    _run(eng, http, timedelta(minutes=60))
    assert len(http.bodies) == 1
    _run(eng, http, timedelta(minutes=91))
    assert len(http.bodies) == 2


def test_no_buy_when_price_moved_above_claudes_price(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _setup(tmp_path, monkeypatch)
    _run(eng, Http([_buy(price=30)]))
    assert list(eng.datalog.rows("wx_trade")) == []
    assert "price moved to 34c" in list(eng.datalog.rows("wx"))[0]["did"]


def test_limit_order_rests_then_fills_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _setup(tmp_path, monkeypatch)
    _run(eng, Http([_buy(order="limit", price=31)]))
    assert [r["kind"] for r in eng.datalog.rows("wx_trade")] == ["rest"]
    eng.books["KXHIGHNY-26DEC20-B44.5"] = {"yes": [[29, 100]], "no": [[69, 100]]}  # ask 31
    _run(eng, Http([_buy()]), timedelta(minutes=1))
    buy = [r for r in eng.datalog.rows("wx_trade") if r["kind"] == "buy"][0]
    assert (buy["price"], buy["fee"], buy["maker"]) == (31, 0, True)


def test_resting_order_cancelled_when_claude_looks_again(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _setup(tmp_path, monkeypatch)
    http = Http([_buy(order="limit", price=20, recheck=15),
                 {"trades": [], "recheck_minutes": 60, "reasoning": "changed mind"}])  # fmt: skip
    _run(eng, http)
    _run(eng, http, timedelta(minutes=16))
    assert [r["kind"] for r in eng.datalog.rows("wx_trade")] == ["rest", "cancel"]
    assert eng.wx.resting == {}


def test_sell_then_settle_with_fees(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _setup(tmp_path, monkeypatch)
    http = Http([_buy(recheck=15), _buy(action="sell", price=40),
                 _buy(tk="KXHIGHNY-26DEC20-B46.5", price=30)])  # fmt: skip
    _run(eng, http)  # buy B44.5 YES @34
    eng.books["KXHIGHNY-26DEC20-B44.5"] = {"yes": [[45, 100]], "no": [[52, 100]]}  # bid 45
    _run(eng, http, timedelta(minutes=16))  # sell @45
    sell = [r for r in eng.datalog.rows("wx_trade") if r["kind"] == "sell"][0]
    buy = [r for r in eng.datalog.rows("wx_trade") if r["kind"] == "buy"][0]
    assert sell["price"] == 45 and sell["pnl"] == 10 * 11 - buy["fee"] - sell["fee"]
    eng.wx.next_look.clear()
    _run(eng, http, timedelta(minutes=32))  # buy B46.5 YES @24
    eng.results["KXHIGHNY-26DEC20-B46.5"] = "no"
    _run(eng, http, timedelta(minutes=33))
    st = [r for r in eng.datalog.rows("wx_trade") if r["kind"] == "settle"][0]
    assert st["price"] == 0 and st["pnl"] == -240 - [r for r in eng.datalog.rows("wx_trade")
                                                     if r["kind"] == "buy"][1]["fee"]  # fmt: skip
    board = wxbot.scoreboard([{**r, "type": "wx_trade"} for r in eng.datalog.rows("wx_trade")])
    assert (board["wins"], board["losses"], board["open"]) == (1, 1, 0)
    assert "KXHIGHNY: 1 won, 1 lost" in eng.wx.record()


def test_cannot_sell_what_it_does_not_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _setup(tmp_path, monkeypatch)
    _run(eng, Http([_buy(action="sell", price=10)]))
    assert list(eng.datalog.rows("wx_trade")) == []
    assert "nothing to sell" in list(eng.datalog.rows("wx"))[0]["did"]


def test_budget_stops_looks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _setup(tmp_path, monkeypatch)
    eng.ws.wx_ai_budget_cents = 0
    http = Http([_buy()])
    _run(eng, http)
    assert http.bodies == [] and "budget" in eng.wx.status["error"]


def test_restart_keeps_positions_and_schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _setup(tmp_path, monkeypatch)
    _run(eng, Http([_buy(recheck=120)]))
    eng.wx = wxbot.WeatherClaude(eng)
    http = Http([_buy()])
    _run(eng, http, timedelta(minutes=5))
    assert http.bodies == [] and "KXHIGHNY-26DEC20-B44.5" in eng.wx.hold


def test_parse_finds_decision_among_text() -> None:
    d = wxbot.parse('I searched {"a": 1} then decided: {"trades": [{"ticker": "X", "action": "BUY", '
                    '"side": "No", "order": "limit", "price": 7.4, "p_win": 90, "why": "w"}, '
                    '{"ticker": "Y", "action": "hold"}], "recheck_minutes": 30, "reasoning": "r"}')  # fmt: skip
    assert d["trades"] == [{"ticker": "X", "action": "buy", "side": "no", "order": "limit",
                            "price": 7, "p_win": 90.0, "why": "w"}]  # fmt: skip
    assert d["recheck_minutes"] == 30
    with pytest.raises(ValueError):
        wxbot.parse("no json here")


def test_pause_turn_continues() -> None:
    class Paused(Http):
        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any],
                       timeout: float) -> Resp:  # fmt: skip
            self.bodies.append(json)
            if len(self.bodies) == 1:
                return Resp({"content": [{"type": "server_tool_use", "id": "s"}],
                             "stop_reason": "pause_turn", "usage": {"input_tokens": 100}})  # fmt: skip
            return Resp({"content": [{"type": "text", "text": __import__("json").dumps(_buy())}],
                         "stop_reason": "end_turn", "usage": {"input_tokens": 100}})  # fmt: skip

    http = Paused([])
    d, cost, _ = asyncio.run(wxbot.ask(http, "k", "claude-opus-5-5", "facts", 3))
    assert len(http.bodies) == 2 and http.bodies[1]["messages"][1]["role"] == "assistant"
    assert d["trades"][0]["ticker"] == "KXHIGHNY-26DEC20-B44.5" and cost > 0
    _ = json
