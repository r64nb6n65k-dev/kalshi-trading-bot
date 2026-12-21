"""Chart-reading Claude paper test: sees a chart image, decides buy/wait/hold/sell."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from kalshi_bot.weather import chartbot
from tests.unit.test_analyst import NOW, FakeHttp, Resp, _eng, _market


class ChartHttp(FakeHttp):
    """Fake Coinbase + fake Claude that answers with the next scripted action."""

    def __init__(self, replies: list[tuple[str, float]]) -> None:
        super().__init__(50)
        self.replies = replies
        self.bodies: list[dict[str, Any]] = []

    async def post(self, url: str, headers: dict[str, str], json: dict[str, Any],
                   timeout: float) -> Resp:  # fmt: skip
        self.bodies.append(json)
        act, p = self.replies[min(len(self.bodies) - 1, len(self.replies) - 1)]
        text = __import__("json").dumps({"action": act, "p_up": p, "reasoning": "chart read"})
        return Resp({"content": [{"type": "text", "text": text}],
                     "usage": {"input_tokens": 1800, "output_tokens": 200}})  # fmt: skip


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    eng = _eng(tmp_path)
    eng.book = {"yes": [[58, 100]], "no": [[40, 100]]}  # Up ask 60, Down ask 42

    async def get_orderbook(ticker: str) -> dict[str, Any]:
        return eng.book

    async def get_markets(**params: Any) -> list[Any]:
        return [eng.client.m15]

    eng.client.get_orderbook = get_orderbook  # type: ignore[attr-defined]
    eng.client.get_markets = get_markets  # type: ignore[attr-defined]
    return eng


def _run(eng: Any, http: ChartHttp, at: timedelta = timedelta()) -> None:
    eng.now_fn = lambda: NOW + at
    asyncio.run(eng.chart.cycle(http, "k"))


def test_sends_a_chart_picture_and_buys_what_claude_picks(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _setup(tmp_path, monkeypatch)
    http = ChartHttp([("BUY_UP", 72)])
    _run(eng, http)
    content = http.bodies[0]["messages"][0]["content"]
    img = base64.b64decode(content[0]["source"]["data"])
    assert content[0]["type"] == "image" and img[:8] == b"\x89PNG\r\n\x1a\n"
    facts = content[1]["text"]
    assert "You hold NO position" in facts and "Target" in facts
    assert "Buying 10 Up at about 60c: if Up wins you collect 40c a contract" in facts
    assert "Your track record so far: no closed trades yet." in facts
    system = http.bodies[0]["system"]
    assert "You decide everything" in system and "make money" in system
    row = list(eng.datalog.rows("chart"))[0]
    assert row["action"] == "BUY_UP" and row["did"] == "bought Up @60c (paper)"
    assert row["step"] == "first look" and row["cost_cents"] > 0
    t = list(eng.datalog.rows("chart_trade"))[0]
    assert (t["kind"], t["side"], t["price"]) == ("buy", "yes", 60)
    assert eng.client.sent == []  # paper only: never sends a real order
    assert eng.chart.last_png is not None


def test_holding_it_knows_the_trade_and_can_sell(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _setup(tmp_path, monkeypatch)
    http = ChartHttp([("BUY_DOWN", 30), ("HOLD", 35), ("SELL", 58)])
    _run(eng, http)  # bought Down @42
    _run(eng, http, timedelta(seconds=30))  # too soon to look again
    assert len(http.bodies) == 1
    _run(eng, http, timedelta(seconds=61))
    facts = http.bodies[1]["messages"][0]["content"][1]["text"]
    assert "You HOLD 10 Down contracts bought at 42c" in facts and "HOLD or SELL" in facts
    assert "Kalshi Up price over the last few minutes" in facts
    eng.book = {"yes": [[66, 100]], "no": [[33, 100]]}  # Down now sells for 33c
    _run(eng, http, timedelta(seconds=122))
    facts = http.bodies[2]["messages"][0]["content"][1]["text"]
    assert "Earlier reads: HOLD 35% Up" in facts
    assert "Selling now gets about" in facts and "Your track record so far" in facts
    sold = [r for r in eng.datalog.rows("chart_trade") if r["kind"] == "sell"][0]
    assert sold["price"] == 33 and sold["pnl"] < 0
    assert list(eng.datalog.rows("chart"))[-1]["did"].startswith("sold @33c")
    # it may trade the same market again: its own call
    _run(eng, ChartHttp([("BUY_UP", 70)]), timedelta(seconds=200))
    assert len([r for r in eng.datalog.rows("chart_trade") if r["kind"] == "buy"]) == 2
    rec = eng.chart.record()
    assert rec.startswith("last 1 trades: 0 won, 1 lost") and "bought under 60c" in rec


def test_no_automatic_take_profit_claude_decides(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _setup(tmp_path, monkeypatch)
    http = ChartHttp([("BUY_UP", 72), ("HOLD", 90), ("SELL", 95)])
    _run(eng, http)
    eng.book = {"yes": [[96, 100]], "no": [[3, 100]]}
    _run(eng, http, timedelta(seconds=15))
    assert not [r for r in eng.datalog.rows("chart_trade") if r["kind"] == "sell"]  # no rule
    _run(eng, http, timedelta(seconds=61))
    facts = http.bodies[1]["messages"][0]["content"][1]["text"]
    assert "Selling now gets about" in facts and "HOLD or SELL" in facts
    _run(eng, http, timedelta(seconds=122))
    sell = [r for r in eng.datalog.rows("chart_trade") if r["kind"] == "sell"][0]
    assert sell["price"] == 96 and sell["why"] == "Claude said sell"


def test_holds_to_the_end_and_settles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _setup(tmp_path, monkeypatch)
    _run(eng, ChartHttp([("BUY_DOWN", 30)]))
    eng.client.results = {"KXBTC15M-26DEC201345-45": "no"}
    _run(eng, ChartHttp([("HOLD", 30)]), timedelta(minutes=9))
    s = [r for r in eng.datalog.rows("chart_trade") if r["kind"] == "settle"][0]
    fee = __import__("math").ceil(0.07 * 10 * 42 * 58 / 100)
    assert s["price"] == 100 and s["pnl"] == 10 * (100 - 42) - fee
    board = chartbot.scoreboard(list(eng.datalog.rows("chart_trade")))
    assert board["wins"] == 1 and board["pnl_cents"] == s["pnl"] and board["open"] == 0


def test_wait_then_restart_keeps_open_position(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _setup(tmp_path, monkeypatch)
    _run(eng, ChartHttp([("WAIT", 50)]))
    assert list(eng.datalog.rows("chart"))[0]["did"] == "waited"
    _run(eng, ChartHttp([("BUY_UP", 70)]), timedelta(seconds=61))
    eng2 = _setup(tmp_path, monkeypatch)
    _run(eng2, ChartHttp([("HOLD", 70)]), timedelta(minutes=4, seconds=10))
    assert "KXBTC15M-26DEC201345-45" in eng2.chart.hold


def test_it_may_buy_expensive_if_it_chooses_and_budget_caps_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = _setup(tmp_path, monkeypatch)
    eng.book = {"yes": [[93, 100]], "no": [[5, 100]]}
    _run(eng, ChartHttp([("BUY_UP", 97)]))
    assert list(eng.datalog.rows("chart"))[0]["did"] == "bought Up @95c (paper)"
    eng.chart.spent_today = lambda now: 10_000  # type: ignore[method-assign]
    http = ChartHttp([("SELL", 95)])
    _run(eng, http, timedelta(seconds=61))
    assert http.bodies == [] and "budget" in eng.chart.status["error"]


def test_looks_every_minute_all_market_long(tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _setup(tmp_path, monkeypatch)
    eng.client.m15 = _market(mins_left=14)  # first minute of the market
    http = ChartHttp([("WAIT", 50)])
    for k in range(5):  # every 15 s for 75 s
        _run(eng, http, timedelta(seconds=15 * k))
    assert len(http.bodies) == 2  # at 0 s and 60 s


def test_parse_reply() -> None:
    assert chartbot.parse('ok {"action": "buy up", "p_up": 70}')["action"] == "BUY_UP"
    with pytest.raises(ValueError):
        chartbot.parse(json.dumps({"action": "MAYBE"}))
