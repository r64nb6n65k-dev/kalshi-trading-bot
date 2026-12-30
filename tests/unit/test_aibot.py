"""AI bot tests: fake Kalshi + fake Claude."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from kalshi_bot.aibot.bot import AIBot, board
from kalshi_bot.aibot.core import Log, Settings, bets, parse
from kalshi_bot.exchange.models import Market, Order, Side
from kalshi_bot.weather.fees import fee_cents

NOW = datetime(2026, 12, 26, 20, 25, tzinfo=UTC)  # 3:25pm Eastern
CLOSE = NOW + timedelta(minutes=20)  # 20 min left, 4pm reading
EV = "KXTEMPMIAH-26DEC2616"


def mk(v: float, ya: int, yb: int) -> Market:
    return Market.model_validate(
        {
            "ticker": f"{EV}-T{v}",
            "event_ticker": EV,
            "strike_type": "greater",
            "floor_strike": v,
            "yes_ask": ya,
            "yes_bid": yb,
            "status": "active",
            "close_time": CLOSE.isoformat(),
        }
    )


MARKETS = [mk(71.99, 97, 95), mk(72.99, 66, 64), mk(73.99, 30, 28), mk(74.99, 5, 3)]


class FakeK:
    def __init__(self) -> None:
        self.ms = list(MARKETS)
        self.results: dict[str, str] = {}
        self.orders: list[Any] = []
        self.fill: dict[str, int] = {}

    async def get_all_markets(self, **p: Any) -> list[Market]:
        return self.ms if p.get("series_ticker") == "KXTEMPMIAH" else []

    async def get_weather_index(self, cid: str, last_sec: int = 1200) -> dict[str, Any]:
        if cid != "miami":
            raise RuntimeError("404")
        pts = [
            {"t": int((NOW - timedelta(minutes=5 + m)).timestamp() * 1000), "v": 73.8 - m / 120}
            for m in range(0, 180, 5)
        ]
        return {"timeseries": pts}

    async def get_orderbook(self, t: str) -> dict[str, Any]:
        m = next(x for x in self.ms if x.ticker == t)
        return {"yes": [[m.yes_bid, 100]], "no": [[100 - (m.yes_ask or 0), 100]]}

    async def get_market(self, t: str) -> Market:
        return Market.model_validate({"ticker": t, "result": self.results.get(t, "")})

    async def create_order(self, o: Any) -> Order:
        self.orders.append(o)
        n = self.fill.get(o.ticker, o.count)
        price = o.yes_price or o.no_price
        return Order.model_validate(
            {
                "order_id": f"o{len(self.orders)}",
                "ticker": o.ticker,
                "fill_count": n,
                "outcome_fill_price": price,
            }
        )


class FakeHttp:
    """Answers the weather service and Claude."""

    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply, self.prompts = reply, []

    async def get(self, url: str) -> Any:
        if "/observations/latest" in url:
            code = url.split("/stations/")[1].split("/")[0]
            temp = {"KMIA": 22.4, "KFLL": 22.6}.get(code)
            props = {"timestamp": (NOW - timedelta(minutes=7)).isoformat(),
                     "temperature": {"value": temp}}  # fmt: skip
            return _Resp(200, {"properties": props})
        if "/points/" in url:
            body = {"properties": {"forecastHourly": "https://api.weather.gov/fc"}}
        else:
            body = {
                "properties": {
                    "periods": [
                        {
                            "startTime": (NOW + timedelta(hours=h)).isoformat(),
                            "temperature": 74,
                            "shortForecast": "Sunny",
                        }
                        for h in range(4)
                    ]
                }
            }
        return _Resp(200, body)

    async def post(
        self, url: str, headers: Any = None, json: Any = None, timeout: Any = None
    ) -> Any:
        self.prompts.append(json["messages"][0]["content"])
        text = __import__("json").dumps(self.reply)
        return _Resp(
            200,
            {
                "content": [{"type": "text", "text": text}],
                "usage": {"input_tokens": 2000, "output_tokens": 300},
            },
        )


class _Resp:
    def __init__(self, code: int, body: Any) -> None:
        self.status_code, self.body = code, body

    def json(self) -> Any:
        return self.body

    def raise_for_status(self) -> None:
        pass


def make(
    tmp: Path, reply: dict[str, Any], live: bool = False, **kw: Any
) -> tuple[AIBot, FakeK, FakeHttp, list[datetime]]:
    k, http, clock = FakeK(), FakeHttp(reply), [NOW]
    kw = {
        "cooldown_from": 0,
        "cooldown_to": 0,
        "predawn_from": 0,
        "predawn_to": 0,
        "scorecard": 0,
        **kw,
    }  # cool-down off unless a test sets it
    bot = AIBot(k, Settings(**kw), Log(tmp), live=live, http=http, now_fn=lambda: clock[0])
    return bot, k, http, clock


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")


def pick_id(label: str, side: str, max_price: int = 90) -> str:
    for b in bets(MARKETS, 73.8, 50, 0.07, max_price=max_price):
        if b.kind == "single" and b.legs[0][3] == label and b.legs[0][1].value == side:
            return b.id
    raise AssertionError("no such bet")


def test_claude_sees_the_picture_and_paper_bet_settles(tmp_path: Path) -> None:
    # Like the user's own Miami trade: near 74, forecast holds 74 -> YES 73 or above.
    bid = pick_id("73 or above", "yes")
    bot, k, http, _ = make(
        tmp_path,
        {
            "expect_f": 74.0,
            "confidence": 85,
            "pick": bid,
            "reasoning": "Holding near 74 and the forecast keeps it there.",
        },
    )
    asyncio.run(bot.step())
    p = http.prompts[0]
    assert (
        "Miami" in p
        and "Last FINAL index: 73.80F" in p
        and "Index, last 3 hours" in p
        and "74F Sunny" in p
        and "73 or above" in p
    )
    o = list(bot.log.rows("open"))
    assert (
        len(o) == 1
        and o[0]["mode"] == "paper"
        and o[0]["legs"][0]["price"] == 66
        and o[0]["legs"][0]["n"] == 50
    )
    assert o[0]["cost_cents"] == 66 * 50 + fee_cents(66, 50)
    asyncio.run(bot.step())
    assert len(http.prompts) == 1  # bet placed: no more asks that hour
    k.results = {f"{EV}-T72.99": "yes"}
    asyncio.run(bot.step())
    st = bot.log.rows("settle")[0]
    assert st["pnl"] == 5000 - o[0]["cost_cents"]
    b = board(bot.log.rows())
    assert (
        b["won"] == 1
        and b["bets"][0]["status"] == "won"
        and "forecast" in b["bets"][0]["reasoning"]
    )


def test_none_means_no_bet_but_decision_logged(tmp_path: Path) -> None:
    bot, _, _, _ = make(
        tmp_path,
        {"expect_f": 73.0, "confidence": 40, "pick": "none", "reasoning": "Too close to call."},
    )
    asyncio.run(bot.step())
    assert (
        bot.log.rows("open") == [] and bot.log.rows("ask")[0]["reasoning"] == "Too close to call."
    )


def test_only_asks_in_the_window(tmp_path: Path) -> None:
    bot, _, http, clock = make(tmp_path, {"pick": "none"})
    clock[0] = NOW - timedelta(minutes=30)  # 50 min before close
    asyncio.run(bot.step())
    assert http.prompts == [] and "watching" in bot.status["cities"]["Miami"]


def test_daily_budget_stops_asking(tmp_path: Path) -> None:
    bot, _, http, _ = make(tmp_path, {"pick": "none"}, budget_cents=1)
    bot.log.write("ask", event="X", cost_cents=5, t=NOW.isoformat())
    asyncio.run(bot.step())
    assert http.prompts == [] and "budget" in bot.status["error"]


def test_live_places_real_orders_at_the_ask(tmp_path: Path) -> None:
    bot, k, _, _ = make(
        tmp_path,
        {
            "expect_f": 74.0,
            "confidence": 85,
            "pick": pick_id("73 or above", "yes"),
            "reasoning": "x",
        },
        live=True,
    )
    asyncio.run(bot.step())
    o = k.orders[0]
    assert (o.ticker, o.side, o.count, o.yes_price) == (f"{EV}-T72.99", Side.YES, 50, 66)
    assert bot.log.rows("open")[0]["mode"] == "live"


def test_paper_never_orders(tmp_path: Path) -> None:
    bot, k, _, _ = make(
        tmp_path,
        {
            "expect_f": 74.0,
            "confidence": 85,
            "pick": pick_id("73 or above", "yes"),
            "reasoning": "x",
        },
    )
    asyncio.run(bot.step())
    assert k.orders == []


def test_live_pair_half_fill_is_recorded_honestly(tmp_path: Path) -> None:
    pair = next(b for b in bets(MARKETS, 73.8, 50, 0.07, max_price=90) if b.kind == "pair")
    bot, k, _, _ = make(
        tmp_path, {"expect_f": 74.0, "confidence": 80, "pick": pair.id, "reasoning": "x"}, live=True
    )
    k.fill = {pair.legs[1][0]: 0}  # second leg doesn't fill
    asyncio.run(bot.step())
    o = bot.log.rows("open")[0]
    assert len(o["legs"]) == 1 and "only part" in o["note"]


def test_dollar_cap(tmp_path: Path) -> None:
    bot, _, _, _ = make(
        tmp_path,
        {
            "expect_f": 74.0,
            "confidence": 85,
            "pick": pick_id("73 or above", "yes"),
            "reasoning": "x",
        },
        dollars=10.0,
    )
    asyncio.run(bot.step())
    o = bot.log.rows("open")[0]
    assert o["cost_cents"] <= 1000 and o["legs"][0]["n"] == 14


def test_restart_remembers(tmp_path: Path) -> None:
    bot, _, _, _ = make(
        tmp_path,
        {
            "expect_f": 74.0,
            "confidence": 85,
            "pick": pick_id("73 or above", "yes"),
            "reasoning": "x",
        },
    )
    asyncio.run(bot.step())
    bot2, _, http2, _ = make(tmp_path, {"pick": "none"})
    asyncio.run(bot2.step())
    assert http2.prompts == [] and len(bot2.open) == 1


def test_settings_from_start_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIBOT_CONTRACTS", "20")
    monkeypatch.setenv("AIBOT_DOLLARS", "150")
    monkeypatch.setenv("AIBOT_MODEL", "claude-sonnet-5-5")
    s = Settings.from_env()
    assert (s.contracts, s.dollars, s.model) == (20, 150.0, "claude-sonnet-5-5")


def test_parse_is_forgiving() -> None:
    d = parse(
        'Sure! {"expect_f": "74.2", "confidence": 120, "pick": "B9", "reasoning": "r"}', {"B1"}
    )
    assert d["pick"] == "none" and d["confidence"] == 100 and d["expect_f"] == 74.2
    with pytest.raises(ValueError):
        parse("no json here", {"B1"})


def test_live_needs_both_switches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from kalshi_bot.aibot import __main__ as m

    monkeypatch.setattr(sys, "argv", ["x", "--live"])
    monkeypatch.setenv("KALSHI_DRY_RUN", "true")
    with pytest.raises(SystemExit):
        m.main()


def test_dashboard(tmp_path: Path) -> None:
    import re

    from kalshi_bot.aibot import web

    bot, _, _, _ = make(
        tmp_path,
        {
            "expect_f": 74.0,
            "confidence": 85,
            "pick": pick_id("73 or above", "yes"),
            "reasoning": "x",
        },
    )
    asyncio.run(bot.step())
    d = web.data(bot)
    assert d["board"]["open"] == 1 and d["status"]["mode"] == "paper"
    json.dumps(d, default=str)
    assert web.to_csv(bot.log.rows()).startswith(b"t,type")
    js = re.search(r"<script>(.*)</script>", web.PAGE, re.S).group(1)  # type: ignore[union-attr]
    (tmp_path / "p.js").write_text(js)


def test_buys_up_the_book_until_all_contracts_fill(tmp_path: Path) -> None:
    # Like NYC today: only 10 at the best price. Now it keeps going up to get all 50.
    bot, k, _, _ = make(
        tmp_path,
        {
            "expect_f": 74.0,
            "confidence": 85,
            "pick": pick_id("73 or above", "yes"),
            "reasoning": "x",
        },
    )
    t = f"{EV}-T72.99"

    async def book(tk: str) -> dict[str, Any]:  # YES for sale: 10 @66, 15 @67, 100 @68
        return {"yes": [[60, 100]], "no": [[34, 10], [33, 15], [32, 100]]} if tk == t else {}

    k.get_orderbook = book  # type: ignore[method-assign]
    asyncio.run(bot.step())
    o = bot.log.rows("open")[0]
    leg = o["legs"][0]
    want = 66 * 10 + fee_cents(66, 10) + 67 * 15 + fee_cents(67, 15) + 68 * 25 + fee_cents(68, 25)
    assert leg["n"] == 50 and leg["top"] == 68 and o["cost_cents"] == want


def test_live_order_goes_at_highest_price_needed(tmp_path: Path) -> None:
    bot, k, _, _ = make(
        tmp_path,
        {
            "expect_f": 74.0,
            "confidence": 85,
            "pick": pick_id("73 or above", "yes"),
            "reasoning": "x",
        },
        live=True,
    )

    async def book(tk: str) -> dict[str, Any]:
        return {"yes": [[60, 100]], "no": [[34, 10], [33, 15], [32, 100]]}

    k.get_orderbook = book  # type: ignore[method-assign]
    asyncio.run(bot.step())
    o = k.orders[0]
    assert (o.count, o.yes_price, o.time_in_force.value) == (50, 68, "immediate_or_cancel")


def test_max_price_and_thin_book(tmp_path: Path) -> None:
    bot, k, _, _ = make(
        tmp_path,
        {
            "expect_f": 74.0,
            "confidence": 85,
            "pick": pick_id("73 or above", "yes", 67),
            "reasoning": "x",
        },
        max_price=67,
    )

    async def book(tk: str) -> dict[str, Any]:
        return {"yes": [[60, 100]], "no": [[34, 10], [33, 15], [32, 100]]}

    k.get_orderbook = book  # type: ignore[method-assign]
    asyncio.run(bot.step())
    assert bot.log.rows("open")[0]["legs"][0]["n"] == 25  # stops at 67c: only 25 for sale


def nudge(k: Any) -> None:
    """Move every price 1c, as a live market would between asks."""
    k.ms = [m.model_copy(update={"yes_ask": min((m.yes_ask or 0) + 1, 98)}) for m in k.ms]


def test_after_no_bet_asks_again_every_5_min_till_close(tmp_path: Path) -> None:
    bot, k, http, clock = make(
        tmp_path, {"expect_f": 73.0, "confidence": 40, "pick": "none", "reasoning": "close call"}
    )
    clock[0] = CLOSE - timedelta(minutes=26)
    asyncio.run(bot.step())
    assert http.prompts == []  # 26 min left: only watching
    for left, asks in [(25, 1), (23, 1), (20, 2), (17, 2), (15, 3), (10, 4), (5, 5), (0.5, 5)]:
        clock[0] = CLOSE - timedelta(minutes=left)
        nudge(k)
        asyncio.run(bot.step())
        assert len(http.prompts) == asks, left
    assert bot.log.rows("open") == []


def test_no_bet_then_bet_then_stops(tmp_path: Path) -> None:
    bot, k, http, clock = make(tmp_path, {"pick": "none", "reasoning": "wait"})
    asyncio.run(bot.step())
    http.reply = {"expect_f": 74.0, "confidence": 85, "pick": pick_id("73 or above", "yes"),
                  "reasoning": "now it's clear"}  # fmt: skip
    clock[0] = NOW + timedelta(minutes=5)
    nudge(k)
    asyncio.run(bot.step())
    assert len(bot.log.rows("open")) == 1
    clock[0] = NOW + timedelta(minutes=10)
    asyncio.run(bot.step())
    assert len(http.prompts) == 2 and "holding" in bot.status["cities"]["Miami"]


def test_restart_keeps_the_5_min_wait(tmp_path: Path) -> None:
    bot, _, _, _ = make(tmp_path, {"pick": "none", "reasoning": "wait"})
    asyncio.run(bot.step())
    bot2, _, http2, clock2 = make(tmp_path, {"pick": "none", "reasoning": "wait"})
    clock2[0] = NOW + timedelta(minutes=2)
    asyncio.run(bot2.step())
    assert http2.prompts == []


def test_long_shot_claude_expects_to_lose_is_not_placed(tmp_path: Path) -> None:
    # Like NYC tonight: Claude picked a cheap NO it rated 33% to win.
    bot, k, _, _ = make(
        tmp_path,
        {"expect_f": 74.0, "confidence": 33, "pick": pick_id("74 or above", "yes"),
         "reasoning": "cheap shot, will probably lose"},
        live=True,
    )  # fmt: skip
    asyncio.run(bot.step())
    assert k.orders == [] and bot.log.rows("open") == []
    a = bot.log.rows("ask")[0]
    assert "33% to win" in a["blocked"] and a["pick"].startswith("none")


def test_confident_pick_is_placed_and_setting_works(tmp_path: Path) -> None:
    reply = {
        "expect_f": 74.0,
        "confidence": 80,
        "pick": pick_id("73 or above", "yes"),
        "reasoning": "x",
    }
    bot, _, _, _ = make(tmp_path, reply)
    asyncio.run(bot.step())
    assert len(bot.log.rows("open")) == 1
    bot2, _, _, _ = make(tmp_path / "b", reply, min_confidence=85)
    asyncio.run(bot2.step())
    assert bot2.log.rows("open") == []


def test_instructions_say_predict_the_winner() -> None:
    from kalshi_bot.aibot.core import SYSTEM

    assert "PREDICT THE WINNER" in SYSTEM and "Price does not matter" in SYSTEM


def _detailed(now: datetime) -> dict[str, Any]:
    """Final minutes: KMIA runs 0.5 warm, KFLL 0.5 cool vs the index. Last 5 min incomplete."""
    pts = []
    for m in range(30, 5, -1):
        t = int((now - timedelta(minutes=m)).timestamp() * 1000)
        pts.append({"t": t, "v": 73.8, "status": "normal", "stations": [
            {"station_id": "KFLL", "code": "ok", "temp_f": 73.3},
            {"station_id": "KMIA", "code": "ok", "temp_f": 74.3}]})  # fmt: skip
    for m in range(5, 0, -1):
        t = int((now - timedelta(minutes=m)).timestamp() * 1000)
        st = [{"station_id": "KMIA", "code": "pending", "temp_f": 73.2 - (5 - m) * 0.2}]
        if m > 1:  # newest minute: KFLL hasn't reported yet
            st.append({"station_id": "KFLL", "code": "pending", "temp_f": 72.2 - (5 - m) * 0.2})
        else:
            st.append({"station_id": "KFLL", "code": "missing"})
        pts.append({"t": t, "status": "incomplete", "stations": st})
    return {"timeseries": pts}


def test_live_minutes_estimate_from_raw_station_readings() -> None:
    from kalshi_bot.aibot.core import live_minutes

    live = live_minutes(_detailed(NOW)["timeseries"])
    assert len(live) == 5
    assert live[0].est_f == 72.7  # (73.2-0.5 + 72.2+0.5)/2
    assert live[-1].est_f == 71.9 and live[-1].stations == {"KMIA": 72.4} and live[-1].expected == 2


def test_claude_gets_the_live_temperature(tmp_path: Path) -> None:
    bot, k, http, _ = make(tmp_path, {"pick": "none", "reasoning": "x"})
    calls: list[Any] = []

    async def req(method: str, path: str, params: Any = None) -> Any:
        calls.append((path, params))
        return _detailed(NOW)

    k._request = req  # type: ignore[attr-defined]
    asyncio.run(bot.step())
    p = http.prompts[0]
    assert calls == [("/live_data/weather/miami", {"last_sec": 1800, "detailed": "true"})]
    assert "LIVE temperature" in p and "about 71.9F at 3:24 PM" in p and "1 of 2 stations" in p
    assert "Last FINAL index: 73.80F" in p
    a = bot.log.rows("ask")[0]
    assert a["live_f"] == 71.9 and a["index_f"] == 73.8


def test_live_feed_down_still_works(tmp_path: Path) -> None:
    bot, k, http, _ = make(tmp_path, {"pick": "none", "reasoning": "x"})

    async def req(method: str, path: str, params: Any = None) -> Any:
        raise RuntimeError("boom")

    k._request = req  # type: ignore[attr-defined]
    asyncio.run(bot.step())
    assert "no live readings came through" in http.prompts[0]


def test_live_minute_with_too_few_stations_is_ignored() -> None:
    # Like Chicago tonight: "39.8 from 1 of 1 stations" when the index uses 5.
    from kalshi_bot.aibot.core import live_minutes

    t0 = int(NOW.timestamp() * 1000)
    ids = ["KARR", "KDPA", "KMDW", "KORD", "KPWK"]
    final = {
        "t": t0 - 600_000,
        "v": 38.0,
        "status": "normal",
        "contributors": 5,
        "stations": [{"station_id": s, "code": "ok", "temp_f": 38.0} for s in ids],
    }
    thin = {
        "t": t0 - 60_000,
        "status": "incomplete",
        "stations": [{"station_id": "KDPA", "code": "pending", "temp_f": 37.4}],
    }
    sts = [{"station_id": s, "code": "pending", "temp_f": 37.4} for s in ids[:3]]
    full = {"t": t0, "status": "incomplete", "stations": sts}
    live = live_minutes([final, thin, full])
    assert [m.t for m in live] == [datetime.fromtimestamp(t0 / 1000, tz=UTC)]
    assert live[0].expected == 5 and len(live[0].stations) == 3


def test_nothing_above_90c_is_offered_or_bought(tmp_path: Path) -> None:
    offered = bets(MARKETS, 73.8, 50, 0.07, max_price=90)
    assert offered and all(p <= 90 for b in offered for _, _, p, _ in b.legs)
    assert any(p > 90 for b in bets(MARKETS, 73.8, 50, 0.07) for _, _, p, _ in b.legs)
    bot, _, http, _ = make(tmp_path, {"pick": "none", "reasoning": "x"})
    asyncio.run(bot.step())
    assert "@97c" not in http.prompts[0] and "@66c" in http.prompts[0]


async def _deep_book(tk: str) -> dict[str, Any]:  # YES for sale: 10 @66, 15 @67, 100 @72
    return {"yes": [[60, 100]], "no": [[34, 10], [33, 15], [28, 100]]}


def test_wont_chase_more_than_2c_above_claudes_price(tmp_path: Path) -> None:
    # Like Miami 4 AM: Claude judged 72c, bot paid 81.5c. Now it stops at 66+2 = 68c.
    reply = {"expect_f": 74.0, "confidence": 85, "pick": pick_id("73 or above", "yes"),
             "reasoning": "x"}  # fmt: skip
    bot, k, _, _ = make(tmp_path, reply)
    k.get_orderbook = _deep_book  # type: ignore[method-assign]
    asyncio.run(bot.step())
    leg = bot.log.rows("open")[0]["legs"][0]
    assert leg["n"] == 25 and leg["top"] == 67


def test_half_size_when_claude_says_its_on_the_line(tmp_path: Path) -> None:
    reply = {"expect_f": 74.0, "confidence": 70, "pick": pick_id("73 or above", "yes"),
             "size": "half", "reasoning": "one station tick flips it"}  # fmt: skip
    bot, _, _, _ = make(tmp_path, reply, skip_half=0)
    asyncio.run(bot.step())
    o = bot.log.rows("open")[0]
    assert o["legs"][0]["n"] == 25 and o["size"] == "half"
    assert bot.log.rows("ask")[0]["size"] == "half"


def test_defaults_75c_cap_and_full_size() -> None:
    from kalshi_bot.aibot.core import SYSTEM

    s = Settings()
    assert (s.max_price, s.max_slip, s.contracts) == (75, 2, 50)
    assert parse('{"pick": "B1", "size": "HALF"}', {"B1"})["size"] == "half"
    assert parse('{"pick": "B1"}', {"B1"})["size"] == "full"
    assert '"size"' in SYSTEM


def test_unreadable_reply_is_skipped_counted_and_not_reasked(tmp_path: Path) -> None:
    bot, _, http, clock = make(tmp_path, {})
    real_post = http.post

    async def post(*a: Any, **k: Any) -> Any:  # Claude rambles with no JSON
        r = await real_post(*a, **k)
        r.body["content"] = [{"type": "text", "text": "Let me think about the stations..."}]
        return r

    http.post = post  # type: ignore[method-assign]
    asyncio.run(bot.step())
    a = bot.log.rows("ask")
    assert len(a) == 1 and a[0]["pick"] == "none" and a[0]["cost_cents"] > 0
    assert "couldn't read" in a[0]["reasoning"] and bot.log.rows("open") == []
    clock[0] = NOW + timedelta(minutes=1)
    asyncio.run(bot.step())
    assert len(http.prompts) == 1  # waits the usual 5 min, no 30-second loop


def test_no_daily_claude_limit_by_default(tmp_path: Path) -> None:
    assert Settings().budget_cents == 0
    bot, _, http, _ = make(tmp_path, {"pick": "none", "reasoning": "x"})
    bot.log.write("ask", event="X", cost_cents=100000, t=NOW.isoformat())
    asyncio.run(bot.step())
    assert len(http.prompts) == 1


def test_sits_out_half_calls_by_default(tmp_path: Path) -> None:
    reply = {"expect_f": 74.0, "confidence": 80, "pick": pick_id("73 or above", "yes"),
             "size": "half", "reasoning": "one station tick flips it"}  # fmt: skip
    bot, _, _, _ = make(tmp_path, reply)
    asyncio.run(bot.step())
    assert bot.log.rows("open") == []
    assert "close call" in bot.log.rows("ask")[0]["blocked"]


def test_only_bets_when_confidence_beats_the_price(tmp_path: Path) -> None:
    # 73 or above YES costs 66c + fee (~67.6c a contract)
    reply = {"expect_f": 74.0, "confidence": 67, "pick": pick_id("73 or above", "yes"),
             "size": "full", "reasoning": "x"}  # fmt: skip
    bot, _, _, _ = make(tmp_path, reply)
    asyncio.run(bot.step())
    assert bot.log.rows("open") == []
    assert "not worth the price" in bot.log.rows("ask")[0]["blocked"]
    bot2, _, _, _ = make(tmp_path / "b", {**reply, "confidence": 70})
    asyncio.run(bot2.step())
    assert len(bot2.log.rows("open")) == 1
    bot3, _, _, _ = make(tmp_path / "c", reply, beat_price=0)
    asyncio.run(bot3.step())
    assert len(bot3.log.rows("open")) == 1


def test_cities_setting_leaves_nyc_out_by_default(tmp_path: Path) -> None:
    assert Settings().cities == "LA,Chicago,Miami"

    def series_checked(bot: AIBot, k: Any) -> list[str]:
        seen: list[str] = []
        real = k.get_all_markets

        async def spy(**p: Any) -> Any:
            seen.append(p.get("series_ticker", ""))
            return await real(**p)

        k.get_all_markets = spy
        asyncio.run(bot.step())
        return seen

    bot, k, _, _ = make(tmp_path, {})
    seen = series_checked(bot, k)
    assert "KXTEMPNYCHS" not in seen and {"KXTEMPMIAH", "KXTEMPLAXHS", "KXTEMPCHIHS"} <= set(seen)
    bot2, k2, _, _ = make(tmp_path / "b", {}, cities="nyc, Miami")
    assert set(series_checked(bot2, k2)) == {"KXTEMPNYCHS", "KXTEMPMIAH"}


def test_evening_cooldown_only_offers_no_bets(tmp_path: Path) -> None:
    reply = {"expect_f": 74.0, "confidence": 80, "pick": pick_id("73 or above", "yes"),
             "size": "full", "reasoning": "x"}  # fmt: skip
    assert (Settings().cooldown_from, Settings().cooldown_to) == (15, 24)
    # whole day counted as cool-down: the YES side isn't offered, so nothing is bought
    bot, _, _, _ = make(tmp_path, reply, cooldown_from=0, cooldown_to=24)
    asyncio.run(bot.step())
    assert bot.log.rows("open") == []
    asks = bot.log.rows("ask")
    assert not asks or all("yes" not in a["choices"].lower() for a in asks if "choices" in a)
    # outside the cool-down the same YES bet goes through
    bot2, _, _, _ = make(tmp_path / "b", reply, cooldown_from=0, cooldown_to=0)
    asyncio.run(bot2.step())
    assert len(bot2.log.rows("open")) == 1


def test_no_yes_bets_before_sunrise(tmp_path: Path) -> None:
    assert (Settings().predawn_from, Settings().predawn_to) == (4, 6)
    reply = {"expect_f": 74.0, "confidence": 80, "pick": pick_id("73 or above", "yes"),
             "size": "full", "reasoning": "x"}  # fmt: skip
    bot, _, _, _ = make(tmp_path, reply, predawn_from=0, predawn_to=24)
    asyncio.run(bot.step())
    assert bot.log.rows("open") == []


def test_does_not_re_ask_when_nothing_changed(tmp_path: Path) -> None:
    bot, k, http, clock = make(tmp_path, {"pick": "none", "reasoning": "flat"})
    asyncio.run(bot.step())
    clock[0] = NOW + timedelta(minutes=5)
    asyncio.run(bot.step())  # same stations, same prices: no new ask
    assert len(http.prompts) == 1
    assert "nothing changed" in bot.status["cities"]["Miami"]
    nudge(k)  # a price moved
    asyncio.run(bot.step())
    assert len(http.prompts) == 2


def test_instructions_warn_about_big_gaps_with_the_market() -> None:
    from kalshi_bot.aibot.core import SYSTEM

    assert "the price is information" in SYSTEM and "9 of 23" in SYSTEM


def test_flat_market_still_gets_one_late_look(tmp_path: Path) -> None:
    bot, _, http, clock = make(tmp_path, {"pick": "none", "reasoning": "flat"})
    for left in (25, 20, 15):
        clock[0] = CLOSE - timedelta(minutes=left)
        asyncio.run(bot.step())
    assert len(http.prompts) == 1  # nothing changed: 20 and 15 min asks skipped
    clock[0] = CLOSE - timedelta(minutes=10)
    asyncio.run(bot.step())
    assert len(http.prompts) == 2  # one late look at <= 13 min
    clock[0] = CLOSE - timedelta(minutes=5)
    asyncio.run(bot.step())
    assert len(http.prompts) == 2  # still flat after that: no more


def test_runs_shows_flip_flopping_stations() -> None:
    from kalshi_bot.aibot.core import runs

    assert runs([60.8, 60.8, 59.0, 60.8, 60.8, 60.8]) == "60.8x2 59.0 60.8x3"


def test_claude_gets_each_station_history_and_weather_service_reading(tmp_path: Path) -> None:
    bot, k, http, _ = make(tmp_path, {"pick": "none", "reasoning": "x"})

    async def req(method: str, path: str, params: Any = None) -> Any:
        return _detailed(NOW)

    k._request = req  # type: ignore[attr-defined]
    asyncio.run(bot.step())
    p = http.prompts[0]
    assert "Each station, last 15 min" in p and "KMIA 74.3x10" in p
    assert "Weather service latest report per station" in p
    assert "KMIA 22.4C (72.3F) at 3:18 PM" in p and "KFLL 22.6C" in p
    assert "fragile stations" in SYSTEM_TEXT()


def SYSTEM_TEXT() -> str:
    from kalshi_bot.aibot.core import SYSTEM

    return SYSTEM


def _choices() -> list[Any]:
    return [b for b in bets(MARKETS, 73.8, 50, 0.07, max_price=75) if b.kind == "single"]


def test_scorecard_judges_by_real_hit_rate_and_learns(tmp_path: Path) -> None:
    from kalshi_bot.aibot.core import Scorecard

    assert Settings().scorecard == 1 and Settings().score_margin == 5
    # 73 or above YES costs ~67.6c. Claude says 85%, but its 80%+ calls have won 15 of 27 (56%)
    reply = {"expect_f": 74.0, "confidence": 85, "pick": pick_id("73 or above", "yes"),
             "size": "full", "reasoning": "x"}  # fmt: skip
    bot, k, _, clock = make(tmp_path, reply, scorecard=1)
    asyncio.run(bot.step())
    assert bot.log.rows("open") == []
    ask = bot.log.rows("ask")[0]
    assert "80%+ calls have really won 56% (15 of 27)" in ask["blocked"]
    assert ask["real_pct"] == 55.6
    # the pick is still scored once the market settles: it won, so 80%+ goes to 16 of 28
    tk = next(iter(bot.score.pending.values()))["ticker"]
    k.results[tk] = "yes"
    clock[0] = CLOSE + timedelta(minutes=10)
    asyncio.run(bot.step())
    again = Scorecard(bot.log.file.parent)
    assert again.counts[3] == [16, 28] and not again.pending
    assert "80+%: won 57% of 28" in bot.status["scorecard"]


def test_scorecard_lets_a_cheap_side_through_that_the_60_floor_blocked(tmp_path: Path) -> None:
    # under-60 calls have really won 55% (27 of 49): a side costing well under 50c passes
    cheap = next(b for b in _choices() if b.cost < 45)
    reply = {"expect_f": 74.0, "confidence": 55, "pick": cheap.id, "size": "full",
             "reasoning": "x"}  # fmt: skip
    bot, _, _, _ = make(tmp_path, reply, scorecard=1)
    asyncio.run(bot.step())
    assert len(bot.log.rows("open")) == 1
    bot2, _, _, _ = make(tmp_path / "b", reply, scorecard=0)
    asyncio.run(bot2.step())
    assert bot2.log.rows("open") == []  # old way: under 60% is blocked


def test_scorecard_never_bets_a_side_claude_expects_to_lose(tmp_path: Path) -> None:
    assert Settings().score_floor == 50
    cheap = next(b for b in _choices() if b.cost < 45)
    reply = {"expect_f": 74.0, "confidence": 27, "pick": cheap.id, "size": "full",
             "reasoning": "x"}  # fmt: skip
    bot, _, _, _ = make(tmp_path, reply, scorecard=1)
    asyncio.run(bot.step())
    assert bot.log.rows("open") == []
    assert "expects this side to lose" in bot.log.rows("ask")[0]["blocked"]
    bot2, _, _, _ = make(tmp_path / "b", {**reply, "confidence": 55}, scorecard=1)
    asyncio.run(bot2.step())
    assert len(bot2.log.rows("open")) == 1  # 55% on a cheap side still goes through
