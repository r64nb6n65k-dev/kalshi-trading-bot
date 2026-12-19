"""Reading the chart (chart.py) and how it filters the setups."""

from __future__ import annotations

import asyncio
import math
from datetime import UTC, datetime, timedelta

from kalshi_bot.exchange.models import Side
from kalshi_bot.strategies.base import UnderlyingTick
from kalshi_bot.weather.chart import Bar, ChartHistory, backfill_coinbase, read, vwap
from kalshi_bot.weather.settings import WeatherSettings
from kalshi_bot.weather.setups import decide_setups
from tests.unit.test_fifteen import CLOSE, OPEN, at, mkt
from tests.unit.test_setups import plan

WS = WeatherSettings(momo=True, scalp=True, pullback_max_entry_seconds=900, pullback_markets=[],
                     underdog=False, bail_confirm_seconds=0)  # trend dip on any coin, any time
DAY = 29_000_000 - 29_000_000 % 1440  # a UTC midnight, in unix minutes


def wiggle(i: int) -> float:
    return 20 * math.sin(i * 1.3)


def bars(prices: list[float], start: int = DAY) -> list[Bar]:
    out = []
    for i, p in enumerate(prices):
        prev = prices[i - 1] if i else p
        out.append(Bar(start + i, prev, max(p, prev) + 3, min(p, prev) - 3, p, 10.0))
    return out


def test_moods() -> None:
    flat = [44_000 + wiggle(i) for i in range(90)]
    assert read(bars(flat), DAY + 89).mood == "chop"
    climb = [44_000 + wiggle(i) + (15 * (i - 50) if i > 50 else 0) for i in range(90)]
    r = read(bars(climb), DAY + 89)
    assert r.mood == "up" and r.trend is not None and r.trend > 1 and r.price > (r.vwap or 0)
    fall = [44_000 + wiggle(i) - (15 * (i - 50) if i > 50 else 0) for i in range(90)]
    assert read(bars(fall), DAY + 89).mood == "down"
    spike = flat[:-1] + [flat[-1] + 400]
    assert read(bars(spike), DAY + 89).mood == "danger"
    assert read(bars(flat[:5]), DAY + 4).why == "not enough chart history yet"


def test_wick_against_the_trend_is_danger() -> None:
    climb = [44_000 + wiggle(i) + (15 * (i - 50) if i > 50 else 0) for i in range(90)]
    b = bars(climb)
    # In the current 15-minute candle price shot up 800 then came most of the way back.
    start = (DAY + 89) - (DAY + 89) % 15
    for x in b:
        if x.minute == start + 2:
            x.h = x.c + 800
    r = read(b, DAY + 89)
    assert r.mood == "danger" and "wick" in r.why


def test_vwap_resets_at_midnight() -> None:
    old = bars([50_000.0] * 30, DAY - 30)
    new = bars([44_000.0] * 30, DAY)
    vw, band = vwap(old + new, DAY + 29)
    assert vw is not None and abs(vw - 44_000) < 5 and band is not None


def test_history_from_ticks_and_backfill(tmp_path) -> None:  # noqa: ANN001
    h = ChartHistory(tmp_path / "c.json")
    t0 = datetime(2026, 12, 17, 1, 0, tzinfo=UTC)
    ticks = [UnderlyingTick(44_000 + i, 0.5, t0 + timedelta(seconds=20 * i), "cb") for i in range(6)]
    h.add_ticks("BTC", ticks)
    h.add_ticks("BTC", ticks)  # the same snapshot again is not counted twice
    b = list(h.bars["BTC"])
    assert [x.minute for x in b] == [int(t0.timestamp() // 60), int(t0.timestamp() // 60) + 1]
    assert b[0].o == 44_000 and b[0].c == 44_002 and b[0].v == 1.5
    m0 = int(t0.timestamp() // 60)
    assert h.merge("BTC", [[m0 - 2, 1, 2, 0.5, 1.5, 3], [m0, 9, 9, 9, 9, 9]]) == 1
    assert [x.minute for x in h.bars["BTC"]][:2] == [m0 - 2, m0]
    assert h.bars["BTC"][1].o == 44_000  # live candle kept
    h.save(t0 + timedelta(minutes=10), every_minutes=0)
    assert len(ChartHistory(tmp_path / "c.json").bars["BTC"]) == 3


def test_backfill_parses_coinbase_and_survives_errors() -> None:
    now = datetime(2026, 12, 17, 1, 0, 30, tzinfo=UTC)

    class Resp:
        def __init__(self, data):  # noqa: ANN001
            self.data = data

        def json(self):  # noqa: ANN201
            return self.data

    class Client:
        async def get(self, url, params=None, timeout=None):  # noqa: ANN001, ANN201
            end = datetime.fromisoformat(params["end"]).timestamp()
            return Resp([[end - 60 * k, 1.0, 3.0, 2.0, 2.5, 4.0] for k in range(0, 300)])

    class Broken:
        async def get(self, *a, **k):  # noqa: ANN002, ANN003, ANN201
            raise OSError("no network")

    rows = asyncio.run(backfill_coinbase(Client(), "BTC", now, minutes=600))
    assert len(rows) >= 590 and rows[0][0] < rows[-1][0]
    assert rows[-1][0] < int(now.timestamp() // 60)  # unfinished candle left out
    assert rows[0][1:] == [2.0, 3.0, 1.0, 2.5, 4.0]  # o, h, l, c, v
    assert asyncio.run(backfill_coinbase(Broken(), "BTC", now)) == []
    assert asyncio.run(backfill_coinbase(Client(), "ZEC", now)) == []


CHOP = [(600 - 5 * i, mid) for i, mid in enumerate([50, 70, 50, 72, 48, 70, 45])]


def chart(mood: str, trend: float, why: str = "", spike: float = 0.0) -> dict:
    return {"mood": mood, "trend": trend, "why": why or mood, "spike": spike}


def test_scalp_never_bets_against_the_trend() -> None:
    p = plan()
    p.kal_hist = list(CHOP)
    p.chart = chart("chop", 0.7)  # climbing a bit; the cheap side is NO (down)
    assert decide_setups(p, mkt(70, 72), at(5.5), WS) is None
    assert "against the trend" in p.note
    p.chart = chart("chop", 0.3)
    buy = decide_setups(p, mkt(70, 72), at(5.5), WS)
    assert buy is not None and buy.leg == "scalp" and "trend +0.3" in buy.reason
    p = plan()
    p.kal_hist = list(CHOP)
    p.chart = chart("chop", -0.7)  # falling: buying NO (down) is with it
    assert decide_setups(p, mkt(70, 72), at(5.5), WS) is not None
    p.chart = chart("danger", 0.0, "sudden spike", spike=5.0)
    assert decide_setups(p, mkt(70, 72), at(5.5), WS) is None and "spiking" in p.note
    off = WS.model_copy(update={"chart": False})
    p.chart = chart("chop", 3.0)
    assert decide_setups(p, mkt(70, 72), at(5.5), off) is not None


def test_trend_dip_entry_and_exits() -> None:
    p = plan()
    p.chart = chart("up", 1.4, "above VWAP and climbing")
    buy = decide_setups(p, mkt(60, 62), at(5.5), WS)  # YES ask 62
    assert buy is not None and buy.leg == "pullback" and buy.side is Side.YES
    assert buy.price == 62 and buy.count == 50_000 // 62
    assert decide_setups(p, mkt(84, 86), at(5.5), WS) is None  # 86c: too high to dip-buy
    q = plan()
    q.chart = chart("down", -1.4)
    sell_side = decide_setups(q, mkt(30, 35), at(5.5), WS)  # NO ask 70
    assert sell_side is not None and sell_side.side is Side.NO and sell_side.price == 70
    # Holding YES from 62: +10 takes it, -30 bails, trend turning gets out.
    p.leg, p.side, p.entry, p.bought, p.count = "pullback", Side.YES, 62, 806, 806
    assert decide_setups(p, mkt(66, 68), at(6), WS) is None
    tp = decide_setups(p, mkt(72, 74), at(6), WS)
    assert tp is not None and not tp.buy and tp.price == 72
    assert decide_setups(p, mkt(42, 44), at(6), WS) is None  # -20c: holds (bail is 30c)
    bail = decide_setups(p, mkt(32, 34), at(6), WS)
    assert bail is not None and "bail" in bail.reason
    p.chart = chart("chop", -0.2)
    out = decide_setups(p, mkt(64, 66), at(6), WS)
    assert out is not None and "trend turned" in out.reason
    end = decide_setups(p, mkt(64, 66), CLOSE - timedelta(seconds=10), WS)
    assert end is not None and not end.buy


def test_wick_blocks_new_trades_and_momentum_respects_the_trend() -> None:
    p = plan()
    p.kal_hist = list(CHOP)
    p.chart = chart("danger", 1.2, "long wick on top: sellers pushing back")
    assert decide_setups(p, mkt(70, 72), at(5.5), WS) is None and "wick" in p.note
    # Momentum running DOWN (NO side) while the 30-minute trend is strongly up: skipped.
    p = plan()
    p.chart = chart("up", 1.5)
    p.momo = {"dir": -1, "moves": 3.0, "move30": -1.0, "move60": -3.0, "same_way": 0.8,
              "volume_x": 2.0}  # fmt: skip
    p.sep_now = (1.2, -0.1, "no")
    assert decide_setups(p, mkt(10, 12), at(5.5), WS) is None  # NO ask 90
    assert "against the trend" in p.note
    p.chart = chart("chop", 0.4)
    buy = decide_setups(p, mkt(10, 12), at(5.5), WS)
    assert buy is not None and buy.leg == "momo" and buy.side is Side.NO


def test_one_trend_dip_per_market() -> None:
    p = plan()
    p.chart = chart("up", 1.4, "above VWAP and climbing")
    assert decide_setups(p, mkt(60, 62), at(5.5), WS) is not None
    p.pullbacks = 1  # already took this market's trend dip
    assert decide_setups(p, mkt(60, 62), at(6.5), WS) is None
    more = WS.model_copy(update={"pullback_max_per_market": 2})
    assert decide_setups(p, mkt(60, 62), at(6.5), more) is not None


def test_trend_dip_needs_a_strong_trend() -> None:
    p = plan()
    p.chart = chart("up", 1.2, "above VWAP and climbing")
    assert decide_setups(p, mkt(60, 62), at(5.5), WS) is None  # 1.2: too weak
    p.chart = chart("up", 1.3, "above VWAP and climbing")
    assert decide_setups(p, mkt(60, 62), at(5.5), WS) is not None


def test_trend_dip_only_in_the_first_two_minutes() -> None:
    first = WeatherSettings(pullback_markets=[], underdog=False)  # default: 120 s
    p = plan()
    p.chart = chart("up", 1.5, "above VWAP and climbing")
    assert decide_setups(p, mkt(60, 62), OPEN + timedelta(seconds=90), first) is not None
    assert decide_setups(p, mkt(60, 62), OPEN + timedelta(seconds=150), first) is None


def test_skip_reasons_say_which_rule_held_the_bot_back() -> None:
    p = plan()
    p.chart = chart("up", 1.1, "above VWAP and climbing")
    assert decide_setups(p, mkt(60, 62), at(1), WeatherSettings(pullback_markets=[], underdog=False)) is None
    assert p.skip == "trend only 1.1 (needs 1.3)" and p.skip_ask == 62
    p = plan()
    p.chart = chart("up", 1.6, "above VWAP and climbing")
    assert decide_setups(p, mkt(60, 62), at(5), WeatherSettings(pullback_markets=[], underdog=False)) is None
    assert p.skip is not None and "min into the market" in p.skip
    p = plan()
    p.chart = chart("up", 1.6, "above VWAP and climbing")
    p.pullbacks = 1
    assert decide_setups(p, mkt(60, 62), OPEN + timedelta(seconds=30), WeatherSettings(pullback_markets=[], underdog=False)) is None
    assert p.skip == "already took this market's dip"
    p = plan()
    p.chart = chart("up", 1.6, "above VWAP and climbing")
    assert decide_setups(p, mkt(84, 86), at(1), WeatherSettings(pullback_markets=[], underdog=False)) is None
    assert p.skip is None  # no dip on screen: nothing to explain


ETH = "KXETH15M-26DEC161015-15"


def test_coins_trend_dip_on_both_underdog_on_bitcoin() -> None:
    d = WeatherSettings()
    assert d.underdog_markets == ["BTC"] and d.pullback_markets == ["BTC", "ETH"]
    for ticker in (plan().ticker, ETH):
        p = plan()
        p.ticker = ticker
        p.chart = chart("up", 1.6, "above VWAP and climbing")
        buy = decide_setups(p, mkt(60, 62), OPEN + timedelta(seconds=30), d)
        assert buy is not None and buy.leg == "pullback"
    eth = plan()
    eth.ticker = ETH
    eth.chart = chart("down", -1.6, "below VWAP and falling")
    assert decide_setups(eth, mkt(65, 66), at(6), d) is None  # no underdog on Ethereum


def test_underdog_buys_the_cheap_trend_side_and_exits() -> None:
    d = WeatherSettings(bail_confirm_seconds=0)
    p = plan()  # Bitcoin
    p.chart = chart("down", -1.6, "below VWAP and falling")
    # Coin just above the line: Up 66c, Down 35c. Trend is down -> buy Down at 35c.
    buy = decide_setups(p, mkt(65, 66), at(6), d)
    assert buy is not None and buy.leg == "underdog" and buy.side is Side.NO and buy.price == 35
    assert buy.count == 10_000 // 35 and "trend underdog" in buy.reason
    assert decide_setups(plan(), mkt(65, 66), CLOSE - timedelta(seconds=150), d) is None  # < 3 min
    weak = plan()
    weak.chart = chart("down", -1.2)
    assert decide_setups(weak, mkt(65, 66), at(6), d) is None  # trend too weak
    p.leg, p.side, p.entry, p.count, p.bought, p.underdogs = "underdog", Side.NO, 35, 285, 285, 1
    assert decide_setups(p, mkt(60, 62), at(7), d) is None  # Down bid 38: hold
    take = decide_setups(p, mkt(52, 54), at(7), d)  # Down bid 46: +11
    assert take is not None and not take.buy and "took" in take.reason
    bail = decide_setups(p, mkt(84, 86), at(7), d)  # Down bid 14: -21
    assert bail is not None and "bail" in bail.reason
    p.count = 0
    assert decide_setups(p, mkt(65, 66), at(8), d) is None  # one per market


def test_bail_waits_for_the_drop_to_hold() -> None:
    d = WeatherSettings(pullback_markets=[])
    p = plan()
    p.chart = chart("up", 1.6, "above VWAP and climbing")
    p.leg, p.side, p.entry, p.count, p.bought = "pullback", Side.YES, 59, 81, 81
    t0 = at(2)
    assert decide_setups(p, mkt(28, 29), t0, d) is None  # 28c: start the 5 s check
    assert "confirming" in p.note
    assert decide_setups(p, mkt(35, 36), t0 + timedelta(seconds=4), d) is None  # bounced
    assert p.bail_since is None
    assert decide_setups(p, mkt(28, 29), t0 + timedelta(seconds=8), d) is None
    out = decide_setups(p, mkt(28, 29), t0 + timedelta(seconds=14), d)  # held 6 s: bail
    assert out is not None and "bail" in out.reason
    q = plan()
    q.chart = chart("up", 1.6)
    q.leg, q.side, q.entry, q.count, q.bought = "pullback", Side.YES, 59, 81, 81
    hard = decide_setups(q, mkt(13, 14), t0, d)  # 46c below: no waiting
    assert hard is not None and "bail" in hard.reason
