"""The owner's two setups: chop scalp and momentum ride."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

from kalshi_bot.exchange.models import Side
from kalshi_bot.strategies.base import UnderlyingTick
from kalshi_bot.weather.fifteen import Plan
from kalshi_bot.weather.settings import WeatherSettings
from kalshi_bot.weather.setups import decide_setups, momentum, zigzag_legs
from tests.unit.test_fifteen import CLOSE, OPEN, TICKER, _eng15, at, mkt

WS = WeatherSettings(momo=True, scalp=True)  # momentum is off by default; its tests switch it on


def plan() -> Plan:
    p = Plan(TICKER, OPEN, CLOSE, "BTC")
    p.kind = "greater"
    return p


def test_defaults_are_the_owner_numbers() -> None:
    d = WeatherSettings()
    assert not d.scalp and not d.momo and d.pullback and not d.fifteen_late and not d.fifteen_dip
    assert d.scalp_markets == ["BTC"]
    assert (WS.scalp_min_price, WS.scalp_take_profit, WS.scalp_bail) == (15, 8, 15)
    assert WS.momo_slow_seconds == 60 and WS.setup_markets == ["BTC", "ETH"]
    assert WS.momo_min_separation == 0.75
    assert (WS.momo_min_price, WS.momo_max_price, WS.momo_bail, WS.momo_take_profit) == (
        80, 92, 25, 98,
    )  # fmt: skip


def test_zigzag() -> None:
    assert zigzag_legs([50, 52, 48, 51], 15) == 0  # quiet
    assert zigzag_legs([50, 70, 50, 70], 15) == 3  # up, down, up
    assert zigzag_legs([50, 30, 55, 30, 60], 15) == 4
    assert zigzag_legs([50, 60, 70, 80], 15) == 1  # one run, not chop


def ticks(start: float, per_sec: float, n: int = 60, size: float = 1.0) -> list[UnderlyingTick]:
    now = at(10)
    return [
        UnderlyingTick(start + per_sec * i, size, now - timedelta(seconds=n - i), "cb")
        for i in range(n + 1)
    ]


def test_momentum_measure() -> None:
    old = [UnderlyingTick(100_000.0, 0.2, at(10) - timedelta(seconds=900 - i * 10), "cb")
           for i in range(80)]  # fmt: skip
    run = ticks(100_000.0, 5.0, size=1.0)  # +$300 in a minute, every tick up, busy
    mo = momentum(old + run, at(10), 5e-5)
    assert mo is not None and mo["dir"] == 1
    assert mo["same_way"] == 1.0 and mo["moves"] > 3 and mo["volume_x"] > 1.3


def test_scalp_entry_and_exits() -> None:
    p = plan()
    p.kal_hist = [(600 - 5 * i, mid) for i, mid in enumerate([50, 70, 50, 72, 48, 70, 45])]
    buy = decide_setups(p, mkt(70, 72), at(5.5), WS)  # NO ask = 30
    assert buy is not None and buy.leg == "scalp" and buy.side is Side.NO and buy.price == 30
    assert buy.count == 10_000 // 30
    # Not choppy: no scalp.
    q = plan()
    q.kal_hist = [(600 - 5 * i, 50 + i) for i in range(30)]
    assert decide_setups(q, mkt(70, 72), at(5.5), WS) is None
    # Holding: +8 takes profit, -15 bails, and it closes out before the end.
    p.leg, p.side, p.entry, p.bought, p.count = "scalp", Side.NO, 30, 333, 333
    assert decide_setups(p, mkt(65, 67), at(6), WS) is None  # NO bid 33: hold
    tp = decide_setups(p, mkt(60, 62), at(6), WS)  # NO bid 38
    assert tp is not None and not tp.buy and tp.price == 38
    bail = decide_setups(p, mkt(84, 85), at(6), WS)  # NO bid 15
    assert bail is not None and bail.price == 15
    end = decide_setups(p, mkt(65, 67), CLOSE - timedelta(seconds=10), WS)
    assert end is not None and not end.buy


def test_momentum_entry_and_exits() -> None:
    p = plan()
    p.sep_now = (1.8, 0.2, "yes")
    p.momo = {"dir": 1, "moves": 2.0, "move30": 0.8, "move60": 2.0, "same_way": 0.8,
              "volume_x": 1.6}  # fmt: skip
    buy = decide_setups(p, mkt(86, 88), at(9), WS)
    assert buy is not None and buy.leg == "momo" and buy.side is Side.YES and buy.price == 88
    # Each condition matters.
    for change in ({"moves": 1.0}, {"same_way": 0.5}, {"volume_x": 1.0}):
        q = plan()
        q.sep_now, q.momo = p.sep_now, {**p.momo, **change}
        assert decide_setups(q, mkt(86, 88), at(9), WS) is None
    q = plan()
    q.sep_now, q.momo = (0.6, 0.1, "yes"), p.momo  # not clear of the line (needs 0.75)
    assert decide_setups(q, mkt(86, 88), at(9), WS) is None
    assert decide_setups(p, mkt(93, 95), at(9), WS) is None  # 95c: too expensive
    # Holding: 98 takes it, 25 below bails, slowing down exits.
    h = plan()
    h.leg, h.side, h.entry, h.bought, h.count = "momo", Side.YES, 88, 1136, 1136
    h.momo = {**p.momo}
    assert decide_setups(h, mkt(90, 91), at(9), WS) is None  # just bought, still running
    take = decide_setups(h, mkt(98, 99), at(9.2), WS)
    assert take is not None and take.price == 98
    bail = decide_setups(h, mkt(62, 64), at(9.3), WS)
    assert bail is not None and bail.price == 62
    h.momo = {**p.momo, "move30": -0.2}  # a 30s wiggle is not enough any more...
    assert decide_setups(h, mkt(91, 92), at(10), WS) is None
    h.momo = {**p.momo, "move60": -0.1}  # ...the last 60s going flat/against is
    slow = decide_setups(h, mkt(91, 92), at(10), WS)
    assert slow is not None and "slowed" in slow.reason


def test_engine_scalps_twice_in_one_market(tmp_path: Path) -> None:
    eng = _eng15(tmp_path)
    # Setups on (scalp is off by default), old methods off; the default is one trade.
    eng.ws = WeatherSettings(scalp=True, setup_max_trades=3)
    seq = [50, 70, 50, 72, 48, 70]

    def run(minute: float, yb: int, ya: int) -> None:
        eng.client.m = mkt(yb, ya)
        eng.now_fn = lambda: at(minute)
        eng.price_feed.now = at(minute)
        asyncio.run(eng.fifteen_cycle())

    for i, mid in enumerate(seq):
        run(3 + i * 0.1, mid - 1, mid + 1)
    run(3.7, 70, 72)  # NO at 30c after the chop: scalp buy
    p = eng.fifteen_plans[TICKER]
    assert p.leg == "scalp" and p.count > 0 and eng.ledger.positions[TICKER].count < 0
    before = p.trades
    paid = p.entry
    run(3.8, 90 - paid, 92 - paid)  # NO bid = paid + 8: take profit
    assert TICKER not in eng.ledger.positions and p.leg is None and p.trades == before
    for i, mid in enumerate(seq):
        run(4 + i * 0.1, mid - 1, mid + 1)
    for k in range(6):  # keep the chop going and take profits until the cap
        if p.count:
            run(4.7 + k * 0.1, 90 - p.entry, 92 - p.entry)
        else:
            run(4.7 + k * 0.1, 70, 72)
    assert p.trades == eng.ws.setup_max_trades and p.done  # capped at 3 trades per market
    from kalshi_bot.weather.dashboard import recent_rows

    paths = recent_rows(eng.datalog.dir, {"path"})
    assert paths and all(r["method"] == "scalp" for r in paths)


def test_scalp_min_15c_and_cheaper_side() -> None:
    chop = [(600 - 5 * i, mid) for i, mid in enumerate([50, 70, 50, 72, 48, 70, 45])]
    p = plan()
    p.kal_hist = list(chop)
    assert decide_setups(p, mkt(87, 88), at(5.5), WS) is None  # NO at 13c: lottery ticket
    assert "under 15c" in p.note
    p = plan()
    p.kal_hist = list(chop)
    buy = decide_setups(p, mkt(72, 74), at(5.5), WS)  # NO 28c is the cheaper side
    assert buy is not None and buy.side is Side.NO and buy.price == 28
    p = plan()
    p.kal_hist = list(chop)
    assert decide_setups(p, mkt(58, 60), at(5.5), WS) is None  # 42c: above the 30c cap


def test_crypto_only() -> None:
    from kalshi_bot.weather.fifteen import Plan as P

    chop = [(600 - 5 * i, mid) for i, mid in enumerate([50, 70, 50, 72, 48, 70, 45])]
    for ticker in ("KXEURUSD15M-26DEC161015-30", "KXGOLD15M-26DEC161015-15",
                   "KXCRYPTOLEAD15M-26DEC161015-SOL", "KXSOL15M-26DEC161015-15",
                   "KXXRP15M-26DEC161015-15"):  # fmt: skip
        p = P(ticker, OPEN, CLOSE, None)
        p.kal_hist = list(chop)
        assert decide_setups(p, mkt(70, 72), at(5.5), WS) is None
        assert "not on the coin list" in p.note
    every = WS.model_copy(update={"setup_markets": [], "scalp_markets": []})
    p = P("KXGOLD15M-26DEC161015-15", OPEN, CLOSE, None)
    p.kal_hist = list(chop)
    assert decide_setups(p, mkt(70, 72), at(5.5), every) is not None


def test_scalp_is_bitcoin_only() -> None:
    from tests.unit.test_fifteen import mkt as m2

    p = plan()
    p.ticker = "KXETH15M-26DEC161015-15"
    p.kal_hist = [(600 - 5 * i, mid) for i, mid in enumerate([50, 70, 50, 72, 48, 70, 45])]
    assert decide_setups(p, m2(70, 72), at(5.5), WS) is None
    q = plan()
    q.kal_hist = list(p.kal_hist)
    assert decide_setups(q, m2(70, 72), at(5.5), WS) is not None  # Bitcoin still scalps


def test_no_scalp_in_the_last_three_minutes() -> None:
    from tests.unit.test_fifteen import mkt as m2

    chop = [(600 - 5 * i, mid) for i, mid in enumerate([50, 70, 50, 72, 48, 70, 45])]
    late = [(170 - 5 * i, mid) for i, mid in enumerate([50, 70, 50, 72, 48, 70, 45])]
    p = plan()
    p.kal_hist = list(late)
    assert decide_setups(p, m2(70, 72), CLOSE - timedelta(seconds=150), WS) is None
    q = plan()
    q.kal_hist = list(chop)
    assert decide_setups(q, m2(70, 72), at(5.5), WS) is not None  # 9.5 min left: fine
