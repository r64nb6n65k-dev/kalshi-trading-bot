"""The 15-minute plan: 25c dip method and 95c finish method."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.strategies.base import UnderlyingTick
from kalshi_bot.weather.fifteen import Plan, classify_trend, decide, is_fifteen
from kalshi_bot.weather.settings import WeatherSettings
from tests.unit.test_weather_engine import _engine

OPEN = datetime(2026, 12, 16, 15, 0, tzinfo=UTC)  # 10:00 AM Eastern
CLOSE = OPEN + timedelta(minutes=15)
TICKER = "KXBTC15M-26DEC161015-15"
# Most tests exercise the 25c method and don't give markets a price feed.
WS = WeatherSettings(
    fifteen_dip=True, fifteen_late=True, fifteen_late_require_feed=False, scalp=False, momo=False
)
WS_STOP = WS.model_copy(update={"fifteen_use_stop_loss": True})


def mkt(yes_bid: int, yes_ask: int, size: int = 10_000) -> Market:
    return Market.model_validate({
        "ticker": TICKER, "event_ticker": TICKER.rsplit("-", 1)[0], "status": "active",
        "yes_bid": yes_bid, "yes_ask": yes_ask, "no_bid": 100 - yes_ask, "no_ask": 100 - yes_bid,
        "yes_bid_size": size, "yes_ask_size": size,
        "open_time": OPEN.isoformat(), "close_time": CLOSE.isoformat(),
    })  # fmt: skip


def plan(trend: str = "choppy") -> Plan:
    return Plan(TICKER, OPEN, CLOSE, "BTC", trend=trend)


def at(minutes: float) -> datetime:
    return OPEN + timedelta(minutes=minutes)


def test_is_fifteen() -> None:
    assert is_fifteen("KXBTC15M-26DEC161015-15") and is_fifteen("KXWTI15M-26DEC161015-15")
    assert not is_fifteen("KXBTCD-26DEC1610-T100000") and not is_fifteen("KXHIGHNY-26DEC16-B50.5")


def test_trend() -> None:
    assert classify_trend([100 + i for i in range(20)]) == "up"
    assert classify_trend([100 - i for i in range(20)]) == "down"
    assert classify_trend([100, 105, 99, 104, 100, 106, 98, 103, 101, 100, 102]) == "choppy"
    assert classify_trend([100.0] * 3) == "unknown"  # not enough data


def test_dip_follows_the_trend() -> None:
    # YES (up side) offered at 25c in the first 2 minutes.
    m = mkt(23, 25)
    up = decide(plan("up"), m, at(1), WS)
    assert up is not None and up.buy and up.side is Side.YES and up.price == 25
    assert up.count == 400  # $100 / 25c
    assert decide(plan("down"), m, at(1), WS) is None  # wrong side for a down trend
    assert decide(plan("choppy"), m, at(1), WS) is not None
    # NO (down side) offered at 25c: only down or choppy buy it.
    m2 = mkt(75, 77)  # NO ask = 25
    down = decide(plan("down"), m2, at(1), WS)
    assert down is not None and down.side is Side.NO and down.price == 25
    assert decide(plan("up"), m2, at(1), WS) is None


def test_dip_only_in_first_two_minutes() -> None:
    assert decide(plan(), mkt(23, 25), at(2.5), WS) is None


def test_dip_take_profit_and_late_profitable_exit() -> None:
    p = plan()
    p.leg, p.side, p.entry, p.bought, p.count = "dip", Side.YES, 25, 400, 400
    assert decide(p, mkt(40, 42), at(3), WS) is None  # 40c, 12 min left: keep waiting
    tp = decide(p, mkt(45, 47), at(3), WS)
    assert tp is not None and not tp.buy and tp.price == 45 and tp.count == 400
    # Under 10 minutes left: any profit after fees.
    early = decide(p, mkt(27, 29), at(4), WS)  # 11 min left
    assert early is None
    late = decide(p, mkt(27, 29), at(6), WS)  # 9 min left
    assert late is not None and not late.buy and late.price == 27
    assert decide(p, mkt(25, 27), at(6), WS) is None  # break-even loses the fees


def test_late_method_only_if_25c_never_touched() -> None:
    p = plan()
    assert decide(p, mkt(48, 52), at(1), WS) is None  # first 2 min, nothing at 25
    buy = decide(p, mkt(94, 95), at(11), WS)  # 4 min left, YES at 95
    assert buy is not None and buy.buy and buy.side is Side.YES and buy.price == 95
    assert buy.count == 1052  # $1,000 / 95c
    no_buy = decide(plan(), mkt(5, 6), at(11), WS)  # NO ask = 95
    assert no_buy is not None and no_buy.side is Side.NO
    assert decide(plan(), mkt(94, 95), at(9), WS) is None  # 6 min left: too early
    assert decide(plan(), mkt(96, 97), at(11), WS) is None  # 97c is not 95c
    touched = plan("down")
    assert decide(touched, mkt(23, 25), at(1), WS) is None  # touched 25, wrong trend
    assert touched.touched_25
    assert decide(touched, mkt(94, 95), at(11), WS) is None


def test_late_stop_loss() -> None:
    p = plan()
    p.leg, p.side, p.entry, p.bought, p.count = "late", Side.YES, 95, 1052, 1052
    assert decide(p, mkt(90, 92), at(12), WS_STOP) is None  # ride
    stop = decide(p, mkt(85, 88), at(12), WS_STOP)
    assert stop is not None and not stop.buy and stop.price == 85
    # Default: stop loss off, ride to the end whatever the price does.
    assert decide(p, mkt(40, 45), at(12), WS) is None


def test_sell_size_limited_by_buyers() -> None:
    p = plan()
    p.leg, p.side, p.entry, p.bought, p.count = "late", Side.YES, 95, 1052, 1052
    stop = decide(p, mkt(80, 88, size=300), at(12), WS_STOP)
    assert stop is not None and stop.count == 300


# --- engine: a whole market's life in paper mode ------------------------------


class FakeKalshi15:
    authenticated = False

    def __init__(self) -> None:
        self.m = mkt(48, 52)

    async def get_all_markets(self, **params: Any) -> list[Market]:
        return [self.m]


class FakeFeed:
    def __init__(self, rising: bool) -> None:
        self.rising = rising
        self.now = OPEN

    def snapshot(self, product: str) -> tuple[UnderlyingTick, ...]:
        step = 1.0 if self.rising else -1.0
        start = self.now - timedelta(seconds=600)
        return tuple(
            UnderlyingTick(100_000 + step * i, 1.0, start + timedelta(seconds=20 * i), "cb")
            for i in range(30)
        )

    async def start(self) -> None:
        return None


def _eng15(tmp_path: Path, rising: bool = True):  # type: ignore[no-untyped-def]
    eng = _engine(tmp_path, "paper", [], strategy="live")
    eng.ws = eng.ws.model_copy(
        update={
            "fifteen_dip": True, "fifteen_late": True, "fifteen_late_require_feed": False,
            "scalp": False, "momo": False, "fifteen_record_seconds": 300.0,
        }
    )  # fmt: skip
    eng.client = FakeKalshi15()  # type: ignore[assignment]
    eng.price_feed = FakeFeed(rising)
    return eng


def _run(eng: Any, when: datetime, yes_bid: int, yes_ask: int) -> None:
    eng.client.m = mkt(yes_bid, yes_ask)
    eng.price_feed.now = when
    eng.now_fn = lambda: when
    asyncio.run(eng.fifteen_cycle())


def test_engine_dip_buy_then_take_profit(tmp_path: Path) -> None:
    eng = _eng15(tmp_path, rising=True)
    _run(eng, at(0.5), 48, 52)
    assert not eng.ledger.positions
    assert eng.fifteen_plans[TICKER].trend == "up"
    _run(eng, at(1.0), 23, 25)  # dip: buy 400 YES at 25c
    assert eng.ledger.positions[TICKER].count == 400
    _run(eng, at(1.5), 23, 25)  # no second buy
    assert eng.ledger.positions[TICKER].count == 400
    _run(eng, at(4.0), 45, 47)  # take profit
    assert TICKER not in eng.ledger.positions
    assert eng.ledger.realized_cents > 0  # (45-25) x 400 minus fees
    _run(eng, at(12.0), 94, 95)  # already traded this market: no 95c buy
    assert TICKER not in eng.ledger.positions
    from kalshi_bot.weather.dashboard import recent_rows

    settles = recent_rows(eng.datalog.dir, {"settle"})
    assert settles and settles[-1]["result"] == "sold" and settles[-1]["pnl"] == 20 * 400
    assert eng.fifteen_status["markets"] == 1


def test_engine_late_buy_then_stop(tmp_path: Path) -> None:
    eng = _eng15(tmp_path)
    eng.ws = eng.ws.model_copy(update={"fifteen_use_stop_loss": True})
    _run(eng, at(1.0), 48, 52)
    _run(eng, at(11.0), 94, 95)  # buy 1052 YES at 95c
    assert eng.ledger.positions[TICKER].count == 1052
    _run(eng, at(12.0), 85, 88)  # stop loss
    assert TICKER not in eng.ledger.positions
    assert eng.ledger.realized_cents < 0


def test_engine_off_switch(tmp_path: Path) -> None:
    eng = _eng15(tmp_path)
    eng.ws = eng.ws.model_copy(update={"fifteen": False})
    assert eng.ws.fifteen is False


def test_defaults_are_sure_bets_only() -> None:
    ws = WeatherSettings()
    assert not ws.fifteen and ws.strategy == "live" and ws.sure
    assert ws.weather and ws.sports and not ws.prices
    assert ws.sure_contracts == 10 and ws.sure_min_confidence >= 0.99
    assert ws.sure_live_categories == []  # big favourites: paper until proven


def test_weather_off_cycle_touches_no_weather_markets(tmp_path: Path) -> None:
    eng = _eng15(tmp_path)
    eng.ws = eng.ws.model_copy(update={"weather": False, "sports": False, "prices": False})

    async def boom(**params: Any) -> list[Market]:
        raise AssertionError("weather cycle should not search markets")

    eng.client.get_all_markets = boom  # type: ignore[method-assign]
    assert asyncio.run(eng.cycle()) == []


def test_dashboard_trades_and_page(tmp_path: Path) -> None:
    import shutil
    import subprocess

    from kalshi_bot.weather.fifteen_dash import PAGE, build_fifteen_data, market_name

    assert market_name("KXBRENT15M-26DEC160300-00") == "Oil (Brent)"
    assert market_name("KXCRYPTOLEAD15M-26DEC160300-SOL") == "Top crypto: SOL"
    eng = _eng15(tmp_path)
    eng.ws = eng.ws.model_copy(update={"weather": False})
    _run(eng, at(1.0), 23, 25)  # buy 400 UP at 25c
    _run(eng, at(4.0), 45, 47)  # sold at 45c
    d = build_fifteen_data(eng)
    (t,) = d["closed"]
    assert t["name"] == "Bitcoin" and t["side"] == "UP" and t["method"] == "25¢"
    assert t["status"] == "sold" and t["pnl"] > 0
    assert d["methods"]["25¢"]["wins"] == 1 and d["all_time"]["trades"] == 1
    node = shutil.which("node")
    if node:
        js = tmp_path / "p.js"
        js.write_text(PAGE.split("<script>")[1].split("</script>")[0], encoding="utf-8")
        assert subprocess.run([node, "--check", str(js)], capture_output=True).returncode == 0


def test_stop_loss_checked_against_final_result(tmp_path: Path) -> None:
    from kalshi_bot.weather.dashboard import recent_rows
    from kalshi_bot.weather.fifteen_dash import build_fifteen_data

    eng = _eng15(tmp_path)
    eng.ws = eng.ws.model_copy(update={"fifteen_use_stop_loss": True})
    eng.ws = eng.ws.model_copy(update={"weather": False})
    _run(eng, at(1.0), 48, 52)
    _run(eng, at(11.0), 94, 95)  # buy 1052 UP at 95c
    _run(eng, at(12.0), 81, 84)  # stop loss at 81c
    assert TICKER in eng.fifteen_watch

    async def settled(ticker: str) -> Market:
        m = mkt(99, 100)
        m.result = "yes"  # UP won: holding would have paid 100c
        return m

    eng.client.get_market = settled  # type: ignore[attr-defined]
    eng.client.m = mkt(99, 100)
    eng.now_fn = lambda: CLOSE + timedelta(minutes=2)
    eng._last_watch_check = float("-inf")  # skip the 20-second wait
    asyncio.run(eng._check_watch(CLOSE + timedelta(minutes=2)))
    assert not eng.fifteen_watch
    (row,) = recent_rows(eng.datalog.dir, {"stopcheck"})
    assert row["exit"] == "stop loss" and row["would_have_won"] is True
    assert row["actual_cents"] == (81 - 95) * 1052
    assert row["if_held_cents"] == 5 * 1052
    assert row["selling_helped_cents"] == -19 * 1052  # the stop cost $199.88
    d = build_fifteen_data(eng)
    assert d["sell_checks"]["stop loss"] == {
        "checked": 1, "would_have_won": 1, "helped_cents": -19 * 1052,
    }  # fmt: skip
    assert d["closed"][0]["if_held"]["won"] is True
    # Survives a restart: the watch list is saved to disk.
    assert (eng.data_dir / "fifteen_watch.json").exists()


def test_fifteen_bets_settle_right_after_close(tmp_path: Path) -> None:
    eng = _eng15(tmp_path)
    eng.ws = eng.ws.model_copy(update={"weather": False})
    _run(eng, at(1.0), 48, 52)
    _run(eng, at(11.0), 94, 95)  # buy 1052 UP at 95c
    assert TICKER in eng.ledger.positions

    async def settled(ticker: str) -> Market:
        m = mkt(99, 100)
        m.result = "yes"
        return m

    eng.client.get_market = settled  # type: ignore[attr-defined]
    eng._last_fifteen_settle = float("-inf")
    asyncio.run(eng._settle_fifteen(CLOSE - timedelta(minutes=1)))  # still running
    assert TICKER in eng.ledger.positions
    eng._last_fifteen_settle = float("-inf")
    asyncio.run(eng._settle_fifteen(CLOSE + timedelta(seconds=30)))
    assert TICKER not in eng.ledger.positions
    assert eng.ledger.realized_cents > 0  # won: 5c x 1052 minus the fee


def test_no_stop_by_default_and_price_path_feeds_the_stop_lab(tmp_path: Path) -> None:
    from kalshi_bot.weather.dashboard import recent_rows
    from kalshi_bot.weather.fifteen_dash import build_fifteen_data

    eng = _eng15(tmp_path)
    eng.ws = eng.ws.model_copy(update={"weather": False})
    _run(eng, at(1.0), 48, 52)
    _run(eng, at(11.0), 94, 95)  # buy 1052 UP at 95c
    _run(eng, at(12.0), 70, 75)  # dips hard: no stop, keep holding
    _run(eng, at(13.0), 82, 84)
    _run(eng, at(14.0), 97, 98)
    assert eng.ledger.positions[TICKER].count == 1052

    async def settled(ticker: str) -> Market:
        m = mkt(99, 100)
        m.result = "yes"
        return m

    eng.client.get_market = settled  # type: ignore[attr-defined]
    eng._last_fifteen_settle = float("-inf")
    asyncio.run(eng._settle_fifteen(CLOSE + timedelta(seconds=30)))
    (row,) = recent_rows(eng.datalog.dir, {"path"})
    assert row["won"] is True and row["lowest"] == 70 and row["lowest_secs_left"] == 180
    assert [b for _, b in row["path"]] == [70, 82, 97]
    d = build_fifteen_data(eng)
    lab = {lv["level"]: lv for lv in d["stop_lab"]["levels"]}
    assert d["stop_lab"]["trades"] == 1
    # A stop at 85c would have sold at 70c a trade that went on to win.
    assert lab[85]["stopped"] == 1 and lab[85]["won_anyway"] == 1
    assert lab[85]["effect_cents"] == (70 - 95) * 1052 - 5 * 1052
    assert lab[60]["stopped"] == 0
    assert d["closed"][0]["lowest"] == 70 and len(d["closed"][0]["path"]) == 3
    assert "no stop loss" in d["settings"]["late"]


def test_separation_is_recorded_and_tabled(tmp_path: Path) -> None:
    from kalshi_bot.weather.fifteen_dash import build_fifteen_data
    from kalshi_bot.weather.separation import BUCKETS, checkpoint_rows, separation

    m = mkt(94, 95)
    m.floor_strike, m.strike_type = 99_900.0, "greater"
    s = separation(m, 100_000.0, 5e-5, 120.0)
    assert s is not None and s.ahead == "yes" and round(s.pct, 3) == 0.1
    assert s.z is not None and 1.5 < s.z < 2.0  # $100 gap, ~$55 normal move in 2 min

    eng = _eng15(tmp_path)
    eng.ws = eng.ws.model_copy(update={"weather": False})
    for minute in (1.0, 10.0, 11.0, 12.0, 13.0, 14.0, 14.5):
        eng.client.m = mkt(48, 52) if minute < 2 else mkt(94, 95)
        eng.client.m.floor_strike, eng.client.m.strike_type = 99_900.0, "greater"
        eng.price_feed.now = at(minute)
        eng.now_fn = lambda minute=minute: at(minute)
        asyncio.run(eng.fifteen_cycle())
    plan = eng.fifteen_plans[TICKER]
    assert [s[0] for s in plan.samples] == [300, 240, 180, 120, 60, 30]  # last 5 min only
    assert plan.samples[0][6] == "yes" and plan.line == 99_900.0

    async def settled(ticker: str) -> Market:
        r = mkt(99, 100)
        r.result = "yes"
        return r

    eng.client.get_market = settled  # type: ignore[attr-defined]
    eng._last_market_record = float("-inf")
    asyncio.run(eng._record_markets(CLOSE + timedelta(minutes=1)))
    rows = checkpoint_rows(eng.market_log.read(max_age_s=0))
    assert {r["checkpoint"] for r in rows} == {300, 240, 180, 120, 60, 30}
    assert all(r["leader_won"] and r["leader_ask"] == 95 for r in rows)
    g = build_fifteen_data(eng)["separation"]
    assert g["markets"] == 1 and len(g["rows"]) == len(BUCKETS)
    assert sum(c["n"] for r in g["rows"] for c in r["cells"]) == 6
    # The 95c buy at 11 min remembered how far ahead it was.
    assert plan.entry_sep is not None and plan.entry_sep[2] == "yes"


def test_comeback_test_buys_trailing_side_and_stays_out_of_ledger(tmp_path: Path) -> None:
    from kalshi_bot.weather.dashboard import recent_rows
    from kalshi_bot.weather.fifteen_dash import build_fifteen_data

    eng = _eng15(tmp_path)
    eng.ws = eng.ws.model_copy(update={"weather": False, "comeback": True})

    def run(minute: float, yes_bid: int, yes_ask: int, line: float) -> None:
        eng.client.m = mkt(yes_bid, yes_ask)
        eng.client.m.floor_strike, eng.client.m.strike_type = line, "greater"
        eng.price_feed.now = at(minute)
        eng.now_fn = lambda: at(minute)
        asyncio.run(eng.fifteen_cycle())

    run(1.0, 48, 52, 100_029.0)
    run(11.0, 84, 86, 99_990.0)  # UP ahead by ~1 move: DOWN costs 16c -> comeback buy
    cb = eng.fifteen_plans[TICKER].comeback
    assert cb is not None and cb["side"] == "no" and cb["price"] == 16
    assert cb["contracts"] == 2_500 // 16 and 0.5 <= cb["moves"] <= 2.0
    assert TICKER not in eng.ledger.positions  # not a real position
    run(12.0, 90, 92, 99_990.0)  # only one per market
    assert eng.fifteen_plans[TICKER].comeback is cb

    async def settled(ticker: str) -> Market:
        r = mkt(1, 2)
        r.result = "no"  # the comeback happened
        return r

    eng.client.get_market = settled  # type: ignore[attr-defined]
    eng._last_market_record = float("-inf")
    asyncio.run(eng._record_markets(CLOSE + timedelta(minutes=1)))
    (row,) = recent_rows(eng.datalog.dir, {"comeback"})
    assert row["won"] is True and row["pnl"] == 84 * cb["contracts"] - cb["fee"]
    c = build_fifteen_data(eng)["comeback"]
    assert c["trades"] == 1 and c["wins"] == 1 and c["pnl_cents"] == row["pnl"]
    assert build_fifteen_data(eng)["all_time"]["trades"] == 0  # kept out of the totals


def test_comeback_skips_too_far_or_too_expensive() -> None:
    from kalshi_bot.weather.engine import WeatherEngine

    eng_like = type("E", (), {"ws": WS.model_copy(update={"comeback": True})})()
    p = plan()
    WeatherEngine._comeback_check(eng_like, p, mkt(84, 86), 2.6, "yes", 240)  # type: ignore[arg-type]
    assert p.comeback is None  # 2.6 moves: too far behind
    WeatherEngine._comeback_check(eng_like, p, mkt(70, 72), 1.0, "yes", 240)  # type: ignore[arg-type]
    assert p.comeback is None  # DOWN costs 30c: too expensive
    WeatherEngine._comeback_check(eng_like, p, mkt(84, 86), 1.0, "yes", 5)  # type: ignore[arg-type]
    assert p.comeback is None  # last 10 seconds


def test_price_history_trends(tmp_path: Path) -> None:
    from kalshi_bot.weather.trend import PriceHistory, side_is_up, split, tag

    h = PriceHistory(tmp_path / "ph.json")
    start = OPEN - timedelta(hours=4, minutes=5)
    for i in range(250):  # one price a minute, rising 1 per minute
        h.update("BTC", start + timedelta(minutes=i), 100_000.0 + i)
    now = start + timedelta(minutes=249)
    one = h.change("BTC", now, 60)
    assert one is not None and one > 0
    t = h.trends("BTC", now)
    assert t["1h"] and t["4h"] and t["4h"] > t["1h"]
    assert h.trends("ETH", now) == {"1h": None, "4h": None}
    h.save(now)
    again = PriceHistory(tmp_path / "ph.json")  # survives a restart
    assert again.change("BTC", now, 60) == one
    assert side_is_up("greater", "yes") is True and side_is_up("greater", "no") is False
    assert side_is_up(None, "yes") is None
    tg = tag(t, side_is_up("greater", "no"))  # betting DOWN in an up-trend
    assert tg["with_1h"] is False and tg["with_4h"] is False
    rows = [
        {"with_1h": True, "won": True, "pnl": 50},
        {"with_1h": False, "won": False, "pnl": -950},
        {"with_1h": None, "won": True, "pnl": 5},
    ]
    s = split(rows, "with_1h")
    assert [g["trades"] for g in s] == [1, 1, 1] and s[1]["pnl_cents"] == -950


def test_trades_are_tagged_with_trend(tmp_path: Path) -> None:
    from kalshi_bot.weather.dashboard import recent_rows
    from kalshi_bot.weather.fifteen_dash import build_fifteen_data

    eng = _eng15(tmp_path)
    eng.ws = eng.ws.model_copy(update={"weather": False})
    for i in range(70):  # an hour of rising BTC prices
        eng.price_history.update("BTC", at(-60 + i), 99_000.0 + 10 * i)

    def run(minute: float, yb: int, ya: int) -> None:
        eng.client.m = mkt(yb, ya)
        eng.client.m.floor_strike, eng.client.m.strike_type = 99_900.0, "greater"
        eng.price_feed.now = at(minute)
        eng.now_fn = lambda: at(minute)
        asyncio.run(eng.fifteen_cycle())

    run(1.0, 48, 52)
    run(11.0, 94, 95)  # 95c buy of UP, with the 1h up-trend
    run(12.0, 97, 98)
    plan = eng.fifteen_plans[TICKER]
    assert plan.trend_tag is not None and plan.trend_tag["with_1h"] is True
    assert plan.trend_tag["with_4h"] is None  # not 4 hours of history yet

    async def settled(ticker: str) -> Market:
        r = mkt(99, 100)
        r.result = "yes"
        return r

    eng.client.get_market = settled  # type: ignore[attr-defined]
    eng._last_fifteen_settle = float("-inf")
    asyncio.run(eng._settle_fifteen(CLOSE + timedelta(seconds=30)))
    (row,) = recent_rows(eng.datalog.dir, {"path"})
    assert row["with_1h"] is True and row["pnl"] > 0
    tc = build_fifteen_data(eng)["trend_check"]
    assert tc["late_n"] == 1 and tc["late"]["1h"][0]["won"] == 1
    assert tc["late"]["4h"][2]["trades"] == 1  # "no trend data" for 4h


def test_95c_filters() -> None:
    from kalshi_bot.weather.fifteen import late_filter

    assert WS.comeback is False and WS.fifteen_late_min_moves == 1.5
    # Currencies and rates: no 95c buys.
    fx = Plan("KXEURUSD15M-26DEC161015-30", OPEN, CLOSE, None)
    assert decide(fx, mkt(94, 95), at(11), WS) is None and "currencies" in fx.note
    # Too close to the line.
    p = plan()
    p.sep_now, p.kind = (1.2, 0.05, "yes"), "greater"
    assert decide(p, mkt(94, 95), at(11), WS) is None and "1.2 moves" in p.note
    # Far enough, with the trend: buy.
    p = plan()
    p.sep_now, p.kind, p.trend_1h = (1.8, 0.1, "yes"), "greater", 0.3
    buy = decide(p, mkt(94, 95), at(11), WS)
    assert buy is not None and buy.side is Side.YES
    # Far enough but against the 1-hour trend (UP while it fell): skip.
    p = plan()
    p.sep_now, p.kind, p.trend_1h = (1.8, 0.1, "yes"), "greater", -0.4
    assert late_filter(p, Side.YES, WS) is not None
    assert late_filter(p, Side.NO, WS) is None  # DOWN goes with it
    # No feed (no separation, no trend), not a currency/rate: still allowed.
    brent = Plan("KXBRENT15M-26DEC161015-15", OPEN, CLOSE, None)
    assert decide(brent, mkt(94, 95), at(11), WS) is not None
    # Each switch turns its rule off.
    off = WS.model_copy(update={"fifteen_late_min_moves": 0, "fifteen_late_with_trend": False,
                                "fifteen_late_skip": []})  # fmt: skip
    assert decide(Plan("KXEURUSD15M-26DEC161015-30", OPEN, CLOSE, None), mkt(94, 95), at(11), off)
    assert late_filter(p, Side.YES, off) is None


def test_25c_method_off_by_default() -> None:
    off = WeatherSettings(fifteen_late=True, fifteen_late_require_feed=False)
    assert WeatherSettings().fifteen_dip is False
    p = plan("choppy")
    assert decide(p, mkt(23, 25), at(1), off) is None  # no 25c buy
    assert not p.touched_25
    p.touched_25 = True  # even if it touched 25c early, the 95c method still runs
    buy = decide(p, mkt(94, 95), at(11), off)
    assert buy is not None and buy.price == 95


def test_95c_needs_a_price_feed_by_default() -> None:
    from kalshi_bot.weather.fifteen import late_filter

    ws = WeatherSettings(fifteen_late=True)
    assert ws.fifteen_late_require_feed is True
    brent = Plan("KXBRENT15M-26DEC161015-15", OPEN, CLOSE, None)  # no feed, no separation
    assert decide(brent, mkt(94, 95), at(11), ws) is None and "no live price" in brent.note
    p = plan()
    p.sep_now, p.kind, p.trend_1h = (2.0, 0.1, "yes"), "greater", 0.2
    assert late_filter(p, Side.YES, ws) is None  # has a feed, far enough, with trend
