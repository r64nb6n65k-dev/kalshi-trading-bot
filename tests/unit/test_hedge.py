"""Hedge scanner: rule-based hedges across every Kalshi market (paper, no Claude)."""

from __future__ import annotations

import asyncio
import json
import math
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.weather import hedge
from kalshi_bot.weather.fees import fee_cents
from tests.unit.test_analyst import NOW, Resp, _eng

CLOSE = (NOW + timedelta(hours=3)).isoformat()


def mk(t: str, st: str, lo: float | None, hi: float | None, ya: int, yb: int,
       ev: str = "EV", label: str | None = None) -> dict[str, Any]:  # fmt: skip
    if label is None:
        label = (f"${lo:,.0f} or above" if st == "greater" else
                 f"${hi:,.0f} or below" if st == "less" else t)  # fmt: skip
    return {"ticker": t, "event_ticker": ev, "status": "active", "close_time": CLOSE,
            "strike_type": st, "floor_strike": lo, "cap_strike": hi, "yes_ask": ya, "yes_bid": yb,
            "no_ask": 100 - yb if yb else None, "yes_sub_title": label}  # fmt: skip


def M(d: dict[str, Any]) -> Market:  # noqa: N802
    return Market.model_validate(d)


WX = [mk("W-T42", "less", None, 42, 20, 18), mk("W-B43.5", "between", 43, 44, 25, 23),
      mk("W-B45.5", "between", 45, 46, 25, 23), mk("W-T47", "greater", 47, None, 22, 20)]  # fmt: skip


def test_bundle_yes_needs_full_coverage_and_cheap_total() -> None:
    ms = [M(x) for x in WX]  # YES asks 20+25+25+22 = 92c, plus fees, < $1
    assert hedge.covers_everything(ms)
    ideas = hedge.bundle_ideas("EV", "Climate and Weather", ms, 0.07)
    assert [i.rule for i in ideas] == ["1a"] and ideas[0].locked(50, 0.07) > 0
    gap = [M(x) for x in WX[:1] + WX[2:]]  # 43-44 missing: not every outcome covered
    assert not hedge.covers_everything(gap)
    assert hedge.bundle_ideas("EV", "C", gap, 0.07) == []


def test_bundle_no_on_every_bracket() -> None:
    # Only one can win, so 3 of 4 NOs pay: $3. NO asks 15+15+15+15 = 60c.
    ms = [M(mk(f"X{i}", "between", i, i + 1, 90, 85)) for i in range(4)]
    ideas = hedge.bundle_ideas("EV", "Financials", ms, 0.07)
    assert [i.rule for i in ideas] == ["1b"] and ideas[0].payout_min == 300


def test_fair_brackets_give_nothing() -> None:
    ms = [M(mk("A", "less", None, 1, 30, 28)), M(mk("B", "between", 2, 3, 40, 38)),
          M(mk("C", "greater", 4, None, 35, 33))]  # fmt: skip
    assert hedge.bundle_ideas("EV", "C", ms, 0.07) == []


def test_ladder_pair_when_levels_disagree() -> None:
    # "above 100" YES 40c but "above 101" NO only 50c -> 90c buys a sure $1 (both win in between).
    ms = [M(mk("L100", "greater", 100, None, 40, 38)), M(mk("L101", "greater", 101, None, 52, 50))]
    ideas = hedge.ladder_ideas("EV", "Crypto", ms, 0.07)
    assert len(ideas) == 1 and ideas[0].rule == "2"
    assert [(lg.ticker, lg.side.value) for lg in ideas[0].legs] == [("L100", "yes"), ("L101", "no")]
    fair = [M(mk("L100", "greater", 100, None, 60, 58)), M(mk("L101", "greater", 101, None, 45, 43))]
    assert hedge.ladder_ideas("EV", "Crypto", fair, 0.07) == []


def test_below_ladder_pair() -> None:
    ms = [M(mk("B100", "less", None, 100, 60, 58)), M(mk("B101", "less", None, 101, 45, 43))]
    ideas = hedge.ladder_ideas("EV", "Crypto", ms, 0.07)  # YES below 101 (45) + NO below 100 (42)
    assert [(lg.ticker, lg.side.value) for lg in ideas[0].legs] == [("B101", "yes"), ("B100", "no")]


def test_fair_chance_math() -> None:
    assert hedge.p_above(100, 100, 0.001, 60) == pytest.approx(0.5)
    assert hedge.p_above(100, 102, 0.001, 60) < 0.05
    assert hedge.vol_per_min([100.0] * 10) is None


class Ws:
    fee_rate, hedge_max_hole, hedge_max_loss_x, hedge_min_ev_cents, hedge_vol_mult = 0.07, 0.15, 3.0, 2.0, 1.0
    sure_contracts, hedge_max_market_against = 50, 0.75
    hedge_pair_gap_f = 0.0


def test_odds_pair_only_when_hole_small_and_loss_capped() -> None:
    # Hole between 99,000 and 101,000 is wide (~70%): nothing.
    ms = [M(mk("LO", "greater", 99_000, None, 90, 88)), M(mk("HI", "greater", 101_000, None, 10, 8))]
    probs = hedge.coin_probs(ms, 100_000, 0.001, NOW, 1.0)
    assert [i for i in hedge.odds_ideas("EV", "Crypto", ms, probs, Ws()) if len(i.legs) == 2] == []
    # Tiny hole but the pair costs 40c: win 60, loss 40 -> taken.
    ms = [M(mk("LO", "greater", 99_990, None, 90, 75)), M(mk("HI", "greater", 100_010, None, 15, 13))]
    probs = hedge.coin_probs(ms, 100_000, 0.0001, NOW, 1.0)
    pairs = [i for i in hedge.odds_ideas("EV", "Crypto", ms, probs, Ws()) if len(i.legs) == 2]
    assert pairs and pairs[0].p_hole is not None and pairs[0].p_hole <= 0.15
    assert pairs[0].extra["loss"] <= 3 * pairs[0].extra["win"]
    assert [(lg.ticker, lg.side.value) for lg in pairs[0].legs] == [("HI", "yes"), ("LO", "no")]


def test_odds_single_side() -> None:
    # Our odds say "46 or above" is only 5% likely, but NO costs just 60c: win 40, lose 60.
    m = M(mk("T46", "greater", 46, None, 42, 40, label="46° or above"))
    ideas = hedge.odds_ideas("EV", "Climate and Weather", [m], {"T46": 0.05}, Ws(), "now 41F")
    assert [(lg.side.value, lg.price) for i in ideas for lg in i.legs] == [("no", 60)]
    assert "now 41F" in ideas[0].note
    # Fairly priced (NO at 94c for a 5% chance): win 6, lose 94 -> loss too big, skipped.
    m = M(mk("T46", "greater", 46, None, 7, 6, label="46° or above"))
    assert hedge.odds_ideas("EV", "C", [m], {"T46": 0.05}, Ws()) == []


def test_negative_numbers_read_right() -> None:
    assert hedge.num_value("-0.5%".rstrip("%")) == -0.5
    assert hedge.num_value("\u2212$2") == -2.0 and hedge.num_value("-$7.00") == -7.0
    # CPI "Above -0.1%" YES 87c + "Above -0.5%" NO 3c is NOT a lock (both lose between).
    ms = [M(mk("A", "greater", -0.1, None, 87, 85, label="Above -0.1%")),
          M(mk("B", "greater", -0.5, None, 98, 97, label="Above -0.5%"))]  # fmt: skip
    ideas = hedge.ladder_ideas("EV", "Economics", ms, 0.07)
    assert all(not (lg.ticker == "A" and lg.side.value == "yes") or len(i.legs) != 2
               or i.legs[1].ticker != "B" for i in ideas for lg in i.legs)  # fmt: skip
    groups = hedge.ladder_groups(ms)
    assert [m.ticker for _, m in groups[0][1]] == ["B", "A"]  # -0.5 below -0.1


# -- the full loop, paper --------------------------------------------------------------
def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, events: list[dict[str, Any]],
           books: dict[str, Any]) -> Any:  # fmt: skip
    eng = _eng(tmp_path)
    eng.results = {}

    async def get_all_events(**params: Any) -> list[dict[str, Any]]:
        return events

    async def get_orderbook(t: str) -> dict[str, Any]:
        return books[t]

    async def get_market(t: str) -> Market:
        return Market.model_validate({"ticker": t, "result": eng.results.get(t, "")})

    eng.client.get_all_events = get_all_events
    eng.client.get_orderbook = get_orderbook
    eng.client.get_market = get_market
    eng.ws.hedge_insured = False
    eng.ws.sure_contracts = 50
    eng.ws.hedge_locks = eng.ws.hedge_crypto = eng.ws.hedge_wx_daily = True  # off by default now
    eng.ws.hedge_max_days = 1.0
    return eng


class NoHttp:
    async def get(self, *a: Any, **k: Any) -> Resp:
        raise AssertionError("no coin prices needed")


def _books_from(ms: list[dict[str, Any]], size: int = 30) -> dict[str, Any]:
    # YES ask = 100 - best NO bid; NO ask = 100 - best YES bid.
    return {m["ticker"]: {"yes": [[m["yes_bid"], size]], "no": [[100 - m["yes_ask"], size]]} for m in ms}


def test_takes_bundle_sizes_to_what_is_there_and_settles(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    events = [{"event_ticker": "KXHIGHNY-X", "category": "Climate and Weather",
               "mutually_exclusive": True, "markets": WX},
              {"event_ticker": "SPORT", "category": "Sports", "markets": [WX[0]]}]  # fmt: skip
    eng = _setup(tmp_path, monkeypatch, events, _books_from(WX, size=30))
    asyncio.run(eng.hedge.cycle(NoHttp()))
    pos = list(eng.datalog.rows("hedge"))
    assert len(pos) == 1 and pos[0]["rule"] == "1a" and pos[0]["n"] == 30  # only 30 there, not 50
    assert len(json.loads(pos[0]["legs"])) == 4 and "locked profit" in pos[0]["profit_note"]
    seen = list(eng.datalog.rows("hedge_seen"))
    assert seen[0]["outcome"] == "taken" and seen[0]["category"] == "Climate and Weather"
    asyncio.run(eng.hedge.cycle(NoHttp()))  # same event: not bought twice
    assert len([r for r in eng.datalog.rows("hedge") if r["kind"] == "open"]) == 1
    eng.results = {"W-T42": "no", "W-B43.5": "yes", "W-B45.5": "no", "W-T47": "no"}
    asyncio.run(eng.hedge.cycle(NoHttp()))
    st = [r for r in eng.datalog.rows("hedge") if r["kind"] == "settle"][0]
    assert st["payout"] == 3000 and st["pnl"] == 3000 - pos[0]["cost_cents"] and st["pnl"] > 0
    board = hedge.scoreboard([dict(r) for r in eng.datalog.rows("hedge")])
    assert (board["settled"], board["wins"], board["open"]) == (1, 1, 0)
    assert eng.client.sent == []  # paper only


def test_live_book_kills_a_stale_deal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events = [{"event_ticker": "E", "category": "Climate and Weather", "mutually_exclusive": True,
               "markets": WX}]  # fmt: skip
    books = _books_from(WX)
    books["W-T47"] = {"yes": [[20, 30]], "no": [[60, 30]]}  # real YES ask is 40c, not 22c
    eng = _setup(tmp_path, monkeypatch, events, books)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert list(eng.datalog.rows("hedge")) == []
    assert list(eng.datalog.rows("hedge_seen"))[0]["outcome"] == "gone (live book worse)"


def test_empty_leg_means_no_trade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events = [{"event_ticker": "E", "category": "Climate and Weather", "mutually_exclusive": True,
               "markets": WX}]  # fmt: skip
    books = _books_from(WX)
    books["W-T42"] = {"yes": [[18, 30]], "no": []}  # nobody selling YES
    eng = _setup(tmp_path, monkeypatch, events, books)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert list(eng.datalog.rows("hedge")) == []
    assert "gone" in list(eng.datalog.rows("hedge_seen"))[0]["outcome"]


def test_coin_of_only_price_series() -> None:
    assert hedge.coin_of("KXBTCD") == "BTC" and hedge.coin_of("KXETH") == "ETH"
    assert hedge.coin_of("KXBTC15M") is None and hedge.coin_of("KXHIGHNY") is None
    assert hedge.coin_of("KXSOLAR") is None  # solar power, not Solana
    assert hedge.coin_of("KXSOLMAXH") is None  # hourly high, not the closing price
    assert hedge.coin_of("KXBTCD", "Financials") is None


def _pair(a: str, b: str, ya: int = 40, yb_hard: int = 50) -> list[Market]:
    return [M(mk("A", "greater", 1, None, ya, ya - 2, label=a)),
            M(mk("B", "greater", 2, None, yb_hard + 2, yb_hard, label=b))]  # fmt: skip


@pytest.mark.parametrize("a,b", [
    ("BC Samara wins by over 6.5 points", "CSKA Moscow wins by over 10.5 points"),  # two teams
    ("Los Angeles", "New Orleans"),  # two cities
    ("De'Von Achane: 293+ total points", "Jaxon Smith-Njigba: 326+ total points"),  # two players
    ("Before Dec 31, 2026", "Before Dec 31, 2029"),  # dates
    ("Before 2027", "Before 2030"),
    ("6", "5"),  # bare numbers: no direction
])
def test_not_a_ladder(a: str, b: str) -> None:
    assert hedge.ladder_ideas("EV", "Sports", _pair(a, b), 0.07) == []


def test_same_team_spread_is_a_ladder() -> None:
    ms = _pair("CSKA Moscow wins by over 6.5 points", "CSKA Moscow wins by over 10.5 points")
    ideas = hedge.ladder_ideas("EV", "Sports", ms, 0.07)
    assert [(lg.ticker, lg.side.value) for lg in ideas[0].legs] == [("A", "yes"), ("B", "no")]


def test_different_close_times_are_not_one_ladder() -> None:
    a, b = mk("A", "greater", 100, None, 40, 38), mk("B", "greater", 101, None, 52, 50)
    b["close_time"] = (NOW + timedelta(hours=4)).isoformat()
    assert hedge.ladder_ideas("EV", "Crypto", [M(a), M(b)], 0.07) == []


def test_skips_markets_closing_after_one_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    far = [dict(x, close_time=(NOW + timedelta(days=3)).isoformat()) for x in WX]
    events = [{"event_ticker": "E", "category": "Climate and Weather", "mutually_exclusive": True,
               "markets": far}]  # fmt: skip
    eng = _setup(tmp_path, monkeypatch, events, _books_from(far))
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert list(eng.datalog.rows("hedge")) == [] and eng.hedge.status["events"] == 0
    eng.ws.hedge_max_days = 7.0
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert len(list(eng.datalog.rows("hedge"))) == 1


def test_hourly_temp_odds_from_live_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kalshi_bot.weather.markets import HOURLY

    series = next(iter(HOURLY))
    close = (NOW + timedelta(minutes=40)).replace(minute=55, second=0, microsecond=0)
    ms = [mk(f"{series}-X-T{v}", "greater", v, None, ya, ya - 2, ev=f"{series}-X", label=f"{v}° or above")
          for v, ya in ((70, 97), (72, 60), (74, 40))]  # fmt: skip
    for x in ms:
        x["close_time"] = close.isoformat()
    events = [{"event_ticker": f"{series}-X", "series_ticker": series, "category": "Climate and Weather",
               "markets": ms}]  # fmt: skip
    eng = _setup(tmp_path, monkeypatch, events, _books_from(ms))
    eng.ws.hedge_insured = True
    eng.ws.hedge_singles = True  # singles are off by default now

    async def hourly_index(s: str, now: Any) -> tuple[float, float]:
        return (71.0, 3.0)

    async def nws_grid(place: Any) -> None:
        return None

    eng.hourly_index = hourly_index
    eng.nws_grid = nws_grid
    eng.obs_icao = _readings([71.0, 71.0, 71.0])  # steady
    probs, src = asyncio.run(eng.hedge._weather_probs(events[0], f"{series}-X",
                                                      [M(x) for x in ms], NOW))  # fmt: skip
    t = {k.rsplit("-", 1)[1]: v for k, v in probs.items()}
    assert t["T70"] > 0.6 > t["T72"] > t["T74"] and "now 71.0F" in src
    asyncio.run(eng.hedge.cycle(NoHttp()))
    pos = [r for r in eng.datalog.rows("hedge") if r["rule"] == "4"]
    assert pos and "now 71.0F" in pos[0]["note"]  # e.g. NO on "74 or above" at 62c


def test_daily_high_odds_use_the_forecast_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kalshi_bot.weather import model

    eng = _setup(tmp_path, monkeypatch, [], {})
    st = eng.stations[0]
    et = f"{st.high_series}-26DEC20"
    ms = [M(mk(f"{et}-B44.5", "between", 44, 45, 30, 28, ev=et, label="44° to 45°")),
          M(mk(f"{et}-B46.5", "between", 46, 47, 30, 28, ev=et, label="46° to 47°"))]  # fmt: skip

    class Res:
        mean = 44.8

        def prob(self, br: Any) -> float:
            return 0.8 if br.lo is not None and br.lo < 45 else 0.1

    async def forecast(s: Any) -> object:
        return object()

    async def observations(s: Any, now: Any) -> list[Any]:
        return []

    eng.forecast = forecast
    eng.observations = observations
    monkeypatch.setattr(model, "build_distribution", lambda *a, **k: Res())
    probs, src = asyncio.run(eng.hedge._weather_probs({"series_ticker": st.high_series}, et, ms, NOW))
    assert probs == {f"{et}-B44.5": 0.8, f"{et}-B46.5": 0.1} and "44.8F" in src


def test_coin_trade_logs_its_math(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kalshi_bot.weather import analyst
    from kalshi_bot.weather.analyst import Candle

    lo = mk("KXBTCD-X-T99990", "greater", 99_990, None, 90, 75, ev="KXBTCD-X")
    hi = mk("KXBTCD-X-T100010", "greater", 100_010, None, 15, 13, ev="KXBTCD-X")
    events = [{"event_ticker": "KXBTCD-X", "series_ticker": "KXBTCD", "category": "Crypto",
               "markets": [lo, hi]}]  # fmt: skip
    eng = _setup(tmp_path, monkeypatch, events, _books_from([lo, hi], size=50))
    eng.ws.hedge_insured = True
    eng.ws.hedge_singles = True  # singles are off by default now
    eng.ws.hedge_crypto_odds, eng.ws.hedge_swing = True, False  # old rule-4 crypto path
    calls: list[int] = []

    async def candles(http: Any, coin: str, gran: int, count: int, now: Any) -> list[Candle]:
        calls.append(gran)
        step = 0.0001 if gran == 60 else 0.0001 * 5 ** 0.5  # same speed a minute both ways
        return [Candle(i, 0, 0, 0, 100_000 * (1 + step * (1 if i % 2 else -1)), 1) for i in range(count)]

    async def live(http: Any, coin: str) -> float:
        return 100_000.0

    monkeypatch.setattr(analyst, "fetch_candles", candles)
    monkeypatch.setattr(analyst, "fetch_live", live)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert sorted(set(calls)) == [60, 300]  # last 2 hours and last 24 hours
    pos = [r for r in eng.datalog.rows("hedge") if r["rule"] == "4"]
    assert pos, "expected a crypto bet"
    r = pos[0]
    assert r["coin_price"] == 100_000.0 and r["minutes_left"] > 0
    assert r["sigma_2h"] == pytest.approx(r["sigma_24h"], rel=0.05)
    assert r["move_expected_pct"] > 0 and "implied_hole" in r
    seen = [x for x in eng.datalog.rows("hedge_seen") if x["rule"] == "4"]
    assert seen[0]["sigma_min"] == r["sigma_min"]


# -- rule 5: Bitcoin swing ----------------------------------------------------------------
def _ladder(price: float, swing: float, levels: list[float], spread: int = 1,
            mins: float = 50) -> list[dict[str, Any]]:  # fmt: skip
    """A fair ladder for a market that expects a ``swing`` (log) move."""
    from statistics import NormalDist

    close = (NOW + timedelta(minutes=mins)).isoformat()
    out = []
    for lv in levels:
        q = NormalDist().cdf(math.log(price / lv) / swing)
        c = max(2, min(98, round(100 * q)))
        d = mk(f"KXBTCD-X-T{lv:.0f}", "greater", lv, None, c + spread, c - spread, ev="KXBTCD-X")
        d["close_time"] = close
        out.append(d)
    return out


LEVELS = [99_000 + 200 * i for i in range(11)]  # 99,000 .. 101,000


class SW(Ws):
    hedge_swing_gap, hedge_max_loss_x, hedge_min_ev_cents = 0.25, 3.0, 2.0


def test_reads_the_markets_swing_from_the_ladder() -> None:
    ms = [M(x) for x in _ladder(100_000, 0.004, LEVELS)]
    assert hedge.implied_swing(ms, 100_000) == pytest.approx(0.004, rel=0.15)


def test_outside_inside_or_nothing() -> None:
    ms = [M(x) for x in _ladder(100_000, 0.004, LEVELS)]
    s, ideas = hedge.swing_ideas("E", ms, 100_000, 0.012, 0.004, SW())  # moves 3x more than priced
    assert s == "outside" and ideas
    assert all(i.legs[0].side.value == "yes" and i.extra["structure"] == "outside" for i in ideas)
    s, ideas = hedge.swing_ideas("E", ms, 100_000, 0.0013, 0.004, SW())  # 3x less
    assert s == "inside" and ideas and ideas[0].extra["pay_in"] == 200
    s, ideas = hedge.swing_ideas("E", ms, 100_000, 0.0042, 0.004, SW())  # about the same
    assert (s, ideas) == ("no gap", [])


def _btc_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real_step: float,
               mins: float = 50) -> Any:  # fmt: skip
    from kalshi_bot.weather import analyst
    from kalshi_bot.weather.analyst import Candle

    lad = _ladder(100_000, 0.004, LEVELS, mins=mins)
    events = [{"event_ticker": "KXBTCD-X", "series_ticker": "KXBTCD", "category": "Crypto",
               "markets": lad}]  # fmt: skip
    eng = _setup(tmp_path, monkeypatch, events, _books_from(lad, size=50))
    eng.ws.hedge_insured = True
    eng.ws.hedge_singles = True  # singles are off by default now
    eng.ws.hedge_swing = True
    eng.price = 100_000.0

    async def candles(http: Any, coin: str, gran: int, count: int, now: Any) -> list[Candle]:
        step = real_step * (1 if gran == 60 else 5 ** 0.5)
        return [Candle(i, 0, 0, 0, 100_000 * (1 + step * (1 if i % 2 else -1)), 1) for i in range(count)]

    async def live(http: Any, coin: str) -> float:
        return eng.price

    monkeypatch.setattr(analyst, "fetch_candles", candles)
    monkeypatch.setattr(analyst, "fetch_live", live)
    return eng


def test_takes_outside_pair_and_logs_the_swing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Market prices a 0.4% move; Bitcoin is really moving ~0.0012/min * sqrt(50) ~ 0.85%.
    eng = _btc_setup(tmp_path, monkeypatch, 0.0006)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    pos = [r for r in eng.datalog.rows("hedge") if r["rule"] == "5"]
    assert len(pos) == 1 and "outside pair" in pos[0]["profit_note"]
    sw = json.loads(pos[0]["swing"])
    assert sw["structure"] == "outside" and sw["lo"] < 100_000 < sw["hi"]
    assert pos[0]["ratio"] > 1.25 and pos[0]["implied_pct"] == pytest.approx(0.4, rel=0.2)
    seen = [r for r in eng.datalog.rows("hedge_seen") if r["rule"] == "5" and r["legs"] == 0]
    assert seen and seen[0]["outcome"].startswith("outside")


def test_no_gap_no_bet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _btc_setup(tmp_path, monkeypatch, 0.004 / (2 * math.sqrt(50)))  # moves exactly as priced
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert [r for r in eng.datalog.rows("hedge") if r["rule"] == "5"] == []
    seen = [r for r in eng.datalog.rows("hedge_seen") if r["rule"] == "5"]
    assert seen[0]["outcome"] == "skip: no gap"


def test_never_enters_late(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _btc_setup(tmp_path, monkeypatch, 0.0006, mins=15)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert [r for r in eng.datalog.rows("hedge") if r["rule"] == "5"] == []


def test_takes_profit_when_a_level_breaks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _btc_setup(tmp_path, monkeypatch, 0.0006)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    pos = [r for r in eng.datalog.rows("hedge") if r["rule"] == "5"][0]
    yes_leg = json.loads(pos["legs"])[0]["ticker"]
    eng.client.get_orderbook = _books_async({yes_leg: {"yes": [[95, 50]], "no": [[3, 50]]}}, eng)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    close = [r for r in eng.datalog.rows("hedge") if r["kind"] == "close"]
    assert close and close[0]["note"].startswith("take profit") and close[0]["pnl"] > 0
    assert [r for r in eng.hedge.open.values() if r["rule"] == "5"] == []  # sold, and no re-entry


def test_gets_out_late_in_the_losing_zone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _btc_setup(tmp_path, monkeypatch, 0.0006)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    pos = [r for r in eng.datalog.rows("hedge") if r["rule"] == "5"][0]
    eng.now_fn = lambda: NOW + timedelta(minutes=42)  # 8 minutes left, BTC still inside
    asyncio.run(eng.hedge.cycle(NoHttp()))
    close = [r for r in eng.datalog.rows("hedge") if r["kind"] == "close"]
    assert close and "losing zone" in close[0]["note"] and close[0]["id"] == pos["id"]
    board = hedge.scoreboard([dict(r) for r in eng.datalog.rows("hedge")])
    assert board["settled"] == 1 and board["open"] == 0


def _books_async(over: dict[str, Any], eng: Any) -> Any:
    old = eng.client.get_orderbook

    async def get(t: str) -> dict[str, Any]:
        return over[t] if t in over else await old(t)

    return get


def test_skips_bets_the_market_is_very_sure_we_lose() -> None:
    # Tonight's LA bets: market 93-99% sure of the other side. Our odds said ~12%: skip.
    m = M(mk("T59", "greater", 59, None, 99, 98, label="59° or above"))  # NO costs 2c
    assert hedge.odds_ideas("EV", "C", [m], {"T59": 0.10}, Ws()) == []
    pair = [M(mk("T55", "greater", 55, None, 98, 97, label="55° or above")),
            M(mk("T56", "greater", 56, None, 4, 3, label="56° or above"))]  # fmt: skip
    ideas = hedge.odds_ideas("EV", "C", pair, {"T55": 0.5, "T56": 0.4}, Ws())
    assert [i for i in ideas if len(i.legs) == 2] == []



# -- hourly focus (singles on our side, pairs daytime / no LA, change cap, defaults) --------
def test_single_only_when_reading_already_wins() -> None:
    lad = [M(mk("T49", "greater", 49.99, None, 60, 58, label="50° or above"))]
    # Reading 50.0 is already "50 or above": NO needs it to drop -> not allowed; YES allowed.
    ideas = hedge.odds_ideas("E", "C", lad, {"T49": 0.97}, Ws(), reading=50.0, on_our_side=True)
    assert all(lg.side.value == "yes" for i in ideas for lg in i.legs)
    ideas = hedge.odds_ideas("E", "C", lad, {"T49": 0.03}, Ws(), reading=50.0, on_our_side=True)
    assert ideas == []  # our odds like NO, but the reading says YES right now
    ideas = hedge.odds_ideas("E", "C", lad, {"T49": 0.03}, Ws(), reading=48.6, on_our_side=True)
    assert [lg.side.value for i in ideas for lg in i.legs] == ["no"]
    assert hedge.odds_ideas("E", "C", lad, {"T49": 0.03}, Ws(), reading=None, on_our_side=True) == []


def test_pairs_daytime_and_not_la(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _setup(tmp_path, monkeypatch, [], {})
    noon_ct = NOW.replace(hour=18, minute=0)  # 12:00 Central
    night_ct = NOW.replace(hour=8, minute=0)  # 02:00 Central
    assert eng.hedge._pairs_ok("KXTEMPNYCHS", noon_ct)
    assert not eng.hedge._pairs_ok("KXTEMPNYCHS", night_ct)
    assert not eng.hedge._pairs_ok("KXTEMPLAXHS", noon_ct)


def test_defaults_are_hourly_weather_only() -> None:
    from kalshi_bot.weather.settings import WeatherSettings

    ws = WeatherSettings()
    assert ws.hedge_wx_hourly and ws.hedge_single_on_our_side
    assert not (ws.hedge_wx_daily or ws.hedge_crypto or ws.hedge_locks or ws.hedge_swing)
    assert ws.hedge_wx_max_change == 1.0 and ws.hedge_pair_skip_series == ["KXTEMPLAXHS"]
    assert (ws.hedge_pair_start_hour, ws.hedge_pair_end_hour) == (6, 20)


def test_forecast_change_capped_at_one_degree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kalshi_bot.weather.markets import HOURLY

    series = "KXTEMPNYCHS"
    close = (NOW + timedelta(minutes=40)).replace(minute=55, second=0, microsecond=0)
    m = mk(f"{series}-X-T56", "greater", 55.99, None, 50, 48, ev=f"{series}-X", label="56° or above")
    m["close_time"] = close.isoformat()
    eng = _setup(tmp_path, monkeypatch, [], {})

    async def hourly_index(s: str, now: Any) -> tuple[float, float]:
        return (52.0, 3.0)

    class Grid:
        def temp_at(self, t: Any) -> float:
            return 50.0 if t <= NOW else 56.0  # forecast says +6F this hour

    async def nws_grid(place: Any) -> Grid:
        return Grid()

    eng.hourly_index, eng.nws_grid = hourly_index, nws_grid
    eng.ws.hedge_wx_need_trend = False  # no readings: the old capped-forecast path
    eng.obs_icao = _readings([])
    _, src = asyncio.run(eng.hedge._weather_probs({"series_ticker": series}, f"{series}-X", [M(m)], NOW))
    assert "~53.0F" in src  # 52 now + at most 1F, not +3 (half of 6)
    assert eng.hedge.readings[f"{series}-X"] == 52.0
    assert series in HOURLY


# -- live trading (real orders) ------------------------------------------------------------
def _live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fills: dict[str, int] | None = None,
          start: dict[str, int] | None = None) -> Any:  # fmt: skip
    events = [{"event_ticker": "E", "category": "Climate and Weather", "mutually_exclusive": True,
               "markets": WX}]  # fmt: skip
    eng = _setup(tmp_path, monkeypatch, events, _books_from(WX, size=30))
    return _go_live(eng, fills, start)


def _go_live(eng: Any, fills: dict[str, int] | None = None,
             start: dict[str, int] | None = None) -> Any:  # fmt: skip
    from kalshi_bot.exchange.models import Order, Position

    eng.mode = "live"
    eng.ws.hedge_live, eng.ws.hedge_live_contracts = True, 5
    eng.ws.hedge_live_daily_loss_cents, eng.ws.hedge_live_max_open_cents = 2_500, 5_000
    eng.ws.ai_sell_check_delay = 0
    eng.acct = dict(start or {})
    eng.orders = []
    script = dict(fills or {})

    async def create_order(o: Any) -> Order:
        n = min(o.count, script.get(f"{o.action.value}:{o.ticker}", o.count))
        sign = 1 if o.side.value == "yes" else -1
        eng.acct[o.ticker] = eng.acct.get(o.ticker, 0) + (n if o.action.value == "buy" else -n) * sign
        eng.orders.append((o.action.value, o.ticker, o.side.value, o.count, o.yes_price or o.no_price, n))
        return Order.model_validate({"order_id": str(len(eng.orders)), "ticker": o.ticker, "fill_count": n,
                                     "outcome_fill_price": o.yes_price or o.no_price})

    async def get_positions(**params: Any) -> list[Position]:
        t = params.get("ticker")
        return [Position(ticker=k, position=v) for k, v in eng.acct.items() if v and (t is None or k == t)]

    eng.client.create_order = create_order
    eng.client.get_positions = get_positions
    return eng


def test_paper_unless_live_flag_and_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _live(tmp_path, monkeypatch)
    eng.mode = "paper"  # --live not given: hedge_live alone does nothing
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert eng.orders == [] and list(eng.datalog.rows("hedge"))[0]["mode"] == "paper"


def test_live_buys_every_leg_at_the_checked_price(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _live(tmp_path, monkeypatch)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    buys = [o for o in eng.orders if o[0] == "buy"]
    assert len(buys) == 4 and all(o[3] == 5 for o in buys)  # 5 contracts each, not 50
    asks = {m["ticker"]: m["yes_ask"] for m in WX}
    assert all(o[4] == asks[o[1]] for o in buys)  # limit at the checked ask, never higher
    pos = [r for r in eng.datalog.rows("hedge") if r["kind"] == "open"]
    assert len(pos) == 1 and pos[0]["mode"] == "live" and pos[0]["n"] == 5
    assert not [o for o in eng.orders if o[0] == "sell"]


def test_half_filled_hedge_sells_the_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _live(tmp_path, monkeypatch, fills={"buy:W-B43.5": 2})
    asyncio.run(eng.hedge.cycle(NoHttp()))
    buys = [o for o in eng.orders if o[0] == "buy"]
    assert [o[3] for o in buys] == [5, 5, 2, 2]  # later legs only buy what can be matched
    sells = [o for o in eng.orders if o[0] == "sell"]
    assert [(o[1], o[5]) for o in sells] == [("W-T42", 3)]  # the 3 extra of leg 1
    rows = list(eng.datalog.rows("hedge"))
    main = [r for r in rows if r["kind"] == "open" and "unwind" not in r["id"]][0]
    assert main["n"] == 2
    unwind = [r for r in rows if "unwind" in r["id"] and r["kind"] == "close"]
    assert unwind and unwind[0]["pnl"] < 0  # costs a little (spread + fees)
    assert all(abs(v) == 2 for v in eng.acct.values())  # only matched sets left


def test_first_leg_misses_nothing_else_bought(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _live(tmp_path, monkeypatch, fills={"buy:W-T42": 0})
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert [o[1] for o in eng.orders] == ["W-T42"]
    assert [r for r in eng.datalog.rows("hedge")] == []
    assert any("didn't fill" in r["outcome"] for r in eng.datalog.rows("hedge_seen"))


def test_live_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _live(tmp_path, monkeypatch, start={"W-B45.5": 3})  # already holding a leg
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert eng.orders == []
    assert "already holding" in list(eng.datalog.rows("hedge_seen"))[0]["outcome"]
    eng = _live(tmp_path / "b", monkeypatch)
    eng.ws.hedge_live_max_open_cents = 100  # $1 cap
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert eng.orders == [] and "too much money" in list(eng.datalog.rows("hedge_seen"))[0]["outcome"]
    eng = _live(tmp_path / "c", monkeypatch)
    eng.datalog.write("hedge", id="x", kind="settle", mode="live", pnl=-3000)
    day = list(eng.datalog.rows("hedge"))[0]["t"][:10]
    assert eng.hedge.live_lost_today(__import__("datetime").datetime.fromisoformat(day + "T12:00:00+00:00")) == 3000
    monkeypatch.setattr(eng.hedge, "live_lost_today", lambda now: 3000)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert eng.orders == [] and "daily loss" in eng.hedge.status["error"]



def test_no_money_limits_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kalshi_bot.weather.settings import WeatherSettings

    ws = WeatherSettings()
    assert (ws.hedge_live_contracts, ws.hedge_live_daily_loss_cents, ws.hedge_live_max_open_cents) == (0, 0, 0)
    eng = _live(tmp_path, monkeypatch)
    eng.ws.hedge_live_contracts = eng.ws.hedge_live_daily_loss_cents = eng.ws.hedge_live_max_open_cents = 0
    eng.ws.sure_contracts = 20
    monkeypatch.setattr(eng.hedge, "live_lost_today", lambda now: 999_999)  # big loss: no stop
    asyncio.run(eng.hedge.cycle(NoHttp()))
    buys = [o for o in eng.orders if o[0] == "buy"]
    assert buys and all(o[3] == 20 for o in buys)  # SURE_CONTRACTS size, no cap



# -- hourly trend from station readings ---------------------------------------------------
def _readings(temps: list[float], every_min: int = 30) -> Any:
    """Fake obs_icao: ``temps`` oldest first, one every ``every_min``, last one ~5 min ago."""
    from kalshi_bot.weather.observations import ObsReading

    n = len(temps)
    rs = [ObsReading(NOW - timedelta(minutes=5 + every_min * (n - 1 - i)), "inst", t, t)
          for i, t in enumerate(temps)]  # fmt: skip

    async def obs_icao(icao: str, now: Any) -> list[Any]:
        return rs

    return obs_icao


def test_trend_per_hour() -> None:
    pts = [(NOW + timedelta(minutes=30 * i), 50 - 2.25 * i) for i in range(5)]  # -4.5F/hr
    assert hedge.trend_per_hour(pts) == pytest.approx(-4.5)
    assert hedge.trend_per_hour(pts[:1]) is None
    assert hedge.trend_per_hour([(NOW, 50.0), (NOW + timedelta(minutes=20), 49.0)]) is None  # too short


def _chicago(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, now_t: float, trend: list[float],
             level: float, ya: int) -> Any:  # fmt: skip
    series = "KXTEMPCHIHS"
    close = (NOW + timedelta(minutes=55)).isoformat()
    m = mk(f"{series}-X-T{level - 0.01}", "greater", level - 0.01, None, ya, ya - 2, ev=f"{series}-X",
           label=f"{level:.0f}° or above")  # fmt: skip
    m["close_time"] = close
    far = mk(f"{series}-X-T{level + 19.99}", "greater", level + 19.99, None, 2, 1, ev=f"{series}-X",
             label=f"{level + 20:.0f}° or above")  # fmt: skip
    far["close_time"] = close  # real hourly events have several levels
    events = [{"event_ticker": f"{series}-X", "series_ticker": series, "category": "Climate and Weather",
               "markets": [m, far]}]  # fmt: skip
    eng = _setup(tmp_path, monkeypatch, events, _books_from([m, far], size=50))
    eng.ws.hedge_insured = True
    eng.ws.hedge_singles = True  # singles are off by default now

    async def hourly_index(s: str, now: Any) -> tuple[float, float]:
        return (now_t, 3.0)

    async def nws_grid(place: Any) -> None:
        return None

    eng.hourly_index, eng.nws_grid, eng.obs_icao = hourly_index, nws_grid, _readings(trend)
    return eng


def test_cold_front_no_bet_on_staying_above(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Tonight's Chicago 7pm: 46F now, falling ~4.5F/hr; YES "42 or above" at 22c. Old bot took it.
    eng = _chicago(tmp_path, monkeypatch, 46.0, [55.0, 52.75, 50.5, 48.25, 46.0], 42, 22)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert [r for r in eng.datalog.rows("hedge") if '"side": "yes"' in r["legs"] and "T41.99" in r["legs"]] == []
    assert eng.hedge.readings["KXTEMPCHIHS-X"] == 46.0  # it did look


def test_steady_temp_still_bets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Temperature has held at 46F: staying above 42 is a good bet at 70c.
    eng = _chicago(tmp_path, monkeypatch, 46.0, [46.2, 45.9, 46.1, 46.0, 46.0], 42, 70)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    pos = [r for r in eng.datalog.rows("hedge") if "T41.99" in r["legs"]]
    assert pos and "moving" in pos[0]["note"] and '"side": "yes"' in pos[0]["legs"]


def test_no_trend_no_bet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _chicago(tmp_path, monkeypatch, 46.0, [46.0], 42, 22)  # one reading: can't tell direction
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert list(eng.datalog.rows("hedge")) == [] and eng.hedge.status["odds_events"] == 0


# -- "why no bet" log ------------------------------------------------------------------------
def test_why_no_bet_logged_for_cold_front(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _chicago(tmp_path, monkeypatch, 46.0, [55.0, 52.75, 50.5, 48.25, 46.0], 42, 22)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    looks = list(eng.datalog.rows("hedge_look"))
    assert len(looks) == 1 and looks[0]["city"] == "Chicago"
    note = looks[0]["note"]
    assert "moving -4.5F/hr" in note and "checked" in note and "closest:" in note
    asyncio.run(eng.hedge.cycle(NoHttp()))  # same picture a moment later: not logged again
    assert len(list(eng.datalog.rows("hedge_look"))) == 1


def test_why_no_bet_logged_when_no_trend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _chicago(tmp_path, monkeypatch, 46.0, [46.0], 42, 22)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    note = list(eng.datalog.rows("hedge_look"))[0]["note"]
    assert note.startswith("skipped:") and "trend" in note


def test_why_shows_on_dashboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kalshi_bot.weather.dashboard import _ai_data

    eng = _chicago(tmp_path, monkeypatch, 46.0, [46.2, 45.9, 46.1, 46.0, 46.0], 42, 70)
    eng.ws.hedge = True
    asyncio.run(eng.hedge.cycle(NoHttp()))
    d = _ai_data(eng)["hedge"]
    assert [r["city"] for r in d["why"]] == ["Chicago"] and "passed" in d["why"][0]["note"]
    assert d["bets"]  # the bet itself still shows


# -- pairs only by default + buying up the prices -------------------------------------------
def _ins_pair(p_hole: float = 0.05) -> Any:
    return hedge.Idea("4", "E", "C", [hedge.Leg("A", Side.YES, 59, label="YES 83° or above"),
                                      hedge.Leg("B", Side.NO, 1, label="NO 82° or above")],
                      100, "insured pair", p_hole=p_hole)  # fmt: skip


LADDERS = [[(59, 10), (62, 20), (70, 50), (80, 50)], [(1, 500)]]


def test_buy_deeper_stops_at_the_first_price_that_breaks_the_rules() -> None:
    idea = _ins_pair()
    # 59, 62 and 70c all still pass; at 80c the loss would be over 3x the win.
    assert hedge.buy_deeper(idea, LADDERS, Ws()) == 80
    idea = _ins_pair()
    n = hedge.buy_deeper(idea, LADDERS, Ws(), max_n=50)
    assert n == 50 and idea.legs[0].fills == [(59, 10), (62, 20), (70, 20)]
    assert idea.legs[0].limit == 70 and idea.legs[0].price == 65  # average paid
    assert idea.legs[1].fills == [(1, 50)] and idea.legs[1].limit == 1
    exact = (590 + fee_cents(59, 10) + 1240 + fee_cents(62, 20) + 1400 + fee_cents(70, 20)
             + 50 + fee_cents(1, 50))  # fmt: skip
    assert idea.cost(50, 0.07) == exact


def test_buy_deeper_dollar_cap_never_overspends() -> None:
    idea = _ins_pair()
    n = hedge.buy_deeper(idea, LADDERS, Ws(), max_cents=2_000)
    assert n == 31 and idea.cost(n, 0.07) <= 2_000
    for cap in (100, 777, 1_234, 5_000):
        idea = _ins_pair()
        n = hedge.buy_deeper(idea, LADDERS, Ws(), max_cents=cap)
        assert idea.cost(n, 0.07) <= cap and n > 0


def test_buy_deeper_nothing_when_top_price_already_fails() -> None:
    assert hedge.buy_deeper(_ins_pair(), [[(80, 50)], [(1, 50)]], Ws()) == 0
    assert hedge.buy_deeper(_ins_pair(), [[], [(1, 50)]], Ws()) == 0
    assert hedge.buy_deeper(_ins_pair(p_hole=0.6), LADDERS, Ws()) == 0  # expected loss


def test_ask_levels_from_book() -> None:
    book = {"yes": [[68, 50]], "no": [[30, 5], [29, 10], [25, 100]]}
    assert hedge.ask_levels(book, Side.YES) == [(70, 5), (71, 10), (75, 100)]
    assert hedge.ask_levels(book, Side.NO) == [(32, 50)]
    assert hedge.ask_levels(None, Side.YES) == []


def test_singles_off_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kalshi_bot.weather.settings import WeatherSettings

    assert WeatherSettings().hedge_singles is False and WeatherSettings().hedge_buy_deeper is True
    assert WeatherSettings().hedge_dollars == 0
    eng = _chicago(tmp_path, monkeypatch, 46.0, [46.2, 45.9, 46.1, 46.0, 46.0], 42, 70)
    eng.ws.hedge_singles = False
    asyncio.run(eng.hedge.cycle(NoHttp()))
    singles = [r for r in eng.datalog.rows("hedge") if len(json.loads(r.get("legs") or "[]")) == 1]
    assert singles == []
    assert "singles off" in next(iter(eng.datalog.rows("hedge_look")))["note"]


DEEP = {"yes": [[68, 50]], "no": [[30, 5], [29, 10], [25, 100]]}  # YES: 5 @70, 10 @71, 100 @75


def test_buys_up_the_prices_on_paper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _chicago(tmp_path, monkeypatch, 46.0, [46.2, 45.9, 46.1, 46.0, 46.0], 42, 70)
    t = "KXTEMPCHIHS-X-T41.99"
    eng.client.get_orderbook = _books_async({t: DEEP}, eng)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    pos = next(r for r in eng.datalog.rows("hedge") if t in r["legs"])
    leg = json.loads(pos["legs"])[0]
    # 5 at 70c + 10 at 71c; at 75c the loss would be more than 3x the win: stops at 15.
    assert pos["n"] == 15 and pos["wanted"] == 50 and leg["fills"] == [[70, 5], [71, 10]]
    assert pos["cost_cents"] == 350 + fee_cents(70, 5) + 710 + fee_cents(71, 10)
    b = hedge.bets([dict(r) for r in eng.datalog.rows("hedge")])[0]
    assert "avg (70-71¢)" in b["legs"][0] and b["wanted"] == 50


def test_dollar_cap_from_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _chicago(tmp_path, monkeypatch, 46.0, [46.2, 45.9, 46.1, 46.0, 46.0], 42, 70)
    t = "KXTEMPCHIHS-X-T41.99"
    eng.client.get_orderbook = _books_async({t: DEEP}, eng)
    eng.ws.hedge_dollars = 5.0
    asyncio.run(eng.hedge.cycle(NoHttp()))
    pos = next(r for r in eng.datalog.rows("hedge") if t in r["legs"])
    assert pos["cost_cents"] <= 500 and pos["n"] == 6 and pos["wanted"] == "$5.00"


def test_live_order_limit_is_the_highest_price_taken(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _chicago(tmp_path, monkeypatch, 46.0, [46.2, 45.9, 46.1, 46.0, 46.0], 42, 70)
    t = "KXTEMPCHIHS-X-T41.99"
    eng.client.get_orderbook = _books_async({t: DEEP}, eng)
    _go_live(eng)
    eng.ws.hedge_live_contracts = 50
    asyncio.run(eng.hedge.cycle(NoHttp()))
    buys = [o for o in eng.orders if o[0] == "buy" and o[1] == t]
    assert buys == [("buy", t, "yes", 15, 71, 15)]  # one order: 15 contracts, limit 71c, never 75c


# -- sell at 99c instead of waiting for settlement ----------------------------------------
A, B = "KXTEMPMIAH-26DEC2510-T59.99", "KXTEMPMIAH-26DEC2510-T58.99"  # this morning's Miami pair


def _held_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, books: dict[str, Any],
               mode: str = "paper", payout_min: int | None = None) -> Any:  # fmt: skip
    eng = _setup(tmp_path, monkeypatch, [], books)
    legs = [{"ticker": A, "side": "yes", "price": 1, "label": "YES 60° or above"},
            {"ticker": B, "side": "no", "price": 57, "label": "NO 59° or above"}]
    row = {"id": "p1", "kind": "open", "mode": mode, "rule": "4", "event": "KXTEMPMIAH-26DEC2510",
           "n": 50, "cost_cents": 2990, "legs": json.dumps(legs)}
    if payout_min is not None:
        row["payout_min"] = payout_min
    eng.datalog.write("hedge", **row)
    return eng


def _bid(price: int, n: int = 100) -> dict[str, Any]:  # someone bidding `price` for our NO
    return {"yes": [], "no": [[price, n]]}


def test_sells_the_leg_at_99_then_settles_the_rest(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _held_pair(tmp_path, monkeypatch, {A: {"yes": [], "no": []}, B: _bid(98)})
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert not [r for r in eng.datalog.rows("hedge") if r["kind"] == "sell"]  # 98c: hold
    eng.client.get_orderbook = _books_async({B: _bid(99)}, eng)  # NO 59+ now sells at 99c
    asyncio.run(eng.hedge.cycle(NoHttp()))
    s = [r for r in eng.datalog.rows("hedge") if r["kind"] == "sell"]
    assert len(s) == 1 and (s[0]["ticker"], s[0]["n"], s[0]["price"]) == (B, 50, 99)
    assert s[0]["payout"] == 50 * 99 - fee_cents(99, 50)
    asyncio.run(eng.hedge.cycle(NoHttp()))  # nothing left to sell
    assert len([r for r in eng.datalog.rows("hedge") if r["kind"] == "sell"]) == 1
    eng.results = {A: "no", B: "no"}  # settles: our YES leg loses, NO leg already sold
    asyncio.run(eng.hedge.cycle(NoHttp()))
    st = next(r for r in eng.datalog.rows("hedge") if r["kind"] == "settle")
    assert st["payout"] == 50 * 99 - fee_cents(99, 50) and st["pnl"] == st["payout"] - 2990
    b = hedge.bets([dict(r) for r in eng.datalog.rows("hedge")])[0]
    assert b["sold"] == ["sold 50 @99¢"] and b["pnl"] == st["pnl"]


def test_flip_after_selling_counts_other_leg(tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    eng = _held_pair(tmp_path, monkeypatch, {A: {"yes": [], "no": []}, B: _bid(99)})
    asyncio.run(eng.hedge.cycle(NoHttp()))
    eng.results = {A: "yes", B: "yes"}  # late flip: 60+ after all -> our YES leg pays
    asyncio.run(eng.hedge.cycle(NoHttp()))
    st = next(r for r in eng.datalog.rows("hedge") if r["kind"] == "settle")
    assert st["payout"] == 50 * 99 - fee_cents(99, 50) + 5000


def test_paper_sells_only_what_is_bid_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _held_pair(tmp_path, monkeypatch, {A: {"yes": [], "no": []}, B: _bid(99, n=20)})
    asyncio.run(eng.hedge.cycle(NoHttp()))
    asyncio.run(eng.hedge.cycle(NoHttp()))
    s = [r["n"] for r in eng.datalog.rows("hedge") if r["kind"] == "sell"]
    assert s == [20, 20]
    eng.hedge.__init__(eng)  # restart: remembers 40 sold
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert [r["n"] for r in eng.datalog.rows("hedge") if r["kind"] == "sell"] == [20, 20, 10]


def test_sell_at_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kalshi_bot.weather.settings import WeatherSettings

    assert WeatherSettings().hedge_sell_at == 99
    eng = _held_pair(tmp_path, monkeypatch, {A: {"yes": [], "no": []}, B: _bid(99)})
    eng.ws.hedge_sell_at = 0
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert not [r for r in eng.datalog.rows("hedge") if r["kind"] == "sell"]


def test_live_sell_order_never_below_99(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _held_pair(tmp_path, monkeypatch, {A: {"yes": [], "no": []}, B: _bid(99)}, mode="live")
    _go_live(eng)
    asyncio.run(eng.hedge.cycle(NoHttp()))
    sells = [o for o in eng.orders if o[0] == "sell"]
    assert sells and sells[0][1:5] == (B, "no", 50, 99)
    assert next(r for r in eng.datalog.rows("hedge") if r["kind"] == "sell")["mode"] == "live"


# -- never bet a pair whose losing zone holds our own forecast ------------------------------
def _gm(t: str, strike: float) -> Market:
    return Market.model_validate({"ticker": t, "strike_type": "greater", "floor_strike": strike})


def test_zone_problem_inside_always_skipped() -> None:
    lo, hi = _gm("T28.99", 28.99), _gm("T29.99", 29.99)  # loses only if it ends 29.xx
    assert "inside the losing zone" in hedge.zone_problem(lo, hi, 29.7, 0.0)  # Chicago noon today
    assert hedge.zone_problem(lo, hi, 31.4, 0.0) == ""
    assert hedge.zone_problem(lo, hi, None, 1.0) == ""
    assert "only 0.6F" in hedge.zone_problem(_gm("a", 31.99), _gm("b", 32.99), 31.4, 1.0)
    assert hedge.zone_problem(_gm("a", 31.99), _gm("b", 32.99), 30.9, 1.0) == ""


def test_pair_with_forecast_in_zone_is_skipped() -> None:
    # Chicago noon today: YES 30+ @4c + NO 29+ @59c, forecast 29.7F, our odds said 13% lose.
    lo = M(mk("T28.99", "greater", 28.99, None, 41, 40, label="29° or above"))
    hi = M(mk("T29.99", "greater", 29.99, None, 4, 3, label="30° or above"))
    probs = {"T28.99": 0.55, "T29.99": 0.42}
    log: list[dict[str, Any]] = []
    found = hedge.odds_ideas("EV", "C", [lo, hi], probs, Ws(), singles=False, forecast=29.7, log=log)
    assert found == []
    assert "inside the losing zone" in log[0]["fail"]
    assert hedge.odds_ideas("EV", "C", [lo, hi], probs, Ws(), singles=False)  # old way: taken


# -- morning warm-up rules + take profit --------------------------------------------------
def test_morning_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime, timezone

    eng = _setup(tmp_path, monkeypatch, [], {})
    at = lambda h: datetime(2026, 12, 26, h, 0, tzinfo=timezone.utc)  # noqa: E731
    assert eng.hedge._morning(at(13))  # 7am Central
    assert eng.hedge._morning(at(17)) and not eng.hedge._morning(at(18))  # 11am yes, noon no
    assert not eng.hedge._morning(NOW)  # 12:37pm Central
    eng.ws.hedge_morning_end_hour = 0
    assert not eng.hedge._morning(at(13))


def _hourly_probs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trend: list[float],
                  when: Any, grid: Any = None) -> str:  # fmt: skip
    from kalshi_bot.weather.markets import HOURLY

    series = next(iter(HOURLY))
    close = (when + timedelta(minutes=40)).replace(minute=55, second=0, microsecond=0)
    ms = [mk(f"{series}-X-T{v}", "greater", v, None, ya, ya - 2, ev=f"{series}-X",
             label=f"{v}° or above") for v, ya in ((70, 97), (72, 60), (74, 40))]  # fmt: skip
    for x in ms:
        x["close_time"] = close.isoformat()
    ev = {"event_ticker": f"{series}-X", "series_ticker": series, "markets": ms}
    eng = _setup(tmp_path, monkeypatch, [ev], _books_from(ms))

    async def hourly_index(s: str, now: Any) -> tuple[float, float]:
        return (trend[-1], 3.0)

    async def nws_grid(place: Any) -> Any:
        return grid

    eng.hourly_index, eng.nws_grid, eng.obs_icao = hourly_index, nws_grid, _readings(trend)
    _, src = asyncio.run(eng.hedge._weather_probs(ev, f"{series}-X", [M(x) for x in ms], when))
    return src


def test_morning_warm_up_floor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    morning = NOW - timedelta(hours=6)  # 6:37am Central
    src = _hourly_probs(tmp_path, monkeypatch, [71.0, 71.0, 71.0], morning)
    assert "moving +1.0F/hr (morning warm-up)" in src  # flat pre-dawn line: assume +1F/hr
    src = _hourly_probs(tmp_path / "b", monkeypatch, [71.0, 71.0, 71.0], NOW)
    assert "warm-up" not in src  # afternoon: as before
    src = _hourly_probs(tmp_path / "c", monkeypatch, [74.0, 73.0, 72.0, 71.0], morning)
    assert "warm-up" not in src  # a cooling morning (front) is left alone


def test_morning_market_check() -> None:
    # This morning's Miami pair: YES 60+ @48c + NO 59+ @15c -> the market put the hole at 37%.
    lo = M(mk("T58.99", "greater", 58.99, None, 86, 85, label="59° or above"))
    hi = M(mk("T59.99", "greater", 59.99, None, 48, 46, label="60° or above"))
    probs = {"T58.99": 0.70, "T59.99": 0.61}  # our odds: 9% hole
    log: list[dict[str, Any]] = []
    assert hedge.odds_ideas("EV", "C", [lo, hi], probs, Ws(), singles=False)  # afternoon: taken
    found = hedge.odds_ideas("EV", "C", [lo, hi], probs, Ws(), singles=False, max_against=0.30,
                             log=log)  # fmt: skip
    assert found == [] and "market 37% sure we lose" in log[0]["fail"]


def test_take_profit_sells_near_max(tmp_path: Path,
                                    monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    # Pair cost $29.90 for 50, pays $50 at least -> most it can make $20.10.
    eng = _held_pair(tmp_path, monkeypatch, {A: {"yes": [], "no": []}, B: _bid(90)},
                     payout_min=5000)
    eng.ws.hedge_take_profit = 0.8
    asyncio.run(eng.hedge.cycle(NoHttp()))  # NO at 90c locks $14.68 = 73%: hold
    assert not [r for r in eng.datalog.rows("hedge") if r["kind"] == "sell"]
    eng.client.get_orderbook = _books_async({B: _bid(95)}, eng)  # 95c locks $17.43 = 87%: sell
    asyncio.run(eng.hedge.cycle(NoHttp()))
    s = [r for r in eng.datalog.rows("hedge") if r["kind"] == "sell"]
    assert len(s) == 1 and (s[0]["ticker"], s[0]["n"], s[0]["price"]) == (B, 50, 95)
    assert "take profit" in s[0]["note"]
    eng.results = {A: "no", B: "yes"}  # it flipped into the hole after we sold: still +
    asyncio.run(eng.hedge.cycle(NoHttp()))
    st = next(r for r in eng.datalog.rows("hedge") if r["kind"] == "settle")
    assert st["pnl"] == 50 * 95 - fee_cents(95, 50) - 2990


def test_take_profit_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _held_pair(tmp_path, monkeypatch, {A: {"yes": [], "no": []}, B: _bid(95)},
                     payout_min=5000)
    from kalshi_bot.weather.settings import WeatherSettings

    assert WeatherSettings().hedge_take_profit == 0.0  # off by default: replay said hold
    eng.ws.hedge_sell_at = 0
    asyncio.run(eng.hedge.cycle(NoHttp()))
    assert not [r for r in eng.datalog.rows("hedge") if r["kind"] == "sell"]


def test_take_profit_live_order_at_the_bid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _held_pair(tmp_path, monkeypatch, {A: {"yes": [], "no": []}, B: _bid(95)}, mode="live",
                     payout_min=5000)  # fmt: skip
    _go_live(eng)
    eng.ws.hedge_take_profit = 0.8
    asyncio.run(eng.hedge.cycle(NoHttp()))
    sells = [o for o in eng.orders if o[0] == "sell"]
    assert sells and sells[0][1:5] == (B, "no", 50, 95)


class Grid:  # NWS hourly forecast: warms `rate` F an hour from `at`
    def __init__(self, at: Any, rate: float) -> None:
        self.at, self.rate = at, rate

    def temp_at(self, t: Any) -> float:
        return 70.0 + self.rate * (t - self.at).total_seconds() / 3600


def test_morning_uses_nws_warm_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    morning = NOW - timedelta(hours=6)
    src = _hourly_probs(tmp_path, monkeypatch, [71.0, 71.0, 71.0], morning, Grid(morning, 3.0))
    assert "moving +3.0F/hr (NWS warm-up +3.0F/hr)" in src  # NWS sees a fast warm-up today
    slow = Grid(morning, 0.2)
    src = _hourly_probs(tmp_path / "b", monkeypatch, [71.0, 71.0, 71.0], morning, slow)
    assert "(morning warm-up)" in src  # NWS slower than the floor: floor
    src = _hourly_probs(tmp_path / "c", monkeypatch, [71.0, 71.0, 71.0], NOW, Grid(NOW, 3.0))
    assert "warm-up" not in src  # afternoon: unchanged


def _exit_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reading: float,
                bid_yes: int, bid_no: int) -> Any:  # fmt: skip
    """Held Miami pair YES 60+ / NO 59+ (loses only at 59.xx), reading 40 min away."""
    close = (NOW + timedelta(minutes=40)).replace(minute=55, second=0, microsecond=0)
    ya, yb = {"yes": [[bid_yes, 100]], "no": []}, {"yes": [], "no": [[bid_no, 100]]}
    eng = _held_pair(tmp_path, monkeypatch, {A: ya, B: yb}, payout_min=5000)
    eng.ws.hedge_sell_at = 0
    ev = "KXTEMPMIAH-26DEC2510"
    mkts = {A: M(mk(A, "greater", 59.99, None, 50, 48, ev=ev, label="60° or above")),
            B: M(mk(B, "greater", 58.99, None, 50, 48, ev=ev, label="59° or above"))}
    for m in mkts.values():
        m.close_time, m.status = close.isoformat(), "active"

    async def get_market(t: str) -> Any:
        return mkts[t]

    async def hourly_index(s: str, now: Any) -> tuple[float, float]:
        return (reading, 3.0)

    async def nws_grid(place: Any) -> None:
        return None

    eng.client.get_market = get_market
    eng.hourly_index, eng.nws_grid, eng.obs_icao = hourly_index, nws_grid, _readings([reading] * 3)
    eng.hedge._rebuild()
    eng.ws.hedge_exit_model_weight = 0.6  # lean on our forecast so the test can see it act
    return eng


def test_smart_exit_watch_logs_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Reading sits at 59.5F, right in the hole; the market still bids YES 60+ at 92c.
    eng = _exit_setup(tmp_path, monkeypatch, 59.5, 92, 1)
    asyncio.run(eng.hedge._smart_exit(NOW))
    w = [r for r in eng.datalog.rows("hedge") if r["kind"] == "exit_watch"]
    assert len(w) == 1 and "would sell now" in w[0]["note"] and "loses if 59-60F" in w[0]["note"]
    assert not [r for r in eng.datalog.rows("hedge") if r["kind"] == "sell"]
    asyncio.run(eng.hedge._smart_exit(NOW))
    watched = [r for r in eng.datalog.rows("hedge") if r["kind"] == "exit_watch"]
    assert len(watched) == 1  # no repeats


def test_smart_exit_holds_a_clear_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _exit_setup(tmp_path, monkeypatch, 62.0, 92, 1)  # 2F above the hole: a lock, hold it
    eng.ws.hedge_exit = "on"
    asyncio.run(eng.hedge._smart_exit(NOW))
    assert not [r for r in eng.datalog.rows("hedge") if r["kind"] in ("sell", "exit_watch")]


def test_smart_exit_on_sells(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _exit_setup(tmp_path, monkeypatch, 59.5, 92, 1)
    eng.ws.hedge_exit = "on"
    asyncio.run(eng.hedge._smart_exit(NOW))
    s = [r for r in eng.datalog.rows("hedge") if r["kind"] == "sell"]
    assert [(r["ticker"], r["price"], r["n"]) for r in s] == [(A, 92, 50), (B, 1, 50)]
    assert "smart exit" in s[0]["note"]
