"""Hedge scanner: rule-based hedges across every Kalshi market (paper, no Claude)."""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from kalshi_bot.exchange.models import Market
from kalshi_bot.weather import hedge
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
    sure_contracts = 50


def test_insured_pair_only_when_hole_small_and_loss_capped() -> None:
    # BTC 100,000, moves ~0.1%/min, 60 min left. Hole between 99,000 and 101,000 is wide (~70%).
    ms = [M(mk("LO", "greater", 99_000, None, 90, 88)), M(mk("HI", "greater", 101_000, None, 10, 8))]
    assert hedge.insured_ideas("EV", ms, 100_000, 0.001, NOW, Ws()) == []
    # Far levels (hole tiny) but priced so the pair costs 40c: win 60, loss 40, cheap -> taken.
    ms = [M(mk("LO", "greater", 99_990, None, 90, 75)), M(mk("HI", "greater", 100_010, None, 15, 13))]
    ideas = hedge.insured_ideas("EV", ms, 100_000, 0.0001, NOW, Ws())
    assert ideas and ideas[0].p_hole is not None and ideas[0].p_hole <= 0.15
    assert ideas[0].extra["loss"] <= 3 * ideas[0].extra["win"]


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
