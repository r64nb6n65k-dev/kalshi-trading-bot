"""Sure bets: every market, every category, 10 contracts, paper until proven."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.weather.settings import WeatherSettings
from kalshi_bot.weather.sure import favourite, sure_scoreboard
from tests.unit.test_weather_engine import _engine

NOW = datetime(2026, 12, 20, 18, 0, tzinfo=UTC)


def _mk(ticker: str, yb: int, ya: int, mins: float = 10, **kw: Any) -> Market:
    end = (NOW + timedelta(minutes=mins)).isoformat().replace("+00:00", "Z")
    data = {"ticker": ticker, "event_ticker": ticker.rsplit("-", 1)[0], "yes_bid": yb,
            "yes_ask": ya, "status": "active", "close_time": end, **kw}  # fmt: skip
    return Market.model_validate(data)


WS = WeatherSettings()


def test_picks_the_big_favourite_either_side() -> None:
    p, _ = favourite(_mk("KXSENATE-26-X", 94, 95), NOW, WS)
    assert p is not None and p.side is Side.YES and p.price == 95
    p, _ = favourite(_mk("KXSENATE-26-X", 4, 6), NOW, WS)
    assert p is not None and p.side is Side.NO and p.price == 96


def test_skips_what_isnt_a_candidate() -> None:
    assert favourite(_mk("KXX-1", 50, 52), NOW, WS)[1] == "no side priced as a big favourite"
    assert favourite(_mk("KXX-1", 98, 99), NOW, WS)[0] is None  # 99c: the fee eats the win
    assert favourite(_mk("KXX-1", 88, 95), NOW, WS)[1].startswith("gap")  # thin market
    assert favourite(_mk("KXX-1", 94, 95, mins=90), NOW, WS)[1] == "not ending soon"
    assert favourite(_mk("KXX-1", 94, 95, mins=0.1), NOW, WS)[1] == "too close to the end"
    btc = _mk("KXBTC15M-26DEC201315-15", 94, 95, series_ticker="KXBTC15M")
    assert "tested: loses" in favourite(btc, NOW, WS)[1]


def test_sports_use_the_expected_end_not_the_far_close() -> None:
    far = (NOW + timedelta(days=14)).isoformat()
    soon = (NOW + timedelta(minutes=8)).isoformat()
    m = _mk("KXNBAGAME-26DEC20BOSNYK-BOS", 94, 95, close_time=far,
            expected_expiration_time=soon)  # fmt: skip
    assert favourite(m, NOW, WS)[0] is not None


class FakeAll:
    authenticated = True

    def __init__(self, markets: list[Market]) -> None:
        self.markets = markets
        self.sweep: list[Market] = []
        self.results: dict[str, str] = {}
        self.sent: list[Any] = []
        self.events = {"KXSENATE-26": "Politics", "KXNBAGAME-26DEC20BOSNYK": "Sports"}

    async def get_all_markets(self, **params: Any) -> list[Market]:
        return self.markets if "max_close_ts" in params else self.sweep

    async def get_event(self, ev: str) -> dict[str, Any]:
        return {"category": self.events.get(ev, "")}

    async def get_market(self, ticker: str) -> Market:
        return Market(ticker=ticker, result=self.results.get(ticker))

    async def get_positions(self, **_: Any) -> list[Any]:
        return []

    async def get_balance(self) -> Any:
        class B:
            balance = 100_000

        return B()

    async def create_order(self, order: Any) -> Any:
        self.sent.append(order)

        class R:
            fill_count = order.count
            outcome_fill_price = order.yes_price or order.no_price
            order_id = "o1"

        return R()


def _eng(tmp_path: Path, mode: str, markets: list[Market]):  # type: ignore[no-untyped-def]
    eng = _engine(tmp_path, "paper", [], strategy="live")
    eng.mode = mode
    eng.client = FakeAll(markets)  # type: ignore[assignment]
    eng.now_fn = lambda: NOW
    eng.ws = WeatherSettings(data_dir=str(tmp_path))
    return eng


def test_paper_bets_ten_contracts_per_category_once(tmp_path: Path) -> None:
    ms = [_mk("KXSENATE-26-X", 94, 95), _mk("KXNBAGAME-26DEC20BOSNYK-BOS", 3, 5),
          _mk("KXODD-26-Y", 60, 62)]  # fmt: skip
    eng = _eng(tmp_path, "paper", ms)
    asyncio.run(eng.sure_cycle())
    pos = eng.ledger.signed_positions()
    assert pos == {"KXSENATE-26-X": 10, "KXNBAGAME-26DEC20BOSNYK-BOS": -10}
    assert eng.sure_status["categories"] == {"Politics": 1, "Sports": 1}
    asyncio.run(eng.sure_cycle())  # no repeats
    assert eng.ledger.signed_positions() == pos
    # Kalshi settles: Politics favourite wins, Sports favourite loses
    eng.client.results = {"KXSENATE-26-X": "yes", "KXNBAGAME-26DEC20BOSNYK-BOS": "yes"}
    eng.client.markets = []
    asyncio.run(eng.sure_cycle())
    board = {r["category"]: r for r in sure_scoreboard(
        list(eng.datalog.rows("order")), list(eng.datalog.rows("settle")))}  # fmt: skip
    assert board["Politics"]["wins"] == 1 and board["Politics"]["pnl_cents"] == 50 - 4
    assert board["Sports"]["losses"] == 1 and board["Sports"]["pnl_cents"] == -970 - 3  # NO at 97c
    assert board["Politics"]["mode"] == "paper" and board["Politics"]["win_pct"] == 100.0


def test_live_bot_keeps_unproven_categories_on_paper(tmp_path: Path) -> None:
    ms = [_mk("KXSENATE-26-X", 94, 95), _mk("KXNBAGAME-26DEC20BOSNYK-BOS", 94, 95)]
    eng = _eng(tmp_path, "live", ms)
    eng.ws = eng.ws.model_copy(update={"sure_live_categories": ["Sports"]})
    asyncio.run(eng.sure_cycle())
    assert [o.ticker for o in eng.client.sent] == ["KXNBAGAME-26DEC20BOSNYK-BOS"]
    assert eng.client.sent[0].count == 10
    modes = {o["ticker"]: o["mode"] for o in eng.datalog.rows("order")}
    assert modes == {"KXSENATE-26-X": "paper", "KXNBAGAME-26DEC20BOSNYK-BOS": "live"}
    assert eng.mode == "live"
    # the live bet loses -> settled with real money lost
    eng.client.results = {"KXNBAGAME-26DEC20BOSNYK-BOS": "no"}
    asyncio.run(eng.sure_cycle())
    s = [r for r in eng.datalog.rows("settle") if r["ticker"].startswith("KXNBA")]
    assert s and s[0]["pnl"] == -950


def test_daily_loss_limit_stops_real_money(tmp_path: Path) -> None:
    eng = _eng(tmp_path, "live", [_mk("KXNBAGAME-26DEC20BOSNYK-BOS", 94, 95)])
    eng.ws = eng.ws.model_copy(update={"sure_live_categories": ["Sports"],
                                       "sure_daily_loss_limit_cents": 500})  # fmt: skip
    eng.datalog.write("order", mode="live", kind="sure", ticker="KXOLD-1", action="buy",
                      side="yes", filled=10, fill_price=95, reason="sure bet [Sports]: x")
    eng.datalog.write("settle", ticker="KXOLD-1", result="no", pnl=-950)
    assert eng._sure_lost_today(datetime.now(UTC)) >= 950  # logs use the real clock
    eng._sure_lost_today = lambda now: 955  # type: ignore[method-assign]
    asyncio.run(eng.sure_cycle())
    assert eng.client.sent == [] and "daily loss limit hit" in eng.sure_status["skipped"]


def test_restart_keeps_tracking_open_bets(tmp_path: Path) -> None:
    eng = _eng(tmp_path, "paper", [_mk("KXSENATE-26-X", 94, 95)])
    asyncio.run(eng.sure_cycle())
    eng2 = _eng(tmp_path, "paper", [_mk("KXSENATE-26-X", 94, 95)])
    eng2.ledger = eng.ledger
    asyncio.run(eng2.sure_cycle())
    assert eng2._sure_open is not None and list(eng2._sure_open) == ["KXSENATE-26-X"]
    assert len([o for o in eng2.datalog.rows("order") if o.get("kind") == "sure"]) == 1


def test_counts_every_open_event_by_category(tmp_path: Path) -> None:
    eng = _eng(tmp_path, "paper", [_mk("KXFED-26-X", 94, 95)])

    async def events(**params: Any) -> list[dict[str, Any]]:
        assert params["status"] == "open"
        return [{"event_ticker": "KXFED-26", "category": "Economics"},
                {"event_ticker": "KXSENATE-26", "category": "Politics"},
                {"event_ticker": "KXHOUSE-26", "category": "Politics"}]  # fmt: skip

    eng.client.get_all_events = events  # type: ignore[attr-defined]
    asyncio.run(eng.sure_cycle())
    assert eng.universe["events"] == 3
    assert eng.universe["categories"] == {"Politics": 2, "Economics": 1}
    assert eng.sure_status["categories"] == {"Economics": 1}  # category known from the count


def test_espn_sends_a_browser_identity() -> None:
    from kalshi_bot.weather.sports import EspnClient

    c = EspnClient()
    assert "Mozilla" in c.headers["User-Agent"]
    asyncio.run(c.aclose())


def test_full_sweep_finds_games_that_close_weeks_later(tmp_path: Path) -> None:
    far = (NOW + timedelta(days=14)).isoformat()
    soon = (NOW + timedelta(minutes=8)).isoformat()
    game = _mk("KXNBAGAME-26DEC20BOSNYK-BOS", 94, 95, close_time=far,
               expected_expiration_time=soon)  # fmt: skip
    later = _mk("KXNBAGAME-26DEC21LALDEN-LAL", 94, 95, close_time=far,
                expected_expiration_time=(NOW + timedelta(days=1)).isoformat())  # fmt: skip
    eng = _eng(tmp_path, "paper", [])
    eng.client.sweep = [game, later]
    asyncio.run(eng.sure_cycle())
    assert eng.ledger.signed_positions() == {"KXNBAGAME-26DEC20BOSNYK-BOS": 10}
    assert eng.sure_status["all_open"] == 2


def test_at_most_three_bets_per_event(tmp_path: Path) -> None:
    ms = [_mk(f"KXBTCD-26DEC2010-T4{i}000", 94, 95) for i in range(6)]
    eng = _eng(tmp_path, "paper", ms)
    asyncio.run(eng.sure_cycle())
    assert len(eng.ledger.signed_positions()) == 3
    assert eng.sure_status["skipped"]["already 3 bets on this event"] == 3
    eng2 = _eng(tmp_path, "paper", ms)  # restart remembers
    eng2.ledger = eng.ledger
    asyncio.run(eng2.sure_cycle())
    assert len(eng2.ledger.signed_positions()) == 3
