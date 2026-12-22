"""Weather engine: fetch -> model -> decide -> execute -> log, on a loop.

Modes:

* ``log``: data collection only. Runs the model and records model and market
  snapshots. Never places orders.
* ``paper``: everything in ``log``, plus simulated fills in a persistent paper
  ledger that settles against real Kalshi results.
* ``live``: real immediate-or-cancel orders through :class:`KalshiClient`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from kalshi_bot.exchange.client import KalshiClient
from kalshi_bot.exchange.models import (
    Action,
    Market,
    OrderRequest,
    OrderType,
    Side,
    TimeInForce,
)
from kalshi_bot.risk.manager import RiskManager
from kalshi_bot.strategies.base import UnderlyingTick
from kalshi_bot.telemetry.logging import get_logger
from kalshi_bot.weather.brackets import WeatherEvent, group_events, parse_event_date
from kalshi_bot.weather.calibration import CalibrationStore
from kalshi_bot.weather.chart import ChartHistory, ChartRules, backfill_coinbase
from kalshi_bot.weather.datalog import DataLog
from kalshi_bot.weather.fees import fee_cents, fee_per_contract
from kalshi_bot.weather.fifteen import (
    Move,
    Plan,
    book_quotes,
    decide,
    is_fifteen,
    quotes,
    trend_from_ticks,
)
from kalshi_bot.weather.fifteen_dash import window_end
from kalshi_bot.weather.forecasts import ForecastBundle, OpenMeteoClient
from kalshi_bot.weather.ledger import PaperLedger, budget_from_live, day_of
from kalshi_bot.weather.live import (
    Verdict,
    daily_verdicts,
    hourly_verdict,
    lock_bet,
    rain_verdict,
)
from kalshi_bot.weather.markets import (
    HOURLY,
    HOURLY_INDEX_IDS,
    HOURLY_STATIONS,
    RAIN_SERIES,
    RAIN_STATIONS,
    Candidate,
    candidate_rows,
    decide_binary,
    hourly_sigma,
    hourly_target,
    rain_city,
    rain_place,
    threshold_prob,
)
from kalshi_bot.weather.model import ModelResult, build_distribution
from kalshi_bot.weather.nws import NwsClient
from kalshi_bot.weather.observations import ObsReading, rain_so_far, summarize
from kalshi_bot.weather.prices import (
    CRYPTO,
    INDEXES,
    PRODUCTS,
    asset_for,
    contract_kind,
    in_futures_break,
    price_verdict,
    vol_per_sqrt_second,
)
from kalshi_bot.weather.lagwatch import LagWatch, fair_yes
from kalshi_bot.weather.separation import MarketLog, separation
from kalshi_bot.weather.settings import WeatherSettings
from kalshi_bot.weather.setups import decide_setups, momentum
from kalshi_bot.weather.simple import decide_simple, forecast_odds
from kalshi_bot.weather.sports import EspnClient, decided, league_for, match_game, verdicts_for
from kalshi_bot.weather.stations import (
    Kind,
    Station,
    climate_day_window,
    climate_today,
    resolve_stations,
)
from kalshi_bot.weather.sure import ends_at, favourite, favourite_order, guess_category
from kalshi_bot.weather.strategy import Budget, Decision, WeatherStrategy
from kalshi_bot.weather.trend import PriceHistory, side_is_up, tag

logger = get_logger(__name__)

MODES = ("log", "paper", "live")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


@dataclass(slots=True)
class EventSnapshot:
    station: Station
    kind: Kind
    event: WeatherEvent
    model: ModelResult
    probs: dict[str, float]
    decisions: list[Decision]


def snapshot_dict(s: EventSnapshot, fee_rate: float) -> dict[str, Any]:
    """JSON-safe summary of one modeled event (for the dashboard)."""
    m = s.model
    rows = []
    for bm in s.event.brackets:
        mk = bm.market
        p = s.probs[bm.ticker]
        no_ask = mk.no_ask or (100 - mk.yes_bid if mk.yes_bid else None)
        rows.append(
            {
                "ticker": bm.ticker,
                "label": bm.bracket.label(),
                "p": round(p, 4),
                "yes_bid": mk.yes_bid,
                "yes_ask": mk.yes_ask,
                "no_bid": mk.no_bid,
                "no_ask": no_ask,
                "edge_yes": None
                if not mk.yes_ask
                else round(p - mk.yes_ask / 100 - fee_per_contract(mk.yes_ask, fee_rate), 4),
                "edge_no": None
                if not no_ask
                else round((1 - p) - no_ask / 100 - fee_per_contract(no_ask, fee_rate), 4),
            }
        )
    return {
        "event": s.event.event_ticker,
        "source": "NWS forecast" if list(m.centers) == ["nws"] else "model",
        "pick": "top" if list(m.centers) == ["nws"] else "any",
        "target_time": None,
        "station": s.station.code,
        "city": s.station.name,
        "kind": s.kind.value,
        "day": s.event.day.isoformat(),
        "mean": round(m.mean, 1),
        "std": round(m.std, 1),
        "lead_hours": round(m.lead_hours, 1),
        "intraday": m.intraday,
        "obs_lo": None if m.obs_lo is None else round(m.obs_lo, 1),
        "obs_hi": None if m.obs_hi is None else round(m.obs_hi, 1),
        "brackets": rows,
        "decisions": [d.reason for d in s.decisions],
    }


def _is_take(move: Move) -> bool:
    """A take-profit exit (as opposed to a bail or an end-of-market exit)."""
    return any(w in move.reason for w in ("took", "take it"))


class WeatherEngine:
    def __init__(
        self,
        client: KalshiClient,
        settings: WeatherSettings,
        risk: RiskManager,
        mode: str = "paper",
        now_fn: Callable[[], datetime] | None = None,
        openmeteo: OpenMeteoClient | None = None,
        nws: NwsClient | None = None,
        price_feed: Any = None,
        espn: Any = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "live" and not client.authenticated:
            raise ValueError("live mode needs KALSHI_API_KEY_ID and a private key")
        self.client = client
        self.ws = settings
        self.risk = risk
        self.mode = mode
        self.now_fn = now_fn or (lambda: datetime.now(UTC))
        self.data_dir = settings.data_path()
        self.stations = resolve_stations(settings.station_codes(), settings.series_overrides)
        self.kinds = [Kind(k) for k in settings.kind_names()]
        self.calibration = CalibrationStore(self.data_dir / "calibration.json")
        self.datalog = DataLog(self.data_dir)
        self.ledger = PaperLedger.load(
            self.data_dir / "paper_ledger.json", settings.paper_bankroll_cents
        )
        self.strategy = WeatherStrategy(settings, risk)
        self.openmeteo = openmeteo or OpenMeteoClient(settings.openmeteo_api_key)
        self.nws = nws or NwsClient(settings.user_agent)
        # Non-weather markets (sports.py, prices.py), run on a faster loop.
        self.price_feed = price_feed
        self.espn = espn or EspnClient()
        self._slow_snaps: list[dict[str, Any]] = []
        self._fast_snaps: list[dict[str, Any]] = []
        self._sports_series: tuple[float, list[str]] = (float("-inf"), [])
        self._series_markets: dict[str, tuple[float, list[Market]]] = {}
        self._categories: dict[str, str] = {}
        self._sure_open: dict[str, tuple[str, Side, int, int]] | None = None  # mode, side, n, cost
        self.sure_status: dict[str, Any] = {}
        self.universe: dict[str, Any] = {}  # every open event on Kalshi, by category
        self._sweep: list[Market] = []
        self._sweep_at = -1e9
        self._event_bets: dict[str, int] = {}
        self.ai_status: dict[str, Any] = {}
        from kalshi_bot.weather.chartbot import ChartTrader
        from kalshi_bot.weather.hedge import HedgeScanner
        from kalshi_bot.weather.wxbot import WeatherClaude

        self.chart = ChartTrader(self)
        self.wx = WeatherClaude(self)
        self.hedge = HedgeScanner(self)
        self._ai_done: set[tuple[str, float]] = set()  # (ticker, checkpoint)
        self._ai_tickers: dict[str, str] = {}  # tickers Claude called -> asset
        self._ai_last_at: dict[str, datetime] = {}  # last study per ticker
        self._ai_exited: set[str] = set()
        self._ai_seen: set[str] = set()
        self._ai_relooks: dict[str, int] = {}
        self._ai_relook_now: set[str] = set()
        self._ai_peak: dict[str, int] = {}  # highest sell price of our side since last look
        self._ai_mkt: dict[str, Market] = {}  # latest market details per ticker
        self._ai_fast: set[str] = set()  # watcher saw a big drop: recheck now
        self._ai_fast_drop: dict[str, int] = {}
        self._ai_sell_lock = asyncio.Lock()
        self._ai_wake: asyncio.Event | None = None  # one bet per market, even after an exit
        self._universe_at = -1e9
        self.price_status: dict[str, Any] = {}
        self.fifteen_plans: dict[str, Plan] = {}
        self.fifteen_status: dict[str, Any] = {}
        # Sold-early 15-minute trades waiting for their market's result, so we
        # can say whether holding would have won (did the stop loss help?).
        self._watch_path = self.data_dir / "fifteen_watch.json"
        self.fifteen_watch: dict[str, dict[str, Any]] = _load_json(self._watch_path)
        self._last_watch_check = float("-inf")
        self._last_fifteen_settle = float("-inf")
        self._last_market_record = float("-inf")
        self.market_log = MarketLog(self.data_dir)
        self.price_history = PriceHistory(self.data_dir / "price_history.json")
        self.chart_history = ChartHistory(self.data_dir / "chart_bars.json")
        self.lag_watch = LagWatch()
        self._stale_orders: dict[str, tuple[str, int | None]] = {}
        self._orphan_watch: dict[str, tuple[Side, int]] = {}
        self.lag_markets: dict[str, Market] = {}
        # Running tally for today (UTC): ticker -> last outcome, so the dashboard
        # can say why crypto/commodity markets were or weren't bet.
        self._price_day = ""
        self._price_seen: dict[str, str] = {}
        self.sports_status: dict[str, Any] = {}
        self._bundles: dict[str, tuple[float, ForecastBundle]] = {}
        self._obs: dict[str, tuple[float, list[ObsReading]]] = {}
        self._last_log: dict[str, float] = {}
        self._warned: set[str] = set()
        self._last_settle = float("-inf")  # monotonic clock can start near 0
        self._running = False
        # Read by the dashboard thread; replaced wholesale, never mutated.
        self.started_at = datetime.now(UTC)
        self.cycles = 0
        self.last_cycle_at: datetime | None = None
        self.last_error: str | None = None
        self.last_snapshots: list[dict[str, Any]] = []
        self.live_account: dict[str, Any] | None = None
        self.settle_status: dict[str, Any] = {}
        self.warnings: list[str] = []
        self._extra: list[dict[str, Any]] = []
        self._obs_icao: dict[str, tuple[float, list[ObsReading]]] = {}
        self._index_ids: dict[str, str] = {}
        self._index_bad: set[str] = set()
        self._grids: dict[str, tuple[float, Any]] = {}

    async def aclose(self) -> None:
        await self.openmeteo.aclose()
        await self.nws.aclose()
        await self.espn.aclose()

    def _warn_once(self, key: str, msg: str, *args: object) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(msg, *args)

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------
    async def forecast(self, st: Station) -> ForecastBundle | None:
        cached = self._bundles.get(st.code)
        if cached and time.monotonic() - cached[0] < self.ws.forecast_refresh:
            return cached[1]
        bundle = ForecastBundle(station=st, fetched_at=self.now_fn())
        bundle.hourly = await self.openmeteo.forecast_sets(
            st, self.ws.ensemble_models, self.ws.deterministic_models, bundle.errors
        )
        if self.ws.use_nws_gridpoint:
            try:
                grid = await self.nws.grid_forecast(st)
                bundle.nws_highs, bundle.nws_lows = grid.highs, grid.lows
            except Exception as exc:
                bundle.errors.append(f"nws grid: {exc}")
        for err in bundle.errors:
            self._warn_once(f"fx:{st.code}:{err[:60]}", "%s forecast issue: %s", st.code, err)
        if not bundle.hourly and not bundle.nws_highs:
            if cached and (self.now_fn() - cached[1].fetched_at) < timedelta(hours=3):
                logger.warning("%s: forecast refresh failed; reusing previous", st.code)
                return cached[1]
            return None
        self._bundles[st.code] = (time.monotonic(), bundle)
        return bundle

    async def observations(self, st: Station, now: datetime) -> list[ObsReading]:
        cached = self._obs.get(st.code)
        if cached and time.monotonic() - cached[0] < self.ws.obs_refresh:
            return cached[1]
        start, _ = climate_day_window(st, climate_today(st, now))
        try:
            readings = await self.nws.observations(st, start - timedelta(hours=1), now)
        except Exception as exc:
            logger.warning("%s observations failed: %s", st.code, exc)
            return cached[1] if cached else []
        self._obs[st.code] = (time.monotonic(), readings)
        return readings

    async def events(self, st: Station, kind: Kind, now: datetime) -> list[WeatherEvent]:
        series = st.series_for(kind)
        if not series:
            return []
        markets = await self.client.get_all_markets(series_ticker=series, status="open")
        out: list[WeatherEvent] = []
        for ev in group_events(markets):
            if not ev.valid:
                self._warn_once(
                    f"bad:{ev.event_ticker}", "Skipping %s: %s", ev.event_ticker, ev.problem
                )
                continue
            _, end = climate_day_window(st, ev.day)
            if end <= now or (end - now).total_seconds() / 3600 > self.ws.max_lead_hours:
                continue
            rules = next(
                (b.market.rules_primary for b in ev.brackets if b.market.rules_primary), None
            )
            if rules is None:
                self._warn_once(
                    f"norules:{series}", "%s: rules text unavailable; station not verified", series
                )
            elif not st.rules_match(rules):
                self._warn_once(
                    f"rules:{series}",
                    "%s rules do not mention '%s' -- station mismatch? Not trading. Rules: %s",
                    series,
                    st.rules_hint,
                    rules[:240],
                )
                continue
            out.append(ev)
        return out

    # ------------------------------------------------------------------
    # one cycle
    # ------------------------------------------------------------------
    async def _account(self) -> tuple[dict[str, int], Budget, int]:
        if self.mode == "live":
            live = await self.client.get_positions()
            balance = (await self.client.get_balance()).balance
            self.live_account = {
                "balance_cents": balance,
                "positions": [
                    {
                        "ticker": p.ticker,
                        "count": p.position,
                        "cost_cents": abs(p.market_exposure),
                        "realized_cents": p.realized_pnl,
                    }
                    for p in live
                    if p.position
                ],
            }
            return {p.ticker: p.position for p in live}, budget_from_live(live), balance
        return self.ledger.signed_positions(), self.ledger.budget(), self.ledger.bankroll_cents()

    def _can_trade(self, ev: WeatherEvent, now: datetime) -> bool:
        if self.mode == "log":
            return False
        close = _parse_ts(ev.close_time)
        if close is None:
            return True
        return now < close - timedelta(minutes=self.ws.stop_trading_minutes_before_close)

    async def nws_grid(self, st: Station) -> Any:
        """NWS forecast highs/lows by day, cached for ``forecast_refresh`` seconds."""
        cached = self._grids.get(st.code)
        if cached and time.monotonic() - cached[0] < self.ws.forecast_refresh:
            return cached[1]
        try:
            grid = await self.nws.grid_forecast(st)
        except Exception as exc:
            logger.warning("%s: NWS forecast fetch failed: %s", st.code, exc)
            return cached[1] if cached else None
        self._grids[st.code] = (time.monotonic(), grid)
        return grid

    async def _cycle_simple(self, now: datetime) -> list[EventSnapshot]:
        """Simple strategy: one NWS-forecast bet per city-day, held to settlement."""
        positions, budget, _ = await self._account()
        snapshots: list[EventSnapshot] = []
        for st in self.stations:
            grid = await self.nws_grid(st)
            if grid is None:
                continue
            for kind in self.kinds:
                try:
                    events = await self.events(st, kind, now)
                except Exception as exc:
                    logger.warning("%s %s: market fetch failed: %s", st.code, kind.value, exc)
                    continue
                for ev in events:
                    fc = (grid.highs if kind is Kind.HIGH else grid.lows).get(ev.day)
                    if fc is None:
                        continue
                    res = forecast_odds(
                        st, kind, ev.day, now, fc, self.calibration.get(st.code, kind)
                    )
                    if res is None:
                        continue
                    probs = {bm.ticker: res.prob(bm.bracket) for bm in ev.brackets}
                    decisions: list[Decision] = []
                    if self._can_trade(ev, now):
                        decisions = decide_simple(
                            ev, probs, positions, budget, self.ws, fc, day_started=res.intraday
                        )
                        for d in decisions:
                            await self._execute(d, positions, ev.event_ticker)
                    self._maybe_log(st, kind, ev, res, probs)
                    snapshots.append(EventSnapshot(st, kind, ev, res, probs, decisions))
        extra: list[dict[str, Any]] = []
        warnings: list[str] = []
        if self.ws.hourly:
            extra += await self._cycle_hourly(now, positions, budget)
        if self.ws.rain:
            extra += await self._cycle_rain(now, positions, budget, warnings)
        self._extra = extra
        self.warnings = warnings
        return snapshots

    def _open_for_trading(self, close_time: str | None, now: datetime) -> bool:
        if self.mode == "log":
            return False
        close = _parse_ts(close_time)
        return close is None or now < close - timedelta(
            minutes=self.ws.stop_trading_minutes_before_close
        )

    def _log_extra(self, snap: dict[str, Any]) -> None:
        last = self._last_log.get(snap["event"], float("-inf"))
        if time.monotonic() - last < self.ws.log_interval:
            return
        self._last_log[snap["event"]] = time.monotonic()
        self.datalog.write(
            "model",
            event=snap["event"],
            series=snap["event"].split("-")[0],
            station=snap["station"],
            kind=snap["kind"],
            day=snap["day"],
            bucket=snap["kind"],
            intraday=False,
            mu=snap["mean"],
            lead_hours=snap["lead_hours"],
            brackets=snap["brackets"],
        )

    async def _cycle_hourly(
        self, now: datetime, positions: dict[str, int], budget: Budget
    ) -> list[dict[str, Any]]:
        """Hourly 'X° or above at H o'clock' markets: bet the NWS hourly forecast."""
        out: list[dict[str, Any]] = []
        for series, place in HOURLY.items():
            try:
                markets = await self.client.get_all_markets(series_ticker=series, status="open")
            except Exception as exc:
                logger.warning("%s: market fetch failed: %s", series, exc)
                continue
            if not markets:
                continue
            grid = await self.nws_grid(place)
            if grid is None:
                continue
            by_event: dict[str, list[Any]] = {}
            for m in markets:
                by_event.setdefault(m.event_ticker or m.ticker.rsplit("-", 1)[0], []).append(m)
            for ev_ticker, ms in sorted(by_event.items()):
                target = hourly_target(ms[0])
                if target is None:
                    continue
                lead_h = (target - now).total_seconds() / 3600
                mu = grid.temp_at(target)
                if lead_h <= 0 or mu is None:
                    continue
                sigma = hourly_sigma(lead_h)
                cands = []
                for m in ms:
                    p = threshold_prob(m, mu, sigma)
                    if p is not None:
                        label = (m.yes_sub_title or m.subtitle or m.ticker).replace(
                            " or above", "+"
                        )
                        cands.append(Candidate(m, p, label))
                cands.sort(key=lambda c: -c.p)
                decisions: list[Decision] = []
                if lead_h * 60 >= self.ws.hourly_min_lead_minutes and self._open_for_trading(
                    ms[0].close_time, now
                ):
                    decisions = decide_binary(
                        cands,
                        ev_ticker + "-",
                        ev_ticker,
                        target.date().isoformat(),
                        positions,
                        budget,
                        self.ws,
                        f"NWS says {mu:.0f}° at that hour",
                    )
                    for d in decisions:
                        await self._execute(d, positions, ev_ticker)
                snap = {
                    "event": ev_ticker, "source": "NWS hourly forecast", "pick": "any",
                    "station": place.code, "city": place.name, "kind": "hourly",
                    "day": target.date().isoformat(), "target_time": target.isoformat(),
                    "mean": round(mu, 1), "std": round(sigma, 1), "lead_hours": round(lead_h, 1),
                    "intraday": False, "obs_lo": None, "obs_hi": None,
                    "brackets": candidate_rows(cands, self.ws),
                    "decisions": [d.reason for d in decisions],
                }  # fmt: skip
                self._log_extra(snap)
                out.append(snap)
        return out

    async def _cycle_rain(
        self, now: datetime, positions: dict[str, int], budget: Budget, warnings: list[str]
    ) -> list[dict[str, Any]]:
        """Daily 'Where will it rain?' markets: bet the NWS chance of rain, per city."""
        try:
            markets = await self.client.get_all_markets(series_ticker=RAIN_SERIES, status="open")
        except Exception as exc:
            logger.warning("%s: market fetch failed: %s", RAIN_SERIES, exc)
            return []
        by_event: dict[str, list[Any]] = {}
        for m in markets:
            by_event.setdefault(m.event_ticker or m.ticker.rsplit("-", 1)[0], []).append(m)
        out: list[dict[str, Any]] = []
        for ev_ticker, ms in sorted(by_event.items()):
            day = parse_event_date(ev_ticker)
            if day is None:
                continue
            cands: list[Candidate] = []
            decisions: list[Decision] = []
            for m in ms:
                city = rain_city(m)
                if city is None:
                    label = m.yes_sub_title or m.subtitle or m.ticker
                    warnings.append(f"Rain market for unknown city '{label}' skipped")
                    continue
                place = rain_place(city)
                grid = await self.nws_grid(place)
                if grid is None:
                    continue
                start = datetime(day.year, day.month, day.day, tzinfo=UTC) - timedelta(
                    hours=place.std_utc_offset_hours
                )
                end = start + timedelta(hours=24)
                if now >= end:
                    continue
                p = grid.rain_chance(start, end)
                if p is None:
                    continue
                c = Candidate(m, p, city)
                cands.append(c)
                hours_in = (now - start).total_seconds() / 3600
                if hours_in <= self.ws.rain_cutoff_hours and self._open_for_trading(
                    m.close_time, now
                ):
                    ds = decide_binary(
                        [c], m.ticker, ev_ticker, day.isoformat(), positions, budget,
                        self.ws, f"NWS: {p:.0%} chance of rain in {city}",
                    )  # fmt: skip
                    for d in ds:
                        await self._execute(d, positions, ev_ticker)
                    decisions += ds
            if not cands:
                continue
            cands.sort(key=lambda c: c.label)
            snap = {
                "event": ev_ticker, "source": "NWS chance of rain", "pick": "any",
                "station": "RAIN", "city": "Where will it rain?", "kind": "rain",
                "day": day.isoformat(), "target_time": None, "mean": None, "std": None,
                "lead_hours": None, "intraday": False, "obs_lo": None, "obs_hi": None,
                "brackets": candidate_rows(cands, self.ws),
                "decisions": [d.reason for d in decisions],
            }  # fmt: skip
            self._log_extra(snap)
            out.append(snap)
        return out

    async def obs_icao(self, icao: str, now: datetime) -> list[ObsReading]:
        """Last ~30 hours of readings for any station, cached ``obs_refresh`` seconds."""
        cached = self._obs_icao.get(icao)
        if cached and time.monotonic() - cached[0] < self.ws.obs_refresh:
            return cached[1]
        try:
            readings = await self.nws.observations_icao(icao, now - timedelta(hours=30), now)
        except Exception as exc:
            logger.warning("%s observations failed: %s", icao, exc)
            return cached[1] if cached else []
        self._obs_icao[icao] = (time.monotonic(), readings)
        return readings

    def _snap(
        self,
        event: str,
        kind: str,
        city: str,
        station: str,
        day_iso: str,
        evidence: str,
        rows: list[tuple[Market, str, Verdict | None]],
        decisions: list[Decision],
        target_time: str | None = None,
    ) -> dict[str, Any]:
        """Dashboard card for the live strategy."""
        brackets = []
        for m, label, v in rows:
            p = None if v is None else (v.p_win if v.side is Side.YES else 1 - v.p_win)
            brackets.append(
                {
                    "ticker": m.ticker,
                    "label": label,
                    "p": p,
                    "yes_bid": m.yes_bid,
                    "yes_ask": m.yes_ask,
                    "no_bid": m.no_bid,
                    "no_ask": m.no_ask,
                    "edge_yes": None,
                    "edge_no": None,
                    "verdict": None if v is None else f"{v.side.value.upper()}: {v.why}",
                }
            )
        return {
            "event": event, "source": "Live readings", "pick": "any", "station": station,
            "city": city, "kind": kind, "day": day_iso, "target_time": target_time,
            "mean": None, "std": None, "lead_hours": None, "intraday": True,
            "obs_lo": None, "obs_hi": None, "evidence": evidence, "hot": bool(decisions),
            "brackets": brackets, "decisions": [d.reason for d in decisions],
        }  # fmt: skip

    async def _bet(
        self,
        m: Market,
        v: Verdict,
        event: str,
        day_iso: str,
        positions: dict[str, int],
        budget: Budget,
        now: datetime,
        refresh: bool = False,
        stop_seconds: float | None = None,
    ) -> list[Decision]:
        if positions.get(m.ticker):
            return []
        if stop_seconds is None:
            if not self._open_for_trading(m.close_time, now):
                return []
        else:
            close = _parse_ts(m.close_time)
            if self.mode == "log" or (
                close is not None and (close - now).total_seconds() < stop_seconds
            ):
                return []
        if refresh:  # fast markets: re-read the book right before betting
            try:
                m = await self.client.get_market(m.ticker)
            except Exception as exc:
                logger.warning("quote refresh failed for %s: %s", m.ticker, exc)
                return []
        d = lock_bet(m, v, event, day_iso, positions, budget, self.ws)
        if d is None:
            return []
        await self._execute(d, positions, event)
        return [d]

    async def _cycle_live(self, now: datetime) -> list[EventSnapshot]:
        """Bet only what live airport readings show is already decided (live.py)."""
        positions, budget, _ = await self._account()
        extra: list[dict[str, Any]] = []
        warnings: list[str] = []
        for st in self.stations:
            today = climate_today(st, now)
            start, end = climate_day_window(st, today)
            local_hour = ((now - start).total_seconds() / 3600) % 24
            readings: list[ObsReading] | None = None
            grid: Any = None
            for kind in self.kinds:
                try:
                    events = [e for e in await self.events(st, kind, now) if e.day == today]
                except Exception as exc:
                    logger.warning("%s %s: market fetch failed: %s", st.code, kind.value, exc)
                    continue
                if not events:
                    continue
                if readings is None:
                    readings = await self.obs_icao(st.icao, now)
                    grid = await self.nws_grid(st)
                obs = summarize(readings, start, end)
                rest = [] if grid is None else [v for a, b, v in grid.temps if b > now and a < end]
                for ev in events:
                    pairs = [(bm.ticker, bm.bracket) for bm in ev.brackets]
                    verdicts = daily_verdicts(kind, pairs, obs, rest, local_hour)
                    decisions: list[Decision] = []
                    for bm in ev.brackets:
                        v = verdicts.get(bm.ticker)
                        if v is not None:
                            decisions += await self._bet(
                                bm.market, v, ev.event_ticker, today.isoformat(),
                                positions, budget, now,
                            )  # fmt: skip
                    so_far = obs.max_lo if kind is Kind.HIGH else obs.min_hi
                    evidence = (
                        f"{kind.value} so far {so_far:.1f}° · now {obs.latest_temp_f:.0f}° · "
                        f"{obs.n_readings} readings"
                        if so_far is not None and obs.latest_temp_f is not None
                        else "no readings yet"
                    )
                    extra.append(self._snap(
                        ev.event_ticker, kind.value, st.name, st.code, today.isoformat(),
                        evidence,
                        [(bm.market, bm.bracket.label(), verdicts.get(bm.ticker))
                         for bm in ev.brackets],
                        decisions,
                    ))  # fmt: skip
        if self.ws.hourly:
            extra += await self._live_hourly(now, positions, budget)
        if self.ws.rain:
            extra += await self._live_rain(now, positions, budget, warnings)
        self._extra = extra
        self.warnings = warnings
        return []

    async def hourly_index(self, series: str, now: datetime) -> tuple[float, float] | None:
        """Latest value of Kalshi's own hourly index: (°F, minutes old), or None."""
        ids = (
            [self._index_ids[series]]
            if series in self._index_ids
            else [c for c in HOURLY_INDEX_IDS.get(series, []) if c not in self._index_bad]
        )
        for city in ids:
            try:
                data = await self.client.get_weather_index(city, last_sec=1200)
            except Exception as exc:
                if series not in self._index_ids:
                    self._index_bad.add(city)
                logger.debug("weather index %s failed: %s", city, exc)
                continue
            if series not in self._index_ids:
                self._index_ids[series] = city
                logger.warning("%s: reading Kalshi weather index '%s'", series, city)
            points = [p for p in data.get("timeseries") or [] if p.get("v") is not None]
            if not points:
                return None
            last = max(points, key=lambda p: int(p["t"]))
            t = datetime.fromtimestamp(int(last["t"]) / 1000, tz=UTC)
            age = (now - t).total_seconds() / 60
            return (float(last["v"]), age) if age <= 15 else None
        return None

    async def _live_hourly(
        self, now: datetime, positions: dict[str, int], budget: Budget
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for series, place in HOURLY.items():
            try:
                markets = await self.client.get_all_markets(series_ticker=series, status="open")
            except Exception as exc:
                logger.warning("%s: market fetch failed: %s", series, exc)
                continue
            by_event: dict[str, list[Market]] = {}
            for m in markets:
                by_event.setdefault(m.event_ticker or m.ticker.rsplit("-", 1)[0], []).append(m)
            soon = {
                e: ms for e, ms in by_event.items()
                if (t := hourly_target(ms[0])) is not None
                and 0 < (t - now).total_seconds() / 60 <= self.ws.hourly_live_minutes
            }  # fmt: skip
            if not soon:
                continue
            temps: list[float] = []
            gap = self.ws.hourly_live_gap
            idx = await self.hourly_index(series, now)
            if idx is not None:
                temps = [idx[0]]
                source = f"Kalshi index {idx[0]:.1f}° ({idx[1]:.0f} min ago)"
            else:
                # Fallback: average the index's member airports; be stricter.
                gap = self.ws.hourly_fallback_gap
                for icao in HOURLY_STATIONS.get(series, []):
                    rd = [r for r in await self.obs_icao(icao, now) if r.kind == "inst"]
                    rd = [r for r in rd if (now - r.time).total_seconds() <= 40 * 60]
                    if rd:
                        temps.append(max(rd, key=lambda r: r.time).mid_f)
                source = f"{len(temps)} index airports avg (index unavailable)"
            grid = await self.nws_grid(place)
            for ev_ticker, ms in sorted(soon.items()):
                target = hourly_target(ms[0])
                assert target is not None
                if not temps:
                    out.append(self._snap(ev_ticker, "hourly", place.name, place.code,
                                          target.date().isoformat(), "no live readings",
                                          [(m, m.yes_sub_title or m.ticker, None) for m in ms],
                                          [], target.isoformat()))  # fmt: skip
                    continue
                current = sum(temps) / len(temps)
                change = 0.0
                if grid is not None:
                    a, b = grid.temp_at(now), grid.temp_at(target)
                    if a is not None and b is not None:
                        change = b - a
                projected = current + change
                rows: list[tuple[Market, str, Verdict | None]] = []
                decisions: list[Decision] = []
                for m in ms:
                    v = hourly_verdict(m, projected, gap)
                    rows.append((m, (m.yes_sub_title or m.ticker).replace(" or above", "+"), v))
                    if v is not None and not decisions:  # one bet per city-hour
                        decisions += await self._bet(
                            m, v, ev_ticker, target.date().isoformat(), positions, budget, now
                        )
                evidence = (
                    f"{source if idx is not None else f'now {current:.1f}°, ' + source}; "
                    f"NWS change {change:+.1f}° -> ~{projected:.1f}° at the reading"
                )
                out.append(self._snap(ev_ticker, "hourly", place.name, place.code,
                                      target.date().isoformat(), evidence, rows, decisions,
                                      target.isoformat()))  # fmt: skip
        return out

    async def _live_rain(
        self,
        now: datetime,
        positions: dict[str, int],
        budget: Budget,
        warnings: list[str],
    ) -> list[dict[str, Any]]:
        try:
            markets = await self.client.get_all_markets(series_ticker=RAIN_SERIES, status="open")
        except Exception as exc:
            logger.warning("%s: market fetch failed: %s", RAIN_SERIES, exc)
            return []
        by_event: dict[str, list[Market]] = {}
        for m in markets:
            by_event.setdefault(m.event_ticker or m.ticker.rsplit("-", 1)[0], []).append(m)
        out: list[dict[str, Any]] = []
        for ev_ticker, ms in sorted(by_event.items()):
            day = parse_event_date(ev_ticker)
            if day is None:
                continue
            rows: list[tuple[Market, str, Verdict | None]] = []
            decisions: list[Decision] = []
            for m in ms:
                city = rain_city(m)
                if city is None:
                    warnings.append(
                        f"Rain market for unknown city '{m.yes_sub_title or m.ticker}' skipped"
                    )
                    continue
                place = rain_place(city)
                start = datetime(day.year, day.month, day.day, tzinfo=UTC) - timedelta(
                    hours=place.std_utc_offset_hours
                )
                end = start + timedelta(hours=24)
                if not start <= now < end:
                    rows.append((m, city, None))  # not today yet
                    continue
                try:
                    icao = RAIN_STATIONS.get(city) or await self.nws.nearest_station(place)
                except Exception as exc:
                    logger.warning("%s: nearest station lookup failed: %s", city, exc)
                    rows.append((m, city, None))
                    continue
                rain = rain_so_far(await self.obs_icao(icao, now), start, end)
                grid = await self.nws_grid(place)
                pop = None if grid is None else grid.rain_chance(now, end)
                local_hour = (now - start).total_seconds() / 3600
                v = rain_verdict(rain, pop, local_hour)
                label = (
                    f'{city} ({icao}: {rain.inches:.2f}"{", raining" if rain.raining_now else ""})'
                )
                rows.append((m, label, v))
                if v is not None:
                    decisions += await self._bet(
                        m, v, ev_ticker, day.isoformat(), positions, budget, now
                    )
            if rows:
                rows.sort(key=lambda r: r[1])
                n_called = sum(1 for r in rows if r[2] is not None)
                out.append(self._snap(ev_ticker, "rain", "Where will it rain?", "RAIN",
                                      day.isoformat(),
                                      f"{n_called} of {len(rows)} cities already decided",
                                      rows, decisions))  # fmt: skip
        return out

    async def cycle(self) -> list[EventSnapshot]:
        now = self.now_fn()
        if self.ws.strategy == "live" and not self.ws.weather:
            snapshots, self._extra = [], []  # weather switched off: settle bets only
        elif self.ws.strategy == "live":
            snapshots = await self._cycle_live(now)
        elif self.ws.strategy == "simple":
            snapshots = await self._cycle_simple(now)
        else:
            snapshots = await self._cycle_model(now)
        if self.mode == "paper":
            await self._settle_paper()
        self._slow_snaps = [snapshot_dict(s, self.ws.fee_rate) for s in snapshots] + self._extra
        self.last_snapshots = self._slow_snaps + self._fast_snaps
        self.last_cycle_at = datetime.now(UTC)
        self.cycles += 1
        return snapshots

    async def _cycle_model(self, now: datetime) -> list[EventSnapshot]:
        """Older multi-model strategy (strategy='model')."""
        positions, budget, bankroll = await self._account()
        snapshots: list[EventSnapshot] = []
        for st in self.stations:
            try:
                bundle = await self.forecast(st)
            except Exception:
                logger.exception("%s: forecast fetch crashed", st.code)
                continue
            if bundle is None:
                self._warn_once(f"nofx:{st.code}:{now:%Y%m%d%H}", "%s: no forecast data", st.code)
                continue
            readings = await self.observations(st, now)
            today = climate_today(st, now)
            for kind in self.kinds:
                try:
                    events = await self.events(st, kind, now)
                except Exception as exc:
                    logger.warning("%s %s: market fetch failed: %s", st.code, kind.value, exc)
                    continue
                for ev in events:
                    obs = None
                    if ev.day == today:
                        start, end = climate_day_window(st, ev.day)
                        obs = summarize(readings, start, end)
                    res = build_distribution(
                        st,
                        kind,
                        ev.day,
                        now,
                        bundle,
                        self.calibration.get(st.code, kind),
                        self.ws,
                        obs,
                    )
                    if res is None:
                        continue
                    probs = {bm.ticker: res.prob(bm.bracket) for bm in ev.brackets}
                    decisions: list[Decision] = []
                    if self._can_trade(ev, now):
                        decisions = self.strategy.decide(
                            ev, probs, positions, budget, bankroll, now, intraday=res.intraday
                        )
                        for d in decisions:
                            await self._execute(d, positions, ev.event_ticker)
                    self._maybe_log(st, kind, ev, res, probs)
                    snapshots.append(EventSnapshot(st, kind, ev, res, probs, decisions))
        return snapshots

    def _maybe_log(
        self,
        st: Station,
        kind: Kind,
        ev: WeatherEvent,
        res: ModelResult,
        probs: dict[str, float],
    ) -> None:
        last = self._last_log.get(ev.event_ticker, float("-inf"))
        if time.monotonic() - last < self.ws.log_interval:
            return
        self._last_log[ev.event_ticker] = time.monotonic()
        self.datalog.write(
            "model",
            event=ev.event_ticker,
            series=ev.series_ticker,
            **res.summary(),
            brackets=[
                {
                    "ticker": bm.ticker,
                    "label": bm.bracket.label(),
                    "lo": bm.bracket.lo,
                    "hi": bm.bracket.hi,
                    "p": round(probs[bm.ticker], 4),
                    "yes_bid": bm.market.yes_bid,
                    "yes_ask": bm.market.yes_ask,
                    "no_bid": bm.market.no_bid,
                    "no_ask": bm.market.no_ask,
                    "volume": bm.market.volume,
                    "oi": bm.market.open_interest,
                }
                for bm in ev.brackets
            ],
        )

    async def _execute(
        self,
        d: Decision,
        positions: dict[str, int],
        event_ticker: str,
        check_risk: bool = True,
    ) -> tuple[int, int]:
        """Place (or paper-fill) the order. Returns (contracts filled, price)."""
        o = d.order
        cur = positions.get(o.ticker, 0)
        if check_risk:
            verdict = self.risk.check(o, cur)
            if not verdict.approved:
                logger.warning("Risk veto %s: %s", o.ticker, verdict.reason)
                return 0, d.price
        signed = o.count * (1 if o.side is Side.YES else -1) * (1 if o.action is Action.BUY else -1)
        if self.mode == "paper":
            fee = fee_cents(d.price, o.count, self.ws.fee_rate)
            self.ledger.apply_fill(o.ticker, o.side, o.action, o.count, d.price, fee)
            positions[o.ticker] = cur + signed
            filled, price = o.count, d.price
        else:
            try:
                resp = await self.client.create_order(o)
            except Exception:
                logger.exception("Live order failed: %s", o)
                self.datalog.write("order_error", ticker=o.ticker, reason=d.reason)
                return 0, d.price
            filled = resp.fill_count
            price = resp.outcome_fill_price or d.price
            if filled:
                positions[o.ticker] = cur + (signed // o.count) * filled
        logger.warning(
            "%s %s %s %s x%d @%dc (filled %d) | %s",
            self.mode.upper(),
            d.kind,
            o.action.value,
            o.side.value,
            o.count,
            d.price,
            filled,
            d.reason,
        )
        self.datalog.write(
            "order",
            mode=self.mode,
            kind=d.kind,
            event=event_ticker,
            ticker=o.ticker,
            action=o.action.value,
            side=o.side.value,
            count=o.count,
            limit=d.price,
            filled=filled,
            fill_price=price,
            p_model=d.p_model,
            p_used=d.p_used,
            edge=d.edge,
            reason=d.reason,
        )
        return filled, price

    async def _settle_paper(self) -> None:
        if time.monotonic() - self._last_settle < self.ws.settle_check_interval:
            return
        self._last_settle = time.monotonic()
        today = self.now_fn().astimezone(UTC).date().isoformat()
        # Check every open bet: hourly markets settle within the hour, daily ones
        # the next morning. Kalshi says "not yet" for the rest.
        due = [t for t in self.ledger.positions if day_of(t) <= today or day_of(t) == "unknown"]
        if self.ws.fifteen:
            due = [t for t in due if not is_fifteen(t)]  # _settle_fifteen does these
        due = [t for t in due if t not in (self._sure_open or {})]  # _sure_settle does these
        settled = 0
        waiting: list[str] = []
        errors: list[str] = []
        for ticker in due:
            try:
                m = await self.client.get_market(ticker)
            except Exception as exc:
                errors.append(f"{ticker}: {exc}"[:200])
                logger.warning("Settlement lookup failed for %s: %s", ticker, exc)
                continue
            if m.result in ("yes", "no"):
                pnl = self.ledger.settle(ticker, m.result)
                settled += 1
                logger.warning("PAPER SETTLED %s -> %s | pnl %+dc", ticker, m.result, pnl)
                self.datalog.write("settle", ticker=ticker, result=m.result, pnl=pnl)
            else:
                waiting.append(f"{ticker} (Kalshi status: {m.status or '?'})")
        self.settle_status = {
            "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "open_bets": len(self.ledger.positions),
            "past_day": len(due),
            "settled_now": settled,
            "waiting": waiting[:10],
            "errors": errors[:5],
        }
        if due:
            logger.warning(
                "Settlement check: %d bets past their day, %d settled, %d waiting on Kalshi, "
                "%d errors",
                len(due),
                settled,
                len(waiting),
                len(errors),
            )

    # ------------------------------------------------------------------
    # Sports and price markets (fast loop)
    # ------------------------------------------------------------------
    async def _markets_for(self, series: str, ttl: float = 60.0) -> list[Market]:
        hit = self._series_markets.get(series)
        if hit and time.monotonic() - hit[0] < ttl:
            return hit[1]
        ms = await self.client.get_all_markets(series_ticker=series, status="open")
        self._series_markets[series] = (time.monotonic(), ms)
        return ms

    async def _live_sports(
        self, now: datetime, positions: dict[str, int], budget: Budget
    ) -> list[dict[str, Any]]:
        """Game-winner markets for games ESPN shows as over or out of reach."""
        status: dict[str, Any] = {
            "checked_at": now.isoformat(timespec="seconds"), "series": 0, "live_games": 0,
            "matched": 0, "unmatched": 0, "decided": 0, "bets": 0, "skipped": {}, "error": None,
        }  # fmt: skip
        self.sports_status = status
        skipped: dict[str, int] = status["skipped"]
        stamp, series_list = self._sports_series
        if time.monotonic() - stamp > 600:
            try:
                found_series = await self.client.get_series_list("Sports")
                series_list = sorted(
                    {str(r.get("ticker", "")).upper() for r in found_series} - {""}
                )
                series_list = [x for x in series_list if league_for(x) is not None]
                self._sports_series = (time.monotonic(), series_list)
                logger.warning("Sports game series found: %s", ", ".join(series_list))
            except Exception as exc:
                logger.warning("sports series discovery failed: %s", exc)
                status["error"] = f"Kalshi sports list failed: {exc}"[:200]
        status["series"] = len(series_list)
        out: list[dict[str, Any]] = []
        for series in series_list:
            league = league_for(series)
            assert league is not None
            try:
                games = [g for g in await self.espn.games(league) if g.state in ("in", "post")]
            except Exception as exc:
                logger.warning("ESPN %s failed: %s", league.code, exc)
                status["error"] = f"ESPN {league.code}: {exc}"[:200]
                continue
            if not games:
                continue
            status["live_games"] += len(games)
            try:
                markets = await self._markets_for(series)
            except Exception as exc:
                logger.warning("%s: market fetch failed: %s", series, exc)
                continue
            by_event: dict[str, list[Market]] = {}
            for m in markets:
                by_event.setdefault(m.event_ticker or m.ticker.rsplit("-", 1)[0], []).append(m)
            rows: list[tuple[Market, str, Verdict | None]] = []
            decisions: list[Decision] = []
            n_decided = 0
            for ev_ticker, ms in sorted(by_event.items()):
                found = match_game(ev_ticker, ms, games)
                if found is None:
                    continue
                status["matched"] += 1
                g, mapping = found
                outcome = decided(league, g)
                verdicts = verdicts_for(mapping, outcome) if outcome else {}
                n_decided += bool(outcome)
                status["decided"] += bool(outcome)
                day_iso = g.day.isoformat()
                for m in ms:
                    v = verdicts.get(m.ticker)
                    if v is not None:
                        made = await self._bet(
                            m, v, ev_ticker, day_iso, positions, budget, now, refresh=True
                        )
                        if made:
                            status["bets"] += 1
                            decisions += made
                        else:
                            r = self._why_no_bet(m, v, positions, 1e9)
                            skipped[r] = skipped.get(r, 0) + 1
                a, b = g.teams
                label = f"{a.abbr} {a.score}-{b.score} {b.abbr} · {g.detail}"
                show = next((m for m in ms if verdicts.get(m.ticker, None) and
                             verdicts[m.ticker].side is Side.YES), ms[0])  # fmt: skip
                rows.append((show, label, verdicts.get(show.ticker)))
            status["unmatched"] += max(0, len(games) - len(rows))
            if rows:
                out.append(self._snap(
                    f"SPORTS-{league.code}", "sports", f"{league.code} live games", league.code,
                    now.date().isoformat(),
                    f"{len(rows)} live/finished games matched · {n_decided} decided",
                    rows, decisions,
                ))  # fmt: skip
        return out

    def _why_no_bet(self, m: Market, v: Verdict, positions: dict[str, int], secs: float) -> str:
        """Plain reason a decided market wasn't bought (for the dashboard)."""
        if positions.get(m.ticker):
            return "already bet"
        if v.p_win < self.ws.sure_min_confidence:
            return "not certain (only bets what already happened)"
        if secs < self.ws.price_stop_seconds:
            return "too close to close"
        price = m.yes_ask if v.side is Side.YES else (
            m.no_ask or (100 - m.yes_bid if m.yes_bid else None)
        )  # fmt: skip
        if not price:
            return "no one selling"
        if price < self.ws.live_min_price:
            return f"Kalshi disagrees (under {self.ws.live_min_price}c)"
        limit = min(self.ws.live_max_price, int(v.p_win * 100) - self.ws.live_cushion_cents)
        if price > limit:
            return f"too expensive (over {limit}c)"
        return "spending cap"

    async def _live_prices(
        self, now: datetime, positions: dict[str, int], budget: Budget
    ) -> list[dict[str, Any]]:
        """Crypto/commodity/index markets closing soon, decided by the live price."""
        status: dict[str, Any] = {
            "checked_at": now.isoformat(timespec="seconds"),
            "closing_soon": 0, "price_markets": 0, "decided": 0, "bets": 0,
            "skipped": {}, "feeds": {}, "error": None,
        }  # fmt: skip
        self.price_status = status
        skipped: dict[str, int] = status["skipped"]

        if self._price_day != now.date().isoformat():
            self._price_day, self._price_seen = now.date().isoformat(), {}
        seen = self._price_seen
        current = ""

        def skip(reason: str) -> None:
            skipped[reason] = skipped.get(reason, 0) + 1
            if seen.get(current) != "bet":
                seen[current] = reason

        if self.price_feed is None:
            status["error"] = "price feed not running"
            return []
        window = self.ws.price_window_seconds
        try:
            markets = await self.client.get_all_markets(
                min_close_ts=int(now.timestamp()),
                max_close_ts=int(now.timestamp() + window),
                mve_filter="exclude",
            )
        except Exception as exc:
            logger.warning("closing-soon market fetch failed: %s", exc)
            status["error"] = f"Kalshi closing-soon search failed: {exc}"[:200]
            return []
        status["closing_soon"] = len(markets)
        groups: dict[str, list[tuple[Market, str, Verdict | None]]] = {}
        decisions: list[Decision] = []
        for m in markets:
            asset = asset_for(m.series_ticker or m.ticker.split("-")[0])
            close = _parse_ts(m.close_time)
            if asset is None or close is None:
                continue
            if self.ws.fifteen and is_fifteen(m.ticker):
                continue  # handled by the 15-minute plan
            status["price_markets"] += 1
            current = m.ticker
            if asset not in CRYPTO and in_futures_break(close):
                skip("futures daily break (5-6pm ET)")
                continue
            if (m.status or "active") not in ("active", "open", "initialized"):
                skip(f"market {m.status}")
                continue
            secs = (close - now).total_seconds()
            ticks = self.price_feed.snapshot(PRODUCTS[asset])
            age = None if not ticks else (now - ticks[-1].timestamp).total_seconds()
            status["feeds"][asset] = None if age is None else round(age)
            if age is None or age > 30:
                skip("no live price")
                continue
            vol = vol_per_sqrt_second(ticks, now)
            if vol is None:
                skip("not enough price history yet")
                continue
            if contract_kind(m) is None:
                skip("unknown contract type")
                continue
            v = price_verdict(m, ticks[-1].price, vol, secs, self.ws.price_z)
            if v is None:
                skip("not decided yet")
                continue
            status["decided"] += 1
            day = parse_event_date(m.event_ticker or m.ticker)
            made = await self._bet(
                m, v, m.event_ticker or m.ticker, (day or now.date()).isoformat(),
                positions, budget, now, refresh=True,
                stop_seconds=self.ws.price_stop_seconds,
            )  # fmt: skip
            if made:
                status["bets"] += 1
                seen[m.ticker] = "bet"
                decisions += made
            else:
                skip(self._why_no_bet(m, v, positions, secs))
            groups.setdefault(asset, []).append((m, m.yes_sub_title or m.ticker, v))
        tally: dict[str, int] = {}
        for outcome in seen.values():
            tally[outcome] = tally.get(outcome, 0) + 1
        status["today"] = {"markets": len(seen), "bets": tally.pop("bet", 0), "why_not": tally}
        if status["price_markets"]:
            logger.info("Prices: %s", status)
        out: list[dict[str, Any]] = []
        for asset, rows in sorted(groups.items()):
            kind = "crypto" if asset in CRYPTO else "index" if asset in INDEXES else "commodity"
            mine = [d for d in decisions if asset_for(d.order.ticker.split("-")[0]) == asset]
            out.append(self._snap(
                f"PRICE-{asset}", kind, f"{asset} closing soon", asset, now.date().isoformat(),
                f"{len(rows)} markets decided by price in the last "
                f"{window / 60:.0f} min before close", rows, mine,
            ))  # fmt: skip
        return out

    # ------------------------------------------------------------------
    # Sure bets: every open market, every category (sure.py)
    # ------------------------------------------------------------------
    async def _category(self, m: Market) -> str:
        ev = m.event_ticker or m.ticker.rsplit("-", 1)[0]
        if ev not in self._categories:
            try:
                c = str((await self.client.get_event(ev)).get("category") or "")
            except Exception as exc:  # noqa: BLE001
                logger.info("category lookup failed for %s: %s", ev, exc)
                c = ""
            self._categories[ev] = c or guess_category(m.ticker)
        return self._categories[ev]

    def _sure_rebuild(self) -> dict[str, tuple[str, Side, int, int]]:
        """Open sure bets from the log, so a restart keeps tracking them."""
        settled = {str(r.get("ticker")) for r in self.datalog.rows("settle")}
        out: dict[str, tuple[str, Side, int, int]] = {}
        for o in self.datalog.rows("order"):
            t = str(o.get("ticker"))
            n = int(o.get("filled") or 0)
            if o.get("kind") in ("sure", "ai") and o.get("action") == "buy" and n \
                    and t not in settled:
                out[t] = (str(o.get("mode")), Side(str(o.get("side"))), n,
                          n * int(o.get("fill_price") or 0))  # fmt: skip
        return out

    def _event_count(self, ev: str) -> int:
        if ev not in self._event_bets:
            self._event_bets[ev] = sum(
                1 for o in self.datalog.rows("order")
                if o.get("kind") == "sure" and o.get("action") == "buy"
                and int(o.get("filled") or 0) and str(o.get("event")) == ev
            )  # fmt: skip
        return self._event_bets[ev]

    def _sure_lost_today(self, now: datetime) -> int:
        """Real money lost on sure bets today (after fees), in cents (positive = lost)."""
        day = now.date().isoformat()
        live = {str(o.get("ticker")): o for o in self.datalog.rows("order")
                if o.get("kind") == "sure" and o.get("mode") == "live"}  # fmt: skip
        pnl = 0
        for s in self.datalog.rows("settle"):
            o = live.get(str(s.get("ticker")))
            if o is not None and str(s.get("t", "")).startswith(day):
                pnl += int(s.get("pnl") or 0) - fee_cents(
                    int(o.get("fill_price") or 0), int(o.get("filled") or 0), self.ws.fee_rate)
        return -pnl

    async def _sure_settle(self) -> None:
        assert self._sure_open is not None
        for t, (mode, side, n, cost) in list(self._sure_open.items()):
            try:
                m = await self.client.get_market(t)
            except Exception as exc:  # noqa: BLE001
                logger.info("sure settle lookup %s failed: %s", t, exc)
                continue
            if m.result not in ("yes", "no"):
                continue
            if mode == "paper":
                pnl = self.ledger.settle(t, m.result)
            else:
                pnl = (n * 100 if m.result == side.value else 0) - cost
            del self._sure_open[t]
            logger.warning("SURE SETTLED %s (%s) -> %s | pnl %+dc", t, mode, m.result, pnl)
            self.datalog.write("settle", ticker=t, result=m.result, pnl=pnl)

    async def _refresh_universe(self, now: datetime) -> None:
        """Every 30 min: count every open event on Kalshi by category (and remember
        each event's category, so the scan needs no extra lookups)."""
        if time.monotonic() - self._universe_at < 1800:
            return
        self._universe_at = time.monotonic()
        try:
            events = await self.client.get_all_events(status="open")
        except Exception as exc:  # noqa: BLE001
            logger.warning("open-event count failed: %s", exc)
            self.universe = {**self.universe, "error": f"{exc}"[:200]}
            return
        counts: dict[str, int] = {}
        markets = 0
        for e in events:
            c = str(e.get("category") or "Other")
            counts[c] = counts.get(c, 0) + 1
            if e.get("event_ticker"):
                self._categories[str(e["event_ticker"])] = c
            markets += int(e.get("market_count") or len(e.get("markets") or []) or 0)
        self.universe = {"checked_at": now.isoformat(timespec="seconds"), "events": len(events),
                         "markets": markets or None,
                         "categories": dict(sorted(counts.items(), key=lambda x: -x[1])),
                         "error": None}  # fmt: skip
        logger.warning("Kalshi open events: %d in %d categories", len(events), len(counts))

    def _sweep_due(self, m: Market, now: datetime) -> bool:
        end = ends_at(m)
        return end is not None and 0 < (end - now).total_seconds() <= self.ws.sure_window_minutes * 60

    async def sure_cycle(self) -> None:
        now = self.now_fn()
        if hasattr(self.client, "get_all_events"):
            await self._refresh_universe(now)
        status: dict[str, Any] = {"checked_at": now.isoformat(timespec="seconds"),
                                  "markets": 0, "candidates": 0, "bets": 0,
                                  "categories": {}, "skipped": {}, "error": None}  # fmt: skip
        self.sure_status = status
        if self._sure_open is None:
            self._sure_open = self._sure_rebuild()
        await self._sure_settle()
        try:
            soon = await self.client.get_all_markets(
                status="open", min_close_ts=int(now.timestamp()) - 1,
                max_close_ts=int(now.timestamp() + self.ws.sure_window_minutes * 60),
                mve_filter="exclude",
            )  # fmt: skip
        except Exception as exc:
            logger.warning("sure: market search failed: %s", exc)
            status["error"] = f"Kalshi search failed: {exc}"[:200]
            return
        # Kalshi lists many markets (games especially) as closing days after the
        # answer is known, so the search above misses them. Every few minutes,
        # read every open market on Kalshi and keep the ones whose expected end
        # is inside the window.
        if time.monotonic() - self._sweep_at >= self.ws.sure_sweep_seconds:
            try:
                self._sweep = await self.client.get_all_markets(
                    status="open", mve_filter="exclude")
                self._sweep_at = time.monotonic()
                status["swept"] = len(self._sweep)
            except Exception as exc:  # noqa: BLE001
                logger.warning("sure: full sweep failed: %s", exc)
        by_ticker = {m.ticker: m for m in self._sweep}
        by_ticker.update({m.ticker: m for m in soon})  # fresher prices win
        markets = list(by_ticker.values())
        if len(self._sweep) and soon is not None:
            fresh = {m.ticker for m in soon}
            markets = [m for m in markets if m.ticker in fresh
                       or self._sweep_due(m, now)]  # fmt: skip
        status["markets"] = len(markets)
        status["all_open"] = len(self._sweep) or None
        positions, _, _ = await self._account()
        lost = self._sure_lost_today(now)
        for m in markets:
            pick, why = favourite(m, now, self.ws)
            if pick is None:
                status["skipped"][why] = status["skipped"].get(why, 0) + 1
                continue
            cat = await self._category(m)
            status["candidates"] += 1
            status["categories"][cat] = status["categories"].get(cat, 0) + 1
            if positions.get(m.ticker) or m.ticker in self._sure_open:
                continue
            ev = m.event_ticker or m.ticker.rsplit("-", 1)[0]
            if self._event_count(ev) >= self.ws.sure_max_per_event:
                why = f"already {self.ws.sure_max_per_event} bets on this event"
                status["skipped"][why] = status["skipped"].get(why, 0) + 1
                continue
            live = self.mode == "live" and cat in self.ws.sure_live_categories
            if live and lost >= self.ws.sure_daily_loss_limit_cents:
                status["skipped"]["daily loss limit hit"] = (
                    status["skipped"].get("daily loss limit hit", 0) + 1)
                continue
            if self.mode == "log":
                continue
            d = favourite_order(m, pick, cat, self.ws.sure_contracts)
            await self._sure_place(d, positions, m, live)

    async def _sure_place(self, d: Decision, positions: dict[str, int], m: Market,
                          live: bool) -> None:  # fmt: skip
        """Paper bet unless this category is allowed real money."""
        assert self._sure_open is not None
        mode = self.mode
        if not live:
            self.mode = "paper"  # paper fill, even while the bot is live
        try:
            filled, price = await self._execute(d, positions, m.event_ticker or m.ticker,
                                                check_risk=live)  # fmt: skip
        finally:
            self.mode = mode
        if filled:
            ev = m.event_ticker or m.ticker.rsplit("-", 1)[0]
            self._event_bets[ev] = self._event_count(ev) + 1
            self._sure_open[m.ticker] = ("live" if live else "paper", d.order.side, filled,
                                         filled * price)  # fmt: skip
            self.sure_status["bets"] = self.sure_status.get("bets", 0) + 1

    # ------------------------------------------------------------------
    # AI chart analyst (analyst.py)
    # ------------------------------------------------------------------
    def _ai_spent_today(self, now: datetime) -> float:
        day = now.date().isoformat()
        return sum(float(r.get("cost_cents") or 0) for r in self.datalog.rows("ai")
                   if str(r.get("t", "")).startswith(day))  # fmt: skip

    async def ai_cycle(self, http: Any) -> None:
        import os

        from kalshi_bot.weather import analyst

        now = self.now_fn()
        st = self.ai_status
        st["checked_at"] = now.isoformat(timespec="seconds")
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            st["error"] = "Add ANTHROPIC_API_KEY in Railway Variables to turn the AI on."
            return
        await self._ai_results()
        if self._sure_open is None:
            self._sure_open = self._sure_rebuild()
        if not self.ws.sure:  # the sure-bet loop normally settles bets; do it here instead
            await self._sure_settle()
        for asset in self.ws.ai_markets:
            try:
                ms = await self.client.get_markets(series_ticker=f"KX{asset}15M", status="open")
            except Exception as exc:  # noqa: BLE001
                st["error"] = f"Kalshi: {exc}"[:200]
                continue
            live = [m for m in ms if ends_at(m) and m.floor_strike]
            if not live:
                continue
            m = min(live, key=lambda x: ends_at(x) or now)
            secs = ((ends_at(m) or now) - now).total_seconds()
            due = [c for c in self.ws.ai_check_minutes_left
                   if secs <= c * 60 and (m.ticker, c) not in self._ai_done]  # fmt: skip
            if self._sure_open is None:
                self._sure_open = self._sure_rebuild()
            holding = self._sure_open.get(m.ticker)
            if holding:
                act = await self._ai_take_profit(m, holding)
                if act:
                    self.datalog.write("ai", ticker=m.ticker, asset=asset, step="price check",
                                       mins_left=round(secs / 60, 1), target=m.floor_strike,
                                       up_ask=m.yes_ask, down_ask=(100 - m.yes_bid)
                                       if m.yes_bid else None, action=act,
                                       reasoning="Our side reached the take-profit price.",
                                       cost_cents=0)  # fmt: skip
                    holding = self._sure_open.get(m.ticker)
                    if not holding:
                        continue
            self._ai_mkt[m.ticker] = m
            last = self._ai_last_at.get(m.ticker)
            watch = bool(holding) and self.ws.ai_exit_on_flip and (
                last is None or (now - last).total_seconds() >= self.ws.ai_monitor_seconds)
            drop = 0
            if holding and self.ws.ai_drop_recheck_cents:
                bid = self._ai_bid(m, holding[1])
                peak = max(self._ai_peak.get(m.ticker, 0), bid)
                self._ai_peak[m.ticker] = peak
                drop = peak - bid
                if m.ticker in self._ai_fast:  # the 2-second watcher saw the drop
                    drop = max(drop, self._ai_fast_drop.get(m.ticker, 0))
                if drop >= self.ws.ai_drop_recheck_cents and self.ws.ai_exit_on_flip:
                    watch = True  # price is falling fast: don't wait for the 2-minute recheck
            self._ai_fast.discard(m.ticker)
            relook = m.ticker in self._ai_relook_now and not holding
            self._ai_relook_now.discard(m.ticker)
            if not (due or watch or relook) or secs < 30:
                continue
            for c in due:
                self._ai_done.add((m.ticker, c))
            self._ai_last_at[m.ticker] = now
            spent = self._ai_spent_today(now)
            if spent >= self.ws.ai_daily_budget_cents:
                st["error"] = f"Daily AI budget used (${spent / 100:.2f}); back tomorrow."
                continue
            up_ask = m.yes_ask or None
            down_ask = (100 - m.yes_bid) if m.yes_bid else None
            try:
                charts = await analyst.gather(http, asset, now)
                prompt = analyst.build_prompt(charts, now, float(m.floor_strike or 0), secs,
                                              up_ask, down_ask)  # fmt: skip
                call = await analyst.ask_claude(http, key, self.ws.ai_model, prompt)
            except Exception as exc:  # noqa: BLE001
                logger.warning("AI analyst failed: %s", exc)
                st["error"] = f"{exc}"[:200]
                continue
            st["error"] = None
            self._ai_tickers[m.ticker] = asset
            row = {"ticker": m.ticker, "asset": asset, "mins_left": round(secs / 60, 1),
                   "price": round(charts.price, 2), "target": m.floor_strike,
                   "p_up": call.p_up, "up_ask": up_ask, "down_ask": down_ask,
                   "call": call.call, "key_levels": call.key_levels,
                   "reasoning": call.reasoning, "cost_cents": round(call.cost_cents, 2)}
            first = m.ticker not in self._ai_seen
            self._ai_seen.add(m.ticker)
            if holding:
                self._ai_peak[m.ticker] = self._ai_bid(m, holding[1])  # start fresh
                row["step"] = (f"fast recheck (fell {drop}c)"
                               if drop >= max(self.ws.ai_drop_recheck_cents, 1)
                               else "recheck (holding)")  # fmt: skip
                row["action"] = await self._ai_maybe_exit(m, holding, call.p_up)
            else:
                row["step"] = "fresh look" if relook else ("first look" if first else "check")
                stats = analyst.chop_stats(charts.m1, charts.price, float(m.floor_strike or 0))
                row.update(conditions=call.conditions, **stats)
                why = self._ai_chop_reason(call.conditions, stats)
                row["action"] = (f"no bet: choppy ({why})" if why else
                                 await self._ai_bet(m, call.p_up, up_ask, down_ask))  # fmt: skip
            self.datalog.write("ai", **row)
            st["last"] = row
            logger.warning("AI %s %.0f%% up (Kalshi Up %sc) -> %s: %s", m.ticker, call.p_up,
                           up_ask, row["action"], call.reasoning[:160])  # fmt: skip

    def _ai_chop_reason(self, conditions: str, stats: dict[str, float]) -> str:
        """Why this market is too choppy to open a bet ('' = fine)."""
        ws = self.ws
        if not ws.ai_skip_chop:
            return ""
        if ws.ai_min_efficiency and stats["efficiency"] < ws.ai_min_efficiency:
            return f"going nowhere, efficiency {stats['efficiency']:.2f}"
        if stats["volume_x"] < ws.ai_quiet_volume_x and stats["gap"] < ws.ai_quiet_gap_dollars:
            return (f"quiet ({stats['volume_x']:.1f}x volume) and only "
                    f"${stats['gap']:.0f} from the target")  # fmt: skip
        if conditions == "choppy" and ws.ai_skip_claude_choppy:
            return "Claude says choppy"
        return ""

    async def _ai_bet(self, m: Market, p_up: float, up_ask: int | None,
                      down_ask: int | None) -> str:  # fmt: skip
        """Paper bet (10 contracts) when Claude and Kalshi disagree enough; one per market."""
        if self._sure_open is None:
            self._sure_open = self._sure_rebuild()
        if m.ticker in self._sure_open or m.ticker in self._ai_exited:
            return "no bet: already bet this market"
        edge = self.ws.ai_edge_cents
        pick = None
        if self.ws.ai_follow:
            lean = p_up - 50
            if abs(lean) < max(self.ws.ai_min_lean, 0.01):
                return "no bet: about 50/50"  # Claude has no real read
            side, price = (Side.YES, up_ask) if lean > 0 else (Side.NO, down_ask)
            sure = p_up if lean > 0 else 100 - p_up
            if not price:
                return "no bet: no price on Kalshi"
            if price > self.ws.ai_max_price:
                return f"no bet: pick costs {price}c (over {self.ws.ai_max_price}c)"
            pick = (side, price, f"Claude picks {'Up' if lean > 0 else 'Down'} ({sure:.0f}%), "
                                 f"costs {price}c")  # fmt: skip
        elif up_ask and p_up - up_ask >= edge:
            pick = (Side.YES, up_ask, f"Claude {p_up:.0f}% Up vs Kalshi {up_ask}c")
        elif down_ask and (100 - p_up) - down_ask >= edge:
            pick = (Side.NO, down_ask, f"Claude {100 - p_up:.0f}% Down vs Kalshi {down_ask}c")
        if pick is None:
            return "no bet: not enough disagreement"
        side, price, why = pick
        live = self.mode == "live" and "AI analyst" in self.ws.sure_live_categories
        # Re-read the live order book: prices can move while Claude is thinking.
        try:
            q = book_quotes(await self.client.get_orderbook(m.ticker), side)
        except Exception as exc:  # noqa: BLE001
            logger.warning("AI order book read failed: %s", exc)
            q = None
        ask = q[0] if q else price
        if not ask:
            return "no bet: nobody selling on Kalshi"
        moved = price - ask  # + = the pick got cheaper = market moved against Claude's read
        if self.ws.ai_stale_cents and moved > self.ws.ai_stale_cents:
            if self._ai_relooks.get(m.ticker, 0) < self.ws.ai_max_relooks:
                self._ai_relooks[m.ticker] = self._ai_relooks.get(m.ticker, 0) + 1
                self._ai_relook_now.add(m.ticker)
                return (f"no bet: pick fell {price}c -> {ask}c while Claude was thinking; "
                        "taking a fresh look")  # fmt: skip
            return f"no bet: pick fell {price}c -> {ask}c while Claude was thinking"
        if ask > self.ws.ai_max_price:
            return f"no bet: pick now costs {ask}c (over {self.ws.ai_max_price}c)"
        price = min(ask + self.ws.ai_buy_slip, self.ws.ai_max_price) if live else ask
        d = Decision(
            order=OrderRequest(
                ticker=m.ticker, action=Action.BUY, side=side, count=self.ws.sure_contracts,
                type=OrderType.LIMIT, yes_price=price if side is Side.YES else None,
                no_price=price if side is Side.NO else None,
                time_in_force=TimeInForce.IMMEDIATE_OR_CANCEL, exchange_index=m.exchange_index,
            ),  # fmt: skip
            reason=f"AI bet [AI analyst]: {why}", kind="ai", p_model=p_up / 100,
            p_used=p_up / 100, edge=None, price=price,
        )
        positions, _, _ = await self._account()
        await self._sure_place(d, positions, m, live)
        if self._sure_open and m.ticker in self._sure_open:
            paid = self._sure_open[m.ticker][3] // max(self._sure_open[m.ticker][2], 1)
            return f"bought {'Up' if side is Side.YES else 'Down'} @{paid}c"
        return "no bet: order didn't fill"

    async def _ai_maybe_exit(self, m: Market, holding: tuple[str, Side, int, int],
                             p_up: float) -> str:  # fmt: skip
        """Sell if Claude's read has flipped against the side we hold."""
        side = holding[1]
        lean = p_up - 50 if side is Side.YES else 50 - p_up  # + = still with us
        if lean > -self.ws.ai_min_lean:
            return "held: read still the same way"
        return await self._ai_sell(
            m, holding, f"read flipped (Claude now {p_up:.0f}% Up)", "read flipped")

    def _ai_bid(self, m: Market, side: Side) -> int:
        return (m.yes_bid or 0) if side is Side.YES else (100 - m.yes_ask if m.yes_ask else 0)

    async def _ai_take_profit(self, m: Market, holding: tuple[str, Side, int, int]) -> str | None:
        tp = self.ws.ai_take_profit
        if not tp or self._ai_bid(m, holding[1]) < tp:
            return None
        return await self._ai_sell(m, holding, f"take profit at {tp}c+", "take profit",
                                   floor=tp - 3)  # fmt: skip

    async def _ai_sell(self, m: Market, holding: tuple[str, Side, int, int], why: str,
                       short: str, floor: int = 1) -> str:  # fmt: skip
        async with self._ai_sell_lock:  # the watcher and the main loop never both sell
            if self._sure_open is None or self._sure_open.get(m.ticker) != holding:
                return f"{short}: already sold"
            return await self._ai_sell_now(m, holding, why, short, floor)

    async def _ai_held(self, ticker: str, side: Side) -> int | None:
        """Contracts of ``side`` Kalshi says we really hold (None = couldn't check)."""
        try:
            live = await self.client.get_positions(ticker=ticker)
        except Exception as exc:  # noqa: BLE001
            logger.warning("AI sell check: positions lookup failed: %s", exc)
            return None
        pos = sum(p.position for p in live if p.ticker == ticker)
        return max(pos, 0) if side is Side.YES else max(-pos, 0)

    async def _ai_sell_now(self, m: Market, holding: tuple[str, Side, int, int], why: str,
                           short: str, floor: int) -> str:  # fmt: skip
        """Sell, then confirm with Kalshi that the contracts are really gone; if not,
        sell again (up to 4 tries) so a failed sell can never ride to zero unnoticed."""
        mode, side, n, cost = holding
        remaining, proceeds, last_got = n, 0, 0
        tries = 1 if mode == "paper" else self.ws.ai_sell_tries
        for attempt in range(tries):
            bid = self._ai_bid(m, side)
            try:  # the market summary can lag; sell against the live order book
                q = book_quotes(await self.client.get_orderbook(m.ticker), side)
                if q:
                    bid = q[2]
            except Exception as exc:  # noqa: BLE001
                logger.info("AI sell: order book read failed, using summary: %s", exc)
            if not bid:
                break
            slip = self.ws.order_bail_slip * (attempt + 1)
            price = bid if mode == "paper" else max(floor, bid - slip)
            d = Decision(
                order=OrderRequest(
                    ticker=m.ticker, action=Action.SELL, side=side, count=remaining,
                    type=OrderType.LIMIT, yes_price=price if side is Side.YES else None,
                    no_price=price if side is Side.NO else None,
                    time_in_force=TimeInForce.IMMEDIATE_OR_CANCEL,
                    exchange_index=m.exchange_index,
                ),  # fmt: skip
                reason=f"AI exit [AI analyst]: {why} - sold at {price}c"
                + (f" (try {attempt + 1})" if attempt else ""),
                kind="ai", p_model=None, p_used=None, edge=None, price=price,
            )
            saved = self.mode
            if mode == "paper":
                self.mode = "paper"
            try:
                positions, _, _ = await self._account()
                filled, got = await self._execute(d, positions, m.event_ticker or m.ticker,
                                                  check_risk=False)  # fmt: skip
            finally:
                self.mode = saved
            sold = filled
            if mode == "live":
                held = await self._ai_held(m.ticker, side)
                waits = 0
                while held is not None and filled and remaining - held < filled and waits < 3:
                    await asyncio.sleep(self.ws.ai_sell_check_delay)  # let Kalshi catch up
                    held = await self._ai_held(m.ticker, side)
                    waits += 1
                if held is not None:
                    sold = max(0, remaining - held)
                    if sold != filled:
                        msg = (f"sell reported {filled} filled but Kalshi shows {held} "
                               f"still held")  # fmt: skip
                        logger.error("AI SELL CHECK %s: %s", m.ticker, msg)
                        self.datalog.write("order_error", ticker=m.ticker, reason=msg)
            if sold:
                proceeds += sold * (got or price)
                last_got = got or price
                remaining -= sold
            if remaining <= 0:
                break
        sold_total = n - remaining
        if not sold_total:
            return f"{short}, sell didn't fill (still holding {n})"
        assert self._sure_open is not None
        sell_fee = fee_cents(last_got, sold_total, self.ws.fee_rate)
        pnl = proceeds - cost * sold_total // n - sell_fee
        if remaining:
            self._sure_open[m.ticker] = (mode, side, remaining, cost - cost * sold_total // n)
        else:
            del self._sure_open[m.ticker]
            self._ai_exited.add(m.ticker)
        logger.warning("AI SELL %s (%s): %d %s @%dc | pnl %+dc | still held %d", m.ticker,
                       short, sold_total, side.value, last_got, pnl, remaining)  # fmt: skip
        self.datalog.write("settle", ticker=m.ticker, result="sold", pnl=pnl)
        avg = proceeds // sold_total
        return f"SOLD @{avg}c: {short}" + (f" ({remaining} still held)" if remaining else "")

    async def _ai_results(self) -> None:
        """Record how each market Claude called finished (for the scoreboard)."""
        if not self._ai_tickers:
            done = {str(r.get("ticker")) for r in self.datalog.rows("ai_result")}
            self._ai_tickers = {str(r["ticker"]): str(r.get("asset")) for r in
                                self.datalog.rows("ai") if str(r.get("ticker")) not in done}
        for t in list(self._ai_tickers):
            try:
                m = await self.client.get_market(t)
            except Exception:  # noqa: BLE001
                continue
            if m.result in ("yes", "no"):
                self.datalog.write("ai_result", ticker=t, result=m.result)
                del self._ai_tickers[t]

    async def ai_watch(self) -> None:
        """Every 2 s: read the live order book for each open AI bet. Take profit the
        moment our side can be sold for 95c+, and flag a fast recheck on a 20c drop.
        Runs on its own, so a slow Claude call never delays it."""
        if not self._sure_open:
            return
        for t, holding in list(self._sure_open.items()):
            m = self._ai_mkt.get(t)
            if m is None or not is_fifteen(t):
                continue
            side = holding[1]
            try:
                q = book_quotes(await self.client.get_orderbook(t), side)
            except Exception as exc:  # noqa: BLE001
                logger.info("AI watch: order book %s failed: %s", t, exc)
                continue
            if not q:
                continue
            bid = q[2]
            live = m.model_copy(update=(
                {"yes_bid": bid} if side is Side.YES else {"yes_ask": 100 - bid if bid else None}
            ))  # fmt: skip
            act = await self._ai_take_profit(live, holding)
            if act:
                end = ends_at(live)
                secs = ((end - self.now_fn()).total_seconds()) if end else 0
                self.datalog.write("ai", ticker=t, asset="BTC", step="price check",
                                   mins_left=round(secs / 60, 1), target=m.floor_strike,
                                   up_ask=live.yes_ask, down_ask=None, action=act,
                                   reasoning="Our side reached the take-profit price "
                                   "(live order book).", cost_cents=0)  # fmt: skip
                continue
            if self.ws.ai_drop_recheck_cents:
                peak = max(self._ai_peak.get(t, 0), bid)
                self._ai_peak[t] = peak
                if peak - bid >= self.ws.ai_drop_recheck_cents and t not in self._ai_fast:
                    self._ai_fast.add(t)
                    self._ai_fast_drop[t] = peak - bid
                    if self._ai_wake is not None:
                        self._ai_wake.set()  # wake the main loop now, not in 15 s

    async def _ai_watch_loop(self) -> None:
        while self._running:
            try:
                await self.ai_watch()
            except Exception:
                logger.exception("AI watch failed; continuing")
            await asyncio.sleep(self.ws.ai_watch_seconds)

    async def _chart_loop(self) -> None:
        """Paper test: chart-reading Claude (chartbot.py), every 15 s."""
        import os

        import httpx

        async with httpx.AsyncClient(follow_redirects=True) as http:
            while self._running:
                key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
                if key:
                    try:
                        await self.chart.cycle(http, key)
                    except Exception:
                        logger.exception("chart test cycle failed; continuing")
                await asyncio.sleep(15)

    async def _wx_loop(self) -> None:
        """Paper test: Claude trades every weather market (wxbot.py), every minute."""
        import os

        import httpx

        async with httpx.AsyncClient(follow_redirects=True) as http:
            while self._running:
                key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
                if not key:
                    self.wx.status["error"] = "Add ANTHROPIC_API_KEY in Railway Variables."
                else:
                    try:
                        await self.wx.cycle(http, key)
                    except Exception:
                        logger.exception("weather claude cycle failed; continuing")
                await asyncio.sleep(60)

    async def _hedge_loop(self) -> None:
        """Paper test: rule-based hedge scanner across every market (hedge.py)."""
        import httpx

        async with httpx.AsyncClient(follow_redirects=True) as http:
            while self._running:
                try:
                    await self.hedge.cycle(http)
                except Exception:
                    logger.exception("hedge scanner cycle failed; continuing")
                await asyncio.sleep(self.ws.hedge_scan_seconds)

    async def _ai_loop(self) -> None:
        import httpx

        self._ai_wake = asyncio.Event()
        async with httpx.AsyncClient(follow_redirects=True) as http:
            while self._running:
                try:
                    await self.ai_cycle(http)
                except Exception:
                    logger.exception("AI analyst cycle failed; continuing")
                try:
                    await asyncio.wait_for(self._ai_wake.wait(), timeout=15)
                except (TimeoutError, asyncio.TimeoutError):
                    pass
                self._ai_wake.clear()

    async def _sure_loop(self) -> None:
        while self._running:
            try:
                await self.sure_cycle()
            except Exception:
                logger.exception("sure cycle failed; continuing")
                self.last_error = (
                    f"{datetime.now(UTC):%H:%M:%S} UTC: {traceback.format_exc(limit=1)}"
                )
            await asyncio.sleep(self.ws.sure_poll_seconds)

    async def fast_cycle(self) -> None:
        now = self.now_fn()
        positions, budget, _ = await self._account()
        fast: list[dict[str, Any]] = []
        if self.ws.sports:
            fast += await self._live_sports(now, positions, budget)
        if self.ws.prices:
            fast += await self._live_prices(now, positions, budget)
        self._fast_snaps = fast
        self.last_snapshots = self._slow_snaps + fast

    async def fifteen_cycle(self) -> None:
        """One pass of the 15-minute plan over every open 15M market."""
        now = self.now_fn()
        status: dict[str, Any] = {
            "checked_at": now.isoformat(timespec="seconds"), "markets": 0, "error": None,
        }  # fmt: skip
        self.fifteen_status = status
        try:
            markets = await self.client.get_all_markets(
                min_close_ts=int(now.timestamp()),
                max_close_ts=int(now.timestamp() + 16 * 60),
                mve_filter="exclude",
            )
        except Exception as exc:
            logger.warning("15-min market fetch failed: %s", exc)
            status["error"] = f"Kalshi search failed: {exc}"[:200]
            return
        positions, _, _ = await self._account()
        try:
            await self._guard_positions(
                positions, {m.ticker: m for m in markets if is_fifteen(m.ticker)}
            )
        except Exception:  # noqa: BLE001 - the safety net must not stop trading
            logger.exception("position guard failed")
        for m in markets:
            if not is_fifteen(m.ticker):
                continue
            close = _parse_ts(m.close_time)
            if close is None or (m.status or "active") not in ("active", "open", "initialized"):
                continue
            asset = asset_for(m.ticker.split("-")[0])
            plan = self.fifteen_plans.get(m.ticker)
            if plan is None:
                plan = Plan(m.ticker, _parse_ts(m.open_time) or close - timedelta(minutes=15),
                            close, asset)  # fmt: skip
                held = positions.get(m.ticker, 0)
                if held:  # restarted mid-market: pick the position back up
                    pos = self.ledger.positions.get(m.ticker)
                    plan.side = Side.YES if held > 0 else Side.NO
                    plan.count = plan.bought = abs(held)
                    cost = pos.cost_cents if pos else next(
                        (p["cost_cents"] for p in (self.live_account or {}).get("positions", [])
                         if p["ticker"] == m.ticker), 0)  # fmt: skip
                    # Live: what Kalshi says we paid. Target and bail both hang on it.
                    plan.entry = round(cost / abs(held)) or 50
                    if self.ws.fifteen_dip or self.ws.fifteen_late:
                        plan.leg = "dip" if plan.entry < 50 else "late"
                    else:  # the setups (a deploy restarts the bot mid-market)
                        plan.leg = ("scalp" if plan.entry < 50 else
                                    "pullback" if plan.entry < 80 else "momo")  # fmt: skip
                        if plan.entry < 50 and self.ws.underdog and not self.ws.scalp:
                            plan.leg = "underdog"
                            plan.underdogs = 1
                        plan.trades = 1
                        plan.pullbacks = 1 if plan.leg == "pullback" else 0
                    if self.mode == "live" and self.ws.resting_take_profit:
                        await self._adopt_take_profit(plan, m)
                elif (self.mode == "live" and (now - plan.open_time).total_seconds() > 10
                        and await self._already_traded(m.ticker)):  # fmt: skip
                    # Restarted after this market's trade was closed: don't count from zero.
                    plan.trades, plan.done = self.ws.setup_max_trades, True
                    plan.note = "already traded this market"
                self.fifteen_plans[m.ticker] = plan
            status["markets"] += 1
            if self.ws.lagwatch and (m.ticker.split("-")[0].upper().removeprefix("KX")
                                     .removesuffix("15M")) in self.ws.lag_markets:  # fmt: skip
                self.lag_markets[m.ticker] = m
            if asset is not None and asset not in CRYPTO and in_futures_break(close):
                plan.note = "futures daily break (5-6pm ET): skipped"
                continue
            elapsed = (now - plan.open_time).total_seconds()
            left = (close - now).total_seconds()
            ticks = (
                self.price_feed.snapshot(PRODUCTS[asset])
                if asset is not None and self.price_feed is not None
                else ()
            )
            if asset is not None and ticks and (now - ticks[-1].timestamp).total_seconds() <= 30:
                self.price_history.update(asset, ticks[-1].timestamp, ticks[-1].price)
            if asset is not None and ticks:
                self.chart_history.add_ticks(asset, ticks)
            if self.ws.chart:
                read = self.chart_history.read(asset, now, self._chart_rules())
                plan.chart = read.as_dict() if read is not None else None
            self._record_sample(plan, m, ticks, now, left)
            if elapsed <= self.ws.fifteen_dip_seconds and plan.leg is None:
                plan.trend = trend_from_ticks(
                    ticks, now, self.ws.fifteen_trend_minutes, self.ws.fifteen_trend_strength
                )
            plan.kind = contract_kind(m)
            plan.trend_1h = self.price_history.change(asset, now, 60) if asset else None
            if m.yes_bid is not None and m.yes_ask:
                plan.kal_hist.append((round(left), (m.yes_bid + m.yes_ask) / 2))
                plan.kal_hist = plan.kal_hist[-400:]
            fresh = bool(ticks) and (now - ticks[-1].timestamp).total_seconds() <= 30
            plan.momo = momentum(ticks, now, vol_per_sqrt_second(ticks, now)) if fresh else None
            if self.mode == "live" and plan.tp_order_id:
                self._sync_take_profit(plan, m, positions.get(m.ticker, 0))
            plan.skip = None
            if plan.leg in ("dip", "late"):
                move = decide(plan, m, now, self.ws)
            else:
                move = decide_setups(plan, m, now, self.ws)
                if plan.skip and plan.skip_side is not None:
                    self._dipwatch("skip", plan, m, now, plan.skip_side, plan.skip_ask, plan.skip)
                old_methods = self.ws.fifteen_dip or self.ws.fifteen_late
                if move is None and plan.leg is None and old_methods:
                    move = decide(plan, m, now, self.ws)
            if move is None or self.mode == "log":
                continue
            await self._fifteen_order(plan, m, move, positions)
        await self._check_watch(now)
        await self._settle_fifteen(now)
        await self._record_markets(now)
        self.price_history.save(now)
        self.chart_history.save(now)
        cutoff = now - timedelta(hours=1)
        for t in [t for t, p in self.fifteen_plans.items() if p.close_time < cutoff]:
            del self.fifteen_plans[t]
        live = [p for p in self.fifteen_plans.values() if p.close_time > now]
        status["open"] = sum(1 for p in live if p.count > 0)
        status["plans"] = [
            {
                "ticker": p.ticker, "trend": p.trend, "leg": p.leg,
                "side": p.side.value if p.side else None, "entry": p.entry,
                "count": p.count, "note": p.note,
                "min_left": round((p.close_time - now).total_seconds() / 60, 1),
            }
            for p in sorted(live, key=lambda p: p.close_time)
        ]  # fmt: skip

    def _record_sample(
        self, plan: Plan, m: Market, ticks: Sequence[UnderlyingTick], now: datetime, left: float
    ) -> None:
        """Separation and both sides' prices, every check in the last 5 minutes."""
        plan.sep_now = None
        price = None
        if ticks and (now - ticks[-1].timestamp).total_seconds() <= 30:
            price = ticks[-1].price
            sep = separation(m, price, vol_per_sqrt_second(ticks, now), left)
            if sep is not None:
                plan.line = sep.line
                plan.sep_now = (sep.z, sep.pct, sep.ahead)
        if left > self.ws.fifteen_record_seconds:
            return
        z, pct, ahead = plan.sep_now or (None, None, None)
        self._comeback_check(plan, m, z, ahead, left)
        mo = plan.momo or {}
        plan.samples.append([
            round(left), m.yes_bid, m.yes_ask,
            None if price is None else round(price, 6),
            None if z is None else round(z, 2), None if pct is None else round(pct, 4), ahead,
            # momentum (previous check): signed 1-min move, share of ticks same way, volume x
            round(mo["moves"] * mo["dir"], 2) if mo else None,
            round(mo["same_way"], 2) if mo else None,
            round(mo["volume_x"], 2) if mo else None,
        ])  # fmt: skip

    def _comeback_check(
        self, plan: Plan, m: Market, z: float | None, ahead: str | None, left: float
    ) -> None:
        """Comeback test: buy the trailing side when it's 0.5-2 moves behind and
        cheap. One per market, held to the end, kept out of the ledger."""
        ws = self.ws
        if not ws.comeback or plan.comeback is not None or z is None or ahead is None:
            return
        if (
            left <= ws.fifteen_stop_seconds
            or not ws.comeback_min_moves <= z <= ws.comeback_max_moves
        ):
            return
        side = Side.NO if ahead == "yes" else Side.YES
        ask, _, _, _ = quotes(m, side)
        if not ask or ask > ws.comeback_max_price:
            return
        n = ws.comeback_stake_cents // ask
        plan.comeback = {
            "side": side.value, "price": ask, "contracts": n, "secs_left": round(left),
            "moves": round(z, 2), "fee": fee_cents(ask, n, ws.fee_rate),
            **tag(self.price_history.trends(plan.asset, self.now_fn()),
                  side_is_up(contract_kind(m), side.value)),
        }  # fmt: skip
        logger.info("COMEBACK TEST %s: %s x%d @ %dc, %.2f moves behind, %ds left",
                    plan.ticker, side.value, n, ask, z, left)  # fmt: skip

    async def _record_markets(self, now: datetime) -> None:
        """Once Kalshi posts a result, save the market's last-5-minute record."""
        if time.monotonic() - self._last_market_record < 20:
            return
        self._last_market_record = time.monotonic()
        for plan in list(self.fifteen_plans.values()):
            if plan.recorded or not plan.samples or plan.close_time > now - timedelta(seconds=20):
                continue
            if plan.close_time < now - timedelta(minutes=30):
                plan.recorded = True  # gave up waiting
                continue
            try:
                m = await self.client.get_market(plan.ticker)
            except Exception as exc:
                logger.debug("market record %s failed: %s", plan.ticker, exc)
                continue
            if m.result not in ("yes", "no"):
                continue
            self.market_log.write({
                "ticker": plan.ticker, "asset": plan.asset, "line": plan.line,
                "result": m.result, "traded": plan.leg, "samples": plan.samples,
            })  # fmt: skip
            plan.recorded = True
            cb = plan.comeback
            if cb is not None:
                won = cb["side"] == m.result
                pnl = ((100 - cb["price"]) if won else -cb["price"]) * cb["contracts"] - cb["fee"]
                self.datalog.write("comeback", ticker=plan.ticker, result=m.result,
                                   won=won, pnl=pnl, **cb)  # fmt: skip

    async def _fresh_order(self, plan: Plan, m: Market, move: Move) -> tuple[int, int, int] | None:
        """Re-price a 15-minute order off the live order book.

        The market list the bot polls can be seconds old, and a dip is often gone
        by the time an order lands (Dec 18 live: 4 BTC buys in 20 s, 0 filled).
        Returns (limit, count, paper fill price), or None to skip this order.
        """
        if not self.ws.fresh_quotes:
            return move.price, move.count, move.price
        try:
            book = await self.client.get_orderbook(m.ticker)
        except Exception:  # noqa: BLE001 - fall back to the market list's price
            book = None
        q = book_quotes(book, move.side)
        if q is None:
            return move.price, move.count, move.price
        ask, ask_size, bid, _ = q
        if move.buy:
            lo, hi = (
                (self.ws.pullback_min_price, self.ws.pullback_max_price)
                if move.leg == "pullback"
                else (self.ws.underdog_min_price, self.ws.underdog_max_price)
                if move.leg == "underdog" else (1, move.price + self.ws.order_buy_slip)
            )  # fmt: skip
            if not ask or not lo <= ask <= hi:
                plan.note = f"dip gone: ask now {ask or 'none'}c (saw {move.price}c)"
                if move.leg in ("pullback", "underdog"):
                    self._dipwatch("skip", plan, m, self.now_fn(), move.side, ask,
                                   plan.note, book=q)  # fmt: skip
                return None
            limit = min(ask + self.ws.order_buy_slip, hi)
            stake = move.price * move.count
            count = max(0, stake // limit)
            if self.mode == "paper" and ask_size:
                count = min(count, ask_size)
            return (limit, count, ask) if count > 0 else None
        if not bid:
            plan.note = "no buyers in the book right now"
            return None
        if _is_take(move) and self.ws.resting_take_profit and plan.leg in ("pullback", "underdog"):
            target = min(99, plan.entry + self._take_cents(plan))
            if bid < target:
                return None
            return target, move.count, target  # what a resting order at the target gets
        limit = max(1, bid - self.ws.order_bail_slip) if not _is_take(move) else bid
        return limit, move.count, bid

    async def _fifteen_order(
        self, plan: Plan, m: Market, move: Move, positions: dict[str, int]
    ) -> None:
        action = Action.BUY if move.buy else Action.SELL
        if (move.buy and move.leg == "underdog" and self.mode == "live"
                and self.ws.underdog_paper_only):  # fmt: skip
            self._dipwatch("skip", plan, m, self.now_fn(), move.side, move.price,
                           "underdog is paper-only while live: would buy here")  # fmt: skip
            plan.note = f"underdog (paper-only): would buy {move.side.value.upper()} at {move.price}c"
            return
        if not move.buy and self.mode == "live" and (
            plan.tp_order_id or plan.leg in ("pullback", "underdog")
        ):
            if plan.tp_order_id and _is_take(move):
                return  # the resting order on Kalshi takes the profit
            # Clear every resting sell of ours on this market before selling, so
            # none can fill after we're out and open the other side.
            held = await self._cancel_take_profit(plan, m)
            if held <= 0:
                return
            move = replace(move, count=min(move.count, held))
        fresh = await self._fresh_order(plan, m, move)
        if fresh is None:
            return
        limit, count, paper_price = fresh
        order = OrderRequest(
            ticker=m.ticker,
            action=action,
            side=move.side,
            count=count,
            type=OrderType.LIMIT,
            yes_price=limit if move.side is Side.YES else None,
            no_price=limit if move.side is Side.NO else None,
            time_in_force=TimeInForce.IMMEDIATE_OR_CANCEL,
            exchange_index=m.exchange_index,
        )
        # Paper fills at the book's real price; live sends the limit and Kalshi
        # fills at the best price available (reported back by _execute).
        d = Decision(order=order, reason=move.reason, kind="entry" if move.buy else "exit",
                     price=paper_price if self.mode == "paper" else limit)  # fmt: skip
        filled, price = await self._execute(d, positions, m.event_ticker or m.ticker,
                                            check_risk=False)  # fmt: skip
        if not filled:
            return
        if move.buy:
            plan.entry_sep = plan.sep_now
            plan.trend_tag = tag(
                self.price_history.trends(plan.asset, self.now_fn()),
                side_is_up(contract_kind(m), move.side.value),
            )
            plan.leg = move.leg or ("dip" if move.price <= self.ws.fifteen_dip_price else "late")
            plan.trades += 1
            if plan.leg == "pullback":
                plan.pullbacks += 1
            plan.path = []
            plan.side, plan.entry = move.side, price
            plan.bought = plan.count = filled
            plan.bail_since = None
            plan.entry_fee = fee_cents(price, filled, self.ws.fee_rate)
            if plan.leg == "underdog":
                plan.underdogs += 1
            if plan.leg in ("pullback", "underdog"):
                self._dipwatch("buy", plan, m, self.now_fn(), move.side, price,
                               f"bought {filled} @ {price}c", force=True)  # fmt: skip
            if (self.mode == "live" and self.ws.resting_take_profit
                    and plan.leg in ("pullback", "underdog")):  # fmt: skip
                await self._place_take_profit(plan, m)
        else:
            self._book_sell(plan, m, move.side, filled, price, move.reason)

    def _book_sell(self, plan: Plan, m: Market, side: Side, filled: int, price: int,
                   reason: str) -> None:  # fmt: skip
        """Bookkeeping after contracts are sold (an IOC sell or the resting order)."""
        plan.count -= filled
        # Selling closes the trade without a settlement: log its result
        # like one so the results table and CSV count it.
        self.datalog.write("settle", ticker=m.ticker, result="sold",
                           pnl=(price - plan.entry) * filled)  # fmt: skip
        w = self.fifteen_watch.setdefault(m.ticker, {
            "ticker": m.ticker, "side": side.value, "paid": plan.entry,
            "close": plan.close_time.isoformat(), "sold": 0, "sold_cents": 0,
            "exit": reason.split(":")[0].split(",")[0].strip(),
        })  # fmt: skip
        w["sold"] += filled
        w["sold_cents"] += filled * price
        self._save_watch()
        if plan.count <= 0:
            self._log_path(plan, None)
            if plan.leg in ("scalp", "momo", "pullback", "underdog"):
                # Setups can trade the same market again (up to setup_max_trades).
                plan.count, plan.leg, plan.side, plan.entry, plan.bought = 0, None, None, 0, 0
                plan.done = plan.trades >= self.ws.setup_max_trades
            else:
                plan.count, plan.done = 0, True
            plan.tp_order_id, plan.tp_price = None, 0

    # --- what the bot saw at every trend dip buy and skip ---------------------
    def _dipwatch(self, event: str, plan: Plan, m: Market, now: datetime, side: Side,
                  ask: int, why: str, book: Any = None, force: bool = False) -> None:  # fmt: skip
        """One row per buy, and per market and reason for skips (dipwatch.csv)."""
        key = (m.ticker, event, re.sub(r"[\d.]+", "#", why))
        seen = self.__dict__.setdefault("_dipwatch_seen", set())
        if key in seen and not force:
            return
        seen.add(key)
        c = plan.chart or {}
        mo = plan.momo or {}
        up = side_is_up(plan.kind, side.value)
        sign = 1 if up else -1
        tr = self.price_history.trends(plan.asset, now)
        vwap, band, price = c.get("vwap"), c.get("band"), c.get("price")
        sep = plan.sep_now or (None, None, None)
        row = {
            "event": event, "ticker": m.ticker, "coin": plan.asset, "why": why,
            "secs_in": round((now - plan.open_time).total_seconds()),
            "side": "up" if up else "down", "ask": ask,
            "mood": c.get("mood"), "trend30": c.get("trend"),
            "vs_vwap_bands": (round((price - vwap) / band, 2)
                              if price and vwap and band else None),
            "spike": c.get("spike"), "wick_up": c.get("wick_up"), "wick_down": c.get("wick_down"),
            "trend_1h_pct": tr.get("1h"), "trend_4h_pct": tr.get("4h"),
            "coin_60s_moves_with": (round(sign * mo["move60"], 2)
                                    if mo.get("move60") is not None else None),
            "same_way": mo.get("same_way"), "volume_x": mo.get("volume_x"),
            "sep_moves": sep[0], "sep_pct": sep[1],
            "book_ask_size": book[1] if book else None, "book_bid": book[2] if book else None,
            "book_bid_size": book[3] if book else None,
        }  # fmt: skip
        self.datalog.write("dipwatch", **row)
        if event == "skip":
            logger.info("trend dip skipped %s %s @%sc: %s", m.ticker, row["side"], ask, why)

    def _take_cents(self, plan: Plan) -> int:
        return (self.ws.underdog_take_profit if plan.leg == "underdog"
                else self.ws.pullback_take_profit)  # fmt: skip

    # --- live: resting take-profit order -----------------------------------
    async def _place_take_profit(self, plan: Plan, m: Market) -> None:
        """Rest a sell at entry + take profit, so it fills the moment a buyer shows."""
        if plan.side is None or plan.count <= 0:
            return
        price = min(99, plan.entry + self._take_cents(plan))
        order = OrderRequest(
            ticker=m.ticker, action=Action.SELL, side=plan.side, count=plan.count,
            type=OrderType.LIMIT,
            yes_price=price if plan.side is Side.YES else None,
            no_price=price if plan.side is Side.NO else None,
            time_in_force=TimeInForce.GOOD_TILL_CANCELED,
            exchange_index=m.exchange_index,
        )  # fmt: skip
        try:
            resp = await self.client.create_order(order)
        except Exception:
            logger.exception("Take-profit order failed: %s", order)
            self.datalog.write("order_error", ticker=m.ticker, reason="take-profit order")
            return
        plan.tp_order_id, plan.tp_price = resp.order_id, price
        plan.tp_exchange_index = m.exchange_index
        plan.note = f"trend dip: take-profit order resting at {price}c"
        logger.warning("LIVE take-profit order resting: sell %s x%d @%dc", plan.side.value,
                       plan.count, price)  # fmt: skip
        if resp.fill_count:  # a buyer was already there
            self._take_profit_filled(plan, m, resp.fill_count)

    def _take_profit_filled(self, plan: Plan, m: Market, n: int) -> None:
        n = min(n, plan.count)
        if n <= 0 or plan.side is None:
            return
        price = plan.tp_price
        reason = (f"trend dip: take-profit order filled at {price}c "
                  f"(paid {plan.entry}c, +{price - plan.entry}c)")  # fmt: skip
        logger.warning("LIVE exit sell %s x%d @%dc (resting order) | %s", plan.side.value, n,
                       price, reason)  # fmt: skip
        self.datalog.write(
            "order", mode=self.mode, kind="exit", event=m.event_ticker or m.ticker,
            ticker=m.ticker, action="sell", side=plan.side.value, count=n, limit=price,
            filled=n, fill_price=price, p_model=None, p_used=None, edge=None, reason=reason,
        )  # fmt: skip
        self._book_sell(plan, m, plan.side, n, price, reason)

    def _sync_take_profit(self, plan: Plan, m: Market, signed_held: int) -> None:
        """Kalshi's position shrinking means the resting order sold some."""
        held = abs(signed_held)
        if held < plan.count:
            self._take_profit_filled(plan, m, plan.count - held)

    async def _cancel_take_profit(self, plan: Plan, m: Market) -> int:
        """Cancel the resting order before a bail; returns contracts still held."""
        order_id = plan.tp_order_id
        sure = True
        if order_id and not await self._cancel_resting(order_id, plan.tp_exchange_index, m.ticker):
            # Could not cancel: remember it and keep trying every cycle, so it can't
            # fill later and open a position we never meant to have.
            self._stale_orders[order_id] = (m.ticker, plan.tp_exchange_index)
            sure = False
        # Belt and braces: ask Kalshi what is still resting on this market and
        # cancel any take-profit-style sell of our side the bot lost track of.
        try:
            resting = await self.client.get_orders(ticker=m.ticker, status="resting")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Resting order lookup failed: %s", exc)
            resting, sure = [], False
        for o in resting:
            if o.order_id == order_id or o.action is not Action.SELL or o.side is not plan.side:
                continue
            if not await self._cancel_resting(o.order_id, m.exchange_index, m.ticker):
                self._stale_orders[o.order_id] = (m.ticker, m.exchange_index)
                sure = False
        if not sure and plan.side is not None:
            self._orphan_watch[m.ticker] = (plan.side, plan.count)
        try:
            live = await self.client.get_positions(ticker=m.ticker)
            held = next((p.position for p in live if p.ticker == m.ticker), 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Position check after cancel failed: %s", exc)
            held = plan.count
        self._sync_take_profit(plan, m, held)
        plan.tp_order_id = None
        return plan.count

    async def _cancel_resting(self, order_id: str, exchange_index: int | None,
                              ticker: str) -> bool:  # fmt: skip
        for attempt in (1, 2):
            try:
                await self.client.cancel_order(order_id, exchange_index, ticker)
                return True
            except Exception as exc:  # noqa: BLE001 - it may have just filled
                logger.warning("Cancel order %s (%s) failed (try %d): %s", order_id, ticker,
                               attempt, exc)  # fmt: skip
        self.datalog.write("order_error", ticker=ticker, reason=f"cancel failed: {order_id}")
        return False

    async def _guard_positions(self, positions: dict[str, int], markets: dict[str, Market]) -> None:
        """Live safety net, every cycle, for resting take-profit orders a bail
        could not cancel.

        1. Keep trying to cancel them.
        2. If one filled after the bot was already out, it opened the opposite
           side (selling Up you don't own = buying Down): sell that at once.
        Only these markets and only that side/size are touched, so the owner's
        own manual trades are never closed.
        """
        if self.mode != "live":
            return
        for order_id, (ticker, idx) in list(self._stale_orders.items()):
            if await self._cancel_resting(order_id, idx, ticker):
                del self._stale_orders[order_id]
        for ticker, (tp_side, tp_count) in list(self._orphan_watch.items()):
            m = markets.get(ticker)
            if m is None:  # market closed
                del self._orphan_watch[ticker]
                continue
            held = positions.get(ticker, 0)
            opposite = Side.NO if tp_side is Side.YES else Side.YES
            if (held < 0 and opposite is Side.NO) or (held > 0 and opposite is Side.YES):
                n = min(abs(held), tp_count)
                await self._close_unexpected(m, opposite, n)
                self._orphan_watch[ticker] = (tp_side, tp_count - n)
                if tp_count - n <= 0:
                    del self._orphan_watch[ticker]

    async def _close_unexpected(self, m: Market, side: Side, n: int) -> None:
        try:
            book = await self.client.get_orderbook(m.ticker)
        except Exception:  # noqa: BLE001
            book = None
        q = book_quotes(book, side)
        bid = q[2] if q else 0
        price = max(1, bid - self.ws.order_bail_slip) if bid else 1
        order = OrderRequest(
            ticker=m.ticker, action=Action.SELL, side=side, count=n, type=OrderType.LIMIT,
            yes_price=price if side is Side.YES else None,
            no_price=price if side is Side.NO else None,
            time_in_force=TimeInForce.IMMEDIATE_OR_CANCEL, exchange_index=m.exchange_index,
        )  # fmt: skip
        logger.error("UNEXPECTED POSITION %s: %s x%d - selling at %dc", m.ticker, side.value, n,
                     price)  # fmt: skip
        try:
            resp = await self.client.create_order(order)
            filled = resp.fill_count
        except Exception:
            logger.exception("Closing unexpected position failed: %s", order)
            filled = 0
        self.datalog.write(
            "order", mode=self.mode, kind="safety", event=m.event_ticker or m.ticker,
            ticker=m.ticker, action="sell", side=side.value, count=n, limit=price,
            filled=filled, fill_price=price, p_model=None, p_used=None, edge=None,
            reason=f"safety: closed a position the bot didn't mean to hold ({n} {side.value})",
        )  # fmt: skip

    async def _already_traded(self, ticker: str) -> bool:
        """Did any order of ours fill here? If Kalshi can't say, assume yes (sit out)."""
        series = ticker.split("-")[0].upper().removeprefix("KX").removesuffix("15M")
        if self.ws.setup_markets and series not in self.ws.setup_markets:
            return False  # never traded anyway: save the request
        try:
            orders = await self.client.get_orders(ticker=ticker)
        except Exception as exc:
            logger.warning("order history lookup %s failed, sitting it out: %s", ticker, exc)
            return True
        return any(o.fill_count > 0 for o in orders)

    async def _adopt_take_profit(self, plan: Plan, m: Market) -> None:
        """After a restart, keep using a take-profit order that is still resting."""
        try:
            orders = await self.client.get_orders(ticker=m.ticker, status="resting")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Resting order lookup failed: %s", exc)
            return
        for o in orders:
            if o.action is Action.SELL and o.side is plan.side:
                plan.tp_order_id = o.order_id
                plan.tp_exchange_index = m.exchange_index
                plan.tp_price = (o.yes_price if plan.side is Side.YES else o.no_price) or 0
                if plan.tp_price:
                    return
        if plan.leg in ("pullback", "underdog") and plan.count > 0:
            await self._place_take_profit(plan, m)

    async def _settle_fifteen(self, now: datetime) -> None:
        """Paper: settle 15-minute bets as soon as Kalshi posts the result
        (the general settlement check only runs every 15 minutes)."""
        if self.mode != "paper" or time.monotonic() - self._last_fifteen_settle < 20:
            return
        self._last_fifteen_settle = time.monotonic()
        for ticker in [t for t in self.ledger.positions if is_fifteen(t)]:
            plan = self.fifteen_plans.get(ticker)
            close = plan.close_time if plan else window_end(ticker)
            if close is not None and close > now - timedelta(seconds=5):
                continue  # still running
            try:
                m = await self.client.get_market(ticker)
            except Exception as exc:
                logger.debug("15-min settlement lookup %s failed: %s", ticker, exc)
                continue
            if m.result in ("yes", "no"):
                pnl = self.ledger.settle(ticker, m.result)
                logger.warning("PAPER SETTLED %s -> %s | pnl %+dc", ticker, m.result, pnl)
                self.datalog.write("settle", ticker=ticker, result=m.result, pnl=pnl)
                if plan is not None:
                    self._log_path(plan, m.result)

    def _log_path(self, plan: Plan, result: str | None) -> None:
        """Our side's price from entry to exit, for choosing a stop loss later."""
        if not plan.path or plan.side is None:
            return
        low_left, low = min(plan.path, key=lambda p: (p[1], -p[0]))
        self.datalog.write(
            "path", ticker=plan.ticker,
            method={"dip": "25c", "scalp": "scalp", "momo": "momentum",
                    "pullback": "trend dip", "underdog": "underdog"}.get(plan.leg or "", "95c"),
            side=plan.side.value, paid=plan.entry, contracts=plan.bought, result=result,
            won=None if result is None else plan.side.value == result,
            lowest=low, lowest_secs_left=low_left, highest=max(b for _, b in plan.path),
            path=plan.path,
            entry_moves=None if plan.entry_sep is None or plan.entry_sep[0] is None
            else round(plan.entry_sep[0], 2),
            entry_pct=None if plan.entry_sep is None else round(plan.entry_sep[1], 4),
            pnl=None if result is None else
            (100 - plan.entry if plan.side.value == result else -plan.entry) * plan.bought
            - plan.entry_fee,
            **(plan.trend_tag or {}),
        )  # fmt: skip

    def _save_watch(self) -> None:
        try:
            self._watch_path.parent.mkdir(parents=True, exist_ok=True)
            self._watch_path.write_text(json.dumps(self.fifteen_watch), encoding="utf-8")
        except OSError as exc:
            logger.warning("could not save sold-trade watch list: %s", exc)

    async def _check_watch(self, now: datetime) -> None:
        """For trades sold early: once Kalshi has the result, log what holding
        would have done (a "stopcheck" row)."""
        if not self.fifteen_watch or time.monotonic() - self._last_watch_check < 20:
            return
        self._last_watch_check = time.monotonic()
        changed = False
        for ticker, w in list(self.fifteen_watch.items()):
            close = _parse_ts(w.get("close"))
            if close is None or close > now - timedelta(seconds=30):
                continue
            if close < now - timedelta(days=2):
                del self.fifteen_watch[ticker]
                changed = True
                continue
            try:
                m = await self.client.get_market(ticker)
            except Exception as exc:
                logger.debug("result check %s failed: %s", ticker, exc)
                continue
            result = (m.result or "").lower()
            if result not in ("yes", "no"):
                continue
            sold, paid = int(w["sold"]), int(w["paid"])
            won = w["side"] == result
            actual = int(w["sold_cents"]) - paid * sold
            if_held = (100 - paid if won else -paid) * sold
            self.datalog.write(
                "stopcheck", ticker=ticker, exit=w.get("exit", ""), side=w["side"],
                contracts=sold, paid=paid, sold_at=round(int(w["sold_cents"]) / max(sold, 1)),
                result=result, would_have_won=won, actual_cents=actual,
                if_held_cents=if_held, selling_helped_cents=actual - if_held,
            )  # fmt: skip
            del self.fifteen_watch[ticker]
            changed = True
        if changed:
            self._save_watch()

    async def _lag_loop(self) -> None:
        """Log-only: does Kalshi lag Bitcoin at real order-book prices? (lagwatch.py)"""
        while self._running:
            try:
                await self.lag_tick()
            except Exception:  # noqa: BLE001 - measuring must never stop the bot
                logger.exception("lagwatch tick failed")
            await asyncio.sleep(self.ws.lag_tick_seconds)

    async def lag_tick(self) -> None:
        now = self.now_fn()
        open_now = {t for t, m in self.lag_markets.items()
                    if (_parse_ts(m.close_time) or now) > now}  # fmt: skip
        for t in [t for t in self.lag_markets if t not in open_now]:
            del self.lag_markets[t]
        self.lag_watch.forget_closed(open_now)
        for ticker in sorted(open_now):
            m = self.lag_markets[ticker]
            close = _parse_ts(m.close_time)
            asset = asset_for(ticker.split("-")[0])
            if close is None or asset is None or self.price_feed is None:
                continue
            left = (close - now).total_seconds()
            if left < 20 or left > 890:
                continue
            ticks = self.price_feed.snapshot(PRODUCTS[asset])
            if not ticks:
                continue
            age_ms = (now - ticks[-1].timestamp).total_seconds() * 1000
            if age_ms > 10_000:
                continue
            got = fair_yes(m, ticks[-1].price, vol_per_sqrt_second(ticks, now), left)
            if got is None:
                continue
            fair, sep = got
            why = self.lag_watch.due(ticker, fair, time.monotonic(), self.ws.lag_trigger_cents,
                                     self.ws.lag_baseline_seconds, self.ws.lag_min_gap_seconds)
            if why:
                await self.lag_watch.check(self, m, fair, sep, ticks[-1].price, left, age_ms, why)
                return  # one book read per tick

    def _chart_rules(self) -> ChartRules:
        return ChartRules(trend_moves=self.ws.chart_trend_moves,
                          spike_moves=self.ws.chart_spike_moves,
                          wick_moves=self.ws.chart_wick_moves)  # fmt: skip

    async def _backfill_chart(self) -> None:
        """Today's 1-minute candles from Coinbase, so a restart doesn't blind the chart."""
        if not (self.ws.chart and self.ws.chart_backfill):
            return
        import httpx

        now = self.now_fn()
        try:
            async with httpx.AsyncClient() as client:
                for asset in self.ws.setup_markets or ("BTC", "ETH"):
                    if asset in self.chart_history.backfilled:
                        continue
                    rows = await backfill_coinbase(client, asset, now)
                    added = self.chart_history.merge(asset, rows)
                    self.chart_history.backfilled.add(asset)
                    logger.warning("chart backfill %s: %d candles", asset, added)
        except Exception as exc:  # noqa: BLE001 - the live feed builds it anyway
            logger.warning("chart backfill failed: %s", exc)

    async def _fifteen_loop(self) -> None:
        await self._backfill_chart()
        while self._running:
            try:
                await self.fifteen_cycle()
            except Exception:
                logger.exception("15-minute plan failed; continuing")
                self.last_error = (
                    f"{datetime.now(UTC):%H:%M:%S} UTC: {traceback.format_exc(limit=1)}"
                )
            await asyncio.sleep(self.ws.fifteen_poll_seconds)

    async def _fast_loop(self) -> None:
        while self._running:
            try:
                await self.fast_cycle()
            except Exception:
                logger.exception("fast cycle (sports/prices) failed; continuing")
                self.last_error = (
                    f"{datetime.now(UTC):%H:%M:%S} UTC: {traceback.format_exc(limit=1)}"
                )
            await asyncio.sleep(self.ws.fast_poll_interval)

    async def run(self, max_cycles: int | None = None) -> None:
        self._running = True
        logger.warning(
            "Weather engine | mode=%s | stations=%s | kinds=%s",
            self.mode,
            ",".join(s.code for s in self.stations),
            ",".join(k.value for k in self.kinds),
        )
        n = 0
        fast_task: asyncio.Task[None] | None = None
        fifteen_task: asyncio.Task[None] | None = None
        lag_task: asyncio.Task[None] | None = None
        sure_task: asyncio.Task[None] | None = None
        if self.ws.sure:
            sure_task = asyncio.create_task(self._sure_loop(), name="sure")
        ai_task: asyncio.Task[None] | None = None
        ai_watch_task: asyncio.Task[None] | None = None
        if self.ws.ai:
            ai_task = asyncio.create_task(self._ai_loop(), name="ai")
            ai_watch_task = asyncio.create_task(self._ai_watch_loop(), name="ai-watch")
        chart_task: asyncio.Task[None] | None = None
        if self.ws.ai_chart:
            chart_task = asyncio.create_task(self._chart_loop(), name="chart-test")
        wx_task: asyncio.Task[None] | None = None
        hedge_task: asyncio.Task[None] | None = None
        if self.ws.hedge:
            hedge_task = asyncio.create_task(self._hedge_loop(), name="hedge")
        if self.ws.wx_ai:
            wx_task = asyncio.create_task(self._wx_loop(), name="weather-claude")
        if self.ws.strategy == "live" and (self.ws.sports or self.ws.prices or self.ws.fifteen):
            if (self.ws.prices or self.ws.fifteen) and self.price_feed is not None:
                await self.price_feed.start()
            if self.ws.sports or self.ws.prices:
                fast_task = asyncio.create_task(self._fast_loop(), name="sports-prices")
            if self.ws.fifteen:
                fifteen_task = asyncio.create_task(self._fifteen_loop(), name="fifteen")
            if self.ws.fifteen and self.ws.lagwatch and self.price_feed is not None:
                lag_task = asyncio.create_task(self._lag_loop(), name="lagwatch")
        try:
            while self._running:
                try:
                    snaps = await self.cycle()
                    logger.info("cycle %d: %d events modeled", n + 1, len(snaps))
                except Exception:
                    logger.exception("cycle failed; continuing")
                    self.last_error = (
                        f"{datetime.now(UTC):%H:%M:%S} UTC: {traceback.format_exc(limit=1)}"
                    )
                n += 1
                if max_cycles is not None and n >= max_cycles:
                    break
                await asyncio.sleep(self.ws.poll_interval)
        finally:
            self._running = False
            for task in (fast_task, fifteen_task, lag_task, sure_task, ai_task, ai_watch_task,
                         chart_task, wx_task, hedge_task):  # fmt: skip
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            if self.price_feed is not None:
                await self.price_feed.stop()
            await self.aclose()

    def stop(self) -> None:
        self._running = False
