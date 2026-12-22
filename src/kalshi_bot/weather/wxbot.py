"""Weather Claude: Claude trades every Kalshi weather market, on paper.

Every minute the bot lists all open events in Kalshi's "Climate and Weather"
category (daily highs and lows, hourly temperatures, rain, snow, anything else
listed there). For each event that is due a look, Claude gets:

* every market in the event with its LIVE order-book prices (not the lagging
  summary), its rules, and when it closes
* for cities we know: the National Weather Service forecast (daily highs and
  lows, hour-by-hour temperatures, rain chances) and the last 24 hours of
  readings from the station
* a web-search tool, for anything else it wants to look up
* what it holds, its resting orders and its own track record

and decides for itself: which markets to buy or sell, which side, at what price,
whether to take the price now (small fee) or rest a limit order (free, may not
fill), and when it wants to look at this event again.

Paper only: it never sends orders. Buys fill at the live ask (if at or under
Claude's price). Limit orders fill when the live book reaches their price.
Everything is logged ("wx" = each look, "wx_trade" = buys, sells, limit orders,
settlements) for the dashboard and CSV.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.weather import analyst
from kalshi_bot.weather.fees import fee_cents
from kalshi_bot.weather.fifteen import book_quotes
from kalshi_bot.weather.markets import (
    HOURLY,
    HOURLY_STATIONS,
    RAIN_CITIES,
    RAIN_STATIONS,
    rain_place,
)
from kalshi_bot.weather.stations import STATIONS, Station
from kalshi_bot.weather.sure import guess_category, parse_ts

logger = logging.getLogger(__name__)

CATEGORY = "Climate and Weather"
WEB_SEARCH_PRICE_CENTS = 1.0  # $10 per 1,000 searches

SYSTEM = """You are the trader. Your goal is to make money trading Kalshi's \
weather markets. Each contract pays $1 if its question comes true (YES) or \
doesn't (NO); contracts cost 1c-99c and can be sold back any time before the \
market closes at the current price.

You are shown one weather event at a time (for example "Highest temperature in \
NYC today" split into temperature brackets, an hourly temperature, a rain or \
snow total), with every market's live price, the market rules (read them: they \
say exactly which station, which report and which time window settles it), the \
National Weather Service forecast and the latest station readings when we have \
them, what you hold, and your own record. You also have a web search tool: use \
it when you need something you weren't given (a forecast discussion, a \
different station, model runs, the climate report, news about a storm). \
Searches cost money, so don't search for what's already in front of you.

You decide everything: whether to trade at all, which market, which side, what \
price, when to take profit or cut a loss, and when to look again. Prices are the \
crowd's odds; you make money when your odds are better than theirs, or when the \
answer is already effectively decided and the price hasn't caught up. Remember \
daily highs and lows usually use LOCAL STANDARD TIME (midnight to midnight, \
1am-1am during daylight time) and settle on the NWS climate report, which can \
differ by a degree from hourly readings.

Costs: taking a price now ("now") pays a fee of about 7% x price x (1 - price) \
per contract (at most ~2c). A "limit" order rests at your price for free but \
only fills if the market comes to you, and is cancelled when you next look.

Reply with ONLY a JSON object, no other text:
{"trades": [{"ticker": "<market ticker>", "action": "buy" | "sell",
             "side": "yes" | "no", "order": "now" | "limit",
             "price": <1-99: most you'll pay to buy, least you'll take to sell>,
             "p_win": <0-100, your chance this side wins>,
             "why": "<one plain sentence>"}],
 "recheck_minutes": <15-720, when you want to look at this event again>,
 "reasoning": "<2-5 plain sentences a beginner can follow>"}
Use an empty trades list to do nothing. Only sell what you hold (same side)."""


# -- helpers -------------------------------------------------------------------
def closes_at(m: Market) -> datetime | None:
    return parse_ts(m.close_time)


def is_weather(ev: dict[str, Any]) -> bool:
    cat = str(ev.get("category") or "")
    if cat:
        return cat.lower() in (CATEGORY.lower(), "climate", "weather")
    return guess_category(str(ev.get("event_ticker") or "")) == CATEGORY


def event_markets(ev: dict[str, Any]) -> list[Market]:
    out: list[Market] = []
    for raw in ev.get("markets") or []:
        try:
            m = Market.model_validate(raw)
        except Exception:  # noqa: BLE001
            continue
        if (m.status or "").lower() in ("open", "active", "") and closes_at(m):
            out.append(m)
    return out


def place_for(series: str, markets: list[Market]) -> tuple[Station | None, str | None]:
    """(forecast point, station ICAO) for an event's city, when we know it."""
    s = series.upper()
    for st in STATIONS.values():
        if s and s in (st.high_series, st.low_series):
            return st, st.icao
    if s in HOURLY:
        return HOURLY[s], (HOURLY_STATIONS.get(s) or [None])[0]
    text = " ".join(x for m in markets[:3]
                    for x in (m.title, m.subtitle, m.yes_sub_title) if x).lower()  # fmt: skip
    hits = [c for c in RAIN_CITIES if re.search(rf"\b{re.escape(c.lower())}\b", text)]
    if hits:
        city = max(hits, key=len)
        return rain_place(city), RAIN_STATIONS.get(city)
    return None, None


def parse(text: str) -> dict[str, Any]:
    """Claude's JSON reply (the last {...} block in the text)."""
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for i in starts:
        depth = 0
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(text[i : j + 1])
                    except ValueError:
                        break
                    if isinstance(data, dict) and "trades" in data:
                        return _clean(data)
                    break
    raise ValueError(f"no JSON decision in reply: {text[:160]}")


def _clean(data: dict[str, Any]) -> dict[str, Any]:
    trades = []
    for t in data.get("trades") or []:
        if not isinstance(t, dict):
            continue
        action = str(t.get("action", "")).lower()
        side = str(t.get("side", "")).lower()
        order = str(t.get("order", "now")).lower()
        try:
            price = int(round(float(t.get("price"))))
        except (TypeError, ValueError):
            continue
        if action not in ("buy", "sell") or side not in ("yes", "no") or not 1 <= price <= 99:
            continue
        trades.append({"ticker": str(t.get("ticker", "")), "action": action, "side": side,
                       "order": "limit" if order == "limit" else "now", "price": price,
                       "p_win": float(t.get("p_win") or 0), "why": str(t.get("why", ""))[:300]})  # fmt: skip
    try:
        recheck = float(data.get("recheck_minutes") or 60)
    except (TypeError, ValueError):
        recheck = 60.0
    return {"trades": trades, "recheck_minutes": recheck,
            "reasoning": str(data.get("reasoning", ""))}  # fmt: skip


def cost_cents(model: str, usage: dict[str, Any]) -> float:
    searches = int((usage.get("server_tool_use") or {}).get("web_search_requests") or 0)
    return analyst.cost_cents(model, usage) + searches * WEB_SEARCH_PRICE_CENTS


async def ask(http: Any, key: str, model: str, text: str, searches: int) -> tuple[dict[str, Any], float, int]:
    """One decision from Claude (with web search). Returns (decision, cents, searches)."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": text}]
    tools = ([{"type": "web_search_20250305", "name": "web_search", "max_uses": searches}]
             if searches > 0 else [])  # fmt: skip
    cost, used, out = 0.0, 0, ""
    for _ in range(3):  # a long search can pause; let it continue twice
        body_in: dict[str, Any] = {"model": model, "max_tokens": 2000, "system": SYSTEM,
                                   "messages": messages}  # fmt: skip
        if tools:
            body_in["tools"] = tools
        resp = await http.post(
            analyst.ANTHROPIC,
            headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json=body_in, timeout=180.0,
        )  # fmt: skip
        body = resp.json()
        if resp.status_code != 200:
            raise RuntimeError(f"Claude API {resp.status_code}: {str(body)[:200]}")
        usage = body.get("usage") or {}
        cost += cost_cents(model, usage)
        used += int((usage.get("server_tool_use") or {}).get("web_search_requests") or 0)
        content = body.get("content") or []
        out += "".join(b.get("text", "") for b in content if b.get("type") == "text")
        if body.get("stop_reason") != "pause_turn":
            break
        messages = [messages[0], {"role": "assistant", "content": content}]
    return parse(out), cost, used


@dataclass(slots=True)
class Hold:
    ticker: str
    event: str
    side: Side
    n: int
    price: int
    fee: int
    t: str


@dataclass(slots=True)
class Resting:
    ticker: str
    event: str
    action: str  # buy | sell
    side: Side
    n: int
    price: int
    t: str
    why: str = ""


@dataclass(slots=True)
class Due:
    event: str
    title: str
    series: str
    markets: list[Market]
    close: datetime
    extra: dict[str, Any] = field(default_factory=dict)


class WeatherClaude:
    """Paper trader for every weather market, driven by Claude (see module docstring)."""

    def __init__(self, engine: Any) -> None:
        self.e = engine
        self.hold: dict[str, Hold] = {}
        self.resting: dict[str, Resting] = {}
        self.next_look: dict[str, datetime] = {}
        self.events: dict[str, Due] = {}
        self.listed_at: datetime | None = None
        self.status: dict[str, Any] = {}
        self._rebuilt = False
        self.search_off = False  # web search refused by the API: carry on without it

    # -- bookkeeping -----------------------------------------------------------
    def _rebuild(self) -> None:
        """Open paper positions and next-look times from the log (restart-safe)."""
        self._rebuilt = True
        for r in self.e.datalog.rows("wx_trade"):
            t, kind = str(r.get("ticker")), r.get("kind")
            if kind == "buy":
                self.hold[t] = Hold(t, str(r.get("event", "")), Side(str(r["side"])), int(r["n"]),
                                    int(r["price"]), int(r.get("fee") or 0), str(r.get("t", "")))  # fmt: skip
            elif kind in ("sell", "settle"):
                self.hold.pop(t, None)
        for r in self.e.datalog.rows("wx"):
            nxt = parse_ts(str(r.get("next_look") or ""))
            if nxt is not None:
                self.next_look[str(r.get("event"))] = nxt

    def spent_today(self, now: datetime) -> float:
        day = now.date().isoformat()
        return sum(float(r.get("cost_cents") or 0) for r in self.e.datalog.rows("wx")
                   if str(r.get("t", "")).startswith(day))  # fmt: skip

    async def _book(self, t: str, side: Side) -> tuple[int, int, int, int] | None:
        try:
            return book_quotes(await self.e.client.get_orderbook(t), side)
        except Exception as exc:  # noqa: BLE001
            logger.info("weather claude: book %s failed: %s", t, exc)
            return None

    def _buy(self, t: str, event: str, side: Side, n: int, price: int, maker: bool, why: str) -> None:
        fee = 0 if maker else fee_cents(price, n, self.e.ws.fee_rate)
        self.hold[t] = Hold(t, event, side, n, price, fee, self.e.now_fn().isoformat())
        self.e.datalog.write("wx_trade", kind="buy", ticker=t, event=event, side=side.value, n=n,
                             price=price, fee=fee, maker=maker, pnl=0, why=why)  # fmt: skip

    def _close(self, h: Hold, price: int, kind: str, why: str, maker: bool = False) -> int:
        fee = 0 if (kind == "settle" or maker) else fee_cents(price, h.n, self.e.ws.fee_rate)
        pnl = h.n * (price - h.price) - h.fee - fee
        self.e.datalog.write("wx_trade", kind=kind, ticker=h.ticker, event=h.event,
                             side=h.side.value, n=h.n, price=price, fee=fee, maker=maker,
                             pnl=pnl, why=why)  # fmt: skip
        self.hold.pop(h.ticker, None)
        logger.warning("WX %s %s %s x%d @%dc -> pnl %+dc (%s)", kind.upper(), h.ticker,
                       h.side.value, h.n, price, pnl, why)  # fmt: skip
        return pnl

    async def _settle(self) -> None:
        for t, h in list(self.hold.items()):
            try:
                m = await self.e.client.get_market(t)
            except Exception:  # noqa: BLE001
                continue
            if m.result in ("yes", "no"):
                self._close(h, 100 if m.result == h.side.value else 0, "settle",
                            f"market finished {m.result.upper()}")  # fmt: skip

    async def _check_resting(self, now: datetime) -> None:
        """Fill paper limit orders the live book has reached; drop expired ones."""
        for t, o in list(self.resting.items()):
            ev = self.events.get(o.event)
            m = next((x for x in ev.markets if x.ticker == t), None) if ev else None
            close = closes_at(m) if m else None
            if close is not None and now >= close:
                self._cancel(o, "market closed")
                continue
            q = await self._book(t, o.side)
            if not q:
                continue
            ask_, _, bid, _ = q
            if o.action == "buy" and ask_ and ask_ <= o.price and t not in self.hold:
                self.resting.pop(t, None)
                self._buy(t, o.event, o.side, o.n, o.price, True, f"limit filled: {o.why}")
            elif o.action == "sell" and bid and bid >= o.price and t in self.hold:
                self.resting.pop(t, None)
                self._close(self.hold[t], o.price, "sell", f"limit filled: {o.why}", maker=True)

    def _cancel(self, o: Resting, why: str) -> None:
        self.resting.pop(o.ticker, None)
        self.e.datalog.write("wx_trade", kind="cancel", ticker=o.ticker, event=o.event,
                             side=o.side.value, n=o.n, price=o.price, action=o.action, why=why)  # fmt: skip

    # -- listing ---------------------------------------------------------------
    async def _list(self, now: datetime) -> None:
        evs = await self.e.client.get_all_events(status="open", with_nested_markets="true")
        found: dict[str, Due] = {}
        for ev in evs:
            if not is_weather(ev):
                continue
            ms = [m for m in event_markets(ev) if (closes_at(m) or now) > now + timedelta(minutes=3)]
            if not ms:
                continue
            et = str(ev.get("event_ticker") or ms[0].event_ticker or "")
            found[et] = Due(et, str(ev.get("title") or ms[0].title or et),
                            str(ev.get("series_ticker") or ms[0].series_ticker or et.split("-")[0]),
                            ms, min(closes_at(m) or now for m in ms))  # fmt: skip
        self.events = found
        self.listed_at = now
        self.status["events"] = len(found)

    # -- one cycle ---------------------------------------------------------------
    async def cycle(self, http: Any, key: str) -> None:
        e, ws = self.e, self.e.ws
        now = e.now_fn()
        self.status["checked_at"] = now.isoformat(timespec="seconds")
        if not self._rebuilt:
            self._rebuild()
        try:
            if self.listed_at is None or (now - self.listed_at).total_seconds() >= 600:
                await self._list(now)
        except Exception as exc:  # noqa: BLE001
            self.status["error"] = f"Kalshi: {exc}"[:200]
            return
        await self._settle()
        await self._check_resting(now)
        due = sorted((d for d in self.events.values()
                      if self.next_look.get(d.event, now) <= now), key=lambda d: d.close)  # fmt: skip
        self.status["due"] = len(due)
        for d in due[: ws.wx_ai_per_cycle]:
            if self.spent_today(now) >= ws.wx_ai_budget_cents:
                self.status["error"] = "Weather Claude daily budget used; back tomorrow."
                return
            await self.look(http, key, d, now)

    async def look(self, http: Any, key: str, d: Due, now: datetime) -> None:
        ws = self.e.ws
        for o in [o for o in self.resting.values() if o.event == d.event]:
            self._cancel(o, "Claude looked again")
        try:
            books = {m.ticker: await self._book(m.ticker, Side.YES) for m in d.markets[:30]}
            facts = await self._facts(d, books, now)
            n_search = 0 if self.search_off else ws.wx_ai_searches
            try:
                data, cost, searches = await ask(http, key, ws.wx_ai_model, facts, n_search)
            except RuntimeError as exc:
                if n_search == 0 or "web_search" not in str(exc).lower():
                    raise
                self.search_off = True
                logger.warning("weather claude: web search refused, going without: %s", exc)
                data, cost, searches = await ask(http, key, ws.wx_ai_model, facts, 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("weather claude failed on %s: %s", d.event, exc)
            self.status["error"] = f"{d.event}: {exc}"[:200]
            self.next_look[d.event] = now + timedelta(minutes=15)
            return
        self.status["error"] = None
        did = [await self._act(d, t) for t in data["trades"]]
        mins = min(max(data["recheck_minutes"], ws.wx_ai_min_recheck), ws.wx_ai_max_recheck)
        nxt = now + timedelta(minutes=mins)
        self.next_look[d.event] = nxt
        row = {"event": d.event, "title": d.title, "series": d.series,
               "hours_left": round((d.close - now).total_seconds() / 3600, 1),
               "markets": len(d.markets), "trades": json.dumps(data["trades"])[:1500],
               "did": "; ".join(did) or "no trade", "reasoning": data["reasoning"][:1200],
               "searches": searches, "cost_cents": round(cost, 2),
               "next_look": nxt.isoformat(timespec="seconds")}  # fmt: skip
        self.e.datalog.write("wx", **row)
        self.status["last"] = row

    async def _act(self, d: Due, t: dict[str, Any]) -> str:
        n = self.e.ws.sure_contracts
        tk, side, price = t["ticker"], Side(t["side"]), int(t["price"])
        if tk not in {m.ticker for m in d.markets}:
            return f"{tk}: not in this event, skipped"
        label = f"{tk.split('-')[-1]} {side.value.upper()}"
        h = self.hold.get(tk)
        if t["action"] == "buy":
            if h is not None:
                return f"{label}: already holding, skipped"
            if t["order"] == "limit":
                self.resting[tk] = Resting(tk, d.event, "buy", side, n, price,
                                           self.e.now_fn().isoformat(), t["why"])  # fmt: skip
                self.e.datalog.write("wx_trade", kind="rest", ticker=tk, event=d.event,
                                     side=side.value, n=n, price=price, action="buy", why=t["why"])  # fmt: skip
                return f"{label}: limit buy resting @{price}c"
            q = await self._book(tk, side)
            ask_ = q[0] if q else 0
            if not ask_:
                return f"{label}: nobody selling"
            if ask_ > price:
                return f"{label}: price moved to {ask_}c (over {price}c), no buy"
            self._buy(tk, d.event, side, n, ask_, False, t["why"])
            return f"{label}: bought {n} @{ask_}c"
        if h is None or h.side is not side:
            return f"{label}: nothing to sell"
        if t["order"] == "limit":
            self.resting[tk] = Resting(tk, d.event, "sell", side, h.n, price,
                                       self.e.now_fn().isoformat(), t["why"])  # fmt: skip
            self.e.datalog.write("wx_trade", kind="rest", ticker=tk, event=d.event,
                                 side=side.value, n=h.n, price=price, action="sell", why=t["why"])  # fmt: skip
            return f"{label}: limit sell resting @{price}c"
        q = await self._book(tk, side)
        bid = q[2] if q else 0
        if not bid or bid < price:
            return f"{label}: best bid {bid}c is under {price}c, not sold"
        pnl = self._close(h, bid, "sell", t["why"])
        return f"{label}: sold @{bid}c ({pnl / 100:+.2f})"

    # -- what Claude is told -------------------------------------------------------
    async def _facts(self, d: Due, books: dict[str, Any], now: datetime) -> str:
        lines = [f"Now: {now:%Y-%m-%d %H:%M} UTC.",
                 f"EVENT {d.event}: {d.title} (series {d.series})."]  # fmt: skip
        first = d.markets[0]
        if first.rules_primary:
            lines.append("Rules: " + first.rules_primary[:900])
        lines.append("Markets (YES price to buy / to sell, NO price to buy / to sell, volume):")
        for m in d.markets[:30]:
            q = books.get(m.ticker)
            if q:
                y_ask, y_ask_n, y_bid, y_bid_n = q
                no_ask = 100 - y_bid if y_bid else None
                no_bid = 100 - y_ask if y_ask else None
                price = (f"YES {y_ask or '-'}c/{y_bid or '-'}c, "
                         f"NO {no_ask or '-'}c/{no_bid or '-'}c")  # fmt: skip
            else:
                price = f"YES ~{m.yes_ask}c/{m.yes_bid}c (summary, may be stale)"
            name = m.yes_sub_title or m.subtitle or m.title or ""
            close = closes_at(m)
            when = f" | closes {close:%m-%d %H:%M} UTC" if close else ""
            lines.append(f"- {m.ticker}: \"{name}\" | {price} | vol {m.volume or 0}{when}")
        if len(d.markets) > 30:
            lines.append(f"(+{len(d.markets) - 30} more markets not shown)")
        lines.extend(await self._weather(d, now))
        mine = [h for h in self.hold.values() if h.event == d.event]
        if mine:
            lines.append("You HOLD: " + "; ".join(
                f"{h.n} {h.side.value.upper()} of {h.ticker} bought at {h.price}c" for h in mine))
        else:
            lines.append("You hold nothing in this event.")
        lines.append(f"Trade size: {self.e.ws.sure_contracts} contracts per trade.")
        lines.append("Your weather track record so far: " + self.record())
        return "\n".join(x for x in lines if x)

    async def _weather(self, d: Due, now: datetime) -> list[str]:
        place, icao = place_for(d.series, d.markets)
        if place is None:
            return ["No forecast data attached for this event; search if you need it."]
        out = [f"Forecast point: {place.name} ({place.lat:.2f}, {place.lon:.2f})"
               + (f", station {icao}" if icao else "") + "."]
        local = timedelta(hours=place.std_utc_offset_hours)
        try:
            grid = await self.e.nws_grid(place)
        except Exception as exc:  # noqa: BLE001
            grid = None
            out.append(f"NWS forecast unavailable ({exc}).")
        if grid is not None:
            if grid.highs or grid.lows:
                days = sorted(set(grid.highs) | set(grid.lows))[:4]
                out.append("NWS forecast by local day: " + "; ".join(
                    f"{day:%a %m-%d} high {grid.highs.get(day, '-')}F low {grid.lows.get(day, '-')}F"
                    for day in days) + ".")  # fmt: skip
            temps = [(s, v) for s, _, v in grid.temps if now - timedelta(hours=1) <= s <= now + timedelta(hours=36)]
            if temps:
                out.append("NWS hourly temps (local standard time): " + ", ".join(
                    f"{(s + local):%a %H}h {v:.0f}F" for s, v in temps[::2]) + ".")  # fmt: skip
            pops = [(s, v) for s, _, v in grid.pops if now - timedelta(hours=1) <= s <= now + timedelta(hours=48)]
            if pops:
                out.append("NWS rain/snow chance by period: " + ", ".join(
                    f"{(s + local):%a %H}h {v:.0%}" for s, v in pops) + ".")  # fmt: skip
        if not icao:
            try:
                icao = await self.e.nws.nearest_station(place)
            except Exception:  # noqa: BLE001
                icao = None
        if icao:
            try:
                rs = await self.e.nws.observations_icao(icao, now - timedelta(hours=24), now)
            except Exception as exc:  # noqa: BLE001
                rs = []
                out.append(f"Station {icao} readings unavailable ({exc}).")
            inst = sorted((r for r in rs if r.kind == "inst"), key=lambda r: r.time)
            hourly: dict[str, Any] = {}
            for r in inst:
                hourly[(r.time + local).strftime("%a %H")] = r
            if hourly:
                out.append(f"Station {icao} readings, last 24h (local standard time, F): " + ", ".join(
                    f"{(r.time + local):%a %H:%M} {r.mid_f:.0f}" for r in hourly.values()) + ".")  # fmt: skip
            ext = [r for r in rs if r.kind in ("max6", "min6", "max24", "min24")]
            if ext:
                out.append(f"Station {icao} official max/min reports: " + ", ".join(
                    f"{(r.time + local):%a %H:%M} {r.kind} {r.mid_f:.0f}" for r in sorted(ext, key=lambda r: r.time)) + ".")  # fmt: skip
            rain = [r for r in rs if r.kind == "precip"]
            if rain:
                out.append(f"Station {icao} rain last 24h: {sum(r.lo_f for r in rain):.2f} in.")
        return out

    def record(self) -> str:
        done = closed_trades(list(self.e.datalog.rows("wx_trade")))
        if not done:
            return "no closed trades yet."
        def part(label: str, xs: list[dict[str, Any]]) -> str:
            w = sum(1 for x in xs if x["pnl"] > 0)
            return f"{label}: {w} won, {len(xs) - w} lost, ${sum(x['pnl'] for x in xs) / 100:+.2f}"
        out = [part(f"all {len(done)} trades", done)]
        kinds: dict[str, list[dict[str, Any]]] = {}
        for x in done:
            kinds.setdefault(x["series"], []).append(x)
        for s, xs in sorted(kinds.items(), key=lambda kv: -len(kv[1]))[:8]:
            out.append(part(s, xs))
        return "; ".join(out) + " (after fees)."


def closed_trades(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each finished trade: series, entry, exit, pnl."""
    entry: dict[str, dict[str, Any]] = {}
    done: list[dict[str, Any]] = []
    for r in rows:
        t = str(r.get("ticker"))
        if r.get("kind") == "buy":
            entry[t] = r
        elif r.get("kind") in ("sell", "settle") and t in entry:
            b = entry.pop(t)
            done.append({"ticker": t, "series": t.split("-")[0], "side": b.get("side"),
                         "entry": int(b.get("price") or 0), "exit": int(r.get("price") or 0),
                         "how": r.get("kind"), "pnl": int(r.get("pnl") or 0), "t": r.get("t")})  # fmt: skip
    return done


def scoreboard(trades: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted(trades, key=lambda r: str(r.get("t", "")))
    done = closed_trades(rows)
    opened = sum(1 for r in rows if r.get("kind") == "buy")
    wins = sum(1 for x in done if x["pnl"] > 0)
    return {"trades": opened, "closed": len(done), "wins": wins, "losses": len(done) - wins,
            "pnl_cents": sum(x["pnl"] for x in done), "open": opened - len(done),
            "fees_cents": sum(int(r.get("fee") or 0) for r in rows)}  # fmt: skip

