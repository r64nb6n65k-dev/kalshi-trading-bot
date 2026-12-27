"""AI bot: every 30 seconds, for each city's next hourly temperature market. About half
an hour before it closes, Claude sees the picture and picks one bet or none. Paper or
live is set by the start command only."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from kalshi_bot.aibot.core import (
    CITIES,
    Bet,
    Log,
    Picture,
    Settings,
    bets,
    live_minutes,
    parse,
    prompt,
)
from kalshi_bot.exchange.models import Action, Market, OrderRequest, OrderType, Side, TimeInForce
from kalshi_bot.weather import analyst
from kalshi_bot.weather.fees import fee_cents
from kalshi_bot.weather.fifteen import _book_levels
from kalshi_bot.weather.sure import parse_ts

logger = logging.getLogger("kalshi_bot.aibot")


def strike(ticker: str) -> float | None:
    """The line from a ticker like KXTEMPMIAH-26DEC2708-T65.99 -> 65.99."""
    tail = ticker.rsplit("-", 1)[-1]
    try:
        return float(tail[1:]) if tail[:1] == "T" else None
    except ValueError:
        return None


def ask_ladder(
    book: dict[str, Any] | None, side: Side, max_price: int = 99
) -> list[tuple[int, int]]:
    """What's for sale on one side, cheapest first: (price, contracts). Kalshi lists bids
    only, so buying YES takes NO bids at 100 - bid, and the other way round."""
    if not book:
        return []
    other = _book_levels(book, "no" if side is Side.YES else "yes")
    asks = sorted((100 - p, q) for p, q in other)
    return [(p, q) for p, q in asks if 0 < p <= max_price]


def walk(lad: list[tuple[int, int]], n: int, rate: float) -> tuple[int, int, int]:
    """Buying n up the ladder: (total cents with fees, highest price paid, contracts got)."""
    total, top, got = 0, 0, 0
    for p, q in lad:
        if got >= n:
            break
        k = min(q, n - got)
        total += p * k + fee_cents(p, k, rate)
        top, got = p, got + k
    return total, top, got


class AIBot:
    def __init__(
        self,
        client: Any,
        s: Settings,
        log: Log,
        live: bool = False,
        http: Any = None,
        now_fn: Any = None,
    ) -> None:
        self.k, self.s, self.log, self.live = client, s, log, live
        self.http = http
        self.now_fn = now_fn or (lambda: datetime.now(UTC))
        self.mode = "live" if live else "paper"
        self.bet_on: set[str] = set()  # markets it already bet: done for that hour
        self.last_ask: dict[str, datetime] = {}  # when it last asked Claude, per market
        self.open: dict[str, dict[str, Any]] = {}
        self.index_ids: dict[str, str] = {}
        self._nws: dict[str, tuple[datetime, Any]] = {}
        self.status: dict[str, Any] = {"mode": self.mode, "cities": {}, "error": None}
        for r in log.rows():
            if r.get("type") == "ask" and (t := parse_ts(r.get("t"))):
                self.last_ask[str(r.get("event"))] = t
            elif r.get("type") == "open":
                self.open[str(r["id"])] = r
                self.bet_on.add(str(r.get("event")))
            elif r.get("type") in ("settle", "exit"):
                self.open.pop(str(r.get("id")), None)

    # -- data -----------------------------------------------------------------------
    async def _index(self, series: str, now: datetime) -> list[tuple[datetime, float]]:
        ids = [self.index_ids[series]] if series in self.index_ids else CITIES[series][1]
        for cid in ids:
            try:
                data = await self.k.get_weather_index(cid, last_sec=3 * 3600 + 600)
            except Exception:
                continue
            pts = sorted(
                (datetime.fromtimestamp(int(p["t"]) / 1000, tz=UTC), float(p["v"]))
                for p in data.get("timeseries") or []
                if p.get("v") is not None
            )
            if pts:
                self.index_ids[series] = cid
                return pts
        return []

    async def _live(self, series: str) -> list[Any]:
        """Kalshi's detailed feed for the last 30 min: raw station readings for the minutes
        it hasn't finalized yet (plus finalized ones to learn each station's usual gap)."""
        cid = self.index_ids.get(series)
        req = getattr(self.k, "_request", None)
        if not cid or req is None:
            return []
        try:
            data = await req(
                "GET", f"/live_data/weather/{cid}", params={"last_sec": 1800, "detailed": "true"}
            )
        except Exception as exc:
            logger.warning("aibot: live feed for %s failed: %s", series, exc)
            return []
        return live_minutes(data.get("timeseries") or [])

    async def _get(self, url: str) -> Any:
        hit = self._nws.get(url)
        if hit and (self.now_fn() - hit[0]).total_seconds() < 900:
            return hit[1]
        if self.http is None:
            self.http = httpx.AsyncClient(timeout=20, headers={"User-Agent": "kalshi-aibot"})
        r = await self.http.get(url)
        r.raise_for_status()
        data = r.json()
        self._nws[url] = (self.now_fn(), data)
        return data

    async def _forecast(self, series: str, now: datetime) -> list[tuple[datetime, float, str]]:
        _, _, _, lat, lon = CITIES[series]
        try:
            pts = await self._get(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}")
            data = await self._get(pts["properties"]["forecastHourly"])
        except Exception:
            return []
        out = []
        for p in (data.get("properties") or {}).get("periods") or []:
            t = parse_ts(p.get("startTime"))
            if t is not None and now - timedelta(hours=1) <= t <= now + timedelta(hours=5):
                out.append((t, float(p.get("temperature")), str(p.get("shortForecast") or "")))
        return out

    # -- loop -----------------------------------------------------------------------
    async def step(self) -> None:
        now = self.now_fn()
        self.status["checked_at"] = now.isoformat(timespec="seconds")
        try:
            await self._settle()
        except Exception as exc:
            logger.exception("aibot: settle failed")
            self.status["error"] = f"settle: {exc}"[:200]
        try:
            await self._watch(now)
        except Exception as exc:
            logger.exception("aibot: watch failed")
            self.status["error"] = f"watch: {exc}"[:200]
        for series in CITIES:
            try:
                await self._city(series, now)
            except Exception as exc:
                logger.exception("aibot: %s failed", series)
                self.status["cities"][CITIES[series][0]] = f"error: {exc}"[:200]

    async def _city(self, series: str, now: datetime) -> None:
        city = CITIES[series][0]
        ms: list[Market] = await self.k.get_all_markets(series_ticker=series, status="open")
        events: dict[str, list[Market]] = {}
        closes: dict[str, datetime] = {}
        for m in ms:
            c = parse_ts(m.close_time)
            if c and c > now:
                ev = m.event_ticker or m.ticker.rsplit("-", 1)[0]
                events.setdefault(ev, []).append(m)
                closes[ev] = min(c, closes.get(ev, c))
        if not events:
            self.status["cities"][city] = "no open market"
            return
        et = min(closes, key=lambda e: closes[e])
        group, close = events[et], closes[et]
        mins = (close - now).total_seconds() / 60
        if et in self.bet_on:
            self.status["cities"][city] = f"{et}: bet placed, holding till it settles"
            return
        if mins > self.s.max_minutes:
            self.status["cities"][city] = (
                f"{et}: watching, closes in {mins:.0f} min, decides at "
                f"{self.s.max_minutes:.0f} min left"
            )
            return
        if mins < self.s.min_minutes:
            self.status["cities"][city] = f"{et}: closing, no more bets this hour"
            return
        last = self.last_ask.get(et)
        if last and (now - last).total_seconds() < self.s.recheck_minutes * 60:
            wait = self.s.recheck_minutes - (now - last).total_seconds() / 60
            self.status["cities"][city] = (
                f"{et}: no bet yet, asks Claude again in {wait:.0f} min ({mins:.0f} min left)"
            )
            return
        await self._decide(series, et, group, close, now)

    async def _decide(
        self, series: str, et: str, ms: list[Market], close: datetime, now: datetime
    ) -> None:
        city, _, tz, _, _ = CITIES[series]
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            self.status["error"] = "Add ANTHROPIC_API_KEY in Railway Variables."
            return
        day = now.date().isoformat()
        spent = sum(
            float(r.get("cost_cents") or 0)
            for r in self.log.rows("ask")
            if str(r.get("t", "")).startswith(day)
        )
        if spent >= self.s.budget_cents:
            self.status["error"] = f"daily Claude budget used (${spent / 100:.2f})"
            return
        index = await self._index(series, now)
        reading = (close + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
        live = await self._live(series)
        pic = Picture(city, tz, now, close, reading, index, await self._forecast(series, now), live)
        temp_now = live[-1].est_f if live else (index[-1][1] if index else None)
        choices = bets(ms, temp_now, self.s.contracts, self.s.fee_rate, max_price=self.s.max_price)
        if not choices:
            return
        text_in = prompt(pic, ms, choices)
        text, cost = await self._ask(key, text_in)
        self.last_ask[et] = now  # counts even if the reply is unreadable: waits, no re-ask loop
        try:
            data = parse(text, {b.id for b in choices})
        except ValueError:
            logger.warning("aibot: unreadable Claude reply for %s: %s", et, text[:300])
            data = {"pick": "none", "confidence": 0, "expect_f": None,
                    "reasoning": f"couldn't read Claude's reply: {text[:200]}"}  # fmt: skip
        pick = next((b for b in choices if b.id == data["pick"]), None)
        blocked = ""
        if pick is not None and data["confidence"] < self.s.min_confidence:
            blocked = (
                f"{pick.id} not placed: Claude only rated it {data['confidence']}% to win "
                f"(needs {self.s.min_confidence}%)"
            )
            pick = None
        self.log.write(
            "ask",
            event=et,
            city=city,
            model=self.s.model,
            mode=self.mode,
            expect_f=data["expect_f"],
            confidence=data["confidence"],
            pick=pick.text() if pick else ("none - " + blocked if blocked else "none"),
            blocked=blocked,
            reasoning=data["reasoning"],
            cost_cents=round(cost, 2),
            minutes_left=round((close - now).total_seconds() / 60, 1),
            index_f=index[-1][1] if index else None,
            live_f=live[-1].est_f if live else None,
            live_at=live[-1].t.isoformat() if live else None,
            prompt=text_in[:5000],
        )
        self.status["cities"][city] = f"{et}: {'bet ' + pick.id if pick else 'no bet'}"
        if pick is not None:
            await self._buy(et, city, pick, data, now)

    async def _ask(self, key: str, text_in: str) -> tuple[str, float]:
        if self.http is None:
            self.http = httpx.AsyncClient(timeout=20, headers={"User-Agent": "kalshi-aibot"})
        from kalshi_bot.aibot.core import SYSTEM

        resp = await self.http.post(
            analyst.ANTHROPIC,
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.s.model,
                "max_tokens": 2000,
                "system": SYSTEM,
                "messages": [{"role": "user", "content": text_in}],
            },
            timeout=90.0,
        )
        body = resp.json()
        if resp.status_code != 200:
            raise RuntimeError(f"Claude API {resp.status_code}: {str(body)[:200]}")
        text = "".join(
            b.get("text", "") for b in body.get("content", []) if b.get("type") == "text"
        )
        return text, analyst.cost_cents(self.s.model, body.get("usage") or {})

    # -- buying ---------------------------------------------------------------------
    async def _buy(
        self, et: str, city: str, pick: Bet, data: dict[str, Any], now: datetime
    ) -> None:
        """Buys the full contract count, walking up the prices on the book (like typing
        a bigger amount in the Kalshi app), but never more than AIBOT_MAX_SLIP cents above
        the price Claude judged, never above AIBOT_MAX_PRICE."""
        s = self.s
        ladders: list[list[tuple[int, int]]] = []
        for t, side, seen, _ in pick.legs:
            cap = min(s.max_price, seen + s.max_slip)
            lad = ask_ladder(await self.k.get_orderbook(t), side, cap)
            if not lad:
                self.log.write(
                    "skip", event=et, city=city, why=f"price moved: nothing at {cap}c or less"
                )
                return
            ladders.append(lad)
        n = min([s.contracts, *(sum(q for _, q in lad) for lad in ladders)])

        def cost_of(k: int) -> int:
            return sum(walk(lad, k, s.fee_rate)[0] for lad in ladders)

        if s.dollars and cost_of(n) > s.dollars * 100:
            lo, hi = 0, n  # most contracts that fit the dollar cap
            while lo < hi:
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if cost_of(mid) <= s.dollars * 100 else (lo, mid - 1)
            n = lo
        if n < 1:
            self.log.write("skip", event=et, city=city, why="too small")
            return
        prices = [walk(lad, n, s.fee_rate)[1] for lad in ladders]  # highest price needed
        legs: list[dict[str, Any]] = []
        for (t, side, _, label), price in zip(pick.legs, prices, strict=True):
            got_n, got_p = n, price
            if self.live:  # one order at the highest price needed: fills every level below it
                got_n, got_p = await self._order(t, side, n, price)
            legs.append(
                {
                    "ticker": t,
                    "side": side.value,
                    "price": got_p,
                    "n": got_n,
                    "label": f"{side.value.upper()} {label}",
                }
            )
            if self.live and got_n < n:
                break  # a leg missed: don't buy the rest
        held = [lg for lg in legs if lg["n"] > 0]
        if not held:
            self.log.write("skip", event=et, city=city, why="orders didn't fill")
            return
        for lg, lad in zip(legs, ladders, strict=False):
            if not self.live:  # paper: what walking the book would have cost
                lg["cost"], lg["top"] = walk(lad, lg["n"], s.fee_rate)[:2]
                lg["price"] = round(walk(lad, lg["n"], 0.0)[0] / lg["n"], 1)  # average, no fee
        cost = sum(
            lg.get("cost")
            or round(lg["price"] * lg["n"]) + fee_cents(round(lg["price"]), lg["n"], s.fee_rate)
            for lg in held
        )
        pid = f"{et}|{now.isoformat(timespec='seconds')}"
        note = (
            ""
            if len(held) == len(pick.legs) and len({lg["n"] for lg in held}) == 1
            else "only part of the bet filled - holding what filled"
        )
        row = self.log.write(
            "open",
            id=pid,
            event=et,
            city=city,
            mode=self.mode,
            kind=pick.kind,
            bet=pick.text(),
            wins_if=pick.wins_if,
            legs=held,
            cost_cents=cost,
            confidence=data["confidence"],
            expect_f=data["expect_f"],
            reasoning=data["reasoning"],
            note=note,
        )
        self.open[pid] = row
        self.bet_on.add(et)
        logger.warning(
            "AIBOT %s %s: %s (%s)", self.mode.upper(), et, pick.text(), data["reasoning"][:120]
        )

    async def _order(self, ticker: str, side: Side, n: int, price: int) -> tuple[int, int]:
        o = OrderRequest(
            ticker=ticker,
            action=Action.BUY,
            side=side,
            count=n,
            type=OrderType.LIMIT,
            yes_price=price if side is Side.YES else None,
            no_price=price if side is Side.NO else None,
            time_in_force=TimeInForce.IMMEDIATE_OR_CANCEL,
        )
        try:
            resp = await self.k.create_order(o)
        except Exception as exc:
            self.log.write(
                "order",
                ticker=ticker,
                side=side.value,
                n=n,
                price=price,
                filled=0,
                error=str(exc)[:300],
            )
            return 0, price
        filled, got = int(resp.fill_count or 0), int(resp.outcome_fill_price or price)
        self.log.write(
            "order",
            ticker=ticker,
            side=side.value,
            n=n,
            price=price,
            filled=filled,
            fill_price=got,
            order_id=resp.order_id,
        )
        return filled, got

    # -- getting out early --------------------------------------------------------------
    async def _watch(self, now: datetime) -> None:
        """Every check: for each open bet, if the live temperature is now on the losing side
        of our line, sell it at the best bids instead of riding it to settlement."""
        live_by_series: dict[str, Any] = {}
        for pid, row in list(self.open.items()):
            legs = row.get("legs") or []
            if len(legs) != 1 or row.get("exiting_done"):
                continue  # only single-side bets
            lg = legs[0]
            line = strike(lg["ticker"])
            series = lg["ticker"].split("-", 1)[0]
            if line is None or series not in CITIES:
                continue
            m = await self.k.get_market(lg["ticker"])
            close = parse_ts(m.close_time)
            if str(m.result or "") or (close is not None and close <= now):
                continue  # market closed: can't sell, settlement decides
            if series not in live_by_series:
                if series not in self.index_ids:
                    await self._index(series, now)
                live_by_series[series] = await self._live(series)
            live = live_by_series[series]
            if not live:
                continue
            temp = live[-1].est_f
            winning = temp > line if lg["side"] == "yes" else temp <= line
            if winning:
                continue
            await self._sell(pid, row, lg, temp, line, now)

    async def _sell(
        self, pid: str, row: dict[str, Any], lg: dict[str, Any], temp: float, line: float,
        now: datetime,
    ) -> None:  # fmt: skip
        s = self.s
        side = Side(lg["side"])
        bids = sorted(_book_levels(await self.k.get_orderbook(lg["ticker"]), side.value),
                      reverse=True)  # fmt: skip
        held = int(lg["n"]) - int(row.get("sold_n") or 0)
        if not bids or held < 1:
            return
        got, sold, low = 0, 0, 0
        for p, q in bids:
            k = min(q, held - sold)
            if k < 1:
                break
            got += p * k - fee_cents(p, k, s.fee_rate)
            sold, low = sold + k, p
        if self.live:
            o = OrderRequest(
                ticker=lg["ticker"], action=Action.SELL, side=side, count=sold,
                type=OrderType.LIMIT, yes_price=low if side is Side.YES else None,
                no_price=low if side is Side.NO else None,
                time_in_force=TimeInForce.IMMEDIATE_OR_CANCEL,
            )  # fmt: skip
            try:
                resp = await self.k.create_order(o)
            except Exception as exc:
                self.log.write("order", ticker=lg["ticker"], action="sell", n=sold, price=low,
                               filled=0, error=str(exc)[:300])  # fmt: skip
                return
            filled = int(resp.fill_count or 0)
            avg = int(resp.outcome_fill_price or low)
            self.log.write("order", ticker=lg["ticker"], action="sell", n=sold, price=low,
                           filled=filled, fill_price=avg, order_id=resp.order_id)  # fmt: skip
            if filled < 1:
                return
            got = avg * filled - fee_cents(avg, filled, s.fee_rate)
            sold = filled
        row["sold_n"] = int(row.get("sold_n") or 0) + sold
        row["sold_cents"] = int(row.get("sold_cents") or 0) + got
        if row["sold_n"] < int(lg["n"]):
            self.log.write("partial_exit", id=pid, event=row.get("event"), sold=sold, got=got)
            return  # try to sell the rest next check
        pnl = int(row["sold_cents"]) - int(row.get("cost_cents") or 0)
        self.log.write(
            "exit", id=pid, event=row.get("event"), city=row.get("city"), mode=row.get("mode"),
            payout=row["sold_cents"], pnl=pnl, live_f=temp, line=line,
            why=f"live temp {temp:.1f}F moved to the losing side of {line:g}F - sold early",
        )  # fmt: skip
        self.open.pop(pid, None)
        logger.warning("AIBOT %s sold early %s: %s", self.mode.upper(), row.get("event"), pnl)

    async def _settle(self) -> None:
        for pid, row in list(self.open.items()):
            pay, done = int(row.get("sold_cents") or 0), True
            for lg in row.get("legs") or []:
                m = await self.k.get_market(lg["ticker"])
                res = str(m.result or "").lower()
                if res not in ("yes", "no"):
                    done = False
                    break
                left = int(lg["n"]) - int(row.get("sold_n") or 0)
                pay += 100 * left if res == lg["side"] else 0
            if not done:
                continue
            pnl = pay - int(row.get("cost_cents") or 0)
            self.log.write(
                "settle",
                id=pid,
                event=row.get("event"),
                city=row.get("city"),
                mode=row.get("mode"),
                payout=pay,
                pnl=pnl,
            )
            self.open.pop(pid, None)

    async def run(self) -> None:
        while True:
            await self.step()
            await asyncio.sleep(self.s.loop_seconds)


def status(e: dict[str, Any] | None) -> str:
    if not e:
        return "open"
    res = "won" if int(e.get("pnl") or 0) > 0 else "lost"
    return f"sold early, {res}" if e.get("type") == "exit" else res


def board(rows: list[dict[str, Any]]) -> dict[str, Any]:
    opens = {r["id"]: r for r in rows if r.get("type") == "open"}
    ends = {r["id"]: r for r in rows if r.get("type") in ("settle", "exit")}
    out = []
    for pid, r in opens.items():
        e = ends.get(pid)
        out.append(
            {
                **{
                    k: r.get(k)
                    for k in (
                        "t",
                        "city",
                        "event",
                        "mode",
                        "bet",
                        "reasoning",
                        "confidence",
                        "expect_f",
                        "cost_cents",
                        "note",
                    )
                },
                "pnl": e.get("pnl") if e else None,
                "status": status(e),
                "exit_why": e.get("why") if e else None,
            }
        )
    out.sort(key=lambda b: str(b["t"]), reverse=True)
    done = [b for b in out if b["status"] != "open"]
    asks = [r for r in rows if r.get("type") == "ask"]
    return {
        "bets": out,
        "settled": len(done),
        "won": sum(str(b["status"]).endswith("won") for b in done),
        "pnl": sum(int(b["pnl"] or 0) for b in done),
        "open": len(out) - len(done),
        "asks": list(reversed(asks))[:60],
        "spent_cents": round(sum(float(r.get("cost_cents") or 0) for r in asks), 2),
    }


def dumps(x: Any) -> str:
    return json.dumps(x, default=str)
