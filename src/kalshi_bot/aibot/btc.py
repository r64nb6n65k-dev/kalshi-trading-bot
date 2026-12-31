"""AI bot, Bitcoin mode: Kalshi's Bitcoin 15-minute markets.

At about 5 minutes left, Claude gets everything: where Bitcoin is versus the
market's target price, how fast it has been moving, the last hour of 1-minute
candles with volume, and Kalshi's own prices, volume and order book. It predicts
whether Bitcoin settles above or below the target and picks a side (or none).

Same buying, settling, scorecard and dashboard as the weather bot. Its own log
and scorecard (folder aibot-btc), so weather and Bitcoin results never mix.

Start (paper): env AIBOT_MARKET=btc python -m kalshi_bot.aibot
"""

from __future__ import annotations

import itertools
import logging
import math
import os
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from kalshi_bot.aibot.bot import AIBot, ask_ladder
from kalshi_bot.aibot.core import Bet, Log, Scorecard, Settings, no_ask, parse, yes_ask
from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.weather.fees import fee_cents
from kalshi_bot.weather.sure import parse_ts

logger = logging.getLogger(__name__)

SERIES = "KXBTC15M"
COINBASE = "https://api.exchange.coinbase.com/products/BTC-USD"
CT = ZoneInfo("America/Chicago")

BTC_SYSTEM = """You trade Kalshi's Bitcoin 15-minute markets. Each market has a target price.
YES wins if Bitcoin settles above the target at the close, NO wins if it doesn't. Kalshi
settles on the average of the CF Benchmarks Bitcoin index over the last 60 seconds before the
close, which tracks the Coinbase price you're given very closely.

Your job: with a few minutes left, PREDICT THE WINNER and pick that side if it's worth it.
- Start with distance versus speed: how far Bitcoin is from the target compared with how far
  it typically moves in the time left (the "x typical move" number). Under about 1x is close
  to a coin flip; 2x or more is rarely crossed.
- Then momentum: what the last few 1-minute candles are doing, and whether the move is
  speeding up or stalling.
- Then volume: a move on a volume surge tends to carry on; a move on thin volume often fades
  back. Compare the last few minutes' volume with the hour's normal.
- The Kalshi prices are what other traders think the chance is (60c = they think 60%). When
  you're much more sure than the price, find the reason before you pick it.
- Only pick a side you expect to WIN. Never pick a cheap side you expect to lose. "none" is
  fine when it's too close to call.

Reply with only a JSON object:
{"expect_f": <your expected Bitcoin price at the close>, "confidence": <0-100, the chance
your pick wins>, "pick": "<B1, B2 or none>", "reasoning": "<2-4 plain sentences>"}"""


BTC_WINNER_SYSTEM = BTC_SYSTEM.replace(
    "PREDICT THE WINNER and pick that side if it's worth it.",
    """PREDICT THE WINNER and pick that side. The price doesn't matter here: always pick
the side you expect to win, even if it's expensive. Pick
"none" only when it's truly a coin flip (under 60%).""",
)


def candles_from(raw: Any) -> list[tuple[datetime, float, float, float, float, float]]:
    """Coinbase candles [time, low, high, open, close, volume] (newest first) ->
    oldest-first (time, open, high, low, close, volume)."""
    out = []
    for c in raw or []:
        try:
            t, lo, hi, op, cl, vol = c[:6]
            out.append((datetime.fromtimestamp(int(t), tz=CT), float(op), float(hi), float(lo),
                        float(cl), float(vol)))  # fmt: skip
        except (TypeError, ValueError):
            continue
    return sorted(out)


def typical_move(closes: list[float]) -> float:
    """Standard deviation of 1-minute changes (dollars)."""
    d = [b - a for a, b in itertools.pairwise(closes)]
    if len(d) < 5:
        return 0.0
    mu = sum(d) / len(d)
    return math.sqrt(sum((x - mu) ** 2 for x in d) / (len(d) - 1))


def btc_prompt(
    m: Market,
    target: float,
    yes_means: str,
    now: datetime,
    close: datetime,
    spot: float,
    candles: list[tuple[datetime, float, float, float, float, float]],
    choices: list[Bet],
) -> str:
    mins = max((close - now).total_seconds() / 60, 0.01)
    diff = spot - target
    last15 = [c[4] for c in candles[-16:]]
    sd1 = typical_move(last15)
    sd60 = typical_move([c[4] for c in candles])
    need = abs(diff) / (sd1 * math.sqrt(mins)) if sd1 else float("inf")
    vols = [c[5] for c in candles]
    hr_avg = sum(vols) / len(vols) if vols else 0.0
    last5 = sum(vols[-5:]) / min(len(vols), 5) if vols else 0.0
    hi = max((c[2] for c in candles), default=spot)
    lo = min((c[3] for c in candles), default=spot)
    first = candles[0][1] if candles else spot
    out = [
        f"Bitcoin 15-minute market {m.ticker}. Now {now.astimezone(CT):%-I:%M:%S %p} CT. "
        f"Closes {close.astimezone(CT):%-I:%M %p} CT ({mins:.1f} min left).",
        f"Target: ${target:,.2f}. YES wins if Bitcoin settles {yes_means} the target.",
        f"Bitcoin now (Coinbase): ${spot:,.2f}, {diff:+,.2f} ({100 * diff / target:+.3f}%) "
        f"from the target.",
        f"Speed: typical 1-minute move ${sd1:,.0f} over the last 15 min (${sd60:,.0f} over the "
        f"hour). To cross the target in {mins:.1f} min it needs about {need:.1f}x the typical "
        "move for that time.",
        f"Last hour: from ${first:,.0f} to ${spot:,.0f} ({spot - first:+,.0f}), high "
        f"${hi:,.0f}, low ${lo:,.0f}. Volume: {last5:.1f} BTC a minute over the last 5 min vs "
        f"{hr_avg:.1f} a minute for the hour ({(last5 / hr_avg if hr_avg else 0):.1f}x).",
        "Last 15 one-minute candles (time open high low close volume BTC):",
        *[
            f"  {t:%-I:%M} {op:,.0f} {h:,.0f} {low:,.0f} {cl:,.0f} {v:.1f}"
            for t, op, h, low, cl, v in candles[-15:]
        ],
        f"This Kalshi market: YES ask {yes_ask(m) or '-'}c / NO ask {no_ask(m) or '-'}c, "
        f"YES bid {m.yes_bid or '-'}c. Contracts traded {m.volume or 0}, open interest "
        f"{m.open_interest or 0}.",
        "Bets you can pick (or none):",
        *[f"  {b.text()}" for b in choices],
    ]
    return "\n".join(out)


class BtcBot(AIBot):
    """The AI bot pointed at Bitcoin 15-minute markets."""

    def __init__(self, client: Any, s: Settings, log: Log, **kw: Any) -> None:
        super().__init__(client, s, log, **kw)
        self.score = Scorecard(log.file.parent, seed=[[0, 0], [0, 0], [0, 0], [0, 0]])
        self.status["scorecard"] = self.score.summary()

    async def step(self) -> None:
        now = self.now_fn()
        self.status["checked_at"] = now.isoformat(timespec="seconds")
        try:
            await self.score.settle(self.k)
            self.status["scorecard"] = self.score.summary()
        except Exception:
            logger.exception("aibot-btc: scorecard failed")
        try:
            await self._settle()
        except Exception as exc:
            logger.exception("aibot-btc: settle failed")
            self.status["error"] = f"settle: {exc}"[:200]
        try:
            await self._btc(now)
        except Exception as exc:
            logger.exception("aibot-btc: failed")
            self.status["cities"]["BTC"] = f"error: {exc}"[:200]

    async def _btc(self, now: datetime) -> None:
        ms: list[Market] = await self.k.get_all_markets(series_ticker=SERIES, status="open")
        live = [(parse_ts(m.close_time), m) for m in ms]
        live = [(c, m) for c, m in live if c and c > now and m.floor_strike]
        if not live:
            self.status["cities"]["BTC"] = "no open market"
            return
        close, m = min(live, key=lambda x: x[0])
        et = m.event_ticker or m.ticker
        mins = (close - now).total_seconds() / 60
        if et in self.bet_on:
            self.status["cities"]["BTC"] = f"{et}: bet placed, holding till it settles"
            return
        if et in self.last_ask:
            self.status["cities"]["BTC"] = f"{et}: Claude passed, waiting for the next market"
            return
        if mins > self.s.btc_minutes:
            self.status["cities"]["BTC"] = (
                f"{et}: watching, closes in {mins:.1f} min, decides at "
                f"{self.s.btc_minutes:g} min left"
            )
            return
        if mins < 1:
            self.status["cities"]["BTC"] = f"{et}: closing, waiting for the next market"
            return
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            self.status["error"] = "Add ANTHROPIC_API_KEY in Railway Variables."
            return
        target = float(m.floor_strike or 0)
        below = str(m.strike_type or "").lower().startswith("less")
        yes_means = "below" if below else "above"
        spot = float((await self._get(f"{COINBASE}/ticker", ttl=5)).get("price") or 0)
        candles = candles_from(await self._get(f"{COINBASE}/candles?granularity=60", ttl=20))[-60:]
        if not spot:
            self.status["cities"]["BTC"] = f"{et}: no Bitcoin price"
            return
        # Prices straight from the live order book: the market list lags on fast moves,
        # which left the bot chasing a price that was already gone.
        book = await self.k.get_orderbook(m.ticker)
        live_yes = ask_ladder(book, Side.YES)
        live_no = ask_ladder(book, Side.NO)
        ya = live_yes[0][0] if live_yes else yes_ask(m)
        na = live_no[0][0] if live_no else no_ask(m)
        m = m.model_copy(update={"yes_ask": ya, "no_ask": na})
        choices: list[Bet] = []
        for bid, side, price, means in (
            ("B1", Side.YES, ya, yes_means),
            ("B2", Side.NO, na, "below" if yes_means == "above" else "above"),
        ):
            if 0 < price <= self.s.max_price:
                cost = price + fee_cents(price, 100, self.s.fee_rate) / 100
                choices.append(
                    Bet(
                        bid,
                        "single",
                        [(m.ticker, side, price, f"{means} ${target:,.0f}")],
                        f"Bitcoin settles {means} ${target:,.2f}",
                        cost,
                    )
                )
        if not choices:
            self.last_ask[et] = now
            self.status["cities"]["BTC"] = f"{et}: both sides over {self.s.max_price}c, skipped"
            return
        text_in = btc_prompt(m, target, yes_means, now, close, spot, candles, choices)
        winner = bool(self.s.btc_winner)
        text, cost = await self._ask(key, text_in, BTC_WINNER_SYSTEM if winner else BTC_SYSTEM)
        self.last_ask[et] = now  # one look per market
        try:
            data = parse(text, {b.id for b in choices})
        except ValueError:
            data = {"pick": "none", "confidence": 0, "expect_f": None, "size": "full",
                    "reasoning": f"couldn't read Claude's reply: {text[:200]}"}  # fmt: skip
        data["size"] = "full"
        pick = next((b for b in choices if b.id == data["pick"]), None)
        if pick is not None:
            ticker, side, _, _ = pick.legs[0]
            self.score.note(et, ticker, side.value, data["confidence"])
        real = self.score.rate(data["confidence"])
        data["real"] = real
        blocked = ""
        data["winner_mode"] = winner
        if winner:
            if pick is not None and data["confidence"] < self.s.btc_min_conf:
                blocked = (
                    f"{pick.id} not placed: Claude only {data['confidence']}% sure "
                    f"(needs {self.s.btc_min_conf}%)"
                )
        elif pick is not None and data["confidence"] < self.s.score_floor:
            blocked = f"{pick.id} not placed: Claude only rated it {data['confidence']}%"
        elif pick is not None and real <= pick.cost + self.s.score_margin:
            blocked = (
                f"{pick.id} not placed: {real:.0f}% chance doesn't beat {pick.cost:.1f}c "
                f"+ {self.s.score_margin:g}"
            )
        if blocked:
            pick = None
        self.log.write(
            "ask",
            event=et,
            city="BTC",
            model=self.s.model,
            mode=self.mode,
            expect_f=data["expect_f"],
            confidence=data["confidence"],
            real_pct=round(real, 1),
            size="full",
            pick=pick.text() if pick else ("none - " + blocked if blocked else "none"),
            blocked=blocked,
            reasoning=data["reasoning"],
            cost_cents=round(cost, 2),
            minutes_left=round(mins, 1),
            index_f=round(target, 2),
            live_f=round(spot, 2),
            live_at=now.isoformat(timespec="seconds"),
            prompt=text_in[:5000],
        )
        self.status["cities"]["BTC"] = f"{et}: {'bet ' + pick.id if pick else 'no bet'}"
        if pick is not None:
            await self._buy(et, "BTC", pick, data, now)
