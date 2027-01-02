"""AI bot, free mode: Claude trades Kalshi's Bitcoin 15-minute markets with no rules.

Every AIBOT_FREE_EVERY seconds (default 60) Claude sees the live market and its own
paper account and decides whatever it wants: buy YES or NO, sell what it holds, or
wait. Any time in the 15 minutes, any size its cash allows, any price. The only goal
it's given is to make money.

Paper by default: fills walk the real order book, with Kalshi's fee, from a paper account.
Live (KALSHI_DRY_RUN=false plus --live): real immediate-or-cancel orders on Kalshi, and the
cash Claude sees is your real Kalshi balance. Held contracts settle at the close. Paper and
live keep separate logs and accounts (folders aibot-free and aibot-free-live).

Paper: env AIBOT_MARKET=free python -m kalshi_bot.aibot
Live:  env KALSHI_DRY_RUN=false AIBOT_MARKET=free python -m kalshi_bot.aibot --live
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from typing import Any

from kalshi_bot.aibot.bot import AIBot, ask_ladder
from kalshi_bot.aibot.btc import COINBASE, CT, SERIES, candles_from, typical_move
from kalshi_bot.aibot.core import Log, Settings
from kalshi_bot.exchange.models import Action, Market, Side
from kalshi_bot.weather.fees import fee_cents
from kalshi_bot.weather.fifteen import _book_levels
from kalshi_bot.weather.sure import parse_ts

logger = logging.getLogger(__name__)

FREE_SYSTEM = """You are a trader with an account on Kalshi's Bitcoin 15-minute markets.
The owner's goal, in his words: "Make as much money as possible, but go easy with long
shots. I want to see this account grow. We have a $300 starting balance. I want to
continually see us gain money in that account, not lose money."

So: steady growth matters more than big swings. A string of small wins that keeps the
account climbing beats chasing big payouts that can knock it back. You decide everything:
whether to trade, which side, how many contracts, what price, when to sell, when to sit out.

Go easy with long shots. A cheap side (under about 35c) is cheap because the market thinks
it will probably lose, and the market is usually right. Your own rough odds math is not
enough reason to buy it: only take a cheap side when something clear and strong is
happening (a sharp move on heavy volume toward the target), keep it small, and never add
to a long shot just because it got cheaper. Don't sell a side that is winning just to buy
the long shot. Favor the side that is most likely to win, at a price where the win is
still worth it, and size so that one bad market can't undo a day of gains.

Don't trade when Bitcoin is sitting right on the target: that's a coin flip, not an edge.
Don't buy above about 95c: the win is too small for what you risk if it goes wrong.

How the market works: each market has a target price. YES pays $1 if Bitcoin settles
above the target at the close, NO pays $1 if it doesn't; the losing side pays nothing.
Settlement is the average of the CF Benchmarks Bitcoin index over the last 60 seconds
before the close, which tracks the Coinbase price very closely. Prices are in cents
(1-99). You can buy at the asks and sell what you hold at the bids, any time before the
close. Kalshi charges a fee on every trade (about 1-2c a contract near 50c, less near
the ends). Contracts you still hold at the close settle at $1 or $0.

You'll be asked again in about a minute, so you can build, add to, cut or flip a
position over the 15 minutes. You see your cash, what you hold and your results so far.

Reply with only a JSON object:
{"action": "buy" | "sell" | "hold", "side": "yes" | "no", "contracts": <number>,
 "price": <cents: the most you'll pay when buying, the least you'll take when selling>,
 "reasoning": "<2-4 plain sentences>"}"""


class Account:
    """Paper cash and holdings, saved next to the log."""

    def __init__(self, folder: Any, bank_dollars: int) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.file = folder / "account.json"
        data: dict[str, Any] = {}
        if self.file.exists():
            try:
                data = json.loads(self.file.read_text())
            except ValueError:
                data = {}
        self.start = int(data.get("start") or bank_dollars * 100)
        self.cash = int(data.get("cash", self.start))
        # ticker -> {"side": "yes"/"no", "n": contracts, "cost": cents paid incl. fees}
        self.held: dict[str, dict[str, Any]] = data.get("held") or {}
        self.history: list[str] = data.get("history") or []

    def save(self) -> None:
        self.file.write_text(
            json.dumps(
                {
                    "start": self.start,
                    "cash": self.cash,
                    "held": self.held,
                    "history": self.history[-20:],
                }
            )
        )

    def note(self, line: str) -> None:
        self.history.append(line)
        self.save()


def fill(levels: list[tuple[int, int]], n: int) -> tuple[int, int]:
    """Walk price levels (best first) for up to n contracts: (contracts got, cents before fee)."""
    got = total = 0
    for p, q in levels:
        take = min(q, n - got)
        if take <= 0:
            break
        got += take
        total += take * p
    return got, total


def last_price(levels: list[tuple[int, int]], n: int) -> int:
    """Price of the last level needed to get n contracts (best levels first)."""
    got = 0
    for p, q in levels:
        got += q
        if got >= n:
            return p
    return levels[-1][0]


class FreeBot(AIBot):
    """Claude trades the current Bitcoin 15-minute market however it likes (paper)."""

    def __init__(self, client: Any, s: Settings, log: Log, **kw: Any) -> None:
        super().__init__(client, s, log, **kw)
        self.acct = Account(log.file.parent, s.free_bank)
        self.last_look: datetime | None = None
        self._show()

    def _show(self, marks: dict[str, int] | None = None) -> None:
        a = self.acct
        held_val = sum(
            (marks or {}).get(t, 0) * h["n"] for t, h in a.held.items()
        )  # at the bid, if known
        equity = a.cash + held_val
        self.status["scorecard"] = (
            f"{self.mode} account: cash ${a.cash / 100:,.2f}, "
            f"holdings worth ${held_val / 100:,.2f}, "
            f"total ${equity / 100:,.2f} ({(equity - a.start) / 100:+,.2f} since start)"
        )

    async def step(self) -> None:
        now = self.now_fn()
        self.status["checked_at"] = now.isoformat(timespec="seconds")
        try:
            await self._settle_held()
        except Exception as exc:
            logger.exception("aibot-free: settle failed")
            self.status["error"] = f"settle: {exc}"[:200]
        if self.last_look and (now - self.last_look).total_seconds() < self.s.free_every:
            return
        try:
            await self._look(now)
        except Exception as exc:
            logger.exception("aibot-free: look failed")
            self.status["cities"]["BTC"] = f"error: {exc}"[:200]

    async def _settle_held(self) -> None:
        for t, h in list(self.acct.held.items()):
            m = await self.k.get_market(t)
            res = str(getattr(m, "result", "") or "").lower()
            if res not in ("yes", "no"):
                continue
            payout = 100 * h["n"] if res == h["side"] else 0
            pnl = payout - h["cost"]
            self.acct.cash += payout
            del self.acct.held[t]
            self.log.write(
                "settle", event=t, city="BTC", mode=self.mode, side=h["side"], n=h["n"],
                result=res, payout=payout, pnl=pnl,
            )  # fmt: skip
            self.acct.note(f"{t}: held {h['n']} {h['side'].upper()} to the close, {res.upper()} "
                           f"won, {pnl / 100:+.2f}")  # fmt: skip
        self._show()

    async def _look(self, now: datetime) -> None:
        ms: list[Market] = await self.k.get_all_markets(series_ticker=SERIES, status="open")
        live = [(parse_ts(m.close_time), m) for m in ms]
        live = [(c, m) for c, m in live if c and c > now and m.floor_strike]
        if not live:
            self.status["cities"]["BTC"] = "no open market"
            return
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            self.status["error"] = "Add ANTHROPIC_API_KEY in Railway Variables."
            return
        close, m = min(live, key=lambda x: x[0])
        self.last_look = now
        if self.live:  # the cash Claude sees is the real Kalshi balance
            bal = int((await self.k.get_balance()).balance)
            if not self.acct.history and not self.acct.held and self.acct.cash == self.acct.start:
                self.acct.start = bal
            self.acct.cash = bal
            self.acct.save()
        book = await self.k.get_orderbook(m.ticker)
        asks = {sd: ask_ladder(book, s) for sd, s in (("yes", Side.YES), ("no", Side.NO))}
        bids = {sd: sorted(_book_levels(book, sd), key=lambda x: -x[0]) for sd in ("yes", "no")}
        spot = float((await self._get(f"{COINBASE}/ticker", ttl=5)).get("price") or 0)
        candles = candles_from(await self._get(f"{COINBASE}/candles?granularity=60", ttl=20))[-60:]
        text_in = self._prompt(m, close, now, spot, candles, asks, bids)
        text, cost = await self._ask(key, text_in, FREE_SYSTEM)
        data = self._parse(text)
        result = await self._act(m, data, asks, bids, now)
        marks = {t: (bids[h["side"]][0][0] if bids[h["side"]] else 0)
                 for t, h in self.acct.held.items() if t == m.ticker}  # fmt: skip
        self._show(marks)
        self.log.write(
            "ask", event=m.ticker, city="BTC", model=self.s.model, mode=self.mode,
            pick=f"{data['action']} {data.get('contracts', 0)} {data.get('side', '')} "
                 f"@{data.get('price', '')}c".strip(),
            blocked="" if result.startswith(("bought", "sold", "held")) else result,
            reasoning=data["reasoning"], cost_cents=round(cost, 2),
            minutes_left=round((close - now).total_seconds() / 60, 1),
            index_f=float(m.floor_strike or 0), live_f=round(spot, 2),
            live_at=now.isoformat(timespec="seconds"), prompt=text_in[:6000], why=result,
        )  # fmt: skip
        self.status["cities"]["BTC"] = f"{m.ticker}: {result}"

    def _prompt(
        self, m: Market, close: datetime, now: datetime, spot: float, candles: list[Any],
        asks: dict[str, list[tuple[int, int]]], bids: dict[str, list[tuple[int, int]]],
    ) -> str:  # fmt: skip
        target = float(m.floor_strike or 0)
        mins = max((close - now).total_seconds() / 60, 0.0)
        vols = [c[5] for c in candles]
        hr = sum(vols) / len(vols) if vols else 0.0
        l5 = sum(vols[-5:]) / min(len(vols), 5) if vols else 0.0

        def lv(levels: list[tuple[int, int]]) -> str:
            return ", ".join(f"{p}c x{q}" for p, q in levels[:5]) or "none"

        a = self.acct
        held = [f"{h['n']} {h['side'].upper()} in {t} (paid ${h['cost'] / 100:.2f} incl. fees)"
                for t, h in a.held.items()]  # fmt: skip
        return "\n".join(
            [
                f"Now {now.astimezone(CT):%-I:%M:%S %p} CT. Market {m.ticker} closes "
                f"{close.astimezone(CT):%-I:%M %p} CT ({mins:.1f} min left).",
                f"Target ${target:,.2f}. Bitcoin now (Coinbase) ${spot:,.2f} "
                f"({spot - target:+,.2f} from target).",
                f"Typical 1-minute move: ${typical_move([c[4] for c in candles[-16:]]):,.0f} "
                f"(last 15 min), ${typical_move([c[4] for c in candles]):,.0f} (last hour).",
                f"Volume: {l5:.1f} BTC/min last 5 min vs {hr:.1f} BTC/min for the hour.",
                "Last 20 one-minute candles (time open high low close volume):",
                *[
                    f"  {t:%-I:%M} {o:,.0f} {h:,.0f} {lo:,.0f} {c:,.0f} {v:.1f}"
                    for t, o, h, lo, c, v in candles[-20:]
                ],
                "Kalshi order book for this market (price x contracts):",
                f"  Buy YES at: {lv(asks['yes'])}",
                f"  Buy NO at:  {lv(asks['no'])}",
                f"  Sell YES at: {lv(bids['yes'])}",
                f"  Sell NO at:  {lv(bids['no'])}",
                f"  Contracts traded {m.volume or 0}, open interest {m.open_interest or 0}.",
                f"Your account: cash ${a.cash / 100:,.2f} (started with ${a.start / 100:,.2f}).",
                "You hold: " + ("; ".join(held) if held else "nothing"),
                "Your recent trades: " + (" | ".join(a.history[-8:]) if a.history else "none"),
                *(
                    [f"Every buy is at least {self.s.free_min} contracts (the owner's minimum)."]
                    if self.s.free_min
                    else []
                ),
            ]
        )

    @staticmethod
    def _parse(text: str) -> dict[str, Any]:
        mt = re.search(r"\{.*\}", text, re.S)
        try:
            d: dict[str, Any] = json.loads(mt.group(0)) if mt else {}
        except ValueError:
            d = {}
        act = str(d.get("action") or "hold").lower()
        side = str(d.get("side") or "").lower()
        try:
            n = max(0, int(float(d.get("contracts") or 0)))
            price = max(1, min(99, int(float(d.get("price") or 0)))) if d.get("price") else 0
        except (TypeError, ValueError):
            n, price = 0, 0
        return {
            "action": act if act in ("buy", "sell", "hold") else "hold",
            "side": side if side in ("yes", "no") else "",
            "contracts": n,
            "price": price,
            "reasoning": str(d.get("reasoning") or (text[:300] if not d else ""))[:900],
        }

    async def _act(
        self, m: Market, d: dict[str, Any], asks: dict[str, list[tuple[int, int]]],
        bids: dict[str, list[tuple[int, int]]], now: datetime,
    ) -> str:  # fmt: skip
        a, t, rate = self.acct, m.ticker, self.s.fee_rate
        if d["action"] == "hold" or not d["side"] or d["contracts"] < 1:
            return "held (no trade)"
        side = d["side"]
        if d["action"] == "buy":
            h = a.held.get(t)
            if h and h["side"] != side:
                return f"didn't buy {side.upper()}: still holding {h['side'].upper()} (sell first)"
            cap = d["price"] or 99
            levels = [(p, q) for p, q in asks[side] if p <= cap]
            want = max(d["contracts"], self.s.free_min)  # owner's minimum per buy
            while want > 0:  # most it can afford
                got, total = fill(levels, want)
                if got == 0 or total + fee_cents(round(total / got), got, rate) <= a.cash:
                    break
                want = got - 1
            got, total = fill(levels, want)
            if got == 0:
                return f"didn't buy {side.upper()}: nothing at {cap}c or less (or no cash)"
            if self.live:  # one order at the highest price needed: fills every level below it
                top = last_price(levels, got)
                got, px = await self._order(t, Side(side), got, top)
                if got == 0:
                    return f"didn't buy {side.upper()}: Kalshi order at {top}c didn't fill"
                total = got * px
            fee = fee_cents(round(total / got), got, rate)
            a.cash -= total + fee
            h = a.held.setdefault(t, {"side": side, "n": 0, "cost": 0})
            h["n"] += got
            h["cost"] += total + fee
            self.log.write("trade", event=t, city="BTC", mode=self.mode, action="buy", side=side,
                           n=got, price=round(total / got, 1), cost_cents=total + fee,
                           reasoning=d["reasoning"])  # fmt: skip
            a.note(f"{now.astimezone(CT):%-I:%M} bought {got} {side.upper()} @{total / got:.0f}c")
            return f"bought {got} {side.upper()} at avg {total / got:.1f}c"
        h = a.held.get(t)
        if not h or h["side"] != side:
            return f"didn't sell {side.upper()}: not holding it"
        floor = d["price"] or 1
        levels = [(p, q) for p, q in bids[side] if p >= floor]
        got, total = fill(levels, min(d["contracts"], h["n"]))
        if got == 0:
            return f"didn't sell {side.upper()}: no bids at {floor}c or more"
        if self.live:  # one sell order at the lowest price needed
            low = last_price(levels, got)
            got, px = await self._order(t, Side(side), got, low, Action.SELL)
            if got == 0:
                return f"didn't sell {side.upper()}: Kalshi order at {low}c didn't fill"
            total = got * px
        fee = fee_cents(round(total / got), got, rate)
        basis = round(h["cost"] * got / h["n"])
        pnl = total - fee - basis
        a.cash += total - fee
        h["n"] -= got
        h["cost"] -= basis
        if h["n"] <= 0:
            del a.held[t]
        self.log.write("exit", event=t, city="BTC", mode=self.mode, action="sell", side=side,
                       n=got, price=round(total / got, 1), pnl=pnl,
                       reasoning=d["reasoning"])  # fmt: skip
        a.note(f"{now.astimezone(CT):%-I:%M} sold {got} {side.upper()} @{total / got:.0f}c "
               f"({pnl / 100:+.2f})")  # fmt: skip
        return f"sold {got} {side.upper()} at avg {total / got:.1f}c ({pnl / 100:+.2f})"
