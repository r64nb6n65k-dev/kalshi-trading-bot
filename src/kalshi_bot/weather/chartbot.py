"""Chart-reading Claude: a paper-trading test that runs next to the live bot.

Claude is shown a PICTURE of the chart (chartimg.render) plus the facts a trader
watching Kalshi would know, and decides for itself:

* not holding: BUY_UP, BUY_DOWN or WAIT (checked at 10, 7 and 4 minutes left)
* holding: HOLD or SELL (checked every minute), knowing what it bought, what it
  paid, what it said before and how Kalshi's price for its side has moved

Safety only: one position per market, never pay over 90c, take profit at 95c+
(checked every 15 s on the live order book). Paper only: it never sends orders.
Everything is logged ("chart" = each look, "chart_trade" = buys, sells,
settlements) so the dashboard can compare it with the live bot.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.weather import analyst, chartimg
from kalshi_bot.weather.fees import fee_cents
from kalshi_bot.weather.fifteen import book_quotes
from kalshi_bot.weather.sure import ends_at

logger = logging.getLogger(__name__)

SYSTEM = """You are the trader. Your goal is to make money trading Kalshi's \
15-minute Bitcoin markets. Each market pays $1 per contract if Bitcoin finishes \
ABOVE the blue dashed TARGET line at the end of the window (Up) or below it (Down); \
contracts cost between 1c and 99c and can be sold back at any time at the current \
price.

You see a picture of the chart (1-minute candles with the live price, the target, \
VWAP and bands, volume, plus 15-minute and 1-hour panels), Kalshi's current prices \
and how they've moved, what you're holding and what you paid, and your own track \
record so far. You decide everything: whether to trade at all, which side, when to \
get in, when to take profit, when to cut a loss. Think it through like an \
experienced trader and learn from your record.

Reply with ONLY a JSON object:
{"action": "BUY_UP" | "BUY_DOWN" | "WAIT" | "HOLD" | "SELL",
 "p_up": <0-100, your chance it finishes above the target>,
 "reasoning": "<2-5 plain sentences a beginner can follow>"}
With no position: BUY_UP, BUY_DOWN or WAIT. Holding: HOLD or SELL."""


@dataclass(slots=True)
class Hold:
    side: Side
    n: int
    price: int
    t: str
    p_up: float
    reasons: list[str] = field(default_factory=list)


def parse(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:120]}")
    data = json.loads(m.group(0))
    act = str(data.get("action", "")).upper().replace(" ", "_")
    if act not in ("BUY_UP", "BUY_DOWN", "WAIT", "HOLD", "SELL"):
        raise ValueError(f"bad action {act}")
    data["action"] = act
    data["p_up"] = float(data.get("p_up", 50))
    return data


async def ask(http: Any, key: str, model: str, png: bytes, text: str) -> tuple[dict[str, Any], float]:
    resp = await http.post(
        analyst.ANTHROPIC,
        headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"},
        json={"model": model, "max_tokens": 600, "system": SYSTEM,
              "messages": [{"role": "user", "content": [
                  {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                               "data": base64.b64encode(png).decode()}},
                  {"type": "text", "text": text}]}]},
        timeout=90.0,
    )  # fmt: skip
    body = resp.json()
    if resp.status_code != 200:
        raise RuntimeError(f"Claude API {resp.status_code}: {str(body)[:200]}")
    out = "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text")
    return parse(out), analyst.cost_cents(model, body.get("usage") or {})


class ChartTrader:
    """Paper trader driven by chart-reading Claude (see module docstring)."""

    def __init__(self, engine: Any) -> None:
        self.e = engine
        self.hold: dict[str, Hold] = {}
        self.done: set[str] = set()  # markets already traded (one per market)
        self.looked: set[tuple[str, float]] = set()
        self.last_look: dict[str, datetime] = {}
        self.path: dict[str, list[tuple[str, int | None, int | None]]] = {}
        self.status: dict[str, Any] = {}
        self.last_png: bytes | None = None
        self._rebuilt = False

    # -- bookkeeping -----------------------------------------------------------
    def _rebuild(self) -> None:
        """Open paper positions from the log, so a restart keeps them."""
        self._rebuilt = True
        for r in self.e.datalog.rows("chart_trade"):
            t = str(r.get("ticker"))
            if r.get("kind") == "buy":
                self.hold[t] = Hold(Side(str(r["side"])), int(r["n"]), int(r["price"]),
                                    str(r.get("t", "")), float(r.get("p_up") or 50))  # fmt: skip
                self.done.add(t)
            elif r.get("kind") in ("sell", "settle"):
                self.hold.pop(t, None)

    def spent_today(self, now: datetime) -> float:
        day = now.date().isoformat()
        return sum(float(r.get("cost_cents") or 0) for r in self.e.datalog.rows("chart")
                   if str(r.get("t", "")).startswith(day))  # fmt: skip

    async def _book(self, t: str, side: Side) -> tuple[int, int] | None:
        """(ask, bid) for ``side`` from the live order book."""
        try:
            q = book_quotes(await self.e.client.get_orderbook(t), side)
        except Exception as exc:  # noqa: BLE001
            logger.info("chart trader: book %s failed: %s", t, exc)
            return None
        return (q[0], q[2]) if q else None

    def _close(self, t: str, h: Hold, price: int, why: str, kind: str) -> int:
        fees = fee_cents(h.price, h.n, self.e.ws.fee_rate)
        if kind == "sell":
            fees += fee_cents(price, h.n, self.e.ws.fee_rate)
        pnl = h.n * (price - h.price) - fees
        self.e.datalog.write("chart_trade", kind=kind, ticker=t, side=h.side.value, n=h.n,
                             price=price, pnl=pnl, why=why)  # fmt: skip
        self.hold.pop(t, None)
        logger.warning("CHART %s %s %s x%d @%dc -> pnl %+dc (%s)", kind.upper(), t,
                       h.side.value, h.n, price, pnl, why)  # fmt: skip
        return pnl

    async def _settle(self) -> None:
        for t, h in list(self.hold.items()):
            try:
                m = await self.e.client.get_market(t)
            except Exception:  # noqa: BLE001
                continue
            if m.result in ("yes", "no"):
                self._close(t, h, 100 if m.result == h.side.value else 0,
                            f"market finished {m.result.upper()}", "settle")  # fmt: skip

    # -- one cycle ---------------------------------------------------------------
    async def cycle(self, http: Any, key: str) -> None:
        e, ws = self.e, self.e.ws
        now = e.now_fn()
        self.status["checked_at"] = now.isoformat(timespec="seconds")
        if not self._rebuilt:
            self._rebuild()
        await self._settle()
        try:
            ms = await e.client.get_markets(series_ticker="KXBTC15M", status="open")
        except Exception as exc:  # noqa: BLE001
            self.status["error"] = f"Kalshi: {exc}"[:200]
            return
        live = [m for m in ms if ends_at(m) and m.floor_strike]
        if not live:
            return
        m: Market = min(live, key=lambda x: ends_at(x) or now)
        t = m.ticker
        secs = ((ends_at(m) or now) - now).total_seconds()
        self.path.setdefault(t, []).append((now.strftime("%H:%M:%S"), m.yes_bid, m.yes_ask))
        self.path[t] = self.path[t][-80:]
        h = self.hold.get(t)

        if secs < 30:
            return  # too late to trade this one
        last = self.last_look.get(t)
        if last is not None and (now - last).total_seconds() < ws.ai_chart_hold_seconds:
            return  # Claude looks once a minute
        step = "holding" if h is not None else ("look" if t in self.last_look else "first look")
        if self.spent_today(now) >= ws.ai_chart_budget_cents:
            self.status["error"] = "Chart test daily budget used; back tomorrow."
            return
        self.last_look[t] = now

        try:
            charts = await analyst.gather(http, "BTC", now)
            up_ask = m.yes_ask or None
            down_ask = (100 - m.yes_bid) if m.yes_bid else None
            png = chartimg.render(charts, now, float(m.floor_strike or 0), secs, up_ask, down_ask)
            self.last_png = png
            data, cost = await ask(http, key, ws.ai_chart_model, png,
                                   self._facts(t, h, charts.price, float(m.floor_strike or 0),
                                               secs, up_ask, down_ask))  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            logger.warning("chart trader failed: %s", exc)
            self.status["error"] = f"{exc}"[:200]
            return
        self.status["error"] = None
        did = await self._act(t, h, data)
        row = {"ticker": t, "step": step, "mins_left": round(secs / 60, 1),
               "price": round(charts.price, 2), "target": m.floor_strike,
               "up_ask": up_ask, "down_ask": down_ask, "action": data["action"],
               "p_up": data["p_up"], "did": did,
               "reasoning": str(data.get("reasoning", ""))[:900], "cost_cents": round(cost, 2)}
        e.datalog.write("chart", **row)
        self.status["last"] = row

    def _facts(self, t: str, h: Hold | None, live: float, target: float, secs: float,
               up_ask: int | None, down_ask: int | None) -> str:  # fmt: skip
        lines = [
            f"Market {t}. Target {target:,.2f}. Live BTC {live:,.2f} "
            f"({live - target:+,.2f} vs target). {secs / 60:.1f} minutes left.",
            f"Kalshi now: Up costs {up_ask}c, Down costs {down_ask}c.",
        ]
        path = self.path.get(t, [])[-12:]
        if path:
            lines.append("Kalshi Up price over the last few minutes (time, bid/ask): "
                         + ", ".join(f"{a} {b}/{c}" for a, b, c in path))  # fmt: skip
        n = self.e.ws.sure_contracts
        if h is None:
            for name, ask_ in (("Up", up_ask), ("Down", down_ask)):
                if ask_:
                    lines.append(f"Buying {n} {name} at about {ask_}c: if {name} wins you collect "
                                 f"{100 - ask_}c a contract (${n * (100 - ask_) / 100:.2f}); if it "
                                 f"loses you lose up to {ask_}c a contract "
                                 f"(${n * ask_ / 100:.2f}).")  # fmt: skip
            lines.append("You hold NO position. Answer BUY_UP, BUY_DOWN or WAIT.")
        else:
            side = "Up" if h.side is Side.YES else "Down"
            now_bid = (up_ask - 1 if h.side is Side.YES and up_ask else
                       down_ask - 1 if down_ask else None)  # fmt: skip
            lines.append(
                f"You HOLD {h.n} {side} contracts bought at {h.price}c at {h.t[11:19]} UTC "
                f"(you then gave Up {h.p_up:.0f}%). Earlier reads: "
                + (" | ".join(h.reasons[-3:]) or "none") + "."
            )
            if now_bid:
                lines.append(f"Selling now gets about {now_bid}c a contract "
                             f"(${h.n * (now_bid - h.price) / 100:+.2f} on this trade). Holding to "
                             f"the end pays {100 - h.price}c a contract more if {side} wins, or "
                             f"loses {h.price}c a contract if it doesn't.")  # fmt: skip
            lines.append("Answer HOLD or SELL.")
        lines.append("Your track record so far: " + self.record())
        return "\n".join(lines)

    def record(self) -> str:
        """Plain-English scorecard of this trader's own closed trades."""
        rows = list(self.e.datalog.rows("chart_trade"))
        entry: dict[str, int] = {}
        done: list[tuple[int, int]] = []  # (entry price, pnl)
        for r in rows:
            t = str(r.get("ticker"))
            if r.get("kind") == "buy":
                entry[t] = int(r.get("price") or 0)
            elif r.get("kind") in ("sell", "settle") and t in entry:
                done.append((entry.pop(t), int(r.get("pnl") or 0)))
        if not done:
            return "no closed trades yet."
        def part(label: str, xs: list[tuple[int, int]]) -> str:
            w = sum(1 for _, p in xs if p > 0)
            return f"{label}: {w} won, {len(xs) - w} lost, ${sum(p for _, p in xs) / 100:+.2f}"
        out = [part(f"last {len(done[-30:])} trades", done[-30:])]
        for lo, hi, name in ((0, 60, "bought under 60c"), (60, 80, "bought 60-79c"),
                             (80, 100, "bought 80c+")):  # fmt: skip
            xs = [d for d in done if lo <= d[0] < hi]
            if xs:
                out.append(part(name, xs))
        return "; ".join(out) + " (after fees)."

    async def _act(self, t: str, h: Hold | None, data: dict[str, Any]) -> str:
        ws, act = self.e.ws, data["action"]
        if h is not None:
            h.reasons.append(f"{data['action']} {data['p_up']:.0f}% Up")
            if act != "SELL":
                return "held"
            q = await self._book(t, h.side)
            bid = q[1] if q else None
            if not bid:
                return "wanted to sell, no buyer"
            pnl = self._close(t, h, bid, "Claude said sell", "sell")
            return f"sold @{bid}c ({pnl / 100:+.2f})"
        if act not in ("BUY_UP", "BUY_DOWN"):
            return "waited"
        side = Side.YES if act == "BUY_UP" else Side.NO
        q = await self._book(t, side)
        ask_ = q[0] if q else None
        if not ask_:
            return "wanted to buy, nobody selling"
        n = ws.sure_contracts
        self.hold[t] = Hold(side, n, ask_, self.e.now_fn().isoformat(), data["p_up"])
        self.e.datalog.write("chart_trade", kind="buy", ticker=t, side=side.value, n=n,
                             price=ask_, p_up=data["p_up"], pnl=0, why=act)  # fmt: skip
        return f"bought {'Up' if side is Side.YES else 'Down'} @{ask_}c (paper)"


def scoreboard(trades: list[dict[str, Any]]) -> dict[str, Any]:
    closes = [r for r in trades if r.get("kind") in ("sell", "settle")]
    pnl = sum(int(r.get("pnl") or 0) for r in closes)
    wins = sum(1 for r in closes if int(r.get("pnl") or 0) > 0)
    opened = sum(1 for r in trades if r.get("kind") == "buy")
    return {"trades": opened, "closed": len(closes), "wins": wins,
            "losses": len(closes) - wins, "pnl_cents": pnl, "open": opened - len(closes)}  # fmt: skip
