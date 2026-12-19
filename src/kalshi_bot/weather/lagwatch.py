"""Measures whether Kalshi's 15-minute prices lag Bitcoin, at real order-book prices.

Log only: never trades.

The recordings hinted that right after Bitcoin moves, Kalshi's price sits a few
cents behind a fair price for a moment, but the market list the bot polls is
up to 3 s old, so the recordings can't tell a real lag from a stale quote.

This loop runs several times a second. Every time Bitcoin's fair value for the
current market moves by a few cents (and every 30 s anyway), it reads Kalshi's
live order book and logs fair value next to the real asks. When an ask is
cheap, it checks the book again 3 s and 10 s later. lagwatch.csv then answers:
how often is a real cheap ask there, for how long, and would buying it have
paid after fees.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.weather.fifteen import book_quotes
from kalshi_bot.weather.separation import separation

LAG_COLS = [
    "t", "trigger", "ref", "ticker", "secs_left", "coin", "line", "z", "fair_yes",
    "yes_bid", "yes_bid_size", "yes_ask", "yes_ask_size", "no_ask", "no_ask_size",
    "edge_yes", "edge_no", "list_yes_bid", "list_yes_ask", "latency_ms", "tick_age_ms",
]  # fmt: skip


def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def fair_yes(m: Market, price: float, vol: float | None, secs_left: float) -> tuple[float, Any] | None:
    """Fair chance (in cents) that YES wins, from distance to the line and time left."""
    sep = separation(m, price, vol, secs_left)
    if sep is None or sep.z is None:
        return None
    ahead = phi(sep.z) * 100
    return (ahead if sep.ahead == "yes" else 100 - ahead), sep


@dataclass
class _State:
    last_fair: float | None = None
    last_check: float = 0.0
    followups: list[tuple[float, str, int]] = field(default_factory=list)  # (due, label, ref)


class LagWatch:
    def __init__(self) -> None:
        self.state: dict[str, _State] = {}
        self.last_any = 0.0
        self.ref = 0
        self.checks = 0

    def due(self, ticker: str, fair: float, now_mono: float, trigger_cents: float,
            baseline_s: float, min_gap_s: float) -> str | None:  # fmt: skip
        """Why the book should be read now (or None)."""
        st = self.state.setdefault(ticker, _State())
        if now_mono - self.last_any < min_gap_s:
            return None
        for i, (when, label, _) in enumerate(st.followups):
            if now_mono >= when:
                return label
        if st.last_fair is None or abs(fair - st.last_fair) >= trigger_cents:
            return "jump"
        if now_mono - st.last_check >= baseline_s:
            return "baseline"
        return None

    async def check(self, engine: Any, m: Market, fair: float, sep: Any, price: float,
                    secs_left: float, tick_age_ms: float, trigger: str) -> dict[str, Any]:  # fmt: skip
        st = self.state.setdefault(m.ticker, _State())
        now_mono = time.monotonic()
        ref = 0
        if trigger.startswith("+"):
            for i, (when, label, r) in enumerate(st.followups):
                if label == trigger and now_mono >= when:
                    ref = r
                    st.followups.pop(i)
                    break
        t0 = time.monotonic()
        try:
            book = await engine.client.get_orderbook(m.ticker)
        except Exception:  # noqa: BLE001
            book = None
        latency = (time.monotonic() - t0) * 1000
        self.last_any = time.monotonic()
        self.checks += 1
        if not trigger.startswith("+"):
            st.last_fair, st.last_check = fair, now_mono
        y = book_quotes(book, Side.YES)
        n = book_quotes(book, Side.NO)
        yes_ask, yes_ask_size, yes_bid, yes_bid_size = y if y else (0, 0, 0, 0)
        no_ask, no_ask_size = (n[0], n[1]) if n else (0, 0)
        edge_yes = round(fair - yes_ask, 1) if yes_ask else None
        edge_no = round((100 - fair) - no_ask, 1) if no_ask else None
        row = {
            "trigger": trigger, "ref": ref, "ticker": m.ticker, "secs_left": round(secs_left),
            "coin": price, "line": sep.line, "z": round(sep.z, 3) if sep.z is not None else None,
            "fair_yes": round(fair, 1), "yes_bid": yes_bid, "yes_bid_size": yes_bid_size,
            "yes_ask": yes_ask, "yes_ask_size": yes_ask_size, "no_ask": no_ask,
            "no_ask_size": no_ask_size, "edge_yes": edge_yes, "edge_no": edge_no,
            "list_yes_bid": m.yes_bid, "list_yes_ask": m.yes_ask,
            "latency_ms": round(latency), "tick_age_ms": round(tick_age_ms),
        }  # fmt: skip
        best = max(e for e in (edge_yes, edge_no, -99) if e is not None)
        if not trigger.startswith("+") and best >= engine.ws.lag_edge_cents:
            self.ref += 1
            row["ref"] = self.ref
            for delay in (3.0, 10.0):
                st.followups.append((now_mono + delay, f"+{delay:g}s", self.ref))
        engine.datalog.write("lagwatch", **row)
        return row

    def forget_closed(self, open_tickers: set[str]) -> None:
        for t in [t for t in self.state if t not in open_tickers]:
            del self.state[t]


def now_secs_left(close: datetime, now: datetime) -> float:
    return (close - now).total_seconds()
