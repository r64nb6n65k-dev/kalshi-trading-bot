"""Sure bets: look at every open Kalshi market, in every category.

Two kinds of bet, both 10 contracts, both held to the end:

1. "Already happened" (live.py weather rules and sports.py finals): public
   data shows the answer is already in (a temperature already reached, a game
   already over). Only rules at least ``sure_min_confidence`` sure are used.

2. "Big favourite" (this file): any market closing soon where one side costs
   ``sure_min_price``-``sure_max_price`` cents. Nobody can *know* these, so
   they are paper bets by default: the dashboard keeps score per category, and
   a category only gets real money if you list it in ``sure_live_categories``
   after it has proven itself.

Why paper first: on 6,365 recorded 15-minute markets (crypto, metals, oil,
FX, rates), a side priced 95-97c won only 94% of the time and 98-99c won
97.7%, and every version lost money after fees. "Priced like a sure thing"
is not the same as "sure".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from kalshi_bot.exchange.models import Action, Market, OrderRequest, OrderType, Side, TimeInForce
from kalshi_bot.weather.strategy import Decision

#: Kalshi's own category names, plus a guess from the ticker when it's missing.
GUESS = (
    ("KXHIGH", "Climate and Weather"), ("KXLOW", "Climate and Weather"),
    ("KXTEMP", "Climate and Weather"), ("KXRAIN", "Climate and Weather"),
    ("KXSNOW", "Climate and Weather"), ("KXBTC", "Crypto"), ("KXETH", "Crypto"),
    ("KXSOL", "Crypto"), ("KXXRP", "Crypto"), ("KXDOGE", "Crypto"),
    ("KXINX", "Financials"), ("KXNASDAQ", "Financials"), ("KXGOLD", "Financials"),
    ("KXNBA", "Sports"), ("KXNFL", "Sports"), ("KXNHL", "Sports"), ("KXMLB", "Sports"),
    ("KXNCAA", "Sports"), ("KXEPL", "Sports"), ("KXUFC", "Sports"),
)  # fmt: skip


def guess_category(ticker: str) -> str:
    t = ticker.upper()
    for prefix, name in GUESS:
        if t.startswith(prefix):
            return name
    return "Other"


def parse_ts(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def ends_at(m: Market) -> datetime | None:
    """When the question is really answered: the earlier of close and expected end.
    (Sports markets often 'close' days after the game; the expected end is the game.)"""
    times = [t for t in (parse_ts(m.close_time), parse_ts(m.expected_expiration_time)) if t]
    return min(times) if times else None


def fee_cents(price: int, n: int, rate: float = 0.07) -> int:
    return math.ceil(rate * n * price * (100 - price) / 100)


@dataclass(slots=True)
class Pick:
    side: Side
    price: int
    secs_left: float
    why: str


def favourite(m: Market, now: datetime, ws: Any) -> tuple[Pick | None, str]:
    """The big favourite in ``m`` if it's a candidate, else (None, reason)."""
    series = (m.series_ticker or m.ticker.split("-")[0]).upper()
    if any(series.endswith(s.upper()) for s in ws.sure_skip_series):
        return None, "skipped series (tested: loses)"
    if (m.status or "active") not in ("active", "open"):
        return None, "not open"
    end = ends_at(m)
    if end is None:
        return None, "no end time"
    secs = (end - now).total_seconds()
    if secs < ws.sure_stop_seconds:
        return None, "too close to the end"
    if secs > ws.sure_window_minutes * 60:
        return None, "not ending soon"
    yb, ya = m.yes_bid, m.yes_ask
    if not yb or not ya or ya <= yb:
        return None, "no real prices"
    if ya - yb > ws.sure_max_spread:
        return None, f"gap between buy and sell over {ws.sure_max_spread}c"
    for side, ask in ((Side.YES, ya), (Side.NO, 100 - yb)):
        if ws.sure_min_price <= ask <= ws.sure_max_price:
            return Pick(side, ask, secs, f"{side.value.upper()} favourite at {ask}c, "
                                         f"{secs / 60:.0f} min left"), ""  # fmt: skip
    return None, "no side priced as a big favourite"


def favourite_order(m: Market, p: Pick, category: str, contracts: int) -> Decision:
    return Decision(
        order=OrderRequest(
            ticker=m.ticker, action=Action.BUY, side=p.side, count=contracts,
            type=OrderType.LIMIT,
            yes_price=p.price if p.side is Side.YES else None,
            no_price=p.price if p.side is Side.NO else None,
            time_in_force=TimeInForce.IMMEDIATE_OR_CANCEL, exchange_index=m.exchange_index,
        ),  # fmt: skip
        reason=f"sure bet [{category}]: {p.why}",
        kind="sure",
        p_model=None,
        p_used=None,
        edge=None,
        price=p.price,
    )


def sure_scoreboard(orders: list[dict[str, Any]], settles: list[dict[str, Any]],
                    fee_rate: float = 0.07) -> list[dict[str, Any]]:  # fmt: skip
    """Per category: bets, wins, losses, open, money after fees, paper vs live."""
    cat: dict[str, str] = {}
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for o in orders:
        if o.get("kind") not in ("sure", "ai") or o.get("action") != "buy" \
                or not int(o.get("filled") or 0):
            continue
        reason = str(o.get("reason", ""))
        c = reason[reason.find("[") + 1: reason.find("]")] if "[" in reason else "Other"
        key = (c, str(o.get("mode", "paper")))
        cat[str(o["ticker"])] = c
        r = rows.setdefault(key, {"category": c, "mode": key[1], "bets": 0, "wins": 0,
                                  "losses": 0, "open": 0, "pnl_cents": 0})  # fmt: skip
        r["bets"] += 1
        r["open"] += 1
        r["pnl_cents"] -= fee_cents(int(o.get("fill_price") or 0), int(o["filled"]), fee_rate)
    modes = {str(o["ticker"]): str(o.get("mode", "paper")) for o in orders
             if o.get("kind") in ("sure", "ai")}  # fmt: skip
    for s in settles:
        t = str(s.get("ticker", ""))
        if t not in cat:
            continue
        r = rows[(cat[t], modes[t])]
        pnl = int(s.get("pnl") or 0)
        r["pnl_cents"] += pnl
        r["wins" if pnl > 0 else "losses"] += 1
        r["open"] = max(0, r["open"] - 1)
    out = sorted(rows.values(), key=lambda r: (r["mode"] != "live", -r["bets"]))
    for r in out:
        done = r["wins"] + r["losses"]
        r["win_pct"] = round(100 * r["wins"] / done, 1) if done else None
    return out
