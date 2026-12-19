"""The 15-minute plan, for every Kalshi market that runs 15 minutes
(BTC, ETH, SOL, XRP, oil, gas, copper, silver... any series ending in 15M).

Each market gets one trade at most, using one of two methods:

Method 1, the 25c dip (first 2 minutes only, $100):
  * Read the trend from the underlying price over the last 15 minutes:
    mostly up = "up", mostly down = "down", back and forth = "choppy".
  * Up trend: buy YES (the "up" side) if it drops to 25c or less.
    Down trend: buy NO (the "down" side) if it drops to 25c or less.
    Choppy: buy whichever side drops to 25c or less.
  * Sell when our side's bid reaches 45c (take profit).
  * With under 10 minutes left, sell at any price that makes money
    after fees. Otherwise hold to settlement.

Method 2, the 95c finish (last 5 minutes, $1,000), only for markets that
never touched 25c in their first 2 minutes:
  * Buy whichever side is offered at 95c.
  * Hold to settlement. (A stop loss at 85c exists but is switched off
    while we study the recorded price paths: ``fifteen_use_stop_loss``.)

The trend is read from the 15 minutes leading in, not just the first 2:
inside the same 2 minutes an up-move pushes the up side towards 99c, never
down to 25c, so "dip in an up-trend" can only mean the bigger trend.
``fifteen_trend_minutes`` changes the look-back.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.strategies.base import UnderlyingTick
from kalshi_bot.weather.fees import fee_cents
from kalshi_bot.weather.settings import WeatherSettings
from kalshi_bot.weather.trend import side_is_up


def is_fifteen(ticker: str) -> bool:
    """'KXBTC15M-26DEC160145-45' -> True."""
    return ticker.split("-")[0].upper().endswith("15M")


@dataclass(slots=True)
class Plan:
    """What the bot knows and holds in one 15-minute market."""

    ticker: str
    open_time: datetime
    close_time: datetime
    asset: str | None
    trend: str = "unknown"  # up | down | choppy | unknown
    touched_25: bool = False  # either side offered at 25c or less in the first 2 min
    leg: str | None = None  # "dip" (25c method) | "late" (95c method)
    side: Side | None = None
    entry: int = 0  # average price paid, cents
    entry_fee: int = 0
    bought: int = 0  # contracts bought
    count: int = 0  # contracts still held
    done: bool = False  # traded and fully sold: nothing more in this market
    note: str = ""
    bid: int | None = None  # latest bid for the side we hold
    # Our side's bid every check while we hold: (seconds left, bid).
    path: list[tuple[int, int]] = field(default_factory=list)
    # Last 5 minutes, every check, traded or not:
    # [secs left, yes bid, yes ask, price, moves from line, % from line, side ahead]
    samples: list[list[Any]] = field(default_factory=list)
    line: float | None = None
    sep_now: tuple[float | None, float, str] | None = None  # (moves, %, side ahead)
    entry_sep: tuple[float | None, float, str] | None = None
    recorded: bool = False
    comeback: dict[str, Any] | None = None  # the test buy of the trailing side
    trend_tag: dict[str, Any] | None = None  # 1h / 4h trend when we bought
    trend_1h: float | None = None  # % change over the last hour, right now
    kind: str | None = None  # contract kind (greater/less), to tell which side is "up"
    # Scalp / momentum setups (setups.py):
    kal_hist: list[tuple[int, float]] = field(default_factory=list)  # (secs left, YES mid)
    momo: dict[str, Any] | None = None  # momentum of the real price right now
    trades: int = 0  # trades opened in this market
    pullbacks: int = 0  # trend dip-buys opened in this market
    underdogs: int = 0  # cheap-side-with-the-trend buys opened in this market
    tp_order_id: str | None = None  # live: resting take-profit sell on Kalshi
    skip: str | None = None  # why a trend dip on screen was not bought (this cycle)
    skip_side: Side | None = None
    skip_ask: int = 0
    bail_since: datetime | None = None  # when the price first reached the bail level
    tp_price: int = 0
    tp_exchange_index: int | None = None  # the shard the resting order sits on
    chart: dict[str, Any] | None = None  # chart mood right now (chart.py)


@dataclass(slots=True)
class Move:
    """An order the plan wants placed."""

    buy: bool
    side: Side
    price: int
    count: int
    reason: str
    leg: str = ""  # dip | late | scalp | momo


def classify_trend(prices: Sequence[float], strength: float = 0.6) -> str:
    """'up' if the price ended near the top of its range, 'down' near the
    bottom, else 'choppy'. ``strength`` = share of the range the net move
    must cover (0.6 = it moved at least 60% of its range in one direction)."""
    if len(prices) < 10:
        return "unknown"
    hi, lo = max(prices), min(prices)
    span = hi - lo
    if span <= 0:
        return "choppy"
    net = prices[-1] - prices[0]
    if net >= strength * span:
        return "up"
    if net <= -strength * span:
        return "down"
    return "choppy"


def trend_from_ticks(
    ticks: Sequence[UnderlyingTick], now: datetime, minutes: float, strength: float
) -> str:
    rows = [t.price for t in ticks if 0 <= (now - t.timestamp).total_seconds() <= minutes * 60]
    return classify_trend(rows, strength)


def quotes(m: Market, side: Side) -> tuple[int | None, int | None, int | None, int | None]:
    """(ask, ask size, bid, bid size) for buying/selling ``side``.

    Kalshi has one book: selling YES at the YES bid is the same as buying NO
    at 100 minus it, so NO prices and sizes come from the YES book when needed.
    """
    if side is Side.YES:
        return m.yes_ask, m.yes_ask_size, m.yes_bid, m.yes_bid_size
    ask = m.no_ask or (100 - m.yes_bid if m.yes_bid else None)
    bid = m.no_bid or (100 - m.yes_ask if m.yes_ask else None)
    return ask, m.yes_bid_size, bid, m.yes_ask_size


def _size(stake_cents: int, price: int, available: int | None) -> int:
    n = stake_cents // price
    return min(n, available) if available else n


def late_filter(plan: Plan, side: Side, ws: WeatherSettings) -> str | None:
    """Why a 95c buy of ``side`` should be skipped, or None to go ahead."""
    z = plan.sep_now[0] if plan.sep_now else None
    if ws.fifteen_late_require_feed and z is None:
        return "no live price for this market (can't measure separation): skip"
    if ws.fifteen_late_min_moves and z is not None and z < ws.fifteen_late_min_moves:
        return f"{side.value.upper()} at 95c but only {z:.1f} moves from the line: skip"
    if ws.fifteen_late_with_trend and plan.trend_1h:
        up = side_is_up(plan.kind, side.value)
        if up is not None and (plan.trend_1h > 0) != up:
            return f"{side.value.upper()} at 95c goes against the 1-hour trend: skip"
    return None


def decide(plan: Plan, m: Market, now: datetime, ws: WeatherSettings) -> Move | None:
    """The next order for this market, or None. Also updates ``plan`` notes."""
    elapsed = (now - plan.open_time).total_seconds()
    left = (plan.close_time - now).total_seconds()
    plan.note = ""

    # --- managing an open position ----------------------------------------
    if plan.count > 0 and plan.side is not None:
        _, _, bid, bid_size = quotes(m, plan.side)
        plan.bid = bid
        if bid:
            plan.path.append((round(left), bid))
        if not bid:
            plan.note = "holding: no buyers right now"
            return None
        n = min(plan.count, bid_size) if bid_size else plan.count
        if plan.leg == "dip":
            if bid >= ws.fifteen_take_profit:
                return Move(False, plan.side, bid, n, f"take profit: bid {bid}c >= "
                            f"{ws.fifteen_take_profit}c (paid {plan.entry}c)")  # fmt: skip
            if left <= ws.fifteen_any_profit_minutes * 60:
                fee_share = round(plan.entry_fee * n / max(plan.bought, 1))
                profit = (bid - plan.entry) * n - fee_cents(bid, n, ws.fee_rate) - fee_share
                if profit > 0:
                    return Move(False, plan.side, bid, n, f"{left / 60:.1f} min left, "
                                f"profitable exit at {bid}c (paid {plan.entry}c)")  # fmt: skip
            plan.note = f"holding {plan.side.value.upper()} from {plan.entry}c, bid {bid}c"
        else:
            if ws.fifteen_use_stop_loss and bid <= ws.fifteen_stop_loss:
                return Move(False, plan.side, bid, n, f"stop loss: bid {bid}c <= "
                            f"{ws.fifteen_stop_loss}c (paid {plan.entry}c)")  # fmt: skip
            plan.note = f"riding {plan.side.value.upper()} from {plan.entry}c, bid {bid}c"
        return None

    if plan.done or plan.leg is not None:
        return None
    if left <= ws.fifteen_stop_seconds:
        return None

    # --- method 1: the 25c dip, first 2 minutes ---------------------------
    if ws.fifteen_dip and elapsed <= ws.fifteen_dip_seconds:
        for side in (Side.YES, Side.NO):
            ask, ask_size, _, _ = quotes(m, side)
            if not ask or ask > ws.fifteen_dip_price:
                continue
            plan.touched_25 = True
            ok = plan.trend == "choppy" or (plan.trend, side) in (
                ("up", Side.YES), ("down", Side.NO),
            )  # fmt: skip
            if not ok:
                plan.note = f"{side.value.upper()} at {ask}c but trend is {plan.trend}: skip"
                continue
            n = _size(ws.fifteen_dip_stake_cents, ask, ask_size)
            if n > 0:
                return Move(True, side, ask, n, f"25c method: trend {plan.trend}, "
                            f"{side.value.upper()} offered at {ask}c", leg="dip")  # fmt: skip
        if not plan.note:
            plan.note = f"watching first 2 min (trend {plan.trend})"
        return None

    if ws.fifteen_dip and plan.touched_25:
        plan.note = "touched 25c early but no trade: sitting this one out"
        return None

    # --- method 2: the 95c finish, last 5 minutes -------------------------
    if ws.fifteen_late and left <= ws.fifteen_late_seconds:
        series = plan.ticker.split("-")[0].upper().removeprefix("KX").removesuffix("15M")
        if series in ws.fifteen_late_skip:
            plan.note = "95c method skips currencies and rates"
            return None
        for side in (Side.YES, Side.NO):
            ask, ask_size, _, _ = quotes(m, side)
            if ask is not None and ws.fifteen_late_min_price <= ask <= ws.fifteen_late_price:
                why_not = late_filter(plan, side, ws)
                if why_not:
                    plan.note = why_not
                    return None
                n = _size(ws.fifteen_late_stake_cents, ask, ask_size)
                if n > 0:
                    return Move(True, side, ask, n, f"95c method: {side.value.upper()} "
                                f"offered at {ask}c with {left / 60:.1f} min left",
                                leg="late")  # fmt: skip
        plan.note = "last 5 min: waiting for a side at 95c"
    else:
        plan.note = "no 25c dip: waiting for the last 5 min"
    return None


def _book_levels(book: dict[str, Any], key: str) -> list[tuple[int, int]]:
    """Bids on one side of a Kalshi order book as (price in cents, contracts)."""
    out: list[tuple[int, int]] = []
    rows = book.get(key) or []
    for row in rows:
        try:
            out.append((int(row[0]), int(float(row[1]))))
        except (TypeError, ValueError, IndexError):
            continue
    if not out:
        for row in book.get(f"{key}_dollars") or []:
            try:
                out.append((round(float(row[0]) * 100), int(float(row[1]))))
            except (TypeError, ValueError, IndexError):
                continue
    return [(p, q) for p, q in out if 0 < p < 100 and q > 0]


def book_quotes(book: dict[str, Any] | None, side: Side) -> tuple[int, int, int, int] | None:
    """(ask, ask_size, bid, bid_size) for one side, from a live order book.

    Kalshi's book only lists bids: buying YES takes the best NO bid (ask = 100 -
    NO bid) and the other way round. Zero means nothing there. None = no book.
    """
    if not book:
        return None
    yes, no = _book_levels(book, "yes"), _book_levels(book, "no")
    if not yes and not no:
        return None
    mine, other = (yes, no) if side is Side.YES else (no, yes)
    bid, bid_size = max(mine) if mine else (0, 0)
    top = max(other) if other else (0, 0)
    ask, ask_size = (100 - top[0], top[1]) if top[0] else (0, 0)
    return ask, ask_size, bid, bid_size
