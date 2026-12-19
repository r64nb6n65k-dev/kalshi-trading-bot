"""Three trading setups modelled on how the owner trades these markets by hand.

All always get out before the end. None rides to settlement.
Bitcoin and Ethereum only (setup_markets): the coins that fill our orders.

Chop scalp: the Kalshi price is bouncing all over.
  * "Choppy" = in the last 3 minutes the price made at least 3 swings of
    15c or more (up, down, up...).
  * Buy the cheaper side if it costs 15-30c, sell at +8c, bail 15c below.

Momentum ride: the real price is clearly running one way.
  * Over the last minute the price moved at least 1.5 normal one-minute
    moves, at least 60% of the ticks went that way, volume is at least 1.3x
    its normal pace, and the price is 0.75+ moves clear of the line.
  * Buy the side it's running toward at 80-92c.
  * Sell when the last 60 seconds go flat or turn against us, or at 98c;
    bail 25c below what we paid.

Trend dip-buy: the chart (chart.py) says the coin is trending.
  * Up = above VWAP and the 30-minute trend is 1+ normal moves up (down: mirror).
  * Buy the trend's side when it pulls back to 55-75c; sell at +10c, bail 20c
    below, or get out if the 30-minute trend turns against us.

The chart also filters the other two (the 6:33 and 7:25 PM losses on Dec 16
were scalps betting "down" in the middle of a run up):
  * Scalp: never against a 30-minute trend of 0.5+ moves, nor in a spike.
  * Momentum: never against a trend of 1+ moves.
  * A long wick against the trend ("danger"): no new trades.

The numbers came from the owner's description and were adjusted with the
Dec 16 price recordings (a 10c bail got shaken out by normal dips; 20-25c
didn't). Every one is a setting.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.strategies.base import UnderlyingTick
from kalshi_bot.weather.fifteen import Move, Plan, _size, quotes
from kalshi_bot.weather.settings import WeatherSettings
from kalshi_bot.weather.trend import side_is_up


def zigzag_legs(mids: Sequence[float], leg: float) -> int:
    """How many back-and-forth swings of at least ``leg`` cents (up, down, up = 3)."""
    if len(mids) < 2:
        return 0
    legs, direction = 0, 0
    hi = lo = mids[0]
    for x in mids[1:]:
        if direction == 0:
            hi, lo = max(hi, x), min(lo, x)
            if x - lo >= leg:
                direction, legs, hi = 1, 1, x
            elif hi - x >= leg:
                direction, legs, lo = -1, 1, x
        elif direction == 1:
            if x > hi:
                hi = x
            elif hi - x >= leg:
                direction, legs, lo = -1, legs + 1, x
        else:
            if x < lo:
                lo = x
            elif x - lo >= leg:
                direction, legs, hi = 1, legs + 1, x
    return legs


def momentum(
    ticks: Sequence[UnderlyingTick], now: datetime, vol: float | None
) -> dict[str, Any] | None:
    """Speed, direction, consistency and volume of the real price right now."""
    if not ticks or vol is None or vol <= 0:
        return None
    last = [t for t in ticks if 0 <= (now - t.timestamp).total_seconds() <= 60]
    if len(last) < 5:
        return None
    price = last[-1].price
    one_min = price * vol * math.sqrt(60)
    move60 = price - last[0].price
    half = [t for t in last if (now - t.timestamp).total_seconds() <= 30]
    move30 = (price - half[0].price) if len(half) >= 2 else 0.0
    # Signed 1-minute move, for the 60-second "slowed" check.
    steps = [b.price - a.price for a, b in itertools.pairwise(last) if b.price != a.price]
    direction = 1 if move60 > 0 else -1 if move60 < 0 else 0
    same = sum(1 for s in steps if (s > 0) == (direction > 0)) / len(steps) if steps else 0.0
    recent = [t for t in ticks if 0 <= (now - t.timestamp).total_seconds() <= 900]
    span_min = max((now - recent[0].timestamp).total_seconds() / 60, 1.0) if recent else 1.0
    avg_per_min = sum(t.size for t in recent) / span_min if recent else 0.0
    vol60 = sum(t.size for t in last)
    return {
        "dir": direction,
        "moves": abs(move60) / one_min if one_min else 0.0,
        "move30": move30 / one_min if one_min else 0.0,  # signed, in 1-min moves
        "move60": move60 / one_min if one_min else 0.0,  # signed
        "same_way": same,
        "volume_x": vol60 / avg_per_min if avg_per_min else 0.0,
    }


def _exit(plan: Plan, bid: int, n: int, left: float, why: str) -> Move:
    return Move(False, plan.side, bid, n, f"{why} (paid {plan.entry}c, {left / 60:.1f} min left)",
                leg=plan.leg or "")  # fmt: skip



def _bail_now(plan: Plan, bid: int, bail: int, now: datetime, ws: WeatherSettings) -> bool:
    """Bail only if the drop holds for a few seconds (or is very deep)."""
    if bid <= plan.entry - ws.bail_hard_cents:
        return True
    if bid > plan.entry - bail:
        plan.bail_since = None
        return False
    if plan.bail_since is None:
        plan.bail_since = now
    if (now - plan.bail_since).total_seconds() >= ws.bail_confirm_seconds:
        return True
    plan.note = f"below the bail level at {bid}c: confirming before selling"
    return False

def decide_setups(plan: Plan, m: Market, now: datetime, ws: WeatherSettings) -> Move | None:
    """Entry or exit for the scalp / momentum setups (one position at a time)."""
    left = (plan.close_time - now).total_seconds()

    # --- managing a position ---------------------------------------------
    if plan.count > 0 and plan.side is not None and plan.leg in (
        "scalp", "momo", "pullback", "underdog"
    ):
        _, _, bid, bid_size = quotes(m, plan.side)
        plan.bid = bid
        if not bid:
            plan.note = "holding: no buyers right now"
            return None
        plan.path.append((round(left), bid))
        n = min(plan.count, bid_size) if bid_size else plan.count
        if left <= ws.setup_exit_seconds:
            return _exit(plan, bid, n, left, "closing out before the end")
        if plan.leg == "scalp":
            if bid >= plan.entry + ws.scalp_take_profit:
                return _exit(plan, bid, n, left, f"scalp: took +{bid - plan.entry}c")
            if bid <= plan.entry - ws.scalp_bail:
                return _exit(plan, bid, n, left, f"scalp: bail at {bid}c")
            plan.note = f"scalp: holding {plan.side.value.upper()} from {plan.entry}c, bid {bid}c"
            return None
        if plan.leg == "underdog":
            if bid >= plan.entry + ws.underdog_take_profit:
                return _exit(plan, bid, n, left, f"trend underdog: took +{bid - plan.entry}c")
            if _bail_now(plan, bid, ws.underdog_bail, now, ws):
                return _exit(plan, bid, n, left, f"trend underdog: bail at {bid}c")
            plan.note = (f"trend underdog: holding {plan.side.value.upper()} from {plan.entry}c, "
                         f"bid {bid}c")  # fmt: skip
            if plan.bail_since is not None:
                plan.note += " · below the bail level: confirming before selling"
            return None
        if plan.leg == "pullback":
            if bid >= plan.entry + ws.pullback_take_profit:
                return _exit(plan, bid, n, left, f"trend dip: took +{bid - plan.entry}c")
            if _bail_now(plan, bid, ws.pullback_bail, now, ws):
                return _exit(plan, bid, n, left, f"trend dip: bail at {bid}c")
            up = side_is_up(plan.kind, plan.side.value)
            trend = (plan.chart or {}).get("trend")
            if ws.chart and up is not None and trend is not None and (trend < 0 if up else trend > 0):
                return _exit(plan, bid, n, left, f"trend dip: trend turned ({trend:+.1f}), out at {bid}c")
            plan.note = f"trend dip: holding {plan.side.value.upper()} from {plan.entry}c, bid {bid}c"
            if plan.bail_since is not None:
                plan.note += " · below the bail level: confirming before selling"
            return None
        # momentum
        if bid >= ws.momo_take_profit:
            return _exit(plan, bid, n, left, f"momentum: {bid}c, take it")
        if bid <= plan.entry - ws.momo_bail:
            return _exit(plan, bid, n, left, f"momentum: bail at {bid}c")
        mo = plan.momo or {}
        held = plan.path[0][0] - left if plan.path else 0
        up = side_is_up(plan.kind, plan.side.value)
        window = 60 if ws.momo_slow_seconds >= 60 else 30
        if held >= window and up is not None and mo:
            recent = mo["move60"] if window == 60 else mo["move30"]
            ours = recent if up else -recent
            if ours <= ws.momo_slow_moves:
                return _exit(plan, bid, n, left, f"momentum slowed: {bid}c")
        plan.note = f"momentum: riding {plan.side.value.upper()} from {plan.entry}c, bid {bid}c"
        return None

    if plan.count > 0 or plan.done or plan.trades >= ws.setup_max_trades:
        return None
    series = plan.ticker.split("-")[0].upper().removeprefix("KX").removesuffix("15M")
    if ws.setup_markets and series not in ws.setup_markets:
        plan.note = "not on the coin list (BTC/ETH): skipped"
        return None
    if left <= ws.setup_no_entry_seconds:
        plan.note = "too close to the end for a new trade"
        return None

    chart = plan.chart if ws.chart else None
    trend = chart.get("trend") if chart else None
    if chart and chart.get("mood") == "danger" and "wick" in str(chart.get("why")):
        plan.note = f"chart: {chart['why']}: no new trades"
        return None

    def against(side: Side, limit: float) -> bool:
        """Would buying this side bet against a 30-minute trend this strong?"""
        up = side_is_up(plan.kind, side.value)
        if trend is None or up is None:
            return False
        return (trend >= limit and not up) or (trend <= -limit and up)

    # --- momentum ride ----------------------------------------------------
    mo = plan.momo
    z = plan.sep_now[0] if plan.sep_now else None
    if ws.momo and mo and mo["dir"] and z is not None and z >= ws.momo_min_separation:
        strong = (
            mo["moves"] >= ws.momo_min_moves
            and mo["same_way"] >= ws.momo_min_same_way
            and mo["volume_x"] >= ws.momo_min_volume_x
        )
        ahead = plan.sep_now[2] if plan.sep_now else None
        if strong:
            for side in (Side.YES, Side.NO):
                up = side_is_up(plan.kind, side.value)
                if up is None or (mo["dir"] > 0) != up or side.value != ahead:
                    continue
                if against(side, ws.momo_max_against_trend):
                    plan.note = f"momentum skipped: against the trend ({trend:+.1f})"
                    continue
                ask, ask_size, _, _ = quotes(m, side)
                if ask and ws.momo_min_price <= ask <= ws.momo_max_price:
                    n = _size(ws.momo_stake_cents, ask, ask_size)
                    if n > 0:
                        return Move(True, side, ask, n,
                                    f"momentum: {side.value.upper()} at {ask}c, "
                                    f"{mo['moves']:.1f} moves in a minute, "
                                    f"{mo['same_way']:.0%} ticks same way, "
                                    f"volume {mo['volume_x']:.1f}x, {z:.1f} moves clear"
                                    + ("" if trend is None else f", trend {trend:+.1f}"),
                                    leg="momo")  # fmt: skip

    # --- trend dip-buy ----------------------------------------------------
    mood = chart.get("mood") if chart else None
    strong = trend is not None and abs(trend) >= ws.pullback_min_trend
    early = (now - plan.open_time).total_seconds() <= ws.pullback_max_entry_seconds
    dip_here = not ws.pullback_markets or series in ws.pullback_markets
    if (ws.pullback and dip_here and mood in ("up", "down") and strong and early
            and plan.pullbacks < ws.pullback_max_per_market):  # fmt: skip
        for side in (Side.YES, Side.NO):
            up = side_is_up(plan.kind, side.value)
            if up is None or up != (mood == "up"):
                continue
            ask, ask_size, _, _ = quotes(m, side)
            if ask and ws.pullback_min_price <= ask <= ws.pullback_max_price:
                n = _size(ws.pullback_stake_cents, ask, ask_size)
                if n > 0:
                    return Move(True, side, ask, n,
                                f"trend dip: {side.value.upper()} pulled back to {ask}c, "
                                f"chart {mood} ({chart['why']})",
                                leg="pullback")  # fmt: skip
    if ws.pullback and dip_here and mood in ("up", "down") and plan.count == 0:
        # A dip is on screen but a rule held the bot back: say which (logged).
        for side in (Side.YES, Side.NO):
            if side_is_up(plan.kind, side.value) != (mood == "up"):
                continue
            ask = quotes(m, side)[0]
            if not ask or not ws.pullback_min_price <= ask <= ws.pullback_max_price:
                continue
            age = (now - plan.open_time).total_seconds()
            if plan.pullbacks >= ws.pullback_max_per_market:
                plan.skip = "already took this market's dip"
            elif not strong:
                plan.skip = f"trend only {abs(trend or 0):.1f} (needs {ws.pullback_min_trend:g})"
            elif not early:
                plan.skip = (f"{age / 60:.1f} min into the market (dips only in the first "
                             f"{ws.pullback_max_entry_seconds / 60:g})")  # fmt: skip
            if plan.skip:
                plan.skip_side, plan.skip_ask = side, ask

    # --- cheap side with the trend ("underdog") -----------------------------
    # The 30-min trend points one way but the coin sits just past the line the
    # other way, so the trend's side is cheap: buy it, sell the bounce back.
    underdog_here = not ws.underdog_markets or series in ws.underdog_markets
    if (ws.underdog and underdog_here and trend is not None
            and abs(trend) >= ws.underdog_min_trend
            and left >= ws.underdog_min_left_seconds and plan.underdogs < 1
            and plan.count == 0):  # fmt: skip
        for side in (Side.YES, Side.NO):
            up = side_is_up(plan.kind, side.value)
            if up is None or up != (trend > 0):
                continue
            ask, ask_size, _, _ = quotes(m, side)
            if ask and ws.underdog_min_price <= ask <= ws.underdog_max_price:
                n = _size(ws.underdog_stake_cents, ask, ask_size)
                if n > 0:
                    return Move(True, side, ask, n,
                                f"trend underdog: {side.value.upper()} cheap at {ask}c with the "
                                f"30-min trend {trend:+.1f}, {left / 60:.1f} min left",
                                leg="underdog")  # fmt: skip

    # --- chop scalp -------------------------------------------------------
    scalp_here = not ws.scalp_markets or series in ws.scalp_markets
    if scalp_here and left <= ws.scalp_no_entry_seconds:
        scalp_here = False  # too close to the end: prices jump to 0/100, no bounce left
    if ws.scalp and scalp_here:
        window = [mid for s, mid in plan.kal_hist if s - left <= ws.scalp_window_seconds]
        swings = zigzag_legs(window, ws.scalp_swing)
        if swings >= ws.scalp_min_swings:
            # The cheaper side, if it's at least 15c (no lottery tickets).
            sides = sorted((Side.YES, Side.NO), key=lambda sd: quotes(m, sd)[0] or 999)
            for side in sides[:1]:
                if against(side, ws.scalp_max_against_trend):
                    plan.note = f"scalp skipped: cheap side is against the trend ({trend:+.1f})"
                    return None
                if chart and chart.get("spike", 0) >= ws.chart_spike_moves:
                    plan.note = "scalp skipped: price spiking"
                    return None
                ask, ask_size, _, _ = quotes(m, side)
                if ask and ws.scalp_min_price <= ask <= ws.scalp_max_price:
                    n = _size(ws.scalp_stake_cents, ask, ask_size)
                    if n > 0:
                        tr = "" if trend is None else f", trend {trend:+.1f}"
                        return Move(True, side, ask, n,
                                    f"scalp: choppy ({swings} swings of {ws.scalp_swing}c+), "
                                    f"{side.value.upper()} dipped to {ask}c{tr}",
                                    leg="scalp")  # fmt: skip
            plan.note = f"choppy ({swings} swings): cheaper side under {ws.scalp_min_price}c"
            return None
    if not plan.note:
        plan.note = "watching for chop, momentum or a trend dip" + (
            f" | chart: {chart['mood']} ({chart['why']})" if chart else "")
    return None
