"""Hedge scanner: rule-based hedges across every Kalshi market. No Claude. Paper.

Every couple of minutes it sweeps every open Kalshi event and looks for groups of
markets whose prices disagree with each other:

Rule 1 - bracket bundle (locked profit). In an event where only one bracket can
  win ("mutually exclusive"):
  1a. buy YES on every bracket when the brackets cover every outcome and the
      total cost plus fees is under $1;
  1b. buy NO on every bracket when the total cost plus fees is under
      $1 x (brackets - 1) (at most one NO can lose).
Rule 2 - ladder pair (locked profit). In "above X" (or "below X") ladders the
  easier level must be worth at least as much as the harder one. Buy YES on the
  easier level and NO on the harder level when both cost under $1 with fees:
  one of them always wins, and between the two levels both win.
Rule 4 - wins most of the time, rare capped loss. The bot works out its OWN odds
  for each market: crypto from the live coin price and recent moves; hourly
  temperatures from the live reading (or the NWS hourly forecast further out);
  daily highs/lows from the bot's forecast model plus readings so far. Then it
  takes one side of a market (e.g. NO on a bracket) or a ladder pair (wins unless
  the result ends between the two levels: the "hole"), only when: chance of losing
  <= ``hedge_max_hole``, worst loss <= ``hedge_max_loss_x`` x the win, and
  expected profit after fees >= ``hedge_min_ev_cents`` a contract.

  Skipped when the market's own prices say we lose more than
  ``hedge_max_market_against`` of the time. (Crypto is off here by default: rule 5.)
Rule 5 - Bitcoin swing. Reads from the ladder how big a move the market is pricing
  and compares it with how much Bitcoin is really moving (last 2 hours + last 24).
  Moving clearly more -> outside pair (wins on a big move); clearly less -> inside
  pair (wins if it sits still); about the same -> no bet. Never enters with under
  20 minutes left. Managed: sells when the legs are worth ~90% of the best payout,
  and sells with 10 minutes left if Bitcoin is in the losing zone.

Only markets that close within ``hedge_max_days`` are used.

Screening uses Kalshi's market summary; every trade is re-checked on the live
order book (price AND how many contracts are actually there) before the paper
buy. Each leg is a separate taker order with its own fee. Rows: "hedge_seen"
(every opportunity, taken or not), "hedge" (positions: open / settle).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import combinations
from typing import Any

from kalshi_bot.exchange.models import (Action, Market, OrderRequest, OrderType, Side,
                                         TimeInForce)  # fmt: skip
from kalshi_bot.weather import analyst
from kalshi_bot.weather.fees import fee_cents
from kalshi_bot.weather.fifteen import _book_levels, book_quotes
from kalshi_bot.weather.sure import guess_category, parse_ts

logger = logging.getLogger(__name__)

COINS = {"KXBTC": "BTC", "KXETH": "ETH", "KXSOL": "SOL", "KXXRP": "XRP", "KXDOGE": "DOGE"}
ABOVE = ("greater", "greater_or_equal")
BELOW = ("less", "less_or_equal")


@dataclass(slots=True)
class Leg:
    ticker: str
    side: Side
    price: int  # cents a contract (ask)
    size: int = 0  # contracts available at that price (0 = unknown)
    label: str = ""
    fills: list[tuple[int, int]] = field(default_factory=list)  # (price, contracts) bought deeper
    limit: int = 0  # highest price taken (the live order's limit); 0 = price


@dataclass(slots=True)
class Idea:
    rule: str  # "1a" | "1b" | "2" | "4"
    event: str
    category: str
    legs: list[Leg]
    payout_min: int  # worst-case payout a contract (cents), before costs
    note: str = ""
    p_hole: float | None = None  # rule 4: model chance of the worst case
    extra: dict[str, Any] = field(default_factory=dict)

    def cost(self, n: int, rate: float) -> int:
        total = 0
        for lg in self.legs:
            if lg.fills and sum(q for _, q in lg.fills) == n:  # bought at several prices
                total += sum(p * q + fee_cents(p, q, rate) for p, q in lg.fills)
            else:
                total += lg.price * n + fee_cents(lg.price, n, rate)
        return total

    def locked(self, n: int, rate: float) -> int:
        """Guaranteed profit (cents) for ``n`` of each leg (rules 1-2)."""
        return self.payout_min * n - self.cost(n, rate)


# -- structure ------------------------------------------------------------------
def tradable(m: Market, now: datetime) -> bool:
    close = parse_ts(m.close_time)
    return (m.status or "").lower() in ("open", "active", "") and close is not None and close > now


def no_ask(m: Market) -> int:
    if m.no_ask:
        return int(m.no_ask)
    return 100 - int(m.yes_bid) if m.yes_bid else 0


def covers_everything(ms: list[Market]) -> bool:
    """Brackets run from 'X or below' to 'Y or above' with no gaps."""
    lows = [m for m in ms if m.strike_type in BELOW and m.cap_strike is not None]
    highs = [m for m in ms if m.strike_type in ABOVE and m.floor_strike is not None]
    mids = [m for m in ms if m.strike_type == "between" and m.floor_strike is not None
            and m.cap_strike is not None]  # fmt: skip
    if len(lows) != 1 or len(highs) != 1 or len(lows) + len(highs) + len(mids) != len(ms):
        return False
    mids.sort(key=lambda m: m.floor_strike or 0)
    width = min([(m.cap_strike or 0) - (m.floor_strike or 0) for m in mids] or [1.0]) or 1.0
    edges = [lows[0].cap_strike] + [x for m in mids for x in (m.floor_strike, m.cap_strike)] \
        + [highs[0].floor_strike]  # fmt: skip
    for i in range(0, len(edges) - 1, 2):
        gap = float(edges[i + 1] or 0) - float(edges[i] or 0)
        if gap < -1e-9 or gap > width + 1e-9:
            return False
    return True


def bundle_ideas(ev: str, cat: str, ms: list[Market], rate: float, n: int = 50) -> list[Idea]:
    """Rule 1 on a mutually exclusive event."""
    out: list[Idea] = []
    if len(ms) < 2:
        return out
    yes = [m.yes_ask or 0 for m in ms]
    if all(yes) and covers_everything(ms):
        idea = Idea("1a", ev, cat, [Leg(m.ticker, Side.YES, int(m.yes_ask or 0), label=m.yes_sub_title or "")
                                    for m in ms], 100, "YES on every bracket")  # fmt: skip
        if idea.locked(n, rate) > 0:
            out.append(idea)
    nos = [no_ask(m) for m in ms]
    if all(nos):
        idea = Idea("1b", ev, cat, [Leg(m.ticker, Side.NO, no_ask(m), label=m.yes_sub_title or "")
                                    for m in ms], 100 * (len(ms) - 1), "NO on every bracket")  # fmt: skip
        if idea.locked(n, rate) > 0:
            out.append(idea)
    return out


NUM = re.compile(r"(?<![\w.])[-\u2212]?\$?\d[\d,]*(?:\.\d+)?")


def num_value(tok: str) -> float:
    """'-$7.00' -> -7.0, '\u2212$2' -> -2.0, '101,000' -> 101000.0"""
    neg = tok.startswith(("-", "\u2212"))
    return (-1 if neg else 1) * float(tok.lstrip("-\u2212$").replace(",", ""))
UP_WORDS = re.compile(r"\b(above|or above|or more|or higher|at least|greater|over|more than)\b|\+")
DOWN_WORDS = re.compile(r"\b(below|or below|or less|or lower|at most|less than|under)\b")
DATE_WORDS = re.compile(r"\b(before|after|until|jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|"
                        r"january|february|march|april|june|july|august|september|october|november|"
                        r"december|20\d\d|q[1-4])\b")  # fmt: skip


def ladder_groups(ms: list[Market]) -> list[tuple[str, list[tuple[float, Market]]]]:
    """True ladders only: labels identical except for one number, saying above/below,
    no dates, same closing time. ("BTC above $100,000" / "BTC above $101,000" yes;
    two teams' spreads, two cities, two players or "before 2027"/"before 2030" no.)"""
    groups: dict[tuple[str, str, str], list[tuple[float, Market]]] = {}
    for m in ms:
        label = (m.yes_sub_title or m.subtitle or "").strip().lower()
        nums = NUM.findall(label)
        if len(nums) != 1 or DATE_WORDS.search(label):
            continue
        up, down = bool(UP_WORDS.search(label)), bool(DOWN_WORDS.search(label))
        if up == down:
            continue
        try:
            value = num_value(nums[0])
        except ValueError:
            continue
        key = ("up" if up else "down", NUM.sub("#", label), str(m.close_time))
        groups.setdefault(key, []).append((value, m))
    return [(k[0], sorted(v, key=lambda x: x[0])) for k, v in groups.items() if len(v) >= 2]


def ladder_ideas(ev: str, cat: str, ms: list[Market], rate: float, n: int = 50) -> list[Idea]:
    """Rule 2: YES on the easier level + NO on the harder level for < $1."""
    out: list[Idea] = []
    for way, lad in ladder_groups(ms):
        for (_, a), (_, b) in combinations(lad, 2):  # a has the lower number
            easy, hard = (a, b) if way == "up" else (b, a)  # above: lower is easier
            y, no = int(easy.yes_ask or 0), no_ask(hard)
            if not y or not no:
                continue
            idea = Idea("2", ev, cat, [Leg(easy.ticker, Side.YES, y, label=f"YES {easy.yes_sub_title or ''}"),
                                       Leg(hard.ticker, Side.NO, no, label=f"NO {hard.yes_sub_title or ''}")],
                        100, "ladder pair: one always wins, both win in between")  # fmt: skip
            if idea.locked(n, rate) > 0:
                out.append(idea)
    return out


# -- rule 4: crypto fair prices -------------------------------------------------------
COIN_SERIES = re.compile(r"^KX(BTC|ETH|SOL|XRP|DOGE)D?$")


def coin_of(series: str, category: str = "Crypto") -> str | None:
    """Only the coin PRICE-AT-CLOSE series (e.g. KXBTCD ladders, KXBTC ranges). Not the
    15-minute up/down, not hourly highs/lows (KXSOLMAXH), not look-alikes (KXSOLAR)."""
    if category.lower() != "crypto":
        return None
    m = COIN_SERIES.match(series.upper())
    return COINS["KX" + m.group(1)] if m else None


def vol_per_min(closes: list[float]) -> float | None:
    rets = [math.log(b / a) for a, b in zip(closes, closes[1:], strict=False) if a > 0 and b > 0]
    return statistics.pstdev(rets) if len(rets) >= 20 else None


def p_above(price: float, level: float, sigma_min: float, minutes: float) -> float:
    s = sigma_min * math.sqrt(max(minutes, 0.5))
    if s <= 0:
        return 1.0 if price > level else 0.0
    z = math.log(price / level) / s
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def trend_per_hour(points: list[tuple[datetime, float]]) -> float | None:
    """Degrees per hour from a straight-line fit of recent readings (None if too few:
    needs 2+ readings at least 45 minutes apart)."""
    pts = sorted(points)
    if len(pts) < 2 or (pts[-1][0] - pts[0][0]).total_seconds() < 45 * 60:
        return None
    t0 = pts[0][0]
    xs = [(t - t0).total_seconds() / 3600 for t, _ in pts]
    ys = [v for _, v in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / den if den else None


def coin_probs(ms: list[Market], price: float, sigma: float, now: datetime,
               vm: float) -> dict[str, float]:  # fmt: skip
    """Chance each coin market finishes YES, from live price and recent moves."""
    out: dict[str, float] = {}
    for m in ms:
        close = parse_ts(m.close_time)
        t = (close - now).total_seconds() / 60 if close else 0.0
        if t <= 0:
            continue
        up = lambda x: p_above(price, float(x), sigma * vm, t)  # noqa: E731
        if m.strike_type in ABOVE and m.floor_strike is not None:
            out[m.ticker] = up(m.floor_strike)
        elif m.strike_type in BELOW and m.cap_strike is not None:
            out[m.ticker] = 1 - up(m.cap_strike)
        elif m.strike_type == "between" and m.floor_strike is not None and m.cap_strike is not None:
            out[m.ticker] = max(up(m.floor_strike) - up(m.cap_strike), 0.0)
    return out


def yes_now(m: Market, v: float) -> bool | None:
    """Would this market be YES if it settled on reading ``v`` right now?"""
    if m.strike_type in ABOVE and m.floor_strike is not None:
        return v > float(m.floor_strike) if m.strike_type == "greater" else v >= float(m.floor_strike)
    if m.strike_type in BELOW and m.cap_strike is not None:
        return v < float(m.cap_strike) if m.strike_type == "less" else v <= float(m.cap_strike)
    if m.strike_type == "between" and m.floor_strike is not None and m.cap_strike is not None:
        return float(m.floor_strike) <= v <= float(m.cap_strike)
    return None


def odds_ideas(ev: str, cat: str, ms: list[Market], probs: dict[str, float], ws: Any,
               source: str = "", reading: float | None = None, pairs: bool = True,
               on_our_side: bool = False, log: list[dict[str, Any]] | None = None,
               singles: bool = True, forecast: float | None = None,
               max_against: float | None = None) -> list[Idea]:  # fmt: skip
    """Rule 4: bets that win most of the time, from our own odds for each market.

    * one side of one market (e.g. NO on a bracket: loses only if it lands inside it)
    * ladder pair: YES on the harder level + NO on the easier level (loses only if it
      ends between the two)
    Kept only if: chance of losing <= hedge_max_hole, worst loss <= hedge_max_loss_x
    x the win, and expected profit >= hedge_min_ev_cents a contract after fees."""
    out: list[Idea] = []
    rate, k = ws.fee_rate, ws.sure_contracts
    tag = f" ({source})" if source else ""
    against = ws.hedge_max_market_against if max_against is None else max_against

    def check(idea: Idea, p_lose: float) -> None:
        cost = idea.cost(k, rate) / k
        win, loss = idea.payout_min - cost, cost
        ev_c = (1 - p_lose) * win - p_lose * loss
        idea.p_hole = round(p_lose, 4)
        idea.extra = {"win": round(win, 2), "loss": round(loss, 2), "ev": round(ev_c, 2),
                      "implied_hole": round(1 - sum(lg.price for lg in idea.legs) / 100, 3),
                      "max_against": against}  # fmt: skip
        if idea.extra["implied_hole"] > against:
            fail = f"market {idea.extra['implied_hole']:.0%} sure we lose"
        elif win <= 0:
            fail = "can't win after fees"
        elif loss > ws.hedge_max_loss_x * win:
            fail = f"price too high (loss {loss / max(win, 0.01):.1f}x the win)"
        elif p_lose > ws.hedge_max_hole:
            fail = f"too likely to lose ({p_lose:.0%})"
        elif ev_c < ws.hedge_min_ev_cents:
            fail = f"edge too small ({ev_c:.1f}c)"
        else:
            fail = ""
            out.append(idea)
        if log is not None:
            log.append({"what": " + ".join(f"{lg.side.value.upper()} {lg.label.split(' ', 1)[-1]} @{lg.price}c"
                                           for lg in idea.legs),
                        "fail": fail, "ev": round(ev_c, 2), "p_lose": round(p_lose, 3)})  # fmt: skip

    for m in ms if singles else []:
        p = probs.get(m.ticker)
        if p is None:
            continue
        name = m.yes_sub_title or m.subtitle or m.ticker
        y, n = int(m.yes_ask or 0), no_ask(m)
        if on_our_side:  # singles: only when the reading right now already wins
            now_yes = yes_now(m, reading) if reading is not None else None
            if now_yes is None:
                if log is not None:
                    log.append({"what": f"single on {name}", "fail": "no live reading yet", "ev": None})
                continue
            y, n = (y, 0) if now_yes else (0, n)
        if y:
            check(Idea("4", ev, cat, [Leg(m.ticker, Side.YES, y, label=f"YES {name}")], 100,
                       f"YES: loses only if it does not happen{tag}"), 1 - p)  # fmt: skip
        if n:
            check(Idea("4", ev, cat, [Leg(m.ticker, Side.NO, n, label=f"NO {name}")], 100,
                       f"NO: loses only if it happens{tag}"), p)  # fmt: skip
    for way, lad in (ladder_groups(ms) if pairs else []):
        for (_, lo), (_, hi) in combinations(lad, 2):  # lo has the lower number
            if lo.ticker not in probs or hi.ticker not in probs:
                continue
            # above-ladder: YES above hi + NO above lo; below-ladder: YES below lo + NO below hi
            yes_m, no_m = (hi, lo) if way == "up" else (lo, hi)
            y, n = int(yes_m.yes_ask or 0), no_ask(no_m)
            if not y or not n:
                continue
            p_hole = max(probs[no_m.ticker] - probs[yes_m.ticker], 0.0)
            why = zone_problem(lo, hi, forecast, ws.hedge_pair_gap_f)
            if why:
                if log is not None:
                    log.append({"what": f"YES {yes_m.yes_sub_title or ''} @{y}c + "
                                        f"NO {no_m.yes_sub_title or ''} @{n}c",
                                "fail": why, "ev": None, "p_lose": round(p_hole, 3)})  # fmt: skip
                continue
            check(Idea("4", ev, cat, [Leg(yes_m.ticker, Side.YES, y, label=f"YES {yes_m.yes_sub_title or ''}"),
                                      Leg(no_m.ticker, Side.NO, n, label=f"NO {no_m.yes_sub_title or ''}")],
                       100, f"insured pair: loses only if it ends between the two levels{tag}"), p_hole)  # fmt: skip
    return out



def _phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _strike(m: Market) -> float | None:
    v = m.floor_strike if m.floor_strike is not None else m.cap_strike
    return float(v) if v is not None else None


def zone_problem(lo: Market, hi: Market, forecast: float | None, gap: float) -> str:
    """A ladder pair loses only if the reading ends between its two levels. Skip it if
    our own forecast lands in that zone, or within ``gap`` F of it. "" = fine."""
    a, b = _strike(lo), _strike(hi)
    if forecast is None or a is None or b is None:
        return ""
    a, b = min(a, b), max(a, b)
    if a < forecast <= b:
        return f"forecast {forecast:.1f}F is inside the losing zone"
    dist = min(abs(forecast - a), abs(forecast - b))
    if dist < gap:
        return f"forecast {forecast:.1f}F only {dist:.1f}F from the losing zone"
    return ""


# -- rule 5: Bitcoin swing (real swing vs the swing the market is pricing) ------------
def implied_swing(ms: list[Market], price: float) -> float | None:
    """How big a move (log, whole period) the ladder's prices assume: median over levels
    priced 8-92c of ln(price/level) / z(price)."""
    out: list[float] = []
    for m in ms:
        if m.strike_type not in ABOVE or m.floor_strike is None or not m.yes_ask or not m.yes_bid:
            continue
        q = (float(m.yes_ask) + float(m.yes_bid)) / 200
        if not 0.08 <= q <= 0.92 or abs(q - 0.5) < 0.02:
            continue
        gap = math.log(price / float(m.floor_strike))
        z = statistics.NormalDist().inv_cdf(q)
        if gap * z > 0:
            out.append(gap / z)
    return statistics.median(out) if len(out) >= 2 else None


def swing_ideas(ev: str, ms: list[Market], price: float, real: float, implied: float,
                ws: Any) -> tuple[str, list[Idea]]:  # fmt: skip
    """Rule 5. real/implied = whole-period log moves. Outside pair when Bitcoin really
    moves more than priced, inside pair when less, nothing when about the same."""
    ratio = real / implied
    if ratio >= 1 + ws.hedge_swing_gap:
        structure = "outside"
    elif ratio <= 1 / (1 + ws.hedge_swing_gap):
        structure = "inside"
    else:
        return "no gap", []
    k, rate = ws.sure_contracts, ws.fee_rate
    lad = [m for way, g in ladder_groups(ms) if way == "up" for _, m in g
           if m.strike_type in ABOVE and m.floor_strike is not None]  # fmt: skip
    lad.sort(key=lambda m: float(m.floor_strike or 0))

    def up(level: float) -> float:
        z = math.log(price / level) / real
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))

    out: list[Idea] = []
    for lo, hi in combinations(lad, 2):
        a, b = float(lo.floor_strike or 0), float(hi.floor_strike or 0)
        if not a < price < b or lo.close_time != hi.close_time:
            continue
        p_in = max(up(a) - up(b), 0.0)  # chance it ends between the two levels
        if structure == "outside":  # YES above hi + NO above lo: $1 outside, $0 inside
            y, n = int(hi.yes_ask or 0), no_ask(lo)
            legs = [Leg(hi.ticker, Side.YES, y, label=f"YES {hi.yes_sub_title or ''}"),
                    Leg(lo.ticker, Side.NO, n, label=f"NO {lo.yes_sub_title or ''}")]  # fmt: skip
            pay_in, pay_out = 0, 100
        else:  # YES above lo + NO above hi: $2 inside, $1 outside
            y, n = int(lo.yes_ask or 0), no_ask(hi)
            legs = [Leg(lo.ticker, Side.YES, y, label=f"YES {lo.yes_sub_title or ''}"),
                    Leg(hi.ticker, Side.NO, n, label=f"NO {hi.yes_sub_title or ''}")]  # fmt: skip
            pay_in, pay_out = 200, 100
        if not y or not n:
            continue
        idea = Idea("5", ev, "Crypto", legs, min(pay_in, pay_out),
                    f"BTC {structure} pair: {'wins on a big move' if structure == 'outside' else 'wins if it sits still'}")  # fmt: skip
        idea.p_hole = round(p_in if structure == "outside" else 1 - p_in, 4)
        idea.extra = {"structure": structure, "lo": a, "hi": b, "p_in": p_in,
                      "pay_in": pay_in, "pay_out": pay_out, "ratio": round(ratio, 3)}  # fmt: skip
        if swing_check(idea, k, rate, ws):
            out.append(idea)
    return structure, out


def swing_check(idea: Idea, n: int, rate: float, ws: Any) -> bool:
    """Win, loss and expected profit (cents a contract, after fees) with our odds."""
    x = idea.extra
    cost = idea.cost(n, rate) / n
    p = x["p_in"]
    ev_c = p * x["pay_in"] + (1 - p) * x["pay_out"] - cost
    win = max(x["pay_in"], x["pay_out"]) - cost
    loss = cost - min(x["pay_in"], x["pay_out"])
    x.update({"win": round(win, 2), "loss": round(loss, 2), "ev": round(ev_c, 2)})
    return win > 0 and loss <= ws.hedge_max_loss_x * max(win, 0.01) and ev_c >= ws.hedge_min_ev_cents


# -- the scanner ----------------------------------------------------------------------
def ask_levels(book: dict[str, Any] | None, side: Side) -> list[tuple[int, int]]:
    """Every price you can buy ``side`` at right now, cheapest first: (price, contracts)."""
    if not book:
        return []
    other = _book_levels(book, "no" if side is Side.YES else "yes")
    return sorted((100 - p, q) for p, q in other)


def buy_deeper(idea: Idea, ladders: list[list[tuple[int, int]]], ws: Any, max_n: int = 0,
               max_cents: int = 0) -> int:  # fmt: skip
    """Rule 4: how many to buy when every extra contract must still pass the rules.

    Walks up each leg's prices together (like sliding the amount up in the app). A
    contract is only added while, at the prices it would cost, it still: wins after
    fees, loses at most hedge_max_loss_x x the win, expects >= hedge_min_ev_cents, and
    the market isn't more than hedge_max_market_against sure we lose. Stops there, at
    ``max_n`` contracts or at ``max_cents`` spent (0 = no cap). Fills each leg's
    ``fills``/``limit``/``price`` (average) and returns the contracts bought."""
    rate, p = ws.fee_rate, idea.p_hole or 0.0
    if not ladders or any(not lad for lad in ladders):
        return 0
    pos, left = [0] * len(ladders), [lad[0][1] for lad in ladders]
    fills: list[list[tuple[int, int]]] = [[] for _ in ladders]
    n = 0
    spent = 0.0
    while all(pos[i] < len(ladders[i]) for i in range(len(ladders))):
        prices = [ladders[i][pos[i]][0] for i in range(len(ladders))]
        c = sum(pr + rate * pr * (100 - pr) / 100 for pr in prices)  # one more contract, with fees
        win = idea.payout_min - c
        if (win <= 0 or c > ws.hedge_max_loss_x * win
                or (1 - p) * win - p * c < ws.hedge_min_ev_cents
                or 1 - sum(prices) / 100 > idea.extra.get("max_against",
                                                          ws.hedge_max_market_against)):
            break
        take = min(left)
        if max_n:
            take = min(take, max_n - n)
        if max_cents:
            take = min(take, int((max_cents - spent) // c))
        if take <= 0:
            break
        n += take
        spent += c * take
        for i, pr in enumerate(prices):
            f = fills[i]
            if f and f[-1][0] == pr:
                f[-1] = (pr, f[-1][1] + take)
            else:
                f.append((pr, take))
            left[i] -= take
            if left[i] <= 0:
                pos[i] += 1
                if pos[i] < len(ladders[i]):
                    left[i] = ladders[i][pos[i]][1]
    if n < 1:
        return 0
    for lg, f in zip(idea.legs, fills, strict=True):
        lg.fills, lg.limit = f, max(pr for pr, _ in f)
        lg.price = round(sum(pr * q for pr, q in f) / n)
    while max_cents and n > 0 and idea.cost(n, rate) > max_cents:  # fee rounding: trim to fit
        for lg in idea.legs:
            pr, q = lg.fills[-1]
            lg.fills[-1:] = [(pr, q - 1)] if q > 1 else []
            lg.limit = max(x for x, _ in lg.fills) if lg.fills else 0
        n -= 1
    for lg in idea.legs:
        if n and lg.fills:
            lg.price = round(sum(pr * q for pr, q in lg.fills) / n)
    return n


def _fills(lg: Leg) -> dict[str, Any]:
    return {"fills": lg.fills} if len(lg.fills) > 1 else {}


class HedgeScanner:
    def __init__(self, engine: Any) -> None:
        self.e = engine
        self.open: dict[str, dict[str, Any]] = {}  # position id -> row
        self.closed: set[tuple[str, str]] = set()  # (event, rule) sold early: no re-entry
        self.seen_at: dict[str, datetime] = {}
        self.status: dict[str, Any] = {}
        self._rebuilt = False
        self.readings: dict[str, float] = {}  # hourly event -> live reading used for its odds
        self.forecasts: dict[str, float] = {}  # hourly event -> where we think it ends (mu)
        self.sigmas: dict[str, float] = {}  # hourly event -> how unsure (sigma)
        self.ex_idx: dict[str, int | None] = {}  # ticker -> exchange_index (for real orders)
        self.why: dict[str, str] = {}  # hourly event -> what the odds saw / why it was skipped
        self.look_at: dict[str, tuple[str, datetime]] = {}  # event -> (last logged line, when)
        self._live_ids: set[str] = set()
        # position id -> ticker -> [contracts sold early, cents received after fee]
        self.sold: dict[str, dict[str, list[int]]] = {}
        self._watched: dict[str, int] = {}  # smart exit 'watch': last logged sale value

    def _rebuild(self) -> None:
        self._rebuilt = True
        for r in self.e.datalog.rows("hedge"):
            pid = str(r.get("id"))
            if r.get("kind") == "open":
                self.open[pid] = r
            elif r.get("kind") == "sell":
                got = self.sold.setdefault(pid, {}).setdefault(str(r.get("ticker")), [0, 0])
                got[0] += int(r.get("n") or 0)
                got[1] += int(r.get("payout") or 0)
            elif r.get("kind") in ("settle", "close"):
                self.open.pop(pid, None)
                if r.get("kind") == "close":
                    self.closed.add((str(r.get("event")), str(r.get("rule"))))

    def _holding_event(self, ev: str, rule: str) -> bool:
        if (ev, rule) in self.closed:
            return True
        return any(r.get("event") == ev and r.get("rule") == rule for r in self.open.values())

    async def cycle(self, http: Any) -> None:
        e, ws = self.e, self.e.ws
        now = e.now_fn()
        self.status["checked_at"] = now.isoformat(timespec="seconds")
        if not self._rebuilt:
            self._rebuild()
        await self._settle()
        try:
            await self._take_profit()
        except Exception:  # noqa: BLE001
            logger.exception("hedge: take-profit failed")
        try:
            await self._smart_exit(now)
        except Exception:  # noqa: BLE001
            logger.exception("hedge: smart exit failed")
        try:
            await self._sell_high()
        except Exception:  # noqa: BLE001
            logger.exception("hedge: selling at %sc failed", ws.hedge_sell_at)
        try:
            await self._manage(http, now)
        except Exception:  # noqa: BLE001
            logger.exception("hedge: managing swing bets failed")
        try:
            evs = await e.client.get_all_events(status="open", with_nested_markets="true")
        except Exception as exc:  # noqa: BLE001
            self.status["error"] = f"Kalshi: {exc}"[:200]
            return
        self.status["error"] = None
        ideas: list[Idea] = []
        coins: dict[str, tuple[float, float, dict[str, Any]] | None] = {}
        n_events = n_groups = n_odds = 0
        horizon = now + timedelta(days=ws.hedge_max_days)
        for ev in evs:
            et = str(ev.get("event_ticker") or "")
            raw = [m for m in (ev.get("markets") or []) if isinstance(m, dict)]
            ms: list[Market] = []
            for x in raw:
                try:
                    m = Market.model_validate(x)
                except Exception:  # noqa: BLE001
                    continue
                close = parse_ts(m.close_time)
                if tradable(m, now) and close is not None and close <= horizon:
                    ms.append(m)
                    self.ex_idx[m.ticker] = m.exchange_index
            if len(ms) < 2:
                continue
            n_events += 1
            cat = str(ev.get("category") or guess_category(et))
            if cat.lower() == "crypto" and not ws.hedge_crypto:
                continue
            if ws.hedge_locks:
                if ev.get("mutually_exclusive"):
                    n_groups += 1
                    ideas += bundle_ideas(et, cat, ms, ws.fee_rate, ws.sure_contracts)
                ideas += ladder_ideas(et, cat, ms, ws.fee_rate, ws.sure_contracts)
            coin = coin_of(str(ev.get("series_ticker") or ms[0].series_ticker or et.split("-")[0]), cat)
            if not ws.hedge_insured:
                continue
            probs: dict[str, float] = {}
            source = ""
            info: dict[str, Any] = {}
            if coin:
                if coin not in coins:
                    coins[coin] = await self._coin(http, coin, now)
                if coin in ws.hedge_swing_coins and ws.hedge_swing and coins[coin]:
                    ideas += self._swing(et, ms, coins[coin], now)  # type: ignore[arg-type]
                    continue
                if ws.hedge_crypto_odds and coins[coin]:
                    price, sigma, info = coins[coin]  # type: ignore[misc]
                    probs = coin_probs(ms, price, sigma, now, ws.hedge_vol_mult)
                    source = f"{coin} ${price:,.2f}"
            else:
                self.why.pop(et, None)
                try:
                    probs, source = await self._weather_probs(ev, et, ms, now)
                except Exception as exc:  # noqa: BLE001
                    logger.info("hedge: weather odds for %s failed: %s", et, exc)
                    self.why[et] = f"skipped: weather data failed ({exc})"[:160]
            series = str(ev.get("series_ticker") or ms[0].series_ticker or et.split("-")[0]).upper()
            hourly = series.startswith("KXTEMP")
            if hourly and not probs and et in self.why:
                self._look(et, series, now, self.why[et], [], 0)
            if probs:
                n_odds += 1
                log: list[dict[str, Any]] = []
                pairs_ok = not hourly or self._pairs_ok(series, now)
                found = odds_ideas(et, cat, ms, probs, ws, source, reading=self.readings.get(et),
                                   pairs=pairs_ok, on_our_side=hourly and ws.hedge_single_on_our_side,
                                   log=log, singles=ws.hedge_singles,
                                   forecast=self.forecasts.get(et) if hourly else None,
                                   max_against=ws.hedge_morning_max_market_against
                                   if hourly and self._morning(now) else None)  # fmt: skip
                if hourly:
                    head = self.why.get(et, source) + ("" if pairs_ok else " · pairs off (night or LA)")
                    head += "" if ws.hedge_singles else " · singles off"
                    self._look(et, series, now, head, log, len(found))
                if info:  # log the coin math on every crypto bet so it can be checked later
                    closes = {m.ticker: parse_ts(m.close_time) for m in ms}
                    for idea in found:
                        close = closes.get(idea.legs[0].ticker)
                        mins = (close - now).total_seconds() / 60 if close else None
                        idea.extra.update(info)
                        idea.extra["minutes_left"] = round(mins, 1) if mins is not None else None
                        idea.extra["move_expected_pct"] = (
                            round(100 * info["sigma_min"] * ws.hedge_vol_mult * math.sqrt(mins), 3)
                            if mins else None)  # fmt: skip
                ideas += found
        self.status.update({"events": n_events, "bracket_events": n_groups, "odds_events": n_odds,
                            "ideas": len(ideas)})  # fmt: skip
        # Best locked profit first; one position per event and rule.
        n0 = ws.sure_contracts
        ideas.sort(key=lambda i: -(i.extra.get("ev", 0) if i.rule in ("4", "5")
                                   else i.locked(n0, ws.fee_rate) / n0))  # fmt: skip
        done: set[tuple[str, str]] = set()
        checks = 0
        for idea in ideas:
            key = (idea.event, idea.rule)
            if key in done or self._holding_event(idea.event, idea.rule):
                continue
            if checks >= ws.hedge_max_checks:
                break  # the rest wait for the next sweep (keeps Kalshi calls sane)
            checks += 1
            if await self._try(idea, now):
                done.add(key)

    def _look(self, et: str, series: str, now: datetime, head: str, log: list[dict[str, Any]],
              passed: int) -> None:  # fmt: skip
        """One plain-English line: what the bot saw for this hourly market and why it did
        or didn't bet. Written when it changes, or every 10 minutes."""
        if passed:
            result = f"{passed} bet(s) passed -> checking the live order book"
        elif not log:
            result = "no bet" if not head.startswith("skipped") else ""
        else:
            fails: dict[str, int] = {}
            for x in log:
                key = x["fail"].split(" (")[0] if x["fail"] else "passed"
                fails[key] = fails.get(key, 0) + 1
            scored = [x for x in log if x.get("ev") is not None]
            best = max(scored, key=lambda x: x["ev"]) if scored else None
            result = f"checked {len(log)}: " + ", ".join(f"{v} {k}" for k, v in
                                                       sorted(fails.items(), key=lambda kv: -kv[1]))  # fmt: skip
            if best:
                result += f" · closest: {best['what']}, edge {best['ev']:+.1f}c ({best['fail']})"
        line = f"{head} -> {result}" if result else head
        last = self.look_at.get(et)
        key = line.split(" · closest")[0]
        if last and last[0] == key and (now - last[1]).total_seconds() < 600:
            return
        self.look_at[et] = (key, now)
        self.e.datalog.write("hedge_look", event=et, city=CITY.get(series, series), note=line[:600],
                             passed=passed, checked=len(log))  # fmt: skip

    def _morning(self, now: datetime) -> bool:
        """Hourly pairs' morning (Central): sunrise warm-up, when the trend runs cold."""
        from zoneinfo import ZoneInfo

        ws = self.e.ws
        hour = now.astimezone(ZoneInfo("America/Chicago")).hour
        start, end = ws.hedge_pair_start_hour, ws.hedge_morning_end_hour
        return bool(end) and start <= hour < end

    def _pairs_ok(self, series: str, now: datetime) -> bool:
        """Hourly pairs: daytime only (Central time) and not in skipped cities."""
        from zoneinfo import ZoneInfo

        ws = self.e.ws
        if series in {x.upper() for x in ws.hedge_pair_skip_series}:
            return False
        hour = now.astimezone(ZoneInfo("America/Chicago")).hour
        return ws.hedge_pair_start_hour <= hour < ws.hedge_pair_end_hour

    async def _weather_probs(self, ev: dict[str, Any], et: str, ms: list[Market],
                             now: datetime) -> tuple[dict[str, float], str]:  # fmt: skip
        """Our own odds for weather markets ({} if we have no model for it).

        Hourly temperatures: within 2 hours of the reading, the live reading (Kalshi's
        index, else the member stations) plus the NWS forecast change to that hour;
        further out, the NWS hourly forecast. Daily highs/lows: the bot's forecast
        model (several forecast models + calibration + readings so far today)."""
        from kalshi_bot.weather.brackets import parse_bracket, parse_event_date
        from kalshi_bot.weather.markets import (HOURLY, HOURLY_STATIONS, hourly_sigma,
                                                hourly_target, threshold_prob)  # fmt: skip
        from kalshi_bot.weather.model import build_distribution
        from kalshi_bot.weather.observations import summarize
        from kalshi_bot.weather.stations import Kind, climate_day_window, climate_today

        e = self.e
        series = str(ev.get("series_ticker") or ms[0].series_ticker or et.split("-")[0]).upper()
        if series in HOURLY and not e.ws.hedge_wx_hourly:
            return {}, ""
        if series in HOURLY:
            target = hourly_target(ms[0])
            if target is None:
                self.why[et] = "skipped: couldn't tell the reading time"
                return {}, ""
            lead_h = (target - now).total_seconds() / 3600
            if lead_h <= 0:
                self.why[et] = "skipped: reading time has passed"
                return {}, ""
            grid = await e.nws_grid(HOURLY[series])
            mu = sigma = None
            src = ""
            if lead_h <= 2:
                temps: list[float] = []
                idx = await e.hourly_index(series, now)
                slopes: list[float] = []
                for icao in HOURLY_STATIONS.get(series, []):
                    rd = [r for r in await e.obs_icao(icao, now) if r.kind == "inst"
                          and (now - r.time).total_seconds() <= e.ws.hedge_trend_minutes * 60]  # fmt: skip
                    if rd and idx is None and (now - max(rd, key=lambda r: r.time).time).total_seconds() <= 40 * 60:
                        temps.append(max(rd, key=lambda r: r.time).mid_f)
                    sl = trend_per_hour([(r.time, r.mid_f) for r in rd])
                    if sl is not None:
                        slopes.append(sl)
                if idx is not None:
                    temps = [idx[0]]
                slope = sum(slopes) / len(slopes) if slopes else None
                if temps and slope is None and e.ws.hedge_wx_need_trend:
                    self.why[et] = (f"skipped: now {sum(temps) / len(temps):.1f}F but not enough "
                                    "recent readings to see the trend")  # fmt: skip
                    return {}, ""  # can't see which way it's heading: don't bet
                if temps:
                    now_t = sum(temps) / len(temps)
                    self.readings[et] = now_t
                    if slope is not None:
                        # Where the readings are actually heading (e.g. a front dropping
                        # 4-5F an hour), carried forward to the reading, plus more spread
                        # the faster it's moving.
                        cap = e.ws.hedge_trend_max_per_hour
                        slope = max(-cap, min(cap, slope))
                        warm = ""
                        if self._morning(now):
                            # Sunrise warm-up: a flat pre-dawn stretch makes the line run cold.
                            nws_rate = None
                            if e.ws.hedge_morning_nws and grid is not None:
                                a, b = grid.temp_at(now), grid.temp_at(target)
                                if a is not None and b is not None and lead_h > 0:
                                    nws_rate = (b - a) / lead_h
                            floor = e.ws.hedge_morning_rate_f if slope >= 0 else slope
                            if nws_rate is not None and nws_rate > max(slope, floor):
                                # NWS sees a faster warm-up for this city today: go with it
                                slope = min(cap, nws_rate)
                                warm = f" (NWS warm-up {nws_rate:+.1f}F/hr)"
                            elif slope < floor:
                                slope, warm = floor, " (morning warm-up)"
                        mu = now_t + slope * lead_h
                        sigma = min(hourly_sigma(lead_h), 0.6 + 1.0 * lead_h) + 0.5 * abs(slope) * lead_h
                        src = (f"now {now_t:.1f}F, moving {slope:+.1f}F/hr{warm}, "
                               f"~{mu:.1f}F at the reading")
                    else:
                        change = 0.0
                        if grid is not None:
                            a, b = grid.temp_at(now), grid.temp_at(target)
                            if a is not None and b is not None:
                                change = b - a
                        cap = e.ws.hedge_wx_max_change
                        change = max(-cap, min(cap, e.ws.hedge_wx_change_weight * change))
                        mu = now_t + change
                        sigma = min(hourly_sigma(lead_h), 0.6 + 1.0 * lead_h)
                        src = f"now {now_t:.1f}F, ~{mu:.1f}F at the reading"
            if mu is None and grid is not None:
                mu = grid.temp_at(target)
                sigma = hourly_sigma(lead_h)
                src = f"NWS says {mu:.0f}F at that hour" if mu is not None else ""
            if mu is None or sigma is None:
                self.why[et] = "skipped: no live reading and no forecast"
                return {}, ""
            probs = {m.ticker: p for m in ms if (p := threshold_prob(m, mu, sigma)) is not None}
            self.forecasts[et] = mu
            self.sigmas[et] = sigma
            self.why[et] = src + ("" if lead_h <= 2 else f" (reading {lead_h:.1f} h away)")
            return probs, src
        if not e.ws.hedge_wx_daily:
            return {}, ""
        for st in e.stations:
            if series not in (st.high_series, st.low_series):
                continue
            kind = Kind.HIGH if series == st.high_series else Kind.LOW
            day = parse_event_date(et)
            bundle = await e.forecast(st)
            if day is None or bundle is None:
                return {}, ""
            obs = None
            if day == climate_today(st, now):
                start, end = climate_day_window(st, day)
                obs = summarize(await e.observations(st, now), start, end)
            res = build_distribution(st, kind, day, now, bundle, e.calibration.get(st.code, kind),
                                     e.ws, obs)  # fmt: skip
            if res is None:
                return {}, ""
            probs = {}
            for m in ms:
                br, _ = parse_bracket(m)
                if br is not None:
                    probs[m.ticker] = res.prob(br)
            return probs, f"forecast model ~{res.mean:.1f}F"
        return {}, ""

    async def _coin(self, http: Any, coin: str, now: datetime) -> tuple[float, float, dict[str, Any]] | None:
        """(live price, movement a minute, details). Movement blends the last 2 hours
        (1-minute prices) with the last 24 hours (5-minute prices), so one jumpy
        stretch doesn't make every level look reachable."""
        try:
            m1 = await analyst.fetch_candles(http, coin, 60, 120, now)
            m5 = await analyst.fetch_candles(http, coin, 300, 288, now)
            live = await analyst.fetch_live(http, coin)
        except Exception as exc:  # noqa: BLE001
            logger.info("hedge: %s prices failed: %s", coin, exc)
            return None
        short = vol_per_min([c.c for c in m1])
        five = vol_per_min([c.c for c in m5])
        long_ = five / math.sqrt(5) if five else None
        parts = [x for x in (short, long_) if x]
        if not parts:
            return None
        sig = math.sqrt(sum(x * x for x in parts) / len(parts))
        price = live or (m1[-1].c if m1 else None)
        info = {"coin_price": price, "sigma_min": round(sig, 7),
                "sigma_2h": round(short, 7) if short else None,
                "sigma_24h": round(long_, 7) if long_ else None}  # fmt: skip
        return (price, sig, info) if price else None

    async def _try(self, idea: Idea, now: datetime) -> bool:
        """Re-check every leg on the live book, size it, paper-buy it, log it."""
        ws = self.e.ws
        sizes: list[int] = []
        ladders: list[list[tuple[int, int]]] = []
        for lg in idea.legs:
            try:
                book = await self.e.client.get_orderbook(lg.ticker)
            except Exception:  # noqa: BLE001
                book = None
            q = book_quotes(book, lg.side)
            if not q or not q[0]:
                return self._seen(idea, now, 0, "gone (nobody selling one leg)")
            lg.price, lg.size = int(q[0]), int(q[1])
            sizes.append(lg.size)
            ladders.append(ask_levels(book, lg.side))
        live = self.live
        size = (ws.hedge_live_contracts or ws.sure_contracts) if live else ws.sure_contracts
        cap = round(ws.hedge_dollars * 100)
        top = [lg.price for lg in idea.legs]
        if idea.rule == "4" and ws.hedge_buy_deeper:
            n = buy_deeper(idea, ladders, ws, 0 if cap else size, cap)
            if n < 1:
                return self._seen(idea, now, 0, "gone (live book worse)")
        else:
            n = min([size, *sizes]) if not cap else min(sizes)
            while cap and n > 0 and idea.cost(n, ws.fee_rate) > cap:
                n -= 1
        idea.extra["wanted"] = f"${cap / 100:.2f}" if cap else size
        idea.extra["top"] = top
        if n < 1:
            return self._seen(idea, now, 0, "too small")
        if live:
            why_not = await self._live_blocked(idea, n, now)
            if why_not:
                return self._seen(idea, now, n, f"live: {why_not}")
        if idea.rule == "5":
            if not swing_check(idea, n, ws.fee_rate, ws):
                return self._seen(idea, now, n, "gone (live book worse)")
            x = idea.extra
            profit_note = (f"{x['structure']} pair: wins ${x['win'] * n / 100:.2f}, worst case "
                           f"-${x['loss'] * n / 100:.2f}, expected {x['ev']:+.1f}c a contract")  # fmt: skip
        elif idea.rule == "4":
            cost = idea.cost(n, ws.fee_rate) / n
            win = idea.payout_min - cost
            p = idea.p_hole or 0.0
            ev_c = (1 - p) * win - p * cost
            if win <= 0 or cost > ws.hedge_max_loss_x * win or ev_c < ws.hedge_min_ev_cents:
                return self._seen(idea, now, n, "gone (live book worse)")
            idea.extra.update({"win": win, "loss": cost, "ev": round(ev_c, 2)})
            profit_note = f"wins ${win * n / 100:.2f} unless it lands in the hole ({p:.0%}), then loses ${cost * n / 100:.2f}"
        else:
            locked = idea.locked(n, ws.fee_rate)
            if locked <= 0:
                return self._seen(idea, now, n, "gone (live book worse)")
            profit_note = f"locked profit ${locked / 100:.2f}"
        pid = f"{idea.event}|{idea.rule}|{now.isoformat(timespec='seconds')}"
        if live:
            n = await self._live_open(idea, n, pid, now)
            if n < 1:
                return self._seen(idea, now, 0, "live: orders didn't fill")
        self._seen(idea, now, n, "taken")
        row = {"id": pid, "kind": "open", "rule": idea.rule, "event": idea.event,
               "mode": "live" if live else "paper",
               "close": idea.extra.get("close"),
               "category": idea.category, "n": n, "wanted": idea.extra.get("wanted"),
               "note": idea.note, "profit_note": profit_note,
               "cost_cents": idea.cost(n, ws.fee_rate), "payout_min": idea.payout_min * n,
               "p_hole": idea.p_hole, **self._math(idea),
               "swing": json.dumps({k: idea.extra[k] for k in ("structure", "lo", "hi", "pay_in", "pay_out")})
               if idea.rule == "5" else None, "legs": json.dumps([{"ticker": lg.ticker, "side": lg.side.value,
                                                            "price": lg.price, "label": lg.label,
                                                            **_fills(lg)}
                                                           for lg in idea.legs])}  # fmt: skip
        self.e.datalog.write("hedge", **row)
        self.open[pid] = row
        logger.warning("HEDGE rule %s %s x%d: %s", idea.rule, idea.event, n, profit_note)
        return True

    # -- live trading (real orders) ---------------------------------------------------
    @property
    def live(self) -> bool:
        """Real orders only with --live, KALSHI_DRY_RUN=false AND hedge_live=true."""
        return self.e.mode == "live" and bool(self.e.ws.hedge_live)

    def _live_rows(self) -> list[dict[str, Any]]:
        return [r for r in self.e.datalog.rows("hedge") if r.get("mode") == "live"
                or str(r.get("id")) in self._live_ids]  # fmt: skip

    def live_lost_today(self, now: datetime) -> int:
        """Cents lost (positive) on finished live bets today (UTC day)."""
        day = now.date().isoformat()
        pnl = sum(int(r.get("pnl") or 0) for r in self._live_rows()
                  if r.get("kind") in ("settle", "close") and str(r.get("t", "")).startswith(day))  # fmt: skip
        return max(-pnl, 0)

    def live_open_cents(self) -> int:
        return sum(int(r.get("cost_cents") or 0) for r in self.open.values() if r.get("mode") == "live")

    async def _held(self, ticker: str, side: Side) -> int | None:
        """Contracts of ``side`` Kalshi says we really hold (None = couldn't check)."""
        try:
            pos = await self.e.client.get_positions(ticker=ticker)
        except Exception as exc:  # noqa: BLE001
            logger.warning("hedge live: positions lookup failed for %s: %s", ticker, exc)
            return None
        net = sum(p.position for p in pos if p.ticker == ticker)
        return max(net, 0) if side is Side.YES else max(-net, 0)

    async def _live_blocked(self, idea: Idea, n: int, now: datetime) -> str | None:
        ws = self.e.ws
        limit = ws.hedge_live_daily_loss_cents
        if limit and self.live_lost_today(now) >= limit:
            self.status["error"] = "Live daily loss limit reached: no new bets until tomorrow."
            return "daily loss limit reached"
        cap = ws.hedge_live_max_open_cents
        if cap and self.live_open_cents() + idea.cost(n, ws.fee_rate) > cap:
            return "too much money already in open bets"
        for lg in idea.legs:  # never double up (e.g. after a restart)
            for side in (Side.YES, Side.NO):
                held = await self._held(lg.ticker, side)
                if held is None:
                    return "couldn't check Kalshi positions"
                if held:
                    return f"already holding {lg.ticker} on Kalshi"
        return None

    async def _order(self, ticker: str, side: Side, action: Action, n: int,
                     price: int) -> tuple[int, int]:  # fmt: skip
        """One immediate-or-cancel limit order. Returns (filled, price a contract)."""
        o = OrderRequest(ticker=ticker, action=action, side=side, count=n, type=OrderType.LIMIT,
                         yes_price=price if side is Side.YES else None,
                         no_price=price if side is Side.NO else None,
                         time_in_force=TimeInForce.IMMEDIATE_OR_CANCEL,
                         exchange_index=self.ex_idx.get(ticker))  # fmt: skip
        try:
            resp = await self.e.client.create_order(o)
        except Exception as exc:  # noqa: BLE001
            logger.error("hedge live: %s %s %s x%d @%dc failed: %s", action.value, side.value,
                         ticker, n, price, exc)  # fmt: skip
            self.e.datalog.write("hedge_order", ticker=ticker, side=side.value,
                                 action=action.value, n=n, price=price, filled=0,
                                 error=str(exc)[:200])  # fmt: skip
            return 0, price
        filled = int(resp.fill_count or 0)
        got = int(resp.outcome_fill_price or price)
        self.e.datalog.write("hedge_order", ticker=ticker, side=side.value, action=action.value,
                             n=n, price=price, filled=filled, fill_price=got,
                             order_id=resp.order_id)  # fmt: skip
        return filled, got

    async def _live_sell(self, ticker: str, side: Side, n: int) -> tuple[int, int]:
        """Sell ``n`` at the live bid (up to 3 tries, 1c lower each time). Returns
        (sold, total cents received before fees)."""
        sold = proceeds = 0
        for attempt in range(3):
            left = n - sold
            if left <= 0:
                break
            try:
                q = book_quotes(await self.e.client.get_orderbook(ticker), side)
            except Exception:  # noqa: BLE001
                q = None
            bid = int(q[2]) if q and q[2] else 0
            if not bid:
                break
            got_n, got = await self._order(ticker, side, Action.SELL, left, max(1, bid - attempt))
            sold += got_n
            proceeds += got_n * got
        return sold, proceeds

    async def _live_open(self, idea: Idea, n: int, pid: str, now: datetime) -> int:
        """Buy every leg for real at the price just checked (never higher). If the legs
        fill unevenly, sell the extra right away so we only keep matched pairs.
        Returns how many full sets we hold (0 = nothing kept)."""
        ws = self.e.ws
        fills: list[tuple[Leg, int, int]] = []
        want = n
        for lg in idea.legs:
            limit = lg.limit or lg.price  # highest price it was checked at, never above
            filled, got = await self._order(lg.ticker, lg.side, Action.BUY, want, limit)
            fills.append((lg, filled, got))
            if not filled:
                break  # a leg missed: don't buy the rest (what we have is unwound below)
            want = min(want, filled)  # next legs only need to match what we already got
        keep = min(f for _, f, _ in fills) if len(fills) == len(idea.legs) else 0
        # Confirm with Kalshi what we really hold.
        for i, (lg, filled, got) in enumerate(fills):
            held = await self._held(lg.ticker, lg.side)
            waits = 0
            while held is not None and held != filled and waits < 3:
                await asyncio.sleep(ws.ai_sell_check_delay)  # Kalshi can lag a second
                held = await self._held(lg.ticker, lg.side)
                waits += 1
            if held is not None and held != filled:
                msg = f"{lg.ticker}: order said {filled} filled, Kalshi shows {held}"
                logger.error("hedge live check: %s", msg)
                self.e.datalog.write("order_error", ticker=lg.ticker, reason=msg)
                fills[i] = (lg, held, got)
        if len(fills) == len(idea.legs):
            keep = min(f for _, f, _ in fills)
        # Unwind anything beyond the matched sets, and record what it cost.
        for lg, filled, got in fills:
            extra = filled - keep
            if extra <= 0:
                continue
            sold, proceeds = await self._live_sell(lg.ticker, lg.side, extra)
            fee_in = fee_cents(got, extra, ws.fee_rate)
            fee_out = fee_cents(proceeds // sold, sold, ws.fee_rate) if sold else 0
            uid = f"{pid}|unwind|{lg.ticker}"
            self._live_ids.add(uid)
            self.e.datalog.write("hedge", id=uid, kind="open", mode="live", rule=idea.rule,
                                 event=idea.event, category=idea.category, n=extra,
                                 note="half-filled hedge: extra leg sold right away",
                                 cost_cents=got * extra + fee_in, payout_min=0,
                                 legs=json.dumps([{"ticker": lg.ticker, "side": lg.side.value,
                                                   "price": got, "label": lg.label}]))  # fmt: skip
            self.e.datalog.write("hedge", id=uid, kind="close", mode="live", rule=idea.rule,
                                 event=idea.event, category=idea.category, n=extra,
                                 payout=proceeds - fee_out,
                                 pnl=proceeds - fee_out - (got * extra + fee_in),
                                 note=f"unwound: sold {sold} of {extra}"
                                 + ("" if sold == extra else " (rest rides to settlement)"))  # fmt: skip
            if sold < extra:
                self.e.datalog.write("order_error", ticker=lg.ticker,
                                     reason=f"unwind sold only {sold} of {extra}")  # fmt: skip
        for lg, _, got in fills:
            lg.price, lg.fills = got, []  # record what we really paid
        return keep

    def _seen(self, idea: Idea, now: datetime, n: int, outcome: str) -> bool:
        key = f"{idea.event}|{idea.rule}|{outcome}"
        last = self.seen_at.get(key)
        if last is None or (now - last).total_seconds() >= 600:
            self.seen_at[key] = now
            self.e.datalog.write(
                "hedge_seen", rule=idea.rule, event=idea.event, category=idea.category,
                legs=len(idea.legs), prices=" + ".join(f"{lg.side.value.upper()} {lg.price}c" for lg in idea.legs),
                size=n, edge_cents=self._edge(idea, n),
                p_hole=idea.p_hole, outcome=outcome, **self._math(idea),
            )  # fmt: skip
        return outcome == "taken"

    @staticmethod
    def _math(idea: Idea) -> dict[str, Any]:
        keys = ("coin_price", "sigma_min", "sigma_2h", "sigma_24h", "minutes_left",
                "move_expected_pct", "implied_hole", "structure", "real_pct", "implied_pct",
                "ratio")  # fmt: skip
        return {k: idea.extra[k] for k in keys if idea.extra.get(k) is not None}

    def _edge(self, idea: Idea, n: int) -> float | None:
        """Profit a contract after fees (locked for rules 1-2, expected for rules 4-5)."""
        if idea.rule in ("4", "5"):
            return idea.extra.get("ev")
        k = n or self.e.ws.sure_contracts
        return round(idea.locked(k, self.e.ws.fee_rate) / k, 2)

    def _swing(self, et: str, ms: list[Market], coin: tuple[float, float, dict[str, Any]],
               now: datetime) -> list[Idea]:  # fmt: skip
        """Rule 5 for one Bitcoin ladder event (logs what it saw every time)."""
        ws = self.e.ws
        price, sigma, info = coin
        close = min((c for m in ms if (c := parse_ts(m.close_time))), default=None)
        mins = (close - now).total_seconds() / 60 if close else 0.0
        implied = implied_swing(ms, price)
        real = sigma * math.sqrt(max(mins, 0.5))
        base = {"coin_price": price, "minutes_left": round(mins, 1),
                "real_pct": round(100 * real, 3),
                "implied_pct": round(100 * implied, 3) if implied else None,
                "ratio": round(real / implied, 3) if implied else None,
                "sigma_2h": info.get("sigma_2h"), "sigma_24h": info.get("sigma_24h")}  # fmt: skip
        if mins < ws.hedge_swing_min_minutes:
            return []  # never enter late: little time left to move
        if implied is None:
            self._swing_seen(et, now, base, "skip: ladder too thin to read")
            return []
        structure, ideas = swing_ideas(et, ms, price, real, implied, ws)
        for i in ideas:
            i.extra.update(base)
            i.extra["close"] = close.isoformat() if close else None
        self._swing_seen(et, now, {**base, "structure": structure},
                         "skip: no gap" if structure == "no gap"
                         else f"{structure}: {len(ideas)} pairs pass" if ideas
                         else f"{structure}: no pair passes the limits")  # fmt: skip
        return ideas

    def _swing_seen(self, et: str, now: datetime, info: dict[str, Any], outcome: str) -> None:
        key = f"{et}|5|look"
        last = self.seen_at.get(key)
        if last is not None and (now - last).total_seconds() < 600:
            return
        self.seen_at[key] = now
        self.e.datalog.write("hedge_seen", rule="5", event=et, category="Crypto", legs=0,
                             prices="", size=0, edge_cents=None, p_hole=None,
                             outcome=outcome, **{k: v for k, v in info.items() if v is not None})  # fmt: skip

    async def _manage(self, http: Any, now: datetime) -> None:
        """Open Bitcoin swing bets: take profit near the best payout; get out late if
        it's sitting in the losing zone."""
        ws = self.e.ws
        mine = [(pid, r) for pid, r in self.open.items() if r.get("rule") == "5" and r.get("swing")]
        if not mine:
            return
        coin = await self._coin(http, "BTC", now)
        price = coin[0] if coin else None
        for pid, r in mine:
            sw = json.loads(str(r["swing"]))
            legs = json.loads(str(r.get("legs") or "[]"))
            n = int(r["n"])
            bids: list[int] = []
            for lg in legs:
                try:
                    q = book_quotes(await self.e.client.get_orderbook(lg["ticker"]), Side(lg["side"]))
                except Exception:  # noqa: BLE001
                    q = None
                bids.append(int(q[2]) if q and q[2] else 0)
            best = max(sw["pay_in"], sw["pay_out"])
            close = parse_ts(str(r.get("close") or ""))
            mins = (close - now).total_seconds() / 60 if close else None
            why = None
            if sum(bids) >= ws.hedge_swing_take * best:
                why = f"take profit: both legs worth {sum(bids)}c of a possible {best}c"
            elif mins is not None and mins <= ws.hedge_swing_exit_minutes and price is not None:
                inside = sw["lo"] < price < sw["hi"]
                losing = inside if sw["structure"] == "outside" else not inside
                if losing:
                    why = f"{mins:.0f} min left and BTC ${price:,.0f} is in the losing zone: get out"
            if why is None:
                continue
            if r.get("mode") == "live":
                proceeds = 0
                for lg in legs:
                    sold, got = await self._live_sell(lg["ticker"], Side(lg["side"]), n)
                    proceeds += got - (fee_cents(got // sold, sold, ws.fee_rate) if sold else 0)
                    if sold < n:
                        self.e.datalog.write("order_error", ticker=lg["ticker"],
                                             reason=f"early sale sold only {sold} of {n}")  # fmt: skip
            else:
                proceeds = sum(b * n - (fee_cents(b, n, ws.fee_rate) if b else 0) for b in bids)
            pnl = proceeds - int(r["cost_cents"])
            self.e.datalog.write("hedge", id=pid, kind="close", mode=r.get("mode"), rule="5", event=r.get("event"),
                                 category=r.get("category"), n=n, payout=proceeds, pnl=pnl,
                                 note=why, coin_price=price)  # fmt: skip
            self.open.pop(pid, None)
            self.closed.add((str(r.get("event")), "5"))
            logger.warning("HEDGE CLOSE %s -> %+dc (%s)", pid, pnl, why)

    async def _smart_exit(self, now: datetime) -> None:
        """Hourly pairs we hold: every cycle, re-forecast with the latest reading and
        trend, blend that with what the market's prices say, and compare what the bet
        is worth if we hold it with what we'd get selling now. Sell only if selling is
        worth more (by hedge_exit_margin_cents). 'watch' logs the decision, no orders."""
        from kalshi_bot.weather.markets import HOURLY

        ws = self.e.ws
        if ws.hedge_exit not in ("watch", "on"):
            return
        for pid, row in list(self.open.items()):
            et = str(row.get("event") or "")
            legs = json.loads(str(row.get("legs") or "[]"))
            if row.get("rule") != "4" or len(legs) != 2 or et.split("-")[0].upper() not in HOURLY:
                continue
            n = int(row.get("n") or 0)
            if n < 1 or any(v[0] for v in self.sold.get(pid, {}).values()):
                continue  # partly sold already
            try:
                ms = [await self.e.client.get_market(str(lg["ticker"])) for lg in legs]
            except Exception:  # noqa: BLE001
                continue
            if any(str(m.status or "").lower() not in ("open", "active", "") for m in ms):
                continue  # closed: nothing left to decide
            await self._weather_probs({"series_ticker": et.split("-")[0]}, et, ms, now)
            mu, sigma = self.forecasts.get(et), self.sigmas.get(et)
            strikes = [m.floor_strike for m in ms]
            if mu is None or not sigma or None in strikes:
                continue
            lo, hi = min(strikes), max(strikes)  # type: ignore[type-var]
            ours = max(0.0, _phi((hi - mu) / sigma) - _phi((lo - mu) / sigma))
            bids = []
            for lg in legs:
                try:
                    book = await self.e.client.get_orderbook(str(lg["ticker"]))
                    q = book_quotes(book, Side(lg["side"]))
                except Exception:  # noqa: BLE001
                    q = None
                bids.append((int(q[2]), int(q[3])) if q and q[2] else (0, 0))
            market = max(0.0, 1 - (sum(b for b, _ in bids) + 2) / 100)  # ~mid, 1c spread a leg
            w = ws.hedge_exit_model_weight
            p_lose = w * ours + (1 - w) * market
            hold = (1 - p_lose) * 100 * n
            sell = sum(b * n - fee_cents(b, n, ws.fee_rate) for b, _ in bids if b > 0)
            cost = int(row.get("cost_cents") or 0)
            if sell <= hold + ws.hedge_exit_margin_cents * n:
                continue
            note = (f"smart exit: forecast ~{mu:.1f}F, loses if {lo + 0.01:.0f}-{hi + 0.01:.0f}F: "
                    f"we say {ours:.0%}, market {market:.0%} -> worth ${hold / 100:.2f} held, "
                    f"${sell / 100:.2f} sold now ({(sell - cost) / 100:+.2f} vs cost)")  # fmt: skip
            if ws.hedge_exit == "watch":
                if self._watched.get(pid) != round(sell / 100):
                    self._watched[pid] = round(sell / 100)
                    self.e.datalog.write("hedge", id=pid, kind="exit_watch", event=et, n=n,
                                         payout=sell, note="would sell now · " + note)  # fmt: skip
                continue
            for lg, (bid, _) in zip(legs, bids, strict=True):
                if bid < 1:
                    continue
                t, side = str(lg["ticker"]), Side(lg["side"])
                if row.get("mode") == "live":
                    k, price = await self._order(t, side, Action.SELL, n, bid)
                else:
                    k, price = n, bid
                if k < 1:
                    continue
                net = k * price - fee_cents(price, k, ws.fee_rate)
                got = self.sold.setdefault(pid, {}).setdefault(t, [0, 0])
                got[0] += k
                got[1] += net
                self.e.datalog.write("hedge", id=pid, kind="sell", mode=row.get("mode"),
                                     rule=row.get("rule"), event=et, ticker=t, side=side.value,
                                     n=k, price=price, payout=net, note=note)  # fmt: skip
                logger.warning("HEDGE SMART EXIT %s %s x%d @%dc", pid, t, k, price)

    async def _take_profit(self) -> None:
        """Rule-4 bets: once selling what we hold right now (at the bids, after fees)
        locks in hedge_take_profit of the most the bet could make, sell it all instead
        of riding to settlement and risking a late flip. Legs nobody bids for stay."""
        ws = self.e.ws
        if not ws.hedge_take_profit:
            return
        for pid, row in list(self.open.items()):
            if row.get("rule") != "4":
                continue
            n, cost = int(row.get("n") or 0), int(row.get("cost_cents") or 0)
            most = int(row.get("payout_min") or 0) - cost
            if n < 1 or most <= 0:
                continue
            sold = self.sold.setdefault(pid, {})
            value, plan = 0, []
            for lg in json.loads(str(row.get("legs") or "[]")):
                t, side = str(lg["ticker"]), Side(lg["side"])
                got = sold.setdefault(t, [0, 0])
                value += got[1]
                left = n - got[0]
                if left <= 0:
                    continue
                try:
                    q = book_quotes(await self.e.client.get_orderbook(t), side)
                except Exception:  # noqa: BLE001
                    q = None
                bid, bid_n = (int(q[2]), int(q[3])) if q and q[2] else (0, 0)
                if bid < 1:
                    continue
                k = min(left, bid_n) if bid_n else left
                value += k * bid - fee_cents(bid, k, ws.fee_rate)
                plan.append((lg, t, side, left, bid, bid_n))
            if not plan or value - cost < ws.hedge_take_profit * most:
                continue
            for lg, t, side, left, bid, bid_n in plan:
                got = sold[t]
                if row.get("mode") == "live":  # never below the bid we saw
                    k, price = await self._order(t, side, Action.SELL, left, bid)
                else:  # paper: only what's bid for at that price
                    k, price = (min(left, bid_n) if bid_n else left), bid
                if k < 1:
                    continue
                net = k * price - fee_cents(price, k, ws.fee_rate)
                got[0] += k
                got[1] += net
                self.e.datalog.write("hedge", id=pid, kind="sell", mode=row.get("mode"),
                                     rule=row.get("rule"), event=row.get("event"), ticker=t,
                                     side=side.value, n=k, price=price, payout=net,
                                     note=f"take profit: sold {k} {side.value.upper()} "
                                          f"{lg.get('label', t)} at {price}c (locks "
                                          f"{(value - cost) / 100:+.2f} of "
                                          f"{most / 100:+.2f})")  # fmt: skip
                logger.warning("HEDGE TAKE PROFIT %s %s x%d @%dc", pid, t, k, price)

    async def _sell_high(self) -> None:
        """Any leg we hold that can be sold at hedge_sell_at (99c) or more: sell it now
        rather than wait an hour for settlement and risk a late flip. The other legs
        stay and settle as normal."""
        ws = self.e.ws
        if not ws.hedge_sell_at:
            return
        for pid, row in list(self.open.items()):
            if row.get("rule") == "5" and row.get("swing"):
                continue  # Bitcoin swing bets have their own exits
            n = int(row.get("n") or 0)
            for lg in json.loads(str(row.get("legs") or "[]")):
                t, side = str(lg["ticker"]), Side(lg["side"])
                got = self.sold.setdefault(pid, {}).setdefault(t, [0, 0])
                left = n - got[0]
                if left <= 0:
                    continue
                try:
                    q = book_quotes(await self.e.client.get_orderbook(t), side)
                except Exception:  # noqa: BLE001
                    continue
                bid, bid_n = (int(q[2]), int(q[3])) if q and q[2] else (0, 0)
                if bid < ws.hedge_sell_at:
                    continue
                if row.get("mode") == "live":  # never below hedge_sell_at
                    sold, price = await self._order(t, side, Action.SELL, left, ws.hedge_sell_at)
                else:  # paper: only what's bid for at that price
                    sold, price = min(left, bid_n), bid
                if sold < 1:
                    continue
                net = sold * price - fee_cents(price, sold, ws.fee_rate)
                got[0] += sold
                got[1] += net
                self.e.datalog.write("hedge", id=pid, kind="sell", mode=row.get("mode"),
                                     rule=row.get("rule"), event=row.get("event"), ticker=t,
                                     side=side.value, n=sold, price=price, payout=net,
                                     note=f"sold {sold} {side.value.upper()} {lg.get('label', t)} "
                                          f"at {price}c, not waiting to settle")  # fmt: skip
                logger.warning("HEDGE SELL %s %s x%d @%dc", pid, t, sold, price)

    async def _settle(self) -> None:
        for pid, row in list(self.open.items()):
            legs = json.loads(str(row.get("legs") or "[]"))
            sold = self.sold.get(pid, {})
            pay, done = 0, True
            for lg in legs:
                s_n, s_cents = sold.get(str(lg["ticker"]), [0, 0])
                if s_n >= int(row["n"]):  # all sold already: nothing to wait for
                    pay += s_cents
                    continue
                try:
                    m = await self.e.client.get_market(lg["ticker"])
                except Exception:  # noqa: BLE001
                    done = False
                    break
                if m.result not in ("yes", "no"):
                    done = False
                    break
                pay += s_cents + (100 * (int(row["n"]) - s_n) if m.result == lg["side"] else 0)
            if not done:
                continue
            pnl = pay - int(row["cost_cents"])
            early = "; ".join(f"sold {v[0]} early" for v in sold.values() if v[0]) or None
            self.e.datalog.write("hedge", id=pid, kind="settle", mode=row.get("mode"), rule=row.get("rule"),
                                 event=row.get("event"), category=row.get("category"),
                                 n=row.get("n"), payout=pay, pnl=pnl,
                                 note=early)  # fmt: skip
            self.open.pop(pid, None)
            self.sold.pop(pid, None)
            logger.warning("HEDGE SETTLE %s -> %+dc", pid, pnl)


CITY = {"KXTEMPNYCHS": "NYC", "KXTEMPCHIHS": "Chicago", "KXTEMPMIAH": "Miami",
        "KXTEMPLAXHS": "LA"}  # fmt: skip


def bets(rows: list[dict[str, Any]], today: str = "") -> list[dict[str, Any]]:
    """One line per bet (open joined with how it ended), newest first, for the dashboard."""
    ends = {str(r.get("id")): r for r in rows if r.get("kind") in ("settle", "close")}
    sells: dict[str, list[str]] = {}
    for r in rows:
        if r.get("kind") == "sell":
            sells.setdefault(str(r.get("id")), []).append(f"sold {r.get('n')} @{r.get('price')}¢")
    out = []
    for r in rows:
        if r.get("kind") != "open":
            continue
        legs = json.loads(str(r.get("legs") or "[]"))
        end = ends.get(str(r.get("id")))
        series = str(r.get("event") or "").split("-")[0]
        out.append({"t": r.get("t"), "event": r.get("event"), "city": CITY.get(series, series),
                    "mode": r.get("mode") or "paper",
                    "shape": "pair" if len(legs) == 2 else "single", "n": r.get("n"),
                    "cost_cents": r.get("cost_cents"), "why": r.get("note"),
                    "wanted": r.get("wanted"), "sold": sells.get(str(r.get("id"))),
                    "legs": [f"{lg['side'].upper()} {lg.get('label', '').split(' ', 1)[-1]} @{lg['price']}¢"
                             + (f" avg ({lg['fills'][0][0]}-{lg['fills'][-1][0]}¢)" if lg.get("fills") else "")
                             for lg in legs],
                    "pnl": end.get("pnl") if end else None,
                    "how": (end.get("kind") if end else None), "end_t": end.get("t") if end else None,
                    "today": str(end.get("t", "")).startswith(today) if end and today else False})  # fmt: skip
    return sorted(out, key=lambda b: str(b["t"]), reverse=True)


def scoreboard(rows: list[dict[str, Any]]) -> dict[str, Any]:
    opens = {str(r.get("id")): r for r in rows if r.get("kind") == "open"}
    settles = [r for r in rows if r.get("kind") in ("settle", "close")]
    by: dict[str, dict[str, Any]] = {}
    for r in settles:
        b = by.setdefault(str(r.get("rule")), {"settled": 0, "wins": 0, "pnl_cents": 0})
        b["settled"] += 1
        b["wins"] += int(int(r.get("pnl") or 0) > 0)
        b["pnl_cents"] += int(r.get("pnl") or 0)
    done = {str(r.get("id")) for r in settles}
    open_ = [r for i, r in opens.items() if i not in done]
    return {"positions": len(opens), "open": len(open_), "settled": len(settles),
            "wins": sum(1 for r in settles if int(r.get("pnl") or 0) > 0),
            "pnl_cents": sum(int(r.get("pnl") or 0) for r in settles),
            "invested_open_cents": sum(int(r.get("cost_cents") or 0) for r in open_),
            "by_rule": by, "by_shape": _by_shape(opens, settles)}  # fmt: skip


def _by_shape(opens: dict[str, dict[str, Any]], settles: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, dict[str, Any]] = {}
    for r in settles:
        o = opens.get(str(r.get("id")))
        if o is None:
            continue
        shape = "pair" if len(json.loads(str(o.get("legs") or "[]"))) == 2 else "single"
        b = out.setdefault(shape, {"settled": 0, "wins": 0, "pnl_cents": 0})
        b["settled"] += 1
        b["wins"] += int(int(r.get("pnl") or 0) > 0)
        b["pnl_cents"] += int(r.get("pnl") or 0)
    return out
