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
Rule 4 - insured pair (crypto only, wins often, rare capped loss). Using the
  live coin price and how much it has been moving, work out the fair chance of
  each level. Buy YES "above the high level" + NO "above the low level" (wins
  unless the price ends between the two: the "hole"), or NO on one range
  bracket. Only when: chance of the hole <= ``hedge_max_hole``, worst loss <=
  ``hedge_max_loss_x`` x the win, and expected profit after fees >=
  ``hedge_min_ev_cents`` a contract.

Screening uses Kalshi's market summary; every trade is re-checked on the live
order book (price AND how many contracts are actually there) before the paper
buy. Each leg is a separate taker order with its own fee. Rows: "hedge_seen"
(every opportunity, taken or not), "hedge" (positions: open / settle).
"""

from __future__ import annotations

import json
import logging
import math
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from typing import Any

from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.weather import analyst
from kalshi_bot.weather.fees import fee_cents
from kalshi_bot.weather.fifteen import book_quotes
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
        return sum(lg.price * n + fee_cents(lg.price, n, rate) for lg in self.legs)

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


NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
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
            value = float(nums[0].replace(",", ""))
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


def insured_ideas(ev: str, ms: list[Market], price: float, sigma: float, now: datetime,
                  ws: Any) -> list[Idea]:  # fmt: skip
    """Rule 4 candidates (before the live-book check)."""
    out: list[Idea] = []
    rate = ws.fee_rate

    def mins(m: Market) -> float:
        close = parse_ts(m.close_time)
        return (close - now).total_seconds() / 60 if close else 0.0

    k = ws.sure_contracts

    def check(idea: Idea, p_hole: float) -> None:
        cost = idea.cost(k, rate) / k
        win, loss = idea.payout_min - cost, cost
        ev_c = (1 - p_hole) * win - p_hole * loss
        idea.p_hole = round(p_hole, 4)
        idea.extra = {"win": win, "loss": loss, "ev": round(ev_c, 2),
                      "implied_hole": round(1 - sum(lg.price for lg in idea.legs) / 100, 3)}  # fmt: skip
        if (win > 0 and p_hole <= ws.hedge_max_hole and loss <= ws.hedge_max_loss_x * win
                and ev_c >= ws.hedge_min_ev_cents):  # fmt: skip
            out.append(idea)

    vm = ws.hedge_vol_mult
    above = [m for way, lad in ladder_groups(ms) if way == "up" for _, m in lad
             if m.strike_type in ABOVE and m.floor_strike]  # fmt: skip
    above.sort(key=lambda m: m.floor_strike or 0)
    for lo, hi in combinations(above, 2):
        if lo.close_time != hi.close_time:
            continue  # YES above hi + NO above lo: loses only if lo < end <= hi
        y, n = int(hi.yes_ask or 0), no_ask(lo)
        t = mins(hi)
        if not y or not n or t <= 0:
            continue
        p_hole = p_above(price, float(lo.floor_strike or 0), sigma * vm, t) - \
            p_above(price, float(hi.floor_strike or 0), sigma * vm, t)  # fmt: skip
        check(Idea("4", ev, "Crypto", [Leg(hi.ticker, Side.YES, y, label=f"YES {hi.yes_sub_title or ''}"),
                                       Leg(lo.ticker, Side.NO, n, label=f"NO {lo.yes_sub_title or ''}")],
                   100, "insured pair: loses only if it ends between the two levels"), max(p_hole, 0.0))  # fmt: skip
    for m in ms:  # NO on one range bracket: loses only if it ends inside it
        if m.strike_type != "between" or m.floor_strike is None or m.cap_strike is None:
            continue
        n, t = no_ask(m), mins(m)
        if not n or t <= 0:
            continue
        p_in = p_above(price, float(m.floor_strike), sigma * vm, t) - \
            p_above(price, float(m.cap_strike), sigma * vm, t)  # fmt: skip
        check(Idea("4", ev, "Crypto", [Leg(m.ticker, Side.NO, n, label=f"NO {m.yes_sub_title or ''}")],
                   100, "NO on a range: loses only if it ends inside it"), max(p_in, 0.0))  # fmt: skip
    return out


# -- the scanner ----------------------------------------------------------------------
class HedgeScanner:
    def __init__(self, engine: Any) -> None:
        self.e = engine
        self.open: dict[str, dict[str, Any]] = {}  # position id -> row
        self.seen_at: dict[str, datetime] = {}
        self.status: dict[str, Any] = {}
        self._rebuilt = False

    def _rebuild(self) -> None:
        self._rebuilt = True
        for r in self.e.datalog.rows("hedge"):
            pid = str(r.get("id"))
            if r.get("kind") == "open":
                self.open[pid] = r
            elif r.get("kind") == "settle":
                self.open.pop(pid, None)

    def _holding_event(self, ev: str, rule: str) -> bool:
        return any(r.get("event") == ev and r.get("rule") == rule for r in self.open.values())

    async def cycle(self, http: Any) -> None:
        e, ws = self.e, self.e.ws
        now = e.now_fn()
        self.status["checked_at"] = now.isoformat(timespec="seconds")
        if not self._rebuilt:
            self._rebuild()
        await self._settle()
        try:
            evs = await e.client.get_all_events(status="open", with_nested_markets="true")
        except Exception as exc:  # noqa: BLE001
            self.status["error"] = f"Kalshi: {exc}"[:200]
            return
        self.status["error"] = None
        ideas: list[Idea] = []
        coins: dict[str, tuple[float, float] | None] = {}
        n_events = n_groups = 0
        for ev in evs:
            et = str(ev.get("event_ticker") or "")
            raw = [m for m in (ev.get("markets") or []) if isinstance(m, dict)]
            ms: list[Market] = []
            for x in raw:
                try:
                    m = Market.model_validate(x)
                except Exception:  # noqa: BLE001
                    continue
                if tradable(m, now):
                    ms.append(m)
            if len(ms) < 2:
                continue
            n_events += 1
            cat = str(ev.get("category") or guess_category(et))
            if ev.get("mutually_exclusive"):
                n_groups += 1
                ideas += bundle_ideas(et, cat, ms, ws.fee_rate, ws.sure_contracts)
            ideas += ladder_ideas(et, cat, ms, ws.fee_rate, ws.sure_contracts)
            coin = coin_of(str(ev.get("series_ticker") or ms[0].series_ticker or et.split("-")[0]), cat)
            if ws.hedge_insured and coin:
                if coin not in coins:
                    coins[coin] = await self._coin(http, coin, now)
                if coins[coin]:
                    price, sigma = coins[coin]  # type: ignore[misc]
                    ideas += insured_ideas(et, ms, price, sigma, now, ws)
        self.status.update({"events": n_events, "bracket_events": n_groups, "ideas": len(ideas)})
        # Best locked profit first; one position per event and rule.
        n0 = ws.sure_contracts
        ideas.sort(key=lambda i: -(i.extra.get("ev", 0) if i.rule == "4" else i.locked(n0, ws.fee_rate) / n0))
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

    async def _coin(self, http: Any, coin: str, now: datetime) -> tuple[float, float] | None:
        try:
            m1 = await analyst.fetch_candles(http, coin, 60, 120, now)
            live = await analyst.fetch_live(http, coin)
        except Exception as exc:  # noqa: BLE001
            logger.info("hedge: %s prices failed: %s", coin, exc)
            return None
        sig = vol_per_min([c.c for c in m1])
        price = live or (m1[-1].c if m1 else None)
        return (price, sig) if price and sig else None

    async def _try(self, idea: Idea, now: datetime) -> bool:
        """Re-check every leg on the live book, size it, paper-buy it, log it."""
        ws = self.e.ws
        sizes: list[int] = []
        for lg in idea.legs:
            try:
                q = book_quotes(await self.e.client.get_orderbook(lg.ticker), lg.side)
            except Exception:  # noqa: BLE001
                q = None
            if not q or not q[0]:
                return self._seen(idea, now, 0, "gone (nobody selling one leg)")
            lg.price, lg.size = int(q[0]), int(q[1])
            sizes.append(lg.size)
        n = min([ws.sure_contracts, *sizes])
        if n < 1:
            return self._seen(idea, now, 0, "too small")
        if idea.rule == "4":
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
        self._seen(idea, now, n, "taken")
        pid = f"{idea.event}|{idea.rule}|{now.isoformat(timespec='seconds')}"
        row = {"id": pid, "kind": "open", "rule": idea.rule, "event": idea.event,
               "category": idea.category, "n": n, "note": idea.note, "profit_note": profit_note,
               "cost_cents": idea.cost(n, ws.fee_rate), "payout_min": idea.payout_min * n,
               "p_hole": idea.p_hole, "legs": json.dumps([{"ticker": lg.ticker, "side": lg.side.value,
                                                            "price": lg.price, "label": lg.label}
                                                           for lg in idea.legs])}  # fmt: skip
        self.e.datalog.write("hedge", **row)
        self.open[pid] = row
        logger.warning("HEDGE rule %s %s x%d: %s", idea.rule, idea.event, n, profit_note)
        return True

    def _seen(self, idea: Idea, now: datetime, n: int, outcome: str) -> bool:
        key = f"{idea.event}|{idea.rule}|{outcome}"
        last = self.seen_at.get(key)
        if last is None or (now - last).total_seconds() >= 600:
            self.seen_at[key] = now
            self.e.datalog.write(
                "hedge_seen", rule=idea.rule, event=idea.event, category=idea.category,
                legs=len(idea.legs), prices=" + ".join(f"{lg.side.value.upper()} {lg.price}c" for lg in idea.legs),
                size=n, edge_cents=self._edge(idea, n),
                p_hole=idea.p_hole, outcome=outcome,
            )  # fmt: skip
        return outcome == "taken"

    def _edge(self, idea: Idea, n: int) -> float | None:
        """Profit a contract after fees (locked for rules 1-2, expected for rule 4)."""
        if idea.rule == "4":
            return idea.extra.get("ev")
        k = n or self.e.ws.sure_contracts
        return round(idea.locked(k, self.e.ws.fee_rate) / k, 2)

    async def _settle(self) -> None:
        for pid, row in list(self.open.items()):
            legs = json.loads(str(row.get("legs") or "[]"))
            pay, done = 0, True
            for lg in legs:
                try:
                    m = await self.e.client.get_market(lg["ticker"])
                except Exception:  # noqa: BLE001
                    done = False
                    break
                if m.result not in ("yes", "no"):
                    done = False
                    break
                pay += 100 * int(row["n"]) if m.result == lg["side"] else 0
            if not done:
                continue
            pnl = pay - int(row["cost_cents"])
            self.e.datalog.write("hedge", id=pid, kind="settle", rule=row.get("rule"),
                                 event=row.get("event"), category=row.get("category"),
                                 n=row.get("n"), payout=pay, pnl=pnl)  # fmt: skip
            self.open.pop(pid, None)
            logger.warning("HEDGE SETTLE %s -> %+dc", pid, pnl)


def scoreboard(rows: list[dict[str, Any]]) -> dict[str, Any]:
    opens = {str(r.get("id")): r for r in rows if r.get("kind") == "open"}
    settles = [r for r in rows if r.get("kind") == "settle"]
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
            "by_rule": by}  # fmt: skip
