"""AI bot: settings, log, and what Claude gets to see and pick from."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kalshi_bot.exchange.models import Market, Side
from kalshi_bot.weather.fees import fee_cents
from kalshi_bot.weather.markets import HOURLY_INDEX_IDS

# Kalshi hourly temperature series -> (city, Kalshi index ids, time zone, lat, lon)
CITIES: dict[str, tuple[str, list[str], str, float, float]] = {
    "KXTEMPNYCHS": ("NYC", HOURLY_INDEX_IDS["KXTEMPNYCHS"], "America/New_York", 40.74, -73.94),
    "KXTEMPCHIHS": ("Chicago", HOURLY_INDEX_IDS["KXTEMPCHIHS"], "America/Chicago", 41.88, -87.80),
    "KXTEMPMIAH": ("Miami", HOURLY_INDEX_IDS["KXTEMPMIAH"], "America/New_York", 25.85, -80.25),
    "KXTEMPLAXHS": ("LA", HOURLY_INDEX_IDS["KXTEMPLAXHS"], "America/Los_Angeles", 33.95, -118.40),
}


@dataclass
class Settings:
    """All from the start command / Railway variables (AIBOT_...)."""

    model: str = "claude-opus-5-5"
    budget_cents: int = 0  # most to spend on Claude a day (0 = no limit)
    max_minutes: float = 25.0  # watches all hour; first asks Claude at this many min left
    min_minutes: float = 0.0  # keeps asking until this many min left (0 = till close)
    recheck_minutes: float = 5.0  # after a "no bet", asks again this often
    contracts: int = 50  # contracts a bet
    dollars: float = 0.0  # most dollars a bet (0 = by contracts)
    min_confidence: int = 60  # never bet unless Claude rates its pick at least this % to win
    max_price: int = 75  # never buy anything priced above this (cents a contract)
    max_slip: int = 2  # pay at most this many cents above the price Claude saw
    cities: str = "LA,Chicago,Miami"  # which cities to trade (NYC, Chicago, Miami, LA)
    cooldown_from: int = 15  # from this hour (city's own clock) to midnight, no YES bets -
    cooldown_to: int = 24  # betting it stays above while it cools lost money. from=to turns it off
    predawn_from: int = 4  # and again before sunrise (city's own clock), no YES bets -
    predawn_to: int = 6  # still cooling then; all 3 YES bets lost. from=to turns it off
    late_minutes: float = 13  # always one more ask at or under this many min left, even if flat
    scorecard: int = 1  # 1 = judge each pick by Claude's REAL hit rate at that confidence level
    score_margin: float = 5  # real hit rate must beat the cost a contract by this many points
    score_floor: int = 50  # never bet a side Claude itself rates under this (it expects a loss)
    skip_half: int = 1  # 1 = sit out Claude's "half" calls (one tick could flip it); 0 = bet half
    beat_price: int = 1  # 1 = only bet when Claude's % beats the cost a contract, fees in
    loop_seconds: float = 30.0
    fee_rate: float = 0.07
    data_dir: str = ""
    market: str = "weather"  # "weather" (hourly temps) or "btc" (Bitcoin 15-minute markets)
    btc_minutes: float = 5  # btc: asks Claude once, at this many minutes left
    btc_winner: int = 0  # btc: 1 = always bet the side Claude predicts wins (price ignored)
    btc_min_conf: int = 65  # btc winner mode: Claude must be at least this sure
    free_every: int = 60  # free mode: seconds between Claude's looks at the market
    free_bank: int = 300  # free mode: paper account to start with, dollars
    free_min: int = 50  # free mode: every buy is at least this many contracts (0 = off)

    @classmethod
    def from_env(cls) -> Settings:
        s = cls()
        for f in fields(cls):
            raw = os.getenv(f"AIBOT_{f.name.upper()}")
            if raw is None or raw == "":
                continue
            cur = getattr(s, f.name)
            setattr(s, f.name, type(cur)(raw))
        return s

    def path(self) -> Path:
        sub = {"btc": "aibot-btc", "free": "aibot-free"}.get(self.market.lower(), "aibot")
        if self.data_dir:
            return Path(self.data_dir) / sub.replace("aibot-", "").replace("aibot", "")
        vol = os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
        return Path(vol) / sub if vol else Path("./data") / sub


SCORE_BUCKETS = ((0, 60), (60, 70), (70, 80), (80, 101))
# Claude's first pick per market Dec 26-30 (placed or blocked), scored on how it settled:
SCORE_SEED = [[27, 49], [37, 64], [20, 25], [15, 27]]  # [won, picks] per bucket


class Scorecard:
    """Claude's real hit rate at each confidence level. Starts from the Dec 26-30 record and
    keeps learning: every market Claude picks a side on is scored once it settles."""

    def __init__(self, folder: Path, seed: list[list[int]] | None = None) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.file = folder / "scorecard.json"
        seed = SCORE_SEED if seed is None else seed
        data: dict[str, Any] = {}
        if self.file.exists():
            try:
                data = json.loads(self.file.read_text())
            except ValueError:
                data = {}
        self.counts: list[list[int]] = data.get("counts") or [list(c) for c in seed]
        self.pending: dict[str, dict[str, Any]] = data.get("pending") or {}
        self.done: list[str] = data.get("done") or []

    def save(self) -> None:
        self.file.write_text(
            json.dumps({"counts": self.counts, "pending": self.pending, "done": self.done[-2000:]})
        )

    @staticmethod
    def bucket(conf: float) -> int:
        return (
            next(i for i, (lo, hi) in enumerate(SCORE_BUCKETS) if lo <= conf < hi)
            if (0 <= conf < 101)
            else 0
        )

    def rate(self, conf: float) -> float:
        """Real hit rate at this level; Claude's own number until there are 20 results."""
        won, n = self.counts[self.bucket(conf)]
        return 100.0 * won / n if n >= 20 else float(conf)

    def label(self, conf: float) -> str:
        b = self.bucket(conf)
        lo, hi = SCORE_BUCKETS[b]
        won, n = self.counts[b]
        rng = f"under {hi}%" if lo == 0 else (f"{lo}%+" if hi > 100 else f"{lo}-{hi - 1}%")
        return f"its {rng} calls have really won {self.rate(conf):.0f}% ({won} of {n})"

    def note(self, event: str, ticker: str, side: str, conf: float) -> None:
        """First pick Claude makes in a market (placed or not) gets scored when it settles."""
        if event in self.pending or event in self.done:
            return
        self.pending[event] = {"ticker": ticker, "side": side, "conf": conf}
        self.save()

    async def settle(self, k: Any) -> None:
        changed = False
        for event, p in list(self.pending.items()):
            try:
                m = await k.get_market(p["ticker"])
            except Exception:
                continue
            res = str(getattr(m, "result", "") or "").lower()
            if res not in ("yes", "no"):
                continue
            b = self.bucket(float(p["conf"]))
            self.counts[b][0] += int(res == p["side"])
            self.counts[b][1] += 1
            self.done.append(event)
            del self.pending[event]
            changed = True
        if changed:
            self.save()

    def summary(self) -> str:
        out = []
        for (lo, hi), (w, n) in zip(SCORE_BUCKETS, self.counts, strict=True):
            if n:
                rng = f"<{hi}" if lo == 0 else (f"{lo}+" if hi > 100 else f"{lo}-{hi - 1}")
                out.append(f"says {rng}%: won {100 * w / n:.0f}% of {n}")
        return " · ".join(out)


class Log:
    """One JSON line per event in aibot.jsonl."""

    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.file = folder / "aibot.jsonl"

    def write(self, row_type: str, /, **f: Any) -> dict[str, Any]:
        row = {"t": datetime.now(UTC).isoformat(timespec="seconds"), "type": row_type, **f}
        with self.file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        return row

    def rows(self, row_type: str | None = None) -> list[dict[str, Any]]:
        if not self.file.exists():
            return []
        out = []
        for line in self.file.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if row_type is None or r.get("type") == row_type:
                out.append(r)
        return out


# -- prices -------------------------------------------------------------------------------
def yes_ask(m: Market) -> int:
    v = m.yes_ask
    return int(v) if v and 0 < v < 100 else 0


def no_ask(m: Market) -> int:
    v = m.no_ask
    if v and 0 < v < 100:
        return int(v)
    b = m.yes_bid
    return 100 - int(b) if b and 0 < b < 100 else 0


def ladder(ms: list[Market]) -> list[tuple[float, Market]]:
    """'X or above' markets, lowest level first."""
    out = [
        (float(m.floor_strike), m)
        for m in ms
        if m.strike_type in ("greater", "greater_or_equal") and m.floor_strike is not None
    ]
    return sorted(out, key=lambda x: x[0])


def level(v: float) -> str:
    return f"{v + 0.01:.0f}"


@dataclass
class Bet:
    id: str
    kind: str  # "single" / "pair"
    legs: list[tuple[str, Side, int, str]]  # (ticker, side, ask cents, label)
    wins_if: str
    cost: float = 0.0  # cents a contract, fees in

    def text(self) -> str:
        legs = " + ".join(f"{s.value.upper()} {lab} @{p}c" for _, s, p, lab in self.legs)
        return (
            f"{self.id}: {legs} -> costs {self.cost:.1f}c, pays 100c if {self.wins_if} "
            f"(win {100 - self.cost:+.1f}c / lose {-self.cost:.1f}c)"
        )


def bets(
    ms: list[Market],
    around: float | None,
    n: int,
    rate: float,
    span: float = 4.0,
    most: int = 24,
    max_price: int = 99,
) -> list[Bet]:
    """What Claude can pick from: single sides and insured pairs near the reading."""
    lad = [(v, m) for v, m in ladder(ms) if around is None or abs(v - around) <= span]
    out: list[Bet] = []
    for v, m in lad:
        lab = f"{level(v)} or above"
        if p := yes_ask(m):
            out.append(
                Bet("", "single", [(m.ticker, Side.YES, p, lab)], f"it's {level(v)}F or more")
            )
        if p := no_ask(m):
            out.append(Bet("", "single", [(m.ticker, Side.NO, p, lab)], f"it's under {level(v)}F"))
    for i, (lo, mlo) in enumerate(lad):
        for hi, mhi in lad[i + 1 : i + 3]:
            y, no = yes_ask(mhi), no_ask(mlo)
            if y and no:
                out.append(
                    Bet(
                        "",
                        "pair",
                        [
                            (mhi.ticker, Side.YES, y, f"{level(hi)} or above"),
                            (mlo.ticker, Side.NO, no, f"{level(lo)} or above"),
                        ],
                        f"it's NOT between {level(lo)}F and {level(hi)}F",
                    )
                )
    for b in out:
        b.cost = sum(p * n + fee_cents(p, n, rate) for _, _, p, _ in b.legs) / n
    out = [b for b in out if b.cost < 99.5 and all(p <= max_price for _, _, p, _ in b.legs)][:most]
    for i, b in enumerate(out, 1):
        b.id = f"B{i}"
    return out


# -- what Claude sees ---------------------------------------------------------------------
SYSTEM = """You trade Kalshi's hourly temperature markets for one person, with real money.
Think like a careful human trader checking the live reading and a weather app: where will the
temperature be at the reading time, and how sure are you?

How these markets work:
- Each market settles on Kalshi's temperature index (a blend of nearby airport stations) at the
  reading time. Kalshi only finalizes each minute about 5 minutes later, so the FINAL index is
  always ~5 minutes behind. You also get the LIVE estimate from those same stations' raw
  readings for the minutes not finalized yet. The LIVE number is your best view of the
  temperature right now; use it, and predict forward from its time to the reading time.
- "X or above" YES pays $1 if the index at the reading is X or more, else $0. NO pays the opposite.
- A pair (YES on a higher level + NO on a lower level) pays $1 unless the reading lands in the
  gap between the two levels; then both lose.
- Costs shown already include Kalshi's fee.

Your job: PREDICT THE WINNER. Use everything you're given (the live temperature, the trend,
each station, time of day, sky, rain, the forecast) and decide which side will win at the
reading. Then pick that side.
- Price does not matter. Never pick a side you expect to lose because it's cheap. Just call
  who wins. (Sides priced above the price limit are left off the list.)
- But the price is information: it's what other traders think the chance is (55c = they
  think 55%). Your track record: when you were only a little more sure than the price (up to
  ~15 points), you won about 75% and made money. When you were MUCH more sure than the price
  (15+ points, like 85% on a 55c side), you won only 9 of 23 and lost money. A big gap usually
  means the market sees something you don't (clouds breaking, a front, a station about to
  move). So when you're far more sure than the price, find the reason the market disagrees
  before you pick it. Often a nearby line where you and the market are closer is the better
  call; if you still can't explain the gap, give your honest lower confidence.
- Each station reports in whole degrees Celsius, so the index moves in steps. Work out how
  many stations would have to tick up or down for the reading to cross the line.
- You also get each station's last 15 minutes and, when available, the weather service's own
  latest report for each station, which is finer than whole Celsius. Use them to judge how
  close each station is to ticking: a station Kalshi shows as 16C that the weather service
  has at 15.6C is about to drop to 15; one at 16.4C is closer to 17. A station flipping back
  and forth between two values is sitting right on the edge. Count those fragile stations
  when you work out how many ticks it would take to cross the line.
- Think about time of day and sky: morning warm-up, afternoon peak, evening cool-down,
  clouds, rain, fronts, and how fast it's moving.
- If you truly can't tell which side wins, pick "none" and you'll be asked again a few
  minutes later.
- Size: say "half" when a single station ticking one degree the wrong way would flip your
  pick (it's sitting right on the line). Say "full" when it would take two or more stations
  moving against you.

Reply with ONLY this JSON:
{"expect_f": <where the index will be at the reading, one decimal>,
 "confidence": <0-100, the chance your pick WINS>,
 "pick": "<one bet id from the list, or none>",
 "size": "<full or half>",
 "reasoning": "<2-4 plain sentences, like you'd explain to a friend>"}"""


@dataclass
class LiveMinute:
    """One minute Kalshi hasn't finalized yet, estimated from its stations' raw readings."""

    t: datetime
    est_f: float
    stations: dict[str, float]  # station id -> raw reading (F)
    expected: int  # how many stations the index uses


def live_minutes(points: list[dict[str, Any]]) -> list[LiveMinute]:
    """From Kalshi's detailed index feed: estimate the minutes it hasn't finalized yet.

    Each station runs a bit warmer/cooler than the blended index, so learn each station's
    usual gap from the finalized minutes, then average the live readings with those gaps
    taken out. Works even when only some stations have reported so far."""
    gaps: dict[str, list[float]] = {}
    for p in points:
        if p.get("v") is None or p.get("status") == "incomplete":
            continue
        for st in p.get("stations") or []:
            if st.get("temp_f") is not None and st.get("code") == "ok":
                gaps.setdefault(st["station_id"], []).append(float(st["temp_f"]) - float(p["v"]))
    gap = {k: sum(v) / len(v) for k, v in gaps.items()}
    full = max((int(p.get("contributors") or 0) for p in points), default=0)
    out = []
    for p in sorted(points, key=lambda p: int(p.get("t") or 0)):
        if p.get("status") != "incomplete":
            continue
        sts = p.get("stations") or []
        got = {st["station_id"]: float(st["temp_f"]) for st in sts if st.get("temp_f") is not None}
        expected = max(len(sts), len(got), full, len(gap))
        if not got or len(got) * 2 < expected:
            continue  # too few stations in yet: estimate would be off
        est = sum(t - gap.get(k, 0.0) for k, t in got.items()) / len(got)
        when = datetime.fromtimestamp(int(p["t"]) / 1000, tz=UTC)
        out.append(LiveMinute(when, round(est, 2), got, expected))
    return out


def station_history(
    points: list[dict[str, Any]], now: datetime, minutes: int = 15
) -> dict[str, list[tuple[datetime, float]]]:
    """Each station's own readings (whole C, shown in F) over the last few minutes."""
    out: dict[str, list[tuple[datetime, float]]] = {}
    for p in sorted(points, key=lambda p: int(p.get("t") or 0)):
        when = datetime.fromtimestamp(int(p.get("t") or 0) / 1000, tz=UTC)
        if (now - when).total_seconds() > minutes * 60:
            continue
        for st in p.get("stations") or []:
            if st.get("temp_f") is not None and st.get("station_id"):
                out.setdefault(st["station_id"], []).append((when, float(st["temp_f"])))
    return out


def runs(vals: list[float]) -> str:
    """60.8, 60.8, 59.0 -> '60.8x2 59.0' so a flip-flopping station is easy to spot."""
    parts: list[str] = []
    for v in vals:
        if parts and parts[-1].split("x")[0] == f"{v:.1f}":
            head, _, n = parts[-1].partition("x")
            parts[-1] = f"{head}x{int(n or 1) + 1}"
        else:
            parts.append(f"{v:.1f}")
    return " ".join(parts)


@dataclass
class Picture:
    city: str
    tz: str
    now: datetime
    close: datetime
    reading: datetime
    index: list[tuple[datetime, float]] = field(default_factory=list)  # Kalshi index, oldest first
    forecast: list[tuple[datetime, float, str]] = field(default_factory=list)  # NWS hourly
    live: list[LiveMinute] = field(default_factory=list)  # not-yet-final minutes, oldest first
    history: dict[str, list[tuple[datetime, float]]] = field(default_factory=dict)  # per station
    obs: dict[str, tuple[datetime, float]] = field(default_factory=dict)  # NWS latest, station: C


def local(t: datetime, tz: str) -> str:
    from zoneinfo import ZoneInfo

    return t.astimezone(ZoneInfo(tz)).strftime("%-I:%M %p")


def prompt(pic: Picture, ms: list[Market], choices: list[Bet]) -> str:
    mins = (pic.close - pic.now).total_seconds() / 60
    out = [
        f"City: {pic.city}. Now {local(pic.now, pic.tz)} local. Market closes in {mins:.0f} min; "
        f"the reading is at {local(pic.reading, pic.tz)}."
    ]
    if pic.live:
        last = pic.live[-1]
        gap = (pic.reading - last.t).total_seconds() / 60
        out.append(
            f"LIVE temperature (Kalshi's own station feed, the same readings the index is built "
            f"from, not finalized yet): about {last.est_f:.1f}F at {local(last.t, pic.tz)} "
            f"from {len(last.stations)} of {last.expected} stations. That is {gap:.0f} min "
            f"before the reading."
        )
        out.append(
            "Live minute by minute: "
            + ", ".join(f"{local(m.t, pic.tz)} {m.est_f:.1f}" for m in pic.live)
        )
        out.append(
            "Live station readings: "
            + ", ".join(f"{k} {v:.1f}" for k, v in sorted(last.stations.items()))
        )
    if pic.history:
        out.append(
            "Each station, last 15 min (F, oldest to newest, xN = same N minutes in a row): "
            + "; ".join(f"{k} {runs([v for _, v in h])}" for k, h in sorted(pic.history.items()))
        )
    if pic.obs:
        out.append(
            "Weather service latest report per station (finer than Kalshi's whole C; Kalshi "
            "rounds each station to whole C): "
            + "; ".join(
                f"{k} {c:.1f}C ({c * 1.8 + 32:.1f}F) at {local(t, pic.tz)}"
                for k, (t, c) in sorted(pic.obs.items())
            )
        )
    if pic.index:
        t, v = pic.index[-1]
        age = (pic.now - t).total_seconds() / 60
        out.append(
            f"Last FINAL index: {v:.2f}F at {local(t, pic.tz)} ({age:.0f} min ago)"
            + ("" if pic.live else " - no live readings came through, so this is the newest.")
        )
        pts = [p for p in pic.index if (pic.now - p[0]).total_seconds() <= 3 * 3600]
        step = max(1, len(pts) // 18)
        out.append(
            "Index, last 3 hours: "
            + ", ".join(f"{local(t, pic.tz)} {v:.1f}" for t, v in pts[::step])
        )
    if pic.forecast:
        out.append(
            "Weather service hourly forecast: "
            + ", ".join(f"{local(t, pic.tz)} {v:.0f}F {s}" for t, v, s in pic.forecast)
        )
    out.append("Market prices (YES ask / NO ask, cents):")
    for v, m in ladder(ms):
        out.append(f"  {level(v)} or above: YES {yes_ask(m) or '-'} / NO {no_ask(m) or '-'}")
    out.append("Bets you can pick (or none):")
    out += [f"  {b.text()}" for b in choices]
    return "\n".join(out)


def parse(text: str, ids: set[str]) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:120]}")
    data: dict[str, Any] = json.loads(m.group(0))
    pick = str(data.get("pick") or "none").strip()
    data["pick"] = pick if pick in ids else "none"
    try:
        data["confidence"] = max(0, min(100, int(float(data.get("confidence") or 0))))
    except (TypeError, ValueError):
        data["confidence"] = 0
    data["reasoning"] = str(data.get("reasoning") or "")[:900]
    data["size"] = "half" if str(data.get("size") or "").strip().lower() == "half" else "full"
    try:
        data["expect_f"] = round(float(data.get("expect_f") or "x"), 1)
    except (TypeError, ValueError):
        data["expect_f"] = None
    return data
