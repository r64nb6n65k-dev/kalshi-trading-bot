"""Reads the coin's chart the way the owner does on TradingView.

The bot gets every Coinbase trade (price and size), so it builds its own
1-minute candles with volume. From those it works out, every cycle:

* VWAP for the day (resets at 00:00 UTC, like TradingView's default) and a
  one-standard-deviation band around it.
* The trend: how far price moved over the last 30 minutes, in "normal moves"
  (a normal move is how much price usually wanders in that time).
* The current 15-minute candle: its wicks, so a spike that got sold off
  (or a dump that got bought) shows up.
* A sudden spike: the last 2 minutes moving far more than usual.

and sums it up as a mood:

    up      price above VWAP and clearly climbing
    down    price below VWAP and clearly falling
    chop    no clear direction (price around VWAP, going nowhere)
    danger  a sudden spike, or a long wick against the trend

The setups use the mood: scalps only in chop, momentum only with the trend,
the trend dip-buy only in a trend, nothing new in danger.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

KEEP_MINUTES = 1500  # a full day plus a little


@dataclass
class Bar:
    minute: int  # unix minute
    o: float
    h: float
    l: float  # noqa: E741
    c: float
    v: float  # volume (coins traded)

    def row(self) -> list[float]:
        return [self.minute, self.o, self.h, self.l, self.c, self.v]


@dataclass
class ChartRead:
    mood: str
    price: float
    vwap: float | None
    band: float | None  # one standard deviation around VWAP
    trend: float | None  # 30-minute move in normal moves (+ up, - down)
    why: str
    wick_up: float = 0.0  # current 15-min candle's top wick, in normal 15-min moves
    wick_down: float = 0.0
    spike: float = 0.0  # last 2 minutes' move, in normal 2-minute moves

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChartRules:
    trend_minutes: int = 30
    trend_moves: float = 1.0  # |trend| needed to call it up/down
    spike_moves: float = 4.0  # last 2 minutes this many normal moves = danger
    wick_moves: float = 1.0  # a wick against the trend this big = danger
    wick_share: float = 0.5  # ...and at least this share of the candle
    min_bars: int = 20  # minutes of history before the chart counts


def _normal_move(bars: Sequence[Bar], n: int = 120) -> float | None:
    """Typical 1-minute change (standard deviation) over the last n minutes."""
    closes = [b.c for b in bars[-(n + 1) :]]
    diffs = [b - a for a, b in zip(closes, closes[1:])]
    if len(diffs) < 10:
        return None
    mean = sum(diffs) / len(diffs)
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / len(diffs))
    return sd if sd > 0 else None


def vwap(bars: Sequence[Bar], now_minute: int) -> tuple[float | None, float | None]:
    """Session VWAP since 00:00 UTC and its 1-sd band (volume weighted)."""
    start = now_minute - now_minute % 1440
    day = [b for b in bars if b.minute >= start]
    if len(day) < 15:  # just after midnight: use the last hour instead
        day = list(bars[-60:])
    vol = sum(b.v for b in day)
    if not day or vol <= 0:
        return None, None
    typ = [((b.h + b.l + b.c) / 3, b.v) for b in day]
    vw = sum(p * v for p, v in typ) / vol
    var = sum(v * (p - vw) ** 2 for p, v in typ) / vol
    return vw, math.sqrt(var)


def candle15(bars: Sequence[Bar], now_minute: int) -> Bar | None:
    start = now_minute - now_minute % 15
    cur = [b for b in bars if b.minute >= start]
    if not cur:
        return None
    return Bar(start, cur[0].o, max(b.h for b in cur), min(b.l for b in cur), cur[-1].c,
               sum(b.v for b in cur))  # fmt: skip


def read(bars: Sequence[Bar], now_minute: int, rules: ChartRules | None = None) -> ChartRead:
    r = rules or ChartRules()
    if len(bars) < r.min_bars:
        price = bars[-1].c if bars else 0.0
        return ChartRead("chop", price, None, None, None, "not enough chart history yet")
    price = bars[-1].c
    unit = _normal_move(bars)
    vw, band = vwap(bars, now_minute)
    if unit is None:
        return ChartRead("chop", price, vw, band, None, "price not moving")
    past = [b for b in bars if b.minute <= now_minute - r.trend_minutes]
    base = past[-1].c if past else bars[0].c
    span = r.trend_minutes if past else max(1, now_minute - bars[0].minute)
    trend = (price - base) / (unit * math.sqrt(span))
    two = [b for b in bars if b.minute >= now_minute - 1]
    spike = 0.0
    if two:
        spike = (max(b.h for b in two) - min(b.l for b in two)) / (unit * math.sqrt(2))
    c = candle15(bars, now_minute)
    wick_up = wick_down = 0.0
    share_up = share_down = 0.0
    if c is not None:
        rng = c.h - c.l
        u15 = unit * math.sqrt(15)
        wick_up = (c.h - max(c.o, c.c)) / u15
        wick_down = (min(c.o, c.c) - c.l) / u15
        if rng > 0:
            share_up = (c.h - max(c.o, c.c)) / rng
            share_down = (min(c.o, c.c) - c.l) / rng
    above = vw is not None and price > vw
    below = vw is not None and price < vw
    mood, why = "chop", f"no clear direction (trend {trend:+.1f})"
    if trend >= r.trend_moves and above:
        mood, why = "up", f"above VWAP and climbing (trend {trend:+.1f})"
    elif trend <= -r.trend_moves and below:
        mood, why = "down", f"below VWAP and falling (trend {trend:+.1f})"
    if spike >= r.spike_moves:
        mood, why = "danger", f"sudden spike ({spike:.1f}x a normal 2 minutes)"
    elif mood == "up" and wick_up >= r.wick_moves and share_up >= r.wick_share:
        mood, why = "danger", "long wick on top: sellers pushing back"
    elif mood == "down" and wick_down >= r.wick_moves and share_down >= r.wick_share:
        mood, why = "danger", "long wick underneath: buyers pushing back"
    return ChartRead(mood, price, vw, band, trend, why, wick_up, wick_down, spike)


class ChartHistory:
    """1-minute candles per coin, built from feed trades, saved to disk."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.bars: dict[str, deque[Bar]] = {}
        self._seen: dict[str, datetime] = {}
        self._last_save = 0
        self.backfilled: set[str] = set()
        self.load()

    def load(self) -> None:
        if self.path is None:
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for asset, rows in (raw or {}).items():
            self.bars[asset] = deque((Bar(int(r[0]), *map(float, r[1:6])) for r in rows),
                                     maxlen=KEEP_MINUTES)  # fmt: skip

    def save(self, now: datetime, every_minutes: int = 5) -> None:
        minute = int(now.timestamp() // 60)
        if self.path is None or minute - self._last_save < every_minutes:
            return
        self._last_save = minute
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = {a: [b.row() for b in bs] for a, bs in self.bars.items()}
            self.path.write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            pass

    def add_trade(self, asset: str, when: datetime, price: float, size: float) -> None:
        minute = int(when.timestamp() // 60)
        bars = self.bars.setdefault(asset, deque(maxlen=KEEP_MINUTES))
        if bars and bars[-1].minute == minute:
            b = bars[-1]
            b.h, b.l, b.c, b.v = max(b.h, price), min(b.l, price), price, b.v + size
        elif not bars or bars[-1].minute < minute:
            bars.append(Bar(minute, price, price, price, price, size))

    def add_ticks(self, asset: str, ticks: Iterable[Any]) -> None:
        """Feed ticks (price, size, timestamp); each tick is only counted once."""
        last = self._seen.get(asset)
        newest = last
        for t in ticks:
            if last is not None and t.timestamp <= last:
                continue
            self.add_trade(asset, t.timestamp, float(t.price), float(t.size or 0.0))
            if newest is None or t.timestamp > newest:
                newest = t.timestamp
        if newest is not None:
            self._seen[asset] = newest

    def merge(self, asset: str, rows: Iterable[Sequence[float]]) -> int:
        """Add finished candles (minute, o, h, l, c, v) from a backfill; keeps live ones."""
        bars = self.bars.setdefault(asset, deque(maxlen=KEEP_MINUTES))
        have = {b.minute for b in bars}
        new = [Bar(int(r[0]), *map(float, r[1:6])) for r in rows if int(r[0]) not in have]
        if not new:
            return 0
        merged = sorted([*bars, *new], key=lambda b: b.minute)
        self.bars[asset] = deque(merged, maxlen=KEEP_MINUTES)
        return len(new)

    def read(self, asset: str | None, now: datetime, rules: ChartRules | None = None) -> ChartRead | None:
        if asset is None or asset not in self.bars:
            return None
        return read(list(self.bars[asset]), int(now.timestamp() // 60), rules)


COINBASE_PRODUCT = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "XRP": "XRP-USD",
                    "DOGE": "DOGE-USD"}  # fmt: skip


async def backfill_coinbase(client: Any, asset: str, now: datetime, minutes: int = 1440) -> list[list[float]]:
    """Recent 1-minute candles from Coinbase's public API (300 per request).

    Returns rows (minute, o, h, l, c, v), oldest first. Empty on any error, so
    the bot simply builds the chart from live trades instead.
    """
    product = COINBASE_PRODUCT.get(asset)
    if product is None:
        return []
    rows: dict[int, list[float]] = {}
    end = int(now.timestamp() // 60) * 60
    start_all = end - minutes * 60
    while end > start_all:
        start = max(start_all, end - 300 * 60)
        try:
            resp = await client.get(
                f"https://api.exchange.coinbase.com/products/{product}/candles",
                params={
                    "granularity": 60,
                    "start": datetime.fromtimestamp(start, timezone.utc).isoformat(),
                    "end": datetime.fromtimestamp(end, timezone.utc).isoformat(),
                },
                timeout=10.0,
            )
            data = resp.json()
        except Exception:  # noqa: BLE001 - best effort
            break
        if not isinstance(data, list) or not data:
            break
        for c in data:  # [time, low, high, open, close, volume]
            try:
                t, low, high, o, cl, v = (float(x) for x in c[:6])
            except (TypeError, ValueError):
                continue
            rows[int(t // 60)] = [int(t // 60), o, high, low, cl, v]
        end = start
    current = int(now.timestamp() // 60)
    return [rows[m] for m in sorted(rows) if m < current]  # finished candles only
