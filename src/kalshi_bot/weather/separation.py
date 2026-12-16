"""Separation: how far the real price is from a 15-minute market's line.

Measured two ways:
  * percent: (price - line) / line
  * "moves": the gap divided by how far this asset normally moves in the
    time left (one standard deviation). 3 moves away is very unlikely to be
    crossed in time; 0.5 moves away is close to a coin flip.

For every 15-minute market the bot records, in its last 5 minutes, the price,
the line, the separation and both sides' prices every few seconds, then the
result. ``grid`` turns that into: at each separation and time left, how
often did the side that was ahead win, and what did it cost?
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kalshi_bot.exchange.models import Market
from kalshi_bot.weather.prices import contract_kind

CHECKPOINTS = (300, 240, 180, 120, 60, 30)  # seconds left
BUCKETS = ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.0),
           (4.0, math.inf))  # fmt: skip


@dataclass(slots=True)
class Sep:
    line: float
    pct: float  # percent from the line (always positive)
    z: float | None  # moves from the line (None without volatility)
    ahead: str  # "yes" or "no": the side winning right now


def separation(m: Market, price: float, vol: float | None, secs_left: float) -> Sep | None:
    kind = contract_kind(m) or ""
    if kind in ("greater", "greater_or_equal") and m.floor_strike:
        line, yes_ahead = m.floor_strike, price >= m.floor_strike
    elif kind in ("less", "less_or_equal") and m.cap_strike:
        line, yes_ahead = m.cap_strike, price <= m.cap_strike
    else:
        return None
    gap = abs(price - line)
    z = None
    if vol:
        z = gap / (price * vol * math.sqrt(max(secs_left, 30.0)))
    return Sep(line, gap / line * 100, z, "yes" if yes_ahead else "no")


def bucket_name(lo: float, hi: float) -> str:
    return f"{lo:g}+ moves" if hi == math.inf else f"{lo:g}-{hi:g} moves"


def at_checkpoint(samples: list[list[Any]], secs: int) -> list[Any] | None:
    """The sample nearest ``secs`` left (within 6 seconds)."""
    best = min(samples, key=lambda s: abs(s[0] - secs), default=None)
    return best if best is not None and abs(best[0] - secs) <= 6 else None


def checkpoint_rows(markets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per market per checkpoint where separation is known."""
    out = []
    for mk in markets:
        result = mk.get("result")
        if result not in ("yes", "no"):
            continue
        for secs in CHECKPOINTS:
            s = at_checkpoint(mk.get("samples") or [], secs)
            if s is None or s[4] is None or s[6] is None:
                continue
            secs_left, yes_bid, yes_ask, price, z, pct, ahead = s[:7]
            leader_ask = yes_ask if ahead == "yes" else (100 - yes_bid if yes_bid else None)
            out.append({
                "ticker": mk["ticker"], "asset": mk.get("asset"), "checkpoint": secs,
                "secs_left": secs_left, "price": price, "line": mk.get("line"),
                "pct": pct, "z": z, "ahead": ahead, "leader_ask": leader_ask,
                "yes_bid": yes_bid, "yes_ask": yes_ask, "result": result,
                "leader_won": ahead == result,
            })  # fmt: skip
    return out


def grid(markets: list[dict[str, Any]]) -> dict[str, Any]:
    """Win rate of the side ahead, by separation (rows) and time left (columns)."""
    rows = checkpoint_rows(markets)
    table = []
    for lo, hi in BUCKETS:
        cells = []
        for secs in CHECKPOINTS:
            hits = [r for r in rows if r["checkpoint"] == secs and lo <= r["z"] < hi]
            asks = [r["leader_ask"] for r in hits if r["leader_ask"]]
            cells.append({
                "n": len(hits),
                "won": sum(1 for r in hits if r["leader_won"]),
                "avg_price": round(sum(asks) / len(asks)) if asks else None,
            })  # fmt: skip
        table.append({"bucket": bucket_name(lo, hi), "cells": cells})
    return {
        "markets": sum(1 for m in markets if m.get("result") in ("yes", "no")),
        "checkpoints": [round(s / 60, 1) for s in CHECKPOINTS],
        "rows": table,
    }


class MarketLog:
    """Per-day JSONL files of finished 15-minute markets, kept apart from the
    trade log so the dashboard's trade views stay fast."""

    def __init__(self, data_dir: Path) -> None:
        self.dir = data_dir / "markets"
        self._cache: tuple[float, list[dict[str, Any]]] | None = None

    def write(self, row: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC)
        row = {"t": now.isoformat(timespec="seconds"), **row}
        with (self.dir / f"{now:%Y-%m-%d}.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        self._cache = None

    def read(self, max_age_s: float = 60.0) -> list[dict[str, Any]]:
        if self._cache and time.monotonic() - self._cache[0] < max_age_s:
            return self._cache[1]
        out: list[dict[str, Any]] = []
        for path in sorted(self.dir.glob("*.jsonl")):
            try:
                with path.open(encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            out.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
            except OSError:
                continue
        self._cache = (time.monotonic(), out)
        return out
