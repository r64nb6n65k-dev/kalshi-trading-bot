"""Hourly and 4-hour trends for the 15-minute plan.

The live price feed only keeps ~20 minutes of ticks, so the engine keeps its
own one-price-per-minute history for every asset (about 4.5 hours), saved to
disk so a restart doesn't throw the history away.

Each trade is tagged with the 1-hour and 4-hour trend at the moment it was
bought and whether the side bought went WITH or AGAINST each trend. Nothing
is filtered yet: the dashboard compares the two groups so we can decide.
"""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

WINDOWS = {"1h": 60, "4h": 240}
KEEP_MINUTES = 270
TOLERANCE_MINUTES = 10  # how far from "exactly 1h ago" a saved price may be


class PriceHistory:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.bars: dict[str, deque[tuple[int, float]]] = {}
        self._last_save = 0
        self.load()

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for asset, rows in (raw or {}).items():
            self.bars[asset] = deque(((int(m), float(p)) for m, p in rows), maxlen=KEEP_MINUTES)

    def save(self, now: datetime, every_minutes: int = 5) -> None:
        minute = int(now.timestamp() // 60)
        if minute - self._last_save < every_minutes:
            return
        self._last_save = minute
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({a: list(b) for a, b in self.bars.items()}), encoding="utf-8"
            )
        except OSError:
            pass

    def update(self, asset: str, when: datetime, price: float) -> None:
        minute = int(when.timestamp() // 60)
        bars = self.bars.setdefault(asset, deque(maxlen=KEEP_MINUTES))
        if bars and bars[-1][0] == minute:
            bars[-1] = (minute, price)
        elif not bars or bars[-1][0] < minute:
            bars.append((minute, price))

    def change(self, asset: str, now: datetime, minutes: int) -> float | None:
        """Percent change over the last ``minutes`` (None without enough history)."""
        bars = self.bars.get(asset)
        if not bars:
            return None
        target = int(now.timestamp() // 60) - minutes
        past = min(bars, key=lambda b: abs(b[0] - target))
        if abs(past[0] - target) > TOLERANCE_MINUTES or past[1] <= 0:
            return None
        return (bars[-1][1] - past[1]) / past[1] * 100

    def trends(self, asset: str | None, now: datetime) -> dict[str, float | None]:
        if asset is None:
            return dict.fromkeys(WINDOWS)
        return {k: self.change(asset, now, m) for k, m in WINDOWS.items()}


def tag(trends: dict[str, float | None], side_is_up: bool | None) -> dict[str, Any]:
    """{'trend_1h': 0.12, 'with_1h': True, 'trend_4h': ..., 'with_4h': ...}."""
    out: dict[str, Any] = {}
    for k, pct in trends.items():
        out[f"trend_{k}"] = None if pct is None else round(pct, 4)
        out[f"with_{k}"] = (
            None if pct is None or side_is_up is None or pct == 0 else (pct > 0) == side_is_up
        )
    return out


def side_is_up(kind: str | None, side: str) -> bool | None:
    """Does buying ``side`` bet on the price going UP? (greater: YES=up)."""
    if kind in ("greater", "greater_or_equal"):
        return side == "yes"
    if kind in ("less", "less_or_equal"):
        return side == "no"
    return None


def split(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Win rate and profit for trades with / against / unknown on one trend."""
    groups = (("With the trend", True), ("Against the trend", False), ("No trend data", None))
    out = []
    for label, flag in groups:
        hits = [r for r in rows if r.get(key) is flag]
        out.append({
            "label": label, "trades": len(hits),
            "won": sum(1 for r in hits if r.get("won")),
            "pnl_cents": sum(int(r.get("pnl") or 0) for r in hits),
        })  # fmt: skip
    return out
