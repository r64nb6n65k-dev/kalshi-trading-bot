"""Draw the chart Claude looks at: like a trader's screen, as a PNG.

Main panel: the last ~90 one-minute candles plus the live price, the Kalshi
TARGET line, today's VWAP with its 1 and 2 standard-deviation bands, and volume
bars underneath. Side panels: 15-minute and 1-hour candles for the bigger trend,
with the target line on them too. Pure Pillow, no plotting library needed.
"""

from __future__ import annotations

import io
import math
from datetime import UTC, datetime
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from kalshi_bot.weather.analyst import Candle, Charts

W, H = 1400, 860
BG = (13, 17, 23)
GRID = (40, 46, 54)
TEXT = (230, 237, 243)
DIM = (139, 148, 158)
UP = (38, 166, 154)
DOWN = (239, 83, 80)
TARGET = (88, 166, 255)
VWAP = (255, 167, 38)
BAND = (120, 120, 140)
LIVE = (255, 255, 255)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def _vwap_series(m1: Sequence[Candle], now: datetime) -> list[tuple[int, float, float]]:
    """(time, vwap, sd) for each of today's 1-minute candles (UTC day)."""
    day = int(now.timestamp()) - int(now.timestamp()) % 86400
    out, pv, v, pv2 = [], 0.0, 0.0, 0.0
    for c in m1:
        if c.t < day or c.v <= 0:
            continue
        tp = (c.h + c.l + c.c) / 3
        pv += tp * c.v
        v += c.v
        pv2 += tp * tp * c.v
        vw = pv / v
        out.append((c.t, vw, math.sqrt(max(pv2 / v - vw * vw, 0.0))))
    return out


class _Panel:
    def __init__(self, x0: int, y0: int, x1: int, y1: int, lo: float, hi: float,
                 n: int) -> None:  # fmt: skip
        pad = (hi - lo) * 0.06 or 1.0
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.lo, self.hi, self.n = lo - pad, hi + pad, max(n, 1)

    def y(self, p: float) -> float:
        return self.y1 - (p - self.lo) / (self.hi - self.lo) * (self.y1 - self.y0)

    def x(self, i: float) -> float:
        return self.x0 + (i + 0.5) * (self.x1 - self.x0) / self.n

    @property
    def cw(self) -> float:
        return max(1.0, (self.x1 - self.x0) / self.n * 0.7)


def _candles(d: ImageDraw.ImageDraw, p: _Panel, cs: Sequence[Candle]) -> None:
    for i, c in enumerate(cs):
        col = UP if c.c >= c.o else DOWN
        x = p.x(i)
        d.line([(x, p.y(c.h)), (x, p.y(c.l))], fill=col, width=1)
        top, bot = p.y(max(c.o, c.c)), p.y(min(c.o, c.c))
        d.rectangle([x - p.cw / 2, top, x + p.cw / 2, max(bot, top + 1)], fill=col)


def _hline(d: ImageDraw.ImageDraw, p: _Panel, price: float, col: tuple[int, int, int],
           dash: int = 0, width: int = 1) -> None:  # fmt: skip
    if not p.lo <= price <= p.hi:
        return
    y = p.y(price)
    if not dash:
        d.line([(p.x0, y), (p.x1, y)], fill=col, width=width)
        return
    x = p.x0
    while x < p.x1:
        d.line([(x, y), (min(x + dash, p.x1), y)], fill=col, width=width)
        x += dash * 2


def _axis(d: ImageDraw.ImageDraw, p: _Panel, f: ImageFont.ImageFont, ticks: int = 6) -> None:
    for k in range(ticks + 1):
        price = p.lo + (p.hi - p.lo) * k / ticks
        y = p.y(price)
        d.line([(p.x0, y), (p.x1, y)], fill=GRID)
        d.text((p.x1 + 6, y - 7), f"{price:,.0f}", fill=DIM, font=f)


def render(ch: Charts, now: datetime, target: float, secs_left: float,
           up_ask: int | None = None, down_ask: int | None = None) -> bytes:  # fmt: skip
    """PNG bytes of the trader's-eye chart."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    f12, f14, f18 = _font(13), _font(15), _font(20)
    live = ch.price

    # --- main panel: last 90 one-minute candles + live price -------------
    m1 = list(ch.m1[-90:])
    vw = {t: (v, s) for t, v, s in _vwap_series(ch.m1, now)}
    prices = [c.h for c in m1] + [c.l for c in m1] + [target, live]
    p = _Panel(20, 60, 940, 600, min(prices), max(prices), len(m1) + 2)
    _axis(d, p, f12)
    pts = [(p.x(i), vw[c.t]) for i, c in enumerate(m1) if c.t in vw]
    for k, col, w in ((2, BAND, 1), (1, BAND, 1), (0, VWAP, 2)):
        for sign in ((1, -1) if k else (1,)):
            line = [(x, p.y(v + sign * k * s)) for x, (v, s) in pts]
            line = [(x, y) for x, y in line if p.y0 <= y <= p.y1]
            if len(line) > 1:
                d.line(line, fill=col, width=w)
    _candles(d, p, m1)
    _hline(d, p, target, TARGET, dash=10, width=2)
    d.text((p.x0 + 6, p.y(target) - 20), f"TARGET {target:,.2f}", fill=TARGET, font=f14)
    lx = p.x(len(m1))
    d.ellipse([lx - 5, p.y(live) - 5, lx + 5, p.y(live) + 5], fill=LIVE)
    d.text((lx - 120, p.y(live) - 26), f"live {live:,.2f}", fill=LIVE, font=f14)
    # time labels every 15 minutes
    for i, c in enumerate(m1):
        if c.t % 900 == 0:
            d.line([(p.x(i), p.y0), (p.x(i), p.y1)], fill=GRID)
            lbl = datetime.fromtimestamp(c.t, UTC).strftime("%H:%M")
            d.text((p.x(i) - 16, 760), lbl, fill=DIM, font=f12)

    # --- volume under the main panel --------------------------------------
    vmax = max((c.v for c in m1), default=1.0) or 1.0
    for i, c in enumerate(m1):
        h = (c.v / vmax) * 130
        x = p.x(i)
        d.rectangle([x - p.cw / 2, 750 - h, x + p.cw / 2, 750],
                    fill=UP if c.c >= c.o else DOWN)  # fmt: skip
    d.text((p.x0, 612), "volume (1-min)", fill=DIM, font=f12)

    # --- side panels: 15-minute and 1-hour ---------------------------------
    for (label, cs, y0, y1) in (("15-minute", ch.m15[-48:], 60, 400),
                                ("1-hour", ch.h1[-48:], 450, 790)):  # fmt: skip
        cs = list(cs)
        if not cs:
            continue
        ps = [c.h for c in cs] + [c.l for c in cs] + [target]
        sp = _Panel(1010, y0 + 24, 1310, y1, min(ps), max(ps), len(cs))
        _axis(d, sp, f12, 4)
        _candles(d, sp, cs)
        _hline(d, sp, target, TARGET, dash=6)
        d.text((1010, y0), f"BTC {label}", fill=TEXT, font=f14)

    # --- header --------------------------------------------------------------
    gap = live - target
    head = (f"BTC 1-minute   {secs_left / 60:.1f} min left   live {live:,.2f}   "
            f"target {target:,.2f} ({gap:+,.2f})")  # fmt: skip
    d.text((20, 18), head, fill=TEXT, font=f18)
    if up_ask is not None or down_ask is not None:
        d.text((20, 800), f"Kalshi now: Up {up_ask}c / Down {down_ask}c", fill=DIM, font=f14)
    d.text((20, 830), "orange = VWAP, grey = VWAP bands, blue dashed = target, "
                      "white dot = live price", fill=DIM, font=f12)  # fmt: skip

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
