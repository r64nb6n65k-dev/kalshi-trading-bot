"""AI chart analyst: Claude studies the charts like a trader at the screen.

Several times per 15-minute Bitcoin market the bot gathers what a trader
would look at, across four timeframes:

* 1-minute candles for the last 3 hours (with volume)
* 15-minute candles for the last ~3 days
* 1-hour candles for the last ~12 days
* 4-hour candles for the last ~12 days (built from the hourly ones)

plus today's VWAP and its bands, swing highs and lows on each timeframe
(where price turned before: support and resistance), whether volume is
building, and the Kalshi market itself (target price, time left, what Up and
Down cost). It sends all of that to Claude with one job: read the charts the
way a trader would and say how likely this market is to finish Up, and why.

Every call is logged with its reasoning. On paper the bot bets 10 contracts
only when Claude and Kalshi's price disagree by at least ``ai_edge_cents``,
and the dashboard keeps score: is Claude more right than Kalshi's price?
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Sequence

COINBASE = "https://api.exchange.coinbase.com/products/{p}/candles"
ANTHROPIC = "https://api.anthropic.com/v1/messages"
PRODUCTS = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "XRP": "XRP-USD",
            "DOGE": "DOGE-USD"}  # fmt: skip


@dataclass(slots=True)
class Candle:
    t: int  # unix seconds (start)
    o: float
    h: float
    l: float  # noqa: E741
    c: float
    v: float


async def fetch_candles(http: Any, asset: str, granularity: int, count: int,
                        now: datetime) -> list[Candle]:  # fmt: skip
    """Finished candles from Coinbase's public API, oldest first (max 300 per call)."""
    product = PRODUCTS[asset]
    end = int(now.timestamp() // granularity) * granularity
    start = end - min(count, 300) * granularity
    resp = await http.get(
        COINBASE.format(p=product),
        params={"granularity": granularity,
                "start": datetime.fromtimestamp(start, UTC).isoformat(),
                "end": datetime.fromtimestamp(end, UTC).isoformat()},
        timeout=10.0,
    )  # fmt: skip
    data = resp.json()
    if not isinstance(data, list):
        raise RuntimeError(f"Coinbase candles: {str(data)[:120]}")
    out = []
    for row in data:  # [time, low, high, open, close, volume]
        t, low, high, o, c, v = (float(x) for x in row[:6])
        if t < end:  # finished only
            out.append(Candle(int(t), o, high, low, c, v))
    return sorted(out, key=lambda x: x.t)


def group(candles: Sequence[Candle], seconds: int) -> list[Candle]:
    """Combine candles into bigger ones (e.g. 1h -> 4h, aligned to UTC)."""
    out: list[Candle] = []
    for c in candles:
        start = c.t - c.t % seconds
        if out and out[-1].t == start:
            b = out[-1]
            b.h, b.l, b.c, b.v = max(b.h, c.h), min(b.l, c.l), c.c, b.v + c.v
        else:
            out.append(Candle(start, c.o, c.h, c.l, c.c, c.v))
    return out


def vwap_bands(one_min: Sequence[Candle], now: datetime) -> dict[str, float] | None:
    """Today's (UTC) VWAP with 1 and 2 standard-deviation bands."""
    day = int(now.timestamp()) - int(now.timestamp()) % 86400
    today = [c for c in one_min if c.t >= day and c.v > 0]
    vol = sum(c.v for c in today)
    if not today or vol <= 0:
        return None
    typ = [(c.h + c.l + c.c) / 3 for c in today]
    vw = sum(p * c.v for p, c in zip(typ, today, strict=True)) / vol
    var = sum(c.v * (p - vw) ** 2 for p, c in zip(typ, today, strict=True)) / vol
    sd = math.sqrt(var)
    return {"vwap": vw, "upper1": vw + sd, "lower1": vw - sd,
            "upper2": vw + 2 * sd, "lower2": vw - 2 * sd}  # fmt: skip


def swings(candles: Sequence[Candle], k: int = 3, keep: int = 6) -> dict[str, list[float]]:
    """Recent swing highs/lows: candles higher (lower) than the k on each side."""
    highs, lows = [], []
    for i in range(k, len(candles) - k):
        win = candles[i - k: i + k + 1]
        if candles[i].h == max(c.h for c in win):
            highs.append(round(candles[i].h, 2))
        if candles[i].l == min(c.l for c in win):
            lows.append(round(candles[i].l, 2))
    return {"swing_highs": highs[-keep:], "swing_lows": lows[-keep:]}


def volume_note(candles: Sequence[Candle], recent: int = 5, base: int = 30) -> str:
    if len(candles) < recent + base:
        return "not enough candles"
    r = sum(c.v for c in candles[-recent:]) / recent
    b = sum(c.v for c in candles[-recent - base: -recent]) / base
    if b <= 0:
        return "no volume"
    up = sum(c.v for c in candles[-recent:] if c.c >= c.o)
    dn = sum(c.v for c in candles[-recent:] if c.c < c.o)
    return (f"last {recent} candles average {r / b:.1f}x the {base} before; "
            f"buying {up:.2f} vs selling {dn:.2f}")  # fmt: skip


def table(candles: Sequence[Candle], fmt: str) -> str:
    rows = ["time,open,high,low,close,volume"]
    for c in candles:
        t = datetime.fromtimestamp(c.t, UTC).strftime(fmt)
        rows.append(f"{t},{c.o:.2f},{c.h:.2f},{c.l:.2f},{c.c:.2f},{c.v:.3f}")
    return "\n".join(rows)


@dataclass(slots=True)
class Charts:
    asset: str
    m1: list[Candle]
    m15: list[Candle]
    h1: list[Candle]
    h4: list[Candle] = field(default_factory=list)
    live: float | None = None  # price right now (the minute still forming)

    @property
    def price(self) -> float:
        return self.live if self.live else self.m1[-1].c


async def fetch_live(http: Any, asset: str) -> float | None:
    """Latest trade price from Coinbase (not just the last finished minute)."""
    try:
        resp = await http.get(COINBASE.format(p=PRODUCTS[asset]).replace("/candles", "/ticker"),
                              timeout=5.0)  # fmt: skip
        p = float(resp.json()["price"])
        return p if p > 0 else None
    except Exception:  # noqa: BLE001 - fall back to the last finished candle
        return None


async def gather(http: Any, asset: str, now: datetime) -> Charts:
    m1 = await fetch_candles(http, asset, 60, 300, now)
    m15 = await fetch_candles(http, asset, 900, 300, now)
    h1 = await fetch_candles(http, asset, 3600, 300, now)
    if not m1:
        raise RuntimeError("no 1-minute candles")
    live = await fetch_live(http, asset)  # last, so it's as fresh as possible
    return Charts(asset, m1, m15, h1, group(h1, 14400), live)


SYSTEM = """You are an experienced short-term crypto trader. You are looking at \
the same charts a trader would have on their screen (1-minute, 15-minute, 1-hour \
and 4-hour), with volume and today's VWAP bands. Study them properly: the trend \
on each timeframe and whether they agree, support and resistance (levels where \
price turned before, round numbers, VWAP bands), whether volume is building or \
fading and on which side, rejections and wicks, momentum, exhaustion, and how \
the current move is developing. Then judge one question: will the price at the \
end of this Kalshi market be ABOVE the target price?

Be honest and calibrated: if the charts don't give a real read, say ~50. \
Don't just restate how far price is from the target; weigh the structure. \
Reply with ONLY a JSON object, no other text:
{"p_up": <0-100, chance it finishes above the target>,
 "call": "up" | "down" | "no read",
 "key_levels": [<important prices>],
 "conditions": "trending" | "choppy",
 "reasoning": "<3-6 plain-English sentences a beginner can follow>"}
"conditions": say "choppy" when price is chopping back and forth without a clear \
direction, reversing often, or drifting on thin volume near the target; say \
"trending" when there is a clear direction with follow-through."""


def build_prompt(ch: Charts, now: datetime, target: float, secs_left: float,
                 up_ask: int | None, down_ask: int | None) -> str:  # fmt: skip
    vw = vwap_bands(ch.m1, now)
    vw_txt = ", ".join(f"{k} {v:.2f}" for k, v in vw.items()) if vw else "not enough data"
    parts = [
        f"Asset: {ch.asset}. Now: {now:%Y-%m-%d %H:%M:%S} UTC.",
        f"Kalshi market: finishes Up if {ch.asset} is above {target:.2f} at the end, "
        f"{secs_left / 60:.1f} minutes from now. LIVE price right now: {ch.price:.2f} "
        f"({ch.price - target:+.2f} vs target). The last finished 1-minute candle closed at "
        f"{ch.m1[-1].c:.2f}; use the live price for where BTC is now.",
        f"Kalshi prices: Up costs {up_ask}c, Down costs {down_ask}c "
        "(do NOT copy these; give your own read).",
        f"Today's VWAP: {vw_txt}.",
        f"Volume (1-min): {volume_note(ch.m1)}.",
        f"Chop check (last 30 min): {json.dumps(chop_stats(ch.m1, ch.price, target))} "
        "(efficiency near 0 = back and forth, 1 = straight line).",
        f"Volume (15-min): {volume_note(ch.m15, 4, 24)}.",
        "Swing levels:",
        f"  1-min (last 3h): {json.dumps(swings(ch.m1[-180:]))}",
        f"  15-min: {json.dumps(swings(ch.m15[-96:]))}",
        f"  1-hour: {json.dumps(swings(ch.h1[-168:]))}",
        f"  4-hour: {json.dumps(swings(ch.h4, k=2))}",
        "\n4-HOUR CANDLES:\n" + table(ch.h4[-60:], "%m-%d %H:%M"),
        "\n1-HOUR CANDLES (last 3 days):\n" + table(ch.h1[-72:], "%m-%d %H:%M"),
        "\n15-MINUTE CANDLES (last 24h):\n" + table(ch.m15[-96:], "%m-%d %H:%M"),
        "\n1-MINUTE CANDLES (last 3 hours):\n" + table(ch.m1[-180:], "%H:%M"),
    ]
    return "\n".join(parts)


@dataclass(slots=True)
class Call:
    p_up: float
    call: str
    reasoning: str
    key_levels: list[Any]
    cost_cents: float
    conditions: str = ""  # Claude's label: "trending" or "choppy"


def chop_stats(m1: Sequence[Candle], price: float, target: float) -> dict[str, float]:
    """How choppy is it right now? (numbers the bot can check without Claude)

    efficiency: over the last 30 one-minute candles, how far price got compared with
      how far it travelled (1.0 = straight line, near 0 = back and forth, going nowhere).
    volume_x: last 5 minutes' volume compared with the 30 minutes before.
    gap: dollars between the live price and the target.
    """
    closes = [c.c for c in m1[-31:]]
    path = sum(abs(b - a) for a, b in zip(closes, closes[1:], strict=False))
    eff = abs(closes[-1] - closes[0]) / path if path > 0 else 0.0
    recent = sum(c.v for c in m1[-5:]) / 5 if len(m1) >= 5 else 0.0
    base = sum(c.v for c in m1[-35:-5]) / 30 if len(m1) >= 35 else 0.0
    return {"efficiency": round(eff, 2), "volume_x": round(recent / base, 2) if base else 1.0,
            "gap": round(abs(price - target), 2)}  # fmt: skip


def parse_reply(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:120]}")
    data = json.loads(m.group(0))
    p = float(data["p_up"])
    if not 0 <= p <= 100:
        raise ValueError(f"p_up out of range: {p}")
    return data


# rough $ per million tokens (input, output); used only for the daily spending cap
PRICES = {"opus": (5.0, 25.0), "sonnet": (3.0, 15.0), "haiku": (1.0, 5.0)}


def cost_cents(model: str, usage: dict[str, Any]) -> float:
    pin, pout = next((v for k, v in PRICES.items() if k in model), PRICES["opus"])
    return 100 * (int(usage.get("input_tokens", 0)) * pin
                  + int(usage.get("output_tokens", 0)) * pout) / 1e6  # fmt: skip


async def ask_claude(http: Any, api_key: str, model: str, prompt: str) -> Call:
    resp = await http.post(
        ANTHROPIC,
        headers={"x-api-key": api_key, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"},
        json={"model": model, "max_tokens": 900, "system": SYSTEM,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=90.0,
    )  # fmt: skip
    body = resp.json()
    if resp.status_code != 200:
        raise RuntimeError(f"Claude API {resp.status_code}: {str(body)[:200]}")
    text = "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text")
    data = parse_reply(text)
    return Call(
        p_up=float(data["p_up"]),
        call=str(data.get("call", "")),
        reasoning=str(data.get("reasoning", ""))[:1200],
        key_levels=list(data.get("key_levels") or [])[:8],
        cost_cents=cost_cents(model, body.get("usage") or {}),
        conditions=str(data.get("conditions", "")).strip().lower(),
    )


def ai_scoreboard(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Was Claude more right than Kalshi's price? (Brier score: lower is better.)"""
    rows = [r for r in rows if r.get("p_up") is not None]  # Claude calls only
    done = [r for r in rows if r.get("result") in ("yes", "no") and r.get("up_ask")]
    out: dict[str, Any] = {"calls": len(rows), "settled": len(done)}
    if not done:
        return out
    ai = sum((float(r["p_up"]) / 100 - (r["result"] == "yes")) ** 2 for r in done) / len(done)
    mk = sum((float(r["up_ask"]) / 100 - (r["result"] == "yes")) ** 2 for r in done) / len(done)
    right = sum((float(r["p_up"]) >= 50) == (r["result"] == "yes") for r in done)
    out.update(ai_error=round(ai, 4), kalshi_error=round(mk, 4),
               ai_beats_kalshi=ai < mk, ai_right_pct=round(100 * right / len(done), 1))
    return out
