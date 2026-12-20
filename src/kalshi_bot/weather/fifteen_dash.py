# ruff: noqa: E501  (the page markup below is easier to read unwrapped)
"""Dashboard for the 15-minute plan: money, open bets, closed trades, markets now.

Each 15-minute market is one trade (the plan buys at most once per market),
so trades are built by grouping the order and settle log rows by ticker.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from kalshi_bot.weather.fees import fee_cents
from kalshi_bot.weather.fifteen import is_fifteen
from kalshi_bot.weather.separation import grid
from kalshi_bot.weather.trend import split

if TYPE_CHECKING:
    from kalshi_bot.weather.engine import WeatherEngine

SHOW_TZ = ZoneInfo("America/Chicago")
ET = ZoneInfo("America/New_York")

NAMES = {
    "BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana", "XRP": "XRP", "DOGE": "Dogecoin",
    "HYPE": "Hyperliquid", "BNB": "BNB", "ZEC": "Zcash", "ADA": "Cardano", "BCH": "Bitcoin Cash",
    "WTI": "Oil (WTI)", "BRENT": "Oil (Brent)", "NATGAS": "Natural gas", "GOLD": "Gold",
    "SILVER": "Silver", "COPPER": "Copper", "10YRRATE": "10-yr Treasury rate",
    "30YRRATE": "30-yr Treasury rate", "2YRRATE": "2-yr Treasury rate",
    "EURUSD": "Euro vs dollar", "USDCAD": "Dollar vs Canadian $", "USDJPY": "Dollar vs yen",
    "GBPUSD": "Pound vs dollar", "CRYPTOLEAD": "Top crypto", "INX": "S&P 500",
    "NASDAQ100": "Nasdaq 100",
}  # fmt: skip


def market_name(ticker: str) -> str:
    """'KXBTC15M-...' -> 'Bitcoin'; 'KXCRYPTOLEAD15M-...-SOL' -> 'Top crypto: SOL'."""
    parts = ticker.split("-")
    core = parts[0].upper().removeprefix("KX").removesuffix("15M")
    name = NAMES.get(core, core)
    if len(parts) > 2 and parts[-1].isalpha():
        name += f": {parts[-1]}"
    return name


def side_label(ticker: str, side: str) -> str:
    """Up/down markets: YES = UP, NO = DOWN. Others keep YES/NO."""
    parts = ticker.split("-")
    if len(parts) > 2 and parts[-1].isalpha():
        return side.upper()
    return "UP" if side == "yes" else "DOWN"


def window_end(ticker: str) -> datetime | None:
    """'KXBTC15M-26DEC160300-00' -> 3:00 AM New York time on Dec 16, 2026."""
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})(\d{2})(\d{2})", ticker)
    if not m:
        return None
    try:
        local = datetime.strptime("".join(m.groups()), "%y%b%d%H%M")
    except ValueError:
        return None
    return local.replace(tzinfo=ET)


def _clock(dt: datetime | None) -> str:
    if dt is None:
        return ""
    return dt.astimezone(SHOW_TZ).strftime("%-I:%M %p")


def build_trades(
    rows: list[dict[str, Any]], open_tickers: set[str], fee_rate: float
) -> list[dict[str, Any]]:
    """One entry per trade (a buy and the sells that close it), newest first.

    A market can hold several trades (a scalp, then a trend dip...). Each one is
    its own entry under the setup that made it, so a setup's totals only hold
    its own trades.
    """
    entries: list[dict[str, Any]] = []
    cur: dict[str, dict[str, Any]] = {}

    def fresh(ticker: str, when: Any) -> dict[str, Any]:
        e = {
            "ticker": ticker, "name": market_name(ticker), "ends": _clock(window_end(ticker)),
            "method": "", "side": "", "bought": 0, "cost": 0, "sold": 0, "sold_cents": 0,
            "fees": 0, "gross": 0, "exits": [], "settled": None, "t": when,
            "if_held": None, "path": [], "lowest": None, "lowest_secs_left": None,
            "entry_moves": None, "entry_pct": None,
        }  # fmt: skip
        entries.append(e)
        cur[ticker] = e
        return e

    for r in sorted(rows, key=lambda r: str(r.get("t", ""))):
        ticker = str(r.get("ticker", ""))
        if not is_fifteen(ticker):
            continue
        t = cur.get(ticker) or fresh(ticker, r.get("t"))
        if r.get("type") == "order":
            n, price = int(r.get("filled") or 0), int(r.get("fill_price") or 0)
            if n <= 0:
                continue
            reason = str(r.get("reason", ""))
            if r.get("action") == "buy":
                if t["bought"] and (t["sold"] >= t["bought"] or t["settled"] is not None):
                    t = fresh(ticker, r.get("t"))  # the last trade here is closed: a new one
                t["method"] = (
                    "Scalp" if reason.startswith("scalp")
                    else "Momentum" if reason.startswith("momentum")
                    else "Trend dip" if reason.startswith("trend dip")
                    else "Underdog" if reason.startswith("trend underdog")
                    else "25¢" if reason.startswith("25c")
                    else "95¢"
                )  # fmt: skip
                t["raw_side"] = str(r.get("side", ""))
                t["side"] = side_label(ticker, t["raw_side"])
                t["bought"] += n
                t["cost"] += n * price
                t["t"] = r.get("t")
            else:
                t["sold"] += n
                t["sold_cents"] += n * price
                kind = reason.split(":")[0].split(",")[0]
                t["exits"].append(f"{n} @ {price}¢ ({kind})")
            t["fees"] += fee_cents(price, n, fee_rate)
        elif r.get("type") == "path":
            t["path"] = r.get("path") or []
            t["lowest"] = r.get("lowest")
            t["lowest_secs_left"] = r.get("lowest_secs_left")
            t["entry_moves"] = r.get("entry_moves")
            t["entry_pct"] = r.get("entry_pct")
        elif r.get("type") == "stopcheck":
            t["if_held"] = {
                "won": bool(r.get("would_have_won")),
                "if_held_cents": int(r.get("if_held_cents") or 0),
                "helped_cents": int(r.get("selling_helped_cents") or 0),
            }
        elif r.get("type") == "settle":
            t["gross"] += int(r.get("pnl") or 0)
            if r.get("result") in ("yes", "no"):
                t["settled"] = r.get("result")
    out: list[dict[str, Any]] = []
    for t in entries:
        if not t["bought"]:
            continue
        t["paid"] = round(t["cost"] / t["bought"])
        t["sold_avg"] = round(t["sold_cents"] / t["sold"]) if t["sold"] else None
        held = t["bought"] - t["sold"]
        latest = cur.get(t["ticker"]) is t
        if latest and t["ticker"] in open_tickers and t["settled"] is None and held > 0:
            t["status"] = "open"
            t["result"] = "Open" if not t["sold"] else f"Open ({held} left)"
            t["pnl"] = None
        else:
            t["pnl"] = t["gross"] - t["fees"]
            if t["settled"] is None:
                t["status"] = "sold"
                t["result"] = "Sold " + ", ".join(t["exits"])
            else:
                won = t.get("raw_side") == t["settled"]
                t["status"] = "won" if won else "lost"
                t["result"] = ("Won at settlement" if won else "Lost at settlement") + (
                    f" (after selling {t['sold']})" if t["sold"] else ""
                )
        out.append(t)
    out.sort(key=lambda t: str(t["t"]), reverse=True)
    return out


def storage_status(data_dir: Path) -> dict[str, Any]:
    """Is the history on a Railway volume, or wiped on every deploy?"""
    volume = os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
    persistent = volume is not None and data_dir.resolve().is_relative_to(Path(volume).resolve())
    return {"path": str(data_dir), "volume": volume, "persistent": persistent}


def _tally(trades: list[dict[str, Any]]) -> dict[str, Any]:
    done = [t for t in trades if t["pnl"] is not None]
    return {
        "trades": len(done),
        "wins": sum(1 for t in done if t["pnl"] > 0),
        "losses": sum(1 for t in done if t["pnl"] <= 0),
        "pnl_cents": sum(t["pnl"] for t in done),
    }


def sell_checks(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Did selling early help? Per exit kind (stop loss / take profit / ...)."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.get("type") != "stopcheck" or not is_fifteen(str(r.get("ticker", ""))):
            continue
        kind = str(r.get("exit") or "sold")
        x = out.setdefault(kind, {"checked": 0, "would_have_won": 0, "helped_cents": 0})
        x["checked"] += 1
        x["would_have_won"] += 1 if r.get("would_have_won") else 0
        x["helped_cents"] += int(r.get("selling_helped_cents") or 0)
    return out


STOP_LEVELS = (90, 85, 80, 75, 70, 60, 50, 40, 30)


def stop_lab(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What each stop level would have done to the 95c trades held to the end.

    A stop sells at the first recorded bid at or below the level (so a price
    that jumps from 90c to 60c sells at 60c, like a real stop would).
    """
    trades = [
        r for r in rows
        if r.get("type") == "path" and r.get("method") == "95c" and r.get("won") is not None
        and r.get("path")
    ]  # fmt: skip
    levels = []
    for level in STOP_LEVELS:
        stopped = won_anyway = effect = 0
        for r in trades:
            n, paid = int(r.get("contracts") or 0), int(r.get("paid") or 0)
            hit = next((bid for _, bid in r["path"] if bid <= level), None)
            if hit is None:
                continue
            stopped += 1
            won_anyway += 1 if r["won"] else 0
            held = (100 - paid if r["won"] else -paid) * n
            effect += (hit - paid) * n - held
        levels.append({"level": level, "stopped": stopped, "won_anyway": won_anyway,
                       "effect_cents": effect})  # fmt: skip
    return {
        "trades": len(trades),
        "won": sum(1 for r in trades if r["won"]),
        "levels": levels,
    }


def comeback_summary(rows: list[dict[str, Any]], engine: WeatherEngine) -> dict[str, Any]:
    """The comeback test: trailing side bought cheap, held to the end."""
    done = [r for r in rows if r.get("type") == "comeback"]
    done.sort(key=lambda r: str(r.get("t", "")), reverse=True)
    waiting = sum(
        1 for p in engine.fifteen_plans.values() if p.comeback is not None and not p.recorded
    )
    ws = engine.ws
    return {
        "on": ws.comeback,
        "rule": f"${ws.comeback_stake_cents / 100:,.0f} on the side behind, "
        f"{ws.comeback_min_moves:g}-{ws.comeback_max_moves:g} moves behind, "
        f"{ws.comeback_max_price}¢ or less, last 5 min",
        "trades": len(done),
        "wins": sum(1 for r in done if r.get("won")),
        "pnl_cents": sum(int(r.get("pnl") or 0) for r in done),
        "staked_cents": sum(int(r.get("price") or 0) * int(r.get("contracts") or 0) for r in done),
        "waiting": waiting,
        "recent": [
            {
                "name": market_name(str(r["ticker"])), "ends": _clock(window_end(str(r["ticker"]))),
                "side": side_label(str(r["ticker"]), str(r.get("side"))), "price": r.get("price"),
                "contracts": r.get("contracts"), "moves": r.get("moves"),
                "secs_left": r.get("secs_left"), "won": r.get("won"), "pnl": r.get("pnl"),
            }
            for r in done[:30]
        ],
    }  # fmt: skip


def trend_check(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """95c trades and comeback tests, split by 1h / 4h trend (record only)."""
    late = [
        r for r in rows
        if r.get("type") == "path" and r.get("method") == "95c" and r.get("won") is not None
        and "with_1h" in r
    ]  # fmt: skip
    cb = [r for r in rows if r.get("type") == "comeback" and "with_1h" in r]
    return {
        name: {w: split(group, f"with_{w}") for w in ("1h", "4h")}
        for name, group in (("late", late), ("comeback", cb))
    } | {"late_n": len(late), "comeback_n": len(cb)}


def _on_list(ticker: str, coins: list[str]) -> bool:
    series = ticker.split("-")[0].upper().removeprefix("KX").removesuffix("15M")
    return not coins or series in coins


MOOD_WORDS = {"up": "📈 Uptrend", "down": "📉 Downtrend", "chop": "〰️ Choppy",
              "danger": "⚠️ Careful"}  # fmt: skip


def chart_moods(engine: WeatherEngine, now: datetime) -> list[dict[str, Any]]:
    """What the bot sees on each coin's chart right now."""
    out = []
    for asset in engine.ws.setup_markets or sorted(engine.chart_history.bars):
        r = engine.chart_history.read(asset, now, engine._chart_rules())
        if r is None:
            continue
        out.append({
            "coin": asset, "mood": MOOD_WORDS.get(r.mood, r.mood), "why": r.why,
            "price": r.price, "vwap": r.vwap, "trend": r.trend,
            "minutes": len(engine.chart_history.bars.get(asset, ())),
        })  # fmt: skip
    return out


def held_now(engine: WeatherEngine) -> dict[str, tuple[int, int]]:
    """15-minute contracts held right now: ticker -> (signed count, cost in cents).

    Paper trades live in the paper ledger. Live ones don't: they come from
    Kalshi's own positions, plus a buy so new Kalshi's list doesn't show it yet.
    """
    if engine.mode != "live":
        return {t: (p.count, p.cost_cents) for t, p in engine.ledger.positions.items()
                if is_fifteen(t)}  # fmt: skip
    out = {
        p["ticker"]: (p["count"], p["cost_cents"])
        for p in (engine.live_account or {}).get("positions", []) if is_fifteen(p["ticker"])
    }  # fmt: skip
    for t, plan in list(engine.fifteen_plans.items()):
        if plan.count > 0 and plan.side is not None and t not in out:
            sign = 1 if plan.side.value == "yes" else -1
            out[t] = (sign * plan.count, plan.entry * plan.count)
    return out


def build_fifteen_data(engine: WeatherEngine) -> dict[str, Any]:
    from kalshi_bot.weather.dashboard import recent_rows

    now = datetime.now(UTC)
    rows = recent_rows(
        engine.datalog.dir, {"order", "settle", "stopcheck", "path", "comeback"}, max_files=10_000
    )
    held = held_now(engine)
    trades = build_trades(rows, set(held), engine.ws.fee_rate)
    today = now.astimezone(SHOW_TZ).date().isoformat()
    todays = [
        t for t in trades
        if datetime.fromisoformat(str(t["t"])).astimezone(SHOW_TZ).date().isoformat() == today
    ]  # fmt: skip
    plans = engine.fifteen_plans
    open_bets = []
    for ticker, (count, cost) in held.items():
        p = plans.get(ticker)
        end = p.close_time if p else window_end(ticker)
        left = None if end is None else (end - now).total_seconds() / 60
        open_bets.append({
            "ticker": ticker, "name": market_name(ticker), "ends": _clock(end),
            "side": side_label(ticker, "yes" if count > 0 else "no"),
            "count": abs(count), "paid": round(cost / abs(count)),
            "cost_cents": cost,
            "method": {"dip": "25¢", "late": "95¢", "scalp": "Scalp", "momo": "Momentum",
                       "pullback": "Trend dip", "underdog": "Underdog"}.get(p.leg, "")
            if p and p.leg else "",  # fmt: skip
            "bid": p.bid if p else None,
            "min_left": None if left is None else round(left, 1),
            "status": "waiting for Kalshi's result" if left is not None and left <= 0
            else (p.note if p else ""),
        })  # fmt: skip
    open_bets.sort(key=lambda b: b["min_left"] if b["min_left"] is not None else 1e9)
    markets = [
        {
            "name": market_name(p.ticker), "ends": _clock(p.close_time),
            "min_left": round((p.close_time - now).total_seconds() / 60, 1),
            "trend": p.trend, "note": p.note or "watching",
            "traded": bool(p.leg),
        }
        for p in sorted(plans.values(), key=lambda p: (p.close_time, p.ticker))
        if p.close_time > now and (p.leg or _on_list(p.ticker, engine.ws.setup_markets))
    ]  # fmt: skip
    status = engine.fifteen_status or {}
    checked = status.get("checked_at")
    age = None
    if checked:
        age = round((now - datetime.fromisoformat(checked)).total_seconds())
    return {
        "mode": engine.mode,
        "checked_ago_s": age,
        "error": status.get("error") or engine.last_error,
        "today": _tally(todays),
        "all_time": _tally(trades),
        "since": min((str(t["t"]) for t in trades), default=None),
        "storage": storage_status(engine.data_dir),
        "methods": {
            m: _tally([t for t in trades if t["method"] == m])
            for m in ("Scalp", "Momentum", "Trend dip", "Underdog", "95¢", "25¢")
        },
        "in_play_cents": sum(b["cost_cents"] for b in open_bets),
        "sell_checks": sell_checks(rows),
        "stop_lab": stop_lab(rows),
        "separation": grid(engine.market_log.read()),
        "comeback": comeback_summary(rows, engine),
        "trend_check": trend_check(rows),
        "stop_on": engine.ws.fifteen_use_stop_loss,
        "waiting_checks": len(engine.fifteen_watch),
        "open": open_bets,
        "closed": [t for t in trades if t["status"] != "open"][:20],
        "markets": markets,
        "charts": chart_moods(engine, now),
        "settings": {
            "Scalp": ("" if engine.ws.scalp else "SWITCHED OFF · ")
            + (f"{'/'.join(engine.ws.scalp_markets)} only · " if engine.ws.scalp_markets else "")
            + f"not in the last {engine.ws.scalp_no_entry_seconds / 60:g} min · "
            + f"choppy ({engine.ws.scalp_min_swings}+ swings of {engine.ws.scalp_swing}¢ in "
            f"{engine.ws.scalp_window_seconds / 60:g} min): ${engine.ws.scalp_stake_cents / 100:,.0f}"
            f" at {engine.ws.scalp_max_price}¢ or less, sell +{engine.ws.scalp_take_profit}¢, "
            f"bail {engine.ws.scalp_bail}¢ below",
            "Underdog": ("" if engine.ws.underdog else "SWITCHED OFF · ")
            + (f"{'/'.join(engine.ws.underdog_markets)} only · " if engine.ws.underdog_markets else "")
            + ("PAPER ONLY while live · " if engine.ws.underdog_paper_only and engine.mode == "live"
               else "")
            + f"30-min trend {engine.ws.underdog_min_trend:g}+ but the coin sits just past the line, "
            f"so the trend's side is cheap: ${engine.ws.underdog_stake_cents / 100:,.0f} on it at "
            f"{engine.ws.underdog_min_price}-{engine.ws.underdog_max_price}¢ with "
            f"{engine.ws.underdog_min_left_seconds / 60:g}+ min left, sell "
            f"+{engine.ws.underdog_take_profit}¢, bail {engine.ws.underdog_bail}¢ below · 1 per market",
            "Trend dip": ("" if engine.ws.pullback else "SWITCHED OFF · ")
            + (f"{'/'.join(engine.ws.pullback_markets)} only · " if engine.ws.pullback_markets else "")
            + f"chart trending (above/below VWAP, 30-min trend {engine.ws.pullback_min_trend:g}+ "
            f"moves): ${engine.ws.pullback_stake_cents / 100:,.0f} on the trend's side at "
            f"{engine.ws.pullback_min_price}-{engine.ws.pullback_max_price}¢, sell "
            f"+{engine.ws.pullback_take_profit}¢, bail {engine.ws.pullback_bail}¢ below or if the "
            f"trend turns · {engine.ws.pullback_max_per_market} per market",
            "Momentum": ("" if engine.ws.momo else "SWITCHED OFF · ")
            + f"running hard ({engine.ws.momo_min_moves:g}+ moves in a minute, "
            f"{engine.ws.momo_min_same_way:.0%} ticks same way, volume "
            f"{engine.ws.momo_min_volume_x:g}x, {engine.ws.momo_min_separation:g}+ moves clear): "
            f"${engine.ws.momo_stake_cents / 100:,.0f} at {engine.ws.momo_min_price}-"
            f"{engine.ws.momo_max_price}¢, sell when it slows or at {engine.ws.momo_take_profit}¢, "
            f"bail {engine.ws.momo_bail}¢ below",
            "dip": ("SWITCHED OFF · " if not engine.ws.fifteen_dip else "")
            + f"${engine.ws.fifteen_dip_stake_cents / 100:,.0f} at "
            f"{engine.ws.fifteen_dip_price}¢ or less, sell at {engine.ws.fifteen_take_profit}¢",
            "late": f"${engine.ws.fifteen_late_stake_cents / 100:,.0f} at "
            f"{engine.ws.fifteen_late_price}¢, "
            + (
                f"stop at {engine.ws.fifteen_stop_loss}¢"
                if engine.ws.fifteen_use_stop_loss
                else "no stop loss (ride to the end)"
            )
            + (
                f"; needs {engine.ws.fifteen_late_min_moves:g}+ moves from the line"
                if engine.ws.fifteen_late_min_moves
                else ""
            )
            + ("; only with the 1-hour trend" if engine.ws.fifteen_late_with_trend else "")
            + ("; no currencies or rates" if engine.ws.fifteen_late_skip else "")
            + ("; only markets with a price feed" if engine.ws.fifteen_late_require_feed else ""),
        },
    }


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>15-Minute Bot</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--line:#30363d;--text:#e6edf3;--dim:#8b949e;
--good:#3fb950;--bad:#f85149;--warn:#d29922;--link:#58a6ff}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text);
margin:0 auto;padding:14px 16px 40px;max-width:920px}
h1{font-size:22px;margin:4px 0}
h2{font-size:14px;margin:24px 0 8px;color:var(--dim);text-transform:uppercase;letter-spacing:.05em}
.sub{color:var(--dim);font-size:13px;margin:4px 0}
.badge{padding:3px 9px;border-radius:999px;font-size:12px;font-weight:700;
background:#3fb95033;color:var(--good)}
.badge.live{background:#f8514933;color:var(--bad)}
.top{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}
.c{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}
.k{color:var(--dim);font-size:12px}.v{font-size:24px;font-weight:700;margin-top:2px}
.small{font-size:13px;color:var(--dim);margin-top:2px}
.pos{color:var(--good)}.neg{color:var(--bad)}.dim{color:var(--dim)}
.err{background:#f8514922;border:1px solid var(--bad);border-radius:10px;padding:10px;
font-size:13px;margin-top:10px;white-space:pre-wrap;word-break:break-word}
.row{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 12px;
margin-bottom:6px;display:flex;justify-content:space-between;gap:10px;align-items:center}
.row .l{min-width:0}.row .r{text-align:right;white-space:nowrap}
.t{font-weight:600}.d{color:var(--dim);font-size:12px;margin-top:2px}
.pill{display:inline-block;font-size:11px;font-weight:700;padding:1px 7px;border-radius:999px;
margin-left:4px;vertical-align:1px}
.UP,.YES{background:#3fb95026;color:var(--good)}.DOWN,.NO{background:#f8514926;color:var(--bad)}
.m{background:#1f6feb33;color:var(--link)}
table{width:100%;border-collapse:collapse;font-size:14px}
td,th{padding:7px 6px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{color:var(--dim);font-weight:500;font-size:12px}
svg.spark{display:block;width:100%;height:56px;margin-top:6px}
.won{border-left:4px solid var(--good)}.lost{border-left:4px solid var(--bad)}
.sold{border-left:4px solid var(--warn)}.open{border-left:4px solid var(--link)}
a{color:var(--link)}.empty{color:var(--dim);font-size:14px;padding:6px 2px}
details.old{margin-top:28px;border-top:1px solid var(--line);padding-top:6px}
details.old>summary{color:var(--dim);font-size:13px;cursor:pointer;padding:8px 0}
</style></head><body>
<div class=top><h1>15-Minute Bot</h1><span id=mode class=badge></span></div>
<div class=sub id=status>Loading…</div>
<div id=err></div>
<h2>Today</h2>
<div class=g id=today></div>
<h2>What the bot sees on the chart</h2>
<div class=g id=charts></div>
<h2>Open bets <span id=nopen class=dim></span></h2>
<div id=open></div>
<h2>By setup (all time)</h2>
<div class=g id=methods></div>
<h2>Last 20 closed trades</h2>
<div id=closed></div>
<h2>Bitcoin &amp; Ethereum markets right now</h2>
<div id=markets></div>
<h2>Downloads</h2>
<div class=sub><a href="/download/trades.csv">trades.csv</a> ·
<a href="/download/settlements.csv">settlements.csv</a> ·
<a href="/download/recording.jsonl">full recording</a> ·
<a href="/download/dipwatch.csv">dipwatch.csv</a> (what the bot saw at every trend dip buy and skip) ·
<a href="/download/lagwatch.csv">lagwatch.csv</a> (speed test: Kalshi vs Bitcoin, no trades)</div>
<details class=old><summary>Old research (stop loss, separation, trend and comeback tests) ▸</summary>
<h2>Did selling early help?</h2>
<div class=sub>For every trade sold before the end, the bot checks how the market finished.</div>
<div class=g id=checks></div>
<h2>Where should the stop loss go?</h2>
<div class=sub id=labnote></div>
<div class=c style="overflow-x:auto"><table id=lab></table></div>
<h2>Separation: how often the side ahead wins</h2>
<div class=sub id=sepnote></div>
<div class=c style="overflow-x:auto"><table id=sep></table></div>
<h2>Trend check: with or against the 1-hour and 4-hour trend</h2>
<div class=sub>Each trade is tagged with the direction the price moved over the last hour and last 4 hours when it was bought.</div>
<div id=trend></div>
<h2>Comeback test (paper, kept separate)</h2>
<div class=sub id=cbnote></div>
<div class=g id=cbcards></div>
<div id=cblist style="margin-top:8px"></div>
<div class=sub style="margin-top:14px"><a href="/download/stopcheck.csv">stopcheck.csv</a> ·
<a href="/download/paths.csv">price paths.csv</a> ·
<a href="/download/separation.csv">separation.csv</a> ·
<a href="/download/comeback.csv">comeback.csv</a> ·
<a href="/classic">old dashboard</a></div>
</details>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const money=c=>(c<0?'-':'')+'$'+(Math.abs(c)/100).toFixed(2);
const signed=c=>(c>0?'+':'')+money(c);
const cls=c=>c>0?'pos':c<0?'neg':'';
const card=(k,v,small,c)=>`<div class=c><div class=k>${k}</div>`+
`<div class="v ${c||''}">${v}</div>${small?`<div class=small>${small}</div>`:''}</div>`;
const pill=(s,c)=>s?`<span class="pill ${c||s}">${esc(s)}</span>`:'';
// Our side's price from entry to the end: dashed = price paid, red = 85c.
function spark(path,paid){
  if(!path||path.length<2)return '';
  const W=300,H=56,t0=path[0][0],t1=path[path.length-1][0],span=Math.max(t0-t1,1);
  const lo=Math.min(paid,85,...path.map(p=>p[1]))-3,hi=100,y=v=>H-2-(v-lo)/(hi-lo)*(H-4);
  const x=s=>(t0-s)/span*W;
  const pts=path.map(p=>`${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join(' ');
  return `<svg class=spark viewBox="0 0 ${W} ${H}" preserveAspectRatio=none>`+
    `<line x1=0 x2=${W} y1=${y(paid)} y2=${y(paid)} stroke="#8b949e" stroke-dasharray="4 4" stroke-width=1 vector-effect=non-scaling-stroke />`+
    `<line x1=0 x2=${W} y1=${y(85)} y2=${y(85)} stroke="#f85149" stroke-opacity=.5 stroke-width=1 vector-effect=non-scaling-stroke />`+
    `<polyline points="${pts}" fill=none stroke="#58a6ff" stroke-width=2 vector-effect=non-scaling-stroke /></svg>`;
}
const mins=s=>s==null?'':(s>=60?(s/60).toFixed(1)+' min':s+'s')+' left';
function render(d){
  $('mode').textContent=d.mode==='live'?'REAL MONEY':'PAPER MONEY';
  $('mode').className='badge'+(d.mode==='live'?' live':'');
  $('status').textContent=d.checked_ago_s==null?'Starting up…':
    `Last check ${d.checked_ago_s}s ago · updates every 5s`;
  $('err').innerHTML=d.error?`<div class=err>⚠️ ${esc(d.error)}</div>`:'';
  const t=d.today,a=d.all_time;
    const since=d.since?new Date(d.since).toLocaleString([],{month:'short',day:'numeric',hour:'numeric',minute:'2-digit'}):'–';
    const keep=d.storage&&d.storage.persistent?'':'<br><span class=neg>⚠️ resets on every update (no Railway volume)</span>';
  $('today').innerHTML=
    card('Profit today',signed(t.pnl_cents),`${t.wins} won / ${t.losses} lost today`,cls(t.pnl_cents))+
    card('Total profit',signed(a.pnl_cents),`${a.wins} won / ${a.losses} lost · since ${since}${keep}`,cls(a.pnl_cents))+
    card('Money in open bets',money(d.in_play_cents),`${d.open.length} open`);
  const fmtp=x=>x==null?'–':Number(x).toLocaleString(undefined,{maximumFractionDigits:2});
  $('charts').innerHTML=(d.charts||[]).map(c=>card(c.coin,c.mood,
    `${esc(c.why)}<br>Price ${fmtp(c.price)} · VWAP ${fmtp(c.vwap)}<br>${c.minutes} min of candles`)).join('')||'<div class=sub>No chart yet</div>';
  const ms=d.methods,set=d.settings,mset={'Scalp':set.Scalp,'Momentum':set.Momentum,'Trend dip':set['Trend dip'],'Underdog':set.Underdog,'95¢':set.late,'25¢':set.dip};
  $('methods').innerHTML=['Trend dip','Underdog','Scalp','Momentum'].filter(k=>ms[k]).map(k=>
    card(k,signed(ms[k].pnl_cents),
      `${ms[k].wins} won · ${ms[k].losses} lost<br>${esc(mset[k]||'')}`,cls(ms[k].pnl_cents))).join('');
  const TC=d.trend_check||{};
  const ttable=(title,data,n)=>`<div class=c style="overflow-x:auto;margin-bottom:8px"><div class=k>${title} · ${n} finished</div>`+
    (n?'<table><tr><th></th><th>Trades</th><th>Won</th><th>Win %</th><th>Profit</th></tr>'+
    ['1h','4h'].map(w=>`<tr><td colspan=5 class=dim style="padding-top:10px">${w==='1h'?'1-hour':'4-hour'} trend</td></tr>`+
      data[w].map(g=>`<tr><td>${g.label}</td><td>${g.trades}</td><td>${g.won}</td>`+
        `<td>${g.trades?Math.round(100*g.won/g.trades)+'%':'—'}</td><td class=${cls(g.pnl_cents)}>${g.trades?signed(g.pnl_cents):'—'}</td></tr>`).join('')).join('')+'</table>'
    :'<div class=empty>Fills in as trades finish. The 4-hour trend needs the bot running 4 hours first.</div>')+'</div>';
  $('trend').innerHTML=TC.late?ttable('95¢ trades',TC.late,TC.late_n)+ttable('Comeback test',TC.comeback,TC.comeback_n):'';
  const C=d.comeback||{recent:[]};
  $('cbnote').innerHTML=`Buys the side that is <b>behind</b>: ${esc(C.rule||'')}. Held to the end. `+
    `Not counted in the totals above.`+(C.on?'':' <b>(switched off)</b>');
  $('cbcards').innerHTML=card('Comeback profit',signed(C.trades?C.pnl_cents:0),
      `${C.wins||0} won · ${(C.trades||0)-(C.wins||0)} lost`+(C.waiting?` · ${C.waiting} waiting`:''),cls(C.pnl_cents))+
    card('Win rate',C.trades?Math.round(100*C.wins/C.trades)+'%':'—',`of ${C.trades||0} test trades`)+
    card('Return on money staked',C.staked_cents?Math.round(100*C.pnl_cents/C.staked_cents)+'%':'—',
      `staked ${money(C.staked_cents||0)}`,cls(C.pnl_cents));
  $('cblist').innerHTML=(C.recent||[]).map(t=>
    `<div class="row ${t.won?'won':'lost'}"><div class=l><div class=t>${esc(t.name)}${pill(t.side)}</div>`+
    `<div class=d>${t.contracts} @ ${t.price}¢ · ${t.moves} moves behind · ${mins(t.secs_left)} · ends ${esc(t.ends)}</div></div>`+
    `<div class="r t ${cls(t.pnl)}">${signed(t.pnl)}</div></div>`).join('');
  const G=d.separation||{rows:[]};
  $('sepnote').innerHTML=G.markets?`From ${G.markets} finished 15-minute markets. Rows: how far the real price `+
    `was from the line, in normal moves (3+ moves = very hard to cross in the time left). Columns: minutes left. `+
    `Each box: how often the side ahead won, how many times, and its average price. `+
    `<span class=pos>Green</span> = it won more often than its price, so buying it made money.`:
    'Fills in as 15-minute markets finish. The bot records the last 5 minutes of every market (crypto has the price feed this needs).';
  $('sep').innerHTML=G.markets?'<tr><th>Separation</th>'+G.checkpoints.map(c=>`<th>${c} min</th>`).join('')+'</tr>'+
    G.rows.map(r=>`<tr><td>${esc(r.bucket)}</td>`+r.cells.map(c=>{
      if(!c.n)return '<td class=dim>—</td>';
      const pct=Math.round(100*c.won/c.n),edge=c.avg_price==null?0:pct-c.avg_price;
      return `<td class=${edge>1?'pos':edge<-1?'neg':''}>${pct}% <span class=dim>(${c.n})</span>`+
        `${c.avg_price!=null?`<div class=d>${c.avg_price}¢</div>`:''}</td>`;}).join('')+'</tr>').join(''):'';
  const L=d.stop_lab||{levels:[]};
  $('labnote').innerHTML=(d.stop_on?'Stop loss is <b>ON</b>. ':'Stop loss is <b>OFF</b>: 95¢ trades ride to the end. ')+
    (L.trades?`Based on ${L.trades} finished 95¢ trades (${L.won} won). For each stop level: how many trades it would have sold, how many of those would have won anyway, and the money versus no stop.`:
    'Fills in as 95¢ trades finish. The bot records their price every 3 seconds.');
  $('lab').innerHTML=L.trades?'<tr><th>Stop at</th><th>Would sell</th><th>Won anyway</th><th>vs. no stop</th></tr>'+
    L.levels.map(l=>`<tr><td>${l.level}¢</td><td>${l.stopped}</td><td>${l.won_anyway}</td>`+
    `<td class=${cls(l.effect_cents)}>${l.stopped?signed(l.effect_cents):'—'}</td></tr>`).join(''):'';
  const ck=Object.entries(d.sell_checks||{});
  $('checks').innerHTML=(ck.length?ck.map(([k,x])=>card(k.charAt(0).toUpperCase()+k.slice(1),
    (x.helped_cents>=0?'Saved ':'Cost ')+money(Math.abs(x.helped_cents)),
    `${x.checked} checked · ${x.would_have_won} would have won if held`,cls(x.helped_cents))).join(''):
    '<div class=empty>Nothing checked yet.</div>')+(d.waiting_checks?
    `<div class=empty>${d.waiting_checks} sold trade(s) waiting for Kalshi's result.</div>`:'');
  $('nopen').textContent=d.open.length?`(${d.open.length})`:'';
  $('open').innerHTML=d.open.length?d.open.map(b=>
    `<div class="row open"><div class=l><div class=t>${esc(b.name)}${pill(b.side)}${pill(b.method,'m')}</div>`+
    `<div class=d>${b.count} @ ${b.paid}¢ = ${money(b.cost_cents)} · ends ${esc(b.ends)}`+
    `${b.min_left>0?` (${b.min_left} min)`:''}</div><div class=d>${esc(b.status)}</div></div>`+
    `<div class=r>${b.bid!=null?`<div class=t>${b.bid}¢</div><div class=d>now</div>`:''}</div></div>`
  ).join(''):'<div class=empty>No open bets.</div>';
  $('closed').innerHTML=d.closed.length?d.closed.map(t=>
    `<div class="row ${t.status}"><div class=l><div class=t>${esc(t.name)}${pill(t.side)}${pill(t.method,'m')}</div>`+
    `<div class=d>Bought ${t.bought} @ ${t.paid}¢ · ends ${esc(t.ends)}</div>`+
    `<div class=d>${esc(t.result)}${t.lowest!=null?` · lowest ${t.lowest}¢ (${mins(t.lowest_secs_left)})`:''}</div>`+
    (t.entry_pct!=null?`<div class=d>Separation when bought: ${t.entry_moves!=null?t.entry_moves+' moves, ':''}${t.entry_pct}% from the line</div>`:'')+
    spark(t.path,t.paid)+(t.if_held?`<div class=d>If held: would have `+
    `<b class=${t.if_held.won?'pos':'neg'}>${t.if_held.won?'WON':'LOST'}</b> (${signed(t.if_held.if_held_cents)}) · `+
    `selling ${t.if_held.helped_cents>=0?'saved':'cost'} ${money(Math.abs(t.if_held.helped_cents))}</div>`:'')+'</div>'+
    `<div class="r t ${cls(t.pnl)}">${signed(t.pnl)}</div></div>`
  ).join(''):'<div class=empty>No closed trades yet.</div>';
  $('markets').innerHTML=d.markets.length?d.markets.map(m=>
    `<div class=row><div class=l><div class=t>${esc(m.name)}</div>`+
    `<div class=d>${esc(m.note)}</div></div><div class=r><div class=t>${m.min_left} min</div>`+
    `<div class=d>trend ${esc(m.trend)}</div></div></div>`
  ).join(''):'<div class=empty>No 15-minute markets open right now.</div>';
}
async function tick(){
  try{const r=await fetch('/api/fifteen',{cache:'no-store'});render(await r.json());}
  catch(e){$('status').textContent='Cannot reach the bot: '+e;}
}
tick();setInterval(tick,5000);
</script></body></html>"""
