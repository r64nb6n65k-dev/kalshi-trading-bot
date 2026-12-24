"""Phone-friendly web dashboard for the weather bot.

Started by ``weather-run`` in the same process, on ``$PORT`` (Railway sets it),
default 8080. Shows P&L, open bets, every trade, settlements, and the latest
model-vs-market view for each open event. Refreshes every 15 seconds.

Routes: ``/`` page, ``/api/data`` JSON, ``/download/trades.csv``,
``/download/settlements.csv``.
"""

from __future__ import annotations

import csv
import io
import json
import os
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kalshi_bot.telemetry.logging import get_logger
from kalshi_bot.weather.fees import fee_cents
from kalshi_bot.weather.lagwatch import LAG_COLS
from kalshi_bot.weather.fifteen_dash import PAGE, build_fifteen_data
from kalshi_bot.weather.prices import CRYPTO, INDEXES, asset_for
from kalshi_bot.weather.separation import checkpoint_rows
from kalshi_bot.weather.sports import league_for
from kalshi_bot.weather.ai_dash import AI_PAGE, ai_markets
from kalshi_bot.weather.analyst import ai_scoreboard
from kalshi_bot.weather.sure import sure_scoreboard

if TYPE_CHECKING:
    from kalshi_bot.weather.engine import WeatherEngine

logger = get_logger(__name__)


def _safe_ai_data(engine: WeatherEngine) -> dict[str, Any]:
    """Never let one odd log row take the whole dashboard down."""
    try:
        return _ai_data(engine)
    except Exception as exc:  # noqa: BLE001
        logger.exception("AI dashboard data failed")
        return {"ai_on": engine.ws.ai, "ai_status": {**engine.ai_status,
                "error": f"Dashboard data problem: {exc}"[:200]}}  # fmt: skip


def _ai_data(engine: WeatherEngine) -> dict[str, Any]:
    rows = recent_rows(engine.datalog.dir, {"ai", "ai_result"}, max_files=10_000)
    results = {str(r["ticker"]): r["result"] for r in rows if r.get("type") == "ai_result"}
    calls = [{**r, "result": results.get(str(r.get("ticker")))} for r in rows
             if r.get("type") == "ai"]  # fmt: skip
    calls.sort(key=lambda r: str(r.get("t", "")), reverse=True)
    day = datetime.now(UTC).date().isoformat()
    spent = sum(float(r.get("cost_cents") or 0) for r in calls if str(r.get("t", "")).startswith(day))
    orders = recent_rows(engine.datalog.dir, {"order"}, max_files=10_000)
    settles = recent_rows(engine.datalog.dir, {"settle"}, max_files=10_000)
    view = ai_markets(calls, orders, settles, results, engine.ws.fee_rate)
    from kalshi_bot.weather.chartbot import scoreboard as chart_board

    crows = recent_rows(engine.datalog.dir, {"chart", "chart_trade"}, max_files=10_000)
    looks = sorted((r for r in crows if r.get("type") == "chart"),
                   key=lambda r: str(r.get("t", "")), reverse=True)  # fmt: skip
    ct = getattr(engine, "chart", None)
    chart = {"on": engine.ws.ai_chart, "status": getattr(ct, "status", {}),
             "board": chart_board([r for r in crows if r.get("type") == "chart_trade"]),
             "looks": looks[:12],
             "spent": round(sum(float(r.get("cost_cents") or 0) for r in looks
                                if str(r.get("t", "")).startswith(day)), 1),
             "budget": engine.ws.ai_chart_budget_cents}  # fmt: skip
    from kalshi_bot.weather.wxbot import scoreboard as wx_board

    wrows = recent_rows(engine.datalog.dir, {"wx", "wx_trade"}, max_files=10_000)
    wlooks = sorted((r for r in wrows if r.get("type") == "wx"),
                    key=lambda r: str(r.get("t", "")), reverse=True)  # fmt: skip
    wtrades = [r for r in wrows if r.get("type") == "wx_trade"]
    wb = getattr(engine, "wx", None)
    wx = {"on": engine.ws.wx_ai, "status": getattr(wb, "status", {}), "board": wx_board(wtrades),
          "looks": wlooks[:20],
          "trades": sorted(wtrades, key=lambda r: str(r.get("t", "")), reverse=True)[:30],
          "holding": [{"ticker": h.ticker, "side": h.side.value, "n": h.n, "price": h.price}
                      for h in (getattr(wb, "hold", {}) or {}).values()],
          "spent": round(sum(float(r.get("cost_cents") or 0) for r in wlooks
                             if str(r.get("t", "")).startswith(day)), 1),
          "budget": engine.ws.wx_ai_budget_cents}  # fmt: skip
    from kalshi_bot.weather.hedge import scoreboard as hedge_board

    hrows = recent_rows(engine.datalog.dir, {"hedge", "hedge_seen", "hedge_look"}, max_files=10_000)
    looks_all = sorted((r for r in hrows if r.get("type") == "hedge_look"),
                       key=lambda r: str(r.get("t", "")), reverse=True)  # fmt: skip
    latest_by_city: dict[str, dict[str, Any]] = {}
    for r in looks_all:
        latest_by_city.setdefault(str(r.get("city")), r)
    hrows = [r for r in hrows if r.get("type") != "hedge_look"]
    hpos = [r for r in hrows if r.get("type") == "hedge"]
    hseen = sorted((r for r in hrows if r.get("type") == "hedge_seen"),
                   key=lambda r: str(r.get("t", "")), reverse=True)  # fmt: skip
    seen_today = [r for r in hseen if str(r.get("t", "")).startswith(day)]
    tally: dict[str, int] = {}
    for r in seen_today:
        k = f"Rule {r.get('rule')} · {r.get('category')} · {r.get('outcome')}"
        tally[k] = tally.get(k, 0) + 1
    from kalshi_bot.weather.hedge import bets as hedge_bets

    hb_list = hedge_bets(hpos, day)
    hedge = {"on": engine.ws.hedge, "status": getattr(getattr(engine, "hedge", None), "status", {}),
             "board": hedge_board(hpos), "bets": hb_list[:40],
             "why": sorted(latest_by_city.values(), key=lambda r: str(r.get("city"))),
             "today_pnl": sum(int(b["pnl"] or 0) for b in hb_list if b["today"]),
             "live": bool(getattr(getattr(engine, "hedge", None), "live", False)),
             "live_lost_today": engine.hedge.live_lost_today(engine.now_fn())
             if hasattr(engine, "hedge") else 0,
             "live_open": engine.hedge.live_open_cents() if hasattr(engine, "hedge") else 0,
             "live_limit": engine.ws.hedge_live_daily_loss_cents,
             "live_max_open": engine.ws.hedge_live_max_open_cents,
             "live_size": f"up to ${engine.ws.hedge_dollars:,.2f}" if engine.ws.hedge_dollars
             else f"{engine.ws.hedge_live_contracts or engine.ws.sure_contracts} contracts",
             "size": f"up to ${engine.ws.hedge_dollars:,.2f} a bet" if engine.ws.hedge_dollars
             else f"{engine.ws.sure_contracts} contracts a bet",
             "singles": engine.ws.hedge_singles, "deeper": engine.ws.hedge_buy_deeper,
             "positions": sorted(hpos, key=lambda r: str(r.get("t", "")), reverse=True)[:30],
             "seen": hseen[:25], "tally": sorted(tally.items(), key=lambda kv: -kv[1])[:15]}  # fmt: skip
    return {"ai_on": engine.ws.ai, "ai_status": engine.ai_status, "ai_calls": calls[:12],
            "ai_view": view, "chart": chart, "wx": wx, "hedge": hedge,
            "ai_board": ai_scoreboard(calls), "ai_spent_cents": round(spent, 1),
            "ai_budget_cents": engine.ws.ai_daily_budget_cents}


def recent_rows(log_dir: Path, types: set[str], max_files: int = 45) -> list[dict[str, Any]]:
    """Rows of the given types from the newest ``max_files`` daily log files, newest first."""
    out: list[dict[str, Any]] = []
    for path in sorted(log_dir.glob("*.jsonl"))[-max_files:]:
        try:
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    if '"type"' not in line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get("type") in types:
                        out.append(row)
        except OSError:
            continue
    out.sort(key=lambda r: str(r.get("t", "")), reverse=True)
    return out


MARKET_TYPES = (("KXHIGH", "Daily high"), ("KXLOWT", "Daily low"), ("KXTEMP", "Hourly"),
                ("KXRAIN", "Rain"))  # fmt: skip


def market_type(ticker: str) -> str:
    for prefix, name in MARKET_TYPES:
        if ticker.startswith(prefix):
            return name
    series = ticker.split("-")[0].upper()
    if league_for(series) is not None:
        return "Sports"
    asset = asset_for(series)
    if asset is not None:
        return "Crypto" if asset in CRYPTO else "Stock index" if asset in INDEXES else "Commodities"
    return "Other"


def scoreboard(
    orders: list[dict[str, Any]],
    settles: list[dict[str, Any]],
    open_costs: dict[str, int],
    fee_rate: float,
) -> list[dict[str, Any]]:
    """Results per market type, so you can see which kinds make money."""
    rows: dict[str, dict[str, Any]] = {}

    def row(t: str) -> dict[str, Any]:
        return rows.setdefault(
            t, {"type": t, "bets": 0, "open": 0, "wins": 0, "losses": 0, "pnl_cents": 0}
        )

    for o in orders:
        r = row(market_type(str(o.get("ticker", ""))))
        if o.get("action") == "buy":
            r["bets"] += 1
        price, n = int(o.get("fill_price") or 0), int(o.get("filled") or 0)
        r["pnl_cents"] -= fee_cents(price, n, fee_rate)
    for x in settles:
        r = row(market_type(str(x.get("ticker", ""))))
        pnl = int(x.get("pnl") or 0)
        r["pnl_cents"] += pnl
        r["wins" if pnl > 0 else "losses"] += 1
    for t in open_costs:
        row(market_type(t))["open"] += 1
    order = [name for _, name in MARKET_TYPES] + [
        "Sports", "Crypto", "Commodities", "Stock index", "Other",
    ]  # fmt: skip
    return sorted(rows.values(), key=lambda r: order.index(r["type"]))


def storage_status(data_dir: Path) -> dict[str, Any]:
    """Is the bot's memory (ledger, logs) on the Railway volume, or wiped on every deploy?"""
    volume = os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
    persistent = volume is not None and data_dir.resolve().is_relative_to(Path(volume).resolve())
    return {"path": str(data_dir), "volume": volume, "persistent": persistent}


def build_data(engine: WeatherEngine) -> dict[str, Any]:
    now = datetime.now(UTC)
    snaps = list(engine.last_snapshots)
    quotes: dict[str, dict[str, Any]] = {}
    for s in snaps:
        for b in s["brackets"]:
            quotes[b["ticker"]] = {**b, "city": s["station"], "kind": s["kind"], "day": s["day"]}

    rows = recent_rows(engine.datalog.dir, {"order", "settle"})
    orders = [r for r in rows if r["type"] == "order" and r.get("filled")]
    settles = [r for r in rows if r["type"] == "settle"]
    wins = sum(1 for r in settles if (r.get("pnl") or 0) > 0)
    losses = sum(1 for r in settles if (r.get("pnl") or 0) <= 0)

    positions: list[dict[str, Any]] = []
    account: dict[str, Any]
    if engine.mode == "live" and engine.live_account is not None:
        raw = engine.live_account["positions"]
        account = {"balance_cents": engine.live_account["balance_cents"]}
    else:
        led = engine.ledger
        raw = [
            {"ticker": t, "count": p.count, "cost_cents": p.cost_cents}
            for t, p in led.positions.items()
        ]
        account = {
            "starting_cents": led.starting_cents,
            "realized_cents": led.realized_cents,
            "fees_cents": led.fees_cents,
            "open_cost_cents": led.open_cost_cents(),
            "bankroll_cents": led.bankroll_cents(),
        }

    unrealized = 0
    marked = True
    for p in raw:
        q = quotes.get(p["ticker"], {})
        count = int(p["count"])
        side = "YES" if count > 0 else "NO"
        if side == "YES":
            bid = q.get("yes_bid")
            p_win = q.get("p")
        else:
            bid = q.get("no_bid") or (100 - q["yes_ask"] if q.get("yes_ask") else None)
            p_win = None if q.get("p") is None else 1 - q["p"]
        value = None if bid is None else abs(count) * bid
        if value is None:
            marked = False
        else:
            unrealized += value - int(p["cost_cents"])
        positions.append(
            {
                "ticker": p["ticker"],
                "city": q.get("city"),
                "kind": q.get("kind"),
                "day": q.get("day"),
                "label": q.get("label"),
                "side": side,
                "count": abs(count),
                "cost_cents": int(p["cost_cents"]),
                "avg_price": round(int(p["cost_cents"]) / abs(count), 1) if count else None,
                "bid": bid,
                "value_cents": value,
                "p_win": None if p_win is None else round(p_win, 3),
            }
        )
    account["unrealized_cents"] = unrealized
    account["fully_marked"] = marked

    return {
        "now": now.isoformat(timespec="seconds"),
        "mode": engine.mode,
        "stations": [s.code for s in engine.stations],
        "kinds": [k.value for k in engine.kinds],
        "started_at": engine.started_at.isoformat(timespec="seconds"),
        "last_cycle_at": None
        if engine.last_cycle_at is None
        else engine.last_cycle_at.isoformat(timespec="seconds"),
        "cycles": engine.cycles,
        "last_error": engine.last_error,
        "min_edge": engine.ws.simple_margin
        if engine.ws.strategy == "simple"
        else engine.ws.min_edge,
        "strategy": engine.ws.strategy,
        "storage": storage_status(engine.data_dir),
        "settlement": engine.settle_status,
        "price_status": engine.price_status,
        "sports_status": engine.sports_status,
        "fifteen_status": engine.fifteen_status,
        "sure_status": engine.sure_status,
        "universe": engine.universe,
        **_safe_ai_data(engine),
        "sure_live": engine.ws.sure_live_categories,
        "sure_board": sure_scoreboard(
            recent_rows(engine.datalog.dir, {"order"}, max_files=10_000),
            recent_rows(engine.datalog.dir, {"settle"}, max_files=10_000),
            engine.ws.fee_rate,
        ),
        "weather_on": engine.ws.weather,
        "warnings": sorted(set(engine.warnings))[:8],
        "scoreboard": scoreboard(
            recent_rows(engine.datalog.dir, {"order"}, max_files=10_000),
            recent_rows(engine.datalog.dir, {"settle"}, max_files=10_000),
            {p["ticker"]: int(p["cost_cents"]) for p in raw},
            engine.ws.fee_rate,
        ),
        "account": account,
        "stats": {
            "trades": len(orders),
            "settled": len(settles),
            "wins": wins,
            "losses": losses,
            "win_rate": round(100 * wins / len(settles), 1) if settles else None,
        },
        "positions": positions,
        "markets": snaps,
        "orders": orders[:60],
        "settles": settles[:60],
    }


def to_csv(rows: list[dict[str, Any]], columns: list[str]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue().encode()


ORDER_COLS = ["t", "mode", "kind", "event", "ticker", "action", "side", "count", "limit",
              "filled", "fill_price", "p_model", "p_used", "edge", "reason"]  # fmt: skip
SETTLE_COLS = ["t", "ticker", "result", "pnl"]

HTML = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kalshi Bot</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--line:#30363d;--text:#e6edf3;--dim:#8b949e;
--good:#3fb950;--bad:#f85149;--warn:#d29922;--link:#58a6ff}
*{box-sizing:border-box}body{font-family:system-ui,-apple-system,sans-serif;background:var(--bg);
color:var(--text);margin:0;padding:14px 16px 40px;max-width:900px;margin-inline:auto}
h1{font-size:22px;margin:4px 0}h2{font-size:16px;margin:22px 0 8px;color:var(--dim);
text-transform:uppercase;letter-spacing:.04em}
.top{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.badge{padding:3px 9px;border-radius:999px;font-size:12px;font-weight:700;background:#1f6feb33;
color:var(--link)}.badge.live{background:#f8514933;color:var(--bad)}
.badge.paper{background:#3fb95033;color:var(--good)}
.sub{color:var(--dim);font-size:13px;margin:4px 0}
.err{background:#f8514922;border:1px solid var(--bad);border-radius:10px;padding:10px;
font-size:13px;margin-top:10px;white-space:pre-wrap;word-break:break-word}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px}
.c{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}
.k{color:var(--dim);font-size:12px}.v{font-size:21px;font-weight:700;margin-top:2px}
.pos{color:var(--good)}.neg{color:var(--bad)}
.list .c{margin-bottom:8px;font-size:14px}.s{color:var(--dim);font-size:12px}
table{width:100%;border-collapse:collapse;font-size:13px}
td,th{padding:6px 4px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{color:var(--dim);font-weight:500}
tr.hot td{background:#3fb95018}.bar{height:6px;background:#1f6feb;border-radius:3px}
.mk{margin-bottom:10px}.mk h3{font-size:15px;margin:0 0 4px}
details summary{cursor:pointer;list-style:none}details summary::-webkit-details-marker{display:none}
a{color:var(--link)}.scroll{overflow-x:auto}.empty{color:var(--dim);font-size:14px}
</style></head><body>
<div class=top><h1>🎯 Kalshi Bot</h1><span id=mode class=badge>…</span></div>
<div class=sub id=status>Loading…</div><div id=err></div>
<h2>Sure bets — every category</h2><div class=sub>10 contracts a bet, held to the end.
📝 = paper (no real money) until that category proves itself.</div><div id=sure></div>
<h2>AI chart analyst</h2><div class=sub>Claude studies the 1-min, 15-min, 1-hour and
4-hour charts (levels, volume, VWAP) for each Bitcoin 15-minute market and says how likely Up
is, then paper-bets 10 contracts on the side it picks (skips coin flips and picks over 90¢). While a bet is open it restudies every 2 minutes and sells if its read flips.</div><div id=ai></div>
<div id=health></div>
<h2>Money</h2><div class=g id=money></div>
<h2>Results</h2><div class=g id=stats></div>
<h2>Scoreboard by market type</h2><div id=score></div>
<h2>Open bets</h2><div class=list id=open></div>
<h2>Markets right now</h2><div class=sub>"Odds" = how sure the bot is, from live readings
("-" = not decided yet, so no bet). 🟢 = bet placed. Tap to expand.</div><div id=markets></div>
<h2>Recent trades</h2><div id=trades></div>
<h2>Settled</h2><div id=settles></div>
<p class=sub><a href="/download/trades.csv">Download trades CSV</a> ·
<a href="/download/settlements.csv">Download settlements CSV</a></p>
<script>
const $=id=>document.getElementById(id);
const usd=c=>c==null?'-':(c<0?'-':'')+'$'+(Math.abs(c)/100).toFixed(2);
const sgn=c=>c==null?'-':(c>0?'+':'')+usd(c);
const cls=c=>c>0?'pos':c<0?'neg':'';
const pct=p=>p==null?'-':(p*100).toFixed(0)+'%';
const card=(k,v,c='')=>`<div class=c><div class=k>${k}</div><div class="v ${c}">${v}</div></div>`;
const ago=t=>{if(!t)return'never';const s=(Date.now()-Date.parse(t))/1000;
return s<90?Math.round(s)+'s ago':s<5400?Math.round(s/60)+' min ago':Math.round(s/3600)+' h ago'};
const day=d=>d?new Date(d+'T12:00:00').toLocaleDateString([], {month:'short',day:'numeric'}):'';
const when=t=>t?new Date(t).toLocaleString([], {month:'short',day:'numeric',hour:'numeric',
minute:'2-digit'}):'';
const open_={};
async function r(){try{
const d=await(await fetch('/api/data',{cache:'no-store'})).json(),a=d.account,s=d.stats;
$('mode').textContent=d.mode==='log'?'LOG ONLY':d.mode.toUpperCase();
$('mode').className='badge '+d.mode;
$('status').textContent=`${d.stations.join(', ')} · ${d.kinds.join(' & ')} · last update `+
`${ago(d.last_cycle_at)} · ${d.cycles} cycles`;
$('err').innerHTML=d.last_error?`<div class=err>Last error ${d.last_error}</div>`:'';
const st=d.storage,se=d.settlement||{};
const reasons=o=>Object.entries(o||{}).sort((a,b)=>b[1]-a[1])
.map(([k,v])=>`${k} ${v}`).join(', ');
const ps=d.price_status||{},ss=d.sports_status||{};
const feeds=Object.entries(ps.feeds||{})
.map(([a,s])=>`${a} ${s==null?'⚠️ no price':s+'s old'}`).join(', ');
const pline=ps.checked_at?`<div class=s>Crypto/commodities: ${ps.price_markets} markets `+
`closing soon · ${ps.decided} decided · ${ps.bets} bets`+(feeds?` · prices: ${feeds}`:'')+
(reasons(ps.skipped)?` · skipped: ${reasons(ps.skipped)}`:'')+
(ps.error?` · ⚠️ ${ps.error}`:'')+'</div>'+(ps.today?`<div class=s>Crypto/commodities today: `+
`${ps.today.markets} markets checked · ${ps.today.bets} bets`+(reasons(ps.today.why_not)?
` · why not: ${reasons(ps.today.why_not)}`:'')+'</div>':''):'';
const sline=ss.checked_at?`<div class=s>Sports: ${ss.series} leagues · ${ss.live_games} `+
`live/final games · ${ss.matched} matched · ${ss.decided} decided · ${ss.bets} bets`+
(reasons(ss.skipped)?` · skipped: ${reasons(ss.skipped)}`:'')+
(ss.error?` · ⚠️ ${ss.error}`:'')+'</div>':'';
const fs=d.fifteen_status||{};
const fline=fs.checked_at?`<div class=s>15-min plan: ${fs.markets} markets · ${fs.open||0} open`+
(fs.error?` · ⚠️ ${fs.error}`:'')+'</div>'+(fs.plans||[]).filter(p=>p.leg||p.note).slice(0,12)
.map(p=>`<div class=s>&nbsp;· ${p.ticker.split('-')[0].replace('KX','')} ${p.min_left}m left`+
` · ${p.trend}${p.leg?` · ${p.leg==='dip'?'25c':'95c'} ${(p.side||'').toUpperCase()} x${p.count}`+
` @${p.entry}c`:''} · ${p.note}</div>`).join(''):'';
const extra=fline+pline+sline;
const strat={live:'bet only decided outcomes',simple:'bet the NWS forecast',
model:'model'}[d.strategy]||d.strategy;
const stratName=d.weather_on===false?(d.ai_on?'AI chart analyst only':'15-minute plan only'):strat;
$('health').innerHTML=extra+`<div class=sub>Strategy: ${stratName} · Memory: ${
st.persistent?'✅ saved on Railway volume':
'⚠️ NOT on a volume, so it resets on every update'}</div><div class=sub>Settlement check: ${
se.checked_at?ago(se.checked_at)+' · '+(se.past_day-se.settled_now)+' bets waiting for results'+
(se.settled_now?' · '+se.settled_now+' just settled':'')+
(se.errors&&se.errors.length?' · ⚠️ '+se.errors[0]:'')+(d.warnings.length?
'</div><div class=s>⚠️ '+d.warnings.join(' · '):'')+(se.waiting&&se.waiting.length?
' · e.g. '+se.waiting[0]:''):'not run yet'}</div>`;
if(d.mode==='live'){$('money').innerHTML=card('Kalshi balance',usd(a.balance_cents))+
card('Open bets (mark)',sgn(a.unrealized_cents),cls(a.unrealized_cents));}
else{const tot=a.realized_cents+a.unrealized_cents;
$('money').innerHTML=card('Total P&L',sgn(tot),cls(tot))+
card('Realized (after fees)',sgn(a.realized_cents),cls(a.realized_cents))+
card('Open bets (mark)',sgn(a.unrealized_cents),cls(a.unrealized_cents))+
card('Cash available',usd(a.bankroll_cents))+card('In open bets',usd(a.open_cost_cents))+
card('Fees paid',usd(a.fees_cents));}
const us=d.sure_status||{},ub=d.sure_board||[];
const as=d.ai_status||{},ab=d.ai_board||{},ac=d.ai_calls||[];
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
$('ai').innerHTML=!d.ai_on?'<div class=s>Off.</div>':
(as.error?`<div class=s>⚠️ ${esc(as.error)}</div>`:'')+
`<div class=s>Spent today: $${((d.ai_spent_cents||0)/100).toFixed(2)} of $${((d.ai_budget_cents||0)/100).toFixed(2)}`+
` · ${ab.calls||0} calls, ${ab.settled||0} settled`+(ab.ai_error!=null?` · Claude right ${ab.ai_right_pct}%`+
` · score Claude ${ab.ai_error} vs Kalshi ${ab.kalshi_error} (lower wins) → ${ab.ai_beats_kalshi?
'<b>Claude is beating Kalshi</b>':'Kalshi’s price is still better'}`:'')+'</div>'+
ac.map(r=>`<div class=card style="margin:6px 0"><div><b>${esc(r.ticker)}</b> · ${r.mins_left} min left · `+
`price ${r.price} vs target ${r.target}</div><div>Claude: <b>${Math.round(r.p_up)}% Up</b> (${esc(r.call)}) · `+
`Kalshi Up ${r.up_ask??'-'}¢ / Down ${r.down_ask??'-'}¢`+(r.result?` · finished <b>${r.result==='yes'?'UP':'DOWN'}</b> `+
`${(r.p_up>=50)===(r.result==='yes')?'✅':'❌'}`:'')+`</div><div class=s>${esc(r.reasoning)}</div></div>`).join('');
const uv=d.universe||{};
const uline=uv.checked_at?`<div class=s>Watching all of Kalshi: ${uv.events} open events`+
(uv.markets?` (${uv.markets} markets)`:'')+' · '+Object.entries(uv.categories||{})
.map(([k,v])=>`${k} ${v}`).join(' · ')+'</div>':(uv.error?`<div class=s>⚠️ event count: `+
`${uv.error}</div>`:'<div class=s>Counting every open market on Kalshi…</div>');
$('sure').innerHTML=uline+(us.checked_at?`<div class=s>Last scan ${ago(us.checked_at)}: ${us.markets}`+
` markets ending within the window`+(us.all_open?` (of ${us.all_open} open on Kalshi)`:'')+` · ${us.candidates} big favourites · ${us.bets||0} new bets`+
(us.error?` · ⚠️ ${us.error}`:'')+`</div><div class=s>Real money on: ${
(d.sure_live||[]).join(', ')||'none yet (all paper)'}</div>`:'<div class=s>Not scanned yet.</div>')+
(ub.length?'<div class=scroll><table><tr><th>Category</th><th>Bets</th><th>Open</th>'+
'<th>Won–Lost</th><th>Win %</th><th>P&L*</th></tr>'+ub.map(r=>`<tr><td>${r.mode==='live'?
'💵':'📝'} ${r.category}</td><td>${r.bets}</td><td>${r.open}</td><td>${r.wins}–${r.losses}</td>`+
`<td>${r.win_pct==null?'-':r.win_pct+'%'}</td><td class="${cls(r.pnl_cents)}">`+
`${sgn(r.pnl_cents)}</td></tr>`).join('')+'</table></div><div class=s>*after fees. A category '+
'needs about 97% wins to make money at 95c.</div>':'<div class=empty>No sure bets yet.</div>');
$('score').innerHTML=d.scoreboard.length?'<div class=scroll><table><tr><th>Type</th><th>Bets</th>'+
'<th>Open</th><th>Won–Lost</th><th>P&L*</th></tr>'+d.scoreboard.map(r=>`<tr><td>${r.type}</td>
<td>${r.bets}</td><td>${r.open}</td><td>${r.wins}–${r.losses}</td><td class="${cls(r.pnl_cents)}">
${sgn(r.pnl_cents)}</td></tr>`).join('')+'</table></div><div class=s>*settled results minus all '+
'fees paid</div>':'<div class=empty>No bets yet.</div>';
$('stats').innerHTML=card('Trades',s.trades)+card('Settled',s.settled)+
card('Record',s.wins+'–'+s.losses)+card('Win rate',s.win_rate==null?'-':s.win_rate+'%');
$('open').innerHTML=d.positions.length?d.positions.map(p=>{
const pl=p.value_cents==null?null:p.value_cents-p.cost_cents;
return `<div class=c><b>${p.city||''} ${p.kind||''} ${day(p.day)} · ${p.label||p.ticker}°</b>
 — ${p.side} ×${p.count} @ ${p.avg_price}¢<br><span class=s>cost ${usd(p.cost_cents)} · now
 ${p.bid??'-'}¢ · win chance ${pct(p.p_win)} · </span><span class="${cls(pl)}">${sgn(pl)}
 </span></div>`}).join(''):'<div class=empty>No open bets.</div>';
$('markets').innerHTML=d.markets.length?d.markets.map(m=>{
const top=m.brackets.reduce((x,b)=>b.p>x.p?b:x,m.brackets[0]);
const simple=d.strategy==='simple';
const edge=b=>m.pick==='top'?(b===top?b.edge_yes??-1:-1):Math.max(b.edge_yes??-1,b.edge_no??-1);
const hot=m.hot??m.brackets.some(b=>edge(b)>=d.min_edge);
const obs=m.obs_hi!=null?` · ${m.kind} so far ~${Math.round((m.obs_lo+m.obs_hi)/2)}°`:'';
const rows=m.brackets.map(b=>{const e=edge(b);
const deg=m.kind==='high'||m.kind==='low'?'°':'';
return `<tr class="${e>=d.min_edge||b.verdict?'hot':''}"><td>${b.label}${deg}</td>
<td>${pct(b.p)}</td>
<td><div class=bar style="width:${Math.round(b.p*60)}px;margin-left:auto"></div></td>
<td>${b.yes_bid??'-'}/${b.yes_ask??'-'}¢</td><td>${e>-1?Math.round(e*100)+0+'¢':'-'}</td></tr>`}).join('');
const title=m.kind==='hourly'?`${m.city} · ${when(m.target_time)}`:m.kind==='rain'?
`🌧️ ${m.city} · ${day(m.day)}`:`${m.city} · ${m.kind} · ${day(m.day)}`;
const n=m.brackets.length;
const info=m.evidence?m.evidence:m.kind==='rain'?`${m.source} · ${n} ${n===1?'city':'cities'}`:
`${m.source||'model'} `+
`${m.mean}° ±${m.std}`+(m.pick==='top'?` · most likely ${top.label}° (${pct(top.p)})`:'');
const key=m.event;return `<details class="c mk" ${open_[key]?'open':''}
 ontoggle="open_['${key}']=this.open"><summary><h3>${hot?'🟢 ':''}${title}</h3>
<div class=s>${info}${obs}${m.intraday?' · today':''}</div></summary>
<div class=scroll><table><tr><th>${m.kind==='rain'?'City':['high','low','hourly'].includes(m.kind)?
'Range':'Market'}</th><th>${m.kind==='rain'?'Rain':'Odds'}</th><th></th><th>Bid/Ask</th>
<th>Edge</th></tr>${rows}</table></div>
${m.decisions.length?'<div class=s>Bot action: '+m.decisions.join('; ')+'</div>':''}
</details>`}).join(''):'<div class=empty>No markets modeled yet. Give it a minute.</div>';
$('trades').innerHTML=d.orders.length?'<div class=scroll><table><tr><th>When</th>'+
'<th>Market</th><th>Side</th>'+
'<th>Qty</th><th>Price</th><th>Edge</th></tr>'+d.orders.map(o=>`<tr><td>${when(o.t)}</td>
<td>${o.ticker.split('-').slice(-2).join(' ')}</td><td>${o.action} ${o.side}</td>
<td>${o.filled}</td><td>${o.fill_price}¢</td><td>${o.edge==null?'-':(o.edge*100).toFixed(0)+'¢'}
</td></tr>`).join('')+'</table></div>':'<div class=empty>No trades yet.</div>';
$('settles').innerHTML=d.settles.length?'<table><tr><th>When</th><th>Market</th><th>Result</th>'+
'<th>P&L</th></tr>'+d.settles.map(x=>`<tr><td>${when(x.t)}</td><td>${x.ticker.split('-')
.slice(-2).join(' ')}</td><td>${x.result.toUpperCase()}</td><td class="${cls(x.pnl)}">
${sgn(x.pnl)}</td></tr>`).join('')+'</table>':'<div class=empty>Nothing settled yet.</div>';
}catch(e){$('status').textContent='Dashboard can\\'t reach the bot: '+e}}
r();setInterval(r,15000);
</script></body></html>"""  # noqa: RUF001


COMEBACK_COLS = [
    "t", "ticker", "side", "price", "contracts", "moves", "secs_left", "fee", "result", "won",
    "pnl", "trend_1h", "with_1h", "trend_4h", "with_4h",
]  # fmt: skip
SEPARATION_COLS = [
    "ticker", "asset", "checkpoint", "secs_left", "price", "line", "pct", "z", "ahead",
    "leader_ask", "yes_bid", "yes_ask", "result", "leader_won",
]  # fmt: skip
PATH_COLS = [
    "t", "ticker", "method", "side", "paid", "contracts", "result", "won", "pnl", "lowest",
    "lowest_secs_left", "highest", "entry_moves", "entry_pct", "trend_1h", "with_1h",
    "trend_4h", "with_4h", "path",
]  # fmt: skip
DIPWATCH_COLS = [
    "t", "event", "coin", "ticker", "why", "secs_in", "side", "ask", "mood", "trend30",
    "vs_vwap_bands", "spike", "wick_up", "wick_down", "trend_1h_pct", "trend_4h_pct",
    "coin_60s_moves_with", "same_way", "volume_x", "sep_moves", "sep_pct",
    "book_ask_size", "book_bid", "book_bid_size",
]  # fmt: skip

STOPCHECK_COLS = [
    "t", "ticker", "exit", "side", "contracts", "paid", "sold_at", "result",
    "would_have_won", "actual_cents", "if_held_cents", "selling_helped_cents",
]  # fmt: skip


class _Handler(BaseHTTPRequestHandler):
    engine: WeatherEngine

    def do_GET(self) -> None:
        try:
            path = self.path.split("?", 1)[0]
            if path == "/api/data":
                return self._send(
                    json.dumps(build_data(self.engine), default=str).encode(), "application/json"
                )
            if path == "/chart.png":
                png = getattr(getattr(self.engine, "chart", None), "last_png", None)
                if not png:
                    return self._send(b"No chart yet.", "text/plain")
                return self._send(png, "image/png")
            if path == "/download/chart.csv":
                rows = recent_rows(self.engine.datalog.dir, {"chart", "chart_trade"},
                                   max_files=10_000)  # fmt: skip
                cols = ["t", "type", "ticker", "step", "mins_left", "price", "target", "up_ask",
                        "down_ask", "action", "p_up", "did", "kind", "side", "n", "pnl", "why",
                        "reasoning", "cost_cents"]  # fmt: skip
                return self._send(to_csv(rows, cols), "text/csv", "chart_test.csv")
            if path == "/download/weather_claude.csv":
                rows = recent_rows(self.engine.datalog.dir, {"wx", "wx_trade"}, max_files=10_000)
                cols = ["t", "type", "event", "title", "hours_left", "markets", "kind", "ticker",
                        "side", "n", "price", "fee", "maker", "pnl", "action", "why", "trades",
                        "did", "reasoning", "searches", "cost_cents", "next_look"]  # fmt: skip
                return self._send(to_csv(rows, cols), "text/csv", "weather_claude.csv")
            if path == "/download/hedge.csv":
                rows = recent_rows(self.engine.datalog.dir, {"hedge", "hedge_seen", "hedge_look"},
                                   max_files=10_000)  # fmt: skip
                cols = ["t", "type", "kind", "outcome", "rule", "category", "event", "n", "size",
                        "prices", "edge_cents", "p_hole", "cost_cents", "payout_min", "payout",
                        "pnl", "profit_note", "note", "implied_hole", "coin_price", "sigma_min",
                        "sigma_2h", "sigma_24h", "minutes_left", "move_expected_pct", "structure",
                        "real_pct", "implied_pct", "ratio", "swing", "close", "legs",
                        "id", "city", "passed", "checked"]  # fmt: skip
                return self._send(to_csv(rows, cols), "text/csv", "hedge.csv")
            if path == "/download/ai.csv":
                rows = recent_rows(self.engine.datalog.dir, {"ai"}, max_files=10_000)
                cols = ["t", "ticker", "step", "mins_left", "price", "target", "p_up", "up_ask",
                        "down_ask", "conditions", "volume_x", "gap", "efficiency", "action",
                        "reasoning", "cost_cents"]  # fmt: skip
                return self._send(to_csv(rows, cols), "text/csv", "ai_calls.csv")
            if path == "/download/trades.csv":
                rows = recent_rows(self.engine.datalog.dir, {"order"}, max_files=10_000)
                return self._send(to_csv(rows, ORDER_COLS), "text/csv", "weather_trades.csv")
            if path == "/download/recording.jsonl":
                files = sorted(self.engine.market_log.dir.glob("*.jsonl"))[-2:]
                body = b"".join(f.read_bytes() for f in files)
                return self._send(body, "application/x-ndjson", "recording.jsonl")
            if path == "/download/comeback.csv":
                rows = recent_rows(self.engine.datalog.dir, {"comeback"}, max_files=10_000)
                return self._send(to_csv(rows, COMEBACK_COLS), "text/csv", "comeback.csv")
            if path == "/download/separation.csv":
                rows = checkpoint_rows(self.engine.market_log.read(max_age_s=0))
                return self._send(to_csv(rows, SEPARATION_COLS), "text/csv", "separation.csv")
            if path == "/download/paths.csv":
                rows = recent_rows(self.engine.datalog.dir, {"path"}, max_files=10_000)
                for r in rows:
                    r["path"] = " ".join(f"{s}s:{b}" for s, b in r.get("path") or [])
                return self._send(to_csv(rows, PATH_COLS), "text/csv", "price_paths.csv")
            if path == "/download/lagwatch.csv":
                rows = recent_rows(self.engine.datalog.dir, {"lagwatch"}, max_files=10_000)
                return self._send(to_csv(rows, LAG_COLS), "text/csv", "lagwatch.csv")
            if path == "/download/dipwatch.csv":
                rows = recent_rows(self.engine.datalog.dir, {"dipwatch"}, max_files=10_000)
                return self._send(to_csv(rows, DIPWATCH_COLS), "text/csv", "dipwatch.csv")
            if path == "/download/stopcheck.csv":
                rows = recent_rows(self.engine.datalog.dir, {"stopcheck"}, max_files=10_000)
                return self._send(to_csv(rows, STOPCHECK_COLS), "text/csv", "stopcheck.csv")
            if path == "/download/settlements.csv":
                rows = recent_rows(self.engine.datalog.dir, {"settle"}, max_files=10_000)
                return self._send(to_csv(rows, SETTLE_COLS), "text/csv", "weather_settlements.csv")
            if path == "/api/fifteen":
                return self._send(
                    json.dumps(build_fifteen_data(self.engine), default=str).encode(),
                    "application/json",
                )
            if path in ("/", "/index.html"):
                ws = self.engine.ws
                ai_only = (ws.ai or ws.ai_chart or ws.wx_ai or ws.hedge) and not (
                    ws.weather or ws.sure or ws.fifteen or ws.prices)
                page = AI_PAGE if ai_only else (HTML if (ws.weather or ws.sure or ws.ai) else PAGE)
                return self._send(page.encode(), "text/html; charset=utf-8")
            if path == "/classic":
                return self._send(HTML.encode(), "text/html; charset=utf-8")
            if path == "/health":
                return self._send(b"ok", "text/plain")
        except Exception:
            logger.exception("dashboard request failed")
            self.send_response(500)
            self.end_headers()
            return None
        self.send_response(404)
        self.end_headers()
        return None

    def _send(self, payload: bytes, content_type: str, name: str | None = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: Any) -> None:
        return


def start_weather_dashboard(engine: WeatherEngine, port: int | None = None) -> ThreadingHTTPServer:
    """Serve the dashboard in a background thread; returns the server."""
    handler = type("WeatherDashboardHandler", (_Handler,), {"engine": engine})
    server = ThreadingHTTPServer(("0.0.0.0", port or int(os.getenv("PORT", "8080"))), handler)
    threading.Thread(target=server.serve_forever, daemon=True, name="weather-dashboard").start()
    logger.warning("Weather dashboard on port %d", server.server_address[1])
    return server
