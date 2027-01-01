# ruff: noqa: E501, RUF001
"""AI bot dashboard on $PORT: mode, results, every decision with Claude's reasoning, CSV."""

from __future__ import annotations

import csv
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from kalshi_bot.aibot.bot import AIBot, board

PAGE = """<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>AI bot</title>
<style>*{box-sizing:border-box}body{font-family:-apple-system,system-ui,sans-serif;background:#0d1117;color:#e6edf3;margin:0 auto;padding:16px;max-width:760px}
h1{font-size:22px;margin:0;display:flex;gap:8px;align-items:center}h2{font-size:13px;letter-spacing:.04em;text-transform:uppercase;color:#8b949e;margin:24px 0 8px}
.b{padding:2px 10px;border-radius:12px;font-size:12px;font-weight:700;background:#1f6f3f}.live{background:#b91c1c}
.sub{color:#8b949e;font-size:13px;line-height:1.45}.g{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.t{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:10px 12px}.t .l{color:#8b949e;font-size:12px}.t .v{font-size:21px;font-weight:600}.t .s{color:#8b949e;font-size:12px}
.card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:2px 12px}
.row{border-bottom:1px solid #21262d;padding:9px 0;font-size:14px}.row:last-child{border:0}
.m{font-size:12px;color:#8b949e;margin-top:3px;line-height:1.4}.pos{color:#3fb950}.neg{color:#f85149}
.top{display:flex;justify-content:space-between;gap:10px}.pill{font-size:11px;padding:1px 7px;border-radius:9px;background:#30363d}a{color:#58a6ff}</style></head><body>
<h1>🤖 AI bot <span id=mode class=b>PAPER</span></h1>
<div class=sub id=st>loading…</div>
<h2>Results <span class=sub style="text-transform:none">· after fees</span></h2><div class=g id=tiles></div>
<h2>Each city now</h2><div class=card id=cities></div>
<h2>Bets</h2><div class=card id=bets></div>
<h2>Every decision (with Claude's reasoning)</h2><div class=card id=asks></div>
<p class=sub><a href="/download/aibot.csv">Download everything (CSV)</a></p>
<script>
const $=id=>document.getElementById(id),esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const money=c=>(c<0?'−':'+')+'$'+(Math.abs(c)/100).toFixed(2),cls=c=>c>0?'pos':c<0?'neg':'';
const tm=s=>s?new Date(s).toLocaleString([],{month:'short',day:'numeric',hour:'numeric',minute:'2-digit'}):'';
const tile=(l,v,c='',s='')=>`<div class=t><div class=l>${l}</div><div class="v ${c}">${v}</div>${s?`<div class=s>${s}</div>`:''}</div>`;
async function go(){try{const d=await (await fetch('/data')).json(),b=d.board,st=d.status;
$('mode').textContent=st.mode.toUpperCase();$('mode').className='b'+(st.mode==='live'?' live':'');
$('st').innerHTML=`Checked ${tm(st.checked_at)||'—'} · model ${esc(d.model)} · Claude spend today $${(d.spent_today/100).toFixed(2)} ${d.budget?` of $${(d.budget/100).toFixed(2)}`:' (no limit)'}`+(st.error?` · <span class=neg>${esc(st.error)}</span>`:'')+(st.scorecard?`<br>${d.free?'':"Claude's real record: "}${esc(st.scorecard)}`:'');
$('tiles').innerHTML=tile('Profit',money(b.pnl),cls(b.pnl),b.settled?`${b.won} won · ${b.settled-b.won} lost`:'no results yet')+tile('Open bets',b.open)+tile('Decisions',b.asks.length,'',`${b.asks.filter(a=>a.pick!=='none').length} bets, ${b.asks.filter(a=>a.pick==='none').length} skips`)+tile('Claude cost (all time)','$'+(b.spent_cents/100).toFixed(2));
$('cities').innerHTML=Object.entries(st.cities||{}).map(([c,s])=>`<div class=row><b>${esc(c)}</b><div class=m>${esc(s)}</div></div>`).join('')||'<div class="row sub">Starting…</div>';
$('bets').innerHTML=b.bets.map(x=>`<div class=row><div class=top><div><b>${esc(x.city)}</b> · ${esc(x.bet)}</div><div>${x.status==='open'?'<span class=pill>OPEN</span>':`<b class=${cls(x.pnl)}>${money(x.pnl)}</b>`}</div></div><div class=m>${tm(x.t)} · ${esc(x.mode)} · ${x.confidence}% sure, expects ${x.expect_f}°F · cost $${(x.cost_cents/100).toFixed(2)}${x.note?' · '+esc(x.note):''}</div><div class=m>${esc(x.reasoning)}</div></div>`).join('')||'<div class="row sub">No bets yet.</div>';
$('asks').innerHTML=b.asks.map(a=>`<div class=row><div class=top><div><b>${esc(a.city)}</b> · ${a.pick==='none'?'no bet':esc(a.pick)}</div><div class=m>${tm(a.t)}</div></div><div class=m>expects ${a.expect_f}°F · ${a.confidence}% sure · live ${a.live_f??'—'}°F · final ${a.index_f??'—'}°F · ${a.minutes_left} min left · ${(a.cost_cents||0).toFixed(1)}¢</div><div class=m>${esc(a.reasoning)}</div></div>`).join('')||'<div class="row sub">No decisions yet.</div>';
if(d.free){const f=d.free,tot=f.cash+f.held_cost,mk=t=>String(t||'').replace('KXBTC15M-','');
document.querySelectorAll('h2')[1].textContent='Bitcoin now';document.querySelectorAll('h2')[2].textContent='Every trade';
$('tiles').innerHTML=tile(st.mode==='live'?'Live account (Kalshi balance)':'Paper account','$'+(tot/100).toFixed(2),cls(tot-f.start),`started $${(f.start/100).toFixed(2)} · ${money(tot-f.start)}`)+tile('Profit (closed trades)',money(f.realized),cls(f.realized),f.markets?`${f.markets_won} of ${f.markets} markets up`:'no closed markets yet')+tile('Holding now',f.held.length?f.held.map(h=>`${h.n} ${h.side.toUpperCase()}`).join(', '):'nothing','',f.held.length?`cost $${(f.held_cost/100).toFixed(2)} · cash $${(f.cash/100).toFixed(2)}`:`cash $${(f.cash/100).toFixed(2)}`)+tile('Claude cost (all time)','$'+(b.spent_cents/100).toFixed(2),'',`${b.asks.length} looks`);
$('bets').innerHTML=f.moves.map(x=>{let head,right='';if(x.type==='trade'){head=`BUY ${x.n} ${String(x.side).toUpperCase()} @ ${x.price}¢`;right=`cost $${(x.cost_cents/100).toFixed(2)}`}else if(x.type==='exit'){head=`SELL ${x.n} ${String(x.side).toUpperCase()} @ ${x.price}¢`;right=`<b class=${cls(x.pnl)}>${money(x.pnl)}</b>`}else{head=`SETTLED ${x.n} ${String(x.side).toUpperCase()} · ${String(x.result).toUpperCase()} won · paid $${((x.payout||0)/100).toFixed(2)}`;right=`<b class=${cls(x.pnl)}>${money(x.pnl)}</b>`+(x.market_total!=null?`<div class=m>market total <b class=${cls(x.market_total)}>${money(x.market_total)}</b></div>`:'')}
return `<div class=row><div class=top><div><b>${head}</b></div><div style="text-align:right">${right}</div></div><div class=m>${tm(x.t)} · ${esc(mk(x.event))}</div>${x.reasoning?`<div class=m>${esc(x.reasoning)}</div>`:''}</div>`}).join('')||'<div class="row sub">No trades yet.</div>';
$('asks').innerHTML=b.asks.map(a=>`<div class=row><div class=top><div><b>${esc(a.pick)}</b> · ${esc(a.why||'')}</div><div class=m>${tm(a.t)}</div></div><div class=m>BTC $${Number(a.live_f||0).toLocaleString()} · target $${Number(a.index_f||0).toLocaleString()} · ${a.minutes_left} min left · ${(a.cost_cents||0).toFixed(1)}¢</div><div class=m>${esc(a.reasoning)}</div></div>`).join('')||'<div class="row sub">No decisions yet.</div>';}
}catch(e){$('st').textContent='Dashboard error: '+e}}go();setInterval(go,15000);
</script></body></html>"""


def data(bot: AIBot) -> dict[str, Any]:
    rows = bot.log.rows()
    day = (bot.status.get("checked_at") or "")[:10]
    spent = sum(
        float(r.get("cost_cents") or 0)
        for r in rows
        if r.get("type") == "ask" and str(r.get("t", "")).startswith(day)
    )
    out: dict[str, Any] = {
        "status": bot.status,
        "board": board(rows),
        "model": bot.s.model,
        "budget": bot.s.budget_cents,
        "spent_today": spent,
    }
    if bot.s.market.lower() == "free":
        out["free"] = free_view(bot, rows)
    return out


def free_view(bot: AIBot, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Free mode: the paper account, every buy / sell / settle, and each market's total."""
    moves = [r for r in rows if r.get("type") in ("trade", "exit", "settle")]
    by_market: dict[str, int] = {}
    for r in moves:
        if r.get("type") in ("exit", "settle"):
            ev = str(r.get("event"))
            by_market[ev] = by_market.get(ev, 0) + int(r.get("pnl") or 0)
    done = {str(r.get("event")) for r in moves if r.get("type") == "settle"}
    closed = {m: v for m, v in by_market.items() if m in done}
    acct = getattr(bot, "acct", None)
    held = dict(acct.held) if acct else {}
    return {
        "moves": [
            {
                **r,
                "market_total": closed.get(str(r.get("event")))
                if r.get("type") == "settle"
                else None,
            }
            for r in reversed(moves[-300:])
        ],
        "realized": sum(by_market.values()),
        "markets": len(closed),
        "markets_won": sum(1 for v in closed.values() if v > 0),
        "cash": acct.cash if acct else 0,
        "start": acct.start if acct else 0,
        "held": [{"ticker": t, **h} for t, h in held.items()],
        "held_cost": sum(int(h.get("cost") or 0) for h in held.values()),
    }


def to_csv(rows: list[dict[str, Any]]) -> bytes:
    cols: list[str] = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({c: json.dumps(v) if isinstance(v, (dict, list)) else v for c, v in r.items()})
    return buf.getvalue().encode()


def serve(bot: AIBot, port: int | None = None) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/data"):
                body, ctype = json.dumps(data(bot), default=str).encode(), "application/json"
            elif self.path.startswith("/download/aibot.csv"):
                body, ctype = to_csv(bot.log.rows()), "text/csv"
            elif self.path in ("/", "/index.html"):
                body, ctype = PAGE.encode(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            if ctype == "text/csv":
                self.send_header("Content-Disposition", "attachment; filename=aibot.csv")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("0.0.0.0", port or int(os.getenv("PORT", "8080"))), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
