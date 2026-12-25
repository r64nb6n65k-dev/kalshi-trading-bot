"""The AI-only dashboard: one clean page, market by market."""

from __future__ import annotations

from typing import Any

from kalshi_bot.weather.fees import fee_cents


def ai_markets(calls: list[dict[str, Any]], orders: list[dict[str, Any]],
               settles: list[dict[str, Any]], results: dict[str, str],
               fee_rate: float = 0.07, keep: int = 40) -> dict[str, Any]:  # fmt: skip
    """Group Claude's calls, the bot's orders and the outcome per market."""
    by: dict[str, dict[str, Any]] = {}
    for c in calls:
        t = str(c.get("ticker"))
        m = by.setdefault(t, {"ticker": t, "calls": [], "buy": None, "sell": None,
                              "result": results.get(t), "pnl_cents": None})  # fmt: skip
        m["calls"].append(c)
    for o in orders:
        if o.get("kind") != "ai" or not int(o.get("filled") or 0):
            continue
        t = str(o.get("ticker"))
        m = by.setdefault(t, {"ticker": t, "calls": [], "buy": None, "sell": None,
                              "result": results.get(t), "pnl_cents": None})  # fmt: skip
        m["buy" if o.get("action") == "buy" else "sell"] = o
    settled = {str(s.get("ticker")): s for s in settles}
    wins = losses = 0
    pnl_total = 0
    open_now = []
    for t, m in by.items():
        m["calls"].sort(key=lambda r: str(r.get("t", "")))
        b = m["buy"]
        if b is None:
            continue
        s = settled.get(t)
        if s is None:
            open_now.append(t)
            continue
        pnl = int(s.get("pnl") or 0) - fee_cents(int(b.get("fill_price") or 0),
                                                 int(b.get("filled") or 0), fee_rate)  # fmt: skip
        m["pnl_cents"] = pnl
        m["how"] = "sold early" if s.get("result") == "sold" else "held to the end"
        pnl_total += pnl
        wins += pnl > 0
        losses += pnl <= 0
    markets = sorted(by.values(), key=lambda m: str((m["calls"] or [{}])[-1].get("t", "")),
                     reverse=True)[:keep]  # fmt: skip
    done = wins + losses
    return {
        "markets": markets,
        "summary": {"bets": done + len(open_now), "wins": wins, "losses": losses,
                    "open": len(open_now), "pnl_cents": pnl_total,
                    "win_pct": round(100 * wins / done, 1) if done else None},  # fmt: skip
    }


AI_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kalshi Bot - AI analyst</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--line:#30363d;--text:#e6edf3;--dim:#8b949e;
--good:#3fb950;--bad:#f85149;--warn:#d29922;--link:#58a6ff}
*{box-sizing:border-box}body{font-family:system-ui,-apple-system,sans-serif;background:var(--bg);
color:var(--text);margin:0;padding:14px 16px 40px;max-width:820px;margin-inline:auto}
h1{font-size:22px;margin:4px 0}h2{font-size:15px;margin:22px 0 8px;color:var(--dim);
text-transform:uppercase;letter-spacing:.04em}
.top{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.badge{padding:3px 9px;border-radius:999px;font-size:12px;font-weight:700}
.paper{background:#3fb95033;color:var(--good)}.live{background:#f8514933;color:var(--bad)}
.sub{color:var(--dim);font-size:13px;margin:4px 0}
.warn{background:#d2992222;border:1px solid var(--warn);border-radius:10px;padding:10px;
font-size:14px;margin-top:10px}
.g{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.c{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}
.k{color:var(--dim);font-size:12px}.v{font-size:22px;font-weight:700;margin-top:2px}
.pos{color:var(--good)}.neg{color:var(--bad)}
.m{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;
margin-bottom:10px}.m.win{border-left:4px solid var(--good)}.m.loss{border-left:4px solid var(--bad)}
.m.open{border-left:4px solid var(--link)}
.mh{display:flex;justify-content:space-between;gap:8px;font-weight:700;font-size:15px}
.call{border-top:1px solid var(--line);padding:8px 0 2px;font-size:14px}
.tag{font-size:11px;padding:1px 7px;border-radius:999px;background:#30363d;color:var(--dim);
margin-right:6px}.act{font-weight:600}.act.buy{color:var(--link)}.act.sell{color:var(--warn)}
details summary{cursor:pointer;color:var(--dim);font-size:13px;margin-top:3px}
.why{font-size:13px;color:#c9d1d9;margin:6px 0 2px;line-height:1.4}
a{color:var(--link)}.empty{color:var(--dim)}
</style></head><body>
<div class=top><h1 id=h1>🎯 AI chart analyst</h1><span id=mode class=badge>…</span></div>
<div class=sub id=status>Loading…</div><div id=warn></div>
<div id=hsec><h2>🌡️ Hourly temperature bets (paper, no AI)</h2><div class=sub>NYC, Chicago, Miami
and LA hourly temperatures. <b>Single bets</b> only when the reading right now is already on our side
of the line. <b>Hedged pairs</b> 6 am–8 pm Central, not LA. Odds follow the actual temperature trend
from the last 2½ hours of station readings. Paper unless switched to live.</div>
<div class=g id=htiles></div><div id=hwarn></div>
<h2>Why no bet (latest check, each city)</h2><div id=hwhy></div>
<h2>Bets</h2><div id=hpos></div></div>
<div id=wxsec><h2>🌦️ Weather Claude (paper)</h2><div class=sub>Claude looks at every Kalshi
weather market (highs, lows, hourly, rain, snow, all of it) with the weather service forecast,
station readings and web search, and makes every trading decision itself. Paper only.</div>
<div class=g id=wtiles></div><div id=whold></div><h2>Weather trades</h2><div id=wtrades></div>
<h2>Weather looks</h2><div id=wlist></div></div>
<div id=btcsec><h2>Results</h2><div class=g id=tiles></div>
<h2>🧠 Claude in charge (paper)</h2><div class=sub>Claude looks at the chart every minute and
makes every decision itself: whether to trade, which side, when to take profit or cut. Paper only.
<a href="/chart.png" target=_blank>See the last chart it looked at</a></div>
<div class=g id=ctiles></div><div id=clist></div>
<h2>Markets</h2><div class=sub>Newest first. Each market shows every time Claude studied the
charts and what the bot did.</div><div id=list></div></div>
<p class=sub><span id=oldcsv><a href="/download/trades.csv">Trades CSV</a> ·
<a href="/download/settlements.csv">Settlements CSV</a> ·
<a href="/download/ai.csv">AI calls CSV</a> ·
<a href="/download/chart.csv">Chart test CSV</a> ·
<a href="/download/weather_claude.csv">Weather Claude CSV</a> · </span>
<a href="/download/hedge.csv">Hourly bets CSV</a> · <span class=sub>v1.1</span></p>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const money=c=>(c<0?'-':'+')+'$'+(Math.abs(c)/100).toFixed(2);
const ct=t=>t?new Date(t).toLocaleTimeString([],{hour:'numeric',minute:'2-digit'}):'';
function win(tk){const m=/-(\\d\\d)([A-Z]{3})(\\d\\d)(\\d\\d)(\\d\\d)-/.exec(tk||'');if(!m)return tk;
const mon={JAN:0,FEB:1,MAR:2,APR:3,MAY:4,JUN:5,JUL:6,AUG:7,SEP:8,OCT:9,NOV:10,DEC:11}[m[2]];
const end=new Date(Date.UTC(2000+ +m[1],mon,+m[3],+m[4]+5,+m[5]));// ET->UTC (standard time)
const st=new Date(end-15*60000);return ct(st)+'–'+ct(end)}
function tile(k,v,cls){return `<div class=c><div class=k>${k}</div><div class="v ${cls||''}">${v}</div></div>`}
async function r(){try{
const d=await(await fetch('/api/data',{cache:'no-store'})).json(),a=d.ai_view||{},s=a.summary||{};
const live=d.mode==='live';$('mode').textContent=live?'LIVE':'PAPER';$('mode').className='badge '+(live?'live':'paper');
const st=d.ai_status||{};
$('status').textContent=`Bitcoin 15-minute markets · Claude spent today $${((d.ai_spent_cents||0)/100).toFixed(2)} of $${((d.ai_budget_cents||0)/100).toFixed(2)}`+(st.checked_at?` · checked ${ct(st.checked_at)}`:'');
$('warn').innerHTML=st.error?`<div class=warn>⚠️ ${esc(st.error)}</div>`:'';
$('tiles').innerHTML=tile('Profit after fees',s.pnl_cents==null?'-':money(s.pnl_cents),s.pnl_cents>0?'pos':s.pnl_cents<0?'neg':'')+
tile('Won – Lost',`${s.wins||0} – ${s.losses||0}`)+tile('Win rate',s.win_pct==null?'-':s.win_pct+'%')+
tile('Bets',s.bets||0)+tile('Open now',s.open||0)+tile('Claude calls',(d.ai_board||{}).calls||0);
const h=d.hedge||{},hb=h.board||{},hs=h.status||{},sh=hb.by_shape||{};
$('hsec').style.display=h.on?'':'none';
const others=d.ai_on||(d.chart||{}).on||(d.wx||{}).on;
$('oldcsv').style.display=others?'':'none';
if(h.on){
$('hwarn').innerHTML='';
if(!others){$('h1').textContent='🌡️ Hourly temperature bets';$('mode').textContent=h.live?'LIVE':'PAPER';$('mode').style.background=h.live?'#b91c1c':'';$('status').textContent=`${hs.odds_events||0} hourly markets with live odds last check`+(hs.checked_at?` · checked ${ct(hs.checked_at)}`:'')+` · ${h.size||''}${h.deeper?' (buys up the prices while it still passes the rules)':''} · ${h.singles?'singles + pairs':'pairs only'}`;}
const sw=(k,l)=>{const v=sh[k]||{};return tile(l,v.settled?`${v.wins}–${v.settled-v.wins} · ${money(v.pnl_cents)}`:'-')};
$('htiles').innerHTML=tile('Paper profit (after fees)',money(hb.pnl_cents||0),hb.pnl_cents>0?'pos':hb.pnl_cents<0?'neg':'')+
tile('Today',money(h.today_pnl||0),h.today_pnl>0?'pos':h.today_pnl<0?'neg':'')+
tile('Won – Lost',`${hb.wins||0} – ${(hb.settled||0)-(hb.wins||0)}`)+tile('Win rate',hb.settled?Math.round(100*hb.wins/hb.settled)+'%':'-')+
sw('single','Single bets')+sw('pair','Hedged pairs')+
tile('Open now',hb.open||0)+tile('Money in open bets',`$${((hb.invested_open_cents||0)/100).toFixed(2)}`);
$('hwarn').innerHTML=(h.live?`<div class=warn>🔴 LIVE: real orders, ${h.live_size} a bet. Lost today $${((h.live_lost_today||0)/100).toFixed(2)}${h.live_limit?` of the $${(h.live_limit/100).toFixed(2)} daily limit`:' (no daily limit)'} · $${((h.live_open||0)/100).toFixed(2)} in open live bets${h.live_max_open?` (cap $${(h.live_max_open/100).toFixed(2)})`:''}.</div>`:'')+(hs.error?`<div class=warn>⚠️ ${esc(hs.error)}</div>`:'');
$('hwhy').innerHTML=(h.why||[]).map(r=>`<div class=call>${ct(r.t)} · <b>${esc(r.city)}</b> · ${esc(r.event)}<div class=why>${esc(r.note)}</div></div>`).join('')||'<div class=empty>No checks logged yet.</div>';
$('hpos').innerHTML=(h.bets||[]).map(b=>`<div class=call>${ct(b.t)} · ${b.mode==='live'?'<span class=tag style="background:#b91c1c;color:#fff">LIVE</span> ':''}<b>${esc(b.city)}</b> · ${b.shape==='pair'?'hedged pair':'single'} · ×${b.n}${typeof b.wanted==='number'&&b.wanted>b.n?` of ${b.wanted} wanted`:''} · cost $${((b.cost_cents||0)/100).toFixed(2)} → `+
(b.pnl==null?'<b>open</b>':`<b>${b.how==='close'?'sold early':'settled'}</b> <span class="${b.pnl>0?'pos':'neg'}">${money(b.pnl)}</span>`)+
`<div class=why>${b.legs.map(esc).join(' + ')}${b.sold?' · <b>'+esc(b.sold.join(', '))+'</b>':''}${b.why?' · '+esc((b.why.match(/\\(([^)]*)\\)\\s*$/)||[])[1]||''):''}</div></div>`).join('')||'<div class=empty>No bets yet.</div>';}
const w=d.wx||{},wb=w.board||{},ws_=w.status||{};
$('wxsec').style.display=w.on?'':'none';$('btcsec').style.display=(d.ai_on||(d.chart||{}).on)?'':'none';
if(w.on){$('h1').textContent=(d.ai_on||(d.chart||{}).on||h.on)?'🎯 Paper tests':'🌦️ Weather Claude';
$('status').textContent=`Weather Claude spent today $${((w.spent||0)/100).toFixed(2)} of $${((w.budget||0)/100).toFixed(2)}`+
(ws_.events!=null?` · ${ws_.events} weather events open`:'')+(ws_.due!=null?` · ${ws_.due} waiting for a look`:'')+(ws_.checked_at?` · checked ${ct(ws_.checked_at)}`:'');
$('wtiles').innerHTML=tile('Paper profit (after fees)',money(wb.pnl_cents||0),wb.pnl_cents>0?'pos':wb.pnl_cents<0?'neg':'')+
tile('Won – Lost',`${wb.wins||0} – ${wb.losses||0}`)+tile('Win rate',wb.closed?Math.round(100*wb.wins/wb.closed)+'%':'-')+
tile('Open now',wb.open||0)+tile('Trades',wb.trades||0)+tile('Fees paid',`$${((wb.fees_cents||0)/100).toFixed(2)}`);
$('whold').innerHTML=(ws_.error?`<div class=warn>⚠️ ${esc(ws_.error)}</div>`:'')+((w.holding||[]).length?
'<div class=sub>Holding: '+w.holding.map(h=>`${esc(h.ticker)} ${h.side.toUpperCase()} ×${h.n} @${h.price}¢`).join(' · ')+'</div>':'');
const kn={buy:'Bought',sell:'Sold',settle:'Settled',rest:'Limit order',cancel:'Cancelled'};
$('wtrades').innerHTML=(w.trades||[]).map(r=>`<div class=call>${ct(r.t)} · <b>${kn[r.kind]||r.kind}</b> ${esc(r.ticker)} `+
`${(r.side||'').toUpperCase()} ×${r.n} @${r.price}¢`+(r.kind==='sell'||r.kind==='settle'?` → <span class="${r.pnl>0?'pos':'neg'}">${money(r.pnl||0)}</span>`:'')+
(r.maker?' <span class=tag>limit, no fee</span>':'')+`<div class=why>${esc(r.why)}</div></div>`).join('')||'<div class=empty>No trades yet.</div>';
$('wlist').innerHTML=(w.looks||[]).map(r=>`<div class=call>${ct(r.t)} · <b>${esc(r.title)}</b> · ${r.hours_left}h left · `+
`${r.markets} markets → ${esc(r.did)}`+(r.searches?` · ${r.searches} searches`:'')+` · next look ${ct(r.next_look)}`+
`<details><summary>Why</summary><div class=why>${esc(r.reasoning)}</div></details></div>`).join('')||'<div class=empty>No looks yet.</div>';}
const c=d.chart||{},cb=c.board||{};
if(!c.on){$('ctiles').innerHTML='';$('clist').innerHTML='<div class=sub>Off.</div>';}else{
$('ctiles').innerHTML=tile('Paper profit (after fees)',money(cb.pnl_cents||0),cb.pnl_cents>0?'pos':cb.pnl_cents<0?'neg':'')+
tile('Won – Lost',`${cb.wins||0} – ${cb.losses||0}`)+tile('Open now',cb.open||0)+
tile('Trades',cb.trades||0)+tile('Spent today',`$${((c.spent||0)/100).toFixed(2)}`)+
tile('Live bot (real)',s.pnl_cents==null?'-':money(s.pnl_cents),s.pnl_cents>0?'pos':s.pnl_cents<0?'neg':'');
$('clist').innerHTML=((c.status||{}).error?`<div class=warn>⚠️ ${esc(c.status.error)}</div>`:'')+
(c.looks||[]).map(r=>`<div class=call><span class=tag>${esc(r.step)}</span>${ct(r.t)} · ${win(r.ticker)} · `+
`${r.mins_left} min left · <b>${esc(r.action)}</b> (${Math.round(r.p_up)}% Up) → ${esc(r.did)}`+
`<details><summary>Why</summary><div class=why>${esc(r.reasoning)}</div></details></div>`).join('')||
'<div class=empty>No looks yet.</div>';}
const ms=a.markets||[];
$('list').innerHTML=ms.length?ms.map(m=>{
const b=m.buy,res=m.result,p=m.pnl_cents;
const cls=b?(p==null?'open':(p>0?'win':'loss')):'';
const side=b?(b.side==='yes'?'Up':'Down'):null;
const head=`<div class=mh><span>${win(m.ticker)}</span><span>${b?(p==null?'⏳ open':`<span class="${p>0?'pos':'neg'}">${p>0?'✅ won':'❌ lost'} ${money(p)}</span>`):'no bet'}</span></div>`+
`<div class=sub>${b?`Bet ${side} @${b.fill_price}¢ × ${b.filled}`+(m.how?` · ${m.how}`:''):'Claude looked, no bet'}`+
(res?` · market finished <b>${res==='yes'?'UP':'DOWN'}</b>`:'')+(m.calls[0]?` · target ${m.calls[0].target}`:'')+`</div>`;
const calls=m.calls.map(c=>{const act=c.action||'';const k=act.startsWith('bought')?'buy':act.startsWith('SOLD')?'sell':'';
return `<div class=call><span class=tag>${esc(c.step||'check')}</span>${ct(c.t)} · ${c.mins_left} min left · BTC ${c.price}<br>`+
(c.p_up==null?'':`Claude: <b>${c.p_up>=50?Math.round(c.p_up)+'% Up':Math.round(100-c.p_up)+'% Down'}</b> · `)+`Kalshi Up ${c.up_ask??'-'}¢ / Down ${c.down_ask??'-'}¢<br>`+
`<span class="act ${k}">→ ${esc(act||'')}</span><details><summary>Why</summary><div class=why>${esc(c.reasoning)}</div></details></div>`}).join('');
return `<div class="m ${cls}">${head}${calls}</div>`}).join(''):'<div class=empty>No markets yet. Claude studies each Bitcoin market at 10, 7 and 4 minutes left.</div>';
}catch(e){$('status').textContent="Dashboard can't reach the bot: "+e}}
r();setInterval(r,15000);
</script></body></html>"""
