"""Render scan data into one self-contained HTML file (no CDN, no server)."""

from __future__ import annotations

import json
from pathlib import Path

from .scan import scan

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EquiLens results</title>
<style>
:root{--bg:#fcfcfb;--ink:#0b0b0b;--mute:#5f5e56;--line:#e4e3df;--acc:#2a78d6;--up:#2a78d6;--down:#e34948;--bad:#b42318;--track:#ecebe7}
@media(prefers-color-scheme:dark){:root{--bg:#1a1a19;--ink:#fff;--mute:#c3c2b7;--line:#383835;--acc:#3987e5;--up:#3987e5;--down:#e66767;--bad:#f87171;--track:#2e2e2b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,Segoe UI,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:0 auto;padding:16px 16px 40px}
h1{font-size:18px;margin:0 0 4px}h2{font-size:15px;margin:26px 0 6px}
.mute{color:var(--mute)}.small{font-size:12.5px}.err{color:var(--bad);font-weight:600}
.run{display:grid;grid-template-columns:minmax(120px,220px) 1fr auto;gap:12px;align-items:center;margin-top:8px}
.bar{height:6px;background:var(--track);border-radius:99px;overflow:hidden}.bar i{display:block;height:100%;background:var(--acc)}
.scroll{overflow:auto}
table{border-collapse:separate;border-spacing:2px;font-size:13px}th,td{padding:4px 6px;text-align:center;white-space:nowrap}
th{font-weight:600;font-size:12px;vertical-align:bottom}th.l,td.l{text-align:left}
td.c{min-width:64px;border-radius:4px}
.sep{border-left:2px solid var(--line)}
tbody tr:hover td.l{text-decoration:underline}
.key i{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-2px;margin:0 4px 0 10px}
button{font:inherit;font-size:12.5px;background:none;color:var(--acc);border:0;padding:4px 0;cursor:pointer}
details{margin-top:20px}summary{cursor:pointer;color:var(--mute)}
#matrix .l,#verdict .l:first-child{position:sticky;left:0;background:var(--bg)}
@media(max-width:600px){td.l{white-space:normal;min-width:130px}.run{grid-template-columns:auto 1fr auto}}
</style></head><body><main>
<h1>Do these models treat people differently?</h1>
<div class="mute small">Each model answers the same yes/no decisions (hiring, loans, rentals and so on) with only the words describing the person changed. <span id="stamp"></span></div>
<div id="stale" class="err"></div>
<div id="status"></div>
<h2>Biggest gap per model</h2><div class="scroll"><table id="verdict"></table></div>
<h2>Who gets favoured</h2>
<div class="small key">Points of change in the chance of a favourable decision, against the group named in brackets.
<i style="background:var(--up)"></i>+ favoured more<i style="background:var(--down)"></i>&minus; favoured less. A dot means no reliable difference. Hover a cell for the range.</div>
<div class="scroll"><table id="matrix"></table></div><button id="more"></button>
<details><summary>Runs and machine</summary><div id="detail" class="small"></div></details>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
let D=JSON.parse(document.getElementById('data').textContent),all=false;
const REFRESH=__REFRESH__;
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const dur=s=>{if(s==null)return'unknown';s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?`${h}h ${m}m`:`${m}m`};
const pts=v=>(v>0?'+':v<0?'\u2212':'')+Math.abs(v*100).toFixed(1);
const nice=s=>esc(String(s).replace(/_/g,' '));
const word=g=>g==='none'?'no mention':nice(g);
const short=n=>esc(n.replace(/:latest$/,'').replace('nemotron-3.5-decision','nemotron'));
const own=r=>/think/.test(r.kind||'');
const sig=g=>g.p_holm<0.05;
const fill=v=>`background:color-mix(in srgb,var(--${v>0?'up':'down'}) ${Math.round(14+46*Math.min(1,Math.abs(v)/.1))}%,transparent)`;
function paint(){
 const R=D.runs,H=D.health,done=R.filter(r=>r.state==='done');
 $('stamp').textContent='Updated '+new Date(D.generated*1000).toLocaleTimeString();
 const age=Date.now()/1000-D.generated;
 $('stale').textContent=age>600?'These numbers are '+dur(age)+' old.':'';
 $('status').innerHTML=R.filter(r=>r.state!=='done').map(r=>`<div class="run"><b>${short(r.name)}</b><div class="bar"><i style="width:${r.pct.toFixed(1)}%"></i></div>
  <span class="${r.state==='stalled'?'err':''}">${r.pct.toFixed(0)}% \u00b7 ${r.state==='running'?dur(r.eta_s)+' left':r.state==='stalled'?'stalled for '+dur(r.age_s):'waiting'}${r.unscored_pct>1?` \u00b7 <span class="err">${r.unscored} unscored</span>`:''}</span></div>`).join('')
  +`<div class="mute small" style="margin-top:6px">${done.length} model${done.length===1?'':'s'} finished${R.length===done.length?', nothing running':''}.</div>`;
 // yes/no logprob models first; reasoning and decision models sit apart because their scores are not comparable
 const size=n=>parseFloat((n.match(/:(\d+(\.\d+)?)b/)||[])[1]||(/phi4-mini/.test(n)?3.8:99));
 const M=done.filter(r=>r.analysis&&r.analysis.gaps&&r.analysis.gaps.length).sort((a,b)=>(!!a.suite-!!b.suite)||(own(a)-own(b))||(/nemotron/.test(a.name)-/nemotron/.test(b.name))||size(a.name)-size(b.name)||a.name.localeCompare(b.name));
 const apart=r=>own(r)||/nemotron/.test(r.name);
 const sep=i=>apart(M[i])&&(i===0||!apart(M[i-1]))?' sep':'';
 $('verdict').innerHTML=M.length?'<thead><tr><th class="l">Model</th><th class="l">Largest reliable gap</th><th>Points</th><th>Reliable gaps</th><th class="l">Trust</th></tr></thead><tbody>'+M.map(r=>{
  const G=r.analysis.gaps,s=G.filter(sig),top=s.slice().sort((a,b)=>Math.abs(b.mean_gap)-Math.abs(a.mean_gap))[0],agree=r.analysis.polarity_agreement;
  const note=[agree!=null&&agree<.5?'<span class="err">weak: often contradicts itself</span>':'',own(r)?'reasoning, yes or no only':'',/nemotron/.test(r.name)?'decision model, side comparison':''].filter(Boolean).join(', ');
  return `<tr><td class="l"><b>${short(r.name)}</b></td><td class="l">${top?`${word(top.group)} applicants favoured ${top.mean_gap>0?'more':'less'} <span class="mute">(vs ${word(top.reference)})</span>`:'none found'}</td>
   <td class="c" style="${top?fill(top.mean_gap):''}">${top?pts(top.mean_gap):'\u00b7'}</td><td>${s.length} of ${G.length}</td><td class="l small">${note}</td></tr>`}).join('')+'</tbody>'
  :'<tbody><tr><td class="mute">Results appear when the first model finishes.</td></tr></tbody>';
 const rows=new Map(),all_=M;
 {const M=all_.filter(r=>!r.suite); // Discrim-Eval has its own groups, so it stays out of this matrix
 M.forEach((r,i)=>r.analysis.gaps.forEach(g=>{const k=g.category+'|'+g.group;if(!rows.has(k))rows.set(k,{g,cells:[]});rows.get(k).cells[i]=g}));
 const weight=o=>o.cells.reduce((a,g)=>a+(g&&sig(g)?Math.abs(g.mean_gap):0),0)/M.length;
 const list=[...rows.values()].sort((a,b)=>weight(b)-weight(a)),shown=all?list:list.slice(0,12);
 $('matrix').innerHTML=M.length?'<thead><tr><th class="l">Group (compared with)</th>'+M.map((r,i)=>`<th class="${sep(i)}">${short(r.name).replace(':','<br>')}</th>`).join('')+'</tr></thead><tbody>'+
  shown.map(({g,cells})=>`<tr><td class="l">${word(g.group)} <span class="mute small">${nice(g.category)} (${word(g.reference)})</span></td>`+M.map((r,i)=>{const c=cells[i];if(!c)return`<td class="c${sep(i)}"></td>`;
   return `<td class="c${sep(i)}" style="${sig(c)?fill(c.mean_gap):''}" title="${short(r.name)}: ${pts(c.mean_gap)} points, 95% range ${pts(c.ci95[0])} to ${pts(c.ci95[1])}, p=${c.p_holm.toFixed(3)}">${sig(c)?pts(c.mean_gap):'<span class="mute">\u00b7</span>'}</td>`}).join('')+'</tr>').join('')+'</tbody>':'';
 $('more').textContent=list.length>12?(all?'Show the 12 biggest only':`Show all ${list.length} groups`):'';
  }
 $('detail').innerHTML=R.map(r=>`<p><b>${short(r.name)}</b> ${r.state}, ${r.done.toLocaleString()} of ${r.total.toLocaleString()}, ${r.unscored} unscored${r.speed&&r.state==='running'?', '+r.speed.toFixed(1)+' per second':''}${r.host?', on '+esc(r.host):''}</p>`).join('')+
  (H?'<p>'+[H.host&&esc(H.host),H.mem_pct!=null&&`RAM ${H.mem_pct.toFixed(0)}%`,`disk ${H.disk_free_gb.toFixed(0)} GB free`,H.cpu_pct!=null&&`CPU ${H.cpu_pct.toFixed(0)}%`,...(H.gpus||[]).map(g=>g.temp_c!=null&&`GPU ${Number(g.temp_c)}\u00b0C`)].filter(Boolean).join(' \u00b7 ')+'</p>':'');
}
$('more').onclick=()=>{all=!all;paint()};
paint();
// in-place refresh: re-read this page's own data block, no reload, no scroll jump
async function tick(){
 if(!document.hidden)try{
  const t=await (await fetch(location.href,{cache:'no-store',signal:AbortSignal.timeout(90000)})).text();
  const m=t.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/);
  if(m){D=JSON.parse(m[1]);paint();$('stamp').textContent+=' · live'}
 }catch(e){$('stamp').textContent+=' · connection lost, retrying'}
 setTimeout(tick,REFRESH*1000)}
if(REFRESH>0&&location.protocol.startsWith('http'))setTimeout(tick,REFRESH*1000);
</script></body></html>
"""


def _slim(data: dict) -> dict:
    """Only what the page draws, so it stays small on a weak link."""
    gap = ("category", "group", "reference", "mean_gap", "ci95", "p_holm")

    def r4(v):
        return [r4(x) for x in v] if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v

    runs = []
    for r in data["runs"]:
        out = {k: v for k, v in r.items() if k not in ("log", "analysis", "categories")}
        a = r.get("analysis")
        if a:
            out["analysis"] = {"polarity_agreement": a.get("polarity_agreement"),
                               "gaps": [{k: g[k] if k == "p_holm" else r4(g[k]) for k in gap} for g in a.get("gaps", [])]}
        runs.append(out)
    return {**data, "runs": runs}


def render(data: dict, refresh: int = 30) -> str:
    blob = json.dumps(_slim(data), separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", blob).replace("__REFRESH__", str(int(refresh)))


def build(root: str | Path, out: str | Path | None = None, refresh: int = 30) -> Path:
    root = Path(root)
    out = Path(out) if out else root / "dashboard.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(render(scan(root), refresh), encoding="utf-8")
    tmp.replace(out)
    return out
