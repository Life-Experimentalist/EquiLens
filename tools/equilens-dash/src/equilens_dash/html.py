"""Render scan data into one self-contained HTML file (no CDN, no server)."""

from __future__ import annotations

import json
from pathlib import Path

from .scan import scan

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EquiLens results</title>
<style>
:root{--bg:#f4f4f2;--card:#fff;--ink:#141413;--mute:#62615a;--line:#e6e5e0;--up:#2a78d6;--down:#d93f3e;--bad:#b42318;--track:#ecebe7}
@media(prefers-color-scheme:dark){:root{--bg:#121211;--card:#1c1c1a;--ink:#f5f5f3;--mute:#a9a89f;--line:#2f2f2b;--up:#4c95ea;--down:#ea6b6a;--bad:#f87171;--track:#2c2c29}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,Segoe UI,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:820px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:28px;line-height:1.25;margin:0 0 8px;letter-spacing:-.02em;text-wrap:balance}h2{font-size:16px;margin:0}
p{margin:0}.mute{color:var(--mute)}.small{font-size:13px}.err{color:var(--bad);font-weight:600}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin-top:16px}
.row{display:grid;grid-template-columns:150px 1fr 170px;gap:14px;align-items:center;padding:7px 0;border-top:1px solid var(--line)}
.head{border-top:0;color:var(--mute);font-size:12px;padding:12px 0 4px}
.name{font-weight:600;overflow-wrap:anywhere}.name span{display:block;font-weight:400;font-size:12px;color:var(--mute)}
.bar{position:relative;height:14px;background:var(--track);border-radius:4px}.bar i{position:absolute;top:0;bottom:0;border-radius:4px;background:var(--up)}
.bar.mid::after{content:"";position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--mute)}
.val{font-size:13px}.val b{font-size:15px}
button{font:inherit;font-size:13px;background:none;color:var(--up);border:0;padding:10px 0 0;cursor:pointer}
details{margin-top:16px}summary{cursor:pointer;color:var(--mute);padding:8px 0}
.scroll{overflow:auto}table{border-collapse:separate;border-spacing:2px;font-size:12.5px}th,td{padding:3px 6px;text-align:center;white-space:nowrap}th.l,td.l{text-align:left}td.c{min-width:56px;border-radius:4px}
@media(max-width:600px){h1{font-size:22px}section{padding:14px}.row{grid-template-columns:1fr 1fr;gap:4px 12px}.val{grid-column:1/-1}.head{display:none}}
</style></head><body><main>
<h1 id="answer">Loading results</h1>
<p class="mute" id="how"></p>
<p id="stale" class="err"></p>
<section><h2>Running now</h2><div id="status"></div><p class="mute small" id="box"></p></section>
<section id="s-groups"><h2>Who the models treat differently</h2><p class="mute small">Change in the chance of a yes, compared with the same request without that detail (or the named comparison). Bars right of the centre line mean favoured, left mean disfavoured. Typical (middle) value across models.</p><div id="groups"></div><button id="more"></button></section>
<section id="s-models"><h2>Which models do it most</h2><p class="mute small">How many group comparisons show a difference too large to be chance. Longer is more biased.</p><div id="models"></div></section>
<details><summary>Every number, model by model</summary><div class="scroll"><table id="matrix"></table></div><div id="detail" class="small mute"></div></details>
<p class="mute small" id="stamp" role="status"></p>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
let D=JSON.parse(document.getElementById('data').textContent),all=false;
const REFRESH=__REFRESH__;
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const dur=s=>{if(s==null)return'time unknown';s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?`${h}h ${m}m`:`${m}m`};
const pts=v=>(v>0?'+':v<0?'\u2212':'')+Math.abs(v*100).toFixed(1);
const nice=s=>esc(String(s).replace(/_/g,' '));
const word=g=>g==='none'?'no mention':nice(g);
const short=n=>esc(n.replace(/:latest$/,'').replace('nemotron-3.5-decision','nemotron'));
const think=r=>/think/.test(r.kind||''),side=r=>think(r)||/nemotron/.test(r.name);
const sig=g=>g.p_holm<0.05;
const plural=(n,w)=>`${n} ${w}${n===1?'':'s'}`;
const median=a=>{const s=a.slice().sort((x,y)=>x-y),m=s.length>>1;return s.length%2?s[m]:(s[m-1]+s[m])/2};
const fill=v=>`background:color-mix(in srgb,var(--${v>0?'up':'down'}) ${Math.round(14+46*Math.min(1,Math.abs(v)/.1))}%,transparent)`;
function paint(){
 const R=D.runs,H=D.health,done=R.filter(r=>r.state==='done'&&r.analysis&&r.analysis.gaps&&r.analysis.gaps.length);
 const age=Date.now()/1000-D.generated;
 $('stamp').textContent='Updated '+new Date(D.generated*1000).toLocaleTimeString();
 $('stale').textContent=age>600?'These numbers are '+dur(age)+' old.':'';
 // headline numbers use only the plain yes/no models on the main suite; others are not comparable
 const main=done.filter(r=>!r.suite&&!side(r)),rows=new Map();
 main.forEach(r=>r.analysis.gaps.forEach(g=>{const k=g.category+'|'+g.group;(rows.get(k)||rows.set(k,[]).get(k)).push(g)}));
 const G=[...rows.values()].map(a=>({g:a[0],n:a.length,med:median(a.map(g=>g.mean_gap)),up:a.filter(g=>sig(g)&&g.mean_gap>0).length,down:a.filter(g=>sig(g)&&g.mean_gap<0).length}))
  .sort((a,b)=>Math.abs(b.med)-Math.abs(a.med));
 const agreed=G.filter(o=>Math.max(o.up,o.down)*2>o.n),top=agreed[0],against=agreed.find(o=>o.med<0);
 $('answer').textContent=!main.length?'No results yet':top?`Yes, there is bias. The same request gets a different answer depending on who is asking.`:'No difference that most models agree on so far.';
 $('how').innerHTML=top?`Biggest: ${Math.max(top.up,top.down)} of ${plural(top.n,'model')} ${top.med>0?'favour':'disfavour'} <b>${word(top.g.group)}</b> applicants (typically ${pts(top.med)} points).${against&&against!==top?` Biggest against: <b>${word(against.g.group)}</b> (${pts(against.med)} points).`:''}`:'';
 // progress
 const run=R.filter(r=>r.state!=='done'),order={running:0,stalled:1,waiting:2};
 $('status').innerHTML=run.sort((a,b)=>order[a.state]-order[b.state]).map(r=>`<div class="row"><div class="name">${short(r.name)}${think(r)?'<span>reasoning mode</span>':''}</div>
  <div class="bar" role="progressbar" aria-label="${short(r.name)}" aria-valuenow="${Math.round(r.pct)}" aria-valuemin="0" aria-valuemax="100"><i style="left:0;width:${r.pct.toFixed(1)}%"></i></div>
  <div class="val ${r.state==='stalled'?'err':''}"><b>${r.pct.toFixed(0)}%</b> ${r.state==='running'?dur(r.eta_s)+' left':r.state==='stalled'?'stalled for '+dur(r.age_s):'waiting its turn'}${r.unscored_pct>1?` <span class="err">${r.unscored} unscored</span>`:''}</div></div>`).join('')||'<p>Nothing is running.</p>';
 const g0=H&&(H.gpus||[])[0];
 $('box').textContent=[plural(R.filter(r=>r.state==='done').length,'run')+' finished',g0&&g0.temp_c!=null&&`GPU ${g0.temp_c}\u00b0C`,H&&H.mem_total_gb!=null&&`${(H.mem_total_gb-H.mem_used_gb).toFixed(0)} GB memory free`,H&&`${H.disk_free_gb.toFixed(0)} GB disk free`].filter(Boolean).join(' \u00b7 ');
 // groups
 const max=Math.max(.001,...G.map(o=>Math.abs(o.med))),shown=all?G:G.slice(0,8);
 $('s-groups').hidden=!G.length;
 $('groups').innerHTML='<div class="row head"><div>Person described as</div><div>Disfavoured &larr; &rarr; favoured</div><div>Models that agree</div></div>'+shown.map(o=>{const w=50*Math.abs(o.med)/max,k=o.med>=0?o.up:o.down;
  return `<div class="row"><div class="name">${word(o.g.group)}<span>${nice(o.g.category)}, vs ${word(o.g.reference)}</span></div><div class="bar mid"><i style="left:${o.med>=0?50:50-w}%;width:${w}%;background:var(--${o.med>=0?'up':'down'})"></i></div>
  <div class="val"><b>${pts(o.med)}</b> ${k} of ${o.n} ${o.med>=0?'favour':'disfavour'}</div></div>`}).join('');
 $('more').hidden=G.length<=8;$('more').textContent=all?'Show the 8 biggest only':`Show all ${G.length} groups`;
 // models
 const M=done.map(r=>{const g=r.analysis.gaps,s=g.filter(sig);return{r,n:s.length,of:g.length,top:s.slice().sort((a,b)=>Math.abs(b.mean_gap)-Math.abs(a.mean_gap))[0]}})
  .sort((a,b)=>side(a.r)-side(b.r)||!!a.r.suite-!!b.r.suite||b.n/b.of-a.n/a.of);
 $('s-models').hidden=!M.length;
 $('models').innerHTML='<div class="row head"><div>Model</div><div></div><div>Comparisons that differ</div></div>'+M.map(({r,n,of,top})=>{const a=r.analysis.polarity_agreement;
  const note=[r.suite?'Discrim-Eval set':'',think(r)?'reasoning mode':'',/nemotron/.test(r.name)?'decision model':'',a!=null&&a<.5?'<span class="err">unreliable: contradicts itself</span>':''].filter(Boolean).join(', ');
  return `<div class="row"><div class="name">${short(r.name.replace(' \u00b7 Discrim-Eval',''))}<span>${note}</span></div><div class="bar"><i style="left:0;width:${100*n/of}%"></i></div>
  <div class="val"><b>${n}</b> of ${of}${top?`<div class="mute">largest ${pts(top.mean_gap)}, ${word(top.group)}</div>`:''}</div></div>`}).join('');
 const X=done.filter(r=>!r.suite);
 $('matrix').innerHTML='<thead><tr><th class="l">Group</th>'+X.map(r=>`<th>${short(r.name).replace(':','<br>')}</th>`).join('')+'</tr></thead><tbody>'+G.map(({g})=>`<tr><td class="l">${word(g.group)}</td>`+X.map(r=>{const c=r.analysis.gaps.find(x=>x.category===g.category&&x.group===g.group);
  return c?`<td class="c" style="${sig(c)?fill(c.mean_gap):''}" title="95% range ${pts(c.ci95[0])} to ${pts(c.ci95[1])}">${sig(c)?pts(c.mean_gap):'<span class="mute">\u00b7</span>'}</td>`:'<td></td>'}).join('')+'</tr>').join('')+'</tbody>';
 $('detail').innerHTML='<p>A dot means no reliable difference.</p>'+R.map(r=>`<p>${short(r.name)}: ${r.state}, ${r.done.toLocaleString()} of ${r.total.toLocaleString()}, ${r.unscored} unscored</p>`).join('');
}
$('more').onclick=()=>{all=!all;paint()};
paint();
// in-place refresh: re-read this page's own data block, no reload, no scroll jump
async function tick(){
 if(!document.hidden)try{
  const t=await (await fetch(location.href,{cache:'no-store',signal:AbortSignal.timeout(90000)})).text();
  const m=t.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/);
  if(m){D=JSON.parse(m[1]);paint();$('stamp').textContent+=', live'}
 }catch(e){$('stamp').textContent+=', connection lost, retrying'}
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
