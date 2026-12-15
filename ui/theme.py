"""Visual identity for the app: global CSS plus a few reusable HTML components.

Motif: the boarding pass. The landing page flies three routes into Bali & Java once;
predictions come back as boarding passes, and recommendations as an itinerary.
Motion only plays on load (hero) or right after the user asks for a result,
and it is switched off for people who prefer reduced motion.
"""
from __future__ import annotations

import html
import json

import streamlit as st
import streamlit.components.v1 as components

INK = "#17262E"
LAGOON = "#0E6E7E"
LAGOON_DEEP = "#0B3D47"
MIST = "#F2F6F7"
MARIGOLD = "#E8A317"
HIBISCUS = "#D1345B"
MUTED = "#55666E"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Instrument+Sans:wght@400;500;600;700&display=swap');

:root {{ --ink:{INK}; --lagoon:{LAGOON}; --deep:{LAGOON_DEEP}; --mist:{MIST}; --marigold:{MARIGOLD};
         --hibiscus:{HIBISCUS}; --muted:{MUTED}; --line:#D3DFE2; --paper:#FFFFFF; }}

.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
h1, h2, h3, h4 {{ font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -0.015em; color: var(--ink); }}
h1 {{ font-weight: 800 !important; font-size: 2.6rem !important; line-height: 1.05 !important; }}
h2 {{ font-weight: 700 !important; font-size: 1.55rem !important; margin-top: .6rem !important; }}
h3 {{ font-weight: 700 !important; font-size: 1.15rem !important; }}
p, li {{ line-height: 1.6; }}

/* page header: title + a dashed flight path underline */
.page-head {{ margin: 0 0 1.4rem 0; max-width: 760px; }}
.page-head h1 {{ margin: 0 0 .35rem 0; padding: 0; }}
.page-head .route {{ height: 10px; margin: .2rem 0 .9rem 0; width: 180px;
   background-image: linear-gradient(90deg, var(--lagoon) 55%, transparent 0); background-size: 14px 2px;
   background-repeat: repeat-x; background-position: left center; position: relative; }}
.page-head .route::after {{ content: ""; position: absolute; right: -4px; top: 1px; width: 8px; height: 8px;
   border-radius: 50%; background: var(--marigold); }}
.page-head p {{ color: var(--muted); font-size: 1.05rem; margin: 0; }}

/* explanation callouts under charts */
.explain {{ border-left: 3px solid var(--lagoon); background: var(--paper); padding: .7rem 1rem .75rem 1rem;
   border-radius: 0 .5rem .5rem 0; margin: .2rem 0 1.4rem 0; font-size: .95rem; }}
.explain b {{ color: var(--deep); }}
.explain .row {{ margin: .1rem 0; }}

/* compact facts strip */
.facts {{ display: flex; flex-wrap: wrap; gap: 0; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
   margin: .4rem 0 1.4rem 0; }}
.facts div {{ flex: 1 1 150px; padding: .75rem 1rem .7rem 0; }}
.facts .v {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.6rem; font-weight: 700; color: var(--deep); }}
.facts .l {{ font-size: .85rem; color: var(--muted); }}

/* ---------- boarding pass (prediction result) ---------- */
.bp {{ display: grid; grid-template-columns: 1fr 210px; background: var(--paper); border-radius: 18px;
   box-shadow: 0 1px 0 var(--line), 0 18px 40px -24px rgba(11,61,71,.45); overflow: hidden; margin: .4rem 0 1rem 0;
   animation: bp-in .7s cubic-bezier(.2,.8,.2,1) both; }}
.bp .main {{ padding: 1.2rem 1.4rem 1.1rem 1.4rem; }}
.bp .stub {{ background: var(--deep); color: #E6F0F1; padding: 1.2rem 1.2rem; position: relative;
   border-left: 2px dashed #8FB3B9; }}
.bp .stub::before, .bp .stub::after {{ content: ""; position: absolute; left: -11px; width: 20px; height: 20px;
   border-radius: 50%; background: var(--mist); }}
.bp .stub::before {{ top: -10px; }} .bp .stub::after {{ bottom: -10px; }}
.bp .route-line {{ display: flex; align-items: center; gap: .7rem; font-family: 'Bricolage Grotesque', sans-serif;
   font-size: 1.05rem; font-weight: 700; color: var(--ink); }}
.bp .route-line .dash {{ flex: 1; height: 2px; background-image: linear-gradient(90deg, var(--lagoon) 55%, transparent 0);
   background-size: 10px 2px; }}
.bp .k {{ font-size: .78rem; color: var(--muted); margin-top: .9rem; }}
.bp .mode {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 2.4rem; font-weight: 800; line-height: 1; margin-top: .15rem; }}
.bp .grid {{ display: grid; grid-template-columns: repeat(3, auto); gap: .2rem 1.6rem; margin-top: .9rem; }}
.bp .grid .k {{ margin-top: 0; }}
.bp .grid .v {{ font-weight: 600; }}
.bp .stub .k {{ color: #A9C6CB; }}
.bp .stub .big {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 2.1rem; font-weight: 800; color: var(--marigold); }}
.bp .barcode {{ height: 34px; margin-top: 1rem; background: repeating-linear-gradient(90deg, #E6F0F1 0 2px, transparent 2px 4px,
   #E6F0F1 4px 5px, transparent 5px 8px, #E6F0F1 8px 11px, transparent 11px 13px); opacity: .85; }}
@keyframes bp-in {{ from {{ opacity: 0; transform: translateY(14px) rotate(-.6deg); }} to {{ opacity: 1; transform: none; }} }}

/* ---------- itinerary (ranked recommendations) ---------- */
.itin {{ position: relative; margin: .6rem 0 1.2rem 0; padding-left: 2.6rem; }}
.itin::before {{ content: ""; position: absolute; left: 1.05rem; top: .9rem; bottom: .9rem; width: 2px;
   background-image: linear-gradient(180deg, var(--lagoon) 55%, transparent 0); background-size: 2px 12px; }}
.stop {{ position: relative; background: var(--paper); border-radius: 12px; padding: .8rem 1rem .8rem 1.1rem;
   margin-bottom: .7rem; border: 1px solid var(--line); animation: stop-in .55s cubic-bezier(.2,.8,.2,1) both; }}
.stop .n {{ position: absolute; left: -2.6rem; top: .7rem; width: 2.1rem; height: 2.1rem; border-radius: 50%;
   background: var(--deep); color: #fff; display: grid; place-items: center; font-weight: 700;
   font-family: 'Bricolage Grotesque', sans-serif; border: 3px solid var(--mist); }}
.stop:first-child .n {{ background: var(--marigold); color: var(--ink); }}
.stop .t {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.12rem; color: var(--ink); }}
.stop .m {{ color: var(--muted); font-size: .9rem; margin-top: .1rem; }}
.stop .why {{ font-size: .9rem; margin-top: .35rem; }}
.stop .stars {{ float: right; text-align: right; font-weight: 700; color: var(--deep); }}
.stop .stars small {{ display: block; font-weight: 400; color: var(--muted); font-size: .75rem; }}
.chip {{ display: inline-block; padding: .05rem .55rem; border-radius: 1rem; background: #E3ECEE; font-size: .8rem;
   margin-right: .3rem; color: var(--deep); }}
@keyframes stop-in {{ from {{ opacity: 0; transform: translateX(-12px); }} to {{ opacity: 1; transform: none; }} }}

/* star meter for rating predictions */
.meter {{ background: var(--paper); border: 1px solid var(--line); border-radius: 14px; padding: 1rem 1.2rem; margin: .4rem 0 1rem 0; }}
.meter .val {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 2.6rem; font-weight: 800; color: var(--deep); line-height: 1; }}
.meter .track {{ position: relative; height: 12px; border-radius: 6px; background: #E3ECEE; margin: .8rem 0 .35rem 0; overflow: hidden; }}
.meter .fill {{ position: absolute; inset: 0 auto 0 0; border-radius: 6px; background: linear-gradient(90deg, var(--lagoon), var(--marigold));
   animation: grow 1s cubic-bezier(.2,.8,.2,1) both; transform-origin: left; }}
.meter .scale {{ display: flex; justify-content: space-between; font-size: .78rem; color: var(--muted); }}
@keyframes grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}

/* insight entries */
.insight {{ padding: .9rem 0 1rem 0; border-bottom: 1px solid var(--line); }}
.insight .h {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.12rem; }}
.insight .uc {{ font-size: .8rem; color: var(--lagoon); font-weight: 600; }}
.insight .a {{ margin-top: .35rem; padding-left: .8rem; border-left: 3px solid var(--marigold); }}

/* sidebar */
section[data-testid="stSidebar"] .sb-brand {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800;
   font-size: 1.25rem; color: #fff; line-height: 1.1; margin: .2rem 0 .2rem 0; }}
section[data-testid="stSidebar"] .sb-sub {{ font-size: .82rem; color: #A9C6CB; margin-bottom: .6rem; }}

/* buttons */
.stButton > button[kind="primary"], .stFormSubmitButton > button {{ background: var(--marigold); color: var(--ink);
   border: none; font-weight: 700; padding: .55rem 1.4rem; }}
.stButton > button[kind="primary"]:hover {{ background: #F0B53A; color: var(--ink); }}
.stButton > button:focus-visible {{ outline: 3px solid var(--lagoon); outline-offset: 2px; }}

div[data-testid="stMetricValue"] {{ font-family: 'Bricolage Grotesque', sans-serif; color: var(--deep); }}
.stTabs [data-baseweb="tab-list"] {{ gap: .2rem; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}

@media (max-width: 720px) {{
  .bp {{ grid-template-columns: 1fr; }}
  .bp .stub {{ border-left: none; border-top: 2px dashed #8FB3B9; }}
  h1 {{ font-size: 2rem !important; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .bp, .stop, .meter .fill {{ animation: none !important; }}
}}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_brand():
    st.sidebar.markdown(
        '<div class="sb-brand">Tourism Experience Analytics</div>'
        '<div class="sb-sub">Bali &amp; Java attractions: ratings, travel parties and recommendations</div>',
        unsafe_allow_html=True)


def page_header(title: str, lede: str):
    st.markdown(f'<div class="page-head"><h1>{html.escape(title)}</h1><div class="route"></div>'
                f'<p>{lede}</p></div>', unsafe_allow_html=True)


def explain(shows: str, means: str):
    """Short reading guide under a chart: what it shows and what it means for the business."""
    st.markdown(f'<div class="explain"><div class="row"><b>What it shows:</b> {shows}</div>'
                f'<div class="row"><b>What it means:</b> {means}</div></div>', unsafe_allow_html=True)


def facts(items: list[tuple[str, str]]):
    cells = "".join(f'<div><div class="v">{html.escape(v)}</div><div class="l">{html.escape(l)}</div></div>'
                    for v, l in items)
    st.markdown(f'<div class="facts">{cells}</div>', unsafe_allow_html=True)


def boarding_pass(mode: str, color: str, confidence: float, origin: str, month: str, party_note: str,
                  extra: list[tuple[str, str]]):
    grid = "".join(f'<div><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}</div></div>'
                   for k, v in extra)
    st.markdown(f"""
<div class="bp" role="region" aria-label="Predicted visit mode">
  <div class="main">
    <div class="route-line"><span>{html.escape(origin)}</span><span class="dash"></span><span>Bali &amp; Java</span></div>
    <div class="k">Predicted travel party</div>
    <div class="mode"><span style="box-shadow: inset 0 -0.22em 0 {color}">{html.escape(mode)}</span></div>
    <div style="color:var(--muted);margin-top:.35rem">{html.escape(party_note)}</div>
    <div class="grid">{grid}</div>
  </div>
  <div class="stub">
    <div class="k">Model confidence</div>
    <div class="big">{confidence:.0%}</div>
    <div class="k" style="margin-top:.6rem">Travel month</div>
    <div style="font-weight:600">{html.escape(month)}</div>
    <div class="barcode" aria-hidden="true"></div>
  </div>
</div>""", unsafe_allow_html=True)


def itinerary(stops: list[dict]):
    """stops: dicts with title, meta, why, rating (float|None), chips (list[str])."""
    parts = []
    for i, s in enumerate(stops, 1):
        stars = ""
        if s.get("rating") is not None:
            stars = f'<div class="stars">{s["rating"]:.2f} / 5<small>expected rating</small></div>'
        chips = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in s.get("chips", []))
        parts.append(
            f'<div class="stop" style="animation-delay:{0.08 * i:.2f}s"><div class="n">{i}</div>{stars}'
            f'<div class="t">{html.escape(s["title"])}</div><div class="m">{html.escape(s["meta"])}</div>'
            f'<div class="why">{chips}{html.escape(s.get("why", ""))}</div></div>')
    st.markdown(f'<div class="itin">{"".join(parts)}</div>', unsafe_allow_html=True)


def rating_meter(value: float, label: str, compare: str = ""):
    pct = max(0.0, min(1.0, (value - 1) / 4)) * 100
    st.markdown(f"""
<div class="meter"><div style="color:var(--muted);font-size:.85rem">{html.escape(label)}</div>
  <div class="val">{value:.2f}<span style="font-size:1.1rem;color:var(--muted);font-weight:500"> / 5</span></div>
  <div class="track"><div class="fill" style="width:{pct:.1f}%"></div></div>
  <div class="scale"><span>1</span><span>2</span><span>3</span><span>4</span><span>5</span></div>
  <div style="margin-top:.5rem;font-size:.92rem">{html.escape(compare)}</div></div>""", unsafe_allow_html=True)


def insight_entry(title, use_case, finding, action):
    st.markdown(f'<div class="insight"><div class="uc">{html.escape(use_case)}</div><div class="h">{html.escape(title)}</div>'
                f'<div>{html.escape(finding)}</div><div class="a"><b>Action:</b> {html.escape(action)}</div></div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------------------------
# Hero: three routes from the top source continents fly into Bali & Java (plays once)
# ---------------------------------------------------------------------------------------------
HERO_HTML = """
<!DOCTYPE html><html><head>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Instrument+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  html,body{margin:0;background:transparent;font-family:'Instrument Sans',sans-serif;color:#17262E}
  .hero{position:relative;border-radius:22px;overflow:hidden;background:
     radial-gradient(120% 90% at 85% 110%, #F6C46A 0%, rgba(246,196,106,0) 45%),
     linear-gradient(180deg,#0B3D47 0%, #0E6E7E 62%, #2E8F96 100%);height:430px;color:#fff}
  svg{position:absolute;inset:0;width:100%;height:100%}
  .copy{position:absolute;left:44px;top:38px;max-width:520px}
  h1{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:48px;line-height:1.0;margin:0 0 12px 0;letter-spacing:-.02em}
  p{font-size:17px;line-height:1.5;margin:0;color:#D6E7E9;max-width:460px}
  .stats{position:absolute;left:44px;bottom:30px;display:flex;gap:34px}
  .stat .v{font-family:'Bricolage Grotesque',sans-serif;font-size:32px;font-weight:700;color:#fff}
  .stat .l{font-size:13px;color:#BFD8DB}
  .lbl{font-family:'Instrument Sans',sans-serif;font-size:13px;fill:#D6E7E9}
  .dest{font-family:'Bricolage Grotesque',sans-serif;font-size:18px;font-weight:700;fill:#fff}
  @media (max-width:700px){h1{font-size:34px}.stats{gap:18px}.stat .v{font-size:24px}.copy{left:24px;right:24px}.stats{left:24px}}
</style></head><body>
<div class="hero" role="img" aria-label="Flight routes from the top source continents to Bali and Java">
<svg viewBox="0 0 1100 430" preserveAspectRatio="xMaxYMid slice" aria-hidden="true">
  <defs>
    <pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.1" fill="#ffffff" opacity=".10"/></pattern>
  </defs>
  <rect width="1100" height="430" fill="url(#dots)"/>
  <g fill="none" stroke="#ffffff" stroke-opacity=".08">
    <ellipse cx="560" cy="520" rx="700" ry="300"/><ellipse cx="560" cy="560" rx="760" ry="330"/>
  </g>
  <g id="routes"></g>
  <g id="dest" transform="translate(905,300)">
    <circle id="ring" r="10" fill="none" stroke="#E8A317" stroke-width="2" opacity="0"/>
    <circle r="7" fill="#E8A317"/>
    <text class="dest" x="16" y="6">Bali &amp; Java</text>
  </g>
</svg>
<div class="copy">
  <h1>Where will travellers go next, and with whom?</h1>
  <p>__LEDE__</p>
</div>
<div class="stats">__STATS__</div>
</div>
<script>
const ORIGINS = __ORIGINS__;
const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const NS='http://www.w3.org/2000/svg', routes=document.getElementById('routes');
const starts=[[650,92],[720,188],[660,282]], end=[905,300];
const plane='M0,-2 L10,0 L0,2 L2,0 Z M3,-1 L5,-7 L7,-7 L6,-1 Z M3,1 L5,7 L7,7 L6,1 Z';
const items = ORIGINS.map((o,i)=>{
  const [sx,sy]=starts[i]; const cx=(sx+end[0])/2, cy=Math.min(sy,end[1])-90-30*i;
  const p=document.createElementNS(NS,'path');
  p.setAttribute('d',`M${sx},${sy} Q${cx},${cy} ${end[0]},${end[1]}`);
  p.setAttribute('fill','none'); p.setAttribute('stroke','#ffffff'); p.setAttribute('stroke-opacity','.55');
  p.setAttribute('stroke-width','1.6'); p.setAttribute('stroke-dasharray','5 6');
  routes.appendChild(p);
  const dot=document.createElementNS(NS,'circle'); dot.setAttribute('cx',sx); dot.setAttribute('cy',sy); dot.setAttribute('r',4); dot.setAttribute('fill','#fff'); routes.appendChild(dot);
  const t=document.createElementNS(NS,'text'); t.setAttribute('x',sx-4); t.setAttribute('y',sy+22); t.setAttribute('text-anchor','start'); t.setAttribute('class','lbl'); t.textContent=o; routes.appendChild(t);
  const g=document.createElementNS(NS,'g'); const pl=document.createElementNS(NS,'path'); pl.setAttribute('d',plane); pl.setAttribute('fill','#E8A317'); pl.setAttribute('transform','scale(1.9)'); g.appendChild(pl); routes.appendChild(g);
  return {p,g,len:p.getTotalLength(),delay:i*450};
});
const counters=[...document.querySelectorAll('[data-count]')];
function place(it,f){const L=it.len*f; const a=it.p.getPointAtLength(L), b=it.p.getPointAtLength(Math.min(it.len,L+1));
  const ang=Math.atan2(b.y-a.y,b.x-a.x)*180/Math.PI; it.g.setAttribute('transform',`translate(${a.x},${a.y}) rotate(${ang})`);
  it.p.setAttribute('stroke-dashoffset',0); it.g.style.opacity = f>=1?0:1;}
function fmt(n){return Math.round(n).toLocaleString('en-IN');}
if(reduce){ items.forEach(it=>place(it,1)); counters.forEach(c=>c.textContent=fmt(+c.dataset.count)); }
else{
  const t0=performance.now(), dur=2600, ring=document.getElementById('ring');
  function frame(now){
    let done=true;
    items.forEach(it=>{ const f=Math.min(1,Math.max(0,(now-t0-it.delay)/dur)); const e=1-Math.pow(1-f,3); place(it,e); if(f<1) done=false; });
    const cf=Math.min(1,(now-t0)/2200); counters.forEach(c=>c.textContent=fmt(+c.dataset.count*(1-Math.pow(1-cf,3))));
    if(!done) requestAnimationFrame(frame);
    else { ring.animate([{r:8,opacity:.9},{r:34,opacity:0}],{duration:1100,easing:'ease-out'}); }
  }
  requestAnimationFrame(frame);
}
</script></body></html>
"""


def hero(lede: str, stats: list[tuple[int, str]], origins: list[str]):
    stat_html = "".join(f'<div class="stat"><div class="v" data-count="{int(v)}">0</div><div class="l">{html.escape(l)}</div></div>'
                        for v, l in stats)
    doc = (HERO_HTML.replace("__LEDE__", html.escape(lede)).replace("__STATS__", stat_html)
           .replace("__ORIGINS__", json.dumps(origins[:3])))
    components.html(doc, height=440)
