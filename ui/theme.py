"""Global CSS for the redesigned app (dark, navy base, blue / violet / cyan accents).

Pure string module. `css()` returns the stylesheet collapsed to one line so Streamlit's markdown renderer
cannot mistake indented lines for code blocks.
"""
from __future__ import annotations

_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root{
  --bg:#060a16; --bg2:#0a1124; --card:rgba(255,255,255,.035); --card2:rgba(255,255,255,.06);
  --line:rgba(148,163,184,.16); --line2:rgba(148,163,184,.28);
  --text:#e8edf8; --muted:#93a0b8; --faint:#64708a;
  --blue:#3b82f6; --violet:#8b5cf6; --cyan:#22d3ee; --green:#34d399; --red:#fb7185; --amber:#fbbf24;
  --radius:18px; --grad:linear-gradient(135deg,#3b82f6 0%,#8b5cf6 100%);
}

/* ---------- base ---------- */
html, body, .stApp, [class*="css"]{font-family:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;}
.stApp{
  color:var(--text);
  background:
    radial-gradient(1000px 520px at 85% -8%, rgba(139,92,246,.20), transparent 60%),
    radial-gradient(800px 460px at -8% 2%, rgba(34,211,238,.11), transparent 55%),
    var(--bg);
}
#MainMenu, footer{visibility:hidden;}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"]{display:none;}
.block-container{max-width:1180px; padding:1rem 1.4rem 3rem;}
h1,h2,h3,h4{color:var(--text); letter-spacing:-.02em;}
p, li{color:var(--text);}
a{color:var(--cyan);}
hr{border-color:var(--line);}

/* ---------- navigation (a styled st.radio) ---------- */
div[data-testid="stRadio"] > div[role="radiogroup"]{gap:.25rem; flex-wrap:wrap;}
div[data-testid="stRadio"] label{
  border:1px solid transparent; border-radius:999px; padding:.34rem .95rem; cursor:pointer;
  background:transparent; transition:background .2s, border-color .2s;
}
div[data-testid="stRadio"] label > div:first-child{display:none;}
div[data-testid="stRadio"] label p{margin:0; font-size:.92rem; font-weight:500; color:var(--muted);}
div[data-testid="stRadio"] label:hover p{color:var(--text);}
div[data-testid="stRadio"] label:has(input:checked){
  background:linear-gradient(135deg,rgba(59,130,246,.24),rgba(139,92,246,.26)); border-color:rgba(139,92,246,.55);
}
div[data-testid="stRadio"] label:has(input:checked) p{color:#fff;}

.df-brand{display:flex; align-items:center; gap:.6rem; font-weight:700; font-size:1.02rem; padding-top:.2rem; color:var(--text);}
.df-brand .mark{width:34px; height:34px; border-radius:10px; display:grid; place-items:center; background:var(--grad); color:#fff; box-shadow:0 6px 20px rgba(99,102,241,.4);}
.df-brand small{display:block; font-weight:500; font-size:.7rem; color:var(--muted); letter-spacing:.02em;}

/* ---------- buttons ---------- */
.stButton > button, .stLinkButton > a, [data-testid="stFormSubmitButton"] > button, .stDownloadButton > button{
  border-radius:12px; border:1px solid var(--line2); background:var(--card2); color:var(--text);
  font-weight:600; padding:.5rem 1.1rem; transition:transform .15s, border-color .2s, box-shadow .2s;
}
.stButton > button:hover, .stLinkButton > a:hover, [data-testid="stFormSubmitButton"] > button:hover{
  border-color:rgba(139,92,246,.7); transform:translateY(-1px); color:#fff;
}
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"], [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]{
  background:var(--grad); border:0; color:#fff; box-shadow:0 10px 28px rgba(99,102,241,.38);
}
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover{box-shadow:0 12px 34px rgba(99,102,241,.55);}
.stButton > button:focus-visible{outline:2px solid var(--cyan); outline-offset:2px;}

/* ---------- inputs / uploader ---------- */
[data-testid="stFileUploaderDropzone"]{
  border:1.5px dashed rgba(139,92,246,.5); background:rgba(139,92,246,.06); border-radius:16px; transition:background .2s, border-color .2s;
}
[data-testid="stFileUploaderDropzone"]:hover{background:rgba(139,92,246,.11); border-color:rgba(34,211,238,.7);}
.stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div{
  background:rgba(255,255,255,.04) !important; border:1px solid var(--line) !important; border-radius:12px !important; color:var(--text) !important;
}
.stTextInput input:focus, .stTextArea textarea:focus{border-color:rgba(139,92,246,.8) !important; box-shadow:0 0 0 3px rgba(139,92,246,.2) !important;}
[data-testid="stForm"]{border:1px solid var(--line); border-radius:var(--radius); background:var(--card); padding:1.2rem;}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:var(--radius);}
[data-testid="stExpander"]{border:1px solid var(--line); border-radius:14px; background:var(--card);}
[data-testid="stMetric"]{background:var(--card); border:1px solid var(--line); border-radius:14px; padding:.8rem 1rem;}
[data-testid="stDataFrame"]{border:1px solid var(--line); border-radius:14px; overflow:hidden;}

/* ---------- layout helpers ---------- */
.df-section{margin:3.2rem 0 1.2rem;}
.df-eyebrow{color:var(--cyan); font-size:.78rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; margin-bottom:.45rem;}
.df-h2{font-size:clamp(1.55rem,3.2vw,2.2rem); font-weight:800; line-height:1.15; margin:0 0 .5rem; letter-spacing:-.025em;}
.df-lead{color:var(--muted); font-size:1.02rem; line-height:1.65; max-width:62ch; margin:0;}
.df-grid{display:grid; gap:1rem; grid-template-columns:repeat(auto-fit,minmax(250px,1fr));}
.df-grid.two{grid-template-columns:repeat(auto-fit,minmax(320px,1fr));}
.df-grid.four{grid-template-columns:repeat(auto-fit,minmax(200px,1fr));}
.df-card{
  background:linear-gradient(180deg,rgba(255,255,255,.055),rgba(255,255,255,.02)); border:1px solid var(--line);
  border-radius:var(--radius); padding:1.3rem; box-shadow:0 12px 40px rgba(0,0,0,.28); transition:transform .2s, border-color .2s;
  backdrop-filter:blur(8px);
}
.df-card:hover{transform:translateY(-3px); border-color:rgba(139,92,246,.45);}
.df-card.static:hover{transform:none; border-color:var(--line);}
.df-card h3{font-size:1.08rem; font-weight:700; margin:.9rem 0 .35rem;}
.df-card p{color:var(--muted); font-size:.93rem; line-height:1.6; margin:0;}
.df-ico{width:44px; height:44px; border-radius:12px; display:grid; place-items:center; color:#fff;}
.df-ico.blue{background:linear-gradient(135deg,#2563eb,#3b82f6);}
.df-ico.violet{background:linear-gradient(135deg,#7c3aed,#a78bfa);}
.df-ico.cyan{background:linear-gradient(135deg,#0891b2,#22d3ee);}
.df-icon{display:inline-block; vertical-align:middle;}
.df-chip{display:inline-flex; align-items:center; gap:.4rem; border:1px solid var(--line2); background:var(--card); color:var(--text);
  border-radius:999px; padding:.34rem .8rem; font-size:.85rem; margin:.2rem .3rem .2rem 0;}
.df-chip em{color:var(--muted); font-style:normal; font-size:.78rem;}
.df-tag{display:inline-block; font-size:.72rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; padding:.18rem .6rem;
  border-radius:999px; color:var(--cyan); background:rgba(34,211,238,.1); border:1px solid rgba(34,211,238,.3);}
.df-tag.edu{color:var(--amber); background:rgba(251,191,36,.1); border-color:rgba(251,191,36,.35);}
.df-muted{color:var(--muted);}
.df-small{font-size:.85rem; color:var(--muted);}

/* ---------- hero ---------- */
.df-hero{padding:2.4rem 0 .6rem;}
.df-hero .pill{display:inline-flex; gap:.5rem; align-items:center; border:1px solid rgba(139,92,246,.45); background:rgba(139,92,246,.12);
  color:#cdbdff; border-radius:999px; padding:.3rem .85rem; font-size:.8rem; font-weight:600; margin-bottom:1.1rem;}
.df-hero h1{font-size:clamp(2.2rem,5.4vw,3.9rem); line-height:1.05; font-weight:800; letter-spacing:-.035em; margin:0 0 1.1rem;}
.df-hero h1 span{background:linear-gradient(120deg,#60a5fa,#a78bfa 55%,#22d3ee); -webkit-background-clip:text; background-clip:text; color:transparent;}
.df-hero p{color:var(--muted); font-size:1.12rem; line-height:1.65; max-width:52ch; margin:0 0 1.4rem;}
.df-visual{position:relative; aspect-ratio:1/1; max-width:430px; margin:0 auto; display:grid; place-items:center;}
.df-visual .orb{position:absolute; inset:18%; border-radius:50%;
  background:radial-gradient(circle at 32% 28%, #93c5fd 0%, #6366f1 38%, #4c1d95 72%, #0b1124 100%);
  box-shadow:0 0 90px rgba(99,102,241,.55), inset 0 0 40px rgba(34,211,238,.25); animation:df-float 7s ease-in-out infinite;}
.df-visual .ring{position:absolute; inset:6%; border-radius:50%; border:1px solid rgba(139,92,246,.45);}
.df-visual .ring.r2{inset:-2%; border-color:rgba(34,211,238,.3); border-style:dashed; animation:df-spin 40s linear infinite;}
.df-visual .grid{position:absolute; inset:18%; border-radius:50%; opacity:.5;
  background-image:linear-gradient(rgba(255,255,255,.12) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.12) 1px,transparent 1px);
  background-size:22px 22px; -webkit-mask-image:radial-gradient(circle,#000 55%,transparent 72%); mask-image:radial-gradient(circle,#000 55%,transparent 72%);}
.df-visual .scan{position:absolute; left:14%; right:14%; height:2px; top:20%; border-radius:2px;
  background:linear-gradient(90deg,transparent,#22d3ee,transparent); box-shadow:0 0 18px #22d3ee; animation:df-scan 4.5s ease-in-out infinite;}
.df-visual .tag{position:absolute; display:flex; align-items:center; gap:.4rem; padding:.4rem .7rem; font-size:.78rem; font-weight:600; border-radius:12px;
  background:rgba(10,17,36,.78); border:1px solid var(--line2); backdrop-filter:blur(8px); color:var(--text);}
.df-visual .tag.t1{top:8%; right:-2%;} .df-visual .tag.t2{bottom:14%; left:-4%;} .df-visual .tag.t3{bottom:2%; right:8%;}
@keyframes df-float{0%,100%{transform:translateY(0)}50%{transform:translateY(-10px)}}
@keyframes df-spin{to{transform:rotate(360deg)}}
@keyframes df-scan{0%,100%{top:22%}50%{top:76%}}

/* ---------- steps / flow / diagram ---------- */
.df-step .num{font-size:.78rem; font-weight:800; color:var(--cyan); letter-spacing:.12em;}
.df-flow{display:flex; flex-wrap:wrap; align-items:stretch; gap:.6rem; margin:1rem 0;}
.df-node{flex:1 1 150px; border:1px solid var(--line2); background:var(--card2); border-radius:14px; padding:.8rem .9rem; text-align:center; font-size:.9rem; font-weight:600;}
.df-node small{display:block; color:var(--muted); font-weight:500; font-size:.78rem; margin-top:.2rem;}
.df-flow .arrow{align-self:center; color:var(--cyan);}
.df-arch{display:flex; flex-direction:column; align-items:center; gap:.5rem; margin:1rem 0;}
.df-arch .node{width:min(560px,100%); border:1px solid var(--line2); background:var(--card2); border-radius:14px; padding:.8rem 1rem; text-align:center; font-weight:600;}
.df-arch .node small{display:block; color:var(--muted); font-weight:500; font-size:.8rem; margin-top:.15rem;}
.df-arch .node.accent{border-color:rgba(139,92,246,.6); background:linear-gradient(135deg,rgba(59,130,246,.18),rgba(139,92,246,.2));}
.df-arch .branches{display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:.8rem; width:100%;}
.df-arch .branch{border:1px solid var(--line2); background:var(--card); border-radius:16px; padding:1rem; text-align:left;}
.df-arch .branch h4{margin:.5rem 0 .3rem; font-size:1rem;}
.df-arch .branch p{margin:0; color:var(--muted); font-size:.85rem; line-height:1.55;}
.df-arch .down{color:var(--cyan);}

/* ---------- results ---------- */
.df-verdict{display:flex; align-items:center; gap:1rem; border-radius:16px; padding:1rem 1.2rem; border:1px solid var(--line2);}
.df-verdict .lab{font-size:1.5rem; font-weight:800; letter-spacing:.04em; padding:.35rem .9rem; border-radius:12px;}
.df-verdict.real{background:rgba(52,211,153,.08); border-color:rgba(52,211,153,.4);} .df-verdict.real .lab{background:rgba(52,211,153,.16); color:#6ee7b7;}
.df-verdict.fake{background:rgba(251,113,133,.08); border-color:rgba(251,113,133,.45);} .df-verdict.fake .lab{background:rgba(251,113,133,.16); color:#fda4af;}
.df-verdict .head{font-weight:700;} .df-verdict .sub{color:var(--muted); font-size:.88rem; margin-top:.15rem; line-height:1.5;}
.df-prob{margin:.9rem 0;}
.df-prob .row{display:flex; justify-content:space-between; font-size:.9rem; margin-bottom:.35rem;}
.df-prob .row span{color:var(--muted);} .df-prob .row strong{font-variant-numeric:tabular-nums;}
.df-track{position:relative; height:12px; border-radius:999px; background:rgba(148,163,184,.14); overflow:hidden;}
.df-fill{height:100%; border-radius:999px; transition:width .6s ease;}
.df-fill.fake{background:linear-gradient(90deg,#fb7185,#f43f5e);} .df-fill.real{background:linear-gradient(90deg,#34d399,#10b981);}
.df-marker{position:absolute; top:-2px; bottom:-2px; width:2px; background:#fff; opacity:.85;}
.df-legend{font-size:.78rem; color:var(--faint); margin-top:.3rem;}
.df-frames{display:flex; align-items:flex-end; gap:6px; height:92px; padding:.6rem; border:1px solid var(--line); border-radius:14px; background:var(--card);}
.df-frames .f{flex:1; border-radius:6px 6px 2px 2px; min-height:4px;}
.df-frames .f.fake{background:linear-gradient(180deg,#fb7185,#be123c);} .df-frames .f.real{background:linear-gradient(180deg,#34d399,#047857);}
.df-note{border:1px solid var(--line); border-left:3px solid var(--cyan); background:var(--card); border-radius:12px; padding:.8rem 1rem; color:var(--muted); font-size:.9rem; line-height:1.6;}
.df-note.warn{border-left-color:var(--amber);}
.df-demo{border:1px solid rgba(251,191,36,.4); background:rgba(251,191,36,.07); border-radius:12px; padding:.8rem 1rem; color:#fde68a; font-size:.9rem; line-height:1.55;}
.df-empty{border:1px dashed var(--line2); border-radius:16px; padding:2rem 1rem; text-align:center; color:var(--muted);}
table.df-table{width:100%; border-collapse:collapse; font-size:.9rem;}
table.df-table th{ text-align:left; color:var(--muted); font-weight:600; padding:.55rem .7rem; border-bottom:1px solid var(--line);}
table.df-table td{padding:.55rem .7rem; border-bottom:1px solid var(--line);}
.df-pill{display:inline-block; padding:.1rem .6rem; border-radius:999px; font-size:.75rem; font-weight:700;}
.df-pill.fake{background:rgba(251,113,133,.16); color:#fda4af;} .df-pill.real{background:rgba(52,211,153,.16); color:#6ee7b7;} .df-pill.na{background:rgba(148,163,184,.16); color:var(--muted);}

/* ---------- blog ---------- */
.df-article h2{font-size:1.45rem; margin:2rem 0 .6rem;}
.df-article p{color:#cfd8ea; line-height:1.8; font-size:1.02rem; max-width:70ch;}
.df-article .intro{font-size:1.12rem; color:var(--text);}

/* ---------- cta / footer ---------- */
.df-cta{text-align:center; border:1px solid rgba(139,92,246,.4); border-radius:24px; padding:2.4rem 1.4rem;
  background:radial-gradient(600px 220px at 50% 0%, rgba(139,92,246,.25), transparent 70%), var(--card);}
.df-cta h2{font-size:clamp(1.5rem,3vw,2.1rem); font-weight:800; margin:0 0 .5rem;}
.df-cta p{color:var(--muted); margin:0 auto; max-width:56ch;}
.df-footer{margin-top:3.5rem; padding-top:1.6rem; border-top:1px solid var(--line); color:var(--muted); font-size:.86rem; line-height:1.7;}
.df-footer b{color:var(--text);}

/* ---------- responsive ---------- */
@media (max-width:768px){
  .block-container{padding:.8rem .9rem 2.4rem;}
  .df-hero{padding-top:1rem;}
  .df-visual{max-width:300px;}
  .df-visual .tag.t1{right:0;} .df-visual .tag.t2{left:0;}
  .df-section{margin-top:2.4rem;}
  .df-verdict{flex-direction:column; align-items:flex-start;}
}
@media (prefers-reduced-motion:reduce){
  *{animation:none !important; transition:none !important;}
}
"""


def css() -> str:
    """Stylesheet collapsed to a single line (comments removed)."""
    import re

    without_comments = re.sub(r"/\*.*?\*/", "", _CSS, flags=re.S)
    return " ".join(line.strip() for line in without_comments.splitlines() if line.strip())
