"""Score one shopper visit in the browser.

Flow: sign in (or guest) -> home page -> score page (the form) -> result page (charts).

From the repo root:

    py -3 -m streamlit run website/app.py
"""

import html
import json
import math
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase2.models import DISPLAY_NAMES, MODEL_ORDER
from phase2.preprocessing import ALL_COLUMNS, CALCULATED_COLUMNS, CATEGORY_COLUMNS, load_splits
from website.auth import sign_in, sign_up

SCHEMA_PATH = ROOT / "data" / "processed" / "input_schema.json"
SUMMARY_PATH = ROOT / "phase2" / "results" / "summary.json"
EXAMPLES_PATH = ROOT / "phase2" / "results" / "example_visits.json"
APP_MODEL_PATH = ROOT / "phase2" / "models" / "app_pipeline.joblib"
FULL_MODEL_PATH = ROOT / "phase2" / "models" / "full_pipeline.joblib"
RESULTS = ROOT / "phase2" / "results"
USERS_PATH = ROOT / "website" / "users.json"

SLICES = pd.read_csv(RESULTS / "error_slices.csv")
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
SUMMARY = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
EXAMPLES = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
APP_MODEL = joblib.load(APP_MODEL_PATH)
FULL_MODEL = joblib.load(FULL_MODEL_PATH)


def _preset(**changes) -> dict:
    """A sample visit: the real non-buyer example with some answers changed (the README's sample visits)."""
    return {**EXAMPLES["likely_non_buyer"], **changes}


# Starting points on the score page. The first two are real training visits; the rest are the README's samples.
PRESETS = {
    "likely_non_buyer": ("🙅", "Typical non-buyer", "A real March visit that did not buy", EXAMPLES["likely_non_buyer"]),
    "likely_buyer": ("🛍️", "Typical buyer", "A real November visit that bought", EXAMPLES["likely_buyer"]),
    "quick_bouncer": ("⚡", "Quick bouncer", "1 product page, 5 seconds, gone",
                      _preset(Month="Mar", ProductRelated=1.0, ProductRelated_Duration=5.0, BounceRates=0.2, ExitRates=0.2, PageValues=0.0)),
    "short_browse": ("👀", "Short browse", "5 pages in two minutes in May",
                     _preset(Month="May", ProductRelated=5.0, ProductRelated_Duration=120.0, BounceRates=0.02, ExitRates=0.05, PageValues=0.0)),
    "window_shopper": ("🪟", "Window shopper", "20 pages, 10 minutes, no page value",
                       _preset(Month="Mar", ProductRelated=20.0, ProductRelated_Duration=600.0, BounceRates=0.01, ExitRates=0.03, PageValues=0.0)),
    "engaged": ("🔁", "Engaged returner", "40 pages in December, 25 minutes",
                _preset(Month="Dec", ProductRelated=40.0, ProductRelated_Duration=1500.0, Administrative=3.0,
                        Administrative_Duration=80.0, BounceRates=0.005, ExitRates=0.02, PageValues=5.0)),
    "new_november": ("✨", "New in November", "First visit, 30 pages, holiday season",
                     _preset(Month="Nov", VisitorType="New_Visitor", ProductRelated=30.0, ProductRelated_Duration=1000.0,
                             Administrative=2.0, Administrative_Duration=60.0, BounceRates=0.005, ExitRates=0.02, PageValues=15.0)),
    "power": ("🎄", "Power shopper", "80 pages, 50 minutes, high page value",
              _preset(Month="Nov", VisitorType="New_Visitor", ProductRelated=80.0, ProductRelated_Duration=3000.0,
                      Administrative=5.0, Administrative_Duration=200.0, Informational=2.0, Informational_Duration=60.0,
                      BounceRates=0.0, ExitRates=0.01, PageValues=60.0)),
}

# The visit lives in session_state["visit"]. Widgets use "w_" keys, because Streamlit deletes a widget's state
# when another page runs, and the form must come back as the user left it after viewing the result.
VISIT, ANALYTICS, PICKED = "visit", "analytics", "picked"


def _clean(column: str, value):
    if column == "Weekend":
        return int(value)
    if column in CATEGORY_COLUMNS:
        return str(value)
    return float(value)


def load_preset(name: str) -> None:
    values = PRESETS[name][3]
    st.session_state[VISIT] = {column: _clean(column, values[column]) for column in ALL_COLUMNS}
    st.session_state[ANALYTICS] = False
    st.session_state[PICKED] = name
    for column in ALL_COLUMNS:
        st.session_state[f"w_{column}"] = st.session_state[VISIT][column]
    st.session_state["w_analytics"] = False


def ensure_visit() -> None:
    if VISIT not in st.session_state:
        load_preset("likely_non_buyer")


def form_values() -> dict:
    return {column: _clean(column, st.session_state[f"w_{column}"]) for column in ALL_COLUMNS}


def build_row(visit: dict) -> pd.DataFrame:
    return pd.DataFrame([{column: visit[column] for column in ALL_COLUMNS}], columns=ALL_COLUMNS)


def score_row(visit: dict, use_analytics: bool) -> dict:
    frame = build_row(visit)
    if use_analytics:
        model = FULL_MODEL
        card = SUMMARY["full_model"]
    else:
        model = APP_MODEL
        card = SUMMARY["app_model"]
    probability = float(model.predict_proba(frame)[:, 1][0])
    return {
        "probability": probability,
        "flagged": probability >= card["threshold"],
        "card": card,
        "frame": frame,
        "model": model,
    }


LABELS = {
    "Administrative": "Administrative pages",
    "Administrative_Duration": "Administrative time",
    "Informational": "Informational pages",
    "Informational_Duration": "Informational time",
    "ProductRelated": "Product pages",
    "ProductRelated_Duration": "Product time",
    "BounceRates": "Bounce rate",
    "ExitRates": "Exit rate",
    "PageValues": "Page value",
    "SpecialDay": "Special day score",
    "Month": "Month",
    "OperatingSystems": "Operating system code",
    "Browser": "Browser code",
    "Region": "Region code",
    "TrafficType": "Traffic type code",
    "VisitorType": "Visitor type",
    "Weekend": "Weekend",
}

STYLE = """<style>
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap");
@property --pct { syntax: "<integer>"; inherits: false; initial-value: 0; }
@property --n { syntax: "<integer>"; inherits: false; initial-value: 0; }
@keyframes rise { from { opacity: 0; transform: translateY(18px); } }
@keyframes fade { from { opacity: 0; } }
@keyframes fill { from { stroke-dashoffset: 125.7; } }
@keyframes grow { from { width: 0; } }
@keyframes count { from { --pct: 0; } }
@keyframes tally { from { --n: 0; } }
@keyframes sweep { to { transform: translateX(100%); } }
@keyframes pulse { 0%, 100% { box-shadow: 0 10px 30px rgba(237, 180, 240, .22), 0 0 0 0 rgba(237, 180, 240, .5); }
  50% { box-shadow: 0 10px 30px rgba(237, 180, 240, .22), 0 0 0 12px rgba(237, 180, 240, 0); } }
@keyframes pop { from { transform: scale(0); opacity: 0; } }
@keyframes burst { 0% { transform: translate(0, 0) rotate(0deg); opacity: 1; }
  100% { transform: translate(var(--x), var(--y)) rotate(var(--r)); opacity: 0; } }
@keyframes glow { 50% { filter: drop-shadow(0 0 8px rgba(92, 212, 154, .7)); } }
@keyframes bob { 0%, 100% { transform: translateY(0) rotate(var(--rot)); } 50% { transform: translateY(-12px) rotate(var(--rot)); } }
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes breathe { 50% { transform: scale(1.06); } }
@keyframes marquee { to { transform: translateX(-50%); } }
@keyframes hl { to { background-size: 100% 100%; color: #1C1C1E; } }
@keyframes shimmer { to { background-position: 200% 0; } }
@keyframes progress { to { transform: scaleX(1); } }

.stApp { --pink: #EDB4F0; --yellow: #F2C14E; --coral: #F2765A; --green: #5CD49A; --blue: #8EA2F0;
  --card: rgba(40, 40, 43, .82); --line: rgba(255, 255, 255, .08); --muted: #A1A1AA; --track: #3A3A3E;
  font-family: Inter, ui-sans-serif, system-ui, sans-serif; timeline-scope: --page; }
.stApp button, .stApp input, .stApp textarea { font-family: inherit; }
/* Streamlit sets its own font on these, so they need Inter named directly */
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMarkdownContainer"] *, .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-baseweb="select"] div, .stApp [role="tab"] p, .stApp [data-testid="stExpander"] summary p,
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCheckbox"] p { font-family: Inter, ui-sans-serif, system-ui, sans-serif; }
[data-testid="stAppViewContainer"] { background:
  radial-gradient(700px circle at 8% 4%, rgba(237, 180, 240, .14), transparent 60%),
  radial-gradient(800px circle at 100% 55%, rgba(142, 162, 240, .10), transparent 60%),
  linear-gradient(rgba(255, 255, 255, .035) 1px, transparent 1px) 0 0 / 64px 64px,
  linear-gradient(90deg, rgba(255, 255, 255, .035) 1px, transparent 1px) 0 0 / 64px 64px, #1C1C1E; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMain"] { scroll-timeline: --page block; }
[data-testid="stMainBlockContainer"] { max-width: 1080px; animation: fade .6s ease-out backwards; }

/* Scroll progress line, only where the browser supports scroll-driven animation */
.progress { position: fixed; top: 0; left: 0; right: 0; height: 3px; z-index: 999999; transform: scaleX(0);
  transform-origin: 0 50%; background: linear-gradient(90deg, var(--pink), var(--blue), var(--yellow)); }
@supports (animation-timeline: scroll()) { .progress { animation: progress linear both; animation-timeline: --page; } }

/* Hero */
.hero { display: grid; grid-template-columns: 1.15fr 1fr; gap: 1.5rem; align-items: center; min-height: 430px; margin: .3rem 0 1.4rem; }
.tag { display: inline-flex; align-items: center; gap: .5rem; padding: .35rem .85rem; border: 1px solid var(--line);
  border-radius: 999px; background: rgba(255, 255, 255, .04); font-size: .85rem; color: #D4D4D8; animation: rise .6s ease-out backwards; }
.tag i { width: 8px; height: 8px; border-radius: 50%; background: var(--pink); box-shadow: 0 0 10px var(--pink); }
.h1 { font-size: clamp(2.4rem, 5.6vw, 4.3rem); font-weight: 700; line-height: 1.03; letter-spacing: -.035em;
  margin: 1.1rem 0 1rem; animation: rise .7s ease-out .1s backwards; }
.grad { background: linear-gradient(90deg, var(--yellow), var(--pink), var(--blue), var(--yellow)); background-size: 200% 100%;
  -webkit-background-clip: text; background-clip: text; color: transparent; animation: shimmer 6s linear infinite; }
.lead { font-size: 1.1rem; color: #C9C9CF; line-height: 1.6; max-width: 34rem; animation: rise .7s ease-out .2s backwards; }
.art { position: relative; height: 400px; }
.blob { position: absolute; inset: 12% 8% 6% 14%; border-radius: 50%; opacity: .92;
  background: radial-gradient(circle at 35% 30%, #F6CCF8, #D58FE0 72%); animation: breathe 8s ease-in-out infinite, fade .8s ease-out backwards; }
/* All stickers share one size, and every piece of the art sits in its own zone so nothing overlaps or leaves the box */
.art { overflow: visible; }
.sticker { position: absolute; display: flex; flex-direction: column; gap: .1rem; box-sizing: border-box; width: 172px; height: 112px;
  padding: .7rem .95rem; color: #1C1C1E; background: #FAFAFA; border: 4px solid #fff; border-radius: 16px;
  box-shadow: 0 18px 40px rgba(0, 0, 0, .35); transform: rotate(var(--rot)); animation: bob 6s ease-in-out infinite, fade .6s ease-out backwards; }
.sticker span { font-size: 1.4rem; line-height: 1.1; }
.sticker b { font-size: 1.4rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.15; white-space: nowrap; }
.sticker small { color: #52525B; font-size: .78rem; line-height: 1.25; }
.s1 { --rot: -5deg; top: 7%; right: 3%; animation-delay: 0s, .3s; }
.s2 { --rot: 4deg; top: 35%; left: 1%; animation-delay: 1.2s, .45s; }
.s3 { --rot: -3deg; bottom: 1%; right: 4%; animation-delay: 2.4s, .6s; }
.pin { position: absolute; display: inline-flex; align-items: center; gap: .4rem; padding: .35rem .8rem; border-radius: 999px; white-space: nowrap;
  font-size: .85rem; font-weight: 600; box-shadow: 0 8px 20px rgba(0, 0, 0, .3); animation: pop .5s cubic-bezier(.2, 1.6, .4, 1) backwards; }
.pin i { width: 8px; height: 8px; border-radius: 50%; background: var(--coral); }
.p1 { top: 37%; right: 6%; background: #111113; color: #fff; animation-delay: .8s; }
.p2 { bottom: 5%; left: 3%; background: var(--green); color: #0E2A1E; animation-delay: 1s; }
.p3 { bottom: 5%; left: 38%; background: #fff; color: #1C1C1E; animation-delay: 1.2s; }
.spinner { position: absolute; top: 3%; left: 5%; width: 108px; height: 108px; border-radius: 50%; background: var(--yellow);
  box-shadow: 0 14px 30px rgba(0, 0, 0, .3); animation: pop .6s cubic-bezier(.2, 1.6, .4, 1) .5s backwards; }
.spinner svg { position: absolute; inset: 0; animation: spin 16s linear infinite; }
.spinner text { font-size: 10px; font-weight: 800; fill: #1C1C1E; }
.spinner .core { position: absolute; inset: 31%; display: grid; place-items: center; background: #fff; border-radius: 12px; font-size: 1.4rem; }

/* Ticker of the model's inputs */
.marquee { overflow: hidden; padding: .9rem 0; border-block: 1px solid var(--line); margin: 0 0 .5rem;
  -webkit-mask-image: linear-gradient(90deg, transparent, #000 8%, #000 92%, transparent);
  mask-image: linear-gradient(90deg, transparent, #000 8%, #000 92%, transparent); }
.marquee .run { display: flex; width: max-content; animation: marquee 38s linear infinite; }
.marquee span { font-size: clamp(1.4rem, 3vw, 2.2rem); font-weight: 600; color: #D4D4D8; white-space: nowrap; margin-right: 1.4rem; }
.marquee i { width: 13px; height: 13px; border-radius: 50%; align-self: center; margin-right: 1.4rem; flex: none; }

/* Section headings and the highlighted statement */
.statement { font-size: clamp(1.5rem, 3.3vw, 2.5rem); font-weight: 600; line-height: 1.45; letter-spacing: -.02em;
  color: var(--pink); margin: 2.4rem 0 1rem; }
.hl { padding: .02em .35em; border-radius: 999px; color: var(--pink); -webkit-box-decoration-break: clone; box-decoration-break: clone;
  background: linear-gradient(var(--pink), var(--pink)) no-repeat 0 0 / 0% 100%; animation: hl .9s ease-out forwards; }
.hl:nth-of-type(1) { animation-delay: .5s; }
.hl:nth-of-type(2) { animation-delay: 1s; }
.hl:nth-of-type(3) { animation-delay: 1.5s; }
@supports (animation-timeline: view()) {
  .hl { animation-timeline: view(); animation-delay: 0s; animation-range: entry 30% cover 38%; }
  .hl:nth-of-type(2) { animation-range: entry 60% cover 44%; }
  .hl:nth-of-type(3) { animation-range: entry 90% cover 50%; }
  .card, .model, .stat { animation-timeline: view(); animation-range: entry 0% entry 60%; animation-delay: 0s !important; }
}
.eyebrow { font-size: .78rem; font-weight: 700; letter-spacing: .16em; color: var(--muted); margin-top: 1.6rem; }
.h2 { font-size: clamp(1.9rem, 4vw, 2.8rem); font-weight: 700; letter-spacing: -.03em; line-height: 1.1; margin: .3rem 0 1rem; }

/* Streamlit widgets */
/* One height for every button, primary or not */
div.stButton > button { border-radius: 999px; border: 1px solid var(--line); background: rgba(255, 255, 255, .04);
  min-height: 2.9rem; padding: .5rem 1.4rem; transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease; }
div.stButton > button:hover { transform: translateY(-2px); border-color: var(--pink); box-shadow: 0 8px 22px rgba(237, 180, 240, .15); }
div.stButton > button[data-testid="stBaseButton-primary"] { background: var(--pink); color: #1C1C1E; border: none; font-weight: 700;
  padding: .5rem 1.6rem; animation: pulse 2.4s ease-in-out infinite; }
button[data-testid="stBaseButton-primary"] p { font-weight: 700; }
div[data-baseweb="select"] > div, div[data-baseweb="input"], [data-testid="stNumberInputContainer"] { border-radius: 14px; overflow: hidden; }
[data-testid="stExpander"] details { border-radius: 22px; border-color: var(--line); background: var(--card); }

/* Sign in and sign up */
.auth { padding-top: 3rem; }
.perk { display: flex; gap: .8rem; align-items: center; margin: .8rem 0; color: #D4D4D8; animation: rise .5s ease-out backwards; }
.perk span { display: grid; place-items: center; width: 42px; height: 42px; border-radius: 14px; flex: none;
  background: rgba(237, 180, 240, .12); border: 1px solid rgba(237, 180, 240, .25); font-size: 1.2rem; }
.perk:nth-of-type(1) { animation-delay: .35s; }
.perk:nth-of-type(2) { animation-delay: .5s; }
.perk:nth-of-type(3) { animation-delay: .65s; }
[data-testid="stForm"] { background: var(--card); border: 1px solid var(--line); border-radius: 22px; padding: 1.4rem 1.4rem .8rem;
  box-shadow: 0 20px 40px rgba(0, 0, 0, .25); animation: rise .6s ease-out .2s backwards; }
button[data-testid="stBaseButton-primaryFormSubmit"] { background: var(--pink); color: #1C1C1E; border: none; border-radius: 999px;
  font-weight: 700; box-shadow: 0 10px 30px rgba(237, 180, 240, .22); transition: transform .15s ease; }
button[data-testid="stBaseButton-primaryFormSubmit"]:hover { transform: translateY(-2px); background: var(--pink); color: #1C1C1E; }
button[data-testid="stBaseButton-primaryFormSubmit"] p { font-weight: 700; }
.who { display: inline-flex; align-items: center; gap: .5rem; padding: .4rem .9rem; border-radius: 999px; border: 1px solid var(--line);
  background: rgba(255, 255, 255, .04); color: #D4D4D8; font-size: .9rem; animation: fade .6s ease-out backwards; }
.who i { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 10px var(--green); }

/* Result cards */
.card { background: var(--card); border: 1px solid var(--line); border-radius: 22px; padding: 1.2rem 1.4rem; margin: .8rem 0;
  box-shadow: 0 20px 40px rgba(0, 0, 0, .25); animation: rise .55s ease-out backwards; transition: transform .2s ease, border-color .2s ease; }
.card:hover { transform: translateY(-3px); border-color: rgba(237, 180, 240, .35); }
.title { font-size: 1.2rem; font-weight: 700; letter-spacing: -.01em; margin: .5rem 0 .2rem; }
.hint { color: var(--muted); font-size: .92rem; margin: .2rem 0 .6rem; }
.verdict { display: flex; gap: 1.3rem; align-items: center; flex-wrap: wrap; }
.gauge { position: relative; width: 210px; }
.gauge.yes svg { animation: glow 2.2s ease-in-out 1.3s infinite; }
.pct { text-align: center; font-size: 2.5rem; font-weight: 800; letter-spacing: -.03em; margin-top: -2.7rem;
  counter-reset: pct var(--pct); animation: count 1.2s ease-out both; }
.pct::after { content: counter(pct) "%"; }
.confetti { position: absolute; left: 50%; top: 52%; }
.confetti i { position: absolute; width: 7px; height: 11px; border-radius: 2px; opacity: 0; animation: burst 1.1s ease-out 1.1s backwards; }
.verdict .text { flex: 1; min-width: 220px; }
.headline { font-size: 1.4rem; font-weight: 700; letter-spacing: -.02em; margin: .5rem 0 .3rem; }
.badge { display: inline-block; padding: .25rem .8rem; border-radius: 999px; font-weight: 600; font-size: .9rem;
  animation: pop .5s cubic-bezier(.2, 1.6, .4, 1) .3s backwards; }
.badge.yes { background: rgba(92, 212, 154, .16); color: #8BE8BC; }
.badge.no { background: rgba(242, 193, 78, .16); color: #F5D27A; }
.driver { display: grid; grid-template-columns: 1fr 120px 76px; gap: .7rem; align-items: center; margin: .55rem 0;
  animation: rise .5s ease-out backwards; }
.driver small { display: block; color: var(--muted); }
.track { background: var(--track); border-radius: 99px; height: 10px; overflow: hidden; }
.bar { position: relative; overflow: hidden; height: 100%; border-radius: 99px; animation: grow .9s ease-out backwards; }
.bar::after { content: ""; position: absolute; inset: 0; transform: translateX(-100%);
  background: linear-gradient(90deg, transparent, rgba(255, 255, 255, .55), transparent); animation: sweep 1.1s ease-in-out 1.4s; }
.bar.up { background: var(--green); }
.bar.down { background: var(--coral); }
.delta { font-weight: 700; text-align: right; }
.delta.up { color: var(--green); }
.delta.down { color: var(--coral); }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); grid-auto-rows: 1fr; gap: .7rem; }
.stat { background: rgba(255, 255, 255, .04); border: 1px solid var(--line); border-radius: 16px; padding: .85rem 1rem;
  color: #D4D4D8; animation: rise .5s ease-out backwards; }
.stat b { display: block; font-size: 1.6rem; font-weight: 800; letter-spacing: -.02em; color: var(--pink); }
.num { counter-reset: n var(--n); animation: tally 1.3s ease-out backwards; }
.num::after { content: attr(data-pre) counter(n) attr(data-suf); }
.num.two::after { content: attr(data-pre) counter(n, decimal-leading-zero) attr(data-suf); }

/* Test-set report */
.models { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); grid-auto-rows: 1fr; gap: .8rem; margin: .4rem 0 1.1rem; }
.model { position: relative; background: rgba(255, 255, 255, .04); border: 1px solid var(--line); border-radius: 18px;
  padding: .95rem 1.05rem; animation: rise .5s ease-out backwards; }
.model.best { border-color: var(--pink); box-shadow: 0 0 0 3px rgba(237, 180, 240, .12), 0 16px 34px rgba(237, 180, 240, .08); }
.model .name { font-weight: 700; padding-right: 3.4rem; }
.model small { display: block; color: var(--muted); }
.model .f1 { font-size: 1.8rem; font-weight: 800; letter-spacing: -.02em; color: var(--pink); margin: .5rem 0 .3rem; }
.model .badge { position: absolute; top: .8rem; right: .8rem; background: var(--pink); color: #1C1C1E; }
.chips { display: flex; gap: .35rem; flex-wrap: wrap; margin-top: .6rem; }
.chip { background: rgba(255, 255, 255, .06); border-radius: 999px; padding: .15rem .6rem; font-size: .8rem; color: #D4D4D8; }
.cms { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; }
.cm { display: grid; grid-template-columns: auto 1fr 1fr; gap: .4rem; font-size: .85rem; }
.cm .label { grid-column: 1 / -1; font-weight: 700; margin-bottom: .1rem; }
.cm .head { color: var(--muted); font-weight: 600; text-align: center; }
.cm .side { color: var(--muted); font-weight: 600; align-self: center; padding-right: .3rem; }
.cm .cell { border-radius: 14px; padding: .55rem; text-align: center; animation: pop .45s ease-out backwards; }
.cm .cell b { display: block; font-size: 1.35rem; font-weight: 800; }
.cm .ok { background: rgba(92, 212, 154, .14); color: #8BE8BC; }
.cm .bad { background: rgba(242, 118, 90, .14); color: #F7A38E; }
.slice { display: grid; grid-template-columns: 150px 1fr 170px; gap: .7rem; align-items: center; margin: .4rem 0;
  animation: rise .4s ease-out backwards; }
.slice.few { opacity: .4; }
.slice small { color: var(--muted); }
.slice .bar.up { background: linear-gradient(90deg, var(--pink), var(--blue)); }

/* Top bar */
.brand { display: flex; align-items: center; gap: .6rem; font-weight: 800; letter-spacing: -.02em; font-size: 1.05rem; }
.brand span { display: grid; place-items: center; width: 34px; height: 34px; border-radius: 11px; background: var(--pink); font-size: 1.05rem; }
.st-key-topbar { padding: .45rem .7rem; margin-bottom: .6rem; border: 1px solid var(--line);
  border-radius: 999px; background: rgba(28, 28, 30, .78); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); }
.st-key-topbar div.stButton > button { padding: .25rem .9rem; min-height: 2.2rem; }
.st-key-topbar .who { animation: none; }
.st-key-nav_here button { border-color: var(--pink) !important; color: var(--pink) !important; }

/* Home: steps, KPIs, sections, final call to action */
.how { display: grid; grid-template-columns: repeat(3, 1fr); grid-auto-rows: 1fr; gap: .9rem; margin: .6rem 0 1.4rem; }
.step { background: var(--card); border: 1px solid var(--line); border-radius: 22px; padding: 1.2rem 1.3rem; animation: rise .55s ease-out backwards; }
.step b { display: grid; place-items: center; width: 38px; height: 38px; border-radius: 12px; margin-bottom: .7rem;
  background: rgba(237, 180, 240, .14); color: var(--pink); font-size: 1.1rem; }
.step h4 { margin: 0 0 .3rem; font-size: 1.08rem; font-weight: 700; letter-spacing: -.01em; }
.step p { margin: 0; color: var(--muted); font-size: .93rem; line-height: 1.5; }
.step:nth-child(2) { animation-delay: .1s; }
.step:nth-child(3) { animation-delay: .2s; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); grid-auto-rows: 1fr; gap: .8rem; margin: .6rem 0 1rem; }
.kpi { background: rgba(255, 255, 255, .04); border: 1px solid var(--line); border-radius: 18px; padding: 1rem 1.1rem; animation: rise .5s ease-out backwards; }
.kpi b { display: block; font-size: 1.9rem; font-weight: 800; letter-spacing: -.03em; }
.kpi small { color: var(--muted); font-size: .86rem; line-height: 1.4; display: block; }
.kpi:nth-child(1) b { color: var(--pink); } .kpi:nth-child(2) b { color: var(--yellow); }
.kpi:nth-child(3) b { color: var(--green); } .kpi:nth-child(4) b { color: var(--blue); }
.ctitle { font-size: 1.08rem; font-weight: 700; letter-spacing: -.01em; margin: .1rem 0 .15rem; }
/* Two lines are always reserved for a chart's note, so cards side by side keep the same height */
.cnote { color: var(--muted); font-size: .88rem; margin: 0 0 .4rem; line-height: 1.45; min-height: 2.9em; }
[class*="st-key-chart_"], [class*="st-key-sec_"] { background: var(--card); border: 1px solid var(--line); border-radius: 22px;
  padding: 1.1rem 1.3rem 1rem; box-shadow: 0 20px 40px rgba(0, 0, 0, .22); animation: rise .55s ease-out backwards; }
.cta { position: relative; overflow: hidden; text-align: center; margin: 2.4rem 0 .6rem; padding: 2.6rem 1.5rem 1.4rem; border-radius: 28px;
  background: radial-gradient(600px circle at 20% 0%, rgba(237, 180, 240, .35), transparent 60%),
  radial-gradient(500px circle at 90% 100%, rgba(142, 162, 240, .3), transparent 60%), #252528; border: 1px solid rgba(237, 180, 240, .3); }
.cta .h2 { margin-bottom: .5rem; }
.cta p { color: #C9C9CF; max-width: 34rem; margin: 0 auto; line-height: 1.6; }
[class*="st-key-cta_"] button { padding: .85rem 2.2rem !important; font-size: 1.08rem !important; }
[class*="st-key-cta_"] button p { font-size: 1.08rem !important; }

/* Score page */
.stepper { display: flex; gap: .5rem; flex-wrap: wrap; margin: .2rem 0 1.2rem; }
.stepper span { display: inline-flex; align-items: center; gap: .45rem; padding: .35rem .85rem; border-radius: 999px;
  border: 1px solid var(--line); color: var(--muted); font-size: .86rem; }
.stepper span b { display: grid; place-items: center; width: 20px; height: 20px; border-radius: 50%; background: var(--track); color: #fff; font-size: .72rem; }
.stepper span.on { color: #fff; border-color: rgba(237, 180, 240, .5); background: rgba(237, 180, 240, .08); }
.stepper span.on b { background: var(--pink); color: #1C1C1E; }
.sec-h { display: flex; gap: .8rem; align-items: center; margin-bottom: .5rem; }
.sec-h .ic { display: grid; place-items: center; width: 42px; height: 42px; border-radius: 14px; flex: none; font-size: 1.2rem;
  background: rgba(237, 180, 240, .12); border: 1px solid rgba(237, 180, 240, .25); }
.sec-h b { display: block; font-size: 1.08rem; letter-spacing: -.01em; }
.sec-h small { color: var(--muted); font-size: .86rem; }
.sec-h .opt { margin-left: auto; font-size: .75rem; font-weight: 700; letter-spacing: .08em; color: var(--muted);
  border: 1px solid var(--line); border-radius: 999px; padding: .15rem .6rem; }
/* Every card has the same height: an icon row, a one-line title, and a two-line description */
[class*="st-key-ex_"] { position: relative; box-sizing: border-box; height: 138px; min-height: 138px; max-height: 138px; flex: 0 0 138px;
  overflow: hidden; padding: .85rem 1rem; gap: 0 !important; justify-content: flex-start;
  border-radius: 18px; border: 1px solid var(--line); background: rgba(255, 255, 255, .035); cursor: pointer;
  transition: transform .15s ease, border-color .15s ease, background .15s ease; }
[class*="st-key-ex_"]:hover { transform: translateY(-3px); border-color: rgba(237, 180, 240, .45); background: rgba(237, 180, 240, .06); }
[class*="st-key-ex_"] .exr { display: flex; align-items: center; justify-content: space-between; height: 30px; }
[class*="st-key-ex_"] .exi { display: grid; place-items: center; width: 30px; height: 30px; border-radius: 10px; font-size: 1.05rem;
  line-height: 1; background: rgba(255, 255, 255, .06); }
[class*="st-key-ex_"] .ext { font-weight: 700; margin: .5rem 0 .15rem; letter-spacing: -.01em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
[class*="st-key-ex_"] .exb { color: var(--muted); font-size: .82rem; line-height: 1.35; display: -webkit-box; -webkit-line-clamp: 2;
  -webkit-box-orient: vertical; overflow: hidden; }
[class*="st-key-ex_"] .exs { visibility: hidden; font-size: .68rem; font-weight: 700; padding: .12rem .5rem; border-radius: 999px;
  background: var(--pink); color: #1C1C1E; }
/* The whole card is the button: the real button is stretched invisibly over it */
[class*="st-key-ex_"] [data-testid="stElementContainer"]:has(div.stButton) { position: static; }
[class*="st-key-ex_"] div.stButton { position: absolute; inset: 0; z-index: 3; }
[class*="st-key-ex_"] div.stButton > button { width: 100%; height: 100%; opacity: 0; cursor: pointer; }
.st-key-calc button { width: 100%; padding: .95rem 1rem !important; }
.st-key-calc button p { font-size: 1.12rem !important; }
.ready { display: flex; align-items: center; gap: 1rem; flex-wrap: wrap; justify-content: space-between; margin: 1.4rem 0 .5rem; }
.ready b { font-size: 1.25rem; letter-spacing: -.02em; }
.ready small { display: block; color: var(--muted); }

/* Result page */
.rank { display: inline-flex; gap: .4rem; align-items: center; margin-top: .4rem; padding: .3rem .8rem; border-radius: 999px;
  background: rgba(142, 162, 240, .14); color: #C3CEFA; font-weight: 600; font-size: .88rem; animation: pop .5s ease-out .5s backwards; }
.recap { display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .3rem; }
.recap span { background: rgba(255, 255, 255, .05); border: 1px solid var(--line); border-radius: 999px; padding: .22rem .7rem;
  font-size: .82rem; color: #D4D4D8; }
.recap span em { color: var(--muted); font-style: normal; margin-right: .3rem; }

@media (max-width: 960px) {
  .p1, .p3 { display: none; }
  .sticker, .spinner { scale: .86; }
}
@media (max-width: 760px) {
  .how, .kpis { grid-template-columns: 1fr 1fr; }
  .hero { grid-template-columns: 1fr; min-height: 0; }
  .art { height: 330px; max-width: 420px; margin: 0 auto; width: 100%; }
  .sticker, .spinner { scale: .82; }
  .auth { padding-top: .5rem; }
  .slice { grid-template-columns: 110px 1fr; }
  .slice small { grid-column: 2; }
}
/* Phones: keep the top bar on one row instead of stacking every column */
@media (max-width: 640px) {
  .st-key-topbar { border-radius: 18px; padding: .4rem .5rem; }
  .st-key-topbar [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: .35rem !important; }
  .st-key-topbar [data-testid="stColumn"] { width: auto !important; min-width: 0 !important; flex: 1 1 0 !important; }
  .st-key-topbar [data-testid="stColumn"]:nth-child(1) { flex: 0 0 auto !important; }
  .st-key-topbar [data-testid="stColumn"]:nth-child(4) { display: none; }
  .st-key-topbar .brand b { display: none; }
  .st-key-topbar div.stButton > button { padding: .25rem .5rem; }
  .st-key-topbar div.stButton > button p { font-size: .8rem; white-space: nowrap; }
  .how, .kpis { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>"""


@st.cache_data
def typical_visit() -> dict:
    """The training rows' most common value of each category and median of each number."""
    x_train = load_splits(ROOT)[0]
    return {
        column: x_train[column].mode()[0] if column in CATEGORY_COLUMNS or column == "Weekend" else float(x_train[column].median())
        for column in ALL_COLUMNS
    }


def explain(result: dict, columns: list[str]) -> list[tuple[str, float]]:
    """Swap one answer at a time for the typical visit's value and measure how far the chance moves."""
    frame, typical = result["frame"], typical_visit()
    changed = [column for column in columns if frame.at[0, column] != typical[column]]
    if not changed:
        return []
    swapped = pd.concat([frame.assign(**{column: typical[column]}) for column in changed], ignore_index=True)
    moved = result["probability"] - result["model"].predict_proba(swapped)[:, 1]
    # Rows under 0.1 point are noise, not a reason.
    return sorted(((c, m) for c, m in zip(changed, moved) if abs(m) >= 0.001), key=lambda item: -abs(item[1]))[:5]


def show_value(column: str, value) -> str:
    if column == "Weekend":
        return "Weekend" if int(value) else "Weekday"
    if column.endswith("_Duration"):
        return f"{float(value):,.0f} s"
    if column == "VisitorType":
        return str(value).replace("_Visitor", "")
    if isinstance(value, str):
        return value
    return f"{float(value):g}"


def gauge_html(probability: float, cutoff: float, flagged: bool) -> str:
    arc = 125.7  # length of the half circle below, radius 40
    angle = math.pi * (1 - cutoff)
    tick = [(50 + r * math.cos(angle), 50 - r * math.sin(angle)) for r in (33, 47)]
    color = "#5CD49A" if flagged else "#F2C14E"
    confetti = ""
    if flagged:  # 14 pieces fanned out over the top half, in the theme colors
        pieces = []
        for i in range(14):
            turn = math.pi * (0.05 + 0.9 * i / 13)
            reach = 70 + 25 * (i % 3)
            pieces.append(
                f'<i style="--x:{reach * math.cos(turn):.0f}px;--y:{-reach * math.sin(turn):.0f}px;--r:{120 + 40 * i}deg;'
                f'background:{("#EDB4F0", "#F2C14E", "#8EA2F0", "#F2765A")[i % 4]}"></i>'
            )
        confetti = f'<div class="confetti" aria-hidden="true">{"".join(pieces)}</div>'
    return (
        f'<div class="gauge{" yes" if flagged else ""}">{confetti}<svg viewBox="0 0 100 56" role="img" '
        f'aria-label="Chance of purchase {probability:.1%}, cutoff {cutoff:.0%}">'
        '<path d="M10 50 A40 40 0 0 1 90 50" fill="none" stroke="#3A3A3E" stroke-width="9" stroke-linecap="round"/>'
        f'<path d="M10 50 A40 40 0 0 1 90 50" fill="none" stroke="{color}" stroke-width="9" stroke-linecap="round" '
        f'stroke-dasharray="{arc}" style="stroke-dashoffset:{arc * (1 - probability):.1f};animation:fill 1.2s ease-out both"/>'
        f'<line x1="{tick[0][0]:.1f}" y1="{tick[0][1]:.1f}" x2="{tick[1][0]:.1f}" y2="{tick[1][1]:.1f}" '
        'stroke="#EDEDED" stroke-width="1.6"/></svg>'
        f'<div class="pct" style="--pct:{round(probability * 100)}" aria-hidden="true"></div></div>'
    )


st.set_page_config(page_title="Buying behavior", page_icon="🛒", layout="centered")
ensure_visit()

st.markdown(STYLE, unsafe_allow_html=True)


CHARTS = {
    "Confusion matrices": ("04_confusion_matrices.png", "Test-set counts of caught buyers, missed buyers, and false alarms for both models."),
    "Model comparison": ("04_cv_comparison.png", "Precision, recall, and F1 of every model on the 5 training folds, form columns only."),
    "What the analytics add": ("04_feature_set_gap.png", "5-fold F1 of each model without and with PageValues, BounceRates, and ExitRates."),
    "ROC curves": ("04_roc_curves.png", "How well each model ranks buyers above non-buyers. The dashed line is guessing."),
    "Precision-recall curves": ("04_pr_curves.png", "How often a flag is right (precision) as the model catches more buyers (recall)."),
    "Choosing the cutoff": ("04_threshold_sweep.png", "Scores at every cutoff on training folds. The dashed line is the cutoff the website uses."),
    "Feature importance": ("04_feature_importance.png", "How much the form model's test F1 drops when one input is shuffled."),
}


def model_html(name: str, about: str, test: dict, best: bool = False, delay: float = 0) -> str:
    badge = '<span class="badge yes">Best</span>' if best else ""
    chips = "".join(
        f'<span class="chip">{label} {test[key]:.2f}</span>'
        for label, key in (("Precision", "precision"), ("Recall", "recall"), ("ROC AUC", "roc_auc"))
    )
    return (
        f'<div class="model{" best" if best else ""}" style="animation-delay:{delay}s">{badge}<div class="name">{name}</div>'
        f'<small>{about}</small><div class="f1">F1 {test["f1"]:.2f}</div>'
        f'<div class="track"><div class="bar up" style="width:{test["f1"] * 100:.0f}%;animation-delay:{delay + 0.2}s"></div></div>'
        f'<div class="chips">{chips}</div></div>'
    )


def confusion_html(name: str, test: dict) -> str:
    cells = [("Caught", test["tp"], "ok"), ("Missed", test["fn"], "bad"), ("False alarm", test["fp"], "bad"), ("Correctly ignored", test["tn"], "ok")]
    body = "".join(
        (f'<div class="side">{"Bought" if i == 0 else "Did not buy"}</div>' if i % 2 == 0 else "")
        + f'<div class="cell {kind}" style="animation-delay:{0.1 * i:.1f}s"><b>{count:,}</b>{label}</div>'
        for i, (label, count, kind) in enumerate(cells)
    )
    return f'<div class="cm"><div class="label">{name}</div><div></div><div class="head">Flagged</div><div class="head">Not flagged</div>{body}</div>'


def slices_html(name: str) -> str:
    part = SLICES[(SLICES["slice"] == name) & SLICES["recall"].notna()]
    return "".join(
        f'<div class="slice{" few" if row.buyers < 20 else ""}" style="animation-delay:{0.05 * i:.2f}s"><b>{row.group.replace("_", " ")}</b>'
        f'<div class="track"><div class="bar up" style="width:{row.recall * 100:.0f}%"></div></div>'
        f"<small>{row.recall:.0%} of {row.buyers} buyers caught</small></div>"
        for i, row in enumerate(part.sort_values("recall", ascending=False).itertuples())
    )


def front_page() -> None:
    """Sign in, sign up, or continue as a guest. Arriving here always signs the visitor out,
    so pressing Back from the home page means logging in again."""
    st.session_state.pop("user", None)
    st.session_state["page"] = "front"
    info, forms = st.columns([1.1, 1], gap="large")
    info.markdown(
        '<div class="auth"><span class="tag"><i></i>Buying behavior prediction</span>'
        '<div class="h1">Sign in to <span class="grad">score visits.</span></div>'
        '<div class="lead">Create a free account to try the model on any shop visit.</div>'
        '<div class="perk"><span>🎯</span>Score a visit in one click</div>'
        '<div class="perk"><span>🔍</span>See which answers moved the score</div>'
        f'<div class="perk"><span>📊</span>Check how the models did on {SUMMARY["test_rows"]:,} new visits</div></div>',
        unsafe_allow_html=True,
    )
    with forms:
        st.markdown('<div class="auth"></div>', unsafe_allow_html=True)
        old_user, new_user = st.tabs(["Sign in", "Sign up"])
        with old_user, st.form("sign_in"):
            username = st.text_input("Username", key="in_user", autocomplete="username")
            password = st.text_input("Password", type="password", key="in_password", autocomplete="current-password")
            if st.form_submit_button("Sign in", type="primary", width="stretch"):
                name = sign_in(USERS_PATH, username, password)
                if name:
                    st.session_state["user"] = name
                    st.switch_page(HOME)
                st.error("Wrong username or password.")
        with new_user, st.form("sign_up"):
            username = st.text_input("Username", key="up_user", autocomplete="username",
                                     help="3 to 30 letters, numbers, dots, or underscores.")
            password = st.text_input("Password", type="password", key="up_password", autocomplete="new-password",
                                     help="At least 8 characters.")
            confirm = st.text_input("Confirm password", type="password", key="up_confirm", autocomplete="new-password")
            if st.form_submit_button("Create account", type="primary", width="stretch"):
                error = sign_up(USERS_PATH, username, password, confirm)
                if error:
                    st.error(error)
                else:
                    st.session_state["user"] = username.strip()
                    st.switch_page(HOME)
        if st.button("Continue as guest", width="stretch"):
            st.session_state["user"] = None  # None marks a guest
            st.switch_page(HOME)


MONTHS = SCHEMA["Month"]["allowed_values"]  # already in calendar order
PINK, YELLOW, GREEN, BLUE, CORAL, DIM = "#EDB4F0", "#F2C14E", "#5CD49A", "#8EA2F0", "#F2765A", "#4A4A52"
VISITOR_NAMES = {"New_Visitor": "New", "Returning_Visitor": "Returning", "Other": "Other"}


@st.cache_data
def cleaned_visits() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "processed" / "cleaned_shoppers.csv")


@st.cache_data
def test_scores() -> pd.DataFrame:
    """Both models' chances on the held-out test visits, for the "where this visit sits" chart."""
    _, _, x_test, y_test = load_splits(ROOT)
    return pd.DataFrame({
        "app": APP_MODEL.predict_proba(x_test)[:, 1],
        "full": FULL_MODEL.predict_proba(x_test)[:, 1],
        "outcome": y_test.map({1: "Bought", 0: "Did not buy"}),
    })


def buying_rate(column: str, order: list | None = None) -> pd.DataFrame:
    data = cleaned_visits()
    rates = data.groupby(column)["Revenue"].agg(rate="mean", visits="size").reset_index()
    rates[column] = rates[column].astype(str)
    if order:
        rates[column] = pd.Categorical(rates[column], categories=order, ordered=True)
        rates = rates.sort_values(column)
        rates[column] = rates[column].astype(str)
    return rates


def page_value_rates() -> pd.DataFrame:
    """Phase 1 EDA buckets: PageValues = 0, then quarters of the nonzero values."""
    data = cleaned_visits().copy()
    nonzero = data["PageValues"] > 0
    data["bucket"] = "Zero"
    data.loc[nonzero, "bucket"] = pd.qcut(data.loc[nonzero, "PageValues"], 4, labels=["Low", "Medium", "High", "Top"]).astype(str)
    rates = data.groupby("bucket")["Revenue"].agg(rate="mean", visits="size").reset_index()
    rates["bucket"] = pd.Categorical(rates["bucket"], ["Zero", "Low", "Medium", "High", "Top"], ordered=True)
    return rates.sort_values("bucket").assign(bucket=lambda frame: frame["bucket"].astype(str))


def themed(chart, height: int = 260):
    return (
        chart.properties(height=height, background="transparent", padding={"top": 8, "left": 4, "right": 8, "bottom": 4})
        .configure_view(stroke=None)
        .configure_axis(labelColor="#A1A1AA", titleColor="#A1A1AA", gridColor="#2E2E33", domainColor="#3A3A3E",
                        tickColor="#3A3A3E", labelFont="Inter", titleFont="Inter", labelFontSize=12, titleFontSize=12,
                        titleFontWeight=500, labelPadding=6)
        .configure_legend(labelColor="#D4D4D8", titleColor="#A1A1AA", labelFont="Inter", titleFont="Inter",
                          orient="top", labelFontSize=12, symbolType="circle")
        .configure_text(font="Inter")
    )


def show_chart(chart, height: int = 260) -> None:
    st.altair_chart(themed(chart, height), width="stretch", theme=None)


def rate_bars(rates: pd.DataFrame, column: str, highlight: str | None, label: str, names: dict | None = None,
              color: str = PINK) -> alt.Chart:
    """Buying rate per group. The highlighted group is drawn in color, the rest dimmed."""
    frame = rates.copy()
    frame["name"] = frame[column].map(names or {}).fillna(frame[column])
    frame["focus"] = frame[column] == highlight if highlight is not None else True
    order = list(frame["name"])
    base = alt.Chart(frame).encode(
        # Bars take a share of each band instead of a fixed width, so they never collide in a narrow card.
        x=alt.X("name:N", sort=order, title=label, axis=alt.Axis(labelAngle=0, labelFontSize=alt.expr("width < 420 ? 9 : 12"), labelOverlap=False), scale=alt.Scale(paddingInner=0.28, paddingOuter=0.15)),
        y=alt.Y("rate:Q", title="Bought", axis=alt.Axis(format="%", tickCount=4)),
        tooltip=[alt.Tooltip("name:N", title=label), alt.Tooltip("rate:Q", title="Bought", format=".1%"),
                 alt.Tooltip("visits:Q", title="Visits", format=",")],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        color=alt.condition(alt.datum.focus, alt.value(color), alt.value(DIM)))
    text = base.mark_text(dy=-8, fontSize=alt.expr("width < 420 ? 8 : 10.5"), fontWeight=600).encode(
        text=alt.Text("rate:Q", format=".0%"), color=alt.condition(alt.datum.focus, alt.value("#ECECEC"), alt.value("#8A8A93")))
    return bars + text


def chart_card(key: str, title: str, note: str):
    box = st.container(key=f"chart_{key}")
    box.markdown(f'<div class="ctitle">{title}</div><div class="cnote">{note}</div>', unsafe_allow_html=True)
    return box


def guard() -> None:
    if "user" not in st.session_state:  # opened directly, refreshed, or signed out
        st.switch_page(FRONT)


def top_bar(here: str) -> None:
    user = st.session_state["user"]
    with st.container(key="topbar"):
        brand, home, score, who, leave = st.columns([2.6, 1, 1.7, 2.3, 1.1], vertical_alignment="center")
        brand.markdown('<div class="brand"><span>🛒</span><b>BuyerScore</b></div>', unsafe_allow_html=True)
        if home.button("Home", key="nav_here" if here == "home" else "nav_home", width="stretch"):
            st.switch_page(HOME)
        if score.button("Get score", key="nav_here" if here == "score" else "nav_score", width="stretch"):
            st.switch_page(SCORE)
        label = "Guest" if user is None else html.escape(user)
        who.markdown(f'<span class="who"><i></i>{label}</span>', unsafe_allow_html=True)
        if leave.button("Sign in" if user is None else "Sign out", key="nav_out", width="stretch"):
            st.switch_page(FRONT)  # the front page signs the visitor out


def evidence_report() -> None:
    with st.expander("📊 Open the full test-set report"):
        app_card, full_card = SUMMARY["app_model"], SUMMARY["full_model"]
        overview, struggles, charts, words = st.tabs(["Overview", "Where it struggles", "Charts", "In words"])
        with overview:
            st.markdown(
                f'<div class="hint">{SUMMARY["test_rows"]:,} visits the models never saw while training, '
                f'{SUMMARY["test_buyers"]} of them buyers. F1 balances catching buyers against false alarms.</div>'
                '<div class="models">'
                + model_html("Always says no", f'Baseline. {SUMMARY["majority_accuracy"]:.0%} accurate, yet finds 0 buyers.',
                             {"f1": 0.0, "precision": 0.0, "recall": 0.0, "roc_auc": 0.5})
                + model_html(app_card["display_name"], "Form only. The website's default model.", app_card["test"], delay=0.1)
                + model_html(full_card["display_name"], "With the 3 analytics values.", full_card["test"], best=True, delay=0.2)
                + '</div><div class="cms">'
                + confusion_html(f'Form only, cutoff {app_card["threshold"]:.2f}', app_card["test"])
                + confusion_html(f'With analytics, cutoff {full_card["threshold"]:.2f}', full_card["test"])
                + "</div>",
                unsafe_allow_html=True,
            )
        with struggles:
            zero, positive = (SLICES[SLICES["group"] == group].iloc[0] for group in ("PageValues = 0", "PageValues > 0"))
            st.markdown(
                '<div class="hint">How many buyers the form-only model catches in each group of test visits. '
                "Faded rows have fewer than 20 buyers, too few to trust.</div>"
                f'<div class="title">By month</div>{slices_html("Month")}'
                f'<div class="title">By visitor type</div>{slices_html("VisitorType")}'
                f'<div class="title">By product pages viewed</div>{slices_html("ProductRelated")}'
                '<div class="card"><div class="title">Where the false alarms come from</div>'
                f'<div class="hint">When PageValues is 0, a flag is right only {zero.precision:.0%} of the time '
                f"({zero.flagged:,} flags). When PageValues is above 0, it is right {positive.precision:.0%} of the time. "
                "The form-only model cannot see PageValues, so most of its false alarms are in the first group.</div></div>",
                unsafe_allow_html=True,
            )
        with charts:
            choice = st.radio("Chart", list(CHARTS), horizontal=True, label_visibility="collapsed")
            file_name, note = CHARTS[choice]
            st.image(str(RESULTS / file_name), caption=note, width="stretch", alt=note)
        with words:
            # The summary is one generated paragraph; a sentence per bullet reads better.
            st.markdown("\n".join(f"- {sentence.strip()}." for sentence in SUMMARY["analysis"].rstrip(".").split(". ")))


# ------------------------------------------------------------------ home
def home_page() -> None:
    guard()
    st.session_state["page"] = "home"
    top_bar("home")
    user = st.session_state["user"]
    data = cleaned_visits()
    buyers = data[data["Revenue"] == 1]
    nov_share = (buyers["Month"] == "Nov").mean()
    new_rate = data.loc[data["VisitorType"] == "New_Visitor", "Revenue"].mean()
    greeting = "Welcome, guest." if user is None else f"Welcome back, {html.escape(user)}."

    TICKER = ["Product time", "Month", "Product pages", "Visitor type", "Traffic type", "Page value",
              "Bounce rate", "Exit rate", "Special day", "Weekend", "Administrative pages"]
    DOTS = [CORAL, YELLOW, BLUE, GREEN, PINK]
    ticker = "".join(f'<span>{word}</span><i style="background:{DOTS[i % len(DOTS)]}"></i>' for i, word in enumerate(TICKER))
    st.markdown(
        '<div class="progress" aria-hidden="true"></div>'
        '<div class="hero"><div>'
        f'<span class="tag"><i></i>{greeting}</span>'
        '<div class="h1">Will this visit end in a <span class="grad">purchase?</span></div>'
        '<div class="lead">Describe one visit to an online shop. A model trained on a year of real sessions '
        "estimates the chance it ends in a purchase, and shows which answers moved it.</div></div>"
        '<div class="art" aria-hidden="true"><div class="blob"></div>'
        '<div class="spinner"><svg viewBox="0 0 100 100"><defs><path id="ring" d="M50,50 m-37,0 a37,37 0 1,1 74,0 a37,37 0 1,1 -74,0"/></defs>'
        '<text><textPath href="#ring" textLength="228" lengthAdjust="spacing">SCORE A VISIT • SEE WHY •</textPath></text></svg>'
        '<div class="core">🛒</div></div>'
        f'<div class="sticker s1"><span>🛍️</span><b>{SUMMARY["positive_rate_train"]:.1%}</b><small>of visits end in a purchase</small></div>'
        f'<div class="sticker s2"><span>🎯</span><b>{SUMMARY["full_model"]["test"]["f1"]:.2f}</b><small>F1 score of the best model on new visits</small></div>'
        f'<div class="sticker s3"><span>🗓️</span><b>November</b><small>holds {nov_share:.0%} of all buyers</small></div>'
        '<span class="pin p1">5 models</span><span class="pin p2">2 feature sets</span><span class="pin p3"><i></i>Live</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    if st.button("Calculate your buyer score  →", type="primary", key="cta_top"):
        st.switch_page(SCORE)

    st.markdown(
        f'<div class="marquee" aria-hidden="true"><div class="run">{ticker}{ticker}</div></div>'
        '<div class="eyebrow">HOW IT WORKS</div><div class="h2">Three steps to a <span class="grad">buyer score.</span></div>'
        '<div class="how">'
        '<div class="step"><b>1</b><h4>Pick a starting visit</h4><p>Start from a real buyer, a real non-buyer, '
        "or one of six sample shoppers.</p></div>"
        '<div class="step"><b>2</b><h4>Adjust the details</h4><p>Month, visitor type, pages viewed, time spent, '
        "device and traffic source.</p></div>"
        '<div class="step"><b>3</b><h4>Get your score</h4><p>See the chance of a purchase, where it ranks among real visits, '
        "and what drove it.</p></div></div>"
        '<div class="eyebrow">THE DATA</div><div class="h2">What a year of shoppers <span class="grad">tells us.</span></div>'
        '<div class="kpis">'
        f'<div class="kpi"><b>{len(data):,}</b><small>real shop visits after cleaning</small></div>'
        f'<div class="kpi" style="animation-delay:.1s"><b>{data["Revenue"].mean():.1%}</b><small>of them ended in a purchase</small></div>'
        f'<div class="kpi" style="animation-delay:.2s"><b>{nov_share:.0%}</b><small>of all buyers came in November</small></div>'
        f'<div class="kpi" style="animation-delay:.3s"><b>{new_rate:.0%}</b><small>of new visitors bought, vs '
        f'{data.loc[data["VisitorType"] == "Returning_Visitor", "Revenue"].mean():.0%} of returning ones</small></div></div>',
        unsafe_allow_html=True,
    )

    with chart_card("months", "Buying rate by month", "November and the late autumn months convert best. February has only 3 buyers."):
        show_chart(rate_bars(buying_rate("Month", MONTHS), "Month", "Nov", "Month"), 250)
    left, right = st.columns(2)
    with left, chart_card("pagevalue", "Page value is the strongest signal",
                          "Visits that reached a valued page buy far more often."):
        show_chart(rate_bars(page_value_rates(), "bucket", None, "Page value bucket", color=YELLOW), 230)
    with right, chart_card("visitor", "New visitors buy more often", "Share of visits that bought, by visitor type."):
        show_chart(rate_bars(buying_rate("VisitorType"), "VisitorType", "New_Visitor", "Visitor type", VISITOR_NAMES, GREEN), 230)

    st.markdown(
        '<div class="eyebrow">THE MODELS</div><div class="h2">Five models, <span class="grad">one winner each.</span></div>',
        unsafe_allow_html=True,
    )
    cv = pd.read_csv(RESULTS / "cv_metrics.csv")
    cv["Model"] = cv["model"].map(DISPLAY_NAMES)
    cv["Inputs"] = cv["feature_set"].map({"user_inputs": "Form only", "all_features": "With analytics"})
    with chart_card("models", "F1 on 5 training folds",
                    "F1 balances catching buyers against false alarms. The three analytics values lift every model."):
        order = [DISPLAY_NAMES[name] for name in MODEL_ORDER]
        bars = alt.Chart(cv).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=22).encode(
            x=alt.X("Model:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Inputs:N", sort=["Form only", "With analytics"]),
            y=alt.Y("f1_mean:Q", title="F1", scale=alt.Scale(domain=[0, 0.8])),
            color=alt.Color("Inputs:N", scale=alt.Scale(domain=["Form only", "With analytics"], range=[PINK, BLUE]), title=None),
            tooltip=["Model:N", "Inputs:N", alt.Tooltip("f1_mean:Q", title="F1", format=".3f"),
                     alt.Tooltip("precision_mean:Q", title="Precision", format=".3f"),
                     alt.Tooltip("recall_mean:Q", title="Recall", format=".3f")],
        )
        show_chart(bars, 270)
    st.markdown('<div class="eyebrow">THE EVIDENCE</div><div class="h2">How the models did on <span class="grad">new visits.</span></div>',
                unsafe_allow_html=True)
    evidence_report()

    st.markdown(
        '<div class="cta"><div class="eyebrow" style="margin-top:0">YOUR TURN</div>'
        '<div class="h2">Calculate your <span class="grad">buyer score.</span></div>'
        "<p>Describe a visit, or start from one of eight ready-made shoppers, and see how likely it is to end in a purchase.</p></div>",
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 1.4, 1])
    if mid.button("Calculate your buyer score  →", type="primary", key="cta_bottom", width="stretch"):
        st.switch_page(SCORE)


# ------------------------------------------------------------------ score (the form)
def pick(name: str) -> None:
    load_preset(name)


def section(key: str, icon: str, title: str, hint: str, optional: bool = False):
    box = st.container(key=f"sec_{key}")
    tag = '<span class="opt">OPTIONAL</span>' if optional else ""
    box.markdown(f'<div class="sec-h"><span class="ic">{icon}</span><div><b>{title}</b><small>{hint}</small></div>{tag}</div>',
                 unsafe_allow_html=True)
    return box


def score_page() -> None:
    guard()
    top_bar("score")
    state = st.session_state
    if state.get("page") != "score":
        # Arriving from another page: refill the form from the saved visit. Streamlit can hand back a stale
        # widget value after a page switch, so the saved visit is the source of truth here.
        for column in ALL_COLUMNS:
            state[f"w_{column}"] = state[VISIT][column]
        state["w_analytics"] = state[ANALYTICS]
    state["page"] = "score"

    current = form_values()
    picked = state.get(PICKED)
    if picked and any(current[column] != _clean(column, PRESETS[picked][3][column]) for column in ALL_COLUMNS):
        picked = None  # edited since it was loaded
    st.markdown(
        '<div class="eyebrow">STEP 1 OF 2</div><div class="h2">Describe the <span class="grad">visit.</span></div>'
        '<div class="stepper"><span class="on"><b>1</b>Pick a starting point</span><span class="on"><b>2</b>Adjust the details</span>'
        "<span><b>3</b>See your score</span></div>",
        unsafe_allow_html=True,
    )
    if picked:  # mark the loaded card
        st.markdown(f"<style>.st-key-ex_{picked} {{ border-color: var(--pink) !important; background: rgba(237,180,240,.09) !important;"
                    f"box-shadow: 0 0 0 3px rgba(237,180,240,.12); }} .st-key-ex_{picked} .exs {{ visibility: visible; }}</style>",
                    unsafe_allow_html=True)

    with section("examples", "✨", "Start from a shopper", "Click a card to fill the form. You can change anything afterwards."):
        names = list(PRESETS)
        for row in (names[:4], names[4:]):
            for column, name in zip(st.columns(4), row):
                icon, title, blurb, _ = PRESETS[name]
                with column.container(key=f"ex_{name}"):
                    st.markdown(f'<div class="exr"><span class="exi">{icon}</span><span class="exs">Loaded</span></div><div class="ext">{title}</div>'
                                f'<div class="exb">{blurb}</div>', unsafe_allow_html=True)
                    st.button(f"Load {title}", key=f"load_{name}", on_click=pick, args=(name,), width="stretch")
        if not picked:
            st.caption("✏️ Custom visit: you changed the form after loading an example.")

    st.write("")
    with section("when", "📅", "When and who", "The calendar and the kind of visitor."):
        st.pills("Month", MONTHS, key="w_Month", required=True)
        left, right = st.columns(2)
        left.segmented_control("Visitor type", list(VISITOR_NAMES), format_func=VISITOR_NAMES.get, key="w_VisitorType", required=True)
        right.segmented_control("Day", [0, 1], format_func=lambda value: "Weekend" if value else "Weekday", key="w_Weekend", required=True)
        st.select_slider("Closeness to a special day (0 = none, 1 = the day itself)", SCHEMA["SpecialDay"]["allowed_values"],
                         key="w_SpecialDay")

    st.write("")
    with section("pages", "📄", "Pages and time", "How much of the shop the visitor saw, and for how long (seconds)."):
        for kind, label, hint in (("ProductRelated", "Product", "the strongest form input"),
                                  ("Administrative", "Administrative", "account and login pages"),
                                  ("Informational", "Informational", "shipping, contact, about")):
            left, right = st.columns(2)
            left.number_input(f"{label} pages · {hint}", min_value=0.0, max_value=float(SCHEMA[kind]["max"]), step=1.0, key=f"w_{kind}")
            right.number_input(f"{label} time (seconds)", min_value=0.0, max_value=float(SCHEMA[f"{kind}_Duration"]["max"]),
                               step=10.0, key=f"w_{kind}_Duration")

    st.write("")
    with section("device", "💻", "Device and source", "The dataset only gives code numbers for these, not names."):
        cols = st.columns(4)
        for column, (field, label) in zip(cols, (("OperatingSystems", "Operating system"), ("Browser", "Browser"),
                                                 ("Region", "Region"), ("TrafficType", "Traffic source"))):
            column.selectbox(label, SCHEMA[field]["allowed_values"], key=f"w_{field}")

    st.write("")
    with section("analytics", "📈", "Shop analytics", "Calculated by the shop's analytics, not known to a shopper. "
                 "Turning this on switches to the stronger random forest.", optional=True):
        on = st.toggle("I have bounce rate, exit rate and page value", key="w_analytics")
        # Always drawn, disabled when off: Streamlit drops the values of widgets that are not drawn.
        a, b, c = st.columns(3)
        a.number_input("Bounce rate", min_value=0.0, max_value=float(SCHEMA["BounceRates"]["max"]), step=0.001, format="%.4f",
                       key="w_BounceRates", disabled=not on)
        b.number_input("Exit rate", min_value=0.0, max_value=float(SCHEMA["ExitRates"]["max"]), step=0.001, format="%.4f",
                       key="w_ExitRates", disabled=not on)
        c.number_input("Page value", min_value=0.0, max_value=float(SCHEMA["PageValues"]["max"]), step=0.5, key="w_PageValues",
                       disabled=not on)

    model = SUMMARY["full_model"] if state["w_analytics"] else SUMMARY["app_model"]
    st.markdown(f'<div class="ready"><div><b>Ready when you are.</b><small>Scored by {model["display_name"].lower()}, '
                f'trained on {SUMMARY["train_rows"]:,} real visits.</small></div></div>', unsafe_allow_html=True)
    if st.button("Calculate score  →", type="primary", key="calc", width="stretch"):
        state[VISIT] = form_values()
        state[ANALYTICS] = bool(state["w_analytics"])
        state["scored"] = True
        st.switch_page(RESULT)


# ------------------------------------------------------------------ result
def result_page() -> None:
    guard()
    state = st.session_state
    if not state.get("scored"):
        st.switch_page(SCORE)
    top_bar("result")
    state["page"] = "result"
    visit, use_analytics = state[VISIT], state[ANALYTICS]
    result = score_row(visit, use_analytics)
    card, probability, flagged = result["card"], result["probability"], result["flagged"]
    cutoff, test = card["threshold"], card["test"]
    scores = test_scores()
    column = "full" if use_analytics else "app"
    beaten = (scores[column] < probability).mean()

    badge = '<span class="badge yes">Likely purchase</span>' if flagged else '<span class="badge no">Unlikely purchase</span>'
    st.markdown(
        '<div class="eyebrow">STEP 2 OF 2 · YOUR RESULT</div><div class="h2">Your <span class="grad">buyer score.</span></div>'
        f'<div class="card verdict">{gauge_html(probability, cutoff, flagged)}<div class="text">{badge}'
        f'<div class="headline">{probability:.1%} chance this visit ends in a purchase</div>'
        f'<div class="hint">{card["display_name"]} flags a visit at {cutoff:.0%} or more (the white tick). '
        f'This visit is {abs(probability - cutoff) * 100:.1f} points {"above" if flagged else "below"} that line.</div>'
        f'<span class="rank">🏆 Higher than {beaten:.0%} of {len(scores):,} real test visits</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    # Where this visit sits among the test visits
    with chart_card("rank", "Where this visit sits among real visits",
                    f"Every test visit scored by the same model, split by what really happened. "
                    f"The pink line is this visit, the dashed line is the {cutoff:.0%} cutoff."):
        bins = pd.cut(scores[column], bins=[i / 25 for i in range(26)], include_lowest=True)
        hist = scores.assign(low=bins.map(lambda b: b.left).astype(float).clip(lower=0)).groupby(["low", "outcome"]).size()
        hist = hist.reset_index(name="visits")
        hist["outcome"] = pd.Categorical(hist["outcome"], ["Did not buy", "Bought"], ordered=True)
        hist = hist.sort_values(["low", "outcome"]).assign(outcome=lambda frame: frame["outcome"].astype(str))
        # Stack by hand (non-buyers at the bottom) and leave a small gap between bins.
        hist["top"] = hist.groupby("low")["visits"].cumsum()
        hist["bottom"] = hist["top"] - hist["visits"]
        hist["left"], hist["right"] = hist["low"] + 0.003, hist["low"] + 0.037
        bars = alt.Chart(hist).mark_rect(cornerRadius=2, opacity=.92).encode(
            x=alt.X("left:Q", title="Chance of purchase", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%", values=[i / 10 for i in range(11)])),
            x2="right:Q",
            y=alt.Y("bottom:Q", title="Test visits"),
            y2="top:Q",
            color=alt.Color("outcome:N", scale=alt.Scale(domain=["Did not buy", "Bought"], range=["#5B5B66", GREEN]), title=None),
            tooltip=[alt.Tooltip("low:Q", title="From", format=".0%"), "outcome:N", alt.Tooltip("visits:Q", title="Visits")],
        )
        marks = pd.DataFrame({"x": [probability, cutoff], "kind": ["This visit", "Cutoff"]})
        visit_line = alt.Chart(marks[marks["kind"] == "This visit"]).mark_rule(color=PINK, strokeWidth=3).encode(x="x:Q")
        visit_text = alt.Chart(marks[marks["kind"] == "This visit"]).mark_text(
            color=PINK, fontWeight=700, fontSize=12, align="left" if probability < 0.8 else "right",
            dx=6 if probability < 0.8 else -6, y=12).encode(x="x:Q", text=alt.value(f"This visit · {probability:.0%}"))
        cut_line = alt.Chart(marks[marks["kind"] == "Cutoff"]).mark_rule(color="#ECECEC", strokeDash=[5, 4], strokeWidth=1.5).encode(x="x:Q")
        show_chart(bars + cut_line + visit_line + visit_text, 270)

    # Why this score
    columns = ALL_COLUMNS if use_analytics else [c for c in ALL_COLUMNS if c not in CALCULATED_COLUMNS]
    drivers, typical = explain(result, columns), typical_visit()
    with chart_card("why", "Why this score",
                    "Each bar puts back a typical visit's value for one answer and shows how far the chance moves. "
                    "Green pushed toward buying, red pushed away. The answers work together, so the bars do not add up to the score."):
        if drivers:
            frame = pd.DataFrame([
                {"answer": LABELS[name], "points": moved * 100,
                 "detail": f"this visit {show_value(name, visit[name])} · typical {show_value(name, typical[name])}"}
                for name, moved in drivers
            ])
            frame["direction"] = frame["points"].map(lambda value: "Toward buying" if value > 0 else "Away from buying")
            # Every value label sits right of its bar's far edge (or right of zero for red bars), so a label never
            # runs into the answer names on the left. Room is added on the right for the longest label.
            frame["label_at"] = frame["points"].clip(lower=0)
            low, high = min(frame["points"].min(), 0), max(frame["points"].max(), 0)
            span = (high - low) or 1
            domain = [low - 0.04 * span, high + 0.22 * span]
            order = list(frame["answer"])
            base = alt.Chart(frame).encode(y=alt.Y("answer:N", sort=order, title=None, axis=alt.Axis(labelLimit=150)))
            bars = base.mark_bar(cornerRadius=6, height=22).encode(
                x=alt.X("points:Q", title="Points of chance moved", scale=alt.Scale(domain=domain, nice=False)),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["Toward buying", "Away from buying"], range=[GREEN, CORAL]), legend=None),
                tooltip=["answer:N", "detail:N", alt.Tooltip("points:Q", title="Points", format="+.1f")],
            )
            zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#6B6B75").encode(x="x:Q")
            labels = base.mark_text(fontWeight=700, fontSize=12, dx=7, align="left").encode(
                x="label_at:Q", text=alt.Text("points:Q", format="+.1f"),
                color=alt.condition("datum.points >= 0", alt.value("#8BE8BC"), alt.value("#F7A38E")))
            show_chart(bars + zero + labels, 60 + 44 * len(frame))
        else:
            st.markdown('<div class="hint">Every answer matches a typical visit, so no single answer moves the score.</div>',
                        unsafe_allow_html=True)

    # Visits like this one
    left, right = st.columns(2)
    with left, chart_card("month", f"Visits in {visit['Month']}", "Share of real visits that bought, by month."):
        show_chart(rate_bars(buying_rate("Month", MONTHS), "Month", visit["Month"], "Month"), 220)
    with right, chart_card("vtype", f"{VISITOR_NAMES[visit['VisitorType']]} visitors", "Share of real visits that bought, by visitor type."):
        show_chart(rate_bars(buying_rate("VisitorType"), "VisitorType", visit["VisitorType"], "Visitor type", VISITOR_NAMES, BLUE), 220)

    # Both models side by side, only when the analytics values were given
    if use_analytics:
        other = score_row(visit, False)
        both = pd.DataFrame([
            {"model": f'{SUMMARY["app_model"]["display_name"]} (form only)', "chance": other["probability"], "cutoff": SUMMARY["app_model"]["threshold"]},
            {"model": f'{SUMMARY["full_model"]["display_name"]} (with analytics)', "chance": probability, "cutoff": cutoff},
        ])
        with chart_card("both", "What each model thinks", "The analytics values usually sharpen the score in one direction. Ticks are each model's cutoff."):
            base = alt.Chart(both).encode(y=alt.Y("model:N", title=None, axis=alt.Axis(labelLimit=260)))
            track = base.mark_bar(color="#2F2F35", cornerRadius=8, height=26).encode(x=alt.X("one:Q", scale=alt.Scale(domain=[0, 1]),
                                                                                      axis=alt.Axis(format="%"), title="Chance of purchase")).transform_calculate(one="1")
            fill = base.mark_bar(cornerRadius=8, height=26).encode(x="chance:Q", color=alt.Color("model:N", scale=alt.Scale(range=[PINK, BLUE]), legend=None))
            tick = base.mark_tick(color="#ECECEC", thickness=2, size=34).encode(x="cutoff:Q")
            text = base.mark_text(align="left", dx=8, fontWeight=700, color="#ECECEC").encode(x="chance:Q", text=alt.Text("chance:Q", format=".0%"))
            show_chart(track + fill + tick + text, 150)

    st.markdown(
        '<div class="card" style="animation-delay:.2s"><div class="title">How far to trust it</div>'
        f'<div class="hint">Measured on {SUMMARY["test_rows"]:,} test visits the model never saw while training.</div>'
        f'<div class="stats"><div class="stat"><b class="num" style="--n:{test["precision"] * 100:.0f}" data-pre="" '
        f'data-suf=" in 100"></b>visits it flagged really bought</div>'
        f'<div class="stat" style="animation-delay:.1s"><b class="num" style="--n:{test["recall"] * 100:.0f}" data-pre="" '
        f'data-suf=" in 100"></b>real buyers it caught</div>'
        # shortcut: the counter shows "0." + two digits, so an AUC of exactly 1.0 would read 0.100; fine for 0.77 and 0.93.
        f'<div class="stat" style="animation-delay:.2s"><b class="num two" style="--n:{test["roc_auc"] * 100:.0f}" '
        f'data-pre="0." data-suf=""></b>ROC AUC: 1.0 is perfect, 0.5 is guessing</div>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    shown = [c for c in ALL_COLUMNS if use_analytics or c not in CALCULATED_COLUMNS]
    chips = "".join(f"<span><em>{LABELS[c]}</em>{html.escape(show_value(c, visit[c]))}</span>" for c in shown)
    st.markdown(f'<div class="card"><div class="title">The visit you scored</div><div class="recap">{chips}</div></div>',
                unsafe_allow_html=True)

    edit, again, home = st.columns(3)
    if edit.button("✏️  Edit this visit", key="r_edit", type="primary", width="stretch"):
        st.switch_page(SCORE)
    if again.button("🔁  Try another shopper", key="r_again", width="stretch"):
        st.switch_page(SCORE)
    if home.button("🏠  Back to home", key="r_home", width="stretch"):
        st.switch_page(HOME)


# Real pages, so the browser's Back button moves between them. The front page signs the visitor out.
FRONT = st.Page(front_page, title="Sign in", default=True)
HOME = st.Page(home_page, title="Home", url_path="home")
SCORE = st.Page(score_page, title="Calculate score", url_path="score")
RESULT = st.Page(result_page, title="Your score", url_path="result")
st.navigation([FRONT, HOME, SCORE, RESULT], position="hidden").run()
