"""Score one shopper visit in the browser.

From the repo root:

    py -3 -m streamlit run website/app.py
"""

import html
import json
import math
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


def _number(column: str, fallback: float) -> float:
    value = st.session_state.get(column, fallback)
    return float(value)


def _text(column: str, fallback: str) -> str:
    return str(st.session_state.get(column, fallback))


def apply_example(name: str) -> None:
    """Copy a saved example into the form widgets."""
    example = EXAMPLES[name]
    for column in ALL_COLUMNS:
        st.session_state[column] = example[column]
    st.session_state["use_analytics"] = False


def blank_state() -> None:
    if "Month" in st.session_state:
        return
    apply_example("likely_non_buyer")


def build_row() -> pd.DataFrame:
    row = {}
    for column, info in SCHEMA.items():
        if info["type"] == "category":
            row[column] = _text(column, info["allowed_values"][0])
        elif column == "Weekend":
            row[column] = int(_number(column, 0))
        else:
            row[column] = float(_number(column, info.get("median", 0.0)))
    return pd.DataFrame([row], columns=ALL_COLUMNS)


def score_row(use_analytics: bool) -> dict:
    frame = build_row()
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
.sticker { position: absolute; display: flex; flex-direction: column; padding: .75rem 1rem; min-width: 150px; color: #1C1C1E;
  background: #FAFAFA; border: 4px solid #fff; border-radius: 16px; box-shadow: 0 18px 40px rgba(0, 0, 0, .35);
  transform: rotate(var(--rot)); animation: bob 6s ease-in-out infinite, fade .6s ease-out backwards; }
.sticker span { font-size: 1.7rem; line-height: 1.2; }
.sticker b { font-size: 1.45rem; font-weight: 800; letter-spacing: -.02em; }
.sticker small { color: #52525B; font-size: .8rem; }
.s1 { --rot: -6deg; top: 3%; right: 1%; animation-delay: 0s, .3s; }
.s2 { --rot: 4deg; top: 44%; left: 4%; animation-delay: 1.2s, .45s; }
.s3 { --rot: -3deg; bottom: 0; right: 9%; animation-delay: 2.4s, .6s; }
.pin { position: absolute; display: inline-flex; align-items: center; gap: .4rem; padding: .35rem .8rem; border-radius: 999px;
  font-size: .85rem; font-weight: 600; box-shadow: 0 8px 20px rgba(0, 0, 0, .3); animation: pop .5s cubic-bezier(.2, 1.6, .4, 1) backwards; }
.pin i { width: 8px; height: 8px; border-radius: 50%; background: var(--coral); }
.p1 { top: 30%; right: 36%; background: #111113; color: #fff; animation-delay: .8s; }
.p2 { bottom: 5%; left: 6%; background: var(--green); color: #0E2A1E; animation-delay: 1s; }
.p3 { top: 62%; right: -2%; background: #fff; color: #1C1C1E; animation-delay: 1.2s; }
.spinner { position: absolute; top: 4%; left: 12%; width: 118px; height: 118px; border-radius: 50%; background: var(--yellow);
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
div.stButton > button { border-radius: 999px; border: 1px solid var(--line); background: rgba(255, 255, 255, .04);
  transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease; }
div.stButton > button:hover { transform: translateY(-2px); border-color: var(--pink); box-shadow: 0 8px 22px rgba(237, 180, 240, .15); }
div.stButton > button[data-testid="stBaseButton-primary"] { background: var(--pink); color: #1C1C1E; border: none; font-weight: 700;
  padding: .55rem 1.6rem; animation: pulse 2.4s ease-in-out infinite; }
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
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .7rem; }
.stat { background: rgba(255, 255, 255, .04); border: 1px solid var(--line); border-radius: 16px; padding: .85rem 1rem;
  color: #D4D4D8; animation: rise .5s ease-out backwards; }
.stat b { display: block; font-size: 1.6rem; font-weight: 800; letter-spacing: -.02em; color: var(--pink); }
.num { counter-reset: n var(--n); animation: tally 1.3s ease-out backwards; }
.num::after { content: attr(data-pre) counter(n) attr(data-suf); }
.num.two::after { content: attr(data-pre) counter(n, decimal-leading-zero) attr(data-suf); }

/* Test-set report */
.models { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: .8rem; margin: .4rem 0 1.1rem; }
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

@media (max-width: 760px) {
  .hero { grid-template-columns: 1fr; min-height: 0; }
  .art { height: 340px; }
  .sticker, .spinner { scale: .78; }
  .p1 { display: none; }
  .auth { padding-top: .5rem; }
  .slice { grid-template-columns: 110px 1fr; }
  .slice small { grid-column: 2; }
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
blank_state()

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
    so pressing Back from the predict page means logging in again."""
    st.session_state.pop("user", None)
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
            if st.form_submit_button("Sign in", type="primary", use_container_width=True):
                name = sign_in(USERS_PATH, username, password)
                if name:
                    st.session_state["user"] = name
                    st.switch_page(PREDICT)
                st.error("Wrong username or password.")
        with new_user, st.form("sign_up"):
            username = st.text_input("Username", key="up_user", autocomplete="username",
                                     help="3 to 30 letters, numbers, dots, or underscores.")
            password = st.text_input("Password", type="password", key="up_password", autocomplete="new-password",
                                     help="At least 8 characters.")
            confirm = st.text_input("Confirm password", type="password", key="up_confirm", autocomplete="new-password")
            if st.form_submit_button("Create account", type="primary", use_container_width=True):
                error = sign_up(USERS_PATH, username, password, confirm)
                if error:
                    st.error(error)
                else:
                    st.session_state["user"] = username.strip()
                    st.switch_page(PREDICT)
        if st.button("Continue as guest", use_container_width=True):
            st.session_state["user"] = None  # None marks a guest
            st.switch_page(PREDICT)


def predict_page() -> None:
    if "user" not in st.session_state:  # opened directly, refreshed, or signed out
        st.switch_page(FRONT)
    user = st.session_state["user"]
    who, leave = st.columns([5, 1])
    label = "Browsing as a <b>guest</b>" if user is None else f"Signed in as <b>{html.escape(user)}</b>"
    who.markdown(f'<span class="who"><i></i>{label}</span>', unsafe_allow_html=True)
    if leave.button("Sign in" if user is None else "Sign out", use_container_width=True):
        st.switch_page(FRONT)  # the front page signs the visitor out

    TICKER = ["Product time", "Month", "Product pages", "Visitor type", "Traffic type", "Page value",
              "Bounce rate", "Exit rate", "Special day", "Weekend", "Administrative pages"]
    DOTS = ["#F2765A", "#F2C14E", "#8EA2F0", "#5CD49A", "#EDB4F0"]
    ticker = "".join(f'<span>{word}</span><i style="background:{DOTS[i % len(DOTS)]}"></i>' for i, word in enumerate(TICKER))
    st.markdown(
        '<div class="progress" aria-hidden="true"></div>'
        '<div class="hero"><div>'
        f'<span class="tag"><i></i>UCI Online Shoppers · {SUMMARY["train_rows"] + SUMMARY["test_rows"]:,} real visits</span>'
        '<div class="h1">Will this visit end in a <span class="grad">purchase?</span></div>'
        '<div class="lead">Describe one visit to an online shop. A model trained on a year of real sessions '
        "estimates the chance it ends in a purchase, and shows which answers moved it.</div></div>"
        '<div class="art" aria-hidden="true"><div class="blob"></div>'
        '<div class="spinner"><svg viewBox="0 0 100 100"><defs><path id="ring" d="M50,50 m-37,0 a37,37 0 1,1 74,0 a37,37 0 1,1 -74,0"/></defs>'
        '<text><textPath href="#ring" textLength="228" lengthAdjust="spacing">SCORE A VISIT • SEE WHY •</textPath></text></svg>'
        '<div class="core">🛒</div></div>'
        f'<div class="sticker s1"><span>🛍️</span><b>{SUMMARY["positive_rate_train"]:.1%}</b><small>of visits end in a purchase</small></div>'
        f'<div class="sticker s2"><span>🎯</span><b>F1 {SUMMARY["full_model"]["test"]["f1"]:.2f}</b><small>best model on new visits</small></div>'
        # Phase 1 EDA: November holds 39.8% of all buyers.
        '<div class="sticker s3"><span>🗓️</span><b>November</b><small>holds 40% of all buyers</small></div>'
        '<span class="pin p1">5 models</span><span class="pin p2">2 feature sets</span><span class="pin p3"><i></i>Live</span>'
        "</div></div>"
        f'<div class="marquee" aria-hidden="true"><div class="run">{ticker}{ticker}</div></div>'
        '<div class="statement">Tell the model about <span class="hl">one visit</span>, it estimates '
        '<span class="hl">the chance of a purchase</span>, then shows <span class="hl">which answers</span> moved it.</div>'
        '<div class="eyebrow">THE VISIT</div><div class="h2">Describe the <span class="grad">visit.</span></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    if left.button("Example: typical non-buyer", use_container_width=True):
        apply_example("likely_non_buyer")
        st.rerun()
    if right.button("Example: typical buyer", use_container_width=True):
        apply_example("likely_buyer")
        st.rerun()

    form_left, form_right = st.columns(2)

    with form_left:
        st.selectbox("Month", SCHEMA["Month"]["allowed_values"], key="Month")
        st.selectbox("Visitor type", SCHEMA["VisitorType"]["allowed_values"], key="VisitorType")
        st.selectbox("Weekend", [0, 1], format_func=lambda value: "Weekend" if value == 1 else "Weekday", key="Weekend")
        st.selectbox("Special day score", SCHEMA["SpecialDay"]["allowed_values"], key="SpecialDay")
        st.number_input("Administrative pages", min_value=0.0, max_value=float(SCHEMA["Administrative"]["max"]), step=1.0, key="Administrative")
        st.number_input("Administrative time (seconds)", min_value=0.0, max_value=float(SCHEMA["Administrative_Duration"]["max"]), step=1.0, key="Administrative_Duration")
        st.number_input("Informational pages", min_value=0.0, max_value=float(SCHEMA["Informational"]["max"]), step=1.0, key="Informational")
        st.number_input("Informational time (seconds)", min_value=0.0, max_value=float(SCHEMA["Informational_Duration"]["max"]), step=1.0, key="Informational_Duration")

    with form_right:
        st.number_input("Product pages", min_value=0.0, max_value=float(SCHEMA["ProductRelated"]["max"]), step=1.0, key="ProductRelated")
        st.number_input("Product time (seconds)", min_value=0.0, max_value=float(SCHEMA["ProductRelated_Duration"]["max"]), step=1.0, key="ProductRelated_Duration")
        st.selectbox("Operating system code", SCHEMA["OperatingSystems"]["allowed_values"], key="OperatingSystems")
        st.selectbox("Browser code", SCHEMA["Browser"]["allowed_values"], key="Browser")
        st.selectbox("Region code", SCHEMA["Region"]["allowed_values"], key="Region")
        st.selectbox("Traffic type code", SCHEMA["TrafficType"]["allowed_values"], key="TrafficType")

    use_analytics = st.checkbox(
        "I have bounce rate, exit rate, and page value from the shop's analytics",
        key="use_analytics",
    )
    st.caption("These three numbers are calculated from the visit. They are optional. Turning them on uses the second model.")
    # Always drawn, greyed out when off: Streamlit drops the values of widgets that are not drawn,
    # which made an example's analytics values revert to the previous visit's.
    analytics_left, analytics_mid, analytics_right = st.columns(3)
    analytics_left.number_input("Bounce rate", min_value=0.0, max_value=float(SCHEMA["BounceRates"]["max"]), step=0.001, format="%.4f", key="BounceRates", disabled=not use_analytics)
    analytics_mid.number_input("Exit rate", min_value=0.0, max_value=float(SCHEMA["ExitRates"]["max"]), step=0.001, format="%.4f", key="ExitRates", disabled=not use_analytics)
    analytics_right.number_input("Page value", min_value=0.0, max_value=float(SCHEMA["PageValues"]["max"]), step=0.1, key="PageValues", disabled=not use_analytics)

    if st.button("Score this visit", type="primary"):
        result = score_row(use_analytics)
        card, probability, flagged = result["card"], result["probability"], result["flagged"]
        cutoff, test = card["threshold"], card["test"]
        badge = '<span class="badge yes">Likely purchase</span>' if flagged else '<span class="badge no">Unlikely purchase</span>'
        st.markdown(
            '<div class="eyebrow">THE RESULT</div>'
            f'<div class="card verdict">{gauge_html(probability, cutoff, flagged)}<div class="text">{badge}'
            f'<div class="headline">{probability:.1%} chance this visit ends in a purchase</div>'
            f'<div class="hint">{card["display_name"]} flags a visit at {cutoff:.0%} or more (the white tick). '
            f'This visit is {abs(probability - cutoff) * 100:.1f} points {"above" if flagged else "below"} that line.</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

        columns = ALL_COLUMNS if use_analytics else [column for column in ALL_COLUMNS if column not in CALCULATED_COLUMNS]
        drivers, typical = explain(result, columns), typical_visit()
        top = max((abs(moved) for _, moved in drivers), default=0) or 1
        rows = "".join(
            f'<div class="driver" style="animation-delay:{0.15 + 0.1 * i:.2f}s"><div><b>{LABELS[column]}</b>'
            f'<small>this visit {show_value(column, result["frame"].at[0, column])} · typical {show_value(column, typical[column])}</small></div>'
            f'<div class="track"><div class="bar {"up" if moved > 0 else "down"}" '
            f'style="width:{abs(moved) / top * 100:.0f}%;animation-delay:{0.25 + 0.1 * i:.2f}s"></div></div>'
            f'<div class="delta {"up" if moved > 0 else "down"}">{moved * 100:+.1f} pts</div></div>'
            for i, (column, moved) in enumerate(drivers)
        ) or '<div class="hint">Every answer matches a typical visit, so no single answer moves the score.</div>'
        st.markdown(
            '<div class="card" style="animation-delay:.1s"><div class="title">Why this score</div>'
            "<div class=\"hint\">Each row puts back a typical visit's value for one answer and shows how far the chance moves. "
            "Green pushed this visit toward buying, red pushed it away. The model weighs all answers together, "
            f"so the rows do not add up to the score.</div>{rows}</div>",
            unsafe_allow_html=True,
        )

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

    st.markdown(
        '<div class="eyebrow">THE EVIDENCE</div><div class="h2">How the models did on <span class="grad">new visits.</span></div>',
        unsafe_allow_html=True,
    )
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


# Two real pages, so the browser's Back button returns to the front page (which signs the visitor out).
FRONT = st.Page(front_page, title="Sign in", default=True)
PREDICT = st.Page(predict_page, title="Predict", url_path="predict")
st.navigation([FRONT, PREDICT], position="hidden").run()
