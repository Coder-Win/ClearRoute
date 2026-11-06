"""
CLEAR-ROUTE Phase 1 - Streamlit demo page (for the review video).

Run from the repo root (C:\\Programming\\clear-route or ~/ClearRoute) on branch
phase1-duration-prediction:

    pip install streamlit
    streamlit run app_phase1_demo.py

Data it uses (same files as demo_phase1_incident.py):
  data/processed/fused_multimodal_table.parquet   <- written by phase1_stage3_alignment_and_fusion.py
  reports/phase1/final_gated_predictions_85k.csv  <- written by moe_residual_gated_with_aft.py
  schemas/semantic_schema.json                    <- the repo's LLM extraction schema
  demo_output/tags_<ID>.json                      <- cached LLM tags (written on first run)

NOTE (honest labelling): the repo does not save trained models, so the forecast
shown is the stored held-out TEST prediction written by the Stage 4 run, not
live inference. The survival curve is derived from the predicted quantiles.
"""
import json
import math
import time
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

FUSED = Path("data/processed/fused_multimodal_table.parquet")
PREDS = Path("reports/phase1/final_gated_predictions_85k.csv")
SCHEMA = Path("schemas/semantic_schema.json")
OUT_DIR = Path("demo_output")
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"

RICH_KEYWORDS = ("vehicle", "car", "truck", "lane", "block", "injur", "crash",
                 "collision", "accident", "debris", "shoulder", "stall", "hit")
MEASURE_HINTS = ("lat", "lng", "temperature", "visibility", "wind", "humidity",
                 "pressure", "precip", "distance")
GOOD_WIDTH_LIMIT = 150.0  # "narrower" Q10-Q90 band for the good-example filter

TAG_FIELDS = (
    "incident_type", "heavy_vehicle", "rollover", "spill", "fire", "debris",
    "injury", "lanes_blocked", "full_road_blockage", "ramp_involvement",
    "disabled_vehicle", "hazardous_material", "specialized_recovery_required",
    "emergency_response_mentioned", "uncertainty_language",
)

# ---------------------------------------------------------------- tag helpers


def _tag_scalar(value):
    while isinstance(value, dict):
        if "value" not in value:
            return "unknown"
        value = value["value"]
    if value is None:
        return "unknown"
    if isinstance(value, (str, int, float, bool)):
        return value
    return "unknown"


def normalize_tags(payload):
    if not isinstance(payload, dict):
        payload = {}
    return {field: _tag_scalar(payload.get(field, "unknown")) for field in TAG_FIELDS}


def tag_is_absent(value):
    return value is None or (isinstance(value, str) and value.strip().lower() in
                             ("false", "unknown", "absent", "not_reported", "")) or value is False


def llm_tags(description, model=OLLAMA_MODEL):
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    prompt = (
        "Extract the operational features according to the JSON schema below.\n"
        'Return one flat JSON object mapping each field name directly to its value. Do not return descriptions, allowed_values, or nested objects.\n'
        'Use ONLY the allowed values for each field ("true", "false", or "unknown" for booleans).\n'
        f"Schema: {json.dumps(schema['fields'])}\n"
        f'Description: "{description}"'
    )
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": "You are a data extractor. You must output strict, valid JSON only."},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    return normalize_tags(json.loads(out["message"]["content"])), time.time() - t0


def get_tags(incident_id, description):
    """Return (tags, source_note). Cache-first; falls back to live Ollama."""
    cache = OUT_DIR / f"tags_{incident_id}.json"
    if cache.exists():
        tags = normalize_tags(json.loads(cache.read_text(encoding="utf-8")))
        return tags, "cached"
    try:
        tags, secs = llm_tags(description)
        OUT_DIR.mkdir(exist_ok=True)
        cache.write_text(json.dumps(tags, indent=2), encoding="utf-8")
        return tags, f"live ({secs:.1f}s, local Ollama)"
    except Exception as e:
        return None, f"unavailable: {e}"


# ---------------------------------------------------------------- data


@st.cache_data(show_spinner=False)
def load_data():
    preds = pd.read_csv(PREDS)
    preds["ID"] = preds["ID"].astype(str)
    fused = pd.read_parquet(FUSED)
    fused["ID"] = fused["ID"].astype(str)
    df = preds.merge(
        fused[["ID", "Description"] + [c for c in fused.columns if c.startswith("struct_")]],
        on="ID", how="inner")
    return df


def survival_curve(q10, q50, q90):
    """Logistic-in-log-time curve through the predicted Q10/Q50/Q90 (same family as the AFT head)."""
    q10, q50, q90 = [max(float(x), 1.0) for x in (q10, q50, q90)]
    q50 = min(max(q50, q10 * 1.001), q90 / 1.001)
    mu = math.log(q50)
    s = (math.log(q90) - math.log(q10)) / (2 * math.log(9.0))
    t = np.linspace(1, max(q90 * 1.6, 180), 400)
    S = 1.0 / (1.0 + np.exp((np.log(t) - mu) / s))
    return t, S


def printable_struct(name, value):
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not fv.is_integer() and not any(h in name.lower() for h in MEASURE_HINTS):
        return None
    return str(int(fv)) if fv.is_integer() else f"{fv:.4f}".rstrip("0").rstrip(".")


def struct_rows(row, limit=8):
    out = []
    keys = ("hour", "day", "rush", "weekend", "Lat", "Lng", "Temperature",
            "Visibility", "Weather", "Junction", "Crossing", "Traffic_Signal")
    for key in keys:
        for c in row.index:
            if c.startswith("struct_") and key.lower() in c.lower():
                nice = printable_struct(c[7:], row[c])
                if nice is not None:
                    out.append((c[7:], nice))
                break
        if len(out) >= limit:
            break
    return out


def base_pool(df):
    d = df[(df["censor_flag"] == 0) & df["Description"].notna()].copy()
    d["err"] = (d["pred_soft_moe_aft"] - d["actual_duration"]).abs()
    d["dlen"] = d["Description"].astype(str).str.len()
    d = d[(d["pred_q10"] < d["pred_q50"]) & (d["pred_q50"] < d["pred_q90"])]
    d = d[(d["actual_duration"] >= d["pred_q10"]) & (d["actual_duration"] <= d["pred_q90"])]
    return d


def test_medae(df):
    valid = df[df["censor_flag"] == 0]
    return float((valid["pred_soft_moe_aft"] - valid["actual_duration"]).abs().median())


def pick_good_example(df):
    d = base_pool(df)
    medae = test_medae(df)
    d = d[d["actual_duration"] >= 20]
    desc_low = d["Description"].astype(str).str.lower()
    rich = d[(d["dlen"] >= 100) & desc_low.apply(lambda s: any(k in s for k in RICH_KEYWORDS))]
    if rich.empty:
        rich = d[d["dlen"] >= 60]
    pool = rich if not rich.empty else d
    good = pool[(pool["pred_q90"] - pool["pred_q10"] < GOOD_WIDTH_LIMIT) & (pool["err"] < medae)]
    if good.empty:
        good = pool[pool["err"] < medae]
    if good.empty:
        good = pool
    # narrowest band first, then smallest error
    good = good.assign(width=good["pred_q90"] - good["pred_q10"])
    return good.sort_values(["width", "err"]).iloc[0]


def pick_weak_example(df):
    d = base_pool(df)
    return d.sort_values("gate_q_text_len").iloc[0]


# ---------------------------------------------------------------- page

st.set_page_config(page_title="CLEAR-ROUTE Phase 1 demo", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; max-width: 1500px;}
      h1 {font-size: 1.5rem; margin-bottom: 0;}
      .cr-sub {color: #6b7280; font-size: 0.9rem; margin-bottom: 0.8rem;}
      .cr-step {font-size: 1.05rem; font-weight: 650; color: #1f3b57;
                border-left: 4px solid #4a7fb5; padding-left: 0.55rem;
                margin-top: 1.1rem; margin-bottom: 0.5rem;}
      .cr-report {background: #f6f8fa; border: 1px solid #e3e8ee; border-radius: 8px;
                  padding: 0.8rem 1rem; font-size: 1.02rem; color: #24303c;}
      .cr-note {color: #6b7280; font-size: 0.82rem;}
      .cr-badge {display: inline-block; background: #eef4fa; color: #2f5b82;
                 border: 1px solid #cfdfee; border-radius: 10px;
                 padding: 1px 10px; font-size: 0.78rem; margin-left: 8px;}
      [data-testid="stMetricValue"] {font-size: 1.35rem;}
      [data-testid="stAppDeployButton"] {display: none;}
      header[data-testid="stHeader"] {background: transparent;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("CLEAR-ROUTE | Phase 1 demo")
st.markdown(
    '<p class="cr-sub">Traffic incident duration prediction: report &rarr; LLM tags '
    '&rarr; features + quality gate &rarr; gated fusion model &rarr; duration forecast</p>',
    unsafe_allow_html=True,
)

missing = [str(p) for p in (FUSED, PREDS, SCHEMA) if not p.exists()]
if missing:
    st.error("Missing files: " + ", ".join(missing) +
             ". Run from the repo root, and run Stage 3 + Stage 4 first.")
    st.stop()

df = load_data()
medae = test_medae(df)

# ---- controls -------------------------------------------------------
pool = base_pool(df)
id_options = pool["ID"].tolist()


def _pick_good():
    st.session_state["picker"] = str(pick_good_example(df)["ID"])
    st.session_state["auto_id"] = st.session_state["picker"]
    st.session_state["auto_kind"] = "good"


if "picker" not in st.session_state:
    _pick_good()

ctl1, ctl2, ctl3 = st.columns([2.2, 1.4, 1.4])
with ctl1:
    chosen_id = st.selectbox("Incident (held-out test set)", id_options, key="picker")
with ctl2:
    st.write("")
    st.button("Pick a good example", on_click=_pick_good,
              help="Rich description, narrow uncertainty band, actual inside the band, error under the test-set median")
with ctl3:
    weak = st.toggle("Weak-text example",
                     help="Switch to an incident with very short/thin report text")

if weak:
    row = pick_weak_example(df)
    auto_kind = "weak"
else:
    row = pool[pool["ID"] == str(chosen_id)].iloc[0]
    auto_kind = st.session_state.get("auto_kind", "manual") if str(chosen_id) == st.session_state.get("auto_id") else "manual"

desc = str(row["Description"])
badge = ""
if auto_kind == "good":
    badge = '<span class="cr-badge">selected example: narrow band, error under test median</span>'
elif auto_kind == "weak":
    badge = '<span class="cr-badge">weak-text example</span>'

# ---- Step 1: report --------------------------------------------------
st.markdown(f'<div class="cr-step">1 &nbsp;Input: the initial incident report (held-out test set){badge}</div>',
            unsafe_allow_html=True)
st.markdown(f'<div class="cr-report">&ldquo;{desc}&rdquo;</div>', unsafe_allow_html=True)
st.markdown(f'<p class="cr-note">Incident ID {row["ID"]} &middot; only information available at report time is used.</p>',
            unsafe_allow_html=True)
srows = struct_rows(row)
if srows:
    cols = st.columns(min(len(srows), 4))
    for i, (name, val) in enumerate(srows):
        cols[i % len(cols)].markdown(f"**{name}**  \n{val}")

# ---- Step 2: LLM tags ------------------------------------------------
st.markdown('<div class="cr-step">2 &nbsp;LLM semantic tags (local llama3.2 via Ollama, zero-shot)</div>',
            unsafe_allow_html=True)
tags, src = get_tags(row["ID"], desc)
if tags is None:
    st.warning("LLM tags unavailable (Ollama not reachable and no cached tags for this incident). "
               "Start Ollama and rerun once to cache: ollama serve")
else:
    st.caption(f"Tags source: {src} · fully local, zero-shot")
    shown = {k: v for k, v in tags.items() if not tag_is_absent(v)}
    if shown:
        tbl = pd.DataFrame({"field": list(shown.keys()), "value": [str(v) for v in shown.values()]})
        st.table(tbl)
    else:
        st.info("All 15 fields came back false/unknown for this report.")
    with st.expander("Show all 15 fields"):
        full = pd.DataFrame({"field": list(tags.keys()), "value": [str(v) for v in tags.values()]})
        st.dataframe(full, hide_index=True, use_container_width=False)

# ---- Step 3: gate signals --------------------------------------------
st.markdown('<div class="cr-step">3 &nbsp;Quality signals used by the gate</div>', unsafe_allow_html=True)
g1, g2, g3 = st.columns(3)
g1.metric("Tabular completeness", f"{row['gate_q_tabular']:.2f}")
g2.metric("Text length (normalised)", f"{row['gate_q_text_len']:.2f}")
if row["gate_q_semantic_density"] <= 1.0:
    g3.metric("Semantic density", f"{row['gate_q_semantic_density']:.2f}")
st.caption("The gate uses these signals to weight the structure / text / LLM-tag experts per incident.")

# ---- Step 4: forecast -------------------------------------------------
st.markdown('<div class="cr-step">4 &nbsp;Prediction: gated fusion duration model</div>', unsafe_allow_html=True)
pt = float(row["pred_soft_moe_aft"])
q10, q50, q90 = float(row["pred_q10"]), float(row["pred_q50"]), float(row["pred_q90"])
act = float(row["actual_duration"])
t, S = survival_curve(q10, q50, q90)
p_active = float(np.interp(pt, t, S))

f1, f2, f3, f4 = st.columns(4)
f1.metric("Point forecast", f"{pt:.0f} min")
f2.metric("80% uncertainty range", f"{q10:.0f} - {q90:.0f} min")
f3.metric("Median (Q50)", f"{q50:.0f} min")
f4.metric(f"P(still active after {pt:.0f} min)", f"{p_active:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
a = ax[0]
a.barh(1, q90 - q10, left=q10, height=0.35, color="#cfe3f7", label="Q10-Q90 uncertainty range")
a.plot([pt], [1], "D", color="#1f77b4", ms=10, label=f"Point forecast {pt:.0f} min")
a.axvline(act, color="#c0504d", lw=2.2, label=f"Actual {act:.0f} min")
a.set_yticks([])
a.set_xlabel("Incident duration (min)", fontsize=9)
a.set_title(f"Forecast vs actual | {row['ID']}", fontsize=10)
a.set_xlim(0, max(q90 * 1.1, act * 1.1))
a.legend(loc="upper right", fontsize=8)
a.tick_params(labelsize=8)
b = ax[1]
b.plot(t, S, color="#1f77b4", lw=2.2)
b.fill_between(t, 0, S, where=(t >= q10) & (t <= q90), alpha=0.12, color="#1f77b4")
b.axvline(act, color="#c0504d", lw=1.8, ls="--", label="Actual")
b.axhline(0.5, color="grey", lw=0.8, ls=":")
b.set_xlabel("Time since report t (min)", fontsize=9)
b.set_ylabel("S(t) = P(still active)", fontsize=9)
b.set_title("Survival curve S(t)", fontsize=10)
b.set_ylim(0, 1.02)
b.legend(fontsize=8)
b.tick_params(labelsize=8)
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)
st.caption("Forecast shown is the stored held-out test prediction from the Stage 4 run "
           "(the repo keeps no live model). Survival curve is derived from the predicted Q10/Q50/Q90.")

# ---- Step 5: check ----------------------------------------------------
st.markdown('<div class="cr-step">5 &nbsp;Check against the recorded outcome</div>', unsafe_allow_html=True)
inside = q10 <= act <= q90
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Actual duration", f"{act:.0f} min")
c2.metric("Point forecast", f"{pt:.0f} min")
c3.metric("Error", f"{abs(pt - act):.0f} min")
c4.metric("Inside Q10-Q90 band", "yes" if inside else "no")
c5.metric("Test-set median abs. error", f"{medae:.1f} min")
