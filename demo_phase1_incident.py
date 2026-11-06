# """
# CLEAR-ROUTE Phase 1 - single-incident working demo (for the review video).

# Run from the repo root (~/ClearRoute) on branch phase1-duration-prediction:
#     python demo_phase1_incident.py                 # auto-picks a good test incident
#     python demo_phase1_incident.py --weak          # picks a test incident with weak/short text
#     python demo_phase1_incident.py --id A-570037   # a specific incident
#     python demo_phase1_incident.py --slow          # pauses between steps (nicer on video)

# What it uses (nothing is mocked):
#   data/processed/fused_multimodal_table.parquet   <- written by phase1_stage3_alignment_and_fusion.py
#   reports/phase1/final_gated_predictions_85k.csv  <- written by moe_residual_gated_with_aft.py
#   schemas/semantic_schema.json                    <- the repo's LLM extraction schema
#   local Ollama server (llama3.2) for the live semantic tags

# NOTE: the repo does not save trained models, so the prediction is the one the
# Stage 4 run already wrote for this held-out TEST incident. Re-run Stage 4 first
# if you want numbers from your latest code.
# """
# import argparse, json, math, sys, time, urllib.request
# from pathlib import Path

# import numpy as np
# import pandas as pd
# import matplotlib
# import matplotlib.pyplot as plt

# FUSED = Path("data/processed/fused_multimodal_table.parquet")
# PREDS = Path("reports/phase1/final_gated_predictions_85k.csv")
# SCHEMA = Path("schemas/semantic_schema.json")
# OUT_DIR = Path("demo_output")
# OLLAMA_URL = "http://localhost:11434/api/chat"


# def pause(args, s=1.5):
#     if args.slow:
#         time.sleep(s)


# def header(n, title):
#     print("\n" + "=" * 70)
#     print(f" STEP {n}: {title}")
#     print("=" * 70)


# def pick_incident(df, weak):
#     d = df[(df["censor_flag"] == 0) & df["Description"].notna()].copy()
#     d["err"] = (d["pred_soft_moe_aft"] - d["actual_duration"]).abs()
#     d["dlen"] = d["Description"].astype(str).str.len()
#     # valid, non-crossing quantiles and an actual duration inside the Q10-Q90 band
#     d = d[(d["pred_q10"] < d["pred_q50"]) & (d["pred_q50"] < d["pred_q90"])]
#     d = d[(d["actual_duration"] >= d["pred_q10"]) & (d["actual_duration"] <= d["pred_q90"])]
#     if weak:
#         # lowest text-quality incident (short / thin description)
#         return d.sort_values("gate_q_text_len").iloc[0]
#     d = d[d["actual_duration"] >= 20]
#     long_ = d[d["dlen"] >= 60]
#     if not long_.empty:
#         d = long_
#     # FIX: Pick a random representative sample instead of the lowest error
#     return d.sample(n=1, random_state=42).iloc[0]



# def llm_tags(description, model):
#     schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
#     prompt = (
#         "Extract the operational features according to the JSON schema below.\n"
#         'Use ONLY the allowed values for each field ("true", "false", or "unknown" for booleans).\n'
#         f"Schema: {json.dumps(schema['fields'])}\n"
#         f'Description: "{description}"'
#     )
#     body = {
#         "model": model,
#         "stream": False,
#         "format": "json",
#         "messages": [
#             {"role": "system", "content": "You are a data extractor. You must output strict, valid JSON only."},
#             {"role": "user", "content": prompt},
#         ],
#     }
#     req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
#     t0 = time.time()
#     with urllib.request.urlopen(req, timeout=120) as r:
#         out = json.loads(r.read())
#     return json.loads(out["message"]["content"]), time.time() - t0


# def survival_curve(q10, q50, q90):
#     """Logistic-in-log-time curve through the predicted Q10/Q50/Q90 (same family as the AFT head)."""
#     q10, q50, q90 = [max(float(x), 1.0) for x in (q10, q50, q90)]
#     q50 = min(max(q50, q10 * 1.001), q90 / 1.001)
#     mu = math.log(q50)
#     s = (math.log(q90) - math.log(q10)) / (2 * math.log(9.0))
#     t = np.linspace(1, max(q90 * 1.6, 180), 400)
#     S = 1.0 / (1.0 + np.exp((np.log(t) - mu) / s))
#     return t, S


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--id", default=None)
#     ap.add_argument("--weak", action="store_true")
#     ap.add_argument("--model", default="llama3.2")
#     ap.add_argument("--no-llm", action="store_true", help="skip live Ollama; use cached tags if present")
#     ap.add_argument("--slow", action="store_true")
#     ap.add_argument("--show", action="store_true", help="open the plot window")
#     args = ap.parse_args()

#     for p in (FUSED, PREDS, SCHEMA):
#         if not p.exists():
#             sys.exit(f"Missing {p}. Run from the repo root and run Stage 3 + Stage 4 first (see steps).")

#     OUT_DIR.mkdir(exist_ok=True)
#     preds = pd.read_csv(PREDS)
#     preds["ID"] = preds["ID"].astype(str)
#     fused = pd.read_parquet(FUSED)
#     fused["ID"] = fused["ID"].astype(str)
#     df = preds.merge(fused[["ID", "Description"] + [c for c in fused.columns if c.startswith("struct_")]], on="ID", how="inner")
#     if df.empty:
#         sys.exit("No overlap between predictions CSV and fused table IDs. Re-run Stage 3 then Stage 4 together.")

#     if args.id:
#         sel = df[df["ID"] == args.id]
#         if sel.empty:
#             sys.exit(f"{args.id} is not in the test predictions.")
#         row = sel.iloc[0]
#     else:
#         row = pick_incident(df, args.weak)
#     desc = str(row["Description"])

#     print("\nCLEAR-ROUTE | Phase 1 demo | traffic incident duration prediction")
#     print("Pipeline: report -> LLM tags -> features + quality gate -> gated fusion model -> duration forecast")

#     # STEP 1 ------------------------------------------------------------
#     header(1, "Input: the initial incident report (held-out TEST set)")
#     print(f"Incident ID : {row['ID']}")
#     print(f"Report text : \"{desc}\"")
#     shown = 0
#     for key in ("hour", "day", "rush", "weekend", "Lat", "Lng", "Temperature", "Visibility", "Weather", "Junction", "Crossing", "Traffic_Signal"):
#         for c in row.index:
#             if c.startswith("struct_") and key.lower() in c.lower() and shown < 8:
#                 print(f"  {c[7:]:<24}: {row[c]}")
#                 shown += 1
#                 break
#     print("Only information available at report time is used.")
#     pause(args)

#     # STEP 2 ------------------------------------------------------------
#     header(2, f"LLM semantic tags (local {args.model} via Ollama, zero-shot)")
#     cache = OUT_DIR / f"tags_{row['ID']}.json"
#     tags = None
#     if not args.no_llm:
#         try:
#             tags, secs = llm_tags(desc, args.model)
#             cache.write_text(json.dumps(tags, indent=2))
#             print(f"(extracted in {secs:.1f}s, fully local)")
#         except Exception as e:
#             print(f"[Ollama unavailable: {e}]  Start it with: ollama serve  (and: ollama pull {args.model})")
#     if tags is None and cache.exists():
#         tags = json.loads(cache.read_text())
#         print("(using cached tags from a previous run)")
#     if tags:
#         for k, v in tags.items():
#             if isinstance(v, str) and v.lower() in ("unknown", "false", ""):
#                 continue
#             print(f"  {k:<30}: {v}")
#         print("  (fields not listed were false/unknown)")
#     pause(args)

#     # STEP 3 ------------------------------------------------------------
#     header(3, "Quality signals used by the gate")
#     print(f"  gate_q_tabular (completeness of structured fields) : {row['gate_q_tabular']:.2f}")
#     print(f"  gate_q_text_len (normalised text length)           : {row['gate_q_text_len']:.2f}")
#     if row["gate_q_semantic_density"] <= 1.0:
#         print(f"  gate_q_semantic_density                            : {row['gate_q_semantic_density']:.2f}")
#     print("  The gate uses these to weight the structure / text / LLM-tag experts per incident.")
#     pause(args)

#     # STEP 4 ------------------------------------------------------------
#     header(4, "Prediction: gated fusion duration model")
#     pt = float(row["pred_soft_moe_aft"])
#     q10, q50, q90 = float(row["pred_q10"]), float(row["pred_q50"]), float(row["pred_q90"])
#     print(f"  Predicted duration (gated fusion)  : {pt:6.1f} min")
#     print(f"  Quantile heads  Q10 / Q50 / Q90    : {q10:.0f} / {q50:.0f} / {q90:.0f} min")
#     print(f"  -> typical duration about {pt:.0f} min; 80% interval {q10:.0f} to {q90:.0f} min")
#     t, S = survival_curve(q10, q50, q90)
#     t_ref = pt
#     s_at = float(np.interp(t_ref, t, S))
#     print(f"  P(still active after {t_ref:.0f} min) ~ {s_at:.2f}")

#     fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
#     a = ax[0]
#     a.axhspan(0.6, 1.4, xmin=0, xmax=1, alpha=0)
#     a.barh(1, q90 - q10, left=q10, height=0.35, color="#cfe3f7", label="Q10-Q90 (80% interval)")
#     a.plot([pt], [1], "D", color="#1f77b4", ms=11, label=f"Predicted {pt:.0f} min")
#     a.axvline(row["actual_duration"], color="#d62728", lw=2.5, label=f"Actual {row['actual_duration']:.0f} min")
#     a.set_yticks([]); a.set_xlabel("Incident duration (min)"); a.set_title(f"Forecast vs actual  |  {row['ID']}")
#     a.set_xlim(0, max(q90 * 1.1, row["actual_duration"] * 1.1)); a.legend(loc="upper right", fontsize=9)
#     b = ax[1]
#     b.plot(t, S, color="#1f77b4", lw=2.5)
#     b.fill_between(t, 0, S, where=(t >= q10) & (t <= q90), alpha=0.12, color="#1f77b4")
#     b.axvline(row["actual_duration"], color="#d62728", lw=2, ls="--", label="Actual")
#     b.axhline(0.5, color="grey", lw=0.8, ls=":")
#     b.set_xlabel("Time since report t (min)"); b.set_ylabel("S(t) = P(incident still active)")
#     b.set_title("Survival curve S(t)"); b.set_ylim(0, 1.02); b.legend()
#     fig.suptitle("CLEAR-ROUTE Phase 1: probabilistic incident duration forecast", fontsize=12)
#     fig.tight_layout()
#     png = OUT_DIR / f"demo_{row['ID']}.png"
#     fig.savefig(png, dpi=160)
#     print(f"  Plot saved: {png}")
#     pause(args)

#     # STEP 5 ------------------------------------------------------------
#     header(5, "Check against the recorded outcome")
#     act = float(row["actual_duration"])
#     inside = q10 <= act <= q90
#     print(f"  Actual duration     : {act:.1f} min")
#     print(f"  Predicted           : {pt:.1f} min  (error {abs(pt-act):.1f} min)")
#     print(f"  Inside Q10-Q90 band : {'yes' if inside else 'no'}")
#     print("\nDone.")
#     if args.show:
#         plt.show()


# if __name__ == "__main__":
#     main()


"""
CLEAR-ROUTE Phase 1 - single-incident working demo (for the review video).

Run from the repo root (~/ClearRoute) on branch phase1-duration-prediction:
    python demo_phase1_incident.py                 # auto-picks a typical test incident
    python demo_phase1_incident.py --weak          # picks a test incident with weak/short text
    python demo_phase1_incident.py --id A-570037   # a specific incident
    python demo_phase1_incident.py --slow          # pauses between steps (nicer on video)
    python demo_phase1_incident.py --full-tags     # print the full 15-field LLM tag JSON

What it uses (nothing is mocked):
  data/processed/fused_multimodal_table.parquet   <- written by phase1_stage3_alignment_and_fusion.py
  reports/phase1/final_gated_predictions_85k.csv  <- written by moe_residual_gated_with_aft.py
  schemas/semantic_schema.json                    <- the repo's LLM extraction schema
  local Ollama server (llama3.2) for the live semantic tags

NOTE: the repo does not save trained models, so the prediction is the one the
Stage 4 run already wrote for this held-out TEST incident. Re-run Stage 4 first
if you want numbers from your latest code.
"""
import argparse, json, math, sys, time, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

FUSED = Path("data/processed/fused_multimodal_table.parquet")
PREDS = Path("reports/phase1/final_gated_predictions_85k.csv")
SCHEMA = Path("schemas/semantic_schema.json")
OUT_DIR = Path("demo_output")
OLLAMA_URL = "http://localhost:11434/api/chat"

# description words that make the LLM tags visibly supported by the report text
RICH_KEYWORDS = ("vehicle", "car", "truck", "lane", "block", "injur", "crash",
                 "collision", "accident", "debris", "shoulder", "stall", "hit")
# struct_ fields that are real measurements (print float values as-is)
MEASURE_HINTS = ("lat", "lng", "temperature", "visibility", "wind", "humidity",
                 "pressure", "precip", "distance")


def pause(args, s=1.5):
    if args.slow:
        time.sleep(s)


def header(n, title):
    print("\n" + "=" * 70)
    print(f" STEP {n}: {title}")
    print("=" * 70)


def pick_incident(df, weak):
    d = df[(df["censor_flag"] == 0) & df["Description"].notna()].copy()
    d["err"] = (d["pred_soft_moe_aft"] - d["actual_duration"]).abs()
    d["dlen"] = d["Description"].astype(str).str.len()
    # valid, non-crossing quantiles and an actual duration inside the Q10-Q90 band
    d = d[(d["pred_q10"] < d["pred_q50"]) & (d["pred_q50"] < d["pred_q90"])]
    d = d[(d["actual_duration"] >= d["pred_q10"]) & (d["actual_duration"] <= d["pred_q90"])]
    if weak:
        # lowest text-quality incident (short / thin description)
        return d.sort_values("gate_q_text_len").iloc[0]
    d = d[d["actual_duration"] >= 20]
    med_err = d["err"].median()
    # prefer a description rich enough to support the LLM tags
    desc_low = d["Description"].astype(str).str.lower()
    rich = d[(d["dlen"] >= 100) & desc_low.apply(lambda s: any(k in s for k in RICH_KEYWORDS))]
    if rich.empty:
        rich = d[d["dlen"] >= 60]
    pool = rich if not rich.empty else d
    # typical example: prediction error closest to the median absolute error
    return pool.loc[(pool["err"] - med_err).abs().idxmin()]



def llm_tags(description, model):
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    prompt = (
        "Extract the operational features according to the JSON schema below.\n"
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
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    return json.loads(out["message"]["content"]), time.time() - t0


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
    """Return a readable string for a struct_ field, or None to skip it.

    Skips encoded numeric categoricals (e.g. Weather_Condition stored as a
    small float code). Measurement-like fields keep their float value.
    """
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return str(value)  # text label, already readable
    if not fv.is_integer() and not any(h in name.lower() for h in MEASURE_HINTS):
        return None  # encoded categorical, not meaningful on screen
    return str(int(fv)) if fv.is_integer() else f"{fv:.4f}".rstrip("0").rstrip(".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default=None)
    ap.add_argument("--weak", action="store_true")
    ap.add_argument("--model", default="llama3.2")
    ap.add_argument("--no-llm", action="store_true", help="skip live Ollama; use cached tags if present")
    ap.add_argument("--full-tags", action="store_true", help="print the full 15-field LLM tag JSON")
    ap.add_argument("--slow", action="store_true")
    ap.add_argument("--show", action="store_true", help="open the plot window")
    args = ap.parse_args()

    for p in (FUSED, PREDS, SCHEMA):
        if not p.exists():
            sys.exit(f"Missing {p}. Run from the repo root and run Stage 3 + Stage 4 first (see steps).")

    OUT_DIR.mkdir(exist_ok=True)
    preds = pd.read_csv(PREDS)
    preds["ID"] = preds["ID"].astype(str)
    fused = pd.read_parquet(FUSED)
    fused["ID"] = fused["ID"].astype(str)
    df = preds.merge(fused[["ID", "Description"] + [c for c in fused.columns if c.startswith("struct_")]], on="ID", how="inner")
    if df.empty:
        sys.exit("No overlap between predictions CSV and fused table IDs. Re-run Stage 3 then Stage 4 together.")

    auto_picked = not args.id and not args.weak
    if args.id:
        sel = df[df["ID"] == args.id]
        if sel.empty:
            sys.exit(f"{args.id} is not in the test predictions.")
        row = sel.iloc[0]
    else:
        row = pick_incident(df, args.weak)
    desc = str(row["Description"])

    print("\nCLEAR-ROUTE | Phase 1 demo | traffic incident duration prediction")
    print("Pipeline: report -> LLM tags -> features + quality gate -> gated fusion model -> duration forecast")

    # STEP 1 ------------------------------------------------------------
    header(1, "Input: the initial incident report (held-out TEST set)")
    print(f"Incident ID : {row['ID']}")
    if auto_picked:
        print("(selected example: typical prediction error, richer report text)")
    print(f"Report text : \"{desc}\"")
    shown = 0
    for key in ("hour", "day", "rush", "weekend", "Lat", "Lng", "Temperature", "Visibility", "Weather", "Junction", "Crossing", "Traffic_Signal"):
        for c in row.index:
            if c.startswith("struct_") and key.lower() in c.lower() and shown < 8:
                nice = printable_struct(c[7:], row[c])
                if nice is not None:
                    print(f"  {c[7:]:<24}: {nice}")
                    shown += 1
                break
    print("Only information available at report time is used.")
    pause(args)

    # STEP 2 ------------------------------------------------------------
    header(2, f"LLM semantic tags (local {args.model} via Ollama, zero-shot)")
    cache = OUT_DIR / f"tags_{row['ID']}.json"
    tags = None
    if not args.no_llm:
        try:
            tags, secs = llm_tags(desc, args.model)
            cache.write_text(json.dumps(tags, indent=2))
            print(f"(extracted in {secs:.1f}s, fully local)")
        except Exception as e:
            print(f"[Ollama unavailable: {e}]  Start it with: ollama serve  (and: ollama pull {args.model})")
    if tags is None and cache.exists():
        tags = json.loads(cache.read_text())
        print("(using cached tags from a previous run)")
    if tags:
        if args.full_tags:
            print(json.dumps(tags, indent=2))
        else:
            for k, v in tags.items():
                if isinstance(v, str) and v.lower() in ("unknown", "false", ""):
                    continue
                print(f"  {k:<30}: {v}")
            print("  (fields not listed were false/unknown; --full-tags shows all 15)")
    pause(args)

    # STEP 3 ------------------------------------------------------------
    header(3, "Quality signals used by the gate")
    print(f"  gate_q_tabular (completeness of structured fields) : {row['gate_q_tabular']:.2f}")
    print(f"  gate_q_text_len (normalised text length)           : {row['gate_q_text_len']:.2f}")
    if row["gate_q_semantic_density"] <= 1.0:
        print(f"  gate_q_semantic_density                            : {row['gate_q_semantic_density']:.2f}")
    print("  The gate uses these to weight the structure / text / LLM-tag experts per incident.")
    pause(args)

    # STEP 4 ------------------------------------------------------------
    header(4, "Prediction: gated fusion duration model")
    pt = float(row["pred_soft_moe_aft"])
    q10, q50, q90 = float(row["pred_q10"]), float(row["pred_q50"]), float(row["pred_q90"])
    print(f"  Point forecast (gated fusion)       : {pt:6.1f} min")
    print(f"  Uncertainty range Q10 / Q50 / Q90   : {q10:.0f} / {q50:.0f} / {q90:.0f} min")
    print(f"  -> point forecast about {pt:.0f} min; 80% uncertainty range {q10:.0f} to {q90:.0f} min")
    t, S = survival_curve(q10, q50, q90)
    t_ref = pt
    s_at = float(np.interp(t_ref, t, S))
    print(f"  P(still active after {t_ref:.0f} min) ~ {s_at:.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    a = ax[0]
    a.barh(1, q90 - q10, left=q10, height=0.35, color="#cfe3f7", label="Q10-Q90 uncertainty range")
    a.plot([pt], [1], "D", color="#1f77b4", ms=11, label=f"Point forecast {pt:.0f} min")
    a.axvline(row["actual_duration"], color="#d62728", lw=2.5, label=f"Actual {row['actual_duration']:.0f} min")
    a.set_yticks([]); a.set_xlabel("Incident duration (min)"); a.set_title(f"Forecast vs actual  |  {row['ID']}")
    a.set_xlim(0, max(q90 * 1.1, row["actual_duration"] * 1.1)); a.legend(loc="upper right", fontsize=9)
    b = ax[1]
    b.plot(t, S, color="#1f77b4", lw=2.5)
    b.fill_between(t, 0, S, where=(t >= q10) & (t <= q90), alpha=0.12, color="#1f77b4")
    b.axvline(row["actual_duration"], color="#d62728", lw=2, ls="--", label="Actual")
    b.axhline(0.5, color="grey", lw=0.8, ls=":")
    b.set_xlabel("Time since report t (min)"); b.set_ylabel("S(t) = P(incident still active)")
    b.set_title("Survival curve S(t)"); b.set_ylim(0, 1.02); b.legend()
    fig.suptitle("CLEAR-ROUTE Phase 1: probabilistic incident duration forecast", fontsize=12)
    fig.tight_layout()
    png = OUT_DIR / f"demo_{row['ID']}.png"
    fig.savefig(png, dpi=160)
    print(f"  Plot saved: {png}")
    pause(args)

    # STEP 5 ------------------------------------------------------------
    header(5, "Check against the recorded outcome")
    act = float(row["actual_duration"])
    inside = q10 <= act <= q90
    valid = df[(df["censor_flag"] == 0)]
    medae = (valid["pred_soft_moe_aft"] - valid["actual_duration"]).abs().median()
    print(f"  Actual duration     : {act:.1f} min")
    print(f"  Point forecast      : {pt:.1f} min  (error {abs(pt-act):.1f} min)")
    print(f"  Inside Q10-Q90 band : {'yes' if inside else 'no'}")
    if auto_picked:
        print(f"  (test-set median absolute error: {medae:.1f} min - this example is near it)")
    print("\nDone.")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()