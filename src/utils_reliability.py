"""Shared leakage-safe utilities for CLEAR-ROUTE reliability analysis."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS = PROJECT_ROOT / "reports" / "reliability"
FIGURES = PROJECT_ROOT / "review_outputs" / "reliability"
MODELS = PROJECT_ROOT / "models" / "reliability"
for directory in (REPORTS, FIGURES, MODELS):
    directory.mkdir(parents=True, exist_ok=True)

TARGET_CANDIDATES = [
    "duration_time", "duration_min", "reported_duration_minutes",
    "true_duration", "target_duration", "y_true", "duration"
]
PREDICTION_FILES = [
    PROJECT_ROOT / "reports" / "phase1" / "final_gated_predictions_85k.csv",
    PROJECT_ROOT / "reports" / "phase1" / "final_gated_predictions.csv",
    PROJECT_ROOT / "reports" / "phase1" / "all_model_predictions.csv",
]

EXCLUDED_EXACT = {
    "id", "objectid", "end_time", "end_time_parsed", "duration_time",
    "duration_min", "reported_duration_minutes", "true_duration",
    "target_duration", "y_true", "duration", "duration_capped",
    "log_duration", "time_lower", "time_upper", "target_lower_bound",
    "target_upper_bound", "label_lower_bound", "label_upper_bound",
    "event_observed", "is_censored", "chrono_split", "split",
    "description", "pred_q10", "pred_q50", "pred_q90", "pred_aft",
    "pred_aft_time", "pred_aft_min", "cal_q10", "cal_q90",
}
EXCLUDED_PREFIXES = ("target_", "label_", "pred_", "cal_", "actual_", "error_", "residual_")

def banner(title: str):
    print("\n" + "=" * 96)
    print(title.upper().center(96))
    print("=" * 96)

def print_table(frame: pd.DataFrame, title: str):
    print(f"\n--- {title} ---")
    print(frame.to_string(index=False))

def save_json(data, path: Path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=float)

def _first(columns, candidates):
    return next((column for column in candidates if column in columns), None)

def _load_predictions():
    for path in PREDICTION_FILES:
        if path.exists():
            print(f"[INFO] Loading prediction file: {path}")
            return pd.read_csv(path)
    return None

def _ensure_chronological_split(frame: pd.DataFrame) -> pd.DataFrame:
    for column in ("chrono_split", "split"):
        if column in frame.columns:
            values = frame[column].astype(str).str.lower().replace({
                "validation": "val", "calibration": "calib"
            })
            if set(values.unique()).issubset({"train", "val", "calib", "test"}):
                frame["chrono_split"] = values
                return frame
    time_column = _first(frame.columns, [
        "Start_Time_parsed", "Start_Time", "start_time", "event_time"
    ])
    if time_column is None:
        raise ValueError(
            "No valid split column and no timestamp column. "
            "Cannot create a leakage-safe chronological split."
        )
    frame[time_column] = pd.to_datetime(frame[time_column], errors="coerce", utc=True)
    frame = frame.dropna(subset=[time_column]).sort_values(time_column, kind="mergesort").reset_index(drop=True)
    count = len(frame)
    train_end, val_end, calibration_end = int(.70*count), int(.80*count), int(.90*count)
    labels = np.full(count, "test", dtype=object)
    labels[:train_end] = "train"
    labels[train_end:val_end] = "val"
    labels[val_end:calibration_end] = "calib"
    frame["chrono_split"] = labels
    return frame

def load_data():
    fused_path = DATA_PROCESSED / "fused_multimodal_table.parquet"
    if not fused_path.exists():
        raise FileNotFoundError(f"Missing processed dataset: {fused_path}")
    frame = pd.read_parquet(fused_path)
    # Establish/retain the chronological split on the FULL fused table first.
    # Phase-1 prediction files may contain only the blind-test rows; therefore they
    # must never be used as the row population for this module.
    frame = _ensure_chronological_split(frame)

    predictions = _load_predictions()
    if predictions is not None and "ID" in frame.columns and "ID" in predictions.columns:
        predictions = predictions.drop_duplicates(subset=["ID"], keep="last").copy()
        prediction_columns = [
            column for column in predictions.columns
            if column == "ID" or column not in frame.columns
        ]
        before_rows = len(frame)
        matched_ids = frame["ID"].isin(predictions["ID"]).sum()
        frame = frame.merge(
            predictions[prediction_columns],
            on="ID",
            how="left",
            validate="one_to_one",
        )
        if len(frame) != before_rows:
            raise RuntimeError(
                "Prediction merge changed the fused-table row count. "
                "This indicates duplicate or malformed incident IDs."
            )
        print(
            f"[MERGE AUDIT] Preserved all {before_rows:,} fused rows; "
            f"attached available predictions to {matched_ids:,} rows."
        )
    elif predictions is not None:
        print(
            "[WARNING] Prediction file has no compatible ID column. "
            "Skipping prediction merge and retraining heads from the full fused table."
        )

    target_column = _first(frame.columns, TARGET_CANDIDATES)
    if target_column is None:
        raise ValueError(f"No duration target found. Checked: {TARGET_CANDIDATES}")
    frame["duration_time"] = pd.to_numeric(frame[target_column], errors="coerce")
    frame = frame[np.isfinite(frame["duration_time"]) & (frame["duration_time"] > 0)].copy()

    # US-Accidents Start_Time/End_Time durations are exact observed event times.
    # Do not trust an old derived event_observed/is_censored column unless genuine
    # lower and upper censoring bounds are both present.
    lower_column = _first(frame.columns, ["target_lower_bound", "label_lower_bound", "duration_lower_bound"])
    upper_column = _first(frame.columns, ["target_upper_bound", "label_upper_bound", "duration_upper_bound"])
    if lower_column and upper_column:
        frame["time_lower"] = pd.to_numeric(frame[lower_column], errors="coerce")
        frame["time_upper"] = pd.to_numeric(frame[upper_column], errors="coerce")
        frame["event_observed"] = np.isfinite(frame["time_upper"]).astype(int)
        valid_bounds = np.isfinite(frame["time_lower"])
        frame = frame[valid_bounds].copy()
    else:
        frame["time_lower"] = frame["duration_time"]
        frame["time_upper"] = frame["duration_time"]
        frame["event_observed"] = 1

    prediction_aliases = {
        "pred_q10": ["pred_q10", "q10", "cat_q10"],
        "pred_q50": ["pred_q50", "q50", "cat_q50", "gated_blend"],
        "pred_q90": ["pred_q90", "q90", "cat_q90"],
        "pred_aft_time": ["pred_aft_time", "pred_aft", "aft_prediction", "pred_aft_min"],
    }
    for canonical, aliases in prediction_aliases.items():
        source = _first(frame.columns, aliases)
        if source is not None:
            frame[canonical] = pd.to_numeric(frame[source], errors="coerce")

    embedding_columns = [c for c in frame.columns if c.startswith(("emb_", "embedding_")) and pd.api.types.is_numeric_dtype(frame[c])]
    semantic_columns = [c for c in frame.columns if c.startswith(("sem_", "llm_")) and pd.api.types.is_numeric_dtype(frame[c])]
    quality_columns = [c for c in frame.columns if c.startswith("gate_q_") or c in {
        "completeness", "text_length", "semantic_density", "evidence_coverage", "unknown_count"
    }]
    quality_columns = [c for c in quality_columns if pd.api.types.is_numeric_dtype(frame[c])]
    reserved = set(embedding_columns + semantic_columns + quality_columns)
    structured_columns = []
    for column in frame.columns:
        lowered = column.lower()
        if column in reserved or lowered in EXCLUDED_EXACT:
            continue
        if any(lowered.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            structured_columns.append(column)

    groups = {
        "struct": structured_columns,
        "sem": semantic_columns,
        "emb": embedding_columns,
        "quality": quality_columns,
        "interpretable": structured_columns + semantic_columns + quality_columns,
        "all_features": structured_columns + semantic_columns + embedding_columns + quality_columns,
    }
    if not groups["all_features"]:
        raise ValueError("No leakage-safe numeric model features were detected.")

    counts = frame.groupby("chrono_split").size().to_dict()
    observed_counts = frame.groupby("chrono_split")["event_observed"].sum().to_dict()
    print(f"[SPLIT AUDIT] Rows by split: {counts}")
    print(f"[TARGET AUDIT] Exact observed outcomes by split: {observed_counts}")
    return frame.reset_index(drop=True), groups

def split_frame(frame, split_name):
    result = frame[frame["chrono_split"].eq(split_name)].copy()
    if result.empty:
        raise ValueError(f"Split '{split_name}' is empty. Available splits: {frame['chrono_split'].value_counts().to_dict()}")
    return result

def finite_sample_quantile(scores, coverage):
    values = np.sort(np.asarray(scores, dtype=float)[np.isfinite(scores)])
    if values.size == 0:
        raise ValueError("No finite conformal scores were available.")
    rank = min(max(int(np.ceil((values.size + 1) * coverage)), 1), values.size)
    return float(values[rank - 1]), rank

def interval_metrics(y, lower, upper, coverage=.80):
    y = np.asarray(y, float); lower = np.asarray(lower, float); upper = np.asarray(upper, float)
    valid = np.isfinite(y) & np.isfinite(lower) & np.isfinite(upper)
    y, lower, upper = y[valid], lower[valid], upper[valid]
    covered = (y >= lower) & (y <= upper)
    width = upper - lower
    alpha = 1 - coverage
    score = width + (2/alpha)*(lower-y)*(y<lower) + (2/alpha)*(y-upper)*(y>upper)
    return {
        "n": len(y), "picp": covered.mean(),
        "coverage_gap": abs(covered.mean()-coverage),
        "mpiw": width.mean(), "median_width": np.median(width),
        "interval_score": score.mean(),
    }
