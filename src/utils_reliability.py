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

CENSOR_CAP_MINUTES = 1440.0

TARGET_CANDIDATES = [
    "raw_duration_mins",
    "duration_time",
    "duration_min",
    "reported_duration_minutes",
    "true_duration",
    "target_duration",
    "y_true",
    "duration",
]
PREDICTION_FILES = [
    PROJECT_ROOT / "reports" / "phase1" / "moe_split_predictions.csv",
]

# Strictly exclude all target, duration, censoring, split, and post-incident columns
EXCLUDED_EXACT = {
    "id",
    "objectid",
    "start_time",
    "start_time_parsed",
    "end_time",
    "end_time_parsed",
    "event_time",
    "sem_description", "sem_Description",
    "sem_values_json", "sem_Values_json",
    "sem_attempts_json", "sem_Attempts_json",
    "raw_duration_mins",
    "censor_flag",
    "duration_time",
    "duration_min",
    "reported_duration_minutes",
    "true_duration",
    "target_duration",
    "y_true",
    "duration",
    "duration_capped",
    "log_duration",
    "time_lower",
    "time_upper",
    "target_lower_bound",
    "target_upper_bound",
    "label_lower_bound",
    "label_upper_bound",
    "duration_lower_bound",
    "duration_upper_bound",
    "event_observed",
    "is_censored",
    "chrono_split",
    "split",
    "data_split",
    "description",
    "moe_expected",
    "gated_blend",
    "pred_q10",
    "pred_q50",
    "pred_q90",
    "pred_aft",
    "pred_aft_time",
    "pred_aft_min",
    "cal_q10",
    "cal_q90",
    "calibrated_q10",
    "calibrated_q90",
}

EXCLUDED_PREFIXES = (
    "target_",
    "label_",
    "pred_",
    "cal_",
    "calibrated_",
    "actual_",
    "error_",
    "residual_",
    "moe_",
    "cat_q",
    "aft_",
)

EXCLUDED_SUBSTRINGS = (
    "duration",
    "censor",
    "end_time",
    "clearance",
)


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
            return pd.read_csv(path, low_memory=False)
    return None


def _ensure_chronological_split(frame: pd.DataFrame) -> pd.DataFrame:
    for column in ("chrono_split", "split", "Data_Split"):
        if column in frame.columns:
            values = (
                frame[column]
                .astype(str)
                .str.strip()
                .str.lower()
                .replace({"validation": "val", "calibration": "calib", "cal": "calib"})
            )
            if set(values.dropna().unique()).issubset({"train", "val", "calib", "test"}):
                frame["chrono_split"] = values
                return frame

    time_column = _first(
        frame.columns,
        ["Start_Time_parsed", "Start_Time", "start_time", "event_time"],
    )
    if time_column is None:
        raise ValueError(
            "No valid split column and no timestamp column. "
            "Cannot create a leakage-safe chronological split."
        )
    frame[time_column] = pd.to_datetime(frame[time_column], errors="coerce", utc=True)
    frame = (
        frame.dropna(subset=[time_column])
        .sort_values(time_column, kind="mergesort")
        .reset_index(drop=True)
    )
    count = len(frame)
    train_end, val_end, calibration_end = (
        int(0.70 * count),
        int(0.80 * count),
        int(0.90 * count),
    )
    labels = np.full(count, "test", dtype=object)
    labels[:train_end] = "train"
    labels[train_end:val_end] = "val"
    labels[val_end:calibration_end] = "calib"
    frame["chrono_split"] = labels
    return frame


def _is_excluded_feature(column: str) -> bool:
    lowered = column.strip().lower()
    if lowered in EXCLUDED_EXACT:
        return True
    if any(lowered.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
        return True
    if any(token in lowered for token in EXCLUDED_SUBSTRINGS):
        return True
    return False


def load_data():
    fused_path = DATA_PROCESSED / "fused_multimodal_table.parquet"
    if not fused_path.exists():
        raise FileNotFoundError(f"Missing processed dataset: {fused_path}")
    frame = pd.read_parquet(fused_path)
    frame = _ensure_chronological_split(frame)

    predictions = _load_predictions()
    if predictions is None:
        raise FileNotFoundError("No MoE prediction file found. Run moe_residual_gated_with_aft.py first (it writes reports/phase1/moe_split_predictions.csv).")
    if "ID" not in frame.columns or "ID" not in predictions.columns:
        raise ValueError("Both the fused table and the prediction file need an 'ID' column.")
    frame["ID"] = frame["ID"].astype(str)
    predictions["ID"] = predictions["ID"].astype(str)
    if predictions["ID"].duplicated().any():
        raise RuntimeError("Prediction file has duplicate IDs.")

    pred_cols = ["pred_q10", "pred_q50", "pred_q90", "pred_aft_time"]
    missing_cols = [c for c in pred_cols + ["chrono_split"] if c not in predictions.columns]
    if missing_cols:
        raise ValueError(f"Prediction file is missing columns: {missing_cols}")
    frame = frame.drop(columns=[c for c in pred_cols if c in frame.columns])  # stale columns never win
    predictions = predictions.rename(columns={"chrono_split": "pred_file_split"})
    predictions["pred_file_split"] = (
        predictions["pred_file_split"].astype(str).str.strip().str.lower()
        .replace({"validation": "val", "calibration": "calib", "cal": "calib"})
    )
    before_rows = len(frame)
    frame = frame.merge(predictions[["ID", "pred_file_split"] + pred_cols], on="ID", how="left", validate="one_to_one")
    if len(frame) != before_rows:
        raise RuntimeError("Prediction merge changed the fused-table row count.")

    evaluated = frame["chrono_split"].isin(["val", "calib", "test"])
    unmatched = int(frame.loc[evaluated, pred_cols].isna().any(axis=1).sum())
    if unmatched:
        raise RuntimeError(f"{unmatched:,} of {int(evaluated.sum()):,} val/calib/test rows have no prediction. Regenerate the fused table and the MoE predictions from the same run.")
    wrong_split = int((frame.loc[evaluated, "pred_file_split"] != frame.loc[evaluated, "chrono_split"]).sum())
    if wrong_split:
        raise RuntimeError(f"{wrong_split:,} rows have a different split label in the prediction file than in the fused table.")
    frame = frame.drop(columns=["pred_file_split"])

    cal_map = {"validation": "val", "calibration": "calib", "cal": "calib"}
    frame["chrono_split"] = frame["chrono_split"].map(cal_map).fillna(frame["chrono_split"])

    print(f"[MERGE AUDIT] 100% of {int(evaluated.sum()):,} val/calib/test rows matched, split labels agree.")

    target_column = _first(frame.columns, TARGET_CANDIDATES)
    if target_column is None:
        raise ValueError(f"No duration target found. Checked: {TARGET_CANDIDATES}")

    raw_dur = pd.to_numeric(frame[target_column], errors="coerce")
    frame = frame[np.isfinite(raw_dur) & (raw_dur > 0)].copy()
    raw_dur = pd.to_numeric(frame[target_column], errors="coerce")

    # Reconstruct right-censoring at 1440 minutes (24 hours) or via explicit bounds/flags
    lower_column = _first(
        frame.columns,
        ["target_lower_bound", "label_lower_bound", "duration_lower_bound"],
    )
    upper_column = _first(
        frame.columns,
        ["target_upper_bound", "label_upper_bound", "duration_upper_bound"],
    )
    censor_column = _first(frame.columns, ["censor_flag", "is_censored"])

    if lower_column and upper_column:
        t_low = pd.to_numeric(frame[lower_column], errors="coerce")
        t_high = pd.to_numeric(frame[upper_column], errors="coerce")
        is_cens = (~np.isfinite(t_high)) | (t_low >= CENSOR_CAP_MINUTES)
        frame["duration_time"] = np.minimum(t_low, CENSOR_CAP_MINUTES)
        frame["time_lower"] = frame["duration_time"]
        frame["time_upper"] = np.where(is_cens, np.inf, frame["duration_time"])
        frame["event_observed"] = (~is_cens).astype(int)
    else:
        if censor_column is not None:
            flag_cens = pd.to_numeric(frame[censor_column], errors="coerce").fillna(0).astype(int) == 1
        else:
            flag_cens = pd.Series(False, index=frame.index)

        is_cens = flag_cens | (raw_dur >= CENSOR_CAP_MINUTES)
        frame["duration_time"] = np.minimum(raw_dur, CENSOR_CAP_MINUTES)
        frame["time_lower"] = frame["duration_time"]
        frame["time_upper"] = np.where(is_cens, np.inf, frame["duration_time"])
        frame["event_observed"] = (~is_cens).astype(int)

    frame = frame[np.isfinite(frame["time_lower"]) & (frame["time_lower"] > 0)].copy()

    # Map existing MoE / quantile / AFT predictions without losing partial splits
    prediction_aliases = {
        "pred_q10": ["pred_q10", "q10", "cat_q10", "Calibrated_Q10"],
        "pred_q50": ["MoE_Expected", "moe_expected", "gated_blend", "pred_q50", "q50", "cat_q50"],
        "pred_q90": ["pred_q90", "q90", "cat_q90", "Calibrated_Q90"],
        "pred_aft_time": ["pred_aft_time", "pred_aft", "aft_prediction", "pred_aft_min", "MoE_Expected", "gated_blend"],
    }
    for canonical, aliases in prediction_aliases.items():
        source = _first(frame.columns, aliases)
        if source is not None:
            frame[canonical] = pd.to_numeric(frame[source], errors="coerce")

    embedding_columns = [
        c
        for c in frame.columns
        if c.startswith(("emb_", "embedding_"))
        and pd.api.types.is_numeric_dtype(frame[c])
        and not _is_excluded_feature(c)
    ]
    semantic_columns = [
        c
        for c in frame.columns
        if c.startswith(("sem_", "llm_"))
        and pd.api.types.is_numeric_dtype(frame[c])
        and not _is_excluded_feature(c)
    ]
    quality_columns = [
        c
        for c in frame.columns
        if (
            c.startswith("gate_q_")
            or c
            in {
                "completeness",
                "text_length",
                "semantic_density",
                "evidence_coverage",
                "unknown_count",
            }
        )
        and pd.api.types.is_numeric_dtype(frame[c])
        and not _is_excluded_feature(c)
    ]

    reserved = set(embedding_columns + semantic_columns + quality_columns)
    structured_columns = []
    for column in frame.columns:
        if column in reserved or _is_excluded_feature(column):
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

    # Verify zero target leakage
    leaked = [
        c
        for c in groups["all_features"]
        if "duration" in c.lower() or "censor" in c.lower()
    ]
    if leaked:
        raise RuntimeError(f"Target leakage detected in feature list: {leaked}")

    counts = frame.groupby("chrono_split").size().to_dict()
    observed_counts = frame.groupby("chrono_split")["event_observed"].sum().to_dict()
    censored_counts = (
        frame.groupby("chrono_split")["event_observed"]
        .apply(lambda s: int((1 - s).sum()))
        .to_dict()
    )
    print(f"[SPLIT AUDIT] Rows by split: {counts}")
    print(f"[TARGET AUDIT] Exact observed outcomes by split: {observed_counts}")
    print(f"[CENSOR AUDIT] Right-censored (>=1440m) outcomes by split: {censored_counts}")
    print(
        f"[FEATURE AUDIT] Clean features={len(groups['all_features'])} "
        f"(struct={len(structured_columns)}, sem={len(semantic_columns)}, "
        f"emb={len(embedding_columns)}, quality={len(quality_columns)})"
    )
    return frame.reset_index(drop=True), groups


def split_frame(frame, split_name):
    result = frame[frame["chrono_split"].eq(split_name)].copy()
    if result.empty:
        raise ValueError(
            f"Split '{split_name}' is empty. Available splits: "
            f"{frame['chrono_split'].value_counts().to_dict()}"
        )
    return result


def finite_sample_quantile(scores, coverage):
    values = np.sort(np.asarray(scores, dtype=float)[np.isfinite(scores)])
    if values.size == 0:
        raise ValueError("No finite conformal scores were available.")
    rank = min(max(int(np.ceil((values.size + 1) * coverage)), 1), values.size)
    return float(values[rank - 1]), rank


def interval_metrics(y, lower, upper, coverage=0.80):
    y = np.asarray(y, float)
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    valid = np.isfinite(y) & np.isfinite(lower) & np.isfinite(upper)
    y, lower, upper = y[valid], lower[valid], upper[valid]
    covered = (y >= lower) & (y <= upper)
    width = upper - lower
    alpha = 1.0 - coverage
    score = (
        width
        + (2.0 / alpha) * (lower - y) * (y < lower)
        + (2.0 / alpha) * (y - upper) * (y > upper)
    )
    return {
        "n": len(y),
        "picp": float(covered.mean()),
        "coverage_gap": float(abs(covered.mean() - coverage)),
        "mpiw": float(width.mean()),
        "median_width": float(np.median(width)),
        "interval_score": float(score.mean()),
    }