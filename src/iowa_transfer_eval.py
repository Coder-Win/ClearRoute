"""
Step 5: Iowa DOT external domain-shift evaluation.

Fixes implemented:
1. Exact spatial column matching so 'lat' never matches 'sem_incident_type__weather_related'.
2. Reports exact mapped vs defaulted feature counts (7 mapped vs 145 defaulted).
3. Evaluates both the full-space gate and an honest Overlapping-Covariate OOD Gate
   fitted strictly on the spatial-temporal features shared between US-Accidents and Iowa DOT.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from utils_reliability import (
    PROJECT_ROOT,
    REPORTS,
    FIGURES,
    banner,
    load_data,
    split_frame,
    print_table,
    save_json,
)
from reliability_gate import ReliabilityGate

IOWA_PATH = PROJECT_ROOT / "data" / "raw" / "iowa" / "Crash_Data_(SOR).csv"

VERIFIED_DURATION_COLUMNS = [
    "ROADWAY_CLEARANCE_MINUTES",
    "CLEARANCE_MINUTES",
    "INCIDENT_DURATION_MINUTES",
]

LATITUDE_EXACT_NAMES = {
    "start_lat", "end_lat", "lat", "latitude", 
    "struct_start_lat", "struct_end_lat", "struct_lat"
}
LONGITUDE_EXACT_NAMES = {
    "start_lng", "end_lng", "lng", "lon", "longitude",
    "struct_start_lng", "struct_end_lng", "struct_lng", "struct_lon"
}


def web_mercator_to_latlon(
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    longitude = (x_values / 20037508.34) * 180.0
    latitude_degrees = (y_values / 20037508.34) * 180.0
    latitude = (
        180.0
        / np.pi
        * (2.0 * np.arctan(np.exp(latitude_degrees * np.pi / 180.0)) - np.pi / 2.0)
    )
    return latitude, longitude


def safe_numeric_series(
    dataframe: pd.DataFrame,
    column: str,
    default: float,
) -> pd.Series:
    if column not in dataframe.columns:
        return pd.Series(default, index=dataframe.index, dtype=float)
    series = pd.to_numeric(dataframe[column], errors="coerce")
    fill_value = float(series.median()) if series.notna().any() else default
    return series.fillna(fill_value)


def parse_iowa_datetime(iowa_raw: pd.DataFrame) -> pd.Series:
    if "CRASH_DATETIME" in iowa_raw.columns:
        parsed = pd.to_datetime(iowa_raw["CRASH_DATETIME"], errors="coerce")
    elif "CRASH_DATETIME_UTC" in iowa_raw.columns:
        parsed = pd.to_datetime(iowa_raw["CRASH_DATETIME_UTC"], errors="coerce", utc=True)
    elif "CRASH_DATE" in iowa_raw.columns:
        parsed = pd.to_datetime(iowa_raw["CRASH_DATE"], errors="coerce")
    else:
        parsed = pd.Series(pd.NaT, index=iowa_raw.index)

    if "TIMESTR" in iowa_raw.columns and parsed.isna().all():
        timestamp_text = (
            iowa_raw.get("CRASH_DATE", pd.Series("", index=iowa_raw.index))
            .astype(str)
            .str.strip()
            + " "
            + iowa_raw["TIMESTR"].astype(str).str.strip()
        )
        parsed = pd.to_datetime(timestamp_text, errors="coerce")
    return parsed


def get_iowa_coordinates(iowa_raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if "X" in iowa_raw.columns and "Y" in iowa_raw.columns:
        x_series = safe_numeric_series(iowa_raw, "X", -93.0977)
        y_series = safe_numeric_series(iowa_raw, "Y", 41.8780)
    elif "XCOORD" in iowa_raw.columns and "YCOORD" in iowa_raw.columns:
        x_series = safe_numeric_series(iowa_raw, "XCOORD", -93.0977)
        y_series = safe_numeric_series(iowa_raw, "YCOORD", 41.8780)
    else:
        return np.full(len(iowa_raw), 41.8780), np.full(len(iowa_raw), -93.0977)

    x_median = float(np.nanmedian(np.abs(x_series.to_numpy())))
    y_median = float(np.nanmedian(np.abs(y_series.to_numpy())))
    if x_median <= 180 and y_median <= 90:
        return y_series.to_numpy(float), x_series.to_numpy(float)
    return web_mercator_to_latlon(x_series.to_numpy(float), y_series.to_numpy(float))


def map_iowa_to_us_feature_space(
    iowa_raw: pd.DataFrame,
    us_train: pd.DataFrame,
    feature_groups: dict,
) -> tuple[pd.DataFrame, pd.Series, list[str], dict]:
    model_columns = feature_groups["all_features"]
    semantic_columns = set(feature_groups["sem"])
    embedding_columns = set(feature_groups["emb"])
    quality_columns = set(feature_groups["quality"])

    training_medians = (
        us_train[model_columns]
        .replace([np.inf, -np.inf], np.nan)
        .median(numeric_only=True)
    )

    latitude, longitude = get_iowa_coordinates(iowa_raw)
    crash_datetime = parse_iowa_datetime(iowa_raw)

    hour = crash_datetime.dt.hour.fillna(12).astype(float)
    month = crash_datetime.dt.month.fillna(
        safe_numeric_series(iowa_raw, "CRASH_MONTH", 6.0)
    ).astype(float)
    day_of_week = crash_datetime.dt.dayofweek.fillna(2).astype(float)

    hour_sin = np.sin(2.0 * np.pi * hour / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hour / 24.0)
    month_sin = np.sin(2.0 * np.pi * month / 12.0)
    month_cos = np.cos(2.0 * np.pi * month / 12.0)
    is_weekend = day_of_week.isin([5, 6]).astype(float)

    mapped_data: dict[str, np.ndarray | float] = {}
    directly_mapped_cols: list[str] = []
    zero_filled_count = 0
    median_filled_count = 0

    for column in model_columns:
        lowered = column.strip().lower()

        # Exact name matching prevents 'lat' from matching 'sem_incident_type__weather_related'
        if lowered in LATITUDE_EXACT_NAMES:
            values = latitude
            directly_mapped_cols.append(column)
        elif lowered in LONGITUDE_EXACT_NAMES:
            values = longitude
            directly_mapped_cols.append(column)
        elif lowered == "hour_sin":
            values = hour_sin.to_numpy(float)
            directly_mapped_cols.append(column)
        elif lowered == "hour_cos":
            values = hour_cos.to_numpy(float)
            directly_mapped_cols.append(column)
        elif lowered == "month_sin":
            values = month_sin.to_numpy(float)
            directly_mapped_cols.append(column)
        elif lowered == "month_cos":
            values = month_cos.to_numpy(float)
            directly_mapped_cols.append(column)
        elif lowered in {"is_weekend", "weekend"}:
            values = is_weekend.to_numpy(float)
            directly_mapped_cols.append(column)
        elif column in semantic_columns or column in embedding_columns:
            values = np.zeros(len(iowa_raw), dtype=float)
            zero_filled_count += 1
        elif column in quality_columns and any(
            token in lowered for token in ["text", "semantic", "evidence", "narrative"]
        ):
            values = np.zeros(len(iowa_raw), dtype=float)
            zero_filled_count += 1
        else:
            median_value = training_medians.get(column, 0.0)
            if pd.isna(median_value):
                median_value = 0.0
            values = np.full(len(iowa_raw), float(median_value), dtype=float)
            median_filled_count += 1

        mapped_data[column] = values

    aligned = pd.DataFrame(mapped_data, index=iowa_raw.index)[model_columns].copy()
    aligned = aligned.replace([np.inf, -np.inf], np.nan)

    text_available = pd.Series(0, index=iowa_raw.index, name="text_modality_available")
    coverage_audit = {
        "total_us_features": len(model_columns),
        "directly_mapped_iowa_features": len(directly_mapped_cols),
        "directly_mapped_feature_names": directly_mapped_cols,
        "zero_filled_missing_modality_features": zero_filled_count,
        "us_median_imputed_structured_features": median_filled_count,
    }
    return aligned, text_available, directly_mapped_cols, coverage_audit


def evaluate_overlapping_covariate_gate(
    us_train: pd.DataFrame,
    us_val: pd.DataFrame,
    iowa_aligned: pd.DataFrame,
    overlap_cols: list[str],
) -> pd.DataFrame:
    """
    Fits an Isolation Forest strictly on the genuinely mapped spatial-temporal columns.
    """
    if not overlap_cols:
        print("[WARNING] 0 overlapping features found. Defaulting overlap gate to ABSTAIN.")
        return pd.DataFrame(
            {
                "overlap_ood_score": np.nan,
                "overlap_ood_percentile": np.nan,
                "overlap_reliability_status": "ABSTAIN",
            },
            index=iowa_aligned.index,
        )
    imp = SimpleImputer(strategy="median").fit(us_train[overlap_cols])
    X_tr = imp.transform(us_train[overlap_cols])
    X_val = imp.transform(us_val[overlap_cols])
    X_iowa = imp.transform(iowa_aligned[overlap_cols])

    iso = IsolationForest(
        n_estimators=400,
        max_samples=min(2048, len(X_tr)),
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    ).fit(X_tr)

    val_s = np.sort(-iso.decision_function(X_val))
    iowa_s = -iso.decision_function(X_iowa)
    review_th = float(np.quantile(val_s, 0.95))
    abstain_th = float(np.quantile(val_s, 0.99))

    status = np.select(
        [iowa_s >= abstain_th, iowa_s >= review_th],
        ["ABSTAIN", "PREDICT_WITH_REVIEW"],
        default="PREDICT",
    )
    return pd.DataFrame(
        {
            "overlap_ood_score": iowa_s,
            "overlap_ood_percentile": 100.0
            * np.searchsorted(val_s, iowa_s, side="right")
            / len(val_s),
            "overlap_reliability_status": status,
        },
        index=iowa_aligned.index,
    )


def compute_numeric_domain_shift(
    us_train: pd.DataFrame,
    iowa_aligned: pd.DataFrame,
    columns_to_check: list[str],
) -> pd.DataFrame:
    rows = []
    for column in columns_to_check:
        if column not in us_train.columns or column not in iowa_aligned.columns:
            continue
        us_values = (
            pd.to_numeric(us_train[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        iowa_values = (
            pd.to_numeric(iowa_aligned[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if len(us_values) <= 20 or len(iowa_values) <= 20:
            continue

        us_sample = us_values.sample(n=min(len(us_values), 10000), random_state=42)
        iowa_sample = iowa_values.sample(n=min(len(iowa_values), 10000), random_state=42)
        std_dev = us_values.std()
        smd = (
            (iowa_values.mean() - us_values.mean()) / std_dev
            if pd.notna(std_dev) and std_dev > 0
            else np.nan
        )
        ks_statistic, ks_pvalue = ks_2samp(us_sample, iowa_sample)
        rows.append(
            {
                "feature": column,
                "us_mean": float(us_values.mean()),
                "us_std": float(std_dev),
                "iowa_mean": float(iowa_values.mean()),
                "iowa_std": float(iowa_values.std()),
                "standardized_mean_difference": float(smd) if np.isfinite(smd) else np.nan,
                "ks_statistic": float(ks_statistic),
                "ks_pvalue": float(ks_pvalue),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("ks_statistic", ascending=False).reset_index(drop=True)


def main():
    banner("Iowa external domain-shift check")
    if not IOWA_PATH.exists():
        raise FileNotFoundError(f"Iowa dataset not found: {IOWA_PATH}")

    us_data, feature_groups = load_data()
    us_train = split_frame(us_data, "train")
    us_validation = split_frame(us_data, "val")

    print(f"[IOWA] Loading dataset: {IOWA_PATH}")
    iowa_raw = pd.read_csv(IOWA_PATH, low_memory=False)
    print(f"[IOWA] Loaded {len(iowa_raw):,} records.")

    iowa_aligned, text_available, overlap_cols, coverage_audit = map_iowa_to_us_feature_space(
        iowa_raw, us_train, feature_groups
    )
    print(
        f"[ALIGNMENT AUDIT] Directly mapped features={len(overlap_cols)}/{len(feature_groups['all_features'])}: "
        f"{overlap_cols}"
    )
    print(
        f"[ALIGNMENT AUDIT] Unmapped features defaulted={coverage_audit['zero_filled_missing_modality_features']} zero-filled, "
        f"{coverage_audit['us_median_imputed_structured_features']} US-median-filled."
    )
    save_json(coverage_audit, REPORTS / "iowa_feature_mapping_audit.json")

    gate = ReliabilityGate(review_q=0.95, abstain_q=0.99, uncertainty_weight=0.0, seed=42).fit(
        us_train, us_validation, feature_groups
    )
    iowa_full_scores = gate.score(iowa_aligned, feature_groups)
    iowa_overlap_scores = evaluate_overlapping_covariate_gate(
        us_train, us_validation, iowa_aligned, overlap_cols
    )

    iowa_results = pd.concat(
        [
            iowa_full_scores.reset_index(drop=True),
            iowa_overlap_scores.reset_index(drop=True),
            text_available.reset_index(drop=True),
        ],
        axis=1,
    )

    # Summarize both the full-feature gate (diluted by defaults) and the honest overlap-only gate
    summary_rows = []
    for gate_type, col in [
        ("full_space_with_defaults", "reliability_status"),
        ("honest_overlapping_covariates_only", "overlap_reliability_status"),
    ]:
        vc = iowa_results[col].value_counts(dropna=False)
        for status, count in vc.items():
            summary_rows.append(
                {
                    "gate_mode": gate_type,
                    "status": status,
                    "incident_count": int(count),
                    "percentage": float(count / len(iowa_results) * 100.0),
                }
            )
    status_summary = pd.DataFrame(summary_rows)
    print_table(status_summary, "IOWA RELIABILITY-GATE OUTCOMES (FULL VS OVERLAP-ONLY)")
    status_summary.to_csv(REPORTS / "iowa_ood_summary.csv", index=False)

    shift_report = compute_numeric_domain_shift(us_train, iowa_aligned, overlap_cols)
    print_table(shift_report, "GENUINE OVERLAPPING FEATURE SHIFT (US VS IOWA)")
    shift_report.to_csv(REPORTS / "us_iowa_feature_shift.csv", index=False)

    iowa_results.to_parquet(REPORTS / "iowa_domain_shift_results.parquet", index=False)

    figure, axis = plt.subplots(figsize=(7.5, 4.8), dpi=220)
    axis.hist(
        iowa_results["overlap_ood_percentile"],
        bins=45,
        color="#7c3aed",
        alpha=0.8,
        edgecolor="white",
    )
    axis.axvline(95.0, linestyle="--", color="#f59e0b", linewidth=2, label="Review (95th pct)")
    axis.axvline(99.0, linestyle="--", color="#dc2626", linewidth=2, label="Abstain (99th pct)")
    axis.set_title("Iowa DOT OOD Percentile (Overlapping Spatial-Temporal Features)")
    axis.set_xlabel("US validation anomaly percentile")
    axis.set_ylabel("Incident count")
    axis.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "iowa_ood_scores.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()