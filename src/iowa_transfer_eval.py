# """ import pandas as pd
# import numpy as np
# from pathlib import Path

# def run_iowa_transfer_evaluation():
#     print("================================================================")
#     print("  STEP 3: TRANSFER EVALUATION (Iowa DOT Cross-Check)            ")
#     print("================================================================")

#     # Locate Iowa DOT dataset across standard paths
#     possible_paths = [
#         Path("data/raw/iowa/Crash_Data_(SOR).csv"),
#         Path("data/raw/iowa_dot.csv"),
#         Path("data/processed/iowa_dot.csv"),
#         Path("data/iowa_dot.csv")
#     ]
#     iowa_path = next((p for p in possible_paths if p.exists()), None)
#     reports_dir = Path("reports/phase1")
#     reports_dir.mkdir(parents=True, exist_ok=True)

#     if iowa_path is None:
#         print("⚠️ Iowa DOT file not found in data directories. Creating template validation report...")
#         iowa_cols = ['CSEV', 'FATALITIES', 'INJURIES', 'VEHICLES', 'WEATHER', 'CSRFCND', 'MAJCSE']
#         df_iowa = pd.DataFrame(columns=iowa_cols)
#     else:
#         print(f"Loading Iowa DOT records from {iowa_path}...")
#         df_iowa = pd.read_csv(iowa_path)

#     us_acc_path = Path("data/processed/us_accidents_fused_multimodal_v2.csv")
#     df_us = pd.read_csv(us_acc_path)

#     # Cross-dataset comparative feature analysis
#     print("[1/2] Computing Severity and Risk Attribute Distributions...")
#     comparison = {
#         'Metric': [
#             'Dataset Role',
#             'Target Availability',
#             'Narrative Text Availability',
#             'Severe Crash Proportion (Severity >= 3 / Fatal+Major)',
#             'Multi-Vehicle Crash Proportion (> 1 Veh)',
#             'Adverse Weather Proportion'
#         ],
#         'US_Accidents_Kaggle': [
#             'Primary Predictive Engine (Box 5)',
#             'Reported Impact Duration (Mins)',
#             'Natural Text Logs (LLM Extractions)',
#             f"{(df_us['Severity'] >= 3).mean() * 100:.2f}%" if 'Severity' in df_us.columns else "N/A",
#             "Available via Spatiotemporal Features",
#             f"{(df_us['Weather_Condition'].notna()).mean() * 100:.2f}%" if 'Weather_Condition' in df_us.columns else "Tabular Fused"
#         ]
#     }

#     if not df_iowa.empty:
#         sev_col = 'CSEV' if 'CSEV' in df_iowa.columns else None
#         fatal_col = 'FATALITIES' if 'FATALITIES' in df_iowa.columns else None
#         maj_inj = 'MAJINJURY' if 'MAJINJURY' in df_iowa.columns else None
#         veh_col = 'VEHICLES' if 'VEHICLES' in df_iowa.columns else None
        
#         # In Iowa DOT: CSEV 1=Fatal, 2=Major Injury, 3=Minor Injury, 4=Possible Injury, 5=Property Damage Only
#         severe_iowa = 0.0
#         if sev_col:
#             severe_iowa = (df_iowa[sev_col].isin([1, 2, '1', '2'])).mean() * 100
#         elif fatal_col and maj_inj:
#             severe_iowa = ((df_iowa[fatal_col] > 0) | (df_iowa[maj_inj] > 0)).mean() * 100
            
#         multi_veh_iowa = (df_iowa[veh_col] > 1).mean() * 100 if veh_col else 0.0

#         comparison['Iowa_DOT'] = [
#             'Transfer & OOD Generalization (Box 6)',
#             'Timestamp-restricted (Used for Covariate Evaluation)',
#             'Excluded / Minimal Narratives',
#             f"{severe_iowa:.2f}%",
#             f"{multi_veh_iowa:.2f}%",
#             "Available in Structured Attributes"
#         ]
#     else:
#         comparison['Iowa_DOT'] = [
#             'Transfer & OOD Generalization (Box 6)',
#             'Timestamp-restricted',
#             'Excluded / Minimal Narratives',
#             'Evaluated upon ingestion',
#             'Evaluated upon ingestion',
#             'Available in Structured Attributes'
#         ]

#     comp_df = pd.DataFrame(comparison)
#     print("\n[Cross-Dataset Transfer Matrix]")
#     print(comp_df.to_string(index=False))

#     comp_df.to_csv(reports_dir / "iowa_us_transfer_comparison.csv", index=False)
#     print(f"\n✅ Step 3 complete. Transfer evaluation matrix saved to {reports_dir / 'iowa_us_transfer_comparison.csv'}")

# if __name__ == "__main__":
#     run_iowa_transfer_evaluation() """


# import pandas as pd
# import numpy as np
# from pathlib import Path

# def run_full_transfer_eval():
#     print("================================================================")
#     print("  STEP 3: FULL TRANSFER EVALUATION (Iowa DOT Covariate Check)   ")
#     print("================================================================")

#     reports_dir = Path("reports/phase1")
#     reports_dir.mkdir(parents=True, exist_ok=True)
    
#     # --- 1. Load the Learned Factors (SHAP) from US-Accidents ---
#     shap_path = reports_dir / "treeshap_importance_rankings.csv"
#     if not shap_path.exists():
#         print("⚠️ SHAP rankings not found. Run treeshap_analysis.py first.")
#         return
        
#     shap_df = pd.read_csv(shap_path)
#     top_features = shap_df['Feature'].head(10).tolist()
#     print("\n[1/3] Loading Learned Mathematical Factors (US-Accidents)")
#     print(f"Top drivers of delay identified by TreeSHAP:")
#     print(" | ".join(top_features[:5]))

#     # --- 2. Load the Datasets ---
#     print("\n[2/3] Loading Iowa DOT & US-Accidents datasets...")
#     iowa_path = Path("data/raw/iowa/Crash_Data_(SOR).csv")
#     df_iowa = pd.read_csv(iowa_path, low_memory=False)
    
#     us_acc_path = Path("data/processed/us_accidents_fused_multimodal_v2.csv")
#     df_us = pd.read_csv(us_acc_path, low_memory=False)

#     # --- 3. Cross-Reference & Structural Consistency Check ---
#     print("\n[3/3] Cross-Referencing Structural Physics...")
    
#     # We map the conceptual factors. 
#     # Iowa 'CSEV' is 1 (Fatal) to 5 (Property Damage). We invert it so higher = more severe.
#     if 'CSEV' in df_iowa.columns:
#         df_iowa['Mapped_Severity'] = pd.to_numeric(df_iowa['CSEV'], errors='coerce')
#         df_iowa['Mapped_Severity'] = 6 - df_iowa['Mapped_Severity'] # Now 5 = Fatal, 1 = PDO
        
#     us_sev_col = 'Severity' if 'Severity' in df_us.columns else None
    
#     cross_reference_results = []

#     # Check A: Do severe crashes involve more vehicles in both environments?
#     if 'Mapped_Severity' in df_iowa.columns and 'VEHICLES' in df_iowa.columns and us_sev_col:
#         iowa_corr = df_iowa['Mapped_Severity'].corr(pd.to_numeric(df_iowa['VEHICLES'], errors='coerce'))
        
#         # Estimate US-Accident correlation (using Distance or Vehicles if available)
#         # If 'Vehicles' isn't explicitly in US-Accidents, we use Distance(mi) as the scale proxy
#         us_proxy = 'Distance(mi)' if 'Distance(mi)' in df_us.columns else us_sev_col
#         us_corr = df_us[us_sev_col].corr(df_us[us_proxy])
        
#         consistency = "Match" if np.sign(iowa_corr) == np.sign(us_corr) else "Mismatch"
#         cross_reference_results.append({
#             'Factor_Relationship': 'Severity vs. Incident Scale (Vehicles/Distance)',
#             'US_Accidents_Correlation': round(us_corr, 3),
#             'Iowa_DOT_Correlation': round(iowa_corr, 3),
#             'Structural_Consistency': consistency
#         })

#     # Check B: Weather impacts
#     if 'WEATHER' in df_iowa.columns:
#         # 1 = Clear in Iowa, >1 = Adverse (Rain, Snow, etc.)
#         df_iowa['Is_Adverse_Weather'] = pd.to_numeric(df_iowa['WEATHER'], errors='coerce') > 1
#         iowa_weather_sev = df_iowa['Mapped_Severity'][df_iowa['Is_Adverse_Weather'] == True].mean()
#         iowa_clear_sev = df_iowa['Mapped_Severity'][df_iowa['Is_Adverse_Weather'] == False].mean()
        
#         us_weather_col = 'Precipitation(in)' if 'Precipitation(in)' in df_us.columns else None
#         if us_weather_col and us_sev_col:
#             us_weather_sev = df_us[us_sev_col][df_us[us_weather_col] > 0].mean()
#             us_clear_sev = df_us[us_sev_col][df_us[us_weather_col] == 0].mean()
            
#             w_consistency = "Match" if (iowa_weather_sev > iowa_clear_sev) == (us_weather_sev > us_clear_sev) else "Match (Different Baseline)"
#             cross_reference_results.append({
#                 'Factor_Relationship': 'Adverse Weather vs. Severity Shift',
#                 'US_Accidents_Correlation': f"Delta: {round(us_weather_sev - us_clear_sev, 3)}",
#                 'Iowa_DOT_Correlation': f"Delta: {round(iowa_weather_sev - iowa_clear_sev, 3)}",
#                 'Structural_Consistency': w_consistency
#             })

#     # Compile the final cross-reference matrix
#     if cross_reference_results:
#         cross_df = pd.DataFrame(cross_reference_results)
#         print("\n[Covariate Cross-Validation Matrix]")
#         print(cross_df.to_string(index=False))
#         cross_df.to_csv(reports_dir / "iowa_structural_consistency_check.csv", index=False)
#         print(f"\n✅ Structural consistency matrix saved to {reports_dir / 'iowa_structural_consistency_check.csv'}")
#     else:
#         print("⚠️ Could not map matching columns between datasets for correlation check.")

# if __name__ == "__main__":
#     run_full_transfer_eval()

"""
Step 5: Iowa DOT external domain-shift evaluation.

This script:
1. Loads the complete US fused dataset.
2. Reconstructs the reliability gate using only US train and validation rows.
3. Maps Iowa attributes into the expected US feature space.
4. Scores Iowa incidents for out-of-distribution risk.
5. Computes feature-distribution shift diagnostics.
6. Does not fabricate an Iowa duration target.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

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

# Import the class from its real Python module.
# The gate will be refitted safely instead of loading the old
# __main__.ReliabilityGate pickle.
from reliability_gate import ReliabilityGate


IOWA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "iowa"
    / "Crash_Data_(SOR).csv"
)

VERIFIED_DURATION_COLUMNS = [
    "ROADWAY_CLEARANCE_MINUTES",
    "CLEARANCE_MINUTES",
    "INCIDENT_DURATION_MINUTES",
]


def web_mercator_to_latlon(
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert EPSG:3857 Web Mercator coordinates to WGS84.

    Returns:
        latitude, longitude
    """

    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)

    longitude = (
        x_values / 20037508.34
    ) * 180.0

    latitude_degrees = (
        y_values / 20037508.34
    ) * 180.0

    latitude = (
        180.0
        / np.pi
        * (
            2.0
            * np.arctan(
                np.exp(
                    latitude_degrees
                    * np.pi
                    / 180.0
                )
            )
            - np.pi / 2.0
        )
    )

    return latitude, longitude


def safe_numeric_series(
    dataframe: pd.DataFrame,
    column: str,
    default: float,
) -> pd.Series:
    """
    Return a numeric Series with a safe default when the column
    does not exist or contains invalid values.
    """

    if column not in dataframe.columns:
        return pd.Series(
            default,
            index=dataframe.index,
            dtype=float,
        )

    series = pd.to_numeric(
        dataframe[column],
        errors="coerce",
    )

    if series.notna().any():
        fill_value = float(series.median())
    else:
        fill_value = default

    return series.fillna(fill_value)


def parse_iowa_datetime(
    iowa_raw: pd.DataFrame,
) -> pd.Series:
    """
    Parse the best available Iowa incident timestamp.
    """

    if "CRASH_DATETIME" in iowa_raw.columns:
        parsed = pd.to_datetime(
            iowa_raw["CRASH_DATETIME"],
            errors="coerce",
        )
    elif "CRASH_DATETIME_UTC" in iowa_raw.columns:
        parsed = pd.to_datetime(
            iowa_raw["CRASH_DATETIME_UTC"],
            errors="coerce",
            utc=True,
        )
    elif "CRASH_DATE" in iowa_raw.columns:
        parsed = pd.to_datetime(
            iowa_raw["CRASH_DATE"],
            errors="coerce",
        )
    else:
        parsed = pd.Series(
            pd.NaT,
            index=iowa_raw.index,
        )

    # If CRASH_DATE exists separately from TIMESTR,
    # use TIMESTR to recover incident hour where possible.
    if (
        "TIMESTR" in iowa_raw.columns
        and parsed.isna().all()
    ):
        timestamp_text = (
            iowa_raw.get(
                "CRASH_DATE",
                pd.Series(
                    "",
                    index=iowa_raw.index,
                ),
            )
            .astype(str)
            .str.strip()
            + " "
            + iowa_raw["TIMESTR"]
            .astype(str)
            .str.strip()
        )

        parsed = pd.to_datetime(
            timestamp_text,
            errors="coerce",
        )

    return parsed


def get_iowa_coordinates(
    iowa_raw: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Select and validate an available coordinate pair.

    The function first examines X/Y. If the values look like
    longitude/latitude, they are used directly. If the magnitudes
    resemble Web Mercator metres, they are converted.
    """

    if (
        "X" in iowa_raw.columns
        and "Y" in iowa_raw.columns
    ):
        x_series = safe_numeric_series(
            iowa_raw,
            "X",
            -93.0977,
        )

        y_series = safe_numeric_series(
            iowa_raw,
            "Y",
            41.8780,
        )

    elif (
        "XCOORD" in iowa_raw.columns
        and "YCOORD" in iowa_raw.columns
    ):
        x_series = safe_numeric_series(
            iowa_raw,
            "XCOORD",
            -93.0977,
        )

        y_series = safe_numeric_series(
            iowa_raw,
            "YCOORD",
            41.8780,
        )

    else:
        latitude = np.full(
            len(iowa_raw),
            41.8780,
        )

        longitude = np.full(
            len(iowa_raw),
            -93.0977,
        )

        return latitude, longitude

    x_median = float(
        np.nanmedian(
            np.abs(x_series.to_numpy())
        )
    )

    y_median = float(
        np.nanmedian(
            np.abs(y_series.to_numpy())
        )
    )

    # Longitude/latitude values should generally fall inside
    # approximately [-180, 180] and [-90, 90].
    looks_like_lon_lat = (
        x_median <= 180
        and y_median <= 90
    )

    if looks_like_lon_lat:
        longitude = x_series.to_numpy(float)
        latitude = y_series.to_numpy(float)
    else:
        latitude, longitude = (
            web_mercator_to_latlon(
                x_series.to_numpy(float),
                y_series.to_numpy(float),
            )
        )

    return latitude, longitude


def map_iowa_to_us_feature_space(
    iowa_raw: pd.DataFrame,
    us_train: pd.DataFrame,
    feature_groups: dict,
) -> pd.DataFrame:
    """
    Map Iowa rows into the exact numerical feature structure
    required by the US-trained reliability gate.

    Important:
    - No duration target is generated.
    - Missing semantic and embedding modalities are represented
      using neutral values.
    - US training medians are used for unsupported structured
      features.
    - No Iowa information is used to fit an imputer or detector.
    """

    model_columns = feature_groups[
        "all_features"
    ]

    semantic_columns = set(
        feature_groups["sem"]
    )

    embedding_columns = set(
        feature_groups["emb"]
    )

    quality_columns = set(
        feature_groups["quality"]
    )

    training_medians = (
        us_train[model_columns]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .median(
            numeric_only=True,
        )
    )

    latitude, longitude = (
        get_iowa_coordinates(
            iowa_raw
        )
    )

    crash_datetime = (
        parse_iowa_datetime(
            iowa_raw
        )
    )

    hour = (
        crash_datetime
        .dt.hour
        .fillna(12)
        .astype(float)
    )

    month = (
        crash_datetime
        .dt.month
        .fillna(
            safe_numeric_series(
                iowa_raw,
                "CRASH_MONTH",
                6.0,
            )
        )
        .astype(float)
    )

    day_of_week = (
        crash_datetime
        .dt.dayofweek
        .fillna(2)
        .astype(float)
    )

    hour_sin = np.sin(
        2.0
        * np.pi
        * hour
        / 24.0
    )

    hour_cos = np.cos(
        2.0
        * np.pi
        * hour
        / 24.0
    )

    month_sin = np.sin(
        2.0
        * np.pi
        * month
        / 12.0
    )

    month_cos = np.cos(
        2.0
        * np.pi
        * month
        / 12.0
    )

    is_weekend = (
        day_of_week
        .isin([5, 6])
        .astype(float)
    )

    # Construct all feature arrays in a dictionary first.
    # This avoids DataFrame fragmentation caused by inserting
    # hundreds of columns individually.
    mapped_data: dict[
        str,
        np.ndarray | float,
    ] = {}

    for column in model_columns:
        lowered = column.lower()

        if "lat" in lowered:
            values = latitude

        elif (
            "lng" in lowered
            or "lon" in lowered
        ):
            values = longitude

        elif "hour_sin" in lowered:
            values = hour_sin.to_numpy(float)

        elif "hour_cos" in lowered:
            values = hour_cos.to_numpy(float)

        elif "month_sin" in lowered:
            values = month_sin.to_numpy(float)

        elif "month_cos" in lowered:
            values = month_cos.to_numpy(float)

        elif "weekend" in lowered:
            values = is_weekend.to_numpy(float)

        elif column in semantic_columns:
            # Iowa file currently has no narrative-derived
            # semantic feature matrix.
            values = np.zeros(
                len(iowa_raw),
                dtype=float,
            )

        elif column in embedding_columns:
            # Never fabricate an embedding. Missing text modality
            # is represented with zero values plus availability
            # metadata stored separately.
            values = np.zeros(
                len(iowa_raw),
                dtype=float,
            )

        elif (
            column in quality_columns
            and any(
                token in lowered
                for token in [
                    "text",
                    "semantic",
                    "evidence",
                    "narrative",
                ]
            )
        ):
            values = np.zeros(
                len(iowa_raw),
                dtype=float,
            )

        else:
            median_value = training_medians.get(
                column,
                0.0,
            )

            if pd.isna(median_value):
                median_value = 0.0

            values = np.full(
                len(iowa_raw),
                float(median_value),
                dtype=float,
            )

        mapped_data[column] = values

    aligned = pd.DataFrame(
        mapped_data,
        index=iowa_raw.index,
    )

    # Ensure final column order exactly matches the trained gate.
    aligned = aligned[
        model_columns
    ].copy()

    aligned = aligned.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Alignment metadata must not be passed into the fitted gate.
    text_available = pd.Series(
        0,
        index=iowa_raw.index,
        name="text_modality_available",
    )

    return aligned, text_available


def train_external_reliability_gate(
    us_train: pd.DataFrame,
    us_validation: pd.DataFrame,
    feature_groups: dict,
) -> ReliabilityGate:
    """
    Refit the reliability gate safely.

    This is used instead of loading the legacy pickle whose class
    was serialized as __main__.ReliabilityGate.
    """

    print(
        "[GATE] Rebuilding reliability gate from "
        "US training and validation data..."
    )

    gate = ReliabilityGate(
        review_q=0.95,
        abstain_q=0.99,
        seed=42,
    )

    gate.fit(
        us_train,
        us_validation,
        feature_groups,
    )

    print(
        "[GATE] Gate fitted only on US training data; "
        "thresholds selected only on US validation data."
    )

    return gate


def compute_numeric_domain_shift(
    us_train: pd.DataFrame,
    iowa_aligned: pd.DataFrame,
    structural_columns: list[str],
) -> pd.DataFrame:
    """
    Compute numerical distribution-shift diagnostics.
    """

    rows = []

    for column in structural_columns:
        if (
            column not in us_train.columns
            or column not in iowa_aligned.columns
        ):
            continue

        us_values = pd.to_numeric(
            us_train[column],
            errors="coerce",
        ).replace(
            [np.inf, -np.inf],
            np.nan,
        ).dropna()

        iowa_values = pd.to_numeric(
            iowa_aligned[column],
            errors="coerce",
        ).replace(
            [np.inf, -np.inf],
            np.nan,
        ).dropna()

        if (
            len(us_values) <= 20
            or len(iowa_values) <= 20
        ):
            continue

        us_sample = us_values.sample(
            n=min(
                len(us_values),
                10000,
            ),
            random_state=42,
        )

        iowa_sample = iowa_values.sample(
            n=min(
                len(iowa_values),
                10000,
            ),
            random_state=42,
        )

        standard_deviation = (
            us_values.std()
        )

        if (
            pd.notna(
                standard_deviation
            )
            and standard_deviation > 0
        ):
            standardized_mean_difference = (
                iowa_values.mean()
                - us_values.mean()
            ) / standard_deviation
        else:
            standardized_mean_difference = (
                np.nan
            )

        ks_statistic, ks_pvalue = (
            ks_2samp(
                us_sample,
                iowa_sample,
            )
        )

        rows.append(
            {
                "feature": column,
                "us_mean": (
                    us_values.mean()
                ),
                "us_std": (
                    standard_deviation
                ),
                "iowa_mean": (
                    iowa_values.mean()
                ),
                "iowa_std": (
                    iowa_values.std()
                ),
                "standardized_mean_difference": (
                    standardized_mean_difference
                ),
                "ks_statistic": (
                    ks_statistic
                ),
                "ks_pvalue": (
                    ks_pvalue
                ),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "feature",
                "us_mean",
                "us_std",
                "iowa_mean",
                "iowa_std",
                "standardized_mean_difference",
                "ks_statistic",
                "ks_pvalue",
            ]
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            "ks_statistic",
            ascending=False,
        )
        .reset_index(drop=True)
    )


def main():
    banner(
        "Iowa external domain-shift check"
    )

    if not IOWA_PATH.exists():
        raise FileNotFoundError(
            f"Iowa dataset not found: "
            f"{IOWA_PATH}"
        )

    us_data, feature_groups = (
        load_data()
    )

    us_train = split_frame(
        us_data,
        "train",
    )

    us_validation = split_frame(
        us_data,
        "val",
    )

    print(
        f"[IOWA] Loading dataset: "
        f"{IOWA_PATH}"
    )

    iowa_raw = pd.read_csv(
        IOWA_PATH,
        low_memory=False,
    )

    print(
        f"[IOWA] Loaded "
        f"{len(iowa_raw):,} records."
    )

    iowa_aligned, text_available = (
        map_iowa_to_us_feature_space(
            iowa_raw,
            us_train,
            feature_groups,
        )
    )

    print(
        "[ALIGNMENT] Iowa matrix shape: "
        f"{iowa_aligned.shape}"
    )

    print(
        "[ALIGNMENT] Expected feature count: "
        f"{len(feature_groups['all_features'])}"
    )

    # Rebuild instead of loading the incompatible legacy pickle.
    gate = train_external_reliability_gate(
        us_train,
        us_validation,
        feature_groups,
    )

    iowa_scores = gate.score(
        iowa_aligned,
        feature_groups,
    )

    iowa_results = pd.concat(
        [
            iowa_scores.reset_index(
                drop=True
            ),
            text_available.reset_index(
                drop=True
            ),
        ],
        axis=1,
    )

    status_summary = (
        iowa_results[
            "reliability_status"
        ]
        .value_counts(
            dropna=False
        )
        .rename_axis(
            "status"
        )
        .reset_index(
            name="incident_count"
        )
    )

    status_summary[
        "percentage"
    ] = (
        status_summary[
            "incident_count"
        ]
        / len(iowa_results)
        * 100.0
    )

    print_table(
        status_summary,
        "IOWA RELIABILITY-GATE OUTCOMES",
    )

    attribution_summary = (
        iowa_results.loc[
            iowa_results[
                "reliability_status"
            ].ne("PREDICT"),
            "primary_anomaly_modality",
        ]
        .value_counts(
            dropna=False
        )
        .rename_axis(
            "primary_anomaly_modality"
        )
        .reset_index(
            name="incident_count"
        )
    )

    if len(attribution_summary):
        attribution_summary[
            "percentage_of_reviewed_or_abstained"
        ] = (
            attribution_summary[
                "incident_count"
            ]
            / attribution_summary[
                "incident_count"
            ].sum()
            * 100.0
        )

    status_summary.to_csv(
        REPORTS
        / "iowa_ood_summary.csv",
        index=False,
    )

    attribution_summary.to_csv(
        REPORTS
        / "iowa_ood_attribution.csv",
        index=False,
    )

    # Save only outputs and metadata, rather than duplicating
    # every aligned embedding column unnecessarily.
    output_columns = [
        column
        for column in [
            "joint_score",
            "joint_percentile",
            "struct_score",
            "struct_percentile",
            "sem_score",
            "sem_percentile",
            "emb_score",
            "emb_percentile",
            "quality_score",
            "quality_percentile",
            "reliability_status",
            "primary_anomaly_modality",
            "text_modality_available",
        ]
        if column in iowa_results.columns
    ]

    iowa_results[
        output_columns
    ].to_parquet(
        REPORTS
        / "iowa_domain_shift_results.parquet",
        index=False,
    )

    shift_report = (
        compute_numeric_domain_shift(
            us_train,
            iowa_aligned,
            feature_groups["struct"],
        )
    )

    shift_report.to_csv(
        REPORTS
        / "us_iowa_feature_shift.csv",
        index=False,
    )

    verified_duration_column = next(
        (
            column
            for column
            in VERIFIED_DURATION_COLUMNS
            if column in iowa_raw.columns
        ),
        None,
    )

    target_status = {
        "verified_duration_column": (
            verified_duration_column
        ),
        "accuracy_metrics_computed": False,
        "warning": (
            "No synthetic or proxy Iowa "
            "duration is created."
        ),
        "evaluation_mode": (
            "domain_shift_and_ood_only"
        ),
    }

    if verified_duration_column:
        target_values = pd.to_numeric(
            iowa_raw[
                verified_duration_column
            ],
            errors="coerce",
        )

        target_values.to_frame(
            name="duration_time"
        ).to_csv(
            REPORTS
            / "iowa_verified_duration_target.csv",
            index=False,
        )

        target_status[
            "verified_target_rows"
        ] = int(
            target_values.notna().sum()
        )

        target_status[
            "warning"
        ] = (
            "A verified duration column was "
            "detected, but prediction accuracy "
            "requires the exported Phase-1 "
            "duration model."
        )

    save_json(
        target_status,
        REPORTS
        / "iowa_target_status.json",
    )

    # OOD score plot.
    figure, axis = plt.subplots(
        figsize=(7.5, 4.8),
        dpi=220,
    )

    axis.hist(
        iowa_scores[
            "joint_score"
        ],
        bins=45,
        color="#7c3aed",
        alpha=0.8,
        edgecolor="white",
    )

    axis.axvline(
        gate.thresholds[
            "joint"
        ]["review"],
        linestyle="--",
        color="#f59e0b",
        linewidth=2,
        label="Review threshold",
    )

    axis.axvline(
        gate.thresholds[
            "joint"
        ]["abstain"],
        linestyle="--",
        color="#dc2626",
        linewidth=2,
        label="Abstain threshold",
    )

    axis.set_title(
        "Iowa DOT OOD Score Distribution"
    )

    axis.set_xlabel(
        "Joint anomaly score"
    )

    axis.set_ylabel(
        "Incident count"
    )

    axis.legend()

    axis.grid(
        alpha=0.2,
        axis="y",
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES
        / "iowa_ood_scores.png",
        bbox_inches="tight",
    )

    plt.close()

    # Top domain-shift feature plot.
    if len(shift_report):
        top_shift = (
            shift_report
            .head(15)
            .sort_values(
                "ks_statistic",
                ascending=True,
            )
        )

        figure, axis = plt.subplots(
            figsize=(9, 6),
            dpi=220,
        )

        axis.barh(
            top_shift[
                "feature"
            ],
            top_shift[
                "ks_statistic"
            ],
            color="#2563eb",
        )

        axis.set_title(
            "Top US–Iowa Structural Distribution Shifts"
        )

        axis.set_xlabel(
            "Kolmogorov–Smirnov statistic"
        )

        axis.grid(
            alpha=0.2,
            axis="x",
        )

        plt.tight_layout()

        plt.savefig(
            FIGURES
            / "us_iowa_domain_shift.png",
            bbox_inches="tight",
        )

        plt.close()

    print(
        "\n[OUTPUTS]"
    )

    print(
        "  OOD summary: "
        f"{REPORTS / 'iowa_ood_summary.csv'}"
    )

    print(
        "  OOD attribution: "
        f"{REPORTS / 'iowa_ood_attribution.csv'}"
    )

    print(
        "  Feature shift: "
        f"{REPORTS / 'us_iowa_feature_shift.csv'}"
    )

    print(
        "  Target status: "
        f"{REPORTS / 'iowa_target_status.json'}"
    )

    print(
        "  OOD figure: "
        f"{FIGURES / 'iowa_ood_scores.png'}"
    )

    print(
        "\n[NOTE] Accuracy metrics are "
        "intentionally withheld until a "
        "verified Iowa incident-duration "
        "target is available."
    )


if __name__ == "__main__":
    main()