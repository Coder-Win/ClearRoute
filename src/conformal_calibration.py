# import pandas as pd
# import numpy as np
# from pathlib import Path

# def run_calibration():
#     print("================================================================")
#     print("  STEP 4: CONFORMAL CALIBRATION (MoE Point Prediction Bounds)   ")
#     print("================================================================")
    
#     input_path = Path("data/processed/merged_duration_outputs.csv")
#     if not input_path.exists():
#         raise FileNotFoundError(f"Missing {input_path}. Run generate_merged_predictions.py first.")
        
#     df = pd.read_csv(input_path)
#     target = 'reported_duration_minutes'
#     pred_col = 'MoE_Expected'

#     # 1. Isolate the Calibration Split to strictly prevent Data Leakage
#     df_calib = df[df['Data_Split'] == 'Calibration'].copy()
#     df_test = df[df['Data_Split'] == 'Test'].copy()

#     print(f"[Calibration Phase]")
#     print(f"  -> Extracting Absolute Residuals from {len(df_calib)} Calibration samples...")
    
#     # Calculate absolute residuals for the MoE point predictions
#     residuals = np.abs(df_calib[target] - df_calib[pred_col])
    
#     # Conformal Math: Calculate the exact quantile shift needed for 60% coverage (UPDATED for Routing)
#     target_coverage = 0.60
#     n = len(residuals)
    
#     # Finite-sample correction factor for split conformal prediction: (n+1)/n
#     q_level = min(1.0, np.ceil((n + 1) * target_coverage) / n)
#     q_shift = np.quantile(residuals, q_level)

#     print(f"  -> Conformal Shift Margin Calculated: ±{q_shift:.2f} mins")

#     # 2. Apply the mathematically guaranteed bounds blindly to the unseen Test Set
#     print(f"\n[Test Phase - Independent Evaluation]")
#     print(f"  -> Applying ±{q_shift:.2f} min bounds to {len(df_test)} unseen Test samples...")
    
#     df_test['Calibrated_Q10'] = np.maximum(1.0, df_test[pred_col] - q_shift)
#     df_test['Calibrated_Q90'] = np.clip(df_test[pred_col] + q_shift, 1.0, 1440.0)

#     # 3. Evaluate the exact Coverage
#     cal_covered = (df_test[target] >= df_test['Calibrated_Q10']) & (df_test[target] <= df_test['Calibrated_Q90'])
#     cal_picp = cal_covered.mean() * 100
#     cal_mpiw = (df_test['Calibrated_Q90'] - df_test['Calibrated_Q10']).mean()

#     print(f"\n[Conformal-Calibrated Bounds (Test Set)]")
#     print(f"  Target Coverage (PICP) : {target_coverage * 100:.2f}%")
#     print(f"  Actual Test PICP       : {cal_picp:.2f}%")
#     print(f"  Calibrated MPIW        : {cal_mpiw:.2f} mins")

#     reports_dir = Path("reports/phase1")
#     reports_dir.mkdir(parents=True, exist_ok=True)

#     calibration_metrics = pd.DataFrame([{
#         'Method': 'MoE Conformal-Calibrated Bounds',
#         'Target_PICP_Pct': target_coverage * 100,
#         'Actual_Test_PICP_Pct': cal_picp,
#         'MPIW_Width_Mins': cal_mpiw
#     }])
#     calibration_metrics.to_csv(reports_dir / "conformal_calibration_metrics.csv", index=False)

#     # Save final payload for the Reliability Gate (Box 6)
#     output_path = Path("data/processed/merged_calibrated_outputs.csv")
#     df_test.to_csv(output_path, index=False)
#     print(f"\n✅ Step 4 complete. Calibrated Test predictions saved to {output_path}")

# if __name__ == "__main__":
#     run_calibration()



"""Leakage-safe CQR, survival-horizon calibration, and one-sided survival bounds."""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.impute import SimpleImputer
from catboost import CatBoostRegressor
import xgboost as xgb
from utils_reliability import *

COVERAGE = 0.80
AFT_DISTRIBUTION = "logistic"
AFT_SCALE = 0.82
HORIZONS = [30, 60, 120, 240]

def clean_features(train, validation, full, columns):
    imputer = SimpleImputer(strategy="median")
    train_array = imputer.fit_transform(train[columns].replace([np.inf, -np.inf], np.nan))
    validation_array = imputer.transform(validation[columns].replace([np.inf, -np.inf], np.nan))
    full_array = imputer.transform(full[columns].replace([np.inf, -np.inf], np.nan))
    return train_array.astype(np.float32), validation_array.astype(np.float32), full_array.astype(np.float32)

def complete_prediction_columns(frame):
    required = ["pred_q10", "pred_q50", "pred_q90", "pred_aft_time"]
    return all(column in frame.columns and frame[column].notna().all() for column in required)

def ensure_predictions(frame, groups):
    if complete_prediction_columns(frame):
        print("[INFO] Complete existing Q10/Q50/Q90/AFT predictions found; retraining skipped.")
        return frame

    features = groups["all_features"]
    train = split_frame(frame, "train")
    validation = split_frame(frame, "val")
    exact_mask = train["event_observed"].eq(1).to_numpy()
    observed_count = int(exact_mask.sum())
    print(f"[TRAIN AUDIT] Train rows={len(train):,}; exact quantile labels={observed_count:,}")
    if observed_count == 0:
        raise ValueError(
            "No exact training outcomes remain. This usually means an old is_censored/event_observed "
            "column incorrectly marked every US-Accidents row as censored. Replace utils_reliability.py "
            "with the corrected version supplied with this script."
        )
    if observed_count < 100:
        raise ValueError(f"Only {observed_count} exact training labels are available; at least 100 are required.")

    x_train, x_validation, x_all = clean_features(train, validation, frame, features)
    y_train = train["duration_time"].to_numpy(float)

    for alpha, output_column in [(0.10, "pred_q10"), (0.50, "pred_q50"), (0.90, "pred_q90")]:
        model = CatBoostRegressor(
            iterations=500, depth=6, learning_rate=0.04,
            loss_function=f"Quantile:alpha={alpha}",
            random_seed=42, verbose=False, allow_writing_files=False,
        )
        model.fit(x_train[exact_mask], y_train[exact_mask])
        frame[output_column] = np.maximum(1.0, model.predict(x_all))

    sorted_quantiles = np.sort(frame[["pred_q10", "pred_q50", "pred_q90"]].to_numpy(float), axis=1)
    frame[["pred_q10", "pred_q50", "pred_q90"]] = sorted_quantiles

    dtrain = xgb.DMatrix(x_train, feature_names=features)
    dvalidation = xgb.DMatrix(x_validation, feature_names=features)
    dtrain.set_float_info("label_lower_bound", train["time_lower"].to_numpy(float))
    dtrain.set_float_info("label_upper_bound", train["time_upper"].to_numpy(float))
    dvalidation.set_float_info("label_lower_bound", validation["time_lower"].to_numpy(float))
    dvalidation.set_float_info("label_upper_bound", validation["time_upper"].to_numpy(float))
    parameters = {
        "objective": "survival:aft", "eval_metric": "aft-nloglik",
        "tree_method": "hist", "aft_loss_distribution": AFT_DISTRIBUTION,
        "aft_loss_distribution_scale": AFT_SCALE, "max_depth": 5,
        "eta": 0.04, "subsample": 0.85, "colsample_bytree": 0.85,
        "lambda": 1.0, "alpha": 0.02, "seed": 42,
    }
    aft_model = xgb.train(
        parameters, dtrain, num_boost_round=3000,
        evals=[(dvalidation, "validation")],
        early_stopping_rounds=75, verbose_eval=False,
    )
    frame["pred_aft_time"] = np.maximum(
        1.0, aft_model.predict(xgb.DMatrix(x_all, feature_names=features))
    )
    return frame

def cqr_adjustment(calibration):
    exact = calibration[calibration["event_observed"].eq(1)].copy()
    exact = exact.dropna(subset=["duration_time", "pred_q10", "pred_q90"])
    if len(exact) < 100:
        raise ValueError(f"Too few exact calibration outcomes for CQR: {len(exact)}")
    scores = np.maximum(
        exact["pred_q10"].to_numpy() - exact["duration_time"].to_numpy(),
        exact["duration_time"].to_numpy() - exact["pred_q90"].to_numpy(),
    )
    q_hat, rank = finite_sample_quantile(scores, COVERAGE)
    return q_hat, rank, scores

def survival_probability(horizon, predicted_time, sigma=AFT_SCALE):
    location = np.log(np.maximum(np.asarray(predicted_time, float), 1e-9))
    z_score = (np.log(float(horizon)) - location) / sigma
    return 1.0 / (1.0 + np.exp(np.clip(z_score, -50, 50)))

def horizon_labels(frame, horizon):
    exact = frame["event_observed"].eq(1)
    known_active = (~exact) & (frame["time_lower"] >= horizon)
    usable = exact | known_active
    labels = np.where(exact, frame["duration_time"] > horizon, True).astype(int)
    return usable.to_numpy(), labels

def main():
    banner("Conformal calibration and survival reliability")
    frame, groups = load_data()
    frame = ensure_predictions(frame, groups)
    calibration = split_frame(frame, "calib")
    test = split_frame(frame, "test")

    q_hat, rank, scores = cqr_adjustment(calibration)
    for subset in (calibration, test):
        raw_lower = subset["pred_q10"].to_numpy(float) - q_hat
        raw_upper = subset["pred_q90"].to_numpy(float) + q_hat
        subset["cal_q10"] = np.maximum(1.0, np.minimum(raw_lower, raw_upper))
        subset["cal_q90"] = np.maximum(subset["cal_q10"], np.maximum(raw_lower, raw_upper))

    metric_rows = []
    for split_name, subset in [("calibration", calibration), ("test", test)]:
        exact = subset[subset["event_observed"].eq(1)]
        for method, lower, upper in [
            ("raw", "pred_q10", "pred_q90"),
            ("global_cqr", "cal_q10", "cal_q90"),
        ]:
            metric_rows.append({
                "split": split_name, "method": method,
                **interval_metrics(exact["duration_time"], exact[lower], exact[upper], COVERAGE),
            })
    metrics = pd.DataFrame(metric_rows)
    print_table(metrics, "RAW VS CALIBRATED INTERVAL METRICS")
    metrics.to_csv(REPORTS / "calibration_metrics.csv", index=False)
    pd.DataFrame({"nonconformity": scores}).to_csv(REPORTS / "nonconformity_scores.csv", index=False)
    test.to_parquet(REPORTS / "calibrated_test_predictions.parquet", index=False)
    save_json({
        "coverage_target": COVERAGE, "q_hat_minutes": q_hat,
        "finite_sample_rank": rank,
        "calibration_exact_n": int(calibration["event_observed"].sum()),
    }, REPORTS / "conformal_config.json")

    split_summary = []
    for split_name in ["train", "val", "calib", "test"]:
        subset = split_frame(frame, split_name)
        split_summary.append({
            "split": split_name, "rows": len(subset),
            "exact": int(subset["event_observed"].sum()),
            "right_censored": int((1-subset["event_observed"]).sum()),
            "median_time": subset["duration_time"].median(),
            "q90_time": subset["duration_time"].quantile(.9),
        })
    pd.DataFrame(split_summary).to_csv(REPORTS / "split_summary.csv", index=False)

    horizon_rows = []
    figure, axes = plt.subplots(1, len(HORIZONS), figsize=(16, 3.7), dpi=220)
    for axis, horizon in zip(axes, HORIZONS):
        usable, labels = horizon_labels(test, horizon)
        probabilities = survival_probability(horizon, test.loc[usable, "pred_aft_time"])
        usable_labels = labels[usable]
        if len(probabilities) == 0 or len(np.unique(usable_labels)) < 2:
            axis.set_title(f"{horizon} min: insufficient classes")
            continue
        observed_fraction, predicted_mean = calibration_curve(
            usable_labels, probabilities, n_bins=8, strategy="quantile"
        )
        axis.plot([0,1], [0,1], "--", color="gray")
        axis.plot(predicted_mean, observed_fraction, "o-")
        axis.set_title(f"{horizon} min")
        axis.set_xlabel("Predicted persistence")
        axis.set_ylabel("Observed persistence")
        horizon_rows.append({
            "horizon_min": horizon, "n": len(probabilities),
            "brier": brier_score_loss(usable_labels, probabilities),
            "mean_predicted": probabilities.mean(),
            "observed_rate": usable_labels.mean(),
        })
    plt.tight_layout()
    plt.savefig(FIGURES / "survival_reliability_by_horizon.png", bbox_inches="tight")
    plt.close()
    pd.DataFrame(horizon_rows).to_csv(REPORTS / "survival_calibration_by_horizon.csv", index=False)

    exact_calibration = calibration[calibration["event_observed"].eq(1)].dropna(subset=["pred_aft_time"])
    lower_scores = np.log(np.maximum(exact_calibration["pred_aft_time"], 1e-9)) - np.log(exact_calibration["duration_time"])
    lower_q, lower_rank = finite_sample_quantile(lower_scores, COVERAGE)
    test["survival_time_lower_bound"] = np.maximum(1.0, test["pred_aft_time"] * np.exp(-lower_q))
    exact_test = test[test["event_observed"].eq(1)]
    lower_coverage = (exact_test["duration_time"] >= exact_test["survival_time_lower_bound"]).mean()
    pd.DataFrame([{
        "method": "split_conformal_one_sided_exact_outcomes",
        "target_coverage": COVERAGE, "q_log": lower_q,
        "rank": lower_rank, "test_lower_bound_coverage": lower_coverage,
    }]).to_csv(REPORTS / "survival_lower_bound_metrics.csv", index=False)

    figure, axis = plt.subplots(figsize=(7,4.5), dpi=220)
    axis.hist(scores, bins=45, color="#2563eb", alpha=.8)
    axis.axvline(q_hat, color="#dc2626", linestyle="--", label=f"q-hat={q_hat:.2f}")
    axis.set_title("Calibration nonconformity scores")
    axis.set_xlabel("Minutes")
    axis.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "nonconformity_histogram.png")
    plt.close()

    exact_test = exact_test.sort_values("pred_q50")
    if len(exact_test):
        sample_positions = np.linspace(0, len(exact_test)-1, min(100, len(exact_test)), dtype=int)
        sample = exact_test.iloc[sample_positions]
        x_axis = np.arange(len(sample))
        figure, axis = plt.subplots(figsize=(11,5), dpi=220)
        axis.fill_between(x_axis, sample["cal_q10"], sample["cal_q90"], alpha=.25, label="Calibrated 80% interval")
        axis.plot(x_axis, sample["pred_q50"], label="Q50")
        axis.scatter(x_axis, sample["duration_time"], s=12, c="#dc2626", label="Observed")
        axis.set_yscale("log")
        axis.set_title("Calibrated prediction intervals on blind test incidents")
        axis.legend()
        plt.tight_layout()
        plt.savefig(FIGURES / "individual_interval_examples.png")
        plt.close()

    figure, axis = plt.subplots(figsize=(6,4.5), dpi=220)
    for _, row in metrics[metrics["split"].eq("test")].iterrows():
        axis.scatter(row["mpiw"], row["picp"], label=row["method"], s=90)
    axis.axhline(COVERAGE, linestyle="--", color="gray")
    axis.set_xlabel("Mean interval width (min)")
    axis.set_ylabel("Empirical coverage")
    axis.set_title("Coverage-width trade-off")
    axis.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "coverage_width_tradeoff.png")
    plt.close()
    print(f"[OK] q-hat={q_hat:.3f} minutes; outputs saved to {REPORTS}")

if __name__ == "__main__":
    main()
