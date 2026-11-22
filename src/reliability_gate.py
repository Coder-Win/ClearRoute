"""Multimodal Isolation-Forest + Predictive-Uncertainty reliability gate."""
from __future__ import annotations
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from utils_reliability import *


class ReliabilityGate:
    def __init__(self, review_q=0.85, abstain_q=0.95, uncertainty_weight=0.65, seed=42):
        self.review_q = review_q
        self.abstain_q = abstain_q
        self.uncertainty_weight = uncertainty_weight
        self.seed = seed
        self.imputers = {}
        self.models = {}
        self.val_scores = {}
        self.thresholds = {}
        self.val_width_dist = None

    def _extract_uncertainty_width(self, frame: pd.DataFrame) -> np.ndarray | None:
        if "cal_q90" in frame.columns and "cal_q10" in frame.columns:
            w = (frame["cal_q90"] - frame["cal_q10"]).to_numpy(float)
            if np.isfinite(w).any():
                return np.nan_to_num(w, nan=float(np.nanmedian(w)))
        if "pred_q90" in frame.columns and "pred_q10" in frame.columns:
            w = (frame["pred_q90"] - frame["pred_q10"]).to_numpy(float)
            if np.isfinite(w).any():
                return np.nan_to_num(w, nan=float(np.nanmedian(w)))
        if "pred_q50" in frame.columns and frame["pred_q50"].notna().any():
            p = frame["pred_q50"].to_numpy(float)
            return np.nan_to_num(p, nan=float(np.nanmedian(p)))
        return None

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, groups: dict):
        mods = {
            "joint": groups["all_features"],
            "struct": groups["struct"],
            "sem": groups["sem"],
            "emb": groups["emb"],
            "quality": groups["quality"],
        }
        for name, cols in mods.items():
            if not cols:
                continue
            imp = SimpleImputer(strategy="median").fit(
                train[cols].replace([np.inf, -np.inf], np.nan)
            )
            X = imp.transform(train[cols].replace([np.inf, -np.inf], np.nan))
            V = imp.transform(val[cols].replace([np.inf, -np.inf], np.nan))
            model = IsolationForest(
                n_estimators=400,
                max_samples=min(2048, len(train)),
                max_features=1.0,
                contamination="auto",
                random_state=self.seed,
                n_jobs=-1,
            ).fit(X)
            s = -model.decision_function(V)
            self.imputers[name] = imp
            self.models[name] = model
            self.val_scores[name] = np.sort(s)
            self.thresholds[name] = {
                "review": float(np.quantile(s, self.review_q)),
                "abstain": float(np.quantile(s, self.abstain_q)),
            }

        # Calibrate composite selective-risk score on validation set
        val_joint_s = -self.models["joint"].decision_function(
            self.imputers["joint"].transform(
                val[groups["all_features"]].replace([np.inf, -np.inf], np.nan)
            )
        )
        val_ood_pct = (
            100.0
            * np.searchsorted(self.val_scores["joint"], val_joint_s, side="right")
            / len(self.val_scores["joint"])
        )
        val_w = self._extract_uncertainty_width(val)
        if val_w is not None:
            self.val_width_dist = np.sort(val_w)
            val_w_pct = (
                100.0
                * np.searchsorted(self.val_width_dist, val_w, side="right")
                / len(self.val_width_dist)
            )
            composite = (
                1.0 - self.uncertainty_weight
            ) * val_ood_pct + self.uncertainty_weight * val_w_pct
        else:
            composite = val_ood_pct

        self.val_scores["composite"] = np.sort(composite)
        self.thresholds["composite"] = {
            "review": float(np.quantile(composite, self.review_q)),
            "abstain": float(np.quantile(composite, self.abstain_q)),
        }
        return self

    def score(self, frame: pd.DataFrame, groups: dict) -> pd.DataFrame:
        mods = {
            "joint": groups["all_features"],
            "struct": groups["struct"],
            "sem": groups["sem"],
            "emb": groups["emb"],
            "quality": groups["quality"],
        }
        out = pd.DataFrame(index=frame.index)
        for name, cols in mods.items():
            if name not in self.models:
                continue
            X_clean = frame[cols].replace([np.inf, -np.inf], np.nan)
            s = -self.models[name].decision_function(self.imputers[name].transform(X_clean))
            dist = self.val_scores[name]
            out[f"{name}_score"] = s
            out[f"{name}_percentile"] = (
                100.0 * np.searchsorted(dist, s, side="right") / len(dist)
            )

        w = self._extract_uncertainty_width(frame)
        if w is not None and self.val_width_dist is not None:
            w_pct = (
                100.0
                * np.searchsorted(self.val_width_dist, w, side="right")
                / len(self.val_width_dist)
            )
            out["uncertainty_percentile"] = w_pct
            out["composite_risk_score"] = (
                1.0 - self.uncertainty_weight
            ) * out["joint_percentile"] + self.uncertainty_weight * w_pct
            tr = self.thresholds["composite"]
            decision_metric = out["composite_risk_score"]
        else:
            out["composite_risk_score"] = out["joint_percentile"]
            tr = self.thresholds["joint"]
            decision_metric = out["joint_score"]

        out["reliability_status"] = np.select(
            [decision_metric >= tr["abstain"], decision_metric >= tr["review"]],
            ["ABSTAIN", "PREDICT_WITH_REVIEW"],
            default="PREDICT",
        )
        candidates = [
            c for c in ["struct", "sem", "emb", "quality"] if f"{c}_percentile" in out
        ]
        out["primary_anomaly_modality"] = (
            out[[f"{c}_percentile" for c in candidates]]
            .idxmax(axis=1)
            .str.replace("_percentile", "", regex=False)
        )
        out.loc[out.reliability_status.eq("PREDICT"), "primary_anomaly_modality"] = "none"
        return out


def synthetic_ood(frame, groups, seed=42):
    rng = np.random.default_rng(seed)
    x = frame.copy()
    cols = groups["all_features"]
    choose = rng.choice(len(x), size=max(1, len(x) // 2), replace=False)
    for c in rng.choice(cols, size=min(15, len(cols)), replace=False):
        if pd.api.types.is_numeric_dtype(x[c]):
            sd = np.nanstd(x[c].to_numpy(float))
            x.iloc[choose, x.columns.get_loc(c)] = (
                x.iloc[choose][c].fillna(0).to_numpy()
                + rng.normal(8 * max(sd, 1e-6), 2 * max(sd, 1e-6), len(choose))
            )
    label = np.zeros(len(x), int)
    label[choose] = 1
    return x, label


def main():
    banner("Multimodal reliability gate")
    df, groups = load_data()

    train = split_frame(df, "train")
    val = split_frame(df, "val")
    test = split_frame(df, "test")

    gate = ReliabilityGate().fit(train, val, groups)
    scored = gate.score(test, groups)
    result = pd.concat([test.reset_index(drop=True), scored.reset_index(drop=True)], axis=1)

    with open(MODELS / "reliability_gate.pkl", "wb") as f:
        pickle.dump((gate, groups), f)
    result.to_parquet(REPORTS / "reliability_gate_test_results.parquet", index=False)
    save_json(gate.thresholds, REPORTS / "ood_thresholds.json")

    pred = (
        "pred_q50"
        if "pred_q50" in result and result["pred_q50"].notna().any()
        else ("pred_aft_time" if "pred_aft_time" in result else None)
    )
    rows = []
    if pred:
        exact_res = result[result["event_observed"].eq(1)].copy()
        exact_res["abs_error"] = (exact_res.duration_time - exact_res[pred]).abs()
        for status in ["PREDICT", "PREDICT_WITH_REVIEW", "ABSTAIN"]:
            d = exact_res[exact_res["reliability_status"].eq(status)]
            if len(d) == 0:
                continue
            rows.append(
                {
                    "subset": status,
                    "n": len(d),
                    "share": float(len(d) / len(exact_res)),
                    "medae": float(d.abs_error.median()),
                    "mae": float(d.abs_error.mean()),
                    "rmse": float(np.sqrt(np.mean((d.duration_time - d[pred]) ** 2))),
                }
            )
        rows.append(
            {
                "subset": "ALL_TEST_UNFILTERED",
                "n": len(exact_res),
                "share": 1.0,
                "medae": float(exact_res.abs_error.median()),
                "mae": float(exact_res.abs_error.mean()),
                "rmse": float(np.sqrt(np.mean((exact_res.duration_time - exact_res[pred]) ** 2))),
            }
        )
    pd.DataFrame(rows).to_csv(REPORTS / "selective_status_metrics.csv", index=False)

    sensitiv = []
    risk = []
    if pred:
        exact_res = result[result["event_observed"].eq(1)].copy()
        exact_res["abs_error"] = (exact_res.duration_time - exact_res[pred]).abs()
        for q in [0.80, 0.85, 0.90, 0.95]:
            th = np.quantile(gate.val_scores["composite"], q)
            keep = exact_res.composite_risk_score < th
            e = exact_res.loc[keep, "abs_error"]
            sensitiv.append(
                {
                    "validation_quantile": q,
                    "retained_fraction": float(keep.mean()),
                    "medae": float(e.median()),
                    "mae": float(e.mean()),
                }
            )
        order = np.argsort(exact_res.composite_risk_score.to_numpy())
        for cov in np.linspace(0.5, 1.0, 21):
            idx = order[: max(1, int(cov * len(order)))]
            e = exact_res.iloc[idx].abs_error
            risk.append({"coverage": float(cov), "medae": float(e.median()), "mae": float(e.mean())})
    pd.DataFrame(sensitiv).to_csv(REPORTS / "threshold_sensitivity.csv", index=False)
    pd.DataFrame(risk).to_csv(REPORTS / "risk_coverage.csv", index=False)

    stress, y = synthetic_ood(test, groups)
    stress_score = gate.score(stress, groups).joint_score.to_numpy()
    bench = pd.DataFrame(
        [
            {
                "benchmark": "controlled_synthetic_corruption",
                "auroc": float(roc_auc_score(y, stress_score)),
                "auprc": float(average_precision_score(y, stress_score)),
            }
        ]
    )
    bench.to_csv(REPORTS / "ood_detection_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=220)
    for status, color in [
        ("PREDICT", "#2563eb"),
        ("PREDICT_WITH_REVIEW", "#f59e0b"),
        ("ABSTAIN", "#dc2626"),
    ]:
        d = result[result.reliability_status.eq(status)]
        ax.hist(d.composite_risk_score, bins=35, alpha=0.55, label=status, color=color)
    ax.axvline(gate.thresholds["composite"]["review"], ls="--", color="#f59e0b")
    ax.axvline(gate.thresholds["composite"]["abstain"], ls="--", color="#dc2626")
    ax.legend()
    ax.set_title("Selective risk scores and reliability thresholds")
    plt.tight_layout()
    plt.savefig(FIGURES / "anomaly_score_distribution.png")
    plt.close()

    if risk:
        r = pd.DataFrame(risk)
        fig, ax = plt.subplots(figsize=(6, 4.5), dpi=220)
        ax.plot(r.coverage, r.medae, "o-", label="MedAE")
        ax.plot(r.coverage, r.mae, "o-", label="MAE")
        ax.set_xlabel("Fraction receiving prediction")
        ax.set_ylabel("Error (minutes)")
        ax.legend()
        ax.set_title("Risk-coverage curve")
        plt.tight_layout()
        plt.savefig(FIGURES / "risk_coverage_curve.png")
        plt.close()

    attr = result[result.reliability_status.ne("PREDICT")].primary_anomaly_modality.value_counts()
    attr.to_csv(REPORTS / "modality_ood_breakdown.csv")
    print_table(pd.DataFrame(rows), "SELECTIVE PREDICTION PERFORMANCE")
    print_table(bench, "CONTROLLED OOD BENCHMARK")


if __name__ == "__main__":
    main()


# """
# Phase 1: Full Dataset Prediction Generator
# Resolves the '551 Rows Anomaly' by generating exact predictions for all 75,770 rows.
# Includes strict imputer fitting on the Train split to prevent future data leakage.
# """
# import pandas as pd
# import numpy as np
# from pathlib import Path
# from catboost import CatBoostRegressor
# import xgboost as xgb
# from sklearn.impute import SimpleImputer

# # Define paths
# PROJECT_ROOT = Path(__file__).resolve().parent.parent
# DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
# OUTPUT_CSV = DATA_PROCESSED / "merged_duration_outputs.csv"

# def main():
#     print("Loading full fused multimodal dataset...")
#     fused_path = DATA_PROCESSED / "fused_multimodal_table.parquet"
#     if not fused_path.exists():
#         raise FileNotFoundError(f"Missing {fused_path}")
    
#     df = pd.read_parquet(fused_path)
    
#     # 1. Ensure Chronological Split exists
#     time_column = next((c for c in df.columns if c.lower() in ["start_time_parsed", "start_time", "event_time"]), None)
#     df[time_column] = pd.to_datetime(df[time_column], errors="coerce", utc=True)
#     df = df.dropna(subset=[time_column]).sort_values(time_column, kind="mergesort").reset_index(drop=True)
    
#     count = len(df)
#     labels = np.full(count, "test", dtype=object)
#     labels[:int(0.70 * count)] = "train"
#     labels[int(0.70 * count):int(0.80 * count)] = "val"
#     labels[int(0.80 * count):int(0.90 * count)] = "calib"
#     df["chrono_split"] = labels
    
#     # 2. Extract Features & Target
#     target_col = next((c for c in df.columns if c in ["raw_duration_mins", "duration_time", "reported_duration_minutes"]), None)
#     df["duration_time"] = pd.to_numeric(df[target_col], errors="coerce")
    
#     feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) 
#                     and not any(x in c.lower() for x in ["duration", "censor", "time", "split", "id"])]
    
#     print(f"Dataset shape: {df.shape} | Features: {len(feature_cols)}")
    
#     train_mask = df["chrono_split"] == "train"
#     val_mask = df["chrono_split"] == "val"
    
#     # 3. LEAK-FREE IMPUTATION
#     imp = SimpleImputer(strategy="median")
    
#     # FIT ONLY ON TRAIN TO PREVENT DATA LEAKAGE
#     X_train_raw = df.loc[train_mask, feature_cols].replace([np.inf, -np.inf], np.nan)
#     imp.fit(X_train_raw)
    
#     # TRANSFORM ALL
#     X_all = imp.transform(df[feature_cols].replace([np.inf, -np.inf], np.nan))
#     X_train = X_all[train_mask]
    
#     y_all = df["duration_time"].to_numpy(float)
#     y_train = y_all[train_mask]
    
#     # Cap at 1440 for AFT survival model
#     y_train_capped = np.minimum(y_train, 1440.0)
#     is_censored = y_train >= 1440.0
#     y_upper = np.where(is_censored, np.inf, y_train_capped)
    
#     output_df = df[["ID", "chrono_split"]].copy()

#     # 4. Train & Predict Quantiles (CatBoost)
#     print("Training Quantile Models...")
#     for alpha, col_name in [(0.10, "pred_q10"), (0.50, "pred_q50"), (0.90, "pred_q90")]:
#         model = CatBoostRegressor(
#             iterations=500, depth=6, learning_rate=0.05, 
#             loss_function=f"Quantile:alpha={alpha}", random_seed=42, verbose=False
#         )
#         model.fit(X_train, y_train)
#         output_df[col_name] = np.maximum(1.0, model.predict(X_all))

#     # 5. Train & Predict Survival (XGBoost AFT)
#     print("Training Survival AFT Model...")
#     dtrain = xgb.DMatrix(X_train)
#     dtrain.set_float_info("label_lower_bound", y_train_capped)
#     dtrain.set_float_info("label_upper_bound", y_upper)
    
#     params = {
#         "objective": "survival:aft", "eval_metric": "aft-nloglik", 
#         "aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 0.82,
#         "max_depth": 5, "eta": 0.05, "seed": 42
#     }
    
#     aft_model = xgb.train(params, dtrain, num_boost_round=500, verbose_eval=False)
#     output_df["pred_aft_time"] = np.maximum(1.0, aft_model.predict(xgb.DMatrix(X_all)))

#     # 6. Save exactly what the reliability module expects
#     output_df.to_csv(OUTPUT_CSV, index=False)
#     print(f"SUCCESS: Generated full 75k predictions and saved to {OUTPUT_CSV}")

# if __name__ == "__main__":
#     main()