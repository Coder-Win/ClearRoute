# """
# Phase 1: Full Dataset Prediction Generator
# Resolves the '551 Rows Anomaly' by generating exact predictions for all 75,770 rows 
# across Train, Val, Calib, and Test splits, preventing downstream fallback training.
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
    
#     # Basic imputation for models
#     imp = SimpleImputer(strategy="median")
    
#     # FIT ONLY ON TRAIN TO PREVENT DATA LEAKAGE
#     X_train_raw = df.loc[train_mask, feature_cols].replace([np.inf, -np.inf], np.nan)
#     imp.fit(X_train_raw)
    
#     # TRANSFORM ALL
#     X_all = imp.transform(df[feature_cols].replace([np.inf, -np.inf], np.nan))
#     X_train = X_all[train_mask]
#     X_val = X_all[val_mask]
    
#     y_all = df["duration_time"].to_numpy(float)
#     y_train = y_all[train_mask]
    
#     # Cap at 1440 for AFT survival model
#     y_train_capped = np.minimum(y_train, 1440.0)
#     is_censored = y_train >= 1440.0
#     y_upper = np.where(is_censored, np.inf, y_train_capped)
    
#     output_df = df[["ID", "chrono_split"]].copy()

#     # 3. Train & Predict Quantiles (CatBoost)
#     print("Training Quantile Models...")
#     for alpha, col_name in [(0.10, "pred_q10"), (0.50, "pred_q50"), (0.90, "pred_q90")]:
#         model = CatBoostRegressor(
#             iterations=500, depth=6, learning_rate=0.05, 
#             loss_function=f"Quantile:alpha={alpha}", random_seed=42, verbose=False
#         )
#         model.fit(X_train, y_train)
#         output_df[col_name] = np.maximum(1.0, model.predict(X_all))

#     # 4. Train & Predict Survival (XGBoost AFT)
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

#     # 5. Save exactly what the reliability module expects
#     output_df.to_csv(OUTPUT_CSV, index=False)
#     print(f"SUCCESS: Generated full 75k predictions and saved to {OUTPUT_CSV}")

# if __name__ == "__main__":
#     main()


"""
Phase 1: Full Dataset Prediction Generator
Resolves the '551 Rows Anomaly' by generating exact predictions for all 75,770 rows.
Includes strict imputer fitting on the Train split to prevent future data leakage.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from catboost import CatBoostRegressor
import xgboost as xgb
from sklearn.impute import SimpleImputer

# Define paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUT_CSV = DATA_PROCESSED / "merged_duration_outputs.csv"

def main():
    print("Loading full fused multimodal dataset...")
    fused_path = DATA_PROCESSED / "fused_multimodal_table.parquet"
    if not fused_path.exists():
        raise FileNotFoundError(f"Missing {fused_path}")
    
    df = pd.read_parquet(fused_path)
    
    # 1. Ensure Chronological Split exists
    time_column = next((c for c in df.columns if c.lower() in ["start_time_parsed", "start_time", "event_time"]), None)
    df[time_column] = pd.to_datetime(df[time_column], errors="coerce", utc=True)
    df = df.dropna(subset=[time_column]).sort_values(time_column, kind="mergesort").reset_index(drop=True)
    
    count = len(df)
    labels = np.full(count, "test", dtype=object)
    labels[:int(0.70 * count)] = "train"
    labels[int(0.70 * count):int(0.80 * count)] = "val"
    labels[int(0.80 * count):int(0.90 * count)] = "calib"
    df["chrono_split"] = labels
    
    # 2. Extract Features & Target
    target_col = next((c for c in df.columns if c in ["raw_duration_mins", "duration_time", "reported_duration_minutes"]), None)
    df["duration_time"] = pd.to_numeric(df[target_col], errors="coerce")
    
    feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) 
                    and not any(x in c.lower() for x in ["duration", "censor", "time", "split", "id"])]
    
    print(f"Dataset shape: {df.shape} | Features: {len(feature_cols)}")
    
    train_mask = df["chrono_split"] == "train"
    val_mask = df["chrono_split"] == "val"
    
    # 3. LEAK-FREE IMPUTATION
    imp = SimpleImputer(strategy="median")
    
    # FIT ONLY ON TRAIN TO PREVENT DATA LEAKAGE
    X_train_raw = df.loc[train_mask, feature_cols].replace([np.inf, -np.inf], np.nan)
    imp.fit(X_train_raw)
    
    # TRANSFORM ALL
    X_all = imp.transform(df[feature_cols].replace([np.inf, -np.inf], np.nan))
    X_train = X_all[train_mask]
    
    y_all = df["duration_time"].to_numpy(float)
    y_train = y_all[train_mask]
    
    # Cap at 1440 for AFT survival model
    y_train_capped = np.minimum(y_train, 1440.0)
    is_censored = y_train >= 1440.0
    y_upper = np.where(is_censored, np.inf, y_train_capped)
    
    output_df = df[["ID", "chrono_split"]].copy()

    # 4. Train & Predict Quantiles (CatBoost)
    print("Training Quantile Models...")
    for alpha, col_name in [(0.10, "pred_q10"), (0.50, "pred_q50"), (0.90, "pred_q90")]:
        model = CatBoostRegressor(
            iterations=500, depth=6, learning_rate=0.05, 
            loss_function=f"Quantile:alpha={alpha}", random_seed=42, verbose=False
        )
        model.fit(X_train, y_train)
        output_df[col_name] = np.maximum(1.0, model.predict(X_all))

    # 5. Train & Predict Survival (XGBoost AFT)
    print("Training Survival AFT Model...")
    dtrain = xgb.DMatrix(X_train)
    dtrain.set_float_info("label_lower_bound", y_train_capped)
    dtrain.set_float_info("label_upper_bound", y_upper)
    
    params = {
        "objective": "survival:aft", "eval_metric": "aft-nloglik", 
        "aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 0.82,
        "max_depth": 5, "eta": 0.05, "seed": 42
    }
    
    aft_model = xgb.train(params, dtrain, num_boost_round=500, verbose_eval=False)
    output_df["pred_aft_time"] = np.maximum(1.0, aft_model.predict(xgb.DMatrix(X_all)))

    # 6. Save exactly what the reliability module expects
    output_df.to_csv(OUTPUT_CSV, index=False)
    print(f"SUCCESS: Generated full 75k predictions and saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()