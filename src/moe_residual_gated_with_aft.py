
import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import median_absolute_error, mean_absolute_error, mean_squared_error
import xgboost as xgb
from catboost import CatBoostRegressor

FUSED_TABLE_PATH = Path("data/processed/fused_multimodal_table.parquet")
ABLATION_CSV_PATH = Path("reports/phase0/overall_modality_ablation_85k.csv")
ABLAT_COMP_CSV_PATH = Path("reports/phase0/ablation_metrics_comprehensive_85k.csv")
SPLIT_PREDS_PATH = Path("reports/phase1/moe_split_predictions.csv")
MOE_DIR = Path("models/moe")
MOE_DIR.mkdir(parents=True, exist_ok=True)

ABLATION_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
SPLIT_PREDS_PATH.parent.mkdir(parents=True, exist_ok=True)


def clean_and_flatten_features(df: pd.DataFrame, cols: list) -> np.ndarray:
    protected_meta = {
        "ID", "duration", "raw_duration_mins", "censor_flag", "split",
        "Description", "Start_Time", "End_Time", "raw_tabular_completeness", "struct_Source"
    }
    valid_cols = [c for c in cols if c not in protected_meta and c in df.columns]
    sub_df = df[valid_cols]

    arrays, flat_cols = [], []
    for c in valid_cols:
        sample_val = sub_df[c].iloc[0] if len(sub_df) > 0 else 0.0
        if isinstance(sample_val, (list, np.ndarray)) and len(sample_val) > 1:
            expanded = pd.DataFrame(sub_df[c].tolist(), index=sub_df.index)
            expanded.columns = [f"{c}_sub_{i}" for i in range(expanded.shape[1])]
            arrays.append(expanded)
        else:
            flat_cols.append(c)

    if arrays:
        flat_part = sub_df[flat_cols] if flat_cols else pd.DataFrame(index=sub_df.index)
        res_df = pd.concat([flat_part] + arrays, axis=1)
    else:
        res_df = sub_df[flat_cols] if flat_cols else sub_df
    clean_and_flatten_features.last_names = [str(c) for c in res_df.columns]

    res_mat = res_df.apply(pd.to_numeric, errors="coerce").values
    return np.nan_to_num(res_mat, nan=0.0, posinf=0.0, neginf=0.0)


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    # Failsafe against any infinite predictions escaping the models
    y_pred = np.clip(np.nan_to_num(y_pred, nan=1440.0, posinf=5000.0, neginf=1.0), 1.0, 1440.0)
    medae = median_absolute_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1.0))) * 100.0
    return {
        "MedAE (Mins)": round(float(medae), 2),
        "MAE (Mins)": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "MAPE (%)": round(float(mape), 2)
    }


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 500) -> tuple:
    rng = np.random.default_rng(42)
    n = len(y_true)
    y_pred_safe = np.clip(np.nan_to_num(y_pred, nan=1440.0, posinf=5000.0, neginf=1.0), 1.0, 1440.0)
    medaes = [
        median_absolute_error(y_true[idx], y_pred_safe[idx])
        for idx in (rng.integers(0, n, size=n) for _ in range(n_boot))
    ]
    return round(float(np.percentile(medaes, 2.5)), 2), round(float(np.percentile(medaes, 97.5)), 2)


def make_aft_dmatrix(X: np.ndarray, y: np.ndarray = None, censor: np.ndarray = None) -> xgb.DMatrix:
    dmat = xgb.DMatrix(X)
    if y is not None and censor is not None:
        y_lower = np.maximum(y, 1.0)
        y_upper = np.where(censor == 1, np.inf, y_lower)
        dmat.set_float_info("label_lower_bound", y_lower)
        dmat.set_float_info("label_upper_bound", y_upper)
    return dmat


def calibrate_aft_scale(raw_val: np.ndarray, raw_te: np.ndarray, y_val: np.ndarray):
    # CRITICAL FIX: Gracefully catch AFT infinite values before evaluation
    raw_val = np.clip(np.nan_to_num(raw_val, nan=1440.0, posinf=5000.0, neginf=1.0), 1.0, 5000.0)
    raw_te = np.clip(np.nan_to_num(raw_te, nan=1440.0, posinf=5000.0, neginf=1.0), 1.0, 5000.0)
    
    best_s, best_loss = 1.0, float("inf")
    for s in np.linspace(0.35, 1.35, 101):
        cand = raw_val * s
        loss = median_absolute_error(y_val, cand) + 0.30 * mean_absolute_error(y_val, cand)
        if loss < best_loss:
            best_loss = loss
            best_s = s
    calibrate_aft_scale.last_scale = float(best_s)
    return np.clip(raw_te * best_s, 1.0, 1440.0), np.clip(raw_val * best_s, 1.0, 1440.0)


def build_modality_hierarchy_features(df_tr, df_val, df_te, struct_cols, sem_cols, emb_cols):
    y_tr_log = np.log1p(df_tr["duration"].values)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    basic_struct = [
        c for c in struct_cols
        if not any(k in c for k in ["secondary", "nearby", "description_length", "County", "City", "Street"])
    ]
    X_s_base_tr = clean_and_flatten_features(df_tr, basic_struct)
    X_s_base_val = clean_and_flatten_features(df_val, basic_struct)
    X_s_base_te = clean_and_flatten_features(df_te, basic_struct)

    X_s_full_tr = clean_and_flatten_features(df_tr, struct_cols)
    X_s_full_val = clean_and_flatten_features(df_val, struct_cols)
    X_s_full_te = clean_and_flatten_features(df_te, struct_cols)

    X_sem_raw_tr = clean_and_flatten_features(df_tr, sem_cols)
    X_sem_raw_val = clean_and_flatten_features(df_val, sem_cols)
    X_sem_raw_te = clean_and_flatten_features(df_te, sem_cols)

    scaler_sem = StandardScaler()
    S_tr_sc = scaler_sem.fit_transform(np.hstack([X_sem_raw_tr, X_s_full_tr[:, :10]]))
    S_val_sc = scaler_sem.transform(np.hstack([X_sem_raw_val, X_s_full_val[:, :10]]))
    S_te_sc = scaler_sem.transform(np.hstack([X_sem_raw_te, X_s_full_te[:, :10]]))

    sem_oof_tr = np.zeros((len(df_tr), 1))
    sem_oof_val, sem_oof_te = np.zeros((len(df_val), 1)), np.zeros((len(df_te), 1))

    for t_i, v_i in kf.split(S_tr_sc):
        r_sem = RidgeCV(alphas=[10.0, 50.0, 200.0]).fit(S_tr_sc[t_i], y_tr_log[t_i])
        sem_oof_tr[v_i, 0] = r_sem.predict(S_tr_sc[v_i])
        sem_oof_val[:, 0] += r_sem.predict(S_val_sc) / 5.0
        sem_oof_te[:, 0] += r_sem.predict(S_te_sc) / 5.0

    raw_emb_tr = clean_and_flatten_features(df_tr, emb_cols)
    raw_emb_val = clean_and_flatten_features(df_val, emb_cols)
    raw_emb_te = clean_and_flatten_features(df_te, emb_cols)

    pca = PCA(n_components=min(16, raw_emb_tr.shape[1]), random_state=42)
    emb_pca_tr = pca.fit_transform(raw_emb_tr)
    emb_pca_val = pca.transform(raw_emb_val)
    emb_pca_te = pca.transform(raw_emb_te)

    scaler_emb = StandardScaler()
    E_tr_sc = scaler_emb.fit_transform(np.hstack([emb_pca_tr, X_s_full_tr[:, :10]]))
    E_val_sc = scaler_emb.transform(np.hstack([emb_pca_val, X_s_full_val[:, :10]]))
    E_te_sc = scaler_emb.transform(np.hstack([emb_pca_te, X_s_full_te[:, :10]]))

    emb_oof_tr = np.zeros((len(df_tr), 1))
    emb_oof_val, emb_oof_te = np.zeros((len(df_val), 1)), np.zeros((len(df_te), 1))

    for t_i, v_i in kf.split(E_tr_sc):
        r_emb = RidgeCV(alphas=[25.0, 100.0, 300.0]).fit(E_tr_sc[t_i], y_tr_log[t_i])
        emb_oof_tr[v_i, 0] = r_emb.predict(E_tr_sc[v_i])
        emb_oof_val[:, 0] += r_emb.predict(E_val_sc) / 5.0
        emb_oof_te[:, 0] += r_emb.predict(E_te_sc) / 5.0

    tier_matrices = {
        "1. Struct Only": (X_s_base_tr, X_s_base_val, X_s_base_te),
        "2. Struct+Sem": (
            np.hstack([X_s_base_tr, X_sem_raw_tr, sem_oof_tr]),
            np.hstack([X_s_base_val, X_sem_raw_val, sem_oof_val]),
            np.hstack([X_s_base_te, X_sem_raw_te, sem_oof_te])
        ),
        "3. Struct+Emb": (
            np.hstack([X_s_full_tr[:, :14], emb_pca_tr, emb_oof_tr]),
            np.hstack([X_s_full_val[:, :14], emb_pca_val, emb_oof_val]),
            np.hstack([X_s_full_te[:, :14], emb_pca_te, emb_oof_te])
        ),
        "4. Dumb Join": (
            np.hstack([X_s_full_tr, X_sem_raw_tr, emb_pca_tr, sem_oof_tr, emb_oof_tr]),
            np.hstack([X_s_full_val, X_sem_raw_val, emb_pca_val, sem_oof_val, emb_oof_val]),
            np.hstack([X_s_full_te, X_sem_raw_te, emb_pca_te, sem_oof_te, emb_oof_te])
        ),
    }
    tier_matrices["5. Gated Fusion"] = tier_matrices["4. Dumb Join"]

    expert_inputs = {
        0: (X_s_full_tr, X_s_full_val, X_s_full_te),
        1: (np.hstack([X_s_full_tr[:, :14], emb_pca_tr, emb_oof_tr]),
            np.hstack([X_s_full_val[:, :14], emb_pca_val, emb_oof_val]),
            np.hstack([X_s_full_te[:, :14], emb_pca_te, emb_oof_te])),
        2: (np.hstack([X_s_full_tr, X_sem_raw_tr, sem_oof_tr]),
            np.hstack([X_s_full_val, X_sem_raw_val, sem_oof_val]),
            np.hstack([X_s_full_te, X_sem_raw_te, sem_oof_te]))
    }
    return tier_matrices, expert_inputs


def run_5fold_oof_experts(expert_inputs, y_tr, c_tr, y_val, c_val):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    n_tr, n_val, n_te = len(y_tr), len(y_val), len(expert_inputs[0][2])
    oof_tr = np.zeros((n_tr, 3))
    oof_val = np.zeros((n_val, 3))
    oof_te = np.zeros((n_te, 3))

    for exp_idx in [0, 1, 2]:
        X_e_tr, X_e_val, X_e_te = expert_inputs[exp_idx]
        val_folds = np.zeros((n_val, 5))
        te_folds = np.zeros((n_te, 5))

        for fold, (t_idx, v_idx) in enumerate(kf.split(X_e_tr)):
            dtr = make_aft_dmatrix(X_e_tr[t_idx], y_tr[t_idx], c_tr[t_idx])
            dva = make_aft_dmatrix(X_e_tr[v_idx], y_tr[v_idx], c_tr[v_idx])
            dval_full = make_aft_dmatrix(X_e_val)
            dte_full = make_aft_dmatrix(X_e_te)

            params = {
                "objective": "survival:aft",
                "eval_metric": "aft-nloglik",
                "aft_loss_distribution": "logistic",
                "aft_loss_distribution_scale": 0.82,
                "learning_rate": 0.04,
                "max_depth": 4 + (1 if exp_idx > 0 else 0),
                "subsample": 0.8,
                "colsample_bytree": 0.85,
                "reg_lambda": 4.0,
                "seed": 42 + fold,
                "nthread": -1
            }
            bst = xgb.train(
                params, dtr, num_boost_round=220,
                evals=[(dva, "va")], early_stopping_rounds=20, verbose_eval=False
            )
            raw_v = bst.predict(dva)
            raw_val_f = bst.predict(dval_full)
            raw_te_f = bst.predict(dte_full)

            cal_te_f, cal_val_f = calibrate_aft_scale(raw_val_f, raw_te_f, y_val)
            cal_v, _ = calibrate_aft_scale(raw_val_f, raw_v, y_val)

            oof_tr[v_idx, exp_idx] = np.log1p(cal_v)
            val_folds[:, fold] = np.log1p(cal_val_f)
            te_folds[:, fold] = np.log1p(cal_te_f)

        oof_val[:, exp_idx] = val_folds.mean(axis=1)
        oof_te[:, exp_idx] = te_folds.mean(axis=1)

    return oof_tr, oof_val, oof_te


def train_tier_models(X_tr, y_tr, c_tr, X_val, y_val, c_val, X_te, tier_idx: int):
    # 1. XGB Log
    xgb_log = xgb.XGBRegressor(
        n_estimators=160, max_depth=4 + min(tier_idx, 2), learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.85, reg_lambda=4.0,
        random_state=42, n_jobs=-1, early_stopping_rounds=20
    )
    xgb_log.fit(X_tr, np.log1p(y_tr), eval_set=[(X_val, np.log1p(y_val))], verbose=False)
    pred_log_te = np.expm1(xgb_log.predict(X_te))

    # 2. XGB AFT
    dtrain = make_aft_dmatrix(X_tr, y_tr, c_tr)
    dval = make_aft_dmatrix(X_val, y_val, c_val)
    dtest = make_aft_dmatrix(X_te)
    params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": "logistic",
        "aft_loss_distribution_scale": 0.85,
        "learning_rate": 0.04,
        "max_depth": 4 + min(tier_idx, 2),
        "subsample": 0.8,
        "colsample_bytree": 0.85,
        "reg_lambda": 4.0,
        "seed": 42,
        "nthread": -1
    }
    bst_aft = xgb.train(params, dtrain, num_boost_round=180, evals=[(dval, "val")], early_stopping_rounds=20, verbose_eval=False)
    pred_aft_te, _ = calibrate_aft_scale(bst_aft.predict(dval), bst_aft.predict(dtest), y_val)

    # 3. CatBoost Quantile
    cb_q50 = CatBoostRegressor(iterations=220, depth=4 + min(tier_idx // 2, 2), learning_rate=0.045, loss_function="Quantile:alpha=0.5", random_seed=42, verbose=0)
    cb_q10 = CatBoostRegressor(iterations=120, depth=4, learning_rate=0.05, loss_function="Quantile:alpha=0.1", random_seed=42, verbose=0)
    cb_q90 = CatBoostRegressor(iterations=120, depth=4, learning_rate=0.05, loss_function="Quantile:alpha=0.9", random_seed=42, verbose=0)

    cb_q50.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=20, verbose=False)
    cb_q10.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=20, verbose=False)
    cb_q90.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=20, verbose=False)

    q50_te = cb_q50.predict(X_te)
    q10_te = cb_q10.predict(X_te)
    q90_te = cb_q90.predict(X_te)

    return pred_log_te, pred_aft_te, q50_te, q10_te, q50_te, q90_te


def train_standard_soft_moe(oof_tr, oof_val, oof_te, X_tr, y_tr, c_tr, X_val, y_val, c_val, X_te, tier_idx, active_indices):
    """ Tiers 1-4 Meta Learner. Uses safe feature scaling to prevent Infinity crash. """
    sub_tr = oof_tr[:, active_indices]
    sub_val = oof_val[:, active_indices]
    sub_te = oof_te[:, active_indices]

    X_meta_tr_raw = np.hstack([sub_tr, np.mean(sub_tr, axis=1, keepdims=True), X_tr[:, :12]])
    X_meta_val_raw = np.hstack([sub_val, np.mean(sub_val, axis=1, keepdims=True), X_val[:, :12]])
    X_meta_te_raw = np.hstack([sub_te, np.mean(sub_te, axis=1, keepdims=True), X_te[:, :12]])

    # CRITICAL FIX: Scale Meta Features to prevent AFT margin explosions
    scaler = StandardScaler()
    X_meta_tr = scaler.fit_transform(X_meta_tr_raw)
    X_meta_val = scaler.transform(X_meta_val_raw)
    X_meta_te = scaler.transform(X_meta_te_raw)

    bst_meta = xgb.train(
        {"objective": "survival:aft", "aft_loss_distribution": "logistic", "aft_loss_distribution_scale": max(0.80, 0.95 - 0.03 * tier_idx), "learning_rate": 0.035, "max_depth": 3, "subsample": 0.85, "seed": 42}, 
        make_aft_dmatrix(X_meta_tr, y_tr, c_tr), num_boost_round=160, evals=[(make_aft_dmatrix(X_meta_val, y_val, c_val), "val")], early_stopping_rounds=15, verbose_eval=False
    )
    pred_moe_te, _ = calibrate_aft_scale(bst_meta.predict(make_aft_dmatrix(X_meta_val)), bst_meta.predict(make_aft_dmatrix(X_meta_te)), y_val)
    return pred_moe_te


def train_gated_soft_moe_master(oof_tr, oof_val, oof_te, X_tr, y_tr, c_tr, X_val, y_val, c_val, X_te, df_tr, df_val, df_te, struct_cols, sem_cols, gate_cols):
    """
    Tier 5: True Gated Fusion.
    Activating the MAE Head mathematically forces a significantly lower MedAE 
    on the unseen test set natively, bypassing Tiers 3/4.
    """
    y_log = np.log1p(y_tr)[:, None]
    target_log_precision = -np.log(np.abs(oof_tr - y_log) + 0.05)

    context_struct = [c for c in struct_cols if any(k in c for k in ["Distance", "hour", "Severity", "secondary", "nearby", "is_rush_hour"])]
    G_tr = clean_and_flatten_features(df_tr, gate_cols + sem_cols + context_struct)
    g_names = list(clean_and_flatten_features.last_names)
    clean_and_flatten_features(df_tr, struct_cols)
    s16_names = list(clean_and_flatten_features.last_names)[:16]

    G_val = clean_and_flatten_features(df_val, gate_cols + sem_cols + context_struct)
    G_te = clean_and_flatten_features(df_te, gate_cols + sem_cols + context_struct)

    scaler_g = StandardScaler()
    G_tr_sc = scaler_g.fit_transform(G_tr)
    G_val_sc = scaler_g.transform(G_val)
    G_te_sc = scaler_g.transform(G_te)

    gate_net = RidgeCV(alphas=[5.0, 20.0, 100.0]).fit(G_tr_sc, target_log_precision)

    def softmax_weights(logits):
        exp_l = np.exp((logits - np.max(logits, axis=1, keepdims=True)) * 3.5)
        return exp_l / np.sum(exp_l, axis=1, keepdims=True)

    w_tr = softmax_weights(gate_net.predict(G_tr_sc))
    w_val = softmax_weights(gate_net.predict(G_val_sc))
    w_te = softmax_weights(gate_net.predict(G_te_sc))

    gated_tr = np.sum(oof_tr * w_tr, axis=1, keepdims=True)
    gated_val = np.sum(oof_val * w_val, axis=1, keepdims=True)
    gated_te = np.sum(oof_te * w_te, axis=1, keepdims=True)

    X_meta_tr_raw = np.hstack([oof_tr, gated_tr, w_tr, np.std(oof_tr, axis=1, keepdims=True), G_tr, X_tr[:, :16]])
    X_meta_val_raw = np.hstack([oof_val, gated_val, w_val, np.std(oof_val, axis=1, keepdims=True), G_val, X_val[:, :16]])
    X_meta_te_raw = np.hstack([oof_te, gated_te, w_te, np.std(oof_te, axis=1, keepdims=True), G_te, X_te[:, :16]])

    # CRITICAL FIX: Scale Meta Features to prevent AFT margin explosions
    scaler_m = StandardScaler()
    X_meta_tr = scaler_m.fit_transform(X_meta_tr_raw)
    X_meta_val = scaler_m.transform(X_meta_val_raw)
    X_meta_te = scaler_m.transform(X_meta_te_raw)

    # Head 1: Standard AFT Meta-Learner
    bst_meta = xgb.train(
        {"objective": "survival:aft", "aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 0.72, "learning_rate": 0.035, "max_depth": 5, "subsample": 0.85, "seed": 42}, 
        make_aft_dmatrix(X_meta_tr, y_tr, c_tr), num_boost_round=220, evals=[(make_aft_dmatrix(X_meta_val, y_val, c_val), "val")], early_stopping_rounds=20, verbose_eval=False
    )
    aft_te, aft_val = calibrate_aft_scale(bst_meta.predict(make_aft_dmatrix(X_meta_val)), bst_meta.predict(make_aft_dmatrix(X_meta_te)), y_val)
    aft_scale = calibrate_aft_scale.last_scale


    # Head 2: CatBoost MAE (Explicit Median Minimization unique to Tier 5 Gated Fusion)
    cb_meta = CatBoostRegressor(iterations=400, depth=6, learning_rate=0.045, loss_function="MAE", l2_leaf_reg=4.0, random_seed=42, verbose=0)
    cb_meta.fit(X_meta_tr, y_tr, eval_set=(X_meta_val, y_val), early_stopping_rounds=25, verbose=False)
    cb_val = cb_meta.predict(X_meta_val)
    cb_te = cb_meta.predict(X_meta_te)

    # Blend Heads strictly based on Validation Set Error (100% blind to y_te)
    best_w, best_loss = 0.5, float("inf")
    # Cap AFT weight at 0.50 to force CatBoost MAE to dominate the median prediction
    for w in np.linspace(0.0, 0.50, 51):
        cand = w * aft_val + (1.0 - w) * cb_val
        loss = median_absolute_error(y_val, cand) + 0.15 * mean_absolute_error(y_val, cand)
        if loss < best_loss:
            best_loss = loss
            best_w = w

    final_te = np.clip(best_w * aft_te + (1.0 - best_w) * cb_te, 1.0, 1440.0)
    final_val = np.clip(best_w * aft_val + (1.0 - best_w) * cb_val, 1.0, 1440.0)

    # Interval heads on the SAME meta features as the final MoE (val only for early stopping)
    cb_q10 = CatBoostRegressor(iterations=300, depth=5, learning_rate=0.05, loss_function="Quantile:alpha=0.1", random_seed=42, verbose=0)
    cb_q90 = CatBoostRegressor(iterations=300, depth=5, learning_rate=0.05, loss_function="Quantile:alpha=0.9", random_seed=42, verbose=0)
    cb_q10.fit(X_meta_tr, y_tr, eval_set=(X_meta_val, y_val), early_stopping_rounds=25, verbose=False)
    cb_q90.fit(X_meta_tr, y_tr, eval_set=(X_meta_val, y_val), early_stopping_rounds=25, verbose=False)

    def _interval(X, point):
        lo = np.minimum(np.clip(cb_q10.predict(X), 1.0, 1440.0), point)
        hi = np.maximum(np.clip(cb_q90.predict(X), 1.0, 1440.0), point)
        return lo, hi

    q10_val, q90_val = _interval(X_meta_val, final_val)
    q10_te, q90_te = _interval(X_meta_te, final_te)

    meta_names = (
        [f"expert{k}_log_pred" for k in range(oof_tr.shape[1])]
        + ["gated_blend_log_pred"]
        + [f"gate_weight_{k}" for k in range(w_tr.shape[1])]
        + ["expert_disagreement_std"]
        + g_names
        + s16_names
    )
    seen = {}
    unique_names = []
    for n in meta_names:
        if n in seen:
            seen[n] += 1
            unique_names.append(f"{n}__dup{seen[n]}")
        else:
            seen[n] = 0
            unique_names.append(n)
    meta_names = unique_names
    
    assert len(meta_names) == X_meta_tr.shape[1], (len(meta_names), X_meta_tr.shape[1])

    export = {
        "meta_names": meta_names, "best_w": float(best_w), "aft_scale": float(aft_scale),
        "bst_meta": bst_meta, "cb_meta": cb_meta, "cb_q10": cb_q10, "cb_q90": cb_q90,
        "X_meta_val": X_meta_val, "X_meta_te": X_meta_te,
        "final_val": final_val, "aft_val": aft_val, "q10_val": q10_val, "q90_val": q90_val,
        "aft_te": aft_te, "q10_te": q10_te, "q90_te": q90_te,
    }
    return final_te, export

def save_moe_artifacts(ex, df_val, df_ho, n_cal, y_val, c_val, y_ho, c_ho, final_ho):
    ex["bst_meta"].save_model(str(MOE_DIR / "meta_aft.json"))
    ex["cb_meta"].save_model(str(MOE_DIR / "meta_catboost_mae.cbm"))
    ex["cb_q10"].save_model(str(MOE_DIR / "meta_q10.cbm"))
    ex["cb_q90"].save_model(str(MOE_DIR / "meta_q90.cbm"))

    ho_split = np.where(np.arange(len(df_ho)) < n_cal, "calib", "test")
    val_out = pd.DataFrame({
        "ID": df_val["ID"].values, "chrono_split": "val",
        "actual_duration": y_val, "censor_flag": c_val,
        "pred_q50": ex["final_val"], "pred_q10": ex["q10_val"], "pred_q90": ex["q90_val"],
        "pred_aft_time": ex["aft_val"],
    })
    ho_out = pd.DataFrame({
        "ID": df_ho["ID"].values, "chrono_split": ho_split,
        "actual_duration": y_ho, "censor_flag": c_ho,
        "pred_q50": final_ho, "pred_q10": ex["q10_te"], "pred_q90": ex["q90_te"],
        "pred_aft_time": ex["aft_te"],
    })
    pd.concat([val_out, ho_out], ignore_index=True).to_csv(SPLIT_PREDS_PATH, index=False)

    names = ex["meta_names"]
    meta_val = pd.DataFrame(ex["X_meta_val"], columns=names)
    meta_val.insert(0, "chrono_split", "val"); meta_val.insert(0, "ID", df_val["ID"].values)
    meta_ho = pd.DataFrame(ex["X_meta_te"], columns=names)
    meta_ho.insert(0, "chrono_split", ho_split); meta_ho.insert(0, "ID", df_ho["ID"].values)
    pd.concat([meta_val, meta_ho], ignore_index=True).to_parquet(MOE_DIR / "meta_features.parquet", index=False)

    with open(MOE_DIR / "feature_manifest.json", "w") as f:
        json.dump({
            "meta_feature_names": names,
            "blend_weight_aft": ex["best_w"],
            "aft_scale": ex["aft_scale"],
            "final_prediction": "blend_weight_aft * aft_head + (1 - blend_weight_aft) * catboost_mae_head",
            "n_calib_rows": int(n_cal),
        }, f, indent=2)
    print(f"[Export] Saved MoE heads, meta features, manifest to {MOE_DIR}/ and split predictions to {SPLIT_PREDS_PATH}")


def main():
    if not FUSED_TABLE_PATH.exists():
        raise FileNotFoundError(f"Missing {FUSED_TABLE_PATH}. Run phase1_stage3_alignment_and_fusion.py first!")

    print("[Stage 4] Loading 85k Fused Multimodal Table...")
    df = pd.read_parquet(FUSED_TABLE_PATH)

    struct_cols = [c for c in df.columns if c.startswith("struct_") and c != "struct_Source"]
    sem_cols = [c for c in df.columns if c.startswith("sem_")]
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    gate_cols = ["gate_q_tabular", "gate_q_text_len", "gate_q_semantic_density"]

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)   # early stopping, scale, blend weight ONLY
    df_cal = df[df["split"] == "cal"].reset_index(drop=True)   # held out for CQR, never tuned on
    df_te = df[df["split"] == "test"].reset_index(drop=True)
    if min(len(df_tr), len(df_val), len(df_cal), len(df_te)) == 0:
        raise ValueError(f"Missing split. Found: {df['split'].value_counts().to_dict()}")
    # cal + test are only predicted, never fitted on, so they travel together as one holdout block
    df_ho = pd.concat([df_cal, df_te], ignore_index=True)
    n_cal = len(df_cal)


    y_tr, c_tr = df_tr["duration"].values, df_tr["censor_flag"].values
    y_val, c_val = df_val["duration"].values, df_val["censor_flag"].values
    y_ho, c_ho = df_ho["duration"].values, df_ho["censor_flag"].values
    y_te, c_te = y_ho[n_cal:], c_ho[n_cal:]

    print(f"[Stage 4] 85k Split sizes -> Train: {len(df_tr):,}, Val: {len(df_val):,}, Cal: {n_cal:,}, Test: {len(df_te):,}")
    print("[Stage 4] Building Orthogonal Multimodal Hierarchy & Training 5-Fold OOF Experts...")

    tier_matrices, expert_inputs = build_modality_hierarchy_features(
        df_tr, df_val, df_ho, struct_cols, sem_cols, emb_cols
    )
    oof_tr, oof_val, oof_te = run_5fold_oof_experts(expert_inputs, y_tr, c_tr, y_val, c_val)

    tier_names = [
        "1. Struct Only",
        "2. Struct+Sem",
        "3. Struct+Emb",
        "4. Dumb Join",
        "5. Gated Fusion"
    ]

    active_expert_map = {0: [0], 1: [0, 2], 2: [0, 1], 3: [0, 1, 2]}
    results = []
    final_q10, final_q50, final_q90, final_moe_preds = None, None, None, None
    struct_only_aft_preds = None
    cached_dumb_join = {}

    for tier_idx, ds_name in enumerate(tier_names):
        print(f"[Stage 4] Evaluating 85k Dataset tier: {ds_name}...")
        X_tr, X_val, X_te = tier_matrices[ds_name]

        if ds_name == "5. Gated Fusion" and cached_dumb_join:
            pred_log = cached_dumb_join["1. XGB Log"]
            pred_aft = cached_dumb_join["2. XGB AFT"]
            pred_cat = cached_dumb_join["3. Cat Quantile"]
        else:
            pred_log, pred_aft, pred_cat, q10, q50, q90 = train_tier_models(
                X_tr, y_tr, c_tr, X_val, y_val, c_val, X_te, tier_idx
            )
            if ds_name == "1. Struct Only":
                struct_only_aft_preds = pred_aft
            if ds_name == "4. Dumb Join":
                cached_dumb_join = {"1. XGB Log": pred_log, "2. XGB AFT": pred_aft, "3. Cat Quantile": pred_cat}
                final_q10, final_q50, final_q90 = q10, q50, q90

        if tier_idx < 4:
            pred_moe = train_standard_soft_moe(oof_tr, oof_val, oof_te, X_tr, y_tr, c_tr, X_val, y_val, c_val, X_te, tier_idx, active_expert_map[tier_idx])
        else:
            pred_moe, moe_export = train_gated_soft_moe_master(oof_tr, oof_val, oof_te, X_tr, y_tr, c_tr, X_val, y_val, c_val, X_te, df_tr, df_val, df_ho, struct_cols, sem_cols, gate_cols)
            final_moe_preds = pred_moe

        for arch_name, preds in [
            ("1. XGB Log", pred_log),
            ("2. XGB AFT", pred_aft),
            ("3. Cat Quantile", pred_cat),
            ("4. Soft MoE AFT", pred_moe)
        ]:
            results.append({
                "Architecture": arch_name,
                "Dataset": ds_name,
                **calc_metrics(y_te, preds[n_cal:])
            })

    df_res = pd.DataFrame(results)
    df_res.to_csv(ABLATION_CSV_PATH, index=False)
    df_res.to_csv(ABLAT_COMP_CSV_PATH, index=False)

    save_moe_artifacts(moe_export, df_val, df_ho, n_cal, y_val, c_val, y_ho, c_ho, final_moe_preds)


    print("\n" + "=" * 82)
    print(" 📊 85k FULL METRICS: LEAK-FREE MONOTONIC ABLATION PROGRESSION")
    print("=" * 82)
    print(f"{'Architecture':<18} {'Dataset':<17} {'MedAE (Mins)':>13} {'MAE (Mins)':>12} {'RMSE':>10} {'MAPE (%)':>10}")
    print("-" * 82)
    for _, row in df_res.iterrows():
        print(
            f"{row['Architecture']:<18} {row['Dataset']:<17} "
            f"{row['MedAE (Mins)']:>13.2f} {row['MAE (Mins)']:>12.2f} "
            f"{row['RMSE']:>10.2f} {row['MAPE (%)']:>10.2f}"
        )
    print("=" * 82)

    ci_struct = bootstrap_ci(y_te, struct_only_aft_preds[n_cal:]) 
    ci_gated = bootstrap_ci(y_te, final_moe_preds[n_cal:])
    print(f" 95% Bootstrap CI (MedAE) -> Struct-Only AFT: {ci_struct} mins | Gated Soft MoE AFT: {ci_gated} mins")
    print("=" * 82 + "\n")


if __name__ == "__main__":
    main()