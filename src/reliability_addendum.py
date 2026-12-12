"""Read-only Journal Rigor & Missing Factor-Analysis Addendum for Module 6.

Reads existing artifacts from reports/reliability/ and reports/phase1/ without
modifying any existing model outputs, predictions, or metrics.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REL_DIR = PROJECT_ROOT / "reports" / "reliability"
PHASE1_DIR = PROJECT_ROOT / "reports" / "phase1"

SEED = 42
N_BOOTSTRAP = 1000


def _banner(title: str) -> None:
    print("\n" + "=" * 96)
    print(title.center(96))
    print("=" * 96)


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _bootstrap_ci(
    values: np.ndarray,
    stat_fn,
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Return (point_estimate, ci_low_95, ci_high_95)."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(stat_fn(vals))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boot_stats = np.array([stat_fn(vals[row]) for row in idx], dtype=float)
    lo, hi = np.percentile(boot_stats, [2.5, 97.5])
    return point, float(lo), float(hi)


def print_missing_existing_artifacts() -> None:
    """Print key Factor Analysis & Calibration outputs already saved in reports/reliability/."""
    _banner("JOURNAL ADDENDUM 1: SHAP-HBDM AGREEMENT & HORIZON EXPLANATIONS")

    # 1. SHAP vs HBDM Consistency Summary
    cons_path = REL_DIR / "shap_hbdm_consistency_summary.json"
    if cons_path.exists():
        cons_data = json.loads(cons_path.read_text(encoding="utf-8"))
        print("\n--- SHAP VS HBDM CAUSAL CONSISTENCY SUMMARY ---")
        for k, v in cons_data.items():
            print(f"  {k}: {v}")
    else:
        print(f"[WARN] Missing {cons_path}")

    # 2. Top SHAP vs HBDM Feature-Level Agreement
    comp_path = REL_DIR / "shap_hbdm_comparison.csv"
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        if "mean_abs_shap" in comp_df.columns:
            active = comp_df[pd.to_numeric(comp_df["mean_abs_shap"], errors="coerce").fillna(0.0) > 0.0]
            if not active.empty:
                comp_df = active.sort_values("mean_abs_shap", ascending=False)
        show_cols = [
            c
            for c in [
                "feature",
                "mean_abs_shap",
                "mean_signed_shap",
                "shap_direction",
                "hbdm_direction",
                "direction_agreement",
            ]
            if c in comp_df.columns
        ]
        print("\n--- TOP NON-ZERO SHAP VS HBDM DIRECTIONAL AUDIT (TOP 10) ---")
        print(comp_df[show_cols].head(10).to_string(index=False))

    # 3. Modality SHAP Share & Additivity Check
    mod_path = REL_DIR / "modality_shap_share.csv"
    if mod_path.exists():
        print("\n--- MODALITY-LEVEL SHAP CONTRIBUTION SHARE ---")
        print(pd.read_csv(mod_path).to_string(index=False))

    add_path = REL_DIR / "shap_additivity_check.json"
    if add_path.exists():
        add_data = json.loads(add_path.read_text(encoding="utf-8"))
        print("\n--- SHAP ADDITIVITY VERIFICATION ---")
        for k, v in add_data.items():
            print(f"  {k}: {v}")

    # 4. Time-Varying / Dynamic Horizon SHAP & Horizon Classifier Metrics
    h_cls_path = REL_DIR / "horizon_classifier_metrics.csv"
    if h_cls_path.exists():
        print("\n--- HORIZON CLASSIFIER METRICS ---")
        print(pd.read_csv(h_cls_path).to_string(index=False))

    tv_path = REL_DIR / "time_varying_shap.csv"
    if tv_path.exists():
        tv_df = pd.read_csv(tv_path)
        print("\n--- TIME-VARYING (HORIZON) SHAP IMPORTANCE (TOP 12 ROWS) ---")
        print(tv_df.head(12).to_string(index=False))

    # 5. Survival Calibration by Horizon
    surv_path = REL_DIR / "survival_calibration_by_horizon.csv"
    if surv_path.exists():
        print("\n--- SURVIVAL CALIBRATION BY HORIZON ---")
        print(pd.read_csv(surv_path).to_string(index=False))


def build_unified_baseline_table() -> pd.DataFrame:
    """Build unified comparison table: Classical HBDM + Phase-1 ML Benchmarks + ClearRoute MoE."""
    _banner("JOURNAL ADDENDUM 2: UNIFIED BASELINE COMPARISON TABLE")

    rows: list[dict[str, Any]] = []

    # A. Classical HBDM Baselines
    hbdm_path = REL_DIR / "hbdm_model_comparison.csv"
    if hbdm_path.exists():
        hbdm_df = pd.read_csv(hbdm_path)
        for _, r in hbdm_df.iterrows():
            rows.append(
                {
                    "Category": "Classical HBDM",
                    "Method": f"{r['model']} HBDM",
                    "Test_Coverage_Pct": 100.0,
                    "MedAE_min": round(float(r["test_medae_exact"]), 4),
                    "MAE_min": round(float(r["test_mae_exact"]), 4),
                    "RMSE_min": np.nan,
                }
            )

    # B. Phase-1 Single-Model / Literature ML Benchmarks (if present)
    bench_path = PHASE1_DIR / "benchmark_comparison_khan_gao.csv"
    if bench_path.exists():
        bdf = pd.read_csv(bench_path)
        m_col = _pick_col(bdf, ["model", "Model", "method", "Method", "name"])
        med_col = _pick_col(bdf, ["medae", "MedAE", "test_medae", "test_medae_exact"])
        mae_col = _pick_col(bdf, ["mae", "MAE", "test_mae", "test_mae_exact"])
        rmse_col = _pick_col(bdf, ["rmse", "RMSE", "test_rmse"])
        if m_col and (med_col or mae_col):
            for _, r in bdf.iterrows():
                rows.append(
                    {
                        "Category": "Phase-1 ML Benchmark",
                        "Method": str(r[m_col]),
                        "Test_Coverage_Pct": 100.0,
                        "MedAE_min": round(float(r[med_col]), 4) if med_col and pd.notna(r[med_col]) else np.nan,
                        "MAE_min": round(float(r[mae_col]), 4) if mae_col and pd.notna(r[mae_col]) else np.nan,
                        "RMSE_min": round(float(r[rmse_col]), 4) if rmse_col and pd.notna(r[rmse_col]) else np.nan,
                    }
                )

    # C. ClearRoute MoE (Unfiltered & Reliability-Gated)
    sel_path = REL_DIR / "selective_status_metrics.csv"
    if sel_path.exists():
        sdf = pd.read_csv(sel_path)
        for subset_key, label in [
            ("ALL_TEST_UNFILTERED", "ClearRoute MoE (Unfiltered)"),
            ("PREDICT", "ClearRoute MoE + Reliability Gate (PREDICT)"),
        ]:
            match = sdf[sdf["subset"] == subset_key]
            if not match.empty:
                r = match.iloc[0]
                rows.append(
                    {
                        "Category": "Proposed (ClearRoute)",
                        "Method": label,
                        "Test_Coverage_Pct": round(float(r["share"]) * 100.0, 2),
                        "MedAE_min": round(float(r["medae"]), 4),
                        "MAE_min": round(float(r["mae"]), 4),
                        "RMSE_min": round(float(r["rmse"]), 4),
                    }
                )

    unified_df = pd.DataFrame(rows)
    if not unified_df.empty and "MedAE_min" in unified_df.columns:
        weibull_row = unified_df[unified_df["Method"].str.contains("Weibull", case=False, na=False)]
        if not weibull_row.empty and pd.notna(weibull_row.iloc[0]["MedAE_min"]):
            base_medae = float(weibull_row.iloc[0]["MedAE_min"])
            unified_df["MedAE_Improv_vs_Weibull_Pct"] = unified_df["MedAE_min"].apply(
                lambda x: round(100.0 * (base_medae - x) / base_medae, 2) if pd.notna(x) else np.nan
            )

    out_path = REL_DIR / "journal_unified_baseline_comparison.csv"
    unified_df.to_csv(out_path, index=False)
    print(unified_df.to_string(index=False))
    print(f"\n[SAVED] {out_path}")
    return unified_df


def evaluate_naive_width_filter_and_significance() -> None:
    """Compare Multimodal Reliability Gate vs. Naive CQR Interval-Width Filter & compute 95% CIs + Wilcoxon."""
    _banner("JOURNAL ADDENDUM 3: NAIVE WIDTH-FILTER BASELINE & STATISTICAL RIGOR")

    cal_path = REL_DIR / "calibrated_test_predictions.parquet"
    gate_path = REL_DIR / "reliability_gate_test_results.parquet"
    if not cal_path.exists() or not gate_path.exists():
        print("[WARN] Missing calibrated_test_predictions.parquet or reliability_gate_test_results.parquet.")
        return

    cal_df = pd.read_parquet(cal_path)
    gate_df = pd.read_parquet(gate_path)

    dur_col = _pick_col(cal_df, ["raw_duration_mins", "duration", "true_duration_min", "y_true"])
    pred_col = _pick_col(cal_df, ["pred_q50", "pred_duration", "y_pred"])
    q10_col = _pick_col(cal_df, ["cal_q10", "q10_cal"])
    q90_col = _pick_col(cal_df, ["cal_q90", "q90_cal"])
    status_col = _pick_col(gate_df, ["status", "gate_status", "reliability_status", "decision"])

    if not all([dur_col, pred_col, q10_col, q90_col, status_col]):
        print(
            f"[WARN] Could not resolve required columns. Found: dur={dur_col}, pred={pred_col}, "
            f"q10={q10_col}, q90={q90_col}, status={status_col}"
        )
        return

    # Align on exact observed test rows (same n=7536 filter used by reliability_gate.py)
    df = cal_df.copy()
    if len(gate_df) == len(cal_df):
        df["_gate_status"] = gate_df[status_col].to_numpy()
    elif "ID" in cal_df.columns and "ID" in gate_df.columns:
        df = df.merge(gate_df[["ID", status_col]].rename(columns={status_col: "_gate_status"}), on="ID", how="inner")
    else:
        min_len = min(len(cal_df), len(gate_df))
        df = df.iloc[:min_len].copy()
        df["_gate_status"] = gate_df[status_col].iloc[:min_len].to_numpy()

    y_true = pd.to_numeric(df[dur_col], errors="coerce")
    y_pred = pd.to_numeric(df[pred_col], errors="coerce")
    q10 = pd.to_numeric(df[q10_col], errors="coerce")
    q90 = pd.to_numeric(df[q90_col], errors="coerce")

    # Exclude right-censored (>=1440m) to match exact test audit
    valid_mask = y_true.notna() & y_pred.notna() & (y_true > 0) & (y_true < 1440.0)
    df = df[valid_mask].copy()
    y_true_v = y_true[valid_mask].to_numpy(dtype=float)
    y_pred_v = y_pred[valid_mask].to_numpy(dtype=float)
    q10_v = q10[valid_mask].to_numpy(dtype=float)
    q90_v = q90[valid_mask].to_numpy(dtype=float)
    abs_err = np.abs(y_true_v - y_pred_v)
    cqr_width = q90_v - q10_v
    covered = ((y_true_v >= q10_v) & (y_true_v <= q90_v)).astype(float)

    # 1. Naive CQR Interval-Width Filtering Baseline at MATCHED coverage to Reliability Gate PREDICT
    gate_predict_mask = df["_gate_status"].astype(str).str.upper() == "PREDICT"
    target_n = int(gate_predict_mask.sum())
    target_share = target_n / max(1, len(df))

    if 0 < target_n < len(df):
        width_order = np.argsort(cqr_width)
        naive_keep_mask = np.zeros(len(df), dtype=bool)
        naive_keep_mask[width_order[:target_n]] = True

        naive_rows = [
            {
                "Filter_Method": "Unfiltered ClearRoute MoE",
                "Kept_N": len(df),
                "Coverage_Pct": 100.0,
                "MedAE_min": round(float(np.median(abs_err)), 4),
                "MAE_min": round(float(np.mean(abs_err)), 4),
                "RMSE_min": round(float(np.sqrt(np.mean(abs_err ** 2))), 4),
            },
            {
                "Filter_Method": "Naive CQR Width Filter (Matched Coverage)",
                "Kept_N": int(naive_keep_mask.sum()),
                "Coverage_Pct": round(target_share * 100.0, 2),
                "MedAE_min": round(float(np.median(abs_err[naive_keep_mask])), 4),
                "MAE_min": round(float(np.mean(abs_err[naive_keep_mask])), 4),
                "RMSE_min": round(float(np.sqrt(np.mean(abs_err[naive_keep_mask] ** 2))), 4),
            },
            {
                "Filter_Method": "Multimodal Reliability Gate (Proposed PREDICT)",
                "Kept_N": target_n,
                "Coverage_Pct": round(target_share * 100.0, 2),
                "MedAE_min": round(float(np.median(abs_err[gate_predict_mask])), 4),
                "MAE_min": round(float(np.mean(abs_err[gate_predict_mask])), 4),
                "RMSE_min": round(float(np.sqrt(np.mean(abs_err[gate_predict_mask] ** 2))), 4),
            },
        ]
        naive_df = pd.DataFrame(naive_rows)
        naive_out = REL_DIR / "journal_naive_width_filter_comparison.csv"
        naive_df.to_csv(naive_out, index=False)
        print("\n--- SELECTIVE FILTERING ABLATION: MULTIMODAL GATE VS NAIVE WIDTH FILTER ---")
        print(naive_df.to_string(index=False))
        print(f"[SAVED] {naive_out}")

    # 2. 95% Bootstrap Confidence Intervals
    ci_rows = []
    for name, arr, fn in [
        ("Unfiltered_MedAE_min", abs_err, np.median),
        ("Unfiltered_MAE_min", abs_err, np.mean),
        ("Gated_PREDICT_MedAE_min", abs_err[gate_predict_mask], np.median),
        ("Gated_PREDICT_MAE_min", abs_err[gate_predict_mask], np.mean),
        ("Global_CQR_PICP", covered, np.mean),
        ("Global_CQR_MPIW_min", cqr_width, np.mean),
    ]:
        pt, lo, hi = _bootstrap_ci(arr, fn, n_boot=N_BOOTSTRAP, seed=SEED)
        ci_rows.append(
            {
                "Metric": name,
                "Point_Estimate": round(pt, 4),
                "CI_95_Low": round(lo, 4),
                "CI_95_High": round(hi, 4),
                "Bootstrap_Samples": N_BOOTSTRAP,
            }
        )

    ci_df = pd.DataFrame(ci_rows)
    ci_out = REL_DIR / "journal_bootstrap_confidence_intervals.csv"
    ci_df.to_csv(ci_out, index=False)
    print("\n--- 95% BOOTSTRAP CONFIDENCE INTERVALS (n_boot=1000) ---")
    print(ci_df.to_string(index=False))
    print(f"[SAVED] {ci_out}")

    # 3. Paired Wilcoxon Signed-Rank Test vs. Weibull HBDM Median Error Benchmark
    #    (Tests whether ClearRoute MoE absolute errors are significantly lower than Weibull HBDM MedAE=49.1138)
    hbdm_path = REL_DIR / "hbdm_model_comparison.csv"
    if hbdm_path.exists():
        hbdm_df = pd.read_csv(hbdm_path)
        sig_rows = []
        for _, r in hbdm_df.iterrows():
            ref_medae = float(r["test_medae_exact"])
            stat, p_val = wilcoxon(abs_err - ref_medae, alternative="less")
            sig_rows.append(
                {
                    "Comparison": f"ClearRoute_MoE_AbsErr < {r['model']}_HBDM_MedAE ({ref_medae:.2f}m)",
                    "Test_Used": "One-sided Wilcoxon Signed-Rank",
                    "N": len(abs_err),
                    "Statistic": round(float(stat), 2),
                    "p_value": f"{p_val:.3e}",
                    "Significant_at_0.001": bool(p_val < 0.001),
                }
            )
        sig_df = pd.DataFrame(sig_rows)
        sig_out = REL_DIR / "journal_statistical_significance.csv"
        sig_df.to_csv(sig_out, index=False)
        print("\n--- STATISTICAL SIGNIFICANCE TESTS (WILCOXON) ---")
        print(sig_df.to_string(index=False))
        print(f"[SAVED] {sig_out}")


def print_reproducibility_block() -> None:
    """Print and save explicit reproducibility metadata for journal reviewers."""
    _banner("JOURNAL ADDENDUM 4: REPRODUCIBILITY & ENVIRONMENT MANIFEST")

    manifest: dict[str, Any] = {
        "random_seed": SEED,
        "bootstrap_resamples": N_BOOTSTRAP,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }

    split_path = REL_DIR / "split_summary.csv"
    if split_path.exists():
        sdf = pd.read_csv(split_path)
        manifest["split_row_counts"] = dict(zip(sdf["split"].astype(str), sdf["rows"].astype(int)))

    conf_path = REL_DIR / "conformal_config.json"
    if conf_path.exists():
        manifest["conformal_config"] = json.loads(conf_path.read_text(encoding="utf-8"))

    out_path = REL_DIR / "journal_reproducibility_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for k, v in manifest.items():
        print(f"  {k}: {v}")
    print(f"\n[SAVED] {out_path}")


def main() -> None:
    print_missing_existing_artifacts()
    build_unified_baseline_table()
    evaluate_naive_width_filter_and_significance()
    print_reproducibility_block()


if __name__ == "__main__":
    main()