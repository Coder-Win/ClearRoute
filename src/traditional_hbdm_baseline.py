# import pandas as pd
# import numpy as np
# from lifelines import LogNormalAFTFitter, WeibullAFTFitter
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import mean_absolute_error, median_absolute_error, mean_squared_error
# from pathlib import Path

# def run_traditional_hbdm():
#     print("================================================================")
#     print("  STEP 1: TRADITIONAL HBDM BASELINES (Khan et al., 2026)        ")
#     print("================================================================")
    
#     data_path = Path("data/processed/us_accidents_struct_only_v2.csv")
#     if not data_path.exists():
#         raise FileNotFoundError(f"Missing {data_path}. Run reliability_fusion2.py first.")
        
#     df = pd.read_csv(data_path)
#     target = 'reported_duration_minutes'
#     valid_mask = (df[target] > 0) & (df[target] <= 1440)
#     df = df[valid_mask].copy()

#     if 'event_observed' not in df.columns:
#         df['event_observed'] = 1

#     idx_train, idx_test = train_test_split(df.index, test_size=0.2, random_state=42)
#     df_train, df_test = df.loc[idx_train], df.loc[idx_test]

#     # Select numerical features and drop zero-variance / ID columns
#     df_num = df.select_dtypes(include=[np.number])
#     feature_cols = [c for c in df_num.columns if c not in ['ID', target, 'event_observed'] and df_num[c].nunique() > 1]
    
#     train_core = df_train[[target, 'event_observed'] + feature_cols].fillna(0).copy()
#     test_core = df_test[feature_cols].fillna(0).copy()

#     results = []
#     reports_dir = Path("reports/phase1")
#     reports_dir.mkdir(parents=True, exist_ok=True)

#     # 1. Traditional LogNormal AFT (Best model in Khan et al., 2026)
#     print("\n[1/2] Fitting Traditional LogNormal AFT Fitter...")
#     lnf = LogNormalAFTFitter(penalizer=0.1)
#     lnf.fit(train_core, duration_col=target, event_col='event_observed')
    
#     preds_lnf_raw = lnf.predict_expectation(test_core).values.flatten()
#     preds_lnf = np.clip(np.nan_to_num(preds_lnf_raw, nan=60.0), 1.0, 1440.0)
    
#     mae_lnf = mean_absolute_error(df_test[target], preds_lnf)
#     medae_lnf = median_absolute_error(df_test[target], preds_lnf)
#     rmse_lnf = np.sqrt(mean_squared_error(df_test[target], preds_lnf))
    
#     print(f"      LogNormal AFT -> MedAE: {medae_lnf:.2f} mins | MAE: {mae_lnf:.2f} mins | RMSE: {rmse_lnf:.2f}")
#     results.append({'Model': 'Traditional LogNormal AFT (Khan 2026)', 'MedAE': medae_lnf, 'MAE': mae_lnf, 'RMSE': rmse_lnf})
#     lnf.summary.to_csv(reports_dir / "traditional_lognormal_coefficients.csv")

#     # 2. Traditional Weibull AFT
#     print("\n[2/2] Fitting Traditional Weibull AFT Fitter...")
#     weibull = WeibullAFTFitter(penalizer=0.1)
#     weibull.fit(train_core, duration_col=target, event_col='event_observed')
    
#     preds_weib_raw = weibull.predict_expectation(test_core).values.flatten()
#     preds_weib = np.clip(np.nan_to_num(preds_weib_raw, nan=60.0), 1.0, 1440.0)
    
#     mae_weib = mean_absolute_error(df_test[target], preds_weib)
#     medae_weib = median_absolute_error(df_test[target], preds_weib)
#     rmse_weib = np.sqrt(mean_squared_error(df_test[target], preds_weib))
    
#     print(f"      Weibull AFT   -> MedAE: {medae_weib:.2f} mins | MAE: {mae_weib:.2f} mins | RMSE: {rmse_weib:.2f}")
#     results.append({'Model': 'Traditional Weibull AFT (Khan 2026)', 'MedAE': medae_weib, 'MAE': mae_weib, 'RMSE': rmse_weib})
#     weibull.summary.to_csv(reports_dir / "traditional_weibull_coefficients.csv")

#     metrics_df = pd.DataFrame(results)
#     metrics_df.to_csv(reports_dir / "traditional_hbdm_metrics.csv", index=False)
#     print(f"\n✅ Step 1 complete. Baseline metrics saved to {reports_dir / 'traditional_hbdm_metrics.csv'}")

# if __name__ == "__main__":
#     run_traditional_hbdm()


"""Weibull/Lognormal AFT association analysis and SHAP consistency checks."""

from __future__ import annotations
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import WeibullAFTFitter, LogNormalAFTFitter
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
from utils_reliability import *

def bh_fdr(p):
    p=np.asarray(p,float); n=len(p); order=np.argsort(p); ranked=p[order]; adj=ranked*n/np.arange(1,n+1); adj=np.minimum.accumulate(adj[::-1])[::-1]; out=np.empty(n); out[order]=np.minimum(adj,1); return out

def select_columns(train,candidates,max_cols=30):
    # Selection uses no test data and no target. Remove low variance, then deterministic correlation pruning.
    X=train[candidates].apply(pd.to_numeric,errors="coerce").fillna(0)
    keep=X.var()[X.var()>1e-8].index.tolist(); X=X[keep]
    corr=X.corr().abs(); selected=[]
    for c in sorted(keep):
        if all(corr.loc[c,s]<.95 for s in selected): selected.append(c)
        if len(selected)>=max_cols: break
    return selected

def prep(frame,cols,imp=None,sc=None,fit=False):
    X=frame[cols].apply(pd.to_numeric,errors="coerce")
    if fit:
        med=X.median(); X=X.fillna(med); sc=StandardScaler().fit(X); return pd.DataFrame(sc.transform(X),columns=cols,index=frame.index),med,sc
    return pd.DataFrame(sc.transform(X.fillna(imp)),columns=cols,index=frame.index)

def coef_table(model,param):
    s=model.summary.reset_index(); s=s[(s.param.eq(param))&(~s.covariate.eq("Intercept"))].copy()
    s["time_ratio"]=np.exp(s.coef); s["fdr_q"]=bh_fdr(s.p); s["direction"]=np.where(s.time_ratio>1,"longer","shorter")
    return s

def main():
    banner("Traditional HBDM association analysis")
    df,groups=load_data(); train=split_frame(df,"train"); test=split_frame(df,"test")
    manifest = json.load(open(PROJECT_ROOT / "models" / "moe" / "feature_manifest.json"))
    allowed = set(groups["struct"] + groups["sem"])
    raw_feats = [c for c in manifest["meta_feature_names"] if c in allowed]
    cols = select_columns(train, raw_feats)
    Xtr,med,sc=prep(train,cols,fit=True); Xte=prep(test,cols,med,sc)
    Xtr["T"]=train.time_lower.to_numpy(); Xtr["E"]=train.event_observed.to_numpy(); Xte["T"]=test.time_lower.to_numpy(); Xte["E"]=test.event_observed.to_numpy()
    models={"Weibull":WeibullAFTFitter(penalizer=.05),"LogNormal":LogNormalAFTFitter(penalizer=.05)}
    rows=[]; coef={}
    for name,m in models.items():
        m.fit(Xtr,duration_col="T",event_col="E"); pred=np.asarray(m.predict_median(Xte.drop(columns=["T","E"]))).reshape(-1); exact=test.event_observed.eq(1).to_numpy(); err=np.abs(test.duration_time.to_numpy()[exact]-pred[exact])
        rows.append({"model":name,"log_likelihood":m.log_likelihood_,"AIC":m.AIC_,"concordance_index_train":m.concordance_index_,"test_medae_exact":np.median(err),"test_mae_exact":np.mean(err)})
        param="lambda_" if name=="Weibull" else "mu_"; coef[name]=coef_table(m,param); coef[name].to_csv(REPORTS/f"{name.lower()}_coefficients.csv",index=False)
    metrics=pd.DataFrame(rows); metrics.to_csv(REPORTS/"hbdm_model_comparison.csv",index=False); print_table(metrics,"HBDM MODEL COMPARISON")
    save_json({"retained_features":cols,"n_train":len(train),"n_test":len(test),"note":"Association analysis; not causal identification."},REPORTS/"hbdm_feature_manifest.json")

    best=min(rows,key=lambda r:r["AIC"])["model"]; c=coef[best].sort_values("fdr_q").head(15).sort_values("time_ratio")
    fig,ax=plt.subplots(figsize=(8,6),dpi=220); y=np.arange(len(c)); lo=np.exp(c["coef lower 95%"]); hi=np.exp(c["coef upper 95%"]); ax.errorbar(c.time_ratio,y,xerr=[c.time_ratio-lo,hi-c.time_ratio],fmt="o"); ax.axvline(1,ls="--",color="gray"); ax.set_yticks(y,c.covariate); ax.set_xscale("log"); ax.set_xlabel("Time ratio (95% CI)"); ax.set_title(f"{best} AFT association estimates"); plt.tight_layout(); plt.savefig(FIGURES/"time_ratio_forest_plot.png",bbox_inches="tight"); plt.close()

    # Cross-method consistency, explicitly not causality.
    sp=REPORTS/"global_shap_importance.csv"
    if sp.exists():
        shap=pd.read_csv(sp); h=coef[best].rename(columns={"covariate":"feature"}); z=h.merge(shap,on="feature",how="inner")
        z["hbdm_direction"]=np.sign(z.coef); z["shap_direction"]=np.sign(z.mean_signed_shap); z["direction_agreement"]=z.hbdm_direction.eq(z.shap_direction)
        rho,p=spearmanr(np.abs(z.coef),z.mean_abs_shap) if len(z)>2 else (np.nan,np.nan)
        z.to_csv(REPORTS/"shap_hbdm_comparison.csv",index=False)
        save_json({"spearman_abs_effect_vs_shap":rho,"spearman_p":p,"direction_agreement_rate":float(z.direction_agreement.mean()) if len(z) else None,"conclusion":"Cross-method consistency only; not proof of causality."},REPORTS/"shap_hbdm_consistency_summary.json")
if __name__=="__main__": main()
