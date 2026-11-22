# import pandas as pd
# import numpy as np
# import shap
# import matplotlib.pyplot as plt
# from sklearn.model_selection import train_test_split
# from sklearn.utils.class_weight import compute_sample_weight
# from pathlib import Path

# from moe_architecture import TreeCompatibleMoE

# def run_treeshap():
#     print("================================================================")
#     print("  STEP 2: FULL MICRO-ATTRIBUTION (ALL EXPERTS)                  ")
#     print("================================================================")
    
#     data_path = Path("data/processed/us_accidents_fused_multimodal_v2.csv")
#     df = pd.read_csv(data_path)
    
#     target_col = 'reported_duration_minutes'
#     valid_mask = (df[target_col] > 0) & (df[target_col] <= 1440)
#     df = df[valid_mask]
    
#     y = df[target_col]
#     censor = df['event_observed'] if 'event_observed' in df.columns else pd.Series(np.ones(len(df)), index=df.index)
    
#     idx_train, idx_test = train_test_split(df.index, test_size=0.2, random_state=42)
    
#     cols_to_drop = [target_col, 'ID', 'event_observed']
#     X = df.drop(columns=[c for c in cols_to_drop if c in df.columns]).select_dtypes(include=[np.number])
    
#     X_train, X_test = X.loc[idx_train], X.loc[idx_test]
#     y_train = y.loc[idx_train]
#     censor_train = censor.loc[idx_train]

#     print("[1/3] Fitting Soft MoE Architecture...")
#     bins = np.digitize(y_train, bins=[30, 60, 120, 240, 1440])
#     weights_train = compute_sample_weight(class_weight='balanced', y=bins)
    
#     moe = TreeCompatibleMoE(n_experts=3)
#     moe.fit(X_train, y_train, censor_train, sample_weight=weights_train)

#     print("[2/3] Extracting SHAP Values for Router and ALL 3 Experts...")
#     X_test_sample = shap.sample(X_test, 1000) 
    
#     # 1. The Router
#     router_explainer = shap.TreeExplainer(moe.gating_network)
#     router_shap_values = router_explainer.shap_values(X_test_sample)

#     # 2. Expert 0 (Routine)
#     expert0_explainer = shap.TreeExplainer(moe.experts[0])
#     expert0_shap_values = expert0_explainer.shap_values(X_test_sample)

#     # 3. Expert 1 (Moderate)
#     expert1_explainer = shap.TreeExplainer(moe.experts[1])
#     expert1_shap_values = expert1_explainer.shap_values(X_test_sample)

#     # 4. Expert 2 (Severe)
#     expert2_explainer = shap.TreeExplainer(moe.experts[2])
#     expert2_shap_values = expert2_explainer.shap_values(X_test_sample)

#     print("[3/3] Generating Raw Feature Attribution Plots...")
#     reports_dir = Path("reports/phase1")
#     reports_dir.mkdir(parents=True, exist_ok=True)

#     # Handle multi-class Router shape
#     if isinstance(router_shap_values, list):
#         router_shap_severe = router_shap_values[2]
#     elif len(router_shap_values.shape) == 3:
#         router_shap_severe = router_shap_values[:, :, 2]
#     else:
#         router_shap_severe = router_shap_values

#     # Plot 1: Router
#     plt.figure(figsize=(12, 8))
#     shap.summary_plot(router_shap_severe, X_test_sample, show=False)
#     plt.title("Router Assignment Drivers (Probability of Severe Classification)")
#     plt.tight_layout()
#     plt.savefig(reports_dir / "treeshap_router_beeswarm.png", dpi=300)
#     plt.close()

#     # Plot 2: Expert 0
#     plt.figure(figsize=(12, 8))
#     shap.summary_plot(expert0_shap_values, X_test_sample, show=False)
#     plt.title("Expert 0 Drivers (Routine Incidents)")
#     plt.tight_layout()
#     plt.savefig(reports_dir / "treeshap_expert0_beeswarm.png", dpi=300)
#     plt.close()

#     # Plot 3: Expert 1
#     plt.figure(figsize=(12, 8))
#     shap.summary_plot(expert1_shap_values, X_test_sample, show=False)
#     plt.title("Expert 1 Drivers (Moderate Incidents)")
#     plt.tight_layout()
#     plt.savefig(reports_dir / "treeshap_expert1_beeswarm.png", dpi=300)
#     plt.close()

#     # Plot 4: Expert 2
#     plt.figure(figsize=(12, 8))
#     shap.summary_plot(expert2_shap_values, X_test_sample, show=False)
#     plt.title("Expert 2 Drivers (Severe Tail Incidents)")
#     plt.tight_layout()
#     plt.savefig(reports_dir / "treeshap_expert2_beeswarm.png", dpi=300)
#     plt.close()
    
#     # Generate unified CSV comparing feature importance across all experts
#     importance_df = pd.DataFrame({
#         'Feature': X_test_sample.columns,
#         'Expert0_Mean_Impact': np.abs(expert0_shap_values).mean(axis=0),
#         'Expert1_Mean_Impact': np.abs(expert1_shap_values).mean(axis=0),
#         'Expert2_Mean_Impact': np.abs(expert2_shap_values).mean(axis=0)
#     })
    
#     # Sort by overall average impact across all regimes
#     importance_df['Overall_Mean_Impact'] = importance_df[['Expert0_Mean_Impact', 'Expert1_Mean_Impact', 'Expert2_Mean_Impact']].mean(axis=1)
#     importance_df = importance_df.sort_values(by='Overall_Mean_Impact', ascending=False)
#     importance_df.to_csv(reports_dir / "treeshap_expert_comparison_rankings.csv", index=False)

#     print(f"✅ Step 2 complete. Beeswarm plots for all experts and unified CSV saved to {reports_dir}")

# if __name__ == "__main__":
#     run_treeshap()

"""Global/local TreeSHAP plus censoring-aware horizon classifiers."""
from __future__ import annotations
import numpy as np
from catboost import CatBoostRegressor
import pandas as pd
import matplotlib.pyplot as plt
import shap, xgboost as xgb
import json
from sklearn.metrics import roc_auc_score, brier_score_loss
from utils_reliability import *

HORIZONS=[30,60,120,240]
MOE_DIR = PROJECT_ROOT / "models" / "moe"


def fit_audit_aft(train,cols,val):
    d=xgb.DMatrix(train[cols].fillna(0),feature_names=cols); v=xgb.DMatrix(val[cols].fillna(0),feature_names=cols)
    d.set_float_info("label_lower_bound",train.time_lower.to_numpy(float)); d.set_float_info("label_upper_bound",train.time_upper.to_numpy(float))
    v.set_float_info("label_lower_bound",val.time_lower.to_numpy(float)); v.set_float_info("label_upper_bound",val.time_upper.to_numpy(float))
    p={"objective":"survival:aft","eval_metric":"aft-nloglik","tree_method":"hist","aft_loss_distribution":"logistic","aft_loss_distribution_scale":.82,"max_depth":5,"eta":.04,"subsample":.85,"colsample_bytree":.85,"seed":42}
    return xgb.train(p,d,2500,evals=[(v,"val")],early_stopping_rounds=75,verbose_eval=False)

def observable_horizon(frame,t):
    exact=frame.event_observed.eq(1); known_active=(~exact)&(frame.time_lower>=t); mask=exact|known_active
    y=np.where(exact,frame.duration_time>t,True).astype(int); return mask.to_numpy(),y

def main():
    banner("TreeSHAP and dynamic horizon explanations")
    df, groups = load_data(); train = split_frame(df, "train"); test = split_frame(df, "test")
    manifest = json.load(open(MOE_DIR / "feature_manifest.json")); cols = manifest["meta_feature_names"]
    meta = pd.read_parquet(MOE_DIR / "meta_features.parquet"); meta["ID"] = meta["ID"].astype(str)
    model = CatBoostRegressor(); model.load_model(str(MOE_DIR / "meta_catboost_mae.cbm"))
    meta_test = meta[meta.chrono_split.eq("test")].iloc[:1500]
    sample = test.set_index("ID").loc[meta_test.ID].reset_index(); X = meta_test[cols].reset_index(drop=True)
    explainer = shap.TreeExplainer(model)
    ex = explainer(X); vals = np.asarray(ex.values)
    recon = ex.base_values + vals.sum(axis=1); raw = model.predict(X)

    save_json({"mean_abs_reconstruction_error":float(np.mean(np.abs(recon-raw))),"max_abs_reconstruction_error":float(np.max(np.abs(recon-raw))),"explained_output":"MoE CatBoost-MAE meta head, minutes","feature_perturbation":"tree_path_dependent"},REPORTS/"shap_additivity_check.json")
    imp=pd.DataFrame({"feature":cols,"mean_abs_shap":np.abs(vals).mean(0),"mean_signed_shap":vals.mean(0)})
    imp["modality"] = np.select([imp.feature.str.startswith(("expert", "gated_blend", "gate_weight")), imp.feature.isin(groups["sem"]), imp.feature.isin(groups["quality"])], ["moe_expert_outputs_and_router", "semantic", "quality"], default="structured")
    imp=imp.sort_values("mean_abs_shap",ascending=False); imp.to_csv(REPORTS/"global_shap_importance.csv",index=False)
    mod=imp.groupby("modality").mean_abs_shap.sum(); (100*mod/mod.sum()).rename("percent").to_csv(REPORTS/"modality_shap_share.csv")
    print_table(imp.head(20),"TOP GLOBAL PREDICTIVE FACTORS")
    plt.figure(figsize=(10,7),dpi=220); shap.summary_plot(vals,X,max_display=20,show=False); plt.title("Global TreeSHAP: MoE meta head log-time output"); plt.tight_layout(); plt.savefig(FIGURES/"aft_global_beeswarm.png",bbox_inches="tight"); plt.close()

    # Local cases: shortest, longest, largest under/over error where prediction is available.
    pred = np.asarray(model.predict(X))
    sample["audit_pred_time"]=pred; sample["audit_error"]=pred-sample.duration_time.to_numpy()
    cases={"short":int(np.argmin(sample.duration_time)),"long":int(np.argmax(sample.duration_time)),"under":int(np.argmin(sample.audit_error)),"over":int(np.argmax(sample.audit_error))}
    for name,i in cases.items():
        plt.figure(figsize=(10,6),dpi=220); shap.plots.waterfall(ex[i],max_display=15,show=False); plt.title(f"Local SHAP: {name} incident (MoE meta head output)"); plt.tight_layout(); plt.savefig(FIGURES/f"local_{name}_waterfall.png",bbox_inches="tight"); plt.close()

    # True horizon-specific models. Exclude rows censored before each horizon.
    human=[c for c in groups["interpretable"] if c in cols]
    meta_val = meta[meta.chrono_split.eq("val")].iloc[:1500]
    sel = pd.Series(np.abs(explainer.shap_values(meta_val[cols])).mean(0), index=cols).sort_values(ascending=False)
    top_human = [c for c in sel.index if c in human and c in df.columns][:20]

    dyn=[]; horizon_metrics=[]
    for t in HORIZONS:
        mtr,ytr=observable_horizon(train,t); mte,yte=observable_horizon(sample,t)
        clf=xgb.XGBClassifier(n_estimators=350,max_depth=4,learning_rate=.04,subsample=.85,colsample_bytree=.85,eval_metric="logloss",random_state=42,n_jobs=-1)
        clf.fit(train.loc[mtr,top_human].fillna(0),ytr[mtr])
        p=clf.predict_proba(sample.loc[mte,top_human].fillna(0))[:,1]
        horizon_metrics.append({"horizon_min":t,"n_test":int(mte.sum()),"auc":roc_auc_score(yte[mte],p) if len(np.unique(yte[mte]))>1 else np.nan,"brier":brier_score_loss(yte[mte],p)})
        sx=shap.TreeExplainer(clf)(sample.loc[mte,top_human].fillna(0)); a=np.abs(sx.values).mean(0); share=100*a/max(a.sum(),1e-12)
        dyn.extend([{"feature":f,"horizon_min":t,"importance_share":s} for f,s in zip(top_human,share)])
    dyn=pd.DataFrame(dyn); dyn.to_csv(REPORTS/"time_varying_shap.csv",index=False); pd.DataFrame(horizon_metrics).to_csv(REPORTS/"horizon_classifier_metrics.csv",index=False)
    pivot=dyn.pivot(index="feature",columns="horizon_min",values="importance_share").fillna(0)
    fig,ax=plt.subplots(figsize=(9,7),dpi=220); im=ax.imshow(pivot,cmap="viridis",aspect="auto"); ax.set_yticks(range(len(pivot)),pivot.index); ax.set_xticks(range(len(pivot.columns)),[f"{c}m" for c in pivot.columns]); fig.colorbar(im,ax=ax,label="Mean |SHAP| share (%)"); ax.set_title("Time-varying predictive importance"); plt.tight_layout(); plt.savefig(FIGURES/"time_varying_importance_heatmap.png",bbox_inches="tight"); plt.close()
if __name__=="__main__": main()
