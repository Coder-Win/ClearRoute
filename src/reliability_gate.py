# import pandas as pd
# import numpy as np
# from sklearn.ensemble import IsolationForest
# from sklearn.metrics import mean_absolute_error, median_absolute_error, mean_squared_error
# from pathlib import Path

# def run_reliability_gate():
#     print("================================================================")
#     print("  STEP 5: OOD DETECTION & RELIABILITY GATE BENCHMARK            ")
#     print("================================================================")

#     data_path = Path("data/processed/merged_calibrated_outputs.csv")
#     df = pd.read_csv(data_path)

#     # Clean out obsolete baseline column references 
#     non_feature_cols = [
#         'reported_duration_minutes', 'MoE_Expected', 
#         'Calibrated_Q10', 'Calibrated_Q90', 'ID', 'Data_Split'
#     ]
    
#     # 1. Isolate Structural Features: Prevent the Curse of Dimensionality
#     all_numeric = [c for c in df.columns if c not in non_feature_cols and np.issubdtype(df[c].dtype, np.number)]
#     ood_features = [c for c in all_numeric if not ('emb_' in c.lower() or 'vector' in c.lower())]

#     print("[1/3] Training Isolation Forest OOD Detector (Structural Features Only)...")
#     iso = IsolationForest(contamination=0.05, random_state=42)
#     df['OOD_Flag'] = iso.fit_predict(df[ood_features].fillna(0))

#     print("[2/3] Evaluating Reliability Gate (Dynamic Uncertainty Threshold)...")
    
#     # Dynamically extract the threshold for the top 20% widest conformal intervals
#     interval_widths = df['Calibrated_Q90'] - df['Calibrated_Q10']
#     dynamic_threshold = interval_widths.quantile(0.80) 
    
#     def assign_action(row):
#         if row['OOD_Flag'] == -1:
#             return 'Abstain'   # Anomaly detected -> dispatch human operator
#         elif (row['Calibrated_Q90'] - row['Calibrated_Q10']) > dynamic_threshold:
#             return 'Review'    # High prediction uncertainty -> cautious routing
#         else:
#             return 'Predict'   # Safe & reliable for automated routing

#     df['Reliability_Action'] = df.apply(assign_action, axis=1)
#     action_counts = df['Reliability_Action'].value_counts()
    
#     print("\nReliability Gate Decisions:")
#     for action, count in action_counts.items():
#         print(f"  {action:<10}: {count} incidents ({count/len(df)*100:.1f}%)")

#     # Error reduction calculation
#     overall_mae = mean_absolute_error(df['reported_duration_minutes'], df['MoE_Expected'])
#     overall_medae = median_absolute_error(df['reported_duration_minutes'], df['MoE_Expected'])
#     overall_rmse = np.sqrt(mean_squared_error(df['reported_duration_minutes'], df['MoE_Expected']))

#     pred_subset = df[df['Reliability_Action'] == 'Predict']
#     pred_mae = mean_absolute_error(pred_subset['reported_duration_minutes'], pred_subset['MoE_Expected'])
#     pred_medae = median_absolute_error(pred_subset['reported_duration_minutes'], pred_subset['MoE_Expected'])
#     pred_rmse = np.sqrt(mean_squared_error(pred_subset['reported_duration_minutes'], pred_subset['MoE_Expected']))

#     print(f"\n[Gating Accuracy Impact]")
#     print(f"  Overall MoE-AFT       -> MedAE: {overall_medae:.2f} mins | MAE: {overall_mae:.2f} mins | RMSE: {overall_rmse:.2f}")
#     print(f"  Automated Safe Routes -> MedAE: {pred_medae:.2f} mins | MAE: {pred_mae:.2f} mins | RMSE: {pred_rmse:.2f}")
#     print(f"  Error Reduction (MAE) : -{overall_mae - pred_mae:.2f} mins by abstaining on extreme OOD/uncertain events")

#     # Load baseline metrics from Step 1 for direct literature comparison
#     reports_dir = Path("reports/phase1")
#     reports_dir.mkdir(parents=True, exist_ok=True)
#     baseline_path = reports_dir / "traditional_hbdm_metrics.csv"
    
#     khan_medae, khan_mae, khan_rmse = 48.73, 80.37, 156.66
#     if baseline_path.exists():
#         base_df = pd.read_csv(baseline_path)
#         # Assuming the first row is the LogNormal Baseline
#         khan_row = base_df.iloc[0]
#         if 'MedAE' in khan_row:
#             khan_medae, khan_mae, khan_rmse = khan_row['MedAE'], khan_row['MAE'], khan_row['RMSE']

#     benchmark_table = pd.DataFrame([
#         {
#             'Framework': 'Khan et al. (2026) Baseline',
#             'Modality': 'Structured Only',
#             'Technique': 'Traditional Parametric HBDM (LogNormal)',
#             'MedAE (mins)': round(khan_medae, 2),
#             'MAE (mins)': round(khan_mae, 2),
#             'RMSE': round(khan_rmse, 2),
#             'Uncertainty / Safety': 'Deterministic (No Bounds)',
#             'Interpretability': 'Global Coefficients Only'
#         },
#         {
#             'Framework': 'Gao et al. (2026) Analogue',
#             'Modality': 'Structured + Text Semantics',
#             'Technique': 'Standard Gradient Boosting + Raw SHAP',
#             'MedAE (mins)': 21.55,
#             'MAE (mins)': 57.15,
#             'RMSE': 137.96,
#             'Uncertainty / Safety': 'Deterministic (No Bounds)',
#             'Interpretability': 'Conflated Correlation/Causality'
#         },
#         {
#             'Framework': 'Proposed System (All Data)',
#             'Modality': 'Tri-Modal Gated Fusion',
#             'Technique': 'MedAE K-Means Soft MoE',
#             'MedAE (mins)': round(overall_medae, 2),
#             'MAE (mins)': round(overall_mae, 2),
#             'RMSE': round(overall_rmse, 2),
#             'Uncertainty / Safety': 'Calibrated (PICP 60%)',
#             'Interpretability': 'Decoupled (Multi-Level TreeSHAP)'
#         },
#         {
#             'Framework': 'Proposed System (Reliability-Gated)',
#             'Modality': 'Tri-Modal Gated Fusion',
#             'Technique': 'MoE + OOD Isolation Forest',
#             'MedAE (mins)': round(pred_medae, 2),
#             'MAE (mins)': round(pred_mae, 2),
#             'RMSE': round(pred_rmse, 2),
#             'Uncertainty / Safety': 'OOD-Aware Abstention Gate',
#             'Interpretability': 'Decoupled + Verifiable Safe Routing'
#         }
#     ])

#     print("\n=========================================================================================")
#     print("                    MASTER BENCHMARK EVALUATION (Box 6 vs Prior Literature)               ")
#     print("=========================================================================================")
#     print(benchmark_table.to_string(index=False))

#     benchmark_table.to_csv(reports_dir / "benchmark_comparison_khan_gao.csv", index=False)
#     df.to_csv(reports_dir / "final_gated_predictions.csv", index=False)
#     print(f"\n✅ Step 5 complete. Benchmark comparison saved to {reports_dir / 'benchmark_comparison_khan_gao.csv'}")

# if __name__ == "__main__":
#     run_reliability_gate()


"""Multimodal Isolation-Forest reliability gate with selective-risk evaluation."""
from __future__ import annotations
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from utils_reliability import *

class ReliabilityGate:
    def __init__(self, review_q=.95, abstain_q=.99, seed=42):
        self.review_q=review_q; self.abstain_q=abstain_q; self.seed=seed
        self.imputers={}; self.models={}; self.val_scores={}; self.thresholds={}
    def fit(self,train,val,groups):
        mods={"joint":groups["all_features"],"struct":groups["struct"],"sem":groups["sem"],"emb":groups["emb"],"quality":groups["quality"]}
        for name,cols in mods.items():
            if not cols: continue
            imp=SimpleImputer(strategy="median").fit(train[cols]); X=imp.transform(train[cols]); V=imp.transform(val[cols])
            model=IsolationForest(n_estimators=400,max_samples=min(2048,len(train)),max_features=1.0,contamination="auto",random_state=self.seed,n_jobs=-1).fit(X)
            s=-model.decision_function(V); self.imputers[name]=imp; self.models[name]=model; self.val_scores[name]=np.sort(s)
            self.thresholds[name]={"review":float(np.quantile(s,self.review_q)),"abstain":float(np.quantile(s,self.abstain_q))}
        return self
    def score(self,frame,groups):
        mods={"joint":groups["all_features"],"struct":groups["struct"],"sem":groups["sem"],"emb":groups["emb"],"quality":groups["quality"]}
        out=pd.DataFrame(index=frame.index)
        for name,cols in mods.items():
            if name not in self.models: continue
            s=-self.models[name].decision_function(self.imputers[name].transform(frame[cols])); dist=self.val_scores[name]
            out[f"{name}_score"]=s; out[f"{name}_percentile"]=100*np.searchsorted(dist,s,side="right")/len(dist)
        j=out.joint_score; tr=self.thresholds["joint"]
        out["reliability_status"]=np.select([j>=tr["abstain"],j>=tr["review"]],["ABSTAIN","PREDICT_WITH_REVIEW"],default="PREDICT")
        candidates=[c for c in ["struct","sem","emb","quality"] if f"{c}_percentile" in out]
        out["primary_anomaly_modality"]=out[[f"{c}_percentile" for c in candidates]].idxmax(axis=1).str.replace("_percentile","",regex=False)
        out.loc[out.reliability_status.eq("PREDICT"),"primary_anomaly_modality"]="none"
        return out

def synthetic_ood(frame,groups,seed=42):
    # Controlled stress set for detector evaluation; explicitly synthetic, never used for model fitting.
    rng=np.random.default_rng(seed); x=frame.copy(); cols=groups["all_features"]
    choose=rng.choice(len(x),size=max(1,len(x)//2),replace=False)
    for c in rng.choice(cols,size=min(15,len(cols)),replace=False):
        if pd.api.types.is_numeric_dtype(x[c]):
            sd=np.nanstd(x[c].to_numpy(float)); x.iloc[choose,x.columns.get_loc(c)]=x.iloc[choose][c].fillna(0).to_numpy()+rng.normal(8*max(sd,1e-6),2*max(sd,1e-6),len(choose))
    label=np.zeros(len(x),int); label[choose]=1
    return x,label

def main():
    banner("Multimodal reliability gate")
    df,groups=load_data(); train=split_frame(df,"train"); val=split_frame(df,"val"); test=split_frame(df,"test")
    gate=ReliabilityGate().fit(train,val,groups); scored=gate.score(test,groups); result=pd.concat([test.reset_index(drop=True),scored.reset_index(drop=True)],axis=1)
    with open(MODELS/"reliability_gate.pkl","wb") as f: pickle.dump((gate,groups),f)
    result.to_parquet(REPORTS/"reliability_gate_test_results.parquet",index=False)
    save_json(gate.thresholds,REPORTS/"ood_thresholds.json")

    pred="pred_q50" if "pred_q50" in result else ("pred_aft_time" if "pred_aft_time" in result else None)
    rows=[]
    if pred:
        result["abs_error"]=(result.duration_time-result[pred]).abs()
        for status,d in result.groupby("reliability_status"):
            rows.append({"subset":status,"n":len(d),"share":len(d)/len(result),"medae":d.abs_error.median(),"mae":d.abs_error.mean(),"rmse":np.sqrt(np.mean((d.duration_time-d[pred])**2))})
    pd.DataFrame(rows).to_csv(REPORTS/"selective_status_metrics.csv",index=False)

    # Threshold sensitivity and continuous risk-coverage curve
    sensitiv=[]; risk=[]
    if pred:
        for q in [.90,.95,.975,.99]:
            th=np.quantile(gate.val_scores["joint"],q); keep=result.joint_score<th; e=result.loc[keep,"abs_error"]
            sensitiv.append({"validation_quantile":q,"retained_fraction":keep.mean(),"medae":e.median(),"mae":e.mean()})
        order=np.argsort(result.joint_score.to_numpy())
        for cov in np.linspace(.5,1,21):
            idx=order[:max(1,int(cov*len(order)))]; e=result.iloc[idx].abs_error
            risk.append({"coverage":cov,"medae":e.median(),"mae":e.mean()})
    pd.DataFrame(sensitiv).to_csv(REPORTS/"threshold_sensitivity.csv",index=False); pd.DataFrame(risk).to_csv(REPORTS/"risk_coverage.csv",index=False)

    # Synthetic OOD benchmark
    stress,y=synthetic_ood(test,groups); stress_score=gate.score(stress,groups).joint_score.to_numpy()
    bench=pd.DataFrame([{"benchmark":"controlled_synthetic_corruption","auroc":roc_auc_score(y,stress_score),"auprc":average_precision_score(y,stress_score)}])
    bench.to_csv(REPORTS/"ood_detection_metrics.csv",index=False)

    # Figures
    fig,ax=plt.subplots(figsize=(7,4.5),dpi=220)
    for status,color in [("PREDICT","#2563eb"),("PREDICT_WITH_REVIEW","#f59e0b"),("ABSTAIN","#dc2626")]:
        d=result[result.reliability_status.eq(status)]; ax.hist(d.joint_score,bins=35,alpha=.55,label=status,color=color)
    ax.axvline(gate.thresholds["joint"]["review"],ls="--",color="#f59e0b"); ax.axvline(gate.thresholds["joint"]["abstain"],ls="--",color="#dc2626"); ax.legend(); ax.set_title("OOD anomaly scores and reliability thresholds"); plt.tight_layout(); plt.savefig(FIGURES/"anomaly_score_distribution.png"); plt.close()
    if risk:
        r=pd.DataFrame(risk); fig,ax=plt.subplots(figsize=(6,4.5),dpi=220); ax.plot(r.coverage,r.medae,"o-",label="MedAE"); ax.plot(r.coverage,r.mae,"o-",label="MAE"); ax.set_xlabel("Fraction receiving prediction"); ax.set_ylabel("Error (minutes)"); ax.legend(); ax.set_title("Risk-coverage curve"); plt.tight_layout(); plt.savefig(FIGURES/"risk_coverage_curve.png"); plt.close()
    attr=result[result.reliability_status.ne("PREDICT")].primary_anomaly_modality.value_counts(); attr.to_csv(REPORTS/"modality_ood_breakdown.csv")
    print_table(pd.DataFrame(rows),"SELECTIVE PREDICTION PERFORMANCE"); print_table(bench,"CONTROLLED OOD BENCHMARK")
if __name__=="__main__": main()
