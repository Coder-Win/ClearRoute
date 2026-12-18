"""The presentation sequence. Quantities are read separately from the evidence."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mentor_review'
P='final_review/PREDICTION_COMPARISON'
R='final_review/ROUTING_COMPARISON'
S='v3/phase3b_empirical/'
V='v3/limited_stage2_replay/'
L='reliability/'
D='v2/day2/study01/'
# Title, evidence, implementation, question, method, interpretation, limit, formula
pages=[
('Executive Overview',S+'prediction_means','reports/final_review/FINAL_PERFORMANCE_REPORT.md','Does predicting the end of a disruption change the best route?','Follow the evidence from recorded reports through duration estimates to matched Dallas simulations. Read timing separately.','Mixed. Empirical survival scored better, yet fleet benefits were small and unstable.','These are saved results from selected cases. A faster calculation cannot shorten a journey by itself.',''),
('Dataset and Preprocessing',L+'split_summary','src/phase0_audit.py','Which reports can support a fair test?','Profile missing fields and durations, then separate training, validation, calibration and test by start time. Treat capped follow-up as censored.','Report counts change with eligibility. Exact outcomes form a smaller error sample.','Reported termination can differ from reopening. The structural and fused cohorts have different cut dates.','observed time = min(duration, follow-up limit)'),
('Structural Feature Engineering','phase0/feature_policy_summary','src/phase0_governance_and_structural.py','Which fields were available when a decision was made?','Classify fields by availability and leakage risk. Build location, time, road and nearby incident features.','A policy flag explains why a field needs review. It cannot certify its historical availability.','Full-cohort frequency encoding and imputation expose future covariate information.','missing share = missing rows / rows'),
('LLM Semantic Extraction','phase0/final_extraction_comparison','src/semantic_extraction/compare_baselines.py','Can free text reveal blockage and incident type?','Compare keyword rules, TF-IDF and schema-based language model tags on the saved annotation evaluation. Inspect each field.','Insufficient evidence. The LLM defines the silver labels and its F1 is assigned by code. It has no independent accuracy score here.','Sparse labels limit generalization. Saved tags can differ from a fresh local model response.','F1 = 2 TP / (2 TP + FP + FN)'),
('Text Embeddings and Multimodal Fusion','v3/diagnostics/input_inventory','src/phase1_stage3_alignment_and_fusion.py','Can records from different representations be linked safely?','Align by incident ID. Combine structured variables, semantic indicators, reduced text vectors and quality fields.','Overlap counts identify which rows can be compared. Equal IDs alone do not guarantee equal forecasts.','Column counts include metadata and targets. Dropped records may change the population.','joined IDs = intersection of input IDs'),
('Incident Duration Prediction',P,'src/moe_residual_gated_with_aft.py','Which estimate best represents the recorded duration?','Compare parametric models with the mixture of experts on exact endings. Separate the blended median from the AFT time used for routing.','Mixed. Q50 lowers median error versus Weibull. Routing AFT has a larger median error and a long error tail.','Capped ablations and exact-outcome errors have different denominators. Historical feature timing weakens prospective claims.','log T = location + scale × logistic noise'),
('Uncertainty and Reliability Calibration',L+'calibration_metrics','src/conformal_calibration.py','How often does the reported interval contain the outcome?','Compare raw quantiles and conformalized intervals on exact test endings. Inspect error by gate status and matched retention.','Coverage moves closer to the nominal target and intervals narrow. Width-only selection has lower errors at matched retention.','The gate is advisory. Higher retention and higher interval coverage answer different questions.','PICP = fraction with lower ≤ outcome ≤ upper'),
('Factor Analysis, SHAP and Explainability',L+'modality_shap_share','src/treeshap_analysis.py','Which inputs influence the fitted output?','Group mean absolute TreeSHAP contributions by modality and inspect local waterfall plots and horizon classifiers.','The expert and router outputs account for the largest attribution share. This describes model dependence.','SHAP measures model contribution, not causation. The separate historical Phase 1 ranking includes raw duration itself, a leakage warning.','model score = expected score + sum of SHAP contributions'),
('Conditional Incident Persistence',S+'prediction_means','src/phase3b_prediction.py','Will a currently active report still be active at arrival?','Condition on survival to the elapsed age. Average the squared probability error across age and horizon cells.','KM-Recent has lower average Brier error than V2. Check calibration bins before drawing a routing conclusion.','Cells reuse subjects. Near-clearance decisions are a narrower population.','P(T > t+h | T > t) = S(t+h) / S(t)'),
('Road Network and Route Generation','final_review/DALLAS_LINKS','src/day2_scenarios.py','Which alternatives were actually available?','Use the cached Dallas directed graph, snap a reported road and direction, then retain the frozen ordered candidate paths.','The linked cases support path inspection. The overlap heatmap is a separate historical comparison.','The origins and destinations are constructed. Lines between nodes approximate road geometry.','path cost = sum of edge costs'),
('Queue Formation and Congestion Recovery',D+'queue_grid/means','src/day2_queue.py','Why can a driver still wait after reported clearance?','Track arrivals and FIFO service at reduced capacity. After restoration, existing backlog drains at the restored rate.','Higher demand increases peak backlog in the main capacity stress test. Compare recovery within one setting.','Rates are assumed. Queue observations occur at departures. No measured spillback or lane reopening is available.','backlog = max(0, previous backlog + arrivals − service)'),
('Routing Performance',R,'src/day2_sim.py','Does forecasting save travel time beyond observing status?','Pair incident, seed and traffic condition. Each policy evolves its own congestion history on the same candidates.','Mixed. V2 saves a small amount at main demand and loses at high demand. Both empirical policies tie status in the main cell.','The oracle knows termination but cannot optimize future assignments. Fixed-state regret and fleet effects differ.','delay = sum(travel time − original free-flow time)'),
('Empirical Survival Comparison',S+'prediction_means','src/phase3b_survival.py','Can historical survival replace a fitted incident distribution?','Compare Kaplan–Meier curves from all eligible training starts and the recent window. Follow-up stops at the training boundary.','Both empirical curves reduce average Brier relative to V2. Neither recovers the fixed-state oracle switches.','Censoring assumptions and cohort drift matter. A survival curve is not an individual guarantee.','S(t) = product of (1 − events / at risk) through t'),
('Decision Sensitivity and Break-even Analysis',V+'status_audit','validation/check.py','Where could better clearance information affect a decision?','Bound route costs under immediate and persistent disruption. For sensitive states locate the wait threshold by bisection.','Only a subset of active decisions is sensitive. Even fewer switch under recorded termination.','Remaining time and oracle choices are retrospective evidence. Ordinary policies cannot use them.','break-even when exposed cost = best bypass cost'),
('Computational Performance','final_review/TIMING_CHECK','validation/benchmark.py','When is it worth screening a decision?','Time paired ordinary and screened passes on saved policy histories. Alternate execution order and summarize paired reductions.','Mixed. Both hosts accelerate the forecast policies. Status slows because its original score is cheap.','Timing excludes loading, graph search, simulation reconstruction and interface latency. The screen stays offline.','saving = median of 100 × (ordinary − screened) / ordinary'),
('Ablation, Sensitivity and Robustness','phase0/overall_modality_ablation_85k','src/moe_residual_gated_with_aft.py','Which additions change measured error?','Hold the architecture fixed and compare feature tiers. Separately vary demand, capacity, scale, restoration and integration resolution.','Mixed. Gated MoE improves over basic joining on median error but falls behind tabular MoE.','The other gated-tier rows reuse joined predictions. The historical aggregate cannot be reconciled with the demo point file.','relative reduction = 100 × (baseline − candidate) / baseline'),
('Iowa Transfer and Domain Shift Evaluation',L+'iowa_ood_summary','src/iowa_transfer_eval.py','How does a change of reporting system affect confidence?','Compare the gate with default-filled inputs and with genuinely overlapping covariates. Inspect out-of-distribution attribution.','The gate decisions change under the mapping. Duration accuracy remains unverified in Iowa.','Iowa lacks a comparable verified clearance outcome. Acceptance is not prediction accuracy.','status share = group count / evaluated count'),
('Reproducibility and Automated Tests','final_review/TIMING_CHECK','reports/final_review/REPRODUCE.md','Can a second environment reproduce the decisions?','Check the Dallas hash, pinned forecast linkage and paired replay counts. Review the saved test logs separately from dashboard tests.','Choices agree across replay checks even though absolute timings vary.','Line endings affect file hashes. The archived local MoE diagnostics describe alternate files.','equivalence requires identical route indices'),
('Consolidated Research Findings',S+'by_condition','reports/final_review/RESEARCH_CLAIMS.md','Which claims survive all checks?','Compare accuracy, route effects and calculation cost separately. Use identical conditions for each contrast.','Mixed. Improved probability estimates and cheaper evaluation coexist with negligible travel gains.','One network, inspected cases and synthetic traffic support exploratory conclusions only.','gain per trip = fleet seconds saved / trips'),
('Complete Output and Artifact Explorer','inventory','results_dashboard/catalog.py','How can a reviewer trace a claim to its source?','Filter the inventory by module or filename. Inspect the schema, open a recorded table and export the source.','Use source paths to distinguish legacy experiments, controlled runs and independent checks.','The inventory is a snapshot. Blank values stay missing. Binary models remain excluded from execution.','')]
titles=[f'{i:02}. {x[0]}' for i,x in enumerate(pages)]
def speech(i):
    title,_,_,q,m,f,l,_=pages[i]
    return f"{q} {m} {f} {l} I would check the population and units in the table before quoting the result. "+('This leads to '+pages[i+1][0].lower()+'.' if i<19 else 'This closes the evidence trail.')



populations=[
'US persistence cohort · changing risk sets across elapsed ages and horizons',
'Fused US reports · chronological train, validation, calibration and test',
'US and Iowa schema profiles · fields classified by availability',
'Pilot labels · agreement with silver references',
'US feature artifacts · ID alignment across processing stages',
'US exact test endings · other stored cohorts isolated in detailed view',
'US calibration and test records with observed endings',
'US explanation sample · attribution to saved model outputs',
'US test reports active at the selected age',
'Dallas selection · five frozen candidate paths per incident',
'Dallas FIFO grid · incident and seed runs, 100 departures per run',
'Dallas controlled simulation · historical and sensitivity groups separate',
'US train curves · conditional evaluation on test reports',
'Dallas status histories · fixed decisions across six conditions',
'Paired policy histories · original and Windows trials',
'US fused test with capped outcomes · historical tiers',
'Iowa crash records · alternative feature mappings',
'Windows and original policy histories · saved logs',
'Phase 3B Dallas grid · one method per traffic condition',
'Research archive · one record per file']


