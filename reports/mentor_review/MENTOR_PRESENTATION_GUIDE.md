# ClearRoute | Mentor walkthrough

Run `python -m streamlit run app_research_results.py` from the project root. Open Presentation first. Switch to Detailed research for matched contrasts and source downloads.

**10 minutes** — 00 and 01 (1 min), 05 and 06 (2 min), 08 and 09 (2 min), 11 and 13 (2 min), 14 (1 min), 18 and 19 (2 min).

**30 minutes** — Spend one minute per section, then two extra minutes each on 05, 08, 11, 13 and 14. Use the detailed comparison filters during these stops.

## 00. Executive Overview

Open **Overview** in the workbook or this sidebar section. Show brier and calibration error.

method v2, brier 0.18068, ece 0.169543 · method KM-Global, brier 0.157121, ece 0.13094 · method KM-Recent, brier 0.138682, ece 0.0777719

Mixed. Empirical survival scored better, yet fleet benefits were small and unstable.

**Spoken explanation** — Does predicting the end of a disruption change the best route? Follow the evidence from recorded reports through duration estimates to matched Dallas simulations. Read timing separately. Mixed. Empirical survival scored better, yet fleet benefits were small and unstable. These are saved results from selected cases. A faster calculation cannot shorten a journey by itself. I would check the population and units in the table before quoting the result. This leads to dataset and preprocessing.

**Likely question** — Does predicting the end of a disruption change the best route? Follow the evidence from recorded reports through duration estimates to matched Dallas simulations. Read timing separately. These are saved results from selected cases. A faster calculation cannot shorten a journey by itself.

Source — `v3/phase3b_empirical/prediction_means`

## 01. Dataset and Preprocessing

Open **Cohort** in the workbook or this sidebar section. Show duration groups and chronological split.

split train, rows 53039, exact 52833 · split val, rows 7577, exact 7541 · split calib, rows 7577, exact 7553

Report counts change with eligibility. Exact outcomes form a smaller error sample.

**Spoken explanation** — Which reports can support a fair test? Profile missing fields and durations, then separate training, validation, calibration and test by start time. Treat capped follow-up as censored. Report counts change with eligibility. Exact outcomes form a smaller error sample. Reported termination can differ from reopening. The structural and fused cohorts have different cut dates. I would check the population and units in the table before quoting the result. This leads to structural feature engineering.

**Likely question** — Which reports can support a fair test? Profile missing fields and durations, then separate training, validation, calibration and test by start time. Treat capped follow-up as censored. Reported termination can differ from reopening. The structural and fused cohorts have different cut dates.

Source — `reliability/split_summary`

## 02. Structural Feature Engineering

Open **Structure** in the workbook or this sidebar section. Show missingness and policy risk.

leakage_risk CRITICAL, feature_count 2 · leakage_risk HIGH, feature_count 17 · leakage_risk LOW, feature_count 69

A policy flag explains why a field needs review. It cannot certify its historical availability.

**Spoken explanation** — Which fields were available when a decision was made? Classify fields by availability and leakage risk. Build location, time, road and nearby incident features. A policy flag explains why a field needs review. It cannot certify its historical availability. Full-cohort frequency encoding and imputation expose future covariate information. I would check the population and units in the table before quoting the result. This leads to llm semantic extraction.

**Likely question** — Which fields were available when a decision was made? Classify fields by availability and leakage risk. Build location, time, road and nearby incident features. Full-cohort frequency encoding and imputation expose future covariate information.

Source — `phase0/feature_policy_summary`

## 03. LLM Semantic Extraction

Open **Semantic** in the workbook or this sidebar section. Show reference agreement and semantic counts.

field debris, Keyword_F1 1, TFIDF_F1 1 · field disabled_vehicle, Keyword_F1 0, TFIDF_F1 0 · field emergency_response_mentioned, Keyword_F1 0, TFIDF_F1 0.5714

Insufficient evidence. The LLM defines the silver labels and its F1 is assigned by code. It has no independent accuracy score here.

**Spoken explanation** — Can free text reveal blockage and incident type? Compare keyword rules, TF-IDF and schema-based language model tags on the saved annotation evaluation. Inspect each field. Insufficient evidence. The LLM defines the silver labels and its F1 is assigned by code. It has no independent accuracy score here. Sparse labels limit generalization. Saved tags can differ from a fresh local model response. I would check the population and units in the table before quoting the result. This leads to text embeddings and multimodal fusion.

**Likely question** — Can free text reveal blockage and incident type? Compare keyword rules, TF-IDF and schema-based language model tags on the saved annotation evaluation. Inspect each field. Sparse labels limit generalization. Saved tags can differ from a fresh local model response.

Source — `phase0/final_extraction_comparison`

## 04. Text Embeddings and Multimodal Fusion

Open **Fusion** in the workbook or this sidebar section. Show input reduction and feature dimensions.

file fused_multimodal_table.parquet, rows 75770, columns 153 · file structural_feature_table.parquet, rows 449669, columns 39 · file us_accidents_embeddings_85k.parquet, rows 75770, columns 65

Overlap counts identify which rows can be compared. Equal IDs alone do not guarantee equal forecasts.

**Spoken explanation** — Can records from different representations be linked safely? Align by incident ID. Combine structured variables, semantic indicators, reduced text vectors and quality fields. Overlap counts identify which rows can be compared. Equal IDs alone do not guarantee equal forecasts. Column counts include metadata and targets. Dropped records may change the population. I would check the population and units in the table before quoting the result. This leads to incident duration prediction.

**Likely question** — Can records from different representations be linked safely? Align by incident ID. Combine structured variables, semantic indicators, reduced text vectors and quality fields. Column counts include metadata and targets. Dropped records may change the population.

Source — `v3/diagnostics/input_inventory`

## 05. Incident Duration Prediction

Open **Predictions** in the workbook or this sidebar section. Show predicted vs observed and residuals.

method Weibull, medae_min 49.1138, mae_min 74.5074 · method LogNormal, medae_min 49.9968, mae_min 73.4891 · method pred_q50, medae_min 35.58, mae_min 68.9439

Mixed. Q50 lowers median error versus Weibull. Routing AFT has a larger median error and a long error tail.

**Spoken explanation** — Which estimate best represents the recorded duration? Compare parametric models with the mixture of experts on exact endings. Separate the blended median from the AFT time used for routing. Mixed. Q50 lowers median error versus Weibull. Routing AFT has a larger median error and a long error tail. Capped ablations and exact-outcome errors have different denominators. Historical feature timing weakens prospective claims. I would check the population and units in the table before quoting the result. This leads to uncertainty and reliability calibration.

**Likely question** — Which estimate best represents the recorded duration? Compare parametric models with the mixture of experts on exact endings. Separate the blended median from the AFT time used for routing. Capped ablations and exact-outcome errors have different denominators. Historical feature timing weakens prospective claims.

Source — `final_review/PREDICTION_COMPARISON`

## 06. Uncertainty and Reliability Calibration

Open **Calibration** in the workbook or this sidebar section. Show interval examples and coverage.

method raw, picp 0.833599, mpiw 329.392 · method global_cqr, picp 0.791269, mpiw 305.032

Coverage moves closer to the nominal target and intervals narrow. Width-only selection has lower errors at matched retention.

**Spoken explanation** — How often does the reported interval contain the outcome? Compare raw quantiles and conformalized intervals on exact test endings. Inspect error by gate status and matched retention. Coverage moves closer to the nominal target and intervals narrow. Width-only selection has lower errors at matched retention. The gate is advisory. Higher retention and higher interval coverage answer different questions. I would check the population and units in the table before quoting the result. This leads to factor analysis, shap and explainability.

**Likely question** — How often does the reported interval contain the outcome? Compare raw quantiles and conformalized intervals on exact test endings. Inspect error by gate status and matched retention. The gate is advisory. Higher retention and higher interval coverage answer different questions.

Source — `reliability/calibration_metrics`

## 07. Factor Analysis, SHAP and Explainability

Open **SHAP** in the workbook or this sidebar section. Show feature importance and attribution shares.

modality moe_expert_outputs_and_router, percent 68.9496 · modality quality, percent 3.3082 · modality semantic, percent 0.299776

The expert and router outputs account for the largest attribution share. This describes model dependence.

**Spoken explanation** — Which inputs influence the fitted output? Group mean absolute TreeSHAP contributions by modality and inspect local waterfall plots and horizon classifiers. The expert and router outputs account for the largest attribution share. This describes model dependence. SHAP measures model contribution, not causation. The separate historical Phase 1 ranking includes raw duration itself, a leakage warning. I would check the population and units in the table before quoting the result. This leads to conditional incident persistence.

**Likely question** — Which inputs influence the fitted output? Group mean absolute TreeSHAP contributions by modality and inspect local waterfall plots and horizon classifiers. SHAP measures model contribution, not causation. The separate historical Phase 1 ranking includes raw duration itself, a leakage warning.

Source — `reliability/modality_shap_share`

## 08. Conditional Incident Persistence

Open **Persistence** in the workbook or this sidebar section. Show probability reliability plot.

method v2, brier 0.18068, ece 0.169543 · method KM-Global, brier 0.157121, ece 0.13094 · method KM-Recent, brier 0.138682, ece 0.0777719

KM-Recent has lower average Brier error than V2. Check calibration bins before drawing a routing conclusion.

**Spoken explanation** — Will a currently active report still be active at arrival? Condition on survival to the elapsed age. Average the squared probability error across age and horizon cells. KM-Recent has lower average Brier error than V2. Check calibration bins before drawing a routing conclusion. Cells reuse subjects. Near-clearance decisions are a narrower population. I would check the population and units in the table before quoting the result. This leads to road network and route generation.

**Likely question** — Will a currently active report still be active at arrival? Condition on survival to the elapsed age. Average the squared probability error across age and horizon cells. Cells reuse subjects. Near-clearance decisions are a narrower population.

Source — `v3/phase3b_empirical/prediction_means`

## 09. Road Network and Route Generation

Open **Network** in the workbook or this sidebar section. Show frozen path schematic and historical overlap.

ID A-3916434, paths 5, aft 96.0959 · ID A-4299372, paths 5, aft 1,440 · ID A-4552245, paths 5, aft 60.4652

The linked cases support path inspection. The overlap heatmap is a separate historical comparison.

**Spoken explanation** — Which alternatives were actually available? Use the cached Dallas directed graph, snap a reported road and direction, then retain the frozen ordered candidate paths. The linked cases support path inspection. The overlap heatmap is a separate historical comparison. The origins and destinations are constructed. Lines between nodes approximate road geometry. I would check the population and units in the table before quoting the result. This leads to queue formation and congestion recovery.

**Likely question** — Which alternatives were actually available? Use the cached Dallas directed graph, snap a reported road and direction, then retain the frozen ordered candidate paths. The origins and destinations are constructed. Lines between nodes approximate road geometry.

Source — `final_review/DALLAS_LINKS`

## 10. Queue Formation and Congestion Recovery

Open **Queue** in the workbook or this sidebar section. Show peak-case queue and mean recovery.

method static, queue_peak_veh 590.919, recovery_min 9.20142 · method dynamic, queue_peak_veh 584.566, recovery_min 9.07306 · method status, queue_peak_veh 575.14, recovery_min 8.90613

Higher demand increases peak backlog in the main capacity stress test. Compare recovery within one setting.

**Spoken explanation** — Why can a driver still wait after reported clearance? Track arrivals and FIFO service at reduced capacity. After restoration, existing backlog drains at the restored rate. Higher demand increases peak backlog in the main capacity stress test. Compare recovery within one setting. Rates are assumed. Queue observations occur at departures. No measured spillback or lane reopening is available. I would check the population and units in the table before quoting the result. This leads to routing performance.

**Likely question** — Why can a driver still wait after reported clearance? Track arrivals and FIFO service at reduced capacity. After restoration, existing backlog drains at the restored rate. Rates are assumed. Queue observations occur at departures. No measured spillback or lane reopening is available.

Source — `v2/day2/study01/queue_grid/means`

## 11. Routing Performance

Open **Routing** in the workbook or this sidebar section. Show mean trip time and fleet delay.

method oracle, mean_travel_s 551.212, mean_fleet_delay_s 9,145.28 · method status, mean_travel_s 551.297, mean_fleet_delay_s 9,153.84 · method v2, mean_travel_s 551.285, mean_fleet_delay_s 9,152.55

Mixed. V2 saves a small amount at main demand and loses at high demand. Both empirical policies tie status in the main cell.

**Spoken explanation** — Does forecasting save travel time beyond observing status? Pair incident, seed and traffic condition. Each policy evolves its own congestion history on the same candidates. Mixed. V2 saves a small amount at main demand and loses at high demand. Both empirical policies tie status in the main cell. The oracle knows termination but cannot optimize future assignments. Fixed-state regret and fleet effects differ. I would check the population and units in the table before quoting the result. This leads to empirical survival comparison.

**Likely question** — Does forecasting save travel time beyond observing status? Pair incident, seed and traffic condition. Each policy evolves its own congestion history on the same candidates. The oracle knows termination but cannot optimize future assignments. Fixed-state regret and fleet effects differ.

Source — `final_review/ROUTING_COMPARISON`

## 12. Empirical Survival Comparison

Open **Survival** in the workbook or this sidebar section. Show training survival curves.

method v2, brier 0.18068, ece 0.169543 · method KM-Global, brier 0.157121, ece 0.13094 · method KM-Recent, brier 0.138682, ece 0.0777719

Both empirical curves reduce average Brier relative to V2. Neither recovers the fixed-state oracle switches.

**Spoken explanation** — Can historical survival replace a fitted incident distribution? Compare Kaplan–Meier curves from all eligible training starts and the recent window. Follow-up stops at the training boundary. Both empirical curves reduce average Brier relative to V2. Neither recovers the fixed-state oracle switches. Censoring assumptions and cohort drift matter. A survival curve is not an individual guarantee. I would check the population and units in the table before quoting the result. This leads to decision sensitivity and break-even analysis.

**Likely question** — Can historical survival replace a fitted incident distribution? Compare Kaplan–Meier curves from all eligible training starts and the recent window. Follow-up stops at the training boundary. Censoring assumptions and cohort drift matter. A survival curve is not an individual guarantee.

Source — `v3/phase3b_empirical/prediction_means`

## 13. Decision Sensitivity and Break-even Analysis

Open **Sensitivity** in the workbook or this sidebar section. Show decision regimes and break-even thresholds.

condition 0, sensitive 416, switches 34 · condition 1, sensitive 0, switches 0 · condition 2, sensitive 240, switches 0

Only a subset of active decisions is sensitive. Even fewer switch under recorded termination.

**Spoken explanation** — Where could better clearance information affect a decision? Bound route costs under immediate and persistent disruption. For sensitive states locate the wait threshold by bisection. Only a subset of active decisions is sensitive. Even fewer switch under recorded termination. Remaining time and oracle choices are retrospective evidence. Ordinary policies cannot use them. I would check the population and units in the table before quoting the result. This leads to computational performance.

**Likely question** — Where could better clearance information affect a decision? Bound route costs under immediate and persistent disruption. For sensitive states locate the wait threshold by bisection. Remaining time and oracle choices are retrospective evidence. Ordinary policies cannot use them.

Source — `v3/limited_stage2_replay/status_audit`

## 14. Computational Performance

Open **Runtime** in the workbook or this sidebar section. Show paired reductions by host.

method KM-Global, host Windows, paired_pct 72.7298 · method KM-Recent, host Windows, paired_pct 78.9117 · method status, host Windows, paired_pct -37.3028

Mixed. Both hosts accelerate the forecast policies. Status slows because its original score is cheap.

**Spoken explanation** — When is it worth screening a decision? Time paired ordinary and screened passes on saved policy histories. Alternate execution order and summarize paired reductions. Mixed. Both hosts accelerate the forecast policies. Status slows because its original score is cheap. Timing excludes loading, graph search, simulation reconstruction and interface latency. The screen stays offline. I would check the population and units in the table before quoting the result. This leads to ablation, sensitivity and robustness.

**Likely question** — When is it worth screening a decision? Time paired ordinary and screened passes on saved policy histories. Alternate execution order and summarize paired reductions. Timing excludes loading, graph search, simulation reconstruction and interface latency. The screen stays offline.

Source — `final_review/TIMING_CHECK`

## 15. Ablation, Sensitivity and Robustness

Open **Ablation** in the workbook or this sidebar section. Show moe tier error comparison.

Dataset 1. Struct Only, MedAE (Mins) 35.74, MAE (Mins) 78.5 · Dataset 2. Struct+Sem, MedAE (Mins) 41.05, MAE (Mins) 83 · Dataset 3. Struct+Emb, MedAE (Mins) 44.79, MAE (Mins) 96.99

Mixed. Gated MoE improves over basic joining on median error but falls behind tabular MoE.

**Spoken explanation** — Which additions change measured error? Hold the architecture fixed and compare feature tiers. Separately vary demand, capacity, scale, restoration and integration resolution. Mixed. Gated MoE improves over basic joining on median error but falls behind tabular MoE. The other gated-tier rows reuse joined predictions. The historical aggregate cannot be reconciled with the demo point file. I would check the population and units in the table before quoting the result. This leads to iowa transfer and domain shift evaluation.

**Likely question** — Which additions change measured error? Hold the architecture fixed and compare feature tiers. Separately vary demand, capacity, scale, restoration and integration resolution. The other gated-tier rows reuse joined predictions. The historical aggregate cannot be reconciled with the demo point file.

Source — `phase0/overall_modality_ablation_85k`

## 16. Iowa Transfer and Domain Shift Evaluation

Open **Transfer** in the workbook or this sidebar section. Show gate status proportions.

gate_mode full_space_with_defaults, status PREDICT, incident_count 627473 · gate_mode honest_overlapping_covariates_only, status PREDICT, incident_count 582298 · gate_mode honest_overlapping_covariates_only, status PREDICT_WITH_REVIEW, incident_count 44126

The gate decisions change under the mapping. Duration accuracy remains unverified in Iowa.

**Spoken explanation** — How does a change of reporting system affect confidence? Compare the gate with default-filled inputs and with genuinely overlapping covariates. Inspect out-of-distribution attribution. The gate decisions change under the mapping. Duration accuracy remains unverified in Iowa. Iowa lacks a comparable verified clearance outcome. Acceptance is not prediction accuracy. I would check the population and units in the table before quoting the result. This leads to reproducibility and automated tests.

**Likely question** — How does a change of reporting system affect confidence? Compare the gate with default-filled inputs and with genuinely overlapping covariates. Inspect out-of-distribution attribution. Iowa lacks a comparable verified clearance outcome. Acceptance is not prediction accuracy.

Source — `reliability/iowa_ood_summary`

## 17. Reproducibility and Automated Tests

Open **Verification** in the workbook or this sidebar section. Show host reproducibility.

method KM-Global, host Original, paired_pct 75.5849 · method KM-Recent, host Original, paired_pct 79.8828 · method status, host Original, paired_pct -44.9816

Choices agree across replay checks even though absolute timings vary.

**Spoken explanation** — Can a second environment reproduce the decisions? Check the Dallas hash, pinned forecast linkage and paired replay counts. Review the saved test logs separately from dashboard tests. Choices agree across replay checks even though absolute timings vary. Line endings affect file hashes. The archived local MoE diagnostics describe alternate files. I would check the population and units in the table before quoting the result. This leads to consolidated research findings.

**Likely question** — Can a second environment reproduce the decisions? Check the Dallas hash, pinned forecast linkage and paired replay counts. Review the saved test logs separately from dashboard tests. Line endings affect file hashes. The archived local MoE diagnostics describe alternate files.

Source — `final_review/TIMING_CHECK`

## 18. Consolidated Research Findings

Open **Findings** in the workbook or this sidebar section. Show main and high-demand savings.

method status, mean_trip_s 551.297, saved_per_trip_s 0 · method v2, mean_trip_s 551.285, saved_per_trip_s 0.0129263 · method KM-Recent, mean_trip_s 551.297, saved_per_trip_s 0

Mixed. Improved probability estimates and cheaper evaluation coexist with negligible travel gains.

**Spoken explanation** — Which claims survive all checks? Compare accuracy, route effects and calculation cost separately. Use identical conditions for each contrast. Mixed. Improved probability estimates and cheaper evaluation coexist with negligible travel gains. One network, inspected cases and synthetic traffic support exploratory conclusions only. I would check the population and units in the table before quoting the result. This leads to complete output and artifact explorer.

**Likely question** — Which claims survive all checks? Compare accuracy, route effects and calculation cost separately. Use identical conditions for each contrast. One network, inspected cases and synthetic traffic support exploratory conclusions only.

Source — `v3/phase3b_empirical/by_condition`

## 19. Complete Output and Artifact Explorer

Open **Inventory** in the workbook or this sidebar section. Show inventory provenance.

status Consolidated review, files 20 · status Controlled, files 181 · status Historical, files 208

Use source paths to distinguish legacy experiments, controlled runs and independent checks.

**Spoken explanation** — How can a reviewer trace a claim to its source? Filter the inventory by module or filename. Inspect the schema, open a recorded table and export the source. Use source paths to distinguish legacy experiments, controlled runs and independent checks. The inventory is a snapshot. Blank values stay missing. Binary models remain excluded from execution. I would check the population and units in the table before quoting the result. This closes the evidence trail.

**Likely question** — How can a reviewer trace a claim to its source? Filter the inventory by module or filename. Inspect the schema, open a recorded table and export the source. The inventory is a snapshot. Blank values stay missing. Binary models remain excluded from execution.

Source — `inventory`