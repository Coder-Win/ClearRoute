# ClearRoute research context

**The final methodology audit and limited Stage 2 replay are complete.** Read the [audit](../FINAL_METHODOLOGY_AUDIT.md), [replay guide](../reports/v3/limited_stage2_replay/README.md), [handover](CODEX_HANDOVER.md), [findings](RESEARCH_FINDINGS.md) and [decisions](DECISION_LOG.md). Stop here pending a new instruction.

The [Stage 1 comparison](../reports/v3/phase3b_empirical/PHASE3B_STAGE1_SUMMARY.md) supplies the frozen histories. The [supplied screen](../validation/check.py) checks route equivalence. The [arithmetic audit](../validation/audit_replay.py) verifies the thresholds, residual queues and prediction sources. The [benchmark](../validation/benchmark.py) compares decision costs without root finding. [Regression tests](../tests/test_limited_stage2.py) cover the assumptions and information boundary. These are offline checks on the existing inputs. The routing application is unchanged.

The [technical review](../INDEPENDENT_REVIEW_SUMMARY.md) accompanies ClearRoute_Phase3B_Stage1_Review.zip. The archive provides narrow training and test fields for independent scoring and manifest-based replay. Its review/README.md gives the portable commands. The full original input files stay in the checkout.

Stage 1 adds training-only global and recent Kaplan–Meier forecasts through an optional observable queue scorer in day2_sim.py. The original methods, defaults and traffic equations remain in place. The new files are under reports/v3/phase3b_empirical/. Use the [fresh-directory commands](../reports/v3/phase3b_empirical/REPRODUCE.md). The comparison is exploratory.

## Research objectives

ClearRoute is a final-year project on using uncertainty in incident duration to route traffic. The upstream work combines structured, text and semantic features to predict time and quantiles, assess reliability and explain model behavior. The routing study asks whether knowing how likely an incident is to persist until vehicle arrival improves route choices and reduces delay under identical demand.

1. What does conditional duration information add once the router already observes incident status and congestion?
2. How often can even exact clearance knowledge change the best available path? Does a local benefit survive fleet feedback?
3. Do the labels, feature timing and forecast distribution support a physical clearance interpretation? How does calibration vary by elapsed age and approach horizon?
4. How sensitive is any benefit to matching, network geometry, demand, retained capacity and residual queues?

The reference implementation is Coder-Win/ClearRoute at `feat/real-routing-evaluation`, c349906. The research checkout includes additional uncommitted files. All routing results are simulations on a cached Dallas road network. They do not establish real-world delay savings.

## Source map

All module names below are relative to `src/`. The first three rows explain provenance. No training or extraction job is required for replay.

| Files | Responsibility |
|---|---|
| phase0_audit.py, phase0_governance_and_structural.py, semantic_extraction/, phase1_stage3_alignment_and_fusion.py | Reported-duration audit, structural features, text/semantic features and ID alignment. Review configs/, schemas/ and the split audit before reuse. |
| moe_architecture.py, moe_residual_gated_fusion.py, moe_residual_gated_with_aft.py | Historical mixture of experts, residual fusion, logistic AFT and CatBoost heads, validation multiplier and blend. |
| conformal_calibration.py, reliability_gate.py, run_reliability_module.py, utils_reliability.py | Split predictions, intervals, horizon diagnostics and gate. The gate does not select the Day 2 cases. |
| us_graph_initialization.py, run_us_routing_evaluation.py | Original cached graph, ambient state and legacy benchmark. Read active definitions of main, survival_prob and run_simulation_method. Earlier commented code and display ETA are distinct from live decisions. |
| routing_v2.py, run_us_routing_v2.py | Day 1 status observation, conditional survival, candidate times, load updates, offline Dallas run and trace. |
| dallas_matching.py, day2_scenarios.py, day2_audit.py | Projected directed matching, feasibility ledger and frozen trial inputs, read-only committed-head inference. |
| day2_sim.py, day2_queue.py | Common scoring, fresh mutable traffic per method, point queue, service integration, pending arrivals and retrospective cost. |
| day2_run.py, day2_analysis.py, day2_verify.py | Design runs and paired CSVs, summaries/plots/checksums, scenario and outcome reconstruction. |
| phase3a_routes.py, phase3a_opportunity.py | Restore each history, compare decisions on common states, compute paired values and test the waiting limit. |
| phase3a_data.py, phase3a_plots.py, phase3a_verify.py | Inventory, labels, overlap, margins and survival metrics, five figures, consistency checks. |
| phase3b_survival.py, phase3b_run.py | Cutoff and recent eligibility, product limits, AFT adapter, exact conditional FIFO sums, matched replay and fixed status histories. |
| phase3b_prediction.py, phase3b_analysis.py, phase3b_verify.py, phase3b_plots.py | Future-label perturbation, conditional scoring, paired results, full-support checks and figures. Tests are in tests/test_phase3b.py and tests/test_phase3b_prediction.py. |
| tests/test_routing_v2.py, test_us_routing_v2.py, test_day2.py, test_phase3a.py (under tests/) | Timing and leakage, Dallas smoke test, reset, queue units and conservation, numerical tolerance, contrast and survival checks. |

## Inputs and lineage

Paths start at the checkout root. Join predictions by unique `ID`. [Inventory](../reports/v3/diagnostics/input_inventory.csv) gives row counts, columns, coverage and SHA-256 for 16 working inputs. [Forecast audit](../reports/v2/day2/study01/scenarios/forecast_audit.json) gives separate committed hashes. [Plan](../reports/v2/day2/study01/scenarios/plan.json) pins graph and test file.

| Input | Meaning and schema |
|---|---|
| data/cache/osm_us_32p7732_m96p7849_2500m.graphml | Directed Dallas snapshot, 2,170 nodes and 5,301 edges before parallel-edge reduction. Geometry, node IDs, road names and attributes. No measured demand series. |
| data/processed/structural_feature_table.parquet | 449,669 × 39. ID, start/end timestamps, coordinates, description, structural features, split, durations in minutes and censor flag. |
| data/processed/us_accidents_semantic_features_85k.parquet and us_accidents_embeddings_85k.parquet | 85,000 × 50 semantic records and 75,770 × 65 ID plus embedding records. |
| data/processed/fused_multimodal_table.parquet | 75,770 × 153. Aligned structural, semantic and embedding features, timestamps, capped labels and chronological split. Train, validation, calibration and test counts are 53,039, 7,577, 7,577 and 7,577. |
| reports/reliability/calibrated_test_predictions.parquet | **Routing and diagnostic authority**, 7,577 × 164. ID, location and text, timestamps, duration_time, event_observed, time_lower, pred_aft_time, pred_q10/50/90 and cal_q10/90. Times are minutes. Future truth is kept out of non-oracle policy inputs. |
| reports/reliability/calibrated_calib_predictions.parquet | Calibration split. The interval audit uses event_observed, duration_time, pred_q10, pred_q90. Of 7,577 rows, 7,553 have exact outcomes. |
| models/moe/ and reports/phase1/moe_split_predictions.csv at c349906 | Committed meta_features.parquet keyed by ID, feature_manifest.json, XGBoost AFT and three CatBoost heads. Archived CSV agrees with test forecasts. The local modified CSV and reports/reliability/unified_split_predictions.parquet have different predictions. |
| reports/v2/day2/study01/ | scenarios/ contains plan, selection ledger, forecast audit and ten ID manifests. Each stores ordered paths, OD, coordinates, affected directed edge, state over candidate edges, departures, forecasts and simulator-only duration. Each experiment stores design, comparison, means, paired rows and compressed trips. |
| reports/v3/diagnostics/ | One compressed vehicle table per design, per-pair/condition/incident contrasts, opportunity counts, waiting bounds, calibration cells/bins, cohort statistics, logs and PNG/PDF plots. Preserve the history and design keys when joining. |

## Forecast and scoring equations

Let D be reported elapsed minutes until event termination. A vehicle leaves at incident age t and would reach the affected edge after h minutes of travel upstream, excluding that edge. Observation lag is zero. At t ≥ D the active flag is false. Actual D determines realized service and is available in advance only to the labelled clearance oracle in the controlled experiment.

The committed logistic AFT head has log-time location η and scale about 0.72. Its unadjusted median is exp(η). The stored working median is m = clip(0.35 × clip(exp(η), 1, 5000), 1, 1440). The 0.35 time multiplier minimized median absolute error plus 0.30 times mean absolute error at the lower end of the validation grid. The blended Q50 combines 9% m with 91% CatBoost MAE. Separate lower and upper quantile heads are constrained around Q50. Conformal adjustment targets marginal interval coverage on exact records. Conditional probability calibration is a separate question.

* For x in minutes, S(x) = 1 / [1 + (x/m)^(1/σ)]. An active exposed route has p = S(t+h)/S(t). A bypass or cleared report has p = 0. V2 retains the reliability convention σ = 0.82. Legacy EBKSP uses blended Q50 and σ = 0.68.
* Normal route seconds B sum edge times b[1 + 0.15 min(L/C, 2)⁴] with b in free-flow seconds and L,C in vehicles/hour. Load above background decays by exp(−Δt/12) for minutes Δt. Each assignment adds a synthetic 150 vehicles/hour on affected path edges outside the explicit bottleneck queue.
* Preliminary BPR uses Δ = affected edge time at kC minus time at C. The V2 score is B + pΔ. Realized increment is Δ when t+h < D and zero otherwise. Both ratios can saturate.
* In the queue design, normal bottleneck BPR uses background only. There is no incident BPR increment or load pulse there. With background λ and service μ in vehicles/minute, Q′ = max(0, Q + (λ−μ)Δt). An exposed entrant adds one vehicle at entry. Service is kC/60 before D and C/60 afterwards in the main design. Backlog survives restoration. Waiting W is 60 times the minutes to serve the backlog ahead, integrating changing service rates in FIFO order.
* V2 scores B + mean W over 32 conditional clearance quantiles D(u) = [(t^(1/σ) + u m^(1/σ))/(1−u)]^σ with u = (j+½)/32 for j = 0,…,31. Forecasts use observed backlog and previous assignments. Realized entry order can include later departures. Vehicle-level alternatives hold the other assignments fixed.
* Static chooses minimum free-flow time. Dynamic minimizes B. Status assumes the active condition persists, then accounts for observed recovery. Point uses max(t,m) while active. Adapted EBKSP retains its normalized risk score and 0.40 cutoff without a queue predictor. Oracle uses D in the same greedy choice set. All seven policies reset to common exogenous inputs, then develop their own traffic histories.

See [technical definitions](../reports/v2/day2/DAY2_TECHNICAL_REPORT.md) and [diagnostic estimands](../reports/v3/diagnostics/VALUE_OF_INFORMATION.md) for exact metrics, controls and interpretation.
