# ClearRoute final methodology audit

18 December 2026 · Limited Stage 2 · Dallas offline simulation · research/clearroute-v2 at c349906648c04d6606fd0ffbe10cc3ad2f4e9807 plus uncommitted sprint files

**The decision screen preserved all 120,000 recorded choices.** In four paired timing trials it reduced the cost of V2 and both Kaplan–Meier (KM) policies. It slowed status-only routing. The most defensible research finding about forecast quality remains negative. Improving average persistence prediction did not deliver a meaningful, repeatable travel-time improvement over current status in these scenarios.

The work supports an **offline replay of recorded forecasts and simulated routes**. The current demonstration and routing experiment consume different prediction products. An integrated presentation must resolve that mismatch before attributing a route to a displayed forecast.

[Fresh replay and exact commands](reports/v3/limited_stage2_replay/README.md) · [Original validation](validation/README.md) · [Stage 1 experiments](reports/v3/phase3b_empirical/PHASE3B_STAGE1_SUMMARY.md) · [42 passing tests](reports/v3/limited_stage2_replay/test_results.txt)

## 1. What is connected today

The pipeline crosses file boundaries. Historical training produces forecasts keyed by ID. The controlled route experiments read saved forecasts and freeze selected graph and demand inputs into ten manifests. Ordinary routing receives current observations and policy-specific forecasts. Reported end time drives the simulated environment and retrospective evaluation. Limited Stage 2 reconstructs those histories to check route equivalence and measure scoring time. No predictions were retrained or input datasets changed for this audit.

### Available evidence

| Local input | Coverage and use |
|---|---|
| [Structural table](data/processed/structural_feature_table.parquet) | 449,669 US reports × 39 columns. Start and end timestamps, coordinates, description, road and weather fields, derived features, capped times and censor flags. The initial sampled raw CSV is absent. Upstream exclusions cannot be fully reconstructed. |
| [Semantic table](data/processed/us_accidents_semantic_features_85k.parquet) and [embeddings](data/processed/us_accidents_embeddings_85k.parquet) | 85,000 semantic IDs and 75,770 IDs with 64 embedding coordinates. A separate [annotation pilot](annotations/semantic_annotation_pilot_labelled.csv) and keyword and TF-IDF baselines are auxiliary evidence. |
| [Fused table](data/processed/fused_multimodal_table.parquet) | 75,770 × 153. Chronological counts are 53,039 train and 7,577 each validation, calibration and test. Training eligibility for KM uses this split. Structural and fused split labels differ for 532 shared IDs. |
| [Calibration](reports/reliability/calibrated_calib_predictions.parquet), [test](reports/reliability/calibrated_test_predictions.parquet), [reliability gate](reports/reliability/reliability_gate_test_results.parquet) | 7,577 rows each. Test contains 7,536 exact and 41 right-censored observations. The reliability test Parquet is the authoritative source for the frozen routing experiment. Other CSVs and the unified Parquet are not interchangeable. |
| [Dallas graph](data/cache/osm_us_32p7732_m96p7849_2500m.graphml) and [scenario plan](reports/v2/day2/study01/scenarios/plan.json) | Cached 2,500 m graph with 2,170 nodes, 5,301 directed edges and 5,294 after parallel-edge reduction. Ten synthetic origin–destination problems with fixed candidates and initial state. A second local graph is outside this experiment. There are no measured traffic demand, queue service or lane reopening series. |
| [Iowa assessment](reports/reliability/iowa_target_status.json) | 627,473 derived domain-shift rows. Only latitude and longitude were directly mapped in the [mapping audit](reports/reliability/iowa_feature_mapping_audit.json). No verified duration target. No Iowa accuracy or routing claim follows. |

The [input inventory](reports/v3/diagnostics/input_inventory.csv) gives file-level lineage. The [label audit](reports/v3/diagnostics/DURATION_LABEL_AUDIT.md) documents missing inputs, exclusions and geographic overlap.

### Features and transformations

1. **Governance.** [Structural preparation](src/phase0_governance_and_structural.py) requires valid identifiers, timestamps, location and durations of at least one minute. It deduplicates by start minute and coordinates rounded to four decimals. Reported termination minus start is a duration proxy. In the available tables both duration and raw_duration_mins cap at 1,440 minutes. A value at or above the cap is censored. The uncapped tail requires timestamps.
2. **Alignment.** [Fusion](src/phase1_stage3_alignment_and_fusion.py) intersects IDs, removes free text and JSON from the semantic block, and produces 30 structured, 47 semantic, 64 embedding and three quality columns plus metadata. Structured fields cover severity, position, reported extent, text length, street and geography, weather, visibility, precipitation, junctions, signals, light, calendar cycles and rush hour. Two prior-incident features use a two-mile neighborhood, a recent 60-minute active window and a 30-minute post-clearance window. Semantic fields include type, vehicles, spill, injury, blockage, response and uncertainty indicators and group scores. Quality uses tabular completeness, normalized log description length and the share of eligible binary tags present. Local extraction scripts exist. The exact generator and version of the cached 85k products remain unverified.
3. **Duration prediction.** The [gated fusion implementation](src/moe_residual_gated_with_aft.py) constructs three five-fold XGBoost logistic accelerated failure time (AFT) experts. Expert 0 uses structured fields. Expert 1 uses the first 14 structured columns, 16 training PCA components of embeddings and an out-of-fold ridge summary. Expert 2 uses all structured and semantic inputs plus a semantic ridge summary. Each ridge block incorporates the first ten structured columns. A ridge gate learns relative expert precision from quality, semantic tags, distance, severity, time and nearby-incident context. Softmax weights combine expert log predictions. The 83 meta inputs include expert outputs, blend, weights, disagreement, gate context and the first 16 structured fields. The [archived tree split counts](reports/v3/diagnostics/archived_aft_features.csv) distinguish available from actually split-on features.
4. **Forecast products.** The archived AFT meta head uses logistic log-time scale about 0.72. The exported AFT time applies a validation-selected 0.35 time multiplier between clipping steps. The archived point blend combines 9% AFT and 91% CatBoost MAE. CatBoost quantile heads supply lower and upper predictions. The 0.35 time multiplier is independent of the 35% traffic capacity setting. The [archived inference audit](reports/v2/day2/study01/scenarios/forecast_audit.json) reconciled the saved test AFT times within 0.000080 minutes. The export code stores meta heads and matrices. The available bundle lacks the full upstream transforms, folds and fitted gate needed to recreate arbitrary new-report inference from those heads alone.
5. **Intervals and selective prediction.** [Conformal calibration](src/conformal_calibration.py) used 7,553 exact calibration cases with adjustment −12.18 minutes. [Exact test coverage](reports/reliability/calibration_metrics.csv) was 79.13% against an 80% target. This measures marginal interval coverage. [Reliability gating](src/reliability_gate.py) combines validation percentiles of a joint isolation-forest anomaly score and forecast width with default weights 35% and 65%. It also scores structured, semantic, embedding and quality groups. Review and abstention cutoffs use validation quantiles. The resulting flags are separate from the learned expert weights.
6. **Empirical alternatives.** [KM preparation and scoring](src/phase3b_survival.py) uses only training start, follow-up, censor flag and split, with ID for audit. The first validation start, 2021-07-17 15:14, is exclusive. Of 25 ongoing reports, 18 had reached the cap and seven needed administrative censoring. Global retained 53,039 starts, 52,826 events and 213 censors. Recent retained 12,985 starts, 12,794 events and 191 censors using the last training start minus 365 days. Both use right-continuous survival and conditional event masses. Unresolved mass at 1,440 minutes remains persistent for scoring. Unsupported probability horizons and empty risk sets are rejected. [Protocol and cutoff checks](reports/v3/phase3b_empirical/EVALUATION_PROTOCOL.md).

### What reaches the router

[Scenario construction](src/day2_scenarios.py) uses test position and description to match the reported road and any heading. It freezes the edge, routes, ambient state, departures, forecast and simulator truth. The [new linkage check](reports/v3/limited_stage2_replay/forecast_linkage.csv) matched all ten manifests by ID on AFT time, Q50, calibrated bounds and simulated duration. All ten happen to have PREDICT status. Eligibility does not consult the reliability gate. The full gate output contains 6,746 PREDICT, 707 review and 124 abstention cases.

| Policy | Decision input and interpretation |
|---|---|
| Status-only | Assume indefinitely reduced service while active. After observed clearance use actual restoration time and current backlog. |
| Point | While active use the later of current age and stored pred_aft_time as the clearance time. This baseline shares its median with V2. |
| V2 | Use pred_aft_time as working median m and scale 0.82. Survival is S(x) = 1 / [1 + (x/m)^(1/0.82)]. Persistence is S(t+h)/S(t). Score expected FIFO wait over 32 equal conditional probability midpoints. |
| KM-Global and KM-Recent | Use elapsed age and the respective frozen population curve. Integrate FIFO waiting over the full conditional clearance mass. Pool only times beyond when service of the backlog ahead would finish even under disruption. |
| Greedy oracle | Use simulator clearance for this departure, without knowledge of later assignments. It is a retrospective comparator and does not optimize fleet outcomes. |
| Dynamic normal time | Minimize current normal path seconds. |
| Adapted EBKSP | Use blended Q50, scale 0.68, threshold 0.40, calibrated interval width, normalized time, detour, exposure, congestion and route counts. Its score has no seconds interpretation. |

Only the first, V2 and the two KM policies enter the supplied screening validation. The other four remain Stage 1 comparators. Expected queue waiting depends on the timing of recovery before entry and during service. A single persistence probability cannot generally reproduce these scores.

### Implemented components outside this decision path

* [TreeSHAP](src/treeshap_analysis.py) explains the CatBoost MAE meta head in minutes on a sample. A plot title referring to AFT log time conflicts with the [additivity record](reports/reliability/shap_additivity_check.json). Horizon classifiers explain their own predictions. The traditional duration baselines, SHAP comparisons and causal firewall do not adjust these queue scores. [Direction agreement](reports/reliability/shap_hbdm_consistency_summary.json) provides no causal identification.
* Previous mixture-of-experts variants, feature ablations, reliability abstention, Iowa transfer analysis, separate arrival-curve interpolation, legacy assignment loops and static comparisons are outside this replay. Existing graph initialization, candidate generation and EBKSP probability code are reused selectively. The older [US loop](src/run_us_routing_evaluation.py) sets horizons using actual duration and has a separate display ETA derived from truth. Its results cannot establish decision-time validity for the revised policies.
* The [existing Phase 1 demonstration](app_phase1_demo.py) reads final_gated_predictions_85k.csv and the fused table. Locally fetched or cached tags are displayed alongside a stored prediction. They do not recompute it. Its curve is derived from quantiles and its example pool filters on actual interval coverage. See the demonstration blockers below. The decision screen and break-even analysis remain in validation/ only.

## 2. Simulation and decision validity

**Scope.** Of 7,577 test reports, 7,564 fell outside the buffered study area and three more failed matching or feasibility. The [selection ledger](reports/v2/day2/study01/scenarios/selection.csv) retains every outcome. [Directed matching](src/dallas_matching.py) uses a Dallas-specific road alias list, a 100 m limit, reported direction where present and numeric node order for edges within 10⁻⁶ m of minimum distance. Four reports supplied direction. The original route alone traverses the affected edge. Four fixed alternatives bypass it. The synthetic OD construction deliberately makes the original exposed.

**Dynamics.** Every policy starts with fresh loads and an empty queue at onset. Ambient seed 42, class-specific lane capacities and utilization ranges initialize traffic. Departure seeds 42–46 each give 100 sorted uniform departures over 120 minutes independent of clearance. The grid multiplies ambient load by 0.75, 1 or 1.25 and retains 35% or 65% of service while active. Main and high below use 1× and 1.25× at 35%. At departure, edge time is free-flow seconds multiplied by 1 + 0.15 min(load/capacity, 2)⁴. Excess load relaxes exponentially with a 12-minute time constant. Each routed assignment adds 150 vehicles/hour on its path outside the explicit bottleneck.

The [simulator](src/day2_sim.py) restores normal bottleneck background load after assignment and applies no additional incident BPR loss there. The [point queue](src/day2_queue.py) measures vehicles, minutes and rates per minute. A traveler joins at departure plus current upstream time, excluding the bottleneck. Already assigned entrants contribute one vehicle each. Background flow is continuous. Over a constant-rate interval the new queue is max(0, old queue + (arrival rate − service rate) × minutes). Service restores immediately at reported termination in these six conditions. Backlog persists. FIFO waiting is the time to serve vehicles ahead. There is no spillback, finite road storage, within-trip route update or measured demand. Hindsight includes later departures arriving earlier and holds other assignments fixed.

**Information boundary.** At age t, status is active exactly when t < D. The simulator owns D. The ordinary scorer receives current path data, the active flag, rates, current backlog, earlier pending arrivals and only an already observed clearance time. The forecast interface receives no actual remaining time. Earlier assigned arrivals are known commitments, not predictions of later assignments. In [check.py](validation/check.py) the selected route is computed before reading the saved oracle choice or observed remaining time for comparison. Assignment follows that selected route. In the timing harness saved assignments reconstruct subsequent histories outside scoring. Future clearance is used explicitly by the oracle and by evaluation. Existing future-clearance regressions and the new pre-clearance invariance check support this separation for the controlled policies. They cannot certify historical feature availability.

### Why the screen works here

Let B be current normal seconds for route 0, A the lowest bypass cost, and W(x) projected FIFO seconds if restoration occurs x minutes from now. Both paths and earlier assignments are fixed. A later restoration offers no greater service at any time. At each interval the nonnegative backlog update is monotone in initial backlog and grows when service falls. Identical scheduled entrants preserve that order. At entry the later-restoration case has at least as much backlog ahead and no greater subsequent service. Consequently W is nondecreasing, including flat regions where the queue drains or clearance comes too late to help.

For active reports put L = B + W(0) and U = B + W(∞). Every conditional expected score formed from nonnegative masses summing to one lies between these endpoints. Ordered candidate index resolves ties.

| Classification | Rule | Decision |
|---|---|---|
| Cleared | t ≥ D | Use observed recovery and residual backlog directly. |
| Always stay | U ≤ A | Original wins even with persistent disruption. |
| Always divert | L > A | First cheapest bypass wins even after immediate restoration. |
| Sensitive | L ≤ A < U | Evaluate the original policy unchanged. Status still assumes persistence. |

Ties at the upper bound favor staying. A tie only at the lower bound is sensitive. The first bypass in candidate order wins equal bypass costs. If the wait is constant and tied, the upper test resolves it. The proof assumes one exposed original, fixed bypass costs, positive service and the specified queue. It cannot be transferred unchanged to multiple affected candidates, changing downstream costs, network spillback or the normalized EBKSP score.

**Break-even calculation.** On sensitive states, zero remaining time is feasible. The approach time plus the persistent wait in minutes plus one minute is infeasible because the entry backlog would already have been served under persistent conditions. Bisection retains the last feasible side of B + W(x) ≤ A, including ties, for 38 iterations. The largest reconstructed bracket was about 1.21 × 10⁻¹⁰ min. The supplied 10⁻⁷ min slack applies only to retrospective comparison. The classifications also agree without that slack. A breakpoint is a remaining clearance duration, potentially after entry, and is specific to that snapshot. It is neither a universal diversion rule nor a probability threshold.

The [independent arithmetic check](validation/audit_replay.py) used the same reconstructed states and a separate service calculation. It checked oracle costs across 30,000 status states, monotonicity at selected times and both sides of every sensitive limit. Maximum absolute projected oracle wait error was below 10⁻¹² s. In main, 401 active states warranted bypassing despite a nonnegative normal detour and immediate restoration. At high demand, 49 already-cleared departures still had positive projected waits on the exposed path. Discarding residual queues would change the decision problem.

## 3. Replay and benchmark results

### Reproduction

The supplied script verified all six conditions. The 1,200 runs cover 120,000 choices on four separate policy histories with **zero route mismatches**. Observed queue differences were under 10⁻⁶ vehicles. All 24 input hashes matched. The input ledger, run counts and summary were byte-identical to validation/results/. [Comparison](reports/v3/limited_stage2_replay/file_comparison.csv) · [Detailed checks](reports/v3/limited_stage2_replay/audit_checks.txt)

The thresholds file differed in 132 of 2,585 rows. Keys, ages and every oracle-change flag matched exactly. Twenty approaches differed by at most 1.78 × 10⁻¹⁵ min, 12 limits by at most 3.56 × 10⁻¹⁵ and 108 observed durations by at most 1.43 × 10⁻¹⁴. Some fields overlap. Every discrepancy was within two local floating-point spacings. All 20 changed approaches exactly match the round-trip Stage 1 values in the fresh run. The script parses fixed CSVs at default precision. All fresh remaining times reproduce that parsing and both versions agree with D − t within 10⁻¹² min. The nearest observed clearance was 0.003734 min from a limit. The evidence supports numerical variation with no decision effect. The supplied environment record cannot identify a unique library or platform cause. [Differing cells](reports/v3/limited_stage2_replay/threshold_differences.csv) · [Threshold checks](reports/v3/limited_stage2_replay/threshold_audit.csv)

| Demand | Retained | Always stay | Always divert | Sensitive | Oracle changes | Median sensitive limit, min |
|---:|---:|---:|---:|---:|---:|---:|
| 1× | 35% | 1,616 | 1,406 | 416 | 34 | 6.628 |
| 1× | 65% | 2,103 | 1,335 | 0 | 0 | — |
| 0.75× | 35% | 1,813 | 1,385 | 240 | 0 | 5.668 |
| 0.75× | 65% | 2,169 | 1,269 | 0 | 0 | — |
| 1.25× | 35% | 600 | 1,057 | 1,781 | 121 | 7.205 |
| 1.25× | 65% | 1,713 | 1,577 | 148 | 0 | 5.735 |

Each status row also has 1,562 cleared departures. Across 30,000 departures there were 9,372 cleared and 20,628 active, including 10,014 always stay, 8,029 always divert and 2,585 sensitive (12.53% of active). Only 155 sensitive states led to an oracle change. V2's own history has one more sensitive state. [Counts by history](reports/v3/limited_stage2_replay/summary.csv)

The supplied validator also reads the KM follow-up CSV with default precision. The benchmark uses round-trip parsing for both timed paths. The two parses differ on 3,944 training times by at most 2.28 × 10⁻¹³ min. Both reproduced every saved choice. This parsing difference cannot explain the status thresholds, which use no KM inputs.

### Computational cost

The [offline benchmark](validation/benchmark.py) timed the original and screened scorers on exactly the same reconstructed states for each policy. Each block used two 200-state warm-ups followed by four paired passes of 5,000 states with alternating order. Each trial sums six blocks per policy. Timers include choice selection and list collection, including cleared decisions. They exclude model preparation, I/O, traffic reconstruction, truth checks and all break-even root finding. The standalone active screen time is a gross bound-check measurement. Screened decision time already includes that work.

| Policy | Active forecast calls avoided per pass | Median ordinary s | Median screened s | Median active screen s | Median paired time reduction | Faster trials |
|---|---:|---:|---:|---:|---:|---:|
| Status | No forecast | .1635 | .2367 | .1714 | −44.98% | 0/4 |
| V2 | 18,042 / 20,628 | 2.7560 | .3443 | .1606 | 87.47% | 4/4 |
| KM-Global | 18,043 / 20,628 | 10.8661 | 2.6804 | .1518 | 75.58% | 4/4 |
| KM-Recent | 18,043 / 20,628 | 6.7211 | 1.3524 | .1472 | 79.88% | 4/4 |

Across four full passes the total ordinary → screened decision times in seconds were status 0.654 → 0.987, V2 10.998 → 1.377, global 46.604 → 11.221 and recent 27.357 → 5.421. The combined 120,000-choice workload took a median 20.881 → 4.674 s per pass and 85.614 → 19.006 s across four passes. This workload includes all four alternatives and is not the latency of a single deployed policy. Median paired percentages are computed before aggregating trials.

V2 skipped 87.46% of active quadratures. Each KM skipped 87.47% of active scorer calls, but its original implementation already skipped integration for equal endpoint waits. Actual KM distribution integrations fell from 4,601 to 2,585, saving 2,016 (43.82%) per policy. The screen has a net benefit for the three forecast scorers on this machine. **Status alone was cheaper without screening.** No application integration was made. [Counts](reports/v3/limited_stage2_replay/benchmark/counts.csv) · [Raw timings](reports/v3/limited_stage2_replay/benchmark/timings.csv) · [Trials](reports/v3/limited_stage2_replay/benchmark/trials.csv) · [Runtime summary](reports/v3/limited_stage2_replay/benchmark/summary.csv) · [Environment](reports/v3/limited_stage2_replay/benchmark/environment.json)

## 4. Research conclusions and evidence limits

The earlier [prediction comparison](reports/v3/phase3b_empirical/EMPIRICAL_SURVIVAL_REPORT.md) and [paired routing study](reports/v3/phase3b_empirical/ROUTING_COMPARISON.md) supply the outcome evidence. This limited replay tests equivalence and computational cost on those inspected histories.

| Supported by this experiment | Boundary of the claim |
|---|---|
| Mean conditional Brier over 63 cells was .18068 for V2, .15712 global and .13868 recent. Mean calibration error was .16954, .13094 and .07777. | The cells reuse reports. On actual main approaches calibration errors were .06365, .06912 and .06285. Better cohort scores do not guarantee better local calibration. |
| Neither KM recovered any of 34 main or 121 high-demand oracle switches. Both tied status in main and four other conditions. | At high demand one additional mistake on A-4552245, seed 46, cost the deciding driver .0213 s. Feedback saved 2.768 s over 5,000 trips. This is insufficient evidence for meaningful incremental benefit. |
| Main V2 saved .01293 s/trip versus status. All 12 direct V2 changes on the status history were harmful. At high demand V2 lost .00757 s/trip. The greedy oracle saved .08559 and .47198 s/trip respectively. | Same-state gains freeze other assignments. Full replay changes later loads and route choices. A greedy oracle has no guarantee of optimal fleet outcomes. Comparing with dynamic normal time alone cannot isolate the value of forecasting beyond observed status. |
| The [AFT waiting floor](reports/v3/diagnostics/ROUTING_OPPORTUNITY_ANALYSIS.md) prevented a median-only correction at the fixed scale and 32 nodes on all 155 switches. Alternative empirical shapes sometimes reduced waits below that floor. | None crossed the relevant detour costs. KM also drops incident-specific inputs. The comparisons cannot separately identify the causal effect of distribution shape. |
| Screening preserved decisions and reduced computation for V2 and both KM forecasts on the frozen grid. | Equivalent routes imply no travel-time improvement from screening itself. There is no measured end-to-end application acceleration, live performance guarantee or validation beyond these histories. |

### Remaining validity and leakage risks

* **Covariate look-ahead is established.** Frequency transformations for city, county, state, street and weather matched whole-cohort frequencies. Factorization, imputation and log text-length scaling occur before the fused split. The archived AFT trees use those frequency fields and text quality. The fallback TF-IDF/SVD path fits on aligned text. Its use for the cached vectors is unverified. The magnitude of any resulting bias is unknown.
* **Outcome maturity differs from start-time ordering.** Seven capped training labels extended into validation and one calibration label into test. KM addressed the training boundary. Historical ML and conformal artifacts cannot be recertified by that adjustment. Administrative censoring assumes sufficiently independent follow-up. Shuffled expert folds, validation-derived expert scaling applied to out-of-fold inputs, in-sample learned gate weights for meta training and repeated validation use weaken a strict as-of interpretation. Capped point and quantile losses differ from right-censored AFT likelihood.
* **Report versions are missing.** Severity, extent, narrative and weather may have changed. Nearby features use earlier reports' end times to infer activity or recent closure, assuming immediate observation. Equal-start ordering and 25,000-row chunks can affect neighbor counts. Direct future-target use by ordinary queue scorers was not found. A claim of an entirely leakage-free prediction pipeline is unsupported.
* **Selection and transportability.** The Dallas aliases and cases were already examined. The original pilot case was inherited. Requiring exact outcomes, geographic feasibility and both path types changes the population. Five of ten durations are exactly 75 minutes. Only A-4842117 accounts for the main oracle benefit. Repeated seeds and histories are not independent incidents. There is no evidence here of physical reopening accuracy, causal feature effects, transferable real-world savings or independent prospective confirmation.

## 5. Critical issues before an integrated demonstration

| Priority | Required resolution within the existing framework |
|---|---|
| 1. Give each displayed route a traceable forecast | Use the pinned reliability test Parquet and frozen scenario by unique ID. Check the manifest values and hashes. The demo CSV point differs by over one minute from routing AFT on 7,505 rows and from blended Q50 on 7,155. Its semantic density ranges from 539.62 to 1,242.71 on all 7,577 rows, outside the intended 0–1 range. The authoritative table ranges from 0 to .25. These products cannot be presented as one calculation. [Measured differences](reports/v3/limited_stage2_replay/audit_checks.txt) |
| 2. Resolve model version and label semantics | The modified local split CSV differs from the pinned AFT time by over one minute on 7,232 IDs and the unified file on 7,522. Use the recorded artifact hashes. Distinguish AFT median, blended point, calibrated interval, conditional persistence and expected FIFO wait. Label the selected scale. A quantile-derived display curve does not reproduce V2 scoring. Never run a fallback fitter to fill a missing field in a demonstration. |
| 3. State the operating mode and information boundary | Use a recorded-case replay. Keep simulator duration, observed remaining time, oracle choice and retrospective break-even inspection separate from the ordinary decision display. Reveal actual outcomes only during evaluation. A new report or a changed tag cannot be advertised as producing a new validated forecast through the available saved tables. |
| 4. Avoid selection and gate misrepresentation | Replace outcome-dependent example selection in any future integrated presentation with explicit frozen IDs or outcome-blind ordering. Label historical favorable examples. Display reliability flags as advisory unless a policy actually consumes them. All ten selected cases are PREDICT, so the routing study provides no evidence on review or abstention handling. |
| 5. Preserve the tested experiment | Keep route order, traffic units, departure schedule, status observations and queue recovery consistent. Show a matched status comparison, individual choice and full fleet effect separately. Mark synthetic demand and reported termination clearly. Keep the screen offline unless a future implementation preserves the tested assumptions and passes equivalence tests. |

**Final scope.** This audit leaves model weights, datasets, historical reports, original validation files, simulator, routing policies and demonstration code unchanged. The new code is confined to offline validation and regression tests. No frontend or further research stage was started.
