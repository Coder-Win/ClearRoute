# ClearRoute | Final performance review

**Freeze the research implementation at 7e000a6 for an exploratory, recorded-case demonstration.** The strongest result is a reproducible reduction in the cost of evaluating forecasting policies. A better estimate of how long a report will remain active rarely changed which road a driver should take. The present demo cannot be described as the validated pipeline.

[Claims](RESEARCH_CLAIMS.md) · [Windows benchmark](COMPUTATIONAL_BENCHMARK.md) · [Frontend](FRONTEND_READINESS.md) · [Reproduction](REPRODUCE.md)

## 1   Which prediction does the result describe?

The [reliability split](../reliability/split_summary.csv) covers 75,770 fused US records, with 53,039 train and 7,577 each for validation, calibration and test. The following table uses the 7,536 observed test endings. It excludes 41 right-censored records. Hours of recorded disruption are not verified lane closure durations. Iowa supplies a domain-shift check without comparable clearance labels.

| Exact test | MAE min | MedAE min | RMSE min | MAPE | MedAE reduction vs Weibull |
|---|---:|---:|---:|---:|---:|
| Weibull AFT | 74.51 | 49.11 | — | — | 0% |
| Log-normal AFT | 73.49 | 50.00 | — | — | −1.80% |
| MoE blended Q50 | 68.94 | 35.58 | 126.04 | 80.80% | +27.56% |
| Routing AFT time | 187.23 | 57.55 | 392.38 | 239.08% | −17.17% |

The [parametric fits](../reliability/hbdm_model_comparison.csv) report only two test errors. Their concordance indices are training metrics. The other two rows were recalculated from [pinned forecasts](../reliability/calibrated_test_predictions.parquet) against duration_time, using mean absolute percentage error on positive exact durations. The large AFT tail matters. The [clipping audit](../v3/diagnostics/clipping.csv) finds 572 predictions at the lower limit. The saved AFT time applies clipping and a validation-selected 0.35 multiplier. Its fitted logistic scale was 0.72. The frozen router uses 0.82 as its working scale. These are different parameters from retained road capacity.

![Duration and persistence comparisons](prediction.png)
[Vector figure](prediction.pdf) · [All results with source files](PREDICTION_COMPARISON.csv)

### Reliability and interval calibration

| Eligible population | n | MAE min | MedAE min | RMSE min |
|---|---:|---:|---:|---:|
| PREDICT | 6,714 | 65.96 | 31.83 | 123.14 |
| Review | 700 | 86.88 | 52.66 | 139.30 |
| Abstain | 122 | 130.26 | 92.29 | 188.35 |
| Narrowest intervals at matched count | 6,714 | 62.85 | 30.37 | 118.76 |

The [gate](../reliability/selective_status_metrics.csv) stratifies error. It keeps 89.09% for PREDICT. The [width filter](../reliability/journal_naive_width_filter_comparison.csv) has lower observed errors at that count, with potentially different members. The journal table's 35.19% is arithmetically reproducible but compares a selected subset against full-test Weibull. Exclude it as a like-for-like gain. The [published significance file](../reliability/journal_statistical_significance.csv) compares errors with a constant baseline median. It cannot establish superiority via paired model errors.

The [80% interval test](../reliability/calibration_metrics.csv) moves from 83.36% coverage and 329.39 min mean width to 79.13% and 305.03 min under global conformalized quantile regression. Absolute coverage error falls from 3.36 to 0.87 percentage points. Interval score falls from 418.63 to 417.62. The [one-sided lower bound](../reliability/survival_lower_bound_metrics.csv) covers 83.39% separately. Population coverage cannot guarantee individual coverage or survival calibration.

### Earlier model comparisons

The [85k-labelled ablation](../phase0/overall_modality_ablation_85k.csv) uses the fused test tier with capped outcomes, including censored records by the source code. Its two CSV exports are identical. Keep this stored comparison separate from exact outcomes. Each cell below gives MedAE / MAE in minutes. RMSE and MAPE appear in the CSV.

| Model | Tabular | + semantics | + embeddings | Basic join | Gated tier |
|---|---:|---:|---:|---:|---:|
| XGBoost log | 34.32 / 72.35 | 34.56 / 72.22 | 33.94 / 72.04 | 34.23 / 72.30 | reused |
| XGBoost AFT | 36.40 / 75.12 | 43.19 / 83.32 | 41.16 / 82.14 | 35.51 / 77.31 | reused |
| CatBoost quantile | 34.55 / 73.88 | 35.44 / 73.90 | 34.16 / 72.19 | 31.97 / 74.84 | reused |
| Soft MoE AFT | 35.74 / 78.50 | 41.05 / 83.00 | 44.79 / 96.99 | 44.32 / 94.82 | 36.05 / 75.75 |

[Training code](../../src/moe_residual_gated_with_aft.py) explicitly reuses the first three joined predictions. Only MoE changes in the gated tier. CatBoost join has the smallest stored MedAE, while XGBoost log with embeddings has the smallest MAE. The gated MoE improves over its basic join but falls behind tabular MoE on MedAE. The demo CSV yields 31.10 / 71.42 against its stored target, inconsistent with 36.05 / 75.75. No unique mapping from those historical aggregates to the current demo can be certified.

The CSV preserves earlier comprehensive, v2, tail, MAE-only, traditional and Phase 1 conformal tables by source. Treat each as an isolated archive. The Khan/Gao comparison is an unverified analogue table. The four horizon classifiers use a separate 1,500-record diagnostic sample. Keyword and TF-IDF tables assess semantic labels. No supported standalone historical-mean or median duration score was found on the same exact test. Blank cells mean unavailable or inapplicable.

### Probability of remaining active

[Phase 3B](../v3/phase3b_empirical/EVALUATION_PROTOCOL.md) weights 63 elapsed-time × future-horizon cells equally, with changing risk sets from 7,577 reports. Censoring contributes known positives only where follow-up permits. The same reports recur. ECE uses ten probability bins. A separate approach test uses 3,438 active departures on main status histories.

| Forecast | Mean Brier | Mean ECE | Approach Brier |
|---|---:|---:|---:|
| Status | .35869 | .35869 | .10209 |
| Point | .42152 | .42152 | .28069 |
| V2 | .18068 | .16954 | .09531 |
| KM-Global | .15712 | .13094 | .09144 |
| KM-Recent | .13868 | .07777 | .08620 |

Relative to V2, cohort Brier falls **13.04%** and **23.24%** for global and recent Kaplan–Meier. The latter uses the final 365 days of eligible training starts. Both censor at the training boundary. Earlier [Phase 3A variants](../v3/diagnostics/persistence.csv) are diagnostic only. Aggregate calibration does not resolve the late decision window.

## 2   Controlled routing

The main FIFO cell uses 10 selected Dallas incidents × seeds 42–46 × 100 departures over 120 minutes. Ambient demand is synthetic at 1×, retained capacity 35%, restoration immediate with queue drainage and zero reporting lag. Each method gets the same initial state, five candidates and schedule. Its own assignments change later congestion. Static minimizes free-flow time and dynamic minimizes current normal time on fixed candidates. EBKSP is the adapted score. Status assumes persistence while active. Point uses the AFT time, V2 integrates conditional waits, KM uses empirical survival, and the greedy oracle knows termination.

| Policy | Mean s | Fleet delay s | P95 s | Peak veh | Regret s | Unnecessary / missed | Travel gain vs status |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static | 889.680 | 2,149,603 | 1,107.73 | 590.92 | 345.063 | 0 / 4,578 | −61.379% |
| Dynamic | 702.060 | 1,211,506 | 926.01 | 584.57 | 151.412 | 0 / 493 | −27.347% |
| Adapted EBKSP | 560.742 | 504,912 | 617.73 | 574.45 | 30.447 | 2,980 / 34 | −1.713% |
| Status | 551.297 | 457,692 | 599.95 | 575.14 | .317 | 34 / 0 | 0% |
| Point | 552.892 | 465,665 | 612.94 | 576.48 | 1.815 | 0 / 71 | −.289% |
| AFT V2 | 551.285 | 457,627 | 599.90 | 575.20 | .318 | 34 / 4 | +.00234% |
| KM-Global | 551.297 | 457,692 | 599.95 | 575.14 | .317 | 34 / 0 | 0% |
| KM-Recent | 551.297 | 457,692 | 599.95 | 575.14 | .317 | 34 / 0 | 0% |
| Clearance oracle | 551.212 | 457,264 | 599.90 | 575.14 | 0 | 0 / 0 | +.01553% |

[Phase 3B runs](../v3/phase3b_empirical/runs.csv) supply eight methods. Static comes from the [same Day 2 queue grid](../v2/day2/study01/queue_grid/comparison.csv). All 36 shared method–condition aggregates agree on mean time, delay, P95 and regret within 10⁻⁷ s. The [existing control checks](../v3/phase3b_empirical/routing_checks.txt) document trip-level agreement. Do not count the studies as independent replications.

Delay sums seconds above original-route free flow for 5,000 routed trips only. P95 and peak are means of 50 run-level statistics. Regret is the chosen time minus the retrospective best candidate in the same state. Unnecessary bypasses have a faster exposed alternative. Missed bypasses have a faster detour. Both use a 10⁻⁹ s tolerance. Rates divide by all trips. The CSV also includes mean delay per 100 vehicles, queue at clearance, recovery minutes and observed backlog.

![Main FIFO routing results](routing.png)
[Vector figure](routing.pdf) · [All environments](ROUTING_COMPARISON.csv) · [Incident breakdown](INCIDENT_VARIATION.csv)

### Where the averages change

* Main V2 saved 0.012926 s/trip, or 0.01412% of routed delay. Four runs improved, 46 tied. A-4842117 accounts for the entire gain, 0.12926 s/trip averaged over its five seeds. The other nine incidents tied. V2 introduced 12 errors on fixed status states and recovered zero of 34 oracle switches. A fleet gain can arise through feedback even with worse individual decisions.
* At 1.25× and 35%, V2 lost 0.007565 s/trip, with five better, three worse and 42 tied runs. Each KM saved 2.768 s across 5,000 trips, entirely A-4552245 seed 46. Neither recovered any of the 155 oracle switches across the grid. The high-demand oracle saved 0.472 s/trip. It cannot optimize future assignments.
* At 0.75× and 35%, and at all three 65% settings, status, point, V2, both KM methods and oracle tied on fleet travel. Mean status peaks at 35% rose from 235.77 to 575.14 to 1,038.90 vehicles across demand levels. At 65% they were 1.00, 1.00 and 247.28. These simulated queues have no measured service or spillback validation.
* In Day 2 sensitivity runs, scale 0.72 reduced V2 savings to 0.005886 s/trip. Using 128 integration nodes or a ten-minute restoration ramp separately retained 0.012926 s/trip. The ramp increased V2 mean recovery from 8.91 to 9.92 minutes.

### Historical results stay separate

The [legacy US table](../routing/us_eval/multi_incident_us_benchmark.csv) records 666.37, 528.33 and 526.20 s for Dijkstra, Yen and EBKSP. The [baseline audit](../../ClearRoute-Sprint/BASELINE_AUDIT.md) documents implementation and information-boundary problems. Do not transfer these contrasts to the queue experiment. Day 1 V2 repeats of A-4841366 at seed 42 give 565.195 s mean and 7,894.086 s fleet delay. In the [expanded BPR experiment](../v2/day2/EXPERIMENT_RESULTS.md) V2 lost 0.18974 s/trip to status. Keep pilots, BPR, queue grid and sensitivity rows separate.

## 3   Interpretation and audit boundary

All reductions use 100 × (reference − method) / reference. Routing uses matched condition means or totals, positive for savings. The script checks all 48 Phase 3B travel and delay percentages and the historical journal arithmetic. The 85k gains use rounded source rows. Timing takes the median of paired percentages. No headline averages across traffic settings.

[Feature provenance](../v3/diagnostics/feature_provenance.csv) confirms full-cohort preprocessing before splitting, including location frequency encoding. Imputation, factorization and text scaling expose future covariates. Seven training outcomes extend into validation and one calibration outcome into test. Shuffled folds, validation-derived scaling, in-sample gate inputs and repeated validation use weaken strict chronological claims. [Duplicate checks](../v3/diagnostics/duplicates.csv) show no near train–test pairs under the audited rule. Report revisions and actual observation times remain unknown. This evidence establishes preprocessing contamination risk without demonstrating direct future-label access by ordinary queue scoring.

The repository MoE files differ from the historical local diagnostic inventory. The two Git blobs match the archived hashes in the [forecast audit](../v2/day2/study01/scenarios/forecast_audit.json). The current committed split CSV agrees with all four pinned heads by test ID within 10⁻¹⁰ minutes. Preserve both histories. Use the pinned test Parquet and frozen scenarios for demonstration. See the [final methodology audit](../../FINAL_METHODOLOGY_AUDIT.md) for lineage and [claims register](RESEARCH_CLAIMS.md) for presentation limits.
