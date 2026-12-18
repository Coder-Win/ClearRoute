# Research findings through the final methodology audit

## Limited Stage 2 replay

The [reproduction](../reports/v3/limited_stage2_replay/README.md) matched all 120,000 choices. Threshold-table differences affected 132 rows by at most 1.43 × 10⁻¹⁴ minutes. No classifications changed. Of 20,628 active status decisions, 2,585 were sensitive and 155 crossed the limit under recorded termination. Recovery still left a positive projected wait on 49 cleared high-demand approaches. Future termination stays outside ordinary scoring in the controlled replay.

The [paired benchmark](../reports/v3/limited_stage2_replay/benchmark/summary.csv) reduced median paired decision time by 87.47% for V2, 75.58% for KM-Global and 79.88% for KM-Recent. Status time increased 44.98%. Each KM policy avoided 18,043 scoring calls, including 2,016 full integrations. These are offline computation results on the original histories. They add no evidence of travel-time gains.

The [audit](../FINAL_METHODOLOGY_AUDIT.md) matched ten scenario forecasts to the pinned reliability test file. The demo point and routing AFT time differ by over a minute on 7,505 of 7,577 rows. All demo density values fall outside the intended range. Historical feature timing and outcome maturity remain unresolved.

## Review checkpoint

The [technical review](../INDEPENDENT_REVIEW_SUMMARY.md) breaks down effects by incident and seed. The sole gain for either KM policy occurred on A-4552245 at seed 46 under high demand. Across all ten incidents for that seed the gain was 0.002768 s/trip. The other four seeds tied status. The four changed-route drivers lost 14.759 s together and the remaining drivers saved 17.527 s. A separate calculation using the exported fields reproduced all 315 prediction rows and 155 oracle switch identities. These checks reuse the original cases.

## Empirical survival improved prediction without meaningful routing gains

The [Stage 1 experiment](../reports/v3/phase3b_empirical/PHASE3B_STAGE1_SUMMARY.md) administratively censored seven training outcomes unavailable at validation start. KM-Global and KM-Recent beat V2 on Brier in 52 and 59 of 63 test cells. Mean ECE fell from .16954 to .13094 and .07777. On the main active approaches the corresponding ECE values were .06365, .06912 and .06285. Calibration depends on the evaluation population.

Both empirical policies matched status on all 5,000 main decisions, missed all 34 main and 121 high-demand oracle opportunities and created the same one high-demand error. That driver lost .0213 s. The fleet gained 2.768 s across 5,000 high-demand trips through traffic feedback. Four other settings tied. Replacing the AFT shape allowed some waits below its fixed-scale limit, yet every switch still favored a detour under the empirical scores. This is exploratory evidence on the same ten cases.

## Phase 3A baseline

**The study has not established a consistent routing benefit beyond current status.** Main queue V2 saved about 13 milliseconds per trip. Even exact clearance fed to this greedy router saved only 86 milliseconds. Both aggregate improvements came from A-4842117. One network and ten cases do not establish population effects.

## What changed across experiments

**Legacy and Day 1.** The isolated [baseline audit](BASELINE_AUDIT.md) reproduced the 13 non-runtime CSVs. On A-4841366, mean seconds and summed delay seconds for 100 drivers were 622.34 / 13,494.87 for Dijkstra, 522.27 / 3,487.44 for “Yen” and 512.22 / 2,483.24 for EBKSP. Departures depended on the outcome through 1.8D, and one time stood in for both departure and arrival. A separate 0.65D display estimate never reached decisions. The ten-case comparison reused a corridor and selected durations of 20–180 minutes. These numbers cannot rank the later methods.

Day 1 separated the departure schedule, travel to the affected edge, current observation and realized costs. The [saved run](../reports/v2/v2-seed42-aimb2cv8/run.json) used 100 departures over 120 minutes with seed 42 and five candidates. AFT time was 40.01 minutes against 112.82 reported. Mean trip time was 565.1951 s, total delay 7,894.0856 s, with 49 bypasses. Of 100 choices, 11 changed against normal-time ranking and **zero** against active-status persistence on those states. Eight tests passed. Independent reconstruction exposed an opposite-direction tie.

**Day 2.** Directed matching, locked scenarios, identical resets and realized conditions for seven methods made a paired comparison possible. Of 7,577 test cases, 7,564 lay outside the buffered graph envelope and three failed matching or path requirements. [Selection ledger](../reports/v2/day2/study01/scenarios/selection.csv). Three cases × three seeds formed the pilots. All ten cases × five seeds entered expanded runs. BPR ran first. The FIFO model then varied ambient load, retained service, restoration, quadrature and scale. The 19-test Day 2 suite passed. The five designs contain 518 condition–incident–seed combinations, 3,626 method runs and 362,600 trips, including repeated pilot cases. Never pool pilots with expansions.

## Paired outcomes

Phase 3A defines savings as first cost minus second cost. Positive means the second is better. Divide savings by first cost for a relative improvement. Group percentages use sums. Day 2 paired delta columns use **V2 minus status**, the opposite sign. Delay sums realized seconds above the same original free-flow path across 100 routed vehicles, excluding background traffic.

| Status minus comparator | Mean s/trip | Trip improvement | Delay s/100 |
|---|---:|---:|---:|
| BPR → V2 | −0.18974 | −0.0345% | −18.97 |
| BPR → oracle | −0.11746 | −0.0214% | −11.75 |
| Main queue → V2 | +0.01293 | +0.0023% | +1.29 |
| Main queue → oracle | +0.08559 | +0.0155% | +8.56 |
| High demand → V2 | −0.00757 | −0.0013% | −0.76 |
| High demand → oracle | +0.47198 | +0.0831% | +47.20 |

Main and high are 1× and 1.25× ambient demand at 35% retained service. Four other grid settings tied. Only A-4864415 and A-5244714 exceeded one second per trip in mean oracle savings across seeds, both at higher demand. Ten minutes of partial restoration reduced the main oracle gain to 0.0386 s/trip. A myopic oracle can worsen fleet outcomes through downstream assignments. [All 1,554 contrasts](../reports/v3/diagnostics/value_by_pair.csv) · [Results by condition](../reports/v3/diagnostics/value_by_condition.csv) · [Methods and signs](../reports/v3/diagnostics/VALUE_OF_INFORMATION.md)

## What makes a forecast useful

On the main status history, 3,438 of 5,000 departures were active. In 1,005 the bypass was already faster. Another 1,616 favored staying even under persistent disruption. In 401 the residual backlog justified diversion even with immediate restoration. This left 416 decisions where changing the clearance time could cross the detour cost. Only 36 of those cleared by entry and 34 favored switching, all beneficial. Across active trips the median approach was 7.96 minutes versus 43.21 remaining. In 2,441 the persistent wait was below a second. Median directed-edge overlap with the best bypass was 0.059. Both short horizons and small queues matter. Excessive detours or common paths alone explain little.

On the 34 switches the mean approach was 6.90 minutes against 2.89 actually remaining. V2 predicted 92.83% persistence. At fixed σ, taking m toward zero leaves p ≥ (t/(t+h))^(1/σ) for t > 0. Its mean floor here was 89.45%. The limiting mean wait was 170.03 s and exceeded each detour by at least 107.30 s. None of these 34 or the 121 high-demand switches could be recovered by a median-only change under the same 32-point calculation and fixed states. This restriction is specific to the scoring rule. [Vehicle evidence and derivation](../reports/v3/diagnostics/ROUTING_OPPORTUNITY_ANALYSIS.md)

The four direct V2 switches on V2 histories were all harmful. On status histories V2 would change 12, also all harmful. The **145** different assignments across replays include later feedback. Same-state costs hold all other assignments fixed and classify differences within 10⁻⁷ s as neutral. These comparisons explain how a small fleet saving can coexist with adverse individual decisions. [10,878 history-specific contrasts](../reports/v3/diagnostics/direct_by_state.csv)

## Confirmed forecast and label problems

* The archived predictions match inference from the pinned heads. AFT differs by over a minute from the modified local CSV on 7,232 test IDs and from the unified Parquet on 7,522. The fitted log-time scale is approximately 0.72. Support for applying 0.82 or 0.68 to the final head is missing. The 0.35 multiplier affects time. It is separate from all three scales and from road service.
* At onset plus ten minutes, mean predicted persistence was 80.22% versus 99.85% observed. The 572 one-minute clipped predictions contributed 67.2% of squared error. Another 554 predictions hit 1,440. At age 75 plus ten, predicted persistence was 91.27% versus 64.46% observed. Across 63 overlapping risk sets, training survival beat V2 on Brier in 52 and recent training in 59. On active main route states V2 scored 0.0953 versus status 0.1021 despite the missed decisions. The diagnostic population and routing sample answer different questions.
* The nominal 80% conformal interval covered 79.13% of 7,536 exact test cases. Its adjustment of −12.18 minutes does not calibrate survival. All 41 censored rows were known active through the largest diagnostic endpoint of 420 minutes. [Survival audit](../reports/v3/diagnostics/SURVIVAL_CALIBRATION_AUDIT.md)
* Both duration and raw_duration_mins are capped at 1,440. Forty test timestamps exceed the cap and one equals it. Use timestamp differences for the uncapped tail. Governance requires at least one minute. Seven test durations fall below ten. Exactly 75 minutes appears 155 times in test, 75 minutes plus one second 171 times, and 820 records fall within a minute of 75. Five of ten Dallas cases equal 75 exactly.
* Unique IDs do not eliminate potential related reports. There are 359 fused pairs within 100 m and ten minutes, none crossing splits. Test and train start ranges are separate, yet 1,645 test sites lie within 100 m of training. Seven capped training outcomes extend into validation and one calibration outcome into test. City, county, state, street and weather frequencies and text scaling used full-cohort information before splitting. [Label audit](../reports/v3/diagnostics/DURATION_LABEL_AUDIT.md)

## Unresolved

The data establish reported termination. Physical reopening, administrative defaults, true duplicate events, original report versions, geographic transfer, measured queue service and exact causes of the artifact mismatch remain unverified. Full-cohort preprocessing establishes future covariate exposure. Direct future-label use by the prediction model has not been demonstrated. The missing sampled raw CSV prevents complete reconstruction of upstream exclusions. Treat retrospective opportunities as hypotheses for an independent evaluation.
