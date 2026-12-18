# ClearRoute research checklist

## Final methodology audit and limited Stage 2 replay · 18 December 2026 · complete

- [x] Ran the supplied validation unchanged against the six frozen conditions. All 24 input hashes matched. Zero route mismatches across 120,000 decisions. Only floating-point cells in 132 threshold rows differed from the reference.
- [x] Checked FIFO monotonicity, ties, limits, residual queues and information available at departure. The independent calculation confirmed 2,585 sensitive status decisions and 155 oracle changes. Added seven tests. All 42 passed.
- [x] Timed four paired passes after warm-ups without bisection. Screening reduced V2 and both KM scoring times. It slowed status-only decisions. See [timing results](../reports/v3/limited_stage2_replay/benchmark/summary.csv).
- [x] Reconciled all ten manifests and documented the forecast table mismatch, upstream leakage and demonstration blockers in the [final audit](../FINAL_METHODOLOGY_AUDIT.md). Preserved the previous results and application.

Commands used from the project root are below. The output exists now. For a repeat use the [fresh-directory instructions and verification commands](../reports/v3/limited_stage2_replay/README.md).

```sh
out=reports/v3/limited_stage2_replay
.venv/bin/python -B validation/check.py "$out"
.venv/bin/python -B -u validation/benchmark.py "$out" "$out/benchmark" --trials 4 > "$out/benchmark.log" 2>&1
.venv/bin/python -B validation/audit_replay.py "$out" > "$out/audit_checks.txt" 2>&1
.venv/bin/python -B -m unittest discover -s tests -v > "$out/test_results.txt" 2>&1
```

Stop at this checkpoint. The Stage 1 entries below are historical. The existing demo still uses different predictions and needs a traceable connection to the frozen forecast before integration. Screening remains offline.

## Phase 3B Stage 1 review package · 18 December 2026

- [x] Checked original input, source and report SHA-256 ledgers. Prepared [INDEPENDENT_REVIEW_SUMMARY.md](../INDEPENDENT_REVIEW_SUMMARY.md) with the incident and seed breakdown, limitations and proposed next decisions.
- [x] Staged ClearRoute_Phase3B_Stage1_Review.zip with the complete report tree, frozen grid, original code, tests, narrow fields, per-seed totals and review commands. The isolated suite passed 35 tests without skips. The separate evidence check matched the KM tables, 315 prediction rows, 2,400 run comparisons and all 155 oracle switch identities.
- [x] Ran the complete six-condition replay from the isolated package. All 240,000 trip rows and 30,000 fixed states matched the supplied outputs. The archive includes review/grid.txt.
- [x] Updated the [handover](CODEX_HANDOVER.md) with safe extraction and integrity commands. Inside the ZIP use review/check_evidence.py, review/run_tests.py and review/replay.py grid with the interpreter described in review/README.md.

**Stage 2 remains unstarted.** Keep the original work and all archives. No implementation change was made for packaging.

## Phase 3B Stage 1 · 18 December 2026 · complete

- [x] Recovered the checkpoint and checked branch, HEAD, tracked and untracked work. Preserved all historical reports and local inputs.
- [x] Froze the training cutoff, identified 25 ongoing reports, administratively censored seven, preserved existing censors and verified independence from unavailable labels. Added global and recent KM distributions and the common AFT adapter.
- [x] Integrated full conditional FIFO costs using an optional observable scorer. Replayed the main cell first and completed all six queue settings. Verified all 180,000 control trips and 155 Phase 3A switches. Checked 312 full sums.
- [x] Ran .venv/bin/python -B -m unittest discover -s tests -v (35 passed). Ran src/phase3b_run.py, phase3b_prediction.py, phase3b_analysis.py, phase3b_verify.py and phase3b_plots.py using the [documented commands](../reports/v3/phase3b_empirical/REPRODUCE.md). Published [results and tables](../reports/v3/phase3b_empirical/PHASE3B_STAGE1_SUMMARY.md).

**Stop after Stage 1.** Both KM policies recovered zero oracle changes and tied status in main. One harmful high-demand choice led to 2.768 s fleet savings through subsequent traffic changes. Independent validation, physical clearance, reporting-time features, temporal drift and traffic realism remain unresolved. No tuning or later-stage work.

## Phase 3A · 17 December 2026 · complete

- [x] Checked the prior handover, implementation, reviewed archive and Day 2 artifacts. Reconstructed 362,600 vehicle states, all seven replay histories and three same-state contrasts. Saved [1,554 paired comparisons](../reports/v3/diagnostics/value_by_pair.csv).
- [x] Audited 16 input tables and the complete structural, fused and held-out duration populations. Identified capped raw labels, timing and geographic overlap, potential duplicates and full-cohort preprocessing.
- [x] Audited the archived AFT head by inference only. Computed 504 conditional estimates across 63 age–horizon combinations with reliability bins, empirical training baselines and status persistence.
- [x] Measured the [decision opportunity](../reports/v3/diagnostics/ROUTING_OPPORTUNITY_ANALYSIS.md) and the lower bound on waiting. The greedy oracle changed 34 main status decisions and 121 high-demand decisions. Changing the median alone at fixed scale reaches none of those switches.
- [x] Corrected verification only for distance roundoff at 1e-8 m. Added tests for discrete equality, direct gains, survival limits and calibration. Ran .venv/bin/python -B -m unittest discover -s tests -v (25 passed), .venv/bin/python -B src/day2_verify.py study01 (3,626 replays verified) and .venv/bin/python -B src/phase3a_verify.py (all checks passed).
- [x] Saved the [summary](../reports/v3/diagnostics/PHASE3A_SUMMARY.md), four topic reports, five PNG and PDF figures, supporting CSVs, [rerun commands](../reports/v3/diagnostics/REPRODUCE.md) and [verification output](../reports/v3/diagnostics/phase3a_checks.txt). Updated the handover.

**Stop at Phase 3A.** Future work is ranked in the summary. Key unresolved issues are label validity, feature availability, concentration of the useful cases, the conditional duration shape and simulation realism. No retraining, policy change, commit or push.

## Historical two-day checklist

**17 December 2026 · Day 1 and Day 2 complete.** See the [Day 2 results](../reports/v2/day2/EXPERIMENT_RESULTS.md) and [technical report](../reports/v2/day2/DAY2_TECHNICAL_REPORT.md). The handover describes the earlier Day 1 checkpoint. Read [CODEX_HANDOVER.md](CODEX_HANDOVER.md) before resuming. It records the uncommitted working tree, architecture, tested environment, input hashes, formulas, reproduction steps and open decisions.

## Day 1 — Fix the decision process

- [x] Record git revision, interpreter, inputs and existing US baseline metrics in BASELINE_AUDIT.md. Separate reproduced results from saved reports. If the network is unavailable use cached graphs or a toy graph for tests. Continue independent tasks.
- [x] Add a separate V2 runner. Generate seeded departures independently of actual duration. Compute route-specific arrival at the incident from upstream edge times. Keep simulator truth separate from policy inputs.
- [x] Regression test first. With identical predictions, seed and observable state, changing future clearance must leave departures and pre-clearance decisions unchanged. Realized times can differ.
- [x] Implement conditional survival and continuous expected delay. Test zero horizon, cleared state, unaffected route, finite probabilities and time units. For a 20-minute route vs a 35-minute alternative stay at 90% risk of 10 extra minutes and divert at 30% risk of 60 extra minutes.

## Day 1 review and handover

- [x] Review decision logic, prediction provenance, survival scale and calibration. Reconcile all 500 saved candidate scores. The incident penalty changed 11/100 choices versus normal travel time alone. All 100 choices matched assuming persistence while active at those snapshots. Forecast-specific benefit remains unverified.
- [x] Create and verify `ClearRoute_Day1_Review.zip` at the project root. It contains 55 files including the checksum inventory and a standalone trace verifier. The archive excludes graph and Parquet inputs. Its extracted tests passed seven cases and skipped the Dallas test as expected.
- [x] Write [the standalone checkpoint](CODEX_HANDOVER.md). Recheck input and trace hashes, ZIP integrity and `.venv/bin/python -B -m unittest discover -s tests -v` in the full checkout. All eight passed without skips. The review ZIP predates this checkpoint and contains the earlier checklist.

## Day 2 — Controlled evaluation completed

- [x] Matched reported roads and headings deterministically, with a directed node-ID tie break. Rebuilt all 10 accepted cases under reversed edge search order. Recorded every exclusion and all seeds, paths, schedules, state, versions and input hashes in [scenarios](../reports/v2/day2/study01/scenarios/).
- [x] Replayed the archived prediction heads without training. The stored AFT times agree within 0.000080 min. Documented the validation time multiplier, blended Q50, calibrated interval, 0.68 legacy assumption, 0.82 main and 0.72 sensitivity.
- [x] Implemented static, dynamic, status-only, point, adapted EBKSP, V2 and clearance oracle with independent state resets. Saved the preliminary 3 × 3 and 10 × 5 BPR comparisons before adding the point queue.
- [x] Implemented and tested a FIFO bottleneck with background flow, individual entries, recovery, conditional waiting and actual arrival-order accounting. Ran the 3 × 3 pilot, 10 × 5 grid at three demand and two capacity levels, and separate scale, restoration and integration checks.
- [x] Published [paired effects](../reports/v2/day2/study01/analysis/effects.csv), trial CSVs, trip traces, comparison plots, metrics, limitations and commands. No fitting on the test split or changes to datasets. No commits or pushes.

### Day 2 execution log

From the checkout root with the project environment and MPLBACKEND=Agg, used a temporary MPLCONFIGDIR and disabled bytecode. Source scripts also resolve imports from src/ when launched directly.

```sh
.venv/bin/python -B src/day2_scenarios.py study01
.venv/bin/python -B src/day2_run.py study01 bpr_pilot --pilot
.venv/bin/python -B src/day2_run.py study01 bpr_expanded
.venv/bin/python -B src/day2_run.py study01 queue_pilot --pilot --queue primary
.venv/bin/python -B src/day2_run.py study01 queue_grid --queue grid
.venv/bin/python -B src/day2_run.py study01 queue_sensitivity --queue sensitivity
.venv/bin/python -B src/day2_analysis.py study01
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B src/day2_verify.py study01
(cd reports/v2/day2/study01 && shasum -a 256 -c analysis/SHA256SUMS)
```

The first seven commands are historical. Use a fresh study name for regeneration. All 19 tests passed with zero skips. The independent checks covered 3,626 method replays, 362,600 trips and 178,898 FIFO waits. The ledger excludes 7,564 out of bounds and three nearby records for road, direction or route feasibility.

**Conclusion.** V2 minus status-only mean delay per 100 trips was +18.97 s in preliminary BPR, −1.29 s in the main queue model and +0.76 s at 1.25× background. Four direct changes on one incident account for the main difference. All four were individually slower. No consistent forecast advantage was established.

**Remaining research issues.** Validate short-horizon calibration, physical clearance, direction and real-time feature availability independently. Obtain observed demand and capacity, test other networks and examine spatial spillback. Existing local model outputs differ from the archived prediction source. The legacy SHAP/HBDM discrepancy is still outside the routing policy.

## Day 1 execution log

- Read sprint instructions, checked `git status --short --branch`, `git rev-parse HEAD` and `git branch --all`. Verified cached Dallas graph and imports. See [baseline audit](BASELINE_AUDIT.md) for the isolated rerun commands, input hashes, discrepancies and metrics.
- Ran the original US evaluation in a temporary copy. All 13 non-runtime CSVs matched the existing local reports. Preserved the new log and CSVs in `reports/v2/day1-legacy/`. Ran `git switch -c research/clearroute-v2` from c349906. Pre-existing edits retained.
- Wrote the future-clearance regression first in `tests/test_routing_v2.py`. Initial `.venv/bin/python -m unittest discover -s tests -v` failed on missing `src.routing_v2` before implementation.
- Implemented `src/routing_v2.py`. All seven initial tests now pass, including comparing complete pre-clearance decisions for 5 vs 20 minutes of simulated clearance with identical demand.
- Added the offline `src/run_us_routing_v2.py` runner and `tests/test_us_routing_v2.py`. The integration test uses the actual cached network and extends simulated clearance by 60 minutes. The toy tests run without Dallas inputs.
- An extreme-horizon check initially found a floating-point ratio of 1.0000000000000002. Added an upper bound and regression. All 8 tests passed with no skips. A separate 100,000-draw numerical check against the direct log-logistic ratio passed within 1e-13 absolute error for median 1, scale 0.82, elapsed times from 1e-6 to 1e6 and horizons from 1e-20 to 1e5 minutes.

### Rerun from the repository root

```sh
export MPLBACKEND=Agg
export MPLCONFIGDIR=$(mktemp -d)
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python src/run_us_routing_v2.py --incident-id A-4841366 --seed 42 --vehicles 100 --window-min 120
```

V2 reads the local Dallas GraphML and the stored calibrated test Parquet listed in the audit. Each invocation creates a fresh folder under `reports/v2/`. The script rejects censored labels and locations more than 100 metres from a cached edge. No retraining, dataset edits, commits or pushes.

### Model and scope

- Reused the legacy primary ID for traceability. No duration filtering in V2 demand or route construction. The network is projected to metric coordinates and parallel edges reduced by free-flow time. The nearest directed edge was 81682408 to 13048268080 on South Harwood Street, 1.01 m from the report. Direction is an assumption on two-way roads. The origin is the farthest upstream node by free-flow time whose shortest path to the edge exit uses the edge. The destination is the farthest reachable along a shortest path from that origin through the edge. This creates a synthetic exposed trip. The legacy diverse-path generator keeps the original and adds alternatives.
- Uniform seeded departures over 120 minutes start from incident onset. Each vehicle sees current loads after decay. Each exposed route's horizon is the sum of normal upstream BPR seconds divided by 60, excluding the affected edge. No exposure means no incident ETA or penalty. Observation lag is zero. Clearance at entry incurs no disruption.
- Used the reliability module's log-logistic assumption with stored `pred_aft_time` as median (40.015 minutes here) and scale 0.82. Legacy EBKSP uses Q50 (90.69 minutes) and 0.68. Conditional survival is S(t+h)/S(t) while observed active and zero when cleared. Conditional calibration is unverified. For a fair Day 2 point comparison, hold the median fixed.
- Minimize current normal route seconds plus conditional probability times the difference between reduced-capacity and normal BPR seconds on the incident edge. Keep 35% capacity while active, cap volume/capacity at 2 and omit the legacy fixed surcharge. The same difference is realized only for entry before simulated clearance. No congestion term is charged twice. Saturation of both BPR ratios can hide a capacity penalty.
- Legacy ambient initialization, +150 vehicles/hour per assignment and 12-minute relaxation are simulation assumptions. Loads update across the chosen path at assignment. Times use a frozen departure snapshot with no within-trip propagation or recovery queue. Delay compares with original free-flow time and includes congestion and detours.

### Day 1 verification and open issues

- `reports/v2/v2-seed42-aimb2cv8/` and `reports/v2/v2-seed42-e36nuy14/` have identical `routes.csv` files. The `run.json` files differ only in numeric formatting of 120 vs 120.0. Each contains paths, inputs, units and metrics. Verified 500 candidate rows, exactly one minimum-cost choice per vehicle and aggregates recomputed from realized times.
- A-4841366 simulation yielded 565.20 s mean time, 7,894.09 s total delay vs free flow, 49/100 off the original route. Entry horizons on the original route ranged from 6.93 to 10.53 minutes. Four vehicles departed while active and took the affected route but reached the edge after clearance. At 11 snapshots expected delay changed the winner compared with normal time alone on those same loads.
- These are single-scenario checks. The legacy and V2 runs differ in timing, corridor, prediction assumptions and delay model. No claim of improved travel time is supported until the paired Day 2 comparison. The timestamps are reported event durations, with physical reopening unknown. The legacy SHAP/HBDM diagnostic flags opposing directions for `sem_incident_type__spill`. It is a report-only diagnostic and remains unresolved.


## Final performance review | 18 December 2026

- [x] Consolidated archived prediction and controlled routing results and checked percentages at 7e000a6. See [review](../reports/final_review/FINAL_PERFORMANCE_REPORT.md).
- [x] Ran validation/check.py and validation/benchmark.py with four paired trials in new directories. All routes matched. Rebuilt the five review CSVs identically and passed 42 tests. See [commands and logs](../reports/final_review/REPRODUCE.md).
- [x] Checked ten case links, descriptions, semantic columns and 50 paths. Documented prediction disagreement, preprocessing risks and unsupported claims.
- [ ] Pending explicit authorization only. Verify a future viewer against the frozen IDs, forecast values, route order, reported outcomes and fleet totals before presenting an integrated replay. No frontend work started.

## Read-only mentor dashboard | 18 December 2026

- [x] Created app_research_results.py, modular viewer, artifact index, metric lookup, matched comparisons, workbook, PDF and walkthrough under reports/mentor_review.
- [x] Exercised both modes for 20 pages, navigation, comparison arithmetic, source linkage, inventory, workbook and report generation. See [test log](../reports/mentor_review/tests.txt) and [limitations](../reports/mentor_review/OUTPUT_COVERAGE_AUDIT.md).
- [ ] Rehearse the review on the target projector. Keep unverified field definitions, legacy target leakage and the historical demo mismatch visible. Production integration remains outside this task.
