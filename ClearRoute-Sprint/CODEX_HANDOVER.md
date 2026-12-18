# ClearRoute FYP handover · 18 December 2026

## Current checkpoint · Final methodology audit and limited Stage 2 replay

Read the [audit](../FINAL_METHODOLOGY_AUDIT.md) and [replay guide](../reports/v3/limited_stage2_replay/README.md) first. The authorized limited validation is complete. Stop here. Preserve the supplied validation, all historical reports, archives and uncommitted files. The earlier checkpoints below record scope at their respective dates.

The unchanged validation reproduced 120,000 choices without a route mismatch. All 24 input hashes matched. Only threshold-table floating-point values differed. Independent FIFO checks covered all 30,000 status states and 2,585 thresholds. All 42 tests passed. The offline screen saved decision time for V2 and both KM variants, and slowed status. No screen was installed in the application.

Use the existing local .venv from the project root. See the replay guide for checksum verification and fresh-directory commands. The additional files are validation/audit_replay.py, validation/benchmark.py and tests/test_limited_stage2.py. Check branch and HEAD on resumption. At audit time they were research/clearroute-v2 and c349906648c04d6606fd0ffbe10cc3ad2f4e9807.

The demonstration and routing tables disagree. Only the frozen manifests and pinned reliability test predictions were reconciled for these ten cases. See section 5 of the audit before planning any presentation. No live prediction claim, further development or frontend work is authorized by this checkpoint.

## Historical checkpoint · Phase 3B Stage 1 independent review

The local deliverables are `ClearRoute_Phase3B_Stage1_Review.zip` and [INDEPENDENT_REVIEW_SUMMARY.md](../INDEPENDENT_REVIEW_SUMMARY.md) in the project root. Read the summary first. Recommendations are proposals only. Stage 2 has not started and requires explicit authorization. Preserve all four review archives and the uncommitted workspace.

The package preserves the Stage 1 report tree, unchanged implementation and tests, the Day 2 queue grid and frozen scenarios, previous diagnostic references, Dallas cache and selected input fields. Its review/ directory is archive-specific. It holds the narrow training and test projections, Dallas test fixture, independent checks, replay driver, seed results and logs. The original fused and test Parquets remain local. Never extract over this checkout. A fresh clone of HEAD alone lacks the sprint.

For an archive check from the project root, use the following commands. The original input_sha256.txt includes two full Parquets intentionally absent from the archive. The package check handles these separately.

```sh
set -e
zipfile=ClearRoute_Phase3B_Stage1_Review.zip
unzip -tq "$zipfile"
shasum -a 256 "$zipfile"
dest=$(mktemp -d)
unzip -q "$zipfile" -d "$dest"
py="$PWD/.venv/bin/python"
(cd "$dest" && shasum -a 256 -c SHA256SUMS && "$py" -B review/check_evidence.py)
```

See review/README.md in the extraction for isolated test and replay commands. The packaged code uses the same simulator. The stand-alone evidence check reconstructs KM, scores and comparisons without importing project code. This is a reproducibility check on the same data. No independent external validation is implied.

## Stage 1 experiment checkpoint

The user authorized Stage 1 only. Stop here. Preserve the working tree on research/clearroute-v2 at c349906648c04d6606fd0ffbe10cc3ad2f4e9807, including 39 existing tracked changes, the sprint sources, all reports and the three review ZIPs. No Git writes. The previous archives predate this stage.

Read [Stage 1 results](../reports/v3/phase3b_empirical/PHASE3B_STAGE1_SUMMARY.md), [protocol](../reports/v3/phase3b_empirical/EVALUATION_PROTOCOL.md) and [reproduction commands](../reports/v3/phase3b_empirical/REPRODUCE.md). Use the full local inputs. The optional scorer in src/day2_sim.py is the only change to the Day 2 implementation. See the new src/phase3b_*.py modules, tests/test_phase3b*.py and the [source hashes](../reports/v3/phase3b_empirical/source_sha256.txt).

All 35 tests passed. Six conditions, eight methods and 50 incident–seed pairs produced 2,400 replays and 240,000 trips. All common control trips matched Day 2. The two KM curves improved cohort Brier and ECE while recovering zero of 155 fixed-state oracle switches. Their main fleet effect was zero. The 2.768 s gain across 5,000 high-demand trips came from feedback after one adverse choice. No models were retrained. The experiment remains exploratory. No later stage has begun.

## Historical checkpoint · Phase 3A complete

The user requested a stop after diagnosis. Phase 3B has not begun. The earlier Day 1 handover is preserved below as history. Its pending Day 2 instructions have been completed. Work remains uncommitted on research/clearroute-v2 at c349906648c04d6606fd0ffbe10cc3ad2f4e9807. Preserve the 39 pre-existing tracked changes and all untracked sprint work. Both review archives predate Phase 3A.

Start with the [Phase 3A summary and ranked recommendations](../reports/v3/diagnostics/PHASE3A_SUMMARY.md), [reproduction guide](../reports/v3/diagnostics/REPRODUCE.md), [Day 2 report](../reports/v2/day2/DAY2_TECHNICAL_REPORT.md) and [Day 2 results](../reports/v2/day2/EXPERIMENT_RESULTS.md). All data stayed local. The full 7,577-row Parquet is required for diagnosis. The Day 2 review ZIP contains ten rows under the same filename. Never extract it over the project.

- Day 2 used seven policies and two traffic models. Phase 3A reconciled all 3,626 replays and 362,600 trips. The 25-test suite passed without skips. The verification tolerance for geometric distances is now 1e-8 m absolute with no relative tolerance. Paths and route indices remain exact. No routing policy changed.
- Positive Phase 3A differences mean first cost minus second cost. This reverses the sign of Day 2's V2-minus-status tables. V2 saved 0.01293 s/trip in the main queue setting. The greedy oracle saved 0.08559 s/trip. V2 made four direct changes on V2 histories and would make 12 on status histories. All were individually adverse. The 145 replay differences include later traffic effects.
- On status-only states the main setting had 416 departures where the duration could change the decision. Only 34 actually benefited from knowing clearance, all on A-4842117. At 1.25× background demand 121 benefited. The conditional log-logistic waiting floor at fixed scale prevents a median-only change from recovering any of those 155 choices on the fixed states.
- Correction to the historic label count below: 41 test cases are marked censored. Forty exceeded the cap and one equaled it. The stored raw_duration_mins is already capped. Use timestamps to inspect the underlying tail. Full-cohort frequency and text scaling were verified. The forecast underestimates early persistence and overestimates it near age 75. Treat the endpoint as a proxy.
- New scripts are src/phase3a_routes.py, phase3a_data.py, phase3a_opportunity.py, phase3a_plots.py and phase3a_verify.py in src/. Verification and regression changes are in src/day2_verify.py, tests/test_day2.py and tests/test_phase3a.py. All diagnostic outputs are under reports/v3/diagnostics/. No datasets, policy code or earlier results were updated.

---

## Historical handover · Day 1

**Checkpoint after Day 1 implementation, critical review and review ZIP. Day 2 has not started.** The research question remains open. In the Dallas trace, expected incident delay changed 11 of 100 choices relative to normal travel time alone. All 100 choices agreed with assuming every observed active incident persists until arrival. This distinction determines what the next experiment needs to measure.

## 1. Resume here

Work in the existing checkout at `.` (macOS, zsh). All paths below are relative to that root unless stated otherwise. Read [AGENTS.md](AGENTS.md), [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md), [TASKS.md](TASKS.md) and [BASELINE_AUDIT.md](BASELINE_AUDIT.md). Verify local state before editing.

```sh
cd "$(git rev-parse --show-toplevel)"
git status --short --branch -uall
git rev-parse HEAD
git branch -vv
git diff --stat
git diff --cached --stat
```

- The user has a two-day deadline and prioritizes scientific correctness. This checkpoint is documentation only. Wait for the user's Day 2 instruction before starting experiments. Once authorized, prioritize the controlled comparison in section 10.
- Keep data local. Preserve all existing edits, original algorithms, model artifacts and reports. No retraining, dataset modifications, Git reset, force checkout, stash, commit or push. Avoid SUMO, UI work and broad refactors. No Ollama is needed for routing.
- Use the project virtual environment. Save new results in separate run folders under `reports/v2/`. The original scripts overwrite outputs. Run them only in an isolated copy with relative inputs. Update the live checklist as work proceeds. Report failures and exclusions.

## 2. Objectives and scope

The broader project estimates incident duration from structured road, time and weather information, semantic indicators and text representations, evaluates reliability, and investigates how forecasts can guide routing. The sprint asks whether knowing the probability that an incident persists until vehicle arrival improves route choices and reduces delay under **identical demand**.

The experimental unit for a paired comparison is an incident and demand seed. The objective for one decision is minimum expected trip time within a fixed candidate set. Total system delay is a separate outcome because assignments affect subsequent loads. Report simulation evidence separately from claims about observed road conditions or causal benefits.

## 3. Git state and file inventory

Both local `research/clearroute-v2` (current, no upstream) and original `feat/real-routing-evaluation` point to `c349906648c04d6606fd0ffbe10cc3ad2f4e9807` in Coder-Win/ClearRoute. Stay on the research branch. No staged changes at checkpoint. No original tracked Python source changed.

**Day 1 lives in the working tree.** A branch diff or a fresh clone of HEAD alone misses it. Git reports 39 pre-existing tracked modifications relative to HEAD. They were already present at sprint start and must be preserved.

| Existing tracked changes | Count |
|---|---:|
| `catboost_info/` training logs and events | 6 |
| `demo_output/demo_A-3723303.png` | 1 |
| `models/moe/` manifest, AFT, CatBoost heads and meta features | 6 |
| `reports/phase0/` ablation CSVs | 2 |
| `reports/phase1/moe_split_predictions.csv` | 1 |
| `reports/routing/` saved reports and plots | 23 |

The following paths are untracked locally unless ignored. The sprint folder predated Day 1.

| Path | Status and role |
|---|---|
| `ClearRoute-Sprint/AGENTS.md`, `PROJECT_CONTEXT.md` | Existing instructions and research context, unchanged |
| `ClearRoute-Sprint/TASKS.md` | Existing checklist edited through Day 1 and this checkpoint |
| `ClearRoute-Sprint/BASELINE_AUDIT.md` | New audit, isolated baseline commands, hashes and discrepancies |
| `ClearRoute-Sprint/CODEX_HANDOVER.md` | This checkpoint |
| `src/routing_v2.py` | New core policy, timing, cost and simulation |
| `src/run_us_routing_v2.py` | New offline runner and CSV/JSON writer |
| `tests/test_routing_v2.py`, `tests/test_us_routing_v2.py` | Seven core tests and one network integration test |
| `reports/v2/day1-legacy/` | 14 reproduced CSVs plus locally ignored `baseline.log` |
| `reports/v2/v2-seed42-aimb2cv8/`, `reports/v2/v2-seed42-e36nuy14/` | Each contains `run.json` and `routes.csv` |
| `ClearRoute_Day1_Review.zip` | Verified 55-file review snapshot, 4,358,880 bytes |

The ZIP predates this handover and the latest checklist update. It contains a Git patch for six additions relative to the base revision, including the then-untracked checklist. It omits datasets, Parquets, cached graphs, weights, Git metadata and environments. It also contains review-only summaries, a trace verifier, an explanatory plot and the 11 isolated legacy plots. No separate `IMPLEMENTATION_PLAN.md` was found. Extract to a new directory for inspection. Never apply the patch over this checkout. If recovering work in another checkout, compare the archived files against that checkout first and preserve newer edits. The ZIP cannot restore the excluded inputs.

## 4. Architecture and entry points

| Stage | Relevant files and responsibilities |
|---|---|
| Data governance | `configs/phase0_config.yaml`, `src/phase0_audit.py`, `src/phase0_governance_and_structural.py` define inputs, timestamps, duration, right censoring and structured features. |
| Feature extraction and fusion | `src/semantic_extraction/` has semantic extraction and embedding tools. `src/phase1_stage3_alignment_and_fusion.py` aligns them with structural data. |
| Prediction | `src/moe_residual_gated_with_aft.py` builds mixture-of-experts features, an accelerated failure time (AFT) head, a blended point estimate and interval heads. The model artifacts live in `models/moe/`. Routing consumes saved predictions. |
| Reliability | `src/utils_reliability.py`, `conformal_calibration.py` and `reliability_gate.py` handle split alignment, intervals, horizon diagnostics and gate outputs. `src/run_reliability_module.py` orchestrates this and other analyses. Do not run it for the routing pilot. It can regenerate evidence or invoke fitting. |
| Legacy US routing | Read active definitions after the large commented blocks in `src/run_us_routing_evaluation.py` (around line 1009 onward) and `src/us_graph_initialization.py` (around line 334 onward). Other routing prototypes and demos are separate entry points. |
| V2 runner | `main` generates demand, `load_case` reads one exact outcome and forecast by ID, `build_scenario` initializes and projects the graph, matches an edge and calls `exposed_od` and legacy `generate_diverse_k_paths`. It then calls `simulate` and `write_trace`. Run as a script because imports resolve from `src/`. |
| V2 core | Immutable `Forecast`, `Route`, `Decision` and `Trip` records. `simulate` owns network state and clearance truth. For each departure it calls `route_snapshot` for each candidate and `decide` once. The policy receives snapshots, elapsed time, forecast and observed status only. |

## 5. Inputs, provenance and decisions

The two required V2 inputs were present and their SHA-256 hashes rechecked at this checkpoint.

| Local path | SHA-256 |
|---|---|
| `data/cache/osm_us_32p7732_m96p7849_2500m.graphml` | `39fe5a2e1723238c7af88de381e69c1e24e4ac48929f0bcbcde8b8d14b711d7d` |
| `reports/reliability/calibrated_test_predictions.parquet` | `35ffe824bc67f6075b3ddbe34e5cafd1107589911cdea8821d4da63d36979602` |

- V2 reads `ID`, `struct_Start_Lat`, `struct_Start_Lng`, `pred_aft_time`, `raw_duration_mins` and `event_observed`. It rejects duplicate or absent records and censored outcomes. It skips the reliability gate. The primary record has gate status PREDICT. Join by ID for further analysis.
- Legacy reproduction additionally uses `reports/routing/us_eval/selected_us_incident.json`, `reports/reliability/reliability_gate_test_results.parquet` and `reports/reliability/shap_hbdm_comparison.csv`. See the audit for hashes. The stale Windows cache path in the JSON is ignored.
- The ignored `data/processed/` directory contains `structural_feature_table.parquet`, `us_accidents_semantic_features_85k.parquet`, `us_accidents_embeddings_85k.parquet` and `fused_multimodal_table.parquet`. These are optional for routing. Configured raw paths under `data/raw/` are absent in this checkout. An unrelated non-US GraphML is also cached. The V2 runner uses only the Dallas cache and never downloads.
- Labels represent reported End_Time minus Start_Time. Of 7,577 test records, 7,537 agree within 1e-6 minutes and 40 are censored at 1,440 minutes. The exact duration is a simulated clearance proxy. Physical reopening times, actual traffic demand and capacity loss are unknown.

### Which prediction is being evaluated?

| Prediction artifact for A-4841366 | Q50 min | AFT min |
|---|---:|---:|
| Day 1 reliability test Parquet, gate output and committed Phase 1 CSV | 90.69 | 40.01 |
| Modified local `reports/phase1/moe_split_predictions.csv` | 87.10 | 86.90 |
| `reports/reliability/unified_split_predictions.parquet` | 141.08 | 201.92 |

The reliability test AFT values match the committed Phase 1 CSV to floating-point precision across all 7,577 test IDs. The modified local CSV differs by over one minute on 7,232 IDs and the unified file on 7,522. Keep the audited test Parquet fixed for continuity. Do not silently substitute another model output or attribute these results to the current local weights.

The reliability code uses log-time scale 0.82, which V2 adopted for consistency with the stored horizon evaluation. The final AFT training code and committed model specify about 0.72. The committed feature manifest's 0.35 is a separate time multiplier chosen on validation data. It is unrelated to the identically valued capacity factor. Legacy routing used 0.68 with Q50. Treat V2's 0.82 as an assumption. Document the chosen scale before comparisons and use a common median when isolating the effect of the policy.

## 6. Method and rationale

### Original implementation retained for comparison

The active legacy loop at `src/run_us_routing_evaluation.py:1316` uses 100 horizons from 5 to 1.8 times actual clearance, ending at 203.076 minutes for the rounded primary case. This leaks future duration into timing, load decay and risk. The separate 73.3-minute display ETA uses 65% of actual duration and only affects output and a plot. The ten-case benchmark reuses the primary corridor and midpoint edge on Al Lipscomb Way. The selectors filter on actual duration. A missing primary Q10 can be filled from the outcome, although this record already has Q10.

Original EBKSP uses unconditional log-logistic survival at the shared horizon and zeros probabilities below 0.40. Its weights for normalized time, persistence exposure, normalized detour, interval risk and congestion/popularity are 1, 0.65, 0.12, 0.05 and 0.90. See `run_simulation_method` for both congestion branches. Legacy realized costs also add 120 + 90 × capped volume/capacity seconds on an active edge. Legacy Dijkstra stays on route zero and “Yen” cycles through unexposed candidates. Preserve these labels when citing original reports.

### V2 demand and geography

1. Draw N independent uniform departures on [0, W) with `random.Random(seed)`, sorted since onset. Defaults are N = 100, W = 120 minutes, seed 42. Demand is generated before loading the label. Seed 42 separately controls ambient loads.
2. Initialize the cached graph with legacy speeds and capacities. Project to metric coordinates and retain the fastest free-flow parallel edge. Dallas had 2,170 nodes and 5,301 directed edges, reduced to 5,294. Reject a nearest edge over 100 m away.
3. Reuse A-4841366 for traceability. Coordinates (32.773165, −96.784860) matched 81682408 → 13048268080 on South Harwood Street at 1.006 m. Pick the farthest upstream origin whose shortest path to the exit uses that edge, then the farthest destination reachable by an exposed shortest path from it. The synthetic trip was 81810283 → 81770302. Generate up to five diverse paths, requiring the original to be exposed and a bypass to exist. This case had four bypasses.

### Equations and units

Time since onset t, travel horizon h, duration D and forecast median m are in minutes. Costs and edge times are in seconds. Let bₑ be edge free-flow time, Lₑ current simulated flow, Cₑ normal capacity in vehicles/hour and k the fraction retained. The Bureau of Public Roads travel-time function and the route snapshot are

```text
Fₑ(k) = bₑ × [1 + 0.15 × min(Lₑ / (k Cₑ), 2)⁴]
Bᵣ    = sum of Fₑ(1) over the whole route r
hᵣ    = sum of Fₑ(1) strictly upstream of affected edge a, divided by 60
entry = t + hᵣ
Δᵣ    = Fₐ(0.35) − Fₐ(1) for exposed routes
```

A bypass has no entry horizon, zero incremental delay and zero exposure probability. An incident on the first edge gives h = 0. For an active incident with log-logistic duration and log-time scale σ,

```text
S(x) = 1 / [1 + (x/m)^(1/σ)]
pᵣ   = S(t+hᵣ) / S(t) = [1 + (t/m)^(1/σ)] / [1 + ((t+hᵣ)/m)^(1/σ)]
Jᵣ   = (1−pᵣ) Bᵣ + pᵣ (Bᵣ+Δᵣ) = Bᵣ + pᵣ Δᵣ
r*   = argmin Jᵣ over candidate indices, first wins ties
```

Conditioning uses the observation that the incident has lasted until t. The simulator exposes active = (t < D) with zero reporting lag. Observed clearance sets p to zero, and active zero horizon gives one. Logarithms, tail factorization, log1p and roundoff protection avoid unstable direct division. Normal congestion is already in B. Adding only the incremental penalty prevents double counting, preserves seconds and allows any probability to affect a decision. V2 omits the legacy surcharge and threshold.

After selection the simulator charges B for a bypass. For an exposed choice, realized time is B + Δ × 1[t+h < D]. Exact clearance at entry incurs zero incident penalty. Realized outcomes never feed back into the policy. Only a future explicitly labelled oracle may see D when choosing.

The core copies the candidate edge subgraph and resets loads to ambient per call. Over d minutes between departures, excess flow above ambient decays by exp(−d/12). After assignment, each chosen edge receives +150 vehicles/hour immediately. Each trip uses one frozen departure snapshot. The selected secondary road has three parsed lanes at 1,000 vehicles/hour each, 1,050 retained during disruption and 902.19 initial ambient flow. Fixed capacity loss is a simulation assumption. Severity and lane blockage fields do not determine it.

## 7. Results and interpretation

The original isolated run reproduced all 13 local non-runtime CSVs byte for byte. Timing varied. Some committed reports differ from the pre-existing working tree, for reasons still unresolved. The audit separates the three versions.

| Scenario | Method | Mean trip s | Total delay s per 100 vehicles |
|---|---|---:|---:|
| Legacy A-4841366 | Dijkstra | 622.34 | 13,494.87 |
| Legacy A-4841366 | Yen | 522.27 | 3,487.44 |
| Legacy A-4841366 | EBKSP | 512.22 | 2,483.24 |
| Legacy mean across ten records | EBKSP | 525.90 | 3,851.39 |
| V2 A-4841366 seed 42 | Expected time | 565.1951 | 7,894.0856 |

**No controlled comparison has been run.** Different timing, paths, forecast and incident penalties prevent a cross-version performance conclusion. The two V2 folders are deterministic repeats of one case. Their manifests differ only in numeric formatting of 120 and 120.0. The identical traces have SHA-256 `27606954dbb37489de324f8179930126399e3294e0007907b3dde08c314b01e0`.

- D = 112.8167 min, m = 40.0148 min. Original free-flow time = 486.2542 s. Total delay sums realized seconds minus that reference for every vehicle. It includes congestion and detours. Fraction off original = 0.49. Route counts for indices 0 through 4 were 51, 43, 3, 3, 0.
- Of 93 active departures, 48 selected the original route. Four reached the incident after clearance and 44 encountered it active. Original-route h ranged from 6.93 to 10.53 min. Active predicted persistence ranged from 84.98% to 93.94%.
- Each `routes.csv` contains one row per vehicle and candidate, with zero-based IDs. Read `normal_s`, `eta_min`, `entry_min`, `p_active_at_entry`, `extra_if_active_s` and `expected_s` together. Only chosen rows contain `realized_s`. Summing realized minus normal seconds on chosen rows gives 192.27 s of direct incident penalty, 2.44% of total delay. The other 7,701.82 s includes detours and congestion. This accounting cannot isolate indirect effects of previous choices.
- The review compared rankings at the recorded loads. The incident term changed 11 winners relative to minimizing B. Assuming p = 1 whenever active and zero otherwise changed **zero** winners relative to V2. These are snapshot diagnostics. A separate policy replay is still needed.
- For a best unaffected alternative A and exposed original with Δ > 0, diversion requires p > (A−B)/Δ. At fixed σ the lower bound as m approaches zero is (t/(t+h))^(1/σ) for t > 0. Only vehicle 7 had a break-even threshold in the attainable interior at the saved active snapshots. Its threshold was 62.16%, predicted p was 86.89% and break-even m was about 8.36 minutes. This case offers little evidence of forecast-specific value.

## 8. Environment, tests and reproduction

The existing `.venv/bin/python` is Python 3.12.16. Tested packages include NumPy 2.5.5, SciPy 1.18.1, pandas 2.3.3, PyArrow 26.0.1, NetworkX 3.7, OSMnx 2.2.0, Matplotlib 3.11.2, Shapely 2.2.0, pyproj 3.8.0 and GeoPandas 1.2.1. These are observed versions. The root `requirements.txt` includes training dependencies and omits OSMnx. Use the existing environment. If absent, create a project virtual environment with Python 3.12 and install only missing routing dependencies there. The toy tests only require NetworkX beyond the standard library.

Run from the project root in zsh. The following checks leave the existing evaluation reports alone.

```sh
export MPLBACKEND=Agg
export MPLCONFIGDIR=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -V
.venv/bin/python -c 'import networkx, osmnx, numpy, scipy, pandas, pyarrow, matplotlib, shapely, pyproj, geopandas'
shasum -a 256 data/cache/osm_us_32p7732_m96p7849_2500m.graphml \
  reports/reliability/calibrated_test_predictions.parquet
.venv/bin/python -B -m unittest discover -s tests -v
shasum -a 256 reports/v2/v2-seed42-*/routes.csv
```

**Full checkout at checkpoint: 8 passed, 0 failures, 0 skips.** Seven toy tests cover survival ratios, zero horizon and clearance, numerical tails, invalid forecasts, route-specific horizons and incremental delay, expected seconds and ties, exact clearance boundaries, and invariance to future clearance. The synthetic regression compares 5 vs 20 minutes with 30 identical departures. The Dallas test shifts D by +60 minutes for 100 vehicles. Complete decisions before the earlier clearance agree and realized times can differ. Missing graph or prediction files skip that integration test. Check the skip count.

The test-first import initially failed before the module existed. A subsequent tiny-horizon result of 1.0000000000000002 was corrected and regression-tested. An independent 100,000-draw numerical check agreed with the direct ratio within 1e-13 absolute error at m = 1 and σ = 0.82. Required examples pass against a 35-minute bypass. A 20-minute route plus 90% of 10 minutes costs 29 minutes, so stay. Adding 30% of 60 minutes costs 38 minutes, so divert.

To reproduce V2, run the following. This creates a fresh randomly suffixed output directory and prints its path. Compare its trace hash and `run.json` with section 7.

```sh
.venv/bin/python -B src/run_us_routing_v2.py \
  --incident-id A-4841366 --seed 42 --vehicles 100 --window-min 120
```

For the original baseline use the exact temporary-copy procedure in [BASELINE_AUDIT.md](BASELINE_AUDIT.md). Confirm the matching Dallas GraphML is present before invoking the original downloader. The local working reports are already preserved. Do not overwrite them.

The ZIP hash is `33dcdb72d23001df3239331086c5c2d970a8b745c32975b42d2f71673d31fb19`. To check the 54 inventoried files and both 500-row traces without the excluded inputs, use this separate extraction. The verifier reconstructs the probabilities, decisions and totals from saved snapshots. It cannot independently reconstruct network loads from the omitted graph.

```sh
shasum -a 256 ClearRoute_Day1_Review.zip
unzip -t ClearRoute_Day1_Review.zip
REVIEW_DIR=$(mktemp -d)
unzip -q ClearRoute_Day1_Review.zip -d "$REVIEW_DIR"
(cd "$REVIEW_DIR" && shasum -a 256 -c SHA256SUMS)
.venv/bin/python -B "$REVIEW_DIR/review/verify_trace.py"
```

See `review/TEST_RESULTS.md` inside the archive for the numerical check and `review/TECHNICAL_SUMMARY.md` for the decision plot and review. The extracted suite passed seven tests with one expected skip. The archive was verified again at this checkpoint.

## 9. Open risks and limits on claims

- **Forecast validity.** Conditional calibration remains untested. The saved `reports/reliability/survival_calibration_by_horizon.csv` reports mean unconditional survival at 30 minutes of 61.64% vs 89.05% observed and at 60 minutes of 46.02% vs 81.06% observed. Conformal interval calibration does not establish probability calibration. Verify time-of-availability of upstream features before claiming end-to-end leakage removal. The legacy SHAP/HBDM diagnostic flags opposing directions for `sem_incident_type__spill`. This is a reporting issue outside the policy.
- **Weak signal.** The affected edge is about 95.55 m long with 6.79 s free-flow time. Incremental delay over the 100 snapshots ranged from 0.55 to 7.86 s. If normal and reduced capacity ratios both reach the cap of 2, both edge times equal 3.4 times free flow and Δ becomes zero. Avoid tuning capacity to obtain a desired result.
- **Simulation realism.** The model assumes immediate observation, synthetic traffic packets and frozen trip conditions. It has no queue spillback, lane-by-lane reopening, residual incident queue or independently measured entry times. A vehicle entering just before clearance pays the full active penalty. No physical ETA accuracy has been demonstrated.
- **Selection.** The primary ID was inherited from an outcome-filtered legacy sample. The chosen direction, parsed lane count and synthetic origin–destination pair are assumptions. Requiring an exposed shortest path plus an alternative selects a special subset. One cached city and one repeated seed do not establish generalization.
- **Evaluation gaps.** V2 currently runs one policy per invocation. It reports travel time, free-flow-relative delay and fraction off original. Paired policies, congestion and runtime measurement, forecast-specific benefit, statistical uncertainty and independent validation remain outstanding.

## 10. Pending Day 2 priorities

The following is a proposed sequence for the authorized Day 2 work. No paired runs, additional policies, capacity sweep or queue changes have been implemented.

1. **Freeze the comparison before looking at results.** Record input hashes, scale and median source, observation lag, capacity, duration proxy, demand window, sample rule and seeds. Keep 0.82 for exact Day 1 reproduction. If assessing 0.72, label it separately. Avoid tuning on test labels. Use a deterministic candidate order based on IDs and geography. Log rejected cases and reasons, including ambiguous mapping, censoring or no feasible bypass. Never pick incidents for prediction accuracy or routing gain.
2. **Share one simulator across methods.** Generate demand, graph, edge, paths and initial ambient loads once per incident–seed pair. Give each policy a fresh state copy with identical initialization, load update law, realized cost and reference delay. Let subsequent loads diverge through choices. Separate scenario setup from policy runtime. Preserve both original scripts. Reuse the V2 core and runner where practical.
3. **Implement the five requested policies.** Include shortest current normal time, an explicitly documented adaptation of original EBKSP, point duration prediction, V2 and a labelled oracle. Document EBKSP horizon, Q50, interval, threshold and weights. Do not call the legacy duration-dependent loop as a paired policy. For the point comparison consider the same m as V2 and a binary forecast of persistence at entry. Only the oracle may use D for choices. An oracle minimizing current realized cost is myopic and need not minimize fleet-wide delay.
4. **Recommended diagnostic.** Include current-status persistence (p = 1 while active on exposed routes) to test whether learning duration adds value. This recommendation is additional to the five requested methods. Include historical median only if genuine training-only observations exist. Never derive it from the test set.
5. **Test fairness before the pilot.** Check deterministic demands and candidate order, identical initial loads, independence from method execution order, isolation of oracle truth, pre-clearance invariance for all non-oracles and reconciliation of per-trip metrics. Preserve the eight Day 1 regressions. Include a case where changing the forecast alone crosses the decision threshold.
6. **Run the paired pilot if feasible.** Target three incidents × three seeds × five required policies = 45 method runs, or 54 with the diagnostic. Store incident IDs, seeds, method, inputs, failures, per-trip traces and aggregate metrics in new `reports/v2/` folders. Measure mean trip seconds, total delay seconds, diversion rate, congestion and runtime. Define the congestion formula and whether diversion means leaving route zero or avoiding the incident. Separate direct incident penalties from all delay. Report within-pair differences, variation and adverse cases. Treat this as a pilot.
7. **Only after the core comparison passes**, vary capacity loss and consider queue recovery if time permits. Deliver a comparison table, changed files, commands, tests, assumptions, failures and a conclusion that permits a null or adverse result. Keep [TASKS.md](TASKS.md) current.


## Final performance consolidation and frontend readiness | 18 December 2026

At research/clearroute-v2, 7e000a6, the [independent summary](../reports/final_review/INDEPENDENT_REVIEW_SUMMARY.md) and [commands](../reports/final_review/REPRODUCE.md) record the Windows audit. All 42 tests passed, 120,000 policy choices matched and five review tables reproduced byte-for-byte. Screening saved 86.22% for V2, 72.73% for KM-Global and 78.91% for KM-Recent on this host. Status slowed 37.30%. These are offline decision timings.

Freeze recommendation only. Keep the research methods unchanged. No implementation, training or integration was performed. The current demo forecasts differ from all ten Dallas AFT times. The next decision is authorization for a recorded-case viewer using the pinned predictions, ordered paths and hidden outcomes in the [readiness review](../reports/final_review/FRONTEND_READINESS.md). Preserve the existing root review and DallasSync folder.

## Mentor review dashboard | 18 December 2026

Run `python -m streamlit run app_research_results.py` in the existing virtual environment from the checkout. See [presentation guide](../reports/mentor_review/MENTOR_PRESENTATION_GUIDE.md) and [coverage audit](../reports/mentor_review/OUTPUT_COVERAGE_AUDIT.md). The 20-section viewer reads saved evidence. It leaves demo applications, training, routing and existing results unchanged. Rebuild the new review assets only with `python -B -m results_dashboard.build`. Dependencies are in requirements-dashboard.txt.

Keep the historical silver-label self-score and the legacy raw-duration SHAP ranking out of validation claims. Review unresolved field definitions and the integrated prediction mismatch with the mentor. No production UI or new experiment is authorized.
