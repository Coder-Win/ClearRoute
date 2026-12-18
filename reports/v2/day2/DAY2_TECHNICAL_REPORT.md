# ClearRoute Day 2 technical report

17 December 2026 · Local Dallas simulation · [Experimental results](EXPERIMENT_RESULTS.md)

## Research design

The primary contrast is the additional value of the stored duration distribution over assuming that a currently active disruption will continue. Each paired observation fixes incident, seed, capacity, demand, initial state, candidate ordering and simulator rules. The objective at departure is minimum expected trip time among those candidates. Fleet delay is a separate outcome because earlier choices affect later traffic. All methods are myopic.

The [plan](study01/scenarios/plan.json) fixes 100 departures over 120 minutes from onset, 35% retained capacity and the Day 1 reliability scale of 0.82 for the main comparison. The pilot uses A-4841366 for continuity, then the first two other eligible IDs in lexicographic order, with seeds 42–44. The expansion includes every eligible incident and seeds 42–46. Pilot observations recur in the expansion and must not be pooled with it. Background multipliers of 0.75, 1 and 1.25 cross with 0.35 and 0.65 **retained** capacity. The independent checks vary the log-time scale, speed of capacity restoration and numerical resolution one at a time. Only the grid and scale alternatives were in the initial scenario plan. The recovery and quadrature checks were added during queue implementation.

The BPR pilot and expansion ran first, before queue implementation. Their saved artifacts are in separate folders. All scripts operate locally. No model was trained, no calibration was fitted, and no data, legacy algorithms or previous reports were replaced.

## Locations, direction and selection

The [selection ledger](study01/scenarios/selection.csv) records all 7,577 test IDs. The projected Dallas graph envelope plus 100 m excluded 7,564. Of the remaining 13, A-4480900 described an ambiguous connection, A-545412 lacked a matching westbound I-30 segment within 100 m, and A-4229247 failed the required exposed-original and bypass combination. All ten eligible incidents had uncensored labels. Eligibility uses geography, direction, routing feasibility and availability of an exact event label. No duration range, prediction quality, gating score, severity, expected gain or realized metric was used. The inherited Day 1 ID came from a duration-filtered legacy sample, but every feasible ID enters the expansion.

The Day 2 matcher looks for the affected road after “on” in the description, using a small explicit Dallas alias table, including TX-366 to Woodall Rodgers Freeway. It filters on road name or route reference first. It interprets suffixes such as WB, Westbound and US-75 N as reported headings. A leading letter in S Harwood Street is part of the name. For an observed heading the directed endpoint displacement must have positive projection along that axis. This is an approximate test on a curved ramp. Four accepted records have reported direction. For the others the road geometry alone supplies candidates. Distances use projected metres. Edges within 0.000001 m of the minimum tie and the smallest numeric (u, v) wins. Each manifest records ties and the assumed direction where applicable. The legacy Day 1 V2 launcher also uses this deterministic distance rule for its coordinate-only match. The original US evaluation remains intact.

[A-4841366](study01/scenarios/A-4841366.json) has no travel direction. Both directed edges were 1.006142 m away. The rule picks 81682408 → 13048268080, South Harwood Street, and OD 81810283 → 81770302. It restores the saved paths and all 100 original choices. The actual carriageway remains unknown. Exact reconstruction establishes consistency, without validating the physical match.

The graph is the original cached GraphML, projected and simplified to the fastest parallel edge. Legacy initialization with ambient seed 42 takes place before simplification. The farthest upstream origin whose free-flow shortest path to the exit uses the affected edge and the farthest destination reached via an exposed shortest path determine a synthetic trip. The original diverse-path heuristic retains the free-flow shortest path and proposes penalized alternatives, up to five. All ten cases have five candidates. Paths and state are frozen before policy execution. The experiments condition on an exposed original and a feasible bypass.

Each [scenario manifest](study01/scenarios/) contains coordinates, matched edge, origin, destination, ordered node paths, seed-to-departure schedules in minutes, initial queue, and normal time, capacity and ambient load for **every edge used by the simulator**. Edges outside this union have no role. Apply the design's multiplier to the saved ambient flows to obtain the initial load. Each manifest includes dependency versions, graph and prediction SHA-256, prediction fields and simulator-only duration. The trial design and per-run input fingerprint identify the shared conditions. The fingerprint covers the candidate state, paths, edge, schedule and overrides. Use the manifest hashes for file identity.

## Prediction provenance

[Audit and hashes](study01/scenarios/forecast_audit.json) · [Conditional checks](study01/analysis/conditional_diagnostics.csv)

The source is reports/reliability/calibrated_test_predictions.parquet. Joining by ID to the Phase 1 split CSV at c349906648c04d6606fd0ffbe10cc3ad2f4e9807 gave maximum absolute differences below 1.2 × 10⁻¹³ minutes across all four forecast columns. Inference from the committed meta features and four heads independently recovered all 7,577 AFT forecasts within 0.000080 minutes, the blend within 0.000012 minutes and interval heads within floating-point precision. The modified local CSV and the separate unified Parquet disagree with these AFT times by over one minute on 7,232 and 7,522 IDs respectively. Their provenance differences remain unresolved. They are excluded from routing.

| Quantity | Evidence and use |
|---|---|
| 0.720000029 | Logistic log-time scale in the committed XGBoost objective. The final meta learner in src/moe_residual_gated_with_aft.py sets 0.72. Used in a separate sensitivity run. |
| 0.82 | Hard-coded in src/conformal_calibration.py for horizon probabilities and fallback fitting. Also used for some earlier AFT experts. The reliability pipeline preserves complete existing predictions. No evidence establishes a fitted change from 0.72 to 0.82 for the final head. Kept for Day 1 continuity. |
| 0.68 | Constant in src/us_graph_initialization.py and the original evaluation. Applied to the blended Q50 in EBKSP. No matching estimation procedure was found. |
| 0.35 | Validation-selected **time multiplier** called aft_scale in the archived feature manifest. The grid minimizes median absolute error plus 0.30 times mean absolute error. It reached the lower search bound. This value is unrelated to retained road capacity. |

The raw logistic AFT time equals exp(margin) in the replay, the model's unadjusted median under the log-logistic assumption. The exporter clips raw time to 1–5,000 minutes, applies the multiplier once, then clips to 1–1,440. V2 and point routing interpret the resulting pred_aft_time as a working median. It has already been scaled. It does not imply calibrated probabilities. The archived blend weight was 0.09 on that AFT time and 0.91 on the CatBoost MAE prediction. The field pred_q50 stores that blend. The separate 10th and 90th percentile CatBoost predictions are clipped and constrained to enclose it. They are not quantiles of the assumed AFT curve. EBKSP uses the calibrated interval width. The stored conformal correction of −12.1799977 minutes narrows the raw limits before ordering and clipping. Reapplying the stored correction reproduced both calibrated columns exactly. No test labels were used to set parameters.

The descriptive conditional diagnostic uses active records at fixed elapsed times, with a known outcome at the evaluation horizon. The 40 right-censored cases last through the evaluated horizons. It compares the mean conditional probability and mean squared probability error (Brier score) to observed persistence and an always-active forecast. These are overlapping subsets. There was no selection or refitting based on these results. End-to-end availability of upstream features at dispatch remains unverified.

## Shared simulation

For elapsed minutes t, each path has normal time B in seconds and an entry horizon h equal to normal upstream seconds divided by 60, excluding the bottleneck. A bypass has no h. Departures are sorted uniform draws from random.Random(seed) on [0,120). Initial loads, counts, simulation time, queued vehicles and pending assignments are fresh for every method. Inputs are shared, while subsequent loads can differ. Normal travel times are frozen at departure. All results are simulated.

For an edge of free-flow time b, flow L and capacity C in vehicles/hour, normal BPR time is b × (1 + 0.15 × min(L/C, 2)⁴). The excess above background decays by exp(−Δt/12). A new assignment adds a synthetic 150 vehicles/hour to each selected edge. This is a load proxy outside the queue. It does not represent 150 individual vehicles.

**Preliminary model.** On the affected edge Δ is BPR at kC minus BPR at C. The realized extra is Δ only for entry strictly before the reported duration D. An active V2 forecast with median m and log-time scale σ gives S(x) = 1/(1 + (x/m)^(1/σ)), p = S(t+h)/S(t) and score B + pΔ. Cleared or bypass gives p = 0. The original Day 1 implementation remains available. The comparison uses an array-based replay of these equations. Both BPR ratios can saturate at two, hiding the capacity effect.

**Queue model.** The bottleneck keeps normal BPR at background flow. It receives neither the synthetic assignment pulse nor any incident BPR increment. An exposed assignment adds exactly one vehicle at its scheduled entrance. Other roads keep the same load rule as above. This changes bottleneck dynamics as well as delay, so cross-model changes do not isolate a single causal factor.

Convert the bottleneck's assumed ambient flow and normal capacity to vehicles/minute by dividing by 60. Let λ denote the background inflow and μ the service rate. Split time at entries, clearance and recovery transitions. For any constant-rate interval of length d minutes,

    departures = min(Q + λd, μd)
    Q_next = Q + λd − departures = max(0, Q + (λ − μ)d)

Service is kC/60 before D and C/60 thereafter. A separate recovery check restores halfway for ten minutes after D before returning to normal. Background is below normal service in every design. Backlog persists through clearance. To compute FIFO waiting, integrate future service from entry until it equals the backlog ahead. New background arrivals join behind the traveler. Normal traversal covers the vehicle's own movement. The resulting wait in seconds is the only additive delay. The simulator runs through the last entry, restoration and full drainage. Conservation holds for this bottleneck. The rest of the network is a snapshot model without spillback.

The simulator exposes instantaneous incident status, current backlog, already assigned entry times and the clearance timestamp only after observation. A decision accounts for earlier assignments scheduled to enter before it. The simulator subsequently orders actual entrants by (entry time, vehicle index), including any overtaking by later departures. Candidate outcomes for regret hold other assignments fixed and omit the focal vehicle's own queue contribution. No method sees future assignments when deciding.

## Seven policies

| Policy | Decision among fixed candidates |
|---|---|
| Static | Minimum free-flow seconds. |
| Dynamic | Minimum current normal BPR seconds, without incident or queue information. |
| Status only | Assume the observed active condition persists through entry and waiting. After clearance use observed residual backlog and restoration. |
| Point | Same AFT time as V2. If active, use max(t, m) as clearance. An expired estimate thus forecasts immediate recovery. |
| Adapted EBKSP | Use the original normalized score, Q50, 0.68 and a 0.40 probability cutoff. Use unconditional survival at t+h for exposed paths, t for the bypass congestion branch, and zero risk after observation of clearance. It has no queue predictor. |
| V2 | Conditional survival for BPR. For the queue, average the full projected wait across 32 equal-probability conditional duration midpoints. |
| Oracle | Given D, minimize the current candidate cost with already scheduled entries. Only this policy receives future clearance. It cannot optimize all future assignments. |

For EBKSP let a be normal peak route volume/capacity capped at two, z the fraction of previous selections of this route using denominator 1 + prior vehicle count, E exposure, p thresholded risk and w = min(1, calibrated width/300 minutes). Normalize current time and free-flow detour by the smallest free-flow time (floor one second). The score is normalized time + 0.65pE + 0.12 normalized detour + 0.05wpE + 0.90 congestion. Congestion is max(a−0.50,0)² + 0.18z for positive risk and 0.20 max(a−0.65,0)² otherwise. All methods use the first minimum. The old duration-dependent schedule and fixed surcharge are excluded.

For V2 the jth midpoint uses u = (j + 0.5)/N and conditional clearance m × [((t/m)^(1/σ) + u)/(1−u)]^σ. For each draw the forecast advances the observed queue through pending entries and integrates service during the wait. This allows recovery before entry or during service. After clearance, status, point and V2 use the same observed recovery state.

## Metric definitions

- A run comprises 100 controlled trips. Mean and linearly interpolated p95 use realized trip seconds. Total network delay sums realized seconds less the original free-flow reference over those trips. It includes detours, normal congestion and direct extra time, excluding unobserved background travelers' total travel time. Direct delay sums only the extra edge cost or FIFO waiting.
- Diversion is bypassing the affected edge. Off-original measures selecting any nonzero path. Unnecessary diversion means choosing a bypass when the best exposed path would have been faster. Missed diversion is the reverse. Strict comparisons use a 10⁻⁹ second tolerance. Rates divide by all departures. Mean routing regret is chosen realized seconds minus the fastest candidate's realized seconds at that decision, averaged over vehicles.
- Queue fields give peak vehicles, backlog at clearance, mean backlog sampled at departures and minutes from clearance to the first empty backlog, zero if empty. Later independent arrivals can form a new queue. Cumulative arrivals and service include background through each replay's final drainage time. Queue metrics do not apply to BPR. Congestion also includes the mean chosen route's maximum normal capped volume/capacity.
- Same-state differences compare the selected path with the status-only rule evaluated on that method's current inputs. Replay differences compare path indices at equal departure indices in separately evolving simulations. Each is a count. Runtime in seconds covers a replay including diagnostics, excluding scenario loading, summary aggregation and file output. Policy milliseconds cover all 100 scores and selections. Timings vary.
- Paired differences are V2 minus status. Percentage is 100 × difference / status, blank at a zero denominator. Aggregate percentages divide the mean difference by the mean status result. Reporting averages the run metrics, including p95. A tie in fleet delay is within 10⁻⁷ seconds. The leave-one-incident-out range omits all seeds of one ID at a time and describes sensitivity to composition.

## Reproduction and verification

Run at the checkout root with the existing environment and a fresh study name. The original results are in study01. Scenario preparation requires the local Git objects at the stated revision for read-only inference. Prepared manifests support replays without training artifacts. Existing output directories are refused.

```sh
export MPLBACKEND=Agg MPLCONFIGDIR=$(mktemp -d) PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B src/day2_scenarios.py study02
.venv/bin/python -B src/day2_run.py study02 bpr_pilot --pilot
.venv/bin/python -B src/day2_run.py study02 bpr_expanded
.venv/bin/python -B src/day2_run.py study02 queue_pilot --pilot --queue primary
.venv/bin/python -B src/day2_run.py study02 queue_grid --queue grid
.venv/bin/python -B src/day2_run.py study02 queue_sensitivity --queue sensitivity
.venv/bin/python -B src/day2_verify.py study02
.venv/bin/python -B src/day2_analysis.py study02
(cd reports/v2/day2/study01 && shasum -a 256 -c analysis/SHA256SUMS)
```

The suite passed all 19 tests with no skips. The verifier rebuilt all ten manifests with the edge search order reversed, reconciled 3,626 replays and 362,600 trips, and checked 178,898 waits by integrating service in actual arrival order. The two pilots matched their overlapping expanded runs. Logs include all exclusions. No eligible replay failed. The inventory covers saved study artifacts including plots. Runtime-dependent files will have different hashes on rerun.

Implementation files are src/dallas_matching.py, src/day2_audit.py, src/day2_scenarios.py, src/day2_sim.py, src/day2_queue.py, src/day2_run.py, src/day2_verify.py, src/day2_analysis.py and tests/test_day2.py. The small edit to src/run_us_routing_v2.py replaces only its nearest-edge selection. The [sprint checklist](../../../ClearRoute-Sprint/TASKS.md) records completion.
