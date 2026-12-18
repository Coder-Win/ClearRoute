# Frontend readiness | Recorded Dallas cases

**Conditional go for a recorded-case viewer.** The data support inspection of all ten cases, candidate maps and vehicle-by-vehicle replay. The two existing demos do not reproduce the validated prediction-to-routing chain. Neither was launched or modified.

## Authoritative sources

| Display | Source, relative to repository | Contract |
|---|---|---|
| Historical demo | reports/phase1/final_gated_predictions_85k.csv | Both [Streamlit](../../app_phase1_demo.py) and [CLI](../../demo_phase1_incident.py) read pred_soft_moe_aft and raw Q10/Q50/Q90. They join descriptions and struct_ fields by ID. |
| Description, structured and semantic features | data/processed/fused_multimodal_table.parquet | Precomputed fields. Verify report revision availability before any dispatch-time claim. |
| Research forecasts | reports/reliability/calibrated_test_predictions.parquet | Join ID to incident. Use pred_aft_time as the working median for point and V2, pred_q50 as a separately labelled estimate, cal_q10 and cal_q90 for the interval. |
| Reliability | reports/reliability/reliability_gate_test_results.parquet | Advisory status. All ten are PREDICT. None demonstrates abstention handling. |
| Frozen scenario | reports/v2/day2/study01/scenarios/A-*.json | Use ordered paths, origin, destination, matched edge, initial state and schedules. Check median_min, q50, lo and hi against the pinned record. |
| Fleet replay | reports/v3/phase3b_empirical/trips_0.csv.gz through trips_5.csv.gz | Resolve file index with conditions.csv, then incident, seed, method and vehicle. Day 2 queue_grid/trips.csv.gz supplies static. |
| Same-state comparison | reports/v3/phase3b_empirical/fixed_0.csv.gz through fixed_5.csv.gz | Each alternative sees the same status backlog. Changes here are individual choices. Fleet histories evolve separately. |
| Retrospective explanation | reports/final_review/replay/thresholds.csv | Only sensitive status states. Hide remaining time, oracle and realized outcomes until review. |

### Linkage and present gaps

The 7,577 test IDs match one-to-one across both prediction files. Demo point and routing AFT differ by over one minute on **7,505** records, including all ten Dallas cases. Comparing the Q50 columns gives **7,425** differences over one minute. Demo semantic density is outside [0,1] on every record. Reject a mismatch explicitly. Never fill a missing routing field with the historical demo value. The separately named phase1/calibrated_test_predictions.csv has only 758 rows.

[Ten-case inventory](DALLAS_LINKS.csv) verifies five paths per incident and exact equality of all four manifest forecast values and the evaluation duration. Each has a 55–83 character description and 47 non-null sem_ fields. These are encoded features, distinct from free-form tags. No demo_output/tags_ID.json cache was present for these ten IDs. Streamlit checks the cache first. The CLI can call Ollama before falling back to cache. Local llama3.2 availability was not tested. If unavailable, show tags as unavailable. New tags do not change stored predictions.

Both demos select examples using outcomes. Their curves interpolate quantiles and cannot reproduce conditional queue decisions. Use explicit frozen IDs or an outcome-blind ordering. Label the outcome as reported termination. A random new incident, edited description or uploaded report has no validated end-to-end inference path here.

## Map evidence and limitations

All 50 paths traverse existing directed edges on the 2,170-node, 5,301-edge [Dallas snapshot](../../data/cache/osm_us_32p7732_m96p7849_2500m.graphml). All endpoints have coordinates. The paths use 1,068 distinct directed node pairs, one with parallel edges. Match the [scenario builder](../../src/day2_scenarios.py) by initializing the US graph, projecting, and reducing with base_travel_time. Preserve path order, including tie handling, and transform display geometry back to geographic coordinates. The reduced graph has 5,294 edges. Use stored road geometry when present. Flag any node-to-node connectors as schematic where geometry is absent. Do not silently draw them as measured road shapes. Incident report coordinates and the snapped road edge can differ.

The stored assignments support route highlighting, condition and vehicle selection, and a departure timeline. They do not contain measured GPS trajectories or continuous lane-level queue positions. No network refresh, new shortest-path search or map service is required to draw the saved network.

## Safe reuse after authorization

* Reuse printable_struct, struct_rows and tag formatting from the Streamlit script as display logic only. Avoid importing a module that executes UI code at top level. Its load_data, base_pool and example selectors bind the historical pipeline.
* [routing_v2.conditional_survival](../../src/routing_v2.py) computes conditional persistence. [day2_queue.queue_costs and conditional_draws](../../src/day2_queue.py) handle V2 queue scoring with 32 midpoints and scale 0.82. [phase3b_survival.forecast_costs](../../src/phase3b_survival.py) handles frozen empirical curves. Reuse only with the original snapshot, observed state, units and route order. Day 1 BPR and queue scoring are distinct.
* Live display calculations may format stored records, filter traces, transform coordinates or compute a labelled conditional probability. The current demo can generate tags and charts at runtime. Forecasts, gate results, candidate paths and vehicle assignments are precomputed. No trained head runs in response to an edit.
* Keep the offline screen outside the app. Avoid legacy entry points that fit, overwrite results or rebuild scenarios. Windows paths resolve relative to the repository root. Run from there.

Before claiming parity, require a future viewer to reproduce all ten IDs and forecasts, map selected indices to the correct paths, verify displayed totals against stored runs, and test that outcomes remain hidden before evaluation. No interface acceptance test has yet been performed.
