# ClearRoute decision log

This record covers work through 18 December 2026. The limited Stage 2 replay and final methodology audit are complete. The [findings](RESEARCH_FINDINGS.md) give the numerical evidence.

| Stage | Decision | Reason and consequence |
|---|---|---|
| Day 1 | Keep the legacy benchmark intact and run it in isolation. | It overwrites reports, uses duration-dependent timing and reuses an incident location. Its saved numbers provide historical context only. |
| Day 1 | Draw departures from an independent schedule and compute route-specific entry time. | Decisions may know current status. Future clearance must not set departure spacing, traffic decay or upstream exposure. |
| Day 1 | Retain the original route and score expected seconds. | A probability threshold alone cannot express whether a bypass is worth taking. Start with the stored AFT time and reliability convention for traceability. |
| Independent review | Make status-only the primary reference. | Eleven Day 1 changes compared with normal time disappeared when status was available. Compare on identical states as well as separate histories. |
| Day 2 | Freeze direction, OD, ordered paths, state and departures. | An equidistant opposite edge changed the original independent rerun. Match road and reported heading where available, then use numeric (u,v) order within 10⁻⁶ m of minimum projected distance. This yields a reproducible assumption where heading is unknown. Four accepted records supplied direction. |
| Day 2 | Keep a complete eligibility ledger and all ten feasible Dallas cases. | No selection on accuracy, duration range or measured advantage. Require exact outcomes and both exposure and bypass. The original pilot ID was inherited. Keep repeated pilots separate. |
| Day 2 | Pin the reliability test file and compare it with c349906 by ID. | The local split export and unified predictions diverge. Reusing them would silently change the study. Keep 0.82 as the main scale and 0.72 as a sensitivity. Distinguish the fitted scale, time multiplier, blended quantiles and conformal adjustment. |
| Day 2 | Preserve preliminary BPR runs before testing FIFO. | A capped edge penalty can vanish. Queueing tracks conserved vehicle counts, service and residual waits. Omitting bottleneck pulses and extra BPR penalties avoids double counting. The change affects both state and cost, limiting causal interpretation across designs. |
| Day 2 | Share one simulation environment across seven policies. | Each starts with fresh state and identical demand. Only the oracle knows future D. Service, capacity and demand are assumptions. Greedy clearance information cannot anticipate future assignments. |
| Phase 3A | Reconstruct choices on every recorded history without feeding alternatives back. | Earlier assignments propagate through congestion. Direct driver benefits and paired fleet effects estimate different quantities. Use first minus second for savings and state the sign explicitly. |
| Phase 3A | Diagnose timing and censoring from timestamps and flags. | A row exactly at 1,440 raises the censored count from 40 above the cap to 41 at or above it. Retain all known-active rows through 420 minutes. Keep repeated 75-minute values pending external evidence. |
| Phase 3A | Compare empirical training survival and fixed-scale limits without refitting. | Interval coverage cannot establish conditional calibration. A limiting calculation tests whether even a perfect median adjustment could change the decisions. Reserve fresh data for confirmation. |
| Phase 3A | Allow 10⁻⁸ m absolute error and zero relative error in distance verification only. | Independent projections differed by about 10⁻¹⁰ m. Preserve exact node IDs, edge order, paths, assignments and schedules. This changes verification only. The matching tie rule is unchanged. |
| Checkpoint | Keep review exports separate from implementation. | Supply the original test artifact, narrow calibration fields, margins and aggregate survivor counts. This permits external checks while keeping training data, weights and unrelated files out of the package. |
| Phase 3B Stage 1 | Freeze at the first validation start. Keep the Phase 3A recent window of 365 days ending at the last training start. | Administratively censor seven immature outcomes, preserve the existing 206 censors and isolate training from later labels. |
| Phase 3B Stage 1 | Integrate conditional KM mass over the existing FIFO model. | Pool mass only when later clearance has identical waiting cost. Preserve unresolved mass as persistent for queue scoring and reject unsupported probability queries. |
| Phase 3B Stage 1 | Run main first and count it once among the six original grid conditions. | Retain all ten incidents, separate fixed decisions from paired replays and label the previously inspected evidence exploratory. |
| Stage 1 review | Keep the original report tree, source hashes and implementations intact. Put minimal data projections and review-only tools under review/ in the ZIP. | Reviewers can reconstruct KM and scores, run all tests and replay frozen scenarios. The two full Parquets stay local. The one-row Dallas fixture is installed only in a disposable test directory. |

## Final audit decisions

* Keep the supplied check and reference outputs intact. Compare keyed numerical differences as well as file hashes. Use a separate FIFO calculation to check the break-even limits.
* Time identical states within each policy history. Exclude retrospective bisection. Count active scorer calls and KM integrations separately. Keep screening offline because the equivalence evidence covers a specific queue and candidate structure. Status incurred a net cost.
* Treat the frozen manifests and matching reliability predictions as the source of the experimental forecast. Resolve the demonstration mismatch and label limitations in [the audit](../FINAL_METHODOLOGY_AUDIT.md) before any future integration.

## Questions for a future research decision

1. Which timestamp tracks lane availability, and which covariates truly existed at dispatch?
2. How often does a realistic network present a competitive detour just as an incident clears? What minimum improvement would matter operationally?
3. Does a forecast conditioned on current age beat empirical survival on independently held-out routes and times, including the late window?
4. What measured demand, service, observation delay and spillback would change local and fleet conclusions?
