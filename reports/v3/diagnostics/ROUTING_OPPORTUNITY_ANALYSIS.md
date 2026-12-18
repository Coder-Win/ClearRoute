# Why did routes rarely change?

**Most states offered no decision that clearance timing could change.** On the remaining states, the useful moments were concentrated just before reported termination. The conditional survival shape keeps waiting estimates high at those ages, even if its median is made arbitrarily small.

[All conditions and incidents](opportunity.csv) · [Grouped evidence](opportunity_by_group.csv) · [Conditional waiting bounds](conditional_wait_floor.csv) · [Vector figure](decision_window.pdf)

## The decision window

Use the main queue setting, all 5,000 departures on the status-only history. Each case has one exposed original and four bypasses. Define d as the best current bypass time minus the original's normal time. Let L be the projected extra wait if recovery starts immediately and U the wait under continued disruption. Previously assigned arrivals and backlog are held fixed. Service can only improve with earlier clearance, so the extra wait is between L and U. A tie keeps the original. This divides the states into mutually exclusive groups.

| Condition | Count | Interpretation |
|---|---:|---|
| Already cleared | 1,562 | Recovery state is observable. |
| Active and d < 0 | 1,005 | A bypass is already faster without disruption. |
| Active, d ≥ 0 and U ≤ d | 1,616 | The detour costs at least the full persistent wait. |
| Active, 0 ≤ d < L | 401 | Even immediate restoration leaves enough queue to justify bypassing. |
| Active, L ≤ d < U | 416 | Clearance timing could change the choice. |

Only 416/3,438 active states (12.1%) passed the cost test. In 36 of these the report ended by the time of entry. The oracle changed 34 choices, all 34 beneficial and all on A-4842117. The other two retained sufficient waiting cost. All 34 in this sample cleared before entry. In general a capacity change during a wait can also affect the decision.

![Decision window and minimum possible expected wait](decision_window.png)

## Separating the explanations

- **Travel horizon and duration.** For active departures the original route's approach had 10th, 50th and 90th percentiles of 5.67, 7.96 and 10.59 minutes. Actual remaining time had median 43.21 minutes. Only 351 of 3,438 active reports ended by entry. Of these, 140 already favored a bypass and 175 already favored staying. The longer-than-10-minute approach group had 103 pre-entry clearances across 596 departures but only six cost-sensitive states and zero oracle changes. All 34 switches occurred with 5–8 minute approaches. Longer approaches alone do not imply a gain.
- **Queue too small or detour too large.** In 2,441 active states projected wait under persistence was under one second. In the 1,616 always-stay states, 1,519 had such small waits, the median detour was 12.42 seconds and only 43 detours exceeded a minute. In contrast, zero of A-4842117's 321 active states had a persistent wait under a second. Its median was 104.2 s. Of its 321 states, 305 passed the cost test. Large detours alone explain little of the always-stay group.
- **Extreme load.** The two sites with background inflow above reduced service contributed 404 of the 416 sensitive states. On A-4299372 the median persistent wait exceeded 3,055 seconds. All 401 cases where even immediate recovery favored bypassing came from this site. Its other 99 active states passed the cost test but the report remained active at every entry. Its duration was 130.5 minutes versus a 120-minute departure window. Infinite queue storage makes such waits simulated stress cases. Separately, 1,046 active states reached the BPR ratio cap somewhere on the original path. They include 32 oracle changes, so hitting that cap alone does not remove queue opportunities.
- **Similar routes.** Directed-edge Jaccard overlap between the original and best normal bypass had median 0.059 and maximum 0.356. This weakens a common-path explanation. The metric counts edges and does not measure shared downstream signals or correlated congestion. The bypass was already faster in 29.2% of active states, so similar current travel times and similar physical paths are distinct issues.
- **Geography and selection.** Seven cases had no cost-sensitive states, three had at least one and only one produced oracle gains. The 5,000 departures reuse ten synthetic OD pairs, fixed ambient loads and a common Dallas cache. Exactly five reports lasted 75 minutes. Higher demand moved the gains to four different cases. Four of six grid settings offered no realized oracle gain. This concentration limits generalization and prevents isolating a city effect.

## A structural limit on the forecast

At elapsed time t, the conditional log-logistic clearance quantile used in Day 2 is

    D(u) = m [((t/m)^(1/σ) + u) / (1−u)]^σ
         = [(t^(1/σ) + u m^(1/σ)) / (1−u)]^σ.

At fixed σ this increases with m. As m approaches zero, D(u) approaches t/(1−u)^σ. Conditional persistence at horizon h is therefore at least (t/(t+h))^(1/σ) for t > 0. FIFO waiting with a fixed arrival schedule is nondecreasing in clearance time here. Averaging the 32 limiting waits gives a lower bound for **the implemented quadrature** at that snapshot. It does not bound other distribution families, changing σ or the fleet response.

| Status states where oracle changes | Main demand | 1.25× demand |
|---|---:|---:|
| Departures | 34 | 121 |
| Mean age / approach, min | 72.11 / 6.90 | 68.04 / 9.57 |
| Mean actual remaining time, min | 2.89 | 3.47 |
| Mean predicted persistence / limiting probability | 92.83% / 89.45% | 88.7% / 83.6% |
| Mean forecast wait / limiting wait, s | 177.16 / 170.03 | 422.79 / 397.89 |
| Mean detour / oracle projected wait, s | 49.75 / 3.07 | 75.86 / 8.79 |
| Smallest limiting wait minus detour, s | 107.30 | 72.98 |
| Switches recoverable by changing only m | 0 | 0 |

The oracle-change subset was selected retrospectively. Its observed clearance rate is not a calibration estimate. On the full active main status history, average predicted persistence was 90.94% versus 89.79% observed, and Brier was 0.0953 versus 0.1021 for status. Good average agreement hides the wrong decisions. V2's 12 direct changes on that history occurred at mean age 8.75 minutes. All 12 still encountered an active incident. It missed the 34 late opportunities. An onset calibration fix alone would not overcome the lower bound at those late snapshots.

## Vehicle evidence

Each gzip CSV reconstructs all seven archived histories with original route assignments fixed. Files cover [BPR pilot](bpr_pilot_vehicles.csv.gz), [BPR expansion](bpr_expanded_vehicles.csv.gz), [queue pilot](queue_pilot_vehicles.csv.gz), [queue grid](queue_grid_vehicles.csv.gz) and [sensitivity](queue_sensitivity_vehicles.csv.gz). Read them directly with pandas. Filter by anchor, condition, incident, seed and zero-based vehicle before comparing methods.

The original normal time B, best bypass A, detour A−B, route IDs, upstream horizon h, age t, conditional median remaining duration D(0.5)−t, actual remaining max(D−t,0), persistence, waits, vehicle outcome and alternative choices are in each row. Remaining time is zero after clearance. The conditional median is a diagnostic, not the point baseline. In queue files expected_extra_s is expected waiting on the original, original_realized_extra_s is its retrospective wait with the other assigned arrivals fixed, and chosen_extra_s is the actual chosen wait. When the original was bypassed its retrospective cost is counterfactual. In BPR files extra means incremental BPR cost, with no queue. Projected oracle waits include only already scheduled entries. Retrospective waits allow later overtaking. The diagnostic checks every archived chosen index, score and realized time before aggregation. No counterfactual changes feed back into the simulated policies.
