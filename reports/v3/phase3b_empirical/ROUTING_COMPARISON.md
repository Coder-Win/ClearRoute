# Routing comparison on the frozen Dallas queue grid

**KM-Global and KM-Recent chose identical routes to each other across all six settings.** Each tied status in five settings. At 1.25× demand and 35% retained capacity each saved 2.768 seconds across 5,000 trips. One incident–seed pair accounted for that entire difference. Neither recovered any of the 155 fixed-state oracle decisions.

[Protocol](EVALUATION_PROTOCOL.md) · [All 48 condition results](by_condition.csv) · [By incident](by_incident.csv) · [By pair](by_pair.csv) · [Raw run metrics](runs.csv) · [Order and timings](conditions.csv)

## Experiment and queue integration

Each policy started from a fresh Day 2 traffic object and FIFO timeline with the same frozen edge loads, candidates, incident and schedules. The eight methods use 10 incidents × 5 seeds × 6 settings × 100 trips. The original expanded main cell ran first and counts once in the grid. The historical three-case pilot is excluded. The [control checks](routing_checks.txt) reconciled all 180,000 overlapping Day 2 trips and the original 155 switch keys and gains. No graph reconstruction, random redrawing or fitting of ML models was required.

Status assumes continued disruption while active. Point uses the later of departure age and the stored AFT median. V2 uses the same median and scale 0.82. Dynamic minimizes current normal seconds. Adapted EBKSP retains Day 2's normalized score, quantile inputs and threshold. The greedy oracle knows clearance at scoring time but cannot anticipate future assignments. The two new queue scorers receive only departure snapshots, observable queue views and frozen curves. All queue predictors use observed clearance once available.

For an exposed candidate entering at age e, the score is its normal travel seconds plus the weighted mean of FIFO waits across conditional clearance times. For each possible clearance, advance the observed backlog through earlier pending arrivals to e and integrate service of the vehicles ahead, including restoration during the wait. Thus two distributions with equal persistence at e can have different costs. Bypasses keep their normal times.

If service never improves, the wait W is maximal. Clearing after e + W/60 cannot affect this driver, so later mass is pooled at that same maximum wait. Equal immediate and persistent waits also imply a constant cost. The latest such service endpoint on active status histories was 282.57 minutes, inside 1,440 minutes of follow-up. Independent summation over the entire support, including unresolved mass, matched optimized waits to within 5.6 × 10⁻¹² seconds on every oracle or KM change. [Full sum checks](full_sum_check.csv) · [Verification](integration_checks.txt)

## Complete replays

Savings are status minus policy. A positive number favors the policy. Delay sums travel seconds above the original free-flow reference over routed vehicles only. Direct wait includes any residual queue. Regret is chosen time minus the best retrospective candidate time with other assignments fixed. Unnecessary means taking a bypass when the best exposed route would have been faster. Missed means staying exposed when the best bypass was faster. The Day 2 diversion comparisons use a 10⁻⁹ s tolerance.

| Main policy | Mean trip s | Fleet delay s | Direct wait s | Mean regret s | Unnecessary | Missed | Route differences |
|---|---:|---:|---:|---:|---:|---:|---:|
| Status | 551.29746 | 457,692.04 | 595.65 | .3175 | 34 | 0 | 0 |
| Point | 552.89214 | 465,665.43 | 10,858.66 | 1.8153 | 0 | 71 | 208 |
| V2 | 551.28454 | 457,627.41 | 715.03 | .3182 | 34 | 4 | 145 |
| KM-Global | 551.29746 | 457,692.04 | 595.65 | .3175 | 34 | 0 | 0 |
| KM-Recent | 551.29746 | 457,692.04 | 595.65 | .3175 | 34 | 0 | 0 |
| Oracle | 551.21187 | 457,264.10 | 700.29 | 0 | 0 | 0 | 80 |
| Dynamic | 702.06025 | 1,211,506.00 | 770,061.28 | 151.4120 | 0 | 493 | 794 |
| Adapted EBKSP | 560.74155 | 504,912.50 | 0 | 30.4473 | 2,980 | 34 | 3,201 |

![All six conditions and eight policies](routing_comparison.png)

[Vector figure](routing_comparison.pdf). Each column uses 50 matched incident–seed pairs. The four cells outside main and high had zero fleet difference between status, point, V2, KM and oracle. Dynamic and EBKSP can differ even without useful clearance information. At high demand mean trips were 567.67036 s with status, 567.66980 s with either KM, 567.67792 s with V2 and 567.19837 s with oracle. High-demand KM fleet delay was 539,553.74 s versus 539,556.51 s with status. Direct waiting rose from 905.34 to 906.76 s.

For status and both KM policies the main mean peak was 575.14 vehicles and mean recovery 8.91 minutes from clearance to first empty queue. At high demand the corresponding means were 1,038.90 and 26.82. The maximum high-demand KM peak was 8,988.81 vehicles. These are synthetic infinite-storage stress cases. Main scoring averaged 0.022 ms/trip for status, 0.283 for V2, 1.995 for KM-Global and 1.498 for KM-Recent. Timings vary with system load and support size. The condition table includes mean and maximum peak, recovery, total replay runtime and per-trip scoring time for every method.

## Fixed status histories

At each departure, rescore all methods on exactly the same status state. For realized alternatives, hold every other assignment fixed and allow later departures to arrive earlier. No alternative is fed back. Recovered means matching an oracle route where it differs from status. A new error means departing from status when the oracle agreed with it. Beneficial and harmful refer to the actual retrospective time change relative to status with 10⁻⁷ s tolerance. A different route while both status and policy disagree with the oracle can be neither a recovery nor a new error by this definition.

| Setting | Policy | Recovered | New errors | Beneficial / harmful | Fixed seconds saved | Replay seconds saved |
|---|---|---:|---:|---:|---:|---:|
| Main | Point | 34/34 | 122 | 34 / 122 | −9,378.01 | −7,973.39 |
| Main | V2 | 0/34 | 12 | 0 / 12 | −47.17 | +64.63 |
| Main | KM-Global | 0/34 | 0 | 0 / 0 | 0 | 0 |
| Main | KM-Recent | 0/34 | 0 | 0 / 0 | 0 | 0 |
| Main | Oracle | 34/34 | 0 | 34 / 0 | +1,587.29 | +427.95 |
| High | Point | 121/121 | 607 | 121 / 607 | −141,731.21 | −95,476.64 |
| High | V2 | 0/121 | 10 | 0 / 10 | −71.50 | −37.83 |
| High | KM-Global | 0/121 | 1 | 0 / 1 | −0.0213 | +2.768 |
| High | KM-Recent | 0/121 | 1 | 0 / 1 | −0.0213 | +2.768 |
| High | Oracle | 121/121 | 0 | 121 / 0 | +8,115.87 | +2,359.91 |

Each KM left the full 1,587.29 and 8,115.87 seconds of individual oracle gains unrealized. The 34 main switches came from A-4842117. The high switches came from A-4841366, A-4864415, A-5244714 and A-535996. The point rule demonstrates the cost of pursuing recoveries without checking false switches. Individual savings cannot be added to predict fleet outcomes.

### Why the empirical shape did not recover the switches

[155 matched decisions](oracle_switches.csv) · [Switch cost summaries](switch_costs.csv) · [New errors](km_new_errors.csv)

| Setting | Mean detour s | Mean oracle wait s | V2 wait s | KM-Global wait s | KM-Recent wait s | Smallest KM gap above detour, global / recent s |
|---|---:|---:|---:|---:|---:|---:|
| Main | 49.75 | 3.07 | 177.16 | 170.59 | 172.16 | 106.55 / 111.77 |
| High | 75.86 | 8.79 | 422.79 | 416.79 | 422.49 | 119.20 / 142.22 |

The Phase 3A limiting AFT calculation ruled out a median-only fix at fixed scale. KM-Global fell below that **32-node AFT** wait floor on 19 of 34 main states and zero high states. KM-Recent did so on 14 main and nine high states. Even so, every expected wait remained well above the detour. The switch set is selected using future truth and serves only to explain decisions. It cannot measure general calibration.

![Sorted margins on the 155 fixed-state opportunities](switch_margins.png)

Each curve is sorted separately. At or below zero the original wins. [Vector figure](switch_margins.pdf)

### Where the 2.768 seconds came from

Both KM policies changed vehicle 33 on A-4552245, seed 46, at age 29.779 minutes under high demand. Its approach was 8.025 minutes with 45.221 minutes actually remaining. The detour cost 1.32115 s. Global forecast 1.14540 s of waiting and recent forecast 1.31699 s. Both stayed. The realized wait was 1.34241 s, costing that driver 0.02127 s. The 49 other incident–seed pairs tied.

In that replay vehicles 34, 47 and 48 also changed routes through traffic feedback. All four changed-route trips together lost 14.759 s. Vehicles keeping their route saved 17.527 s under different loads. The resulting fleet gain of 0.000554 s/trip is a feedback effect with no recovered oracle change. Even the sign of a fleet difference can obscure what happened to the deciding driver.

## Reading the CSVs

The suffixes 0 through 5 in fixed_* and trips_* map to [conditions](conditions.csv). Join by multiplier, retained, incident, seed and zero-based vehicle, also selecting method for trips. Fixed files give route indices, conditional probabilities while active, predicted waits on the original and retrospective savings. Trip files give independent policy histories. EBKSP scores are dimensionless. In the grouped tables, fixed_changes uses status histories, same_state_diff compares status on the policy's own states, replay_diff compares actual assignments and replay_only counts differing assignments where the policies agreed on the fixed status state. Replay travel time can change without a changed route. The better, tied and worse columns count paired fleet outcomes. No interpretation here relies on independent draws across the reused incidents.
