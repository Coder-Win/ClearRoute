# Does forecasting duration improve routing beyond knowing incident status?

**The Dallas simulations show no consistent advantage.** In the main queue comparison V2 saved 1.29 seconds per 100 trips on average, or 0.0141% of delay. One incident accounted for the entire reduction. Increasing background demand by 25% reversed the sign. With the Day 1 traffic model V2 increased delay by 18.97 seconds per 100 trips. These effects describe the simulator and selected cases.

[Technical report and rerun commands](DAY2_TECHNICAL_REPORT.md) · [Paired effects](study01/analysis/effects.csv) · [Selection log](study01/scenarios/selection.csv) · [Scenario manifests](study01/scenarios/)

## Where the result came from

The controlled comparison holds departures, candidates, starting loads, incident location and clearance fixed within each incident and seed. The expanded set includes 10 incidents × 5 seeds × 100 vehicles for each method and condition. Positive differences mean more delay under V2. All percentages use status-only as denominator.

| Experiment | Pairs | V2 minus status, s/trip | Trip time change | Delay change, s/100 | Delay change | Better / tied / worse |
|---|---:|---:|---:|---:|---:|---:|
| Preliminary BPR pilot | 9 | +0.0971 | +0.0178% | +9.71 | +0.1274% | 1 / 5 / 3 |
| Preliminary BPR expanded | 50 | +0.1897 | +0.0345% | +18.97 | +0.2115% | 5 / 19 / 26 |
| Queue pilot | 9 | 0 | 0% | 0 | 0% | 0 / 9 / 0 |
| Queue expanded, main setting | 50 | −0.0129 | −0.0023% | −1.29 | −0.0141% | 4 / 46 / 0 |

The preliminary comparison completed before the queue was added. The two pilots are subsets of the corresponding expansions. They supply reproducibility checks, not additional independent observations.

![Paired fleet delay changes at standard and higher background demand](study01/analysis/paired_effects.png)

In the main queue comparison V2 changed **4 of 5,000 choices** when compared with the status rule at the same state. All four changes occurred on A-4842117, seeds 43–46. V2 stayed on the affected route each time. A bypass would have saved those drivers 2.41–3.90 seconds each. Their choices altered downstream load assignments, and the separately evolving replays differed on 145 routes. The resulting fleet savings across these four seeds were 35.20, 2.20, 4.29 and 22.94 seconds respectively. The change in later traffic outweighed the initial mistakes. Removing this incident gives exactly zero difference across the remaining 45 pairs.

The distinction matters for the research claim. Direct decisions in this case were worse for the affected drivers. The small fleet gain arose through feedback from earlier assignments. Mean routing regret rose from 0.3175 to 0.3182 seconds per trip. In the original Day 1 case A-4841366, seed 42, the controlled BPR replay reproduced all 100 Day 1 V2 choices and travel times. The 11 changes relative to normal-time ranking and zero relative to status-only at those recorded loads are consistent with the Day 1 review.

## Seven policies under identical inputs

Each row averages 50 replays at the original background load and 35% retained capacity. Delay sums excess time over the original free-flow path across 100 routed trips. Values exclude travel time of the background stream. The p95 column averages each run's 95th percentile. Details are in the [BPR comparison](study01/bpr_expanded/comparison.csv) and [queue comparison](study01/queue_grid/comparison.csv).

| Policy | BPR mean s | BPR delay s | Queue mean s | Queue delay s | Queue p95 s | Queue regret s/trip |
|---|---:|---:|---:|---:|---:|---:|
| Static shortest | 664.67 | 20,490.62 | 889.68 | 42,992.06 | 1,107.73 | 345.063 |
| Dynamic shortest | 550.79 | 9,103.03 | 702.06 | 24,230.12 | 926.01 | 151.412 |
| Status only | 549.46 | 8,970.50 | 551.30 | 9,153.84 | 599.95 | 0.317 |
| Point duration | 549.88 | 9,011.73 | 552.89 | 9,313.31 | 612.94 | 1.815 |
| Adapted EBKSP | 560.81 | 10,104.86 | 560.74 | 10,098.25 | 617.73 | 30.447 |
| V2 | 549.65 | 8,989.47 | 551.28 | 9,152.55 | 599.90 | 0.318 |
| Clearance oracle | 549.58 | 8,982.25 | 551.21 | 9,145.28 | 599.90 | 0.000 |

![Mean fleet delay in the two traffic models](study01/analysis/policy_comparison.png)

| Queue policy | Bypass | Unnecessary | Missed | Mean peak queue, veh | Recovery, min | Replay, ms | Scoring, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static | 0% | 0% | 91.56% | 590.92 | 9.20 | 3.88 | 0.06 |
| Dynamic | 39.12% | 0% | 9.86% | 584.57 | 9.07 | 3.42 | 0.05 |
| Status only | 48.70% | 0.68% | 0% | 575.14 | 8.91 | 3.62 | 0.42 |
| Point | 47.26% | 0% | 1.42% | 576.48 | 8.94 | 4.36 | 0.41 |
| Adapted EBKSP | 79.54% | 59.60% | 0.68% | 574.45 | 8.89 | 3.42 | 0.50 |
| V2 | 48.64% | 0.68% | 0.08% | 575.20 | 8.91 | 10.26 | 6.99 |
| Oracle | 48.42% | 0% | 0% | 575.14 | 8.91 | 3.64 | 0.41 |

Rates divide by all departures. A missed diversion means an exposed choice when a bypass would have been faster. The reverse defines an unnecessary diversion. Timings include 100 selections per run on the local machine. The oracle knows clearance and minimizes the current trip. Its own decisions change subsequent states. In BPR its fleet delay exceeds status-only despite zero individual regret. Under the queue, even perfect clearance information saved just 8.56 seconds per 100 trips relative to status-only at the main setting.

## Sensitivity and adverse cases

| Background | Capacity retained | Delay difference, s/100 | Delay change | Better / tied / worse | Same-state / replay differences out of 5,000 |
|---|---:|---:|---:|---:|---:|
| 0.75× | 35% | 0 | 0% | 0 / 50 / 0 | 0 / 0 |
| 1× | 35% | −1.293 | −0.0141% | 4 / 46 / 0 | 4 / 145 |
| 1.25× | 35% | +0.757 | +0.0070% | 5 / 42 / 3 | 8 / 170 |
| 0.75× | 65% | 0 | 0% | 0 / 50 / 0 | 0 / 0 |
| 1× | 65% | 0 | 0% | 0 / 50 / 0 | 0 / 0 |
| 1.25× | 65% | 0 | 0% | 0 / 50 / 0 | 0 / 0 |

At higher demand the largest improvement was 72.30 seconds per fleet on A-4841366, seed 44. The largest deterioration was 93.14 seconds on A-535996, seed 42. Dropping one incident at a time gave mean changes between −2.04 and +3.22 seconds. All 12 same-state changes across the six grid settings were missed diversions. In preliminary BPR, 95 decisions differed at identical states and 467 differed between replays. The worst BPR pair added 236.99 seconds per fleet.

Using the training log-scale 0.72 yielded −0.59 seconds per fleet and three improved pairs. Increasing conditional integration from 32 to 128 midpoints retained the main result. Slower capacity restoration raised V2 mean recovery from 8.91 to 9.92 minutes and left the delay contrast unchanged. No setting was chosen on the basis of a favorable result.

[All grid pairs](study01/queue_grid/paired.csv) · [Sensitivity pairs](study01/queue_sensitivity/paired.csv) · [Changed decisions](study01/analysis/changed_choices.csv) · [Preliminary pairs](study01/bpr_expanded/paired.csv)

## Forecast evidence and limits

The committed model heads reproduce the stored forecasts. Their implied survival probabilities can still be inaccurate. For V2's chosen exposed trips, the main queue run had a median entry horizon of 7.69 minutes. The following checks use the full stored test split and scale 0.82. Lower Brier scores are better.

| Elapsed / ahead, min | Active records | Mean predicted | Observed persistence | V2 Brier | Always active Brier |
|---|---:|---:|---:|---:|---:|
| 0 / 10 | 7,577 | 80.22% | 99.85% | 0.0999 | 0.0015 |
| 15 / 10 | 7,413 | 83.95% | 95.39% | 0.0717 | 0.0461 |
| 30 / 10 | 6,747 | 86.81% | 97.15% | 0.0443 | 0.0285 |
| 60 / 10 | 6,142 | 90.16% | 98.08% | 0.0268 | 0.0192 |
| 60 / 30 | 6,142 | 75.42% | 58.42% | 0.2710 | 0.4158 |

The model underestimated short-horizon persistence in these groups. At longer horizons it sometimes improved probability error even when the average probability was too high. These checks offer a plausible explanation for overoptimistic exposed choices. They cannot identify a causal mechanism from ten incidents. [Full diagnostics](study01/analysis/conditional_diagnostics.csv)

**Limits on interpretation**

- The ten incidents come from one cached network with synthetic OD pairs. Five reported durations are exactly 75 minutes. Repeated seeds vary departures, while loads, duration labels and the underlying incident are shared. The 50 pairs are not 50 independent incidents.
- A-4299372 alone generated a mean V2 peak of 5,668.55 vehicles and 87.35 minutes of recovery at the main setting. Its AFT time hit the 1,440-minute export ceiling. Its assumed ambient demand was 6,106.23 vehicles/hour and incident service 3,500. A point queue has unlimited storage, so these values illustrate overload without spatial spillback. They must not be interpreted as field measurements.
- Reported event end is a proxy for capacity restoration. Road direction when absent, parsed lanes, ambient traffic, residual capacity and observation lag are assumptions. Queue conservation covers the bottleneck. Frozen travel times and heuristic load pulses elsewhere limit network realism.
- Ranking methods on legacy and V2 reports from different environments would confound the comparison. The adapted EBKSP result applies to the common simulator. No evidence here establishes a real-world travel-time benefit or justifies deploying the forecast over status-only routing.

A useful follow-up would independently validate short-horizon persistence and lane reopening, then repeat the paired design on held-out networks with measured demand. Preserve the status-only comparator and report both individual regret and fleet delay.
