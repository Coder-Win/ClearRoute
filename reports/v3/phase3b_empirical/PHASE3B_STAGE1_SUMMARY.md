# Phase 3B Stage 1 · Empirical survival in Dallas

18 December 2026 · Exploratory evaluation of previously inspected cases

**Better cohort calibration did not yield meaningful routing benefits beyond observable status.** Both Kaplan–Meier policies tied status exactly in the main experiment and four other grid settings. At high demand each saved about half a millisecond per trip, entirely through feedback on one incident and seed. Neither recovered a single oracle switch.

| Result | KM-Global | KM-Recent | V2 |
|---|---:|---:|---:|
| Mean conditional Brier, 63 cells | .15712 | .13868 | .18068 |
| Mean calibration error, 63 cells | .13094 | .07777 | .16954 |
| Main route Brier, 3,438 active departures | .09144 | .08620 | .09531 |
| Main oracle switches recovered / new errors | 0 of 34 / 0 | 0 of 34 / 0 | 0 of 34 / 12 |
| High oracle switches recovered / new errors | 0 of 121 / 1 | 0 of 121 / 1 | 0 of 121 / 10 |
| Main replay savings, s per trip | 0 | 0 | +.012926 |
| High replay savings, s per trip | +.000554 | +.000554 | −.007565 |

Main and high use 1× and 1.25× background demand at 35% retained capacity. Savings are status minus policy. The oracle saved .08559 and .47198 s/trip, respectively. Even exact clearance affected relatively few decisions in this candidate set.

## What limited the benefit?

The fixed-scale AFT shape was a real constraint on median-only improvements. On 19 main oracle switches the global KM wait dropped below the Phase 3A AFT limit. Yet even its closest estimate exceeded the detour by 106.55 s. The two population curves captured some age dependence while still assigning high persistence just before these particular reports ended. That left every late opportunity out of reach. The comparison changes both forecast shape and conditioning information, so it cannot isolate a causal effect of shape alone.

A lower Brier score describes accuracy across many forecasts. Routing depends on whether the entire conditional distribution moves expected FIFO waiting across a specific bypass cost. The point policy recovered all 155 switches but created 122 other errors in main and 607 at high demand. The KM policies made one shared high-demand error costing its driver .0213 s. Subsequent traffic changes yielded 2.768 s total savings for 5,000 drivers. There is no consistent incremental routing benefit here.

## Evidence and limits

1. [Evaluation protocol](EVALUATION_PROTOCOL.md) identifies 25 training reports ending beyond cutoff, preserves 18 already capped and censors seven at the boundary. Changing unavailable outcomes and erasing held-out labels left the as-of table identical.
2. [Survival report](EMPIRICAL_SURVIVAL_REPORT.md) covers two training populations, right censoring, unresolved mass, conditional Brier, bias, ECE, counts and reliability diagrams. Both empirical models improved route Brier. Their route calibration errors were mixed relative to V2.
3. [Routing report](ROUTING_COMPARISON.md) covers every policy, condition and switch. All 180,000 historical control trips matched. Exact full-support checks on 312 model–decision combinations agreed with optimized integration.
4. [Reproduction](REPRODUCE.md) includes provenance, input hashes, environment, 135.13 s run timing and [35 passing tests](test_results.txt). The grid contains 2,400 new replays, 240,000 trips and 30,000 fixed status states.

The ten incidents share a cached Dallas network, synthetic traffic and previously inspected schedules. Five last exactly 75 minutes. Reported termination is an imperfect proxy for reopening. Historical preprocessing and feature availability concerns remain for archived predictions. These are exploratory simulation results without independent confirmatory validation. Work stops at Stage 1.
