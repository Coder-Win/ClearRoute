# What was clearance information worth?

**In the main queue experiment, knowing future clearance saved an average of 0.0856 seconds per trip.** The greedy oracle improved five incident–seed pairs, all on one road, and tied on the other 45. The forecast saved 0.0129 seconds on average through subsequent traffic changes. Every direct forecast switch on the V2 replay made the switching driver worse off.

[Per-pair results](value_by_pair.csv) · [By condition](value_by_condition.csv) · [By incident](value_by_incident.csv) · [All traffic states](direct_by_state.csv) · [Figure PDF](paired_value.pdf)

## Calculation and interpretation

For ordered comparison A → B, savings = cost(A) − cost(B). Percentage improvement = 100 × savings / cost(A). A positive sign favors B. Cost is either mean travel seconds or total routed-fleet delay seconds, summed over 100 assigned vehicles relative to the same free-flow original path. Background vehicles are excluded from this delay total. Absolute delay savings equal 100 times the mean trip savings. Percentages differ because the denominators differ. Group percentages use the ratio of aggregate sums. Missing percentages would indicate zero denominators.

The 518 condition, incident and seed combinations include the two nine-pair pilots, 50 preliminary BPR pairs, 300 queue grid pairs and 150 sensitivity pairs. The pilots repeat cases in the expansions. They are shown separately. The 1,554 comparison rows cover the three ordered contrasts in every case. The greedy oracle chooses the best available route with known clearance at each departure. It cannot anticipate later assignments. Its value is empirical and may be negative.

For each saved method trajectory, the diagnostic reconstructed traffic, pending arrivals and observable queue at each departure. It rescored both methods on **the same state**. A change is a different route index. The direct gain is the difference in realized candidate costs, holding the other assignments fixed, including later travelers who arrive earlier. Changes above 0.0000001 s are beneficial, below −0.0000001 s harmful, and otherwise neutral. A separate count records savings of at least one second for transparency. These local gains cannot be added to estimate a replay's fleet saving. Replay changes count different route indices between two independently evolving histories.

In value_by_pair.csv, the state prefix names the history used. The first and second columns of the grouped files refer to the respective histories in the ordered contrast. Empty state columns in the pair file denote the third method. direct_by_state.csv gives the same comparisons on every one of the seven histories. Decision counts in the table below use the first method's history. This avoids attributing propagated load changes to direct forecast effects.

## Expanded comparisons

Each row summarizes 50 pairs. Main means 1× ambient traffic and 35% retained capacity. High means 1.25× and 35% retained. Delay is seconds per 100 trips.

| Setting | A → B | Trip s | Trip % | Delay s | Delay % | Beneficial / harmful / neutral | Replay changes |
|---|---|---:|---:|---:|---:|---:|---:|
| Main | Status → oracle | +0.0856 | +0.0155 | +8.56 | +0.0935 | 34 / 0 / 0 | 80 |
| Main | Status → V2 | +0.0129 | +0.0023 | +1.29 | +0.0141 | 0 / 12 / 0 | 145 |
| Main | V2 → oracle | +0.0727 | +0.0132 | +7.27 | +0.0794 | 38 / 0 / 0 | 198 |
| High | Status → oracle | +0.4720 | +0.0831 | +47.20 | +0.4374 | 121 / 0 / 0 | 241 |
| High | Status → V2 | −0.0076 | −0.0013 | −0.76 | −0.0070 | 0 / 10 / 0 | 170 |
| High | V2 → oracle | +0.4795 | +0.0845 | +47.95 | +0.4444 | 130 / 0 / 0 | 401 |
| BPR | Status → oracle | −0.1175 | −0.0214 | −11.75 | −0.1309 | 55 / 0 / 0 | 240 |
| BPR | Status → V2 | −0.1897 | −0.0345 | −18.97 | −0.2115 | 8 / 68 / 0 | 467 |
| BPR | V2 → oracle | +0.0723 | +0.0132 | +7.23 | +0.0804 | 135 / 0 / 0 | 637 |

**Why 12, four and 145 are all correct.** Evaluating V2 on the 5,000 status-only states produces 12 switches and 47.17 seconds of direct loss. On V2's own 5,000 states the status rule would undo four switches for a 12.61-second direct gain, reproducing the independent review. The two histories differ on 145 route indices. Their total fleet difference favors V2 by 64.63 seconds across 50 runs. Changes in subsequent loads can outweigh the first drivers' losses. Likewise, the 34 oracle switches on status states give 1,587.29 seconds of local gain, while the actual oracle replays save only 427.95 seconds across 50 runs. In BPR, even 55 individually favorable switches accompany a fleet loss. No policy here optimizes the fleet objective.

![Paired values by incident and demand](paired_value.png)

## Where an opportunity was repeatable

A useful descriptive screen is positive mean travel savings from knowing D in all five seeds, with a directly beneficial alternative. This is a repeatability screen, with no claim of statistical significance or a minimum operationally worthwhile effect. The table reports every qualifying incident in the queue grid.

| Demand | Incident | Oracle s/trip saved | Fleet delay reduction | Direct changes on status states |
|---|---|---:|---:|---:|
| 1× | A-4842117 | 0.856 | 0.653% | 34 |
| 1.25× | A-4841366 | 0.494 | 0.480% | 17 |
| 1.25× | A-4864415 | 1.966 | 1.403% | 33 |
| 1.25× | A-5244714 | 1.556 | 1.140% | 36 |
| 1.25× | A-535996 | 0.703 | 0.556% | 35 |

Only A-4864415 and A-5244714 exceeded one second per trip averaged across seeds. At 0.75× demand or 65% retained capacity, all three methods tied across the full grid. At main demand a ten-minute capacity restoration step reduced oracle savings to 0.0386 s/trip. The main result depends entirely on A-4842117. Seed variation measures demand timing within these cases. There are only ten incidents from a single network.
