# ClearRoute · Independent technical review of Phase 3B Stage 1

18 December 2026 · Exploratory Dallas queue experiment · research/clearroute-v2 at c349906648c04d6606fd0ffbe10cc3ad2f4e9807 plus the uncommitted sprint sources

**The two empirical curves improved prediction on the test cohort, but neither recovered any of the 155 useful oracle choices.** Both policies matched status-only on every main trip. Under higher demand, one additional mistake triggered changes in later traffic that saved 2.768 seconds across 5,000 trips. These results provide little support for an operational advantage over observable status.

Start with the [evaluation protocol](reports/v3/phase3b_empirical/EVALUATION_PROTOCOL.md). In the extracted ZIP, [review instructions](review/README.md) cover verification without the full feature tables. The separate [full-checkout commands](reports/v3/phase3b_empirical/REPRODUCE.md) require the original inputs. The package includes checks for independent inspection. It makes no claim of external peer review or confirmatory validation.

## Package checks

In an isolated copy, [all 35 tests passed](review/isolated_tests.txt) without skips. The [full grid replay](review/grid.txt) matched 240,000 trips and 30,000 fixed states across six conditions using the unchanged simulator. A [separate calculation](review/evidence.txt) rebuilt the curves and matched 315 prediction rows and 155 oracle switch identities without importing project code. These links point to files inside the ZIP. The original training and prediction Parquets were projected to the necessary fields under review/ and excluded in full.

## What changed

* [Survival and preparation](src/phase3b_survival.py) restricts estimation to fused training starts before the first validation start, 2021-07-17 15:14:00. Follow-up ends at the earlier of recorded follow-up and this boundary. Events at the boundary are unavailable. The recent window starts 365 days before the final eligible start, on 2020-07-17 at 14:59. No incident attributes or test labels enter either curve.
* [Cutoff audit](reports/v3/phase3b_empirical/cutoff_audit.csv) identified 25 ongoing reports. Eighteen already had censored follow-up through 1,440 minutes. The remaining seven were administratively censored. The original audit masked unavailable outcomes and erased held-out labels without changing the as-of table.
* The common interface evaluates survival, conditional persistence and weighted clearance times. KM gives each future failure its product-limit mass divided by survival at departure. Unresolved tail mass remains persistent for queue scoring. Unsupported probability horizons and exhausted conditioning sets raise errors. All 41 censored test observations were known active past the latest evaluation endpoint of 420 minutes.
* [Day 2 simulator](src/day2_sim.py) gained optional queue scorers for new methods. Existing equations, baselines and default policy list remain unchanged. KM integrates the existing FIFO wait under every relevant clearance time, including the effect of recovery during waiting. Later mass is combined once it cannot affect service of vehicles ahead. [Full enumeration](reports/v3/phase3b_empirical/integration_checks.txt) agreed within 5.6 × 10⁻¹² s on 312 model–state comparisons.
* [Runner](src/phase3b_run.py), [prediction evaluation](src/phase3b_prediction.py), [routing analysis](src/phase3b_analysis.py), [verification](src/phase3b_verify.py) and [plotting](src/phase3b_plots.py) produce the evidence. Ten new tests supplement 25 existing cases. [All 35 passed](reports/v3/phase3b_empirical/test_results.txt). No ML model was retrained.

| Population | Starts | Events | Prior censors | Cutoff censors | Unresolved at 1,440 min |
|---|---:|---:|---:|---:|---:|
| [Global](reports/v3/phase3b_empirical/KM-Global.csv) | 53,039 | 52,826 | 206 | 7 | 0.3886% |
| [Recent](reports/v3/phase3b_empirical/KM-Recent.csv) | 12,985 | 12,794 | 184 | 7 | 1.4194% |

## Prediction quality

Each of 63 age–horizon combinations receives equal weight. Brier is the mean squared error for persistence. ECE is the count-weighted absolute forecast gap in ten equal probability bins. Lower is better for both. Route Brier uses the original exposed approach at all 3,438 active departures on each status history.

| Predictor | Test Brier | Test ECE | Lower Brier than V2 | Main route Brier | High route Brier |
|---|---:|---:|---:|---:|---:|
| Status | .35869 | .35869 | 22/63 | .10209 | .09773 |
| Point | .42152 | .42152 | 4/63 | .28069 | .28243 |
| AFT V2 | .18068 | .16954 | — | .09531 | .09180 |
| KM-Global | .15712 | .13094 | 52/63 | .09144 | .08795 |
| KM-Recent | .13868 | .07777 | 59/63 | .08620 | .08273 |

The archived median supplies the binary point diagnostic. Dynamic and adapted EBKSP lack comparable conditional survival outputs. Oracle uses known clearance. No forecast scores are assigned to those routing references.

On main approaches V2, global and recent ECE were .06365, .06912 and .06285. Under high demand they were .05865, .06536 and .05942. Both KMs improved Brier, but route calibration gains were inconsistent. At age 75 plus ten minutes, observed persistence was 64.46% among 5,810 active test reports. V2 predicted 91.27%, global 90.13% and recent 86.21%.

[Cell scores and counts](reports/v3/phase3b_empirical/persistence.csv) · [Reliability plots](reports/v3/phase3b_empirical/calibration.png) · [Route calibration](reports/v3/phase3b_empirical/route_persistence.csv)

## Independent policy histories

The grid has ten incidents, five departure seeds, six demand and capacity settings and eight policies. Each run starts from the same exogenous inputs with fresh mutable state and 100 departures. Main ran first and counts once. The study recorded 2,400 replays and 240,000 trips. All 180,000 overlapping Day 2 control trips matched. Main and high mean 1× and 1.25× demand at 35% retained service. Positive savings equal status travel time minus policy travel time.

| Policy | Main trip s | Main saved s/trip | High trip s | High saved s/trip |
|---|---:|---:|---:|---:|
| Status-only | 551.297462 | 0 | 567.670356 | 0 |
| Point | 552.892140 | −1.594677 | 586.765684 | −19.095328 |
| V2 | 551.284536 | +.012926 | 567.677921 | −.007565 |
| KM-Global | 551.297462 | 0 | 567.669802 | +.000554 |
| KM-Recent | 551.297462 | 0 | 567.669802 | +.000554 |
| Greedy clearance oracle | 551.211873 | +.085589 | 567.198374 | +.471982 |
| Dynamic normal time | 702.060253 | −150.762791 | 838.239446 | −270.569090 |
| Adapted EBKSP | 560.741553 | −9.444091 | 576.761576 | −9.091220 |

In the other four settings, status, point, V2, both KMs and oracle tied. Both KM variants chose identical routes throughout. See [all 48 comparisons](reports/v3/phase3b_empirical/by_condition.csv) for delay, direct waiting, regret, diversions, peak queue, recovery and runtime. [All-policy plot](reports/v3/phase3b_empirical/routing_comparison.png).

## Which decisions changed?

These counts use the same status-only states with all other assignments fixed. A recovery matches the greedy oracle when it switched. A new error disagrees where oracle and status agreed. Benefit and harm use retrospective candidate travel time with a 10⁻⁷ s tolerance. When the oracle switches, a third route can be harmful without qualifying as a new error. The last column counts route differences across independently evolving replays. Each cell shows main / high.

| Policy | Recovered out of 34 / 121 | New errors | Beneficial | Harmful | Replay differences |
|---|---:|---:|---:|---:|---:|
| Status | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Point | 34 / 121 | 122 / 607 | 34 / 121 | 122 / 607 | 208 / 805 |
| V2 | 0 / 0 | 12 / 10 | 0 / 0 | 12 / 10 | 145 / 170 |
| KM-Global | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 1 | 0 / 4 |
| KM-Recent | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 1 | 0 / 4 |
| Oracle | 34 / 121 | 0 / 0 | 34 / 121 | 0 / 0 | 80 / 241 |
| Dynamic | 34 / 121 | 783 / 2,361 | 34 / 121 | 783 / 2,361 | 794 / 2,240 |
| Adapted EBKSP | 0 / 39 | 3,103 / 2,813 | 0 / 39 | 3,121 / 2,870 | 3,201 / 2,990 |

Oracle switches offered 1,587.29 s and 8,115.87 s of fixed individual gains. Oracle fleet savings were 427.95 s and 2,359.91 s. Point recovered every opportunity but lost 7,973.39 s and 95,476.64 s across the corresponding fleets. Main V2 switches cost drivers 47.17 s on fixed states even though the replay saved 64.63 s.

Both KM methods made the same [additional mistake](reports/v3/phase3b_empirical/km_new_errors.csv) on A-4552245, seed 46, vehicle 33. Under high demand its 1.34241 s actual wait exceeded a 1.32115 s detour. The driver lost .02127 s. Three later assignments also changed. Together the four changed-route trips lost 14.759 s while remaining drivers saved 17.527 s through changed loads. The other 49 high-demand pairs tied.

## Incident and seed breakdown

Each incident row averages five seeds and 500 trips per condition. Values are seconds saved per trip. Both KMs saved zero on every main incident. All main V2 and oracle gains came from A-4842117 at .129263 and .855892 s/trip respectively. Main oracle switches numbered 34 there and zero elsewhere.

| Incident | High oracle switches | High oracle | High V2 | High each KM |
|---|---:|---:|---:|---:|
| A-3916434 | 0 | 0 | 0 | 0 |
| A-4299372 | 0 | 0 | 0 | 0 |
| A-4552245 | 0 | 0 | +.005535 | +.005535 |
| A-4841366 | 17 | +.494060 | +.214359 | 0 |
| A-4842117 | 0 | 0 | 0 | 0 |
| A-4864415 | 33 | +1.966361 | 0 | 0 |
| A-5048887 | 0 | 0 | 0 | 0 |
| A-5244714 | 36 | +1.556049 | −.036100 | 0 |
| A-535996 | 35 | +.703346 | −.259446 | 0 |
| A-5448929 | 0 | 0 | 0 | 0 |

Each seed averages ten incidents and 1,000 trips per condition. The main KM effect is zero for every seed.

| Seed | Oracle switches main / high | Main V2 | Main oracle | High V2 | High oracle | High each KM |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 6 / 21 | 0 | +.085985 | −.093143 | +.474885 | 0 |
| 43 | 9 / 28 | +.035200 | +.081087 | −.101700 | +.606208 | 0 |
| 44 | 6 / 20 | +.002200 | +.093981 | +.108918 | +.358528 | 0 |
| 45 | 8 / 27 | +.004291 | +.099502 | +.045331 | +.487651 | 0 |
| 46 | 5 / 25 | +.022941 | +.067391 | +.002768 | +.432637 | +.002768 |

[All incidents](reports/v3/phase3b_empirical/by_incident.csv) · [All incident–seed pairs](reports/v3/phase3b_empirical/by_pair.csv) · [All seed summaries in the ZIP](review/by_seed.csv)

## Interpretation and limitations

The AFT shape constrained median-only improvements. Global and recent KM waits fell below the Phase 3A fixed-scale AFT floor on 19 and 14 main switches, respectively. Yet their closest waits remained 106.55 s and 111.77 s above the detour. Under high demand the minimum gaps were 119.20 s and 142.22 s. The alternative shape was insufficient to change those rankings. Moving from incident-specific AFT to age-only KM also changes the information used. This experiment cannot isolate a causal effect of shape. [Matched switch evidence](reports/v3/phase3b_empirical/oracle_switches.csv).

Only 416 main states offered a cost threshold clearance could cross. The greedy oracle lacks future assignment knowledge. Traffic demand, queue service, instantaneous observations and unlimited storage are assumptions. Ten previously inspected Dallas incidents and repeated schedules supply limited independent variation. Five reports lasted exactly 75 minutes. Reported end time may differ from physical reopening. Earlier feature transforms used full-cohort information, and report revisions remain unverified. Cutoff protection covers KM fitting within the available cohort. It cannot repair upstream selection or establish prospective validity. The 63 risk sets overlap.

## Recommendations for Stage 2, pending authorization

1. Verify dispatch-time feature availability and the relationship between reported termination and measured reopening. Establish a separate chronological evaluation population before inspecting gains. Fit all preprocessing within eligible history.
2. Define a minimum operational effect and predeclare the primary status comparison, decision error costs and incident-level uncertainty analysis. Require complete reporting across incidents, including ties and adverse cases.
3. On development data, check whether enough decisions have competitive bypasses and imminent clearance. Compare any proposed conditional forecast against both KM curves and the AFT benchmark on expected wait, threshold crossings, new mistakes and fully replayed fleet outcomes. Reserve untouched cases for confirmation.
4. Validate demand, service, observation lag and recovery assumptions against observations before making deployment claims. If attainable gains remain negligible, retain the null finding.

Stage 2 has not started.
