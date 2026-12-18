# Conditional survival and calibration

**KM-Recent gave the lowest average Brier score and calibration error on the 63 test cells.** Its advantage was much smaller for calibration on the actual Dallas approaches. Neither empirical curve placed enough probability on imminent clearance to recover an oracle switch.

## Fitting and support

The [protocol](EVALUATION_PROTOCOL.md) freezes the cutoff and recent window. Only elapsed time and active status vary at forecast time. These are population curves without incident-specific features.

| Estimator | Training starts | Exact events | Prior censors | Cutoff censors | Survival at 1,440 min |
|---|---:|---:|---:|---:|---:|
| [KM-Global](KM-Global.csv) | 53,039 | 52,826 | 206 | 7 | 0.003886 |
| [KM-Recent](KM-Recent.csv) | 12,985 | 12,794 | 184 | 7 | 0.014194 |

Recent starts run from the inclusive lower bound 2020-07-17 14:59 through the final training start on 2021-07-17 at 14:59. The window follows Phase 3A. Both curves use a product limit. At each observed time u, n is the number at risk immediately before removal and d is the event count. Multiply survival by (1 − d/n), then remove all events and censors at u. The implementation sums log1p(−d/n) and handles a final complete failure explicitly via log zero. Survival is right-continuous, so an event at t has already left the active risk set.

* While active, persistence is S(t+h)/S(t). The conditional mass of remaining duration u−t for u greater than t is S(u−) d(u) / [n(u) S(t)]. The discrete sum retains unresolved mass S(last)/S(t) as a separate infinite-clearance atom. This is a conservative queue convention for unknown clearance. It does not imply those reports never terminate.
* Reject invalid times, empty risk sets and probability queries past follow-up with unresolved mass. If survival reaches zero, later unconditional probabilities are zero. When status is cleared the observed recovery state takes over.
* The AFT adapter implements the same probability and conditional quadrature interface. Day 2 V2 continues to use its original 32 log-logistic midpoints. KM uses every relevant event mass without random draws. See [queue integration](ROUTING_COMPARISON.md) for the treatment of later mass.

## Test scores

[315 conditional estimates](persistence.csv) · [Cell means and comparisons](prediction_means.csv) · [Reliability bins](reliability_bins.csv) · [Pooled bins](pooled_bins.csv)

| Method | Mean Brier | Mean ECE | Mean bias | Lower Brier than V2 | Lower ECE than V2 |
|---|---:|---:|---:|---:|---:|
| Status | .35870 | .35870 | +.35870 | 22 | 22 |
| Point | .42152 | .42152 | −.32095 | 4 | 12 |
| V2 | .18068 | .16954 | +.03444 | — | — |
| KM-Global | .15712 | .13094 | +.04994 | 52 | 45 |
| KM-Recent | .13868 | .07777 | +.06962 | 59 | 59 |

Each age–horizon cell has equal weight. Lower is better for Brier and ECE. Positive bias indicates excess persistence. Signed errors can cancel across bins or cells. At a single age and horizon, KM gives one probability to all active reports, so cell ECE equals absolute bias. The point-policy diagnostic predicts one only if the stored AFT median is strictly later than arrival. Dynamic and EBKSP produce route rankings rather than comparable conditional forecasts. Oracle knowledge would make the prediction exercise trivial.

At onset plus ten minutes, 7,566 of 7,577 reports persisted (99.85%). V2 gave 80.22%, KM-Global 99.99% and KM-Recent 99.95%. At age 75 plus ten, only 3,745 of 5,810 persisted (64.46%). V2 gave 91.27%, KM-Global 90.13% and KM-Recent 86.21%. The recent curve still overestimated by 21.75 percentage points. At age 75, reports ending exactly at 75 have already left the risk set. The [earlier audit](../diagnostics/DURATION_LABEL_AUDIT.md) found marked temporal changes in the concentration around this age. A reporting convention is plausible but unverified.

![Persistence by age and reliability diagrams](calibration.png)

The first panel spaces the evaluated ages equally. The middle panel pools repeated test records across all cells for display. The right panel uses the main active departures and zooms the axes. The dashed line shows perfect calibration. Larger markers indicate more observations within each model. Cell scores above are computed before pooling. [Vector figure](calibration.pdf)

## Active approaches on fixed status histories

[All settings](route_persistence.csv) · [Route reliability bins](route_reliability_bins.csv)

Each row uses the original exposed path horizon at all 3,438 active departures, including those ultimately diverted. Main observed persistence was 89.79% and high demand was 90.23%. Horizons vary with traffic. These repeated departures come from only ten incidents.

| Forecast | Main predicted | Main Brier | Main ECE | High predicted | High Brier | High ECE |
|---|---:|---:|---:|---:|---:|---:|
| Status | 100% | .10209 | .10209 | 100% | .09773 | .09773 |
| Point | 63.47% | .28069 | .28069 | 63.67% | .28243 | .28243 |
| V2 | 90.94% | .09531 | .06365 | 91.17% | .09180 | .05865 |
| KM-Global | 92.28% | .09144 | .06912 | 92.47% | .08795 | .06536 |
| KM-Recent | 96.08% | .08620 | .06285 | 96.17% | .08273 | .05942 |

Both empirical forecasts improved route Brier relative to V2. KM-Global had worse route ECE in both settings. KM-Recent improved ECE slightly in main and worsened it slightly at high demand. For example, its main 0.8–0.9 bin had 329 observations, 87.36% predicted and 50.15% observed. Aggregate probability accuracy and the loss from a particular queue decision weight different errors. [Fixed decisions and fleet outcomes](ROUTING_COMPARISON.md) show the consequence. These comparisons reuse inspected scenarios and overlapping risk sets. No independent validation is claimed.
