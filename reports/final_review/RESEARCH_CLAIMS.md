# Claims register for the FYP presentation

**Research question** — When a disruption is already observable, how much does forecasting its remaining duration add to routing decisions?

| Supported statement | Scope and evidence | Avoid saying |
|---|---|---|
| The blended Q50 had 27.56% lower MedAE than Weibull on 7,536 exact test reports. | [Duration results](FINAL_PERFORMANCE_REPORT.md). Archived chronological split with known preprocessing exposure. | The routing AFT estimate improved MedAE by 27.56%, or the reliability gate improved the same test by 35.19%. |
| Reliability groups separated observed risk. Global CQR achieved 79.13% coverage for an 80% target. | [Selective results](../reliability/selective_status_metrics.csv) and [interval results](../reliability/calibration_metrics.csv). Width-only selection had lower errors at equal retention. | The gate guarantees safety, every interval has 80% probability, or abstention improved routing. |
| KM-Recent reduced mean conditional Brier by 23.24% relative to V2. | [63 cells](../v3/phase3b_empirical/prediction_means.csv), equally weighted. Repeated reports and training-only empirical curves. | The improvement applies to all horizons or implies a 23% reduction in delay. |
| In the main simulation V2 saved 0.01293 seconds per trip versus observable status. | [Matched conditions](ROUTING_COMPARISON.csv) and [incidents](INCIDENT_VARIATION.csv). One incident drove the gain. Higher demand reversed it. | Forecast routing consistently beat status, or the simulated gain generalizes to real commuters. |
| On fixed status histories 2,585 of 20,628 active decisions were sensitive and 155 changed under the oracle. | [Opportunity analysis](../v3/diagnostics/ROUTING_OPPORTUNITY_ANALYSIS.md). Neither KM variant recovered those switches. Feedback can change other vehicles' outcomes. | The oracle is a fleet optimum, or all sensitive states benefit from prediction. |
| Screening preserved all observed route choices and reduced forecast decision time on both hosts. | [Paired benchmark](COMPUTATIONAL_BENCHMARK.md). Status slowed down. The screen is offline. | Travel time fell by 87%, the application runs 87% faster, or equivalence holds on arbitrary roads. |

## Boundaries to state aloud

The Dallas study uses ten previously inspected cases, one cached network, synthetic demand, immediate observations, simplified queue service and a proxy for reopening. Five cases last exactly 75 minutes. Heaping is observed, its cause is unknown. Seeds repeat cases. Trips share traffic states. Treat the results as descriptive. The [label audit](../v3/diagnostics/DURATION_LABEL_AUDIT.md) and [methodology audit](../../FINAL_METHODOLOGY_AUDIT.md) preclude a fully leakage-free, prospective or causal claim.

**Suggested closing line** — We found that better estimates of incident persistence seldom changed the route worth taking in these simulations. Identifying decisions that were already settled reduced the computation needed to reproduce them.
