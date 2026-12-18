# Conditional persistence audit

**Forecast error changes direction with incident age.** From onset to minute ten, the mean forecast is 80.22% versus 99.85% observed persistence. For a report still active at minute 75, ten-minute persistence is 91.27% predicted versus 64.46% observed. A single upward adjustment would worsen that second error.

[All 504 estimates](persistence.csv) · [Reliability bins](reliability_bins.csv) · [Clipping](clipping.csv) · [Day 2 provenance](../../v2/day2/study01/scenarios/forecast_audit.json) · [Read-only inference log](data.log)

## What the pipeline returns

1. src/moe_residual_gated_with_aft.py forms the chronological train, validation, calibration and test sets. There are five shuffled folds within training for the experts. The AFT likelihood uses equal lower and upper times for exact events, and an infinite upper bound for flags at 1,440 minutes. Point losses and validation scaling use capped times. Expert models use log-scale 0.82, a separate baseline uses 0.85, and the final meta learner uses 0.72, confirmed as 0.720000029 in the committed objective.
2. The [XGBoost AFT formulation](https://xgboost.readthedocs.io/en/stable/tutorials/aft_survival_analysis.html) is log T = μ(x) + σZ. For symmetric logistic Z the raw median is exp(μ). It is neither the log margin nor the mean. Day 2 checked the exponential transformation. Phase 3A replayed the committed head on the committed meta features by test ID without fitting. Raw log margins ranged from −46.38 to 63.30. The exported time clips exp(μ) to [1, 5,000], multiplies by 0.35 and clips to [1, 1,440]. This reproduced the stored column within rounding tolerance.
3. The 0.35 is the lower edge of a validation search over 0.35–1.35 minimizing median absolute error plus 0.30 times mean absolute error. It rescales time. It is separate from σ and road capacity. Routing treats pred_aft_time as a working distribution median. Scaling shifts the log location for interior predictions and clipping collapses extremes. The fitted likelihood does not establish calibration of this postprocessed distribution.
4. The committed blend uses 9% of that AFT time and 91% of a CatBoost MAE estimate as pred_q50. Their test medians are 48.04 and 87.63 minutes for AFT and Q50 respectively. AFT is lower on 6,158 records. Spearman correlation is 0.676. Separate CatBoost quantile heads are constrained around Q50. They are not implied AFT quantiles. Archived and modified local outputs differ, so this audit uses only the Day 2 reliability file and the pinned c349906 artifacts for primary scores.
5. src/conformal_calibration.py preserves complete predictions and uses σ=0.82 for horizon probabilities. Its fallback code shares that scale. No evidence was found for estimating this scale for the final head. Legacy EBKSP combines Q50, 0.68 and an unconditional threshold. The diagnostic q50_68 uses the same input pair **with conditioning and without thresholding** to isolate the proxy. It is not an EBKSP policy replay.
6. The nominal 80% conformal interval uses exact calibration records and stored adjustment −12.18 minutes. It covers 79.13% of 7,536 exact test records, versus 83.36% for the raw interval. [Interval results](../../reliability/calibration_metrics.csv) measure marginal coverage on that subset. The survival calculation never applies the interval correction to its probabilities. No probability calibration step was found. Inferring probability calibration from the calibrated filename or coverage would be unjustified.

## Risk sets, comparators and metrics

Nine ages (0, 5, 15, 30, 60, 75, 90, 120, 180 minutes) cross seven horizons (5, 10, 15, 30, 60, 120, 240). A record must be active strictly past t. The outcome is 1 if duration exceeds t+h. A censored observation is usable only when its lower bound is strictly beyond t+h. All 41 censored test records reach 1,440, beyond the latest 420-minute endpoint. All are therefore known active on this grid. No extrapolation beyond follow-up or inverse censoring weights are needed. The 20 overlapping Day 2 V2 cells agree within 10⁻¹².

V2 uses S(t+h)/S(t), with S(x)=1/[1+(x/m)^(1/σ)]. Evaluate the raw margin at 0.72, the exported median at 0.72, 0.82 and 0.68, and the blended Q50 proxy at 0.68. The status forecast always predicts one while active. The empirical conditional baselines divide training counts above t+h by counts above t. All censoring occurs later, so these ratios equal conditional Kaplan–Meier estimates here. The two populations are the full 53,039 training rows and the last 365 days of training (12,985 rows). No evaluation label enters any forecast or parameter choice.

Brier = mean squared probability error. Bias = mean predicted minus observed persistence. Expected calibration error (ECE) is the count-weighted mean absolute gap across ten equal-width probability bins, left inclusive with 1 assigned to the last bin. ECE depends on binning and sample size. Cells reuse records, so comparisons across cells are descriptive.

| Age + horizon, min | n | Observed | V2 | ECE | V2 Brier | Status | Training | Recent training |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 + 10 | 7,577 | .9985 | .8022 | .1963 | .0999 | .0015 | .0015 | .0015 |
| 15 + 10 | 7,413 | .9539 | .8395 | .1355 | .0717 | .0461 | .0458 | .0454 |
| 30 + 10 | 6,747 | .9715 | .8681 | .1046 | .0443 | .0285 | .0292 | .0279 |
| 60 + 10 | 6,142 | .9808 | .9016 | .0792 | .0268 | .0192 | .0203 | .0199 |
| 75 + 10 | 5,810 | .6446 | .9127 | .2681 | .2988 | .3554 | .2950 | .2764 |
| 90 + 10 | 3,588 | .8933 | .9240 | .0387 | .0962 | .1067 | .0957 | .0956 |

![Reliability diagrams with bin frequencies](reliability.png)

At onset the one-minute floor contains 572 predictions. All 572 records last beyond ten minutes. Their predicted persistence is just 5.69%. They account for 67.23% of the total squared probability error in that cell. Another 554 times are at 1,440. The interior group still predicts only 85.15% against 99.84% observed. Removing the validation multiplier and both clips by evaluating the raw head at 0.72 yields Brier 0.0825 at onset plus ten minutes, versus 0.0980 for exported time at 0.72 and 0.0999 at 0.82. The raw head therefore already has a substantial problem.

Across 63 cells, status beats V2 on Brier in 22, the all-training empirical curve in 52 and recent training in 59. The Q50 proxy beats V2 in 58, but this combines two different modeling choices and cannot be treated as a validated replacement. At age 75, records ending exactly at 75 have left the risk set, while many just above 75 remain. The fitted smooth distribution cannot reproduce sharp changes in reported termination around such ages with a simple median shift. See the [routing bound](ROUTING_OPPORTUNITY_ANALYSIS.md) for the consequence in the ten-case pilot.

![Differences against persistence and empirical forecasts](brier.png)

Vector versions are available for [reliability](reliability.pdf) and [Brier differences](brier.pdf). These diagnostics concern reported event duration. They do not quantify physical reopening accuracy or expected traffic savings.
