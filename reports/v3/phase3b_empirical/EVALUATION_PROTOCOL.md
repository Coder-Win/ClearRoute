# Phase 3B Stage 1 evaluation protocol

This is exploratory reuse of inspected Dallas cases and held-out forecasts. The design follows the Phase 3A diagnostics. No selection, tuning or confirmatory inference on these outcomes.

## Information boundary

* Keep the existing fused chronological split. Use the first validation start, 2021-07-17 15:14:00 in the stored clock, as the exclusive training cutoff. Only train starts before this point enter either estimator. Recent means starts at or after the last eligible training start minus 365 days, inclusive, as in Phase 3A. Freeze both curves through validation, calibration and test.
* Read only ID, split, start, follow-up and censor flag for training. Observe the shorter of recorded follow-up and time to cutoff. Count an event only for an uncensored finish strictly before cutoff. Preserve earlier right censoring, including the 1,440-minute cap. Model instantaneous observation of starts and ends. Audit raw ends separately from fitting. Use no description, location, predictions or other features in either KM curve.
* This protects estimation conditional on membership in the supplied cohort. It cannot undo historic eligibility, matching, deduplication or missing raw rows. The structural and fused splits differ. The fused upstream transforms used full-cohort frequencies, imputation, factorization and text scaling before splitting. Final descriptions, severity, weather and nearby statuses may have been updated or unavailable at dispatch. Shuffled expert folds and repeated validation use also complicate time-based interpretation. These concerns remain for the archived AFT comparator. Future covariate exposure does not establish direct target leakage. See the [label audit](../diagnostics/DURATION_LABEL_AUDIT.md).
* Reported event termination is a proxy for restoration. The timestamp convention, notification delay and lane availability cannot be independently verified. Retain all repeated and heaped values.

## Forecast evaluation

Use the complete Day 2 reliability test cohort. Cross ages 0, 5, 15, 30, 60, 75, 90, 120, 180 with horizons 5, 10, 15, 30, 60, 120, 240 minutes. Require known survival strictly past age. Target survival strictly past age plus horizon. Censored subjects contribute known positives only if follow-up extends strictly past that endpoint. Flag and stop on unknown outcomes on this grid rather than estimating a complete-case score under informative loss. Compare status, point, V2 and both KM forecasts. Report conditional mean squared error (Brier), observed and predicted fractions, signed bias and count-weighted absolute calibration error (ECE) in ten equal bins, left inclusive with 1 in the final bin. Cell averages weight cells equally and reuse subjects. Also evaluate active original-route approaches on fixed status histories, separately by traffic setting. A selected oracle switch is not a calibration sample.

## Routing evaluation

Begin with all 50 main pairs, then complete the frozen six-condition queue grid including that same main cell once. Use all ten IDs and seeds 42–46, 100 original departures each. Ambient multipliers are 1, 0.75 and 1.25 with 35% and 65% retained capacity. Use the original paths, graph-derived edge states, FIFO equations, immediate restoration, status observations, AFT median, scale 0.82 and 32 midpoint draws for V2. Compare status, point, V2, KM-Global, KM-Recent, greedy clearance oracle, dynamic normal time and adapted EBKSP. Only the oracle receives future clearance for decisions. Do not pool conditions or count the main experiment twice.

On status histories freeze other assignments, including later entrants arriving earlier for retrospective costs. Count exact route matches to oracle switches and new deviations where status agreed with the oracle. Separate changes beneficial, harmful or neutral at 1e-7 seconds. Compare switch identities to Phase 3A. Separately reset all traffic and pending arrivals for each policy and compare complete replays with status by identical vehicle keys. Positive savings mean status minus policy. Report all conditions and incidents, including ties and losses. Use the original free-flow reference for routed-fleet delay. The clearance oracle is greedy, with no foresight about later assignments.

## Cutoff reconciliation

[Split audit](splits.csv) · [All 25 training IDs crossing validation](cutoff_audit.csv) · [As-of training rows](training_followup.csv.gz) · [Perturbation check](prediction_checks.txt)

| Split | Starts | First start | Last start | Raw ends at or beyond next split | Capped outcomes unavailable |
|---|---:|---|---|---:|---:|
| Train | 53,039 | 2016-02-08 00:37:08 | 2021-07-17 14:59:00 | 25 | 7 |
| Validation | 7,577 | 2021-07-17 15:14:00 | 2022-01-09 04:27:19 | 8 | 0 |
| Calibration | 7,577 | 2022-01-09 08:19:00 | 2022-07-10 21:07:56 | 4 | 1 |
| Test | 7,577 | 2022-07-10 22:54:00 | 2023-03-31 20:44:11 | — | — |

The cohort used the fused split throughout. At the validation boundary 18 ongoing reports already had 1,440 minutes of follow-up and retain their original censoring. The other seven were still active with follow-up of 15 to 261.33 minutes. All seven became administrative censors. They are A-5999313, A-5605414, A-5611075, A-6209105, A-6090828, A-5786897 and A-5531344. Neither estimator uses validation or calibration outcomes. The calibration record overlapping test therefore cannot influence these curves.

The separate audit deleted nontraining labels in memory and replaced every ongoing training outcome with the censoring cap. The resulting training table matched the original as-of table exactly. Both fitted tables reconstructed exactly from that export. Test membership matches the original reliability file by unique ID. All 41 censored test subjects were known active through all 63 endpoints. No labels were imputed, excluded for censoring or reweighted. Conditioning on a report still active at an age changes the denominator by design. An earlier censor on another dataset triggers a scoring error pending an appropriate censoring model.

Administrative censoring assumes the remaining follow-up mechanism is sufficiently independent of duration within the fitted population. Temporal changes in reporting may weaken this assumption. No policy has access to future revisions or a causal correction for this selection.
