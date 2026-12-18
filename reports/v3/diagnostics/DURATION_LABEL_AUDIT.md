# Event duration, sample selection and feature timing

**The available endpoint is a reported event termination time.** It cannot establish the instant a lane reopened or a residual queue disappeared. Phase 0 subtracts Start_Time from End_Time and calls the result reported event duration. A published [US-Accidents field description, Table 1](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0316289) associates End_Time with the end of the reported traffic impact. The [original dataset paper](https://arxiv.org/abs/1906.05409) describes traffic-provider records. No independent lane reopening, measured discharge, notification history or final queue timestamp accompanies these records. Restoring modeled capacity at D could conflate clearance and recovery.

[Input inventory](input_inventory.csv) · [Timestamp distributions](durations.csv) · [Exact frequencies](repeated_times.csv) · [Year patterns](duration_year.csv) · [Minute bins](minute_histogram.csv) · [PDF](duration_heaping.pdf)

## What was available

The inventory reads all rows of the four processed Parquets, six prediction CSVs, five reliability Parquets and local meta-feature table. It records checksums, missingness, ID coverage and comparable prediction differences. The Iowa score table has no linked US duration. The 300-row annotation outputs and earlier prediction files cover different subsets and cannot be pooled with the current test records. The 85,000 semantic IDs and 75,770 embedding IDs include all fused IDs. Joining by unique ID confirms identical structural and fused timestamps and duration labels. The 7,577 reliability test IDs exactly match fused test membership. The gate output agrees on the stored AFT time.

The original sampled raw CSV is absent. Historical [Phase 0 counts](../../phase0/phase0_audit_summary.json) describe 500,000 initial rows, and the [earlier valid-duration summary](../../phase0/us_duration_summary.csv) lists 451,837. The current structural table contains 449,669. The 2,168-row difference cannot be attributed entirely to duplicates without the upstream records. The code requires IDs, both timestamps and coordinates, rejects invalid durations and enforces at least one minute. It deduplicates by start minute and both coordinates rounded to four decimals. The source comment also mentions description length, which is absent from the actual key. No evidence establishes a ten- or fifteen-minute hard cutoff. Only seven test records are below ten minutes. Phase 3A applied no outcome filter.

## Verified duration behavior

All statistics below use uncapped timestamp differences in minutes. Within ±1 minute includes exact values. The subset of ten is the entire selected experiment population, not a random sample.

| Population | n | Min | Median | p95 | Max | Exactly 75 | Within ±1 | Censored |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Structural | 449,669 | 2.5 | 62.20 | 360 | 2,236,405.75 | 3,142 (0.70%) | 18,671 | 1,786 |
| Fused | 75,770 | 5.5 | 75.08 | 360 | 790,283.70 | 432 (0.57%) | 2,876 | 307 |
| Fused training | 53,039 | 6 | 60 | 360 | 790,283.70 | 143 (0.27%) | 1,363 | 206 |
| Fused test | 7,577 | 5.5 | 83.92 | 369.89 | 10,337.83 | 155 (2.05%) | 820 | 41 |
| Routed | 10 | 44.55 | 75 | 122.54 | 130.50 | 5 (50%) | 6 | 0 |

Both raw_duration_mins and duration equal the timestamp difference clipped to [1, 1,440] throughout the structural and fused data, within 10⁻⁶ minutes. Despite its name, raw_duration_mins has already lost the upper tail. The current governance code explicitly clips duration. The step that also capped the stored raw field is unconfirmed. The structural mean falls from 399.94 to 110.90 minutes when capped. All 449,669 flags match timestamp duration ≥1,440. Five structural rows equal the boundary and 1,781 exceed it. In the test set 40 exceed it and A-4546051 equals it. Hence **41 censored and 7,536 exact**, correcting the earlier 40 count that measured timestamp differences only. The synthetic cutoff treats known reported timestamps as lower bounds for modeling. It is distinct from real loss to follow-up.

![Duration histograms by training and test split](duration_heaping.png)

Every structural timestamp difference is an integer number of seconds. Exactly 78,758 are whole minutes, 58,417 multiples of five minutes and 54,424 multiples of fifteen. The structural mode is 360 minutes (23,768 rows), followed by 30 (7,363), 45 (4,504) and 60 (3,665). In test the most frequent value is 75 minutes plus **one second** (171), followed by exactly 75 (155), 359 minutes 59 seconds (139), and 78 minutes plus one second (108). Treating all nearby values as exactly 75 would change the finding.

**Hypothesis.** Clustering around clock intervals and temporal shifts are consistent with administrative estimates, provider defaults, updates or rounding. Exact 360-minute structural reports fell from 10,570 in 2017 to five in 2019. Near-75 test incidence is 10.82% versus 2.57% in training. Historical [source summaries](../../phase0/us_duration_by_source.csv) show medians of 111.67, 44.63 and 45 minutes. Provider identity was removed before the current structural table, so the data cannot prove a particular default, timer or provider caused the peaks. The five exact Dallas durations all contribute the same clearance time under shared seeds. They should be retained and flagged for sensitivity, with no automatic deletion or relabeling.

## Duplicate and overlap checks

[Duplicates](duplicates.csv) · [Split times](split_dates.csv) · [Boundary audit](split_boundaries.csv) · [Geographic overlap](train_test_overlap.csv)

- No duplicate IDs, exact start-location duplicates or repeated governance keys remain in either structural or fused records. A broader screen checks every pair up to ten minutes apart and within 100 m by great-circle distance. It flags 1,573 structural pairs and 359 fused pairs. Respectively 710 and 286 share the same nonempty lowercased, trimmed description. No flagged pair crosses a split. Common templates, multiple reports and distinct events remain possible.
- The fused split uses sorted start times and 70/10/10/10 proportions. Its split differs from the structural assignment on 532 common IDs because the aligned table is re-split. Fused training ends 17 July 2021, validation starts 15 minutes later, and test starts 10 July 2022. There are no common train/test IDs or overlapping start ranges. No fused training end reaches test. Eight structural training events have uncapped end timestamps reaching the structural test period.
- Ordered starts do not ensure outcome availability. Seven capped training outcomes extend into validation and one capped calibration outcome extends into test in the fused set. Check label maturation before chronological evaluation. This observation alone does not prove use of future test labels.
- Of 7,577 fused test sites, 234 coincide with training coordinates, 1,645 are within 100 m and 4,816 within 1 km. Median nearest distance is 529 m. All test states and 6,898 state–city pairs counted by test row occur in training. A total of 1,569 test descriptions recur verbatim. Time separation leaves substantial geographic overlap.

## What was knowable at report time?

[Preprocessing checks](feature_provenance.csv) · [Archived AFT tree split counts](archived_aft_features.csv)

**Verified use of future cohort information.** In src/phase1_stage3_alignment_and_fusion.py the categorical frequencies, factorization, imputation and text-length scaling precede the chronological split. All 75,770 encoded rows for each of City, County, State, Street and Weather_Condition match whole-table frequencies. Fitting frequencies on training alone changes between 51,937 and 53,039 training rows per field. The maximum description length is 270 characters in training and 493 in calibration. All stored normalized lengths agree with whole-table scaling. The archived AFT trees use gate_q_text_len in 434 splits and all five frequency fields in 17–57 splits each. This verifies future-covariate dependence. It does not quantify performance inflation or show direct target leakage.

**Potential reporting-time issues.** The final feature selector excludes the subject's duration, censoring, End_Time and Source. It includes severity, extent, weather, description-derived modalities and nearby incident status. Two fused training descriptions contain completion-related words, including one explicitly describing reopened traffic. No test row matched the limited cleared/reopened/resolved/removed screen. Final text, severity, road extent or weather may have been revised. Version and observation timestamps are missing. Nearby features query earlier rows' end times against the current start and assume instant visibility of status and recent clearance. Equal start times are ordered by row, and 25,000-row chunks can miss neighbors across boundaries. The embedding fallback fits TF-IDF and SVD on all aligned text. Cached embeddings exist, so their original creation path is unverified. The training code uses shuffled folds within training and reuses validation for scaling, stopping and blending. None of these checks verifies an end-to-end live feature timeline.
