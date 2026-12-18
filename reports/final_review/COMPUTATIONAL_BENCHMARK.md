# Offline decision screening | Independent Windows repeat

**The original reductions reproduce from raw timings.** The Windows repeat preserves all decisions and the direction of every timing effect. Forecast policies were faster in four of four trials each. Status was slower in four of four.

| Host | Policy | Ordinary s | Screened s | Gross check s | Paired saving | Trial range |
|---|---|---:|---:|---:|---:|---:|
| Original | V2 | 2.7560 | .3443 | .1606 | 87.47% | 87.21 to 87.74% |
| Windows | V2 | 6.6209 | .9074 | .3945 | 86.22% | 86.14 to 88.33% |
| Original | KM-Global | 10.8661 | 2.6804 | .1518 | 75.58% | 75.05 to 77.06% |
| Windows | KM-Global | 15.8023 | 4.3493 | .3295 | 72.73% | 72.40 to 73.46% |
| Original | KM-Recent | 6.7211 | 1.3524 | .1472 | 79.88% | 79.87 to 81.04% |
| Windows | KM-Recent | 13.8630 | 2.7994 | .4453 | 78.91% | 77.36 to 80.93% |
| Original | Status | .1635 | .2367 | .1714 | −44.98% | −79.82 to −33.90% |
| Windows | Status | .3972 | .5412 | .3959 | −37.30% | −52.00 to −33.73% |

Seconds are medians per 30,000 decisions. For each paired trial, sum six condition blocks, then compute 100 × (ordinary − screened) / ordinary. Report the median of four percentages. Dividing the two marginal medians can yield a different number. Windows savings were 1.25, 2.86 and 0.97 percentage points lower for V2, Global and Recent respectively, using unrounded values.

![Paired timing ranges](screening.png)
[Vector version](screening.pdf) · [All runtime minima, medians and maxima](TIMING_CHECK.csv) · [Windows trials](benchmark/trials.csv) · [Original trials](../v3/limited_stage2_replay/benchmark/trials.csv)

## What ran

The unchanged [checker](../../validation/check.py) and [benchmark](../../validation/benchmark.py) ran with assertions on in fresh directories. The [Windows environment](benchmark/environment.json) used Windows 11, Python 3.12.7, NumPy 2.5.2 and pandas 2.3.3. The [original](../v3/limited_stage2_replay/benchmark/environment.json) used macOS arm64, Python 3.12.16, NumPy 2.5.5 and pandas 2.3.3. Each policy used its own saved states. Each ordinary/screened pair saw identical snapshots, two 200-state warm-ups per path per condition and four alternating timed passes. Timing used perf_counter_ns.

* All 24 blocks of 5,000 decisions matched saved routes on both paths on every pass. These are 120,000 policy decisions repeated for timing. [Replay summary](replay/summary.csv) and [1,200 run rows](replay/per_run.csv) agree with the original. Across 2,585 threshold rows the largest numeric difference was 1.42 × 10⁻¹⁴ minutes. Discrete outcomes agree.
* [Counts](benchmark/counts.csv) match the original exactly. V2 avoided 18,042 of 20,628 active forecasts. Each KM avoided 18,043 calls and reduced full distribution integrations from 4,601 to 2,585. Status has no forecast to avoid.
* The gross check column times active bounds and answer collection separately. Screened totals already pay this cost. Bounds compare the immediate and persistent endpoints. Only sensitive states require full scoring. Both paths account for recovery after clearance.
* Windows KM-Global ordinary time ranged from 14.88 to 29.81 s. Host load was uncontrolled. Four paired trials describe observed variability, with no attribution to the operating system. Timing excludes file loading, forecast construction, queue reconstruction, graph search, actual trip costs, equality checks, threshold bisection and UI rendering.

[Raw nanoseconds](benchmark/timings.csv) · [Run log](benchmark.log) · [Original design](../v3/limited_stage2_replay/README.md) · [Commands](REPRODUCE.md)

The screen remains offline. Equivalence applies to the frozen candidate ordering, single exposed path, monotone FIFO costs and recorded states. No application speedup or travel-time saving follows from this timing experiment.
