# Limited Stage 2 replay and computational checks

The [final methodology audit](../../../FINAL_METHODOLOGY_AUDIT.md) gives the conclusions and decision rules. The [supplied validation](../../../validation/README.md) was run unchanged. All work here is offline and uses the existing Day 2 manifests and Stage 1 histories. There was no change to application or simulator behavior.

## Reproduce

From the ClearRoute checkout root with the uncommitted sprint files and the original inputs, use Python 3.12 in the existing environment. Keep assertions enabled. The recorded first command after setup was `.venv/bin/python -B validation/check.py reports/v3/limited_stage2_replay`. The script refuses an existing output directory. Use a new path for every repeat.

```sh
set -e
export MPLBACKEND=Agg MPLCONFIGDIR=$(mktemp -d) PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d reports/v3/limited_repeat.XXXXXX)
out="$work/replay"
.venv/bin/python -B validation/check.py "$out" > "$work/replay.txt" 2>&1
cp "$work/replay.txt" "$out/replay.txt"
.venv/bin/python -B -u validation/benchmark.py "$out" "$out/benchmark" --trials 4 > "$out/benchmark.log" 2>&1
.venv/bin/python -B validation/audit_replay.py "$out" > "$out/audit_checks.txt" 2>&1
.venv/bin/python -B -m unittest discover -s tests -v > "$out/test_results.txt" 2>&1
```

To verify the delivered checkpoint from the root, run

```sh
set -e
out=reports/v3/limited_stage2_replay
shasum -a 256 -c "$out/source_inputs.sha256"
(cd "$out" && shasum -a 256 -c SHA256SUMS)
(cd reports/v3/phase3b_empirical && shasum -a 256 -c SHA256SUMS)
shasum -a 256 -c reports/v3/phase3b_empirical/input_sha256.txt
shasum -a 256 -c reports/v3/phase3b_empirical/source_sha256.txt
```

## Evidence map

* [Replay log](replay.txt), [24 input hashes](input_hashes.json), [1,200 runs](per_run.csv), [24 policy and condition counts](summary.csv) and [2,585 thresholds](thresholds.csv) are from check.py. Each condition contains 50 incident–seed pairs × 100 departures per policy.
* [File comparison](file_comparison.csv) shows three byte matches. [Numeric differences](threshold_differences.csv) lists every differing cell of the fourth file. The 132 affected rows contain only minute-valued roundoff. No key or oracle flag differs. The original reference environment is insufficiently specified to attribute a particular library or instruction.
* [Audit output](audit_checks.txt), [independent FIFO checks](status_audit.csv) and [threshold checks](threshold_audit.csv) use the same reconstructed snapshots and queue history, with a separate wait calculation. With instantaneous restoration the net flow slope can only decrease. Over each interval between already committed entrants, add background inflow, subtract the service available before and after restoration, then floor the backlog at zero. Include earlier assignments arriving at the same instant. At entry serve the backlog ahead at reduced capacity up to restoration, then at normal capacity. No new arrival behind this driver adds to that wait. This checks the projected decision cost, without later overtaking by future assignments.
* [Forecast linkage](forecast_linkage.csv) verifies the ten manifests against the reliability test file by ID. [Stage 1 checksums](stage1_checksums.txt) records the 97 successful historical ledger checks. [Tests](test_results.txt) include seven new validation cases.
* [Benchmark log](benchmark.log) and [environment](benchmark/environment.json) accompany the [benchmark summary](benchmark/summary.csv), [counts](benchmark/counts.csv), [trial totals](benchmark/trials.csv) and [raw nanoseconds](benchmark/timings.csv). Runtime varies. The benchmark compares per-policy histories, so a row under V2 need not have the same backlog as the corresponding row under status.

## Benchmark design

Every measured pair receives the same 5,000 immutable snapshots and views within a policy and condition. The saved assignment at each step is used only to check the selected route and advance reconstruction for subsequent states. Both scorers must match every saved route on every timed pass. There are two warm-up passes of 200 states per method and condition for each path, selecting offsets 0 and 1 at stride 25. Then four paired passes alternate execution order. A trial total sums the six condition blocks with that trial index. Medians are across four such totals. The percent saved is the median of paired percentages.

Ordinary timing covers scoring, choosing the first minimum and collecting route indices. Screened timing covers those same operations with active endpoint tests and fallback scoring when sensitive. Both paths include cleared-state recovery. Timers exclude CSV loading, model construction, traffic and queue reconstruction, equality assertions, realized trip costs and bisection. A separate pass times only the active bound checks and collection of their answers, including choosing the bypass. This is a gross cost diagnostic, already paid in the screened workflow. It must not be added to the screened total or interpreted as pure incremental overhead. The paired timing difference measures the net effect.

An active forecast call means invoking V2 or KM queue scoring while active. Status has no distribution forecast. The KM scorer itself already skips mass integration when the immediate and persistent waits coincide. Counts distinguish entry into the scorer from evaluating its distribution. These are measurements of Python route decisions on saved inputs, with no new model inference, graph search, interface latency or claim about live throughput.
