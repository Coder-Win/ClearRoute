# Reproducing Phase 3B Stage 1

Run from the local checkout root using the existing .venv and uncommitted sprint files, branch research/clearroute-v2 at c349906648c04d6606fd0ffbe10cc3ad2f4e9807. A clean copy of HEAD alone lacks the inputs and modules. No network, training or regeneration of Day 2 or Phase 3A is needed. Use the complete 7,577-row reliability file. Keep the review archives separate.

## Verify this checkpoint

```sh
set -e
base=reports/v3/phase3b_empirical
shasum -a 256 -c "$base/input_sha256.txt"
shasum -a 256 -c "$base/source_sha256.txt"
(cd "$base" && shasum -a 256 -c SHA256SUMS)
```

## Run into a fresh directory

```sh
set -e
export MPLBACKEND=Agg MPLCONFIGDIR=$(mktemp -d) PYTHONDONTWRITEBYTECODE=1
base=reports/v3/phase3b_empirical
out=$(mktemp -d reports/v3/phase3b_repeat.XXXXXX)
.venv/bin/python -B -m unittest discover -s tests -v > "$out/test_results.txt" 2>&1
.venv/bin/python -B -u src/phase3b_run.py "$out" > "$out/run.txt" 2>&1
.venv/bin/python -B src/phase3b_prediction.py "$out" > "$out/prediction_checks.txt" 2>&1
.venv/bin/python -B src/phase3b_analysis.py "$out" > "$out/routing_checks.txt" 2>&1
.venv/bin/python -B src/phase3b_verify.py "$out" > "$out/integration_checks.txt" 2>&1
.venv/bin/python -B src/phase3b_plots.py "$out"
for file in KM-Global.csv KM-Recent.csv persistence.csv oracle_switches.csv km_new_errors.csv
do
    cmp "$base/$file" "$out/$file"
done
```

The runner exclusively creates environment.json and checks historical hashes before simulating. Scope all downstream commands to the new output path. Leave assertions enabled. The repeat produces the numerical files, plots and logs. Narrative reports and the final checksum inventories accompany this checkpoint. Compare exact CSVs on the same environment. Package changes can alter floating point formatting. Timing, PDF metadata and script inventory at run time can vary.

## Checks and environment

* [Environment](environment.json) records macOS arm64, Python 3.12.16 and package versions. [Runner log](run.txt) records 135.13 seconds inside the experiment, including input checks, fitting, state reconstruction and writing CSVs. Separate scoring and replay times are in [runs](runs.csv). Total simulation runtime summed over the 2,400 policy calls was 71.54 seconds. Imports, standalone audit scripts, plots and tests fall outside the runner timer.
* [Input SHA-256](input_sha256.txt) pins scenario manifests, plan, queue design, Day 2 comparison and trips, graph, training source, test file, diagnostic references and initial code. [Final source SHA-256](source_sha256.txt) covers the completed Stage 1 modules and tests, simulator and dependencies. [Artifact checksums](SHA256SUMS) cover the report folder except the checksum file itself.
* [Tests](test_results.txt) include the existing 25 cases plus ten Stage 1 tests, with no failures or skips. The initial toy reset check expected zero backlog at the first departure. It was corrected to include background buildup since onset. No traffic equations changed.
* [Prediction checks](prediction_checks.txt) perturb future labels and reconcile the 63 V2 cells. [Replay checks](routing_checks.txt) compare all common Day 2 controls and fixed oracle switches. [Integration checks](integration_checks.txt) rebuild product limits and verify conditional sums against a full enumeration.
