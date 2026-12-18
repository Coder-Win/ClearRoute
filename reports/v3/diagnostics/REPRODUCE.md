# Reproduce Phase 3A

Use the full local ClearRoute checkout at c349906648c04d6606fd0ffbe10cc3ad2f4e9807 plus the uncommitted sprint files. The Day 2 ZIP's ten-row subset is insufficient for the cohort audit. The original model and meta-feature Git objects are needed for read-only inference. [Input inventory](input_inventory.csv) lists the full working inputs. The [original study](../../v2/day2/study01/scenarios/plan.json) pins the graph, predictions and seeds. [Archived model hashes](../../v2/day2/study01/scenarios/forecast_audit.json) belong to the committed heads. Python 3.12.16 with the existing .venv was used. No training script or network download is required.

Run from the repository root in zsh. Commands regenerate the Phase 3A tables, figures and logs in place. The four scripts leave the prior reports and all model artifacts untouched. Allow space for about 30 MB of compressed outputs. Do not use Python optimization, which disables assertions.

```sh
set -e
export MPLBACKEND=Agg MPLCONFIGDIR=$(mktemp -d) PYTHONDONTWRITEBYTECODE=1
out=reports/v3/diagnostics
mkdir -p "$out"
(cd reports/v2/day2/study01 && shasum -a 256 -c analysis/SHA256SUMS)
.venv/bin/python -B src/phase3a_routes.py > "$out/reconstruction.log" 2>&1
.venv/bin/python -B src/phase3a_data.py > "$out/data.log" 2>&1
.venv/bin/python -B src/phase3a_opportunity.py
.venv/bin/python -B src/phase3a_plots.py
.venv/bin/python -B -m unittest discover -s tests -v > "$out/test_results.txt" 2>&1
.venv/bin/python -B src/day2_verify.py study01 > "$out/day2_verify.txt" 2>&1
.venv/bin/python -B src/phase3a_verify.py
```

## Reading outputs

- src/phase3a_routes.py follows each observed route index. It checks exact route identities, flags and a 10⁻⁷ tolerance on chosen scores and seconds, reconstructs counterfactual candidate outcomes with the existing simulator, then emits one gzip CSV per experimental folder. It uses full precision for aggregation and 12 significant digits for vehicle exports. A first diagnostic attempt used a BPR point score for a queue point decision. The consistency assertion stopped the run. After correcting the diagnostic to invoke the existing point queue scorer, the complete rerun passed. No Day 2 code for routing or cost calculation changed.
- src/phase3a_data.py audits inventories, timestamps, overlapping incidents, feature preprocessing and the stored test forecasts. It reads the committed model using git show, and performs inference only. Age and approach are in minutes. Travel, wait, detour and gains are in seconds. A zero horizon means immediate entry. The label is active only strictly before the endpoint.
- src/phase3a_opportunity.py checks the three-way contrast identity, groups opportunities by mechanism and calculates a lower bound on waiting for all status-only grid states where the decision can change. src/phase3a_plots.py creates PNG and vector PDF versions of five figures. Timing logs, gzip metadata and PDF creation metadata can vary across repeats.
- src/day2_verify.py compares snap_m and the distance component of each ordered ties_uv_m item using zero relative tolerance and 10⁻⁸ m absolute tolerance. This addresses the independent review's approximately 10⁻¹⁰ m projection differences. The selector's original tie rule is unchanged. Regression tests perturb each distance, the node identifiers, route assignments, paths, schedules and initial state. The tests simulate the reported discrepancy. Reconstruction on this machine alone cannot demonstrate cross-platform agreement.
- [Diagnostic checks](phase3a_checks.txt) verify dimensions, reconstructed choices, aggregate signs, input checksums and the opportunity counts. No simulation draws were added. The historical schedules use ambient seed 42 and departure seeds 42–46.
