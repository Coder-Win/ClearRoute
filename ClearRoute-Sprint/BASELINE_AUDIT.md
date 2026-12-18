# Day 1 US baseline audit

Started on `feat/real-routing-evaluation` at `c349906648c04d6606fd0ffbe10cc3ad2f4e9807`. The checkout already had changes in catboost_info, demo_output, models/moe and several reports including US evaluation outputs, plus the untracked sprint folder. The two US routing source files matched HEAD. After reproduction, switched to the new local `research/clearroute-v2` branch at the same revision. No original outputs were regenerated in place.

## Reproduction

Used `.venv/bin/python` 3.12.16. Verified imports of OSMnx 2.2.0, NetworkX 3.7, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, Matplotlib 3.11.2 and PyArrow 26.0.1. No installs or downloads. The existing requirements file omits OSMnx. Run from the project root in zsh with the cached graph available.

```sh
D=$(mktemp -d /private/tmp/clearroute.XXXXXXXX)
mkdir -p "$D"/{src,data/cache,reports/routing/us_eval,mpl}
cp src/{us_graph_initialization,run_us_routing_evaluation}.py "$D/src"
cp -R reports/reliability "$D/reports/"
cp data/cache/osm_us_32p7732_m96p7849_2500m.graphml "$D/data/cache/"
cp reports/routing/us_eval/selected_us_incident.json "$D/reports/routing/us_eval/"
PY="$PWD/.venv/bin/python"
(cd "$D" && MPLBACKEND=Agg MPLCONFIGDIR="$D/mpl" "$PY" -u src/run_us_routing_evaluation.py > baseline.log 2>&1)
cat "$D/baseline.log"
```

The graph loader rebuilds the local cache path from coordinates and ignores the Windows path in the JSON. Inputs include `reports/reliability/shap_hbdm_comparison.csv` for the audit plot and the following files.

| Input | SHA-256 |
|---|---|
| selected_us_incident.json | 4d19a8e1f6bc45d4dbaca4ce4df7ddc98335bdd443b8222f5b659d72a16adea0 |
| osm_us_32p7732_m96p7849_2500m.graphml | 39fe5a2e1723238c7af88de381e69c1e24e4ac48929f0bcbcde8b8d14b711d7d |
| calibrated_test_predictions.parquet | 35ffe824bc67f6075b3ddbe34e5cafd1107589911cdea8821d4da63d36979602 |
| reliability_gate_test_results.parquet | f6f06e297ad411cacb0700f8625bb92d08a830b6ca16bf7d395dce1706a76219 |

## Saved and reproduced results

The isolated run exited successfully. Its CSVs and log are in `reports/v2/day1-legacy/`. All 13 non-runtime CSVs matched their working-tree counterparts byte for byte. Timings varied. The committed reports differ from local reports. Cause undetermined. Each cell below gives mean trip seconds / total delay seconds for 100 vehicles. The ten-case rows average these quantities across scenarios.

| Case | Method | Saved at HEAD | Saved locally before run | Reproduced |
|---|---|---:|---:|---:|
| A-4841366 | Dijkstra | 622.72 / 13533.05 | 622.34 / 13494.87 | 622.34 / 13494.87 |
| A-4841366 | Yen | 522.24 / 3485.02 | 522.27 / 3487.44 | 522.27 / 3487.44 |
| A-4841366 | EBKSP | 512.43 / 2503.77 | 512.22 / 2483.24 | 512.22 / 2483.24 |
| Ten | Dijkstra | 666.37 / 17897.49 | 665.07 / 17767.83 | 665.07 / 17767.83 |
| Ten | Yen | 528.33 / 4093.33 | 528.36 / 4096.60 | 528.36 / 4096.60 |
| Ten | EBKSP | 526.20 / 3880.81 | 525.90 / 3851.39 | 525.90 / 3851.39 |

## Findings from active code

- In `src/run_us_routing_evaluation.py:1316–1326`, the 100 horizons span 5 to 1.8 times actual duration. For A-4841366 they end at 203.076 minutes. This leaks the outcome into spacing, load decay and risk. One horizon serves as both decision time and time at the incident for every route. Realized status uses that same horizon.
- At lines 1938–1946, the displayed ETA of 73.3 minutes uses 65% of the outcome. It feeds a print and survival plot only. The separate reranking CSV uses multiples of predicted Q50. Neither drives the simulation loop.
- At lines 1042–1046 and 1325–1377, unconditional log-logistic survival with Q50 and scale 0.68 is zeroed below 0.40. EBKSP mixes normalized time with exposure, uncertainty, detour, congestion and popularity terms. Its penalty does not measure expected seconds. The realized BPR model adds an ad hoc 120 + 90 times capped volume/capacity in seconds on top of capacity loss. Dijkstra always takes route zero. “Yen” cycles through unexposed candidates from a penalized shortest-path heuristic.
- The cached Dallas graph has 2,170 nodes, 5,301 directed edges and 5,294 after parallel-edge reduction. `select_od_and_incident_edge` picks 82101650 to 81745932 and the midpoint edge 82003860 to 81954291 on Al Lipscomb Way. The incident description says South Harwood near Hickory. `run_multi_incident_benchmark` reuses that graph, edge, OD and paths for all ten records. These are simulated scenarios. Ambient loads are synthetic with seed 42.
- Both legacy sample selectors filter on actual duration (20–180 minutes). The primary selector in `src/us_graph_initialization.py` can use actual duration to fill absent Q10. Here the JSON already exists and Q10 is available. The gate is aligned by position, which happens to match IDs in these files.
- `phase0_audit.py:197–203` and `phase0_governance_and_structural.py:138–157` define reported event duration from End_Time minus Start_Time. Of 7,577 stored test rows, 7,537 agree within 1e-6 minutes and the other 40 are censored at 1,440. A-4841366 spans 112.8167 minutes. These timestamps do not establish physical lane reopening, disruption severity or recovery. Use exact events only as simulated clearance proxies. Prediction provenance and real-time feature availability have not been independently validated.
