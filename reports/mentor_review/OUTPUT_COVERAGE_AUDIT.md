# ClearRoute | Mentor review coverage

**Windows review at research/clearroute-v2, 7e000a6.** This is a viewer of saved evidence. The [presentation guide](MENTOR_PRESENTATION_GUIDE.md), [workbook](ClearRoute_All_Results.xlsx) and [report](ClearRoute_Mentor_Report.pdf) follow the same sequence. The existing demo and original reports remain separate.

## Launch and reproduce

Run from the project root with the repository virtual environment active. On Windows use .venv/Scripts/python.exe in place of python if needed. On macOS use .venv/bin/python.

```sh
python -m pip install -r requirements-dashboard.txt
python -m streamlit run app_research_results.py
```

The generated files are already present. For a local rebuild close Excel first. The generator replaces only the dashboard index, charts and presentation exports under reports/mentor_review. It does not run training, inference, simulator or legacy report writers.

```sh
python -B -m results_dashboard.build
python -B -m unittest discover -s tests -v
```

Windows AppTest needs loopback sockets for its asyncio event loop. The isolated shell blocked this. The successful tests ran outside that restriction. New direct packages were openpyxl 3.1.5 and ReportLab 5.1.3 in .venv. Their installer added et-xmlfile and upgraded Pillow to 13.0.0. pip check passed. macOS execution and a physical projector were not tested.

## Evidence coverage

| Check | Result |
|---|---:|
| Original artifacts discovered and indexed | 529 |
| Available through explorer, including download-only artifacts | 522 |
| Indexed exclusions | 7 |
| Prediction rows in source, detailed view and workbook | 151 / 151 |
| Routing rows in source, detailed view and workbook | 148 / 148 |
| Combined comparison rows | 299 |
| Derived paired metric contrasts, including individual runs | 7,122 |
| Numeric field names with examples | 1,364 |
| Fields with generic source notes only | 191 |
| Numbered pages and chart panels | 20 each |
| Workbook worksheets | 33 |
| PDF pages including contents | 21 |
| Existing tests | 42 passed |
| New tests | 11 passed |
| Failed or skipped | 0 |

[Inventory](inventory.csv) includes reports except this self-generated directory, validation, review_outputs, demo_output, processed and raw data, cache, models, annotations, schemas, preprocessing configurations, CatBoost logs, checkpoint files and root Markdown. Local backups, DallasSync, Git internals, virtual environments and generated Python caches are outside the research inventory. Coverage counts files rather than independent experiments. Repeated reports, source support files and training inputs are included. Section 19 exposes all modules. Module assignments use primary filenames and folder rules. Multi-topic files can be relevant to other sections.

[Dictionary](metrics.csv) includes examples from bounded samples of tabular files, including raw variables, categorical indicators and embedding coordinates. It is not a fully verified glossary for every legacy column. Repeated names share an entry and a representative source. Context-dependent fields are deliberately unranked. The 191 entries beginning with “Recorded” retain a source-scale note pending a verified meaning. Some summary-only artifacts, large JSON objects, PDFs and figures have no machine-readable metric list. Where a split, unit, denominator or evaluation cohort cannot be verified, use the attached original. The explorer previews bounded samples for large CSV, compressed and Parquet files. A requested original download can require memory proportional to file size.

[Matched comparisons](comparisons.csv) include exact-test errors, conformal coverage gaps and interval scores, conditional scores, matched feature tiers, routing conditions, incident–seed results and timing trials. Negative and zero baselines suppress relative gains. Coverage gaps are compared in percentage points. Equivalent uses an absolute tolerance of 1e-10. Status is the reference for controlled travel and delay savings. Historical Day 2 paired files use the opposite sign for deltas. The numerical labels provide no significance claim. Descriptive measures, incompatible cohorts, unknown directions and unsupported model pairings have no automatic winner.

## Excluded contents

* Binary estimator objects are listed without loading or executing them. These are models/moe/meta_catboost_mae.cbm, meta_q10.cbm and meta_q90.cbm in that folder, models/reliability/reliability_gate.pkl and reports/phase1/trained_reliability_gate.pkl.
* reports/phase0/iowa_clearance_candidate_columns.csv and schemas/feature_dictionary.csv contain no readable header or rows.

## Missing evidence and disagreements

* Of 151 prediction rows, 91 report MedAE, 95 MAE, 87 RMSE, 82 MAPE and eight interval coverage. Different tasks require different measures. No imputation was applied. All 148 routing rows report mean travel and fleet delay, 134 report mean run P95, and 146 include regret and unnecessary/missed rates.
* The LLM silver-label table assigns its reference a perfect F1. It supplies no independent LLM accuracy estimate. Historical Phase 1 SHAP ranks raw_duration_mins first. Treat this as a target-leakage warning. Keep the reliability SHAP results separate. Full-cohort preprocessing and availability of revised reports prevent a leakage-free dispatch claim.
* The historical demo point conflicts with the routing AFT time on all ten Dallas cases. Q50 and routing AFT are distinct. Reliability gate retention changes the eligible population. Iowa does not have comparable observed reopening labels. See the [earlier readiness review](../final_review/FRONTEND_READINESS.md).
* Legacy CSI and diversion flags differ from controlled definitions. Dallas demand and recovery are simulated. The route schematic connects graph nodes and the adjacent overlap heatmap is historical. Queue curves sample recorded departures. The oracle is retrospective. Timing reductions apply to offline decisions only. The original Stage 2 benchmark log and review archives previously reported missing are not reconstructed here.

## Validation scope

[Full test output](tests.txt) covers all 20 sections in each mode, Previous and Next, missing-file reads, direction and zero-reference handling, matched context keys, recorded-row linkage and perturbation, inventory completeness, workbook regeneration and PDF structure. PDF generation checks line widths, font-size floors and vertical placement. AppTest evaluates Streamlit widget output without browser screenshots. These checks do not certify every source file's scientific validity, every filter combination or every machine's font rendering.
