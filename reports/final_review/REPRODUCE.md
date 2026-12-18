# Reproduce the review on Windows

Run PowerShell from the repository root with the synchronized local data, graph and existing virtual environment. Keep Python assertions enabled. The benchmark is CPU-sensitive. Close other intensive workloads. The GUID creates a separate run on each invocation.

```powershell
$ErrorActionPreference = 'Stop'
$py = '.\.venv\Scripts\python.exe'
$review = 'reports/final_review'
$run = Join-Path $review ('repeat-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $run -ErrorAction Stop
git rev-parse HEAD
Get-FileHash data/cache/osm_us_32p7732_m96p7849_2500m.graphml -Algorithm SHA256
& $py -B -m unittest discover -s tests -v
if ($LASTEXITCODE) { throw 'Tests failed' }
& $py -B validation/check.py "$run/replay"
if ($LASTEXITCODE) { throw 'Replay failed' }
& $py -B -u validation/benchmark.py "$run/replay" "$run/benchmark" --trials 4
if ($LASTEXITCODE) { throw 'Benchmark failed' }
& $py -B "$review/consolidate.py" "$run/results" $run
if ($LASTEXITCODE) { throw 'Consolidation failed' }
```

For a quick rebuild of the five tables and three pairs of plots from the saved Windows run, use this separate command from the repository root.

```powershell
$out = Join-Path $env:TEMP ('clearroute-' + [guid]::NewGuid())
.\.venv\Scripts\python.exe -B reports/final_review/consolidate.py $out reports/final_review
```

The first script argument must be a nonexistent output folder. The second points to a parent with replay and benchmark subfolders. The delivered CSVs and figures sit directly in final_review. The Markdown interpretation describes this recorded run. Timings and cached-tag availability can vary.

## Audit checks

* Commit 7e000a6. Dallas graph SHA-256 39fe5a2e1723238c7af88de381e69c1e24e4ac48929f0bcbcde8b8d14b711d7d. Prediction SHA-256 35ffe824bc67f6075b3ddbe34e5cafd1107589911cdea8821d4da63d36979602.
* [Phase 3B input list](../v3/phase3b_empirical/input_sha256.txt) has 4 exact and 26 CRLF-only matches. [Stage 2](../v3/limited_stage2_replay/input_hashes.json) has 13 exact and 11 CRLF-only matches. Hash raw bytes first, then normalize CRLF to LF in memory for comparison only. Keep raw replay hashes. The broader historical source inventory also contains the alternate MoE CSV. The diagnostic feature inventory contains the alternate meta Parquet. Do not replace either checkout artifact.
* The script aligns records by ID, verifies saved gate errors and interval coverage, checks paired routing keys, reconciles 36 shared cells and 48 percentage pairs, verifies ten scenario links, compares replay results and reconstructs trial reductions from nanoseconds. Threshold comparison allows 10⁻¹² minutes of numerical variation. No existing test tolerance was changed.
* CSV source paths are relative to reports/. Per-condition gain is positive when the method reduces the metric. Incident variation reports the difference of seed means per incident. Wins/losses compare paired run means with a 10⁻⁸ second tie threshold. Mean P95 is the arithmetic mean of run percentiles. Empty fields indicate unavailable or inapplicable values.
* The [benchmark log](benchmark.log), [replay log](replay.log), [test output](tests.txt) and [verification log](verification.txt) support the delivered run. These commands use existing reports and never invoke the training, scenario generation or legacy demonstration entry points.
