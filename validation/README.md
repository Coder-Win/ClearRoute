# ClearRoute | Limited Stage 2 validation

## Reproduce on macOS

Keep the original Stage 1 results. Put this validation folder in the ClearRoute project root, beside src. If that name already exists, rename this folder and adapt the command. In the project root run

```bash
.venv/bin/python -B validation/check.py reports/v3/limited_stage2_replay
```

Use a new output folder for every run. The script refuses existing destinations. It imports the existing simulator from src and reads the Day 2 scenarios and Stage 1 training follow-up, conditions, fixed and trip tables. No network, new datasets or retraining needed. Tested with Python 3.12. Results are included in results/. A failed assertion stops the run. Successful completion prints Verified 0 through Verified 5 and writes four files. No changes to the application are required.

## Finding

All 120,000 screened choices matched the saved choices and observed queue backlogs matched within 1e-6 vehicles. This covers 10 Dallas incidents, 5 seeds, 6 conditions, 100 departures and four policies (status, AFT V2, KM-Global, KM-Recent). Each policy's past assignments update its own load and queue. These are repeated simulations. The background demand and queue service are assumed. Recorded end time proxies incident clearance.

The 30,000 status-history decisions included 9,372 already cleared and 20,628 active. Of the active decisions, 10,014 always stayed, 8,029 always bypassed and 2,585 (12.53%) were sensitive. Only 155 of those 2,585 crossed the threshold given recorded termination. On V2's own history, 2,586 active cases required forecast scoring. This could skip 87.46% of active V2 forecast evaluations. The screen itself has computational cost. No runtime or travel-time gain was measured.

## Method

The original route alone uses the bottleneck. Each bypass cost is fixed at the current snapshot. Under this FIFO model delaying clearance cannot reduce waiting because it cannot increase service. Stay if the original wins even under indefinite disruption. Divert if the best bypass wins even with immediate clearance including residual backlog. In between, evaluate the unchanged policy. Ties favor the original. After clearance use observed recovery directly. The bound does not automatically extend to several affected routes or changing downstream travel times.

For sensitive decisions only, bisection finds the last remaining duration for which staying wins (bracket under 0.000001 minute). This retrospective diagnostic is separate from the policy. Median thresholds were 6.63 minutes in the main condition and 7.21 minutes at high demand with 35% capacity. These describe different groups and are not universal diversion thresholds.

## Files

- summary.csv groups counts by demand multiplier, retained capacity and policy. Each row totals 5,000.
- per_run.csv preserves incident and departure seed. Each row totals 100.
- thresholds.csv contains sensitive states on status-only histories. The oracle knows reported termination but cannot anticipate future assignments. observed_remaining_min is used only for retrospective validation. Times are in minutes.
- input_hashes.json records the input table and scenario hashes used here. Use the existing Stage 1 source versions.
