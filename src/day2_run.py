"""Run from project root against immutable, previously prepared scenarios."""
import argparse
import json
from pathlib import Path

import pandas as pd

from day2_scenarios import ROOT, save
from day2_sim import paired_run


def run(study, name, pilot, conditions):
    scenarios = study/"scenarios"
    plan = json.loads((scenarios/"plan.json").read_text())
    ids = plan["pilot" if pilot else "expanded"]
    seeds = plan["pilot_seeds" if pilot else "seeds"]
    folder = study/name
    folder.mkdir(exist_ok=False)
    save(folder/"design.json", dict(incidents=ids, seeds=seeds, conditions=conditions))
    records, trips = [], []
    for condition in conditions:
        for case in ids:
            data = json.loads((scenarios/(case+".json")).read_text())
            for seed in seeds:
                runs = paired_run(data, seed, **condition)
                for method, (rows, metrics) in runs.items():
                    keys = dict(incident=case, seed=seed, method=method, **condition)
                    records.append({**keys, **metrics})
                    trips.extend({**keys, **row} for row in rows)
    df = pd.DataFrame(records)
    df.to_csv(folder/"comparison.csv", index=False)
    pd.DataFrame(trips).to_csv(folder/"trips.csv.gz", index=False, compression={"method":"gzip", "mtime":0})
    group = [*conditions[0], "method"]
    summary = df.groupby(group, sort=False).mean(numeric_only=True).drop(columns="seed")
    summary.to_csv(folder/"means.csv")
    print(summary[["mean_travel_s", "total_delay_s", "same_state_diff", "replay_diff"]])
    keys = ["incident", "seed", *conditions[0]]
    wide = df.set_index([*keys, "method"]).drop(columns="input_sha256").unstack("method")
    ref, model = (wide.xs(m, axis=1, level=1) for m in ("status", "v2"))
    delta = model-ref
    table = pd.concat({"status":ref, "v2":model, "delta":delta,
                       "pct":100*delta/ref.where(ref.ne(0))}, axis=1)
    table.columns = ["_".join(c) for c in table.columns]
    table.to_csv(folder/"paired.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study")
    parser.add_argument("name")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--queue", choices=("primary", "grid", "sensitivity"))
    args = parser.parse_args()
    conditions = [dict(multiplier=1., retained=0.35, scale=0.82)]
    if args.queue:
        primary = dict(conditions[0], queue=True, ramp_min=0., nodes=32)
        conditions = [primary]
        if args.queue == "grid":
            plan = json.loads((ROOT/args.study/"scenarios/plan.json").read_text())
            conditions = [dict(primary, multiplier=m, retained=k) for m in plan["ambient_multipliers"]
                          for k in plan["capacity_retained"]]
        elif args.queue == "sensitivity":
            conditions = [dict(primary, scale=0.72), dict(primary, ramp_min=10.),
                          dict(primary, nodes=128)]
    run(ROOT/args.study, args.name, args.pilot, conditions)
