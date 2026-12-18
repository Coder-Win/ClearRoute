"""Frozen Day 2 queue grid with two additional conditional forecasts."""
import argparse
import hashlib
import json
import platform
import sys
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from day2_queue import Rates, Timeline, hindsight, projected_costs, queue_costs
from day2_sim import Prediction, Traffic, best, paired_run, scores
from phase3b_survival import AFT, Forecast, KaplanMeier, forecast_costs, load_training

STUDY = Path("reports/v2/day2/study01")
SCENARIOS = STUDY / "scenarios"
GRID = STUDY / "queue_grid"
DIAG = Path("reports/v3/diagnostics")
FUSED = Path("data/processed/fused_multimodal_table.parquet")
TEST = Path("reports/reliability/calibrated_test_predictions.parquet")
CUTOFF = pd.Timestamp("2021-07-17 15:14:00")
KM = ("KM-Global", "KM-Recent")
METHODS = ("status", "point", "v2", *KM, "oracle", "dynamic", "ebksp")
PAIR = ["multiplier", "retained", "incident", "seed"]
GZIP = {"method": "gzip", "mtime": 0, "compresslevel": 3}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_inputs(out, plan):
    ledger = STUDY / "analysis/SHA256SUMS"
    expected = {}
    for line in ledger.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name.startswith(("scenarios/A-", "scenarios/plan", "queue_grid/")):
            expected[STUDY / name] = digest
    inventory = DIAG / "input_inventory.csv"
    expected[FUSED] = pd.read_csv(inventory).set_index("file").loc[str(FUSED), "sha256"]
    expected[TEST] = plan["sha256"]["predictions"]
    expected[Path("data/cache") / plan["graph"]] = plan["sha256"]["graph"]
    other = [inventory, ledger, DIAG / "conditional_wait_floor.csv", DIAG / "persistence.csv",
             *Path("src").glob("phase3b_*.py"), Path("tests/test_phase3b.py")]
    other += [Path("src") / (name + ".py") for name in
              ("day2_sim", "day2_queue", "routing_v2", "run_us_routing_evaluation")]
    hashes = {p: sha(p) for p in [*expected, *other]}
    if any(hashes[p] != h for p, h in expected.items()):
        raise ValueError("Historical inputs changed")
    (out / "input_sha256.txt").write_text("".join(f"{v}  {p}\n" for p, v in hashes.items()))


def fit(out):
    train = load_training(FUSED, CUTOFF)
    train.to_csv(out / "training_followup.csv.gz", index=False, compression=GZIP)
    models = {}
    for name, cohort in zip(KM, (train, train[train.recent]), strict=True):
        model = KaplanMeier(cohort.follow_min, cohort.event)
        model.table().to_csv(out / f"{name}.csv", index=False)
        models[name] = model
        print(name, len(cohort), "events", cohort.event.sum(), "tail", model.s[-1])
    return models


def fixed_states(data, opts, rows, models):
    """Replay status assignments only. Truth enters oracle and hindsight separately."""
    traffic = Traffic(data, opts["multiplier"], 1.)
    edge = traffic.edge
    assert traffic.up[0] is not None and all(h is None for h in traffic.up[1:])
    clear = data["simulated_clear_min"]
    rates = Rates(traffic.ambient[edge] / 60, traffic.cap[edge] / 60,
                  opts["retained"], opts["ramp_min"])
    clock = Timeline(rates, clear)
    pred = Prediction(Forecast(data["median_min"], opts["scale"]), data["q50"],
                      min(1., (data["hi"] - data["lo"]) / 300))
    aft = AFT(pred.aft, opts["nodes"])
    entries = [(r["depart_min"] + r["entry_horizon_min"], r["vehicle"])
               for r in rows if r["route"] == 0]
    for j, row in enumerate(rows):
        t = row["depart_min"]
        s = traffic.snapshot(t, t < clear)
        v = clock.observe(t)
        costs = {m: queue_costs(m, s, v, pred, opts["nodes"]) for m in ("status", "point", "v2")}
        costs.update({m: forecast_costs(s, v, model) for m, model in models.items()})
        costs.update({m: scores(m, s, pred) for m in ("dynamic", "ebksp")})
        costs["oracle"] = projected_costs(s, v, (clear,))
        actual = hindsight(s, v, clear, entries, j)
        choice = row["route"]
        assert best(costs["status"]) == choice and abs(actual[choice] - row["travel_s"]) < 1e-7
        h = s.horizons[0]
        item = dict(vehicle=j, age_min=t, active=s.active, approach_min=h,
                    remaining_min=max(0., clear-t), persists=(t+h < clear),
                    queue_veh=v.backlog, detour_s=min(s.normal[1:])-s.normal[0],
                    original_s=s.normal[0], actual_original_s=actual[0],
                    status_travel_s=actual[choice])
        for m, c in costs.items():
            i = best(c)
            item[m+"_route"] = i
            item[m+"_saved_s"] = actual[choice] - actual[i]
            if m not in ("dynamic", "ebksp"):
                item[m+"_wait_s"] = c[0] - s.normal[0]
        if s.active:
            item.update(status_p=1., point_p=float(t+h < pred.aft.median_min),
                        v2_p=aft.persistence(t, h))
            for m, model in models.items():
                item[m+"_p"] = model.persistence(t, h)
        yield item
        if choice == 0:
            clock.assign(t+h, j)
        traffic.assign(choice)
        traffic.load[edge] = traffic.ambient[edge]


def run(out):
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "environment.json").open("x") as stream:
        json.dump(dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                       packages={p: version(p) for p in ("numpy", "pandas", "pyarrow", "matplotlib",
                                 "osmnx", "networkx", "scipy", "shapely", "geopandas", "pyproj")}),
                  stream, indent=2)
    plan = json.loads((SCENARIOS / "plan.json").read_text())
    verify_inputs(out, plan)
    design = json.loads((GRID / "design.json").read_text())
    assert design["incidents"] == plan["expanded"] and design["seeds"] == plan["seeds"]
    assert [(c["multiplier"], c["retained"]) for c in design["conditions"]] == [
        (m, k) for m in plan["ambient_multipliers"] for k in plan["capacity_retained"]]
    assert len(design["conditions"]) == 6 and design["conditions"][0]["multiplier"] == 1.
    models = fit(out)
    policies = {m: partial(forecast_costs, model=k) for m, k in models.items()}
    original = pd.read_csv(GRID / "comparison.csv").set_index([*PAIR, "method"])
    records, times = [], []
    for n, opts in enumerate(design["conditions"]):
        print("Starting", n, opts, flush=True)
        tick = time.perf_counter()
        trips, states = [], []
        for case in design["incidents"]:
            data = json.loads((SCENARIOS / (case + ".json")).read_text())
            assert data["sha256"] == plan["sha256"] and data["incident"] == case
            fingerprint = json.dumps(data)
            for seed in design["seeds"]:
                key = dict(multiplier=opts["multiplier"], retained=opts["retained"],
                           incident=case, seed=seed)
                runs = paired_run(data, seed, METHODS, queue_policies=policies, **opts)
                assert json.dumps(data) == fingerprint
                assert len({metrics["input_sha256"] for _, metrics in runs.values()}) == 1
                for method, (rows, metrics) in runs.items():
                    assert [r["depart_min"] for r in rows] == data["seed_schedules_min"][str(seed)]
                    if method not in KM:
                        ref = original.loc[(*key.values(), method)]
                        assert ref.input_sha256 == metrics["input_sha256"]
                        for col, val in metrics.items():
                            if col not in ("runtime_s", "policy_ms", "input_sha256"):
                                assert abs(ref[col] - val) < 1e-7, (key, method, col)
                    records.append(dict(**key, method=method, **metrics))
                    trips.extend(dict(**key, method=method, **r) for r in rows)
                states.extend(dict(**key, **r) for r in fixed_states(data, opts, runs["status"][0], models))
        pd.DataFrame(trips).to_csv(out / f"trips_{n}.csv.gz", index=False, compression=GZIP)
        pd.DataFrame(states).to_csv(out / f"fixed_{n}.csv.gz", index=False, compression=GZIP)
        times.append(dict(index=n, **opts, seconds=time.perf_counter()-tick))
        print("Finished", n, times[-1]["seconds"], flush=True)
    pd.DataFrame(records).to_csv(out / "runs.csv", index=False)
    pd.DataFrame(times).to_csv(out / "conditions.csv", index=False)
    print("Total seconds including input checks, fitting, fixed states and export", time.perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
