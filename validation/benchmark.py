"""Offline paired benchmark on frozen policy histories. No root finding in this file."""
import argparse
import json
import platform
import sys
from math import inf
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from day2_queue import Rates, Timeline, at_entry, projected_costs, queue_costs
from day2_sim import Traffic, best, Prediction
from phase3b_survival import KaplanMeier, Forecast, forecast_costs

BASE = Path("reports/v3/phase3b_empirical")
SCENARIOS = Path("reports/v2/day2/study01/scenarios")
METHODS = ("status", "v2", "KM-Global", "KM-Recent")


def bounds(s, view):
    """Same ordered tests as check.screen, returning None for an unresolved choice."""
    if not s.active:
        return best(projected_costs(s, view, (view.observed_clear,)))
    assert s.horizons[0] is not None and all(h is None for h in s.horizons[1:])
    bypass = best(s.normal[1:]) + 1
    if projected_costs(s, view, (inf,))[0] <= s.normal[bypass]:
        return 0
    if projected_costs(s, view, (s.t,))[0] > s.normal[bypass]:
        return bypass
    return None


def ordinary(s, view, method, pred, model, nodes):
    if model is not None:
        return best(forecast_costs(s, view, model))
    return best(queue_costs(method, s, view, pred, nodes))


def screened(s, view, method, pred, model, nodes):
    answer = bounds(s, view)
    return ordinary(s, view, method, pred, model, nodes) if answer is None else answer


def restore(data, condition, seed, rows):
    """Replay past assignments outside timing. The policy sees only Snapshot and View."""
    traffic = Traffic(data, condition.multiplier, 1.)
    edge = traffic.edge
    assert traffic.up[0] is not None and all(h is None for h in traffic.up[1:])
    rates = Rates(traffic.ambient[edge]/60, traffic.cap[edge]/60,
                  condition.retained, condition.ramp_min)
    clock = Timeline(rates, data["simulated_clear_min"])
    pred = Prediction(Forecast(data["median_min"], condition.scale), data["q50"],
                      min(1., (data["hi"] - data["lo"])/300))
    schedule = data["seed_schedules_min"][str(seed)]
    assert len(rows) == len(schedule) == 100
    for j, (r,t) in enumerate(zip(rows.itertuples(), schedule, strict=True)):
        s = traffic.snapshot(t, t < clock.clear)
        v = clock.observe(t)
        assert r.vehicle == j and r.depart_min == t and r.active == s.active
        assert abs(r.observed_queue_veh - v.backlog) < 1e-6
        assert abs(r.normal_s - s.normal[r.route]) < 1e-7
        assert v.observed_clear is None if s.active else v.observed_clear <= t
        yield s, v, pred, r.route
        if r.route == 0:
            clock.assign(t + s.horizons[0], j)
        traffic.assign(r.route)
        traffic.load[edge] = traffic.ambient[edge]


def batch(fn, states, method, model, nodes):
    return [fn(s, v, method, pred, model, nodes) for s, v, pred in states]


def measure(states, expected, method, model, nodes, index, trials):
    active = [(s, v) for s, v, _ in states if s.active]
    # Two interleaved warm-up runs per method/condition, each spanning all 50 pairs.
    for offset in (0, 1):
        for fn in (ordinary, screened):
            assert batch(fn, states[offset::25], method, model, nodes) == expected[offset::25]
    answers = [bounds(s, v) for s, v in active]
    stay = answers.count(0)
    sensitive = answers.count(None)
    # KM already avoids summation when both extremes give identical waits.
    if model is not None:
        def waits_differ(s, v):
            entry = s.t + s.horizons[0]
            def wait(d):
                return v.rates.wait_s(at_entry(v, s.t, entry, d), entry, d)
            return wait(inf) != wait(s.t)
        distributions = sum(waits_differ(s, v) for s, v in active)
    else:
        distributions = len(active) if method == "v2" else 0
    counts = dict(condition=index, policy=method, decisions=len(states), active=len(active),
                  cleared=len(states)-len(active), stay=stay, divert=len(active)-stay-sensitive,
                  sensitive=sensitive, active_calls_avoided=len(active)-sensitive,
                  forecasts_avoided=0 if method=="status" else len(active)-sensitive,
                  distributions_before=distributions,
                  distributions_after=0 if method=="status" else sensitive)
    times = []
    for trial in range(1, trials+1):
        order = (ordinary, screened) if (trial+index)%2 else (screened, ordinary)
        row = dict(condition=index, policy=method, trial=trial, first=order[0].__name__)
        for fn in order:
            start = perf_counter_ns()
            got = batch(fn, states, method, model, nodes)
            elapsed = perf_counter_ns()-start
            assert got == expected, (method,index,trial,fn.__name__)
            row[fn.__name__+"_ns"] = elapsed
        # Standalone overhead diagnostic. Already included in screened_ns.
        start = perf_counter_ns()
        result = [bounds(s,v) for s,v in active]
        row["active_screen_ns"] = perf_counter_ns()-start
        assert result == answers
        times.append(row)
    return counts, times


def run(replay, out, trials):
    if not __debug__ or trials < 2:
        raise ValueError("Use assertions and at least two paired trials")
    out.mkdir(parents=True, exist_ok=False)
    ref = pd.read_csv(replay/"summary.csv").set_index(["condition","policy"])
    train = pd.read_csv(BASE/"training_followup.csv.gz", float_precision="round_trip")
    km = {name: KaplanMeier(df.follow_min, df.event) for name,df in
          [("KM-Global",train), ("KM-Recent",train[train.recent])]}
    data = {p.stem:json.loads(p.read_text()) for p in SCENARIOS.glob("A-*.json")}
    info = dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
                pandas=pd.__version__, timer="perf_counter_ns", trials=trials,
                warmups=2, states_per_warmup=200, history="each policy's saved assignments")
    (out/"environment.json").write_text(json.dumps(info, indent=2))
    counts, timings = [], []
    for c in pd.read_csv(BASE/"conditions.csv").itertuples(index=False):
        trips = pd.read_csv(BASE/f"trips_{c.index}.csv.gz", float_precision="round_trip")
        for method in METHODS:
            states, expected = [], []
            for (case,seed), rows in trips[trips.method == method].groupby(["incident","seed"]):
                for s,v,pred,route in restore(data[case], c, seed, rows):
                    states.append((s,v,pred))
                    expected.append(route)
            assert len(states) == 5000
            count, times = measure(states, expected, method, km.get(method), c.nodes, c.index, trials)
            for k in ("stay","divert","sensitive","cleared"):
                assert count[k] == ref.loc[(c.index,method),k]
            counts.append(count)
            timings.extend(times)
            print("Matched",c.index,method,len(states),"decisions",trials,"pairs",flush=True)
        pd.DataFrame(counts).to_csv(out/"counts.csv",index=False)
        pd.DataFrame(timings).to_csv(out/"timings.csv",index=False)
    assert len(counts)==24
    totals = pd.DataFrame(timings).groupby(["policy","trial"], sort=False)[
        ["ordinary_ns","screened_ns","active_screen_ns"]].sum()/1e9
    totals.columns = ["ordinary_s","screened_s","active_screen_s"]
    totals["saved_s"] = totals.ordinary_s-totals.screened_s
    totals["saved_pct"] = 100*totals.saved_s/totals.ordinary_s
    totals.to_csv(out/"trials.csv")
    result = pd.DataFrame(counts).drop(columns="condition").groupby("policy",sort=False).sum()
    for method, group in totals.groupby(level=0):
        for col in totals:
            result.loc[method,"median_"+col] = group[col].median()
        for col in ("ordinary_s","screened_s","active_screen_s"):
            result.loc[method,"total_"+col] = group[col].sum()
        result.loc[method,"faster_trials"] = int((group.saved_s > 0).sum())
    result.to_csv(out/"summary.csv")
    print(result.to_string())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("replay",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--trials",type=int,default=4)
    args = parser.parse_args()
    run(args.replay,args.out,args.trials)
