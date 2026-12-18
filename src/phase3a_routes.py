"""Reconstruct archived traffic, score alternatives without changing any assignments."""
import gzip
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from day2_queue import Rates, Timeline, conditional_draws, projected_costs, queue_costs, hindsight
from day2_sim import Prediction, Traffic, best, scores, realized
from routing_v2 import Forecast, conditional_survival

STUDY = Path("reports/v2/day2/study01")
OUT = Path("reports/v3/diagnostics")
CONTRASTS = (("status", "oracle"), ("status", "v2"), ("v2", "oracle"))
EPS = 1e-7


def summary(first, second, gain):
    """Positive gain is seconds saved by the second choice on the same state."""
    change = first != second
    return dict(changes=int(change.sum()), beneficial=int((gain > EPS).sum()),
                harmful=int((gain < -EPS).sum()), neutral=int((change & (abs(gain) <= EPS)).sum()),
                saved_s=gain.sum(), positive_s=gain.clip(min=0).sum(),
                lost_s=-gain.clip(max=0).sum(), saves_ge_1s=int((gain >= 1).sum()))


def analyze(data, rows, opt):
    k = opt["retained"]
    queue = opt.get("queue", False)
    traffic = Traffic(data, opt["multiplier"], 1 if queue else k)
    forecast = Forecast(data["median_min"], opt["scale"])
    pred = Prediction(forecast, data["q50"], min(1., (data["hi"]-data["lo"])/300))
    D = data["simulated_clear_min"]
    a = traffic.edge
    rate = Rates(traffic.ambient[a]/60, traffic.cap[a]/60, k, opt.get("ramp_min", 0))
    timeline = Timeline(rate, D)
    assert traffic.up[0] is not None and all(x is None for x in traffic.up[1:])
    original = set(pairwise(data["paths"][0]))
    overlap = [len(original.intersection(pairwise(path)))/len(original.union(pairwise(path)))
               for path in data["paths"]]
    schedule = data["seed_schedules_min"][str(rows.seed.iloc[0])]
    # Fix other assignments, including any that later overtake the focal vehicle.
    entries = [(r.depart_min+r.entry_horizon_min, r.vehicle)
               for r in rows.itertuples() if r.route == 0]
    out = []
    for r in rows.itertuples():
        j, t = r.vehicle, schedule[r.vehicle]
        assert abs(t-r.depart_min) < 1e-10 and r.active == (t < D)
        s = traffic.snapshot(t, t < D)
        h, base = s.horizons[0], s.normal[0]
        bypass = best(s.normal[1:])+1
        detour = s.normal[bypass]-base
        if queue:
            v = timeline.observe(t)
            assert abs(v.backlog-r.observed_queue_veh) < 1e-6
            est = {m:queue_costs(m, s, v, pred, opt["nodes"]) for m in ("v2", "status")}
            est["oracle"] = projected_costs(s, v, (D,))
            low = projected_costs(s, v, (t,))[0] if s.active else est["oracle"][0]
            truth = hindsight(s, v, D, entries, j)
        else:
            est = {m:scores(m, s, pred) for m in ("v2", "status")}
            truth = est["oracle"] = realized(s, D)
            low = base
        if queue and r.method == "point":
            costs = queue_costs("point", s, v, pred, opt["nodes"])
        else:
            costs = est[r.method] if r.method in est else scores(r.method, s, pred)
        assert best(costs) == r.route and abs(costs[r.route]-r.score) < EPS, (r.method, j, costs, r.route, r.score)
        assert abs(truth[r.route]-r.travel_s) < EPS
        assert abs(s.normal[r.route]-r.normal_s) < EPS
        choices = {m:best(c) for m,c in est.items()}
        assert (r.route != choices["status"]) == r.same_state_diff
        if r.route == 0:
            assert abs(h-r.entry_horizon_min) < EPS
        status = est["status"][0]
        assert low <= est["oracle"][0]+EPS and est["oracle"][0] <= status+EPS
        # Bounds span instant observed restoration through indefinite persistence.
        if not s.active:
            region = "cleared"
        elif detour < 0:
            region = "bypass_faster_normally"
        elif status <= s.normal[bypass]:
            region = "stay_even_if_active"
        elif low > s.normal[bypass]:
            region = "bypass_even_if_cleared_now"
        else:
            region = "clearance_can_matter"
        item = dict(vehicle=j, age_min=t, active=s.active, chosen=r.route, chosen_realized_s=r.travel_s,
                    original_normal_s=base, bypass=bypass, bypass_s=s.normal[bypass],
                    detour_s=detour, original_eta_min=h, free_detour_s=s.free[bypass]-s.free[0],
                    predicted_remaining_median_min=conditional_draws(t, forecast, 1)[0]-t if s.active else 0,
                    actual_remaining_min=max(0., D-t), entry_active=t+h < D,
                    persistence=conditional_survival(t, h, forecast, s.active),
                    expected_extra_s=est["v2"][0]-base, status_extra_s=status-base,
                    instant_extra_s=low-base, oracle_extra_s=est["oracle"][0]-base,
                    original_realized_extra_s=truth[0]-base, original_realized_s=truth[0],
                    chosen_extra_s=r.extra_s, queue_veh=v.backlog if queue else None,
                    original_vc=s.max_vc[0], bypass_vc=s.max_vc[bypass], edge_jaccard=overlap[bypass],
                    load_to_discharge=rate.background/(rate.normal*k), region=region,
                    **{m+"_route":i for m,i in choices.items()})
        for f,g in CONTRASTS:
            item[f+"_"+g+"_gain_s"] = truth[choices[f]]-truth[choices[g]]
        out.append(item)
        if queue and r.route == 0:
            timeline.assign(t+h,j)
        traffic.assign(r.route)
        if queue:
            traffic.load[a] = traffic.ambient[a]
    return pd.DataFrame(out)


def execute():
    datasets = {p.stem: json.loads(p.read_text()) for p in (STUDY/"scenarios").glob("A-*.json")}
    effects, direct = [], []
    for design in sorted(STUDY.glob("*/design.json")):
        folder = design.parent
        name = folder.name
        columns = list(json.loads(design.read_text())["conditions"][0])
        keys = ["incident", "seed", *columns]
        runs = pd.read_csv(folder/"comparison.csv", float_precision="round_trip").set_index(keys)
        trips = pd.read_csv(folder/"trips.csv.gz", float_precision="round_trip")
        print(name, len(trips), flush=True)
        first = True
        with gzip.open(OUT/(name+"_vehicles.csv.gz"), "wt", compresslevel=3) as stream:
            for key, block in trips.groupby(keys, sort=False):
                params = dict(zip(columns,key[2:]))
                meta = dict(experiment=name, incident=key[0], seed=key[1],
                            **{**dict(queue=False,ramp_min=0.,nodes=0),**params})
                results = runs.loc[[key]].set_index("method")
                assert len(results)==7 and results.input_sha256.nunique()==1
                anchors = {}
                for method, group in block.groupby("method", sort=False):
                    assert group.vehicle.tolist()==list(range(100))
                    q = analyze(datasets[key[0]], group, params)
                    for col, value in reversed(list(dict(**meta, anchor=method).items())):
                        q.insert(0,col,value)
                    q.to_csv(stream, index=False, header=first, float_format="%.12g")
                    first = False
                    anchors[method] = q
                    for f,g in CONTRASTS:
                        tag = f+"_"+g
                        counts = summary(q[f+"_route"].values, q[g+"_route"].values, q[tag+"_gain_s"].values)
                        direct.append(dict(**meta, anchor=method, contrast=tag, **counts))
                for f,g in CONTRASTS:
                    tag = f+"_"+g
                    info = dict(**meta,contrast=tag)
                    for col in ("mean_travel_s", "total_delay_s"):
                        x,y = results.loc[f,col], results.loc[g,col]
                        info.update({f"first_{col}":x, f"second_{col}":y, f"delta_{col}":x-y,
                                     f"pct_{col}":100*(x-y)/x if x else np.nan})
                    assert abs(info["delta_mean_travel_s"]*100-info["delta_total_delay_s"]) < EPS
                    info["replay_changes"] = (anchors[f].chosen != anchors[g].chosen).sum()
                    for anchor in (f,g):
                        q = anchors[anchor]
                        counts = summary(q[f+"_route"].values,q[g+"_route"].values,q[tag+"_gain_s"].values)
                        info.update({anchor+"_state_"+k:v for k,v in counts.items()})
                    effects.append(info)
        pd.DataFrame(effects).to_csv(OUT/"value_by_pair.csv",index=False)
        pd.DataFrame(direct).to_csv(OUT/"direct_by_state.csv",index=False)


if __name__ == "__main__":
    execute()
