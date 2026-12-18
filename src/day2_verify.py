"""Independent trace reconciliation including FIFO waits in actual arrival order."""
import json
import math
import sys
from itertools import pairwise

import numpy as np
import pandas as pd

from day2_scenarios import ROOT, scenario
from day2_audit import digest
from run_us_routing_v2 import CACHE, PREDICTIONS, initialize_us_graph
import networkx as nx
import osmnx as ox
from shapely import Point
from day2_sim import METHODS

DISTANCE_ATOL_M = 1e-8


def check_geometry(rebuilt, saved):
    """Allow projection roundoff only for snap distance and individual tie distances."""
    actual = json.loads(json.dumps(rebuilt))
    for key, value in actual.items():
        expected = saved[key]
        if key == "snap_m":
            assert math.isclose(value, expected, rel_tol=0, abs_tol=DISTANCE_ATOL_M), key
        elif key == "ties_uv_m":
            for a, b in zip(value, expected, strict=True):
                assert a[:2] == b[:2] and len(a) == len(b) == 3, key
                assert math.isclose(a[2], b[2], rel_tol=0, abs_tol=DISTANCE_ATOL_M), key
        else:
            assert value == expected, key


def check_assignments(routes, reference):
    """Route indices are discrete, even when a trace array also stores seconds."""
    np.testing.assert_array_equal(routes, reference)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-7)


def check_waits(data, group, row):
    _, _, _, cap, bg = next(e for e in data["initial"] if e[:2] == data["edge"])
    clear = data["simulated_clear_min"]
    stop = clear+row.ramp_min
    rate = bg*row.multiplier/60
    normal = cap/60
    phases = [(0., clear, normal*row.retained),
              (clear, stop, normal*(1+row.retained)/2), (stop, np.inf, normal)]
    events = sorted((t+h, j, x) for j, t, h, x in
                    zip(group.vehicle, group.depart_min, group.entry_horizon_min, group.extra_s)
                    if np.isfinite(h))
    t0 = q = peak = 0.
    for t, _, wait in events+[(row.end_min, -1, None)]:
        for a, b, mu in phases:
            dt = max(0., min(t, b)-max(t0, a))
            q = max(0., q+(rate-mu)*dt)
            peak = max(peak, q)
        if wait is None:
            break
        # Integrating potential service over the reported wait must exhaust
        # precisely the workload ahead, even for a wait straddling clearance.
        service = sum(max(0., min(t+wait/60, b)-max(t, a))*mu for a, b, mu in phases)
        if abs(service-q) > 1e-6:
            raise AssertionError((data["incident"], row.seed, row.method, t, service, q))
        q += 1
        peak = max(peak, q)
        t0 = t
    close([q, peak, row.queue_in_veh, row.queue_out_veh],
          [0., row.queue_peak_veh, rate*row.end_min+len(events), row.queue_in_veh])
    return len(events)


def verify(study):
    total = entries = 0
    seen = {}
    scenarios = {f.stem: json.loads(f.read_text()) for f in (study/"scenarios").glob("A-*.json")}
    frame = pd.read_parquet(PREDICTIONS)
    hashes = {"graph": digest(CACHE), "predictions": digest(PREDICTIONS)}
    network = initialize_us_graph(ox.load_graphml(CACHE))[0]
    graph = ox.convert.to_digraph(ox.project_graph(network), weight="base_travel_time")
    edges = ox.graph_to_gdfs(nx.MultiDiGraph(graph), nodes=False).iloc[::-1]
    for incident, data in scenarios.items():
        assert data["sha256"] == hashes
        row = frame[frame.ID.eq(incident)].iloc[0]
        pt, _ = ox.projection.project_geometry(Point(row.struct_Start_Lng, row.struct_Start_Lat),
                                                to_crs=graph.graph["crs"])
        rebuilt = scenario(graph, edges, pt, row)
        check_geometry(rebuilt, data)
        close([data["simulated_clear_min"], data["median_min"], data["lo"], data["q50"], data["hi"]],
              [row.raw_duration_mins, row.pred_aft_time, row.cal_q10, row.pred_q50, row.cal_q90])
    print(len(scenarios), "scenarios rebuilt with reversed edge search order")
    for folder in sorted(study.iterdir()):
        if not (folder/"design.json").exists():
            continue
        design = json.loads((folder/"design.json").read_text())
        runs = pd.read_csv(folder/"comparison.csv")
        trips = pd.read_csv(folder/"trips.csv.gz")
        paired = pd.read_csv(folder/"paired.csv")
        keys = ["incident", "seed", *design["conditions"][0]]
        assert len(runs) == len(design["incidents"])*len(design["seeds"])*len(design["conditions"])*7
        assert len(runs) == len(paired)*7 and len(trips) == len(runs)*100
        assert (runs.groupby(keys).input_sha256.nunique() == 1).all()
        assert set(runs.method) == set(METHODS)
        assert not runs.duplicated(keys+["method"]).any()
        for field in ("mean_travel_s", "total_delay_s"):
            table = runs.pivot(index=keys, columns="method", values=field)
            delta = table.v2-table.status
            p = paired.set_index(keys).loc[table.index]
            close(delta, p["delta_"+field])
            close(100*delta/table.status, p["pct_"+field])
        for row, (_, g) in zip(runs.itertuples(index=False), trips.groupby(keys+["method"], sort=False),
                               strict=True):
            assert row.incident == g.incident.iloc[0] and row.method == g.method.iloc[0]
            data = scenarios[row.incident]
            base = {(u, v): t for u, v, t, *_ in data["initial"]}
            reference = sum(base[e] for e in pairwise(data["paths"][0]))
            close(g.depart_min, data["seed_schedules_min"][str(row.seed)])
            close(g.travel_s-reference, g.delay_s)
            close(g.travel_s-g.normal_s, g.extra_s)
            np.testing.assert_array_equal(g.vehicle, np.arange(row.vehicles))
            assert g.route.isin(range(len(data["paths"]))).all()
            np.testing.assert_array_equal(g.bypass, g.entry_horizon_min.isna().astype(int))
            assert g.same_state_diff.sum() == row.same_state_diff
            assert g.replay_diff.sum() == row.replay_diff
            close(g.extra_s[g.bypass.eq(1)], 0.)
            assert (g.regret_s >= -1e-8).all()
            close([g.travel_s.mean(), g.delay_s.sum(), np.percentile(g.travel_s, 95),
                   g.bypass.mean(), g.missed.mean(), g.unnecessary.mean(), g.regret_s.mean(),
                   g.same_state_diff.sum(), g.replay_diff.sum()],
                  [row.mean_travel_s, row.total_delay_s, row.p95_s, row.diversion_rate,
                   row.missed_rate, row.unnecessary_rate, row.mean_regret_s,
                   row.same_state_diff, row.replay_diff])
            if hasattr(row, "queue"):
                entries += check_waits(data, g, row)
            key = (row.input_sha256, row.method)
            values = g[["route", "travel_s", "score"]].to_numpy()
            if key in seen:
                check_assignments(values[:, 0], seen[key][:, 0])
                close(values[:, 1:], seen[key][:, 1:])
            seen[key] = values
        total += len(runs)
        print(folder.name, len(runs), "replays OK")
    print(total, "replays,", total*100, "trips,", entries, "FIFO waits verified")


if __name__ == "__main__":
    verify(ROOT/sys.argv[1])
