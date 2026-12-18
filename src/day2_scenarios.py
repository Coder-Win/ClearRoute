"""Freeze the sampling frame and all route-relevant exogenous inputs once."""
import json
import platform
import sys
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

import geopandas as gp
import networkx as nx
import osmnx as ox
import pandas as pd

from dallas_matching import match, observation
from day2_audit import audit, digest
from routing_v2 import departures
from run_us_routing_v2 import (CACHE, PREDICTIONS, initialize_us_graph, exposed_od,
                               generate_diverse_k_paths)

SEEDS = [42, 43, 44, 45, 46]
ROOT = Path("reports/v2/day2")


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def scenario(graph, edges, point, row):
    road, direction = observation(row.Description)
    edge, dist, ties = match(graph, point, road, direction, edges)
    origin, dest = exposed_od(graph, edge)
    paths = generate_diverse_k_paths(graph, origin, dest, edge, k=5)
    if edge not in pairwise(paths[0]) or all(edge in pairwise(p) for p in paths):
        raise ValueError("missing exposed original or feasible bypass")
    used = sorted({uv for p in paths for uv in pairwise(p)})
    initial = [[int(u), int(v), *[float(graph[u][v][k]) for k in
                ("base_travel_time", "max_capacity", "ambient_load")]] for u, v in used]
    return dict(incident=row.ID, lon=row.struct_Start_Lng, lat=row.struct_Start_Lat,
                road=road, direction=direction, snap_m=dist, ties_uv_m=ties,
                edge=edge, origin=int(origin), destination=int(dest),
                paths=[list(map(int, path)) for path in paths], ambient_seed=42,
                initial_columns=["u", "v", "free_s", "capacity_vph", "ambient_vph"],
                initial=initial, initial_queue_vehicles=0, seed_schedules_min={
                    str(seed): departures(seed, 100, 120) for seed in SEEDS})


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=False)
    save(folder/"forecast_audit.json", audit())
    raw, _ = initialize_us_graph(ox.load_graphml(CACHE))
    graph = ox.convert.to_digraph(ox.project_graph(raw), weight="base_travel_time")
    edges = ox.graph_to_gdfs(nx.MultiDiGraph(graph), nodes=False)
    frame = pd.read_parquet(PREDICTIONS).sort_values("ID").reset_index(drop=True)
    points = gp.GeoSeries(gp.points_from_xy(frame.struct_Start_Lng, frame.struct_Start_Lat),
                          crs=4326).to_crs(graph.graph["crs"])
    x, y, X, Y = edges.total_bounds
    inside = points.x.between(x-100, X+100) & points.y.between(y-100, Y+100)
    versions = {k: version(k) for k in ("osmnx", "networkx", "numpy", "pandas", "scipy",
                                        "pyarrow", "pyproj", "geopandas", "shapely", "matplotlib")}
    versions["python"] = platform.python_version()
    hashes = {"graph": digest(CACHE), "predictions": digest(PREDICTIONS)}
    accepted, log = [], []
    for i, row in enumerate(frame.itertuples(index=False)):
        reason = "outside projected graph bounds plus 100 m"
        if inside[i]:
            try:
                data = scenario(graph, edges, points[i], row)
                if row.event_observed != 1:
                    raise ValueError("censored outcome unavailable")
            except (ValueError, nx.NetworkXNoPath) as exc:
                reason = str(exc)
            else:
                reason = "eligible"
                accepted.append(row.ID)
                data.update(versions=versions, sha256=hashes, median_min=row.pred_aft_time,
                            q50=row.pred_q50, lo=row.cal_q10, hi=row.cal_q90,
                            scale=0.82, simulated_clear_min=row.raw_duration_mins)
                save(folder/(row.ID+".json"), data)
        log.append((row.ID, reason))
    pd.DataFrame(log, columns=["incident", "selection"]).to_csv(folder/"selection.csv", index=False)
    # Pilot includes the Day 1 case for continuity. Expansion follows lexical ID.
    accepted.sort(key=lambda k: (k != "A-4841366", k))
    plan = dict(eligible=accepted, pilot=accepted[:3], expanded=accepted[:10], seeds=SEEDS,
                pilot_seeds=SEEDS[:3], vehicles=100, window_min=120,
                capacity_retained=[0.35, 0.65], ambient_multipliers=[1.0, 0.75, 1.25],
                scale=0.82, scale_sensitivity=0.72, zero_observation_lag=True,
                reference="status", clearance_proxy="reported event duration",
                graph=str(CACHE.name), predictions=str(PREDICTIONS.name), sha256=hashes)
    save(folder/"plan.json", plan)
    print(plan)
    print(pd.DataFrame(log)[1].value_counts())


if __name__ == "__main__":
    prepare(ROOT/sys.argv[1]/"scenarios")
