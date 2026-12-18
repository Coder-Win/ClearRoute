"""Run one offline Dallas scenario from stored test predictions."""

import argparse
import csv
import json
import tempfile
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from statistics import fmean

import networkx as nx
import osmnx as ox
import pandas as pd
from shapely import Point

import routing_v2 as model
from dallas_matching import match
from run_us_routing_evaluation import generate_diverse_k_paths
from us_graph_initialization import initialize_us_graph

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cache/osm_us_32p7732_m96p7849_2500m.graphml"
PREDICTIONS = ROOT / "reports/reliability/calibrated_test_predictions.parquet"


def load_case(incident_id):
    columns = ["ID", "struct_Start_Lat", "struct_Start_Lng", "pred_aft_time",
               "raw_duration_mins", "event_observed"]
    rows = pd.read_parquet(PREDICTIONS, columns=columns, filters=[("ID", "=", incident_id)])
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one prediction for {incident_id}")
    row = rows.iloc[0]
    if row.event_observed != 1:
        raise ValueError("Censored record has no exact simulated clearance")
    location = Point(row.struct_Start_Lng, row.struct_Start_Lat)
    return location, model.Forecast(float(row.pred_aft_time)), float(row.raw_duration_mins)


def exposed_od(graph, incident):
    """Choose a long synthetic trip whose free-flow shortest path uses this edge."""
    u, v = incident
    weight = "base_travel_time"
    times, paths = nx.single_source_dijkstra(graph.reverse(copy=False), v, weight=weight)
    origins = [n for n, p in paths.items() if len(p) > 1 and p[1] == u]
    if not origins:
        raise ValueError("Matched edge is dominated by another path")
    origin = max(origins, key=times.get)
    times, paths = nx.single_source_dijkstra(graph, origin, weight=weight)
    destinations = [n for n, p in paths.items() if incident in pairwise(p)]
    if not destinations:
        raise ValueError("No exposed shortest path from selected origin")
    return origin, max(destinations, key=times.get)


def build_scenario(location):
    # Read the local cache directly, with no download or cache-write fallback.
    multi, _ = initialize_us_graph(ox.load_graphml(CACHE))
    graph = ox.convert.to_digraph(ox.project_graph(multi), weight="base_travel_time")
    point, _ = ox.projection.project_geometry(location, to_crs=graph.graph["crs"])
    incident, distance_m, _ = match(graph, point)
    origin, dest = exposed_od(graph, incident)
    paths = generate_diverse_k_paths(graph, origin, dest, incident, k=5)
    if incident not in pairwise(paths[0]) or all(incident in pairwise(p) for p in paths):
        raise ValueError("Scenario needs an exposed original route and a bypass")
    return graph, paths, incident, float(distance_m)


def write_trace(path, trips):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["vehicle", "depart_min", "active_at_departure", "route",
                         "normal_s", "eta_min", "entry_min", "p_active_at_entry",
                         "extra_if_active_s", "expected_s", "chosen", "realized_s"])
        for vehicle, trip in enumerate(trips):
            decision = trip.decision
            for i, route in enumerate(decision.routes):
                chosen = i == decision.chosen
                entry = None if route.eta_min is None else trip.depart_min + route.eta_min
                writer.writerow([vehicle, trip.depart_min, trip.active_at_departure, i,
                                 route.normal_s, route.eta_min, entry, decision.probabilities[i],
                                 route.extra_s, decision.costs_s[i], chosen,
                                 trip.realized_s if chosen else None])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incident-id", default="A-4841366")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vehicles", type=int, default=100)
    parser.add_argument("--window-min", type=float, default=120)
    args = parser.parse_args()

    demand = model.departures(args.seed, args.vehicles, args.window_min)
    location, forecast, clear_min = load_case(args.incident_id)
    graph, paths, incident, distance_m = build_scenario(location)
    trips = model.simulate(graph, paths, incident, forecast, demand, clear_min=clear_min)
    free_flow_s = nx.path_weight(graph, paths[0], "base_travel_time")
    metrics = {
        "mean_travel_s": fmean(t.realized_s for t in trips),
        "total_delay_vs_free_flow_s": sum(t.realized_s - free_flow_s for t in trips),
        "fraction_off_original": fmean(t.decision.chosen != 0 for t in trips),
    }
    manifest = {
        **vars(args), **metrics, "free_flow_s": free_flow_s,
        "graph": str(CACHE.relative_to(ROOT)), "predictions": str(PREDICTIONS.relative_to(ROOT)),
        "location_lon_lat": [location.x, location.y], "edge": incident,
        "street": graph.edges[incident].get("name"), "snap_distance_m": distance_m,
        "paths": paths, "forecast": asdict(forecast), "median_source": "pred_aft_time",
        "distribution": "log-logistic", "simulated_clear_min": clear_min,
        "clearance_proxy": "reported event duration", "observation_lag_min": 0,
        "demand": "sorted independent uniform departures from onset",
        "ambient_seed": 42, "flow_increment_vph": model.FLOW_VPH,
        "relaxation_min": model.RELAXATION_MIN, "capacity_retained": model.CAPACITY_RETAINED,
        "bpr_alpha": model.BPR_ALPHA, "bpr_beta": model.BPR_BETA, "max_vc": model.MAX_VC,
    }
    root = ROOT / "reports/v2"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"v2-seed{args.seed}-", dir=root))
    (folder / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8")
    write_trace(folder / "routes.csv", trips)
    print(folder.relative_to(ROOT))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
