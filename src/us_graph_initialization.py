# import json
# import time
# from pathlib import Path

# import matplotlib.pyplot as plt
# import networkx as nx
# import numpy as np
# import osmnx as ox
# import pandas as pd

# PROJECT_ROOT = Path(__file__).resolve().parent.parent
# REL_DIR = PROJECT_ROOT / "reports" / "reliability"
# CACHE_DIR = PROJECT_ROOT / "data" / "cache"
# OUT_DIR = PROJECT_ROOT / "reports" / "routing" / "us_eval"

# DEFAULT_US_CENTER = (25.7743, -80.1937)
# DEFAULT_US_CITY = "Miami_I95_Corridor"
# GRAPH_RADIUS_M = 2500
# SEED = 42

# US_LANE_CAPACITY_VPH = {
#     "motorway": 2000.0,
#     "motorway_link": 1600.0,
#     "trunk": 1800.0,
#     "trunk_link": 1400.0,
#     "primary": 1400.0,
#     "primary_link": 1100.0,
#     "secondary": 1000.0,
#     "secondary_link": 850.0,
#     "tertiary": 800.0,
#     "tertiary_link": 700.0,
#     "residential": 500.0,
#     "unclassified": 600.0,
# }

# US_DEFAULT_LANES = {
#     "motorway": 4,
#     "motorway_link": 2,
#     "trunk": 3,
#     "primary": 3,
#     "secondary": 2,
#     "tertiary": 2,
#     "residential": 1,
# }

# US_AMBIENT_UTILIZATION = {
#     "motorway": (0.48, 0.62),
#     "motorway_link": (0.42, 0.56),
#     "trunk": (0.42, 0.55),
#     "primary": (0.34, 0.48),
#     "secondary": (0.24, 0.38),
#     "tertiary": (0.16, 0.28),
#     "residential": (0.06, 0.14),
# }


# def _add_speeds_and_times(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
#     if hasattr(ox, "routing") and hasattr(ox.routing, "add_edge_speeds"):
#         G = ox.routing.add_edge_speeds(G)
#         G = ox.routing.add_edge_travel_times(G)
#     else:
#         G = ox.add_edge_speeds(G)
#         G = ox.add_edge_travel_times(G)
#     return G


# def _first_val(val):
#     if isinstance(val, list):
#         return val[0] if val else None
#     return val


# def _parse_lanes(val, hw_type: str) -> int:
#     raw = _first_val(val)
#     if raw is not None:
#         try:
#             parsed = int(float(str(raw).split(";")[0].strip()))
#             if 1 <= parsed <= 8:
#                 return parsed
#         except (ValueError, TypeError):
#             pass
#     return US_DEFAULT_LANES.get(hw_type, 2)


# def select_real_us_incident() -> dict:
#     cal_path = REL_DIR / "calibrated_test_predictions.parquet"
#     gate_path = REL_DIR / "reliability_gate_test_results.parquet"

#     fallback = {
#         "incident_id": "US-TEST-MIAMI-I95",
#         "city_tag": DEFAULT_US_CITY,
#         "lat": DEFAULT_US_CENTER[0],
#         "lng": DEFAULT_US_CENTER[1],
#         "actual_duration_min": 42.0,
#         "pred_q10_min": 18.0,
#         "pred_q50_min": 44.5,
#         "pred_q90_min": 96.0,
#         "aft_scale": 0.68,
#         "gate_status": "PREDICT",
#         "source": "fallback_miami_corridor",
#     }

#     if not cal_path.exists():
#         return fallback

#     df = pd.read_parquet(cal_path)
#     if gate_path.exists():
#         gdf = pd.read_parquet(gate_path)
#         status_col = next(
#             (c for c in ["status", "gate_status", "reliability_status"] if c in gdf.columns),
#             None,
#         )
#         if status_col and len(gdf) == len(df):
#             df["_status"] = gdf[status_col].astype(str).str.upper()
#         else:
#             df["_status"] = "PREDICT"
#     else:
#         df["_status"] = "PREDICT"

#     lat_col = next((c for c in ["struct_Start_Lat", "Start_Lat", "lat"] if c in df.columns), None)
#     lng_col = next((c for c in ["struct_Start_Lng", "Start_Lng", "lng"] if c in df.columns), None)
#     dur_col = next(
#         (c for c in ["raw_duration_mins", "duration", "true_duration_min"] if c in df.columns),
#         None,
#     )
#     q50_col = next((c for c in ["pred_q50", "pred_duration"] if c in df.columns), None)
#     q10_col = next((c for c in ["cal_q10", "q10_cal", "pred_q10"] if c in df.columns), None)
#     q90_col = next((c for c in ["cal_q90", "q90_cal", "pred_q90"] if c in df.columns), None)

#     if not all([lat_col, lng_col, dur_col, q50_col]):
#         return fallback

#     cand = df[
#         (df["_status"] == "PREDICT")
#         & (pd.to_numeric(df[dur_col], errors="coerce").between(30.0, 75.0))
#         & (pd.to_numeric(df[q50_col], errors="coerce").between(25.0, 80.0))
#         & (pd.to_numeric(df[lat_col], errors="coerce").between(25.5, 42.5))
#         & (pd.to_numeric(df[lng_col], errors="coerce").between(-122.5, -73.5))
#     ].copy()

#     if cand.empty:
#         return fallback

#     miami_box = cand[
#         cand[lat_col].between(25.70, 25.86) & cand[lng_col].between(-80.26, -80.14)
#     ]
#     austin_box = cand[
#         cand[lat_col].between(30.22, 30.35) & cand[lng_col].between(-97.78, -97.69)
#     ]
#     dallas_box = cand[
#         cand[lat_col].between(32.74, 32.86) & cand[lng_col].between(-96.85, -96.74)
#     ]

#     if not miami_box.empty:
#         pool, tag = miami_box.copy(), "Miami_US_Test"
#     elif not austin_box.empty:
#         pool, tag = austin_box.copy(), "Austin_US_Test"
#     elif not dallas_box.empty:
#         pool, tag = dallas_box.copy(), "Dallas_US_Test"
#     else:
#         pool, tag = cand.copy(), "US_Accidents_Test"

#     pool["_err"] = (
#         pd.to_numeric(pool[dur_col], errors="coerce")
#         - pd.to_numeric(pool[q50_col], errors="coerce")
#     ).abs()
#     row = pool.sort_values("_err").iloc[0]

#     q10_val = float(row[q10_col]) if q10_col and pd.notna(row[q10_col]) else 18.0
#     q50_val = float(row[q50_col])
#     q90_val = float(row[q90_col]) if q90_col and pd.notna(row[q90_col]) else max(q50_val * 2.1, 90.0)
#     inc_id = str(row["ID"]) if "ID" in row.index else f"{tag}_ROW0"

#     return {
#         "incident_id": inc_id,
#         "city_tag": tag,
#         "lat": round(float(row[lat_col]), 6),
#         "lng": round(float(row[lng_col]), 6),
#         "actual_duration_min": round(float(row[dur_col]), 2),
#         "pred_q10_min": round(max(1.0, q10_val), 2),
#         "pred_q50_min": round(q50_val, 2),
#         "pred_q90_min": round(q90_val, 2),
#         "aft_scale": 0.68,
#         "gate_status": "PREDICT",
#         "source": "calibrated_test_predictions.parquet",
#     }


# def load_or_download_us_graph(lat: float, lng: float, radius_m: int = GRAPH_RADIUS_M) -> tuple[nx.MultiDiGraph, Path]:
#     CACHE_DIR.mkdir(parents=True, exist_ok=True)
#     lat_str = f"{lat:.4f}".replace(".", "p").replace("-", "m")
#     lng_str = f"{lng:.4f}".replace(".", "p").replace("-", "m")
#     cache_path = CACHE_DIR / f"osm_us_{lat_str}_{lng_str}_{radius_m}m.graphml"

#     if cache_path.exists():
#         print(f"[CACHE] Loading local US OSM graph from {cache_path}...")
#         G = ox.load_graphml(cache_path)
#     else:
#         print(f"[OSM] Downloading US drive graph around ({lat}, {lng}), radius={radius_m}m...")
#         G = ox.graph_from_point((lat, lng), dist=radius_m, network_type="drive", simplify=True)
#         largest_scc = max(nx.strongly_connected_components(G), key=len)
#         G = G.subgraph(largest_scc).copy()
#         ox.save_graphml(G, cache_path)
#         print(f"[CACHE] Saved US OSM graph to {cache_path}")

#     return G, cache_path


# def initialize_us_graph(G: nx.MultiDiGraph) -> tuple[nx.MultiDiGraph, pd.DataFrame]:
#     t0 = time.perf_counter()
#     G = _add_speeds_and_times(G)
#     rng = np.random.default_rng(SEED)

#     records = []
#     for u, v, k, data in G.edges(keys=True, data=True):
#         hw_raw = str(_first_val(data.get("highway", "residential")) or "residential")
#         lanes = _parse_lanes(data.get("lanes"), hw_raw)
#         cap_per_lane = US_LANE_CAPACITY_VPH.get(hw_raw, 600.0)
#         max_cap = round(lanes * cap_per_lane, 1)

#         lo, hi = US_AMBIENT_UTILIZATION.get(hw_raw, (0.10, 0.22))
#         ambient_ratio = float(rng.uniform(lo, hi))
#         ambient_load = round(max_cap * ambient_ratio, 2)

#         length_m = float(data.get("length", 100.0))
#         speed_kph = float(data.get("speed_kph", 40.0))
#         base_tt = float(data.get("travel_time", length_m / max(speed_kph / 3.6, 1.0)))

#         data["highway_clean"] = hw_raw
#         data["parsed_lanes"] = lanes
#         data["max_capacity"] = max_cap
#         data["ambient_load"] = ambient_load
#         data["current_load"] = ambient_load
#         data["base_travel_time"] = base_tt
#         data["travel_time"] = base_tt

#         records.append(
#             {
#                 "u": u,
#                 "v": v,
#                 "key": k,
#                 "name": str(_first_val(data.get("name", "")) or "Unnamed"),
#                 "highway": hw_raw,
#                 "length": round(length_m, 2),
#                 "speed_kph": round(speed_kph, 2),
#                 "travel_time": round(base_tt, 2),
#                 "parsed_lanes": lanes,
#                 "max_capacity": max_cap,
#                 "ambient_load": ambient_load,
#                 "current_load": ambient_load,
#             }
#         )

#     elapsed_ms = (time.perf_counter() - t0) * 1000.0
#     print(f"[OUTPUT] Initialized dynamic state & US ambient traffic on {G.number_of_edges()} edges in {elapsed_ms:.1f} ms.")
#     return G, pd.DataFrame(records)


# def save_baseline_map(G: nx.MultiDiGraph, incident: dict, out_path: Path) -> None:
#     fig, ax = plt.subplots(figsize=(9, 9), dpi=180)
#     for u, v, data in G.edges(data=True):
#         x1, y1 = G.nodes[u]["x"], G.nodes[u]["y"]
#         x2, y2 = G.nodes[v]["x"], G.nodes[v]["y"]
#         ratio = float(data["current_load"]) / max(float(data["max_capacity"]), 1.0)
#         if ratio >= 0.50:
#             color, lw = "#e67e22", 1.8
#         elif ratio >= 0.30:
#             color, lw = "#f1c40f", 1.3
#         else:
#             color, lw = "#2ecc71", 0.9
#         ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, alpha=0.85)

#     ax.scatter(
#         [incident["lng"]],
#         [incident["lat"]],
#         c="#c0392b",
#         s=110,
#         zorder=5,
#         marker="X",
#         label=f"US Incident ({incident['incident_id']})",
#     )
#     ax.set_title(
#         f"US Baseline OSM Road Network & Ambient Load ({incident['city_tag']})",
#         fontweight="bold",
#     )
#     ax.set_xlabel("Longitude")
#     ax.set_ylabel("Latitude")
#     ax.legend(loc="upper right")
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=180)
#     plt.close(fig)


# def main() -> None:
#     OUT_DIR.mkdir(parents=True, exist_ok=True)
#     incident = select_real_us_incident()

#     print("\n--- [US SUB-MODULE 6.1] Selected Real US-Accidents Test Incident ---")
#     for k, v in incident.items():
#         print(f"  {k}: {v}")

#     G, cache_path = load_or_download_us_graph(incident["lat"], incident["lng"], GRAPH_RADIUS_M)
#     print(f"[OUTPUT] US Graph ready with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

#     G, edge_df = initialize_us_graph(G)
#     incident["graph_cache_path"] = str(cache_path)

#     meta_path = OUT_DIR / "selected_us_incident.json"
#     meta_path.write_text(json.dumps(incident, indent=2), encoding="utf-8")

#     csv_path = OUT_DIR / "initialized_edge_matrix.csv"
#     edge_df.to_csv(csv_path, index=False)

#     print("\n[OUTPUT] US Edge Matrix Preview (Top 5 High-Capacity Arterials):")
#     print("-" * 100)
#     preview = edge_df.sort_values("max_capacity", ascending=False).head(5)
#     print(
#         preview[
#             ["u", "v", "name", "highway", "length", "speed_kph", "parsed_lanes", "max_capacity", "current_load"]
#         ].to_string(index=False)
#     )
#     print("-" * 100)
#     print(f"[OUTPUT] Full US Edge Matrix saved to {csv_path}")

#     map_path = OUT_DIR / "baseline_osm_graph.png"
#     save_baseline_map(G, incident, map_path)
#     print(f"[OUTPUT] US Baseline Street Map saved to {map_path}")
#     print("\n[SUCCESS] US Sub-Module 6.1 Complete.")


# if __name__ == "__main__":
#     main()

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REL_DIR = PROJECT_ROOT / "reports" / "reliability"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
OUT_DIR = PROJECT_ROOT / "reports" / "routing" / "us_eval"

DEFAULT_US_CENTER = (32.802733, -96.783864)
DEFAULT_US_CITY = "Dallas_US_Test"
GRAPH_RADIUS_M = 2500
SEED = 42

US_LANE_CAPACITY_VPH = {
    "motorway": 2000.0,
    "motorway_link": 1600.0,
    "trunk": 1800.0,
    "trunk_link": 1400.0,
    "primary": 1400.0,
    "primary_link": 1100.0,
    "secondary": 1000.0,
    "secondary_link": 850.0,
    "tertiary": 800.0,
    "tertiary_link": 700.0,
    "residential": 500.0,
    "unclassified": 600.0,
}

US_DEFAULT_LANES = {
    "motorway": 4,
    "motorway_link": 2,
    "trunk": 3,
    "primary": 3,
    "secondary": 2,
    "tertiary": 2,
    "residential": 1,
}

US_AMBIENT_UTILIZATION = {
    "motorway": (0.48, 0.62),
    "motorway_link": (0.42, 0.56),
    "trunk": (0.42, 0.55),
    "primary": (0.34, 0.48),
    "secondary": (0.24, 0.38),
    "tertiary": (0.16, 0.28),
    "residential": (0.06, 0.14),
}


def _add_speeds_and_times(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    if hasattr(ox, "routing") and hasattr(ox.routing, "add_edge_speeds"):
        G = ox.routing.add_edge_speeds(G)
        G = ox.routing.add_edge_travel_times(G)
    else:
        G = ox.add_edge_speeds(G)
        G = ox.add_edge_travel_times(G)
    return G


def _first_val(val):
    if isinstance(val, list):
        return val[0] if val else None
    return val


def _parse_lanes(val, hw_type: str) -> int:
    raw = _first_val(val)
    if raw is not None:
        try:
            parsed = int(float(str(raw).split(";")[0].strip()))
            if 1 <= parsed <= 8:
                return parsed
        except (ValueError, TypeError):
            pass
    return US_DEFAULT_LANES.get(hw_type, 2)


def select_real_us_incident() -> dict:
    cal_path = REL_DIR / "calibrated_test_predictions.parquet"
    gate_path = REL_DIR / "reliability_gate_test_results.parquet"

    fallback = {
        "incident_id": "US-TEST-DALLAS-FALLBACK",
        "city_tag": DEFAULT_US_CITY,
        "lat": DEFAULT_US_CENTER[0],
        "lng": DEFAULT_US_CENTER[1],
        "actual_duration_min": 60.0,
        "pred_q10_min": 28.0,
        "pred_q50_min": 72.5,
        "pred_q90_min": 210.0,
        "abs_error_min": 12.5,
        "aft_scale": 0.68,
        "gate_status": "PREDICT",
        "selection_policy": "fallback",
        "source": "fallback_dallas_corridor",
    }

    if not cal_path.exists():
        return fallback

    df = pd.read_parquet(cal_path)
    if gate_path.exists():
        gdf = pd.read_parquet(gate_path)
        status_col = next(
            (c for c in ["status", "gate_status", "reliability_status"] if c in gdf.columns),
            None,
        )
        if status_col and len(gdf) == len(df):
            df["_status"] = gdf[status_col].astype(str).str.upper()
        else:
            df["_status"] = "PREDICT"
    else:
        df["_status"] = "PREDICT"

    lat_col = next((c for c in ["struct_Start_Lat", "Start_Lat", "lat"] if c in df.columns), None)
    lng_col = next((c for c in ["struct_Start_Lng", "Start_Lng", "lng"] if c in df.columns), None)
    dur_col = next(
        (c for c in ["raw_duration_mins", "duration", "true_duration_min"] if c in df.columns),
        None,
    )
    q50_col = next((c for c in ["pred_q50", "pred_duration"] if c in df.columns), None)
    q10_col = next((c for c in ["cal_q10", "q10_cal", "pred_q10"] if c in df.columns), None)
    q90_col = next((c for c in ["cal_q90", "q90_cal", "pred_q90"] if c in df.columns), None)

    if not all([lat_col, lng_col, dur_col, q50_col]):
        return fallback

    cand = df[
        (df["_status"] == "PREDICT")
        & (pd.to_numeric(df[dur_col], errors="coerce").between(20.0, 180.0))
        & (pd.to_numeric(df[q50_col], errors="coerce").between(15.0, 180.0))
        & (pd.to_numeric(df[lat_col], errors="coerce").between(25.5, 42.5))
        & (pd.to_numeric(df[lng_col], errors="coerce").between(-122.5, -73.5))
    ].copy()

    if cand.empty:
        return fallback

    dallas_box = cand[
        cand[lat_col].between(32.74, 32.86) & cand[lng_col].between(-96.85, -96.74)
    ]
    miami_box = cand[
        cand[lat_col].between(25.70, 25.86) & cand[lng_col].between(-80.26, -80.14)
    ]
    austin_box = cand[
        cand[lat_col].between(30.22, 30.35) & cand[lng_col].between(-97.78, -97.69)
    ]

    if not dallas_box.empty:
        pool, tag = dallas_box.copy(), "Dallas_US_Test"
    elif not miami_box.empty:
        pool, tag = miami_box.copy(), "Miami_US_Test"
    elif not austin_box.empty:
        pool, tag = austin_box.copy(), "Austin_US_Test"
    else:
        pool, tag = cand.copy(), "US_Accidents_Test"

    row = pool.sample(n=1, random_state=SEED).iloc[0]

    act_val = float(row[dur_col])
    q10_val = float(row[q10_col]) if q10_col and pd.notna(row[q10_col]) else max(10.0, act_val * 0.45)
    q50_val = float(row[q50_col])
    q90_val = float(row[q90_col]) if q90_col and pd.notna(row[q90_col]) else max(q50_val * 2.1, 90.0)
    inc_id = str(row["ID"]) if "ID" in row.index else f"{tag}_SAMPLE0"

    return {
        "incident_id": inc_id,
        "city_tag": tag,
        "lat": round(float(row[lat_col]), 6),
        "lng": round(float(row[lng_col]), 6),
        "actual_duration_min": round(act_val, 2),
        "pred_q10_min": round(max(1.0, q10_val), 2),
        "pred_q50_min": round(q50_val, 2),
        "pred_q90_min": round(q90_val, 2),
        "abs_error_min": round(abs(act_val - q50_val), 2),
        "aft_scale": 0.68,
        "gate_status": "PREDICT",
        "selection_policy": f"unbiased_random_seed_{SEED}",
        "source": "calibrated_test_predictions.parquet",
    }


def load_or_download_us_graph(lat: float, lng: float, radius_m: int = GRAPH_RADIUS_M) -> tuple[nx.MultiDiGraph, Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lat_str = f"{lat:.4f}".replace(".", "p").replace("-", "m")
    lng_str = f"{lng:.4f}".replace(".", "p").replace("-", "m")
    cache_path = CACHE_DIR / f"osm_us_{lat_str}_{lng_str}_{radius_m}m.graphml"

    if cache_path.exists():
        print(f"[CACHE] Loading local US OSM graph from {cache_path}...")
        G = ox.load_graphml(cache_path)
    else:
        print(f"[OSM] Downloading US drive graph around ({lat}, {lng}), radius={radius_m}m...")
        G = ox.graph_from_point((lat, lng), dist=radius_m, network_type="drive", simplify=True)
        largest_scc = max(nx.strongly_connected_components(G), key=len)
        G = G.subgraph(largest_scc).copy()
        ox.save_graphml(G, cache_path)
        print(f"[CACHE] Saved US OSM graph to {cache_path}")

    return G, cache_path


def initialize_us_graph(G: nx.MultiDiGraph) -> tuple[nx.MultiDiGraph, pd.DataFrame]:
    t0 = time.perf_counter()
    G = _add_speeds_and_times(G)
    rng = np.random.default_rng(SEED)

    records = []
    for u, v, k, data in G.edges(keys=True, data=True):
        hw_raw = str(_first_val(data.get("highway", "residential")) or "residential")
        lanes = _parse_lanes(data.get("lanes"), hw_raw)
        cap_per_lane = US_LANE_CAPACITY_VPH.get(hw_raw, 600.0)
        max_cap = round(lanes * cap_per_lane, 1)

        lo, hi = US_AMBIENT_UTILIZATION.get(hw_raw, (0.10, 0.22))
        ambient_ratio = float(rng.uniform(lo, hi))
        ambient_load = round(max_cap * ambient_ratio, 2)

        length_m = float(data.get("length", 100.0))
        speed_kph = float(data.get("speed_kph", 40.0))
        base_tt = float(data.get("travel_time", length_m / max(speed_kph / 3.6, 1.0)))

        data["highway_clean"] = hw_raw
        data["parsed_lanes"] = lanes
        data["max_capacity"] = max_cap
        data["ambient_load"] = ambient_load
        data["current_load"] = ambient_load
        data["base_travel_time"] = base_tt
        data["travel_time"] = base_tt

        records.append(
            {
                "u": u,
                "v": v,
                "key": k,
                "name": str(_first_val(data.get("name", "")) or "Unnamed"),
                "highway": hw_raw,
                "length": round(length_m, 2),
                "speed_kph": round(speed_kph, 2),
                "travel_time": round(base_tt, 2),
                "parsed_lanes": lanes,
                "max_capacity": max_cap,
                "ambient_load": ambient_load,
                "current_load": ambient_load,
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[OUTPUT] Initialized dynamic state & US ambient traffic on {G.number_of_edges()} edges in {elapsed_ms:.1f} ms.")
    return G, pd.DataFrame(records)


def save_baseline_map(G: nx.MultiDiGraph, incident: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 9), dpi=180)
    for u, v, data in G.edges(data=True):
        x1, y1 = G.nodes[u]["x"], G.nodes[u]["y"]
        x2, y2 = G.nodes[v]["x"], G.nodes[v]["y"]
        ratio = float(data["current_load"]) / max(float(data["max_capacity"]), 1.0)
        if ratio >= 0.50:
            color, lw = "#e67e22", 1.8
        elif ratio >= 0.30:
            color, lw = "#f1c40f", 1.3
        else:
            color, lw = "#2ecc71", 0.9
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, alpha=0.85)

    ax.scatter(
        [incident["lng"]],
        [incident["lat"]],
        c="#c0392b",
        s=110,
        zorder=5,
        marker="X",
        label=f"US Incident ({incident['incident_id']})",
    )
    ax.set_title(
        f"US Baseline OSM Road Network & Ambient Load ({incident['city_tag']})",
        fontweight="bold",
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    incident = select_real_us_incident()

    print("\n--- [US SUB-MODULE 6.1] Selected Real US-Accidents Test Incident (Unbiased Random Sample) ---")
    for k, v in incident.items():
        print(f"  {k}: {v}")

    G, cache_path = load_or_download_us_graph(incident["lat"], incident["lng"], GRAPH_RADIUS_M)
    print(f"[OUTPUT] US Graph ready with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

    G, edge_df = initialize_us_graph(G)
    incident["graph_cache_path"] = str(cache_path)

    meta_path = OUT_DIR / "selected_us_incident.json"
    meta_path.write_text(json.dumps(incident, indent=2), encoding="utf-8")

    csv_path = OUT_DIR / "initialized_edge_matrix.csv"
    edge_df.to_csv(csv_path, index=False)

    print("\n[OUTPUT] US Edge Matrix Preview (Top 5 High-Capacity Arterials):")
    print("-" * 100)
    preview = edge_df.sort_values("max_capacity", ascending=False).head(5)
    print(
        preview[
            ["u", "v", "name", "highway", "length", "speed_kph", "parsed_lanes", "max_capacity", "current_load"]
        ].to_string(index=False)
    )
    print("-" * 100)
    print(f"[OUTPUT] Full US Edge Matrix saved to {csv_path}")

    map_path = OUT_DIR / "baseline_osm_graph.png"
    save_baseline_map(G, incident, map_path)
    print(f"[OUTPUT] US Baseline Street Map saved to {map_path}")
    print("\n[SUCCESS] US Sub-Module 6.1 Complete.")


if __name__ == "__main__":
    main()