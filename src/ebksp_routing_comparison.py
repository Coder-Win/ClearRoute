"""Sub-Modules 6.4 & 6.5: Yen K-Shortest Paths, Diversity, Map & EBKSP Comparison."""
from itertools import islice
from pathlib import Path
import sys
import time
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

REPORTS_DIR = Path("reports/routing")
CACHE_DIR = Path("data/cache")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ROUTE_PALETTE = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]

OVERPASS_MIRRORS = [
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
]


def _load_or_fetch_graph(
    center_coords: tuple[float, float],
    radius_meters: int,
) -> nx.MultiDiGraph:
    """Use graph_initialization's cached/fallback loader if available, else fallback here."""
    src_dir = str(Path(__file__).resolve().parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    try:
        from graph_initialization import fetch_osm_graph_with_fallback  # type: ignore

        return fetch_osm_graph_with_fallback(
            center_coords=center_coords,
            radius_meters=radius_meters,
        )
    except Exception:
        ox.settings.use_cache = True
        ox.settings.requests_timeout = 35
        lat_s = f"{center_coords[0]:.4f}".replace(".", "p")
        lon_s = f"{center_coords[1]:.4f}".replace(".", "p")
        cache_path = CACHE_DIR / f"osm_{lat_s}_{lon_s}_{radius_meters}m.graphml"
        if cache_path.exists():
            print(f"[CACHE] Loading local OSM graph from {cache_path}...")
            return ox.load_graphml(cache_path)

        last_err: Exception | None = None
        for mirror in OVERPASS_MIRRORS:
            try:
                ox.settings.overpass_url = mirror
                print(
                    f"Querying Overpass mirror ({mirror}) within {radius_meters}m of {center_coords}..."
                )
                G = ox.graph_from_point(
                    center_coords, dist=radius_meters, network_type="drive"
                )
                ox.save_graphml(G, cache_path)
                return G
            except Exception as exc:
                last_err = exc
                print(f"[WARN] Mirror {mirror} failed ({exc}). Trying next...")
                time.sleep(1.5)
        raise RuntimeError(f"All Overpass mirrors failed: {last_err}")


def _best_edge_data(G: nx.MultiDiGraph, u, v, weight: str = "travel_time") -> dict:
    """Safely return lowest-weight edge attribute dict between u and v in a MultiDiGraph."""
    edge_dict = G.get_edge_data(u, v)
    if not edge_dict:
        return {
            "travel_time": 10.0,
            "length": 100.0,
            "current_load": 0.0,
            "max_capacity": 1000.0,
        }
    best_key = min(
        edge_dict.keys(),
        key=lambda k: float(edge_dict[k].get(weight, 10.0) or 10.0),
    )
    return edge_dict[best_key]


def build_simple_routing_graph(G: nx.MultiDiGraph) -> nx.DiGraph:
    """Collapse parallel OSM edges cleanly by keeping the fastest edge per (u, v)."""
    G_simple = nx.DiGraph()
    for n, ndata in G.nodes(data=True):
        G_simple.add_node(n, **ndata)

    for u, v in set(G.edges()):
        best_data = dict(_best_edge_data(G, u, v, weight="travel_time"))
        best_data.setdefault("max_capacity", 1000.0)
        best_data.setdefault("current_load", 0.0)
        G_simple.add_edge(u, v, **best_data)

    return G_simple


def select_connected_od_pair(G_simple: nx.DiGraph) -> tuple | None:
    """Select a valid origin and destination pair that has at least one directed path."""
    nodes = list(G_simple.nodes)
    if len(nodes) < 2:
        return None

    components = sorted(nx.weakly_connected_components(G_simple), key=len, reverse=True)
    comp_nodes = list(components[0]) if components else nodes
    if len(comp_nodes) < 2:
        return None

    o_idx = min(10, len(comp_nodes) - 1)
    d_idx = min(200, len(comp_nodes) - 1)
    if o_idx == d_idx:
        d_idx = len(comp_nodes) - 1

    origin = comp_nodes[o_idx]
    dest = comp_nodes[d_idx]
    if nx.has_path(G_simple, origin, dest):
        return origin, dest

    step = max(1, len(comp_nodes) // 25)
    for src in comp_nodes[::step]:
        for dst in reversed(comp_nodes[::step]):
            if src != dst and nx.has_path(G_simple, src, dst):
                return src, dst
    return None


def get_demo_graph(
    center_coords: tuple[float, float] = (12.7509, 80.1972),
    radius_meters: int = 1500,
    seed: int = 42,
) -> nx.DiGraph:
    """Load cached graph or fetch via mirror fallback and initialize lane-scaled capacities."""
    rng = np.random.default_rng(seed)
    print("--- Preparing Network Graph for Yen & EBKSP Evaluation ---")
    G = _load_or_fetch_graph(center_coords=center_coords, radius_meters=radius_meters)

    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)

    for _, _, _, data in G.edges(keys=True, data=True):
        raw_lanes = data.get("lanes", 1)
        if isinstance(raw_lanes, list) and raw_lanes:
            raw_lanes = raw_lanes[0]
        try:
            lanes = max(1, int(float(str(raw_lanes).strip().split(";")[0])))
        except ValueError:
            lanes = 1

        max_cap = float(lanes * 1000)
        data["max_capacity"] = max_cap
        data["current_load"] = float(rng.integers(0, int(max(2, 0.25 * max_cap))))

    return build_simple_routing_graph(G)


def generate_k_shortest_paths(
    G_simple: nx.DiGraph, origin, destination, k: int = 5
) -> tuple[list[list], float]:
    """Sub-Module 6.4: Yen's K-Shortest Paths on a simple DiGraph."""
    t0 = time.perf_counter()
    print(
        f"\n--- [INTERMEDIATE STEP 1] Generating up to {k} Paths (Yen's Algorithm) ---"
    )
    try:
        paths_gen = nx.shortest_simple_paths(
            G_simple, origin, destination, weight="travel_time"
        )
        k_paths = list(islice(paths_gen, k))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[OUTPUT] Generated {len(k_paths)} candidate routes in {elapsed_ms:.2f} ms."
        )
        return k_paths, elapsed_ms
    except nx.NetworkXNoPath:
        print("[ERROR] No path exists between origin and destination.")
        return [], (time.perf_counter() - t0) * 1000.0


def compute_and_plot_route_diversity(k_paths: list[list]) -> pd.DataFrame:
    """Compute edge-overlap percentage matrix and save a route diversity heatmap."""
    n = len(k_paths)
    labels = [f"Route_{i + 1}" for i in range(n)]
    edge_sets = [set(zip(p[:-1], p[1:])) for p in k_paths]
    matrix = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i, j] = 100.0
            else:
                denom = min(len(edge_sets[i]), len(edge_sets[j]))
                overlap = len(edge_sets[i].intersection(edge_sets[j]))
                matrix[i, j] = round(100.0 * overlap / max(1, denom), 1)

    df_overlap = pd.DataFrame(matrix, index=labels, columns=labels)
    df_overlap.to_csv(REPORTS_DIR / "route_diversity_overlap.csv")

    plt.figure(figsize=(7, 5.5))
    im = plt.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=100)
    plt.colorbar(im, label="Edge Overlap (%)")
    plt.xticks(range(n), labels, rotation=25)
    plt.yticks(range(n), labels)
    for i in range(n):
        for j in range(n):
            plt.text(j, i, f"{matrix[i, j]:.0f}%", ha="center", va="center", fontsize=9)
    plt.title("Candidate Route Edge Overlap Matrix", fontweight="bold")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "route_diversity_heatmap.png", dpi=300)
    plt.close()
    return df_overlap


def plot_cost_breakdown(df_routes: pd.DataFrame) -> None:
    """Plot stacked cost contribution breakdown across candidate routes."""
    x = np.arange(len(df_routes))
    c_time = df_routes["cost_time"].to_numpy()
    c_pers = df_routes["cost_persistence"].to_numpy()
    c_dist = df_routes["cost_distance"].to_numpy()
    c_load = df_routes["cost_load"].to_numpy()

    plt.figure(figsize=(9, 5.5))
    plt.bar(x, c_time, label="Travel Time")
    plt.bar(x, c_pers, bottom=c_time, label="Persistence Risk")
    plt.bar(x, c_dist, bottom=c_time + c_pers, label="Distance")
    plt.bar(x, c_load, bottom=c_time + c_pers + c_dist, label="Congestion / Load")

    plt.xticks(x, df_routes["Route_ID"])
    plt.ylabel("Cost Contribution")
    plt.title("EBKSP Cost Breakdown by Component", fontweight="bold")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "cost_component_breakdown.png", dpi=300)
    plt.close()


def plot_candidate_routes_map(G_simple: nx.DiGraph, k_paths: list[list]) -> None:
    """Plot candidate routes on both a static PNG map and an interactive HTML map."""
    has_coords = all(
        "x" in G_simple.nodes[n] and "y" in G_simple.nodes[n]
        for p in k_paths
        for n in p
    )
    if not has_coords:
        return

    # 1. Static PNG map
    fig, ax = plt.subplots(figsize=(8, 8))
    for u, v in G_simple.edges():
        xs = [G_simple.nodes[u]["x"], G_simple.nodes[v]["x"]]
        ys = [G_simple.nodes[u]["y"], G_simple.nodes[v]["y"]]
        ax.plot(xs, ys, color="#cccccc", linewidth=0.7, zorder=1)

    for idx, path in enumerate(k_paths):
        xs = [G_simple.nodes[n]["x"] for n in path]
        ys = [G_simple.nodes[n]["y"] for n in path]
        ax.plot(
            xs,
            ys,
            color=ROUTE_PALETTE[idx % len(ROUTE_PALETTE)],
            linewidth=2.6,
            label=f"Route_{idx + 1}",
            zorder=2 + idx,
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Candidate K-Shortest Routes", fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "candidate_routes_map.png", dpi=300)
    plt.close(fig)

    # 2. Interactive HTML map (Folium if available, otherwise standalone Leaflet HTML)
    html_path = REPORTS_DIR / "candidate_routes_map.html"
    first_node = k_paths[0][0]
    center_lat = float(G_simple.nodes[first_node]["y"])
    center_lon = float(G_simple.nodes[first_node]["x"])

    try:
        import folium  # type: ignore

        fmap = folium.Map(location=[center_lat, center_lon], zoom_start=14)
        for idx, path in enumerate(k_paths):
            coords = [
                (float(G_simple.nodes[n]["y"]), float(G_simple.nodes[n]["x"]))
                for n in path
            ]
            folium.PolyLine(
                coords,
                color=ROUTE_PALETTE[idx % len(ROUTE_PALETTE)],
                weight=4,
                opacity=0.85,
                tooltip=f"Route_{idx + 1}",
            ).add_to(fmap)
        fmap.save(str(html_path))
    except ImportError:
        polylines_js = []
        for idx, path in enumerate(k_paths):
            latlngs = [
                [float(G_simple.nodes[n]["y"]), float(G_simple.nodes[n]["x"])]
                for n in path
            ]
            color = ROUTE_PALETTE[idx % len(ROUTE_PALETTE)]
            polylines_js.append(
                f"L.polyline({latlngs}, {{color: '{color}', weight: 4}}).bindPopup('Route_{idx + 1}').addTo(map);"
            )
        html_content = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Candidate K-Shortest Routes</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>#map {{ height: 95vh; width: 100%; }}</style>
</head>
<body>
  <div id="map"></div>
  <script>
    var map = L.map('map').setView([{center_lat}, {center_lon}], 14);
    L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
      attribution: '&copy; OpenStreetMap contributors'
    }}).addTo(map);
    {"".join(polylines_js)}
  </script>
</body>
</html>"""
        html_path.write_text(html_content, encoding="utf-8")

    print(f"[OUTPUT] Saved candidate route map to {html_path}")


def _congested_route_time_sec(G_simple: nx.DiGraph, path: list) -> float:
    """Compute BPR-style congestion-adjusted travel time along a path."""
    total = 0.0
    for u, v in zip(path[:-1], path[1:]):
        edata = G_simple[u][v]
        t0 = float(edata.get("travel_time", 10.0) or 10.0)
        cap = max(1.0, float(edata.get("max_capacity", 1000.0) or 1000.0))
        load = max(0.0, float(edata.get("current_load", 0.0) or 0.0))
        ratio = load / cap
        total += t0 * (1.0 + 0.15 * (ratio ** 4))
    return total


def evaluate_and_compare_routes(
    G_simple: nx.DiGraph,
    k_paths: list[list],
    p_active: float = 0.61,
) -> tuple[pd.DataFrame, float]:
    """Sub-Module 6.5: Compare Dijkstra/Baseline, Yen, and EBKSP cost & travel-time savings."""
    t0 = time.perf_counter()
    print("\n--- [INTERMEDIATE STEP 2] Evaluating Baseline vs. EBKSP ---")

    alpha, beta, gamma, eta = 1.0, 500.0, 0.1, 1000.0
    route_rows = []

    for i, path in enumerate(k_paths):
        total_time = 0.0
        total_dist = 0.0
        max_ratio = 0.0
        weighted_ratios = []

        for u, v in zip(path[:-1], path[1:]):
            edata = G_simple[u][v]
            seg_t = float(edata.get("travel_time", 10.0) or 10.0)
            seg_l = float(edata.get("length", 100.0) or 10.0)
            cap = max(1.0, float(edata.get("max_capacity", 1000.0) or 1000.0))
            load = float(edata.get("current_load", 0.0) or 0.0)

            total_time += seg_t
            total_dist += seg_l
            ratio = load / cap
            max_ratio = max(max_ratio, ratio)
            weighted_ratios.append((ratio, seg_t))

        total_t_sum = max(1e-6, sum(w for _, w in weighted_ratios))
        time_weighted_ratio = sum(r * w for r, w in weighted_ratios) / total_t_sum
        congestion_metric = 0.5 * max_ratio + 0.5 * time_weighted_ratio

        c_time = alpha * total_time
        c_pers = beta * p_active
        c_dist = gamma * total_dist
        c_load = eta * congestion_metric
        ebksp_cost = c_time + c_pers + c_dist + c_load

        route_rows.append(
            {
                "Route_ID": f"Route_{i + 1}",
                "Travel_Time_Sec": round(total_time, 1),
                "Congested_Time_Sec": round(_congested_route_time_sec(G_simple, path), 1),
                "Distance_Meters": round(total_dist, 1),
                "Max_Congestion_Ratio": round(max_ratio, 3),
                "Weighted_Congestion": round(congestion_metric, 3),
                "Baseline_Score": round(total_time, 2),
                "cost_time": round(c_time, 2),
                "cost_persistence": round(c_pers, 2),
                "cost_distance": round(c_dist, 2),
                "cost_load": round(c_load, 2),
                "EBKSP_Cost": round(ebksp_cost, 2),
            }
        )

    df_routes = pd.DataFrame(route_rows)
    dijkstra_row = df_routes.iloc[0]
    yen_best_row = df_routes.loc[df_routes["Travel_Time_Sec"].idxmin()]
    ebksp_win = df_routes.loc[df_routes["EBKSP_Cost"].idxmin()]

    base_congested_sec = max(1e-6, float(dijkstra_row["Congested_Time_Sec"]))
    yen_saved_sec = float(dijkstra_row["Congested_Time_Sec"]) - float(
        yen_best_row["Congested_Time_Sec"]
    )
    yen_saved_pct = 100.0 * yen_saved_sec / base_congested_sec

    ebksp_saved_sec = float(dijkstra_row["Congested_Time_Sec"]) - float(
        ebksp_win["Congested_Time_Sec"]
    )
    ebksp_saved_pct = 100.0 * ebksp_saved_sec / base_congested_sec

    savings_df = pd.DataFrame(
        [
            {
                "Method": "Dijkstra (Shortest Free-Flow)",
                "Selected_Route": dijkstra_row["Route_ID"],
                "Congested_Time_Sec": dijkstra_row["Congested_Time_Sec"],
                "Time_Saved_vs_Dijkstra_Sec": 0.0,
                "Time_Saved_vs_Dijkstra_Pct": 0.0,
            },
            {
                "Method": "Yen K-Shortest (Min Travel Time)",
                "Selected_Route": yen_best_row["Route_ID"],
                "Congested_Time_Sec": yen_best_row["Congested_Time_Sec"],
                "Time_Saved_vs_Dijkstra_Sec": round(yen_saved_sec, 2),
                "Time_Saved_vs_Dijkstra_Pct": round(yen_saved_pct, 2),
            },
            {
                "Method": "EBKSP (Proposed)",
                "Selected_Route": ebksp_win["Route_ID"],
                "Congested_Time_Sec": ebksp_win["Congested_Time_Sec"],
                "Time_Saved_vs_Dijkstra_Sec": round(ebksp_saved_sec, 2),
                "Time_Saved_vs_Dijkstra_Pct": round(ebksp_saved_pct, 2),
            },
        ]
    )
    savings_df.to_csv(REPORTS_DIR / "travel_time_savings.csv", index=False)

    display_cols = [
        "Route_ID",
        "Travel_Time_Sec",
        "Congested_Time_Sec",
        "Distance_Meters",
        "Max_Congestion_Ratio",
        "Baseline_Score",
        "EBKSP_Cost",
    ]
    print("\n[OUTPUT] Route Optimization Matrix:")
    print("-" * 100)
    print(df_routes[display_cols].to_string(index=False))
    print("-" * 100)
    print("\n[OUTPUT] Travel-Time Savings Table:")
    print(savings_df.to_string(index=False))

    df_routes.to_csv(REPORTS_DIR / "ebksp_vs_baseline_comparison.csv", index=False)
    plot_cost_breakdown(df_routes)
    compute_and_plot_route_diversity(k_paths)
    plot_candidate_routes_map(G_simple, k_paths)

    eval_ms = (time.perf_counter() - t0) * 1000.0
    return df_routes, eval_ms


if __name__ == "__main__":
    G_sim = get_demo_graph()
    od = select_connected_od_pair(G_sim)
    if od is None:
        raise RuntimeError("No connected origin-destination pair found in graph.")

    origin_node, dest_node = od
    candidate_paths, _ = generate_k_shortest_paths(
        G_sim, origin_node, dest_node, k=5
    )

    if candidate_paths:
        route_1 = candidate_paths[0]
        if len(route_1) >= 2:
            mid_idx = len(route_1) // 2
            u, v = route_1[mid_idx - 1], route_1[mid_idx]
            if G_sim.has_edge(u, v):
                G_sim[u][v]["current_load"] = 0.95 * G_sim[u][v]["max_capacity"]
        print(
            "\n[SIMULATION EVENT] Bottleneck injected on shortest-path corridor."
        )
        evaluate_and_compare_routes(G_sim, candidate_paths, p_active=0.61)