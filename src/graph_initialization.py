"""Sub-Module 6.1: Graph Initialization & Dynamic State Management."""
from pathlib import Path
import time
import networkx as nx
import osmnx as ox
import pandas as pd

REPORTS_DIR = Path("reports/routing")
CACHE_DIR = Path("data/cache")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

OVERPASS_MIRRORS = [
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
]


def configure_osmnx(timeout_sec: int = 35) -> None:
    """Configure OSMnx caching and request timeout."""
    ox.settings.use_cache = True
    ox.settings.requests_timeout = timeout_sec


def _parse_lane_count(lanes_val) -> int:
    """Safely extract integer lane count from OSM list, string, or scalar."""
    if isinstance(lanes_val, list) and lanes_val:
        for item in lanes_val:
            try:
                return max(1, int(float(str(item).strip())))
            except ValueError:
                continue
        return 1
    if isinstance(lanes_val, (int, float)):
        return max(1, int(lanes_val))
    if isinstance(lanes_val, str):
        cleaned = lanes_val.strip().split(";")[0]
        try:
            return max(1, int(float(cleaned)))
        except ValueError:
            return 1
    return 1


def fetch_osm_graph_with_fallback(
    center_coords: tuple[float, float],
    radius_meters: int = 2000,
    cache_path: Path | None = None,
    force_refresh: bool = False,
) -> nx.MultiDiGraph:
    """Load cached OSM graph or download with mirror fallback."""
    configure_osmnx()
    if cache_path is None:
        lat_s = f"{center_coords[0]:.4f}".replace(".", "p")
        lon_s = f"{center_coords[1]:.4f}".replace(".", "p")
        cache_path = CACHE_DIR / f"osm_{lat_s}_{lon_s}_{radius_meters}m.graphml"

    if cache_path.exists() and not force_refresh:
        print(f"[CACHE] Loading local OSM graph from {cache_path}...")
        return ox.load_graphml(cache_path)

    last_error: Exception | None = None
    for mirror in OVERPASS_MIRRORS:
        try:
            ox.settings.overpass_url = mirror
            print(f"Querying Overpass mirror ({mirror}) within {radius_meters}m of {center_coords}...")
            G = ox.graph_from_point(center_coords, dist=radius_meters, network_type="drive")
            if len(G.nodes) == 0 or len(G.edges) == 0:
                raise RuntimeError("Downloaded OSM graph is empty.")
            ox.save_graphml(G, cache_path)
            print(f"[CACHE] Saved graph to {cache_path}")
            return G
        except Exception as exc:
            last_error = exc
            print(f"[WARN] Mirror {mirror} failed ({exc}). Trying next fallback...")
            time.sleep(1.5)

    raise RuntimeError(f"All Overpass mirrors failed. Last error: {last_error}")


def initialize_dynamic_graph(
    center_coords: tuple[float, float],
    radius_meters: int = 2000,
    force_refresh: bool = False,
) -> nx.MultiDiGraph:
    """Download/load OSM road network and inject static physics and dynamic state."""
    t0 = time.perf_counter()
    print("\n--- [INTERMEDIATE STEP 1] Loading / Downloading OSM Graph ---")
    G = fetch_osm_graph_with_fallback(
        center_coords=center_coords,
        radius_meters=radius_meters,
        force_refresh=force_refresh,
    )
    print(
        f"[OUTPUT] Graph ready with {len(G.nodes)} nodes and {len(G.edges)} edges."
    )

    print("\n--- [INTERMEDIATE STEP 2] Injecting Static Physics ---")
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    print("[OUTPUT] Speed limits and base travel times initialized.")

    print("\n--- [INTERMEDIATE STEP 3] Injecting Dynamic State Memory ---")
    edges_updated = 0
    for _, _, _, data in G.edges(keys=True, data=True):
        lanes = _parse_lane_count(data.get("lanes", 1))
        length_m = float(data.get("length", 100.0) or 100.0)
        # Scale segment capacity gently by lane count and minimum segment length
        length_factor = max(0.5, min(2.0, length_m / 250.0))
        data["parsed_lanes"] = lanes
        data["max_capacity"] = round(lanes * 1000.0 * length_factor, 1)
        data["current_load"] = 0.0
        edges_updated += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[OUTPUT] Initialized dynamic state on {edges_updated} edges in {elapsed_ms:.1f} ms."
    )
    return G


def export_intermediate_outputs(G: nx.MultiDiGraph) -> pd.DataFrame:
    """Export edge matrix CSV and baseline street map PNG."""
    print("\n--- [INTERMEDIATE STEP 4] Generating Edge Matrix DataFrame ---")
    edges_gdf = ox.graph_to_gdfs(G, nodes=False)
    display_cols = [
        "name",
        "length",
        "speed_kph",
        "travel_time",
        "parsed_lanes",
        "max_capacity",
        "current_load",
    ]
    available_cols = [c for c in display_cols if c in edges_gdf.columns]
    edge_matrix = edges_gdf[available_cols].copy()

    print("[OUTPUT] Edge Matrix Preview (First 5 Road Segments):")
    print("-" * 80)
    print(edge_matrix.head(5).to_string())
    print("-" * 80)

    csv_path = REPORTS_DIR / "initialized_edge_matrix.csv"
    edge_matrix.to_csv(csv_path)
    print(f"[OUTPUT] Full Edge Matrix saved to {csv_path}")

    print("\n--- [INTERMEDIATE STEP 5] Generating Visual Street Map ---")
    plot_path = REPORTS_DIR / "baseline_osm_graph.png"
    fig, _ = ox.plot_graph(
        G,
        show=False,
        close=False,
        edge_color="#999999",
        node_color="#333333",
        node_size=10,
    )
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"[OUTPUT] Static Street Map saved to {plot_path}")
    print("\n[SUCCESS] Sub-Module 6.1 Complete.")
    return edge_matrix


if __name__ == "__main__":
    LOCAL_COORDS = (12.7509, 80.1972)
    stateful_graph = initialize_dynamic_graph(
        center_coords=LOCAL_COORDS, radius_meters=2500
    )
    export_intermediate_outputs(stateful_graph)