"""Standalone Real-Data Evaluation Runner for Routing Pipeline (Sub-Modules 6.2–6.6).

Runs without modifying existing scripts:
- Loads real SHAP vs. HBDM audit table from reports/reliability/shap_hbdm_comparison.csv
- Loads real calibrated test predictions from reports/reliability/calibrated_test_predictions.parquet
- Reconstructs S(t) = P(T > t) from (cal_q10, pred_q50, cal_q90) and evaluates UDR/MDR
- Evaluates Yen K-shortest paths, route diversity, cost breakdown, CSI comparison,
  closed-loop simulation, per-stage runtimes, and Ablations A–E.
"""

from itertools import islice
from math import erf, log, sqrt
from pathlib import Path
import time
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from scipy.interpolate import interp1d

# File is in src/, so parent.parent is the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
OUT_DIR = PROJECT_ROOT / "reports" / "routing" / "real_eval"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SHAP_HBDM_PATH = PROJECT_ROOT / "reports" / "reliability" / "shap_hbdm_comparison.csv"
CAL_PREDS_PATH = PROJECT_ROOT / "reports" / "reliability" / "calibrated_test_predictions.parquet"

ROUTE_PALETTE = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]
OVERPASS_MIRRORS = [
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
]
Z_90 = 1.2815515655446004


# ---------------------------------------------------------------------------
# 1. Graph Loading & Preparation (6.1 / 6.4 / 6.6)
# ---------------------------------------------------------------------------
def load_or_fetch_graph(
    center_coords: tuple[float, float] = (12.7509, 80.1972),
    radius_meters: int = 1500,
) -> nx.MultiDiGraph:
    """Load cached OSM graph or download across mirrors."""
    ox.settings.use_cache = True
    ox.settings.requests_timeout = 35

    lat_s = f"{center_coords[0]:.4f}".replace(".", "p")
    lon_s = f"{center_coords[1]:.4f}".replace(".", "p")
    cache_path = CACHE_DIR / f"osm_{lat_s}_{lon_s}_{radius_meters}m.graphml"

    if cache_path.exists():
        print(f"[CACHE] Loading graph from {cache_path}")
        return ox.load_graphml(cache_path)

    last_err: Exception | None = None
    for mirror in OVERPASS_MIRRORS:
        try:
            ox.settings.overpass_url = mirror
            print(f"[OSM] Querying {mirror} ({radius_meters}m around {center_coords})...")
            G = ox.graph_from_point(center_coords, dist=radius_meters, network_type="drive")
            if len(G.nodes) > 0 and len(G.edges) > 0:
                ox.save_graphml(G, cache_path)
                return G
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Mirror {mirror} failed: {exc}")
            time.sleep(1.5)

    raise RuntimeError(f"Unable to load or fetch OSM graph: {last_err}")


def _parse_lanes(lanes_val) -> int:
    if isinstance(lanes_val, list) and lanes_val:
        lanes_val = lanes_val[0]
    try:
        return max(1, int(float(str(lanes_val).strip().split(";")[0])))
    except (ValueError, TypeError):
        return 1


def _best_edge(G: nx.MultiDiGraph, u, v, weight: str = "travel_time") -> dict:
    edge_dict = G.get_edge_data(u, v)
    if not edge_dict:
        return {"travel_time": 10.0, "length": 100.0, "lanes": 1}
    best_key = min(
        edge_dict.keys(),
        key=lambda k: float(edge_dict[k].get(weight, 10.0) or 10.0),
    )
    return dict(edge_dict[best_key])


def build_simple_graph(
    G: nx.MultiDiGraph,
    base_capacity_per_lane: float = 65.0,
    initial_load_frac: float = 0.05,
    seed: int = 42,
) -> nx.DiGraph:
    """Convert MultiDiGraph to simple DiGraph with lane-scaled capacity and initial load."""
    rng = np.random.default_rng(seed)
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)

    G_simple = nx.DiGraph()
    for n, ndata in G.nodes(data=True):
        G_simple.add_node(n, **ndata)

    for u, v in set(G.edges()):
        edata = _best_edge(G, u, v, weight="travel_time")
        lanes = _parse_lanes(edata.get("lanes", 1))
        max_cap = float(lanes * base_capacity_per_lane)
        init_load = float(rng.integers(0, int(max(2, initial_load_frac * max_cap))))
        edata["parsed_lanes"] = lanes
        edata["max_capacity"] = max_cap
        edata["current_load"] = init_load
        G_simple.add_edge(u, v, **edata)

    return G_simple


def select_connected_od(G_simple: nx.DiGraph) -> tuple | None:
    """Find a valid connected origin-destination pair."""
    components = sorted(nx.weakly_connected_components(G_simple), key=len, reverse=True)
    comp_nodes = list(components[0]) if components else list(G_simple.nodes)
    if len(comp_nodes) < 2:
        return None

    o_idx = min(10, len(comp_nodes) - 1)
    d_idx = min(200, len(comp_nodes) - 1)
    if o_idx == d_idx:
        d_idx = len(comp_nodes) - 1

    if nx.has_path(G_simple, comp_nodes[o_idx], comp_nodes[d_idx]):
        return comp_nodes[o_idx], comp_nodes[d_idx]

    step = max(1, len(comp_nodes) // 25)
    for src in comp_nodes[::step]:
        for dst in reversed(comp_nodes[::step]):
            if src != dst and nx.has_path(G_simple, src, dst):
                return src, dst
    return None


# ---------------------------------------------------------------------------
# 2. Real Arrival-Time Persistence Engine (6.2)
# ---------------------------------------------------------------------------
def lognormal_survival_at_t(t_mins: float, q10: float, q50: float, q90: float) -> float:
    """Compute S(t) = P(T > t) from calibrated quantile triplet."""
    if t_mins <= 0.0:
        return 1.0
    q10_s = max(1e-3, float(q10))
    q50_s = max(q10_s + 1e-3, float(q50))
    q90_s = max(q50_s + 1e-3, float(q90))

    mu = log(q50_s)
    sigma = max(0.08, (log(q90_s) - log(q10_s)) / (2.0 * Z_90))
    z = (log(max(1e-3, t_mins)) - mu) / (sigma * sqrt(2.0))
    cdf = 0.5 * (1.0 + erf(z))
    return float(np.clip(1.0 - cdf, 0.0, 1.0))


def load_real_calibrated_test_df(max_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Load real calibrated test predictions and ground-truth clearance durations."""
    if not CAL_PREDS_PATH.exists():
        raise FileNotFoundError(f"Missing real predictions file: {CAL_PREDS_PATH}")

    df = pd.read_parquet(CAL_PREDS_PATH)
    dur_col = "raw_duration_mins" if "raw_duration_mins" in df.columns else "duration"
    req = {"cal_q10", "pred_q50", "cal_q90", dur_col}
    if not req.issubset(df.columns):
        raise KeyError(f"Missing expected columns in {CAL_PREDS_PATH}: {req - set(df.columns)}")

    clean = df[
        (pd.to_numeric(df[dur_col], errors="coerce") > 0)
        & (pd.to_numeric(df["pred_q50"], errors="coerce") > 0)
        & (pd.to_numeric(df["cal_q90"], errors="coerce") > pd.to_numeric(df["cal_q10"], errors="coerce"))
    ].copy()
    clean["true_duration_min"] = pd.to_numeric(clean[dur_col], errors="coerce")
    clean = clean.dropna(subset=["true_duration_min", "cal_q10", "pred_q50", "cal_q90"])

    if len(clean) > max_rows:
        clean = clean.sample(n=max_rows, random_state=seed)
    return clean.reset_index(drop=True)


def run_arrival_engine(
    test_df: pd.DataFrame,
    distance_km: float = 42.0,
    speed_kmh: float = 60.0,
    threshold: float = 0.60,
    max_time_mins: float = 180.0,
) -> tuple[float, float, pd.DataFrame]:
    """Evaluate persistence on a real incident curve, plot intercept, and compute UDR/MDR."""
    eta_min = (max(0.0, distance_km) / max(1e-3, speed_kmh)) * 60.0
    row = test_df.iloc[0]
    q10, q50, q90 = float(row["cal_q10"]), float(row["pred_q50"]), float(row["cal_q90"])
    inc_id = str(row.get("ID", "TEST_0"))

    time_axis = np.linspace(0.0, max_time_mins, num=400)
    surv_probs = np.array(
        [lognormal_survival_at_t(t, q10, q50, q90) for t in time_axis], dtype=float
    )

    t0 = time.perf_counter()
    curve_fn = interp1d(
        time_axis,
        surv_probs,
        kind="cubic",
        bounds_error=False,
        fill_value=(float(surv_probs[0]), float(surv_probs[-1])),
    )
    p_active = float(np.clip(curve_fn(np.clip(eta_min, time_axis[0], time_axis[-1])), 0.0, 1.0))
    eta_ms = (time.perf_counter() - t0) * 1000.0

    plt.figure(figsize=(10, 6))
    plt.plot(
        time_axis,
        surv_probs * 100.0,
        color="#2c3e50",
        linewidth=2.8,
        label=f"Survival S(t) [{inc_id}, Q50={q50:.1f}m]",
    )
    plt.axvline(x=eta_min, color="#e74c3c", linestyle="--", linewidth=2, label=f"ETA ({eta_min:.1f}m)")
    plt.axhline(y=p_active * 100.0, color="#e74c3c", linestyle=":", linewidth=2)
    plt.scatter([eta_min], [p_active * 100.0], color="#c0392b", s=90, zorder=5)
    plt.title("Arrival-Time Persistence Probability $P(T > \\mathrm{ETA})$", fontweight="bold")
    plt.xlabel("Time Elapsed Since Incident (Minutes)")
    plt.ylabel("Probability Incident Still Active (%)")
    plt.ylim(0, 105)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "survival_intercept.png", dpi=300)
    plt.close()

    rng = np.random.default_rng(42)
    etas = rng.uniform(20.0, 120.0, size=len(test_df))
    preds = np.array(
        [
            lognormal_survival_at_t(
                float(e), float(r["cal_q10"]), float(r["pred_q50"]), float(r["cal_q90"])
            )
            for e, (_, r) in zip(etas, test_df.iterrows())
        ],
        dtype=float,
    )
    true_rem = test_df["true_duration_min"].to_numpy(dtype=float)
    actually_active = true_rem > etas
    pred_divert = preds >= threshold

    n = max(1, len(test_df))
    udr_mdr_df = pd.DataFrame(
        [
            {
                "Policy": "Always Reroute (Naive)",
                "UDR": round(float((~actually_active).sum()) / n, 4),
                "MDR": 0.0,
            },
            {
                "Policy": f"Persistence-Aware P(T>ETA) >= {threshold}",
                "UDR": round(float((pred_divert & (~actually_active)).sum()) / n, 4),
                "MDR": round(float(((~pred_divert) & actually_active).sum()) / n, 4),
            },
        ]
    )
    udr_mdr_df.to_csv(OUT_DIR / "udr_mdr_comparison.csv", index=False)
    return p_active, eta_ms, udr_mdr_df


# ---------------------------------------------------------------------------
# 3. Real Causal Validation Firewall (6.3)
# ---------------------------------------------------------------------------
def _norm_numeric_sign(val) -> str:
    """Normalize numeric (-1.0, 0.0, 1.0) or string directions cleanly."""
    try:
        num = float(val)
        if num > 0.0:
            return "Positive (+)"
        if num < 0.0:
            return "Negative (-)"
        return "Zero (0)"
    except (ValueError, TypeError):
        s = str(val).strip().lower()
        if any(tok in s for tok in ["+", "pos", "increase", "longer", "up"]):
            return "Positive (+)"
        if any(tok in s for tok in ["-", "neg", "decrease", "shorter", "down"]):
            return "Negative (-)"
        return "Zero (0)"


def run_causal_firewall(top_k: int = 8) -> tuple[pd.DataFrame, float]:
    """Audit real non-zero SHAP vs. HBDM directions from shap_hbdm_comparison.csv."""
    if not SHAP_HBDM_PATH.exists():
        raise FileNotFoundError(f"Missing real SHAP/HBDM file: {SHAP_HBDM_PATH}")

    t0 = time.perf_counter()
    df = pd.read_csv(SHAP_HBDM_PATH)

    # Keep features with actual SHAP contribution first
    active_df = df[pd.to_numeric(df["mean_abs_shap"], errors="coerce").fillna(0.0) > 0.0].copy()
    if active_df.empty:
        active_df = df.copy()

    top_df = (
        active_df.reindex(
            pd.to_numeric(active_df["mean_abs_shap"], errors="coerce")
            .fillna(0.0)
            .sort_values(ascending=False)
            .index
        )
        .head(top_k)
        .copy()
    )

    shap_vals = pd.to_numeric(top_df["mean_signed_shap"], errors="coerce").fillna(0.0)
    shap_dirs = top_df["shap_direction"].map(_norm_numeric_sign)
    hbdm_dirs = top_df["hbdm_direction"].map(_norm_numeric_sign)
    agreed = top_df["direction_agreement"].astype(bool)

    audit_df = pd.DataFrame(
        {
            "Feature": top_df["feature"].astype(str),
            "Local_SHAP_Value": shap_vals,
            "SHAP_Direction": shap_dirs,
            "HBDM_True_Hazard": hbdm_dirs,
            "Logic_Validated": agreed,
        }
    ).reset_index(drop=True)

    shap_ms = (time.perf_counter() - t0) * 1000.0
    audit_df.to_csv(OUT_DIR / "causal_validation_audit.csv", index=False)

    plt.figure(figsize=(9, 5.5))
    feats = audit_df["Feature"][::-1]
    vals = audit_df["Local_SHAP_Value"][::-1]
    colors = ["#e74c3c" if float(v) > 0 else "#3498db" for v in vals]
    plt.barh(feats, vals, color=colors, edgecolor="black", height=0.6)
    plt.axvline(x=0, color="black", linewidth=1.4)
    plt.title("Real SHAP vs. HBDM Direction Audit", fontweight="bold")
    plt.xlabel("Mean Signed SHAP Value")
    plt.grid(axis="x", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "causal_shap_audit.png", dpi=300)
    plt.close()

    return audit_df, shap_ms


# ---------------------------------------------------------------------------
# 4. Yen K-Paths, Route Diversity, Cost Breakdown & Savings (6.4 & 6.5)
# ---------------------------------------------------------------------------
def run_yen_and_ebksp(
    G_simple: nx.DiGraph, origin, dest, p_active: float, k: int = 5
) -> tuple[list[list], pd.DataFrame, float]:
    """Generate K candidate paths, evaluate EBKSP vs. Baselines, and export visuals/CSVs."""
    t0 = time.perf_counter()
    k_paths = list(islice(nx.shortest_simple_paths(G_simple, origin, dest, weight="travel_time"), k))
    yen_ms = (time.perf_counter() - t0) * 1000.0

    if not k_paths:
        return [], pd.DataFrame(), yen_ms

    r1 = k_paths[0]
    if len(r1) >= 2:
        u, v = r1[max(0, len(r1) // 2 - 1)], r1[max(1, len(r1) // 2)]
        if G_simple.has_edge(u, v):
            G_simple[u][v]["current_load"] = 0.95 * float(G_simple[u][v]["max_capacity"])

    n = len(k_paths)
    labels = [f"Route_{i + 1}" for i in range(n)]
    edge_sets = [set(zip(p[:-1], p[1:])) for p in k_paths]
    ov_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                ov_mat[i, j] = 100.0
            else:
                denom = max(1, min(len(edge_sets[i]), len(edge_sets[j])))
                ov_mat[i, j] = round(100.0 * len(edge_sets[i].intersection(edge_sets[j])) / denom, 1)

    ov_df = pd.DataFrame(ov_mat, index=labels, columns=labels)
    ov_df.to_csv(OUT_DIR / "route_diversity_overlap.csv")

    plt.figure(figsize=(7, 5.5))
    im = plt.imshow(ov_mat, cmap="YlOrRd", vmin=0, vmax=100)
    plt.colorbar(im, label="Edge Overlap (%)")
    plt.xticks(range(n), labels, rotation=25)
    plt.yticks(range(n), labels)
    for i in range(n):
        for j in range(n):
            plt.text(j, i, f"{ov_mat[i, j]:.0f}%", ha="center", va="center", fontsize=9)
    plt.title("Candidate Route Edge Overlap Matrix", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "route_diversity_heatmap.png", dpi=300)
    plt.close()

    if all("x" in G_simple.nodes[node] and "y" in G_simple.nodes[node] for p in k_paths for node in p):
        fig, ax = plt.subplots(figsize=(8, 8))
        for u, v in G_simple.edges():
            ax.plot(
                [G_simple.nodes[u]["x"], G_simple.nodes[v]["x"]],
                [G_simple.nodes[u]["y"], G_simple.nodes[v]["y"]],
                color="#cccccc",
                linewidth=0.7,
                zorder=1,
            )
        for idx, path in enumerate(k_paths):
            ax.plot(
                [G_simple.nodes[node]["x"] for node in path],
                [G_simple.nodes[node]["y"] for node in path],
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
        fig.savefig(OUT_DIR / "candidate_routes_map.png", dpi=300)
        plt.close(fig)

    alpha, beta, gamma, eta = 1.0, 500.0, 0.1, 1000.0
    rows = []
    for i, path in enumerate(k_paths):
        t_free = 0.0
        t_cong = 0.0
        dist_m = 0.0
        max_r = 0.0
        w_sum = 0.0
        t_sum = 0.0
        for u, v in zip(path[:-1], path[1:]):
            ed = G_simple[u][v]
            st = float(ed.get("travel_time", 10.0) or 10.0)
            sl = float(ed.get("length", 100.0) or 100.0)
            cap = max(1.0, float(ed.get("max_capacity", 65.0)))
            ld = max(0.0, float(ed.get("current_load", 0.0)))
            r = ld / cap
            t_free += st
            t_cong += st * (1.0 + 0.35 * (r ** 2))
            dist_m += sl
            max_r = max(max_r, r)
            w_sum += r * st
            t_sum += st

        c_idx = 0.5 * max_r + 0.5 * (w_sum / max(1e-6, t_sum))
        c_time = alpha * t_free
        c_pers = beta * p_active if i == 0 else 0.0
        c_dist = gamma * dist_m
        c_load = eta * c_idx
        ebksp_cost = c_time + c_pers + c_dist + c_load

        rows.append(
            {
                "Route_ID": f"Route_{i + 1}",
                "Travel_Time_Sec": round(t_free, 1),
                "Congested_Time_Sec": round(t_cong, 1),
                "Distance_Meters": round(dist_m, 1),
                "Max_Congestion_Ratio": round(max_r, 3),
                "Baseline_Score": round(t_free, 2),
                "cost_time": round(c_time, 2),
                "cost_persistence": round(c_pers, 2),
                "cost_distance": round(c_dist, 2),
                "cost_load": round(c_load, 2),
                "EBKSP_Cost": round(ebksp_cost, 2),
            }
        )

    df_routes = pd.DataFrame(rows)
    df_routes.to_csv(OUT_DIR / "ebksp_vs_baseline_comparison.csv", index=False)

    x = np.arange(len(df_routes))
    b1 = df_routes["cost_time"].to_numpy()
    b2 = df_routes["cost_persistence"].to_numpy()
    b3 = df_routes["cost_distance"].to_numpy()
    b4 = df_routes["cost_load"].to_numpy()
    plt.figure(figsize=(9, 5.5))
    plt.bar(x, b1, label="Travel Time")
    plt.bar(x, b2, bottom=b1, label="Persistence Risk")
    plt.bar(x, b3, bottom=b1 + b2, label="Distance")
    plt.bar(x, b4, bottom=b1 + b2 + b3, label="Congestion / Load")
    plt.xticks(x, df_routes["Route_ID"])
    plt.ylabel("Cost Contribution")
    plt.title("EBKSP Cost Breakdown by Component", fontweight="bold")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cost_component_breakdown.png", dpi=300)
    plt.close()

    dijk = df_routes.iloc[0]
    yen_b = df_routes.loc[df_routes["Travel_Time_Sec"].idxmin()]
    ebksp_b = df_routes.loc[df_routes["EBKSP_Cost"].idxmin()]
    base_t = max(1e-6, float(dijk["Congested_Time_Sec"]))

    sav_df = pd.DataFrame(
        [
            {
                "Method": "Dijkstra (Shortest Free-Flow)",
                "Selected_Route": dijk["Route_ID"],
                "Congested_Time_Sec": dijk["Congested_Time_Sec"],
                "Saved_vs_Dijkstra_Sec": 0.0,
                "Saved_vs_Dijkstra_Pct": 0.0,
            },
            {
                "Method": "Yen K-Shortest (Min Free-Flow)",
                "Selected_Route": yen_b["Route_ID"],
                "Congested_Time_Sec": yen_b["Congested_Time_Sec"],
                "Saved_vs_Dijkstra_Sec": round(float(dijk["Congested_Time_Sec"]) - float(yen_b["Congested_Time_Sec"]), 2),
                "Saved_vs_Dijkstra_Pct": round(100.0 * (float(dijk["Congested_Time_Sec"]) - float(yen_b["Congested_Time_Sec"])) / base_t, 2),
            },
            {
                "Method": "EBKSP (Proposed)",
                "Selected_Route": ebksp_b["Route_ID"],
                "Congested_Time_Sec": ebksp_b["Congested_Time_Sec"],
                "Saved_vs_Dijkstra_Sec": round(float(dijk["Congested_Time_Sec"]) - float(ebksp_b["Congested_Time_Sec"]), 2),
                "Saved_vs_Dijkstra_Pct": round(100.0 * (float(dijk["Congested_Time_Sec"]) - float(ebksp_b["Congested_Time_Sec"])) / base_t, 2),
            },
        ]
    )
    sav_df.to_csv(OUT_DIR / "travel_time_savings.csv", index=False)

    return k_paths, df_routes, yen_ms


# ---------------------------------------------------------------------------
# 5. Closed-Loop Simulation, CSI Comparison & Ablations A–E (6.6)
# ---------------------------------------------------------------------------
def _route_c_idx(G_simple: nx.DiGraph, path: list) -> float:
    max_r = 0.0
    w_num = 0.0
    w_den = 0.0
    for u, v in zip(path[:-1], path[1:]):
        ed = G_simple[u][v]
        cap = max(1.0, float(ed.get("max_capacity", 65.0)))
        ld = max(0.0, float(ed.get("current_load", 0.0)))
        st = max(1.0, float(ed.get("travel_time", 10.0)))
        r = ld / cap
        max_r = max(max_r, r)
        w_num += r * st
        w_den += st
    return 0.6 * max_r + 0.4 * (w_num / max(1e-6, w_den))


def _path_real_time(G_simple: nx.DiGraph, path: list) -> float:
    tot = 0.0
    for u, v in zip(path[:-1], path[1:]):
        ed = G_simple[u][v]
        st = float(ed.get("travel_time", 10.0) or 10.0)
        cap = max(1.0, float(ed.get("max_capacity", 65.0)))
        ld = max(0.0, float(ed.get("current_load", 0.0)))
        r = ld / cap
        tot += st * (1.0 + 0.25 * (r ** 2))
    return tot


def _plot_heatmap(G_simple: nx.DiGraph, title: str, out_file: Path) -> None:
    if not all("x" in G_simple.nodes[u] and "y" in G_simple.nodes[v] for u, v in G_simple.edges()):
        return
    fig, ax = plt.subplots(figsize=(8, 8))
    for u, v, ed in G_simple.edges(data=True):
        cap = max(1.0, float(ed.get("max_capacity", 65.0)))
        ratio = float(ed.get("current_load", 0.0)) / cap
        col = "#2ecc71" if ratio < 0.5 else ("#f1c40f" if ratio < 0.85 else "#e74c3c")
        ax.plot(
            [G_simple.nodes[u]["x"], G_simple.nodes[v]["x"]],
            [G_simple.nodes[u]["y"], G_simple.nodes[v]["y"]],
            color=col,
            linewidth=1.3,
        )
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    fig.tight_layout()
    fig.savefig(out_file, dpi=300)
    plt.close(fig)


def simulate_closed_loop(
    G_simple: nx.DiGraph,
    paths: list[list],
    test_df: pd.DataFrame,
    num_vehicles: int = 100,
    alpha: float = 1.0,
    beta: float = 350.0,
    gamma: float = 0.1,
    eta: float = 800.0,
    balancing_mode: str = "ebksp",
    dynamic_update: bool = True,
    reroute_policy: str = "persistence_aware",
    persistence_threshold: float = 0.60,
    p_scale: float = 1.0,
    save_artifacts: bool = False,
    seed: int = 42,
) -> dict:
    """Run closed-loop simulation using real calibrated test survival predictions."""
    if save_artifacts:
        _plot_heatmap(G_simple, "Congestion Before Routing", OUT_DIR / "network_heatmap_before.png")

    rng = np.random.default_rng(seed)
    etas_min = rng.uniform(20.0, 120.0, size=num_vehicles)
    sampled = test_df.sample(
        n=num_vehicles, replace=len(test_df) < num_vehicles, random_state=seed
    ).reset_index(drop=True)

    p_preds = np.clip(
        np.array(
            [
                lognormal_survival_at_t(
                    float(etas_min[i]),
                    float(sampled.loc[i, "cal_q10"]),
                    float(sampled.loc[i, "pred_q50"]),
                    float(sampled.loc[i, "cal_q90"]),
                )
                for i in range(num_vehicles)
            ],
            dtype=float,
        )
        * p_scale,
        0.0,
        1.0,
    )
    true_active = sampled["true_duration_min"].to_numpy(dtype=float) > etas_min

    history = {f"Route_{i + 1}": [] for i in range(len(paths))}
    route_counts = {f"Route_{i + 1}": 0 for i in range(len(paths))}
    rerank_rows = []
    realized_t_list = []
    oracle_t_list = []
    queue_list = []
    total_delay = 0.0
    unnec_div = 0
    missed_div = 0
    cost_ms = 0.0
    upd_ms = 0.0

    for idx_v in range(num_vehicles):
        veh_id = idx_v + 1
        t0 = time.perf_counter()
        p_val = float(p_preds[idx_v])

        if reroute_policy == "always":
            should_divert = True
        elif reroute_policy == "incident_only":
            should_divert = p_val > 0.05
        else:
            should_divert = p_val >= persistence_threshold

        best_cost = float("inf")
        best_idx = 0
        route_info = []

        for i, path in enumerate(paths):
            base_t = sum(float(G_simple[u][v].get("travel_time", 10.0) or 10.0) for u, v in zip(path[:-1], path[1:]))
            dist_m = sum(float(G_simple[u][v].get("length", 100.0) or 100.0) for u, v in zip(path[:-1], path[1:]))
            c_idx = _route_c_idx(G_simple, path)
            history[f"Route_{i + 1}"].append(c_idx * 100.0)
            route_info.append((i, base_t, dist_m, c_idx))

            inc_pen = (beta * p_val) if i == 0 else 0.0
            if not should_divert:
                cost = 0.0 if i == 0 else float("inf")
            elif balancing_mode == "none":
                cost = (alpha * base_t) + inc_pen + (gamma * dist_m)
            elif balancing_mode == "popularity":
                pop_r = route_counts[f"Route_{i + 1}"] / max(1, veh_id - 1)
                cost = (alpha * base_t) + inc_pen + (gamma * dist_m) + (eta * pop_r)
            else:
                pen = eta if c_idx < 0.85 else (eta * 10.0)
                cost = (alpha * base_t) + inc_pen + (gamma * dist_m) + (pen * c_idx)

            if cost < best_cost:
                best_cost = cost
                best_idx = i

        cost_ms += (time.perf_counter() - t0) * 1000.0

        act_flag = bool(true_active[idx_v])
        if best_idx > 0 and not act_flag:
            unnec_div += 1
        elif best_idx == 0 and act_flag:
            missed_div += 1

        chosen_path = paths[best_idx]
        chosen_base_t = route_info[best_idx][1]

        t1 = time.perf_counter()
        route_counts[f"Route_{best_idx + 1}"] += 1
        if dynamic_update:
            for u, v in zip(chosen_path[:-1], chosen_path[1:]):
                G_simple[u][v]["current_load"] = float(G_simple[u][v].get("current_load", 0.0)) + 1.0
        upd_ms += (time.perf_counter() - t1) * 1000.0

        post_chosen_t = _path_real_time(G_simple, chosen_path)
        if best_idx == 0 and not act_flag:
            post_chosen_t = chosen_base_t

        cf_times = []
        for idx_p, cand_p in enumerate(paths):
            ct = _path_real_time(G_simple, cand_p)
            if idx_p == 0 and not act_flag:
                ct = sum(float(G_simple[u][v].get("travel_time", 10.0) or 10.0) for u, v in zip(cand_p[:-1], cand_p[1:]))
            cf_times.append(ct)

        realized_t_list.append(post_chosen_t)
        oracle_t_list.append(min(cf_times))
        total_delay += max(0.0, post_chosen_t - chosen_base_t)

        q_len = sum(
            max(0.0, float(d.get("current_load", 0.0)) - float(d.get("max_capacity", 65.0)))
            for _, _, d in G_simple.edges(data=True)
        )
        queue_list.append(q_len)

        if veh_id in {1, 20, 40, 60, 80, 100} or veh_id % 20 == 0:
            rerank_rows.append(
                {
                    "Vehicle_Batch": veh_id,
                    "Best_Route": f"Route_{best_idx + 1}",
                    "Best_Cost": round(best_cost, 2),
                }
            )

    if save_artifacts:
        _plot_heatmap(G_simple, f"Congestion After {num_vehicles} Vehicles", OUT_DIR / "network_heatmap_after.png")
        pd.DataFrame(rerank_rows).to_csv(OUT_DIR / "dynamic_route_reranking.csv", index=False)

        plt.figure(figsize=(10, 6))
        x_ax = range(1, num_vehicles + 1)
        for idx_r, (r_name, sat_vals) in enumerate(history.items()):
            plt.plot(x_ax, sat_vals, linewidth=2.5, color=ROUTE_PALETTE[idx_r % len(ROUTE_PALETTE)], label=r_name)
        plt.axhline(y=100, color="black", linestyle="--", linewidth=2, label="100% Capacity")
        plt.axhline(y=85, color="gray", linestyle=":", linewidth=1.5, label="85% Threshold")
        plt.title("Closed-Loop Route Congestion Trajectory", fontweight="bold")
        plt.xlabel("Routed Vehicles")
        plt.ylabel("Route Congestion Index (%)")
        plt.xlim(1, num_vehicles)
        plt.legend(loc="upper left")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "capacity_saturation_chart.png", dpi=300)
        plt.close()

    ratios = [
        float(d.get("current_load", 0.0)) / max(1.0, float(d.get("max_capacity", 65.0)))
        for _, _, d in G_simple.edges(data=True)
    ]
    csi = float(np.std(ratios)) if ratios else 0.0
    regret = float(np.mean(np.maximum(0.0, np.array(realized_t_list) - np.array(oracle_t_list))))
    avg_tt = float(np.mean(realized_t_list))
    max_sat = float(np.max([max(v) for v in history.values()])) if history else 0.0
    mean_sat = float(np.mean([np.mean(v) for v in history.values()])) if history else 0.0

    kpi_df = pd.DataFrame(
        [
            {
                "num_vehicles": num_vehicles,
                "avg_travel_time_sec": round(avg_tt, 2),
                "total_delay_sec": round(total_delay, 2),
                "throughput_vehicles": num_vehicles,
                "mean_queue_length": round(float(np.mean(queue_list)), 2),
                "congestion_shift_index_csi": round(csi, 4),
                "udr": round(unnec_div / max(1, num_vehicles), 4),
                "mdr": round(missed_div / max(1, num_vehicles), 4),
                "mean_rerouting_regret_sec": round(regret, 2),
                "max_saturation_pct": round(max_sat, 2),
                "mean_saturation_pct": round(mean_sat, 2),
            }
        ]
    )
    if save_artifacts:
        kpi_df.to_csv(OUT_DIR / "routing_kpis.csv", index=False)

    return {"kpis": kpi_df, "cost_ms": cost_ms, "upd_ms": upd_ms}


def _fresh_bottleneck_graph(base_graph: nx.DiGraph, bottleneck_path: list) -> nx.DiGraph:
    g = base_graph.copy(as_view=False)
    for _, _, d in g.edges(data=True):
        d["current_load"] = 0.0
    if len(bottleneck_path) >= 2:
        u, v = bottleneck_path[max(0, len(bottleneck_path) // 2 - 1)], bottleneck_path[max(1, len(bottleneck_path) // 2)]
        if g.has_edge(u, v):
            g[u][v]["current_load"] = 0.85 * float(g[u][v]["max_capacity"])
    return g


def main() -> None:
    print("=== REAL-DATA ROUTING & EVALUATION RUNNER ===")
    test_df = load_real_calibrated_test_df(max_rows=500, seed=42)
    print(f"[DATA] Loaded {len(test_df)} real calibrated test incidents.")

    p_active, eta_ms, udr_mdr_df = run_arrival_engine(
        test_df, distance_km=42.0, speed_kmh=60.0, threshold=0.60
    )
    print(f"[6.2] P_active={p_active*100:.1f}% ({eta_ms:.3f} ms)")
    print(udr_mdr_df.to_string(index=False))

    audit_df, shap_ms = run_causal_firewall(top_k=8)
    print(f"\n[6.3] Causal Firewall ({shap_ms:.3f} ms) - Agreement={audit_df['Logic_Validated'].mean()*100:.1f}%:")
    print(audit_df[["Feature", "Local_SHAP_Value", "SHAP_Direction", "HBDM_True_Hazard", "Logic_Validated"]].to_string(index=False))

    raw_g = load_or_fetch_graph(center_coords=(12.7509, 80.1972), radius_meters=1500)
    simple_g = build_simple_graph(raw_g, base_capacity_per_lane=65.0, initial_load_frac=0.05, seed=42)
    od = select_connected_od(simple_g)
    if od is None:
        raise RuntimeError("No connected OD pair found in graph.")

    paths, df_routes, yen_ms = run_yen_and_ebksp(simple_g, od[0], od[1], p_active=p_active, k=5)
    print(f"\n[6.4–6.5] Generated {len(paths)} routes ({yen_ms:.3f} ms):")
    print(df_routes[["Route_ID", "Travel_Time_Sec", "Congested_Time_Sec", "Max_Congestion_Ratio", "EBKSP_Cost"]].to_string(index=False))

    sim_g = _fresh_bottleneck_graph(simple_g, paths[0])
    sim_out = simulate_closed_loop(sim_g, paths, test_df, num_vehicles=100, save_artifacts=True, seed=42)
    print("\n[6.6] Closed-Loop KPIs (100 vehicles):")
    print(sim_out["kpis"].to_string(index=False))

    csi_rows = []
    for m_name, kw in [
        ("Dijkstra", dict(balancing_mode="none", alpha=1.0, beta=0.0, gamma=0.0, eta=0.0)),
        ("Yen", dict(balancing_mode="popularity", alpha=1.0, beta=0.0, gamma=0.1, eta=200.0)),
        ("EBKSP (Proposed)", dict(balancing_mode="ebksp", alpha=1.0, beta=350.0, gamma=0.1, eta=800.0)),
    ]:
        res = simulate_closed_loop(_fresh_bottleneck_graph(simple_g, paths[0]), paths, test_df, num_vehicles=100, seed=42, **kw)
        k_row = res["kpis"].iloc[0]
        csi_rows.append(
            {
                "Method": m_name,
                "CSI": k_row["congestion_shift_index_csi"],
                "Avg_Travel_Time_Sec": k_row["avg_travel_time_sec"],
                "Total_Delay_Sec": k_row["total_delay_sec"],
                "UDR": k_row["udr"],
                "MDR": k_row["mdr"],
                "Regret_Sec": k_row["mean_rerouting_regret_sec"],
            }
        )
    csi_df = pd.DataFrame(csi_rows)
    csi_df.to_csv(OUT_DIR / "csi_method_comparison.csv", index=False)
    print("\n[CSI COMPARISON]:")
    print(csi_df.to_string(index=False))

    ab_configs = [
        ("Ablation_A_TravelTimeOnly", dict(alpha=1.0, beta=0.0, gamma=0.0, eta=0.0, balancing_mode="none")),
        ("Ablation_A_TimePlusCapacity", dict(alpha=1.0, beta=0.0, gamma=0.1, eta=800.0, balancing_mode="ebksp")),
        ("Ablation_A_TimeCapPersistence", dict(alpha=1.0, beta=350.0, gamma=0.1, eta=800.0, balancing_mode="ebksp")),
        ("Ablation_B_DropPersistence", dict(alpha=1.0, beta=0.0, gamma=0.1, eta=800.0, balancing_mode="ebksp")),
        ("Ablation_B_DropLoad", dict(alpha=1.0, beta=350.0, gamma=0.1, eta=0.0, balancing_mode="ebksp")),
        ("Ablation_B_DropDistance", dict(alpha=1.0, beta=350.0, gamma=0.0, eta=800.0, balancing_mode="ebksp")),
        ("Ablation_C_NoBalancing", dict(alpha=1.0, beta=350.0, gamma=0.1, eta=0.0, balancing_mode="none")),
        ("Ablation_C_PopularityBalancing", dict(alpha=1.0, beta=350.0, gamma=0.1, eta=800.0, balancing_mode="popularity")),
        ("Ablation_C_EBKSPBalancing", dict(alpha=1.0, beta=350.0, gamma=0.1, eta=800.0, balancing_mode="ebksp")),
        ("Ablation_D_StaticGraph", dict(dynamic_update=False)),
        ("Ablation_D_DynamicGraph", dict(dynamic_update=True)),
        ("Ablation_E_AlwaysReroute", dict(reroute_policy="always", p_scale=1.0)),
        ("Ablation_E_IncidentExists", dict(reroute_policy="incident_only", p_scale=0.5)),
        ("Ablation_E_PersistenceAware", dict(reroute_policy="persistence_aware", persistence_threshold=0.60, p_scale=1.0)),
    ]
    ab_rows = []
    for exp_name, kw in ab_configs:
        res = simulate_closed_loop(_fresh_bottleneck_graph(simple_g, paths[0]), paths, test_df, num_vehicles=60, seed=42, **kw)
        rec = res["kpis"].iloc[0].to_dict()
        rec["Experiment"] = exp_name
        ab_rows.append(rec)
    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(OUT_DIR / "ablations_a_to_e.csv", index=False)

    rt_df = pd.DataFrame(
        [
            {"Component": "ETA Engine", "Runtime_ms": round(eta_ms, 3)},
            {"Component": "SHAP Check", "Runtime_ms": round(shap_ms, 3)},
            {"Component": "Yen K Paths", "Runtime_ms": round(yen_ms, 3)},
            {"Component": "Cost Evaluation", "Runtime_ms": round(sim_out["cost_ms"], 3)},
            {"Component": "Graph Update", "Runtime_ms": round(sim_out["upd_ms"], 3)},
        ]
    )
    rt_df.to_csv(OUT_DIR / "runtime_metrics.csv", index=False)
    print("\n[RUNTIME METRICS (ms)]:")
    print(rt_df.to_string(index=False))
    print(f"\n[DONE] All real-data outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()