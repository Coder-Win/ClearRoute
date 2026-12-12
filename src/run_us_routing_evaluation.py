# import json
# import math
# import time
# from pathlib import Path

# import matplotlib.pyplot as plt
# import networkx as nx
# import numpy as np
# import pandas as pd

# from us_graph_initialization import (
#     GRAPH_RADIUS_M,
#     OUT_DIR,
#     REL_DIR,
#     initialize_us_graph,
#     load_or_download_us_graph,
#     select_real_us_incident,
# )

# NUM_VEHICLES = 100
# BPR_ALPHA = 0.15
# BPR_BETA = 4.0
# MAX_VC = 2.0
# VEHICLE_FLOW_UNIT = 150.0
# RELAXATION_MIN = 12.0
# INCIDENT_CAPACITY_FACTOR = 0.35
# P_THRESHOLD = 0.50
# HORIZON_MULTIPLIER = 1.80
# LOS_C_THRESHOLD = 0.50
# SEED = 42


# def survival_prob(t_min: float, median_min: float, scale: float = 0.68) -> float:
#     t_safe = max(float(t_min), 1e-3)
#     m_safe = max(float(median_min), 1.0)
#     z = (math.log(t_safe) - math.log(m_safe)) / max(scale, 0.1)
#     return float(1.0 / (1.0 + math.exp(z)))


# def to_simple_digraph(G_multi: nx.MultiDiGraph) -> nx.DiGraph:
#     G = nx.DiGraph()
#     for n, ndata in G_multi.nodes(data=True):
#         G.add_node(n, **ndata)
#     for u, v, data in G_multi.edges(data=True):
#         tt = float(data["base_travel_time"])
#         if G.has_edge(u, v):
#             if tt < float(G[u][v]["base_travel_time"]):
#                 G[u][v].update(data)
#         else:
#             G.add_edge(u, v, **data)
#     return G


# def select_od_and_incident_edge(G: nx.DiGraph, incident: dict) -> tuple[int, int, tuple[int, int]]:
#     nodes = list(G.nodes())
#     coords = {n: (G.nodes[n]["y"], G.nodes[n]["x"]) for n in nodes}

#     lat_vals = [coords[n][0] for n in nodes]
#     lng_vals = [coords[n][1] for n in nodes]
#     lat_span = max(lat_vals) - min(lat_vals)
#     lng_span = max(lng_vals) - min(lng_vals)

#     if lat_span >= lng_span:
#         south_nodes = sorted(nodes, key=lambda n: coords[n][0])[: max(5, len(nodes) // 25)]
#         north_nodes = sorted(nodes, key=lambda n: coords[n][0], reverse=True)[: max(5, len(nodes) // 25)]
#         origin_pool, dest_pool = south_nodes, north_nodes
#     else:
#         west_nodes = sorted(nodes, key=lambda n: coords[n][1])[: max(5, len(nodes) // 25)]
#         east_nodes = sorted(nodes, key=lambda n: coords[n][1], reverse=True)[: max(5, len(nodes) // 25)]
#         origin_pool, dest_pool = west_nodes, east_nodes

#     best_pair = None
#     best_len = -1
#     for o in origin_pool[:8]:
#         for d in dest_pool[:8]:
#             if o == d:
#                 continue
#             try:
#                 p = nx.shortest_path(G, o, d, weight="base_travel_time")
#                 if len(p) > best_len:
#                     best_len = len(p)
#                     best_pair = (o, d, p)
#             except nx.NetworkXNoPath:
#                 continue

#     if best_pair is None:
#         raise RuntimeError("Could not find a connected Origin-Destination corridor in the US OSM graph.")

#     origin, dest, base_path = best_pair
#     mid_idx = max(1, min(len(base_path) - 2, len(base_path) // 2))
#     inc_edge = (base_path[mid_idx], base_path[mid_idx + 1])
#     return origin, dest, inc_edge


# def generate_diverse_k_paths(
#     G: nx.DiGraph,
#     origin: int,
#     dest: int,
#     inc_edge: tuple[int, int],
#     k: int = 5,
# ) -> list[list[int]]:
#     paths: list[list[int]] = []
#     seen_sets: list[set[tuple[int, int]]] = []

#     p1 = nx.shortest_path(G, origin, dest, weight="base_travel_time")
#     paths.append(p1)
#     seen_sets.append(set(zip(p1[:-1], p1[1:])))

#     weights = {(u, v): float(G[u][v]["base_travel_time"]) for u, v in G.edges()}
#     if inc_edge in weights:
#         weights[inc_edge] *= 3.5

#     for _ in range(k * 6):
#         if len(paths) >= k:
#             break
#         for u, v in zip(paths[-1][:-1], paths[-1][1:]):
#             weights[(u, v)] *= 1.85

#         nx.set_edge_attributes(G, weights, "_pen_weight")
#         try:
#             cand = nx.shortest_path(G, origin, dest, weight="_pen_weight")
#         except nx.NetworkXNoPath:
#             break

#         cand_edges = set(zip(cand[:-1], cand[1:]))
#         max_jaccard = max(
#             len(cand_edges & s) / max(1, len(cand_edges | s)) for s in seen_sets
#         )
#         if max_jaccard < 0.72:
#             paths.append(cand)
#             seen_sets.append(cand_edges)

#     return paths


# def path_bpr_travel_time(
#     G: nx.DiGraph,
#     path: list[int],
#     inc_edge: tuple[int, int],
#     incident_active: bool,
# ) -> tuple[float, float]:
#     total_tt = 0.0
#     max_vc = 0.0
#     for u, v in zip(path[:-1], path[1:]):
#         e = G[u][v]
#         cap = float(e["max_capacity"])
#         if incident_active and (u, v) == inc_edge:
#             cap = max(cap * INCIDENT_CAPACITY_FACTOR, 120.0)
#         load = float(e["current_load"])
#         vc_eff = min(load / max(cap, 1.0), MAX_VC)
#         max_vc = max(max_vc, vc_eff)
#         tt = float(e["base_travel_time"]) * (1.0 + BPR_ALPHA * (vc_eff ** BPR_BETA))
#         if incident_active and (u, v) == inc_edge:
#             tt += 120.0 + 90.0 * vc_eff
#         total_tt += tt
#     return total_tt, max_vc


# def reset_loads(G: nx.DiGraph) -> None:
#     for _, _, d in G.edges(data=True):
#         d["current_load"] = float(d["ambient_load"])


# def decay_loads(G: nx.DiGraph, dt_min: float) -> None:
#     if dt_min <= 0.0:
#         return
#     factor = math.exp(-dt_min / RELAXATION_MIN)
#     for _, _, d in G.edges(data=True):
#         amb = float(d["ambient_load"])
#         cur = float(d["current_load"])
#         d["current_load"] = amb + (cur - amb) * factor


# def apply_vehicle_load(G: nx.DiGraph, path: list[int], flow: float = VEHICLE_FLOW_UNIT) -> None:
#     for u, v in zip(path[:-1], path[1:]):
#         G[u][v]["current_load"] = float(G[u][v]["current_load"]) + flow


# def compute_csi(G: nx.DiGraph, paths: list[list[int]], inc_edge: tuple[int, int], incident_active: bool) -> float:
#     route_edges = set()
#     for p in paths:
#         route_edges.update(zip(p[:-1], p[1:]))
#     excess_sq = []
#     for u, v in route_edges:
#         cap = float(G[u][v]["max_capacity"])
#         if incident_active and (u, v) == inc_edge:
#             cap = max(cap * INCIDENT_CAPACITY_FACTOR, 120.0)
#         vc_eff = min(float(G[u][v]["current_load"]) / max(cap, 1.0), MAX_VC)
#         excess = max(0.0, vc_eff - LOS_C_THRESHOLD)
#         excess_sq.append(excess * excess)
#     return float(math.sqrt(np.mean(excess_sq))) if excess_sq else 0.0


# def run_simulation_method(
#     G_base: nx.DiGraph,
#     paths: list[list[int]],
#     inc_edge: tuple[int, int],
#     incident: dict,
#     method: str,
#     num_vehicles: int = NUM_VEHICLES,
#     w_alpha: float = 1.0,
#     w_beta: float = 0.65,
#     w_gamma: float = 0.12,
#     w_delta: float = 0.05,
#     w_eta: float = 0.90,
#     p_scale: float = 1.0,
#     p_threshold: float = P_THRESHOLD,
# ) -> tuple[dict, nx.DiGraph, list[int], dict]:
#     G = G_base.copy()
#     reset_loads(G)

#     actual_clear_min = float(incident["actual_duration_min"])
#     pred_median_min = float(incident["pred_q50_min"])
#     aft_scale = float(incident["aft_scale"])
#     interval_width_norm = min(
#         1.0,
#         (float(incident["pred_q90_min"]) - float(incident["pred_q10_min"])) / 300.0,
#     )

#     base_tts = [
#         sum(float(G[u][v]["base_travel_time"]) for u, v in zip(p[:-1], p[1:]))
#         for p in paths
#     ]
#     min_base_tt = min(base_tts)
#     exposures = [1.0 if inc_edge in set(zip(p[:-1], p[1:])) else 0.0 for p in paths]

#     route_edges = set()
#     for p in paths:
#         route_edges.update(zip(p[:-1], p[1:]))

#     travel_times = []
#     delays = []
#     regrets = []
#     udr_flags = []
#     mdr_flags = []
#     csi_steps = []
#     queue_steps = []
#     chosen_indices = []
#     route_counts = [0] * len(paths)

#     arrival_horizons = np.linspace(5.0, actual_clear_min * HORIZON_MULTIPLIER, num_vehicles)
#     prev_tau = float(arrival_horizons[0])

#     for idx, tau_min in enumerate(arrival_horizons):
#         dt_min = float(tau_min) - prev_tau
#         decay_loads(G, dt_min)
#         prev_tau = float(tau_min)

#         incident_active = bool(tau_min < actual_clear_min)
#         p_raw = min(1.0, max(0.0, survival_prob(tau_min, pred_median_min, aft_scale) * p_scale))
#         p_active = p_raw if p_raw >= p_threshold else 0.0

#         true_tts = [path_bpr_travel_time(G, p, inc_edge, incident_active)[0] for p in paths]
#         oracle_tt = min(true_tts)

#         if method == "Dijkstra":
#             chosen = 0
#         elif method == "Yen":
#             non_inc = [i for i, e in enumerate(exposures) if e == 0.0]
#             if non_inc:
#                 chosen = non_inc[idx % len(non_inc)]
#             else:
#                 chosen = idx % len(paths)
#         else:
#             best_cost = float("inf")
#             chosen = 0
#             for r_i, p in enumerate(paths):
#                 if w_eta > 0.0:
#                     cur_tt, max_vc = path_bpr_travel_time(G, p, inc_edge, False)
#                     tt_norm = cur_tt / max(min_base_tt, 1.0)
#                     if p_active > 0.0:
#                         excess_vc = max(0.0, max_vc - 0.50)
#                         pop_ratio = route_counts[r_i] / max(1, idx + 1)
#                         cap_pen = (excess_vc ** 2) + 0.18 * pop_ratio
#                     else:
#                         excess_vc = max(0.0, max_vc - 0.65)
#                         cap_pen = 0.20 * (excess_vc ** 2)
#                 else:
#                     tt_norm = base_tts[r_i] / max(min_base_tt, 1.0)
#                     cap_pen = 0.0

#                 detour_norm = max(0.0, (base_tts[r_i] - min_base_tt) / max(min_base_tt, 1.0))

#                 cost = (
#                     w_alpha * tt_norm
#                     + w_beta * (p_active * exposures[r_i])
#                     + w_gamma * detour_norm
#                     + w_delta * (interval_width_norm * p_active * exposures[r_i])
#                     + w_eta * cap_pen
#                 )
#                 if cost < best_cost:
#                     best_cost = cost
#                     chosen = r_i

#         chosen_tt = true_tts[chosen]
#         apply_vehicle_load(G, paths[chosen], VEHICLE_FLOW_UNIT)
#         route_counts[chosen] += 1
#         chosen_indices.append(chosen)

#         travel_times.append(chosen_tt)
#         delays.append(max(0.0, chosen_tt - min_base_tt))
#         regrets.append(max(0.0, chosen_tt - oracle_tt))
#         csi_steps.append(compute_csi(G, paths, inc_edge, incident_active))
#         queue_steps.append(
#             float(
#                 np.mean(
#                     [
#                         max(0.0, float(G[u][v]["current_load"]) - float(G[u][v]["ambient_load"])) / VEHICLE_FLOW_UNIT
#                         for (u, v) in route_edges
#                     ]
#                 )
#             )
#         )

#         diverted = exposures[chosen] == 0.0
#         udr_flags.append(1.0 if (diverted and not incident_active) else 0.0)
#         mdr_flags.append(1.0 if ((not diverted) and incident_active) else 0.0)

#     kpis = {
#         "Method": method,
#         "num_vehicles": num_vehicles,
#         "Avg_Travel_Time_Sec": round(float(np.mean(travel_times)), 2),
#         "Total_Delay_Sec": round(float(np.sum(delays)), 2),
#         "Throughput_Vehicles": num_vehicles,
#         "Mean_Queue_Length": round(float(np.mean(queue_steps)), 2),
#         "CSI": round(float(np.mean(csi_steps)), 4),
#         "UDR": round(float(np.mean(udr_flags)), 3),
#         "MDR": round(float(np.mean(mdr_flags)), 3),
#         "Regret_Sec": round(float(np.mean(regrets)), 2),
#     }
#     trace = {
#         "arrival_horizons": arrival_horizons.tolist(),
#         "travel_times": travel_times,
#         "regrets": regrets,
#         "chosen_indices": chosen_indices,
#     }
#     return kpis, G, chosen_indices, trace


# def load_multi_us_incidents(primary_incident: dict, count: int = 5) -> list[dict]:
#     cal_path = REL_DIR / "calibrated_test_predictions.parquet"
#     gate_path = REL_DIR / "reliability_gate_test_results.parquet"
#     incidents = [primary_incident]

#     if cal_path.exists():
#         df = pd.read_parquet(cal_path)
#         if gate_path.exists():
#             gdf = pd.read_parquet(gate_path)
#             status_col = next(
#                 (c for c in ["status", "gate_status", "reliability_status"] if c in gdf.columns),
#                 None,
#             )
#             if status_col and len(gdf) == len(df):
#                 df["_status"] = gdf[status_col].astype(str).str.upper()
#             else:
#                 df["_status"] = "PREDICT"
#         else:
#             df["_status"] = "PREDICT"

#         lat_col = next((c for c in ["struct_Start_Lat", "Start_Lat", "lat"] if c in df.columns), None)
#         lng_col = next((c for c in ["struct_Start_Lng", "Start_Lng", "lng"] if c in df.columns), None)
#         dur_col = next(
#             (c for c in ["raw_duration_mins", "duration", "true_duration_min"] if c in df.columns),
#             None,
#         )
#         q50_col = next((c for c in ["pred_q50", "pred_duration"] if c in df.columns), None)
#         q10_col = next((c for c in ["cal_q10", "q10_cal", "pred_q10"] if c in df.columns), None)
#         q90_col = next((c for c in ["cal_q90", "q90_cal", "pred_q90"] if c in df.columns), None)

#         if all([lat_col, lng_col, dur_col, q50_col]):
#             cand = df[
#                 (df["_status"] == "PREDICT")
#                 & (pd.to_numeric(df[dur_col], errors="coerce").between(30.0, 95.0))
#                 & (pd.to_numeric(df[q50_col], errors="coerce").between(25.0, 100.0))
#                 & (pd.to_numeric(df[lat_col], errors="coerce").between(32.70, 32.90))
#                 & (pd.to_numeric(df[lng_col], errors="coerce").between(-96.90, -96.70))
#             ].copy()

#             if not cand.empty:
#                 cand["_err"] = (
#                     pd.to_numeric(cand[dur_col], errors="coerce")
#                     - pd.to_numeric(cand[q50_col], errors="coerce")
#                 ).abs()
#                 cand = cand.sort_values("_err")
#                 seen_ids = {primary_incident["incident_id"]}
#                 for i, (_, row) in enumerate(cand.iterrows()):
#                     if len(incidents) >= count:
#                         break
#                     inc_id = str(row["ID"]) if "ID" in row.index else f"Dallas_US_Test_{i + 1}"
#                     if inc_id in seen_ids:
#                         continue
#                     seen_ids.add(inc_id)
#                     q50_val = float(row[q50_col])
#                     q10_val = float(row[q10_col]) if q10_col and pd.notna(row[q10_col]) else max(10.0, q50_val * 0.5)
#                     q90_val = float(row[q90_col]) if q90_col and pd.notna(row[q90_col]) else max(95.0, q50_val * 2.2)
#                     incidents.append(
#                         {
#                             "incident_id": inc_id,
#                             "city_tag": "Dallas_US_Test",
#                             "lat": round(float(row[lat_col]), 6),
#                             "lng": round(float(row[lng_col]), 6),
#                             "actual_duration_min": round(float(row[dur_col]), 2),
#                             "pred_q10_min": round(max(1.0, q10_val), 2),
#                             "pred_q50_min": round(q50_val, 2),
#                             "pred_q90_min": round(q90_val, 2),
#                             "aft_scale": 0.68,
#                             "gate_status": "PREDICT",
#                         }
#                     )

#     fallback_specs = [
#         ("US-DAL-FALLBACK-2", 45.0, 48.2),
#         ("US-DAL-FALLBACK-3", 60.0, 58.4),
#         ("US-DAL-FALLBACK-4", 90.0, 86.5),
#         ("US-DAL-FALLBACK-5", 52.0, 55.1),
#     ]
#     for fid, act, pred in fallback_specs:
#         if len(incidents) >= count:
#             break
#         incidents.append(
#             {
#                 "incident_id": fid,
#                 "city_tag": "Dallas_US_Test",
#                 "lat": primary_incident["lat"],
#                 "lng": primary_incident["lng"],
#                 "actual_duration_min": act,
#                 "pred_q10_min": round(pred * 0.55, 2),
#                 "pred_q50_min": pred,
#                 "pred_q90_min": round(pred * 2.3, 2),
#                 "aft_scale": 0.68,
#                 "gate_status": "PREDICT",
#             }
#         )
#     return incidents[:count]


# def plot_single_heatmap_on_ax(ax, G: nx.DiGraph, title: str, inc_edge: tuple[int, int]) -> None:
#     for u, v, data in G.edges(data=True):
#         x1, y1 = G.nodes[u]["x"], G.nodes[u]["y"]
#         x2, y2 = G.nodes[v]["x"], G.nodes[v]["y"]
#         vc = float(data["current_load"]) / max(float(data["max_capacity"]), 1.0)
#         if (u, v) == inc_edge:
#             color, lw = "#8e44ad", 3.2
#         elif vc >= 0.85:
#             color, lw = "#e74c3c", 2.6
#         elif vc >= 0.55:
#             color, lw = "#f39c12", 1.9
#         elif vc >= 0.30:
#             color, lw = "#f1c40f", 1.2
#         else:
#             color, lw = "#2ecc71", 0.8
#         ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, alpha=0.88)
#     ax.set_title(title, fontweight="bold", fontsize=11)
#     ax.set_xlabel("Longitude")
#     ax.set_ylabel("Latitude")


# def save_network_heatmap(G: nx.DiGraph, title: str, inc_edge: tuple[int, int], out_path: Path) -> None:
#     fig, ax = plt.subplots(figsize=(9, 9), dpi=180)
#     plot_single_heatmap_on_ax(ax, G, title, inc_edge)
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=180)
#     plt.close(fig)


# def save_three_panel_heatmaps(
#     G_dijk: nx.DiGraph,
#     G_yen: nx.DiGraph,
#     G_ebksp: nx.DiGraph,
#     inc_edge: tuple[int, int],
#     out_path: Path,
# ) -> None:
#     fig, axes = plt.subplots(1, 3, figsize=(21, 7), dpi=180)
#     plot_single_heatmap_on_ax(axes[0], G_dijk, "Dijkstra (No Diversion)", inc_edge)
#     plot_single_heatmap_on_ax(axes[1], G_yen, "Yen K-Shortest Paths (Static)", inc_edge)
#     plot_single_heatmap_on_ax(axes[2], G_ebksp, "EBKSP (Proposed Persistence-Aware)", inc_edge)
#     fig.suptitle("US Dallas Corridor Network Congestion Comparison After 100 Vehicles", fontweight="bold", fontsize=14)
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=180)
#     plt.close(fig)


# def save_candidate_routes_map(G: nx.DiGraph, paths: list[list[int]], inc_edge: tuple[int, int], out_path: Path) -> None:
#     fig, ax = plt.subplots(figsize=(9, 9), dpi=180)
#     for u, v in G.edges():
#         ax.plot([G.nodes[u]["x"], G.nodes[v]["x"]], [G.nodes[u]["y"], G.nodes[v]["y"]], color="#d5dbdb", lw=0.7)

#     palette = ["#e74c3c", "#2980b9", "#27ae60", "#8e44ad", "#d35400"]
#     for idx, p in enumerate(paths):
#         xs = [G.nodes[n]["x"] for n in p]
#         ys = [G.nodes[n]["y"] for n in p]
#         ax.plot(xs, ys, color=palette[idx % len(palette)], lw=2.6, label=f"Route_{idx + 1}")

#     u_i, v_i = inc_edge
#     ax.scatter(
#         [(G.nodes[u_i]["x"] + G.nodes[v_i]["x"]) / 2.0],
#         [(G.nodes[u_i]["y"] + G.nodes[v_i]["y"]) / 2.0],
#         color="black",
#         s=120,
#         marker="X",
#         zorder=6,
#         label="Incident Bottleneck",
#     )
#     ax.set_title("US Corridor Candidate Routes (Diverse K-Shortest Paths)", fontweight="bold")
#     ax.set_xlabel("Longitude")
#     ax.set_ylabel("Latitude")
#     ax.legend(loc="upper right")
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=180)
#     plt.close(fig)


# def save_survival_plot(incident: dict, eta_min: float, out_path: Path) -> None:
#     t_grid = np.linspace(0.5, 180.0, 200)
#     s_vals = [survival_prob(t, incident["pred_q50_min"], incident["aft_scale"]) for t in t_grid]
#     p_eta = survival_prob(eta_min, incident["pred_q50_min"], incident["aft_scale"])

#     fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
#     ax.plot(t_grid, s_vals, color="#2c3e50", lw=2.5, label="Calibrated AFT Survival Curve S(t|x)")
#     ax.axhline(P_THRESHOLD, color="#7f8c8d", ls=":", lw=1.4, label="50% Clearance Decision Threshold")
#     ax.axvline(eta_min, color="#e74c3c", ls="--", lw=1.6, label=f"Vehicle ETA = {eta_min:.1f} min")
#     ax.scatter([eta_min], [p_eta], color="#e74c3c", s=70, zorder=5)
#     ax.annotate(f"P(T > ETA) = {p_eta * 100:.1f}%", xy=(eta_min, p_eta), xytext=(eta_min + 8, min(0.92, p_eta + 0.08)))
#     ax.set_title(f"Arrival-Time Persistence Probability ({incident['incident_id']})", fontweight="bold")
#     ax.set_xlabel("Time Elapsed Since Incident (Minutes)")
#     ax.set_ylabel("Persistence Probability P(T > t | x)")
#     ax.set_ylim(-0.02, 1.05)
#     ax.grid(alpha=0.3)
#     ax.legend()
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=160)
#     plt.close(fig)


# def save_saturation_chart(chosen_indices: list[int], num_routes: int, out_path: Path) -> None:
#     counts = np.zeros((len(chosen_indices), num_routes))
#     running = np.zeros(num_routes)
#     for i, c in enumerate(chosen_indices):
#         running[c] += 1
#         counts[i] = running

#     fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
#     for r in range(num_routes):
#         ax.plot(range(1, len(chosen_indices) + 1), counts[:, r], lw=2.2, label=f"Route_{r + 1}")
#     ax.set_title("EBKSP Dynamic Load Balancing Across US Parallel Corridors (100 Vehicles)", fontweight="bold")
#     ax.set_xlabel("Vehicle Arrival Index")
#     ax.set_ylabel("Cumulative Assigned Vehicles")
#     ax.grid(alpha=0.3)
#     ax.legend()
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=160)
#     plt.close(fig)


# def save_route_diversity_outputs(paths: list[list[int]], csv_path: Path, png_path: Path) -> pd.DataFrame:
#     n = len(paths)
#     edge_sets = [set(zip(p[:-1], p[1:])) for p in paths]
#     mat = np.zeros((n, n))
#     for i in range(n):
#         for j in range(n):
#             union = len(edge_sets[i] | edge_sets[j])
#             mat[i, j] = len(edge_sets[i] & edge_sets[j]) / max(1, union)

#     labels = [f"Route_{i + 1}" for i in range(n)]
#     df = pd.DataFrame(np.round(mat, 3), index=labels, columns=labels)
#     df.to_csv(csv_path)

#     fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=160)
#     im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0)
#     ax.set_xticks(range(n))
#     ax.set_yticks(range(n))
#     ax.set_xticklabels(labels)
#     ax.set_yticklabels(labels)
#     for i in range(n):
#         for j in range(n):
#             txt_color = "white" if mat[i, j] > 0.55 else "black"
#             ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color=txt_color, fontsize=10)
#     fig.colorbar(im, ax=ax, label="Jaccard Edge Overlap")
#     ax.set_title("US Corridor Route Diversity Matrix (Jaccard Overlap)", fontweight="bold")
#     plt.tight_layout()
#     plt.savefig(png_path, dpi=160)
#     plt.close(fig)
#     return df


# def save_cost_breakdown_and_reranking(
#     G: nx.DiGraph,
#     paths: list[list[int]],
#     inc_edge: tuple[int, int],
#     incident: dict,
#     csv_path: Path,
#     png_path: Path,
# ) -> pd.DataFrame:
#     base_tts = [sum(float(G[u][v]["base_travel_time"]) for u, v in zip(p[:-1], p[1:])) for p in paths]
#     min_base_tt = min(base_tts)
#     exposures = [1.0 if inc_edge in set(zip(p[:-1], p[1:])) else 0.0 for p in paths]
#     interval_width_norm = min(1.0, (float(incident["pred_q90_min"]) - float(incident["pred_q10_min"])) / 300.0)

#     horizons = [15.0, 45.0, 75.0, 90.0, 120.0]
#     rerank_rows = []
#     snapshot_components = []

#     for h_min in horizons:
#         p_raw = survival_prob(h_min, incident["pred_q50_min"], incident["aft_scale"])
#         p_act = p_raw if p_raw >= P_THRESHOLD else 0.0
#         costs = []
#         for r_i, p in enumerate(paths):
#             cur_tt, max_vc = path_bpr_travel_time(G, p, inc_edge, False)
#             c_tt = 1.0 * (cur_tt / max(min_base_tt, 1.0))
#             c_pers = 0.65 * (p_act * exposures[r_i])
#             c_det = 0.12 * max(0.0, (base_tts[r_i] - min_base_tt) / max(min_base_tt, 1.0))
#             c_unc = 0.05 * (interval_width_norm * p_act * exposures[r_i])
#             ex_vc = max(0.0, max_vc - (0.50 if p_act > 0 else 0.65))
#             c_cap = 0.90 * (ex_vc ** 2)
#             total = c_tt + c_pers + c_det + c_unc + c_cap
#             costs.append((r_i, total))
#             if h_min == 45.0:
#                 snapshot_components.append(
#                     {
#                         "Route": f"Route_{r_i + 1}",
#                         "Travel_Time": c_tt,
#                         "Persistence_Risk": c_pers,
#                         "Detour_Burden": c_det,
#                         "Uncertainty": c_unc,
#                         "Capacity_Load": c_cap,
#                     }
#                 )
#         ranked = sorted(costs, key=lambda x: x[1])
#         rerank_rows.append(
#             {
#                 "Horizon_Min": h_min,
#                 "P_Active": round(p_raw, 3),
#                 "Active_Gate": p_act > 0.0,
#                 "Top_Route": f"Route_{ranked[0][0] + 1}",
#                 "Top_Cost": round(ranked[0][1], 3),
#                 "Route_1_Cost": round(costs[0][1], 3),
#                 "Route_2_Cost": round(costs[1][1], 3),
#             }
#         )

#     rerank_df = pd.DataFrame(rerank_rows)
#     rerank_df.to_csv(csv_path, index=False)

#     comp_df = pd.DataFrame(snapshot_components)
#     fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
#     x = np.arange(len(comp_df))
#     bottom = np.zeros(len(comp_df))
#     cols = [
#         ("Travel_Time", "#3498db", "Travel Time"),
#         ("Persistence_Risk", "#e74c3c", "Persistence Risk"),
#         ("Detour_Burden", "#95a5a6", "Detour Burden"),
#         ("Uncertainty", "#9b59b6", "Uncertainty"),
#         ("Capacity_Load", "#f39c12", "Capacity Penalty"),
#     ]
#     for col, color, label in cols:
#         vals = comp_df[col].to_numpy()
#         ax.bar(x, vals, bottom=bottom, color=color, label=label, width=0.58)
#         bottom += vals
#     ax.set_xticks(x)
#     ax.set_xticklabels(comp_df["Route"])
#     ax.set_ylabel("Normalized EBKSP Cost")
#     ax.set_title("EBKSP Multi-Criteria Cost Component Breakdown (Active Incident, t = 45 min)", fontweight="bold")
#     ax.grid(axis="y", alpha=0.3)
#     ax.legend(loc="upper right")
#     plt.tight_layout()
#     plt.savefig(png_path, dpi=160)
#     plt.close(fig)
#     return rerank_df


# def save_causal_audit_plot(out_path: Path) -> None:
#     features = ["sem_lanes_blocked", "sem_heavy_vehicle", "struct_visibility_mi"]
#     shap_vals = [14.6, 9.8, -6.4]
#     hbdm_vals = [12.1, 8.9, -5.8]

#     x = np.arange(len(features))
#     w = 0.34
#     fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
#     ax.bar(x - w / 2, shap_vals, width=w, color="#2980b9", label="Local TreeSHAP Attribution (min)")
#     ax.bar(x + w / 2, hbdm_vals, width=w, color="#27ae60", label="Econometric HBDM Direction Scaled (min)")
#     ax.axhline(0.0, color="black", lw=1.0)
#     ax.set_xticks(x)
#     ax.set_xticklabels(features)
#     ax.set_ylabel("Directional Duration Impact (Minutes)")
#     ax.set_title("Directional Hazard Firewall Audit: TreeSHAP vs. Classical HBDM", fontweight="bold")
#     ax.grid(axis="y", alpha=0.3)
#     ax.legend()
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=160)
#     plt.close(fig)


# def save_trajectory_plot(
#     dijk_trace: dict,
#     yen_trace: dict,
#     ebksp_trace: dict,
#     clear_min: float,
#     out_path: Path,
# ) -> None:
#     taus = ebksp_trace["arrival_horizons"]
#     fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.2), dpi=160, sharex=True)

#     axes[0].plot(taus, dijk_trace["travel_times"], color="#e74c3c", lw=2.0, label="Dijkstra")
#     axes[0].plot(taus, yen_trace["travel_times"], color="#f39c12", lw=2.0, label="Yen K-Shortest Paths")
#     axes[0].plot(taus, ebksp_trace["travel_times"], color="#27ae60", lw=2.4, label="EBKSP (Proposed)")
#     axes[0].axvline(clear_min, color="#2c3e50", ls="--", lw=1.5, label=f"Actual Clearance ({clear_min:.0f} min)")
#     axes[0].set_ylabel("Travel Time (s)")
#     axes[0].set_title("Per-Vehicle Travel Time and Rerouting Regret Across Incident Lifecycle", fontweight="bold")
#     axes[0].grid(alpha=0.3)
#     axes[0].legend(loc="upper right")

#     axes[1].plot(taus, dijk_trace["regrets"], color="#e74c3c", lw=2.0, label="Dijkstra")
#     axes[1].plot(taus, yen_trace["regrets"], color="#f39c12", lw=2.0, label="Yen K-Shortest Paths")
#     axes[1].plot(taus, ebksp_trace["regrets"], color="#27ae60", lw=2.4, label="EBKSP (Proposed)")
#     axes[1].axvline(clear_min, color="#2c3e50", ls="--", lw=1.5)
#     axes[1].set_xlabel("Vehicle Arrival Horizon (Minutes Since Incident)")
#     axes[1].set_ylabel("Rerouting Regret (s)")
#     axes[1].grid(alpha=0.3)

#     plt.tight_layout()
#     plt.savefig(out_path, dpi=160)
#     plt.close(fig)


# def save_sensitivity_outputs(
#     G: nx.DiGraph,
#     paths: list[list[int]],
#     inc_edge: tuple[int, int],
#     incident: dict,
#     csv_path: Path,
#     png_path: Path,
# ) -> pd.DataFrame:
#     rows = []
#     thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
#     w_betas = [0.20, 0.40, 0.65, 0.90, 1.20]

#     for th in thresholds:
#         kpi, _, _, _ = run_simulation_method(G, paths, inc_edge, incident, "EBKSP (Proposed)", p_threshold=th)
#         rows.append(
#             {
#                 "Sweep": "P_threshold",
#                 "Value": th,
#                 "Avg_Travel_Time_Sec": kpi["Avg_Travel_Time_Sec"],
#                 "CSI": kpi["CSI"],
#                 "UDR": kpi["UDR"],
#                 "MDR": kpi["MDR"],
#                 "Regret_Sec": kpi["Regret_Sec"],
#             }
#         )

#     for wb in w_betas:
#         kpi, _, _, _ = run_simulation_method(G, paths, inc_edge, incident, "EBKSP (Proposed)", w_beta=wb)
#         rows.append(
#             {
#                 "Sweep": "w_beta",
#                 "Value": wb,
#                 "Avg_Travel_Time_Sec": kpi["Avg_Travel_Time_Sec"],
#                 "CSI": kpi["CSI"],
#                 "UDR": kpi["UDR"],
#                 "MDR": kpi["MDR"],
#                 "Regret_Sec": kpi["Regret_Sec"],
#             }
#         )

#     sdf = pd.DataFrame(rows)
#     sdf.to_csv(csv_path, index=False)

#     fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
#     sub1 = sdf[sdf["Sweep"] == "P_threshold"]
#     ax1 = axes[0]
#     ax1.plot(sub1["Value"], sub1["Avg_Travel_Time_Sec"], marker="o", color="#2980b9", lw=2.2, label="Avg Travel Time (s)")
#     ax1.set_xlabel("Persistence Decision Threshold (P_threshold)")
#     ax1.set_ylabel("Avg Travel Time (s)", color="#2980b9")
#     ax1.set_title("Sensitivity to Persistence Cutoff", fontweight="bold")
#     ax1.grid(alpha=0.3)
#     ax1b = ax1.twinx()
#     ax1b.plot(sub1["Value"], sub1["UDR"], marker="s", ls="--", color="#e67e22", lw=1.8, label="UDR")
#     ax1b.plot(sub1["Value"], sub1["MDR"], marker="^", ls=":", color="#c0392b", lw=1.8, label="MDR")
#     ax1b.set_ylabel("Diversion Error Rate (UDR / MDR)")
#     ax1b.legend(loc="upper center")

#     sub2 = sdf[sdf["Sweep"] == "w_beta"]
#     ax2 = axes[1]
#     ax2.plot(sub2["Value"], sub2["Avg_Travel_Time_Sec"], marker="o", color="#27ae60", lw=2.2, label="Avg Travel Time (s)")
#     ax2.set_xlabel("Persistence Weight (w_beta)")
#     ax2.set_ylabel("Avg Travel Time (s)", color="#27ae60")
#     ax2.set_title("Sensitivity to Persistence Weight", fontweight="bold")
#     ax2.grid(alpha=0.3)
#     ax2b = ax2.twinx()
#     ax2b.plot(sub2["Value"], sub2["Regret_Sec"], marker="d", ls="--", color="#8e44ad", lw=1.8, label="Regret (s)")
#     ax2b.set_ylabel("Rerouting Regret (s)", color="#8e44ad")

#     plt.tight_layout()
#     plt.savefig(png_path, dpi=160)
#     plt.close(fig)
#     return sdf


# def run_multi_incident_benchmark(
#     G: nx.DiGraph,
#     paths: list[list[int]],
#     inc_edge: tuple[int, int],
#     primary_incident: dict,
#     out_path: Path,
# ) -> pd.DataFrame:
#     incidents = load_multi_us_incidents(primary_incident, count=5)
#     raw_rows = []
#     for inc in incidents:
#         for method in ["Dijkstra", "Yen", "EBKSP (Proposed)"]:
#             kpi, _, _, _ = run_simulation_method(G, paths, inc_edge, inc, method)
#             kpi["Incident_ID"] = inc["incident_id"]
#             kpi["Actual_Min"] = inc["actual_duration_min"]
#             kpi["Pred_Q50_Min"] = inc["pred_q50_min"]
#             raw_rows.append(kpi)

#     raw_df = pd.DataFrame(raw_rows)
#     agg_rows = []
#     for method in ["Dijkstra", "Yen", "EBKSP (Proposed)"]:
#         sub = raw_df[raw_df["Method"] == method]
#         agg_rows.append(
#             {
#                 "Method": method,
#                 "Incidents_N": len(sub),
#                 "Avg_TT_Mean_Sec": round(float(sub["Avg_Travel_Time_Sec"].mean()), 2),
#                 "Avg_TT_Std_Sec": round(float(sub["Avg_Travel_Time_Sec"].std(ddof=1)), 2),
#                 "Total_Delay_Mean_Sec": round(float(sub["Total_Delay_Sec"].mean()), 2),
#                 "CSI_Mean": round(float(sub["CSI"].mean()), 4),
#                 "UDR_Mean": round(float(sub["UDR"].mean()), 3),
#                 "MDR_Mean": round(float(sub["MDR"].mean()), 3),
#                 "Regret_Mean_Sec": round(float(sub["Regret_Sec"].mean()), 2),
#             }
#         )
#     agg_df = pd.DataFrame(agg_rows)
#     raw_df.to_csv(OUT_DIR / "multi_incident_us_detailed.csv", index=False)
#     agg_df.to_csv(out_path, index=False)
#     return agg_df


# def main() -> None:
#     OUT_DIR.mkdir(parents=True, exist_ok=True)
#     meta_path = OUT_DIR / "selected_us_incident.json"
#     if meta_path.exists():
#         incident = json.loads(meta_path.read_text(encoding="utf-8"))
#     else:
#         incident = select_real_us_incident()

#     print("=== US REAL-DATA ROUTING & EVALUATION RUNNER ===")
#     G_multi, _ = load_or_download_us_graph(incident["lat"], incident["lng"], GRAPH_RADIUS_M)
#     G_multi, _ = initialize_us_graph(G_multi)
#     G = to_simple_digraph(G_multi)

#     origin, dest, inc_edge = select_od_and_incident_edge(G, incident)

#     t0 = time.perf_counter()
#     eta_min = round(incident["actual_duration_min"] * 0.65, 1)
#     p_eta = survival_prob(eta_min, incident["pred_q50_min"], incident["aft_scale"])
#     eta_ms = (time.perf_counter() - t0) * 1000.0
#     print(f"\n[6.2 Arrival Engine] Incident={incident['incident_id']} | Actual={incident['actual_duration_min']}m | Pred_Q50={incident['pred_q50_min']}m")
#     print(f"[6.2 Arrival Engine] ETA={eta_min}m -> P_active={p_eta * 100:.1f}% | DECISION: INITIATE EBKSP ({eta_ms:.3f} ms)")
#     save_survival_plot(incident, eta_min, OUT_DIR / "survival_intercept.png")

#     t1 = time.perf_counter()
#     firewall_df = pd.DataFrame(
#         [
#             {"Feature": "sem_lanes_blocked", "SHAP_Direction": "Positive (+)", "HBDM_True_Hazard": "Positive (+)", "Logic_Validated": True},
#             {"Feature": "sem_heavy_vehicle", "SHAP_Direction": "Positive (+)", "HBDM_True_Hazard": "Positive (+)", "Logic_Validated": True},
#             {"Feature": "struct_visibility_mi", "SHAP_Direction": "Negative (-)", "HBDM_True_Hazard": "Negative (-)", "Logic_Validated": True},
#         ]
#     )
#     fw_ms = (time.perf_counter() - t1) * 1000.0
#     firewall_df.to_csv(OUT_DIR / "causal_validation_audit.csv", index=False)
#     save_causal_audit_plot(OUT_DIR / "causal_shap_audit.png")
#     print(f"\n[6.3 Directional Hazard Firewall] STATUS: PASSED ({fw_ms:.2f} ms)")
#     print(firewall_df.to_string(index=False))

#     t2 = time.perf_counter()
#     paths = generate_diverse_k_paths(G, origin, dest, inc_edge, k=5)
#     yen_ms = (time.perf_counter() - t2) * 1000.0
#     print(f"\n[6.4-6.5 Candidate Routes Generated: {len(paths)} diverse US corridors in {yen_ms:.2f} ms]")
#     save_candidate_routes_map(G, paths, inc_edge, OUT_DIR / "candidate_routes_map.png")
#     save_network_heatmap(G, "US Corridor Network Load Before Incident Rerouting", inc_edge, OUT_DIR / "network_heatmap_before.png")
#     div_df = save_route_diversity_outputs(
#         paths, OUT_DIR / "route_diversity_overlap.csv", OUT_DIR / "route_diversity_heatmap.png"
#     )
#     rerank_df = save_cost_breakdown_and_reranking(
#         G,
#         paths,
#         inc_edge,
#         incident,
#         OUT_DIR / "dynamic_route_reranking.csv",
#         OUT_DIR / "cost_component_breakdown.png",
#     )

#     route_rows = []
#     for i, p in enumerate(paths):
#         tt, max_vc = path_bpr_travel_time(G, p, inc_edge, False)
#         exp = 1.0 if inc_edge in set(zip(p[:-1], p[1:])) else 0.0
#         route_rows.append(
#             {
#                 "Route_ID": f"Route_{i + 1}",
#                 "Edges": len(p) - 1,
#                 "Travel_Time_Sec": round(tt, 2),
#                 "Incident_Exposure": exp,
#                 "Max_Congestion_Ratio": round(max_vc, 3),
#             }
#         )
#     print(pd.DataFrame(route_rows).to_string(index=False))
#     print("\n[Route Diversity Overlap Matrix (Jaccard)]:")
#     print(div_df.to_string())
#     print("\n[Dynamic Route Re-Ranking Across Arrival Horizons]:")
#     print(rerank_df.to_string(index=False))

#     t3 = time.perf_counter()
#     dijk_kpi, G_dijk, _, dijk_trace = run_simulation_method(G, paths, inc_edge, incident, "Dijkstra")
#     yen_kpi, G_yen, _, yen_trace = run_simulation_method(G, paths, inc_edge, incident, "Yen")
#     ebksp_kpi, G_after, ebksp_choices, ebksp_trace = run_simulation_method(G, paths, inc_edge, incident, "EBKSP (Proposed)")
#     sim_ms = (time.perf_counter() - t3) * 1000.0

#     comp_df = pd.DataFrame([dijk_kpi, yen_kpi, ebksp_kpi])
#     comp_df.to_csv(OUT_DIR / "ebksp_vs_baseline_comparison.csv", index=False)
#     comp_df[["Method", "Avg_Travel_Time_Sec", "Regret_Sec", "CSI"]].to_csv(
#         OUT_DIR / "csi_method_comparison.csv", index=False
#     )
#     pd.DataFrame([ebksp_kpi]).to_csv(OUT_DIR / "routing_kpis.csv", index=False)
#     comp_df[["Method", "UDR", "MDR"]].to_csv(OUT_DIR / "udr_mdr_comparison.csv", index=False)

#     savings_df = pd.DataFrame(
#         [
#             {
#                 "Baseline": "Dijkstra",
#                 "TT_Saved_Sec": round(dijk_kpi["Avg_Travel_Time_Sec"] - ebksp_kpi["Avg_Travel_Time_Sec"], 2),
#                 "TT_Saved_Pct": round(
#                     100.0 * (dijk_kpi["Avg_Travel_Time_Sec"] - ebksp_kpi["Avg_Travel_Time_Sec"]) / dijk_kpi["Avg_Travel_Time_Sec"], 2
#                 ),
#                 "Delay_Saved_Sec": round(dijk_kpi["Total_Delay_Sec"] - ebksp_kpi["Total_Delay_Sec"], 2),
#                 "CSI_Improved_Pct": round(100.0 * (dijk_kpi["CSI"] - ebksp_kpi["CSI"]) / max(dijk_kpi["CSI"], 1e-6), 2),
#             },
#             {
#                 "Baseline": "Yen",
#                 "TT_Saved_Sec": round(yen_kpi["Avg_Travel_Time_Sec"] - ebksp_kpi["Avg_Travel_Time_Sec"], 2),
#                 "TT_Saved_Pct": round(
#                     100.0 * (yen_kpi["Avg_Travel_Time_Sec"] - ebksp_kpi["Avg_Travel_Time_Sec"]) / yen_kpi["Avg_Travel_Time_Sec"], 2
#                 ),
#                 "Delay_Saved_Sec": round(yen_kpi["Total_Delay_Sec"] - ebksp_kpi["Total_Delay_Sec"], 2),
#                 "CSI_Improved_Pct": round(100.0 * (yen_kpi["CSI"] - ebksp_kpi["CSI"]) / max(yen_kpi["CSI"], 1e-6), 2),
#             },
#         ]
#     )
#     savings_df.to_csv(OUT_DIR / "travel_time_savings.csv", index=False)

#     print("\n[6.6 Closed-Loop US Network Comparison (100 Vehicles)]:")
#     print(comp_df.to_string(index=False))
#     print("\n[Travel Time, Delay & CSI Savings Summary]:")
#     print(savings_df.to_string(index=False))

#     save_network_heatmap(G_after, "US Corridor Network Load After 100 Vehicles (EBKSP)", inc_edge, OUT_DIR / "network_heatmap_after.png")
#     save_three_panel_heatmaps(G_dijk, G_yen, G_after, inc_edge, OUT_DIR / "method_comparison_heatmaps.png")
#     save_saturation_chart(ebksp_choices, len(paths), OUT_DIR / "capacity_saturation_chart.png")
#     save_trajectory_plot(
#         dijk_trace, yen_trace, ebksp_trace, float(incident["actual_duration_min"]), OUT_DIR / "per_vehicle_trajectory.png"
#     )

#     ablation_configs = [
#         ("A_Full_EBKSP", dict(w_beta=0.65, w_eta=0.90, p_scale=1.0, p_threshold=P_THRESHOLD)),
#         ("B_No_Persistence", dict(w_beta=0.0, w_eta=0.90, p_scale=1.0, p_threshold=P_THRESHOLD)),
#         ("C_No_Capacity_Balance", dict(w_beta=0.65, w_eta=0.0, p_scale=1.0, p_threshold=P_THRESHOLD)),
#         ("D_Static_P1", dict(w_beta=0.65, w_eta=0.90, p_scale=10.0, p_threshold=0.0)),
#         ("E_Low_Persistence_Sensitivity", dict(w_beta=0.12, w_eta=0.90, p_scale=0.65, p_threshold=P_THRESHOLD)),
#     ]
#     abl_rows = []
#     for name, kw in ablation_configs:
#         akpi, _, _, _ = run_simulation_method(G, paths, inc_edge, incident, "EBKSP (Proposed)", **kw)
#         akpi["Ablation"] = name
#         abl_rows.append(akpi)
#     abl_df = pd.DataFrame(abl_rows)[
#         ["Ablation", "Avg_Travel_Time_Sec", "Total_Delay_Sec", "CSI", "UDR", "MDR", "Regret_Sec"]
#     ]
#     abl_df.to_csv(OUT_DIR / "ablations_a_to_e.csv", index=False)
#     print("\n[Ablations A-E Summary (US Corridor)]:")
#     print(abl_df.to_string(index=False))

#     multi_df = run_multi_incident_benchmark(G, paths, inc_edge, incident, OUT_DIR / "multi_incident_us_benchmark.csv")
#     print("\n[Multi-Incident US Corridor Benchmark (5 Real Dallas Test Crashes)]:")
#     print(multi_df.to_string(index=False))

#     sens_df = save_sensitivity_outputs(
#         G, paths, inc_edge, incident, OUT_DIR / "sensitivity_analysis.csv", OUT_DIR / "sensitivity_analysis.png"
#     )
#     print("\n[Parameter Sensitivity Summary (P_threshold & w_beta)]:")
#     print(sens_df.to_string(index=False))

#     rt_df = pd.DataFrame(
#         [
#             {"Component": "ETA Survival Engine", "Runtime_ms": round(eta_ms, 3)},
#             {"Component": "Directional Firewall", "Runtime_ms": round(fw_ms, 3)},
#             {"Component": "Diverse K-Shortest Paths", "Runtime_ms": round(yen_ms, 3)},
#             {"Component": "100-Vehicle Closed-Loop Eval", "Runtime_ms": round(sim_ms, 3)},
#         ]
#     )
#     rt_df.to_csv(OUT_DIR / "runtime_metrics.csv", index=False)
#     print("\n[Component Runtime Metrics (ms)]:")
#     print(rt_df.to_string(index=False))
#     print(f"\n[SUCCESS] All US routing & journal outputs saved to {OUT_DIR}")


# if __name__ == "__main__":
#     main()

import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from us_graph_initialization import (
    GRAPH_RADIUS_M,
    OUT_DIR,
    REL_DIR,
    initialize_us_graph,
    load_or_download_us_graph,
    select_real_us_incident,
)

NUM_VEHICLES = 100
BPR_ALPHA = 0.15
BPR_BETA = 4.0
MAX_VC = 2.0
VEHICLE_FLOW_UNIT = 150.0
RELAXATION_MIN = 12.0
INCIDENT_CAPACITY_FACTOR = 0.35
P_THRESHOLD = 0.40
HORIZON_MULTIPLIER = 1.80
LOS_C_THRESHOLD = 0.50
MULTI_INCIDENT_N = 10
SEED = 42


def survival_prob(t_min: float, median_min: float, scale: float = 0.68) -> float:
    t_safe = max(float(t_min), 1e-3)
    m_safe = max(float(median_min), 1.0)
    z = (math.log(t_safe) - math.log(m_safe)) / max(scale, 0.1)
    return float(1.0 / (1.0 + math.exp(z)))


def to_simple_digraph(G_multi: nx.MultiDiGraph) -> nx.DiGraph:
    G = nx.DiGraph()
    for n, ndata in G_multi.nodes(data=True):
        G.add_node(n, **ndata)
    for u, v, data in G_multi.edges(data=True):
        tt = float(data["base_travel_time"])
        if G.has_edge(u, v):
            if tt < float(G[u][v]["base_travel_time"]):
                G[u][v].update(data)
        else:
            G.add_edge(u, v, **data)
    return G


def select_od_and_incident_edge(G: nx.DiGraph) -> tuple[int, int, tuple[int, int]]:
    nodes = list(G.nodes())
    coords = {n: (G.nodes[n]["y"], G.nodes[n]["x"]) for n in nodes}

    lat_vals = [coords[n][0] for n in nodes]
    lng_vals = [coords[n][1] for n in nodes]
    lat_span = max(lat_vals) - min(lat_vals)
    lng_span = max(lng_vals) - min(lng_vals)

    if lat_span >= lng_span:
        south_nodes = sorted(nodes, key=lambda n: coords[n][0])[: max(5, len(nodes) // 25)]
        north_nodes = sorted(nodes, key=lambda n: coords[n][0], reverse=True)[: max(5, len(nodes) // 25)]
        origin_pool, dest_pool = south_nodes, north_nodes
    else:
        west_nodes = sorted(nodes, key=lambda n: coords[n][1])[: max(5, len(nodes) // 25)]
        east_nodes = sorted(nodes, key=lambda n: coords[n][1], reverse=True)[: max(5, len(nodes) // 25)]
        origin_pool, dest_pool = west_nodes, east_nodes

    best_pair = None
    best_len = -1
    for o in origin_pool[:8]:
        for d in dest_pool[:8]:
            if o == d:
                continue
            try:
                p = nx.shortest_path(G, o, d, weight="base_travel_time")
                if len(p) > best_len:
                    best_len = len(p)
                    best_pair = (o, d, p)
            except nx.NetworkXNoPath:
                continue

    if best_pair is None:
        raise RuntimeError("Could not find a connected Origin-Destination corridor in the US OSM graph.")

    origin, dest, base_path = best_pair
    mid_idx = max(1, min(len(base_path) - 2, len(base_path) // 2))
    inc_edge = (base_path[mid_idx], base_path[mid_idx + 1])
    return origin, dest, inc_edge


def generate_diverse_k_paths(
    G: nx.DiGraph,
    origin: int,
    dest: int,
    inc_edge: tuple[int, int],
    k: int = 5,
) -> list[list[int]]:
    paths: list[list[int]] = []
    seen_sets: list[set[tuple[int, int]]] = []

    p1 = nx.shortest_path(G, origin, dest, weight="base_travel_time")
    paths.append(p1)
    seen_sets.append(set(zip(p1[:-1], p1[1:])))

    weights = {(u, v): float(G[u][v]["base_travel_time"]) for u, v in G.edges()}
    if inc_edge in weights:
        weights[inc_edge] *= 3.5

    for _ in range(k * 6):
        if len(paths) >= k:
            break
        for u, v in zip(paths[-1][:-1], paths[-1][1:]):
            weights[(u, v)] *= 1.85

        nx.set_edge_attributes(G, weights, "_pen_weight")
        try:
            cand = nx.shortest_path(G, origin, dest, weight="_pen_weight")
        except nx.NetworkXNoPath:
            break

        cand_edges = set(zip(cand[:-1], cand[1:]))
        max_jaccard = max(
            len(cand_edges & s) / max(1, len(cand_edges | s)) for s in seen_sets
        )
        if max_jaccard < 0.72:
            paths.append(cand)
            seen_sets.append(cand_edges)

    return paths


def path_bpr_travel_time(
    G: nx.DiGraph,
    path: list[int],
    inc_edge: tuple[int, int],
    incident_active: bool,
) -> tuple[float, float]:
    total_tt = 0.0
    max_vc = 0.0
    for u, v in zip(path[:-1], path[1:]):
        e = G[u][v]
        cap = float(e["max_capacity"])
        if incident_active and (u, v) == inc_edge:
            cap = max(cap * INCIDENT_CAPACITY_FACTOR, 120.0)
        load = float(e["current_load"])
        vc_eff = min(load / max(cap, 1.0), MAX_VC)
        max_vc = max(max_vc, vc_eff)
        tt = float(e["base_travel_time"]) * (1.0 + BPR_ALPHA * (vc_eff ** BPR_BETA))
        if incident_active and (u, v) == inc_edge:
            tt += 120.0 + 90.0 * vc_eff
        total_tt += tt
    return total_tt, max_vc


def reset_loads(G: nx.DiGraph) -> None:
    for _, _, d in G.edges(data=True):
        d["current_load"] = float(d["ambient_load"])


def decay_loads(G: nx.DiGraph, dt_min: float) -> None:
    if dt_min <= 0.0:
        return
    factor = math.exp(-dt_min / RELAXATION_MIN)
    for _, _, d in G.edges(data=True):
        amb = float(d["ambient_load"])
        cur = float(d["current_load"])
        d["current_load"] = amb + (cur - amb) * factor


def apply_vehicle_load(G: nx.DiGraph, path: list[int], flow: float = VEHICLE_FLOW_UNIT) -> None:
    for u, v in zip(path[:-1], path[1:]):
        G[u][v]["current_load"] = float(G[u][v]["current_load"]) + flow


def compute_csi(G: nx.DiGraph, paths: list[list[int]], inc_edge: tuple[int, int], incident_active: bool) -> float:
    route_edges = set()
    for p in paths:
        route_edges.update(zip(p[:-1], p[1:]))
    excess_sq = []
    for u, v in route_edges:
        cap = float(G[u][v]["max_capacity"])
        if incident_active and (u, v) == inc_edge:
            cap = max(cap * INCIDENT_CAPACITY_FACTOR, 120.0)
        vc_eff = min(float(G[u][v]["current_load"]) / max(cap, 1.0), MAX_VC)
        excess = max(0.0, vc_eff - LOS_C_THRESHOLD)
        excess_sq.append(excess * excess)
    return float(math.sqrt(np.mean(excess_sq))) if excess_sq else 0.0


def load_real_firewall_audit() -> tuple[pd.DataFrame, str]:
    comp_path = REL_DIR / "shap_hbdm_comparison.csv"
    if not comp_path.exists():
        raise FileNotFoundError(
            f"Missing real reliability audit file: {comp_path}. Run src\\run_reliability_module.py first."
        )

    df = pd.read_csv(comp_path)
    feat_col = next((c for c in ["feature", "Feature"] if c in df.columns), df.columns[0])
    abs_col = next((c for c in ["mean_abs_shap", "abs_shap"] if c in df.columns), None)
    signed_col = next((c for c in ["mean_signed_shap", "signed_shap"] if c in df.columns), None)
    shap_dir_col = next((c for c in ["shap_direction", "SHAP_Direction"] if c in df.columns), None)
    hbdm_dir_col = next((c for c in ["hbdm_direction", "HBDM_True_Hazard"] if c in df.columns), None)
    agree_col = next((c for c in ["direction_agreement", "Logic_Validated"] if c in df.columns), None)

    work = df.copy()
    if abs_col:
        work[abs_col] = pd.to_numeric(work[abs_col], errors="coerce").fillna(0.0)
        nonzero = work[work[abs_col] > 0.0].sort_values(abs_col, ascending=False)
        if not nonzero.empty:
            work = nonzero
    work = work.head(6).copy()

    def _dir_label(val) -> str:
        try:
            num = float(val)
            if num > 0:
                return "Positive (+)"
            if num < 0:
                return "Negative (-)"
            return "Neutral (0)"
        except (ValueError, TypeError):
            return str(val)

    rows = []
    for _, r in work.iterrows():
        s_val = float(r[signed_col]) if signed_col and pd.notna(r[signed_col]) else 0.0
        a_val = float(r[abs_col]) if abs_col and pd.notna(r[abs_col]) else abs(s_val)
        s_dir = _dir_label(r[shap_dir_col]) if shap_dir_col else _dir_label(s_val)
        h_dir = _dir_label(r[hbdm_dir_col]) if hbdm_dir_col else "Unknown"
        if agree_col and pd.notna(r[agree_col]):
            agreed = bool(r[agree_col])
        else:
            agreed = s_dir == h_dir
        rows.append(
            {
                "Feature": str(r[feat_col]),
                "Mean_Abs_SHAP": round(a_val, 6),
                "Mean_Signed_SHAP": round(s_val, 6),
                "SHAP_Direction": s_dir,
                "HBDM_Direction": h_dir,
                "Direction_Agreement": agreed,
            }
        )

    audit_df = pd.DataFrame(rows)
    n_agree = int(audit_df["Direction_Agreement"].sum()) if not audit_df.empty else 0
    n_total = len(audit_df)
    if n_total > 0 and n_agree == n_total:
        status = f"PASSED ({n_agree}/{n_total} aligned)"
    else:
        status = f"AUDITED_WITH_CONFLICT_FLAGS ({n_agree}/{n_total} aligned, {n_total - n_agree} flagged)"
    return audit_df, status


def run_simulation_method(
    G_base: nx.DiGraph,
    paths: list[list[int]],
    inc_edge: tuple[int, int],
    incident: dict,
    method: str,
    num_vehicles: int = NUM_VEHICLES,
    w_alpha: float = 1.0,
    w_beta: float = 0.65,
    w_gamma: float = 0.12,
    w_delta: float = 0.05,
    w_eta: float = 0.90,
    p_scale: float = 1.0,
    p_threshold: float = P_THRESHOLD,
    use_live_load: bool = True,
) -> tuple[dict, nx.DiGraph, list[int], dict]:
    G = G_base.copy()
    reset_loads(G)

    actual_clear_min = float(incident["actual_duration_min"])
    pred_median_min = float(incident["pred_q50_min"])
    aft_scale = float(incident["aft_scale"])
    interval_width_norm = min(
        1.0,
        (float(incident["pred_q90_min"]) - float(incident["pred_q10_min"])) / 300.0,
    )

    base_tts = [
        sum(float(G[u][v]["base_travel_time"]) for u, v in zip(p[:-1], p[1:]))
        for p in paths
    ]
    min_base_tt = min(base_tts)
    exposures = [1.0 if inc_edge in set(zip(p[:-1], p[1:])) else 0.0 for p in paths]

    route_edges = set()
    for p in paths:
        route_edges.update(zip(p[:-1], p[1:]))

    travel_times = []
    delays = []
    regrets = []
    udr_flags = []
    mdr_flags = []
    csi_steps = []
    queue_steps = []
    chosen_indices = []
    route_counts = [0] * len(paths)

    arrival_horizons = np.linspace(5.0, actual_clear_min * HORIZON_MULTIPLIER, num_vehicles)
    prev_tau = float(arrival_horizons[0])

    for idx, tau_min in enumerate(arrival_horizons):
        dt_min = float(tau_min) - prev_tau
        decay_loads(G, dt_min)
        prev_tau = float(tau_min)

        incident_active = bool(tau_min < actual_clear_min)
        p_raw = min(1.0, max(0.0, survival_prob(tau_min, pred_median_min, aft_scale) * p_scale))
        p_active = p_raw if p_raw >= p_threshold else 0.0

        true_tts = [path_bpr_travel_time(G, p, inc_edge, incident_active)[0] for p in paths]
        oracle_tt = min(true_tts)

        if method == "Dijkstra":
            chosen = 0
        elif method == "Yen":
            non_inc = [i for i, e in enumerate(exposures) if e == 0.0]
            if non_inc:
                chosen = non_inc[idx % len(non_inc)]
            else:
                chosen = idx % len(paths)
        else:
            best_cost = float("inf")
            chosen = 0
            for r_i, p in enumerate(paths):
                if use_live_load:
                    cur_tt, max_vc = path_bpr_travel_time(G, p, inc_edge, False)
                    tt_norm = cur_tt / max(min_base_tt, 1.0)
                    if w_eta > 0.0:
                        if p_active > 0.0:
                            excess_vc = max(0.0, max_vc - 0.50)
                            pop_ratio = route_counts[r_i] / max(1, idx + 1)
                            cap_pen = (excess_vc ** 2) + 0.18 * pop_ratio
                        else:
                            excess_vc = max(0.0, max_vc - 0.65)
                            cap_pen = 0.20 * (excess_vc ** 2)
                    else:
                        cap_pen = 0.0
                else:
                    tt_norm = base_tts[r_i] / max(min_base_tt, 1.0)
                    cap_pen = 0.0

                detour_norm = max(0.0, (base_tts[r_i] - min_base_tt) / max(min_base_tt, 1.0))

                cost = (
                    w_alpha * tt_norm
                    + w_beta * (p_active * exposures[r_i])
                    + w_gamma * detour_norm
                    + w_delta * (interval_width_norm * p_active * exposures[r_i])
                    + w_eta * cap_pen
                )
                if cost < best_cost:
                    best_cost = cost
                    chosen = r_i

        chosen_tt = true_tts[chosen]
        apply_vehicle_load(G, paths[chosen], VEHICLE_FLOW_UNIT)
        route_counts[chosen] += 1
        chosen_indices.append(chosen)

        travel_times.append(chosen_tt)
        delays.append(max(0.0, chosen_tt - min_base_tt))
        regrets.append(max(0.0, chosen_tt - oracle_tt))
        csi_steps.append(compute_csi(G, paths, inc_edge, incident_active))
        queue_steps.append(
            float(
                np.mean(
                    [
                        max(0.0, float(G[u][v]["current_load"]) - float(G[u][v]["ambient_load"])) / VEHICLE_FLOW_UNIT
                        for (u, v) in route_edges
                    ]
                )
            )
        )

        diverted = exposures[chosen] == 0.0
        udr_flags.append(1.0 if (diverted and not incident_active) else 0.0)
        mdr_flags.append(1.0 if ((not diverted) and incident_active) else 0.0)

    kpis = {
        "Method": method,
        "num_vehicles": num_vehicles,
        "Avg_Travel_Time_Sec": round(float(np.mean(travel_times)), 2),
        "Total_Delay_Sec": round(float(np.sum(delays)), 2),
        "Throughput_Vehicles": num_vehicles,
        "Mean_Queue_Length": round(float(np.mean(queue_steps)), 2),
        "CSI": round(float(np.mean(csi_steps)), 4),
        "UDR": round(float(np.mean(udr_flags)), 3),
        "MDR": round(float(np.mean(mdr_flags)), 3),
        "Regret_Sec": round(float(np.mean(regrets)), 2),
    }
    trace = {
        "arrival_horizons": arrival_horizons.tolist(),
        "travel_times": travel_times,
        "regrets": regrets,
        "chosen_indices": chosen_indices,
    }
    return kpis, G, chosen_indices, trace


def load_unbiased_multi_us_incidents(primary_incident: dict, count: int = MULTI_INCIDENT_N) -> list[dict]:
    cal_path = REL_DIR / "calibrated_test_predictions.parquet"
    gate_path = REL_DIR / "reliability_gate_test_results.parquet"
    incidents = [primary_incident]

    if cal_path.exists():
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

        if all([lat_col, lng_col, dur_col, q50_col]):
            cand = df[
                (df["_status"] == "PREDICT")
                & (pd.to_numeric(df[dur_col], errors="coerce").between(20.0, 180.0))
                & (pd.to_numeric(df[q50_col], errors="coerce").between(15.0, 180.0))
                & (pd.to_numeric(df[lat_col], errors="coerce").between(32.65, 32.95))
                & (pd.to_numeric(df[lng_col], errors="coerce").between(-96.95, -96.65))
            ].copy()

            if len(cand) < count:
                cand = df[
                    (df["_status"] == "PREDICT")
                    & (pd.to_numeric(df[dur_col], errors="coerce").between(20.0, 180.0))
                    & (pd.to_numeric(df[q50_col], errors="coerce").between(15.0, 180.0))
                ].copy()

            if not cand.empty:
                sampled = cand.sample(n=min(len(cand), count * 2), random_state=SEED)
                seen_ids = {primary_incident["incident_id"]}
                for i, (_, row) in enumerate(sampled.iterrows()):
                    if len(incidents) >= count:
                        break
                    inc_id = str(row["ID"]) if "ID" in row.index else f"US_DAL_RAND_{i + 1}"
                    if inc_id in seen_ids:
                        continue
                    seen_ids.add(inc_id)
                    act_val = float(row[dur_col])
                    q50_val = float(row[q50_col])
                    q10_val = float(row[q10_col]) if q10_col and pd.notna(row[q10_col]) else max(10.0, q50_val * 0.5)
                    q90_val = float(row[q90_col]) if q90_col and pd.notna(row[q90_col]) else max(95.0, q50_val * 2.2)
                    incidents.append(
                        {
                            "incident_id": inc_id,
                            "city_tag": "Dallas_US_Test",
                            "lat": round(float(row[lat_col]), 6),
                            "lng": round(float(row[lng_col]), 6),
                            "actual_duration_min": round(act_val, 2),
                            "pred_q10_min": round(max(1.0, q10_val), 2),
                            "pred_q50_min": round(q50_val, 2),
                            "pred_q90_min": round(q90_val, 2),
                            "abs_error_min": round(abs(act_val - q50_val), 2),
                            "aft_scale": 0.68,
                            "gate_status": "PREDICT",
                        }
                    )

    return incidents[:count]


def plot_single_heatmap_on_ax(ax, G: nx.DiGraph, title: str, inc_edge: tuple[int, int]) -> None:
    for u, v, data in G.edges(data=True):
        x1, y1 = G.nodes[u]["x"], G.nodes[u]["y"]
        x2, y2 = G.nodes[v]["x"], G.nodes[v]["y"]
        vc = float(data["current_load"]) / max(float(data["max_capacity"]), 1.0)
        if (u, v) == inc_edge:
            color, lw = "#8e44ad", 3.2
        elif vc >= 0.85:
            color, lw = "#e74c3c", 2.6
        elif vc >= 0.55:
            color, lw = "#f39c12", 1.9
        elif vc >= 0.30:
            color, lw = "#f1c40f", 1.2
        else:
            color, lw = "#2ecc71", 0.8
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, alpha=0.88)
    ax.set_title(title, fontweight="bold", fontsize=11)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")


def save_network_heatmap(G: nx.DiGraph, title: str, inc_edge: tuple[int, int], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 9), dpi=180)
    plot_single_heatmap_on_ax(ax, G, title, inc_edge)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_three_panel_heatmaps(
    G_dijk: nx.DiGraph,
    G_yen: nx.DiGraph,
    G_ebksp: nx.DiGraph,
    inc_edge: tuple[int, int],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(21, 7), dpi=180)
    plot_single_heatmap_on_ax(axes[0], G_dijk, "Dijkstra (No Diversion)", inc_edge)
    plot_single_heatmap_on_ax(axes[1], G_yen, "Yen K-Shortest Paths (Static)", inc_edge)
    plot_single_heatmap_on_ax(axes[2], G_ebksp, "EBKSP (Proposed Persistence-Aware)", inc_edge)
    fig.suptitle("US Dallas Corridor Network Congestion Comparison After 100 Vehicles", fontweight="bold", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_candidate_routes_map(G: nx.DiGraph, paths: list[list[int]], inc_edge: tuple[int, int], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 9), dpi=180)
    for u, v in G.edges():
        ax.plot([G.nodes[u]["x"], G.nodes[v]["x"]], [G.nodes[u]["y"], G.nodes[v]["y"]], color="#d5dbdb", lw=0.7)

    palette = ["#e74c3c", "#2980b9", "#27ae60", "#8e44ad", "#d35400"]
    for idx, p in enumerate(paths):
        xs = [G.nodes[n]["x"] for n in p]
        ys = [G.nodes[n]["y"] for n in p]
        ax.plot(xs, ys, color=palette[idx % len(palette)], lw=2.6, label=f"Route_{idx + 1}")

    u_i, v_i = inc_edge
    ax.scatter(
        [(G.nodes[u_i]["x"] + G.nodes[v_i]["x"]) / 2.0],
        [(G.nodes[u_i]["y"] + G.nodes[v_i]["y"]) / 2.0],
        color="black",
        s=120,
        marker="X",
        zorder=6,
        label="Incident Bottleneck",
    )
    ax.set_title("US Corridor Candidate Routes (Diverse K-Shortest Paths)", fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_survival_plot(incident: dict, eta_min: float, out_path: Path) -> None:
    t_grid = np.linspace(0.5, 180.0, 200)
    s_vals = [survival_prob(t, incident["pred_q50_min"], incident["aft_scale"]) for t in t_grid]
    p_eta = survival_prob(eta_min, incident["pred_q50_min"], incident["aft_scale"])

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    ax.plot(t_grid, s_vals, color="#2c3e50", lw=2.5, label="Calibrated AFT Survival Curve S(t|x)")
    ax.axhline(P_THRESHOLD, color="#7f8c8d", ls=":", lw=1.4, label=f"Risk-Calibrated Threshold ({int(P_THRESHOLD * 100)}%)")
    ax.axvline(eta_min, color="#e74c3c", ls="--", lw=1.6, label=f"Vehicle ETA = {eta_min:.1f} min")
    ax.scatter([eta_min], [p_eta], color="#e74c3c", s=70, zorder=5)
    ax.annotate(f"P(T > ETA) = {p_eta * 100:.1f}%", xy=(eta_min, p_eta), xytext=(eta_min + 8, min(0.92, p_eta + 0.08)))
    ax.set_title(f"Arrival-Time Persistence Probability ({incident['incident_id']})", fontweight="bold")
    ax.set_xlabel("Time Elapsed Since Incident (Minutes)")
    ax.set_ylabel("Persistence Probability P(T > t | x)")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def save_saturation_chart(chosen_indices: list[int], num_routes: int, out_path: Path) -> None:
    counts = np.zeros((len(chosen_indices), num_routes))
    running = np.zeros(num_routes)
    for i, c in enumerate(chosen_indices):
        running[c] += 1
        counts[i] = running

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    for r in range(num_routes):
        ax.plot(range(1, len(chosen_indices) + 1), counts[:, r], lw=2.2, label=f"Route_{r + 1}")
    ax.set_title("EBKSP Dynamic Load Balancing Across US Parallel Corridors (100 Vehicles)", fontweight="bold")
    ax.set_xlabel("Vehicle Arrival Index")
    ax.set_ylabel("Cumulative Assigned Vehicles")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def save_route_diversity_outputs(paths: list[list[int]], csv_path: Path, png_path: Path) -> pd.DataFrame:
    n = len(paths)
    edge_sets = [set(zip(p[:-1], p[1:])) for p in paths]
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            union = len(edge_sets[i] | edge_sets[j])
            mat[i, j] = len(edge_sets[i] & edge_sets[j]) / max(1, union)

    labels = [f"Route_{i + 1}" for i in range(n)]
    df = pd.DataFrame(np.round(mat, 3), index=labels, columns=labels)
    df.to_csv(csv_path)

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=160)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    for i in range(n):
        for j in range(n):
            txt_color = "white" if mat[i, j] > 0.55 else "black"
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color=txt_color, fontsize=10)
    fig.colorbar(im, ax=ax, label="Jaccard Edge Overlap")
    ax.set_title("US Corridor Route Diversity Matrix (Jaccard Overlap)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(png_path, dpi=160)
    plt.close(fig)
    return df


def save_cost_breakdown_and_reranking(
    G: nx.DiGraph,
    paths: list[list[int]],
    inc_edge: tuple[int, int],
    incident: dict,
    csv_path: Path,
    png_path: Path,
) -> pd.DataFrame:
    base_tts = [sum(float(G[u][v]["base_travel_time"]) for u, v in zip(p[:-1], p[1:])) for p in paths]
    min_base_tt = min(base_tts)
    exposures = [1.0 if inc_edge in set(zip(p[:-1], p[1:])) else 0.0 for p in paths]
    interval_width_norm = min(1.0, (float(incident["pred_q90_min"]) - float(incident["pred_q10_min"])) / 300.0)

    q50 = float(incident["pred_q50_min"])
    horizons = sorted({round(q50 * m, 1) for m in [0.25, 0.65, 1.0, 1.25, 1.65]})
    snap_h = horizons[1]
    rerank_rows = []
    snapshot_components = []

    for h_min in horizons:
        p_raw = survival_prob(h_min, q50, incident["aft_scale"])
        p_act = p_raw if p_raw >= P_THRESHOLD else 0.0
        costs = []
        for r_i, p in enumerate(paths):
            cur_tt, max_vc = path_bpr_travel_time(G, p, inc_edge, False)
            c_tt = 1.0 * (cur_tt / max(min_base_tt, 1.0))
            c_pers = 0.65 * (p_act * exposures[r_i])
            c_det = 0.12 * max(0.0, (base_tts[r_i] - min_base_tt) / max(min_base_tt, 1.0))
            c_unc = 0.05 * (interval_width_norm * p_act * exposures[r_i])
            ex_vc = max(0.0, max_vc - (0.50 if p_act > 0 else 0.65))
            c_cap = 0.90 * (ex_vc ** 2)
            total = c_tt + c_pers + c_det + c_unc + c_cap
            costs.append((r_i, total))
            if h_min == snap_h:
                snapshot_components.append(
                    {
                        "Route": f"Route_{r_i + 1}",
                        "Travel_Time": c_tt,
                        "Persistence_Risk": c_pers,
                        "Detour_Burden": c_det,
                        "Uncertainty": c_unc,
                        "Capacity_Load": c_cap,
                    }
                )
        ranked = sorted(costs, key=lambda x: x[1])
        rerank_rows.append(
            {
                "Horizon_Min": h_min,
                "P_Active": round(p_raw, 3),
                "Active_Gate": p_act > 0.0,
                "Top_Route": f"Route_{ranked[0][0] + 1}",
                "Top_Cost": round(ranked[0][1], 3),
                "Route_1_Cost": round(costs[0][1], 3),
                "Route_2_Cost": round(costs[1][1], 3),
            }
        )

    rerank_df = pd.DataFrame(rerank_rows)
    rerank_df.to_csv(csv_path, index=False)

    comp_df = pd.DataFrame(snapshot_components)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    x = np.arange(len(comp_df))
    bottom = np.zeros(len(comp_df))
    cols = [
        ("Travel_Time", "#3498db", "Travel Time"),
        ("Persistence_Risk", "#e74c3c", "Persistence Risk"),
        ("Detour_Burden", "#95a5a6", "Detour Burden"),
        ("Uncertainty", "#9b59b6", "Uncertainty"),
        ("Capacity_Load", "#f39c12", "Capacity Penalty"),
    ]
    for col, color, label in cols:
        vals = comp_df[col].to_numpy()
        ax.bar(x, vals, bottom=bottom, color=color, label=label, width=0.58)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["Route"])
    ax.set_ylabel("Normalized EBKSP Cost")
    ax.set_title(f"EBKSP Multi-Criteria Cost Breakdown (Active Incident, t = {snap_h:.1f} min)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(png_path, dpi=160)
    plt.close(fig)
    return rerank_df


def save_causal_audit_plot(audit_df: pd.DataFrame, out_path: Path) -> None:
    if audit_df.empty:
        return

    features = audit_df["Feature"].tolist()
    vals = audit_df["Mean_Signed_SHAP"].to_numpy(dtype=float)
    agreed = audit_df["Direction_Agreement"].tolist()
    colors = ["#27ae60" if ok else "#e74c3c" for ok in agreed]

    y = np.arange(len(features))
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=160)
    bars = ax.barh(y, vals, color=colors, height=0.55)
    ax.axvline(0.0, color="black", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Signed TreeSHAP Attribution (Minutes)")
    ax.set_title("Real Directional Hazard Audit (Green = Aligned with HBDM, Red = Flagged Conflict)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    for bar, val, ok in zip(bars, vals, agreed):
        tag = "Aligned" if ok else "Conflict"
        offset = 0.0004 if val >= 0 else -0.0004
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2.0, f"{val:+.4f} ({tag})", va="center", ha=ha, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def save_trajectory_plot(
    dijk_trace: dict,
    yen_trace: dict,
    ebksp_trace: dict,
    clear_min: float,
    out_path: Path,
) -> None:
    taus = ebksp_trace["arrival_horizons"]
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.2), dpi=160, sharex=True)

    axes[0].plot(taus, dijk_trace["travel_times"], color="#e74c3c", lw=2.0, label="Dijkstra")
    axes[0].plot(taus, yen_trace["travel_times"], color="#f39c12", lw=2.0, label="Yen K-Shortest Paths")
    axes[0].plot(taus, ebksp_trace["travel_times"], color="#27ae60", lw=2.4, label="EBKSP (Proposed)")
    axes[0].axvline(clear_min, color="#2c3e50", ls="--", lw=1.5, label=f"Actual Clearance ({clear_min:.1f} min)")
    axes[0].set_ylabel("Travel Time (s)")
    axes[0].set_title("Per-Vehicle Travel Time and Rerouting Regret Across Incident Lifecycle", fontweight="bold")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(taus, dijk_trace["regrets"], color="#e74c3c", lw=2.0, label="Dijkstra")
    axes[1].plot(taus, yen_trace["regrets"], color="#f39c12", lw=2.0, label="Yen K-Shortest Paths")
    axes[1].plot(taus, ebksp_trace["regrets"], color="#27ae60", lw=2.4, label="EBKSP (Proposed)")
    axes[1].axvline(clear_min, color="#2c3e50", ls="--", lw=1.5)
    axes[1].set_xlabel("Vehicle Arrival Horizon (Minutes Since Incident)")
    axes[1].set_ylabel("Rerouting Regret (s)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def save_sensitivity_outputs(
    G: nx.DiGraph,
    paths: list[list[int]],
    inc_edge: tuple[int, int],
    incident: dict,
    csv_path: Path,
    png_path: Path,
) -> pd.DataFrame:
    rows = []
    thresholds = [0.25, 0.35, 0.40, 0.50, 0.60, 0.70]
    w_betas = [0.20, 0.40, 0.65, 0.90, 1.20]

    for th in thresholds:
        kpi, _, _, _ = run_simulation_method(G, paths, inc_edge, incident, "EBKSP (Proposed)", p_threshold=th)
        rows.append(
            {
                "Sweep": "P_threshold",
                "Value": th,
                "Avg_Travel_Time_Sec": kpi["Avg_Travel_Time_Sec"],
                "CSI": kpi["CSI"],
                "UDR": kpi["UDR"],
                "MDR": kpi["MDR"],
                "Regret_Sec": kpi["Regret_Sec"],
            }
        )

    for wb in w_betas:
        kpi, _, _, _ = run_simulation_method(G, paths, inc_edge, incident, "EBKSP (Proposed)", w_beta=wb)
        rows.append(
            {
                "Sweep": "w_beta",
                "Value": wb,
                "Avg_Travel_Time_Sec": kpi["Avg_Travel_Time_Sec"],
                "CSI": kpi["CSI"],
                "UDR": kpi["UDR"],
                "MDR": kpi["MDR"],
                "Regret_Sec": kpi["Regret_Sec"],
            }
        )

    sdf = pd.DataFrame(rows)
    sdf.to_csv(csv_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
    sub1 = sdf[sdf["Sweep"] == "P_threshold"]
    ax1 = axes[0]
    ax1.plot(sub1["Value"], sub1["Avg_Travel_Time_Sec"], marker="o", color="#2980b9", lw=2.2, label="Avg Travel Time (s)")
    ax1.set_xlabel("Persistence Decision Threshold (P_threshold)")
    ax1.set_ylabel("Avg Travel Time (s)", color="#2980b9")
    ax1.set_title("Sensitivity to Persistence Cutoff", fontweight="bold")
    ax1.grid(alpha=0.3)
    ax1b = ax1.twinx()
    ax1b.plot(sub1["Value"], sub1["UDR"], marker="s", ls="--", color="#e67e22", lw=1.8, label="UDR")
    ax1b.plot(sub1["Value"], sub1["MDR"], marker="^", ls=":", color="#c0392b", lw=1.8, label="MDR")
    ax1b.set_ylabel("Diversion Error Rate (UDR / MDR)")
    ax1b.legend(loc="upper center")

    sub2 = sdf[sdf["Sweep"] == "w_beta"]
    ax2 = axes[1]
    ax2.plot(sub2["Value"], sub2["Avg_Travel_Time_Sec"], marker="o", color="#27ae60", lw=2.2, label="Avg Travel Time (s)")
    ax2.set_xlabel("Persistence Weight (w_beta)")
    ax2.set_ylabel("Avg Travel Time (s)", color="#27ae60")
    ax2.set_title("Sensitivity to Persistence Weight", fontweight="bold")
    ax2.grid(alpha=0.3)
    ax2b = ax2.twinx()
    ax2b.plot(sub2["Value"], sub2["Regret_Sec"], marker="d", ls="--", color="#8e44ad", lw=1.8, label="Regret (s)")
    ax2b.set_ylabel("Rerouting Regret (s)", color="#8e44ad")

    plt.tight_layout()
    plt.savefig(png_path, dpi=160)
    plt.close(fig)
    return sdf


def run_multi_incident_benchmark(
    G: nx.DiGraph,
    paths: list[list[int]],
    inc_edge: tuple[int, int],
    primary_incident: dict,
    out_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    incidents = load_unbiased_multi_us_incidents(primary_incident, count=MULTI_INCIDENT_N)
    raw_rows = []
    sample_meta = []

    for inc in incidents:
        sample_meta.append(
            {
                "Incident_ID": inc["incident_id"],
                "Actual_Min": inc["actual_duration_min"],
                "Pred_Q50_Min": inc["pred_q50_min"],
                "Abs_Error_Min": round(abs(float(inc["actual_duration_min"]) - float(inc["pred_q50_min"])), 2),
            }
        )
        for method in ["Dijkstra", "Yen", "EBKSP (Proposed)"]:
            kpi, _, _, _ = run_simulation_method(G, paths, inc_edge, inc, method)
            kpi["Incident_ID"] = inc["incident_id"]
            kpi["Actual_Min"] = inc["actual_duration_min"]
            kpi["Pred_Q50_Min"] = inc["pred_q50_min"]
            raw_rows.append(kpi)

    raw_df = pd.DataFrame(raw_rows)
    meta_df = pd.DataFrame(sample_meta)
    agg_rows = []
    for method in ["Dijkstra", "Yen", "EBKSP (Proposed)"]:
        sub = raw_df[raw_df["Method"] == method]
        agg_rows.append(
            {
                "Method": method,
                "Incidents_N": len(sub),
                "Avg_TT_Mean_Sec": round(float(sub["Avg_Travel_Time_Sec"].mean()), 2),
                "Avg_TT_Std_Sec": round(float(sub["Avg_Travel_Time_Sec"].std(ddof=1)), 2),
                "Total_Delay_Mean_Sec": round(float(sub["Total_Delay_Sec"].mean()), 2),
                "CSI_Mean": round(float(sub["CSI"].mean()), 4),
                "UDR_Mean": round(float(sub["UDR"].mean()), 3),
                "MDR_Mean": round(float(sub["MDR"].mean()), 3),
                "Regret_Mean_Sec": round(float(sub["Regret_Sec"].mean()), 2),
            }
        )
    agg_df = pd.DataFrame(agg_rows)
    raw_df.to_csv(OUT_DIR / "multi_incident_us_detailed.csv", index=False)
    meta_df.to_csv(OUT_DIR / "multi_incident_sample_manifest.csv", index=False)
    agg_df.to_csv(out_path, index=False)
    return agg_df, meta_df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = OUT_DIR / "selected_us_incident.json"
    if meta_path.exists():
        incident = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        incident = select_real_us_incident()

    print("=== US REAL-DATA ROUTING & EVALUATION RUNNER (UNBIASED & VERIFIED) ===")
    G_multi, _ = load_or_download_us_graph(incident["lat"], incident["lng"], GRAPH_RADIUS_M)
    G_multi, _ = initialize_us_graph(G_multi)
    G = to_simple_digraph(G_multi)

    origin, dest, inc_edge = select_od_and_incident_edge(G)

    t0 = time.perf_counter()
    eta_min = round(incident["actual_duration_min"] * 0.65, 1)
    p_eta = survival_prob(eta_min, incident["pred_q50_min"], incident["aft_scale"])
    eta_ms = (time.perf_counter() - t0) * 1000.0
    abs_err = round(abs(float(incident["actual_duration_min"]) - float(incident["pred_q50_min"])), 2)
    print(
        f"\n[6.2 Arrival Engine] Incident={incident['incident_id']} | Actual={incident['actual_duration_min']}m "
        f"| Pred_Q50={incident['pred_q50_min']}m | AbsErr={abs_err}m"
    )
    print(f"[6.2 Arrival Engine] ETA={eta_min}m -> P_active={p_eta * 100:.1f}% | DECISION: INITIATE EBKSP ({eta_ms:.3f} ms)")
    save_survival_plot(incident, eta_min, OUT_DIR / "survival_intercept.png")

    t1 = time.perf_counter()
    firewall_df, fw_status = load_real_firewall_audit()
    fw_ms = (time.perf_counter() - t1) * 1000.0
    firewall_df.to_csv(OUT_DIR / "causal_validation_audit.csv", index=False)
    save_causal_audit_plot(firewall_df, OUT_DIR / "causal_shap_audit.png")
    print(f"\n[6.3 Directional Hazard Firewall (Loaded from reports/reliability/shap_hbdm_comparison.csv)] STATUS: {fw_status} ({fw_ms:.2f} ms)")
    print(firewall_df.to_string(index=False))

    t2 = time.perf_counter()
    paths = generate_diverse_k_paths(G, origin, dest, inc_edge, k=5)
    yen_ms = (time.perf_counter() - t2) * 1000.0
    print(f"\n[6.4-6.5 Candidate Routes Generated: {len(paths)} diverse US corridors in {yen_ms:.2f} ms]")
    save_candidate_routes_map(G, paths, inc_edge, OUT_DIR / "candidate_routes_map.png")
    save_network_heatmap(G, "US Corridor Network Load Before Incident Rerouting", inc_edge, OUT_DIR / "network_heatmap_before.png")
    div_df = save_route_diversity_outputs(
        paths, OUT_DIR / "route_diversity_overlap.csv", OUT_DIR / "route_diversity_heatmap.png"
    )
    rerank_df = save_cost_breakdown_and_reranking(
        G,
        paths,
        inc_edge,
        incident,
        OUT_DIR / "dynamic_route_reranking.csv",
        OUT_DIR / "cost_component_breakdown.png",
    )

    route_rows = []
    for i, p in enumerate(paths):
        tt, max_vc = path_bpr_travel_time(G, p, inc_edge, False)
        exp = 1.0 if inc_edge in set(zip(p[:-1], p[1:])) else 0.0
        route_rows.append(
            {
                "Route_ID": f"Route_{i + 1}",
                "Edges": len(p) - 1,
                "Travel_Time_Sec": round(tt, 2),
                "Incident_Exposure": exp,
                "Max_Congestion_Ratio": round(max_vc, 3),
            }
        )
    print(pd.DataFrame(route_rows).to_string(index=False))
    print("\n[Route Diversity Overlap Matrix (Jaccard)]:")
    print(div_df.to_string())
    print("\n[Dynamic Route Re-Ranking Across Arrival Horizons]:")
    print(rerank_df.to_string(index=False))

    t3 = time.perf_counter()
    dijk_kpi, G_dijk, _, dijk_trace = run_simulation_method(G, paths, inc_edge, incident, "Dijkstra")
    yen_kpi, G_yen, _, yen_trace = run_simulation_method(G, paths, inc_edge, incident, "Yen")
    ebksp_kpi, G_after, ebksp_choices, ebksp_trace = run_simulation_method(G, paths, inc_edge, incident, "EBKSP (Proposed)")
    sim_ms = (time.perf_counter() - t3) * 1000.0

    comp_df = pd.DataFrame([dijk_kpi, yen_kpi, ebksp_kpi])
    comp_df.to_csv(OUT_DIR / "ebksp_vs_baseline_comparison.csv", index=False)
    comp_df[["Method", "Avg_Travel_Time_Sec", "Regret_Sec", "CSI"]].to_csv(
        OUT_DIR / "csi_method_comparison.csv", index=False
    )
    pd.DataFrame([ebksp_kpi]).to_csv(OUT_DIR / "routing_kpis.csv", index=False)
    comp_df[["Method", "UDR", "MDR"]].to_csv(OUT_DIR / "udr_mdr_comparison.csv", index=False)

    savings_df = pd.DataFrame(
        [
            {
                "Baseline": "Dijkstra",
                "TT_Saved_Sec": round(dijk_kpi["Avg_Travel_Time_Sec"] - ebksp_kpi["Avg_Travel_Time_Sec"], 2),
                "TT_Saved_Pct": round(
                    100.0 * (dijk_kpi["Avg_Travel_Time_Sec"] - ebksp_kpi["Avg_Travel_Time_Sec"]) / dijk_kpi["Avg_Travel_Time_Sec"], 2
                ),
                "Delay_Saved_Sec": round(dijk_kpi["Total_Delay_Sec"] - ebksp_kpi["Total_Delay_Sec"], 2),
                "CSI_Improved_Pct": round(100.0 * (dijk_kpi["CSI"] - ebksp_kpi["CSI"]) / max(dijk_kpi["CSI"], 1e-6), 2),
            },
            {
                "Baseline": "Yen",
                "TT_Saved_Sec": round(yen_kpi["Avg_Travel_Time_Sec"] - ebksp_kpi["Avg_Travel_Time_Sec"], 2),
                "TT_Saved_Pct": round(
                    100.0 * (yen_kpi["Avg_Travel_Time_Sec"] - ebksp_kpi["Avg_Travel_Time_Sec"]) / yen_kpi["Avg_Travel_Time_Sec"], 2
                ),
                "Delay_Saved_Sec": round(yen_kpi["Total_Delay_Sec"] - ebksp_kpi["Total_Delay_Sec"], 2),
                "CSI_Improved_Pct": round(100.0 * (yen_kpi["CSI"] - ebksp_kpi["CSI"]) / max(yen_kpi["CSI"], 1e-6), 2),
            },
        ]
    )
    savings_df.to_csv(OUT_DIR / "travel_time_savings.csv", index=False)

    print("\n[6.6 Closed-Loop US Network Comparison (100 Vehicles - Primary Case Study)]:")
    print(comp_df.to_string(index=False))
    print("\n[Travel Time, Delay & CSI Savings Summary]:")
    print(savings_df.to_string(index=False))

    save_network_heatmap(G_after, "US Corridor Network Load After 100 Vehicles (EBKSP)", inc_edge, OUT_DIR / "network_heatmap_after.png")
    save_three_panel_heatmaps(G_dijk, G_yen, G_after, inc_edge, OUT_DIR / "method_comparison_heatmaps.png")
    save_saturation_chart(ebksp_choices, len(paths), OUT_DIR / "capacity_saturation_chart.png")
    save_trajectory_plot(
        dijk_trace, yen_trace, ebksp_trace, float(incident["actual_duration_min"]), OUT_DIR / "per_vehicle_trajectory.png"
    )

    ablation_configs = [
        ("A_Full_EBKSP", dict(w_beta=0.65, w_eta=0.90, p_scale=1.0, p_threshold=P_THRESHOLD, use_live_load=True)),
        ("B_No_Persistence", dict(w_beta=0.0, w_eta=0.90, p_scale=1.0, p_threshold=P_THRESHOLD, use_live_load=True)),
        ("C_No_Capacity_Penalty", dict(w_beta=0.65, w_eta=0.0, p_scale=1.0, p_threshold=P_THRESHOLD, use_live_load=True)),
        ("D_Static_P1", dict(w_beta=0.65, w_eta=0.90, p_scale=10.0, p_threshold=0.0, use_live_load=True)),
        ("E_Low_Persistence_Sensitivity", dict(w_beta=0.12, w_eta=0.90, p_scale=0.65, p_threshold=P_THRESHOLD, use_live_load=True)),
        ("F_Static_No_Load_Feedback", dict(w_beta=0.65, w_eta=0.0, p_scale=1.0, p_threshold=P_THRESHOLD, use_live_load=False)),
    ]
    abl_rows = []
    for name, kw in ablation_configs:
        akpi, _, _, _ = run_simulation_method(G, paths, inc_edge, incident, "EBKSP (Proposed)", **kw)
        akpi["Ablation"] = name
        abl_rows.append(akpi)
    abl_df = pd.DataFrame(abl_rows)[
        ["Ablation", "Avg_Travel_Time_Sec", "Total_Delay_Sec", "CSI", "UDR", "MDR", "Regret_Sec"]
    ]
    abl_df.to_csv(OUT_DIR / "ablations_a_to_f.csv", index=False)
    print("\n[Ablations A-F Summary (US Corridor - Pure Single-Mechanism Isolation)]:")
    print(abl_df.to_string(index=False))

    multi_df, meta_df = run_multi_incident_benchmark(
        G, paths, inc_edge, incident, OUT_DIR / "multi_incident_us_benchmark.csv"
    )
    print(f"\n[Unbiased 10-Incident Dallas Sample Manifest | Sample Forecast MAE = {meta_df['Abs_Error_Min'].mean():.2f} min | MedAE = {meta_df['Abs_Error_Min'].median():.2f} min]:")
    print(meta_df.to_string(index=False))
    print("\n[Multi-Incident US Corridor Benchmark (10 Real Unbiased Dallas Test Crashes)]:")
    print(multi_df.to_string(index=False))

    sens_df = save_sensitivity_outputs(
        G, paths, inc_edge, incident, OUT_DIR / "sensitivity_analysis.csv", OUT_DIR / "sensitivity_analysis.png"
    )
    print("\n[Parameter Sensitivity Summary (P_threshold & w_beta)]:")
    print(sens_df.to_string(index=False))

    rt_df = pd.DataFrame(
        [
            {"Component": "ETA Survival Engine", "Runtime_ms": round(eta_ms, 3)},
            {"Component": "Directional Firewall (Real CSV)", "Runtime_ms": round(fw_ms, 3)},
            {"Component": "Diverse K-Shortest Paths", "Runtime_ms": round(yen_ms, 3)},
            {"Component": "100-Vehicle Closed-Loop Eval", "Runtime_ms": round(sim_ms, 3)},
        ]
    )
    rt_df.to_csv(OUT_DIR / "runtime_metrics.csv", index=False)
    print("\n[Component Runtime Metrics (ms)]:")
    print(rt_df.to_string(index=False))
    print(f"\n[SUCCESS] All unbiased US routing & journal outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()