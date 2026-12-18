"""Single-incident routing with a departure-time network snapshot per vehicle."""

import math
import random
from dataclasses import dataclass
from itertools import pairwise

import networkx as nx


# Retain legacy traffic parameters. Flow increments represent simulated demand
# packets in vehicles/hour, not counts of vehicles physically on the edge.
FLOW_VPH = 150.0
RELAXATION_MIN = 12.0
CAPACITY_RETAINED = 0.35
BPR_ALPHA = 0.15
BPR_BETA = 4
MAX_VC = 2.0


@dataclass(frozen=True)
class Forecast:
    median_min: float
    scale: float = 0.82  # Log-time logistic scale in conformal_calibration.py

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.median_min, self.scale)):
            raise ValueError("Median and log-time scale must be finite and positive")


@dataclass(frozen=True)
class Route:
    normal_s: float
    eta_min: float | None  # Travel to edge entrance, absent for a bypass
    extra_s: float


@dataclass(frozen=True)
class Decision:
    routes: tuple[Route, ...]
    probabilities: tuple[float, ...]
    costs_s: tuple[float, ...]
    chosen: int


@dataclass(frozen=True)
class Trip:
    depart_min: float
    active_at_departure: bool
    decision: Decision
    realized_s: float


def departures(seed: int, count: int, window_min: float) -> list[float]:
    """Fixed count, uniform departure times from incident onset."""
    if count < 1 or not math.isfinite(window_min) or window_min <= 0:
        raise ValueError("Demand count and window must be positive")
    rng = random.Random(seed)
    return sorted(rng.random() * window_min for _ in range(count))


def conditional_survival(t_min: float, h_min: float, forecast: Forecast, active: bool) -> float:
    """P(T > t+h | T > t) under log-logistic survival and instant observation."""
    if not all(math.isfinite(x) and x >= 0 for x in (t_min, h_min)):
        raise ValueError("Elapsed time and travel horizon must be finite and nonnegative")
    if not active:
        return 0.0
    if h_min == 0:
        return 1.0

    # S(x) = 1/(1+exp(z(x))). In the upper tail factor exp(z(t+h))
    # out of both numerator and denominator to avoid 0/0 and cancellation.
    median, scale = forecast.median_min, forecast.scale
    log_median = math.log(median)
    z_now = (math.log(t_min) - log_median) / scale if t_min else -math.inf
    if z_now >= 0:
        delta = math.log1p(h_min / t_min) / scale
        ratio = math.exp(-delta) * (1 + math.exp(-z_now)) / (1 + math.exp(-z_now - delta))
        return min(1.0, ratio)  # Roundoff for horizons close to zero

    z_entry = (math.log(t_min + h_min) - log_median) / scale
    numerator = 1 + math.exp(z_now)
    if z_entry <= 0:
        return numerator / (1 + math.exp(z_entry))
    inverse = math.exp(-z_entry)
    return numerator * inverse / (1 + inverse)


def _bpr_seconds(edge: dict, retained: float = 1.0) -> float:
    ratio = min(edge["current_load"] / (edge["max_capacity"] * retained), MAX_VC)
    return edge["base_travel_time"] * (1 + BPR_ALPHA * ratio**BPR_BETA)


def route_snapshot(graph: nx.DiGraph, path: list[int], incident: tuple[int, int]) -> Route:
    """Evaluate a simple path using present loads and no future observations."""
    normal_s = extra_s = 0.0
    eta_min = None
    for u, v in pairwise(path):
        edge = graph[u][v]
        seconds = _bpr_seconds(edge)
        if (u, v) == incident:
            eta_min = normal_s / 60.0
            extra_s = _bpr_seconds(edge, CAPACITY_RETAINED) - seconds
        normal_s += seconds
    return Route(normal_s, eta_min, extra_s)


def decide(routes: tuple[Route, ...], elapsed_min: float, forecast: Forecast,
           active: bool) -> Decision:
    """The policy receives only observable status, forecast and network costs."""
    probabilities = tuple(
        conditional_survival(elapsed_min, route.eta_min, forecast, active)
        if route.eta_min is not None else 0.0
        for route in routes
    )
    costs = tuple(r.normal_s + p * r.extra_s for r, p in zip(routes, probabilities))
    # Route 0 is the original route and wins ties.
    return Decision(routes, probabilities, costs, min(range(len(costs)), key=costs.__getitem__))


def simulate(graph: nx.DiGraph, paths: list[list[int]], incident: tuple[int, int],
             forecast: Forecast, demand: list[float], *, clear_min: float) -> list[Trip]:
    """Replay demand independently. Only the simulator sees the clearance label."""
    if not math.isfinite(clear_min) or clear_min < 0:
        raise ValueError("Invalid simulated clearance")
    if not paths or any(len(p) < 2 or len(set(p)) != len(p) for p in paths):
        raise ValueError("Expected nonempty simple routes")
    # Edges outside the candidate set never contribute to a route snapshot.
    edges = {edge for path in paths for edge in pairwise(path)}
    state = graph.edge_subgraph(edges).copy()
    for _, _, data in state.edges(data=True):
        data["current_load"] = data["ambient_load"]

    previous = 0.0
    trips = []
    for t in demand:
        if not math.isfinite(t) or t < previous:
            raise ValueError("Demand must be finite, nonnegative and chronological")
        factor = math.exp(-(t - previous) / RELAXATION_MIN)
        for _, _, data in state.edges(data=True):
            ambient = data["ambient_load"]
            data["current_load"] = ambient + (data["current_load"] - ambient) * factor
        previous = t

        active = t < clear_min
        routes = tuple(route_snapshot(state, path, incident) for path in paths)
        decision = decide(routes, t, forecast, active)

        # Clearance exactly at entry means no capacity loss. The realized cost
        # cannot affect later policy inputs before the clearance is observable.
        route = routes[decision.chosen]
        disrupted = route.eta_min is not None and t + route.eta_min < clear_min
        realized_s = route.normal_s + (route.extra_s if disrupted else 0.0)
        trips.append(Trip(t, active, decision, realized_s))
        for u, v in pairwise(paths[decision.chosen]):
            state[u][v]["current_load"] += FLOW_VPH
    return trips
