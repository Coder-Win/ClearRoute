"""Local Dallas road aliases and deterministic matching in projected metres."""
import re

import networkx as nx
import osmnx as ox

# Literal road phrases in the Dallas test descriptions, checked against cache tags.
ROADS = {
    "WOODALL RODGERS FWY": "Woodall Rodgers Freeway",
    "TX-366": "Woodall Rodgers Freeway",
    "I-30": "I 30",
    "US-75": "US 75",
    "N HARWOOD ST": "North Harwood Street",
    "S HARWOOD ST": "South Harwood Street",
    "ROSS AVE": "Ross Avenue",
    "COLUMBIA AVE": "Columbia Avenue",
    "S MALCOLM X BLVD": "South Malcolm X Boulevard",
    "COMMERCE ST": "Commerce Street",
}
AXES = {"N": (0, 1), "S": (0, -1), "W": (-1, 0), "E": (1, 0)}
TIE_M = 1e-6


def observation(description):
    # Leading compass letters in street names are NOT directions of travel.
    phrase = re.split(r"\bON ", description.upper())[-1]
    for prefix, road in ROADS.items():
        if phrase.startswith(prefix + " "):
            rest = phrase[len(prefix):].strip()
            tag = re.match(r"(?:SPUR )?(NORTH|SOUTH|EAST|WEST|[NSEW])(?:BOUND|B)?\b", rest)
            return road, tag[1][0] if tag else None
    raise ValueError("no unambiguous affected road in description")


def select_edge(candidates, direction=None):
    """Each candidate contains distance, u, v and directed endpoint displacement."""
    dx, dy = AXES.get(direction, (0, 0))
    eligible = [(d, int(u), int(v)) for d, u, v, x, y in candidates
                if d <= 100 and (direction is None or dx*x + dy*y > 0)]
    if not eligible:
        raise ValueError("no matching road and direction within 100 m")
    nearest = min(eligible)[0]
    tied = sorted((u, v, float(d)) for d, u, v in eligible if d <= nearest + TIE_M)
    u, v, dist = tied[0]
    return (u, v), dist, tied


def match(graph, point, road=None, direction=None, edges=None):
    if edges is None:
        edges = ox.graph_to_gdfs(nx.MultiDiGraph(graph), nodes=False)
    distances = edges.distance(point)
    candidates = []
    for (u, v, _), d in distances[distances <= 100].items():
        attrs = graph[u][v]
        if road and road not in str(attrs.get("name")) and road not in str(attrs.get("ref")):
            continue
        a, b = graph.nodes[u], graph.nodes[v]
        candidates.append((d, u, v, b["x"]-a["x"], b["y"]-a["y"]))
    return select_edge(candidates, direction)
