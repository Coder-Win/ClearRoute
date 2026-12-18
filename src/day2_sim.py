"""Common, fresh-state replays. Policy functions take only observable snapshots."""
import hashlib
import json
import math
import time
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from day2_queue import Rates, Timeline, hindsight, projected_costs, queue_costs
from routing_v2 import Forecast, conditional_survival, FLOW_VPH, RELAXATION_MIN
from run_us_routing_evaluation import survival_prob

METHODS = ("static", "dynamic", "status", "point", "ebksp", "v2", "oracle")


@dataclass(frozen=True)
class Prediction:
    aft: Forecast
    q50: float
    width: float


@dataclass(frozen=True)
class Snapshot:
    t: float
    active: bool
    normal: tuple
    horizons: tuple
    penalty: float
    free: tuple
    max_vc: tuple
    counts: tuple


def ebksp(s, pred):
    out = []
    base = min(s.free)
    for i, h in enumerate(s.horizons):
        # Legacy had one horizon. Use elapsed time for a bypass (no entry).
        risk = survival_prob(s.t + (h or 0), pred.q50, 0.68) if s.active else 0.
        p = risk if risk >= 0.40 else 0.
        if p:
            congestion = max(0., s.max_vc[i] - 0.50)**2 + 0.18*s.counts[i]/(1+sum(s.counts))
        else:
            congestion = 0.20*max(0., s.max_vc[i] - 0.65)**2
        detour = max(0., s.free[i]-base)/max(base, 1.)
        exposure = p if h is not None else 0.
        out.append(s.normal[i]/max(base, 1.) + 0.65*exposure + 0.12*detour
                   + 0.05*pred.width*exposure + 0.90*congestion)
    return out


def scores(method, s, pred):
    if method == "static":
        return s.free
    if method == "dynamic":
        return s.normal
    if method == "ebksp":
        return ebksp(s, pred)
    if method not in ("point", "status", "v2"):
        raise ValueError(method)
    costs = []
    for base, h in zip(s.normal, s.horizons):
        p = 0.
        if s.active and h is not None:
            if method == "v2":
                p = conditional_survival(s.t, h, pred.aft, True)
            elif method == "point":
                p = float(s.t+h < pred.aft.median_min)
            else:
                p = 1.
        costs.append(base+p*s.penalty)
    return costs


def realized(s, clear):
    return [b + (s.penalty if h is not None and s.t+h < clear else 0.)
            for b, h in zip(s.normal, s.horizons)]


def best(costs):
    return min(range(len(costs)), key=costs.__getitem__)


class Traffic:
    def __init__(self, data, multiplier, retained):
        index = {(u, v): i for i, (u, v, *_) in enumerate(data["initial"])}
        self.paths = [np.array([index[e] for e in pairwise(p)]) for p in data["paths"]]
        self.edge = index[tuple(data["edge"])]
        self.up = [list(p).index(self.edge) if self.edge in p else None for p in self.paths]
        self.free, self.cap, ambient = np.array([r[2:] for r in data["initial"]], float).T
        self.ambient = ambient * multiplier
        self.load = self.ambient.copy()
        self.reference = tuple(float(sum(self.free[p])) for p in self.paths)
        self.counts = [0]*len(self.paths)
        self.previous = 0.
        self.retained = retained

    def snapshot(self, t, active):
        self.load = self.ambient + (self.load-self.ambient)*math.exp(-(t-self.previous)/RELAXATION_MIN)
        self.previous = t
        vc = np.minimum(self.load/self.cap, 2.)
        normal = self.free*(1+0.15*vc**4)
        a = self.edge
        extra = self.free[a]*0.15*(min(vc[a]/self.retained, 2.)**4 - vc[a]**4)
        times = tuple(float(normal[p].sum()) for p in self.paths)
        h = tuple(None if k is None else float(normal[p[:k]].sum())/60
                  for k, p in zip(self.up, self.paths))
        return Snapshot(t, active, times, h, float(extra), self.reference,
                        tuple(float(vc[p].max()) for p in self.paths), tuple(self.counts))

    def assign(self, i):
        self.load[self.paths[i]] += FLOW_VPH
        self.counts[i] += 1


def measure(s, choice, truth, status_choice, vehicle, score):
    bypass = s.horizons[choice] is None
    gap = truth[choice] - min(truth)
    best_bypass = min(x for x, h in zip(truth, s.horizons) if h is None)
    best_exposed = min(x for x, h in zip(truth, s.horizons) if h is not None)
    return dict(vehicle=vehicle, depart_min=s.t, active=s.active, route=choice,
                normal_s=s.normal[choice], entry_horizon_min=s.horizons[choice],
                score=score, travel_s=truth[choice], delay_s=truth[choice]-s.free[0],
                extra_s=truth[choice]-s.normal[choice], regret_s=gap, bypass=int(bypass),
                off_original=int(choice != 0), same_state_diff=int(choice != status_choice),
                unnecessary=int(bypass and best_exposed < best_bypass - 1e-9),
                missed=int(not bypass and best_bypass < best_exposed - 1e-9),
                peak_route_vc=s.max_vc[choice])


def simulate(data, seed, method, multiplier=1., retained=0.35, scale=None,
             queue=False, ramp_min=0., nodes=32, queue_policy=None):
    if queue_policy is not None and (not queue or method in METHODS):
        raise ValueError("Custom queue scorers require a new queue policy name")
    start = time.perf_counter()
    traffic = Traffic(data, multiplier, retained)
    pred = Prediction(Forecast(data["median_min"], scale or data["scale"]), data["q50"],
                      min(1., (data["hi"]-data["lo"])/300))
    demand = data["seed_schedules_min"][str(seed)]
    clear = data["simulated_clear_min"]
    if queue:
        edge = traffic.edge
        rates = Rates(traffic.ambient[edge]/60, traffic.cap[edge]/60, retained, ramp_min)
        timeline = Timeline(rates, clear)
        # Disable capacity loss in BPR. Only the point queue adds disruption delay.
        traffic.retained = 1.
    rows, pending = [], []
    policy_ns = 0
    for j, t in enumerate(demand):
        s = traffic.snapshot(t, t < clear)
        view = timeline.observe(t) if queue else None
        tick = time.perf_counter_ns()
        if method == "oracle":
            costs = projected_costs(s, view, (clear,)) if queue else realized(s, clear)
        elif queue_policy is not None:
            costs = queue_policy(s, view)
        elif queue and method in ("status", "point", "v2"):
            costs = queue_costs(method, s, view, pred, nodes)
        else:
            costs = scores(method, s, pred)
        i = best(costs)
        policy_ns += time.perf_counter_ns() - tick
        if queue:
            status = best(queue_costs("status", s, view, pred, nodes))
            pending.append((s, view, i, status, costs[i]))
            if s.horizons[i] is not None:
                timeline.assign(t+s.horizons[i], j)
        else:
            rows.append(measure(s, i, realized(s, clear), best(scores("status", s, pred)), j, costs[i]))
        traffic.assign(i)
        if queue:
            # One physical arrival at the bottleneck replaces the synthetic BPR pulse there.
            traffic.load[edge] = traffic.ambient[edge]
    metrics = {}
    if queue:
        metrics.update(timeline.finish())
        for j, (s, view, i, status, score) in enumerate(pending):
            truth = hindsight(s, view, clear, timeline.entries, j)
            row = measure(s, i, truth, status, j, score)
            row["observed_queue_veh"] = view.backlog
            rows.append(row)
        metrics["mean_observed_queue_veh"] = float(np.mean([r["observed_queue_veh"] for r in rows]))
    metrics.update(runtime_s=time.perf_counter()-start, policy_ms=policy_ns/1e6)
    return rows, metrics


def summarize(rows):
    def values(key):
        return [r[key] for r in rows]

    return dict(vehicles=len(rows), mean_travel_s=np.mean(values("travel_s")),
                total_delay_s=sum(values("delay_s")), p95_s=np.percentile(values("travel_s"), 95),
                diversion_rate=np.mean(values("bypass")), off_original_rate=np.mean(values("off_original")),
                unnecessary_rate=np.mean(values("unnecessary")), missed_rate=np.mean(values("missed")),
                mean_regret_s=np.mean(values("regret_s")), direct_delay_s=sum(values("extra_s")),
                mean_peak_vc=np.mean(values("peak_route_vc")), same_state_diff=sum(values("same_state_diff")),
                replay_diff=sum(values("replay_diff")))


def paired_run(data, seed, methods=METHODS, *, queue_policies=None, **conditions):
    fingerprint = hashlib.sha256(json.dumps([data["initial"], data["paths"], data["edge"],
        data["seed_schedules_min"][str(seed)], conditions], sort_keys=True).encode()).hexdigest()
    runs = {m: simulate(data, seed, m, queue_policy=(queue_policies or {}).get(m),
                        **conditions) for m in methods}
    for m, (rows, metrics) in runs.items():
        for row, ref in zip(rows, runs["status"][0], strict=True):
            row["replay_diff"] = int(row["route"] != ref["route"])
        metrics.update(summarize(rows), input_sha256=fingerprint)
    return runs
