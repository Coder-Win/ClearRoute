import copy
import csv
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from dallas_matching import observation, select_edge
from routing_v2 import Forecast, departures
from day2_sim import (METHODS, Prediction, Snapshot, best, paired_run, scores,
                      simulate, Traffic)
from day2_scenarios import scenario
from day2_verify import check_geometry
from day2_queue import Rates, Timeline, View, conditional_draws, queue_costs, hindsight
from run_us_routing_v2 import CACHE, PREDICTIONS, initialize_us_graph
import networkx as nx
import osmnx as ox
import pandas as pd
from shapely import Point


def toy():
    return dict(edge=[1, 2], paths=[[0, 1, 2], [0, 2]],
                initial=[[0, 1, 120, 1000, 0], [1, 2, 60, 1000, 500], [0, 2, 240, 1000, 0]],
                seed_schedules_min={"42": departures(42, 30, 15)}, simulated_clear_min=9.,
                median_min=8., q50=10., lo=2., hi=20., scale=0.82)


class CommonTests(unittest.TestCase):
    def test_tie_and_direction(self):
        edges = [(1, 8, 3, -3, 0), (1+1e-9, 3, 8, 3, 0)]
        self.assertEqual(select_edge(edges), select_edge(edges[::-1]))
        self.assertEqual(select_edge(edges)[0], (3, 8))
        self.assertEqual(select_edge(edges, "W")[0], (8, 3))
        self.assertEqual(observation("Incident on S HARWOOD ST near HICKORY ST")[1], None)
        self.assertEqual(observation("Accident on I-30 Westbound at Hotel St")[1], "W")

    def test_methods(self, **kw):
        data = toy()
        original = copy.deepcopy(data)
        a = paired_run(data, 42, **kw)
        b = paired_run(data, 42, reversed(METHODS), **kw)
        self.assertEqual(data, original)
        self.assertEqual(len({r[1]["input_sha256"] for r in a.values()}), 1)
        for method in METHODS:
            rows, metrics = a[method]
            self.assertEqual(rows, b[method][0])
            self.assertEqual([r["depart_min"] for r in rows], data["seed_schedules_min"]["42"])
            self.assertAlmostEqual(metrics["total_delay_s"], (metrics["mean_travel_s"]-180)*len(rows))
            if method == "oracle":
                continue
            later, _ = simulate(dict(data, simulated_clear_min=200), 42, method, **kw)
            for x, y in zip(rows, later):
                if x["depart_min"] < data["simulated_clear_min"]:
                    for field in ["route", "score", "normal_s", "entry_horizon_min", "same_state_diff"]:
                        self.assertEqual(x[field], y[field], (method, field))

    def test_identical_initial_states(self):
        states = []
        snapshot = Traffic.snapshot

        def inspect(traffic, t, active):
            if not sum(traffic.counts):
                states.append((traffic.load.tolist(), traffic.counts.copy(), t, active))
            return snapshot(traffic, t, active)

        data = toy()
        with patch.object(Traffic, "snapshot", inspect):
            paired_run(data, 42, multiplier=1.25, queue=True)
        first = data["seed_schedules_min"]["42"][0]
        self.assertEqual(states, [([0., 625., 0.], [0, 0], first, True)]*len(METHODS))

    def test_forecast_and_units(self):
        s = Snapshot(0, True, (1200, 2100), (10, None), 1800, (1200, 2100), (0, 0), (0, 0))
        for median, expected in [(1, 0), (100, 1)]:
            self.assertEqual(best(scores("v2", s, Prediction(Forecast(median), 10, 1))), expected)
        self.assertEqual(Traffic(toy(), 1, .35).snapshot(0, True).horizons, (2., None))

    @unittest.skipUnless(CACHE.exists() and PREDICTIONS.exists(), "offline inputs absent")
    def test_reconstruct(self):
        row = pd.read_parquet(PREDICTIONS, filters=[("ID", "=", "A-4841366")]).iloc[0]
        g = ox.convert.to_digraph(ox.project_graph(initialize_us_graph(ox.load_graphml(CACHE))[0]),
                                  weight="base_travel_time")
        pt, _ = ox.projection.project_geometry(Point(row.struct_Start_Lng, row.struct_Start_Lat),
                                                to_crs=g.graph["crs"])
        edges = ox.graph_to_gdfs(nx.MultiDiGraph(g), nodes=False)
        a = scenario(g, edges, pt, row)
        check_geometry(scenario(g, edges.iloc[::-1], pt, row), json.loads(json.dumps(a)))
        self.assertEqual(a["edge"], (81682408, 13048268080))
        a.update(median_min=row.pred_aft_time, scale=.82, q50=row.pred_q50,
                 lo=row.cal_q10, hi=row.cal_q90, simulated_clear_min=row.raw_duration_mins)
        rows, _ = simulate(a, 42, "v2")
        replay = json.loads(json.dumps(a))
        self.assertEqual(rows, simulate(replay, 42, "v2")[0])
        trace = ROOT/"reports/v2/v2-seed42-aimb2cv8/routes.csv"
        if trace.exists():
            with trace.open() as stream:
                chosen = [r for r in csv.DictReader(stream) if r["chosen"] == "True"]
            for old, new in zip(chosen, rows, strict=True):
                self.assertEqual(int(old["route"]), new["route"])
                self.assertAlmostEqual(float(old["realized_s"]), new["travel_s"])

class QueueTests(unittest.TestCase):
    def test_no_extra_bpr_charge(self):
        data = toy()
        data["seed_schedules_min"]["42"] = [0.]
        rows, _ = simulate(data, 42, "static", queue=True, retained=.25)
        # 500 veh/h in and 250 out over two minutes, then two minutes of waiting.
        self.assertAlmostEqual(rows[0]["extra_s"], 120.)
        self.assertAlmostEqual(rows[0]["normal_s"], 120+60*(1+.15*.5**4))

    def test_events_and_recovery(self):
        r = Rates(8, 10, .5)
        line = Timeline(r, 10.)
        line.assign(2., 0)
        self.assertEqual(line.observe(5.).backlog, 16)
        self.assertEqual(line.observe(12.).backlog, 27)
        m = line.finish()
        self.assertAlmostEqual(m["queue_clear_veh"], 31)
        self.assertAlmostEqual(m["recovery_min"], 15.5)
        self.assertAlmostEqual(m["queue_in_veh"], m["queue_out_veh"])
        self.assertEqual(m["final_queue_veh"], 0.)
        self.assertEqual(r.wait_s(15, 9., 10.), 120.)
        self.assertEqual(r.wait_s(10, 11., 10.), 60.)

    def test_no_demand_and_no_incident(self):
        self.assertEqual(Timeline(Rates(0, 10, .1), 30).finish()["queue_peak_veh"], 0)
        self.assertEqual(Timeline(Rates(9, 10, .1), 0).finish()["recovery_min"], 0)
        a = simulate(dict(toy(), simulated_clear_min=0), 42, "v2", queue=True)[0]
        b = simulate(toy(), 42, "v2", queue=True, retained=1)[0]
        self.assertEqual([x["travel_s"] for x in a], [x["travel_s"] for x in b])
        self.assertEqual(Rates(8, 10, .5).advance(0, 0, 30, 0), 0)

    def test_conditional_quantiles_and_decisions(self):
        self.assertAlmostEqual(conditional_draws(10, Forecast(10, 1), 1)[0], 30)
        s = Snapshot(0, True, (600, 660), (10, None), 0, (600, 660), (0, 0), (0, 0))
        view = View(Rates(8, 10, .5), 0, (), None)
        for m, expected in [(0.01, 0), (1000, 1)]:
            self.assertEqual(best(queue_costs("v2", s, view, Prediction(Forecast(m), 10, 1), 32)), expected)

    def test_overtaking_and_residual(self):
        r = Rates(0, 1, .5)
        s = Snapshot(0, False, (300,), (5,), 0, (300,), (0,), (0,))
        v = View(r, 0, (), 0)
        self.assertAlmostEqual(hindsight(s, v, 0, [(5, 0), (4.5, 1)], 0)[0], 330)
        r = Rates(8, 10, .5, 10)
        self.assertEqual(r.advance(0, 0, 20, 10), 35)
        self.assertAlmostEqual(Timeline(r, 10).finish()["recovery_min"], 27.5)

    def test_replay_and_nonoracle(self):
        CommonTests().test_methods(queue=True)
        CommonTests().test_methods(queue=True, ramp_min=10.)
