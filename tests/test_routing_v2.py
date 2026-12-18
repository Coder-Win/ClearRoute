import math
import unittest

import networkx as nx

from src.routing_v2 import (
    Forecast, Route, conditional_survival, decide, departures, route_snapshot, simulate,
)


def network():
    graph = nx.DiGraph()
    # Only the affected edge has background flow. Its entry is two minutes away.
    for u, v, seconds, flow in [
        (0, 1, 120, 0), (1, 2, 60, 500), (2, 3, 60, 0),
        (0, 4, 200, 0), (4, 3, 200, 0), (4, 1, 100, 0),
    ]:
        graph.add_edge(u, v, base_travel_time=seconds, max_capacity=1000,
                       ambient_load=flow, current_load=flow)
    return graph


class SimulationTests(unittest.TestCase):
    def test_future_clearance_cannot_change_demand_or_preclearance_decisions(self):
        graph = network()
        args = graph, [[0, 1, 2, 3], [0, 4, 3]], (1, 2), Forecast(30)
        demand = departures(seed=42, count=30, window_min=10)
        early = simulate(*args, demand, clear_min=5)
        late = simulate(*args, departures(seed=42, count=30, window_min=10), clear_min=20)
        self.assertEqual([r.depart_min for r in early], [r.depart_min for r in late])
        before = [(a, b) for a, b in zip(early, late) if a.depart_min < 5]
        self.assertGreater(len(before), 1)
        self.assertEqual([a.decision for a, b in before], [b.decision for a, b in before])
        self.assertTrue(any(a.realized_s < b.realized_s for a, b in before))
        self.assertEqual(graph[1][2]["current_load"], 500)
        self.assertNotEqual(demand, departures(seed=43, count=30, window_min=10))
        self.assertEqual(demand, sorted(demand))

    def test_clearance_at_entry_and_at_departure(self):
        rows = simulate(network(), [[0, 1, 2, 3]], (1, 2), Forecast(10), [0, 2], clear_min=2)
        first, second = rows
        self.assertGreater(first.decision.probabilities[0], 0)
        self.assertEqual(first.realized_s, first.decision.routes[0].normal_s)
        self.assertEqual(second.decision.probabilities, (0.0,))
        self.assertGreater(second.decision.routes[0].eta_min, 2)


class PolicyTests(unittest.TestCase):
    def test_conditional_survival(self):
        forecast = Forecast(10, scale=1)
        # S(20) / S(10) = (1/3) / (1/2)
        self.assertAlmostEqual(conditional_survival(10, 10, forecast, True), 2 / 3)
        self.assertEqual(conditional_survival(0, 10, forecast, True), 0.5)
        self.assertEqual(conditional_survival(10, 0, forecast, True), 1)
        self.assertEqual(conditional_survival(10, 0, forecast, False), 0)
        self.assertEqual(conditional_survival(10, 10, forecast, False), 0)

    def test_extreme_tails(self):
        # A tiny positive horizon can round the direct ratio above one.
        self.assertLessEqual(conditional_survival(1.0295877651556014, 1.1513420504926852e-16,
                                                 Forecast(1), True), 1)
        forecast = Forecast(1e-30, scale=0.01)
        p = conditional_survival(1e50, 1e50, forecast, True)
        self.assertAlmostEqual(p / (2 ** -100), 1)
        for horizon in (0, 1e-30, 1, 1e300):
            p = conditional_survival(1e8, horizon, forecast, True)
            self.assertTrue(math.isfinite(p) and 0 <= p <= 1)

    def test_reject_invalid_inputs(self):
        for value in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                Forecast(value)
            with self.assertRaises(ValueError):
                Forecast(10, scale=value)
        with self.assertRaises(ValueError):
            conditional_survival(0, -1, Forecast(10), True)

    def test_route_specific_entry_and_increment_only(self):
        graph = network()
        short = route_snapshot(graph, [0, 1, 2, 3], (1, 2))
        long = route_snapshot(graph, [0, 4, 1, 2, 3], (1, 2))
        bypass = route_snapshot(graph, [0, 4, 3], (1, 2))
        self.assertEqual((short.eta_min, long.eta_min, bypass.eta_min), (2, 5, None))
        self.assertEqual(route_snapshot(graph, [1, 2, 3], (1, 2)).eta_min, 0)
        self.assertEqual(bypass.extra_s, 0)
        self.assertAlmostEqual(short.normal_s, 240 + 60 * 0.15 * 0.5**4)
        self.assertAlmostEqual(short.extra_s, 60 * 0.15 * ((500 / 350)**4 - 0.5**4))
        decision = decide((short, long, bypass), 10, Forecast(10), True)
        self.assertGreater(decision.probabilities[0], decision.probabilities[1])
        self.assertEqual(decision.probabilities[2], 0)
        self.assertEqual(decision.costs_s[2], 400)
        self.assertEqual(decide((short, bypass), 10, Forecast(10), False).costs_s[0],
                         short.normal_s)

    def test_expected_seconds_and_no_probability_threshold(self):
        # At t=0 with scale=1, S(h) = median / (median + h).
        bypass = Route(35 * 60, None, 0)
        stay = decide((Route(1200, 1, 600), bypass), 0, Forecast(9, 1), True)
        self.assertAlmostEqual(stay.probabilities[0], 0.9)
        self.assertAlmostEqual(stay.costs_s[0], 29 * 60)
        self.assertEqual(stay.chosen, 0)
        divert = decide((Route(1200, 7, 3600), bypass), 0, Forecast(3, 1), True)
        self.assertAlmostEqual(divert.probabilities[0], 0.3)
        self.assertAlmostEqual(divert.costs_s[0], 38 * 60)
        self.assertEqual(divert.chosen, 1)
        self.assertEqual(decide((bypass, bypass), 0, Forecast(1), True).chosen, 0)


if __name__ == "__main__":
    unittest.main()
