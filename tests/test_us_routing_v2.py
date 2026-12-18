"""Offline integration check when the optional Dallas cache is present."""

import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "data/cache/osm_us_32p7732_m96p7849_2500m.graphml"
PREDICTIONS = ROOT / "reports/reliability/calibrated_test_predictions.parquet"


@unittest.skipUnless(GRAPH.exists() and PREDICTIONS.exists(), "Dallas inputs unavailable")
class DallasTests(unittest.TestCase):
    def test_cached_scenario_and_counterfactual_clearance(self):
        # Match the standalone runner's source directory for legacy imports.
        with patch.object(sys, "path", [str(ROOT / "src"), *sys.path]):
            import run_us_routing_v2 as runner

        model = runner.model
        point, forecast, clear = runner.load_case("A-4841366")
        graph, paths, edge, distance = runner.build_scenario(point)
        self.assertLess(distance, 10)
        self.assertIn("Harwood", graph.edges[edge]["name"])
        self.assertGreater(len(paths), 1)
        demand = model.departures(42, 100, 120)
        args = graph, paths, edge, forecast, demand
        actual = model.simulate(*args, clear_min=clear)
        later = model.simulate(*args, clear_min=clear + 60)
        self.assertEqual(len(actual), 100)
        self.assertTrue(any(a.realized_s != b.realized_s for a, b in zip(actual, later)
                            if a.depart_min < clear))
        for trip, other in zip(actual, later):
            decision = trip.decision
            self.assertEqual(trip.depart_min, other.depart_min)
            if trip.depart_min < clear:
                self.assertEqual(decision, other.decision)
            else:
                self.assertFalse(any(decision.probabilities))
            self.assertIsNotNone(decision.routes[0].eta_min)
            self.assertTrue(any(r.eta_min is None for r in decision.routes))
            self.assertEqual(decision.costs_s[decision.chosen], min(decision.costs_s))
            chosen = decision.routes[decision.chosen]
            active = chosen.eta_min is not None and trip.depart_min + chosen.eta_min < clear
            expected = chosen.normal_s + (chosen.extra_s if active else 0)
            self.assertTrue(math.isclose(trip.realized_s, expected))
