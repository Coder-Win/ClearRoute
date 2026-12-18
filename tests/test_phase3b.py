import copy
from functools import partial
from math import inf
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from day2_queue import Rates, View, projected_costs, queue_costs
from day2_sim import Prediction, Snapshot, paired_run, simulate
from phase3b_survival import AFT, KaplanMeier, forecast_costs, training_rows
from routing_v2 import Forecast, departures


class ProductLimits(unittest.TestCase):
    def setUp(self):
        self.km = KaplanMeier([1, 2, 2, 3, 4], [1, 1, 0, 1, 0])

    def test_hand_calculation_with_ties(self):
        np.testing.assert_allclose(self.km.risk, [5, 4, 2, 1])
        np.testing.assert_allclose(self.km.s, [1, .8, .6, .3, .3])
        self.assertAlmostEqual(self.km.persistence(1, 2), .3 / .8)
        self.assertAlmostEqual(self.km.persistence(2, 1), .5)
        self.assertEqual(self.km.persistence(2, 0), 1.)
        self.assertEqual(self.km.survival(.99), 1.)

    def test_remaining_distribution_and_unresolved_mass(self):
        np.testing.assert_allclose(list(self.km.remaining_atoms(1)),
                                   [(1, .25), (2, .375), (inf, .375)])
        np.testing.assert_allclose(list(self.km.clearance_atoms(1, 2)),
                                   [(2, .25), (inf, .75)])
        censored = KaplanMeier([2, 4], [0, 0])
        self.assertEqual(list(censored.remaining_atoms(1)), [(inf, 1.)])
        self.assertEqual(censored.survival(4), 1.)
        with self.assertRaises(ValueError):
            censored.persistence(0, 1e100)

    def test_support_and_invalid_inputs(self):
        complete = KaplanMeier([1, 2], [1, 1])
        self.assertEqual(complete.persistence(1, 1e200), 0)
        for age, h in [(2, 0), (0, -1), (-1, 0), (0, np.nan)]:
            with self.assertRaises(ValueError):
                complete.persistence(age, h)
        with self.assertRaises(ValueError):
            list(self.km.remaining_atoms(4))
        for x, y in [([], []), ([1], [2]), ([0], [1]), ([np.inf], [0]), ([1, 2], [1])]:
            with self.assertRaises(ValueError):
                KaplanMeier(x, y)

    def test_monotone_and_normalized(self):
        km = KaplanMeier(np.arange(1, 10001), np.arange(10000) % 3 != 0)
        self.assertTrue((np.diff(km.s) <= 0).all())
        for age in [0, 888, 9998.5]:
            self.assertAlmostEqual(sum(w for _, w in km.remaining_atoms(age)), 1., places=12)

    def test_training_only_and_maturation(self):
        cutoff = pd.Timestamp("2021-07-17 15:14")
        frame = pd.DataFrame(dict(ID=list("abcdefg"), split=["train"]*5+["test","val"],
            Start_Time=cutoff-pd.to_timedelta([600000, 30, 20, 5, 0, 100, 100], unit="m"),
            duration=[1440, 30, 10, 80, 10, 99, 3], censor_flag=[1, 0, 0, 0, 0, 0, 0]))
        out = training_rows(frame, cutoff)
        self.assertEqual(out.ID.tolist(), list("abcd"))
        self.assertEqual(out.event.tolist(), [False, False, True, False])
        self.assertEqual(out.follow_min.tolist(), [1440, 30, 10, 5])
        self.assertEqual(out.recent.tolist(), [False, True, True, True])
        frame.loc[[1, 3, 5, 6], ["duration", "censor_flag"]] = [1440, 1]
        pd.testing.assert_frame_equal(training_rows(frame, cutoff), out)


class EmpiricalQueue(unittest.TestCase):
    def setUp(self):
        self.s = Snapshot(1, True, (100, 160), (2, None), 0, (100, 160), (0, 0), (0, 0))
        self.v = View(Rates(6, 10, .35), 4, (1.2, 2.9), None)
        self.km = KaplanMeier([1, 2, 3, 4, 8, 15], [1, 1, 0, 1, 1, 0])

    def test_full_fifo_expectation_and_recovery(self):
        expected = sum(w * projected_costs(self.s, self.v, (d,))[0]
                       for d, w in self.km.clearance_atoms(1))
        result = forecast_costs(self.s, self.v, self.km)
        self.assertAlmostEqual(result[0], expected)
        self.assertEqual(result[1], 160)
        # Identical persistence through entry, different recovery while waiting.
        early, late = [KaplanMeier([d], [1]) for d in (3.1, 10)]
        self.assertEqual(early.persistence(1, 2), late.persistence(1, 2))
        self.assertLess(forecast_costs(self.s, self.v, early)[0],
                        forecast_costs(self.s, self.v, late)[0])
        cleared = Snapshot(1, False, (100, 160), (2, None), 0, (), (), ())
        observed = View(self.v.rates, 30, (), .5)
        self.assertEqual(forecast_costs(cleared, observed, self.km),
                         projected_costs(cleared, observed, (.5,)))

    def test_aft_adapter_matches_original(self):
        pred = Prediction(Forecast(5), 8, 1)
        np.testing.assert_allclose(forecast_costs(self.s, self.v, AFT(pred.aft)),
                                   queue_costs("v2", self.s, self.v, pred, 32))
        self.assertAlmostEqual(AFT(pred.aft).survival(5), .5)

    def test_fresh_replay_reproducible_no_future_information(self):
        data = dict(edge=[1, 2], paths=[[0, 1, 2], [0, 2]],
                    initial=[[0, 1, 120, 1000, 0], [1, 2, 60, 1000, 500],
                             [0, 2, 240, 1000, 0]],
                    seed_schedules_min={"42": departures(42, 30, 12)}, simulated_clear_min=8.,
                    median_min=8., q50=10., lo=2., hi=20., scale=.82)
        before = copy.deepcopy(data)
        policies = {"KM-Global": partial(forecast_costs, model=self.km),
                    "KM-Recent": partial(forecast_costs, model=KaplanMeier([20], [0]))}
        methods = ["status", *policies, "oracle", "point", "v2", "dynamic", "ebksp"]
        def run(order):
            return paired_run(data, 42, order, queue_policies=policies, queue=True)
        a, b = run(methods), run(reversed(methods))
        self.assertEqual(data, before)
        self.assertEqual(len({m["input_sha256"] for _, m in a.values()}), 1)
        for method in methods:
            self.assertEqual(a[method][0], b[method][0])
            first = a[method][0][0]
            self.assertAlmostEqual(first["observed_queue_veh"], first["depart_min"] * (500 - 350) / 60)
        for name, policy in policies.items():
            later, _ = simulate(dict(data, simulated_clear_min=100), 42, name,
                                queue=True, queue_policy=policy)
            for r, q in zip(a[name][0], later, strict=True):
                if r["active"]:
                    self.assertEqual((r["route"], r["score"]), (q["route"], q["score"]))


if __name__ == "__main__":
    unittest.main()
