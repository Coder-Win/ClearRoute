"""Regression checks for the supplied screen and its root-free timing counterpart."""
from dataclasses import replace
from math import inf
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"src"))
from validation import check, benchmark
from day2_queue import Rates, View, Timeline, projected_costs
from day2_sim import Snapshot, Prediction, best
from phase3b_survival import Forecast, KaplanMeier


def snapshot(detour, approach=0., age=5.):
    return Snapshot(age, True, (100., 100.+detour, 100.+detour),
                    (approach, None, None), 0., (), (), ())


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        self.view = View(Rates(0., 10., .5), 10., (), None)
        self.pred = Prediction(Forecast(9.), 8., .2)
        self.methods = {"status": None, "v2": None,
                        "KM-Global": KaplanMeier([5, 6, 20], [1, 1, 0]),
                        "KM-Recent": KaplanMeier([6, 12, 20], [1, 1, 1])}

    def test_ties_and_bounds(self):
        # Service of ten queued vehicles takes 60 s after clearance or 120 s during disruption.
        for detour, category, route in [(120., "stay", 0), (121., "stay", 0),
                                        (60., "sensitive", None), (59., "divert", 1),
                                        (-1., "divert", 1)]:
            s = snapshot(detour)
            label, i, cutoff = check.screen(s, self.view)
            self.assertEqual((label,i), (category,route))
            self.assertEqual(benchmark.bounds(s,self.view), i)
            if detour == 60.:
                self.assertAlmostEqual(cutoff, 0., places=8)
        self.assertEqual(best([10., 10., 10.]), 0)
        self.assertEqual(best([20., 10., 10.]), 1)

    def test_break_even_during_fifo_service(self):
        # For 0 <= x <= 2, waiting is 60 + 30*x seconds when clearance follows in x minutes.
        s = snapshot(90.)
        label, i, limit = check.screen(s, self.view)
        self.assertEqual((label, i), ("sensitive", None))
        self.assertAlmostEqual(limit, 1., places=8)
        for delay, choice in [(limit,0), (1.,0), (limit+1e-6,1)]:
            self.assertEqual(best(projected_costs(s, self.view, (s.t+delay,))), choice)

    def test_residual_queue_and_equal_pending_entry(self):
        clock = Timeline(Rates(8.,10.,.5), 5.)
        clock.assign(6., 0)
        view = clock.observe(5.)
        self.assertEqual((view.backlog, view.observed_clear, view.pending), (15.,5.,(6.,)))
        s = replace(snapshot(80.,1.), active=False)
        # At entry 13 background vehicles remain, plus the earlier assignment.
        self.assertEqual(projected_costs(s,view,(5.,))[0],184.)
        self.assertEqual(check.screen(s,view), ("cleared",1,None))
        self.assertEqual(benchmark.bounds(s,view),1)
        self.assertEqual(check.screen(replace(snapshot(84.,1.),active=False),view)[1],0)
        self.assertEqual(check.screen(snapshot(80.,1.),replace(view,observed_clear=None))[0],
                         "divert")

    def test_monotone_wait_and_screened_equivalence(self):
        for background in (0.,5.,8.):
            for q in (0.,3.,30.):
                view = View(Rates(background,10.,.5),q,(5.2,6.,6.,7.,9.),None)
                for detour in (0.,30.,120.,300.,800.):
                    s = snapshot(detour,2.)
                    values = [projected_costs(s,view,(s.t+x,))[0]
                              for x in (0.,.1,.2,.9,1.,1.5,2.,2.5,4.,8.,inf)]
                    self.assertTrue(all(a<=b+1e-9 for a,b in zip(values,values[1:])))
                    self.assertEqual(benchmark.bounds(s,view),check.screen(s,view)[1])
                    for m, model in self.methods.items():
                        args = (s,view,m,self.pred,model,32)
                        self.assertEqual(benchmark.screened(*args),benchmark.ordinary(*args))

    def test_no_unnecessary_forecast_or_bisection(self):
        with patch.object(benchmark, "ordinary", side_effect=AssertionError("unexpected forecast")):
            for d in (20., 150.):
                benchmark.screened(snapshot(d),self.view,"v2",self.pred,None,32)
        with patch.object(benchmark, "projected_costs", wraps=projected_costs) as proj:
            self.assertIsNone(benchmark.bounds(snapshot(90.),self.view))
            self.assertEqual(proj.call_count,2)

    def test_only_one_exposed_original_supported(self):
        for horizons in ((0., 1., None), (None, 0., None)):
            for fn in (benchmark.bounds, check.screen):
                with self.assertRaises(AssertionError):
                    fn(replace(snapshot(90.), horizons=horizons),self.view)

    def test_invariance_to_future_clearance(self):
        def history(clear):
            timeline = Timeline(Rates(8.,10.,.5), clear)
            timeline.assign(5.5,0)
            result = []
            for age in (1., 3., 5.):
                view = timeline.observe(age)
                self.assertIsNone(view.observed_clear)
                s = snapshot(75.,1.,age)
                result.append((view, check.screen(s,view), [
                    benchmark.screened(s,view,m,self.pred,model,32)
                    for m, model in self.methods.items()]))
            return result
        self.assertEqual(history(5.1), history(500.))


if __name__ == "__main__":
    unittest.main()
