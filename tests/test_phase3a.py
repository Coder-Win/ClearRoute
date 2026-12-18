import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from day2_verify import check_geometry, check_assignments
from day2_queue import conditional_draws
from routing_v2 import Forecast
from phase3a_data import probability, reliability
from phase3a_routes import summary


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.saved = dict(edge=[10000000000, 2], paths=[[1, 2]], origin=1,
                          snap_m=95., ties_uv_m=[[10000000000, 2, 95.]],
                          seed_schedules_min={"42":[.5]}, initial=[[1, 2, 90., 5., 3.]])

    def test_distance_only_absolute(self):
        for delta in (1e-10, -1e-10, 9.99e-9, 1.01e-8, 2e-8):
            for key in ("snap_m", "ties_uv_m"):
                other=copy.deepcopy(self.saved)
                if key=="snap_m":
                    other[key]+=delta
                else:
                    other[key][0][2]+=delta
                if abs(delta)<=1e-8:
                    check_geometry(other,self.saved)
                else:
                    with self.assertRaises(AssertionError):
                        check_geometry(other,self.saved)

    def test_preserve_discrete_and_nongeometric_fields(self):
        for change in [dict(edge=[10000000001,2]), dict(paths=[[1,3]]),dict(origin=2),
                       dict(ties_uv_m=[[10000000001,2,95.]]),dict(ties_uv_m=[]),
                       dict(seed_schedules_min={"42":[.5+1e-10]}),dict(initial=[[1,2,90.+1e-10,5.,3.]])]:
            with self.assertRaises((AssertionError,ValueError)):
                check_geometry(dict(self.saved,**change),self.saved)

    def test_assignments_exact(self):
        check_assignments([0, 1], [0, 1])
        with self.assertRaises(AssertionError):
            check_assignments([0, 1+1e-10], [0, 1])

    def test_conditional_floor(self):
        t, sigma = 72, .82
        u = (np.arange(32)+.5)/32
        limit = t/(1-u)**sigma
        np.testing.assert_allclose(conditional_draws(t, Forecast(1e-12,sigma),32),limit)
        self.assertTrue(np.all(conditional_draws(t, Forecast(50,sigma),32)>limit))

    def test_direct_counts_and_signs(self):
        counts=summary(np.array([0,1,2,2]),np.array([0,2,1,1]),np.array([0,3,-2,0]))
        self.assertEqual([counts[k] for k in ("changes","beneficial","harmful","neutral","saved_s")],
                         [3,1,1,1,1])

    def test_conditional_and_reliability(self):
        self.assertAlmostEqual(probability(np.log(10.),1.,10,10),2/3)
        bins=reliability(np.array([0,1,1]),np.array([0.,.95,1.]))
        self.assertEqual([b[:2] for b in bins],[(0,1),(9,2)])
        self.assertAlmostEqual(sum(n*abs(p-y) for _,n,p,y in bins)/3, .05/3)
