from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phase3b_prediction import evaluate, known_labels


class Evaluation(unittest.TestCase):
    def test_censored_known_positive_and_exact_boundary(self):
        data = pd.DataFrame(dict(event_observed=[1, 1, 0], duration_time=[5., 10., 15.],
                                 time_lower=[5., 10., 15.]))
        active, y, count = known_labels(data, 5, 5)
        np.testing.assert_array_equal(active, [False, True, True])
        np.testing.assert_array_equal(y, [False, True])
        self.assertEqual(count, 1)
        with self.assertRaises(ValueError):
            known_labels(data, 5, 10)

    def test_weighted_calibration_and_probability_one(self):
        bins = []
        row = evaluate([0., .1, .11, 1.], [0, 0, 1, 1], bins)
        self.assertEqual([r["n"] for r in bins], [1, 2, 1])
        self.assertEqual([r["bin_left"] for r in bins], [0., .1, .9])
        self.assertAlmostEqual(row["ece"], .5*(.5-.105))
        self.assertAlmostEqual(row["brier"], (.1**2+.89**2)/4)
