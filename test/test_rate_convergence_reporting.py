import unittest

import numpy as np

from cvdiscovery.rate.curves import _convergence_rows


class RateConvergenceReportingTests(unittest.TestCase):
    def rank(self, derivative):
        left = np.arange(len(derivative), dtype=float)
        record = {
            "source_type": "cluster",
            "cluster_index": 1,
            "label": "candidate",
            "source_path": "candidate.csv",
            "y_col": "C_q",
            "rate_x": left + 0.5,
            "x_left": left,
            "x_right": left + 1.0,
            "signed_derivative": np.asarray(derivative, dtype=float),
            "derivative_std": np.zeros(len(derivative)),
        }
        config = {
            "trend_filter": {
                "reference_mode": "hline",
                "n_std": 2.0,
                "min_sustained_duration": 3.0,
            }
        }
        reference = {
            "value": 1.0,
            "std": 0.05,
            "n_std": 2.0,
            "lower": 0.9,
            "upper": 1.1,
        }
        return _convergence_rows([record], config, reference).iloc[0]

    def test_transient_match_has_no_convergence_time(self):
        row = self.rank([0.5, 1.0, 1.0, 0.5, 0.5])
        self.assertFalse(row.converged)
        self.assertTrue(np.isnan(row.convergence_time))
        self.assertTrue(np.isnan(row.convergence_index))
        self.assertEqual(row.best_match_start, 1.0)
        self.assertEqual(row.best_match_end, 3.0)
        self.assertEqual(row.sustained_match_duration, 2.0)

    def test_qualifying_match_retains_convergence_time(self):
        row = self.rank([0.5, 1.0, 1.0, 1.0, 0.5])
        self.assertTrue(row.converged)
        self.assertEqual(row.convergence_time, 1.0)
        self.assertEqual(row.convergence_index, 1)
        self.assertEqual(row.best_match_start, 1.0)
        self.assertEqual(row.best_match_end, 4.0)

    def test_no_match_has_no_interval_or_convergence_time(self):
        row = self.rank([0.5, 0.5, 0.5, 0.5])
        self.assertFalse(row.converged)
        self.assertTrue(np.isnan(row.convergence_time))
        self.assertTrue(np.isnan(row.best_match_start))
        self.assertTrue(np.isnan(row.best_match_end))


if __name__ == "__main__":
    unittest.main()
