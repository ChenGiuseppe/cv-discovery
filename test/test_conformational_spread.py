import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from cvdiscovery.rate.conformational_spread import (
    align_frames, analyze, structural_features, weighted_stats,
)


class ConformationalSpreadTests(unittest.TestCase):
    def test_weighted_population_moments_and_zero_weights(self):
        mean, variance, ess = weighted_stats([[0, 2], [2, 4], [100, 100]], [1, 3, 0])
        np.testing.assert_allclose(mean, [1.5, 3.5])
        np.testing.assert_allclose(variance, [.75, .75])
        self.assertAlmostEqual(ess, 1.6)
        with self.assertRaises(ValueError):
            weighted_stats([[0], [1]], [1, -1])

    def test_frame_join_uses_ids_and_rejects_missing_or_duplicate_ids(self):
        trajectory = pd.DataFrame({"id": [20, 40, 60]})
        values = pd.DataFrame({"frame_index": [60, 20]})
        np.testing.assert_array_equal(align_frames(trajectory, values, "id"), [2, 0])
        np.testing.assert_array_equal(align_frames(trajectory, pd.DataFrame({"frame_index": [2, 0]})), [2, 0])
        for ids in [[20, 20], [999]]:
            with self.assertRaises(ValueError):
                align_frames(trajectory, pd.DataFrame({"frame_index": ids}), "id")

    def test_periodic_embedding_respects_wraparound(self):
        frame = pd.DataFrame({"angle": [-179, 179]})
        x, names, owners = structural_features(frame, ["angle"], {"angle": 360})
        self.assertLess(np.linalg.norm(x[0] - x[1]), .04)
        self.assertEqual(names, ["angle::sin", "angle::cos"])
        self.assertEqual(owners, ["angle", "angle"])

    def test_batch_interval_statistics_alignment_scaling_and_endpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            pd.DataFrame({"id": [10, 20, 30, 40, 50], "distance": [0, 1, 2, 3, 4],
                          "constant": [1] * 5}).to_csv(base / "features.csv", index=False)
            values = pd.DataFrame({"frame_index": [50, 10, 40, 20, 30],
                                   "q_full": [1, 0, .75, .25, .5],
                                   "q_projected": [.5] * 5, "weight": [1, 1, 1, 1, 1]})
            values.to_csv(base / "values.csv", index=False)
            config = {"output_dir": "results", "plots": False, "bins": 2,
                      "logit_range": [-2, 2], "windows": [[.49, .51]],
                      "min_effective_samples": 4,
                      "systems": [{"name": "system", "trajectory": "features.csv",
                                   "trajectory_frame_column": "id", "features": ["distance", "constant"],
                                   "columns": {"weight_column": "weight"},
                                   "records": [{"label": "CV", "path": "values.csv", "features": ["distance"]}]}]}
            result = analyze(config, base)
            full = result[(result.metric == "full") & (result.selection == "q_full")]
            qbins = full[(full.interval_kind == "bin") & (full.coordinate == "q")]
            self.assertEqual(qbins.n_selected.sum(), 5)
            self.assertEqual(qbins.n_selected.tolist(), [2, 3])
            zbins = full[(full.interval_kind == "bin") & (full.coordinate == "logit")]
            self.assertEqual(zbins.n_selected.sum(), 3)
            projected_window = result[(result.metric == "full") & (result.selection == "q_projected") & (result.interval_kind == "window")].iloc[0]
            self.assertAlmostEqual(projected_window.relative_variance, 1)
            self.assertAlmostEqual(projected_window.rms_spread, 1)
            self.assertEqual(projected_window.n_dimensions, 1)
            self.assertTrue(projected_window.supported)
            self.assertFalse(qbins.supported.any())
            diagnostics = pd.read_csv(base / "results/system/diagnostics.csv")
            self.assertEqual(diagnostics.iloc[0].n_endpoints, 2)
            self.assertAlmostEqual(diagnostics.iloc[0].weight_fraction_outside_logit_range, .4)
            # A change of linear feature units must not alter standardized spread.
            features = pd.read_csv(base / "features.csv")
            features["distance"] *= 1000
            features.to_csv(base / "features.csv", index=False)
            rerun = analyze(config, base)
            np.testing.assert_allclose(result.rms_spread, rerun.rms_spread, equal_nan=True)
            # Infinite endpoint logits stay excluded even if inverse-logit
            # bounds round numerically to 0 and 1.
            config["logit_range"] = [-1000, 1000]
            extreme = analyze(config, base)
            bins = extreme[(extreme.metric == "full") & (extreme.selection == "q_full") & (extreme.coordinate == "logit")]
            self.assertEqual(bins.n_selected.sum(), 3)
            diagnostics = pd.read_csv(base / "results/system/diagnostics.csv")
            self.assertAlmostEqual(diagnostics.iloc[0].weight_fraction_outside_logit_range, .4)


if __name__ == "__main__":
    unittest.main()
