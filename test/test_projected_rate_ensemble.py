from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from unittest.mock import patch

from cvdiscovery.rate.projected import (
    _calc_full_committor_details,
    _ensemble_statistics,
    _plot_separatrix_q_full_histogram,
    project_committor_knn,
)


class ProjectedRateEnsembleTests(unittest.TestCase):
    def test_ensemble_statistics_use_mean_and_population_std(self):
        mean, std = _ensemble_statistics(
            np.array([[0.0, 0.4, 0.8], [0.2, 0.6, 1.0]])
        )
        np.testing.assert_allclose(mean, [0.1, 0.5, 0.9])
        np.testing.assert_allclose(std, [0.1, 0.1, 0.1])

    def test_full_committor_loads_models_sequentially_and_projects_the_mean(self):
        class FakeModel:
            def __init__(self, values):
                self.values = torch.tensor(values, dtype=torch.float32).reshape(-1, 1)

            def to(self, device):
                return self

            def eval(self):
                return self

            def __call__(self, positions):
                return self.values

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_paths = [Path(tmp_dir) / "model_0.pt", Path(tmp_dir) / "model_1.pt"]
            for path in model_paths:
                path.touch()
            models = [FakeModel([0.0, 0.4, 0.8]), FakeModel([0.2, 0.6, 1.0])]
            traj = pd.DataFrame({"x": [1.0, 2.0, 3.0], "label": [0, -1, 1]})

            with patch("cvdiscovery.rate.projected.load_data", return_value=(
                np.array([[0.0], [1.0], [2.0]]),
                np.array([0, -1, 1]),
                np.ones(3),
            )), patch("cvdiscovery.rate.projected.get_device", return_value="cpu"), patch(
                "cvdiscovery.rate.projected.torch.jit.load", side_effect=models
            ) as load_model:
                result = _calc_full_committor_details(
                    {
                        "model_ensemble": {
                            "enabled": True,
                            "model_fns": [str(path) for path in model_paths],
                        }
                    },
                    traj,
                    ["x"],
                    1,
                    -1,
                )

            np.testing.assert_allclose(result.q_full_mean, [0.1, 0.5, 0.9])
            np.testing.assert_allclose(result.q_full, result.q_full_mean)
            np.testing.assert_allclose(result.q_full_std, [0.1, 0.1, 0.1])
            self.assertEqual(load_model.call_count, 2)

            projected, _ = project_committor_knn(
                np.array([[0.0], [1.0], [10.0]]),
                result.q_full_mean,
                np.ones(3),
                {
                    "n_neighbors": 1,
                    "kernel": "uniform",
                    "exclude_self": True,
                    "standardize": False,
                    "clip": None,
                },
            )
            np.testing.assert_allclose(projected, [0.5, 0.1, 0.5])

    def test_separatrix_outputs_use_mean_and_selected_uncertainty(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            q_projected = np.array([0.2, 0.45, 0.50, 0.55, 0.8])
            q_full_mean = np.array([0.1, 0.3, 0.45, 0.7, 0.9])
            q_full_std = np.array([0.01, 0.02, 0.03, 0.04, 0.05])

            _plot_separatrix_q_full_histogram(
                str(out_dir),
                "ensemble_committor",
                q_full_mean,
                q_projected,
                {"separatrix_level": 0.5, "separatrix_dq": 0.1, "separatrix_hist_bins": 10},
                q_full_std=q_full_std,
                frame_index=np.arange(5),
            )

            histogram = pd.read_csv(
                out_dir / "ensemble_committor_separatrix_q_full_histogram.csv"
            )
            self.assertEqual(int(histogram.loc[0, "n_selected"]), 3)
            self.assertEqual(int(histogram["count"].sum()), 3)

            summary = pd.read_csv(
                out_dir / "ensemble_committor_separatrix_ensemble_summary.csv"
            ).iloc[0]
            self.assertAlmostEqual(summary["mean_q_full"], np.mean([0.3, 0.45, 0.7]))
            self.assertAlmostEqual(summary["mean_q_full_ensemble_std"], np.mean([0.02, 0.03, 0.04]))
            self.assertAlmostEqual(summary["max_q_full_ensemble_std"], 0.04)

            selected = pd.read_csv(
                out_dir / "ensemble_committor_separatrix_ensemble_values.csv"
            )
            self.assertEqual(selected["frame_index"].tolist(), [1, 2, 3])
            np.testing.assert_allclose(selected["q_full_mean"], [0.3, 0.45, 0.7])
            np.testing.assert_allclose(selected["q_full_std"], [0.02, 0.03, 0.04])


if __name__ == "__main__":
    unittest.main()
