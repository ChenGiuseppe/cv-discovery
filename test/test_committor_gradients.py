from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from cvdiscovery.rate.committor_gradients import _main_summary, _plot_main, analyze, evaluate_gradients


class SigmoidLinear(torch.nn.Module):
    def __init__(self, coefficients):
        super().__init__()
        self.coefficients = torch.nn.Parameter(torch.tensor(coefficients, dtype=torch.float64))

    def forward(self, x):
        return torch.sigmoid(self.forward_id(x))

    @torch.jit.export
    def forward_id(self, x):
        return x @ self.coefficients


class ProbabilityOnly(torch.nn.Module):
    def forward(self, x):
        return torch.sigmoid(x[:, 0])


class WrongLogits(SigmoidLinear):
    def forward(self, x):
        return torch.sigmoid(self.forward_id(x) + 2)


class CommittorGradientTests(unittest.TestCase):
    def test_main_figure_coordinates_errors_symmetric_limits_and_separatrices(self):
        config = {"bins": 2, "min_effective_samples": 1, "logit_range": [-1, 1]}
        z = np.array([-9., -2., 1., 4.])
        q = 1 / (1 + np.exp(-z))
        weights = np.array([1., 3., 1., 1.])
        summary, radius = _main_summary(q, z, np.array([1., 3., 4., 6.]),
                                        np.array([10., 30., 40., 60.]), weights, config)
        self.assertEqual(radius, 9)
        self.assertEqual(summary.groupby("coordinate").n_selected.sum().to_dict(), {"logit": 4, "q": 4})
        self.assertAlmostEqual(summary[summary.coordinate == "q"].iloc[0]["mean"], 2.5)
        self.assertAlmostEqual(summary[summary.coordinate == "q"].iloc[0]["std"], np.sqrt(.75))
        with tempfile.TemporaryDirectory() as directory:
            with patch("cvdiscovery.rate.committor_gradients.save_figure") as save:
                _plot_main(summary, radius, .4, config, Path(directory))
            fig = save.call_args.args[0]
            self.assertEqual(len(fig.axes), 2)
            np.testing.assert_allclose(fig.axes[0].get_xlim(), [0, 1])
            np.testing.assert_allclose(fig.axes[1].get_xlim(), [-9, 9])
            for ax, expected in zip(fig.axes, [.4, np.log(.4 / .6)]):
                line = next(line for line in ax.lines if line.get_label() == "Separatrix")
                np.testing.assert_allclose(line.get_xdata(), [expected, expected])
                self.assertEqual(len(ax.containers), 0)
                self.assertEqual(len(ax.collections), 1)
                self.assertAlmostEqual(ax.collections[0].get_alpha(), .2)
                self.assertNotIn("_w", ax.get_ylabel())
            self.assertIn("logit", fig.axes[1].get_xlabel())
            self.assertEqual(save.call_args.args[1].name, "committor_gradient_magnitudes.pdf")

    def test_main_figure_in_deterministic_plot_modes(self):
        z = np.array([-9., -2., 1., 4.])
        q = 1 / (1 + np.exp(-z))
        for mode in ("publication", "presentation"):
            config = {"bins": 2, "min_effective_samples": 1, "logit_range": [-1, 1],
                      "plot": {"plot_style": {"mode": mode}}}
            summary, radius = _main_summary(q, z, np.array([1., 3., 4., 6.]),
                                            np.array([10., 30., 40., 60.]), np.array([1., 3., 1., 1.]), config)
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                with patch("cvdiscovery.rate.committor_gradients.save_figure") as save:
                    _plot_main(summary, radius, .4, config, Path(directory))
                fig = save.call_args.args[0]
                self.assertEqual(len(fig.axes), 2)
                np.testing.assert_allclose(fig.axes[1].get_xlim(), [-9, 9])
                self.assertIsNotNone(fig.axes[1].get_legend())

    def test_linear_sigmoid_derivatives_and_saturation(self):
        model = SigmoidLinear([2., -3.]).eval()
        x = np.array([[0., 0.], [50., 0.], [-50., 0.]])
        q, z, dq, dz, method = evaluate_gradients([model], x)
        np.testing.assert_allclose(z, [0, 100, -100])
        np.testing.assert_allclose(dz, np.tile([2., -3.], (3, 1)))
        np.testing.assert_allclose(dq[0], [.5, -.75])
        self.assertGreater(np.linalg.norm(dq[1]), 0)
        self.assertTrue(np.isfinite(dz).all())
        self.assertEqual(q[1], 1.)
        self.assertEqual(method, "stable_logits")

    def test_ensemble_gradient_is_of_mean_probability_not_mean_logits(self):
        models = [SigmoidLinear([2.]), SigmoidLinear([-1.])]
        x = np.array([[.7], [-.2]])
        q, z, dq, dz, _ = evaluate_gradients(models, x)
        member_q = 1 / (1 + np.exp(-x * np.array([[2., -1.]])))
        expected_q = member_q.mean(axis=1)
        expected_dq = (member_q * (1 - member_q) * [2., -1.]).mean(axis=1)
        np.testing.assert_allclose(q, expected_q)
        np.testing.assert_allclose(dq[:, 0], expected_dq)
        np.testing.assert_allclose(dz[:, 0], expected_dq / (q * (1 - q)))
        self.assertFalse(np.allclose(z, x[:, 0] * .5))
        h = 1e-5
        plus = evaluate_gradients(models, x + h)[0]
        minus = evaluate_gradients(models, x - h)[0]
        np.testing.assert_allclose(dq[:, 0], (plus - minus) / (2 * h), rtol=1e-8)

    def test_opposing_member_gradients_cancel_before_norm(self):
        q, z, dq, dz, _ = evaluate_gradients([SigmoidLinear([1.]), SigmoidLinear([-1.])], [[0.], [2.]])
        np.testing.assert_allclose(q, .5)
        np.testing.assert_allclose(dq, 0, atol=1e-15)
        np.testing.assert_allclose(dz, 0, atol=1e-15)

    def test_models_returning_logits_and_probability_only_agree_interior(self):
        logit_model = torch.nn.Linear(1, 1, bias=False).double()
        with torch.no_grad():
            logit_model.weight.fill_(2.)
        x = np.array([[.2], [-.7]])
        stable = evaluate_gradients([logit_model], x, model_output="logit")
        fallback = evaluate_gradients([SigmoidLinear([2.])], x, logit_method="none")
        for a, b in zip(stable[:4], fallback[:4]):
            np.testing.assert_allclose(a, b)

    def test_probability_fallback_excludes_endpoints_without_clipping(self):
        q, z, dq, dz, method = evaluate_gradients([ProbabilityOnly()], [[0.], [100.]])
        self.assertEqual(method, "probability_chain_rule")
        self.assertAlmostEqual(dq[0, 0], .25)
        self.assertAlmostEqual(dz[0, 0], 1.)
        self.assertEqual(q[1], 1.)
        self.assertTrue(np.isnan(z[1]))
        self.assertTrue(np.isnan(dz[1]).all())
        with self.assertRaises(ValueError):
            evaluate_gradients([WrongLogits([1.])], [[0.]])

    def test_batch_scaling_frame_alignment_weighted_moments_and_saved_q_check(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = SigmoidLinear([2., 0.]).eval()
            torch.jit.script(model).save(str(base / "model.pt"))
            x = np.array([[-2., 0.], [0., 1.], [2., 2.]])
            q = 1 / (1 + np.exp(-2 * x[:, 0]))
            pd.DataFrame({"id": [10, 20, 30], "a": x[:, 0], "b": x[:, 1]}).to_csv(base / "trajectory.csv", index=False)
            values = pd.DataFrame({"frame_index": [30, 10, 20], "q_full": q[[2, 0, 1]], "weight": [3., 1., 2.]})
            values.to_csv(base / "values.csv", index=False)
            config = {"output_dir": "results", "batch_size": 1, "plots": False,
                      "save_frame_values": True, "bins": 2, "windows": [[0, 1]],
                      "min_effective_samples": 2,
                      "systems": [{"name": "test", "trajectory": "trajectory.csv",
                                   "trajectory_frame_column": "id", "features": ["a", "b"],
                                   "model_fn": "model.pt", "columns": {"weight_column": "weight"},
                                   "records": [{"label": "full", "path": "values.csv", "features": ["a"]}]}]}
            result = analyze(config, base)
            row = result[(result.interval_kind == "window") & (result.metric == "full")].iloc[0]
            weights = np.array([1., 2., 3.])
            mean = np.average(x[:, 0], weights=weights)
            scale = np.sqrt(np.average((x[:, 0] - mean)**2, weights=weights))
            expected = np.average(2 * q * (1 - q) * scale, weights=weights)
            self.assertAlmostEqual(row.q_gradient_mean, expected)
            self.assertAlmostEqual(row.logit_gradient_mean, 2 * scale)
            self.assertAlmostEqual(row.q_gradient_effective_sample_size, 36 / 14)
            self.assertEqual(set(result.metric), {"full", "cv_subset"})
            per_frame = pd.read_csv(base / "results/test/gradient_frame_values.csv")
            self.assertEqual(per_frame.frame_index.tolist(), [10, 20, 30])
            config["batch_size"] = 3
            rerun = analyze(config, base)
            np.testing.assert_allclose(result.q_gradient_mean, rerun.q_gradient_mean, equal_nan=True)
            values.loc[0, "q_full"] = .5
            values.to_csv(base / "values.csv", index=False)
            with self.assertRaisesRegex(ValueError, "disagree"):
                analyze(config, base)

    def test_trajectory_only_analysis_uses_original_ids_weights_and_slicing(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            torch.jit.script(SigmoidLinear([2.]).eval()).save(str(base / "model.pt"))
            trajectory = pd.DataFrame({"id": [10, 20, 30, 40], "a": [0., 1., 2., 3.], "weight": [1., 2., 3., 4.]})
            trajectory.to_csv(base / "trajectory.csv", index=False)
            config = {"output_dir": "results", "plots": False, "save_frame_values": True,
                      "windows": [[0, 1]], "bins": 2, "min_effective_samples": 1,
                      "systems": [{"name": "test", "trajectory": "trajectory.csv", "features": ["a"],
                                   "trajectory_frame_column": "id", "model_fn": "model.pt",
                                   "scaling": "raw", "stride": 2, "n_frames": -1}]}
            result = analyze(config, base)
            row = result[result.interval_kind == "window"].iloc[0]
            q_at_two = 1 / (1 + np.exp(-4))
            self.assertAlmostEqual(row.q_gradient_mean, (.5 + 3 * 2 * q_at_two * (1 - q_at_two)) / 4)
            self.assertAlmostEqual(row.logit_gradient_mean, 2.)
            self.assertAlmostEqual(row.q_gradient_effective_sample_size, 1.6)
            self.assertTrue(row.q_gradient_supported)
            frames = pd.read_csv(base / "results/test/gradient_frame_values.csv")
            self.assertEqual(frames.frame_index.tolist(), [10, 30])
            config["plots"] = True
            with patch("cvdiscovery.rate.committor_gradients._plot_main") as main_plot, patch("cvdiscovery.rate.committor_gradients._plot_debug") as debug_plot:
                analyze(config, base)
                main_plot.assert_called_once()
                debug_plot.assert_not_called()
            config["debug"] = True
            with patch("cvdiscovery.rate.committor_gradients._plot_main") as main_plot, patch("cvdiscovery.rate.committor_gradients._plot_debug") as debug_plot:
                analyze(config, base)
                main_plot.assert_called_once()
                debug_plot.assert_called_once()
            trajectory.loc[1, "id"] = 10
            trajectory.to_csv(base / "trajectory.csv", index=False)
            with self.assertRaisesRegex(ValueError, "unique"):
                analyze(config, base)

    def test_trajectory_list_preserves_global_frame_order(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            torch.jit.script(SigmoidLinear([2.]).eval()).save(str(base / "model.pt"))
            pd.DataFrame({"a": [-2., 0.]}).to_csv(base / "path2.csv", index=False)
            pd.DataFrame({"a": [2., 3.]}).to_csv(base / "path10.csv", index=False)
            q = 1 / (1 + np.exp(-2 * np.array([-2., 0., 2., 3.])))
            pd.DataFrame({"frame_index": [3, 0, 2, 1], "q_full": q[[3, 0, 2, 1]]}).to_csv(base / "values.csv", index=False)
            config = {"output_dir": "results", "plots": False, "save_frame_values": True,
                      "windows": [[0, 1]], "bins": 2,
                      "systems": [{"name": "test", "trajectory": ["path2.csv", "path10.csv"],
                                   "features": ["a"], "model_fn": "model.pt",
                                   "records": [{"label": "full", "path": "values.csv"}]}]}
            analyze(config, base)
            frames = pd.read_csv(base / "results/test/gradient_frame_values.csv")
            np.testing.assert_allclose(frames.q_full, q)
            config["systems"][0]["trajectory"].reverse()
            with self.assertRaisesRegex(ValueError, "disagree"):
                analyze(config, base)


if __name__ == "__main__":
    unittest.main()
