import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from cvdiscovery.vcn.common.custom_dataloader import MyDataLoader
from cvdiscovery.vcn.common.model import Encoder
from cvdiscovery.vcn.preprocess_traj.preprocess_time_lag import make_pair_weights, preprocess_traj
from cvdiscovery.vcn.preprocess_traj.preprocess_traj_general import renormalize_weights
from cvdiscovery.vcn.run import _check_vcn_convention, train_vcn
from cvdiscovery.vcn.vcns_soft_endpoint.loss import JAB, loss_vcns_soft_endpoints
from cvdiscovery.vcn.vcns_soft_endpoint.main import CommittorDataset

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "vcn_weighted"


class _IdentityModel(torch.nn.Module):
    def forward(self, values):
        return values


def _column(values, dtype=torch.float32):
    return torch.tensor(values, dtype=dtype).reshape(-1, 1)


def _seeded_preprocess(data, seed, **kwargs):
    """Run preprocess_traj with a seeded split, then restore the global NumPy state."""
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        return preprocess_traj(data, **kwargs)
    finally:
        np.random.set_state(state)


class PairWeightTests(unittest.TestCase):
    def test_pair_weights_are_geometric_means_of_endpoint_weights(self):
        np.testing.assert_allclose(
            make_pair_weights([1.0, 4.0, 9.0, 16.0], [4.0, 9.0, 16.0, 25.0]),
            [2.0, 6.0, 12.0, 20.0],
        )

    def test_pair_weights_use_configured_lag_endpoints(self):
        weights = np.array([1.0, 4.0, 9.0, 16.0, 25.0])
        np.testing.assert_allclose(
            make_pair_weights(weights[:-2], weights[2:]), [3.0, 8.0, 15.0]
        )

    def test_pair_weights_reject_negative_endpoints(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            make_pair_weights([-1.0], [1.0])


class PreprocessTests(unittest.TestCase):
    def test_split_weights_are_renormalized_independently(self):
        train = np.array([1.0, 2.0, 3.0])
        validation = np.array([4.0, 8.0])

        np.testing.assert_allclose(renormalize_weights(train), [0.5, 1.0, 1.5])
        np.testing.assert_allclose(renormalize_weights(validation), [2.0 / 3.0, 4.0 / 3.0])
        np.testing.assert_array_equal(train, [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(validation, [4.0, 8.0])

    def test_preprocess_normalizes_only_split_copies(self):
        source = pd.DataFrame(
            {
                "weight": [1.0, 4.0, 9.0, 16.0, 25.0],
                "x": np.arange(5.0),
            }
        )
        all_data, train_data, val_data = preprocess_traj(
            source, val_ratio=0.4, time_shift=2
        )

        np.testing.assert_allclose(all_data["weight"], [3.0, 8.0, 15.0])
        self.assertAlmostEqual(train_data["weight"].sum(), len(train_data))
        self.assertAlmostEqual(val_data["weight"].sum(), len(val_data))
        np.testing.assert_array_equal(source["weight"], [1.0, 4.0, 9.0, 16.0, 25.0])

    def test_preprocess_excludes_pairs_between_trajectory_ids(self):
        source = pd.DataFrame(
            {
                "trajectory_id": ["path0", "path0", "path1", "path1"],
                "weight": [1.0, 4.0, 9.0, 16.0],
                "x": np.arange(4.0),
            }
        )
        all_data, train_data, val_data = preprocess_traj(
            source, val_ratio=0.5, time_shift=1
        )

        self.assertEqual(len(all_data), 2)
        self.assertEqual(len(train_data) + len(val_data), 2)
        self.assertTrue(
            np.array_equal(
                all_data["trajectory_id_origin"],
                all_data["trajectory_id_target"],
            )
        )
        np.testing.assert_allclose(all_data["weight"], [2.0, 12.0])


class LossTests(unittest.TestCase):
    def test_dynamical_term_is_normalized_by_the_weight_sum(self):
        q_0 = _column([0.1, 0.2, 0.3, 0.4])
        q_t = _column([0.2, 0.2, 0.5, 0.0])
        weights = _column([1.0, 2.0, 3.0, 4.0])

        # (1 * 0.01 + 2 * 0 + 3 * 0.04 + 4 * 0.16) / (1 + 2 + 3 + 4)
        self.assertAlmostEqual(JAB(q_0, q_t, weights).item(), 0.077, places=6)

    def test_endpoint_restraints_are_weight_averaged(self):
        # q_0 == q_t, so the dynamical term vanishes and only the restraints remain.
        q = _column([0.2, 0.5, 0.7, 0.4])
        weights = _column([1.0, 2.0, 3.0, 4.0])
        k_a0 = _column([1, 0, 0, 1], dtype=torch.int)
        k_at = _column([1, 0, 0, 0], dtype=torch.int)
        k_b0 = _column([0.0, 0.0, 1.0, 0.0])
        k_bt = _column([0.0, 0.0, 1.0, 0.0])
        center_0 = _column([0.0, -1.0, 1.0, 0.0])
        center_t = _column([0.0, -1.0, 1.0, -1.0])
        data = (q, q, weights, k_a0, k_at, k_b0, k_bt, center_0, center_t)

        # Restraint per pair: 0.08, 0, 0.18 and 0.16; their plain mean would be 0.105.
        loss = loss_vcns_soft_endpoints(_IdentityModel(), data)
        self.assertAlmostEqual(loss.item(), (0.08 + 3.0 * 0.18 + 4.0 * 0.16) / 10.0, places=6)

    def test_loss_uses_weight_sum_as_dynamical_denominator(self):
        values_0 = torch.tensor([[1.0], [0.0], [1.0]])
        values_t = torch.zeros_like(values_0)
        weights = torch.tensor([[1.0], [2.0], [3.0]])
        zeros = torch.zeros_like(weights)
        data = (values_0, values_t, weights, zeros, zeros, zeros, zeros, zeros, zeros)

        loss = loss_vcns_soft_endpoints(_IdentityModel(), data)
        self.assertAlmostEqual(loss.item(), 4.0 / 6.0, places=6)

    def test_loss_uses_equilibrium_weighted_endpoint_penalty(self):
        values_0 = torch.tensor([[0.1], [0.5]])
        values_t = torch.zeros_like(values_0)
        weights = torch.tensor([[9.0], [1.0]])
        zeros = torch.zeros_like(weights)
        k_a0 = torch.ones_like(weights)
        data = (values_0, values_t, weights, k_a0, zeros, zeros, zeros, zeros, zeros)

        loss = loss_vcns_soft_endpoints(_IdentityModel(), data)
        expected = (0.09 + 0.25) / (9.0 + 1.0) + (9.0 * 0.01 + 0.25) / 10
        self.assertAlmostEqual(loss.item(), expected, places=6)


class ConventionGuardTests(unittest.TestCase):
    def test_omitted_key_is_accepted_silently(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _check_vcn_convention({"label": "example"})

    def test_true_is_accepted_with_a_warning(self):
        with self.assertWarnsRegex(UserWarning, "obsolete"):
            _check_vcn_convention({"legacy_vcn_training": True})

    def test_any_other_value_is_rejected(self):
        for value in (False, None, "false", "true", 0, 1):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "no longer supported"):
                    _check_vcn_convention({"legacy_vcn_training": value})

    def test_train_vcn_checks_the_key_before_loading_data(self):
        with self.assertRaisesRegex(ValueError, "no longer supported"):
            train_vcn({"legacy_vcn_training": False})


class WeightedGoldenTests(unittest.TestCase):
    """Compare with the reference recorded before the training convention was unified.

    Splits and weights must match exactly. Losses are compared with a relative
    tolerance because compiled CPU kernels may differ in the last bits between
    machines.
    """

    @classmethod
    def setUpClass(cls):
        cls.golden = np.load(FIXTURE_DIR / "golden.npz")
        data = pd.read_csv(FIXTURE_DIR / "data.csv")
        cls.pairs, cls.train, cls.val = _seeded_preprocess(
            data,
            int(cls.golden["meta_seeds"][1]),
            val_ratio=float(cls.golden["meta_val_ratio"]),
            time_shift=int(cls.golden["meta_time_shift"]),
        )
        layers = [int(nodes) for nodes in cls.golden["meta_layers"]]
        cls.model = Encoder(num_input_features=3)
        cls.model.build(layers, [nn.ELU() for _ in layers[:-1]] + [nn.Identity()])
        with torch.no_grad():
            for name, parameter in cls.model.named_parameters():
                parameter.copy_(torch.from_numpy(cls.golden[f"state_{name}"]))

    def test_pair_weights_and_splits_match_exactly(self):
        np.testing.assert_array_equal(self.pairs["weight"].to_numpy(), self.golden["pair_weight"])
        for name, split in (("train", self.train), ("val", self.val)):
            with self.subTest(split=name):
                np.testing.assert_array_equal(split.index.to_numpy(), self.golden[f"{name}_index"])
                np.testing.assert_array_equal(split["weight"].to_numpy(), self.golden[f"{name}_weight"])

    def test_losses_match(self):
        for name, split in (("train", self.train), ("val", self.val)):
            dataset = CommittorDataset(data=split, variables=["x", "y", "z"], device="cpu")
            batch = next(iter(MyDataLoader(dataset, batch_size=len(dataset), shuffle=False)))
            loss = loss_vcns_soft_endpoints(self.model, batch)
            jab = JAB(self.model(batch[0]), self.model(batch[1]), batch[2])
            with self.subTest(split=name):
                np.testing.assert_allclose(loss.item(), self.golden[f"{name}_loss"], rtol=1e-5)
                np.testing.assert_allclose(jab.item(), self.golden[f"{name}_jab"], rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
