import unittest

import numpy as np
import pandas as pd
import torch

from cvdiscovery.vcn.run import _override_restraint_strength, _set_training_seed


class VCNTrainingOverrideTests(unittest.TestCase):
    def test_restraint_override_changes_only_nonzero_endpoint_terms(self):
        source = pd.DataFrame(
            {
                "label": [0, 1, -1],
                "center": [0.0, 1.0, -1.0],
                "Ka": [1000.0, 0.0, 0.0],
                "Kb": [0.0, 1000.0, 0.0],
                "weight": [1.0, 2.0, 3.0],
            }
        )

        adjusted = _override_restraint_strength(source, 10)

        self.assertEqual(adjusted["Ka"].tolist(), [10.0, 0.0, 0.0])
        self.assertEqual(adjusted["Kb"].tolist(), [0.0, 10.0, 0.0])
        self.assertEqual(adjusted["label"].tolist(), source["label"].tolist())
        self.assertEqual(adjusted["center"].tolist(), source["center"].tolist())
        self.assertEqual(adjusted["weight"].tolist(), source["weight"].tolist())
        self.assertEqual(source["Ka"].tolist(), [1000.0, 0.0, 0.0])

    def test_no_override_returns_original_data(self):
        source = pd.DataFrame({"Ka": [1.0], "Kb": [0.0]})
        self.assertIs(_override_restraint_strength(source), source)

    def test_invalid_override_is_rejected(self):
        source = pd.DataFrame({"Ka": [1.0], "Kb": [0.0]})
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "positive finite"):
                    _override_restraint_strength(source, value)

    def test_training_seed_repeats_numpy_and_torch_draws(self):
        _set_training_seed(12345)
        first_numpy = np.random.random(3)
        first_torch = torch.rand(3)
        _set_training_seed(12345)
        np.testing.assert_array_equal(np.random.random(3), first_numpy)
        torch.testing.assert_close(torch.rand(3), first_torch)

    def test_negative_training_seed_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _set_training_seed(-1)


if __name__ == "__main__":
    unittest.main()
