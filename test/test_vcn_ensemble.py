import unittest

from cvdiscovery.vcn.run import (
    _resolve_training_seeds,
    _training_output_prefix,
)


class VCNEnsembleConfigurationTests(unittest.TestCase):
    def test_historical_seed_is_single_model_with_historical_prefix(self):
        self.assertEqual(_resolve_training_seeds({"seed": 12345}), ([12345], False))
        self.assertEqual(
            _training_output_prefix("example_full", None, 20),
            "example_full_patience20",
        )

    def test_ensemble_seeds_are_resolved_exactly(self):
        self.assertEqual(
            _resolve_training_seeds({"seeds": [11, 22, 33]}),
            ([11, 22, 33], True),
        )
        self.assertEqual(
            _training_output_prefix("example", "extra", 20, 12345),
            "example_extra_seed12345_patience20",
        )

    def test_invalid_ensemble_seed_configurations_are_rejected(self):
        invalid_configs = (
            {"seed": 1, "seeds": [1, 2]},
            {"seeds": []},
            {"seeds": [1, 1]},
            {"seeds": [-1, 2]},
            {"seeds": [1.5, 2]},
        )
        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    _resolve_training_seeds(config)


if __name__ == "__main__":
    unittest.main()
