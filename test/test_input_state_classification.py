import unittest

import numpy as np
import pandas as pd

from cvdiscovery.inputs.data import _classify_states


def _reference_state_config(include_reference_b=False):
    reference_states = {
        "reference_A": "folded.pdb",
        "cvs": ["rmsd_A"],
        "region_A": {"ranges": {"rmsd_A": [0.0, 2.0]}},
        "region_B": {"ranges": {"rmsd_A": [4.0, 10.0]}},
    }
    if include_reference_b:
        reference_states["reference_B"] = "unfolded.pdb"
    return reference_states


def _mean_std_state_config():
    return {
        "definition": "mean_std",
        "cvs": [
            "phi1_sin", "phi1_cos",
            "phi2_sin", "phi2_cos",
            "phi3_sin", "phi3_cos",
        ],
        "center_A": [1.1574288723751867, -1.157428872375187, 1.1574288723751867],
        "std_A": [0.14315414, 0.19635877, 0.13190208],
        "center_B": [-1.4881228359109546, 1.1574288723751867, -1.157428872375187],
        "std_B": [0.17971018, 0.12245756, 0.2106795],
        "sd_range": 2,
        "periodic": True,
    }


def _encode_angles(angles):
    values = []
    for angle in angles:
        values.extend([np.sin(angle), np.cos(angle)])
    return values


class InputStateClassificationTests(unittest.TestCase):
    def test_single_reference_regions_create_intermediate_frames(self):
        df = pd.DataFrame({"rmsd_A": [1.0, 3.0, 5.0, 11.0]})
        config = {
            "k_constant": 1000,
            "reference_states": _reference_state_config(),
        }

        states = _classify_states(df, config)

        self.assertEqual(states.tolist(), ["A", "M", "B", "M"])
        self.assertEqual(df["label"].tolist(), [0, -1, 1, -1])
        self.assertEqual(df["center"].tolist(), [0.0, -1.0, 1.0, -1.0])
        self.assertEqual(df["Ka"].tolist(), [1000.0, 0.0, 0.0, 0.0])
        self.assertEqual(df["Kb"].tolist(), [0.0, 0.0, 1000.0, 0.0])
        self.assertNotIn("reference_B", config["reference_states"])

    def test_two_reference_regions_remain_supported(self):
        df = pd.DataFrame({"rmsd_A": [0.1, 1.2], "rmsd_B": [1.0, 0.2]})
        config = {
            "k_constant": 100,
            "reference_states": {
                **_reference_state_config(include_reference_b=True),
                "cvs": ["rmsd_A", "rmsd_B"],
                "region_A": {
                    "ranges": {
                        "rmsd_A": [0.0, 0.4],
                        "rmsd_B": [0.8, 1.6],
                    }
                },
                "region_B": {
                    "ranges": {
                        "rmsd_A": [1.0, 1.5],
                        "rmsd_B": [0.0, 0.5],
                    }
                },
            },
        }

        states = _classify_states(df, config)

        self.assertEqual(states.tolist(), ["A", "B"])
        self.assertEqual(df["label"].tolist(), [0, 1])
        self.assertEqual(df["Ka"].tolist(), [100.0, 0.0])
        self.assertEqual(df["Kb"].tolist(), [0.0, 100.0])

    def test_explicit_threshold_mode_is_preserved(self):
        df = pd.DataFrame({"rmsd_A": [1.0, 3.0]})
        config = {"k_constant": 1000, "rmsd_A_threshold": 2.0}

        states = _classify_states(df, config)

        self.assertEqual(states.tolist(), ["A", "B"])
        self.assertEqual(df["label"].tolist(), [0, 1])
        self.assertEqual(df["Ka"].tolist(), [1000.0, 0.0])
        self.assertEqual(df["Kb"].tolist(), [0.0, 1000.0])

    def test_rmsd_column_alone_does_not_create_default_threshold(self):
        df = pd.DataFrame({"rmsd_A": [1.0, 3.0]})

        states = _classify_states(df, {"k_constant": 1000})

        self.assertIsNone(states)
        self.assertNotIn("label", df.columns)

    def test_missing_reference_state_cv_is_reported(self):
        df = pd.DataFrame({"rmsd_A": [1.0]})
        config = {
            "k_constant": 1000,
            "reference_states": {
                "cvs": ["rmsd_nonexistent"],
                "region_A": {"ranges": {"rmsd_nonexistent": [0.0, 2.0]}},
                "region_B": {"ranges": {"rmsd_nonexistent": [4.0, 10.0]}},
            },
        }

        with self.assertRaisesRegex(ValueError, "rmsd_nonexistent"):
            _classify_states(df, config)

    def test_legacy_mean_std_definition_uses_angular_centers_and_sd(self):
        state_config = _mean_std_state_config()
        centers_a = np.asarray(state_config["center_A"])
        centers_b = np.asarray(state_config["center_B"])
        df = pd.DataFrame(
            [
                _encode_angles(centers_a),
                _encode_angles(centers_b),
                _encode_angles([0.0, 0.0, 0.0]),
            ],
            columns=state_config["cvs"],
        )

        states = _classify_states(df, {"k_constant": 1000, "reference_states": state_config})

        self.assertEqual(states.tolist(), ["A", "B", "M"])
        self.assertEqual(df["label"].tolist(), [0, 1, -1])
        self.assertEqual(df["Ka"].tolist(), [1000.0, 0.0, 0.0])
        self.assertEqual(df["Kb"].tolist(), [0.0, 1000.0, 0.0])

    def test_legacy_mean_std_definition_wraps_periodic_boundaries(self):
        state_config_a = _mean_std_state_config()
        state_config_a.update(
            {
                "center_A": [np.deg2rad(179.0)] * 3,
                "std_A": [np.deg2rad(1.0)] * 3,
                "center_B": [0.0] * 3,
                "std_B": [0.01] * 3,
            }
        )
        df_a = pd.DataFrame(
            [_encode_angles([np.deg2rad(-179.0)] * 3)],
            columns=state_config_a["cvs"],
        )
        states_a = _classify_states(df_a, {"k_constant": 1000, "reference_states": state_config_a})

        state_config_b = _mean_std_state_config()
        state_config_b.update(
            {
                "center_A": [0.0] * 3,
                "std_A": [0.01] * 3,
                "center_B": [np.deg2rad(-179.0)] * 3,
                "std_B": [np.deg2rad(1.0)] * 3,
            }
        )
        df_b = pd.DataFrame(
            [_encode_angles([np.deg2rad(179.0)] * 3)],
            columns=state_config_b["cvs"],
        )
        states_b = _classify_states(df_b, {"k_constant": 1000, "reference_states": state_config_b})

        self.assertEqual(states_a.tolist(), ["A"])
        self.assertEqual(states_b.tolist(), ["B"])

    def test_legacy_mean_std_definition_validates_pair_order_and_dimensions(self):
        state_config = _mean_std_state_config()
        state_config["cvs"] = ["phi1_cos", "phi1_sin"] + state_config["cvs"][2:]
        df = pd.DataFrame({cv: [0.0] for cv in state_config["cvs"]})

        with self.assertRaisesRegex(ValueError, "ordered as"):
            _classify_states(df, {"k_constant": 1000, "reference_states": state_config})


if __name__ == "__main__":
    unittest.main()
