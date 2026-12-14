import unittest

import pandas as pd

from cvdiscovery.inputs.data import (
    _slice_colvars_if_requested,
    align_colvars_to_trajectory,
)


class InputColvarsAlignmentTests(unittest.TestCase):
    def test_initial_condition_is_removed_before_frame_slice(self):
        colvars = pd.DataFrame({"step": [0, 100, 200, 300, 400, 500]})
        config = {
            "colvars_frame_offset": True,
            "frame_start": 2,
            "frame_stop": 4,
        }

        aligned = align_colvars_to_trajectory(colvars, 5, config)
        sliced = _slice_colvars_if_requested(aligned, config, 5)

        self.assertEqual(sliced["step"].tolist(), [300, 400])

    def test_matching_colvars_remain_unchanged_before_frame_slice(self):
        colvars = pd.DataFrame({"step": [100, 200, 300, 400, 500]})
        config = {"frame_start": 2, "frame_stop": 4}

        aligned = align_colvars_to_trajectory(colvars, 5, config)
        sliced = _slice_colvars_if_requested(aligned, config, 5)

        self.assertEqual(sliced["step"].tolist(), [300, 400])


if __name__ == "__main__":
    unittest.main()
