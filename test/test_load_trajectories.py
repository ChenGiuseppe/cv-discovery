import tempfile
import unittest
from pathlib import Path

import pandas as pd

import cvdiscovery.rate.rate as rate
import cvdiscovery.vcn.run as run
from cvdiscovery.inputs.utils import load_trajectories


class LoadTrajectoriesTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        # Written out of order, to check that matches are read in sorted order.
        pd.DataFrame({"x": [3.0, 4.0]}).to_csv(self.root / "b.csv", index=False)
        pd.DataFrame({"x": [1.0, 2.0]}).to_csv(self.root / "a.csv", index=False)

    def tearDown(self):
        self.directory.cleanup()

    def test_matches_are_read_in_sorted_order(self):
        traj = load_trajectories(str(self.root / "*.csv"))
        self.assertEqual(traj["x"].tolist(), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(traj.index.tolist(), [0, 1, 2, 3])

    def test_pattern_list_reads_each_file_once(self):
        traj = load_trajectories([self.root / "b.csv", str(self.root / "*.csv")])
        self.assertEqual(traj["x"].tolist(), [3.0, 4.0, 1.0, 2.0])

    def test_missing_files_raise(self):
        with self.assertRaises(FileNotFoundError):
            load_trajectories(str(self.root / "missing_*.csv"))
        with self.assertRaises(ValueError):
            load_trajectories(None)
        with self.assertRaises(ValueError):
            load_trajectories([])

    def test_old_names_refer_to_the_shared_loader(self):
        self.assertIs(rate._load_trajectories, load_trajectories)
        self.assertIs(run._load_trajectories, load_trajectories)


if __name__ == "__main__":
    unittest.main()
