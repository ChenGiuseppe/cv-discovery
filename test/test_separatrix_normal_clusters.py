import unittest
from types import SimpleNamespace

import numpy as np

from cvdiscovery.rate.separatrix_normal_clusters import (
    _duplicate_components,
    _duplicate_similarity,
    _nearest_core_memberships,
    _weighted_jaccard,
)


class SeparatrixNormalClusterHelperTests(unittest.TestCase):
    def test_weighted_jaccard(self):
        self.assertAlmostEqual(_weighted_jaccard(np.array([1.0, 2.0]), np.array([1.0, 2.0])), 1.0)
        self.assertEqual(_weighted_jaccard(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 0.0)
        # Both inputs are normalized first: [0.5, 0.5] against [1, 0] gives 0.5 / 1.5.
        self.assertAlmostEqual(_weighted_jaccard(np.array([1.0, 1.0]), np.array([1.0, 0.0])), 1.0 / 3.0)

    def test_duplicate_requires_all_three_conditions(self):
        base = {"direction": np.array([1.0, 0.0]), "offset": 0.0, "bandwidth_effective": 1.0, "conditional_weight": np.array([1.0, 1.0])}
        same = {**base, "direction": np.array([1.0, 0.01]), "conditional_weight": np.array([1.0, 1.0])}
        thresholds = {"normal_cosine_threshold": 0.98, "conditional_overlap_threshold": 0.8, "offset_bandwidth_threshold": 0.5}
        self.assertTrue(_duplicate_similarity(base, same, thresholds)["duplicate_under_configured_thresholds"])
        disjoint = {**same, "conditional_weight": np.array([0.0, 1.0])}
        self.assertFalse(_duplicate_similarity(base, disjoint, thresholds)["duplicate_under_configured_thresholds"])
        orthogonal = {**same, "direction": np.array([0.0, 1.0])}
        self.assertFalse(_duplicate_similarity(base, orthogonal, thresholds)["duplicate_under_configured_thresholds"])

    def test_duplicate_components_are_transitive(self):
        fits = []
        for direction in (np.array([1.0, 0.0]), np.array([1.0, 0.01]), np.array([1.0, 0.02])):
            fits.append({"direction": direction, "offset": 0.0, "bandwidth_effective": 1.0, "conditional_weight": np.array([1.0, 1.0])})
        groups, _ = _duplicate_components(fits, {"enabled": True, "normal_cosine_threshold": 0.98, "conditional_overlap_threshold": 0.8, "offset_bandwidth_threshold": 0.5})
        self.assertEqual(len(groups), 1)

    def test_membership_cutoff_and_normalization(self):
        prepared = SimpleNamespace(q=np.zeros(3), train_mask=np.ones(3, dtype=bool), equilibrium_weight=np.ones(3), positions=np.arange(3), block_id=np.zeros(3, dtype=int))
        features = {"finite": np.ones(3, dtype=bool), "standardized": np.array([[0.0], [1.0], [4.0]])}
        seed = {"seed_mask": np.ones(3, dtype=bool)}
        core = {"raw_dbscan_label": 0, "core_indices": np.array([0])}
        dbscan = {"support_rows": [core], "supported_rows": [core]}
        cfg = {"transition_state_clustering": {"membership": {"radius": 1.0, "radius_multiplier": 2.0, "cutoff_multiplier": 2.0, "minimum_membership": 1e-8, "normalize_across_clusters": False}, "dbscan": {"eps": 0.5, "metric": "euclidean"}}}
        result = _nearest_core_memberships(features, prepared, dbscan, seed, cfg)
        self.assertAlmostEqual(result["memberships"][0, 0], 1.0)
        self.assertGreater(result["memberships"][1, 0], result["memberships"][2, 0])
        self.assertEqual(result["memberships"][2, 0], 0.0)


if __name__ == "__main__":
    unittest.main()
