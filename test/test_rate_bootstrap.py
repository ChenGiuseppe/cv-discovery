import unittest

import numpy as np

from cvdiscovery.rate.rate import (
    _get_bootstrap_config,
    _resample_chunk_blocks,
    _split_contiguous_chunks,
)


class RateBootstrapTests(unittest.TestCase):
    def test_bootstrap_config_accepts_chunk_count_without_block_sizes(self):
        config = {
            "bootstrap": {
                "chunk_count": 6,
                "n_replicates": 10,
                "random_seed": 1234,
            }
        }

        bootstrap = _get_bootstrap_config(config)

        self.assertEqual(bootstrap["block_sizes"], [])
        self.assertEqual(bootstrap["chunk_counts"], [6])
        self.assertEqual(bootstrap["n_replicates"], 10)

    def test_chunk_bootstrap_splits_by_contiguous_row_position(self):
        chunks = _split_contiguous_chunks(10, 3)

        self.assertEqual([chunk.tolist() for chunk in chunks], [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]])

    def test_chunk_bootstrap_resamples_whole_chunks(self):
        rng = np.random.default_rng(1234)
        source_chunks = [tuple(chunk) for chunk in _split_contiguous_chunks(10, 3)]

        sampled_blocks = _resample_chunk_blocks(10, 3, rng)

        self.assertEqual(len(sampled_blocks), 3)
        self.assertTrue(all(tuple(block) in source_chunks for block in sampled_blocks))


if __name__ == "__main__":
    unittest.main()
