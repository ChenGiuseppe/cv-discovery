# Weighted-VCN reference

`test_vcn_training_convention.py` checks the VCN training convention against
these files. They were made on 2026-10-27 with the code used for the
manuscript, before version 1.0.0, on Linux with PyTorch 2.4.1 and an AVX-512
CPU; `golden.npz` records the library versions and the CPU. They are a fixed
reference: do not regenerate them with the current code.

- `data.csv`: a synthetic trajectory of 2,000 frames. It is an overdamped
  Langevin walk in V(x, y, z) = (x² − 1)² + y² + z² (time step 0.01,
  β = 2.5, starting at (−1, 0, 0), one frame every 10 steps) with log-normal
  frame weights (σ = 0.5), drawn from NumPy's `default_rng(20261027)`.
  Positions and weights are rounded to 4 decimals. Basin A is
  −1.6 < x < −0.6 and |y| < 0.8, and basin B is 0.6 < x < 1.6 and |y| < 0.8;
  the `label`, `center`, `Ka` and `Kb` columns follow the triple-well example.
- `golden.npz`:
  - the lagged-pair weights, and the train/validation splits with their
    weights, from `preprocess_traj` (validation ratio 0.2, time shift 2,
    `np.random.seed(0)`);
  - the parameters of an untrained `Encoder` with layers [8, 1] and ELU and
    identity activations (`torch.manual_seed(0)`), and its soft-endpoint loss
    and dynamical term (`JAB`) on each split;
  - `meta_*`: the library versions, CPU capability, thread count, seeds and
    settings.
- `train_vcn_loss.csv`: the per-epoch losses of a short `train_vcn` run. To
  rerun it, save the block below as `train.yaml` and run
  `cv-discovery train_vcn train.yaml` from the repository root; each epoch
  prints a `LOSS train ... valid ...` line.

  ```yaml
  train_vcn:
    label: vcn_weighted
    traj_fn_pattern: test/fixtures/vcn_weighted/data.csv
    out_dir: output/vcn_weighted
    cvs: [x, y, z]
    epochs: 3
    patience: 20
    batch_size_factor: 0.6
    val_ratio: 0.2
    time_shift: 2
    num_layers: 1
    num_nodes: 8
    learning_rate: 1.0e-3
    seed: 0
    device: cpu
  ```

The test requires the pair weights, the splits and their weights to match
exactly, and the losses and `JAB` to match within a relative tolerance of 1e-5.
The training log matches exactly only on the recorded CPU and versions.
