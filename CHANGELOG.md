# Changelog

## 1.0.0 (2026-12-14)

First public release.

### Changed

- The import packages are renamed: `common` is now `cvdiscovery` and
  `scripts` is now `cvdiscovery.cli`. For example,
  `from common.vcn.run import train_vcn` becomes
  `from cvdiscovery.vcn.run import train_vcn`. The console commands keep
  their names; from a source checkout, the tools run as modules
  (`python -m cvdiscovery.cli.cv_discovery ...`) instead of as files
  (`python scripts/cv_discovery.py ...`).
- VCN training uses a single weighting convention. Each lagged pair of frames
  is weighted by the geometric mean of its endpoint weights; the training and
  validation splits are each renormalized to a mean weight of 1; and both the
  dynamical term and the endpoint restraints are averaged with these weights.
  This applies to `train_vcn` and to the standalone tools
  `preprocess_time_lag.py`, `preprocess_time_lag_committor_restraints.py` and
  `vcns_soft_endpoint/main.py`.
- Trajectory files matching a glob pattern are read in sorted order in every
  stage; the rate and projected-rate stages used to read them in file-system
  order. Every stage accepts a list of patterns.
- `plot-rates` no longer has default reference or cluster paths; an unset
  reference or unset cluster templates are skipped.
- The `nid` sensitivity method needs `nid_path`, which no longer has a default.
  Committor helpers in `cvdiscovery.vcn.sensitivity` default to the CPU, and the
  `reparam_pytorch` tool has a `--device` option (default `cpu`).
- `train_vcn` and `plot_vcn` no longer add `/sbin` to `PATH`.
- plotly and kaleido, networkx and python-louvain, and scikit-learn-extra are
  optional extras (`plot3d`, `louvain`, `kmedoids`); kneed and mdtraj are no
  longer dependencies.
- cvxpy is a declared dependency. The rate-curve trend filter used it only
  when it happened to be installed and otherwise fell back to an approximate
  scipy solver, so its results could depend on the environment.

### Added

- A triple-well example (`examples/TW/`) that runs in about 3 minutes on a
  CPU, with a smoke test.
- Console commands `generate-inputs`, `plot-pathways`, `plot-reference-rate`,
  `md-cluster-mfpt` and `render-vmd-pairs`.

### Fixed

- Committor-gradient figures in the `publication` and `presentation` plot
  modes.

### Removed

- Under their old names: `common.vcn.slice`, `common.inputs.colvars`,
  `common/vcn/Histogram/plot_colvars_traj.py`, the root `calc_rate.py` and
  `scripts/replot_committor_gradients.py`.
- The `template/` folder. Its two generic analysis configurations are in
  `examples/configs/`, and its figure-mode documentation is in the README.
