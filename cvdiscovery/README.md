# CVdiscovery Package Guide

`cvdiscovery` is the reusable Python package for the CVdiscovery workflows.
It contains the library code used by the command-line tools in `cvdiscovery.cli`:
trajectory/input preparation, feature correlation, VCN training and plotting,
sensitivity analysis, and rate calculations.

The package is designed to be imported from Python code while preserving the
existing script entry points.

## Public API

The top-level package lazily exposes the main workflow functions:

```python
from cvdiscovery import (
    calc_rate,
    correlation,
    load_config,
    plot_vcn,
    process_data,
    sensitivity_analysis,
    train_vcn,
)
```

Lazy imports keep lightweight package imports usable even when optional
scientific dependencies for a specific workflow are not installed.

## Package Layout

- `cvdiscovery.inputs`
  - `process_data(config)`: build feature tables from structures,
    trajectories, optional colvars, optional RMSD, reweighting, and state
    labels.
  - `correlation(config)`: run CV correlation and clustering workflows.
  - `generate_configs(base_yaml, mode="extract")`: generate per-cluster CSVs
    and YAML configs for iterative train/rate jobs.
  - `load_config(path)`, `get_cvs(cvs, traj)`: shared config and CV-selection
    helpers.

- `cvdiscovery.vcn`
  - `train_vcn(config)`: train a variational committor network.
  - `plot_vcn(config)`: load a trained model and plot committor values.
  - `sensitivity_analysis(config)`: rank and cluster influential CVs.
  - Lower-level neural-network modules live under `cvdiscovery.vcn.common`,
    `cvdiscovery.vcn.vcns`, `cvdiscovery.vcn.vcns_soft_endpoint`, and `cvdiscovery.vcn.srvs`.

- `cvdiscovery.rate`
  - `calc_rate(config)`: compute indicator, committor, combined, or logit rate
    curves from trajectory data and optional trained models.
  - `calc_separatrix_normal(config)`: fit a weighted, Gaussian-slab local
    linear normal to `q_full` in an existing projected-values CSV. It keeps
    the projected KNN separatrix analysis unchanged and does not load a
    trajectory.
  - `analyze_normal_search(config)`: in standard aggregate-analysis mode,
    merge per-cluster normal summaries with rate and projected-separatrix search
    results, rank candidates, write a reusable recommended CV selector, and
    write the configured ranking PDF plus its derived `_q_distributions.pdf`,
    `_coefficients.pdf`, and `_coordinates.pdf` companions. The q companion contains one
    optimized-plane conditional q distribution per candidate CV set, ordered by
    rank; validation is preferred and training is the fallback, using the
    `conditional_weight` values from each normal-values CSV. Coefficient and
    coordinate panels are ordered numerically by cluster index, with
    non-cluster candidates after indexed clusters. The coefficient companion
    uses a common categorical x-axis span for uniform physical bar widths;
    `bar_width` controls the bar width and `figsize` overrides the automatic
    `subplot_size` fallback. The coordinate companion is reconstructed from
    candidate values CSV files and shows equilibrium-weighted mean `q_full`
    along the optimized normal coordinate, with train/validation profiles,
    plane offset, and target committor level. Both multipanel figures use one
    shared figure-level y-axis label; `ylabel_x`, `left`, `right`, `bottom`, and
    `top` control its position and the reserved subplot margins. `wspace` and
    `hspace` control the horizontal and vertical gaps between panels; their
    compact defaults can be increased when labels or legends need more room.
  - Set `existing_results.summary_path` to a previously generated aggregate
    search summary to use plotting-only mode. It regenerates the ranking,
    conditional-q distribution, coefficient comparison, and coordinate
    comparison figures without
    rerunning separatrix-normal fitting or reranking candidates, and does not
    overwrite the previous aggregate summary or recommended-CV CSV. Relative
    paths in that summary are resolved from the summary's directory. The CLI
    remains `analyze-separatrix-normals --config normal_search.yaml`.
  - Optional `transition_state_clustering` in `calc_separatrix_normal` detects
    candidate transition-state regions with training-only DBSCAN near
    `q_full=0.5`, assigns validation seeds from training core samples, extends
    regions with Gaussian nearest-core memberships, and refits the existing
    plane optimizer. Coverage is equilibrium-weighted separatrix support, not
    reactive flux. Duplicate solutions require normal, offset, and
    conditional-weight agreement and are merged by membership union followed
    by refitting. Aggregate outputs use `*_transition_states_*`; per-region
    outputs use `*_ts_01_*`, `*_ts_02_*`, and so on.
  - `plot_rate_curves(config)`: plot rate curves from CSV outputs.
  - Utility and plotting helpers live in `cvdiscovery.rate.utils`,
    `cvdiscovery.rate.plotting`, and `cvdiscovery.rate.curves`.

- `cvdiscovery.workflow`
  - Dispatches the config-file commands of `cv-discovery`.
  - Valid commands are `process_data`, `correlation`, `train_vcn`, `plot_vcn`,
    `sensitivity`, `rate`, and `separatrix_normal`.

- `cvdiscovery.iterative`
  - Runs train, rate, projected-rate, projected-separatrix, and local-normal
    steps over one or more generated cluster config files.

### Local normal definition

For a selected CV vector `z`, training-only equilibrium-weighted centres and
scales define `x_j = (z_j - mu_j) / sigma_j`. The optimised scalar coordinate is
`s = n^T x` and the plane is `s = c`. Its Gaussian slab uses an effective
width `h_eff = h sigma_s`; rows receive `K_i = exp(-0.5 ((s_i-c)/h_eff)^2)`.
For `a_i = pi_i K_i`, the conditional mean is `sum(a_i q_i)/sum(a_i)`, the
variance is `sum(a_i (q_i-mean)^2)/sum(a_i)`, MSE is
`sum(a_i (q_i-0.5)^2)/sum(a_i)`, and ESS is
`sum(a_i)^2 / sum(a_i^2)`. The optimised loss combines variance, centring,
ESS support, and slab-mass penalties. This is distinct from the existing
projected-committor separatrix distribution, which remains descriptive and is
not used as the normal-direction loss.

## Typical Usage

Run one workflow block from a YAML config:

```bash
cv-discovery process_data config.yaml
cv-discovery train_vcn config.yaml
cv-discovery rate config.yaml
```

From the repository root of a source checkout, every command also runs as a
module without installing the package, for example
`python -m cvdiscovery.cli.cv_discovery train_vcn config.yaml`.

Use the same workflow from Python:

```python
from cvdiscovery.workflow import run_command

run_command("train_vcn", "config.yaml")
```

Reuse an existing Greenwell interaction table when only Louvain clustering needs
to change. Point `interaction_ovo_path` at the previously written
`<label>_greenwell_ovo.csv`, keep `clustering_method: "louvain"` set, and omit
`importance_method` and `interaction_method` (or set them to `null`) to skip
model loading, trajectory loading, and Greenwell recomputation:

```yaml
sensitivity:
  label: "example_reclustered"
  out_dir: "/path/to/sensitivity"
  interaction_ovo_path: "/path/to/old_label_greenwell_ovo.csv"
  importance_method: null
  interaction_method: null
  clustering_method: "louvain"
  resolution: 1.0
  random_seed: 1234
```

If `resolution` is omitted or set to `null`, the workflow runs a Louvain
resolution scan instead. It writes `<label>_resolution_scan.csv`,
`<label>_resolution_scan_metrics.png`, per-resolution cluster files, and the
selected partition at `<label>_clusters.txt`. The scan records modularity,
cluster count, singleton fraction, largest-cluster fraction, and neighbor
stability (adjusted Rand index) as functions of resolution. Selection is based
on stable plateaus: adjacent partitions with adjusted Rand index at least
`resolution_scan_stability_min` (default `0.95`) are grouped, and the lowest
resolution in the chosen plateau is used. When no stable plateau is found, the
fallback is highest modularity; cluster size is reported but is not part of the
selection score.

`greenwell_ovo_path` and `existing_interactions_path` are accepted aliases for
`interaction_ovo_path`. Fresh sensitivity configs that do not set one of these
keys continue to compute importance and interactions from the model and
trajectory as before.

### Sensitivity Importance Notes

For `importance_method: "qgrad"`, sin/cos angle pairs are grouped by default
before ranking. A pair such as `theta_sin` and `theta_cos` is reported as the
single parent CV `theta`, using the tangential chain-rule derivative on the
unit circle:

```text
dq/dtheta = dq/dsin * cos(theta) - dq/dcos * sin(theta)
sensitivity(theta) = mean(abs(dq/dtheta))
```

This avoids ranking the off-manifold radial component that appears if
`theta_sin` and `theta_cos` are treated as independently perturbable Cartesian
features. Non-angle CVs still use `mean(abs(dq/dx))`. Set
`qgrad_group_angle_pairs: false` to recover the raw per-column gradient
magnitudes.

When angle-level q-gradient scores are used for `cluster_importance_filter`,
the filter matches `theta` back to both `theta_sin` and `theta_cos` in the
Greenwell interaction matrix.

Fresh interaction runs can be screened with `interaction_top_k`. The budget is
counted after completing sin/cos pairs, so `interaction_top_k: 20` means 20
model columns, or 10 complete dihedrals for all-dihedral inputs. Use
`interaction_n_samples` to give Greenwell a smaller pilot sample than the PD
importance calculation.

Set `greenwell_plot_style: "compact"` to render the Greenwell matrix with a
small figure and separate colormaps for interaction and diagonal importance
values. The compact style also shortens plot labels and can strip CV prefixes
such as `Dihedral_`, `Bond_`, and `Angle_`. Set it back to `"artemis"` or
remove it to restore the old plot defaults.

Or call package functions directly:

```python
from cvdiscovery import load_config, train_vcn, calc_rate

config = load_config("config.yaml")
train_vcn(config["train_vcn"])
calc_rate(config["rate"])
```

Generate per-cluster inputs and configs:

```bash
generate-inputs base_config.yaml --mode extract
generate-inputs base_config.yaml --mode subtract
```

Run train/rate iteratively over generated configs or directly from a base YAML
with a `generate:` block. In the base-YAML path, the sensitivity CSV and cluster
file are expanded in memory, the trajectory is loaded once, and no per-cluster
YAML files are written. Per-cluster CV CSVs are still saved for downstream
`plot_rates.py` configs.

For projection experiments, add a `projected_rate` block to the base or
generated configs. Base YAMLs that define `projected_rate` use projection by
default; pass `--approach retrain` to run `train_vcn` plus `rate` instead. The
output rate CSVs can be passed to `plot_rates.py` for the usual rate,
convergence-time, and ranking analysis.

Projected-rate runs also save the distribution of original high-dimensional
committor values for frames whose projected committor lies near the separatrix.
Configure the window with `separatrix_level` (default `0.5`) and
`separatrix_dq` (default `0.1`); the figure is written as
`<label>_committor_separatrix_q_full_histogram.pdf`.

The aggregate `plot-projected-correlation` analysis is separate from that
separatrix-window distribution. It reads the existing projected-values CSVs
from `cvdiscovery.rate.projected.calc_projected_rate` and compares the complete
aligned `q_projected` and `q_full` arrays for every configured candidate. It
writes a multipanel PDF and a matching summary CSV; correlation uses all
jointly finite frames, while large scatter panels may use deterministic
subsampling without changing the correlation. Numbered candidates are
followed by optional `additional_sets`, which is the usual way to include a
converged-CV union. Pearson correlation measures association rather than
calibration by itself, and the identity line makes systematic deviations
visible even when the correlation is high. If the projected-values file
contains equilibrium `weight` or `weights`, weighted Pearson is available as
an optional diagnostic.

```bash
plot-projected-correlation --config projected_correlation.yaml
```

```bash
run-iterative iterative_base.yaml
run-iterative iterative_base.yaml --approach retrain
run-iterative configs/
run-iterative configs/cluster_1_config.yaml --only rate
run-iterative configs/cluster_1_config.yaml --only projected_rate
run-iterative configs/ --dry-run
```

Plot rate curves:

```bash
plot-rates --config rate_plot.yaml
```

This also writes a CSV summary next to the figures, using the output stem plus
`_rates.csv` by default. Use `--rate-summary-output path/to/rates.csv` to choose
a different location.

Rate-curve derivatives are now estimated with robust first-order
piecewise-linear trend filtering rather than Gaussian/Savitzky-Golay moving
windows. The reference curve and every candidate curve are fitted with the same
trend-filter settings, then convergence is determined from derivative agreement:

```text
abs(candidate_derivative - reference_derivative) <= n_std * derivative_std
```

`derivative_std` uses the package variance column when available (`var_q`,
`var_B`, or `var_xi`) and otherwise falls back to a residual-based estimate.
The old second-derivative convergence criterion was removed because it mixed a
smoothness diagnostic into the ranking: a curve could look "converged" by having
a small second derivative while still disagreeing with the reference rate.

The ranking CSV uses one primary score:

```text
ranking_score = longest sustained derivative-matching duration / valid duration
```

Ties prefer earlier matching onset and then smaller mean derivative mismatch.
The plotting command also writes fitted-curve, derivative, lambda-scan, and
derivative-agreement diagnostics under `output_dir`.

When convergence analysis is enabled, the command also writes the ordered,
deduplicated union of CVs belonging to converged clusters. The default path is
the plot output stem plus `_converged_cvs.csv`, and its column is named
`selected_cv` so it can be passed directly to `train_vcn.cvs`, `rate.cvs`, or
`projected_rate.cvs`. The path can be overridden as follows:

```yaml
convergence:
  selected_cvs_output_path: "inputs/converged_cvs.csv"
```

Curves whose files do not share the cluster path template can be added
explicitly. This is useful for comparing projected and retrained models in the
same figure while retaining both reference curves:

```yaml
additional_curves:
  - path: "rate/converged_projected/converged_committor_rate.csv"
    y_col: "C_q"
    label: "Projected on converged CVs"
    color: "C3"
    linestyle: "--"
  - path: "rate/converged_retrained/converged_committor_rate.csv"
    y_col: "C_q"
    label: "VCN retrained on converged CVs"
    color: "C4"
    linestyle: "-."
```

Additional curves are plotted and included in the rate-summary CSV, but are
excluded from convergence ranking by default. Set `include_in_convergence:
true` on an entry to rank it as well. Only ordinary cluster entries contribute
CVs to the generated `_converged_cvs.csv` file.

Rate-curve cluster labels can be replaced independently of the underlying CV
names by cluster index:

```yaml
clusters:
  label_overrides:
    1: "$x$"
    2: "$y$"
    6: "$x,y,z$"
```

These display-only labels are used in rate-curve and rate-slope legends and do
not affect input paths, convergence ranking, or selected CV output.

Relevant trend-filter parameters:

- `lambda_min`, `lambda_max`, `n_lambda`: scan range for the regularization
  strength. Larger lambda values make smoother fits with fewer slope changes;
  smaller values allow more flexible piecewise-linear structure.
- `lambda_selection`: defaults to `"bic"`; also accepts `"min"`, `"max"`, or a
  numeric lambda.
- `robust`: defaults to `true`, using Huber-style robust residual loss.
- `solver`: `auto` (default) solves the fit with CVXPY and its CLARABEL solver,
  and falls back to an approximate scipy solver if CVXPY is not installed;
  `cvxpy` or `scipy` selects one.
- `huber_k`: robust-loss threshold multiplier.
- `n_std`: derivative-agreement tolerance multiplier; defaults to `2.0` unless
  inherited from the existing reference-band config.
- `output_dir`: directory for generated plots and CSVs, defaulting to
  `./output`.

Curve plots can include a zoomed inset by adding a top-level `inset` block. Size
and percentage ranges accept either fractions (`0.35`) or percentages (`35`):

```yaml
inset:
  size_percent: [38, 38]      # width and height of the inset inside the curve axes
  position: [58, 8]           # lower-left corner inside the curve axes
  xlim_percent: [0, 10]       # first 10% of the displayed x range
  ylim_percent: [0, 10]       # first 10% of the displayed y range
```

Direct axis limits are also supported:

```yaml
inset:
  size_percent: 35
  xlim: [0, 20]               # plotted x units, usually ps
  ylim: [0.0, 0.1]
```

If `inset` is present without limits, the inset defaults to the first 10% of the
displayed x and y ranges.

Rate-slope plots accept the same options in a top-level `slope_inset` block.
Percentage y ranges are interpreted in logarithmic display space because the
slope axis is logarithmic:

```yaml
slope_inset:
  size_percent: [38, 38]
  position: [58, 8]
  xlim: [0, 20]
  ylim: [1.0e-6, 1.0e-4]
  yscale: log                 # explicit; otherwise inherited from the slope axes
  yticks: 3                   # fixed major ticks; log insets default to three
  ytick_precision: 2          # compact mantissas with a shared exponent
```

Example CLI:

```bash
plot-rates \
  --config plot_rates.yaml \
  --output-dir output/rates \
  --lambda-min 1e-4 \
  --lambda-max 1e2 \
  --n-lambda 30 \
  --n-std 2
```

Example Python API:

```python
from cvdiscovery.rate.trend_filter import trend_filter_curve

fit = trend_filter_curve(
    x=rate_df["tau(ps)"],
    y=rate_df["C_q"],
    variance=rate_df.get("var_q"),
    config={
        "lambda_min": 1e-4,
        "lambda_max": 1e2,
        "n_lambda": 30,
        "lambda_selection": "bic",
        "robust": True,
        "huber_k": 1.345,
    },
)

derivative = fit.derivative
```

Migration note: `smoothing.sigma`, `smoothing.sigma_ps`,
`smoothing.window_frac`, `--smooth-sigma`, `--slope-window-frac`, and
`convergence.threshold` are deprecated for derivative/ranking behavior. Keep
them temporarily for compatibility, but replace them with the trend-filter
lambda range and `n_std`. Existing `hline` settings are still useful as a visual
reference band, but ranking now compares against the fitted reference curve
whenever one is configured.

### Rate Bootstrap Errors

Rate fits can estimate uncertainty with block bootstrap resampling:

```yaml
rate:
  fit_window_ps: [10.0, 100.0]
  bootstrap:
    block_sizes: [100, 200, 500]
    n_replicates: 200
    overlap: false
    random_seed: 1234
```

`block_sizes` are measured in trajectory frames after applying `stride`. For
rate calculations, one frame corresponds to:

```text
1e-3 * save_freq * timestep * stride
```

in ps. The bootstrap samples contiguous trajectory blocks, then recomputes
lagged correlations using only lag pairs that remain inside each sampled block.
Pairs crossing artificial bootstrap block boundaries are excluded because they
are not real time-lagged observations.

For concatenated independent trajectories, resample whole trajectory-sized
chunks instead of arbitrary fixed-size blocks:

```yaml
rate:
  bootstrap:
    chunk_count: 6
    n_replicates: 200
    random_seed: 1234
```

`chunk_count` splits the post-stride trajectory into that many contiguous chunks
by row position, then samples those chunks with replacement. Use this when the
input file is a concatenation of equal-length independent runs and no explicit
trajectory-id column is available.

Choose block sizes with the fit window in mind:

- Every useful block size should be larger than the largest lag in
  `fit_window_ps`; otherwise the fit uses few or no valid lag pairs.
- Prefer a sweep of increasing values and use a block size where
  `bootstrap_std_slope_ps_inv` is reasonably stable.
- Use blocks long enough to cover the trajectory correlation time, but not so
  long that only a handful of independent blocks remain.
- Increasing `n_replicates` smooths the estimated standard deviation, but it
  does not fix too-short blocks or insufficient trajectory sampling.
- Check that `bootstrap_mean_slope_ps_inv` is close to the original
  `slope_ps_inv`; a large mismatch means the uncertainty estimate is biased.

The bootstrap summary CSV includes diagnostics:

- `bootstrap_mean_fit_lag_pair_fraction`: fraction of fit-window lag pairs kept
  after excluding cross-block pairs.
- `bootstrap_min_fit_lag_pair_fraction`: worst replicate's kept-pair fraction.
- `bootstrap_mean_fit_lags_with_pairs`: average number of fit-window lags with
  at least one valid within-block pair.
- `bootstrap_n_fit_lags`: number of lags requested by the fit window.

Pitfalls to avoid:

- Do not reduce block sizes just to make the error bar smaller; short blocks can
  underestimate or bias the uncertainty.
- Do not trust a bootstrap error when the bootstrap mean is far from the
  full-trajectory fitted rate.
- Do not use block sizes near or below the largest fitted lag. For example, a
  10-100 ps fit window needs blocks longer than 100 ps, and often several times
  longer.
- If the error does not plateau with block size, the trajectory may be too short
  for a reliable block-bootstrap uncertainty.

## Config Shape

Most workflows are config-driven.  A single YAML file commonly contains one
top-level block per command:

```yaml
process_data:
  label: example
  structure_file: structure.psf
  trajectory_file: trajectory.dcd
  out_dir: output/

train_vcn:
  label: example
  traj_fn_pattern: output/*.csv.gz
  cvs: selected_cvs.csv
  # Optional: replace every nonzero Ka/Kb endpoint restraint in memory.
  # This permits restraint-strength sweeps without rebuilding processed data.
  restraint_k: 100
  time_shift: 1
  seed: 12345
  out_dir: models/

rate:
  label: example
  traj_fn_pattern: output/*.csv.gz
  cvs: selected_cvs.csv
  model_fn: models/example_patience20_best_model.pt
  out_dir: rate/
```

Only the block for the requested command is passed to that workflow function.

`train_vcn.time_shift` is measured in saved trajectory frames. The optional
`train_vcn.restraint_k` must be positive and changes only nonzero `Ka`/`Kb`
values while loading training data; basin labels, intermediate frames, CVs,
and trajectory weights are unchanged. Set `train_vcn.seed` to reuse the same
data split, batch ordering, and model initialization across parameter sweeps.
Training uses the frame weights in four places:

- each lagged pair of frames `(i, i + time_shift)` is weighted by the geometric
  mean of its endpoint weights, `w = sqrt(weight_i * weight_{i + time_shift})`;
  negative frame weights are rejected;
- after the train/validation split, each split is renormalized independently
  so that its pair weights have a mean of 1;
- the dynamical term of the loss is `sum(w * (q_0 - q_t)**2) / sum(w)`;
- the endpoint restraints are averaged with the same weights,
  `sum(w * (r_A + r_B)) / sum(w)`, where
  `r_A = Ka_0 * (q_0 - center_0)**2 + Ka_t * (q_t - center_t)**2` and `r_B`
  is the same with `Kb`.

For reproducible single-model training, `train_vcn.seed` retains the historical
filename `<label>_patience<patience>_best_model.pt`. To train an independent
ensemble, use `train_vcn.seeds` instead; it must be a non-empty list of unique,
non-negative integers. Each member is written with a seed-tagged prefix such as
`example_seed12345_patience20_best_model.pt`, and training writes an
`<label>_patience<patience>_ensemble_manifest.csv` containing `seed`, `model_fn`,
`cpu_model_fn`, `label`, and `patience`.

For example:

```yaml
train_vcn:
  label: example_full
  traj_fn_pattern: /path/to/traj.csv.gz
  cvs: /path/to/full_cvs.csv
  patience: 20
  seeds: [12345, 23456, 34567]
  out_dir: /path/to/models
```

An ensemble can be consumed by `projected_rate` with either the manifest or an
explicit list of at least two model paths:

```yaml
projected_rate:
  full_cvs: full_cvs.csv
  cvs: projected_cvs.csv
  model_ensemble:
    enabled: true
    manifest: models/example_patience20_ensemble_manifest.csv
    save_member_predictions: true
```

Ensemble inference loads members sequentially. The projected-values file adds
`q_full_mean` and `q_full_std` (population standard deviation, `ddof=0`), with
`q_full` exactly equal to `q_full_mean`; optional member columns are diagnostic.
`q_projected` is calculated from the ensemble mean, so the separatrix histogram
represents `P(q̄_full | q_projected ≈ 0.5)`. Ensemble uncertainty is saved in
separatrix summary/value CSVs for diagnosis only; configurations are not filtered.

## State labeling

`process_data` can define both basins from a single RMSD coordinate. For
example, `reference_states.reference_A` plus `cvs: [rmsd_A]`, `region_A`, and
`region_B` is sufficient; `reference_B` is only needed when an RMSD coordinate
relative to that second structure is part of the definition. Frames outside
the explicit A and B regions are labeled intermediate (`M`) and receive no
endpoint restraint (`Ka = Kb = 0`).
Region endpoints use the existing open-interval convention of the generic
region classifier.

The legacy binary mode is available when `rmsd_A_threshold` is explicitly
provided. An `rmsd_A` column alone does not imply a 2 Å cutoff.

## CV Selection

Many workflows accept `cvs` in one of three forms:

- `None`: use all trajectory columns except package metadata columns such as
  `step`, `weight`, `label`, `center`, `Ka`, `Kb`, `rmsd_A`, and `rmsd_B`.
- `list[str]`: select trajectory columns containing any of the provided
  substrings.
- `str`: read a CSV file with a `selected_cv` column.

Use `cvdiscovery.inputs.get_cvs(cvs, traj)` directly when you need the resolved
column list.

## Dependencies

Different workflows require different scientific packages.  Lightweight imports
such as `import cvdiscovery` avoid loading the heavy workflow modules until a
function is used.

Commonly used dependencies include:

- `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `pyyaml`
- `torch` for VCN training, inference, and rate calculations using models
- `MDAnalysis`, `joblib`, and related trajectory tooling for input processing
- optional packages such as `artemis`, `networkx`, and `python-louvain` for
  sensitivity and clustering paths

If a CLI help or workflow command fails with `ModuleNotFoundError`, run it from
the project environment that contains the required dependency set.
