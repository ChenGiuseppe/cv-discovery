# CVdiscovery

CVdiscovery finds collective variables (CVs) for rare transitions in molecular
dynamics trajectories. It trains a variational committor network (VCN) on the
trajectory, computes rate constants from the time correlation of the committor,
projects the committor onto candidate CV sets, and ranks the sets by how well
they reproduce the reference rate. Supporting tools prepare inputs (internal
coordinates, correlation-based pruning), estimate CV importance and
interactions, analyse the separatrix, cluster MD structures, and build committor
paths.

- Quick start: [`examples/TW/`](examples/TW/README.md) runs the whole method on
  a triple-well model in about 3 minutes on a CPU.
- Library and configuration reference: [`cvdiscovery/README.md`](cvdiscovery/README.md).

## Installation

Python 3.10 is the tested version. In a fresh environment, for example with
conda:

```bash
git clone https://github.com/ChenGiuseppe/cv-discovery.git
cd cv-discovery
conda create -n cvdiscovery python=3.10
conda activate cvdiscovery
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins the versions the tests run with, including PyTorch
2.4.1. On Linux, pip installs the CUDA build of PyTorch by default; for a
CPU-only installation, install PyTorch first from its CPU index:

```bash
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
```

VCN training compiles its loss with `torch.compile`, which needs a C++ compiler
(for example `gcc`) when it runs on a CPU.

`requirements.txt` includes every optional dependency. When installing with
`pip install -e .` alone, add the extras you need: `.[plot3d]` for the
interactive 3-D committor plots (plotly, kaleido), `.[louvain]` for Louvain
clustering of CVs (networkx, python-louvain), `.[kmedoids]` for k-medoids
clustering in `md-cluster` (scikit-learn-extra), and `.[test]` for the tests,
which run with `python -m pytest test`.

From the repository root, every command below also runs as a module without
installing the package, for example:

```bash
python -m cvdiscovery.cli.plot_committor --config plot_committor.yaml
```

## Quick start

From the repository root:

```bash
bash examples/TW/run_example.sh
```

This trains a committor for a particle in a triple-well potential, computes the
reference rate constant, and finds which of six CV sets reproduce it. Outputs go
to `examples/TW/output/`; [`examples/TW/README.md`](examples/TW/README.md)
describes the system, the steps and the expected results.

## Figure modes

Plotting supports `publication` (ACS column geometry), `presentation` (semantic
figure occupancy on a 16:9 slide), and `flexible` (legacy Matplotlib sizing).
Presentation figures default to the `full` 9.6 x 4.8 in canvas:

```yaml
plot_style:
  mode: presentation
presentation:
  size: full
```

Other semantic sizes include `wide`, `two_thirds`, `half`, `half_wide`, `third`,
and `square`. These dimensions describe the figure's intended occupancy within
a slide, not the slide canvas itself.

### Publication figures

Matplotlib/Seaborn figures use the compact ACS publication geometry by default.
The normal semantic configuration is:

```yaml
plot_style:
  mode: publication

  # Optional exact-match display aliases. Keys are original CV names;
  # values are final labels used only in figure text.
  cv_label_overrides:
    "Dihedral_4-6-8-14": "$\\phi_1$"
    "Dihedral_14-16-18-24": "$\\phi_2$"
    "Distance_44-119": "$d_1$"

  # Optional complete labels for CV clusters/candidate sets. Cluster numbers
  # in YAML are 1-based; values are used verbatim as final display strings.
  cluster_label_overrides:
    1: "$x$"
    2: "$x,y$"

publication:
  publisher: acs
  target: single       # single, double, or si
  fraction: full       # full, half, third, or quarter
  colorbar:
    mode: integrated   # integrated, separate, both, or none
    integrated_orientation: horizontal  # horizontal above body or vertical right
    integrated_height: 0.05              # horizontal bar thickness in inches
    integrated_gap: 0.02                 # visible gap below colorbar ticks
    separate_orientations: [vertical, horizontal]
```

The preferred ACS single-column width is 3.25 in (the ACS profile retains
3.33 in as the maximum single-column metadata); double-column width is 7.00 in
and the default SI width is 5.25 in. Publication fonts resolve in order as
Arial, FreeSans, then DejaVu Sans, with the selected family reported once at
INFO level. Publication PDFs use TrueType/Type 42 font embedding. Text remains
9 pt, including legends and colorbar text, data lines default to 1.2 pt, and
automatic linear axes use up to three labelled major ticks with one unlabelled
midpoint minor tick between adjacent majors. Shared scientific notation uses a
compact axis exponent such as ×10² when it materially reduces label width;
coordinate x axes remain ordinary through 10³. The committor coordinate axes
opt out of scientific offsets so physical values are shown directly.
Reference-rate uncertainty bands in rate-slope plots use an unhatched fill with
0.2 alpha by default; explicit `hline.hatch` and `hline.alpha` values remain
authoritative.
Standalone legends use the preferred 3.25-in ACS width and derive their height
and column count from the rendered legend content.

The 2D committor plot uses a compact horizontal colorbar above the main axes
by default, with major ticks at 0, 0.5, and 1 and unlabelled minor ticks at
0.25 and 0.75. A vertical integrated colorbar remains available through
`publication.colorbar.integrated_orientation: vertical`; it is appended to the
right without shrinking the main axes.

`si` defaults to three quarters of the ACS double-column width (5.25 in).
For `si`, `half`, `third`, and `quarter` are slots of the double-column
parent, including the configured physical inter-panel gutter.  Detached bars
are written with `_colorbar_vertical`/`_colorbar_horizontal` suffixes; `both`
also writes the main figure without a colorbar using `_no_colorbar`.

### Presentation figures

Presentation mode uses deterministic physical canvases sized for occupancy on
a standard 16:9 slide. These are figure canvases, not 13.333 x 7.500 in slide
canvases; the nominal safe content area is about 12 x 6 in. Use semantic sizes:

| Size | Canvas (in) | Intended use |
| --- | --- | --- |
| `full` | 9.6 x 4.8 | Dominant slide figure |
| `wide` | 9.6 x 3.84 | Full-width landscape plot |
| `two_thirds` | 6.24 x 4.0 | Figure plus text column |
| `half` | 4.64 x 4.0 | Two figures side by side |
| `half_wide` | 4.64 x 3.04 | Two landscape figures side by side |
| `third` | 3.04 x 3.2 | Three figures side by side |
| `square` | 4.4 x 4.4 | Heatmap or 2D landscape |

The default is `full` and the current format is `widescreen`:

```yaml
plot_style:
  mode: presentation
presentation:
  format: widescreen
  size: full
```

Use `half` for two figures side by side or `square` for a square heatmap:

```yaml
presentation:
  size: half
```

```yaml
presentation:
  size: square
```

Presentation defaults use 20 pt body text, 22 pt axis labels and panel labels,
18 pt ticks and legends, 24 pt titles, 2.0 pt lines, and approximately 1.35
pt axes and tick widths. Existing `plot_style` aliases remain authoritative:

```yaml
plot_style:
  mode: presentation
  font_size: 22
  axes_labelsize: 24
  tick_labelsize: 20
  legend_fontsize: 18
  linewidth: 2.5
```

Presentation committor plots additionally use a colorbar 3.75 times thicker
than the base bar and pathway lines 2.25 times wider than their configured values,
and contour labels at 90% of the x tick-label size. Publication and flexible
committor figures retain their existing styling.

Standalone legend files are always saved with a tight bounding box in every
figure mode.

`publication`, `presentation`, and `flexible` are the three plotting modes.
Publication uses ACS physical column constraints, presentation uses the named
slide-occupancy canvas, and flexible retains legacy Matplotlib sizing and save
behaviour. In presentation mode, semantic `presentation.size` wins over old
top-level or plot-specific `figsize` values. An intentional
`presentation.figure_size: [10.0, 5.0]` override wins over the preset; legacy
`figsize` may still be passed as an explicit aspect hint by a caller, but never
changes the presentation canvas dimensions. Deterministic saving may enlarge
the outer canvas for rendered labels or decorations while preserving the main
axes physical size.

To restore the repository's previous free-form sizing and save behaviour for a
plot, select flexible mode explicitly and keep using `figsize`, `subplot_size`,
`plot_layout`, and the existing font overrides:

```yaml
plot_style:
  mode: flexible
figsize: [7.0, 2.8]
plot_layout:
  bbox_inches: tight
  pad_inches: 0.1
```

CV label overrides use exact original/internal CV names and preserve each
provided value unchanged, including Matplotlib mathtext. Unspecified CVs
continue through the automatic formatter. This setting changes display text
only; dataframe columns, model features, and other internal names are never
renamed.

## CLI Commands

### `cv-discovery`

Run one workflow block from a YAML config. Valid workflow names are
`process_data`, `correlation`, `train_vcn`, `plot_vcn`, `sensitivity`,
`rate`, and `separatrix_normal`.

```bash
cv-discovery process_data config.yaml
cv-discovery train_vcn config.yaml
cv-discovery rate config.yaml
cv-discovery separatrix_normal config.yaml
```

### `plot-committor`

Plot committor values from a trained VCN model using a YAML or JSON config.

```bash
plot-committor --config plot_committor.yaml
plot-committor --config plot_committor.yaml --pathways-dir committor_paths
plot-committor --config plot_committor.yaml --include-extended-pathways
```

Periodic pathway coordinates reconstructed from sine/cosine CV pairs are
plotted using boundary-aware segments, preventing artificial lines between
opposite sides of the `[-180°, 180°]` domain.

For legacy pathway tables that contain only reconstructed wrapped angles, set
`pathways.periodic_cvs` explicitly.

### `run-iterative`

Run `train_vcn` and `rate` over a directory of generated cluster configs, a set
of explicit YAML files, or a base YAML that contains a `generate:` block from
the sensitivity-analysis outputs. When a base YAML has `generate.csv_path` and
`generate.clusters_path`, `run-iterative` builds each cluster config in memory,
loads the trajectory once, and avoids writing per-cluster YAML files. It still
writes the per-cluster CV CSV selectors, so existing `plot-rates` configs can
keep using `cvs_path_template`.

For base YAMLs that define `projected_rate`, the default `auto` approach uses
the projected-committor workflow: this evaluates one high-dimensional model,
estimates
`E[q_full | selected cluster CVs]`, and writes standard rate CSVs without
retraining per-cluster models. The retraining workflow remains available by
running `--approach retrain`, which executes `train_vcn` plus `rate`.

```bash
run-iterative iterative_base.yaml
run-iterative iterative_base.yaml --approach retrain
run-iterative configs/
run-iterative configs/cluster_1_config.yaml --only rate
run-iterative configs/cluster_1_config.yaml --only projected_rate
run-iterative iterative_base.yaml --mode subtract
run-iterative configs/ --dry-run
run-iterative iterative_base.yaml --only separatrix_normal
```

### `plot-rates`

Plot and rank rate curves from a plotting config.

```bash
plot-rates --config rate_plot.yaml
plot-rates --config rate_plot.yaml --output-dir output/rates
plot-rates --config rate_plot.yaml --lambda-min 1e-4 --lambda-max 1e2 --n-lambda 30
```

### `plot-separatrix`

Plot and rank the original high-dimensional committor distribution at each
projected-committor separatrix. The input structure mirrors `plot-rates` and
usually points at `*_committor_projected_values.csv` files written by
`run-iterative --only projected_rate`.

### Local separatrix normals

The existing projected-separatrix analysis describes the distribution of the
full committor in a window of the KNN projected committor. The
`separatrix_normal` step is a separate analysis. For each selected CV set it
fits the best supported local linear normal within that CV space. With
weighted-standardised variables `x_j = (z_j - mu_j) / sigma_j`, the plane is
`n^T x = c`, with `||n||_2 = 1`. A Gaussian slab around the plane has
`K_i = exp(-0.5 ((n^T x_i - c) / h_eff)^2)` and conditional weights
`a_i = pi_i K_i`. The reported conditional mean, variance, MSE from 0.5, and
effective sample size use these weights. The fit uses `q_full`, not
`q_projected`, and validation uses contiguous trajectory blocks.

Run one set, run it after a projected iterative step, or rank all search
results with:

```bash
cv-discovery separatrix_normal config.yaml
run-iterative iterative_base.yaml --only separatrix_normal
analyze-separatrix-normals --config normal_search.yaml
```

A base iterative YAML containing both `projected_rate` and
`separatrix_normal` runs those steps sequentially in the projected workflow.
Each set writes these files, using the projected-values prefix:
`*_separatrix_normal_summary.csv`,
`*_separatrix_normal_coefficients.csv`,
`*_separatrix_normal_values.csv`,
`*_separatrix_normal_trace.csv`,
`*_separatrix_normal_q_distribution.pdf`,
`*_separatrix_normal_coordinate.pdf`, and
`*_separatrix_normal_coefficients.pdf`. The aggregate search writes a ranking
summary CSV, a ranking PDF, a companion
`*_separatrix_normal_search.pdf`,
`*_separatrix_normal_search_q_distributions.pdf`, and
`*_separatrix_normal_search_coefficients.pdf` containing signed standardized
coefficients for every candidate in a compact multipanel form, and
`*_separatrix_normal_search_coordinates.pdf` containing the reconstructed
equilibrium-weighted committor profiles along each optimized normal coordinate,
and
`*_separatrix_normal_search_recommended_cvs.csv` (the exact stems follow the
configured ranking output path). The recommended-CV CSV can be reused directly as `cvs` by
`train_vcn`, `rate`, `projected_rate`, or `separatrix_normal`.

The coefficient and coordinate aggregate figures use one shared figure-level
y-axis label rather than repeating labels on individual subplots. Their
`ylabel_x`, `left`, `right`, `bottom`, and `top` options control label position
and reserved margins. Increase `bottom` for rotated coefficient labels or a
bottom legend, especially when using a compact explicit `figsize`.
The `wspace` and `hspace` options control horizontal and vertical spacing
between subplot columns and rows; the compact defaults reduce empty space while
remaining configurable if labels or legends need more room.

The coefficient and coordinate multipanel figures are ordered numerically by
cluster index (`cluster_1`, `cluster_2`, ..., `cluster_10`); non-cluster
candidates follow afterward. Coefficient panels use a common categorical
x-axis span so bars have uniform physical width across panels, while
`coefficients_plot.bar_width` controls their width within that span. Set
`coefficients_plot.figsize` to control the complete figure size explicitly;
`subplot_size` remains the automatic-size fallback when `figsize` is null.
The coordinate figure is reconstructed from candidate values CSV files, using
equilibrium-weighted mean `q_full` profiles for train and validation rows,
along with the optimized plane offset and target committor level.

The aggregate command has two modes. In standard aggregate-analysis mode it
reads individual candidate summary files, ranks them, and writes tables and
figures. Existing-results plotting mode reads a previously generated aggregate
search summary and regenerates the ranking, conditional-q distribution, and
coefficient comparison figures without rerunning separatrix-normal fitting or
reranking candidates. It does not overwrite the previous aggregate summary or
recommended-CV CSV. For example:

```yaml
existing_results:
  summary_path: "/path/to/separatrix_normal_search_summary.csv"

output_dir: "/path/to/new/figures"
output_path: "separatrix_normal_search.pdf"

distribution_plot:
  enabled: true

coefficients_plot:
  enabled: true
  ncols: 3
  figsize: [7.0, 5.0]
  bar_width: 0.8
  subplot_size: [2.2, 1.7]

coordinate_plot:
  enabled: true
  ncols: 3
  figsize: [7.0, 5.0]
  bins: 50
```

The command remains:

```bash
analyze-separatrix-normals --config normal_search.yaml
```

The aggregate q-distribution figure contains one conditional distribution per
candidate CV set, ordered by the aggregate normal ranking. It prefers the
validation split when that split has finite positive conditional weights and
falls back to training otherwise. The curves use the optimized-plane
`conditional_weight` values, with shared bins and per-candidate normalization;
it is not a projected-committor-window distribution. Its path and legend
behavior can be configured under `distribution_plot`.

The result is a supported local linear normal, not a unique or globally exact
reaction coordinate. A broad conditional distribution can indicate missing CV
information or a curved or multichannel separatrix. Correlated CVs can trade
off coefficients, so coefficients are not independent feature-importance
scores. The result is relative to the learned reference `q_full`, and held-out
contiguous blocks reduce but do not eliminate finite-sampling uncertainty.

### Optional transition-state regions

The global normal remains the default and preserves the existing outputs. When
`separatrix_normal.transition_state_clustering.enabled` is true, DBSCAN is
fitted only to training configurations with `q_full` inside `q_window` of the
configured committor level. Validation seeds are assigned by distance to the
training DBSCAN core samples. Gaussian nearest-core spatial memberships extend
each candidate region beyond the hard q window, and the existing plane
optimizer is reused with `equilibrium_weight * spatial_membership`.

Provisional planes are compared using normal cosine, normalized offset, and
full conditional-weight overlap. Duplicate connected components are merged by
taking the elementwise maximum membership and refitting. Reported coverage is
equilibrium-weighted support within the separatrix seed ensemble, not pathway
probability, reactive flux, or a rate fraction. Poor validation support, a
large unassigned fraction, or an unstable cluster count indicates weak
evidence for distinct transition-state regions.

The clustered branch writes `*_transition_states_summary.csv`,
`*_transition_states_assignments.csv`, `*_transition_states_similarity.csv`,
aggregate transition-state PDFs, and zero-padded per-region files such as
`*_ts_01_values.csv` and `*_ts_01_coefficients.pdf`. Main settings are
`features`, `q_window`, `q_sigma`, `seed_stride`, `dbscan`, `support`,
`membership`, and `merge`.

```bash
plot-separatrix --config separatrix_plot.yaml
plot-separatrix --config separatrix_plot.yaml --separatrix-dq 0.05
```

### `analyze-conformational-spread`

Measure weighted structural feature variance within committor intervals for
multiple systems and every CV set listed in their existing separatrix configs:

```bash
analyze-conformational-spread --config examples/configs/analyze_conformational_spread.yaml
```

Customize the template's input paths first. The analysis reports full-feature
and CV-subset spread, per-feature variance, effective sample size, and changes
between neighboring q/logit bins. Scaling is fixed once per system; raw angles
can be embedded periodically. This characterizes structural diversity rather
than validating separatrix quality or computing Cartesian RMSD.

### `analyze-committor-gradients`

Compute equilibrium-weighted mean **gradient magnitudes** of the committor
and its logit as a function of q, using saved TorchScript models or ensembles:

```bash
analyze-committor-gradients --config your_gradient_config.yaml
```

Start from [the configuration template](examples/configs/analyze_committor_gradients.yaml).
The analysis differentiates the ensemble-mean probability, fixes structural
feature scaling once per system, and reports weighted means, population standard
deviations, RMS magnitudes, and effective sample sizes in q/logit bins. Exported
model logits provide stable tail derivatives without clipping probabilities.
The main figure plots q_full gradient magnitude versus q_full and logit gradient
magnitude versus logit(q_full), with translucent weighted standard-deviation bands,
symmetric logit limits based on the data, and vertical separatrix markers.
Additional conditioning and CV-subset figures require `--debug` or `debug: true`.
Existing separatrix configs supply all CV sets and optional projected-q
conditioning. CV-subset results measure full-model gradient components in those
features, rather than derivatives of the KNN projection.

### `plot-projected-correlation`

Compare every projected committor with the reference high-dimensional
committor in one multipanel figure:

```bash
plot-projected-correlation --config projected_correlation.yaml
```

The command reads the existing `*_committor_projected_values.csv` outputs,
plots `q_projected` against `q_full`, and calculates ordinary Pearson
correlation over every jointly finite, aligned frame. Plotting can use
deterministic random subsampling for large trajectories; this does not change
the statistic. Add a converged-CV union after the numbered candidates through
`additional_sets`. The PDF and a matching `_summary.csv` are written to the
configured output directory. Pearson correlation measures association, not
calibration by itself: the identity line helps reveal systematic deviations
even when correlation is high. When equilibrium weights are present, the
optional weighted Pearson diagnostic is also available.

### `select-basin-clusters`

Select the fastest converging CV clusters that distinguish basin labels and
plot the basin projection at each selection step.

```bash
select-basin-clusters --config basin_selection.yaml
```

The basin distinction criterion defaults to axis-aligned bounding-box
non-overlap (`distinction.criterion: bbox_nonoverlap`). For basins separated
only by a multivariate linear combination of selected CVs, use
`distinction.criterion: linear_svm`; this standardizes the selected CVs, scores
pairwise basin separation with stratified cross-validation, and reports the
fitted linear coefficients in the pairwise output table.

### `md-cluster`

Cluster MD collective variables and extract representative structures. Options
can be supplied in a config file or on the command line.

```bash
md-cluster --config md_cluster.yaml
md-cluster --dcd traj.dcd --psf system.psf --csv-gz trajectory.csv.gz --outdir clusters
md-cluster --config md_cluster.yaml --analysis both --transition-model-fn model_best_model.pt
```

### `committor-paths`

Generate committor- or logit-consistent paths from clustered transition-state
outputs.

```bash
committor-paths --config committor_paths.yaml
```

### Other commands

- `generate-inputs`: write one CV list and one config per CV set (the
  `generate` step of `run-iterative`).
- `plot-pathways`: plot configured pathways without a trajectory background.
- `plot-reference-rate`: replot a stored reference C_q rate curve and its fit.
- `md-cluster-mfpt`: cluster MD CVs, compute mean first-passage times, and merge
  kinetically redundant states.
- `render-vmd-pairs`: render paired cluster PDB/DCD files through a VMD
  template (needs VMD).

Each command prints its options with `--help`.

## Citation

If you use CVdiscovery, please cite:

1. H. Chen, B. Roux and C. Chipot, "Discovering Reaction Pathways, Slow
   Variables, and Committor Probabilities with Machine Learning",
   *J. Chem. Theory Comput.* **19**, 4414–4426 (2023),
   doi:[10.1021/acs.jctc.3c00028](https://doi.org/10.1021/acs.jctc.3c00028).
2. The CVdiscovery paper, in preparation (reference to be added).

[`CITATION.cff`](CITATION.cff) lists the same references in machine-readable
form.

## Licence

CVdiscovery is released under the MIT licence; see [`LICENSE`](LICENSE).

The utilities in `cvdiscovery/vcn/Histogram/` come from Haochuan Chen's
[histogram_python](https://github.com/HanatoK/histogram_python).
