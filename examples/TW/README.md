# Triple-well example

A minimal, complete CVdiscovery run: train a committor on a short trajectory,
compute the reference rate constant, and find which collective variables (CVs)
recover that rate. It runs in about 3 minutes on 4 CPU threads.

## The system

One carbon atom moves on the two-dimensional triple-well potential of
Metzner, Schütte and Vanden-Eijnden [1], in kcal/mol with x and y in Å:

```text
V(x, y) = 3 exp(-x² - (y - 1/3)²) - 3 exp(-x² - (y - 5/3)²)
        - 5 exp(-(x - 1)² - y²)   - 5 exp(-(x + 1)² - y²)
        + 0.2 x⁴ + 0.2 (y - 1/3)⁴
```

The trajectory was simulated with NAMD: the potential acts on x and y through
TclForces, and a harmonic Colvars restraint holds z near 0 (force constant
1 kcal/mol/Å²). The dynamics is Langevin at 300 K (damping 100 ps⁻¹) with a
0.5 fs time step, and a frame was saved every 100 steps, i.e. every 0.05 ps.
The run is unbiased, so every frame has weight 1.

`data/tw_10ns.csv.gz` holds the first 200,000 frames (10 ns) of that
trajectory, with x, y and z rounded to 4 decimals:

| Column | Meaning |
| --- | --- |
| `step` | MD step |
| `x`, `y`, `z` | position of the atom (Å) |
| `weight` | equilibrium weight of the frame (all 1) |
| `label` | 0 in basin A, 1 in basin B, -1 elsewhere |
| `center` | committor value that the endpoint restraint enforces: 0 in A, 1 in B (-1 elsewhere, unused) |
| `Ka`, `Kb` | strength of the endpoint restraint in A and in B: 1 inside that basin, 0 elsewhere |

Basin A is -1.5 < x < -0.5 and -0.8 < y < 0.8, basin B is 0.5 < x < 1.5 and
-0.8 < y < 0.8, and in both the potential energy must also be less than
1 kcal/mol above its minimum. In this slice, 29.8% of the frames are in A and
28.7% in B, with 120 transitions between them.

## Running it

From the repository root:

```bash
bash examples/TW/run_example.sh                  # uses `python` from your PATH
PYTHON=/path/to/env/bin/python bash examples/TW/run_example.sh
```

The script runs three configurations; every output goes to `examples/TW/output/`:

1. `01_train_vcn.yaml` trains a variational committor network q(x, y, z)
   (4 layers of 64 nodes, 100 epochs, seed 12345) and writes it to
   `output/models/`, with a plot of q over x and y.
2. `02_rates.yaml` computes, in `output/rate/`, the reference rate constant from
   the time correlation of q (C_q) and of the basin-B indicator (C_B), each fitted
   between 0 and 5 ps with a block-bootstrap uncertainty. Then, for each CV set
   in `cv_sets.txt` (x, y, z, x+y, x+z, x+y+z), it projects q onto that set
   with a k-nearest-neighbour average and computes the rate of the projected
   committor, in `output/projected_rate/`.
3. `03_plot_rates.yaml` plots the rate curves of the projected committors
   against the reference. For each CV set it finds the longest range of lag
   times τ, at least 0.1 ps long, over which the set's rate stays within 2σ of
   the C_q reference rate; the set converges from the start of that range.
   Figures and tables are written to `output/figures/` (`tw_rates_slope.pdf`,
   `tw_convergence.csv`, ...).

## Results

Measured on this 10 ns slice (Linux, 4 CPU threads, PyTorch 2.4.1):

| Reference | Rate constant (10⁻² ps⁻¹) |
| --- | --- |
| C_q (trained committor) | 1.11 ± 0.12 |
| C_B (basin indicator) | 1.23 ± 0.19 |

The uncertainty is the block-bootstrap standard deviation (1 ns blocks, 100
replicates). C_q is linear over the 0-5 ps fit window (r² > 0.999); C_B is
not yet linear at such short lag times (r² = 0.41), so its estimate is the less
reliable of the two.

| CV set | Converges from τ (ps) |
| --- | --- |
| x | 0.45 |
| y | does not converge |
| z | does not converge |
| x, y | 0.00 |
| x, z | 0.50 |
| x, y, z | 0.00 |

Runs on 4 and on 8 threads gave these values to the digits shown; their
training losses differed only in the seventh significant digit. Other hardware
or library versions can change the last digits of the trained model, so expect
small differences: rates well within their uncertainty, and convergence times
shifted by a lag step or two (0.05 ps each). In every case the CV sets that
contain x should converge, and y or z alone should not.

The manuscript's rate, (1.22 ± 0.01) × 10⁻² ps⁻¹, comes from the full 352 ns
trajectory, which is not included here because of its size.

[1] P. Metzner, C. Schütte and E. Vanden-Eijnden, *J. Chem. Phys.* **125**,
084110 (2006), doi:10.1063/1.2335447.
