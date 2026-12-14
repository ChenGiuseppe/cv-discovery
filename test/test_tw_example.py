"""Smoke test of the triple-well example on a short slice of its trajectory."""
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pandas as pd
import yaml

from cvdiscovery.iterative import main as iterative_main
from cvdiscovery.rate.curves import main as plot_rates_main
from cvdiscovery.workflow import main as workflow_main

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "TW"


def _load(name):
    with open(EXAMPLE_DIR / name) as fh:
        return yaml.safe_load(fh)


def _dump(config, path):
    with open(path, "w") as fh:
        yaml.safe_dump(config, fh)
    return str(path)


class TripleWellExampleTests(unittest.TestCase):
    def test_example_runs_on_a_short_slice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "tw_short.csv"
            pd.read_csv(EXAMPLE_DIR / "data" / "tw_10ns.csv.gz", nrows=20_000).to_csv(data, index=False)
            (root / "cv_sets.txt").write_text("x\n")
            model = root / "models" / "tw_xyz_patience20_best_model.pt"

            train = _load("01_train_vcn.yaml")
            train["train_vcn"].update(
                traj_fn_pattern=str(data), out_dir=str(model.parent), epochs=2
            )

            rates = _load("02_rates.yaml")
            for step in ("rate", "projected_rate"):
                rates[step].update(traj_fn_pattern=str(data), model_fn=str(model))
            rates["rate"]["out_dir"] = str(root / "rate")
            rates["rate"]["bootstrap"].update(block_sizes=[5000], n_replicates=2)
            rates["projected_rate"]["out_dir"] = str(root / "projected_rate")
            rates["generate"].update(
                clusters_path=str(root / "cv_sets.txt"), csv_out_dir=str(root / "cv_sets")
            )

            plot = _load("03_plot_rates.yaml")
            plot["output_dir"] = str(root / "figures")
            for key in ("reference", "reference2"):
                plot[key]["path"] = str(root / "rate" / "tw_reference_both_rate.csv")
            plot["hline"]["fit_results_path"] = str(root / "rate" / "tw_reference_both_fit_results.csv")
            plot["clusters"].update(
                range=[1, 1],
                data_path_template=str(root / "projected_rate" / "cluster_{i}_committor_rate.csv"),
                cvs_path_template=str(root / "cv_sets" / "tw_cvs_only_{i}.csv"),
            )

            with redirect_stdout(StringIO()):
                workflow_main(["train_vcn", _dump(train, root / "01.yaml")])
                workflow_main(["rate", _dump(rates, root / "02.yaml")])
                iterative_main([str(root / "02.yaml"), "--only", "projected_rate"])
                plot_rates_main(["--config", _dump(plot, root / "03.yaml")])

            for path in (
                model,
                root / "rate" / "tw_reference_both_rate.csv",
                root / "rate" / "tw_reference_both_fit_results.csv",
                root / "projected_rate" / "cluster_1_committor_rate.csv",
                root / "figures" / "tw_rates_slope.pdf",
                root / "figures" / "tw_convergence.csv",
            ):
                self.assertTrue(path.exists(), f"Missing expected output: {path}")
            fit = pd.read_csv(root / "rate" / "tw_reference_both_fit_results.csv")
            self.assertEqual(sorted(fit["method_col"]), ["C_B", "C_q"])
            self.assertIn("bootstrap_std_slope_ps_inv", fit.columns)


if __name__ == "__main__":
    unittest.main()
