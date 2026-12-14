import numpy as np
from cvdiscovery.vcn.Histogram.histogram import HistogramScalar

def in_region(pos, region, cvs):
    """Check if the position is within a specified region."""
    for i, cv in enumerate(cvs):
        lo, hi = region[cv]
        if not (lo < pos[i] < hi):
            return False
    return True

def determine_AB_functor(cfg):
    """Returns a function to classify states (A/B/M) based on configuration."""
    sconf = cfg["states"]
    cvs = sconf["cvs"]

    if sconf.get("definition") == "mean_std":
        if not bool(sconf.get("periodic", True)):
            raise ValueError(
                "The mean_std state definition currently requires periodic sine/cosine CVs."
            )

        if len(cvs) == 0 or len(cvs) % 2 != 0:
            raise ValueError(
                "The mean_std state definition expects an alternating sin/cos column "
                f"for each angular CV; received {len(cvs)} columns."
            )

        for index in range(0, len(cvs), 2):
            sin_cv, cos_cv = str(cvs[index]), str(cvs[index + 1])
            if (
                not sin_cv.endswith("_sin")
                or not cos_cv.endswith("_cos")
                or sin_cv[:-4] != cos_cv[:-4]
            ):
                raise ValueError(
                    "The mean_std state definition requires CVs ordered as "
                    "<dihedral>_sin, <dihedral>_cos for every angular CV; "
                    f"received {sin_cv!r}, {cos_cv!r}."
                )

        n_cvs = len(cvs) // 2
        centers_A = np.asarray(sconf["center_A"], dtype=float)
        centers_B = np.asarray(sconf["center_B"], dtype=float)
        std_A = np.asarray(sconf["std_A"], dtype=float)
        std_B = np.asarray(sconf["std_B"], dtype=float)
        sd_range = float(sconf.get("sd_range", 2))

        for name, values in {
            "center_A": centers_A,
            "center_B": centers_B,
            "std_A": std_A,
            "std_B": std_B,
        }.items():
            if values.ndim != 1 or len(values) != n_cvs:
                raise ValueError(
                    "The mean_std state definition expects one value per angular CV: "
                    f"{name} has length {len(values)}, expected {n_cvs}."
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"The mean_std state definition requires finite {name} values.")

        if np.any(std_A < 0) or np.any(std_B < 0):
            raise ValueError("The mean_std state definition requires non-negative standard deviations.")
        if not np.isfinite(sd_range) or sd_range <= 0:
            raise ValueError("The mean_std state definition requires sd_range > 0.")

        def determine_mean_std_state(pos):
            pos = np.asarray(pos, dtype=float).reshape(-1)
            expected_values = 2 * n_cvs
            if len(pos) != expected_values:
                raise ValueError(
                    "The mean_std state definition expects "
                    f"{expected_values} sine/cosine values for {n_cvs} angular CVs, "
                    f"but received {len(pos)}."
                )

            # The dataset stores each angular CV as sin, cos.  Recover the
            # legacy angle before applying its angular center/std criterion.
            theta = np.arctan2(pos[0::2], pos[1::2])
            delta_A = (theta - centers_A + np.pi) % (2.0 * np.pi) - np.pi
            delta_B = (theta - centers_B + np.pi) % (2.0 * np.pi) - np.pi

            if np.all(np.abs(delta_A) <= sd_range * std_A):
                return "A"
            elif np.all(np.abs(delta_B) <= sd_range * std_B):
                return "B"
            return "M"

        return determine_mean_std_state

    threshold = sconf.get("energy_threshold", None)

    # Potential energy setup (if applicable)
    potential = None
    if threshold is not None:
        potential = HistogramScalar()
        with open(cfg["energy_landscape_file"], "r") as f:
            potential.read_from_stream(f)
        potential.data -= np.min(potential.data)

    regions = {
        "A": sconf["region_A"]["ranges"],
        "B": sconf["region_B"]["ranges"],
    }

    def determine_AB(pos):
        for label, region in regions.items():
            if in_region(pos, region, cvs):
                # Energy check only if threshold exists
                if threshold is None or potential[pos] < threshold:
                    return label
        return "M"

    return determine_AB
