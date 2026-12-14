import os
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.bat import BAT
from itertools import combinations
from MDAnalysis.lib.distances import calc_bonds, calc_angles, calc_dihedrals, distance_array
from joblib import Parallel, delayed
import multiprocessing

# --- Calculator Registry ---

def _get_bat_labels(bat_instance):
    labels = []
    
    # 1. External Coordinates (first 6)
    labels.extend(["COM_X", "COM_Y", "COM_Z", "Phi", "Theta", "Omega"])
    
    # 2. Root Internal Coordinates (next 3)
    root_idx = bat_instance._root.indices
    i, j, k = root_idx[0], root_idx[1], root_idx[2]
    labels.append(f"Bond_{i}-{j}")
    labels.append(f"Bond_{j}-{k}")
    labels.append(f"Angle_{i}-{j}-{k}")
    
    # 3. Bonds for all torsions
    for t in bat_instance._torsions:
        labels.append(f"Bond_{t[0].index}-{t[1].index}")
        
    # 4. Angles for all torsions
    for t in bat_instance._torsions:
        labels.append(f"Angle_{t[0].index}-{t[1].index}-{t[2].index}")
        
    # 5. Dihedrals for all torsions
    for t in bat_instance._torsions:
        labels.append(f"Dihedral_{t[0].index}-{t[1].index}-{t[2].index}-{t[3].index}")
        
    return labels

def _process_frame_range_bat(topology, trajectory, labels, start, stop):
    """Worker function to process BAT labels for a slice of frames."""
    u = mda.Universe(topology, trajectory)
    results = []
    
    parsed = []
    for label in labels:
        parts = label.split('_')
        indices = [int(i) for i in parts[1].split('-')]
        parsed.append((parts[0], indices))

    for ts in u.trajectory[start:stop]:
        frame_vals = []
        for type_, idx in parsed:
            atoms = u.atoms[idx].positions
            if type_ == "Bond":
                val = np.linalg.norm(atoms[0] - atoms[1])
            elif type_ == "Angle":
                val = calc_angles(atoms[0], atoms[1], atoms[2])
            elif type_ == "Dihedral":
                val = calc_dihedrals(atoms[0], atoms[1], atoms[2], atoms[3])
            frame_vals.append(val)
        results.append(frame_vals)
    return results

def _calc_bat_parallel(u, atom_selections, n_jobs=-1):
    """Parallelized version of BAT coordinate calculation."""
    records = {}
    
    R = BAT(atom_selections)
    R._setup_frames(u.trajectory)
    labels = _get_bat_labels(R)[6:] 

    n_frames = len(u.trajectory)
    topology, trajectory = u.filename, u.trajectory.filename
    
    if n_jobs == -1:
        n_jobs = multiprocessing.cpu_count()

    chunk_size = int(np.ceil(n_frames / n_jobs))
    ranges = [(i, min(i + chunk_size, n_frames)) for i in range(0, n_frames, chunk_size)]

    print(f"Parallelizing BAT calculation over {n_jobs} cores...")
    parallel_results = Parallel(n_jobs=n_jobs)(
        delayed(_process_frame_range_bat)(topology, trajectory, labels, start, stop)
        for start, stop in ranges
    )
    
    bat_coor = np.array([frame for chunk in parallel_results for frame in chunk])

    periodic_bat_coor = []
    periodic_labels = []

    for i, label in enumerate(labels):
        if "Dihedral" in label or "Angle" in label:
            per_vals = bat_coor[:, i]
            periodic_bat_coor.append(np.sin(per_vals))
            periodic_bat_coor.append(np.cos(per_vals))
            periodic_labels.append(f"{label}_sin")
            periodic_labels.append(f"{label}_cos")
        elif "Bond" in label:
            periodic_bat_coor.append(bat_coor[:, i]*10)
            periodic_labels.append(label)
        else:
            periodic_bat_coor.append(bat_coor[:, i])
            periodic_labels.append(label)

    periodic_bat_coor = np.array(periodic_bat_coor)
    
    for label, val in zip(periodic_labels, periodic_bat_coor):
        records[label] = val
        
    return records

def _calc_bat(u, atom_selections):
    """
    Calculates the 3N-6 minimal internal coordinates using MDAnalysis BAT.
    """
    records = {}
    R = BAT(atom_selections)
    labels = _get_bat_labels(R)

    bat_coor = R.run().results.bat

    periodic_bat_coor = []
    periodic_labels = []

    for i, label in enumerate(labels):
        if "Dihedral" in label or "Angle" in label:
            per_vals = bat_coor[:, i]
            sin_vals = np.sin(per_vals)
            cos_vals = np.cos(per_vals)
            periodic_bat_coor.append(sin_vals)
            periodic_bat_coor.append(cos_vals)
            periodic_labels.append(f"{label}_sin")
            periodic_labels.append(f"{label}_cos")
        elif "Bond" in label:
            periodic_bat_coor.append(bat_coor[:, i]*10)
            periodic_labels.append(label)
        else:
            periodic_bat_coor.append(bat_coor[:, i])
            periodic_labels.append(label)

    periodic_bat_coor = np.array(periodic_bat_coor)
    for label, val in zip(periodic_labels[6:], periodic_bat_coor[6:, :]):
        records[label] = val
    return records

def _process_frame_range_pairs(topology, trajectory, dist_ndxs, dihedral_ndxs, start, stop):
    """Worker function: computes pair distances and dihedrals for a frame range."""
    u = mda.Universe(topology, trajectory)
    results = []

    for ts in u.trajectory[start:stop]:
        pos = u.atoms.positions
        frame_vals = []

        for i, j in dist_ndxs:
            diff = pos[i] - pos[j]
            frame_vals.append(np.linalg.norm(diff))

        for a, b, c, d in dihedral_ndxs:
            p = pos[[a, b, c, d]]
            b1 = p[1] - p[0]
            b2 = p[2] - p[1]
            b3 = p[3] - p[2]
            n1 = np.cross(b1, b2)
            n2 = np.cross(b2, b3)
            n1 /= np.linalg.norm(n1)
            n2 /= np.linalg.norm(n2)
            m1 = np.cross(n1, b2 / np.linalg.norm(b2))
            x = np.dot(n1, n2)
            y = np.dot(m1, n2)
            frame_vals.append(np.arctan2(y, x))

        results.append(frame_vals)

    return results


def _calc_pairs_diheds(u, atom_selections, n_jobs=-1):
    """Parallelized calculation of pairwise distances and dihedral angles."""
    records = {}

    dist_ndxs = list(combinations(atom_selections.indices.tolist(), 2))
    
    selected_atom_indices = set(atom_selections.indices)
    dihedral_ndxs = [
        dih for dih in atom_selections.dihedrals.indices.tolist()
        if all([ih in selected_atom_indices for ih in dih])
    ]

    dist_labels     = ["Dist_"     + "-".join(str(a) for a in ndx) for ndx in dist_ndxs]
    dihedral_labels = ["Dihedral_" + "-".join(str(a) for a in ndx) for ndx in dihedral_ndxs]
    labels = dist_labels + dihedral_labels

    n_frames = len(u.trajectory)
    topology, trajectory = u.filename, u.trajectory.filename

    if n_jobs == -1:
        n_jobs = multiprocessing.cpu_count()

    chunk_size = int(np.ceil(n_frames / n_jobs))
    ranges = [(i, min(i + chunk_size, n_frames)) for i in range(0, n_frames, chunk_size)]

    print(f"Parallelizing pairs/dihedrals calculation over {n_jobs} cores...")
    parallel_results = Parallel(n_jobs=n_jobs)(
        delayed(_process_frame_range_pairs)(topology, trajectory, dist_ndxs, dihedral_ndxs, start, stop)
        for start, stop in ranges
    )

    coor = np.array([frame for chunk in parallel_results for frame in chunk])

    periodic_coor   = []
    periodic_labels = []

    for i, label in enumerate(labels):
        vals = coor[:, i]
        if label.startswith("Dihedral_"):
            periodic_coor.append(np.sin(vals))
            periodic_coor.append(np.cos(vals))
            periodic_labels.append(f"{label}_sin")
            periodic_labels.append(f"{label}_cos")
        else:
            periodic_coor.append(vals)
            periodic_labels.append(label)

    for label, val in zip(periodic_labels, periodic_coor):
        records[label] = val

    return records


# ===========================================================================
# H-Bond Pairs Method
# ===========================================================================

# ---------------------------------------------------------------------------
# Donor / Acceptor classification
# ---------------------------------------------------------------------------
# role: "donor"    → carries a polar H, can only donate
#       "acceptor" → lone pair only, can only accept
#       "both"     → has a polar H *and* a lone pair (–OH, –SH, His ring N)

_SIDECHAIN_ROLES = {
    # ── Arginine ──────────────────────────────────────────────────────────
    "ARG": {"NE": "donor", "NH1": "donor", "NH2": "donor"},
    # ── Asparagine ────────────────────────────────────────────────────────
    "ASN": {"OD1": "acceptor", "ND2": "donor"},
    # ── Aspartate ─────────────────────────────────────────────────────────
    "ASP": {"OD1": "acceptor", "OD2": "acceptor"},
    # ── Cysteine  (thiol –SH: weak donor and acceptor) ────────────────────
    "CYS": {"SG": "both"},
    # ── Glutamate ─────────────────────────────────────────────────────────
    "GLU": {"OE1": "acceptor", "OE2": "acceptor"},
    # ── Glutamine ─────────────────────────────────────────────────────────
    "GLN": {"OE1": "acceptor", "NE2": "donor"},
    # ── Histidine – all common naming conventions / protonation states ─────
    "HIS": {"ND1": "both",     "NE2": "both"},
    "HID": {"ND1": "donor",    "NE2": "acceptor"},   # neutral, H on ND1
    "HIE": {"ND1": "acceptor", "NE2": "donor"},       # neutral, H on NE2
    "HIP": {"ND1": "donor",    "NE2": "donor"},       # protonated
    "HSD": {"ND1": "donor",    "NE2": "acceptor"},
    "HSE": {"ND1": "acceptor", "NE2": "donor"},
    "HSP": {"ND1": "donor",    "NE2": "donor"},
    # ── Lysine ────────────────────────────────────────────────────────────
    "LYS": {"NZ": "donor"},
    # ── Methionine (lone pair on S, no H attached) ────────────────────────
    "MET": {"SD": "acceptor"},
    # ── Serine ────────────────────────────────────────────────────────────
    "SER": {"OG": "both"},
    # ── Threonine ─────────────────────────────────────────────────────────
    "THR": {"OG1": "both"},
    # ── Tryptophan ────────────────────────────────────────────────────────
    "TRP": {"NE1": "donor"},
    # ── Tyrosine ──────────────────────────────────────────────────────────
    "TYR": {"OH": "both"},
}

_BACKBONE_DONORS    = {"N"}
_BACKBONE_ACCEPTORS = {"O", "OXT", "OT1", "OT2"}


def _get_hbond_role(atom) -> str | None:
    """Return 'donor', 'acceptor', 'both', or None for an MDAnalysis atom."""
    name    = atom.name
    resname = atom.resname.upper()
    if name in _BACKBONE_DONORS:
        return "donor"
    if name in _BACKBONE_ACCEPTORS:
        return "acceptor"
    return _SIDECHAIN_ROLES.get(resname, {}).get(name, None)


def _is_donor(role):    return role in ("donor",    "both")
def _is_acceptor(role): return role in ("acceptor", "both")


def _build_peptide_bond_exclusion(u: mda.Universe) -> set:
    """
    Frozensets {idx_N, idx_O} for backbone N–O pairs that form the peptide
    bond geometry (intra-residue and N(r)–O(r-1)).
    """
    excluded = set()
    residues = list(u.residues)
    for i, res in enumerate(residues):
        N_here = res.atoms.select_atoms("name N")
        O_here = res.atoms.select_atoms("name O OXT OT1 OT2")
        for n in N_here:
            for o in O_here:
                excluded.add(frozenset([n.index, o.index]))
        if i > 0:
            O_prev = residues[i - 1].atoms.select_atoms("name O OXT OT1 OT2")
            for n in N_here:
                for o in O_prev:
                    excluded.add(frozenset([n.index, o.index]))
    return excluded


def _process_frame_range_hbond(topology, trajectory, valid_di, valid_ai,
                                donor_indices, acceptor_indices,
                                cutoff, start, stop):
    """
    Worker: returns a list of (i, j) frozen-index pairs (sorted, smaller first)
    that come within *cutoff* Å in any frame of [start, stop).
    """
    u        = mda.Universe(topology, trajectory)
    donor_ag    = u.atoms[donor_indices]
    acceptor_ag = u.atoms[acceptor_indices]
    local_found = set()

    for ts in u.trajectory[start:stop]:
        box      = ts.dimensions
        dist_mat = distance_array(donor_ag.positions, acceptor_ag.positions, box=box)
        dists    = dist_mat[valid_di, valid_ai]
        hits     = dists <= cutoff
        for di, ai in zip(valid_di[hits], valid_ai[hits]):
            d_idx = donor_ag[di].index
            a_idx = acceptor_ag[ai].index
            local_found.add((min(d_idx, a_idx), max(d_idx, a_idx)))

    return list(local_found)


def _find_hbond_pairs(u, atom_selections,
                      cutoff: float = 3.5,
                      n_jobs: int   = -1,
                      output: str   = None):
    """
    Identify H-bond donor–acceptor pairs (backbone + sidechain N/O/S) that
    come within *cutoff* Å in at least one trajectory frame.

    The universe-wide donor/acceptor pools are used (not restricted to
    atom_selections) so that cross-region contacts are captured.  Pass
    atom_selections=None to search the full system.

    Returns
    -------
    records : dict  { "Dist_i-j": np.ndarray shape (n_frames,) }
        Distance time-series (Å) for every discovered H-bond pair.

    Side effect
    -----------
    If *output* is a file path the pair list is written in the format::

        selected_cv
        Dist_i-j
        ...
    """
    records = {}

    # ------------------------------------------------------------------
    # 1. Build donor / acceptor AtomGroups from the full universe
    # ------------------------------------------------------------------
    donor_list    = []
    acceptor_list = []
    for atom in u.atoms:
        role = _get_hbond_role(atom)
        if _is_donor(role):
            donor_list.append(atom.index)
        if _is_acceptor(role):
            acceptor_list.append(atom.index)

    donor_ag    = u.atoms[donor_list]
    acceptor_ag = u.atoms[acceptor_list]

    print(f"  Donor   atoms : {len(donor_ag)}")
    print(f"  Acceptor atoms: {len(acceptor_ag)}")

    if len(donor_ag) == 0 or len(acceptor_ag) == 0:
        raise ValueError(
            "No donor or acceptor atoms found. Verify atom names match "
            "the classification tables (N, O, OXT, SG, OG, NZ, …)."
        )

    # ------------------------------------------------------------------
    # 2. Peptide-bond exclusion
    # ------------------------------------------------------------------
    print("  Building peptide-bond exclusion set …")
    excluded = _build_peptide_bond_exclusion(u)
    print(f"    → {len(excluded)} backbone N–O peptide-bond pairs excluded")

    # ------------------------------------------------------------------
    # 3. Pre-filter: role compatibility + exclusion  (done once)
    # ------------------------------------------------------------------
    print("  Pre-filtering pairs by role compatibility …")
    donor_roles    = [_get_hbond_role(a) for a in donor_ag]
    acceptor_roles = [_get_hbond_role(a) for a in acceptor_ag]

    d_is_donor    = np.array([_is_donor(r)    for r in donor_roles],    dtype=bool)
    a_is_acceptor = np.array([_is_acceptor(r) for r in acceptor_roles], dtype=bool)

    # Outer product: valid role combination
    valid_mask = np.outer(d_is_donor, a_is_acceptor)

    # Remove self-pairs
    d_idx_arr = donor_ag.indices
    a_idx_arr = acceptor_ag.indices
    valid_mask &= ~(d_idx_arr[:, None] == a_idx_arr[None, :])

    # Remove peptide-bond exclusions (backbone N × backbone O only)
    for di in np.where(donor_ag.names == "N")[0]:
        for ai in np.where(np.isin(acceptor_ag.names,
                                   list(_BACKBONE_ACCEPTORS)))[0]:
            pair = frozenset([donor_ag[di].index, acceptor_ag[ai].index])
            if pair in excluded:
                valid_mask[di, ai] = False

    valid_di, valid_ai = np.where(valid_mask)
    print(f"    → {len(valid_di)} candidate pairs to scan")

    # ------------------------------------------------------------------
    # 4. Parallel frame scan
    # ------------------------------------------------------------------
    n_frames  = len(u.trajectory)
    topology  = u.filename
    trajectory = u.trajectory.filename

    if n_jobs == -1:
        n_jobs = multiprocessing.cpu_count()

    chunk_size = int(np.ceil(n_frames / n_jobs))
    ranges     = [(i, min(i + chunk_size, n_frames))
                  for i in range(0, n_frames, chunk_size)]

    print(f"  Parallelizing H-bond scan over {n_jobs} cores "
          f"({n_frames} frames, cutoff {cutoff} Å) …")

    parallel_results = Parallel(n_jobs=n_jobs)(
        delayed(_process_frame_range_hbond)(
            topology, trajectory,
            valid_di, valid_ai,
            donor_ag.indices, acceptor_ag.indices,
            cutoff, start, stop
        )
        for start, stop in ranges
    )

    # Union of all per-chunk found pairs
    found_pairs: set[tuple[int, int]] = set()
    for chunk in parallel_results:
        found_pairs.update(chunk)

    print(f"  Found {len(found_pairs)} H-bond candidate pairs.")

    # ------------------------------------------------------------------
    # 5. Compute distance time-series for each found pair
    # ------------------------------------------------------------------
    sorted_pairs = sorted(found_pairs)
    pair_labels  = [f"Dist_{i}-{j}" for i, j in sorted_pairs]

    print("  Computing distance time-series for found pairs …")
    n_pairs = len(sorted_pairs)
    dist_matrix = np.zeros((n_frames, n_pairs), dtype=np.float32)

    for ts_idx, ts in enumerate(u.trajectory):
        pos = u.atoms.positions
        for k, (i, j) in enumerate(sorted_pairs):
            dist_matrix[ts_idx, k] = np.linalg.norm(pos[i] - pos[j])

    for k, label in enumerate(pair_labels):
        records[label] = dist_matrix[:, k]

    # ------------------------------------------------------------------
    # 6. Optional file output  (same format as before)
    # ------------------------------------------------------------------
    if output is not None:
        with open(output, "w") as fh:
            fh.write("selected_cv\n")
            for label in pair_labels:
                fh.write(f"{label}\n")
        print(f"  Pair list written to: {output}")

    # ------------------------------------------------------------------
    # 7. Human-readable summary
    # ------------------------------------------------------------------
    limit = min(30, len(sorted_pairs))
    print(f"\n  Pair summary (first {limit} shown):")
    hdr = f"  {'Label':<22}  {'Donor':<32}  {'Acceptor':<32}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for i, j in sorted_pairs[:limit]:
        a_i, a_j   = u.atoms[i], u.atoms[j]
        role_i, role_j = _get_hbond_role(a_i), _get_hbond_role(a_j)
        if _is_donor(role_i) and _is_acceptor(role_j):
            d_at, a_at, d_r, a_r = a_i, a_j, role_i, role_j
        else:
            d_at, a_at, d_r, a_r = a_j, a_i, role_j, role_i
        d_str = f"{d_at.resname}{d_at.resid}:{d_at.name} [{d_r}]"
        a_str = f"{a_at.resname}{a_at.resid}:{a_at.name} [{a_r}]"
        print(f"  Dist_{i}-{j:<14}  {d_str:<32}  {a_str:<32}")
    if len(sorted_pairs) > limit:
        print(f"  … and {len(sorted_pairs) - limit} more pairs.")

    return records


# ------------------------------------------------------------------
# Internal Coordinate Specifications
# ------------------------------------------------------------------

INTERNAL_COORDINATE_SPECS = {
    "bonds": {
        "n_atoms": 2,
        "calculator": lambda pos: calc_bonds(pos[0], pos[1]),
        "periodic": False,
    },
    "angles": {
        "n_atoms": 3,
        "calculator": lambda pos: calc_angles(pos[0], pos[1], pos[2]),
        "periodic": True,
    },
    "dihedrals": {
        "n_atoms": 4,
        "calculator": lambda pos: calc_dihedrals(pos[0], pos[1], pos[2], pos[3]),
        "periodic": True,
    },
}

def _get_custom_internal_coordinates(u, config):
    """Compute internal coordinates based on configuration."""
    records = {}
    ic_config = config.get("internal_coordinates", {})

    for coord_type, specs in INTERNAL_COORDINATE_SPECS.items():
        entries = ic_config.get(coord_type, {})
        if not entries:
            continue

        for name, indices in entries.items():
            if len(indices) != specs["n_atoms"]:
                raise ValueError(
                    f"{coord_type} '{name}' expects "
                    f"{specs['n_atoms']} atoms, got {len(indices)}"
                )
            values = [
                specs["calculator"](u.atoms[indices].positions)
                for ts in u.trajectory
            ]
            values = np.asarray(values)
            if specs["periodic"]:
                records[name]            = values
                records[f"{name}_sin"]   = np.sin(values)
                records[f"{name}_cos"]   = np.cos(values)
            else:
                records[name] = values

    return records


# --- The Generalized Interface ---

def get_internal_coordinates(u, selected_atoms, method='bat_parallel', **kwargs):
    """
    Main entry point to fetch internal coordinates.

    Args:
        u             : MDAnalysis Universe
        selected_atoms: List of 0-based atom indices, or an MDA selection string.
                        Ignored by 'hbond_pairs' (full-system donor/acceptor
                        pools are used); pass None or any value.
        method        : 'bat_parallel' | 'bat' | 'pairs_diheds' | 'hbond_pairs'
        **kwargs      : Extra arguments forwarded to the specific calculator.

            hbond_pairs accepts:
                cutoff (float) – heavy-atom D···A distance cutoff in Å (default 3.5)
                n_jobs (int)   – parallel workers; -1 = all CPUs (default -1)
                output (str)   – optional path to write the pair-list text file

    Returns
    -------
    records : dict { label: np.ndarray(n_frames,) }
        For 'hbond_pairs': keys are "Dist_i-j", values are distance
        time-series in Å.
    """
    methods = {
        'bat_parallel' : _calc_bat_parallel,
        'bat'          : _calc_bat,
        'pairs_diheds' : _calc_pairs_diheds,
        'hbond_pairs'  : _find_hbond_pairs,
    }
    
    if method not in methods:
        raise ValueError(f"Unknown method '{method}'. Available: {list(methods.keys())}")
    
    print(f"--- Computing Internals using Method: {method.upper()} ---")

    if method == 'hbond_pairs':
        # atom_selections is not used; pass u directly with kwargs
        return methods[method](u, atom_selections=None, **kwargs)

    try:
        if isinstance(selected_atoms, str):
            atom_selections = u.select_atoms(selected_atoms)
        else:
            atom_selections = u.select_atoms(
                'index ' + ' '.join(map(str, selected_atoms))
            )
    except ValueError:
        print("'selected_atoms' should be an MDA selection string or a list "
              "of 0-based integer indices.")
        return {}

    return methods[method](u, atom_selections, **kwargs)
    # Each value is a distance time-series: records_hb["Dist_5-42"].shape → (n_frames,)