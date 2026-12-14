#!/usr/bin/env python3
"""Render paired cluster PDB/DCD files with a placeholder VMD template."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


PLACEHOLDERS = {
    "pdb": "__PDB__",
    "dcd": "__DCD__",
    "out": "__OUT__",
}


def cluster_prefix(path: Path) -> str:
    stem = path.stem
    match = re.match(r"^(cluster_\d+|noise)(?:_|$)", stem)
    if match:
        return match.group(1)

    for marker in (
        "_representative_frame_",
        "_medoid_frame_",
        "_random_",
    ):
        if marker in stem:
            return stem.split(marker, 1)[0]

    return stem


def discover_pairs(input_folder: Path) -> list[tuple[str, Path, Path]]:
    pdb_by_prefix: dict[str, list[Path]] = {}
    dcd_by_prefix: dict[str, list[Path]] = {}

    for pdb in sorted(input_folder.glob("*.pdb")):
        pdb_by_prefix.setdefault(cluster_prefix(pdb), []).append(pdb)
    for dcd in sorted(input_folder.glob("*.dcd")):
        dcd_by_prefix.setdefault(cluster_prefix(dcd), []).append(dcd)

    pairs = []
    for prefix in sorted(set(pdb_by_prefix) & set(dcd_by_prefix)):
        pdbs = pdb_by_prefix[prefix]
        dcds = dcd_by_prefix[prefix]
        if len(pdbs) > 1:
            print(f"Warning: multiple PDB files for {prefix}; using {pdbs[0]}", file=sys.stderr)
        if len(dcds) > 1:
            print(f"Warning: multiple DCD files for {prefix}; using {dcds[0]}", file=sys.stderr)
        pairs.append((prefix, pdbs[0], dcds[0]))

    missing_dcd = sorted(set(pdb_by_prefix) - set(dcd_by_prefix))
    missing_pdb = sorted(set(dcd_by_prefix) - set(pdb_by_prefix))
    for prefix in missing_dcd:
        print(f"Warning: no DCD pair found for {pdb_by_prefix[prefix][0]}", file=sys.stderr)
    for prefix in missing_pdb:
        print(f"Warning: no PDB pair found for {dcd_by_prefix[prefix][0]}", file=sys.stderr)

    return pairs


def fill_template(template: str, pdb: Path, dcd: Path, output_stem: Path) -> str:
    rendered = template
    rendered = rendered.replace(PLACEHOLDERS["pdb"], str(pdb.resolve()))
    rendered = rendered.replace(PLACEHOLDERS["dcd"], str(dcd.resolve()))
    rendered = rendered.replace(PLACEHOLDERS["out"], str(output_stem.resolve()))
    return rendered


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render paired PDB/DCD files by filling a VMD template."
    )
    parser.add_argument("vmd_template", help="VMD template containing __PDB__, __DCD__, and __OUT__.")
    parser.add_argument("input_folder", help="Folder containing paired PDB and DCD files.")
    parser.add_argument("output_folder", help="Folder where rendered TGA images and generated VMD scripts are written.")
    parser.add_argument("--vmd-bin", default="vmd", help="VMD executable. Default: vmd.")
    parser.add_argument(
        "--vmd-arg",
        action="append",
        default=[],
        help="Additional argument passed to VMD before '-e'. May be repeated.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write generated VMD scripts and print commands without running VMD.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    template_path = Path(args.vmd_template)
    input_folder = Path(args.input_folder)
    output_folder = Path(args.output_folder)

    if not template_path.exists():
        raise FileNotFoundError(f"VMD template not found: {template_path}")
    if not input_folder.is_dir():
        raise NotADirectoryError(f"Input folder not found: {input_folder}")

    output_folder.mkdir(parents=True, exist_ok=True)
    template = template_path.read_text()

    missing = [placeholder for placeholder in PLACEHOLDERS.values() if placeholder not in template]
    if missing:
        raise ValueError(f"Template is missing required placeholder(s): {missing}")

    pairs = discover_pairs(input_folder)
    if not pairs:
        raise ValueError(f"No paired PDB/DCD files found in {input_folder}")

    for prefix, pdb, dcd in pairs:
        output_stem = output_folder / prefix
        generated_vmd = output_folder / f"{prefix}.vmd"
        generated_vmd.write_text(fill_template(template, pdb, dcd, output_stem))

        command = [args.vmd_bin, *args.vmd_arg, "-e", str(generated_vmd)]
        print(" ".join(command))
        if not args.dry_run:
            subprocess.run(command, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
