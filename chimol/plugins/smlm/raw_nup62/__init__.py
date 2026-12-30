"""Pinned-range IO for the paper's genuine paired Nup96/Nup62 raw channels."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from ..sources import digest


def reproduce_csv(destination_dir):
    """Fetch complete selected MAT fields, export both colors, and verify them.

    Downloads bounded ranges rather than the whole 2.7 GB MATLAB file. Both
    colors retain their original raw coordinates, uncertainty and ROI IDs.
    Raw blinks are not falsely presented as the temporally grouped paper CSV.
    """
    root = Path(__file__).resolve().parent
    specification = root/"Nup62-cell1-extraction-source.json"
    config = json.loads(specification.read_text(encoding="utf-8"))
    directory = Path(destination_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory/"Nup96-Nup62-cell1_raw-channels1-2.csv"
    if target.is_file():
        if digest(target) != config["combined_expected_sha256"]:
            raise ValueError("Cached Nup62 raw export does not match the audited source")
        return target
    try:
        import h5py  # noqa: F401
    except ImportError as error:
        raise RuntimeError("Preparing the assigned Nup62 channel requires the optional h5py IO dependency") from error
    if shutil.which("curl") is None:
        raise RuntimeError("Preparing the Nup62 source requires curl for verified bounded HTTP ranges")
    result = subprocess.run(
        [sys.executable, str(root/"reproduce_nup96_nup62_raw.py.txt"),
         "--source-config", str(specification), "--output-dir", str(directory)],
        check=False,
    )
    if result.returncode or not target.is_file():
        raise RuntimeError("Verified Nup62 raw-channel preparation did not complete")
    if digest(target) != config["combined_expected_sha256"]:
        raise ValueError("Prepared Nup62 channel does not match the audited source")
    return target
