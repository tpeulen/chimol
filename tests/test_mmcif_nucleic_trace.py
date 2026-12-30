"""mmCIF DNA/RNA chains get residues and a sequence, as PDB files already did.

The mmCIF reader traced CA atoms only: a DNA-only model loaded with no residues and no
sequence, and a protein-DNA complex listed only its amino acids.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chimol.io.atoms import empty_atoms
from chimol.io.export import write_mmcif
from chimol.io.structure import _parse_mmcif_backbone, _parse_pdb_backbone

DNA = Path(__file__).parent / "data" / "dna_fragment.pdb"


def _trace(payload):
    return [(str(c), int(i), str(n))
            for c, i, n in zip(payload.chain_ids, payload.res_ids, payload.res_names)]


@pytest.mark.parametrize("protein", [False, True])
def test_nucleotides_of_an_mmcif_file_are_residues(tmp_path, protein):
    dna = _parse_pdb_backbone(str(DNA))
    atoms, xyz, want = dna.atoms, np.asarray(dna.coords), _trace(dna)
    assert len(want) == 9
    if protein:
        ca = empty_atoms(6)
        ca["atom_name"], ca["res_name"], ca["chain"], ca["element"] = "CA", "HIS", "A", "C"
        ca["res_id"] = np.arange(1, 7)
        atoms = np.concatenate([ca, atoms])
        far = xyz.max(axis=0) + 40.0
        xyz = np.concatenate([far + np.outer(np.arange(6), [3.8, 0.0, 0.0]), xyz])
        want = [("A", i, "HIS") for i in range(1, 7)] + want
    write_mmcif(tmp_path / "dna.cif", atoms, xyz)
    payload = _parse_mmcif_backbone(str(tmp_path / "dna.cif"))
    assert _trace(payload) == want
    assert len(payload.trace_coords) == len(want)
