"""The labelling tools read the first model of a PDB file.

The models of an NMR ensemble are alternatives. All of them used to be read as one structure, so the
volume of a dye was cut by atoms of every model.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

from chimol.plugins.labelling import av, models

LINE = "ATOM  {n:5d}  {name:<3s} ALA A{res:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {name:.1s}\n"


def _atoms(shift: float) -> list[str]:
    lines = []
    for res in range(1, 4):
        for k, name in enumerate(("N", "CA", "C", "O", "CB")):
            lines.append(LINE.format(n=len(lines) + 1, name=name, res=res, x=3.8 * res + 0.6 * k, y=shift + 0.7 * k, z=shift))
    return lines


@pytest.fixture(params=["with ENDMDL", "without ENDMDL"])
def files(request, tmp_path):
    """The first model alone, and the same model followed by another, 9 A away."""
    end = ["ENDMDL\n"] if request.param == "with ENDMDL" else []
    one, two = tmp_path / "one.pdb", tmp_path / "two.pdb"
    one.write_text("".join(_atoms(0.0) + ["END\n"]), encoding="utf-8")
    two.write_text("".join(["MODEL        1\n", *_atoms(0.0), *end, "MODEL        2\n", *_atoms(9.0), *end, "END\n"]),
                   encoding="utf-8")
    return str(one), str(two)


def test_the_records_are_those_of_the_first_model(files):
    one, two = files
    assert len(av._cached_pdb_records(one)) == 15
    assert av._cached_pdb_records(two) == av._cached_pdb_records(one)


def test_the_obstacles_without_imp_are_those_of_the_first_model(files):
    one, two = files
    np.testing.assert_array_equal(av._load_structure_with_imp_table(two, 1.0), av._load_structure_with_imp_table(one, 1.0))


def test_the_copy_without_the_side_chain_holds_the_first_model(files):
    one, two = files
    kept = [av._cached_pdb_records(av._stripped_pdb_for(path, "A", 2, "CA")) for path in (one, two)]
    assert kept[0] == kept[1] and 0 < len(kept[1]) < 15


def test_the_rotamers_meet_the_first_model(files):
    one, two = files
    for ours, theirs in zip(models._read_pdb_atoms(two), models._read_pdb_atoms(one)):
        np.testing.assert_array_equal(ours, theirs)


def test_a_volume_is_that_of_the_first_model(files, monkeypatch):
    """The numpy backend, as on a computer without IMP and without LabelLib."""
    for name in ("IMP", "IMP.bff", "LabelLib"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(av, "_BACKENDS", [])
    monkeypatch.setattr(av, "_ACTIVE", "auto")
    monkeypatch.setattr(av, "_IMP_BFF_ABSENT", None)
    monkeypatch.setattr(av, "_FALLBACK_WARNED", False)
    position = {"chain_identifier": "A", "residue_seq_number": 2, "atom_name": "CB", "linker_length": 12.0,
                "linker_width": 2.0, "radius1": 2.0, "simulation_grid_resolution": 1.0, "simulation_type": "AV1"}
    found = [models.compute_positions(path, dict(position)) for path in files]
    assert len(found[0].points) > 100
    np.testing.assert_array_equal(found[0].points, found[1].points)


def test_a_file_without_models_is_read_to_its_end(tmp_path):
    lines = ["HEADER\n", *_atoms(0.0), "TER\n", *_atoms(9.0), "END\n"]
    assert list(av.first_model_lines(lines)) == lines
