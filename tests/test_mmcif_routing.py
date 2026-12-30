"""Which reader a large mmCIF goes to, and the fast parser's row integrity.

The streaming parser (`_parse_mmcif_fast`) is the gigastructure path: no
backbone trace, no hierarchy. Every mmCIF over 3 MB used to be sent to it first,
and it appended a row's columns one at a time -- so the first water or ligand
(`label_seq_id` = ".") raised half-way through a row, left the columns out of
step, and crashed at the end. Ordinary entries like 3J9M therefore reached the
full reader only by that accident, after paying for a wasted parse.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from chimol.core.settings.dirs import ENV_VAR
from chimol.io.structure import _parse_mmcif_fast, load_structure_payload

FIXTURE = Path(__file__).resolve().parent / "data" / "mmcif" / "1crn_water.cif"


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    # The fast parser memoises into the settings dir; keep it out of the user's.
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "settings"))


def _padded(tmp_path: Path, name: str, banner: str = "") -> Path:
    """The fixture past the 3 MB line, padded with a comment as a real big file is not."""
    path = tmp_path / name
    head = (f"# {banner}\n" if banner else "") + "#" + " " * 3_100_000 + "\n"
    path.write_text(head + FIXTURE.read_text())
    return path


def test_the_fast_parser_keeps_its_columns_in_step_past_a_water(tmp_path):
    path = tmp_path / "1crn_water.cif"
    shutil.copy(FIXTURE, path)
    payload = _parse_mmcif_fast(str(path))
    atoms = payload.atoms
    assert len(atoms) == len(payload.coords) == 328
    water = atoms[-1]
    assert water["res_name"] == "HOH"
    assert water["res_id"] == 101  # auth_seq_id, as label_seq_id is "."
    np.testing.assert_allclose(water["xyz"], [20.0, 5.0, 10.0])


def test_an_ordinary_large_entry_gets_the_full_reader(tmp_path):
    _structure, payload = load_structure_payload(_padded(tmp_path, "big_entry.cif"))
    assert payload.reader == "mmcif"
    # 46 residues: the water at the end is not a trace point (a leftover block
    # once appended each model's last coordinate as a bead).
    assert payload.trace_coords is not None and len(payload.trace_coords) == 46


def test_a_yasara_scene_keeps_the_streaming_parser(tmp_path):
    path = _padded(tmp_path, "pet_scene.cif", banner="YASARA 23.1 scene export")
    _structure, payload = load_structure_payload(path)
    assert payload.reader in ("mmcif_fast", "mmcif_snapshot")
    assert len(payload.coords) == 328
