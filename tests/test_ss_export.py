"""Secondary structure survives `save`: HELIX/SHEET in PDB, _struct_conf/_struct_sheet_range in mmCIF.

Before this, `load x.pdb; dss; save y.pdb` wrote atoms and nothing else, so the
assignment -- the depositor's or `dss`'s -- was lost the moment it left the
viewer. And a deposited file's own records were only honoured on the structure
factory route; the payload route every factory-less load takes computed its own.

The round-trip tests use an assignment `dss` could not have produced (a helix
`alter`-ed onto coil residues), so a reload that recomputed instead of reading
the records fails them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PDB = ROOT / "chimol" / "data" / "demos" / "148l.pdb"  # T4 lysozyme: helices and strands, chains E and S


@pytest.fixture()
def session():
    from chimol.agent import Session

    s = Session(gpu=False)
    yield s


def _run(s, *lines):
    for line in lines:  # one command per run: alter/iterate take the rest of the line
        r = s.run(line)
        assert r.ok, (line, r.errors)
    return r


def _state(s, name):
    viewer = s.cmd.window.viewer
    for obj in viewer.list_objects():
        if obj.get("name") == name:
            return viewer.objects.get(str(obj["id"])).state
    raise KeyError(name)


def _ss_by_residue(state):
    return {
        (str(c).strip(), int(r)): str(code)
        for c, r, code in zip(state.residue_chain_ids, state.residue_ids, state.secondary_structure)
    }


def _altered(session):
    """148L after `dss`, with a helix put where `dss` finds none."""
    _run(session, f"load {PDB}, t4", "dss")
    before = _ss_by_residue(_state(session, "t4"))
    coil = [k for k, v in before.items() if v == "C" and k[0] == "E"]
    run = next(  # three consecutive coil residues of chain E
        k for k in coil if (k[0], k[1] + 1) in coil and (k[0], k[1] + 2) in coil
    )
    _run(session, f"alter t4 and chain E and resi {run[1]}-{run[1] + 2}, ss='H'")
    held = _ss_by_residue(_state(session, "t4"))
    assert {held[(run[0], run[1] + i)] for i in range(3)} == {"H"}
    assert "H" in held.values() and "E" in held.values()
    return held


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
def test_save_and_load_round_trips_the_assignment(session, tmp_path, suffix):
    held = _altered(session)
    out = tmp_path / f"t4{suffix}"
    _run(session, f"save {out}, t4", f"load {out}, back")
    back = _ss_by_residue(_state(session, "back"))
    # Every residue the original held reads back with its code. The reloaded
    # residue table may be a superset: chain S's hetero residues come back as
    # ATOM records and join the trace -- as coil, which is checked too.
    assert {k: back.get(k) for k in held} == held
    assert {v for k, v in back.items() if k not in held} <= {"C"}


def test_pdb_records_are_in_pdb_columns(session, tmp_path):
    _altered(session)
    out = tmp_path / "t4.pdb"
    _run(session, f"save {out}, t4")
    lines = out.read_text().splitlines()
    first_atom = next(i for i, ln in enumerate(lines) if ln.startswith(("ATOM", "HETATM")))
    helix = [ln for ln in lines if ln.startswith("HELIX ")]
    sheet = [ln for ln in lines if ln.startswith("SHEET ")]
    assert helix and sheet
    assert all(lines.index(ln) < first_atom for ln in helix + sheet)
    h = helix[0]
    # serNum 8-10, initResName 16-18, initChainID 20, initSeqNum 22-25,
    # endResName 28-30, endChainID 32, endSeqNum 34-37, class 39-40, length 72-76
    assert int(h[7:10]) == 1 and h[19] == "E" and h[31] == "E"
    assert h[15:18].strip().isalpha() and h[27:30].strip().isalpha()
    lo, hi = int(h[21:25]), int(h[33:37])
    assert hi >= lo and int(h[38:40]) == 1 and int(h[71:76]) == hi - lo + 1
    e = sheet[0]
    # strand 8-10, sheetID 12-14, numStrands 15-16, init 18-20/22/23-26, end 29-31/33/34-37, sense 39-40
    assert e[21] == "E" and e[32] == "E" and int(e[14:16]) == 1 and int(e[38:40]) == 0
    assert int(e[33:37]) >= int(e[22:26])


def test_mmcif_carries_struct_conf_and_sheet_range_and_chains(session, tmp_path):
    held = _altered(session)
    out = tmp_path / "t4.cif"
    _run(session, f"save {out}, t4")
    text = out.read_text()
    assert "_struct_conf.conf_type_id" in text and "\nHELX_P HELX_P1 " in text
    assert "_struct_sheet_range.beg_label_seq_id" in text

    from chimol.io.mmcif_ss import parse_mmcif_secondary_structure

    records = parse_mmcif_secondary_structure(out)
    assert records == {k: v for k, v in held.items() if v in ("H", "E")}

    # the chains come back named: keyed on (chain, residue), the SS depends on it
    _run(session, f"load {out}, back")
    assert set(map(str, _state(session, "back").residue_chain_ids)) == {"E", "S"}


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
def test_no_secondary_structure_writes_no_records(session, tmp_path, suffix):
    _run(session, f"load {PDB}, t4", "alter t4, ss='L'")
    out = tmp_path / f"none{suffix}"
    _run(session, f"save {out}, t4")
    text = out.read_text()
    assert "HELIX" not in text and "SHEET" not in text
    assert "_struct_conf" not in text and "_struct_sheet" not in text


def test_writers_without_a_mapping_write_no_records(tmp_path):
    from chimol.io.atoms import empty_atoms
    from chimol.io.export import write_mmcif, write_pdb

    atoms = empty_atoms(2)
    atoms["atom_name"] = ["CA", "CA"]
    atoms["res_name"] = ["ALA", "GLY"]
    atoms["chain"] = ["A", "A"]
    atoms["res_id"] = [1, 2]
    xyz = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]])
    write_pdb(tmp_path / "a.pdb", atoms, xyz)
    write_mmcif(tmp_path / "a.cif", atoms, xyz)
    assert "HELIX" not in (tmp_path / "a.pdb").read_text()
    assert "_struct_conf" not in (tmp_path / "a.cif").read_text()

    write_pdb(tmp_path / "b.pdb", atoms, xyz, secondary_structure={("A", 1): "H", ("A", 2): "E"})
    from chimol.io.structure import parse_pdb_secondary_structure

    assert parse_pdb_secondary_structure(tmp_path / "b.pdb") == {("A", 1): "H", ("A", 2): "E"}


def test_iterate_and_select_agree_on_ss_with_offset_numbering(session, tmp_path):
    """`ss` in iterate, and `select ss` keyed on residue identity, not position.

    The selection read residue *numbers* as positions in the per-residue
    array; on a chain starting at 101 every code was shifted.
    """
    _run(session, f"load {PDB}, t4", "dss")
    state = _state(session, "t4")
    from chimol.io.export import write_pdb

    atoms = state.atoms.copy()
    atoms["res_id"] = atoms["res_id"] + 100
    shifted = tmp_path / "shifted.pdb"
    write_pdb(shifted, atoms, np.asarray(atoms["xyz"], dtype=float))
    _run(session, f"load {shifted}, sh", "dss")

    s = session
    _run(s, "iterate sh, stored.setdefault('ss', []).append(ss)")
    letters = s.cmd._stored["ss"]
    assert set(letters) <= {"H", "S", "L", ""} and "H" in letters and "S" in letters
    for code in ("H", "S"):
        r = s.run(f"count_atoms sh and ss {code}")
        assert r.ok and r.value == letters.count(code), code
