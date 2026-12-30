"""The sparse DSSP path gives the dense one's answer, bit for bit, and scales.

`_assign_over_segments` used to build the full L x L hydrogen-bond map and
unfold it nine-fold for the bridge search; `_backbone_record` scanned every atom
once per CA. On 3J9M (13,077 residues, 158k atoms) that was 21 s + 85 s, and a
5-residue chain segment then crashed the helix step, so the ribosome got no
secondary structure at all. The oracle here is the dense path, kept verbatim in
`ss.py` (`_pydssp_get_hbond_map`, `_helix_from_hbmap`, `_strand_from_hbmap`) and
driven the way the old `_assign_over_segments` drove it.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

import chimol
from chimol.analysis import ss
from chimol.io.atoms import empty_atoms

DEMOS = Path(chimol.__file__).resolve().parent / "data" / "demos"


def _read_pdb(path: Path) -> np.ndarray:
    rows = [ln for ln in path.read_text(errors="ignore").splitlines()
            if ln.startswith(("ATOM", "HETATM"))]
    atoms = empty_atoms(len(rows))
    atoms["atom_name"] = [ln[12:16].strip() for ln in rows]
    atoms["res_name"] = [ln[17:20].strip() for ln in rows]
    atoms["chain"] = [ln[21] for ln in rows]
    atoms["res_id"] = [int(ln[22:26]) for ln in rows]
    atoms["xyz"] = [[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in rows]
    return atoms


def _reference_backbone(atoms: np.ndarray):
    """The per-CA scan `_backbone_record` replaced: first N, C, O of the residue."""
    text = np.char.strip(atoms["atom_name"].astype(str))
    chains = atoms["chain"].astype(str)
    res = atoms["res_id"]
    coords, slots = [], []
    for slot, row in enumerate(np.nonzero(text == "CA")[0]):
        same = (res == res[row]) & (chains == chains[row])
        idx = [np.nonzero(same & (text == name))[0] for name in ("N", "C", "O")]
        if any(i.size == 0 for i in idx):
            continue
        coords.append([atoms["xyz"][idx[0][0]], atoms["xyz"][row],
                       atoms["xyz"][idx[1][0]], atoms["xyz"][idx[2][0]]])
        slots.append(slot)
    return np.asarray(coords, dtype=float), np.asarray(slots)


def _dense_codes(record) -> np.ndarray:
    """The old `_assign_over_segments`: dense map, dense helix, dense bridges."""
    coords, segments = record.coords, record.segments
    n = coords.shape[0]
    can = record.donor.copy()
    for start, _ in segments:
        can[start] = False
    hbmap = ss._pydssp_get_hbond_map(coords[None], donor_mask=can.astype(float)).transpose(0, 2, 1)
    helix = np.zeros(n, dtype=bool)
    for start, stop in segments:
        if stop - start >= 6:  # the dense helper mis-sizes a 5-residue block
            helix[start:stop] = ss._helix_from_hbmap(hbmap[:, start:stop, start:stop])[0]
    link = np.zeros(max(n - 1, 0), dtype=bool)
    for start, stop in segments:
        link[start:stop - 1] = True
    strand = ss._strand_from_hbmap(hbmap, triple_ok=link[:-1] & link[1:])[0]
    codes = np.full(n, "C", dtype="U1")
    codes[helix] = "H"
    codes[strand & ~helix] = "E"
    for start, stop in segments:
        codes[start:stop] = ss.tidy_ss_runs(codes[start:stop].tolist())
    return codes


def _assembly(atoms: np.ndarray, copies: int, spacing: float = 25.0) -> np.ndarray:
    """``copies`` of ``atoms`` on a grid, packed close enough to make inter-copy
    pairs, each copy its own chain."""
    side = int(np.ceil(copies ** (1 / 3)))
    parts = []
    for k in range(copies):
        part = atoms.copy()
        offset = spacing * np.array([k % side, (k // side) % side, k // (side * side)])
        part["xyz"] = part["xyz"] + offset
        part["chain"] = chr(ord("A") + k % 26) + chr(ord("a") + k // 26)
        parts.append(part)
    return np.concatenate(parts)


@pytest.fixture(scope="module")
def t4l():
    return _read_pdb(DEMOS / "148l.pdb")


@pytest.mark.parametrize("name", ["148l.pdb", "t4l_3gun.pdb", "topol.pdb"])
def test_backbone_record_matches_the_per_ca_scan(name):
    atoms = _read_pdb(DEMOS / name)
    rng = np.random.default_rng(3)
    for sample in (atoms, atoms[rng.permutation(len(atoms))]):  # residues need not be contiguous
        record = ss._backbone_record(sample)
        coords, slots = _reference_backbone(sample)
        np.testing.assert_array_equal(record.coords, coords)
        np.testing.assert_array_equal(record.slots, slots)


@pytest.mark.parametrize("name", ["148l.pdb", "t4l_3gun.pdb", "topol.pdb"])
def test_sparse_pairs_are_the_dense_map(name):
    record = ss._backbone_record(_read_pdb(DEMOS / name))
    can = record.donor.copy()
    for start, _ in record.segments:
        can[start] = False
    dense = ss._pydssp_get_hbond_map(record.coords[None], donor_mask=can.astype(float))
    dense = dense.transpose(0, 2, 1)[0] > 0.0
    acceptor, donor = ss._hbond_pairs(record.coords, can)
    sparse = np.zeros_like(dense)
    sparse[acceptor, donor] = True
    assert dense.any()
    np.testing.assert_array_equal(sparse, dense)


def test_codes_match_the_dense_path_on_an_assembly(t4l):
    # 8 copies close enough that copies pair across chains: the bridge search
    # is global, the helix search per segment, and both must agree.
    atoms = _assembly(t4l, 8)
    record = ss._backbone_record(atoms)
    codes = ss._assign_over_segments(record)
    np.testing.assert_array_equal(codes, _dense_codes(record))
    assert {"H", "E"} <= set(codes.tolist())


def test_search_radius_drops_only_pairs_that_cannot_bond():
    # Random C=O / N-H dipoles placed just beyond the radius never reach the cutoff.
    rng = np.random.default_rng(11)
    d_co = 1.23
    radius = ss._hbond_search_radius(d_co, ss.DEFAULT_CUTOFF)
    assert 8.0 < radius < 16.0

    def unit(k):
        v = rng.normal(size=(k, 3))
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    k = 200_000
    n = np.zeros((k, 3))
    h = n + ss._NH_LENGTH * unit(k)
    o = unit(k) * (radius + 1e-6)
    c = o + d_co * unit(k)
    e = ss.CONST_Q1Q2 * ss.CONST_F * (
        1 / np.linalg.norm(o - n, axis=1) + 1 / np.linalg.norm(c - h, axis=1)
        - 1 / np.linalg.norm(o - h, axis=1) - 1 / np.linalg.norm(c - n, axis=1)
    )
    assert e.min() >= ss.DEFAULT_CUTOFF


def test_a_five_residue_segment_no_longer_drops_the_whole_assignment(t4l):
    # Cut residues 20-24 out as their own chain: a 5-residue segment, which the
    # dense helix step mis-sized and raised on -- and the raise was caught, so
    # the structure got no secondary structure at all.
    atoms = t4l.copy()
    piece = (atoms["res_id"] >= 20) & (atoms["res_id"] <= 24)
    atoms["chain"][piece] = "Z"
    atoms = np.concatenate([atoms[~piece], atoms[piece]])
    record = ss._backbone_record(atoms)
    assert 5 in [stop - start for start, stop in record.segments]
    n_res = int(np.count_nonzero(np.char.strip(atoms["atom_name"].astype(str)) == "CA"))
    codes = ss.assign_ss_c3_from_atoms(atoms, n_res, verbose=False)
    assert codes is not None and codes.count("H") > 50


def test_a_ten_thousand_residue_assembly_is_quick(t4l):
    # 64 copies of T4L: 10,688 residues. The dense path needed ~1 GB per map
    # array and minutes; the sparse one is well under a second on a laptop.
    atoms = _assembly(t4l, 64, spacing=45.0)
    n_res = int(np.count_nonzero(np.char.strip(atoms["atom_name"].astype(str)) == "CA"))
    start = time.perf_counter()
    codes = ss.assign_ss_c3_from_atoms(atoms, n_res, verbose=False)
    elapsed = time.perf_counter() - start
    assert codes is not None and len(codes) == n_res
    assert elapsed < 5.0, f"secondary structure of {n_res} residues took {elapsed:.1f} s"
