"""PRD-130 L1: a container's coarse levels are surfels, not pills.

A cell-scale model is a membrane carrying proteins. Its coarse stand-ins used
to be octree cells grown in all three axes -- pills on a grid -- with one
colour per cell, so a protein's corner and the membrane under it became one
grey-or-coloured blob. The container format v7 fits each level as:

* stand-ins **of one colour class** (a protein speck keeps its colour);
* **flat** where the geometry is flat: the thin axis -- the stored normal --
  is not inflated, so a membrane patch is a disc lying in the membrane;
* off the octree **grid**: k-means refines the cell seeds.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render.chm import (
    CHM_VERSION, CHUNK_GAUSS_ROW, ChmIndex, ChunkResidency, build_chm,
)


def _membrane(seed=4):
    """A gently curved sheet of grey beads studded with coloured proteins."""
    rng = np.random.default_rng(seed)
    n = 60_000
    x = rng.uniform(-600, 600, n)
    y = rng.uniform(-600, 600, n)
    z = 0.0004 * (x * x - y * y) + rng.normal(0.0, 3.0, n)
    coords = np.column_stack([x, y, z])
    rgba = np.tile([0.8, 0.8, 0.8, 1.0], (n, 1))
    # 120 proteins: tight blobs of 60 beads standing on the sheet.
    centres = coords[rng.choice(n, 120, replace=False)]
    palette = np.array([[0.2, 0.4, 0.8, 1.0], [0.9, 0.5, 0.1, 1.0], [0.3, 0.7, 0.3, 1.0]])
    prot = []
    prot_col = []
    for i, c in enumerate(centres):
        prot.append(c + rng.normal(0.0, 12.0, (60, 3)) + [0, 0, 20])
        prot_col.append(np.tile(palette[i % 3], (60, 1)))
    coords = np.concatenate([coords, *prot])
    rgba = np.concatenate([rgba, *prot_col])
    return coords, np.full(len(coords), 6.0), rgba


@pytest.fixture(scope="module")
def sheet(tmp_path_factory):
    coords, radii, rgba = _membrane()
    path = build_chm(coords, radii, rgba, None,
                     tmp_path_factory.mktemp("surfel") / "sheet.chm.pto",
                     levels=4, chunk_atoms=4096)
    index = ChmIndex.open(path)
    yield index
    index.close()


def _level_rows(index, level):
    res = ChunkResidency(index, 256 << 20)
    table = index.table
    out = []
    for cid in np.flatnonzero(np.asarray(table["level"]) == level):
        rows = np.frombuffer(res.rows(int(cid)), dtype=CHUNK_GAUSS_ROW)
        lo, hi = float(table["r_min"][cid]), float(table["r_max"][cid])
        sigma = lo + rows["scale"][:, :3].astype(np.float64) / 65535.0 * (hi - lo)
        out.append((sigma, rows["rgba"].astype(np.float64) / 255.0))
    sigma = np.concatenate([o[0] for o in out])
    colour = np.concatenate([o[1] for o in out])
    return sigma, colour


def test_the_format_is_v7(sheet):
    assert CHM_VERSION == 7
    assert int(sheet.meta["version"]) == 7


def _specks(tmp_path, n_proteins=200):
    """A dense grey sheet with small coloured proteins (12 beads) lying in it."""
    rng = np.random.default_rng(21)
    n = 80_000
    coords = np.column_stack([rng.uniform(-700, 700, n), rng.uniform(-700, 700, n),
                              rng.normal(0.0, 4.0, n)])
    rgba = np.tile([0.8, 0.8, 0.8, 1.0], (n, 1))
    centres = np.column_stack([rng.uniform(-650, 650, n_proteins),
                               rng.uniform(-650, 650, n_proteins),
                               np.zeros(n_proteins)])
    palette = np.array([[0.2, 0.4, 0.8, 1.0], [0.9, 0.5, 0.1, 1.0], [0.3, 0.7, 0.3, 1.0]])
    prot = np.concatenate([c + rng.normal(0.0, 4.0, (12, 3)) for c in centres])
    prot_col = np.repeat(palette[np.arange(n_proteins) % 3], 12, axis=0)
    coords = np.concatenate([coords, prot])
    rgba = np.concatenate([rgba, prot_col])
    path = build_chm(coords, np.full(len(coords), 6.0), rgba, None,
                     tmp_path / "specks.chm.pto", levels=4, chunk_atoms=4096)
    return ChmIndex.open(path), centres, palette[np.arange(n_proteins) % 3]


def _level_centres(index, level):
    res = ChunkResidency(index, 256 << 20)
    table = index.table
    xyz, col = [], []
    for cid in np.flatnonzero(np.asarray(table["level"]) == level):
        rows = np.frombuffer(res.rows(int(cid)), dtype=CHUNK_GAUSS_ROW)
        xyz.append(np.asarray(table["anchor"][cid]) + rows["dpos"][:, :3].astype(np.float64)
                   * float(table["pos_scale"][cid]))
        col.append(rows["rgba"][:, :3].astype(np.float64) / 255.0)
    return np.concatenate(xyz), np.concatenate(col)


def test_a_protein_speck_keeps_a_stand_in_of_its_own_colour(tmp_path):
    """A small protein in the membrane is not averaged away into the grey.

    The v6 cells held whatever the octree put together, and a cell of forty
    membrane beads and twelve protein beads drew one grey stand-in: at the
    coarse levels the proteins -- the thing a reader looks for -- were gone.
    """
    index, centres, colours = _specks(tmp_path)
    try:
        for level in (1, 2):
            xyz, col = _level_centres(index, level)
            kept = 0
            for centre, colour in zip(centres, colours):
                near = np.linalg.norm(xyz - centre, axis=1) < 40.0
                same = np.linalg.norm(col - colour[:3], axis=1) < 0.05
                kept += bool(np.any(near & same))
            # Level 1 stands for a few atoms a row and keeps (nearly) every
            # protein. Above it a protein that is a single row of the level
            # below joins its cell's main colour: that floor is what makes a
            # level decimate when a model is coloured atom by atom.
            assert kept >= (0.95 if level == 1 else 0.70) * len(centres), (level, kept, len(centres))
    finally:
        index.close()


def test_no_stand_in_mixes_a_protein_with_the_membrane(sheet):
    """Every coarse stand-in's colour is one of the model's colours."""
    for level in (1, 2):
        _sigma, colour = _level_rows(sheet, level)
        palette = np.array([[0.8, 0.8, 0.8], [0.2, 0.4, 0.8], [0.9, 0.5, 0.1], [0.3, 0.7, 0.3]])
        nearest = np.min(np.linalg.norm(colour[:, None, :3] - palette[None], axis=2), axis=1)
        # A mixed stand-in lands between grey and a protein colour.
        assert np.quantile(nearest, 0.99) < 0.03, (level, np.quantile(nearest, 0.99))


def test_a_leaves_only_v6_container_still_opens(tmp_path, monkeypatch):
    """v7 changed only the coarse levels: the shipped leaves-only SMLM file reads."""
    from chimol.render import chm

    coords, radii, rgba = _membrane()
    monkeypatch.setattr(chm, "CHM_VERSION", 6)
    old = build_chm(coords[:5000], radii[:5000], rgba[:5000], None,
                    tmp_path / "leaves.chm.pto", levels=1)
    deep = build_chm(coords, radii, rgba, None, tmp_path / "deep.chm.pto",
                     levels=3, chunk_atoms=4096)
    monkeypatch.undo()
    ChmIndex.open(old).close()
    with pytest.raises(ValueError, match="rebuild"):
        ChmIndex.open(deep)


def test_a_parent_never_outgrows_one_pooled_chunk(tmp_path, monkeypatch):
    """The colour split adds rows the level's shift did not count; a parent
    past `MAX_PARENT_ROWS` would leave the GPU pool for every frame it is in
    (the presynapse's v7 root came out at 65,914 rows), so it is regrouped."""
    from chimol.render import chm

    index, _centres, _colours = _specks(tmp_path)
    table = index.table
    counts = np.asarray(table["count"])[np.asarray(table["level"]) >= 1]
    index.close()
    cap = int(counts.max()) - 1
    monkeypatch.setattr(chm, "MAX_PARENT_ROWS", cap)
    (tmp_path / "capped").mkdir()
    capped, _c, _k = _specks(tmp_path / "capped")
    try:
        t = capped.table
        assert int(np.asarray(t["count"])[np.asarray(t["level"]) >= 1].max()) <= cap
    finally:
        capped.close()
