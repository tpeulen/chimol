"""`as spheres` draws every atom, not every N-th one.

`balls.max_atoms` (8,000) is a budget for the tessellated sphere mesh. It was
applied to impostors too -- the default since `impostor_min_atoms` is 1 -- so
3J9M (158,384 atoms) showed 8,336 of them: every 19th atom, a different
molecule. The bead path had already learned this (chisurf `test_bead_model`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("wgpu")

import chimol  # noqa: E402

PDB = Path(chimol.__file__).resolve().parent / "data" / "demos" / "148l.pdb"


def _tiled_pdb(path: Path, copies: int) -> int:
    """``copies`` of 148L side by side, each its own chain; returns the atom count."""
    # One conformer: the reader keeps the first altloc, so the B rows would
    # be counted here and not drawn there.
    rows = [ln for ln in PDB.read_text().splitlines()
            if ln.startswith("ATOM") and ln[16] in " A"]
    out = []
    for k in range(copies):
        chain = chr(ord("A") + k)
        for ln in rows:
            x = float(ln[30:38]) + 60.0 * k
            out.append(f"{ln[:21]}{chain}{ln[22:30]}{x:8.3f}{ln[38:]}")
    path.write_text("\n".join(out) + "\nEND\n")
    return len(out)


def _drawn_spheres(app) -> int:
    scene = app.viewer._scene
    return sum(
        int(np.asarray(o.geometry.positions).shape[0])
        for o in scene.objects
        if o.geometry is not None and o.geometry.kind == "points"
        and (o.geometry.meta or {}).get("glyph") == "sphere"
    )


def test_every_atom_is_a_sphere_past_the_mesh_budget(tmp_path):
    from chimol.hosts.native.app import ChimolApp

    path = tmp_path / "tiled.pdb"
    n_atoms = _tiled_pdb(path, 16)
    # Past twice `balls.max_atoms`: below that the step rounds to 1 and nothing
    # was ever dropped, which is why small structures never showed it.
    assert n_atoms > 16000
    app = ChimolApp(size=(320, 240), backend="offscreen")
    app.cmd.do(f"load {path}")
    app.cmd.do("as spheres")
    assert _drawn_spheres(app) == n_atoms
