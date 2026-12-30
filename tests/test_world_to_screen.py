"""The host-facing projection: points in Angstrom to widget pixels, the picker's own maths."""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

import chimol
from chimol.commands.command import Cmd
from chimol.core.viewer import Viewer
from chimol.hosts.base import ViewerHost
from chimol.viewport.headless import SceneSink

_PDB = pathlib.Path(chimol.__file__).resolve().parent / "data" / "demos" / "148l.pdb"


@pytest.fixture
def viewer():
    v = Viewer(renderer_factory=SceneSink)
    host = ViewerHost(v)
    cmd = Cmd(None)
    host.cmd = cmd
    cmd.set_window(host)
    cmd.do(f'load "{_PDB}"')
    return v


def _world(viewer, index: int) -> np.ndarray:
    """An atom's own coordinates (Angstrom), as the structure file gives them."""
    atoms = viewer.objects[viewer.get_active_object_id()].state.atoms
    return np.asarray(atoms["xyz"][index], dtype=float)


def test_world_to_screen_matches_the_pick_surface(viewer):
    entry = viewer.objects[viewer.get_active_object_id()]
    scene = entry.state.all_atom_coords
    sx, sy, vis = viewer._pick_surface().project_to_screen(scene[[0, 400]])
    wx, wy, wvis = viewer.world_to_screen(np.vstack([_world(viewer, 0), _world(viewer, 400)]))
    assert np.allclose(wx, sx, atol=1e-3) and np.allclose(wy, sy, atol=1e-3)
    assert list(wvis) == list(vis)


def test_center_on_point_moves_the_point_to_the_view_centre(viewer):
    point = _world(viewer, 400)
    assert viewer.center_on_point(point)
    x, y, _ = viewer.world_to_screen(point)
    w, h = viewer._pick_surface().width(), viewer._pick_surface().height()
    assert abs(x[0] - w / 2) < 0.2 * w and abs(y[0] - h / 2) < 0.2 * h
