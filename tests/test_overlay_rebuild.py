"""An overlay added or changed after the first build reaches the scene (it was frozen by the per-object cache)."""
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


def _overlay(viewer, key):
    return [o for o in viewer._scene.objects if o.id.endswith(f"overlay:{key}")]


def test_a_sphere_added_after_the_first_build_is_drawn(viewer):
    viewer.update_view()
    centre = np.asarray(viewer.objects[viewer.get_active_object_id()].state.atoms["xyz"][0], dtype=float)
    viewer.add_sphere(centre, radius=2.0, color=(0.0, 1.0, 0.0, 1.0), key="marker")
    assert _overlay(viewer, "marker")


def test_recolouring_an_overlay_rebuilds_it(viewer):
    centre = np.asarray(viewer.objects[viewer.get_active_object_id()].state.atoms["xyz"][0], dtype=float)
    viewer.add_sphere(centre, radius=2.0, color=(0.0, 1.0, 0.0, 1.0), key="marker")
    viewer.add_sphere(centre, radius=2.0, color=(1.0, 0.0, 0.0, 1.0), key="marker")
    (obj,) = _overlay(viewer, "marker")
    assert np.allclose(np.asarray(obj.geometry.colors)[0, :3], (1.0, 0.0, 0.0))
