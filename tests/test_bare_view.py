"""A renderer in ``bare_view`` mode draws the 3-D scene alone: no menu bar, panels or prompt."""
from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(480, 320), backend="offscreen")
    except RuntimeError as exc:  # no WebGPU adapter on this machine
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    yield app
    app.close()


def _volume(app):
    from chimol.core.model.volume import VolumeGrid

    axis = np.linspace(-1, 1, 24, dtype=np.float32)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = VolumeGrid.from_array(np.exp(-4 * (x * x + y * y + z * z)), step=(10, 10, 10), name="blob")
    app.viewer.add_volume(grid, name="blob", levels=[{"level": 0.5, "color": (1, 0.8, 0.2, 1), "style": "surface"}])


def test_bare_view_hides_all_chrome(app):
    _volume(app)
    renderer = app.renderer
    full = np.asarray(renderer.draw_frame()).copy()
    renderer.bare_view = True
    bare = np.asarray(renderer.draw_frame()).copy()
    gui = renderer.internal_gui
    assert not (gui.visible or gui.menubar_visible or gui.toolbar_visible or gui.status_visible)
    assert not gui.command_line.visible
    top = bare[:24, :, :3]
    assert (top == top[0, 0]).all(), "the menu bar strip must be plain background"
    assert not (full[:24, :, :3] == full[0, 0, :3]).all(), "control: the full chrome does draw a menu bar"
    # the scene is still there
    assert (bare[:, :, :3] != bare[0, 0, :3]).any()
