"""The Volume Views window: Vaa3D's triview.

The panes are the volume's own numbers (a one-voxel plane of a display
level, through the same transfer function the renderer uses), so the tests
can assert them numerically: the pane image's bright pixel is where the
blob is, a click in a pane moves the other two planes, the wheel steps the
pane's own axis, and the block key carries everything the panes draw from
(the frozen-cache rule -- a cached block never re-places atlas pixels).
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.core.model.volume import VolumeGrid
from chimol.render.vol import build_volume


@pytest.fixture()
def viewer(tmp_path):
    from chimol.core.viewer.viewer import Viewer

    class _Sink:
        def set_volumes(self, views):
            pass

        def __getattr__(self, name):
            return lambda *a, **k: None

    v = Viewer(parent=None, renderer_factory=lambda *a, **k: _Sink())
    rng = np.random.default_rng(5)
    values = rng.normal(size=(64, 64, 64)).astype(np.float32) * 0.05
    values[40:56, 24:40, 24:40] += 1.0        # the blob, high-x
    path = build_volume(VolumeGrid.from_array(values, name="tv"),
                        tmp_path / "tv")
    v.open_volume(path, fit_camera=False)
    return v


@pytest.fixture()
def panel(viewer):
    from chimol.plugins.density.triview import TriviewPanel

    return TriviewPanel(viewer)


def test_pane_pixels_show_the_data_where_it_is(panel, viewer):
    view = viewer.volume
    lo, hi = view.sample_stats()[:2]
    # explicit stops: the blob (high values) maps opaque, deterministically
    view.set_lut_levels([
        {"level": lo + 0.5 * (hi - lo), "color": (0, 0, 0, 0.0)},
        {"level": hi, "color": (1, 1, 1, 1.0)},
    ])
    pane = panel._panes[1]                    # the yz view (x plane)
    pixels = panel._pane_pixels(view, pane)   # rows = z, cols = y
    # the blob is high-x: this pane (x fixed) is bright at the x slice that
    # crosses it, dark elsewhere -- use two positions of the x plane.
    view.render_mode = "slices"
    bright_x = np.array([48.0, 32.0, 32.0])   # inside the blob
    dim_x = np.array([4.0, 32.0, 32.0])       # far from it
    view.slice_positions = bright_x
    bright = panel._pane_pixels(view, pane)[..., 3].astype(float)
    view.slice_positions = dim_x
    dim = panel._pane_pixels(view, pane)[..., 3].astype(float)
    assert bright.max() > 100
    assert bright.max() > dim.max() + 40
    # the pane content honours gamma: lower gamma brightens the mid-tones
    view.slice_positions = bright_x
    view.gamma = 1.0
    g1 = panel._pane_pixels(view, pane)[..., :3].astype(float)
    view.gamma = 0.5
    g05 = panel._pane_pixels(view, pane)[..., :3].astype(float)
    lit = g1.max(axis=2) > 8
    assert (g05[lit].mean(axis=0) >= g1[lit].mean(axis=0) - 1e-6).all()
    assert g05[lit].mean() > g1[lit].mean()


def test_clicking_a_pane_moves_the_other_two_planes(panel, viewer):
    view = viewer.volume
    view.render_mode = "slices"
    panel._panes[0].rect = (0.0, 0.0, 100.0, 100.0)      # the xy view
    # a click at 75% across, 25% down sets x and y
    assert panel.press(75.0, 25.0, None) is True
    lo, hi = view.index.meta["world_bounds"]
    positions = np.asarray(view.slice_positions)
    assert positions[0] == pytest.approx(lo[0] + 0.75 * (hi[0] - lo[0]))
    assert positions[1] == pytest.approx(lo[1] + 0.25 * (hi[1] - lo[1]))
    # z (the pane's own axis) untouched
    assert positions[2] == pytest.approx(float(view.center[2]))


def test_the_wheel_steps_the_panes_own_axis(panel, viewer):
    view = viewer.volume
    view.render_mode = "slices"
    panel._panes[1].rect = (0.0, 0.0, 100.0, 100.0)      # the yz view: x
    before = float(np.asarray(view.slice_positions)[0]) \
        if view.slice_positions is not None else float(view.center[0])
    assert panel.wheel(50.0, 50.0, -3, None) is True
    after = float(np.asarray(view.slice_positions)[0])
    assert after == pytest.approx(before - 3.0, abs=1e-6)   # step 1 voxel


def test_the_body_key_carries_what_the_panes_draw_from(panel, viewer):
    view = viewer.volume
    base = panel._body_key()
    view.slice_positions = np.asarray(view.center) + 4.0
    assert panel._body_key() != base
    view.slice_positions = np.asarray(view.center)
    assert panel._body_key() == base
    view.gamma = 0.6
    assert panel._body_key() != base
