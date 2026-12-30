"""PRD-128 round 6, item 4: the hover read-out in the live stereo modes.

The hover read-out is the voxel inspector (``CanvasRenderer._hover_voxel_readout``
-> ``viewer.voxel_readout`` -> ``world_point_at`` -> the canvas's
``unproject_to_ray``). In ``camera sbs|tb`` each half of the scene column is
one eye; a hover there must read the voxel *that eye* shows under the
pointer. A point on all three slice planes is projected through the eye
whose half the pointer is in, the pointer is moved there (the real hover
path, no buttons), and the read-out must name that point. The mono camera's
ray through the same pixel lands hundreds of voxels away, so a read-out taken
with it fails the test (``test_the_mono_ray_would_miss``).
"""
from __future__ import annotations

import re

import numpy as np
import pytest

pytest.importorskip("wgpu")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from chimol.core.model.volume import VolumeGrid
    from chimol.hosts.native.app import ChimolApp
    from chimol.render.vol import build_volume

    application = ChimolApp(backend="offscreen", size=(1000, 700))
    application.renderer._internal_gui._persist_enabled = False
    values = np.random.default_rng(5).normal(size=(64, 64, 64)).astype(np.float32) * 0.05
    values[28:44, 28:44, 28:44] += 1.0
    path = build_volume(VolumeGrid.from_array(values, name="probe"),
                        tmp_path_factory.mktemp("stereo_hover") / "probe")
    application.viewer.open_volume(path)
    yield application
    application.cmd.do("camera mono")
    application.close()


def _centre(app):
    view = app.viewer.volume
    return np.asarray(view.slice_positions if view.slice_positions is not None
                      else view.center, dtype=float)


def _pixel_in_second_eye(app, mode):
    canvas = app.renderer
    app.cmd.do(f"camera {mode}")
    app.viewer.update_view()
    ox, oy = canvas.scene_origin_x(), canvas.scene_origin_y()
    w, h = canvas.scene_width(), canvas.scene_height()
    at = (ox + 0.75 * w, oy + 0.5 * h) if mode == "sbs" else (ox + 0.5 * w, oy + 0.75 * h)
    sx, sy, visible = canvas.project_to_screen_at(_centre(app)[None], at)
    assert visible[0]
    x, y = float(sx[0]), float(sy[0])
    # the pixel is in the second eye's half
    assert (x > ox + 0.5 * w) if mode == "sbs" else (y > oy + 0.5 * h)
    assert not canvas._internal_gui.wants(x, y)
    return x, y


def _point(text):
    numbers = re.match(r"\((-?\d+), (-?\d+), (-?\d+)\) = ", text or "")
    assert numbers, f"no read-out: {text!r}"
    return np.array([float(v) for v in numbers.groups()])


@pytest.mark.parametrize("mode", ["sbs", "tb"])
def test_a_hover_reads_the_voxel_its_eye_shows(app, mode):
    x, y = _pixel_in_second_eye(app, mode)
    canvas = app.renderer
    canvas._set_voxel_readout(None)
    canvas.on_pointer_move(x, y)                  # a hover: no buttons held
    point = _point(canvas._voxel_readout_text)
    assert np.allclose(point, np.round(_centre(app)), atol=1.0), point


@pytest.mark.parametrize("mode", ["sbs", "tb"])
def test_the_mono_ray_would_miss(app, mode):
    """The test above can fail: the mono camera's ray through that pixel
    meets the volume's planes far from the hovered point."""
    from chimol.core.camera.state import CameraState

    x, y = _pixel_in_second_eye(app, mode)
    origin, direction = CameraState.unproject_to_ray(app.renderer, x, y)
    distance = np.linalg.norm(np.cross(_centre(app) - origin, direction)) / np.linalg.norm(direction)
    assert distance > 5.0
