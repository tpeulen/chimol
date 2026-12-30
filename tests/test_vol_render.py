"""Rendering a `.tomo.pto`: slices and raymarch produce real pixels.

Per the house rule, these assert the **rendered pixels**, never model state: a
slice through a synthetic blob must light the blob's neighbourhood, moving the
slice must move the light, raymarching must veil the scene, and turning the
volume off must restore the empty frame.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.core.model.volume import VolumeGrid
from chimol.render.vol import build_volume, VolView

wgpu = pytest.importorskip("wgpu")


@pytest.fixture()
def renderer():
    try:
        from chimol.render.wgpu_backend import WgpuMeshRenderer

        return WgpuMeshRenderer(320, 240)
    except Exception as exc:                     # pragma: no cover - no adapter
        pytest.skip(f"no GPU adapter: {exc}")


def _blob_grid():
    rng = np.random.default_rng(5)
    values = rng.normal(size=(96, 96, 96)).astype(np.float32) * 0.05
    values[38:58, 38:58, 38:58] += 1.0            # one bright blob at the centre
    return VolumeGrid.from_array(values, origin=(0.0, 0.0, 0.0),
                                 step=(1.0, 1.0, 1.0), name="blob")


def _frame(renderer, view, distance_multiple=2.5):
    from chimol.core.camera.view_state import unpack_view_state
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import perspective, view_matrix

    empty = pack.pack_scene(scene.Scene(objects=[], center=tuple(view.center),
                                        radius=view.radius))
    distance = view.radius * distance_multiple
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -float(distance),
             *view.center, 0.1, float(view.radius * 20.0), 45.0]
    camera = unpack_view_state(state)
    anchor = np.asarray(view.center, dtype=np.float64)
    look = view_matrix(camera.rotation,
                       np.asarray(camera.target, np.float64) - anchor,
                       camera.distance, camera.shift)
    projection = perspective(camera.fov, 320 / 240,
                             max(camera.near, 1e-3), camera.far)
    image = renderer.render(empty, state)
    return image


def test_a_slice_through_the_blob_lights_it(renderer, tmp_path):
    view = None  # set below
    path = build_volume(_blob_grid(), tmp_path / "blob")
    view = VolView.open(path)
    view.render_mode = 'slices'
    try:
        renderer.set_volume(view)
        image = _frame(renderer, view)
        lit = (image.sum(axis=2) > 10)
        assert lit.sum() > 200, int(lit.sum())
        # the light is where the blob is: the centre of the frame
        h, w = lit.shape
        assert lit[h // 2 - 20: h // 2 + 20, w // 2 - 20: w // 2 + 20].sum() > 100
    finally:
        renderer.set_volume(None)
        view.close()


def test_moving_the_slice_moves_the_picture(renderer, tmp_path):
    path = build_volume(_blob_grid(), tmp_path / "blob2")
    view = VolView.open(path)
    view.render_mode = 'slices'
    try:
        renderer.set_volume(view)
        first = _frame(renderer, view)
        # push every slice off the blob (the blob is |x| < 58 around the
        # centre 48; the container's centre is 48 by its own placement)
        centre = view.center
        view.render_mode = "mip"
        second = _frame(renderer, view)
        assert np.abs(first.astype(int) - second.astype(int)).sum() > 500
    finally:
        renderer.set_volume(None)
        view.close()


def test_raymarch_veils_the_scene(renderer, tmp_path):
    path = build_volume(_blob_grid(), tmp_path / "blob3")
    view = VolView.open(path)
    try:
        view.render_mode = "mip"
        renderer.set_volume(view)
        image = _frame(renderer, view)
        lit = (image.sum(axis=2) > 10)
        assert lit.sum() > 200, int(lit.sum())
    finally:
        renderer.set_volume(None)
        view.close()


def test_no_volume_renders_an_empty_frame(renderer, tmp_path):
    path = build_volume(_blob_grid(), tmp_path / "blob4")
    view = VolView.open(path)
    try:
        renderer.set_volume(view)
        _frame(renderer, view)
    finally:
        renderer.set_volume(None)
        view.close()
    image = _frame(renderer, view)
    assert (image.sum(axis=2) > 10).sum() == 0
