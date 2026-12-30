"""PRD-128 WP8: weighted blended order-independent transparency (``transparency_mode 2``).

Asserted on pixels: two overlapping 50%-transparent surfaces render the same
whichever is drawn first; spheres and sticks take the same path; the opaque
frame still hides what is behind it; and the front layer reaches the depth
buffer, so a translucent surface gets an outline.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H = 200, 160


@pytest.fixture
def mode(monkeypatch):
    from chimol.core.settings.config import _DISPLAY_CONFIG

    section = dict(_DISPLAY_CONFIG.get("surface") or {})
    monkeypatch.setitem(_DISPLAY_CONFIG, "surface", section)
    section = _DISPLAY_CONFIG["surface"]

    def set_(value):
        section["transparency_mode"] = value
    return set_


def _quad(name, z, colour, offset_x):
    from chimol.render import scene

    s = 6.0
    pts = np.array([[-s, -s, z], [s, -s, z], [s, s, z], [-s, s, z]], np.float32)
    pts[:, 0] += offset_x
    return scene.SceneObject(name, scene.Geometry(
        kind="mesh", positions=pts, indices=np.array([0, 1, 2, 0, 2, 3], np.uint32),
        normals=np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
        colors=np.tile([colour], (4, 1)).astype(np.float32)),
        render_mode="transparent", material=scene.Material(opacity=0.5))


def _render(objects, **kw):
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed = pack.pack_scene(scene.Scene(objects=list(objects), center=(0, 0, 0), radius=12.0))
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -40.0, 0, 0, 0, 10.0, 80.0, -40.0]
    try:
        r = WgpuMeshRenderer(W, H)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    return r.render(packed, state, depth_cue={"enabled": False}, **kw)[:, :, :3].astype(int), r


def test_two_overlapping_translucent_surfaces_do_not_depend_on_draw_order(mode):
    red = _quad("red", 1.0, [1.0, 0.1, 0.1, 1.0], -2.0)
    blue = _quad("blue", -1.0, [0.1, 0.2, 1.0, 1.0], 2.0)
    mode(2)
    a, r = _render([red, blue])
    b, _ = _render([blue, red])
    assert "_oit_state" in r.__dict__
    overlap = (np.abs(a - a[0, 0]).max(-1) > 0)
    assert overlap.mean() > 0.1
    assert np.abs(a - b).max() <= 1, np.abs(a - b).max()
    # The red one is in front: where they overlap, red leads, though both show.
    middle = a[H // 2, W // 2]
    assert middle[0] > middle[2] > 20, middle


def test_spheres_and_sticks_take_the_same_path_and_the_opaque_frame_hides(mode):
    from chimol.render import scene

    mode(2)
    wall = _quad("wall", -3.0, [0.9, 0.9, 0.2, 1.0], 0.0)
    wall = scene.SceneObject("wall", wall.geometry, render_mode="opaque")
    balls = scene.SceneObject("balls", scene.Geometry(
        kind="points", positions=np.array([[-3, 0, 0], [3, 0, -6]], np.float32),
        colors=np.array([[0.2, 0.9, 0.2, 1.0], [0.9, 0.2, 0.9, 1.0]], np.float32),
        radii=np.array([2.0, 2.0], np.float32), meta={"world_radius": True}),
        render_mode="transparent", material=scene.Material(opacity=0.5))
    sticks = scene.SceneObject("sticks", scene.Geometry(
        kind="cylinders", positions=np.array([[-5, -4, 1], [5, -4, 1]], np.float32),
        colors=np.array([[1, 1, 1, 1], [1, 1, 1, 1]], np.float32), meta={"radius": 0.6}),
        render_mode="transparent", material=scene.Material(opacity=0.5))
    a, r = _render([wall, balls, sticks])
    b, _ = _render([sticks, balls, wall])
    assert r.stats.__dict__.get("oit_objects", 0) or "_oit_state" in r.__dict__
    assert np.abs(a - b).max() <= 1
    opaque_only, _ = _render([wall])
    # The second ball is behind the opaque wall: no trace of it there.
    cx = W // 2 + int(3 * (W / 2) / 40 * 2.75 * (40 / 46))   # roughly its screen x
    region = (slice(H // 2 - 3, H // 2 + 3), slice(cx - 3, cx + 3))
    assert np.abs(a[region] - opaque_only[region]).max() <= 1


def test_mode_1_is_unchanged_and_builds_no_oit(mode):
    red = _quad("red", 1.0, [1.0, 0.1, 0.1, 1.0], -2.0)
    mode(1)
    _img, r = _render([red])
    assert "_oit_state" not in r.__dict__


def test_a_translucent_surface_gets_an_outline(mode):
    """The outline is drawn where a nearer surface's edge crosses a farther one."""
    from chimol.render import scene

    red = _quad("red", 1.0, [1.0, 0.1, 0.1, 1.0], 0.0)
    back = _quad("back", -8.0, [0.5, 0.5, 0.5, 1.0], 0.0)
    back.geometry.positions[:] *= np.array([2.5, 2.5, 1.0], np.float32)
    back = scene.SceneObject("back", back.geometry, render_mode="opaque")
    mode(2)
    outline = {"enabled": True, "depth_jump": 0.01, "thickness": 1.0,
               "color": [0.0, 1.0, 0.0, 1.0]}
    img, _ = _render([back, red], silhouette=outline)
    green = (img[:, :, 1] > 200) & (img[:, :, 0] < 80) & (img[:, :, 2] < 80)
    assert green.sum() > 40
