"""PRD-128 WP5: GTAO at half resolution, depth-aware upsample, temporal accumulation.

Asserted on pixels: the occlusion is computed in a half-resolution target; a
still view accumulates (frame-to-frame change falls); the upsample does not
carry a wall's contact occlusion onto the silhouette of the sphere in front of
it; and the performance preset builds none of it.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H = 256, 192


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        return gpu_api.gpu.request_adapter_sync(power_preference="high-performance").request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


def _scene():
    """Ball B resting on a wall (contact occlusion round it); ball A far in front of the ring."""
    from chimol.render import pack, scene

    centres = np.array([[0.0, 0.0, -7.0], [5.2, 0.0, 8.0]], np.float32)
    balls = scene.SceneObject("balls", scene.Geometry(
        kind="points", positions=centres,
        colors=np.tile([[0.9, 0.9, 0.9, 1.0]], (2, 1)).astype(np.float32),
        radii=np.array([3.0, 3.0], np.float32), meta={"world_radius": True}))
    z = -10.0
    quad = np.array([[-40, -40, z], [40, -40, z], [40, 40, z], [-40, 40, z]], np.float32)
    wall = scene.SceneObject("wall", scene.Geometry(
        kind="mesh", positions=quad, indices=np.array([0, 1, 2, 0, 2, 3], np.uint32),
        normals=np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
        colors=np.tile([[0.9, 0.9, 0.9, 1.0]], (4, 1)).astype(np.float32)))
    return pack.pack_scene(scene.Scene(objects=[balls, wall], center=(0, 0, 0), radius=40.0))


def _state():
    return [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -40.0, 0, 0, 0, 10.0, 100.0, -40.0]


def _frames(device, ao, n, **kw):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    r = WgpuMeshRenderer(W, H, device=device)
    r.ao_mode = ao
    packed = _scene()
    out = [r.render(packed, _state(), depth_cue={"enabled": False}, target_radius=60.0, **kw)
           [:, :, :3].astype(float) for _ in range(n)]
    return out, r


def _masks(baked):
    """B's contact ring on the wall, and A's rim (A drawn over part of that ring)."""
    from chimol.render.wgpu_backend import perspective

    P = perspective(40.0, W / H, 10.0, 100.0)
    ys, xs = np.mgrid[0:H, 0:W]

    def screen(c, r):
        z = 40.0 - c[2]                      # distance from the eye
        f = P[1, 1] * 0.5 * H / z
        return W / 2 + c[0] * f, H / 2 - c[1] * f, r * f

    bx, by, br = screen((0.0, 0.0, -7.0), 3.0)
    ax, ay, ar = screen((5.2, 0.0, 8.0), 3.0)
    db = np.hypot(xs + 0.5 - bx, ys + 0.5 - by)
    da = np.hypot(xs + 0.5 - ax, ys + 0.5 - ay)
    ring = (db > br + 1.0) & (db < br + 6.0) & (da > ar + 3.0)
    band = (da < ar - 0.5) & (da > ar - 2.5)
    rim = band & (db > br + 1.0) & (db < br + 6.0)     # A's rim over the dark ring
    rim_away = band & (db > br + 14.0)                 # A's rim over open wall
    return ring, rim, rim_away


def test_gtao_is_half_resolution_and_accumulates(device):
    frames, r = _frames(device, "baked+gtao_high", 16)
    post = r.__dict__["_postlight"]
    assert post._ao_size == ((W + 1) // 2, (H + 1) // 2)
    baked, _ = _frames(device, "baked", 1)
    ring, _rim, _away = _masks(baked[0])
    darkening = (baked[0] - frames[-1]).mean(axis=2)
    assert darkening[ring].mean() > 3.0, darkening[ring].mean()   # contact occlusion on the wall
    early = np.abs(frames[1] - frames[0]).mean()
    late = np.abs(frames[15] - frames[14]).mean()
    assert late < early / 3.0, (early, late)


def test_the_upsample_keeps_the_wall_s_occlusion_off_the_ball_in_front(device):
    frames, _ = _frames(device, "baked+gtao_high", 12)
    baked, _ = _frames(device, "baked", 1)
    ring, rim, away = _masks(baked[0])
    assert rim.sum() > 20 and away.sum() > 20 and ring.sum() > 100
    darkening = (baked[0] - frames[-1]).mean(axis=2)
    assert darkening[ring].mean() > 3.0
    # A is 18 units in front of the wall: the half-resolution texels it shares
    # with the dark ring behind it belong to another surface, so its rim there
    # is no darker than its rim over open wall. 0.08 on a graphics card, 0.09 with
    # Mesa's software driver, 0.24 without the depth weight of the upsample.
    excess = darkening[rim].mean() - darkening[away].mean()
    assert excess < 0.12 * darkening[ring].mean(), (
        darkening[rim].mean(), darkening[away].mean(), darkening[ring].mean())


def test_performance_builds_no_occlusion_pass(device):
    _frames_, r = _frames(device, "baked", 2)
    assert "_postlight" not in r.__dict__
