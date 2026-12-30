"""PRD-128 WP3: the impostor quad is the sphere's exact projected rectangle.

A quad that is too small cuts the sphere's silhouette; one that is too large
costs fragments (the old square was 1.5 radii each way). These render single
spheres where perspective stretches the silhouette most -- large, near the
camera, far off axis -- and compare every pixel's coverage with a float64 ray
cast of the same camera: nothing of the silhouette may be missing.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H = 320, 240


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
        return adapter.request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


def _render(device, centres, radius, state):
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    pts = np.asarray(centres, np.float32)
    geom = scene.Geometry(kind="points", positions=pts,
                          colors=np.tile([[1.0, 0.8, 0.3, 1.0]], (len(pts), 1)).astype(np.float32),
                          radii=np.full(len(pts), radius, np.float32), meta={"world_radius": True})
    packed = pack.pack_scene(scene.Scene(objects=[scene.SceneObject("s", geom)],
                                         center=(0.0, 0.0, 0.0), radius=20.0))
    img = WgpuMeshRenderer(W, H, device=device).render(packed, state, depth_cue={"enabled": False})
    return packed, (img != 0).any(-1)


def _exact(packed, radius, state):
    from chimol.core.camera.view_state import unpack_view_state
    from chimol.render.wgpu_backend import orthographic, perspective, view_matrix

    vs = unpack_view_state(state)
    anchor = np.asarray(packed.center_f64, np.float64)
    view = view_matrix(vs.rotation, np.asarray(vs.target, np.float64) - anchor, vs.distance, vs.shift)
    ortho = bool(getattr(vs, "orthoscopic", False))
    proj = (orthographic(vs.fov, W / H, vs.near, vs.far, vs.distance) if ortho
            else perspective(vs.fov, W / H, vs.near, vs.far))
    centres = (view[:3, :3] @ np.asarray(packed.objects[0].geometry.positions, np.float64).T).T \
        + view[:3, 3]
    inv = np.linalg.inv(proj)
    ys, xs = np.mgrid[0:H, 0:W]
    ndc = np.stack([(xs + 0.5) / W * 2 - 1, 1 - (ys + 0.5) / H * 2,
                    np.full(xs.shape, 0.5), np.ones(xs.shape)], -1).reshape(-1, 4)
    p = ndc @ inv.T
    p = p[:, :3] / p[:, 3:]
    if ortho:
        origin, d = p.copy(), np.tile([0.0, 0.0, -1.0], (len(p), 1))
        origin[:, 2] = 0.0
    else:
        origin, d = np.zeros_like(p), p / np.linalg.norm(p, axis=1, keepdims=True)
    rel = centres[None, :, :] - origin[:, None, :]
    tc = (rel * d[:, None, :]).sum(-1)
    miss2 = (rel * rel).sum(-1) - tc * tc
    return ((miss2 <= radius * radius) & (tc > 0)).any(1).reshape(H, W)


# PyMOL convention: a negative field of view is a perspective camera, a
# positive one orthoscopic.
@pytest.mark.parametrize("fov", [-45.0, -70.0])
def test_off_axis_spheres_keep_their_whole_silhouette(device, fov):
    # Spheres in the corners of a wide view, close to the camera: their
    # silhouettes are the most stretched ellipses the projection makes.
    centres = [[-9.0, -6.0, 0.0], [9.0, 6.5, 2.0], [-8.0, 7.0, -3.0], [0.0, 0.0, 0.0]]
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -14.0, 0.0, 0.0, 0.0, 2.0, 100.0, fov]
    packed, drawn = _render(device, centres, 2.5, state)
    exact = _exact(packed, 2.5, state)
    missing = exact & ~drawn
    extra = drawn & ~exact
    assert exact.sum() > 2000
    # Rounding at the very rim may go either way by a pixel; a quad that is
    # too small loses whole runs along the silhouette.
    assert missing.sum() <= 0.002 * exact.sum() + 2, missing.sum()
    assert extra.sum() <= 0.002 * exact.sum() + 2, extra.sum()


def test_orthographic_spheres_keep_their_whole_silhouette(device):
    centres = [[-9.0, -6.0, 0.0], [9.0, 6.5, 2.0], [0.0, 0.0, 0.0]]
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -30.0, 0.0, 0.0, 0.0, 2.0, 100.0, 45.0]
    packed, drawn = _render(device, centres, 3.0, state)
    exact = _exact(packed, 3.0, state)
    assert exact.sum() > 1000
    assert (exact & ~drawn).sum() <= 0.002 * exact.sum() + 2
