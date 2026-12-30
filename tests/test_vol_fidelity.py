"""Raymarch fidelity: the GPU volume render vs a numpy reference (PRD-124/126).

The GPU MIP/composite must reproduce what the same volume, LUT and camera
produce under an exact raycaster -- the gate PRD-124 set after the
``tomo looks shit`` verdict measured NCC 0.24. The failure was never the
ray: per-tile LUT'd maxima were src-alpha *blended* across tiles (compositing
LUT(max1) over LUT(max2) instead of taking the max), plus a composite pass
that applied the opacity twice. The fix renders the tiles into an offscreen
accumulation (MAX blend for MIP, back-to-front src-alpha for composite) and
applies LUT + gamma once, in one fullscreen pass -- asserted here at three
zooms against a trilinear numpy marcher with the same rules.

Per the house rule these assert **rendered pixels** against a reference, never
model state. The synthetic volume is *smooth* (the shipped demo material is
smoothed for the same reason): raw voxel noise decorrelates between two
correct raymarchers whose sample phases differ, which measures sampling luck,
not fidelity.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.core.model.volume import VolumeGrid
from chimol.render.vol import build_volume, VolView

wgpu = pytest.importorskip("wgpu")

W, H = 320, 240


@pytest.fixture(scope="module")
def tomo_path(tmp_path_factory):
    """A smooth 160^3 volume (multi-tile: 3x3x3 of 64^3) with three blobs."""
    from scipy.ndimage import gaussian_filter

    n = 160
    rng = np.random.default_rng(7)
    v = gaussian_filter(rng.normal(size=(n,) * 3).astype(np.float32) * 0.25,
                        2.5)
    zz, yy, xx = np.mgrid[0:n, 0:n, 0:n].astype(np.float32)
    for cx, cy, cz, amp, sig in ((0.5, 0.5, 0.5, 1.0, 8.0),
                                 (0.32, 0.62, 0.45, 0.55, 6.0),
                                 (0.68, 0.38, 0.60, 0.35, 5.0)):
        v += amp * np.exp(-(((xx - cx * n) ** 2 + (yy - cy * n) ** 2
                             + (zz - cz * n) ** 2) / (2 * sig ** 2)))
    d = tmp_path_factory.mktemp("fidelity")
    return build_volume(VolumeGrid.from_array(v, origin=(0, 0, 0),
                                              step=(1, 1, 1), name="blob"),
                        d / "blob")


@pytest.fixture()
def renderer():
    try:
        from chimol.render.wgpu_backend import WgpuMeshRenderer

        return WgpuMeshRenderer(W, H)
    except Exception as exc:                     # pragma: no cover - no adapter
        pytest.skip(f"no GPU adapter: {exc}")


def _stops(view):
    lo, hi, _ = view.sample_stats()
    return [
        {"level": lo + 0.10 * (hi - lo), "color": (0, 0, 0, 0.00)},
        {"level": lo + 0.40 * (hi - lo), "color": (1, 1, 1, 0.35)},
        {"level": lo + 0.80 * (hi - lo), "color": (1, 1, 1, 0.80)},
        {"level": hi, "color": (1, 1, 1, 1.00)},
    ]


def _camera(view, dist_mult):
    from chimol.core.camera.view_state import unpack_view_state
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import perspective, view_matrix

    distance = view.radius * dist_mult
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -float(distance),
             *(float(c) for c in view.center),
             0.1, float(view.radius * 20.0), 45.0]
    camera = unpack_view_state(state)
    anchor = np.asarray(view.center, dtype=np.float64)
    look = view_matrix(camera.rotation,
                       np.asarray(camera.target, np.float64) - anchor,
                       camera.distance, camera.shift)
    proj = perspective(camera.fov, W / H, max(camera.near, 1e-3), camera.far)
    empty = pack.pack_scene(scene.Scene(
        objects=[], center=tuple(float(c) for c in view.center),
        radius=view.radius))
    return empty, state, look, proj


def _ncc(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 0.0


def _reference(values, stops, look, proj, mode):
    """The exact picture: trilinear marcher with the shader's own rules."""
    from scipy.ndimage import map_coordinates

    lo, hi = (float(s["level"]) for s in (stops[0], stops[-1]))
    span = max(hi - lo, 1e-12)
    xs = np.array([0.10, 0.40, 0.80, 1.0])
    alphas = np.array([0.0, 0.35, 0.8, 1.0])
    n = values.shape[0]
    mvp = np.asarray(proj, float) @ np.asarray(look, float)
    inv = np.linalg.inv(mvp)

    px, py = np.meshgrid(np.arange(W), np.arange(H))
    ndc_x = px / W * 2 - 1
    ndc_y = 1 - py / H * 2

    def unproject(z):
        p = np.stack([ndc_x, ndc_y, np.full_like(ndc_x, z),
                      np.ones_like(ndc_x)], -1) @ inv.T
        return p[..., :3] / p[..., 3:4]

    p0, p1 = unproject(-1.0), unproject(1.0)
    dirs = p1 - p0
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    eye4 = np.linalg.inv(np.asarray(look, float)) @ np.array([0, 0, 0, 1.0])
    eye = eye4[:3] / eye4[3]

    box = n / 2.0
    t0 = np.full((H, W), -1e30)
    t1 = np.full((H, W), 1e30)
    for a in range(3):
        d = dirs[..., a]
        safe = np.abs(d) > 1e-9
        dsafe = np.where(safe, d, 1.0)
        near = np.where(safe, (-box - eye[a]) / dsafe, -1e30)
        far = np.where(safe, (box - eye[a]) / dsafe, 1e30)
        t0 = np.maximum(t0, np.minimum(near, far))
        t1 = np.minimum(t1, np.maximum(near, far))
    hit = t1 > np.maximum(t0, 0.0)
    t0c = np.clip(t0, 0.0, None)
    dt = 1.2                                # the shader's step rule
    steps = np.clip((t1 - t0c) / dt, 0, 2000).astype(int)

    def sample_at(t, active):
        p = eye + dirs * t[..., None]
        out = np.zeros((H, W))
        if active.any():
            idx = np.clip((p[active] + box) / n * (n - 1), 0, n - 1)
            out[active] = map_coordinates(
                values, [idx[:, 0], idx[:, 1], idx[:, 2]],
                order=1, mode="nearest")
        return out

    x = np.linspace(0, 1, 256)
    lut_rgb = np.interp(x, xs, [0.0, 1.0, 1.0, 1.0])
    lut_a = np.interp(x, xs, alphas)

    def lut(sv):
        ti = np.clip((np.clip(sv, 0, 1) * 255).round().astype(int), 0, 255)
        return lut_rgb[ti], lut_a[ti]

    out = np.zeros((H, W, 3))
    if mode == "mip":
        t_max = np.zeros((H, W))
        for i in range(int(steps.max()) if hit.any() else 0):
            active = hit & (i < steps)
            if not active.any():
                continue
            t_max = np.where(
                active,
                np.maximum(t_max, np.clip(
                    (sample_at(t0c + dt * (i + 0.5), active) - lo) / span, 0,
                    1)), t_max)
        rgb, a = lut(t_max)
        return rgb[..., None] * a[..., None] * np.ones((1, 1, 3))
    acc_a = np.zeros((H, W))
    acc_c = np.zeros((H, W, 3))
    for i in range(int(steps.max()) if hit.any() else 0):
        active = hit & (i < steps)
        if not active.any():
            continue
        sv = np.clip(
            (sample_at(t0c + dt * (i + 0.5), active) - lo) / span, 0, 1)
        rgb, a = lut(sv)
        wgt = (1 - acc_a) * a
        acc_c += rgb[..., None] * wgt[..., None]
        acc_a += wgt
    return acc_c


@pytest.mark.parametrize("dist", [1.6, 2.5, 4.0])
@pytest.mark.parametrize("mode", ["mip", "composite"])
def test_raymarch_matches_the_reference(renderer, tomo_path, mode, dist):
    view = VolView.open(tomo_path)
    try:
        view.render_mode = mode
        view.gamma = 1.0
        view.colormap = "gray"
        view.set_lut_levels(_stops(view))
        renderer.set_volume(view)
        empty, state, look, proj = _camera(view, dist)
        gpu = renderer.render(empty, state)[..., :3].astype(float) / 255.0

        from chimol.render.vol import VolIndex

        values = view.read_level_box(
            0, ((0, VolIndex.open(tomo_path).shape[0]),
                (0, VolIndex.open(tomo_path).shape[1]),
                (0, VolIndex.open(tomo_path).shape[2])))
        ref = _reference(values, view.lut_levels, look, proj, mode)
        score = _ncc(gpu, ref)
        assert score >= 0.6, (
            f"{mode} at x{dist}: NCC {score:.3f} < 0.6 (PRD-124 gate)")
    finally:
        renderer.set_volume(None)
        view.close()
