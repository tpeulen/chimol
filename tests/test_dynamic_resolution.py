"""PRD-128 WP7b: dynamic resolution into fixed-size targets, and its control law.

A reduced scale draws into the top-left sub-rectangle of targets allocated
once at the surface's size. Asserted on pixels: a frame at a scale is the same
whatever scale the frame before it used (nothing of an older, larger frame
leaks in at the border); it is the full-resolution picture, softened; the
outline still sits on the silhouette. And the targets are not reallocated when
the scale moves. The controller is tested on synthetic frame times.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H = 240, 160
# A perspective camera (PyMOL: a negative slot 17).
STATE = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -100.0, 0.0, 0.0, 0.0, 40.0, 200.0, -45.0]
NO_CUE = {"enabled": False}


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
        return adapter.request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


def _scene():
    from chimol.render import pack, scene

    rng = np.random.default_rng(4)
    pts = rng.normal(size=(200, 3)).astype(np.float32) * 12
    geom = scene.Geometry(kind="points", positions=pts,
                          colors=np.tile([[0.3, 0.8, 0.5, 1.0]], (200, 1)).astype(np.float32),
                          radii=np.full(200, 2.5, np.float32), meta={"world_radius": True})
    return pack.pack_scene(scene.Scene(objects=[scene.SceneObject("a", geom)],
                                       center=(0, 0, 0), radius=40.0))


def _render(renderer, packed, scale, **kw):
    renderer.render_scale = scale
    return renderer.render(packed, STATE, depth_cue=NO_CUE, **kw)


def test_a_scale_change_reallocates_nothing_and_leaks_nothing(device):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed = _scene()
    renderer = WgpuMeshRenderer(W, H, device=device)
    _render(renderer, packed, 0.9)
    target = renderer._scene_target
    after_large = _render(renderer, packed, 0.5)
    assert renderer._scene_target is target, "a scale change reallocated the targets"
    fresh = _render(WgpuMeshRenderer(W, H, device=device), packed, 0.5)
    assert np.array_equal(after_large, fresh), "an older, larger frame leaked in"
    _render(renderer, packed, 0.7)
    assert renderer._scene_target is target


def test_a_reduced_frame_is_the_full_frame_softened(device):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed = _scene()
    full = _render(WgpuMeshRenderer(W, H, device=device), packed, 1.0)
    half = _render(WgpuMeshRenderer(W, H, device=device), packed, 0.5)
    # Coverage at half the brightness: the upscale blurs edges, it must not
    # move or drop them.
    cov_f = full.astype(int).sum(-1) > full.astype(int).sum(-1).max() // 4
    cov_h = half.astype(int).sum(-1) > full.astype(int).sum(-1).max() // 4
    iou = (cov_f & cov_h).sum() / max((cov_f | cov_h).sum(), 1)
    assert iou > 0.9, iou
    # Same framing: the centroid of the drawn pixels does not move.
    cf = np.argwhere(cov_f).mean(axis=0)
    ch = np.argwhere(cov_h).mean(axis=0)
    assert np.abs(cf - ch).max() < 1.5, (cf, ch)


def test_the_outline_follows_a_reduced_frame(device):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed = _scene()
    outline = {"enabled": True, "thickness": 1.0, "depth_jump": 0.01,
               "color": [1.0, 0.0, 1.0, 1.0]}
    renderer = WgpuMeshRenderer(W, H, device=device)
    full = _render(renderer, packed, 1.0, silhouette=outline)
    half = _render(renderer, packed, 0.5, silhouette=outline)
    magenta = lambda img: (img[..., 0] > 200) & (img[..., 2] > 200) & (img[..., 1] < 60)  # noqa: E731
    mf, mh = magenta(full), magenta(half)
    assert mf.sum() > 50 and mh.sum() > 50
    cf, ch = np.argwhere(mf).mean(axis=0), np.argwhere(mh).mean(axis=0)
    assert np.abs(cf - ch).max() < 3.0, (cf, ch)


def test_the_controller_settles_without_oscillating():
    from chimol.render.dynres import DynamicResolution

    ctl = DynamicResolution(budget_ms=16.0, floor=0.5)
    scale = 1.0
    history = []
    t = 0.0
    for _ in range(120):
        # A fill-bound frame: cost proportional to the drawn area.
        frame_ms = 40.0 * scale * scale + 1.0
        t += frame_ms / 1000.0
        scale = ctl.update(frame_ms, now=t)
        history.append(scale)
    settled = history[-30:]
    assert max(settled) - min(settled) <= 0.05, settled
    final_ms = 40.0 * settled[-1] ** 2 + 1.0
    assert final_ms <= 16.0 * 1.1, final_ms
    assert min(history) >= 0.5
    changes = sum(1 for a, b in zip(history, history[1:]) if a != b)
    assert changes < 20, changes


def test_the_controller_respects_the_floor_and_recovers():
    from chimol.render.dynres import DynamicResolution

    ctl = DynamicResolution(budget_ms=16.0, floor=0.67)
    t, scale = 0.0, 1.0
    for _ in range(60):
        t += 0.05
        scale = ctl.update(200.0, now=t)        # hopelessly over budget
    assert scale == pytest.approx(0.67, abs=1e-6)
    for _ in range(120):
        t += 0.005
        scale = ctl.update(4.0, now=t)          # far under budget
    assert scale == pytest.approx(1.0)


def test_gpu_culling_keeps_its_prediction_across_scale_changes(device, monkeypatch):
    """Phase 1 tests against last frame's pyramid even at another size.

    The pyramid used to be sized by the frame and reallocated -- and its
    prediction dropped -- on every scale change, so a moving camera under
    dynamic resolution culled nothing in phase 1.
    """
    import importlib

    from chimol.render import gpu_cull
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    test_gpu_cull = importlib.import_module("test_gpu_cull")
    monkeypatch.setattr(gpu_cull, "MIN_ATOMS", 1000)
    packed = test_gpu_cull._wall_and_block()
    total = packed.objects[0].geometry.vertex_count
    culled = WgpuMeshRenderer(W, H, device=device)
    plain = WgpuMeshRenderer(W, H, device=device)
    for scale in (0.8, 0.5, 0.8, 0.5, 0.7):
        monkeypatch.setattr(gpu_cull, "ENABLED", True)
        culled.render_scale = scale
        img = culled.render(packed, test_gpu_cull.STATE, depth_cue=NO_CUE)
        monkeypatch.setattr(gpu_cull, "ENABLED", False)
        plain.render_scale = scale
        ref = plain.render(packed, test_gpu_cull.STATE, depth_cue=NO_CUE)
        assert test_gpu_cull._iou(ref, img) >= 0.999
    phase1, phase2, _state = test_gpu_cull._counts(culled, device)
    assert phase1 < total - 15000, (phase1, total)
