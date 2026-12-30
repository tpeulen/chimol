"""PRD-129 G4: contrast-adaptive sharpening after the TAA/TAAU resolve.

Asserted on pixels: on a moving 50%-scale TAAU frame, strength 0.5 recovers at
least half of the gradient energy the upscale lost against native resolution;
no sharpened pixel leaves the range of its five-tap cross in the unsharpened
resolve (the halo bound); still full-resolution frames -- the whole
accumulation, the converged present -- are bit-identical with and without it;
strength 0 builds no pass; the presets carry 0.5 / 0.3 / 0.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H = 480, 360
STATE = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -100.0, 0.0, 0.0, 0.0, 40.0, 200.0, 45.0]
NO_CUE = {"enabled": False}


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
        return adapter.request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


@pytest.fixture(scope="module")
def packed():
    from chimol.render import pack, scene

    rng = np.random.default_rng(3)
    n = 400
    pts = rng.normal(size=(n, 3)).astype(np.float32) * 12
    cols = rng.uniform(0.2, 1.0, size=(n, 4)).astype(np.float32)
    cols[:, 3] = 1.0
    geom = scene.Geometry(kind="points", positions=pts, colors=cols,
                          radii=rng.uniform(1.0, 3.0, n).astype(np.float32),
                          meta={"world_radius": True})
    return pack.pack_scene(scene.Scene(objects=[scene.SceneObject("a", geom)],
                                       center=(0, 0, 0), radius=40.0))


def _turned(state, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    rot = np.asarray(state[:9], float).reshape(3, 3) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return [*rot.ravel().tolist(), *state[9:]]


def _moving(device, packed, scale, sharpen, frames=10):
    """The last frame of a slow turn under TAA at ``scale``; and the renderer."""
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    renderer = WgpuMeshRenderer(W, H, device=device)
    renderer.antialias, renderer.render_scale, renderer.sharpen = "taa", scale, sharpen
    img = None
    for i in range(frames):
        img = renderer.render(packed, _turned(STATE, 0.5 * i), depth_cue=NO_CUE)
    return img.astype(np.float64), renderer


def _gradient_energy(img):
    y = img.mean(-1)
    gx = np.diff(y, axis=1)[:-1]
    gy = np.diff(y, axis=0)[:, :-1]
    return float((gx * gx + gy * gy).mean())


@pytest.fixture(scope="module")
def frames(device, packed):
    native, _ = _moving(device, packed, 1.0, 0.0)
    taau, _ = _moving(device, packed, 0.5, 0.0)
    sharp, renderer = _moving(device, packed, 0.5, 0.5)
    assert renderer._temporal.sharpened
    return native, taau, sharp


def test_sharpen_recovers_half_the_gradient_energy_taau_lost(frames):
    native, taau, sharp = frames
    e_native, e_taau, e_sharp = (_gradient_energy(x) for x in (native, taau, sharp))
    assert e_native > e_taau * 1.2          # the upscale did lose detail
    recovered = (e_sharp - e_taau) / (e_native - e_taau)
    assert recovered >= 0.5, recovered


def test_no_pixel_leaves_its_cross_range(frames):
    """The halo bound: the history is never sharpened, so the unsharpened
    run's frame is exactly the sharpen pass's input; every output pixel lies
    within the min/max of that input's five-tap cross (+1/255 rounding)."""
    native, taau, sharp = frames
    pad = np.pad(taau, ((1, 1), (1, 1), (0, 0)), mode="edge")
    cross = np.stack([pad[1:-1, 1:-1], pad[:-2, 1:-1], pad[2:, 1:-1],
                      pad[1:-1, :-2], pad[1:-1, 2:]])
    overshoot = np.maximum(cross.min(0) - sharp, sharp - cross.max(0))
    assert overshoot.max() <= 1.0
    assert np.abs(sharp - taau).max() > 8      # and it did sharpen


def test_still_full_resolution_frames_are_untouched(device, packed):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    shots = []
    for sharpen in (0.0, 0.5):
        renderer = WgpuMeshRenderer(W, H, device=device)
        renderer.antialias, renderer.accumulate_samples = "taa", 4
        renderer.sharpen = sharpen
        seq = [renderer.render(packed, STATE, depth_cue=NO_CUE) for _ in range(6)]
        assert not renderer._temporal.sharpened
        assert renderer._temporal.converged
        shots.append(seq)
    for a, b in zip(*shots):
        assert np.array_equal(a, b)


def test_strength_zero_builds_no_pass_and_nonzero_warms_it(device, packed):
    _img, off = _moving(device, packed, 0.5, 0.0, frames=3)
    assert "fs_sharpen" not in off._temporal._pipelines
    assert not off._temporal.sharpened
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    on = WgpuMeshRenderer(W, H, device=device)
    on.antialias, on.sharpen = "taa", 0.3
    on.render(packed, STATE, depth_cue=NO_CUE)     # still: not applied, but compiled
    assert "fs_sharpen" in on._temporal._pipelines
    assert not on._temporal.sharpened


def test_presets_carry_the_strength():
    from chimol.render import presets

    class Sink:
        pass

    sink = Sink()
    for mode, want in (("performance", 0.5), ("balanced", 0.3), ("quality", 0.0)):
        presets.apply_to_renderer(sink, {"renderer": {"render_mode": mode, "sharpen": "auto"}})
        assert sink.sharpen == want
    presets.apply_to_renderer(sink, {"renderer": {"render_mode": "quality", "sharpen": "0.8"}})
    assert sink.sharpen == 0.8
