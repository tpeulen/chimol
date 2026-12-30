"""PRD-128 WP6: temporal anti-aliasing, idle accumulation and FXAA.

Asserted on pixels: the edge error against an 8x8 supersampled render falls
at least 4x after 16 still frames; the first frame of any still sequence is
the frame the renderer drew before TAA existed; a converged view presents its
history unchanged; a moving camera does not ghost; a new scene resets the
history; FXAA reduces the edge error; ``antialias off`` builds nothing.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H, S = 160, 120, 8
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


def _scene(seed=2, radius=3.0, colour=(0.9, 0.6, 0.2)):
    from chimol.render import pack, scene

    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(150, 3)).astype(np.float32) * 10
    geom = scene.Geometry(kind="points", positions=pts,
                          colors=np.tile([[*colour, 1.0]], (150, 1)).astype(np.float32),
                          radii=np.full(150, radius, np.float32), meta={"world_radius": True})
    return pack.pack_scene(scene.Scene(objects=[scene.SceneObject("a", geom)],
                                       center=(0, 0, 0), radius=40.0))


def _turned(state, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    rot = np.asarray(state[:9], float).reshape(3, 3) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return [*rot.ravel().tolist(), *state[9:]]


@pytest.fixture(scope="module")
def reference(device):
    """The plain frame, and the 8x8 supersampled one with its edge mask."""
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed = _scene()
    plain = WgpuMeshRenderer(W, H, device=device).render(packed, STATE, depth_cue=NO_CUE)
    big = WgpuMeshRenderer(W * S, H * S, device=device).render(packed, STATE, depth_cue=NO_CUE)
    coverage = (big != 0).any(-1).reshape(H, S, W, S).mean(axis=(1, 3))
    ss = big.reshape(H, S, W, S, 3).mean(axis=(1, 3))
    edge = (coverage > 0.02) & (coverage < 0.98)
    assert edge.sum() > 200
    return packed, plain, ss, edge


def _edge_error(img, ss, edge):
    return float(np.abs(img.astype(float) - ss)[edge].mean())


def test_still_accumulation_cuts_edge_aliasing_fourfold(device, reference):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed, plain, ss, edge = reference
    renderer = WgpuMeshRenderer(W, H, device=device)
    renderer.antialias, renderer.accumulate_samples = "taa", 16
    frames = []
    for _ in range(16):
        frames.append(renderer.render(packed, STATE, depth_cue=NO_CUE))
    # The first frame of a still sequence is not jittered: it is the old frame.
    assert np.array_equal(frames[0], plain)
    before, after = _edge_error(plain, ss, edge), _edge_error(frames[-1], ss, edge)
    assert before / after >= 4.0, (before, after)
    # Converged: the host is told to stop, and the next frame presents the
    # history unchanged without drawing the scene.
    assert not renderer.accumulating()
    again = renderer.render(packed, STATE, depth_cue=NO_CUE)
    assert np.abs(again.astype(int) - frames[-1].astype(int)).max() <= 1


def test_a_moving_camera_does_not_ghost(device, reference):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed, _plain, _ss, _edge = reference
    renderer = WgpuMeshRenderer(W, H, device=device)
    renderer.antialias = "taa"
    for _ in range(8):
        renderer.render(packed, STATE, depth_cue=NO_CUE)
    angle = 0.0
    for step in range(1, 9):
        # A drag at 3 degrees a frame, then two jumps of 12.
        angle += 3.0 if step <= 6 else 12.0
        state = _turned(STATE, angle)
        moving = renderer.render(packed, state, depth_cue=NO_CUE)
        big = WgpuMeshRenderer(W * 4, H * 4, device=device).render(packed, state, depth_cue=NO_CUE)
        truth = big.reshape(H, 4, W, 4, 3).mean(axis=(1, 3))
        # A ghost is a pixel far from the (supersampled) true frame: a trail
        # of where a sphere was.
        ghost = (np.abs(moving.astype(float) - truth).max(-1) > 96).mean()
        assert ghost < 0.01, (step, angle, ghost)
        assert renderer.accumulating()


def test_a_new_scene_resets_the_history(device, reference):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed, _plain, _ss, _edge = reference
    renderer = WgpuMeshRenderer(W, H, device=device)
    renderer.antialias = "taa"
    for _ in range(17):
        renderer.render(packed, STATE, depth_cue=NO_CUE)
    other = _scene(seed=7, colour=(0.2, 0.5, 0.9))
    first = renderer.render(other, STATE, depth_cue=NO_CUE)
    truth = WgpuMeshRenderer(W, H, device=device).render(other, STATE, depth_cue=NO_CUE)
    assert np.array_equal(first, truth), "no trace of the previous scene"


def test_fxaa_smooths_edges(device, reference):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed, plain, ss, edge = reference
    renderer = WgpuMeshRenderer(W, H, device=device)
    renderer.antialias = "fxaa"
    img = renderer.render(packed, STATE, depth_cue=NO_CUE)
    assert _edge_error(plain, ss, edge) / _edge_error(img, ss, edge) >= 1.5


def test_off_builds_nothing(device, reference):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed, plain, _ss, _edge = reference
    renderer = WgpuMeshRenderer(W, H, device=device)
    for _ in range(3):
        img = renderer.render(packed, STATE, depth_cue=NO_CUE)
    assert "_temporal" not in renderer.__dict__
    assert renderer.__dict__.get("_scene_target") is None or renderer._scene_target[3] is None
    assert np.array_equal(img, plain)


def test_presets_drive_the_mode():
    from chimol.render import presets

    config = {"renderer": {"render_mode": "quality", "antialias": "auto",
                           "accumulate_samples": "auto"}}

    class Sink:
        pass

    sink = Sink()
    presets.apply_to_renderer(sink, config)
    assert (sink.antialias, sink.accumulate_samples) == ("taa", 32)
    config["renderer"]["antialias"] = "fxaa"
    presets.apply_to_renderer(sink, config)
    assert sink.antialias == "fxaa"
    config["renderer"].update(render_mode="nonsense", antialias="off")
    presets.apply_to_renderer(sink, config)
    assert (sink.antialias, sink.accumulate_samples) == ("off", 16)
