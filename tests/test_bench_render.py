"""PRD-128 WP0: the benchmark harness times frames to GPU completion.

The older benchmarks stopped the clock when ``submit`` returned, which times
the encoding and not the drawing. These lock the two halves of the fix: the
GPU timestamps a frame actually produces (non-zero, ordered -- bracketing
compute passes read back 0 or a constant 0.1 ms on Metal, which is how the
first version reported the same time for every scene), and the stamps
leaving the picture alone.
"""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _device(features=("timestamp-query",)):
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
    except Exception as exc:  # pragma: no cover - no adapter
        pytest.skip(f"no GPU adapter: {exc}")
    wanted = [f for f in features if f in set(adapter.features)]
    if len(wanted) != len(features):
        pytest.skip("adapter has no timestamp-query")
    return adapter.request_device_sync(required_features=wanted)


def _scene():
    from chimol.render import pack, scene

    rng = np.random.default_rng(3)
    pts = rng.normal(size=(2000, 3)).astype(np.float32) * 8.0
    geom = scene.Geometry(
        kind="points", positions=pts,
        colors=np.tile([[0.8, 0.5, 0.3, 1.0]], (len(pts), 1)).astype(np.float32),
        radii=np.full(len(pts), 1.6, dtype=np.float32), meta={"world_radius": True},
    )
    return pack.pack_scene(scene.Scene(objects=[scene.SceneObject("a", geom)],
                                       center=(0.0, 0.0, 0.0), radius=30.0))


STATE = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0, 40.0, 140.0, 45.0]


def test_gpu_timer_measures_a_frame_and_leaves_the_pixels():
    from chimol.render.gpu_timer import GpuTimer, supports
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    device = _device()
    assert supports(device)
    renderer = WgpuMeshRenderer(320, 240, device=device)
    plain = renderer.render(_scene(), STATE)
    renderer.gpu_timer = GpuTimer(device)
    timed = renderer.render(_scene(), STATE)
    scene_ms, idle_ms = renderer.gpu_timer.read()
    assert scene_ms is not None and 0.0 < scene_ms < 1000.0
    assert idle_ms is not None and idle_ms > 0.0
    # nothing was submitted since: a second read has no frame to report
    assert renderer.gpu_timer.read() == (None, None)
    assert (plain != plain[0, 0]).any(), "control: the scene draws"
    assert np.array_equal(plain, timed)


def test_harness_times_a_shipped_structure(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    spec = importlib.util.spec_from_file_location("bench_render", ROOT / "tools" / "bench_render.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(320, 180), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    try:
        app.renderer._internal_gui._persist_enabled = False
        app.cmd.do(f"load {ROOT / 'chimol' / 'data' / 'demos' / '148l.pdb'}")
        app.cmd.do("as spheres")
        device = _device()
        row = bench.time_frames(app, device, (320, 180), frames=3, warmup=1, moving=True)
    finally:
        app.close()
    assert np.isfinite(row["wall_median"]) and row["wall_median"] > 0
    assert row["gpu_median"] is not None and row["gpu_median"] > 0
    assert row["gpu_median"] <= row["wall_p90"] + 1e-6
