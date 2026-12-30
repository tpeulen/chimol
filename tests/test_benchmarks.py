"""The frame-rate gates: every large-data scene holds >= 60 fps on this GPU.

The ruling these enforce: a benchmark for the cryoET/SMLM/container work must
hold **60 fps** (16.6 ms/frame) on the development machine's GPU, headless,
vsync off, measured over a real orbit -- adaptive detail may drop *detail*
below that, never the rate itself; 120 fps is recorded as headroom, not
gated. The browser page records rates into its own log and gates nothing
(a CI Chromium may be software raster).

Scenes: the two shipped demos (the NPC localization cloud, the tomogram in
slice and raymarch modes) and a synthetic stress cloud an order of magnitude
larger than any real table. The renderer's own frame path is timed, exactly
as the pixel tests drive it.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

from chimol.render.chm import (  # noqa: E402
    ChmIndex,
    ChunkResidency,
    ContainerView,
    build_smlm,
)
from chimol.render.vol import VolView  # noqa: E402

DEMO_DIR = Path(__file__).parents[1] / "chimol" / "data" / "demos"
#: The gate: frames per second, sustained over the orbit below.
FPS_FLOOR = 60.0
ORBIT_FRAMES = 90
WINDOW = (480, 360)


def _orbit(renderer, view, view_kind: str, radius: float):
    """Render an orbit; returns ``(fps, mean_ms)`` over the steady third."""
    from chimol.core.camera.view_state import unpack_view_state
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import perspective, view_matrix

    # A list of views (the multi-volume benchmark): the geometry comes from
    # the first; every view in it is what the renderer draws.
    geometry = view[0] if isinstance(view, (list, tuple)) else view
    centre = np.asarray(geometry.center, dtype=np.float64)
    empty = pack.pack_scene(scene.Scene(objects=[], center=tuple(centre),
                                        radius=geometry.radius))
    distance = radius
    base_state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -float(distance),
                  *centre, 0.1, float(geometry.radius * 20.0), 45.0]
    camera = unpack_view_state(base_state)
    timings = []
    for frame in range(ORBIT_FRAMES):
        angle = 2.0 * np.pi * frame / ORBIT_FRAMES
        c, s = np.cos(angle), np.sin(angle)
        turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        rotation = turn @ np.asarray(camera.rotation, dtype=float)
        state = list(base_state)
        state[:9] = rotation.ravel()
        moved = unpack_view_state(state)
        look = view_matrix(rotation, np.asarray(moved.target, np.float64),
                           moved.distance, moved.shift)
        projection = perspective(moved.fov, WINDOW[0] / WINDOW[1],
                                 max(moved.near, 1e-3), moved.far)
        if view_kind == "container":
            view.select(projection @ look, look,
                        proj_scale=renderer.point_scale(moved.fov),
                        anchor=centre)
            started = time.perf_counter()
            renderer.render(empty, state, container=view)
            timings.append(time.perf_counter() - started)
        else:
            if view_kind == "volumes":
                renderer.set_volumes(view)
            else:
                renderer.set_volume(view)
            started = time.perf_counter()
            renderer.render(empty, state)
            timings.append(time.perf_counter() - started)
    renderer.set_volumes([])
    # The first frames pay uploads; the gate is the sustained rate.
    steady = timings[ORBIT_FRAMES // 3:]
    mean = float(np.mean(steady))
    return 1.0 / mean, mean


@pytest.fixture(scope="module")
def renderer():
    try:
        from chimol.render.wgpu_backend import WgpuMeshRenderer

        renderer = WgpuMeshRenderer(*WINDOW)
    except Exception as exc:                     # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    if str(renderer.device.adapter.info.get("adapter_type", "")).upper() == "CPU":
        pytest.skip("drawn by the processor: the floors are for a graphics card")
    return renderer


def test_npc_cloud_holds_the_floor(renderer):
    index = ChmIndex.open(DEMO_DIR / "npc.smlm.pto")
    view = ContainerView(index=index,
                         residency=ChunkResidency(index, 64 << 20))
    try:
        fps, mean = _orbit(renderer, view, "container", view.radius * 2.0)
        print(f"\nnpc cloud: {fps:.0f} fps ({mean * 1000:.1f} ms/frame); "
              f"120fps headroom {120.0 * mean:.0f}% budget")
        assert fps >= FPS_FLOOR, f"{fps:.1f} fps < {FPS_FLOOR}"
    finally:
        index.close()


def test_tomogram_slices_hold_the_floor(renderer):
    view = VolView.open(DEMO_DIR / "cryoet.tomo.pto")
    try:
        view.render_mode = "slices"
        fps, mean = _orbit(renderer, view, "volume", view.radius * 2.2)
        print(f"\ntomogram slices: {fps:.0f} fps ({mean * 1000:.1f} ms/frame)")
        assert fps >= FPS_FLOOR, f"{fps:.1f} fps < {FPS_FLOOR}"
    finally:
        view.close()


def test_tomogram_raymarch_holds_the_floor(renderer):
    view = VolView.open(DEMO_DIR / "cryoet.tomo.pto")
    try:
        view.render_mode = "mip"
        fps, mean = _orbit(renderer, view, "volume", view.radius * 2.2)
        print(f"\ntomogram raymarch: {fps:.0f} fps "
              f"({mean * 1000:.1f} ms/frame)")
        assert fps >= FPS_FLOOR, f"{fps:.1f} fps < {FPS_FLOOR}"
    finally:
        view.close()


def test_two_tomograms_hold_the_floor(renderer):
    """PRD-126 WP3: two volumes side by side (the slot is a list now)."""
    views = [VolView.open(DEMO_DIR / "cryoet.tomo.pto"),
             VolView.open(DEMO_DIR / "cryoet.tomo.pto")]
    try:
        for view in views:
            view.render_mode = "mip"
        fps, mean = _orbit(renderer, views, "volumes", views[0].radius * 2.2)
        print(f"\ntwo tomos raymarch: {fps:.0f} fps "
              f"({mean * 1000:.1f} ms/frame)")
        assert fps >= FPS_FLOOR, f"{fps:.1f} fps < {FPS_FLOOR}"
    finally:
        for view in views:
            view.close()


def test_seven_million_localization_stress(renderer, tmp_path):
    """An order of magnitude past any real table: the LOD carries it."""
    rng = np.random.default_rng(21)
    n = 7_500_000
    # a cell-like scene: 40 pores of dense rings in a 2 um square
    centres = rng.uniform(0.0, 2000.0, (40, 3))
    per_pore = n // len(centres)
    xyz = []
    for centre in centres:
        angle = rng.uniform(0, 2 * np.pi, per_pore)
        ring = centre + np.column_stack([
            54.0 * np.cos(angle) + rng.normal(0, 6.0, per_pore),
            54.0 * np.sin(angle) + rng.normal(0, 6.0, per_pore),
            rng.normal(0, 14.0, per_pore)])
        xyz.append(ring)
    xyz = np.concatenate(xyz)
    sigma = np.full((len(xyz), 2), 3.0)
    rgba = np.tile([[0.95, 0.75, 0.20, 1.0]], (len(xyz), 1))
    path = build_smlm(xyz, sigma, rgba, tmp_path / "stress",
                      units="nm", min_sigma=8.0, levels=3)
    index = ChmIndex.open(path)
    view = ContainerView(index=index,
                         residency=ChunkResidency(index, 96 << 20))
    try:
        fps, mean = _orbit(renderer, view, "container", view.radius * 2.0)
        print(f"\n7.5M cloud: {fps:.0f} fps ({mean * 1000:.1f} ms/frame)")
        assert fps >= FPS_FLOOR, f"{fps:.1f} fps < {FPS_FLOOR}"
    finally:
        index.close()
