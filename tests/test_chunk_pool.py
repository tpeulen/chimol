"""The streamed container on the GPU-culling path (PRD-128 WP4, `render/chunk_pool.py`).

Each test renders a built `.chm.pto` twice: through the pool (one indirect
draw per group, clusters culled on the GPU) and through the per-chunk path
with every cull off -- the picture the pool must not change. They assert on
pixels and on the indirect-draw counts the GPU wrote.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render.chm import ChmIndex, ChunkResidency, ContainerView, build_chm

pytest.importorskip("wgpu")


def _renderer(width=320, height=240):
    try:
        from chimol.render.wgpu_backend import WgpuMeshRenderer
        return WgpuMeshRenderer(width, height)
    except Exception as exc:                     # pragma: no cover - no adapter
        pytest.skip(f"no GPU adapter: {exc}")


def _empty(view):
    from chimol.render import pack, scene
    return pack.pack_scene(scene.Scene(objects=[], center=tuple(view.center),
                                       radius=view.radius))


def _state(view, distance, yaw_deg=0.0, pitch_deg=0.0):
    """A perspective camera (negative slot 17) looking at the container's centre."""
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    rot = ry @ rx
    return [*rot.ravel().tolist(), 0.0, 0.0, -float(distance), *view.center,
            0.1, float(view.radius * 20.0), -45.0]


def _view(index):
    view = ContainerView(index=index, residency=ChunkResidency(index, 256 << 20))
    view.adaptive = False
    view.detail_px = 6.0
    return view


def _render(monkeypatch, index, states, *, pooled: bool, size=(320, 240)):
    """Frames of ``states`` through one renderer; returns (images, renderer)."""
    from chimol.render import chunk_pool
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    with monkeypatch.context() as m:
        m.setattr(chunk_pool, "ENABLED", pooled)
        # Every frame pooled, however few chunks it plans (the gate is for speed).
        m.setattr(chunk_pool, "MIN_CHUNKS", 1)
        if not pooled:
            # The reference: every chunk whole, nothing culled.
            m.setattr(WgpuMeshRenderer, "CHUNK_OCCLUDE", False)
            m.setattr(WgpuMeshRenderer, "CHUNK_SUBDIVIDE_PX", 0.0)
        renderer = _renderer(*size)
        view = _view(index)
        empty = _empty(view)
        shots = [renderer.render(empty, s(view), container=view)[:, :, :3].astype(np.int16)
                 for s in states]
    assert pooled == ("_chunk_pool_state" in renderer.__dict__)
    return shots, renderer


def _compare(reference, got):
    """(coverage IoU, fraction of pixels differing by more than 8/255)."""
    bg = reference[0, 0]
    a = np.abs(reference - bg).max(axis=2) > 0
    b = np.abs(got - bg).max(axis=2) > 0
    iou = (a & b).sum() / max((a | b).sum(), 1)
    return float(iou), float((np.abs(reference - got).max(axis=2) > 8).mean())


def _drawn(renderer) -> int:
    """Instances the GPU's two phases drew, read from the indirect arguments."""
    pool = renderer.__dict__["_chunk_pool_state"]
    total = 0
    for phase in (0, 1):
        args = np.frombuffer(renderer.device.queue.read_buffer(pool._cargs[phase]), np.uint32)
        total += int(args[1:32:4].sum())
    return total


@pytest.fixture(scope="module")
def wall_and_block(tmp_path_factory):
    """A dense wall in front of a large block: most of the block is hidden."""
    rng = np.random.default_rng(5)
    wall = np.column_stack([rng.uniform(-60, 60, 60_000), rng.uniform(-60, 60, 60_000),
                            rng.uniform(-3, 3, 60_000)])
    block = np.column_stack([rng.uniform(-40, 40, 80_000), rng.uniform(-40, 40, 80_000),
                             rng.uniform(-120, -40, 80_000)])
    coords = np.concatenate([wall, block])
    rgba = np.concatenate([np.tile([[0.8, 0.5, 0.4, 1.0]], (len(wall), 1)),
                           np.tile([[0.3, 0.6, 0.9, 1.0]], (len(block), 1))])
    path = build_chm(coords, np.full(len(coords), 1.8), rgba, None,
                     tmp_path_factory.mktemp("pool") / "wall.chm.pto",
                     levels=3, chunk_atoms=4096)
    index = ChmIndex.open(path)
    yield index, len(block)
    index.close()


def test_the_pool_culls_what_the_wall_hides_and_changes_no_pixel(monkeypatch, wall_and_block):
    index, hidden = wall_and_block
    # The camera in front of the wall, looking through it at the block. Three
    # frames: phase 1 then has last frame's pyramid to cull with.
    states = [lambda v: _state(v, 150.0)] * 3
    reference, _ = _render(monkeypatch, index, states, pooled=False)
    got, renderer = _render(monkeypatch, index, states, pooled=True)
    iou, differ = _compare(reference[-1], got[-1])
    assert iou >= 0.999 and differ < 0.001, (iou, differ)
    # The per-chunk draws are gone: a handful of groups, each one indirect
    # draw; and the GPU kept far fewer spheres than the container holds.
    view = _view(index)
    rows = int(np.asarray(index.table["count"])[np.asarray(index.table["level"]) == 0].sum())
    drawn = _drawn(renderer)
    assert 0 < drawn < rows - hidden // 2, (drawn, rows, hidden)
    del view


def test_a_turning_camera_and_a_jump_never_pop(monkeypatch, wall_and_block):
    """Phase 1 predicts with last frame's depth; phase 2 must catch every miss."""
    index, _hidden = wall_and_block
    states = [(lambda v, k=k: _state(v, 150.0, yaw_deg=4.0 * k)) for k in range(8)]
    states += [lambda v: _state(v, 150.0, yaw_deg=60.0),            # a jump
               lambda v: _state(v, 120.0, yaw_deg=180.0)]           # behind the block
    reference, _ = _render(monkeypatch, index, states, pooled=False)
    got, _ = _render(monkeypatch, index, states, pooled=True)
    for k, (a, b) in enumerate(zip(reference, got)):
        iou, differ = _compare(a, b)
        assert iou >= 0.999 and differ < 0.001, (k, iou, differ)


def test_placed_copies_draw_where_the_index_puts_them(monkeypatch, tmp_path):
    """Shared payloads under rotated placements: the table's rotation, applied."""
    rng = np.random.default_rng(9)
    coords, objects, first = [], [], 0
    for k, n_at in enumerate((6000, 3000)):
        coords.append(rng.normal(0, 7.0, (n_at, 3)) + k * 25.0)
        placements = []
        for j in range(4):
            angle = 0.9 * j + k + 0.5
            matrix = np.eye(4)
            matrix[:3, :3] = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0],
                              [0, 0, 1]]
            matrix[:3, 3] = (j * 45.0 - 60.0, k * 50.0 - 25.0, j * 7.0)
            placements.append(matrix)
        objects.append((first, n_at, np.asarray(placements)))
        first += n_at
    coords = np.concatenate(coords)
    rgba = rng.uniform(0.2, 1.0, (len(coords), 4))
    rgba[:, 3] = 1.0
    path = build_chm(coords, np.full(len(coords), 1.6), rgba, None, tmp_path / "placed.chm.pto",
                     levels=3, chunk_atoms=1024, objects=objects)
    index = ChmIndex.open(path)
    # Both paths draw quads here: this is about the pool placing payloads, and
    # the pooled path's compute rasteriser is held to the quad
    # path separately, at its own tolerance (`test_chunk_raster.py`).
    from chimol.render.wgpu_backend import WgpuMeshRenderer
    monkeypatch.setattr(WgpuMeshRenderer, "RASTER_PX", 0.0)
    try:
        states = [(lambda v, a=a: _state(v, v.radius * 1.6, yaw_deg=a, pitch_deg=20.0))
                  for a in (0.0, 35.0, 110.0)]
        reference, _ = _render(monkeypatch, index, states, pooled=False)
        got, _ = _render(monkeypatch, index, states, pooled=True)
        for k, (a, b) in enumerate(zip(reference, got)):
            iou, differ = _compare(a, b)
            assert iou >= 0.999 and differ < 0.001, (k, iou, differ)
            assert (np.abs(a - a[0, 0]).max(axis=2) > 0).mean() > 0.05   # something drawn
    finally:
        index.close()


def test_a_small_pool_evicts_and_still_draws_the_same_picture(monkeypatch, wall_and_block):
    """Two views that need different chunks, through a pool that holds one."""
    index, _hidden = wall_and_block
    # ~600 KB of atoms: one near view's chunks fit, two views' do not.
    monkeypatch.setenv("CHIMOL_CHM_VRAM", str(800 << 10))
    states = [lambda v: _state(v, 40.0, yaw_deg=0.0),
              lambda v: _state(v, 40.0, yaw_deg=180.0),
              lambda v: _state(v, 40.0, yaw_deg=0.0)]
    reference, _ = _render(monkeypatch, index, states, pooled=False)
    got, renderer = _render(monkeypatch, index, states, pooled=True)
    for k, (a, b) in enumerate(zip(reference, got)):
        iou, differ = _compare(a, b)
        assert iou >= 0.999 and differ < 0.001, (k, iou, differ)
    pool = renderer.__dict__["_chunk_pool_state"]
    assert pool.stats()["evictions"] > 0
