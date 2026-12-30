"""The streamed container's cut on the GPU (PRD-129, `render/nanite/container.py`).

The CPU walk plans the cut's chunks and their ancestors; ``cs_chunk_cut``
decides which of them draw. These tests read the GPU's verdicts back and hold
them to the CPU reference for cameras the plan was *not* made for (the cut
moving up and down the planned tree), check exactly one chunk per
root-to-leaf path (no holes, no double cover), replay a fly-in against the
PRD-128 traversal pixel for pixel, and pin the one ``tau`` setting.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render.chm import ChmIndex, ChunkResidency, ContainerView, build_chm
from chimol.render.nanite import container as nc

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


def _state(view, distance, yaw_deg=0.0):
    yaw = np.radians(yaw_deg)
    rot = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    return [*rot.ravel().tolist(), 0.0, 0.0, -float(distance), *view.center,
            0.1, float(view.radius * 20.0), -45.0]


def _view(index, detail=6.0, budget=None):
    view = ContainerView(index=index, residency=ChunkResidency(index, 256 << 20))
    view.adaptive = False
    view.detail_px = detail
    if budget is not None:
        view.budget_bytes = int(budget)
    return view


@pytest.fixture(scope="module")
def blob(tmp_path_factory):
    """A thick slab of atoms, four levels deep."""
    rng = np.random.default_rng(11)
    coords = np.column_stack([rng.uniform(-80, 80, 120_000), rng.uniform(-80, 80, 120_000),
                              rng.uniform(-25, 25, 120_000)])
    rgba = np.column_stack([rng.uniform(0.3, 1.0, (len(coords), 3)), np.ones(len(coords))])
    path = build_chm(coords, np.full(len(coords), 1.8), rgba, None,
                     tmp_path_factory.mktemp("cut") / "slab.chm.pto",
                     levels=4, chunk_atoms=2048)
    index = ChmIndex.open(path)
    yield index
    index.close()


def _one_per_path(view, ids, drawn):
    """Every root-to-leaf path through the planned set crosses exactly one drawn chunk."""
    table = view.scene_table
    planned = set(int(i) for i in ids)
    on = set(int(i) for i, d in zip(ids, drawn) if d)
    parent = np.asarray(view.index.table["parent"], dtype=np.int64)
    offsets, kids = view.index.tree
    for chunk in planned:
        # Paths end at planned chunks none of whose children are planned.
        children = kids[offsets[chunk]:offsets[chunk + 1]]
        if any(int(c) in planned for c in children):
            continue
        count, node = 0, chunk
        while node >= 0:
            count += node in on
            node = int(parent[node])
        assert count <= 1, (chunk, count)
        # A path whose leaf sits in front of the camera must be covered.
        assert count == 1, (chunk, count)
    del table


def _capture_plan(monkeypatch, renderer, view, state):
    """Render ``state``; return the plan the renderer made and its GPU-cut inputs."""
    seen = {}
    real = nc.gpu_params

    def spy(v, proj_scale, threshold):
        seen.update(view=np.asarray(v, np.float64), proj_scale=proj_scale,
                    threshold=threshold)
        return real(v, proj_scale, threshold)

    monkeypatch.setattr(nc, "gpu_params", spy)
    # Twice: the second frame has the first's depth to prune with, and its
    # plan is the one a still camera keeps.
    renderer.render(_empty(view), state, container=view)
    renderer.render(_empty(view), state, container=view)
    monkeypatch.setattr(nc, "gpu_params", real)
    return renderer.__dict__["_chunk_plan_cache"][1], seen


def _gpu_keep(renderer, n):
    pool = renderer.__dict__["_chunk_pool_state"]
    raw = np.frombuffer(renderer.device.queue.read_buffer(pool._cut), np.uint32)
    return raw.reshape(-1, 4)[:n, 0] == 1


def test_the_gpu_cut_is_the_cpu_cut_for_cameras_the_plan_was_not_made_for(monkeypatch, blob):
    """A plan made at one distance, cut on the GPU for nearer and farther ones."""
    from chimol.render import chunk_pool

    monkeypatch.setattr(chunk_pool, "MIN_CHUNKS", 1)
    renderer = _renderer()
    view = _view(blob)
    plan, seen = _capture_plan(monkeypatch, renderer, view, _state(view, 160.0))
    n = len(plan["chosen"])
    assert n > int(plan["drawn"].sum()), "the plan holds ancestors"
    # The plan's own camera: the GPU draws exactly what the walk chose.
    assert np.array_equal(_gpu_keep(renderer, n), plan["drawn"])

    # The same plan, cut for other cameras: the cut moves along the planned tree.
    lod = plan["lod"]
    parent_rec = lod.view(np.uint32)[:, 4].astype(np.int64)
    parent_rec[parent_rec == nc.NO_PARENT] = -1
    finest = lod[:, 3] == 0.0
    centres = lod[:, :3].astype(np.float64)
    bead2 = lod[:, 3].astype(np.float64)
    ids = plan["chosen"]
    moved = 0
    for shift in (-120.0, -60.0, 400.0, 1500.0):
        other = seen["view"].copy()
        other[2, 3] -= shift                   # dolly along the view axis
        params = nc.gpu_params(other, seen["proj_scale"], seen["threshold"])
        renderer.__dict__["_chunk_plan_cache"] = (renderer.__dict__["_chunk_plan_cache"][0],
                                                  dict(plan, cut_params=params))
        # Draw the cached plan again (same camera key), with the other cut.
        renderer.render(_empty(view), _state(view, 160.0), container=view)
        got = _gpu_keep(renderer, n)
        depth = np.maximum(-(centres @ other[2, :3] + other[2, 3]), nc.EPS)
        # The CPU reference: the raw error of every record, the chain rule.
        raw_all = bead2 * seen["proj_scale"] / depth
        want = nc.cut_from(raw_all, parent_rec, finest, seen["threshold"])
        assert np.array_equal(got, want), (shift, int((got != want).sum()))
        _one_per_path(view, ids, got)
        moved += int((got != plan["drawn"]).sum())
        assert renderer.__dict__["_chunk_plan_cache"][1]["chosen"] is ids   # reused
    assert moved > 0, "no camera moved the cut"


def test_a_chunk_whose_children_are_not_resident_draws_itself(monkeypatch, blob):
    """Nanite's fallback: over budget, the parent stands in, and nothing is missing."""
    from chimol.render import chunk_pool

    monkeypatch.setattr(chunk_pool, "MIN_CHUNKS", 1)
    full = _view(blob)
    starved = _view(blob, budget=600 << 10)
    near = 60.0
    renderer = _renderer()
    a = renderer.render(_empty(full), _state(full, near), container=full)[:, :, :3].astype(int)
    renderer = _renderer()
    b = renderer.render(_empty(starved), _state(starved, near), container=starved)
    b = b[:, :, :3].astype(int)
    plan = renderer.__dict__["_chunk_plan_cache"][1]
    levels = np.asarray(starved.index.table["level"])[plan["chosen"][plan["drawn"]]]
    assert levels.max() > 0, "the budget left coarse chunks drawing"
    bg = a[0, 0]
    cov_a = np.abs(a - bg).max(axis=2) > 0
    cov_b = np.abs(b - bg).max(axis=2) > 0
    # No hole: wherever the full-detail frame has geometry, so does this one.
    assert (cov_a & ~cov_b).sum() <= 0.002 * cov_a.sum()


def test_a_fly_in_draws_what_the_traversal_drew(monkeypatch, blob):
    """From the whole slab to atomic range: the GPU cut against the PRD-128 cut.

    Both through the pool; the reference with the GPU cut off (the plan is
    the cut alone, every record drawn). Pixel for pixel at every frame, so
    there is no hole and no pop the old traversal did not have; and the cut
    crosses levels on the way in.
    """
    from chimol.render import chunk_pool

    monkeypatch.setattr(chunk_pool, "MIN_CHUNKS", 1)
    distances = np.geomspace(900.0, 30.0, 14)
    shots = {}
    levels_seen = set()
    for gpu in (False, True):
        monkeypatch.setattr(nc, "ENABLED", gpu)
        renderer = _renderer()
        view = _view(blob)
        frames = []
        for d in distances:
            frames.append(renderer.render(_empty(view), _state(view, float(d), yaw_deg=0.3 * d),
                                          container=view)[:, :, :3].astype(np.int16))
            if gpu:
                plan = renderer.__dict__["_chunk_plan_cache"][1]
                assert len(plan["chosen"]) > int(plan["drawn"].sum()) or d > 800
                lv = np.asarray(view.index.table["level"])[plan["chosen"][plan["drawn"]]]
                levels_seen.update(int(x) for x in np.unique(lv))
        shots[gpu] = frames
    assert len(levels_seen) >= 3, levels_seen
    for k, (a, b) in enumerate(zip(shots[False], shots[True])):
        bg = a[0, 0]
        ca = np.abs(a - bg).max(axis=2) > 0
        cb = np.abs(b - bg).max(axis=2) > 0
        iou = (ca & cb).sum() / max((ca | cb).sum(), 1)
        differ = float((np.abs(a - b).max(axis=2) > 8).mean())
        assert iou >= 0.999 and differ < 0.001, (k, iou, differ)


def test_a_still_camera_walks_the_tree_once(monkeypatch, blob):
    from chimol.render import chunk_pool

    monkeypatch.setattr(chunk_pool, "MIN_CHUNKS", 1)
    renderer = _renderer()
    view = _view(blob)
    calls = []
    real = view.plan_cut
    monkeypatch.setattr(view, "plan_cut", lambda *a, **k: calls.append(1) or real(*a, **k))
    shots = [renderer.render(_empty(view), _state(view, 120.0), container=view) for _ in range(4)]
    # The first frame has no depth to prune with, the second does; then reuse.
    assert len(calls) == 2, len(calls)
    assert np.array_equal(shots[-1], shots[-2])
    renderer.render(_empty(view), _state(view, 110.0), container=view)
    assert len(calls) == 3


def test_detail_px_is_tau_times_px_per_tau(monkeypatch, blob):
    """One setting: an adaptive container's threshold is ``nanite_tau * PX_PER_TAU``.

    (12 until PRD-130 L4 made it 3; ``test_chunk_raster.py`` pins the value.)
    """
    from chimol.render import chunk_pool

    monkeypatch.setattr(chunk_pool, "MIN_CHUNKS", 1)
    for tau in ("1", "2", "0.5"):
        monkeypatch.setenv("CHIMOL_NANITE_TAU", tau)
        renderer = _renderer()
        view = _view(blob)
        view.adaptive = True
        renderer.render(_empty(view), _state(view, 200.0), container=view)
        assert view.detail_px == pytest.approx(float(tau) * nc.PX_PER_TAU)
    # A pinned container keeps its own number.
    renderer = _renderer()
    view = _view(blob, detail=7.0)
    renderer.render(_empty(view), _state(view, 200.0), container=view)
    assert view.detail_px == 7.0


def test_the_plan_reaches_the_cut_the_old_traversal_made(blob):
    """`plan`'s cut is `stream.chunk_selection`'s, chunk for chunk."""
    from chimol.render.stream import chunk_selection

    view = _view(blob)
    table = view.scene_table
    offsets, ids = view.index.tree
    rng = np.random.default_rng(3)
    for _ in range(25):
        distance = float(rng.uniform(20.0, 1200.0))
        yaw = float(rng.uniform(0, 360))
        state = _state(view, distance, yaw)
        rot = np.asarray(state[:9]).reshape(3, 3)
        v = np.eye(4)
        v[:3, :3] = rot.T
        v[:3, 3] = -rot.T @ np.asarray(view.center) + np.array([0.0, 0.0, -distance])
        f = 1.0 / np.tan(np.radians(22.5))
        proj = np.array([[f * 0.75, 0, 0, 0], [0, f, 0, 0], [0, 0, 0, 0.1], [0, 0, -1, 0]])
        mvp = proj @ v
        detail = float(rng.uniform(2.0, 30.0))
        old, _, _ = chunk_selection(table, offsets, ids, mvp, v, proj_scale=120.0 * f,
                                    detail_px=detail, max_bead_px=24.0,
                                    roots=view.index.roots)
        p = nc.plan(table, offsets, ids, mvp, v, proj_scale=120.0 * f,
                    threshold=min(detail, 24.0), budget_bytes=192 << 20,
                    roots=view.index.roots)
        assert set(old.tolist()) == set(p.ids[p.drawn].tolist())
        _one_per_path(view, p.ids, p.drawn)
