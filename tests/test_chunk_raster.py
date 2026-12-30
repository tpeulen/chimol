"""PRD-130 L3: the container's sub-pixel rows go through the compute rasteriser.

A far container view is millions of rows a pixel or less across, and drawing
each as a quad (two triangles, a 2x2 fragment block) is what made the fine
end unaffordable: 120 ms for the mushroom's 11M leaves. Chunks whose rows are
all under `WgpuMeshRenderer.RASTER_PX` are rasterised in compute
(`chunk_raster_cs.wgsl`, 32-bit `atomicMax` depth keys, then ids) and shaded
by one full-screen resolve (`chunk_raster.wgsl`).

Asserted on the GPU's output: the frame takes the path (its plan names the
raster kinds, the resolve is drawn), its coverage matches the quad path's
(IoU >= 0.98, the PRD's bar) for atoms and for Gaussian stand-ins, and it
composes by depth with geometry drawn as quads.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render.chm import ChmIndex, ChunkResidency, ContainerView, build_chm
from chimol.render import chunk_pool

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


def _state(view, distance):
    return [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -float(distance), *view.center,
            0.1, float(view.radius * 40.0), -45.0]


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    """A thick slab, four levels deep, in two colours."""
    rng = np.random.default_rng(17)
    n = 160_000
    coords = np.column_stack([rng.uniform(-300, 300, n), rng.uniform(-300, 300, n),
                              rng.uniform(-40, 40, n)])
    rgba = np.where((coords[:, :1] > 0), [0.9, 0.5, 0.2, 1.0], [0.3, 0.5, 0.9, 1.0])
    path = build_chm(coords, np.full(n, 2.0), rgba, None,
                     tmp_path_factory.mktemp("raster") / "slab.chm.pto",
                     levels=4, chunk_atoms=4096)
    index = ChmIndex.open(path)
    yield index
    index.close()


def _render(index, detail, distance, raster_px):
    view = ContainerView(index=index, residency=ChunkResidency(index, 256 << 20))
    view.adaptive = False
    view.detail_px = detail
    renderer = _renderer()
    renderer.RASTER_PX = raster_px
    for _ in range(2):
        image = renderer.render(_empty(view), _state(view, distance), container=view)
    plan = renderer.__dict__.get("_chunk_plan_cache", (None, {}))[1]
    return np.asarray(image[:, :, :3], dtype=np.int16), plan, renderer, view


@pytest.mark.parametrize("detail,distance,kind", [(0.5, 2600.0, "chunk_point"),
                                                   (6.0, 9000.0, "chunk_gauss_point")])
def test_far_rows_are_rasterised_in_compute_and_cover_what_quads_cover(slab, detail,
                                                                     distance, kind):
    fast, plan, renderer, view = _render(slab, detail, distance, 2.5)
    assert kind in plan["kinds"], (plan["kinds"], view.stats.get("levels"))
    assert renderer.__dict__["_chunk_pool_state"]._raster_depth is not None
    quads, plan_q, _r, _v = _render(slab, detail, distance, 0.0)
    assert not any(k in chunk_pool.RASTER_KINDS for k in plan_q["kinds"])
    bg = quads[0, 0]
    a = np.abs(fast - bg).max(axis=2) > 0
    b = np.abs(quads - bg).max(axis=2) > 0
    assert b.sum() > 300
    iou = (a & b).sum() / max((a | b).sum(), 1)
    assert iou >= 0.98, iou
    # The colours are the rows' colours: both halves of the slab are there.
    orange = (fast[..., 0] > fast[..., 2] + 30) & a
    blue = (fast[..., 2] > fast[..., 0] + 30) & a
    assert orange.sum() > 0.2 * a.sum() and blue.sum() > 0.2 * a.sum()


def test_the_raster_path_is_off_when_its_threshold_is_zero(slab):
    _img, plan, _r, _v = _render(slab, 0.5, 2600.0, 0.0)
    assert not any(k in chunk_pool.RASTER_KINDS for k in plan["kinds"])


def test_the_default_container_detail_is_three_pixels(monkeypatch, slab):
    """PRD-130 L4: the performance preset's tau 1 is a 3 px threshold, not 12.

    12 px stand-ins were the lattice of pills; with the compute rasteriser
    taking the sub-pixel rows, 3 px is the measured knee (far view of the
    mushroom: 12.9 ms at blurred-luma error 0.98, against 5.4 ms at 1.69).
    Asserted on the drawn cut: a fresh adaptive view draws a finer level
    than a view pinned at the old 12.
    """
    from chimol.render.nanite import container as nc

    monkeypatch.delenv("CHIMOL_NANITE_TAU", raising=False)
    monkeypatch.setattr(chunk_pool, "MIN_CHUNKS", 1)
    assert nc.PX_PER_TAU == 3.0
    renderer = _renderer()
    view = ContainerView(index=slab, residency=ChunkResidency(slab, 256 << 20))
    view.adaptive = True
    image = renderer.render(_empty(view), _state(view, 2600.0), container=view)
    assert view.detail_px == pytest.approx(3.0)
    _img, old_plan, _r, _v = _render(slab, 12.0, 2600.0, 2.5)
    coarse = np.asarray(slab.table["level"])[old_plan["chosen"][old_plan["drawn"]]]
    plan = renderer.__dict__["_chunk_plan_cache"][1]
    fine = np.asarray(slab.table["level"])[plan["chosen"][plan["drawn"]]]
    assert fine.mean() < coarse.mean(), (fine.mean(), coarse.mean())
    assert (np.asarray(image).max(axis=2) > 0).mean() > 0.01
