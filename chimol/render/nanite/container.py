"""The streamed container's cut, moved to the GPU (PRD-129, the container half of N1).

What stays on the CPU and what moves
------------------------------------
The `.chm.pto` container is one tree from cell-scale Gaussians down to atoms,
streamed from disk. Its CPU traversal used to answer two questions at once:
*which chunks are resident* (frustum, occlusion pruning, the byte budget) and
*which chunks draw* (a chunk stands in for its children below ``detail_px``
bead pixels). Nanite's split (Karis 2021) separates them:

- **Residency stays on the CPU.** :func:`plan` walks the tree as the old
  traversal did -- frustum, occlusion pruning, the byte budget, nearest first
  -- and plans every chunk it walks through: the cut's chunks *and* their
  ancestors. The pool keeps all of them resident, so the cut can move up the
  tree on the GPU without waiting for a byte.
- **The cut moves to the GPU.** Every planned chunk carries a LOD record (its
  centre and error, the record index of its planned parent), and
  ``cs_chunk_cut`` in ``gpu_cull.wgsl`` draws it iff
  ``projected(own) <= tau < projected(parent)``. A planned chunk none of
  whose children were planned (a leaf, over budget, or its children culled)
  has own error 0, so it draws whenever its parent does not: Nanite's "the
  parent draws meanwhile".

The metric, and why it is not the LOD-sphere one
------------------------------------------------
Per chunk the error is its bead diameter (``2 * bead``) projected at its
centre's eye depth -- exactly the old traversal's ``chunk_bead_pixels``, so
the picture of the default container is the old one. That projection is not
monotone between a chunk and its children (a child can sit nearer the eye
than its parent's centre), and the parallel cut needs it to be. Nanite's
remedy -- project at the nearest point of a LOD sphere that encloses the
children's -- was built first and measured on the mushroom container: the
spheres grow 1.25-2x a level and the nearest-point distance is much smaller
than the centre's for chunks of 8192 atoms, so the cut drew **2-8x the atoms**
of the old one at every distance (1.86M -> 3.78M at one radius, 287k -> 483k
for the whole cell). The rule kept instead makes the projected error monotone
by construction: a chunk's *parent* value is the minimum over its planned
ancestors (``P(parent) = min(raw(parent), P(grandparent))``), evaluated by
each chunk alone up its chain of at most a few records. A chunk passes iff
its own raw error is at most ``tau`` and every ancestor's is above it -- the
walk's rule, decided per chunk on the GPU with no traversal order.

One setting
-----------
The threshold in bead pixels is ``tau * PX_PER_TAU``: ``tau`` is
``nanite_tau`` (the presets' 1 / 0.75 / 0.5 px), the renderer's one
controller steers it, and :data:`PX_PER_TAU` = 3 makes the performance
preset's ``tau`` 1 a ``detail_px`` of 3 (balanced 2.25, quality 1.5). It was
12 -- the container's old default -- and 12 px stand-ins are the lattice of
pills PRD-130 was opened over; 3 px became affordable with the compute
rasteriser (L3) and the v7 levels (L1). A container opened with
``detail_px`` (or ``adaptive`` off) keeps its own number.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

#: Container bead pixels per pixel of ``tau``: ``detail_px = tau * 3``.
#:
#: PRD-130 L4, measured on the mushroom spine at 1080p (synced): far view
#: detail 12 / 3 / 2 = 5.4 / 12.9 / 16.1 ms at blurred-luma error 1.69 / 0.98 /
#: 1.17 against the full-detail reference; 3 is the knee. Containers only:
#: atom objects read `nanite_tau` through their own scale.
PX_PER_TAU = 3.0
#: The walk plans with ``threshold * PLAN_FACTOR``. 1.0 plans exactly the
#: cut's chunks and their ancestors; below 1 it plans finer than it draws (the
#: children are resident before the GPU cut needs them), at the cost of
#: residency and of a longer walk.
PLAN_FACTOR = float(os.environ.get("CHIMOL_CHM_PLAN_FACTOR", "1.0") or 1.0)
#: Kill switch: ``CHIMOL_CHM_GPU_CUT=0`` plans the cut alone and draws it whole
#: (the PRD-128 traversal, unchanged).
ENABLED = os.environ.get("CHIMOL_CHM_GPU_CUT", "1") != "0"
#: The eye-depth floor of the projection (``stream._EPS``).
EPS = 1e-6
#: No planned parent: a root.
NO_PARENT = 0xFFFFFFFF
#: Bytes of one LOD record (``ChunkLod`` in ``gpu_cull.wgsl``).
RECORD_BYTES = 32


def raw_error(table, ids, view, proj_scale: float, anchor=None) -> np.ndarray:
    """``2 * bead`` projected at each chunk's centre depth (``chunk_bead_pixels``)."""
    from ..stream import chunk_bead_pixels  # noqa: PLC0415

    return chunk_bead_pixels(table, np.asarray(ids, dtype=np.int64), view, proj_scale, anchor)


@dataclass
class Plan:
    """What :func:`plan` decided: the planned chunks, parents before children.

    ``drawn`` is the cut for the camera the plan was made with -- what the GPU
    cut selects for that camera, and what the per-chunk draw uses.
    """

    ids: np.ndarray        # (k,) chunk ids
    parent: np.ndarray     # (k,) position of the planned parent in ``ids``, -1 for a root
    finest: np.ndarray     # (k,) bool: none of its children planned (own error 0)
    drawn: np.ndarray      # (k,) bool
    stats: dict


def plan(table, offsets, child_ids, mvp, view, *, proj_scale: float, threshold: float,
         budget_bytes: int, anchor=None, occlusion=None, roots=None,
         factor: float = PLAN_FACTOR) -> Plan:
    """Walk the tree down from the roots; plan every chunk walked through.

    The traversal of the PRD-128 container (``stream.chunk_selection``) with
    its fade taken out (the band is 1, i.e. none, by default): a visible chunk
    is opened when its projected bead size is above ``threshold * factor``
    and its children's bytes fit the budget, nearest (largest) first;
    otherwise it is the finest planned chunk on its path.
    """
    from ..stream import boxes_occluded, chunk_visible  # noqa: PLC0415

    open_above = float(threshold) * float(factor)
    frontier = (np.flatnonzero(np.asarray(table["parent"]) == -1) if roots is None
                else np.asarray(roots, dtype=np.int64))
    parents = np.full(frontier.shape[0], -1, dtype=np.int64)
    out_ids: list[np.ndarray] = []
    out_parent: list[np.ndarray] = []
    out_finest: list[np.ndarray] = []
    out_error: list[np.ndarray] = []
    stats = {"visited": 0, "culled": 0, "bytes": 0, "atoms": 0, "levels": {},
             "fading": 0, "planned": 0}
    used = 0
    planned = 0
    nbytes = table["nbytes"]
    while frontier.size:
        stats["visited"] += int(frontier.size)
        keep = chunk_visible(table, frontier, mvp, anchor)
        if occlusion is not None and keep.any():
            pyramid, occluder_mvp, margin = occlusion
            alive = np.flatnonzero(keep)
            bounds = np.asarray(table["bounds"][frontier[alive]], dtype=np.float64)
            if anchor is not None:
                offset = np.asarray(anchor, dtype=np.float64)
                bounds = bounds - np.concatenate([offset, offset])
            keep[alive] = ~boxes_occluded(bounds, occluder_mvp, pyramid, margin=margin)
        stats["culled"] += int((~keep).sum())
        ids, par = frontier[keep], parents[keep]
        if not ids.size:
            break
        error = raw_error(table, ids, view, proj_scale, anchor)
        starts = np.asarray(offsets[ids], dtype=np.int64)
        ends = np.asarray(offsets[ids + 1], dtype=np.int64)
        want = (ends > starts) & (error > open_above)
        finest = np.ones(ids.shape[0], dtype=bool)
        next_ids: list[np.ndarray] = []
        next_par: list[np.ndarray] = []
        # Nearest (largest on screen) first, so the budget, when it bites,
        # bites on what a parent stands in for best.
        for j in np.argsort(error)[::-1]:
            if want[j]:
                kids = child_ids[starts[j]:ends[j]]
                cost = int(np.asarray(nbytes[kids]).sum())
                if used + cost <= int(budget_bytes):
                    used += cost
                    finest[j] = False
                    next_ids.append(kids)
                    next_par.append(np.full(kids.shape[0], planned + j, dtype=np.int64))
                    continue
            used += int(nbytes[int(ids[j])])      # no room, or fine enough: it draws
        out_ids.append(ids)
        out_parent.append(par)
        out_finest.append(finest)
        out_error.append(error)
        planned += int(ids.shape[0])
        if not next_ids:
            break
        frontier = np.concatenate(next_ids).astype(np.int64)
        parents = np.concatenate(next_par)

    if not out_ids:
        empty = np.zeros(0, dtype=np.int64)
        return Plan(empty, empty, np.zeros(0, bool), np.zeros(0, bool), stats)
    ids = np.concatenate(out_ids)
    parent = np.concatenate(out_parent)
    finest = np.concatenate(out_finest)
    drawn = cut_from(np.concatenate(out_error), parent, finest, threshold)
    stats["planned"] = int(ids.size)
    picked = ids[drawn]
    if picked.size:
        stats["bytes"] = int(np.asarray(table["nbytes"][picked]).sum())
        stats["atoms"] = int(np.asarray(table["count"][picked]).sum())
        levels, counts = np.unique(np.asarray(table["level"][picked]), return_counts=True)
        stats["levels"] = {int(a): int(b) for a, b in zip(levels, counts)}
    return Plan(ids, parent, finest, drawn, stats)


def cut_from(raw, parent, finest, threshold: float) -> np.ndarray:
    """The cut from each planned chunk's raw projected error.

    ``own = 0 if finest else raw``; ``P(parent) = min(raw(parent),
    P(grandparent))``, infinite above a root. Drawn iff ``own <= tau <
    P(parent)``.
    """
    raw = np.asarray(raw, dtype=np.float64)
    parent = np.asarray(parent, dtype=np.int64)
    has = parent >= 0
    up = np.maximum(parent, 0)
    above = np.full(raw.shape[0], np.inf)    # P(parent)
    chain = raw.copy()                        # P(self) = min(raw(self), P(parent))
    # One sweep per tree level: the chains settle top-down.
    for _ in range(64):
        new_above = np.where(has, chain[up], np.inf)
        if np.array_equal(new_above, above):
            break
        above = new_above
        chain = np.minimum(raw, above)
    own = np.where(finest, 0.0, raw)
    return (own <= threshold) & (above > threshold)


def cut(table, p: Plan, view, proj_scale: float, threshold: float, anchor=None) -> np.ndarray:
    """The CPU reference of ``cs_chunk_cut`` for any camera over a plan."""
    return cut_from(raw_error(table, p.ids, view, proj_scale, anchor), p.parent,
                    p.finest, threshold)


def records(table, p: Plan, order: np.ndarray, anchor) -> np.ndarray:
    """``(k, 8)`` LOD records, in the pool's record order ``order``.

    ``order[r]`` is the plan position drawn as pool record ``r``; the parent
    link is translated to the parent's *record* index. Words: the chunk's
    centre in the draw frame (scene minus ``anchor``, subtracted in float64)
    and its error (``2 * bead``, 0 for a finest chunk), then the parent's
    record index (:data:`NO_PARENT` for a root).
    """
    order = np.asarray(order, dtype=np.intp)
    k = int(order.shape[0])
    out = np.zeros((k, RECORD_BYTES // 4), dtype=np.float32)
    bits = out.view(np.uint32)
    ids = p.ids[order]
    anchor = np.zeros(3) if anchor is None else np.asarray(anchor, dtype=np.float64)
    out[:, 0:3] = np.asarray(table["center"][ids], dtype=np.float64) - anchor
    bead = np.asarray(table["bead"][ids], dtype=np.float64)
    out[:, 3] = np.where(p.finest[order], 0.0, 2.0 * bead)
    record_of = np.full(len(p.ids), NO_PARENT, dtype=np.int64)
    record_of[order] = np.arange(k)
    parent = p.parent[order]
    bits[:, 4] = np.where(parent >= 0, record_of[np.maximum(parent, 0)], NO_PARENT).astype(np.uint32)
    return out


def gpu_params(view, proj_scale: float, threshold: float) -> np.ndarray:
    """``lodp, lodq`` of ``gpu_cull.wgsl``'s ``Params`` for the container cut.

    ``lodp`` is the view matrix's third row (eye depth is ``-(lodp.xyz . c +
    lodp.w)``); ``lodq`` = (pixels per unit at depth 1, ``tau`` in bead pixels,
    the depth floor, enabled).
    """
    view = np.asarray(view, dtype=np.float64)
    return np.array([*view[2, :4], float(proj_scale), float(threshold), EPS, 1.0],
                    dtype=np.float32)


def threshold_px(tau: float) -> float:
    """The container's bead-pixel threshold for a ``tau`` (one setting)."""
    return float(tau) * PX_PER_TAU
