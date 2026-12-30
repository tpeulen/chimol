"""Two-level streaming for point geometry: a bounded fine set over a coarse base.

Why this exists
---------------
The cluster-tier culling experiment measured something sharp: on a
234k-bead nuclear pore, *drawing everything as one impostor draw* is cheaper
than drawing thousands of cluster slices. So the win for "move around a large
structure" cannot come from draw-splitting; it must come from **bounded
memory**: keep the *entire* structure visible as coarse clusters, and stream
only the *near* clusters at full (fine) resolution, paging fine clusters in
and out as the camera moves.

That is LOD streaming. Two levels:

- **Coarse**: one impostor per cluster, at the cluster's centre with the
  cluster's bounding radius. Cheap, always resident, renders the whole
  structure at any zoom -- a far view is a few hundred impostors.
- **Fine**: the cluster's member impostors, at full resolution. Only clusters
  whose projected size justifies detail (and inside the fine budget) are
  resident. Their member ranges compact into one contiguous buffer uploaded
  once, so navigation streams clusters in/out by re-uploading only the *new*
  fine set -- never the whole geometry.

Units of streaming are clusters: self-contained, Morton-ordered, already in
``cluster_runs``' table: a resident set at the resolution of one object.

What this module provides
-------------------------
- :func:`level`: from the cluster table, the camera, and a fine budget,
  decide which clusters are *fine* (full resolution) and which stay *coarse*.
- :func:`build_detail`: the compacted contiguous fine array (the chunk to
  upload), from the permuted full interleave and the fine cluster set.
- :func:`build_coarse`: the coarse impostor array (one row per *coarse-visible*
  cluster, i.e. clusters the camera can see that are not fine).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = ["level", "build_detail", "build_coarse",
           "chunk_selection", "chunk_visible", "chunk_pixels", "chunk_bead_pixels",
           "frustum_planes"]

_EPS = 1e-6


def level(
    table: np.ndarray,
    mvp: np.ndarray,
    *,
    proj_scale: float,
    min_px: float = 1.0,
    max_fine: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Which clusters are fine (full-res) vs coarse behind this camera.

    Parameters
    ----------
    table : numpy.ndarray
        ``(k, 7)`` float32 cluster table ``(cx, cy, cz, radius, rad_max,
        first, count)`` from :func:`cluster.cluster_runs`.
    mvp : numpy.ndarray
        ``(4, 4)`` float32 view-projection.
    proj_scale : float
        Pixels per world unit at unit depth (the impostor shader's
        ``point_scale``) -- how a cluster's radius maps to pixels.
    min_px : float
        A cluster whose projected radius is below this stays *coarse* (its
        members would each cover less than ~a pixel even if drawn fine).
    max_fine : int
        If ``> 0``, cap the number of fine cluster instances. When the near
        clusters exceed it, the farthest are demoted to coarse so the fine
        (resident) memory stays bounded -- the streaming budget.

    Returns
    -------
    fine : numpy.ndarray
        ``(k,)`` bool mask: which table rows are fine-resident.
    near_order : numpy.ndarray
        ``(k,)`` int64 cluster indices with the nearest first, for the
        ``max_fine`` eviction order (farthest go coarse first) and for detail
        build.
    """
    k = table.shape[0]
    centres = np.ascontiguousarray(table[:, :3], dtype=np.float32)
    radius = np.ascontiguousarray(table[:, 3], dtype=np.float32)
    counts = np.ascontiguousarray(table[:, 6], dtype=np.float32)
    mvp_f = np.ascontiguousarray(mvp, dtype=np.float32)

    # View depth is -clip.w (matches cluster.project's `-w` convention).
    w = np.ones((k, 1), dtype=np.float32)
    clip_w = (np.hstack([centres, w]) @ mvp_f.T)[:, 3]
    front = clip_w > _EPS
    depth = np.where(front, clip_w, np.inf).astype(np.float32)

    # Projected radius of each cluster, in pixels, at its own depth.
    px = np.where(front, radius * proj_scale / np.maximum(clip_w, _EPS), 0.0)
    fine = front & (px >= min_px)

    # Nearest-first order among all clusters, for the fine budget eviction.
    near_order = np.argsort(depth, kind="stable")

    if max_fine > 0 and fine.any():
        budget = int(max_fine)
        total = 0
        # Farthest first: demote when the resident budget would be exceeded.
        for i in near_order[::-1]:
            if not fine[i]:
                continue
            ci = int(counts[i])
            if total + ci > budget:
                fine[i] = False
            else:
                total += ci
    return fine, near_order


def visible_mask(table: np.ndarray, mvp: np.ndarray) -> np.ndarray:
    """Per-cluster ``(k,)`` bool: not provably off-frustum / behind the camera.

    The identical conservative test as ``wgpu_backend._cull_clip`` and
    ``_visible_runs``: a cluster is visible unless every AABB corner (inflated
    by the member max radius too, so spheres that peek are kept) projects
    strictly outside on the same side in NDC with no part behind the camera --
    and anything crossing the camera is kept. Used both by the streaming
    levels (fine/coarse) and by per-cluster culling, so the two never disagree
    about what is visible.
    """
    k = table.shape[0]
    cx = table[:, 0]
    cy = table[:, 1]
    cz = table[:, 2]
    inflate = table[:, 3] + table[:, 4] * 1.5
    lo = np.stack([cx - inflate, cy - inflate, cz - inflate], axis=1)
    hi = np.stack([cx + inflate, cy + inflate, cz + inflate], axis=1)
    cs = np.stack(
        [
            np.stack([lo[:, 0], lo[:, 1], lo[:, 2]], axis=1),
            np.stack([hi[:, 0], lo[:, 1], lo[:, 2]], axis=1),
            np.stack([lo[:, 0], hi[:, 1], lo[:, 2]], axis=1),
            np.stack([hi[:, 0], hi[:, 1], lo[:, 2]], axis=1),
            np.stack([lo[:, 0], lo[:, 1], hi[:, 2]], axis=1),
            np.stack([hi[:, 0], lo[:, 1], hi[:, 2]], axis=1),
            np.stack([lo[:, 0], hi[:, 1], hi[:, 2]], axis=1),
            np.stack([hi[:, 0], hi[:, 1], hi[:, 2]], axis=1),
        ],
        axis=1,
    ).astype(np.float32)
    mvp_f = np.ascontiguousarray(mvp, dtype=np.float32)
    wones = np.ones((k, 8, 1), dtype=np.float32)
    clip = np.concatenate([cs, wones], axis=2) @ mvp_f.T  # (k, 8, 4)
    ws = clip[:, :, 3]
    front_all = (ws > 1e-6).all(axis=1)
    ndc = clip[:, :, :2] / np.maximum(ws[:, :, None], 1e-6)
    minx = ndc[:, :, 0].min(axis=1)
    maxx = ndc[:, :, 0].max(axis=1)
    miny = ndc[:, :, 1].min(axis=1)
    maxy = ndc[:, :, 1].max(axis=1)
    outside = (minx > 1.0) | (maxx < -1.0) | (miny > 1.0) | (maxy < -1.0)
    # keep camera-crossing runs (conservative: visible-not-missing)
    return ~front_all | ~outside


def cluster_colours(full: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Per-cluster mean RGBA from the permuted interleaved impostor array.

    Parameters
    ----------
    full : numpy.ndarray
        ``(n, 9)`` float32, the permuted impostor array (member rows are in
        cluster order).
    table : numpy.ndarray
        ``(k, 7)`` cluster table.

    Returns
    -------
    numpy.ndarray
        ``(k, 4)`` float32 mean RGBA per cluster (columns 4:8 of ``full``).
    """
    first = table[:, 5].astype(np.int64)
    count = table[:, 6].astype(np.int64)
    k = table.shape[0]
    out = np.zeros((k, 4), dtype=np.float32)
    for i in range(k):
        lo = int(first[i])
        cnt = int(count[i])
        if cnt:
            out[i] = full[lo:lo + cnt, 4:8].mean(axis=0)
    return out


def build_detail(
    full: np.ndarray,
    table: np.ndarray,
    fine: np.ndarray,
) -> np.ndarray:
    """Compact the fine clusters' member rows into one contiguous array.

    Parameters
    ----------
    full : numpy.ndarray
        The permuted interleaved impostor array (one row per instance, already
        in cluster order, from :func:`wgpu_backend.interleave_impostors`).
    table : numpy.ndarray
        ``(k, 7)`` int/float cluster table.
    fine : numpy.ndarray
        ``(k,)`` bool mask.

    Returns
    -------
    numpy.ndarray
        ``(sum counts[fine], 9)`` float32 -- the detail chunk to upload.
    """
    first = table[:, 5].astype(np.int64)
    count = table[:, 6].astype(np.int64)
    parts = [
        full[int(first[i]):int(first[i]) + int(count[i])]
        for i in range(table.shape[0])
        if fine[i] and count[i] > 0
    ]
    if not parts:
        return np.zeros((0, full.shape[1]), dtype=np.float32)
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def build_coarse(
    table: np.ndarray,
    fine: np.ndarray,
    colours: np.ndarray,
    pick: np.ndarray | None = None,
) -> np.ndarray:
    """One coarse impostor per *non-fine* (and, when given, *picked*) cluster.

    Parameters
    ----------
    table : numpy.ndarray
        ``(k, 7)`` cluster table.
    fine : numpy.ndarray
        ``(k,)`` bool mask (fine clusters are not coarse-drawn).
    colours : numpy.ndarray
        ``(k, 4)`` float32 per-cluster mean RGBA.
    pick : numpy.ndarray, optional
        Indices into ``table`` to restrict to (e.g. visible clusters). Default
        is every non-fine cluster.

    Returns
    -------
    numpy.ndarray
        ``(n_pick, 9)`` float32 impostor rows ``(cx, cy, cz, r, rgba,
        occlusion)``.
    """
    if pick is None:
        idx = np.flatnonzero(~fine)
    else:
        idx = np.asarray(pick, dtype=np.int64).ravel()
    rows = np.empty((idx.size, 9), dtype=np.float32)
    rows[:, 0] = table[idx, 0]
    rows[:, 1] = table[idx, 1]
    rows[:, 2] = table[idx, 2]
    rows[:, 3] = table[idx, 3]
    rows[:, 4:8] = colours[idx]
    rows[:, 8] = 0.0
    return rows

# --------------------------------------------------------------------------- #
# The container's ladder: N levels, disk-backed, budget in bytes
# --------------------------------------------------------------------------- #
def frustum_planes(mvp: np.ndarray) -> np.ndarray:
    """The six clip planes of ``mvp``, as ``(6, 4)`` rows ``ax+by+cz+d >= 0`` inside.

    Gribb-Hartmann: each clip-space inequality (``-w <= x <= w`` and, in this
    engine's reversed-Z projection, ``0 <= z <= w``) is a sum or difference of
    two rows of the matrix. A plane whose normal comes out degenerate -- the
    reversed-Z far plane is at infinity, so its row is all zeros -- is returned
    as a plane nothing is outside of.
    """
    m = np.asarray(mvp, dtype=np.float64)
    planes = np.stack([
        m[3] + m[0],   # left
        m[3] - m[0],   # right
        m[3] + m[1],   # bottom
        m[3] - m[1],   # top
        m[2],          # near  (z_ndc >= 0)
        m[3] - m[2],   # far   (z_ndc <= w; at infinity this is the near plane again)
    ])
    degenerate = np.linalg.norm(planes[:, :3], axis=1) < 1e-12
    planes[degenerate] = (0.0, 0.0, 0.0, 1.0)
    return planes


def chunk_visible(table: np.ndarray, ids: np.ndarray, mvp: np.ndarray,
                  anchor: Optional[np.ndarray] = None) -> np.ndarray:
    """Per-chunk ``(k,)`` bool over ``ids``: not provably outside the frustum.

    Answered from the `chm.index` rows -- the builder stored each chunk's
    radius-inflated bounds precisely so this question needs no atom -- and
    answered against the six **frustum planes** rather than by projecting the
    corners into NDC.

    That difference is not stylistic. The corner test divides by ``w``, and a
    box that straddles the camera plane has corners with ``w`` of both signs,
    where the divide is meaningless; the only safe reading is "keep it". So a
    structure 72 km off to the left survived the cull because it happened to
    span the camera's own depth -- and at container scale that is most of the
    file drawn to draw nothing. A plane test has no divide and no such case:
    the box is compared against each plane by its farthest corner along that
    plane's normal, which is exact for the plane and conservative only in
    treating the chunk as its box.
    """
    if ids.size == 0:
        return np.zeros(0, dtype=bool)
    bounds = np.asarray(table["bounds"][ids], dtype=np.float64)
    lo, hi = bounds[:, :3], bounds[:, 3:]
    if anchor is not None:
        # The camera is built around the scene's anchor and everything drawn is
        # relative to it (PRD-103 Phase A), so the bounds have to be too --
        # in float64, here, before anything is compared. Culling world-space
        # boxes against an anchor-relative camera drops chunks that are on
        # screen, and it does it silently: the picture is missing a blob and
        # every counter says the frame was fine.
        offset = np.asarray(anchor, dtype=np.float64)
        lo, hi = lo - offset, hi - offset
    planes = frustum_planes(mvp)
    inside = np.ones(ids.shape[0], dtype=bool)
    for plane in planes:
        normal, offset = plane[:3], plane[3]
        # The corner farthest along the normal: if the box is outside by that
        # one, it is outside by all of them.
        far_corner = np.where(normal > 0.0, hi, lo)
        inside &= (far_corner @ normal + offset) >= 0.0
    return inside


def _eye_depth(table: np.ndarray, ids: np.ndarray, view: np.ndarray,
               anchor: Optional[np.ndarray] = None) -> np.ndarray:
    centre = np.asarray(table["center"][ids], dtype=np.float64)
    if anchor is not None:
        centre = centre - np.asarray(anchor, dtype=np.float64)
    view_f = np.asarray(view, dtype=np.float64)
    eye = centre @ view_f[:3, :3].T + view_f[:3, 3]
    return np.maximum(-eye[:, 2], _EPS)


def chunk_pixels(table: np.ndarray, ids: np.ndarray, view: np.ndarray,
                 proj_scale: float, anchor: Optional[np.ndarray] = None) -> np.ndarray:
    """Roughly how many pixels across each chunk covers, from its bounds alone."""
    if ids.size == 0:
        return np.zeros(0, dtype=np.float64)
    radius = np.asarray(table["radius"][ids], dtype=np.float64)
    return 2.0 * radius / _eye_depth(table, ids, view, anchor) * float(proj_scale)


def chunk_bead_pixels(table: np.ndarray, ids: np.ndarray, view: np.ndarray,
                      proj_scale: float,
                      anchor: Optional[np.ndarray] = None) -> np.ndarray:
    """How large, in pixels, the beads a chunk draws with would be.

    This -- not the chunk's own size -- is the number a level decision turns on.
    A parent chunk's rows *are* beads standing for the atoms below them (the
    pet-atom idea), so a bead's radius is how wrong drawing it instead of its
    children can look, and the screen-space error is that radius projected.
    Deciding on the chunk's own extent instead keeps whole leaf levels resident
    for a structure covering a hundred pixels, which is how a 30k-atom probe
    came to draw every atom it had into 129 lit pixels.

    The column is the chunk's **median** bead, not its largest. A Morton curve
    jumps, so a chunk holds a few beads far bigger than the rest; judging the
    level by those says "too coarse" at every distance and the ladder is never
    climbed at all.
    """
    if ids.size == 0:
        return np.zeros(0, dtype=np.float64)
    bead = np.asarray(table["bead"][ids], dtype=np.float64)
    return 2.0 * bead / _eye_depth(table, ids, view, anchor) * float(proj_scale)


def chunk_selection(
    table: np.ndarray,
    child_offsets: np.ndarray,
    child_ids: np.ndarray,
    mvp: np.ndarray,
    view: np.ndarray,
    *,
    proj_scale: float,
    detail_px: float = 4.0,
    budget_bytes: int = 192 << 20,
    anchor: Optional[np.ndarray] = None,
    fade_band: float = 1.0,
    max_bead_px: float = 24.0,
    occlusion: Optional[tuple] = None,
    roots: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Which chunks to draw this frame, and how strongly each one counts.

    The traversal starts at the root and walks *down* the level tree: a chunk
    that is off-screen, or small enough that its parent already stands for it,
    is never opened, so neither it nor anything beneath it costs a byte. Every
    question is answered from the index rows -- no geometry is read to decide
    what geometry to read, which is what keeps a frame's cost independent of
    the container's size.

    **A level does not switch. It fades.** Across a band of screen-space error
    a chunk and the children replacing it are *both* drawn, with complementary
    weights that slide from one to the other, and the weight is applied to
    **opacity**. That is the published answer for hierarchical splats --
    interpolating opacity blends detail gradually without touching where
    anything is (CLoD-GS, arXiv:2510.09997; hierarchical 3DGS) -- and it is the
    one that works, because both levels composite into the same pixel instead
    of competing for it.

    Two other schemes were built first, measured, and removed:

    * **An ordered-dither cross-fade** is smooth by the numbers (worst switch
      6.8x an ordinary frame's pixel change, down to 2.2x) and *looks like a
      screen door*. Opaque spheres cannot be blended, so the fade has to be a
      per-pixel choice between two very different pictures, and the mix reads
      as noise.
    * **Geomorphing children up to their parent's size** does not reproduce the
      parent: eight spheres at one radius cover far more than one does, so it
      popped and cost more (116 ms against 87 on the same view).

    Parameters
    ----------
    detail_px:
        Screen-space error, in pixels, at which a chunk begins handing over.
    max_bead_px:
        A stand-in is never drawn bigger than this, whatever ``detail_px`` says.
        The rule exists because **coarser is not cheaper up close**: an
        undescended chunk near the camera is a hundred ellipsoids twenty pixels
        wide, and the frame is fragments, not primitives. Without the cap a
        controller steering on frame time walks straight into a runaway -- it
        coarsens because the frame was slow, which makes the frame slower --
        and a fly-in ends up drawing level 2 at atomic range, at 12 fps.
    fade_band:
        Width of the blend, as a **multiple** of the threshold: 2.0 fades a
        chunk out over bead sizes from ``detail_px`` to ``2 x detail_px`` while
        its children fade in. **1.0 disables the fade** -- it was the default,
        so no transition was ever blended.
        How far past that the handover takes, as a ratio of error. 1.0 is an
        instant switch; 2.5 spreads it across the frames a dolly takes to close
        by a third.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray, dict)
        The chunk ids, an ``(N, 2)`` array of ``(weight, dither base)`` for
        each -- the weight is the fraction of pixels the chunk claims and the
        base is where its slice of the dither range starts -- and counters
        (``visited``, ``culled``, ``bytes``, ``atoms``, ``levels``, ``fading``).
    """
    #: Below this a chunk is invisible and not worth its bytes.
    floor = 1.0 / 255.0
    # **The band is a *multiple* of the threshold, so 1.0 means no band at
    # all.** The default was 1.0, which left `upper - threshold` at about 1e-5
    # of a pixel: `t` snapped from 0 to 1 the instant a chunk crossed the
    # threshold, so every level change was a hard switch and every weight this
    # function ever returned was exactly 1.0. The fade was written, documented,
    # and never once ran -- visible as flat plateaus where a coarse chunk abuts
    # a fine one, and as popping whenever the camera moves.
    upper = min(float(detail_px), float(max_bead_px)) * max(float(fade_band), 1.0 + 1e-6)
    # Scanning the whole index for the roots is O(chunks) *per frame*, for an
    # answer fixed at build time. The caller passes `ChmIndex.roots`.
    frontier = (np.flatnonzero(table["parent"] == -1) if roots is None
                else np.asarray(roots, dtype=np.int64))
    weights = np.ones(frontier.shape[0], dtype=np.float64)
    # **Where each chunk sits in the dither range**, alongside how much of it
    # it owns. A chunk draws the pixels whose hash falls in ``[base, base+w)``,
    # and a parent hands its children the rest of its own interval, so along
    # any view ray the drawn chunks *partition* [0, 1): every pixel is claimed
    # exactly once, with no holes and no double coverage. Without it a
    # stochastic fade has to guess, and two chunks at 0.5 leave a quarter of
    # the pixels to nobody.
    bases = np.zeros(frontier.shape[0], dtype=np.float64)
    picked: list[tuple[int, float, float]] = []
    stats = {"visited": 0, "culled": 0, "bytes": 0, "atoms": 0, "levels": {},
             "fading": 0}
    used = 0

    while frontier.size:
        stats["visited"] += int(frontier.size)
        keep = chunk_visible(table, frontier, mvp, anchor)
        # **Occlusion inside the walk, not after it.** A buried node is pruned
        # with everything beneath it, which is the whole reason the index is a
        # tree: testing after the traversal meant descending into a hidden
        # region, slicing every chunk in it, and discarding 91% of the result.
        # A child's box is contained in its parent's, so a parent that is
        # behind an occluder cannot have a visible child.
        if occlusion is not None and keep.any():
            pyramid, occluder_mvp, margin = occlusion
            alive = np.flatnonzero(keep)
            bounds = np.asarray(table["bounds"][frontier[alive]], dtype=np.float64)
            if anchor is not None:
                offset = np.asarray(anchor, dtype=np.float64)
                bounds = bounds - np.concatenate([offset, offset])
            keep[alive] = ~boxes_occluded(
                bounds, occluder_mvp, pyramid, margin=margin
            )
        stats["culled"] += int((~keep).sum())
        ids, weight, base = frontier[keep], weights[keep], bases[keep]
        if not ids.size:
            break

        error = chunk_bead_pixels(table, ids, view, proj_scale, anchor)
        starts, ends = child_offsets[ids], child_offsets[ids + 1]
        has_kids = ends > starts
        # Smoothstep rather than a ramp: a fade that starts and ends abruptly
        # is still two small pops, one at each end of the band.
        threshold = min(float(detail_px), float(max_bead_px))
        t = np.clip((error - threshold) / max(upper - threshold, 1e-9), 0.0, 1.0)
        t = np.where(has_kids, t * t * (3.0 - 2.0 * t), 0.0)

        # Nearest (largest on screen) first, so the budget, when it bites,
        # bites on what a parent stands in for best.
        order = np.argsort(error)[::-1]
        next_ids: list[np.ndarray] = []
        next_weight: list[np.ndarray] = []
        next_base: list[np.ndarray] = []
        for j in order:
            chunk = int(ids[j])
            share = float(t[j])
            kids = None
            if share > 0.0:
                kids = child_ids[starts[j]:ends[j]]
                cost = int(table["nbytes"][kids].sum())
                if used + cost <= int(budget_bytes):
                    used += cost
                else:
                    share, kids = 0.0, None   # no room: the parent draws
            mine = float(weight[j]) * (1.0 - share)
            if kids is not None:
                # The parent takes the front of its own interval and the
                # children share the rest, so the two never claim a pixel
                # together and never both skip one.
                next_ids.append(kids)
                next_weight.append(np.full(kids.shape[0], float(weight[j]) * share))
                next_base.append(np.full(kids.shape[0], float(base[j]) + mine))
            if mine > floor:
                picked.append((chunk, mine, float(base[j])))
                used += int(table["nbytes"][chunk])
                if mine < 1.0 - 1e-6:
                    stats["fading"] += 1
        if not next_ids:
            break
        frontier = np.concatenate(next_ids)
        weights = np.concatenate(next_weight)
        bases = np.concatenate(next_base)

    if not picked:
        return (np.zeros(0, dtype=np.int64), np.zeros((0, 2), dtype=np.float64),
                stats)
    out = np.array([row[0] for row in picked], dtype=np.int64)
    strength = np.array([(row[1], row[2]) for row in picked], dtype=np.float64)
    stats["bytes"] = int(table["nbytes"][out].sum())
    stats["atoms"] = int(table["count"][out].sum())
    levels, counts = np.unique(table["level"][out], return_counts=True)
    stats["levels"] = {int(a): int(b) for a, b in zip(levels, counts)}
    return out, strength, stats


def chunk_occluded(
    table: np.ndarray,
    ids: np.ndarray,
    mvp: np.ndarray,
    tiles: np.ndarray,
    *,
    anchor: Optional[np.ndarray] = None,
    current_mvp: Optional[np.ndarray] = None,
    margin: int = 2,
    bias: float = 2e-5,
) -> np.ndarray:
    """Which of ``ids`` are entirely behind what the last frame already drew.

    The counterpart of ``wgsl/hiz.wgsl``, and the reason it exists. Seen from
    inside a structure the frustum is a long cone through a solid: nearly every
    chunk in it stands behind another one, and drawing them is the whole frame.
    Measured on the spine head at 60 A -- 1.34 M atoms, ten billion fragments,
    about a second -- and the cost survived reducing the fragment shader to a
    constant, so it is coverage, not shading. cellVIEW reports the same finding
    and the same remedy.

    **Conservative in one direction only.** A chunk is dropped only when every
    tile it touches already holds a surface nearer than the chunk's nearest
    corner. Anything that cannot be decided -- a chunk straddling the camera
    plane, a tile the last frame left empty, a chunk that has moved off the
    tiles -- is kept.

    Parameters
    ----------
    tiles : numpy.ndarray
        ``(rows, columns)`` of depth, one per screen tile, holding the
        **farthest** surface in each. Reversed-Z, so that is the minimum and a
        larger value is nearer.
    mvp : numpy.ndarray
        The matrix ``tiles`` was drawn with -- the *previous* frame's, not this
        one's. The depths are in its clip space and have to be tested there.
    current_mvp : numpy.ndarray, optional
        This frame's matrix. Only used to measure how far the picture moved
        since the depth was taken, which is added to ``margin``: a fast drag
        must widen the test region or it culls what has just swung into view.
    margin : int
        Tiles of slack around each chunk's footprint, before the motion term.

    Returns
    -------
    numpy.ndarray
        Boolean, ``True`` where the chunk can be skipped.
    """
    if tiles is None or not len(ids):
        return np.zeros(len(ids), dtype=bool)
    bounds = np.asarray(table["bounds"][ids], dtype=np.float64)
    if anchor is not None:
        offset = np.asarray(anchor, dtype=np.float64)
        bounds = bounds - np.concatenate([offset, offset])

    # How far the picture moved since the depth was taken, in tiles, added to
    # the margin: a fast drag has to widen the test region or it culls what
    # has just swung into view.
    slack = float(margin)
    if current_mvp is not None:
        rows, columns = tiles.shape
        lo, hi = bounds[:, :3], bounds[:, 3:]
        centre = (lo + hi) * 0.5
        moved = []
        for matrix in (mvp, current_mvp):
            m = np.asarray(matrix, dtype=np.float64)
            w = centre @ m[3, :3] + m[3, 3]
            ok = w > 1e-9
            xy = (centre @ m[:2, :3].T + m[:2, 3]) / np.where(ok, w, 1.0)[:, None]
            moved.append(np.where(ok[:, None], xy, np.nan))
        shift = np.abs(moved[1] - moved[0])
        if np.isfinite(shift).any():
            slack += float(np.nanpercentile(shift, 95)) * 0.5 * max(rows, columns)

    return boxes_occluded(
        bounds, mvp, tiles, margin=int(np.ceil(slack)), bias=bias,
    )


def boxes_visible(bounds: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """Per-box ``(n,)`` bool: not provably outside the six ``planes``.

    The same test :func:`chunk_visible` runs, taken apart so it can be aimed at
    anything with a box -- a chunk's slices, in particular. Each box is
    compared against a plane by its farthest corner along that plane's normal,
    which needs no divide and so is safe for a box straddling the camera.
    """
    bounds = np.asarray(bounds, dtype=np.float64)
    lo, hi = bounds[:, :3], bounds[:, 3:]
    centre = (lo + hi) * 0.5
    half = (hi - lo) * 0.5
    normals = planes[:, :3]
    distance = centre @ normals.T + planes[:, 3]
    reach = half @ np.abs(normals).T
    return ~np.any(distance + reach < 0.0, axis=1)


def min_pyramid(tiles: np.ndarray) -> list:
    """Successive 2x2 minima of ``tiles``, coarsest last.

    Turns the occlusion question from "the minimum over this rectangle of
    tiles", which costs what the rectangle covers, into four lookups at the
    level where one texel is about the size of the thing being asked about.
    That is how Mol*'s Hi-Z pass answers it, and the reason it matters here is
    that a near frame asks it several thousand times -- once per slice of every
    chunk close enough to be sliced -- and the rectangle version was costing
    more than the drawing it saves.

    Padding is ``+inf`` rather than zero, so a block that runs off the edge
    reduces to the minimum of its real cells: what lies outside the viewport
    is not drawn, so it cannot keep a box alive.
    """
    levels = [np.asarray(tiles, dtype=np.float32)]
    current = levels[0]
    while min(current.shape) > 1:
        rows, columns = current.shape
        half = ((rows + 1) // 2, (columns + 1) // 2)
        padded = np.full((half[0] * 2, half[1] * 2), np.inf, dtype=np.float32)
        padded[:rows, :columns] = current
        current = padded.reshape(half[0], 2, half[1], 2).min(axis=(1, 3))
        levels.append(current)
    return levels


def boxes_occluded(bounds: np.ndarray, mvp: np.ndarray, pyramid,
                   *, margin: int = 1, bias: float = 2e-5) -> np.ndarray:
    """:func:`chunk_occluded`'s test, aimed at many boxes at once.

    Same rules and the same conservatism -- a box with any corner at or behind
    the camera, or touching a tile the last frame left empty, is kept -- but
    answered from a :func:`min_pyramid` and vectorised over every box in the
    frame. Each box is resolved at the level where its footprint spans at most
    two texts either way, so it costs four lookups whatever its size.

    Parameters
    ----------
    pyramid : list of numpy.ndarray
        From :func:`min_pyramid`. A plain ``(rows, columns)`` array is accepted
        and pyramided here, which is what the single-shot callers pass.
    """
    out = np.zeros(len(bounds), dtype=bool)
    if pyramid is None or not len(bounds):
        return out
    if isinstance(pyramid, np.ndarray):
        pyramid = min_pyramid(pyramid)
    rows, columns = pyramid[0].shape
    bounds = np.asarray(bounds, dtype=np.float64)
    lo, hi = bounds[:, :3], bounds[:, 3:]
    centre = (lo + hi) * 0.5
    half = (hi - lo) * 0.5
    m = np.asarray(mvp, dtype=np.float64)

    # **Interval arithmetic, not eight corners.** A box's image under a linear
    # map has extremes at its corners, so expanding all eight and projecting
    # them is correct -- and it builds an (n, 8, 3) array and matrix-multiplies
    # it, which was the largest single CPU cost in the frame at 3.2 ms. Each
    # clip-space row is linear, so its range over the box is
    # `centre . row +- half . |row|`: four dot products instead of an
    # eight-fold expansion.
    #
    # Dividing the numerator interval by the w interval then over-estimates the
    # screen rectangle, because it forgets that the two are correlated. That
    # error has a direction: a wider rectangle covers more tiles, so the
    # minimum it takes is smaller, so the box is culled *less*. The same holds
    # for the near depth, which comes out no nearer than the truth. Every
    # approximation here fails towards drawing.
    base = centre @ m[:4, :3].T + m[:4, 3]
    reach = half @ np.abs(m[:4, :3]).T
    numerator_lo, numerator_hi = base[:, :3] - reach[:, :3], base[:, :3] + reach[:, :3]
    w_lo, w_hi = base[:, 3] - reach[:, 3], base[:, 3] + reach[:, 3]

    # A box straddling the camera plane has no meaningful projection at all;
    # `w_lo > 0` is exactly "all eight corners in front", since w is linear.
    testable = w_lo > 1e-9
    if not testable.any():
        return out
    safe_lo = np.where(testable, w_lo, 1.0)[:, None]
    safe_hi = np.where(testable, w_hi, 1.0)[:, None]
    corners = np.stack([numerator_lo / safe_lo, numerator_lo / safe_hi,
                        numerator_hi / safe_lo, numerator_hi / safe_hi])
    ndc_lo = corners.min(axis=0)
    ndc_hi = corners.max(axis=0)

    tx_lo = (ndc_lo[:, 0] * 0.5 + 0.5) * columns
    tx_hi = (ndc_hi[:, 0] * 0.5 + 0.5) * columns
    ty_lo = (0.5 - ndc_hi[:, 1] * 0.5) * rows      # clip space is y-up
    ty_hi = (0.5 - ndc_lo[:, 1] * 0.5) * rows
    x0 = np.clip(np.floor(tx_lo).astype(np.int64) - margin, 0, columns - 1)
    x1 = np.clip(np.ceil(tx_hi).astype(np.int64) + margin, 1, columns)
    y0 = np.clip(np.floor(ty_lo).astype(np.int64) - margin, 0, rows - 1)
    y1 = np.clip(np.ceil(ty_hi).astype(np.int64) + margin, 1, rows)
    near = ndc_hi[:, 2]                            # reversed-Z: nearest is largest

    span = np.maximum(x1 - x0, y1 - y0)
    level = np.ceil(np.log2(np.maximum(span, 1))).astype(np.int64)
    level = np.clip(level, 0, len(pyramid) - 1)
    for step in np.unique(level[testable]):
        rung = pyramid[int(step)]
        rows_l, columns_l = rung.shape
        here = testable & (level == step)
        ax = np.clip(x0[here] >> step, 0, columns_l - 1)
        bx = np.clip((x1[here] - 1) >> step, 0, columns_l - 1)
        ay = np.clip(y0[here] >> step, 0, rows_l - 1)
        by = np.clip((y1[here] - 1) >> step, 0, rows_l - 1)
        lowest = np.minimum(
            np.minimum(rung[ay, ax], rung[ay, bx]),
            np.minimum(rung[by, ax], rung[by, bx]),
        )
        out[here] = lowest > near[here] + bias
    return out
