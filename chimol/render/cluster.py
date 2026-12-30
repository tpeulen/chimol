"""Cluster a point geometry into runs, so the rasteriser can cull by run.

Why cluster
-----------
Tier-1 whole-object culling (``wgpu_backend._cull_clip``) rejects an object
only when *everything* it draws is off-frame. A zoomed-out protein, or a dense
complex scene, routinely has most instances inside the frame and a tail that
is not -- and culling that tail needs to know *which* instances to drop.

Culling instance-by-instance is a measured dead end: projecting every instance
to screen costs ``O(n)`` numpy work (8.6 ms for 200k centers) against a
~2.7 ms whole-protein frame. Esoterica's answer is a hierarchy: cull *coarse
groups*, then shade the survivors. A cluster is chimol's coarse group -- a
few hundred to a couple of thousand per scene, never one per instance.

What this module provides
-------------------------
- :func:`cluster_runs`: order ``((n, 3))`` instance centres by a
  Morton/Z-order key so that *contiguous runs* are spatially compact, and cut
  the sorted array into runs of at most ``max_leaf``. Returns the permutation
  the backend's interleave applies (the cached vertex buffer is then
  pre-ordered into clusters), plus a ``(k, 6)`` table
  ``(cx, cy, cz, radius, first, count)`` bounding each run. Clustering is one
  argsort of a ``uint64`` Morton key -- no iterations, no ``(n, k)`` matrix:
  400k centres order in ~150 ms.
- :func:`project`: project a ``(k, 3)`` centre array to screen space in one
  BLAS matmul, for the per-frame visible-run pass in the backend.

Why Morton, not k-means
-----------------------
K-means on instance centres was built first and rejected on measurement: a
single exact-assignment pass over 400k x ~600 cluster centres is a gigabyte
distance matrix (~4 s, or ~2.5 s even chunked), so clustering a dense scene
at pack time took 23 s. A Morton (Z-order) key orders points so contiguous
runs are *spatially* contiguous -- which is exactly what a run-bounding-sphere
cull needs -- at the cost of one sort. This is the same ordering Esoterica
uses for its mesh clusters (compact, cache- and cull-friendly clusters).

The visible-run pass projects the cluster *table* (a few thousand rows), not
the ``n`` instances, and turns each surviving cluster into a
``first_instance``/``count`` slice of the *cached* interleaved buffer -- no
per-frame rebuild, which is what keeps the cache-once model intact.
"""

from __future__ import annotations

import numpy as np

__all__ = ["cluster_runs", "project"]

#: Bits per axis in the Morton key. 21 x 3 = 63 bits, which fits a uint64.
_MORTON_BITS = 21
#: Default cap on how many instances one run (cull unit) may hold. Large scenes
#: get more runs, not longer ones, so a bounding sphere stays tight.
DEFAULT_RUN = 256


def _morton_keys(points: np.ndarray, bounds=None) -> np.ndarray:
    """One uint64 Morton (Z-order) key per point, from quantised coordinates.

    Points are normalised to the unit cube of their bounding box and scaled to
    ``2^_MORTON_BITS``, then the x/y/z bits are interleaved. Quantisation is
    relative, so the ordering is invariant to the scene's absolute extent.

    Parameters
    ----------
    bounds : tuple of numpy.ndarray, optional
        ``(lo, hi)`` to quantise against instead of the points' own extent.
        Ordering does not care, but *cells* do: a caller grouping points by a
        shared key prefix is asking for octree cells, and cells cut from two
        different frames are two different lattices. Chunk by chunk, that is a
        visible seam -- the container's coarse levels came out tiled with
        rectangular patches where the cell size stepped at a chunk boundary.
    """
    if bounds is None:
        lo = points.min(axis=0)
        hi = points.max(axis=0)
    else:
        lo, hi = (np.asarray(b, dtype=float) for b in bounds)
    span = np.maximum(hi - lo, 1e-9)
    norm = (points - lo) / span
    scale = (1 << _MORTON_BITS) - 1
    q = np.clip(np.floor(norm * scale), 0, scale).astype(np.uint64)
    # spread each axis's low 21 bits into every third bit
    def _spread(x: np.ndarray) -> np.ndarray:
        x &= ((1 << _MORTON_BITS) - 1)
        x = (x | (x << 32)) & 0x1F00000000FFFF
        x = (x | (x << 16)) & 0x1F0000FF0000FF
        x = (x | (x << 8)) & 0x100F00F00F00F00F
        x = (x | (x << 4)) & 0x10C30C30C30C30C3
        x = (x | (x << 2)) & 0x1249249249249249
        return x

    return _spread(q[:, 0]) | (_spread(q[:, 1]) << 1) | (_spread(q[:, 2]) << 2)


def cluster_runs(
    points: np.ndarray,
    *,
    max_run: int = DEFAULT_RUN,
    radii: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition ``points`` into contiguous, spatially-compact culling runs.

    Parameters
    ----------
    points : numpy.ndarray
        ``(n, 3)`` float32 instance centres.
    max_run : int, optional
        The cap on how many centres one run may hold. Each run becomes a
        ``first_instance``/``count`` draw slice; smaller runs are finer
        culling granularity (more table rows), larger ones coarser.
    radii : numpy.ndarray, optional
        ``(n, 1)`` float32 per-instance radii. When given, the table's seventh
        column is the run's largest member radius, used to inflate each run's
        culling box past the impostor quads (``QUAD_GROWTH * radius``) so an
        edge cluster whose spheres still peek is never dropped.

    Returns
    -------
    perm : numpy.ndarray
        ``(n,)`` int32; ``points[perm]`` is the run-ordered array. Applied by
        the interleave so the cached buffer is pre-ordered in cluster order,
        and survivors are then contiguous slices.
    table : numpy.ndarray
        ``(k, 7)`` float32 rows ``(cx, cy, cz, radius, rad_max, first,
        count)``: each run's centre, the max member-to-centre distance, the
        run's largest member radius (0 when ``radii`` was omitted), and its
        contiguous ``[first, first+count)`` slice of the permuted array (== of
        the cached vertex buffer).
    """
    n = int(points.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int32), np.zeros((0, 7), dtype=np.float32)
    pts = np.ascontiguousarray(points, dtype=np.float32).reshape(n, 3)
    keys = _morton_keys(pts)
    order = np.argsort(keys, kind="stable")
    order = order.astype(np.int32)

    runs = (n + int(max_run) - 1) // int(max_run)
    splits = (np.arange(runs) * int(max_run)).astype(np.int32)
    counts = np.diff(
        np.concatenate([splits, np.asarray([n], dtype=np.int32)])
    ).astype(np.float32)

    p = pts[order]
    rr = None if radii is None else np.ascontiguousarray(radii, np.float32).reshape(-1)[order]
    k = runs
    centres = np.zeros((k, 3), dtype=np.float32)
    radii_r = np.zeros(k, dtype=np.float32)
    max_item_radius = np.zeros(k, dtype=np.float32)
    for r in range(k):
        lo = int(splits[r])
        cnt = int(counts[r])
        sub = p[lo:lo + cnt]
        c = sub.mean(axis=0)
        centres[r] = c
        radii_r[r] = float(np.linalg.norm(sub - c, axis=1).max()) if cnt else 0.0
        if rr is not None and cnt:
            max_item_radius[r] = float(rr[lo:lo + cnt].max())
    table = np.column_stack(
        [centres, radii_r, max_item_radius, splits, counts]
    ).astype(np.float32)
    return order.astype(np.int32), table


def project(points: np.ndarray, mvp: np.ndarray) -> np.ndarray:
    """Project ``(k, 3)`` world centres through ``mvp`` to screen pixels.

    A single BLAS matmul for the ``(k, 4) x (4, 3)`` transform; returns
    ``(k, 3)`` float32 with ``(px, py, -w)`` -- screen *y* down, minus *w*
    so a caller can test ``w > 0`` (in front of the camera) as ``-z > 0``.

    Parameters
    ----------
    points : numpy.ndarray
        ``(k, 3)`` float32 world-space centres (or points).
    mvp : numpy.ndarray
        ``(4, 4)`` float32 projection-matrix product, row-major.

    Returns
    -------
    numpy.ndarray
        ``(k, 3)`` float32 screen rows ``(px, py, -w)``. Screen *x* is NDC-x
        scaled by half the width and offset by its mid; the caller adds the
        viewport's half-extents (this function returns raw NDC-like values
        centred on ``(0,0)`` and scaled, so the caller supplies width/height).
    """
    pts = np.ascontiguousarray(points, dtype=np.float32)
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    h = np.ones((pts.shape[0], 1), dtype=np.float32)
    clip = np.hstack([pts, h]) @ np.ascontiguousarray(mvp, dtype=np.float32).T
    w = clip[:, 3]
    inv = np.reciprocal(np.maximum(w, 1e-6))
    ndc = clip[:, :2] * inv[:, None]
    return np.column_stack([ndc[:, 0], ndc[:, 1], -w]).astype(np.float32)