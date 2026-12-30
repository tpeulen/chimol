"""Mesh simplification by quadric error metrics, in parallel passes (PRD-129 N2).

Garland and Heckbert (SIGGRAPH 1997): every vertex carries the sum of the
squared-distance quadrics of the planes of its triangles; collapsing an edge
``(a, b)`` to a point ``v`` costs ``v^T (Q_a + Q_b) v`` -- the summed squared
distances from ``v`` to every original plane the two vertices stood for --
and ``v`` is the point minimising it. The paper collapses one edge at a time
from a priority queue; that is a Python loop of millions of steps here, so
this does it the way GPU simplifiers do, in **passes**:

1. every edge's cost and optimal point, vectorised;
2. an *independent* set of cheap edges -- an edge is taken only when it is the
   cheapest edge of both its vertices, so no vertex is in two collapses and
   all of them can be applied at once;
3. collapses that would fold a triangle over (its normal turning by more than
   90 degrees) are rejected and the rest applied;

until the triangle budget is met or nothing can collapse.

**Locked vertices never move** (Nanite's group boundaries, PRD-129 N2): an edge
with one locked end collapses onto that end, an edge with two is never
collapsed. Open boundaries of the mesh (edges of one triangle) are locked as
well, so an open patch keeps its outline exactly. That is what keeps a
simplified group watertight against its unsimplified neighbours.

The quadrics are of unit-normal planes, unweighted, so a cost is a sum of
squared distances (object units squared); the **error** this returns is the
largest ``sqrt(cost)`` of any collapse taken -- an upper bound on how far a
surviving vertex sits from the planes of the triangles it replaced.

meshoptimizer's ``meshopt_simplify`` (MIT) was read for reference, not copied.
Pure NumPy; index arrays are ``np.intp`` (wasm32 NumPy).
"""
from __future__ import annotations

import numpy as np

#: A triangle may turn its normal by at most this (cosine) in one collapse.
FLIP_COS = 0.0
#: Matching rounds per pass (see `simplify`).
ROUNDS = 4


def _plane_quadrics(pos, tri):
    """``(t, 10)`` quadric coefficients of each triangle's unit-normal plane."""
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    length = np.linalg.norm(n, axis=1)
    n = n / np.maximum(length, 1e-30)[:, None]
    d = -np.einsum("ij,ij->i", n, p0)
    a, b, c = n[:, 0], n[:, 1], n[:, 2]
    q = np.stack([a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d], axis=1)
    q[length <= 1e-30] = 0.0
    return q


def vertex_quadrics(pos, tri) -> np.ndarray:
    """``(n, 10)``: each vertex's sum of its triangles' plane quadrics."""
    q = _plane_quadrics(pos, tri)
    n = pos.shape[0]
    out = np.empty((n, 10))
    flat = tri.reshape(-1)
    for k in range(10):
        out[:, k] = np.bincount(flat, weights=np.repeat(q[:, k], 3), minlength=n)
    return out


def _evaluate(q, v):
    """``v^T Q v`` for homogeneous ``v = (x, y, z, 1)``, row-wise."""
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    return (q[:, 0] * x * x + 2 * q[:, 1] * x * y + 2 * q[:, 2] * x * z + 2 * q[:, 3] * x
            + q[:, 4] * y * y + 2 * q[:, 5] * y * z + 2 * q[:, 6] * y
            + q[:, 7] * z * z + 2 * q[:, 8] * z + q[:, 9])


def _optimal(q, pa, pb):
    """Each edge's best point: the quadric's minimum, else the best of a, b, mid.

    The 3x3 system ``A v = -b`` is solved by its adjugate (Cramer's rule),
    written out: ``np.linalg.solve`` on millions of 3x3 systems was a third of
    the time.
    """
    a00, a01, a02, a11, a12, a22 = q[:, 0], q[:, 1], q[:, 2], q[:, 4], q[:, 5], q[:, 7]
    b0, b1, b2 = -q[:, 3], -q[:, 6], -q[:, 8]
    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    det = a00 * c00 + a01 * c01 + a02 * c02
    scale = np.maximum(np.maximum(np.abs(a00), np.abs(a11)), np.abs(a22)) ** 3
    good = np.abs(det) > 1e-9 * np.maximum(scale, 1e-300)
    inv = np.where(good, 1.0 / np.where(good, det, 1.0), 0.0)
    v = np.stack([(c00 * b0 + c01 * b1 + c02 * b2) * inv,
                  (c01 * b0 + c11 * b1 + c12 * b2) * inv,
                  (c02 * b0 + c12 * b1 + c22 * b2) * inv], axis=1)
    mid = (pa + pb) * 0.5
    # A point far off the edge is a near-singular artefact: fall back.
    span = np.linalg.norm(pb - pa, axis=1)
    use = ~good | (np.linalg.norm(v - mid, axis=1) > 2.0 * span + 1e-12)
    if use.any():
        qa, ea, eb, em = q[use], pa[use], pb[use], mid[use]
        costs = np.stack([_evaluate(qa, ea), _evaluate(qa, eb), _evaluate(qa, em)], axis=1)
        best = np.argmin(costs, axis=1)[:, None]
        v[use] = np.where(best == 0, ea, np.where(best == 1, eb, em))
    return v


def _edges(tri):
    """Unique undirected edges ``(e, 2)`` and how many triangles use each."""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e.sort(axis=1)
    n = int(tri.max()) + 1 if tri.size else 1
    key = e[:, 0].astype(np.int64) * n + e[:, 1]
    uniq, counts = np.unique(key, return_counts=True)
    edges = np.stack([uniq // n, uniq % n], axis=1).astype(np.intp)
    return edges, counts


def _normals(pos, tri):
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    return np.cross(p1 - p0, p2 - p0)


def simplify(positions, triangles, target: int, *, locked=None, max_passes: int = 64,
             max_error: float = np.inf, tags=None):
    """Simplify a triangle mesh to about ``target`` triangles.

    Parameters
    ----------
    positions : numpy.ndarray
        ``(n, 3)`` vertex positions.
    triangles : numpy.ndarray
        ``(t, 3)`` vertex indices.
    target : int
        Stop once at most this many triangles remain.
    locked : numpy.ndarray, optional
        ``(n,)`` bool: vertices that must not move (a group's outer boundary).
        Open-boundary vertices of the mesh are locked in addition.
    max_error : float, optional
        Never take a collapse whose error (``sqrt(cost)``) exceeds this.
    tags : numpy.ndarray, optional
        ``(t,)`` a label per triangle (a Nanite group), carried with the
        triangles that survive; when given, two more results are returned.

    Returns
    -------
    positions : numpy.ndarray
        ``(n, 3)`` -- the same rows, moved; a collapsed vertex's row is unused.
    triangles : numpy.ndarray
        ``(t', 3)`` ``np.intp`` indices into ``positions``.
    error : float
        The largest ``sqrt(cost)`` of a collapse taken (0 when none was).
    tags : numpy.ndarray
        Only with ``tags``: the surviving triangles' labels.
    vertex_error : numpy.ndarray
        Only with ``tags``: ``(n,)`` the largest error of any collapse a
        vertex took part in, through every collapse it inherited.
    """
    pos = np.array(positions, dtype=np.float64).reshape(-1, 3)
    tri = np.asarray(triangles, dtype=np.intp).reshape(-1, 3)
    n = pos.shape[0]
    tag = None if tags is None else np.asarray(tags).reshape(-1).copy()
    verr = np.zeros(n)
    lock = np.zeros(n, dtype=bool) if locked is None else np.asarray(locked, bool).copy()
    quad = vertex_quadrics(pos, tri)
    error = 0.0
    edges, counts = _edges(tri)
    lock[edges[counts == 1].reshape(-1)] = True      # open boundary: keep the outline
    for _ in range(max_passes):
        if tri.shape[0] <= target:
            break
        edges, counts = _edges(tri)
        ea, eb = edges[:, 0], edges[:, 1]
        la, lb = lock[ea], lock[eb]
        allowed = ~(la & lb) & (counts == 2)
        q = quad[ea] + quad[eb]
        v = _optimal(q, pos[ea], pos[eb])
        v = np.where(la[:, None], pos[ea], np.where(lb[:, None], pos[eb], v))
        cost = np.maximum(_evaluate(q, v), 0.0)
        allowed &= np.sqrt(cost) <= max_error
        if not allowed.any():
            break
        # An independent set: each edge must be the cheapest of both its ends.
        order = np.argsort(np.where(allowed, cost, np.inf), kind="stable")
        rank = np.empty(len(cost), dtype=np.intp)
        rank[order] = np.arange(len(cost), dtype=np.intp)
        big = np.iinfo(np.intp).max
        pick = np.zeros(len(cost), dtype=bool)
        claimed = np.zeros(n, dtype=bool)
        open_ = allowed.copy()
        # A few rounds per pass: after the local minima are taken, their
        # vertices are claimed and the next-cheapest edges between unclaimed
        # vertices get their turn -- towards a maximal matching without
        # recomputing edges and costs (each pass is the expensive part).
        for _round in range(ROUNDS):
            rank_m = np.where(open_, rank, big)
            best = np.full(n, big, dtype=np.intp)
            np.minimum.at(best, ea, rank_m)
            np.minimum.at(best, eb, rank_m)
            new = open_ & (best[ea] == rank) & (best[eb] == rank)
            if not new.any():
                break
            pick |= new
            claimed[ea[new]] = True
            claimed[eb[new]] = True
            open_ &= ~claimed[ea] & ~claimed[eb]
        # No more than the budget needs (two triangles per collapse).
        need = max((tri.shape[0] - target + 1) // 2, 1)
        picked = np.flatnonzero(pick)
        if len(picked) > need:
            picked = picked[np.argsort(cost[picked], kind="stable")[:need]]
        if len(picked) == 0:
            break
        # Which vertex survives: the locked one, else `a`.
        keep = np.where(lb[picked], eb[picked], ea[picked])
        gone = np.where(lb[picked], ea[picked], eb[picked])
        for attempt in range(2):
            remap = np.arange(n, dtype=np.intp)
            remap[gone] = keep
            new_pos = pos.copy()
            new_pos[keep] = v[picked]
            moved = np.zeros(n, dtype=bool)
            moved[keep] = True
            moved[gone] = True
            touched = moved[tri].any(axis=1)
            t_new = remap[tri[touched]]
            alive = ((t_new[:, 0] != t_new[:, 1]) & (t_new[:, 1] != t_new[:, 2])
                     & (t_new[:, 0] != t_new[:, 2]))
            n_old = _normals(pos, tri[touched])
            n_new = _normals(new_pos, t_new)
            dots = np.einsum("ij,ij->i", n_old, n_new)
            flip = alive & (dots <= FLIP_COS * np.linalg.norm(n_old, axis=1)
                            * np.linalg.norm(n_new, axis=1))
            if not flip.any() or attempt == 1:
                break
            # Reject every collapse that touches a flipped triangle.
            bad = np.zeros(n, dtype=bool)
            bad[tri[touched][flip].reshape(-1)] = True
            ok = ~(bad[keep] | bad[gone])
            picked, keep, gone = picked[ok], keep[ok], gone[ok]
            if len(picked) == 0:
                break
        if len(picked) == 0:
            break
        if flip.any():
            # The second attempt still flips somewhere: drop those collapses.
            bad = np.zeros(n, dtype=bool)
            bad[tri[touched][flip].reshape(-1)] = True
            ok = ~(bad[keep] | bad[gone])
            picked, keep, gone = picked[ok], keep[ok], gone[ok]
            if len(picked) == 0:
                break
            remap = np.arange(n, dtype=np.intp)
            remap[gone] = keep
        pos[keep] = v[picked]
        quad[keep] = quad[keep] + quad[gone]
        step = np.sqrt(cost[picked])
        error = max(error, float(step.max()))
        verr[keep] = np.maximum(np.maximum(verr[keep], verr[gone]), step)
        tri = remap[tri]
        live = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
        tri = tri[live]
        if tag is not None:
            tag = tag[live]
    if tag is not None:
        return pos, tri, error, tag, verr
    return pos, tri, error
