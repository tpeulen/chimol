"""Mesh cluster DAG with locked-boundary simplification (PRD-129 N2).

Nanite's geometry (Karis, SIGGRAPH 2021), built from its description:

1. **Clusters.** The mesh's triangles are cut into clusters of at most
   :data:`CLUSTER_TRIS` (128), spatially: sorted by the Morton key of their
   centroids and cut in runs.
2. **Groups.** The clusters of a level are ordered by the Morton key of their
   centres and taken :data:`GROUP` (4) at a time. A group's **outer boundary**
   is every vertex its triangles share with another group's.
3. **Simplify each group to half, boundary locked.** One pass over the whole
   level (`geometry/simplify.py`, quadric error metrics) with every group
   boundary vertex locked, so a group's simplified mesh meets its neighbours'
   *unsimplified* meshes along exactly the same edges -- the property that
   makes a cut through the DAG crack-free.
4. **Re-split** each group's simplified triangles into clusters: the next
   level. Repeat until one cluster is left.

Every cluster records two (error, LOD sphere) pairs, as in the paper:

- **own**: the error of the simplification that made it (0 for a leaf) and
  the LOD sphere of the group it was made from;
- **parent**: the error and LOD sphere of the group it is itself simplified
  in at the next level (``inf`` for the root).

All the clusters made from one group share the group's values, and every
child of that group carries them as its parent values, so the cut
(``own <= tau < parent``, `render/nanite/lod.py`) switches a whole group at
once. Errors are forced monotone (a group's error is at least its children's
own errors) and a group's LOD sphere encloses its children's, so the cut is
one cluster per root-to-leaf path.

Vertices: each level keeps its own compacted vertex rows (a level's
simplification moves vertices, and the level below must not see that); a
locked boundary vertex keeps its position exactly, which is what the cut's
watertightness rests on. Pure NumPy, ``np.intp`` indices.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .simplify import simplify

#: Triangles per cluster (Nanite's 128).
CLUSTER_TRIS = 128
#: Clusters per group (Nanite takes 8-32 by graph partition; 8 here, in
#: Morton order).
GROUP = 8
INF_ERROR = 3.0e38


def _morton(points: np.ndarray) -> np.ndarray:
    """A 30-bit Morton (Z-order) key per point, over the points' own box."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) == 0:
        return np.zeros(0, dtype=np.uint64)
    lo, hi = p.min(axis=0), p.max(axis=0)
    q = np.clip((p - lo) / np.maximum(hi - lo, 1e-12) * 1023.0, 0, 1023).astype(np.uint64)

    def spread(x):
        x = (x | (x << 16)) & 0x030000FF
        x = (x | (x << 8)) & 0x0300F00F
        x = (x | (x << 4)) & 0x030C30C3
        return (x | (x << 2)) & 0x09249249

    return spread(q[:, 0]) | (spread(q[:, 1]) << 1) | (spread(q[:, 2]) << 2)


def _split(tri_centres: np.ndarray, size: int):
    """Order triangles spatially and cut every ``size``: ``(order, starts)``."""
    order = np.argsort(_morton(tri_centres), kind="stable").astype(np.intp)
    starts = np.arange(0, len(order), size, dtype=np.intp)
    return order, starts


def _sphere(points: np.ndarray) -> np.ndarray:
    """A bounding sphere ``(cx, cy, cz, r)`` (centre of the box, max reach)."""
    if len(points) == 0:
        return np.zeros(4)
    c = (points.min(axis=0) + points.max(axis=0)) * 0.5
    return np.array([*c, float(np.linalg.norm(points - c, axis=1).max())])


def _run_spheres(corners: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Per run of triangles (``corners`` ``(t, 3, 3)``): box-centred bounding spheres."""
    lo = np.minimum.reduceat(corners.min(axis=1), starts, axis=0)
    hi = np.maximum.reduceat(corners.max(axis=1), starts, axis=0)
    c = (lo + hi) * 0.5
    owner = np.repeat(np.arange(len(starts), dtype=np.intp), np.diff(np.append(starts, len(corners))))
    reach = np.linalg.norm(corners - c[owner][:, None, :], axis=2).max(axis=1)
    return np.concatenate([c, np.maximum.reduceat(reach, starts)[:, None]], axis=1)


def _enclose_runs(spheres: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Per run of spheres: a sphere containing them all (box-centred)."""
    lo = np.minimum.reduceat(spheres[:, :3] - spheres[:, 3:4], starts, axis=0)
    hi = np.maximum.reduceat(spheres[:, :3] + spheres[:, 3:4], starts, axis=0)
    c = (lo + hi) * 0.5
    owner = np.repeat(np.arange(len(starts), dtype=np.intp), np.diff(np.append(starts, len(spheres))))
    reach = np.linalg.norm(spheres[:, :3] - c[owner], axis=1) + spheres[:, 3]
    return np.concatenate([c, np.maximum.reduceat(reach, starts)[:, None]], axis=1)


def _enclose(spheres: np.ndarray) -> np.ndarray:
    """A sphere containing every sphere in ``spheres``."""
    lo = (spheres[:, :3] - spheres[:, 3:4]).min(axis=0)
    hi = (spheres[:, :3] + spheres[:, 3:4]).max(axis=0)
    c = (lo + hi) * 0.5
    return np.array([*c, float((np.linalg.norm(spheres[:, :3] - c, axis=1) + spheres[:, 3]).max())])


def _cluster_pairs(tri: np.ndarray, cl_starts: np.ndarray):
    """``(a, b, w)``: cluster pairs sharing ``w`` vertices (their boundary)."""
    k = len(cl_starts)
    tri_cluster = np.repeat(np.arange(k, dtype=np.intp), np.diff(np.append(cl_starts, len(tri))))
    vc = np.unique(tri.reshape(-1).astype(np.int64) * k + np.repeat(tri_cluster, 3))
    v, c = vc // k, (vc % k).astype(np.intp)
    pairs = []
    for off in range(1, 8):            # a vertex is shared by a handful of clusters
        same = v[off:] == v[:-off]
        if not same.any():
            break
        pairs.append(np.stack([c[:-off][same], c[off:][same]], axis=1))
    if not pairs:
        return np.zeros(0, np.intp), np.zeros(0, np.intp), np.zeros(0, np.int64)
    p = np.concatenate(pairs)
    p.sort(axis=1)
    key = p[:, 0].astype(np.int64) * k + p[:, 1]
    uniq, w = np.unique(key, return_counts=True)
    return (uniq // k).astype(np.intp), (uniq % k).astype(np.intp), w


def _group_clusters(tri: np.ndarray, cl_starts: np.ndarray, group: int) -> np.ndarray:
    """Group clusters by heavy-edge matching on their shared boundaries.

    Nanite partitions the cluster graph so that groups share as few edges as
    possible -- otherwise a boundary locked at one level is locked again at
    the next, keeps its full vertex density, and the simplification stalls
    (measured: with groups cut from the Morton order of cluster centres, the
    locked share of a bumpy sphere's vertices rose 17% -> 63% over five
    levels and each level removed only 25% of its triangles). This does what
    a multilevel partitioner's coarsening does: pair every cluster with the
    unpaired neighbour it shares the most vertices with, heaviest pairs
    first, and repeat on the pairs until groups of about ``group``. The
    boundaries the last level locked are long, so they are the heaviest
    pairs, and they become group interiors.
    """
    k = len(cl_starts)
    node = np.arange(k, dtype=np.intp)          # cluster -> current super-node
    a, b, w = _cluster_pairs(tri, cl_starts)
    size = np.ones(k, dtype=np.intp)
    rounds = max(int(np.ceil(np.log2(max(group, 2)))), 1)
    for _ in range(rounds):
        sa, sb = node[a], node[b]
        keep = sa != sb
        if not keep.any():
            break
        sa, sb, sw = sa[keep], sb[keep], w[keep]
        m = int(node.max()) + 1
        key = np.minimum(sa, sb).astype(np.int64) * m + np.maximum(sa, sb)
        uniq, inv = np.unique(key, return_inverse=True)
        weight = np.bincount(inv, weights=sw)
        ua, ub = (uniq // m).astype(np.intp), (uniq % m).astype(np.intp)
        order = np.argsort(-weight, kind="stable")
        matched = np.full(m, -1, dtype=np.intp)
        sizes = np.bincount(node, minlength=m)
        for e in order:                          # greedy matching: heaviest first
            x, y = int(ua[e]), int(ub[e])
            if matched[x] < 0 and matched[y] < 0 and sizes[x] + sizes[y] <= group:
                matched[x] = y
                matched[y] = x
        target = np.arange(m, dtype=np.intp)
        paired = matched >= 0
        target[paired] = np.minimum(np.arange(m)[paired], matched[paired])
        node = target[node]
        _, node = np.unique(node, return_inverse=True)
        node = node.astype(np.intp)
    del size
    return node


@dataclass
class MeshDAG:
    """The cluster DAG of one mesh (see the module docstring)."""

    positions: np.ndarray      # (v, 3) float32, every level's vertex rows
    normals: np.ndarray | None
    colors: np.ndarray | None
    indices: np.ndarray        # (3 * t_total,) uint32, cluster after cluster
    first: np.ndarray          # (k,) first index of each cluster in `indices`
    count: np.ndarray          # (k,) indices (3 x triangles) of each cluster
    bounds: np.ndarray         # (k, 4) cluster bounding sphere (culling)
    lod: np.ndarray            # (k, 12): own sphere, parent sphere, own err, parent err
    level: np.ndarray          # (k,)
    group: np.ndarray          # (k,) the group a cluster is simplified in (-1: root)
    timings: dict = field(default_factory=dict)

    @property
    def clusters(self) -> int:
        return int(self.first.shape[0])

    def triangles(self, selected: np.ndarray) -> np.ndarray:
        """The ``(t, 3)`` triangles of the clusters ``selected`` (a bool mask)."""
        idx = np.flatnonzero(selected)
        if len(idx) == 0:
            return np.zeros((0, 3), dtype=np.intp)
        parts = [self.indices[self.first[i]:self.first[i] + self.count[i]] for i in idx]
        return np.concatenate(parts).astype(np.intp).reshape(-1, 3)


def build(positions, triangles, normals=None, colors=None, *,
          cluster_tris: int = CLUSTER_TRIS, group: int = GROUP,
          max_levels: int = 24) -> MeshDAG:
    """Build the cluster DAG of a triangle mesh.

    Parameters
    ----------
    positions : numpy.ndarray
        ``(n, 3)`` vertex positions.
    triangles : numpy.ndarray
        ``(t, 3)`` (or flat) vertex indices.
    normals, colors : numpy.ndarray, optional
        Per-vertex attributes, carried with the vertex that survives a
        collapse.
    """
    import time

    started = time.perf_counter()
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    tri = np.asarray(triangles, dtype=np.intp).reshape(-1, 3)
    nrm = None if normals is None else np.asarray(normals, dtype=np.float32).reshape(len(pos), -1)
    col = None if colors is None else np.asarray(colors, dtype=np.float32).reshape(len(pos), -1)

    out_pos, out_nrm, out_col = [], [], []
    out_idx, out_first, out_count, out_bounds = [], [], [], []
    own_sphere, own_err, out_level = [], [], []
    base_vertex = 0
    base_index = 0
    # Clusters of the current level: arrays of triangle index lists.
    order, starts = _split(pos[tri].mean(axis=1), cluster_tris)
    tri = tri[order]
    cl_starts = starts                       # cluster -> first triangle (current level)
    cl_ids = []                              # global id of each current cluster
    level = 0
    parent_of: dict = {}                     # global cluster id -> group key
    groups_err: list = []                    # per global group id
    groups_sphere: list = []
    group_of_cluster = []                    # filled per cluster (global)
    timings = {"simplify": 0.0}

    def emit(level_pos, level_nrm, level_col, level_tri, cstarts, err, sphere_of):
        """Append a level's clusters; returns their global ids."""
        nonlocal base_vertex, base_index
        used = np.unique(level_tri)
        remap = np.full(len(level_pos), -1, dtype=np.intp)
        remap[used] = np.arange(len(used), dtype=np.intp)
        out_pos.append(level_pos[used])
        if level_nrm is not None:
            out_nrm.append(level_nrm[used])
        if level_col is not None:
            out_col.append(level_col[used])
        local = remap[level_tri] + base_vertex
        base_vertex += len(used)
        k = len(cstarts)
        counts = 3 * np.diff(np.append(cstarts, len(level_tri)))
        out_idx.append(local.reshape(-1))
        out_first.extend((base_index + 3 * cstarts).tolist())
        out_count.extend(counts.tolist())
        base_index += int(local.size)
        out_bounds.extend(list(_run_spheres(level_pos[level_tri], cstarts)))
        own_err.extend(list(err))
        own_sphere.extend(list(sphere_of))
        out_level.extend([level] * k)
        group_of_cluster.extend([-1] * k)
        return np.arange(len(out_first) - k, len(out_first), dtype=np.intp)

    leaf_spheres = _run_spheres(pos[tri], cl_starts)
    cl_ids = emit(pos, nrm, col, tri, cl_starts, np.zeros(len(cl_starts)), leaf_spheres)

    while len(cl_ids) > 1 and level < max_levels:
        level += 1
        k = len(cl_ids)
        ends = np.append(cl_starts[1:], len(tri))
        cgroup = _group_clusters(tri, cl_starts, group)
        n_groups = int(cgroup.max()) + 1
        tri_group = np.repeat(cgroup, np.diff(np.append(cl_starts, len(tri))))
        # The group boundary: vertices used by more than one group.
        first_g = np.full(len(pos), -1, dtype=np.intp)
        flat_v = tri.reshape(-1)
        flat_g = np.repeat(tri_group, 3)
        lock = np.zeros(len(pos), dtype=bool)
        order_v = np.lexsort((flat_g, flat_v))
        sv, sg = flat_v[order_v], flat_g[order_v]
        same_v = sv[1:] == sv[:-1]
        lock[sv[1:][same_v & (sg[1:] != sg[:-1])]] = True
        del first_g
        t0 = time.perf_counter()
        new_pos, new_tri, _err, new_group, verr = simplify(
            pos, tri, max(len(tri) // 2, 1), locked=lock, tags=tri_group)
        timings["simplify"] += time.perf_counter() - t0
        # Per group: its error (monotone over its children) and LOD sphere.
        child_err = np.asarray(own_err, dtype=np.float64)[cl_ids]
        child_sph = np.asarray(own_sphere, dtype=np.float64)[cl_ids]
        g_err = np.zeros(n_groups)
        np.maximum.at(g_err, new_group, verr[new_tri].max(axis=1))
        np.maximum.at(g_err, cgroup, child_err)
        corder = np.argsort(cgroup, kind="stable")
        g_sph = _enclose_runs(child_sph[corder], np.flatnonzero(
            np.diff(cgroup[corder], prepend=-1)).astype(np.intp))
        if len(new_tri):
            torder = np.argsort(new_group, kind="stable")
            tg = new_group[torder]
            tstarts = np.flatnonzero(np.diff(tg, prepend=-1)).astype(np.intp)
            tsph = _run_spheres(new_pos[new_tri[torder]], tstarts)
            both = np.stack([g_sph[tg[tstarts]], tsph], axis=1).reshape(-1, 4)
            g_sph[tg[tstarts]] = _enclose_runs(both, np.arange(0, len(both), 2, dtype=np.intp))
        gid0 = len(groups_err)
        groups_err.extend(g_err.tolist())
        groups_sphere.extend(list(g_sph))
        for local_c, gid in zip(cl_ids, cgroup):
            group_of_cluster[local_c] = gid0 + int(gid)
        if len(new_tri) >= len(tri) * 0.95:
            # Nothing left to simplify (every vertex locked or folded): stop
            # here; the current clusters become roots.
            for local_c in cl_ids:
                group_of_cluster[local_c] = -1
            groups_err = groups_err[:gid0]
            groups_sphere = groups_sphere[:gid0]
            break
        # Re-split each group's triangles into clusters: the next level.
        # One sort: by group, then by Morton key inside the group; then cut
        # each group's run every `cluster_tris` triangles.
        key = new_group.astype(np.uint64) << np.uint64(32) | _morton(new_pos[new_tri].mean(axis=1))
        gorder = np.argsort(key, kind="stable").astype(np.intp)
        new_tri, new_group = new_tri[gorder], new_group[gorder]
        g_first = np.flatnonzero(np.diff(new_group, prepend=-1)).astype(np.intp)
        first_of = np.repeat(g_first, np.diff(np.append(g_first, len(new_tri))))
        local = np.arange(len(new_tri), dtype=np.intp) - first_of
        cl_starts = np.flatnonzero(local % cluster_tris == 0).astype(np.intp)
        cg = new_group[cl_starts]
        tri = new_tri
        pos = new_pos
        cl_ids = emit(pos, nrm, col, tri, cl_starts, g_err[cg], g_sph[cg])

    k_total = len(out_first)
    lod = np.zeros((k_total, 12), dtype=np.float32)
    own_sph = np.asarray(own_sphere, dtype=np.float64)
    lod[:, 0:4] = own_sph
    lod[:, 8] = np.asarray(own_err)
    gids = np.asarray(group_of_cluster, dtype=np.intp)
    has = gids >= 0
    if has.any():
        gs = np.asarray(groups_sphere, dtype=np.float64)
        ge = np.asarray(groups_err, dtype=np.float64)
        lod[has, 4:8] = gs[gids[has]]
        lod[has, 9] = ge[gids[has]]
    lod[~has, 4:8] = own_sph[~has]
    lod[~has, 9] = INF_ERROR
    timings["total"] = time.perf_counter() - started
    return MeshDAG(
        positions=np.concatenate(out_pos).astype(np.float32),
        normals=None if not out_nrm else np.concatenate(out_nrm),
        colors=None if not out_col else np.concatenate(out_col),
        indices=np.concatenate(out_idx).astype(np.uint32),
        first=np.asarray(out_first, dtype=np.intp),
        count=np.asarray(out_count, dtype=np.intp),
        bounds=np.asarray(out_bounds, dtype=np.float32),
        lod=lod, level=np.asarray(out_level, dtype=np.intp), group=gids,
        timings=timings)


def watertight(dag: MeshDAG, selected: np.ndarray, decimals: int = 5) -> int:
    """Edges of the cut used by one triangle only (0 for a closed, crack-free cut).

    Vertices are welded by position (rounded to ``decimals``), because two
    levels meet at a locked boundary through *different* rows that hold the
    same position.
    """
    tri = dag.triangles(selected)
    if len(tri) == 0:
        return 0
    p = np.round(dag.positions.astype(np.float64), decimals)
    _, weld = np.unique(p, axis=0, return_inverse=True)
    t = weld.reshape(-1)[tri]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e.sort(axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum())
