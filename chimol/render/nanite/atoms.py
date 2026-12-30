"""The atom cluster hierarchy (PRD-129 N1).

Leaves are WP4's clusters: the pack-time Morton order of an impostor object
cut every :data:`LEAF` rows. A parent cluster stands for :data:`BRANCH`
consecutive children (consecutive in Morton order, so spatially compact) with
at most :data:`LEAF` spheres: their ``BRANCH * LEAF`` spheres merged in
consecutive groups of ``BRANCH``. Repeated until one root.

A merged sphere keeps its members' volume (``r = (sum r_i^3)^(1/3)``, capped
at their bounding radius), sits at their volume-weighted centre and takes
their volume-weighted colour and occlusion. Its **error** bounds the
two-sided distance between its surface and the atoms it stands for:

- *protrusion*: an atom reaching out of it, ``max_i(d_i + r_i + e_i) - r``;
- *bulge*: it reaching where no atom is, ``min_i(r + d_i - r_i) + max_i e_i``
  (the member that best contains it),

with ``d_i`` the member's distance from the centre and ``e_i`` the member's
own error (atoms have 0). A cluster's error is its spheres' largest, then
forced monotone up the tree.

Everything is NumPy over whole levels (``reduceat`` over sorted runs): no
Python loop over clusters, so it builds in the page as well. Index arrays are
``np.intp`` (wasm32 NumPy refuses int64 indices).

The result (:class:`AtomHierarchy`) is what the GPU cut reads:

- ``rows``: every level's spheres, leaves first, so the vertex buffer of an
  *extended* geometry (:func:`extended_geometry`) holds them all and WP4's
  compaction copies the chosen clusters' rows exactly as it copied leaves;
- ``clusters``: WP4's ``(k, 8)`` records (cull sphere, first row, count);
- ``lod``: ``(k, 12)`` -- the cluster's LOD sphere, its parent's LOD sphere,
  its error and its parent's error (``inf`` for the root).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

#: Spheres per cluster (WP4's ``CLUSTER_ROWS``).
LEAF = 64
#: Children per parent; a parent's spheres are its children's merged in
#: groups of this many, so every level has ``1/BRANCH`` the spheres.
BRANCH = 4
#: The root's parent error: never projected below any ``tau``.
INF_ERROR = np.float32(3.0e38)


@dataclass
class AtomHierarchy:
    """The cluster tree of one atom object (see the module docstring)."""

    positions: np.ndarray     # (rows, 3) float32: leaves (Morton order), then each level
    radii: np.ndarray         # (rows,) float32
    colors: np.ndarray        # (rows, 4) float32
    occlusion: np.ndarray | None
    clusters: np.ndarray      # (k, 8) float32: cull sphere, first/count as u32 bits
    lod: np.ndarray           # (k, 12) float32: lod sphere, parent lod sphere, err, parent err
    level: np.ndarray         # (k,) intp: 0 for leaves
    parent: np.ndarray        # (k,) intp: -1 for the root
    atoms: int                # leaf rows

    @property
    def count(self) -> int:
        return int(self.clusters.shape[0])


def _run_starts(n: int, size: int) -> np.ndarray:
    return np.arange(0, n, max(int(size), 1), dtype=np.intp)


def _bounding(pos, rad, starts, n):
    """Per run: mean centre and the radius reaching every member sphere."""
    counts = np.diff(np.append(starts, n))
    centres = np.add.reduceat(pos, starts, axis=0) / counts[:, None]
    owner = np.repeat(np.arange(len(starts), dtype=np.intp), counts)
    reach = np.linalg.norm(pos - centres[owner], axis=1) + rad
    return centres, np.maximum.reduceat(reach, starts), owner


def _merge(pos, rad, col, occ, err, starts):
    """Merge each run ``[starts[i], starts[i+1])`` into one sphere."""
    n = pos.shape[0]
    counts = np.diff(np.append(starts, n))
    owner = np.repeat(np.arange(len(starts), dtype=np.intp), counts)
    w = np.maximum(rad.astype(np.float64) ** 3, 1e-12)
    wsum = np.add.reduceat(w, starts)
    centre = np.add.reduceat(pos * w[:, None], starts, axis=0) / wsum[:, None]
    d = np.linalg.norm(pos - centre[owner], axis=1)
    bound = np.maximum.reduceat(d + rad, starts)
    radius = np.minimum(np.cbrt(wsum), bound)
    protrusion = np.maximum.reduceat(d + rad + err, starts) - radius
    bulge = (np.minimum.reduceat(d - rad, starts) + radius
             + np.maximum.reduceat(err, starts))
    error = np.maximum(np.maximum(protrusion, bulge), 0.0)
    colour = np.add.reduceat(col * w[:, None], starts, axis=0) / wsum[:, None]
    occlusion = (None if occ is None
                 else np.add.reduceat(occ * w, starts) / wsum)
    return centre, radius, colour, occlusion, error


def _kmeans_labels(pos, rad, sphere_parent, parent_first, local, label, k, iters,
                   chunk: int = 256):
    """Regroup each parent's spheres into at most ``k`` groups by k-means.

    Seeded with ``label`` (the Morton groups); ``iters`` Lloyd steps,
    volume-weighted, batched over ``chunk`` parents at a time with every
    parent's spheres padded to its largest. Returns new labels in ``[0, k)``.
    """
    labels = label.copy()
    n_parent = int(sphere_parent[-1]) + 1 if len(sphere_parent) else 0
    counts = np.bincount(sphere_parent, minlength=n_parent)
    width = int(counts.max()) if n_parent else 0
    w = np.maximum(rad.astype(np.float64) ** 3, 1e-12)
    for p0 in range(0, n_parent, chunk):
        p1 = min(p0 + chunk, n_parent)
        lo, hi = int(parent_first[p0]), int(parent_first[p1]) if p1 < n_parent else len(pos)
        sp = sphere_parent[lo:hi] - p0
        loc = local[lo:hi]
        c = p1 - p0
        grid = np.zeros((c, width, 3))
        gw = np.zeros((c, width))
        grid[sp, loc] = pos[lo:hi]
        gw[sp, loc] = w[lo:hi]
        valid = np.zeros((c, width), dtype=bool)
        valid[sp, loc] = True
        lab = np.zeros((c, width), dtype=np.intp)
        lab[sp, loc] = labels[lo:hi]
        gw = gw * valid
        sq = (grid ** 2).sum(axis=2)                                # (c, n)
        flat = (np.arange(c, dtype=np.intp)[:, None] * k + lab).reshape(-1)
        for _ in range(iters):
            # Volume-weighted centres of the current groups (bincount, no one-hot).
            flat = (np.arange(c, dtype=np.intp)[:, None] * k + lab).reshape(-1)
            ww = gw.reshape(-1)
            mass = np.bincount(flat, weights=ww, minlength=c * k).reshape(c, k)
            centres = np.stack([np.bincount(flat, weights=ww * grid[:, :, a].reshape(-1),
                                            minlength=c * k) for a in range(3)],
                               axis=1).reshape(c, k, 3) / np.maximum(mass, 1e-30)[:, :, None]
            # |x - c|^2 = |x|^2 - 2 x.c + |c|^2, one batched matmul.
            d2 = (sq[:, :, None] - 2.0 * np.matmul(grid, centres.transpose(0, 2, 1))
                  + (centres ** 2).sum(axis=2)[:, None, :])
            d2 = np.where((mass <= 0.0)[:, None, :], np.inf, d2)
            lab = np.argmin(d2, axis=2).astype(np.intp)
        labels[lo:hi] = lab[sp, loc]
    return labels


def _enclosing(centres, radii, starts, n):
    """Per run: a sphere containing every member sphere (centred on their mean)."""
    counts = np.diff(np.append(starts, n))
    c = np.add.reduceat(centres, starts, axis=0) / counts[:, None]
    owner = np.repeat(np.arange(len(starts), dtype=np.intp), counts)
    reach = np.linalg.norm(centres - c[owner], axis=1) + radii
    return c, np.maximum.reduceat(reach, starts)


def build(positions, radii, colors, occlusion=None, perm=None, *,
          leaf: int = LEAF, branch: int = BRANCH, lloyd: int = 2) -> AtomHierarchy:
    """Build the hierarchy of an atom object.

    Parameters
    ----------
    positions, radii, colors, occlusion : numpy.ndarray
        The object's atoms (``(n, 3)``, ``(n,)``, ``(n, 4)``, ``(n,)`` or
        ``None``), in the geometry's own order.
    perm : numpy.ndarray, optional
        The pack-time Morton permutation (``geom.cluster[0]``); leaves are
        ``positions[perm]`` cut every ``leaf`` rows. Identity when ``None``.
    lloyd : int, optional
        k-means iterations that regroup a parent's spheres before they are
        merged (0: consecutive groups of ``branch`` in Morton order). Measured
        on 3J9M: Morton groups straddle the curve's jumps and a cluster's
        error is its worst sphere's, so they leave level-1 errors at 18.7 A
        median; see PRD-129 "Verified".
    """
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = int(pos.shape[0])
    perm = (np.arange(n, dtype=np.intp) if perm is None
            else np.asarray(perm, dtype=np.intp))
    pos = pos[perm]
    rad = (np.asarray(radii, dtype=np.float64).reshape(-1)[perm]
           if radii is not None else np.ones(n))
    col = (np.asarray(colors, dtype=np.float64).reshape(n, -1)[perm][:, :4]
           if colors is not None else np.full((n, 4), 0.7))
    if col.shape[1] < 4:
        col = np.concatenate([col, np.ones((n, 4 - col.shape[1]))], axis=1)
    occ = (np.asarray(occlusion, dtype=np.float64).reshape(n, -1)[perm][:, 0]
           if occlusion is not None else None)
    err = np.zeros(n)

    level_pos, level_rad, level_col, level_occ = [pos], [rad], [col], [occ]
    row_base = 0
    # Level 0: the leaves.
    starts = _run_starts(n, leaf)
    centres, reach, _owner = _bounding(pos, rad, starts, n)
    counts = np.diff(np.append(starts, n))
    nodes_first = [starts + row_base]
    nodes_count = [counts]
    nodes_cull = [np.concatenate([centres, reach[:, None]], axis=1)]
    nodes_err = [np.zeros(len(starts))]
    nodes_lod = [np.concatenate([centres, reach[:, None]], axis=1)]
    nodes_level = [np.zeros(len(starts), dtype=np.intp)]
    parents: list = []

    cur_pos, cur_rad, cur_col, cur_occ, cur_err = pos, rad, col, occ, err
    cur_node_starts = starts          # node -> first sphere, within the level
    level = 0
    row_base += n
    while len(cur_node_starts) > 1:
        level += 1
        k_child = len(cur_node_starts)
        m = cur_pos.shape[0]
        # Parents: consecutive children in groups of `branch`.
        group_starts = _run_starts(k_child, branch)
        parent_of_child = np.repeat(np.arange(len(group_starts), dtype=np.intp),
                                    np.diff(np.append(group_starts, k_child)))
        parents.append(parent_of_child)
        # Each parent's spheres are its children's (a contiguous slice),
        # merged in consecutive groups of `branch`.
        child_counts = np.diff(np.append(cur_node_starts, m))
        sphere_parent = np.repeat(parent_of_child, child_counts)
        parent_first = cur_node_starts[group_starts]
        local = np.arange(m, dtype=np.intp) - parent_first[sphere_parent]
        label = local // branch
        if lloyd > 0:
            label = _kmeans_labels(cur_pos, cur_rad, sphere_parent, parent_first,
                                   local, label, leaf, lloyd)
        key = sphere_parent * (leaf * branch * 4) + label
        order = np.argsort(key, kind="stable").astype(np.intp)
        key = key[order]
        cur_pos, cur_rad, cur_col, cur_err = (cur_pos[order], cur_rad[order],
                                              cur_col[order], cur_err[order])
        cur_occ = None if cur_occ is None else cur_occ[order]
        sphere_parent = sphere_parent[order]
        merge_starts = np.flatnonzero(np.diff(key, prepend=-1)).astype(np.intp)
        npos, nrad, ncol, nocc, nerr = _merge(cur_pos, cur_rad, cur_col, cur_occ,
                                              cur_err, merge_starts)
        merged_parent = sphere_parent[merge_starts]
        node_starts = np.flatnonzero(np.diff(merged_parent, prepend=-1)).astype(np.intp)
        k = len(node_starts)
        mm = npos.shape[0]
        centres, reach, _owner = _bounding(npos, nrad, node_starts, mm)
        node_err = np.maximum.reduceat(nerr, node_starts)
        # Monotone up the tree: a parent is never more exact than a child.
        child_err = nodes_err[-1]
        node_err = np.maximum(node_err, np.maximum.reduceat(child_err, group_starts))
        # The LOD sphere contains the children's LOD spheres and its own spheres.
        child_lod = nodes_lod[-1]
        lc, lr = _enclosing(child_lod[:, :3], child_lod[:, 3], group_starts, k_child)
        lr = np.maximum(lr, np.linalg.norm(centres - lc, axis=1) + reach)
        nodes_first.append(node_starts + row_base)
        nodes_count.append(np.diff(np.append(node_starts, mm)))
        nodes_cull.append(np.concatenate([centres, reach[:, None]], axis=1))
        nodes_err.append(node_err)
        nodes_lod.append(np.concatenate([lc, lr[:, None]], axis=1))
        nodes_level.append(np.full(k, level, dtype=np.intp))
        level_pos.append(npos)
        level_rad.append(nrad)
        level_col.append(ncol)
        level_occ.append(nocc)
        row_base += mm
        cur_pos, cur_rad, cur_col, cur_occ, cur_err = npos, nrad, ncol, nocc, nerr
        cur_node_starts = node_starts

    # Global cluster ids: levels concatenated, leaves first.
    offsets = np.cumsum([0] + [len(f) for f in nodes_first]).astype(np.intp)
    k_total = int(offsets[-1])
    parent = np.full(k_total, -1, dtype=np.intp)
    for lv, pmap in enumerate(parents):
        parent[offsets[lv]:offsets[lv + 1]] = pmap + offsets[lv + 1]
    clusters = np.zeros((k_total, 8), dtype=np.float32)
    clusters[:, 0:4] = np.concatenate(nodes_cull)
    bits = clusters.view(np.uint32)
    bits[:, 4] = np.concatenate(nodes_first).astype(np.uint32)
    bits[:, 5] = np.concatenate(nodes_count).astype(np.uint32)
    lod_sphere = np.concatenate(nodes_lod)
    error = np.concatenate(nodes_err)
    lod = np.zeros((k_total, 12), dtype=np.float32)
    lod[:, 0:4] = lod_sphere
    lod[:, 8] = error
    has_parent = parent >= 0
    lod[has_parent, 4:8] = lod_sphere[parent[has_parent]]
    lod[has_parent, 9] = error[parent[has_parent]]
    lod[~has_parent, 4:8] = lod_sphere[~has_parent]
    lod[~has_parent, 9] = INF_ERROR
    occ_rows = (None if occ is None
                else np.concatenate(level_occ).astype(np.float32))
    return AtomHierarchy(
        positions=np.concatenate(level_pos).astype(np.float32),
        radii=np.concatenate(level_rad).astype(np.float32),
        colors=np.concatenate(level_col).astype(np.float32),
        occlusion=occ_rows, clusters=clusters, lod=lod,
        level=np.concatenate(nodes_level), parent=parent, atoms=n)


def for_geometry(geom) -> AtomHierarchy:
    """The hierarchy of a packed impostor geometry (its Morton order)."""
    perm = geom.cluster[0] if geom.cluster is not None else None
    return build(geom.positions, geom.radii, geom.colors, geom.occlusion, perm)


def extended_geometry(geom, hierarchy: AtomHierarchy):
    """``geom`` with every level's spheres as rows, leaves first.

    The rows are already in cluster order, so the permutation the vertex
    interleave applies is the identity (and for an instanced prototype the
    culler's ``perm`` maps a row to itself: the ids index these rows). The
    pack-time run table is kept for anything that reads it; it describes the
    leaves, which are the first ``atoms`` rows.
    """
    rows = hierarchy.positions.shape[0]
    identity = np.arange(rows, dtype=np.int32)
    table = geom.cluster[1] if geom.cluster is not None else np.zeros((0, 6), np.float32)
    radii = hierarchy.radii
    if geom.radii is not None and np.ndim(geom.radii) == 2:
        radii = radii.reshape(-1, 1)
    occlusion = hierarchy.occlusion
    if occlusion is not None and geom.occlusion is not None and np.ndim(geom.occlusion) == 2:
        occlusion = occlusion.reshape(-1, 1)
    return dataclasses.replace(
        geom, positions=hierarchy.positions, radii=radii, colors=hierarchy.colors,
        occlusion=occlusion, cluster=(identity, table),
        meta=dict(geom.meta, nanite_rows=rows))
