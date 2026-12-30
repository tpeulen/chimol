"""Surface refinement for triangular meshes: subdivision and smoothing.

Marching-cubes isosurfaces extracted from volumetric density grids often carry
staircasing artifacts from regular grid sampling and high-frequency normal
noise. This module provides vectorized NumPy mesh-refinement routines:

1. :func:`subdivide_triangles` -- Standard dyadic (1-to-4) linear midpoint
   subdivision. Splits each triangle into four sub-triangles by connecting
   the midpoints of its three edges. Unique undirected edges are identified and
   welded so that adjacent faces share newly created midpoint vertices,
   preserving manifold closure and orientation.
2. :func:`smooth_vertex_positions` -- Iterative discrete Laplacian smoothing
   (umbrella operator) over the 1-ring neighborhood induced by triangle face
   incidence. Damps geometric noise and relaxes stepped contours without
   altering mesh connectivity or topological boundaries.
"""

from __future__ import annotations

import numpy as np

__all__ = ["smooth_vertex_positions", "subdivide_triangles"]


def subdivide_triangles(verts, faces, normals):
    """Refine a triangular surface mesh by 1-to-4 midpoint subdivision.

    Each triangle is partitioned into four sub-triangles by connecting the
    midpoints of its three edges. Unique undirected edges are identified and
    welded so that neighbouring triangles share their midpoint vertices,
    ensuring the surface remains topologically closed and continuous. Per-vertex
    normals at edge midpoints are computed by averaging the endpoint normals and
    normalizing to unit length.

    Parameters
    ----------
    verts : array_like, shape (N, 3)
        Coordinates of the input mesh vertices.
    faces : array_like, shape (M, 3)
        Indices of the triangular faces indexing into `verts`.
    normals : array_like, shape (N, 3)
        Unit normal vectors corresponding to each vertex in `verts`.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray)
        ``(new_verts, new_faces, new_normals)`` where:
        - ``new_verts`` contains the original vertices with unique edge
          midpoints appended, retaining the input dtype.
        - ``new_faces`` has shape ``(4 * M, 3)`` with consistent cyclic winding
          matching the original face orientation.
        - ``new_normals`` contains original normals with normalized midpoint
          normals appended, retaining the input dtype.
    """
    verts_arr = np.asarray(verts)
    faces_arr = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    normals_arr = np.asarray(normals)

    if faces_arr.size == 0:
        return verts_arr, faces_arr, normals_arr

    # Extract all three undirected edges for every triangular face:
    # edge 0-1, edge 1-2, edge 2-0.
    e01 = np.sort(faces_arr[:, [0, 1]], axis=1)
    e12 = np.sort(faces_arr[:, [1, 2]], axis=1)
    e20 = np.sort(faces_arr[:, [2, 0]], axis=1)
    all_edges = np.vstack([e01, e12, e20])

    # Weld identical edges across adjacent triangles to prevent topological tears
    unique_edges, edge_inverse = np.unique(all_edges, axis=0, return_inverse=True)
    n_orig_verts = verts_arr.shape[0]

    # Compute midpoints and averaged unit normals for each unique edge
    mid_positions = 0.5 * (verts_arr[unique_edges[:, 0]] + verts_arr[unique_edges[:, 1]])
    mid_normals = normals_arr[unique_edges[:, 0]] + normals_arr[unique_edges[:, 1]]
    lengths = np.linalg.norm(mid_normals, axis=1, keepdims=True)
    mid_normals = mid_normals / np.where(lengths > 1e-12, lengths, 1.0)

    # Offset indices of the new midpoint vertices
    n_faces = faces_arr.shape[0]
    mid01 = n_orig_verts + edge_inverse[:n_faces]
    mid12 = n_orig_verts + edge_inverse[n_faces:2 * n_faces]
    mid20 = n_orig_verts + edge_inverse[2 * n_faces:]

    # Construct the four sub-triangles preserving the original cyclic orientation
    # Sub-triangles at corners 0, 1, 2, and the central inscribed triangle:
    t0 = np.column_stack([faces_arr[:, 0], mid01, mid20])
    t1 = np.column_stack([mid01, faces_arr[:, 1], mid12])
    t2 = np.column_stack([mid20, mid12, faces_arr[:, 2]])
    t3 = np.column_stack([mid01, mid12, mid20])
    subdivided_faces = np.vstack([t0, t1, t2, t3])

    subdivided_verts = np.concatenate([
        verts_arr,
        mid_positions.astype(verts_arr.dtype, copy=False),
    ])
    subdivided_normals = np.concatenate([
        normals_arr,
        mid_normals.astype(normals_arr.dtype, copy=False),
    ])

    return subdivided_verts, subdivided_faces, subdivided_normals


def smooth_vertex_positions(
    verts,
    faces,
    factor: float = 0.3,
    iterations: int = 2,
):
    """Relax vertex positions or normals using iterative Laplacian smoothing.

    Performs uniform discrete Laplacian smoothing over the 1-ring neighborhood
    defined by incident triangular faces. In each iteration, each vertex moves
    by `factor` toward the mean of its adjacent face-corner neighbors:

        p_i <- (1 - factor) * p_i + factor * mean_{j in N(i)}(p_j)

    Vertices unreferenced by any face remain unmoved. The input array is not
    mutated in place.

    Parameters
    ----------
    verts : array_like, shape (N, D)
        Vertex coordinates or vector attributes (e.g. normals) to smooth.
    faces : array_like, shape (M, 3)
        Triangular face connectivity indices.
    factor : float, optional
        Fraction of displacement toward the neighbor centroid per iteration,
        in [0, 1] (default: 0.3).
    iterations : int, optional
        Number of relaxation iterations to perform (default: 2).

    Returns
    -------
    numpy.ndarray
        Smoothed vertex array with identical shape and dtype as `verts`.
    """
    verts_arr = np.asarray(verts)
    faces_arr = np.asarray(faces, dtype=np.int64).reshape(-1, 3)

    if faces_arr.size == 0 or iterations <= 0:
        return np.copy(verts_arr)

    pos = verts_arr.astype(np.float64, copy=True)
    is_1d = pos.ndim == 1
    if is_1d:
        pos = pos.reshape(-1, 1)

    n_verts = pos.shape[0]

    # In a triangle mesh, each incident face contributes its two opposing corners.
    # A vertex appearing k times across all faces has 2*k neighbor contributions.
    face_counts = np.bincount(faces_arr.ravel(), minlength=n_verts) * 2
    inv_counts = np.maximum(face_counts, 1).astype(np.float64)
    active = face_counts > 0

    f0 = faces_arr[:, 0]
    f1 = faces_arr[:, 1]
    f2 = faces_arr[:, 2]

    alpha = float(factor)
    beta = 1.0 - alpha

    for _ in range(int(iterations)):
        accum = np.zeros_like(pos)
        for d in range(pos.shape[1]):
            coord = pos[:, d]
            sum0 = np.bincount(f0, weights=coord[f1] + coord[f2], minlength=n_verts)
            sum1 = np.bincount(f1, weights=coord[f0] + coord[f2], minlength=n_verts)
            sum2 = np.bincount(f2, weights=coord[f0] + coord[f1], minlength=n_verts)
            accum[:, d] = (sum0 + sum1 + sum2) / inv_counts

        pos[active] = beta * pos[active] + alpha * accum[active]

    if is_1d:
        pos = pos.reshape(-1)

    return pos.astype(verts_arr.dtype, copy=False)
