"""Edge extraction for meshes and dashed segments: what the ``lines``/``mesh`` styles draw."""
from __future__ import annotations

import numpy as np


def _triangle_edges(faces: np.ndarray) -> np.ndarray:
    """Unique undirected edges of a triangle list, as ``(M, 2)`` indices.

    Every interior edge is shared by two triangles, so drawing all three edges of
    each would send twice the lines needed -- on a contour with tens of thousands
    of triangles that is worth removing rather than leaving to the GPU.
    """
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if faces.size == 0:
        return np.zeros((0, 2), dtype=np.int32)
    edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    return edges.astype(np.int32)

def _square_mesh_edges(verts: np.ndarray, faces: np.ndarray) -> np.ndarray | None:
    """A *square mesh*: only edges in principal grid planes.

    Drawing every triangle edge of an isosurface is a scribble — tens of
    thousands of slivers, front and back at once, and the shape disappears
    into the hatching (the reported "mesh is broken"). Hiding every edge that does
    not lie in a grid plane leaves the clean net of contour lines where the
    surface crosses the x, y and z planes. The test is
    exact coordinate equality: a marching-cubes vertex sits on one grid edge,
    so two vertices share a plane precisely when one of their coordinates is
    identical — and that identity survives the per-axis step scaling and the
    origin shift bit-for-bit.

    Returns ``None`` when nothing qualifies — a *rotated* grid breaks the
    coordinate identity, and hiding every edge would draw no mesh at all; the
    caller falls back to the full wireframe there.
    """
    verts = np.asarray(verts)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if faces.size == 0:
        return None
    corners = verts[faces]  # (m, 3 corners, 3 xyz)
    kept = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        in_plane = (corners[:, a, :] == corners[:, b, :]).any(axis=1)
        if in_plane.any():
            kept.append(faces[in_plane][:, (a, b)])
    if not kept:
        return None
    edges = np.sort(np.concatenate(kept), axis=1)
    edges = np.unique(edges, axis=0)
    return edges.astype(np.int32)

def _dash_segments(
    pairs: np.ndarray, dash_length: float, gap: float
) -> np.ndarray:
    """Chop line segments into dashes.

    A measurement is dashed in PyMOL, and the line primitive here has no
    stipple, so the dashes are geometry: each ``(start, end)`` pair becomes a
    run of short segments spaced ``dash_length + gap`` apart, the last one
    clipped to the end so the dash pattern never overshoots the atom it points
    at.

    Parameters
    ----------
    pairs : (K, 2, 3) numpy.ndarray
        Segment endpoints.
    dash_length, gap : float
        Dash and gap size, in the same units as ``pairs``. A non-positive dash
        length means "solid", and the segments come back unchanged.

    Returns
    -------
    numpy.ndarray
        ``(2M, 3)`` dash endpoints, ready for a ``GL_LINES`` draw.
    """
    pairs = np.asarray(pairs, dtype=float).reshape(-1, 2, 3)
    if pairs.shape[0] == 0:
        return np.zeros((0, 3), dtype=float)
    period = float(dash_length) + max(float(gap), 0.0)
    if dash_length <= 0.0 or period <= 0.0:
        return pairs.reshape(-1, 3)

    out: list[np.ndarray] = []
    for start, end in pairs:
        direction = end - start
        total = float(np.linalg.norm(direction))
        if total <= 1e-9:
            continue
        unit = direction / total
        # A contact shorter than one period still has to be visible, so it
        # keeps a single dash rather than disappearing between two gaps.
        offsets = np.arange(0.0, total, period)
        for offset in offsets:
            stop = min(offset + dash_length, total)
            out.append(start + unit * offset)
            out.append(start + unit * stop)
    if not out:
        return np.zeros((0, 3), dtype=float)
    return np.asarray(out, dtype=float)
