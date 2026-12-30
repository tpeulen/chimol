"""Thermal ellipsoids as triangles: for the ray tracer and mesh export.

The viewport draws an ANISOU ellipsoid as an analytic quadric impostor
(``render/wgsl/ellipsoid.wgsl``); the ray tracer has spheres and triangles,
and a mesh file has only triangles, so both take this: a unit icosphere
placed by each ellipsoid's semi-axes, ``p = c + u @ axes`` (the rows of
``axes`` are the semi-axis vectors), with each normal carried by the inverse
transpose -- ``n = u @ inv(axes).T`` normalised -- so a stretched sphere is lit
as the ellipsoid it now is, not as the sphere it was.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def icosphere(subdivisions: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """``(vertices (v, 3) unit, faces (f, 3) int32)``, outward-wound."""
    t = (1.0 + 5.0 ** 0.5) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
             (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.asarray(p, dtype=float) / np.linalg.norm(p) for p in verts]
    for _ in range(int(subdivisions)):
        cache: dict = {}

        def middle(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[key] = len(v) - 1
            return cache[key]

        refined = []
        for a, b, c in faces:
            ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
            refined += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = refined
    out_v = np.asarray(v, dtype=float)
    out_f = np.asarray(faces, dtype=np.int32)
    out_v.flags.writeable = False
    out_f.flags.writeable = False
    return out_v, out_f


def ellipsoid_mesh(centres, axes, colours=None, *, subdivisions: int = 3):
    """Triangles of every ellipsoid.

    Parameters
    ----------
    centres : array_like
        ``(n, 3)``.
    axes : array_like
        ``(n, 3, 3)``; row ``i`` of each is semi-axis ``i`` (length included).
    colours : array_like, optional
        ``(n, 4)`` RGBA per ellipsoid.

    Returns
    -------
    tuple
        ``(vertices (n*v, 3), normals (n*v, 3), faces (n*f, 3) int32,
        colours (n*v, 4) or None)``.
    """
    c = np.asarray(centres, dtype=float).reshape(-1, 3)
    a = np.asarray(axes, dtype=float).reshape(-1, 3, 3)
    unit, faces = icosphere(subdivisions)
    n, v = c.shape[0], unit.shape[0]
    verts = c[:, None, :] + np.einsum("vj,njk->nvk", unit, a)
    # Normals by the inverse transpose of the map u -> u @ a.
    inverse = np.linalg.inv(a)
    normals = np.einsum("vj,nkj->nvk", unit, inverse)
    length = np.linalg.norm(normals, axis=2, keepdims=True)
    normals = normals / np.where(length > 1e-12, length, 1.0)
    all_faces = (faces[None, :, :] + (np.arange(n) * v)[:, None, None]).reshape(-1, 3)
    cols = None
    if colours is not None:
        cols = np.repeat(np.asarray(colours, dtype=float).reshape(-1, 4)[:n], v, axis=0)
    return (verts.reshape(-1, 3), normals.reshape(-1, 3), all_faces.astype(np.int32), cols)


__all__ = ["ellipsoid_mesh", "icosphere"]
