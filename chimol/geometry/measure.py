"""Angles and torsions between points -- what a measurement reports."""
from __future__ import annotations

import numpy as np

__all__ = ["angle_between", "dihedral_between"]


def angle_between(a, b, c) -> float | None:
    """The angle a-b-c in degrees, or ``None`` when a leg has no length."""
    u = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    v = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu <= 0.0 or nv <= 0.0:
        return None
    cosine = float(np.dot(u, v) / (nu * nv))
    return float(np.degrees(np.arccos(min(1.0, max(-1.0, cosine)))))


def dihedral_between(a, b, c, d) -> float | None:
    """The torsion a-b-c-d in degrees, signed, or ``None`` when it is undefined.

    The ``atan2`` form rather than an ``arccos`` of the plane normals: the sign
    is the whole point of a torsion, and an ``arccos`` cannot produce one.
    """
    p0, p1, p2, p3 = (np.asarray(p, dtype=float) for p in (a, b, c, d))
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    norm = float(np.linalg.norm(b1))
    if norm <= 0.0:
        return None
    b1 = b1 / norm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    if float(np.linalg.norm(v)) <= 0.0 or float(np.linalg.norm(w)) <= 0.0:
        return None
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(np.degrees(np.arctan2(y, x)))
