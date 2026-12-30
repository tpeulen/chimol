"""Thermal ellipsoids from ANISOU records.

ChimeraX's ``aniso``: each atom with an anisotropic displacement tensor ``U``
is drawn as the ellipsoid that holds the atom with a given probability. The
tensor's eigenvectors are the axes and the square roots of its eigenvalues
the standard deviations along them; the probability level fixes how many
standard deviations, the radius of the 3-D normal distribution's sphere of
that probability (1.5382 for 50%, ChimeraX's default).

Drawn by the analytic quadric impostor in ``render/wgsl/ellipsoid.wgsl``
(``kind="ellipsoids"``), one instance per atom. Atoms without a tensor are
left out.
"""
from __future__ import annotations

import math

import numpy as np

from ...render.pipelines import DrawRule, PipelineSpec
from ...render.scene import Geometry, SceneObject

from .common import atom_colors

#: The probability (setting ``ellipsoid_probability``, 0-1) and its scale.
DEFAULT_PROBABILITY = 0.5


def probability_scale(p: float) -> float:
    """``k`` with P(chi_3 <= k) = p: the radius holding probability ``p``.

    Solved by bisection on the chi distribution with three degrees of
    freedom, whose CDF is ``erf(k / sqrt 2) - sqrt(2 / pi) k exp(-k^2 / 2)``.
    """
    p = min(max(float(p), 1e-6), 1.0 - 1e-9)

    def cdf(k):
        return math.erf(k / math.sqrt(2.0)) - math.sqrt(2.0 / math.pi) * k * math.exp(-0.5 * k * k)

    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ellipsoid_axes(anisou: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """``(axes (n, 3, 3), ok (n,))``: each row's three semi-axes as rows.

    ``anisou`` is ``(n, 6)`` U11 U22 U33 U12 U13 U23; ``scale`` multiplies the
    standard deviations (probability scale times the scene's own). A tensor
    that is not positive definite is not drawn.
    """
    u = np.asarray(anisou, dtype=float).reshape(-1, 6)
    m = np.zeros((u.shape[0], 3, 3))
    m[:, 0, 0], m[:, 1, 1], m[:, 2, 2] = u[:, 0], u[:, 1], u[:, 2]
    m[:, 0, 1] = m[:, 1, 0] = u[:, 3]
    m[:, 0, 2] = m[:, 2, 0] = u[:, 4]
    m[:, 1, 2] = m[:, 2, 1] = u[:, 5]
    ok = np.isfinite(u).all(axis=1)
    m[~ok] = np.eye(3)
    values, vectors = np.linalg.eigh(m)
    ok &= (values > 0.0).all(axis=1)
    sigma = np.sqrt(np.clip(values, 0.0, None))
    # Rows: axis i = eigenvector i * sigma_i * scale.
    axes = np.transpose(vectors, (0, 2, 1)) * (sigma * float(scale))[:, :, None]
    return axes, ok


def build_ellipsoids(ctx) -> list[SceneObject] | None:
    anisou = ctx.atom_feature("anisou")
    pts = ctx.all_atom_coords
    if anisou is None or pts is None:
        return None
    pts = np.asarray(pts, dtype=float)
    n = pts.shape[0]
    if anisou.shape[0] != n:
        return None
    rows = ctx.viewer.drawable_rows(ctx.rep.mask, n)
    drawn = np.ones(n, dtype=bool) if rows is None else np.asarray(rows, dtype=bool)
    cfg = ctx.display("ellipsoids")
    k = probability_scale(cfg.get("probability", DEFAULT_PROBABILITY))
    axes, ok = ellipsoid_axes(anisou, k * float(ctx.viewer.scale_factor))
    keep = np.flatnonzero(drawn & ok)
    if keep.size == 0:
        return None
    colours = atom_colors(ctx, n)[keep]
    geom = Geometry(
        kind="ellipsoids",
        positions=pts[keep].astype(np.float32),
        colors=np.clip(colours, 0.0, 1.0).astype(np.float32),
        meta={"axes": axes[keep].astype(np.float32)},
    )
    return [SceneObject(id="ellipsoids", geometry=geom, render_mode="opaque")]


def interleave_ellipsoids(geometry) -> np.ndarray:
    """``(n, 20)`` float32 rows: centre, three semi-axes (each padded to 4), RGBA."""
    pos = np.asarray(geometry.positions, dtype=np.float32).reshape(-1, 3)
    n = pos.shape[0]
    out = np.zeros((n, 20), dtype=np.float32)
    out[:, 0:3] = pos
    axes = np.asarray(geometry.meta.get("axes"), dtype=np.float32).reshape(n, 3, 3)
    for i in range(3):
        out[:, 4 + 4 * i:7 + 4 * i] = axes[:, i]
    cols = np.asarray(geometry.colors, dtype=np.float32) if geometry.colors is not None \
        else np.ones((n, 4), np.float32)
    if cols.shape[1] == 3:
        cols = np.hstack([cols, np.ones((n, 1), np.float32)])
    out[:, 16:20] = cols[:n]
    return np.ascontiguousarray(out)


#: The pipeline: five float32x4 per instance, six vertices each.
PIPELINE = PipelineSpec(
    "ellipsoid", "ellipsoids", "ellipsoid.wgsl",
    (("float32x4", 4),) * 5,
    "triangle-list", "instance", interleave_ellipsoids,
    DrawRule("instanced", 6),
    accepts=lambda g: bool(g.vertex_count),
)


__all__ = ["PIPELINE", "build_ellipsoids", "ellipsoid_axes", "interleave_ellipsoids",
           "probability_scale"]
