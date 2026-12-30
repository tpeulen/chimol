"""Cartoon styles beyond PyMOL's: tube helices, helix
cross-sections, and the nucleotide base depictions.

Kept apart from :mod:`.cartoon`, which follows PyMOL's extrusion closely: these
are ChimeraX's vocabulary (``cartoon style ... helix tube``, ``xsection
oval|rectangle|barbell``, ``nucleotides ladder|slab|stubs|tube``) built from
that module's extruder and nothing else.

Everything here is geometry in, mesh arrays out -- ``(vertices, normals,
faces, colors)`` -- in the caller's (scaled scene) units.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

#: The cross-sections a helix may take (``cartoon_xsection``).
XSECTIONS = ("oval", "rectangle", "round", "barbell")
#: How a helix is drawn (``cartoon_helix_style``).
HELIX_STYLES = ("ribbon", "tube")
#: How a nucleotide's base is drawn (``cartoon_nuc_style``).
NUC_STYLES = ("ladder", "slab", "stubs", "tube")

#: An alpha helix's CA atoms lie this far from its axis (A).
CA_HELIX_RADIUS = 2.3


def make_barbell_shape(n_verts: int, width: float, length: float
                       ) -> tuple[np.ndarray, np.ndarray]:
    """A barbell cross-section: a thin plate between two round beads.

    ``width`` is the beads' radius (the profile's half-thickness at its
    edges), ``length`` the half-breadth; the plate between them is half as
    thick as the beads. Laid out like :func:`.cartoon._make_oval_shape`:
    ``(0, side, up)`` with the breadth on y and the thickness on z, counter-
    clockwise, a vertex doubled where the plate meets a bead so the crease
    keeps both normals.
    """
    bead = max(float(width), 1e-6)
    half = max(float(length), bead * 1.5)
    plate = 0.5 * bead
    centre = half - bead
    # Where the plate's faces meet the bead: the angle off the bead's inner side.
    join = math.asin(min(plate / bead, 1.0))
    per_arc = max(int(n_verts) // 2, 4)
    pts, nrm = [], []

    def arc(cy, start, stop):
        for k in range(per_arc + 1):
            a = start + (stop - start) * k / per_arc
            ny, nz = math.cos(a), math.sin(a)
            pts.append((0.0, cy + bead * ny, bead * nz))
            nrm.append((0.0, ny, nz))

    # Right bead, from the bottom join round the outside to the top join.
    arc(centre, -(math.pi - join), math.pi - join)
    # Top plate, right to left.
    pts.append(pts[-1])
    nrm.append((0.0, 0.0, 1.0))
    pts.append((0.0, -centre + bead * math.cos(join), plate))
    nrm.append((0.0, 0.0, 1.0))
    # Left bead, from its top join round the outside to its bottom join.
    arc(-centre, join, 2.0 * math.pi - join)
    # Bottom plate, left to right, back to the start.
    pts.append(pts[-1])
    nrm.append((0.0, 0.0, -1.0))
    pts.append((0.0, centre - bead * math.cos(join), -plate))
    nrm.append((0.0, 0.0, -1.0))
    return np.asarray(pts, dtype=float), np.asarray(nrm, dtype=float)


def helix_xsection(style: str, quality: int, width: float, length: float
                   ) -> tuple[np.ndarray, np.ndarray]:
    """The helix profile for ``cartoon_xsection``.

    ``oval`` is PyMOL's (half-thickness ``width``, half-breadth ``length``);
    ``rectangle`` the strand's flat box at the helix's size; ``round`` a
    circle whose radius is the mean of the two; ``barbell`` a plate between
    two beads of radius ``width * 2`` (a bead as thin as the oval is a line).
    """
    from .cartoon import _make_circle_shape, _make_oval_shape, _make_rectangle_shape

    style = str(style or "oval").lower()
    if style == "rectangle":
        return _make_rectangle_shape(width, length)
    if style == "round":
        return _make_circle_shape(max(int(quality), 6), 0.5 * (width + length))
    if style == "barbell":
        return make_barbell_shape(max(int(quality), 8), 2.0 * width, length)
    return _make_oval_shape(max(int(quality), 6), width, length)


def helix_axis(ca: np.ndarray, scale: float = 1.0) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """The straight axis through a helix's CA atoms: ``(start, end)``, or ``None``.

    Each interior residue's CA sits ``CA_HELIX_RADIUS`` from the axis, on the
    line that bisects the angle its two neighbours make with it; stepping
    that far along the bisector lands on the axis. A line fitted through those
    points (their principal direction) is the axis, and the first and last
    CA projected onto it are its ends. Needs four residues: fewer is not a
    helix one can fit, and the caller draws the ribbon instead.
    """
    pts = np.asarray(ca, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 4:
        return None
    bis = pts[:-2] + pts[2:] - 2.0 * pts[1:-1]
    length = np.linalg.norm(bis, axis=1, keepdims=True)
    good = length[:, 0] > 1e-9
    if good.sum() < 2:
        return None
    axis_pts = pts[1:-1][good] + CA_HELIX_RADIUS * float(scale) * bis[good] / length[good]
    centre = axis_pts.mean(axis=0)
    _u, _s, vt = np.linalg.svd(axis_pts - centre, full_matrices=False)
    direction = vt[0]
    if float(direction @ (pts[-1] - pts[0])) < 0.0:
        direction = -direction
    t0 = float((pts[0] - centre) @ direction)
    t1 = float((pts[-1] - centre) @ direction)
    if t1 - t0 < 1e-6:
        return None
    return centre + t0 * direction, centre + t1 * direction


def helix_tube(ca: np.ndarray, colors: Optional[np.ndarray], radius: float,
               quality: int = 24, scale: float = 1.0):
    """A helix as a capped cylinder along its fitted axis (ChimeraX's tube helix).

    Coloured along its length by the residues' colours, each residue placed
    where its CA projects onto the axis. ``None`` when the helix is too short
    to fit (:func:`helix_axis`).
    """
    from .cartoon import _extrude_shape, _make_circle_shape

    axis = helix_axis(ca, scale)
    if axis is None:
        return None
    start, end = axis
    direction = end - start
    length = float(np.linalg.norm(direction))
    direction = direction / length
    helper = np.eye(3)[int(np.argmin(np.abs(direction)))]
    side = np.cross(direction, helper)
    side /= np.linalg.norm(side)
    up = np.cross(direction, side)
    pts = np.asarray(ca, dtype=float)
    # One ring per residue along the axis, so the colours change where the
    # residues do; at least the two ends.
    t = np.clip((pts - start) @ direction / length, 0.0, 1.0)
    samples = np.unique(np.concatenate([[0.0, 1.0], t]))
    path = start[None, :] + samples[:, None] * (length * direction)[None, :]
    frames = np.repeat(np.column_stack([side, up, direction])[None, :, :], len(samples), axis=0)
    cols = None
    if colors is not None and len(colors) == len(pts):
        c = np.asarray(colors, dtype=float)
        order = np.argsort(t)
        cols = np.column_stack([np.interp(samples, t[order], c[order, k]) for k in range(c.shape[1])])
    sv, sn = _make_circle_shape(max(int(quality), 8), float(radius))
    return _extrude_shape(path, frames, sv, sn, cols, cap_ends=True)


def _box_mesh(centre, axes, half, colour):
    """A closed box with flat faces: ``axes`` (3, 3) unit rows, ``half`` (3,) extents."""
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                       dtype=float)
    faces_idx = [
        (0, [0, 2, 3, 1], -1), (0, [4, 5, 7, 6], 1),     # -x, +x
        (1, [0, 1, 5, 4], -1), (1, [2, 6, 7, 3], 1),     # -y, +y
        (2, [0, 4, 6, 2], -1), (2, [1, 3, 7, 5], 1),     # -z, +z
    ]
    verts, norms, faces = [], [], []
    for axis, quad, sign in faces_idx:
        base = len(verts)
        for k in quad:
            local = corners[k] * half
            verts.append(centre + local @ axes)
            norms.append(sign * axes[axis])
        faces.append([base, base + 1, base + 2])
        faces.append([base, base + 2, base + 3])
    v = np.asarray(verts, dtype=float)
    n = np.asarray(norms, dtype=float)
    f = np.asarray(faces, dtype=np.int32)
    # Wind each face so its normal points out.
    for i in range(0, len(f)):
        a, b, c = v[f[i, 0]], v[f[i, 1]], v[f[i, 2]]
        if float(np.cross(b - a, c - a) @ n[f[i, 0]]) < 0.0:
            f[i, [1, 2]] = f[i, [2, 1]]
    return v, n, f, np.tile(np.asarray(colour, dtype=float), (len(v), 1))


def base_slab(ring_atoms: np.ndarray, anchor: np.ndarray, thickness: float,
              pad: float, colour):
    """A nucleotide base as a slab: the flat box its ring atoms span.

    Oriented by the ring plane (its normal from the atoms' least-variance
    direction) and the anchor-to-ring direction (the base's long axis runs
    away from the sugar), padded by ``pad`` in the plane and ``thickness``
    thick -- ChimeraX's ``nucleotides slab``.
    """
    pts = np.asarray(ring_atoms, dtype=float)
    if pts.shape[0] < 3:
        return None
    centre = pts.mean(axis=0)
    _u, _s, vt = np.linalg.svd(pts - centre, full_matrices=False)
    normal = vt[2] / np.linalg.norm(vt[2])
    along = centre - np.asarray(anchor, dtype=float)
    along -= normal * float(along @ normal)
    if np.linalg.norm(along) < 1e-9:
        along = vt[0]
    along /= np.linalg.norm(along)
    across = np.cross(normal, along)
    axes = np.vstack([along, across, normal])
    local = (pts - centre) @ axes.T
    lo, hi = local.min(axis=0), local.max(axis=0)
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    half[:2] += float(pad)
    half[2] = 0.5 * float(thickness)
    return _box_mesh(centre + mid[:2] @ axes[:2], axes, half, colour)


def base_tip(ring_atoms: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """The ring atom farthest from the sugar anchor: where a stub ends."""
    pts = np.asarray(ring_atoms, dtype=float)
    d = np.linalg.norm(pts - np.asarray(anchor, dtype=float), axis=1)
    return pts[int(np.argmax(d))]


__all__ = ["HELIX_STYLES", "NUC_STYLES", "XSECTIONS", "base_slab", "base_tip",
           "helix_axis", "helix_tube", "helix_xsection", "make_barbell_shape"]
