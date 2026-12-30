"""Pseudobonds: dashed cylinders between atom pairs.

A pseudobond is a drawn relation between two atoms that is not a covalent
bond: a crosslink, a FRET pair, a distance restraint of an integrative model.
Each is a dashed cylinder of its own colour and radius, with its length
written at its middle, and it is re-measured from the atoms' current
coordinates every time the scene is built -- so a trajectory frame moves it.

The group's data (``state.pseudobonds`` on a coords-less object, see
``core/model/object_state.py``) holds *atom references*, never positions:

``bonds``
    ``[(object_id_a, row_a, object_id_b, row_b), ...]`` -- atom rows of the
    objects' atom tables.
``colors``
    ``(n, 4)`` RGBA per bond.
``radii``
    ``(n,)`` cylinder radius per bond, in Angstrom.
``dashes``
    How many dashes a bond is drawn as (0: solid). A *count*, as ChimeraX's
    pseudobonds are, not a length: a 30 A crosslink and a 6 A contact both
    read as dashed. (The measurement dashes, ``geometry.edges._dash_segments``,
    are length-based: 0.15 A dashes 0.45 A apart, a stipple for 1-px lines
    that would cut a 30 A cylinder into fifty slivers.)
``labels``
    Whether each bond's length is written at its middle.
``color_mode``
    ``None`` (the per-bond colours), or ``{"mode": "satisfied", "threshold":
    t, "ok": rgba, "bad": rgba}``: a bond no longer than ``t`` A takes ``ok``,
    a longer one ``bad`` -- evaluated on the current frame.
"""
from __future__ import annotations

import numpy as np

#: The colours of `pbond_color satisfied`: green within the threshold, red past it.
SATISFIED_RGBA = (0.2, 0.8, 0.2, 1.0)
VIOLATED_RGBA = (0.9, 0.15, 0.15, 1.0)
#: Defaults for a new group.
DEFAULT_RADIUS = 0.25
DEFAULT_DASHES = 9
DEFAULT_RGBA = (1.0, 0.85, 0.2, 1.0)


def dash_pieces(starts: np.ndarray, ends: np.ndarray, dashes: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut each segment into ``dashes`` dashes with ``dashes - 1`` equal gaps.

    Parameters
    ----------
    starts, ends : numpy.ndarray
        ``(n, 3)`` segment ends.
    dashes : int
        Dashes per segment; ``<= 1`` keeps each segment whole.

    Returns
    -------
    tuple of numpy.ndarray
        ``(pieces (m, 2, 3), owner (m,))``: every dash's two ends and the
        segment it came from. Both ends of a segment are dash ends, so a bond
        always starts and stops at its atoms.
    """
    a = np.asarray(starts, dtype=float).reshape(-1, 3)
    b = np.asarray(ends, dtype=float).reshape(-1, 3)
    n = a.shape[0]
    k = int(dashes)
    if k <= 1 or n == 0:
        return np.stack([a, b], axis=1), np.arange(n, dtype=np.intp)
    # 2k - 1 equal pieces; the even ones are drawn.
    pieces = 2 * k - 1
    t0 = (2.0 * np.arange(k)) / pieces
    t1 = (2.0 * np.arange(k) + 1.0) / pieces
    d = (b - a)[:, None, :]
    p0 = a[:, None, :] + d * t0[None, :, None]
    p1 = a[:, None, :] + d * t1[None, :, None]
    out = np.stack([p0, p1], axis=2).reshape(-1, 2, 3)
    owner = np.repeat(np.arange(n, dtype=np.intp), k)
    return out, owner


def bond_colours(lengths: np.ndarray, colours: np.ndarray, color_mode) -> np.ndarray:
    """The colour each bond is drawn in, given its current length in A."""
    out = np.array(colours, dtype=float, copy=True).reshape(-1, 4)
    mode = color_mode or {}
    if mode.get("mode") == "satisfied":
        threshold = float(mode.get("threshold", 30.0))
        ok = np.asarray(mode.get("ok", SATISFIED_RGBA), dtype=float)[:4]
        bad = np.asarray(mode.get("bad", VIOLATED_RGBA), dtype=float)[:4]
        good = np.asarray(lengths, dtype=float) <= threshold
        out[good] = ok
        out[~good] = bad
    return out


def pseudobond_geometry(starts, ends, *, colours, radii, scale: float = 1.0,
                        dashes: int = DEFAULT_DASHES, labels: bool = True,
                        color_mode=None):
    """The drawable pieces of one pseudobond group.

    Parameters
    ----------
    starts, ends : array_like
        ``(n, 3)`` bond ends in **scene** coordinates (Angstrom times
        ``scale``).
    colours : array_like
        ``(n, 4)`` per-bond RGBA.
    radii : array_like
        ``(n,)`` radii in Angstrom.
    scale : float
        Scene units per Angstrom (the viewer's ``scale_factor``).
    dashes, labels, color_mode
        See the module docstring.

    Returns
    -------
    dict
        ``{"positions": (2m, 3), "colors": (2m, 4), "radii": (2m,),
        "label_positions": (n, 3), "label_colors": (n, 4), "labels": [str],
        "lengths": (n,) A}`` -- a ``cylinders`` geometry's arrays and the
        text that goes at each bond's middle.
    """
    a = np.asarray(starts, dtype=float).reshape(-1, 3)
    b = np.asarray(ends, dtype=float).reshape(-1, 3)
    scale = float(scale) or 1.0
    lengths = np.linalg.norm(b - a, axis=1) / scale
    rgba = bond_colours(lengths, colours, color_mode)
    pieces, owner = dash_pieces(a, b, dashes)
    r = np.asarray(radii, dtype=float).reshape(-1) * scale
    if int(dashes) > 1 and pieces.shape[0]:
        # Each dash is a capsule (round ends, as the ray tracer draws a
        # segment): its ends are pulled in by the radius so the round caps
        # fill the dash's own stretch and the gaps stay open. A dash shorter
        # than its diameter becomes a ball at its middle.
        d = pieces[:, 1] - pieces[:, 0]
        length = np.linalg.norm(d, axis=1, keepdims=True)
        inset = np.minimum(r[owner][:, None], 0.5 * length)
        unit = d / np.where(length > 1e-12, length, 1.0)
        pieces = np.stack([pieces[:, 0] + unit * inset, pieces[:, 1] - unit * inset], axis=1)
    out = {
        "positions": pieces.reshape(-1, 3).astype(np.float32),
        "colors": np.repeat(rgba[owner], 2, axis=0).astype(np.float32),
        # One radius per end row, as a `Geometry` validates them.
        "radii": np.repeat(r[owner], 2).astype(np.float32),
        "lengths": lengths,
        "label_positions": np.zeros((0, 3), np.float32),
        "label_colors": np.zeros((0, 4), np.float32),
        "labels": [],
    }
    if labels and a.shape[0]:
        out["label_positions"] = (0.5 * (a + b)).astype(np.float32)
        out["label_colors"] = rgba.astype(np.float32)
        out["labels"] = [f"{d:.1f} Å" for d in lengths]
    return out


__all__ = [
    "DEFAULT_DASHES", "DEFAULT_RADIUS", "DEFAULT_RGBA", "SATISFIED_RGBA", "VIOLATED_RGBA",
    "bond_colours", "dash_pieces", "pseudobond_geometry",
]
