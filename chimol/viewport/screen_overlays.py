"""The 3-D labels and the rubber-band box, drawn through the emtk painter.

Two screen-space things every host shows over the scene: the number beside the
dashes of a ``distance``, and the box a shift-drag selects residues with.

Both are a handful of glyphs and four edges, which is what
:class:`emtk.quad_painter.QuadPainter` already draws for the chrome, so they
are emitted as quads beside it: the labels *under* the panel (a label that
overprinted the panel would be unreadable on both) and the box over everything
(it is transient and says what the drag is about to take).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from emtk.painter import ALIGN_LEFT, ALIGN_VCENTER

__all__ = ["DEFAULT_LABEL_SIZE", "paint_labels", "paint_select_rect"]

#: PyMOL's ``label_size`` as shipped, in points. The value the display config
#: carries; used when the caller has none to offer.
DEFAULT_LABEL_SIZE = 14.0

#: The shadow under each label: white text on a white surface and black text on
#: a black background are both invisible, and a molecule is whatever colour the
#: user made it.
_SHADOW = (0, 0, 0, 150)

#: The box: a light edge and a faint fill, legible over any background.
_BOX_EDGE = (255, 255, 255, 220)
_BOX_FILL = (255, 255, 255, 30)


def _colour(value) -> tuple[int, int, int, int]:
    """An RGBA tuple of 0-255 ints from 0-1 floats (or ints already)."""
    parts = [float(c) for c in (list(value) + [1.0, 1.0, 1.0, 1.0])[:4]]
    if max(parts) <= 1.0:
        parts = [c * 255.0 for c in parts]
    return tuple(int(round(min(max(c, 0.0), 255.0))) for c in parts)  # type: ignore[return-value]


def paint_labels(
    painter,
    labels: Sequence,
    project: Callable[[np.ndarray], tuple],
    size: float | None = None,
) -> int:
    """Draw 3-D labels at their projected positions.

    Parameters
    ----------
    painter : emtk.painter.Painter
        Draws in logical pixels.
    labels : sequence
        Objects with ``pos`` (3 floats), ``text`` and ``color`` (RGBA, 0-1).
    project : callable
        ``points -> (x, y, visible)`` in **logical** pixels -- the projection
        the frame was drawn with, or a label lands where the atom is not.
    size : float, optional
        Point size, PyMOL's ``label_size``; :data:`DEFAULT_LABEL_SIZE` when not
        given.

    Returns
    -------
    int
        How many labels were drawn.
    """
    if not labels:
        return 0
    positions = np.asarray([label.pos for label in labels], dtype=float)
    xs, ys, visible = project(positions)
    if len(xs) != len(labels):
        return 0
    points = max(float(size if size else DEFAULT_LABEL_SIZE), 1.0)
    painter.set_font(None, points)
    height = points * 1.6
    drawn = 0
    for i, label in enumerate(labels):
        if not visible[i]:
            continue
        text = str(label.text)
        width = float(painter.text_width(text)) + 2.0
        x, y = float(xs[i]), float(ys[i])
        # The point is the text's baseline-left, as a painter's drawText takes
        # it: the box is laid so its vertical centre sits a third of a line
        # above the anchor.
        top = y - height * 0.66
        painter.text(x + 1.0, top + 1.0, width, height, ALIGN_LEFT | ALIGN_VCENTER, text, _SHADOW, bold=True)
        painter.text(x, top, width, height, ALIGN_LEFT | ALIGN_VCENTER, text, _colour(label.color), bold=True)
        drawn += 1
    painter.set_font()
    return drawn


def paint_select_rect(painter, rect) -> bool:
    """Draw the rubber-band selection box.

    Parameters
    ----------
    painter : emtk.painter.Painter
        Draws in logical pixels.
    rect : emtk.events.Rect or None
        The box, in logical pixels.

    Returns
    -------
    bool
        Whether a box was drawn.
    """
    if rect is None or rect.isNull():
        return False
    painter.stroke_rect(
        float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height()),
        _BOX_EDGE, _BOX_FILL,
    )
    return True
