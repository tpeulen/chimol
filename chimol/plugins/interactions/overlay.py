"""Drawing the clashes a structure has, as viewport overlays.

Functions rather than methods on a command object, and a *public* surface of
this plugin, because two features draw the same marks: the `clashes` command
here, and the mutagenesis wizard's bump check -- PyMOL's `bump_check`, which is
where this geometry comes from.

That made mutagenesis depend on interactions, which is an ordinary thing for a
plugin to do and is declared as such (`MutagenesisPlugin.requires`). It reached
`cmd._draw_clashes` before, a private method on whichever object the command
layer happened to be, and the reach broke silently the moment this group became
a plugin: the mutation applied, the bump marks did not appear, and nothing was
reported.
"""

from __future__ import annotations

import numpy as np

from ...analysis.clashes import bump_geometry, clash_color, radii_for


def draw_clashes(
    cmd, viewer, name, atoms, report, criteria, *, coords=None, radii=None
) -> None:
    """Draw the bumps where PyMOL draws them: **in the gap**, not atom to atom.

    `SculptCGOBump` mode 1 -- the mode the mutagenesis wizard turns on --
    does not draw a line between the two atom centres. It finds the
    *contact point*, the position dividing the pair in proportion to their
    radii, and draws a short cylinder across it whose radius is half the
    overlap. So a clash reads as a small mark sitting between two atoms,
    and a structure with fifty contacts looks like fifty marks.

    Drawing centre to centre, which is what this did, turns the same fifty
    contacts into fifty long lines crossing the molecule -- a spider's web
    with the actual overlaps somewhere inside it. Same data, unreadable
    picture, and it was the first thing anyone said about it.

    The mark is a segment rather than a cylinder because a chimol overlay
    draws lines; its **width** carries the radius, in the two buckets the
    overlay allows (PyMOL's own `CGOLinewidth(1 + color_factor * 3)` is the
    same idea with a continuous width).
    """
    if coords is None:
        coords = np.asarray(atoms["xyz"], dtype=float)
    if radii is None:
        radii = radii_for(
            [str(e) for e in atoms["element"]]
            if atoms is not None and "element" in (atoms.dtype.names or ())
            else []
        )
    coords = np.asarray(coords, dtype=float)
    radii = np.asarray(radii, dtype=float)

    measurements = dict(viewer.measurements)
    for suffix in ("", "_ok"):
        measurements.pop(f"{name}{suffix}", None)

    buckets = {
        f"{name}_ok": (
            [c for c in report.clashes if c.overlap < criteria.vis_mid], 2.0
        ),
        name: (
            [c for c in report.clashes if c.overlap >= criteria.vis_mid], 5.0
        ),
    }
    for key, (group, width) in buckets.items():
        if not group:
            continue
        pairs = np.empty((len(group) * 2, 3), dtype=float)
        colours = np.empty((len(group) * 2, 4), dtype=float)
        for k, clash in enumerate(group):
            end1, end2, _radius = bump_geometry(clash, coords, radii, criteria)
            pairs[2 * k] = end1
            pairs[2 * k + 1] = end2
            rgb = clash_color(clash.overlap, criteria)
            colours[2 * k] = (*rgb, 1.0)
            colours[2 * k + 1] = (*rgb, 1.0)
        measurements[key] = {
            "kind": "contacts",
            "positions": pairs,
            "colors": colours,
            "width": width,
            "label": "",
            "labels": [],
            "color": [1.0, 0.2, 0.2, 1.0],
        }
    viewer.measurements = measurements
    viewer.update_view()

def clear_overlay_group(viewer, prefix: str) -> None:
    """Drop every measurement named ``prefix_<n>``.

    A second run must not leave the first run's networks on screen: the
    numbering is by size and it changes with the selection, so the stale
    ones would be indistinguishable from the new ones.
    """
    keep = {
        key: value for key, value in viewer.measurements.items()
        if not (key.startswith(f"{prefix}_") and key[len(prefix) + 1:].isdigit())
    }
    viewer.measurements = keep


def colour_rgba(colour: str) -> tuple[float, float, float, float]:
    """Resolve a colour name through the shared reader."""
    from ...core.colors import as_rgba

    try:
        rgba = as_rgba(colour)
    except Exception:
        rgba = None
    if rgba is None:
        return (1.0, 1.0, 0.0, 1.0)
    values = [float(c) for c in rgba]
    while len(values) < 4:
        values.append(1.0)
    return tuple(values[:4])
