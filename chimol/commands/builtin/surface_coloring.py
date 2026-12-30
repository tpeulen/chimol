"""Surfaces coloured by geometry or by a map, and maps shown near atoms
: ``surface_color``, ``color_by_map``, ``volume_zone``.

ChimeraX's ``color radial|cylindrical|height``, ``color ... byattribute`` of a
map, and ``volume zone``. The spec is per object state
(``surface_coloring``, ``volume_zone``), so a session carries it and the next
rebuild draws it; the scene builder does the work
(`core/viewer/scene.py::_surface_coloring`, `volumes.py`'s contour).
"""
from __future__ import annotations

import numpy as np

from chimol.i18n import tr

from ...core.selection.types import Selection
from ..base import BaseCmd
from ..registry import command

_OFF = ("off", "none", "clear", "0", "false")
_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def _numbers(text: str, count: int) -> tuple:
    parts = [p for p in str(text).replace(":", " ").split() if p]
    if len(parts) != count:
        raise ValueError(f"expected {count} numbers separated by ':', got {text!r}")
    return tuple(float(p) for p in parts)


class SurfaceColoringMixin(BaseCmd):
    """Colour surfaces by geometry or by a map; show a map only near atoms."""

    def _atom_world(self, viewer, selection: str) -> np.ndarray:
        """World coordinates of the atoms ``selection`` reaches, every object."""
        points = []
        for object_id, _name, mask in self._resolve_selection_to_atom_masks(viewer, selection):
            entry = viewer.objects.get(object_id)
            atoms = getattr(getattr(entry, "state", None), "atoms", None)
            if atoms is None:
                continue
            xyz = np.asarray(atoms["xyz"], dtype=float)
            m = np.asarray(mask, dtype=bool)
            if m.shape[0] == xyz.shape[0]:
                points.append(xyz[m])
        return np.concatenate(points) if points else np.zeros((0, 3))

    def _set_coloring(self, viewer, selection: str, spec) -> int:
        hits = self._resolve_selection_to_atom_masks(viewer, selection or "all")
        for object_id, _name, _mask in hits:
            entry = viewer.objects.get(object_id)
            if entry is not None:
                entry.state.surface_coloring = None if spec is None else dict(spec)
        viewer.update_view()
        return len(hits)

    @command("surface_color", pymol=False)
    def surface_color(self, mode: str = "", selection: Selection = "", palette: str = "",
                      range: str = "", center: str = "", axis: str = "") -> None:  # noqa: A002
        """Colour surfaces by geometry: ``surface_color radial, all, palette=rainbow``.

        ``surface_color radial|cylindrical|height[, selection][, palette=]
        [, range=lo:hi][, center=<selection>|x:y:z][, axis=x|y|z|x:y:z]``
        colours each surface point by its distance from the centre (the
        surface's own centroid by default), from the axis through it, or its
        height along the axis, in angstroms, through the palette.
        ``surface_color off[, selection]`` returns to the atoms' colours.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        name = str(mode).strip().lower()
        try:
            if name in _OFF:
                self._set_coloring(viewer, str(selection), None)
                self._emit_message(tr("surface_color: off"))
                return
            if name not in ("radial", "cylindrical", "height"):
                self._emit_error(tr("surface_color: radial, cylindrical, height or off"))
                return
            spec = {"mode": name, "palette": str(palette).strip()}
            if str(range).strip():
                spec["range"] = _numbers(range, 2)
            if str(center).strip():
                text = str(center).strip()
                try:
                    spec["center"] = _numbers(text, 3)
                except ValueError:
                    pts = self._atom_world(viewer, text)
                    if not len(pts):
                        raise ValueError(f"center {text!r} selects no atoms") from None
                    spec["center"] = tuple(pts.mean(axis=0))
            if str(axis).strip():
                text = str(axis).strip().lower()
                spec["axis"] = _AXES.get(text) or _numbers(text, 3)
            count = self._set_coloring(viewer, str(selection), spec)
        except ValueError as exc:
            self._emit_error(tr("surface_color: {exc}").format(exc=exc))
            return
        self._emit_message(tr("surface_color: {mode} on {count} object(s)").format(
            mode=name, count=count))

    @command("color_by_map", pymol=False)
    def color_by_map(self, selection: Selection = "", map: str = "", palette: str = "",  # noqa: A002
                     range: str = "") -> None:  # noqa: A002
        """Colour surfaces by a map's value where they are: ``color_by_map all, mymap``.

        ``color_by_map <selection>, <map>[, palette=][, range=lo:hi]`` samples
        the map (trilinearly) at every surface point and ramps the value through
        the palette (``red_white_blue`` by default, over the sampled range);
        points outside the map keep their colour. ``color_by_map <selection>,
        off`` returns to the atoms' colours.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        name = str(map).strip()
        try:
            if name.lower() in _OFF:
                self._set_coloring(viewer, str(selection), None)
                return
            grid = None
            for entry in viewer.objects.values():
                if str(entry.name) == name:
                    grid = getattr(entry.state, "volume", None)
            if grid is None or not hasattr(grid, "values"):
                self._emit_error(tr("color_by_map: no map named {name}").format(name=name))
                return
            spec = {"mode": "map", "map": name, "palette": str(palette).strip()}
            if str(range).strip():
                spec["range"] = _numbers(range, 2)
            count = self._set_coloring(viewer, str(selection), spec)
        except ValueError as exc:
            self._emit_error(tr("color_by_map: {exc}").format(exc=exc))
            return
        self._emit_message(tr("color_by_map: {name} on {count} object(s)").format(
            name=name, count=count))

    @command("volume_zone", pymol=False)
    def volume_zone(self, map: str = "", selection: Selection = "", range: str = "") -> None:  # noqa: A002
        """Show a map only near atoms: ``volume_zone mymap, resi 24-26, 3``.

        ``volume_zone <map>, <selection>[, range]`` keeps the map's contour
        within ``range`` angstroms (default 2) of the selected atoms;
        ``volume_zone <map>, off`` shows it whole again.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        target = None
        for entry in viewer.objects.values():
            if str(entry.name) == str(map).strip():
                target = entry
        if target is None or not hasattr(getattr(target.state, "volume", None), "values"):
            self._emit_error(tr("volume_zone: no map named {name}").format(name=str(map).strip()))
            return
        text = str(selection).strip()
        if text.lower() in _OFF:
            target.state.volume_zone = None
            viewer.update_view()
            return
        try:
            distance = float(range) if str(range).strip() else 2.0
            points = self._atom_world(viewer, text)
        except ValueError as exc:
            self._emit_error(tr("volume_zone: {exc}").format(exc=exc))
            return
        if not len(points):
            self._emit_error(tr("volume_zone: the selection has no atoms"))
            return
        target.state.volume_zone = {"points": points, "range": distance}
        viewer.update_view()
        self._emit_message(tr("volume_zone: {name} within {range:g} A of {n} atoms").format(
            name=target.name, range=distance, n=len(points)))


__all__ = ["SurfaceColoringMixin"]
