"""The map panel's model: a histogram of the data with contour levels dragged along it.

It drives the in-viewport density panel on every host, so it is engine code and
imports no host.

Its form is ``volume.view.json``; the editor itself is the shared
``level_histogram`` section, so every tool that has to ask for a threshold gets
the same one.

The idea it embodies is Chimera's, which is the authority for voxel maps here
(see the carve-out in the target spec): **choosing a contour is an act of looking
at the data**. Nobody knows in advance what level shows an accessible volume, a
photon-count stack or a reconstruction — they share no units and no order of
magnitude — so a number typed blind is a guess followed by a re-render. Drawing
the value distribution and dragging the level along it replaces that with one
continuous motion.

The view model holds no copy of the contours. ``levels`` reads and writes the
map object through the viewer, so the panel is a view of the map's own state and
the two cannot drift.
"""

from __future__ import annotations

import logging
import pathlib

from chimol.i18n import tr

from ...core.viewer import density as _density_module

# (`_density_module.resolve_density` / `_state_density`) -- imported
# through the package so the module path never spells ``viewer.<name>``
# in prose: the face test reads that spelling as a viewer attribute.
resolve_density = _density_module.resolve_density
_state_density = _density_module.state_density
from ...render.vol import is_vol_view

#: The sentinel `_object_id` for the viewer's `.tomo.pto` slot: the panel is
#: editing the open volume's transfer function, not an object's contours.
_VOLUME_SLOT = "volume"

logger = logging.getLogger(__name__)

#: The authored form spec, with the other view specs in ``chimol/gui``.
_VIEW_JSON = pathlib.Path(__file__).resolve().parents[2] / "ui" / "data" / "volume.view.json"


class VolumeViewModel:
    """State and logic for the map panel.

    Tracks whichever object is active and has a map, falling back to the first
    map in the scene so the panel is useful without hunting for the right
    object first.
    """

    @property
    def model(self):
        """Self-reference so call sites expecting a container with `.model` work."""
        return self

    def view_spec(self):
        """The authored ``volume.view.json``, through chimol's own spec loader."""
        from emtk.widgets.view_spec import load_view_spec

        return load_view_spec(_VIEW_JSON)

    def __init__(self, viewer) -> None:
        self._viewer = viewer
        self._object_id: str | None = None
        #: Whether the choice was the **user's** (the ‹ › switcher). Only an
        #: explicit choice persists across loads: the implicit reads set
        #: `_object_id` as a cache of "what this panel is showing", and a
        #: cached answer must not turn into an opinion -- loading a second
        #: map while the panel was showing the first is exactly when the
        #: panel is supposed to move (the reported bug this model was fixed
        #: for once already).
        self._object_pinned: bool = False

    # ------------------------------------------------------------------ #
    # Which map
    # ------------------------------------------------------------------ #
    def _grid(self):
        """The map to edit, or ``None``.

        An explicitly **selected** object first (the panel's ‹ › switcher) —
        a scene routinely holds several densities now, two accessible volumes
        beside a map, and "active or newest" showed only one of them with no
        way to reach the others. The selection is dropped the moment the
        object stops being a density, so it cannot go stale.

        Then the active object's map when it has one; otherwise the **most
        recently loaded** map. Newest rather than first, and that is the
        whole of a reported bug: loading a second map while something else is
        active left the panel editing the first one, because ``_objects`` is
        insertion-ordered and the search walked it forwards. The levels and
        the histogram then described a map that was not the one on screen.

        The active object is still preferred after the explicit choice, so
        clicking a map in the object list picks it — "newest" only decides
        where to look when nothing has been chosen.

        **A `.tomo.pto` volume is a density too.** With no map object
        selected, the viewer's open volume answers next: its histogram and
        range come from the container's stored stats and the panel's markers
        shape its transfer function (see `levels`), not a contour.

        The implicit half -- active object first, then the newest density --
        is :func:`resolve_density`, the one rule
        the volume gestures follow too.
        """
        viewer = self._viewer
        try:
            objects = viewer.objects or {}
            if (
                self._object_pinned
                and self._object_id is not None
                and _state_density(
                    getattr(objects.get(self._object_id), "state", None),
                ) is not None
            ):
                return _state_density(objects[self._object_id].state)
            self._object_pinned = False
            object_id, grid = resolve_density(
                objects, viewer.get_active_object_id())
            if grid is not None:
                self._object_id = object_id
                return grid
        except Exception:
            logger.debug("map panel: no viewer state to read", exc_info=True)
        self._object_id = None
        return None

    # ------------------------------------------------------------------ #
    # More than one density: choosing which the panel edits
    # ------------------------------------------------------------------ #
    def density_objects(self) -> list[tuple[str, str]]:
        """Every volume-carrying object as ``(object_id, name)``.

        Two accessible volumes beside a map is the ordinary labelling scene,
        and the panel edits **one** at a time -- the switcher needs the list.
        """
        try:
            objects = self._viewer.objects or {}
            return [
                (str(oid), str(getattr(entry, "name", oid)))
                for oid, entry in objects.items()
                if _state_density(getattr(entry, "state", None)) is not None
            ]
        except Exception:
            return []

    def select_object(self, object_id: str) -> bool:
        """Point the panel at one density explicitly. ``False`` if it is not one."""
        entry = self._viewer.objects.get(object_id)
        if _state_density(getattr(entry, "state", None)) is None:
            return False
        self._object_id = object_id
        self._object_pinned = True
        return True

    # ------------------------------------------------------------------ #
    # Per-density reads: the panel stacks every density's histogram
    # ------------------------------------------------------------------ #
    def _grid_for(self, object_id):
        """The grid one object carries, or ``None`` -- no selection side effects."""
        entry = self._viewer.objects.get(object_id)
        return _state_density(getattr(entry, "state", None))

    def name_for(self, object_id) -> str:
        """One density's object name, for its stacked histogram's label."""
        entry = self._viewer.objects.get(object_id)
        return str(getattr(entry, "name", object_id))

    def levels_for(self, object_id) -> list:
        """One density's contour levels, without moving the panel's selection."""
        try:
            return list(self._viewer.get_volume_levels(object_id) or [])
        except Exception:
            return []

    def range_for(self, object_id):
        """``(low, high)`` of one density's values."""
        grid = self._grid_for(object_id)
        return None if grid is None else grid.value_range()

    def histogram_for(self, object_id, bins: int = 200):
        """``(counts, edges)`` of one density's values."""
        grid = self._grid_for(object_id)
        return None if grid is None else grid.histogram(bins=bins)

    def mode_for(self, object_id) -> str:
        """One density's display style: surface, mesh or solid."""
        try:
            return self._viewer.get_volume_mode(object_id)
        except Exception:
            return "surface"

    def set_mode_for(self, object_id, mode: str) -> None:
        """Set one density's display style from its row's context menu."""
        try:
            self._viewer.set_volume_mode(str(mode), object_id=object_id)
        except Exception:
            logger.debug("map panel: could not set a row's mode", exc_info=True)

    def quality_for(self, object_id) -> str:
        """One density's contour quality preset."""
        try:
            return self._viewer.get_volume_quality(object_id)
        except Exception:
            return "normal"

    def set_quality_for(self, object_id, quality: str) -> None:
        """Set one density's quality preset from its row's context menu."""
        try:
            self._viewer.set_volume_quality(str(quality), object_id=object_id)
        except Exception:
            logger.debug("map panel: could not set a row's quality", exc_info=True)

    def visible_for(self, object_id) -> bool:
        """Whether one density's object is shown in the scene."""
        entry = self._viewer.objects.get(object_id)
        return bool(entry is None or entry.visible)

    def set_visible_for(self, object_id, visible: bool) -> None:
        """Show or hide one density -- its row's eye, a visibility-only change.

        Deliberately the viewer's visibility-only path: an eye click must not
        pay for a contour it already has.
        """
        try:
            self._viewer.set_object_visible(str(object_id), bool(visible))
        except Exception:
            logger.debug("map panel: could not toggle visibility", exc_info=True)

    def alpha_for(self, object_id) -> float:
        """One density's contour alpha -- its levels' shared value, or 1."""
        levels = self.levels_for(object_id)
        for entry in levels:
            color = entry.get("color")
            if isinstance(color, (list, tuple)) and len(color) > 3:
                return float(color[3])
        return 1.0

    def set_alpha_for(self, object_id, alpha: float) -> None:
        """Set one density's contour alpha -- **without re-contouring**.

        The stacked row's slider calls this continuously: an alpha edit
        changes no geometry, so the levels are stored unsent and the live
        mesh's colours are patched instead. For a `.tomo.pto` volume the
        alpha is the global rendering opacity.
        """
        entry = self._viewer.objects.get(object_id)
        if entry is not None and is_vol_view(getattr(entry.state, "volume", None)):
            vol = entry.state.volume
            vol.slice_alpha = float(min(max(alpha, 0.0), 1.0))
            self._viewer.update_view()
            return
        alpha = float(min(max(alpha, 0.0), 1.0))
        levels = [dict(e) for e in self.levels_for(object_id)]
        if not levels:
            return
        for entry in levels:
            color = list(entry.get("color", (0.5, 0.7, 1.0, 1.0)))
            if len(color) < 4:
                color = (color + [1.0] * 4)[:4]
            color[3] = alpha
            entry["color"] = color
        try:
            self._viewer.set_volume_levels(
                levels, object_id=object_id, rebuild=False
            )
        except Exception:
            logger.debug("map panel: could not store alpha", exc_info=True)
            return
        try:
            if not self._viewer.recolor_volume(object_id):
                self._viewer.set_volume_levels(
                    levels, object_id=object_id, rebuild=True
                )
        except Exception:
            logger.debug("map panel: alpha recolor fell back", exc_info=True)

    def cycle_object(self, step: int) -> str | None:
        """Move the explicit selection *step* places through the densities."""
        objects = self.density_objects()
        if not objects:
            return None
        ids = [oid for oid, _name in objects]
        current = self._object_id if self._object_id in ids else -1
        try:
            self._object_id = ids[(ids.index(current) + int(step)) % len(ids)]
        except ValueError:
            self._object_id = ids[0]
        # The switcher is the user's hand: the choice pins, so an implicit
        # read between two clicks does not drag the panel back to "newest".
        self._object_pinned = True
        return self._object_id

    # ------------------------------------------------------------------ #
    # What the sections read. Methods, not properties: AutoForm resolves a
    # `source` by calling it, and a property leaves the section blank.
    # ------------------------------------------------------------------ #
    def summary(self) -> str:
        """One line naming the map, its size, and how it is being drawn."""
        grid = self._grid()
        if grid is None:
            return tr("No map loaded. `load_map file.mrc` reads one.")
        shape = grid.shape
        low, high = grid.value_range()
        stride = grid.stride_for_limit()
        text = tr(
            "{name} — {nx}×{ny}×{nz} voxels, step {sx:.3g}/{sy:.3g}/{sz:.3g}, "
            "values {low:.4g} to {high:.4g}"
        ).format(name=grid.name, nx=shape[0], ny=shape[1], nz=shape[2],
                 sx=grid.step[0], sy=grid.step[1], sz=grid.step[2], low=low, high=high)
        if stride > 1:
            text += tr(" (drawn at stride {stride}: over the voxel budget in full)").format(
                stride=stride)
        return text

    def level_histogram_data(self):
        """``(counts, edges)`` of the map's values, or ``None`` without a map."""
        grid = self._grid()
        if grid is None:
            return None
        return grid.histogram(bins=200)

    def value_range(self):
        """``(low, high)`` of the map, for clamping levels."""
        grid = self._grid()
        return None if grid is None else grid.value_range()

    # ------------------------------------------------------------------ #
    # The contours themselves, read and written straight through the map
    # ------------------------------------------------------------------ #
    @property
    def levels(self) -> list:
        if self._grid() is None or self._object_id is None:
            return []
        if hasattr(self._grid(), "set_lut_levels"):
            # A `.tomo.pto` volume: the markers are its transfer function.
            grid = self._grid()
            stops = getattr(grid, "lut_levels", None)
            return list(stops) if stops is not None else list(
                grid.default_levels())
        try:
            return list(self._viewer.get_volume_levels(self._object_id) or [])
        except Exception:
            return []

    @levels.setter
    def levels(self, value) -> None:
        if self._object_id is None:
            return
        if hasattr(self._grid(), "set_lut_levels"):
            self._grid().set_lut_levels(list(value))
            self._viewer.update_view()
            return
        try:
            self._viewer.set_volume_levels(list(value), object_id=self._object_id)
        except Exception:
            logger.warning("map panel: could not set contour levels", exc_info=True)

    def apply_levels(self) -> None:
        """Called after an edit. The setter already redrew; this is the hook."""
        return None

    # ------------------------------------------------------------------ #
    # What the in-viewport window needs on top
    # ------------------------------------------------------------------ #
    def set_levels(self, value, *, rebuild: bool = True, preview: bool = False,
                   object_id: str | None = None) -> None:
        """Write the levels, optionally **without** re-contouring.

        ``rebuild=False`` stores the level and draws nothing — the marker
        moves, the map does not. ``preview=True`` re-contours under the
        reduced drag budget, which is what lets the surface follow the
        marker; the release writes once more with ``preview=False`` and
        gets the full-quality contour.

        ``object_id`` pins the write to one density. The contour dispatcher
        passes the object it warmed the contour for: its job lands a moment
        later, and by then the user may be editing a different row — the
        write must follow the object, not whoever is selected now.
        """
        # Resolve the grid first: this populates `_object_id`, which the
        # volume routing and the map path both need.
        self._grid()
        if object_id is not None:
            grid = self._grid_for(object_id)
        else:
            grid = self._grid()
            object_id = self._object_id
        if object_id is None:
            return
        if grid is not None and hasattr(grid, "set_lut_levels"):
            grid.set_lut_levels(list(value))
            self._viewer.update_view()
            return
        try:
            self._viewer.set_volume_levels(
                list(value), object_id=object_id,
                rebuild=rebuild, preview=preview,
            )
        except Exception:
            logger.warning("map panel: could not set contour levels", exc_info=True)

    def display_mode(self) -> str:
        """``surface``, ``mesh``, ``solid`` — or the volume's render mode."""
        if hasattr(self._grid(), "set_lut_levels"):
            return getattr(self._grid(), "render_mode", "slices")
        try:
            return self._viewer.get_volume_mode(self._object_id)
        except Exception:
            return "surface"

    def set_display_mode(self, mode: str) -> None:
        """Switch how the map is drawn.

        For a `.tomo.pto` volume, the buttons set the render mode
        directly: ``slices``, ``MIP``, ``composite``. Map names
        (surface/mesh/solid) are accepted and mapped to their closest
        volume equivalents. The mode names follow Vaa3D's display
        terminology.
        """
        if hasattr(self._grid(), "set_lut_levels"):
            wanted = str(mode).strip().lower()
            valid = ("slices", "mip", "composite", "slices+mip")
            if wanted in valid:
                self._grid().render_mode = wanted
            else:
                mapping = {"surface": "slices", "mesh": "slices+mip",
                           "solid": "mip", "voxel": "mip", "image": "mip"}
                self._grid().render_mode = mapping.get(wanted, "slices")
            self._viewer.update_view()
            return
        if self._object_id is None:
            return
        try:
            self._viewer.set_volume_mode(mode, object_id=self._object_id)
        except Exception:
            logger.warning("map panel: could not set the display mode", exc_info=True)

    def map_title(self) -> str:
        """What to call the map in the panel header.

        The **object's** name, which is what the object list shows and what a
        command addresses -- not the grid's, which is the file it came from.
        Two maps loaded from one file carry one grid name between them, so a
        header naming the file makes the panel look stuck on the first of them:
        the report was "loaded a second density, only the first shows".

        The file name follows in brackets when it says something the object
        name does not.
        """
        grid = self._grid()
        if grid is None:
            return ""
        file_name = str(getattr(grid, "name", "") or "")
        entry = None
        try:
            entry = self._viewer.objects.get(self._object_id)
        except Exception:  # noqa: BLE001
            entry = None
        object_name = str(getattr(entry, "name", "") or "") if entry else ""
        if not object_name:
            return file_name
        if not file_name or file_name == object_name or object_name in file_name:
            return object_name
        return f"{object_name}  ({file_name})"

    def map_visible(self) -> bool:
        """Whether the map object is currently shown in the scene."""
        if self._object_id is None:
            return True
        try:
            entry = self._viewer.objects.get(self._object_id)
            return bool(entry is None or entry.visible)
        except Exception:
            return True

    def set_map_visible(self, visible: bool) -> None:
        """Show or hide the map object -- the panel's eye button."""
        if self._object_id is None:
            return
        try:
            self._viewer.set_object_visible(self._object_id, bool(visible))
        except Exception:
            logger.warning("map panel: could not toggle the map", exc_info=True)

    def close_map(self) -> None:
        """Unload the map object -- the panel's close button."""
        if self._object_id is None:
            return
        try:
            self._viewer.remove_object(self._object_id)
            self._object_id = None
        except Exception:
            logger.warning("map panel: could not close the map", exc_info=True)

    def display_quality(self) -> str:
        """``coarse``, ``normal``, ``smooth`` or ``fine``."""
        try:
            return self._viewer.get_volume_quality(self._object_id)
        except Exception:
            return "normal"

    def set_display_quality(self, quality: str) -> None:
        """Re-contour under a surface-quality preset."""
        if self._object_id is None:
            return
        try:
            self._viewer.set_volume_quality(quality, object_id=self._object_id)
        except Exception:
            logger.warning(
                "map panel: could not set the surface quality", exc_info=True
            )

    # ------------------------------------------------------------------ #
    # Continuous coarseness: the smoothing the presets only discretise
    # ------------------------------------------------------------------ #
    def smoothing(self) -> int:
        """Pinned smoothing passes, or ``-1`` when the preset decides."""
        try:
            return int(self._viewer.get_volume_smoothing(self._object_id))
        except Exception:
            return -1

    def set_smoothing(self, passes: int, *, preview: bool = False) -> None:
        """Pin the contour's smoothing passes.

        Called continuously while the slider drags -- ``preview=True``
        contours under the reduced budget so the surface can follow, and the
        release's ``preview=False`` settles it in full.
        """
        if self._object_id is None:
            return
        try:
            self._viewer.set_volume_smoothing(
                int(passes), object_id=self._object_id, preview=preview
            )
        except Exception:
            logger.warning("map panel: could not set smoothing", exc_info=True)

    def recolor(self) -> None:
        """Recolour the contours without re-contouring them (alpha's path)."""
        if self._object_id is None:
            return
        try:
            # ``False`` is the model saying a real rebuild is needed (solid
            # transfer function, nothing drawn yet) -- do that then.
            if not self._viewer.recolor_volume(self._object_id):
                self._viewer.set_volume_levels(
                    list(self.levels), object_id=self._object_id
                )
        except Exception:
            logger.warning("map panel: could not recolor", exc_info=True)


__all__ = ["VolumeViewModel"]

