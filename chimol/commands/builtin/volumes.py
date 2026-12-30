"""Commands for voxel maps: contour them, move the level, ask what is there.

PyMOL's names and argument order, per the compatibility contract, with ChiMOL's
own additions after them rather than in place of them.

The one thing these do differently from most commands here is that they report
the map's value range when a level is refused. A contour level means nothing
without knowing the scale of the data — an accessible volume runs 0 to 1, a
photon-count stack to a few hundred, a cryo-EM map to whatever the reconstruction
put there — so "level 3 is above this map's maximum of 1.0" is the useful answer
and a silent empty surface is not.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from chimol.i18n import tr

from ...core.colors import get_pymol_color
from ...core.model.volume import _VOLUME_QUALITY_PRESETS
from ..base import BaseCmd
from ..registry import command


def _drawn_grid(viewer, object_id, grid):
    """The map its contour is computed from: a large map is thinned out first.

    A narrow peak can lie between the voxels that are kept, so the values of this
    map, not of the whole one, decide whether a level draws anything.
    """
    strided = getattr(grid, "strided", None)
    if strided is None:  # a map that is read in tiles has no contour
        return grid
    limit = _VOLUME_QUALITY_PRESETS[viewer.get_volume_quality(object_id)]["voxel_limit_m"]
    return strided() if limit is None else strided(float(limit))


def _named_color(name: str, fallback=(0.5, 0.7, 1.0, 1.0)):
    """A colour name to RGBA, falling back rather than failing the command."""
    if not name:
        return fallback
    try:
        rgba = get_pymol_color(name)
    except Exception:
        return fallback
    if rgba is None:
        return fallback
    values = list(rgba)
    while len(values) < 4:
        values.append(1.0)
    return tuple(float(v) for v in values[:4])


class VolumeMixin(BaseCmd):
    """Loading, contouring and describing voxel maps."""

    @command("info_panel")
    def info_panel(self, action: str = "toggle") -> None:
        """Show, hide or toggle the system-info panel.

        A command because the toolbar button is one.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        wanted = str(action).strip().lower() or "toggle"
        if wanted in ("on", "show", "1", "true"):
            visible = True
        elif wanted in ("off", "hide", "0", "false"):
            visible = False
        else:
            visible = not viewer.info_visible
        viewer.set_system_info_visible(visible)
        # Asked for explicitly, so it stays until it is asked to go: a click in
        # empty space dismisses a panel that opened *itself*, not one the user
        # opened. The same control turns it off again.
        gui = viewer.gui
        if gui is not None:
            gui.info_pinned = bool(visible)

    # ------------------------------------------------------------------ #
    # Getting a map into the scene
    # ------------------------------------------------------------------ #
    @command("load_map", aliases=("load_mrc",))
    def load_map(self, path: str = "", name: str = "") -> None:
        """Load an MRC/CCP4/MAP file as a map object.

        The map keeps its own voxel size and origin, so it lands where the file
        says it does rather than at the scene origin -- which is the difference
        between a density around a model and one next to it.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        if not path:
            self._emit_error(tr("Usage: load_map filename [, name]"))
            return
        try:
            from ...io.registry import read_map_grid

            grid = read_map_grid(Path(path))
        except Exception as exc:
            self._emit_error(tr("load_map: {exc}").format(exc=exc))
            return

        # An EMDB map opens at the *deposited* contour level when one is
        # published: the depositors chose it for this map, and the densest-1%
        # rank is only the guess for maps that come with no recommendation.
        # `default_levels` prefers `recommended_level` whenever it is set.
        if grid.recommended_level is None:
            import re  # noqa: PLC0415

            stem = Path(path).name.lower()
            digits = re.search(r"\d{4,}", stem)
            if digits and ("emd" in stem or "emdb" in stem):
                try:
                    from .loader import _fetch_emdb_contour_level  # noqa: PLC0415

                    level = _fetch_emdb_contour_level(digits.group(0))
                    if level is not None:
                        grid.recommended_level = float(level)
                except Exception:
                    pass

        object_id = viewer.add_volume(grid, name=name or grid.name)
        # What it is *called* now: a second map under one name is `twin_2`, and
        # naming the first in the message sends the user to the wrong one.
        loaded = str(getattr(viewer.objects.get(object_id), "name", "") or grid.name)
        low, high = grid.value_range()
        recommended = ""
        if grid.recommended_level is not None:
            recommended = tr(", opened at the deposited level {level:.4g}").format(
                level=grid.recommended_level)
        self._emit_message(
            tr("load_map: {name} {nx}x{ny}x{nz}, step {sx:.3g}/{sy:.3g}/{sz:.3g}, "
               "values {low:.4g} to {high:.4g}{recommended}  [{object_id}]").format(
                name=loaded, nx=grid.shape[0], ny=grid.shape[1], nz=grid.shape[2],
                sx=grid.step[0], sy=grid.step[1], sz=grid.step[2],
                low=low, high=high, recommended=recommended, object_id=object_id)
        )

    # ------------------------------------------------------------------ #
    # Contours
    # ------------------------------------------------------------------ #
    def _refuse_thinned_away(self, command: str, viewer, object_id, grid, value: float) -> bool:
        """Say so when the thinned map does not reach ``value``; True when it was refused."""
        drawn = _drawn_grid(viewer, object_id, grid)
        low, high = drawn.value_range()
        if low < value < high:
            return False
        self._emit_error(
            tr("{command}: nothing would be drawn at level {value:.4g}. This map is too large to be contoured in full ({voxels:,} voxels); of the {used:,} voxels that are used the values run {low:.4g} to {high:.4g}").format(
                command=command, value=value, voxels=grid.voxel_count, used=drawn.voxel_count, low=low, high=high)
        )
        return True

    def _contour(self, style: str, name: str, selection: str, level: str,
                 color: str) -> None:
        """Shared body for :meth:`isosurface` and :meth:`isomesh`.

        One implementation, because the two differ only in whether the triangles
        are filled -- and two copies of a contour rule would drift.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        name_clean = self._unquote_name(name)
        sel_clean = self._unquote_name(selection)
        level_clean = str(level).strip()

        def _is_number(s: str) -> bool:
            try:
                float(s)
                return True
            except ValueError:
                return False

        def _looks_like_map(s: str) -> bool:
            if not s:
                return False
            s_norm = s.lower().replace("_", "-")
            for oid, entry in viewer.objects.items():
                if getattr(entry.state, "volume", None) is not None:
                    oname = str(getattr(entry, "name", oid)).lower().replace("_", "-")
                    if s_norm in (str(oid).lower().replace("_", "-"), oname):
                        return True
            return False

        if _looks_like_map(name_clean):
            actual_map = name_clean
            actual_level = sel_clean if _is_number(sel_clean) else level_clean
            actual_name = ""
        elif _is_number(sel_clean) and not _looks_like_map(sel_clean):
            actual_name = name_clean
            actual_map = ""
            actual_level = sel_clean
        else:
            actual_name = name_clean
            actual_map = sel_clean
            actual_level = level_clean

        object_id = self._resolve_map_object(viewer, actual_map)
        if object_id is None:
            return
        grid = viewer.get_volume(object_id)

        if actual_level.strip():
            try:
                value = float(actual_level)
            except ValueError:
                self._emit_error(tr("{style}: level must be a number, not {actual_level!r}").format(style=style, actual_level=actual_level))
                return
        else:
            value = grid.default_level()

        low, high = grid.value_range()
        if not (low < value < high):
            self._emit_error(
                tr("{style}: level {value:.4g} is outside this map, which runs {low:.4g} to {high:.4g} -- nothing would be drawn").format(style=style, value=value, low=low, high=high)
            )
            return
        if self._refuse_thinned_away(style, viewer, object_id, grid, value):
            return

        levels = list(viewer.get_volume_levels(object_id) or [])
        # A map opens already contoured, so `isosurface map` with no level asked
        # for the level it is already showing -- and got a second identical
        # surface drawn on top of the first. Restyle the existing one instead.
        for index, existing in enumerate(levels):
            try:
                same = abs(float(existing.get("level")) - value) <= abs(value) * 1e-9
            except (TypeError, ValueError):
                continue
            if same:
                levels[index] = dict(
                    existing,
                    style="mesh" if style == "isomesh" else "surface",
                    color=_named_color(color, existing.get("color")),
                )
                viewer.set_volume_levels(levels, object_id=object_id)
                self._emit_message(tr("{style}: {name} at {value:.4g}").format(style=style, name=grid.name, value=value))
                return
        levels.append(
            {
                "level": value,
                "color": _named_color(color),
                "style": "mesh" if style == "isomesh" else "surface",
                "name": actual_name or f"{style}_{len(levels) + 1}",
            }
        )
        viewer.set_volume_levels(levels, object_id=object_id)
        self._emit_message(
            tr("{style}: {name} at {value:.4g} ({value2:.1f}% of voxels)").format(style=style, name=grid.name, value=value, value2=(np.asarray(grid.values) >= value).mean() * 100)
        )

    @command("isosurface")
    def isosurface(self, name: str = "", map: str = "", level: str = "",  # noqa: A002
                   color: str = "") -> None:
        """Contour a map as a solid surface (``isosurface name, map, level``).

        With no level, one is derived from the data as ``mean + 1 sigma`` -- the
        conventional starting contour, and the only scale-free choice when a map
        might be an accessible volume, an electron density or a photon count.
        """
        self._contour("isosurface", name, map, level, color)

    @command("isomesh")
    def isomesh(self, name: str = "", map: str = "", level: str = "",  # noqa: A002
                color: str = "") -> None:
        """Contour a map as a wireframe (``isomesh name, map, level``).

        The same contour as :meth:`isosurface`, drawn open, so a structure inside
        the density stays visible.
        """
        self._contour("isomesh", name, map, level, color)

    @command("volume_level", aliases=("map_level",))
    def volume_level(self, selection: str = "", level: str = "") -> None:
        """Move a map's contour, replacing whatever levels it has.

        With no level, reports the ones in place and the map's value range, which
        is what you need in order to pick the next one.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        object_id = self._resolve_map_object(viewer, selection)
        if object_id is None:
            return
        grid = viewer.get_volume(object_id)
        low, high = grid.value_range()

        if not level.strip():
            levels = viewer.get_volume_levels(object_id) or []
            shown = ", ".join(f"{entry['level']:.4g}" for entry in levels) or "none"
            self._emit_message(
                tr("volume_level: {name} at {shown}; values run {low:.4g} to {high:.4g}").format(name=grid.name, shown=shown, low=low, high=high)
            )
            return

        try:
            value = float(level)
        except ValueError:
            self._emit_error(tr("volume_level: level must be a number, not {level!r}").format(level=level))
            return
        if not (low < value < high):
            self._emit_error(
                tr("volume_level: {value:.4g} is outside this map, which runs {low:.4g} to {high:.4g}").format(value=value, low=low, high=high)
            )
            return

        existing = list(viewer.get_volume_levels(object_id) or [])
        colour = existing[0].get("color") if existing else (0.5, 0.7, 1.0, 1.0)
        style = existing[0].get("style") if existing else "surface"
        # In the fog the level only places a colour, so any value of the map will do.
        if style != "solid" and self._refuse_thinned_away("volume_level", viewer, object_id, grid, value):
            return
        viewer.set_volume_levels(
            [{"level": value, "color": colour, "style": style}], object_id=object_id
        )
        self._emit_message(tr("volume_level: {name} at {value:.4g}").format(name=grid.name, value=value))

    @command("map_info")
    def map_info(self, selection: str = "") -> None:
        """Describe a map: size, voxel step, origin and value range."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        object_id = self._resolve_map_object(viewer, selection)
        if object_id is None:
            return
        grid = viewer.get_volume(object_id)
        low, high = grid.value_range()
        finite = np.asarray(grid.values)[np.isfinite(grid.values)]
        stride = grid.stride_for_limit()
        self._emit_message(
            tr("{name}: {shape} x {shape2} x {shape3} = {voxel_count:,} voxels\n  step   {step:.4g}, {step2:.4g}, {step3:.4g}\n  origin {origin:.4g}, {origin2:.4g}, {origin3:.4g}\n  values {low:.4g} to {high:.4g}, mean {mean:.4g}, sd {std:.4g}\n  drawn at stride {stride}").format(name=grid.name, shape=grid.shape[0], shape2=grid.shape[1], shape3=grid.shape[2], voxel_count=grid.voxel_count, step=grid.step[0], step2=grid.step[1], step3=grid.step[2], origin=grid.origin[0], origin2=grid.origin[1], origin3=grid.origin[2], low=low, high=high, mean=float(finite.mean()), std=float(finite.std()), stride=stride)
            + ("" if stride == 1 else tr(" (over the voxel budget at full detail)"))
        )

    @command("volume")
    def volume(self, name: str = "", map: str = "") -> None:  # noqa: A002 - PyMOL's name
        """Show a map as direct volume rendering (the reference's *solid*).

        PyMOL's `volume` builds a volume object with a colour ramp; here the
        histogram markers already are that ramp, so the command switches the
        map to the `solid` style -- unlit translucent fog composited through
        the markers' colours and opacities. This used to be a registered
        refusal ("not implemented yet"); the style exists now, and a command
        that declines while the panel's button works would be lying about the
        program.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        # PyMOL's signature is `volume new_name, map`; either spelling names
        # the map here, since the fog is a style of the map object itself.
        object_id = self._resolve_map_object(viewer, map or name)
        if object_id is None:
            return
        viewer.set_volume_mode("solid", object_id=object_id)
        grid = viewer.get_volume(object_id)
        shown = getattr(grid, "name", object_id)
        self._emit_message(
            tr("volume: {shown} drawn as translucent fog through the histogram levels (drag them in `density_panel` to tune it)").format(shown=shown)
        )

    @command("volume_quality")
    def volume_quality(self, name: str = "", quality: str = "") -> None:
        """Re-contour a map under a surface-quality preset.

        ``volume_quality map, smooth``. The presets wrap the reference
        viewer's rendering options with names: ``coarse`` (a quarter of the
        voxel budget), ``normal`` (the raw contour), ``smooth`` (its
        surface_smoothing -- the marching-cubes staircase and noise glitter
        relax), ``fine`` (its subdivide_surface, then smoothed).
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        wanted = self._unquote_name(quality or name).strip().lower()
        target = name if quality else ""
        if not wanted:
            self._emit_error(
                tr("Usage: volume_quality [map,] coarse|normal|smooth|fine")
            )
            return
        object_id = self._resolve_map_object(viewer, target)
        if object_id is None:
            return
        if not viewer.set_volume_quality(wanted, object_id=object_id):
            self._emit_error(
                tr("volume_quality: no preset called {wanted!r}; the presets are coarse, normal, smooth and fine").format(wanted=wanted)
            )
            return
        grid = viewer.get_volume(object_id)
        shown = getattr(grid, "name", object_id)
        self._emit_message(tr("volume_quality: {shown} re-contoured at {wanted}").format(shown=shown, wanted=wanted))

    @command("object_panel")
    def object_panel(self, action: str = "toggle") -> None:
        """Show, hide or toggle the object list window (``object_panel on``).

        The PyMOL-style list of loaded objects with their A/S/H/L/C menus,
        as a window inside the viewport -- closable, draggable, snapped
        top-right until moved, remembered between runs.
        """
        self._toggle_gui_window("objects", action, "object_panel")

    @command("mouse_panel")
    def mouse_panel(self, action: str = "toggle") -> None:
        """Show, hide or toggle the mouse-settings window (``mouse_panel on``).

        The mouse-mode reference block -- bindings, selection level, playback
        -- as its own window, snapped bottom-right until moved.
        """
        self._toggle_gui_window("mouse", action, "mouse_panel")

    def _toggle_gui_window(self, key: str, action: str, name: str) -> None:
        """Shared body for the always-present chrome windows."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        gui = viewer.gui
        win = gui.window(key) if gui is not None else None
        if win is None:
            self._emit_error(tr("{name}: this renderer draws no chrome").format(name=name))
            return
        wanted = str(action).strip().lower() or "toggle"
        if wanted in ("off", "hide", "0", "false"):
            win.visible = False
        elif wanted in ("on", "show", "1", "true"):
            win.visible = True
        else:
            win.visible = not win.visible
        if win.visible:
            gui.raise_window(key)
        gui.persist_windows()
        gui.layout(gui._width, gui._height)
        viewer.update_view()

    @command("hide_dust")
    def hide_dust(self, name: str = "", size: str = "") -> None:
        """Hide the small disconnected crumbs of a map contour.

        ``hide_dust [map,] [size]`` -- the reference viewer's Hide Dust. A
        connected piece of the contour survives when the largest extent of
        its bounding box reaches ``size`` (map units). With no size given,
        five voxels: the reference's default of 5 display units scaled by
        the grid step, so it means the same thing on any map.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        target, wanted = name, size
        if not wanted:
            # `hide_dust 4.5` on the only loaded map: the lone argument is
            # the size when it reads as a number.
            try:
                float(name)
            except (TypeError, ValueError):
                pass
            else:
                target, wanted = "", name
        object_id = self._resolve_map_object(viewer, target)
        if object_id is None:
            return
        grid = viewer.get_volume(object_id)
        if wanted:
            try:
                threshold = float(wanted)
            except (TypeError, ValueError):
                self._emit_error(tr("hide_dust: {wanted!r} is not a size").format(wanted=wanted))
                return
        else:
            threshold = 5.0 * float(np.max(np.asarray(grid.step, dtype=float)))
        if not viewer.set_volume_dust(threshold, object_id=object_id):
            self._emit_error(tr("hide_dust: that object has no map"))
            return
        shown = getattr(grid, "name", object_id)
        self._emit_message(
            tr("hide_dust: {shown} hides pieces smaller than {threshold:.4g}; `show_dust` brings them back").format(shown=shown, threshold=threshold)
        )

    @command("show_dust")
    def show_dust(self, name: str = "") -> None:
        """Show the contour pieces Hide Dust removed (``show_dust [map]``)."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        object_id = self._resolve_map_object(viewer, name)
        if object_id is None:
            return
        viewer.set_volume_dust(0.0, object_id=object_id)
        grid = viewer.get_volume(object_id)
        shown = getattr(grid, "name", object_id)
        self._emit_message(tr("show_dust: {shown} shows every piece again").format(shown=shown))

    # ------------------------------------------------------------------ #
    # Simulating and fitting
    # ------------------------------------------------------------------ #
    def _map_named(self, viewer, name: str):
        """The ``(object_id, grid)`` of a named map, or ``(None, None)``."""
        wanted = str(name).strip().lower().replace("_", "-")
        first = None
        for object_id, entry in viewer.objects.items():
            grid = getattr(getattr(entry, "state", None), "volume", None)
            if grid is None:
                continue
            if first is None:
                first = (object_id, grid)
            if not wanted:
                continue
            label = str(getattr(entry, "name", object_id)).lower().replace("_", "-")
            if wanted in (str(object_id).lower().replace("_", "-"), label):
                return object_id, grid
        # No name given: the first map, if there is one. Always a *pair*: with
        # no maps loaded this returned a bare `None`, and every caller unpacks
        # it -- so `fitmap` on a scene with no map answered "cannot unpack
        # non-iterable NoneType object" instead of "no map is loaded".
        if wanted:
            return None, None
        return first if first is not None else (None, None)

    def _selection_points_and_weights(self, sel, label: str):
        """``(object_id, coordinates, weights)`` in Angstrom for a selection.

        Weights are atomic masses. A density map is really electron count, but
        for carbon, nitrogen, oxygen and sulphur the mass is *exactly* twice the
        electron count, so the simulated map differs from an electron-density
        one by a global factor of two -- which a correlation does not see, and
        which a contour level is chosen against anyway. Hydrogen is the one
        common exception, and structures at map resolutions rarely carry it.
        """
        atoms, mask, object_id = self._selection_atoms(sel, label)
        if atoms is None:
            return None, None, None
        chosen = np.asarray(mask, dtype=bool)
        points = np.asarray(atoms["xyz"], dtype=float)[chosen]
        weights, unknown = self._atom_masses(atoms, chosen)
        if unknown >= len(weights):
            # Every element unrecognised: one weight each beats zero weights,
            # which would make an empty map and look like a failure elsewhere.
            weights = np.ones(len(points), dtype=float)
        else:
            weights = np.asarray(weights, dtype=float)
            weights[weights <= 0.0] = 1.0
        return object_id, points, weights

    @command("molmap")
    def molmap(self, selection: str = "all", resolution: str = "3.0",
               name: str = "", grid_spacing: str = "") -> None:
        """Simulate a density map from atoms at a stated resolution.

        The counterpart of ``load_map``: what this model *would* look like if it
        had been imaged at that resolution. That is what a real map is compared
        against -- by eye, by ``fitmap``, or by subtracting one from the other.

        Parameters
        ----------
        selection : str
            Which atoms. ``all`` by default.
        resolution : str
            In Angstrom. The Gaussian's width is ``resolution / (pi * sqrt 2)``,
            not the resolution itself.
        name : str
            Name for the new map object.
        grid_spacing : str
            Sample spacing; ``resolution / 3`` by default.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            res = float(str(resolution).strip())
        except ValueError:
            self._emit_error(tr("molmap: '{resolution}' is not a resolution").format(resolution=resolution))
            return
        step = None
        if str(grid_spacing).strip():
            try:
                step = float(str(grid_spacing).strip())
            except ValueError:
                self._emit_error(tr("molmap: '{grid_spacing}' is not a spacing").format(grid_spacing=grid_spacing))
                return

        object_id, points, weights = self._selection_points_and_weights(
            selection, "molmap"
        )
        if points is None:
            return

        label = self._unquote_name(name) or f"molmap_{res:g}"
        try:
            from ...analysis.molmap import simulate_map

            with self.progress(
                tr("Simulating map"), message=tr("{n_points} atoms at {res:g} A").format(n_points=len(points), res=res)
            ) as report:
                report(0.0)
                grid = simulate_map(
                    points, res, weights=weights, step=step, name=label
                )
        except Exception as exc:
            self._emit_error(tr("molmap: {exc}").format(exc=exc))
            return

        new_id = viewer.add_volume(grid, name=label)
        label = str(getattr(viewer.objects.get(new_id), "name", "") or label)
        low, high = grid.value_range()
        self._emit_message(
            tr("molmap: {label} from {n_points} atoms at {res:g} A, {shape}x{shape2}x{shape3} step {step:.3g}, values {low:.4g} to {high:.4g}  [{new_id}]").format(label=label, n_points=len(points), res=res, shape=grid.shape[0], shape2=grid.shape[1], shape3=grid.shape[2], step=grid.step[0], low=low, high=high, new_id=new_id)
        )

    @command("fitmap")
    def fitmap(self, selection: str = "all", map: str = "",
               resolution: str = "", steps: str = "500") -> None:
        """Fit a structure rigidly into a density map (ChimeraX ``fit in map``).

        Steepest ascent on the map value at the atoms, moving the model as a
        rigid body. It finds the **nearest** maximum, not the best one: a model
        that starts in the wrong place ends in the wrong place with a plausible
        score, so start it near where the model belongs.

        Parameters
        ----------
        selection : str
            The atoms to move. The whole object moves with them.
        map : str
            Which map to fit into. The only loaded map by default.
        resolution : str
            If given, the fit quality is also reported as a **map-to-map**
            correlation: the model's own density simulated onto this map's grid
            and compared voxel by voxel. That is the number worth quoting --
            correlating atom weights against map values does not discriminate
            (on 148L at 6 A it scores *worse* at the right answer than 4 A away).
        steps : str
            Maximum optimiser steps.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        map_name = self._unquote_name(map)
        map_id, grid = self._map_named(viewer, map_name)
        if grid is None:
            self._emit_error(
                tr("fitmap: no map called '{map_name}'").format(map_name=map_name) if map_name
                else tr("fitmap: no map is loaded; use load_map or molmap first")
            )
            return

        object_id, points, weights = self._selection_points_and_weights(
            selection, "fitmap"
        )
        if points is None:
            return
        try:
            budget = int(float(str(steps).strip() or 500))
        except ValueError:
            self._emit_error(tr("fitmap: '{steps}' is not a step count").format(steps=steps))
            return

        try:
            from ...analysis.mapfit import fit_points_in_map

            with self.progress(
                tr("Fitting into map"),
                message=tr("{n_points} atoms, up to {budget} steps").format(n_points=len(points), budget=budget),
            ) as report:
                report(0.0)
                result = fit_points_in_map(
                    points, grid, weights=weights, max_steps=budget
                )
        except Exception as exc:
            self._emit_error(tr("fitmap: {exc}").format(exc=exc))
            return

        # The fit is stated as "rotate about the model's centre, then shift",
        # while a transform is "rotate about the origin, then shift" -- so the
        # centre term has to be folded into the translation before it is handed
        # over, and only then converted into the renderer's scene units.
        from .measurements import _scene_transform

        rotation = result.rotation
        offset = result.centre - rotation @ result.centre + result.translation
        try:
            viewer.apply_transform_to_object(
                rotation,
                _scene_transform(viewer, object_id, rotation, offset),
                object_id=object_id,
            )
        except Exception as exc:
            self._emit_error(tr("fitmap: could not apply the transform: {exc}").format(exc=exc))
            return

        message = tr(
            "fitmap: moved {shift:.2f} A and rotated {angle:.1f} deg "
            "in {steps} steps; average map value {average:.4g}"
        ).format(shift=result.shift, angle=result.angle, steps=result.steps, average=result.average)
        if str(resolution).strip():
            try:
                res = float(str(resolution).strip())
                from ...analysis.mapfit import map_correlation
                from ...analysis.molmap import simulate_map

                simulated = simulate_map(
                    result.apply(points), res, weights=weights, on_grid=grid
                )
                message += tr(", map correlation {correlation:.4f} at {res:g} A").format(
                    correlation=map_correlation(grid, simulated), res=res)
            except Exception as exc:
                message += tr(" (correlation unavailable: {exc})").format(exc=exc)
        self._emit_message(message)

    @command("volume_gaussian")
    def volume_gaussian(self, name: str = "", sdev: str = "") -> None:
        """Smooth a map's data with a Gaussian, as a new map object.

        ``volume_gaussian [map,] [sdev]`` -- the reference viewer's
        ``volume gaussian``. ``sdev`` is the standard deviation in map units;
        with none given, one voxel step. The result loads as ``<name>
        gaussian`` beside the original, contoured at its own default level --
        filtering is analysis, and analysis makes a new object.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        target, wanted = name, sdev
        if not wanted:
            try:
                float(name)
            except (TypeError, ValueError):
                pass
            else:
                target, wanted = "", name
        object_id = self._resolve_map_object(viewer, target)
        if object_id is None:
            return
        grid = viewer.get_volume(object_id)
        if wanted:
            try:
                width = float(wanted)
            except (TypeError, ValueError):
                self._emit_error(tr("volume_gaussian: {wanted!r} is not a width").format(wanted=wanted))
                return
        else:
            width = float(np.max(np.asarray(grid.step, dtype=float)))
        try:
            from ...core.model.volume import gaussian_filtered

            smoothed = gaussian_filtered(grid, width)
        except ValueError as error:
            self._emit_error(tr("volume_gaussian: {error}").format(error=error))
            return
        viewer.add_volume(smoothed, name=smoothed.name)
        self._emit_message(
            tr("volume_gaussian: {name} added (sdev {width:.4g})").format(name=smoothed.name, width=width)
        )

    # ------------------------------------------------------------------ #
    # Finding the map a command was aimed at
    # ------------------------------------------------------------------ #
    def _resolve_map_object(self, viewer, selection: str):
        """The object id of the map named, or the only one loaded.

        Reports what is available when the answer is ambiguous or absent, rather
        than picking one and leaving the user to wonder which.
        """
        wanted = self._unquote_name(selection).strip()
        maps = []
        for object_id, entry in viewer.objects.items():
            if getattr(entry.state, "volume", None) is not None:
                maps.append((object_id, getattr(entry, "name", object_id)))

        if not maps:
            self._emit_error(
                tr("no maps are loaded; `load_map file.mrc` reads one")
            )
            return None
        if wanted:
            wanted_low = wanted.lower()
            wanted_norm = wanted_low.replace("_", "-")
            for object_id, name in maps:
                oid_low = str(object_id).lower()
                name_low = str(name).lower()
                if (
                    wanted_low in (oid_low, name_low)
                    or wanted_norm in (oid_low.replace("_", "-"), name_low.replace("_", "-"))
                ):
                    return object_id
            available = ", ".join(name for _oid, name in maps)
            self._emit_error(tr("no map called {wanted!r}; loaded maps: {available}").format(wanted=wanted, available=available))
            return None
        if len(maps) == 1:
            return maps[0][0]
        available = ", ".join(name for _oid, name in maps)
        self._emit_error(
            tr("several maps are loaded, so one has to be named: {available}").format(available=available)
        )
        return None


__all__ = ["VolumeMixin"]
