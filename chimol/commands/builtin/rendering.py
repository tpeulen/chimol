from __future__ import annotations

import contextlib

import numpy as np

from chimol.i18n import tr

from ...core.colors import _PYMOL_COLORS
from ..argparse2 import CommandError, coerce_value
from ...core.services.representations import REPRESENTATIONS, RESIDUES
from ..base import BaseCmd
from ..registry import command
from ...core.selection.types import Selection


@contextlib.contextmanager
def _batched(viewer):
    """Collapse a command's redraws into one, where the viewer can.

    Parameters
    ----------
    viewer : object
        The viewer. Anything without ``suspend_updates`` -- a test double, an
        older backend -- runs the block unchanged rather than failing, because
        this is an optimisation and not a contract.

    Yields
    ------
    None
    """
    suspend = getattr(viewer, "suspend_updates", None)
    if suspend is None:
        yield
        return
    with suspend():
        yield



class ViewTuple(tuple):
    """PyMOL's 18-number view: indexable like PyMOL's tuple, printed as ``set_view``."""

    #: Echoed in full: the ``set_view (...)`` line is longer than the result
    #: echo limit, and was shown as "18 values, min ..." -- not something to paste.
    _print_whole = True

    def __str__(self) -> str:
        return "set_view (" + ", ".join(f"{v:.9g}" for v in self) + ")"

class RenderingMixin(BaseCmd):
    """Background, representation toggles, color modes and per-selection coloring."""

    # User-defined colors (via set_color command)
    _user_colors: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ #
    # Background / rep toggles
    # ------------------------------------------------------------------ #
    @command("bg_image", aliases=("bg_picture",))
    def bg_image(self, source: str = "") -> None:
        """Put a picture behind the scene: ``bg_image stars`` (``bg_image off``).

        Transparency is invisible against one flat colour. A surface at alpha
        0.4 over black is merely a darker surface -- there is nothing behind it
        for the eye to catch, so lowering the alpha reads as dimming rather than
        as seeing through. Give the background structure and the same surface
        reads as glass at once.

        Parameters
        ----------
        source : str
            ``stars`` or ``nebula`` for a generated deep-sky field, a path to an
            image file, or ``off`` to go back to the flat colour. With no
            argument, reports what is set.
        """
        from ...render.backdrop import BACKDROPS

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        renderer = viewer.renderer
        setter = getattr(renderer, "set_background_image", None)
        if not callable(setter):
            self._emit_error(tr("bg_image: this renderer cannot show a background image"))
            return

        text = str(source).strip()
        if not text:
            current = getattr(renderer, "get_background_image", lambda: None)()
            self._emit_message(
                tr("bg_image: {value}  (named: {join}, a file path, or off)").format(value=current or 'off', join=', '.join(sorted(set(BACKDROPS))))
            )
            return

        try:
            setter(text)
        except ValueError as exc:
            self._emit_error(tr("bg_image: {exc}").format(exc=exc))
            return
        self._emit_message(
            tr("bg_image: off") if text.lower() in ("off", "none") else tr("bg_image: {text}").format(text=text)
        )

    @command("bg_color", aliases=("bg_colour",))
    def bg_color(self, color: str) -> None:
        """Set the background color (PyMOL ``bg_color <color>``).

        Through the ``bg_rgb`` **setting**, not straight at the renderer. The
        two name the same thing, and writing only the renderer left them
        disagreeing: the screen went red while `get bg_rgb` still answered
        ``k``, the settings panel drew black, and `reinitialize` -- which resets
        settings -- had nothing to reset, so the background was the one thing
        that never came back.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            rgba = self._parse_color_spec(str(color))
        except Exception as exc:
            self._emit_error(tr("bg_color: {exc}").format(exc=exc))
            return

        from ...core.settings import registry as _settings  # noqa: PLC0415
        from ..apply import apply_config_path  # noqa: PLC0415

        try:
            spec, coerced = _settings.set_setting("bg_rgb", list(rgba))
        except Exception as exc:  # noqa: BLE001 - report, never half-apply
            self._emit_error(tr("bg_color: {exc}").format(exc=exc))
            return
        apply_config_path(viewer, spec.path, spec.to_config(coerced))
        self._emit_message(tr("bg_color: background set to {color}").format(color=color))

    #: Named lighting looks matching the presets molecular-graphics users know
    #: by name (soft, gentle, ...). They are *named looks* rather than sliders,
    #: which is what makes them worth having: the values are tuned to give a
    #: figure the same appearance the name promises elsewhere.
    #:
    #: `shadows` and `multishadow` are honoured per ``render_mode`` (PRD-128
    #: WP5, owner ruling): under ``performance`` the baked per-vertex shadow
    #: and occlusion stand in for them and the command says so in one line;
    #: under ``balanced``/``quality`` they select the shadow map and the
    #: screen-space occlusion.
    LIGHTING_PRESETS: dict[str, dict] = {
        "simple": {
            "shadows": False, "multishadow": 0,
            "key_light_intensity": 1.0, "fill_light_intensity": 0.5,
            "ambient_light_intensity": 0.4, "silhouette": False,
        },
        "full": {
            "shadows": True, "multishadow": 64, "ms_map_size": 512, "ms_depth_bias": 0.01,
            "key_light_intensity": 0.7, "fill_light_intensity": 0.3,
            "ambient_light_intensity": 0.8, "silhouette": False,
        },
        "soft": {
            "shadows": False, "multishadow": 64, "ms_map_size": 512, "ms_depth_bias": 0.01,
            "key_light_intensity": 0.0, "fill_light_intensity": 0.0,
            "ambient_light_intensity": 1.5, "silhouette": False,
        },
        "gentle": {
            "shadows": False, "multishadow": 64, "ms_map_size": 1024, "ms_depth_bias": 0.05,
            "key_light_intensity": 0.0, "fill_light_intensity": 0.0,
            "ambient_light_intensity": 1.5, "silhouette": False,
        },
        "flat": {
            "shadows": False, "multishadow": 0,
            "key_light_intensity": 0.0, "fill_light_intensity": 0.0,
            "ambient_light_intensity": 1.45, "silhouette": True,
            "depth_jump": 0.01,
        },
        "default": {
            "shadows": False, "multishadow": 0,
            "key_light_intensity": 1.0, "fill_light_intensity": 0.0,
            "ambient_light_intensity": 0.55, "silhouette": False,
            # PRD-128 WP7: `default` also puts the colours and directions back.
            "key_color": (1.0, 1.0, 1.0), "fill_color": (1.0, 1.0, 1.0),
            "ambient_color": (1.0, 1.0, 1.0), "direction": (0.577, -0.577, -0.577),
            "fill_direction": (-0.204, -0.204, -0.958), "move_with_camera": True,
        },
    }

    #: Preset keys and parameters that select an effect rather than set a
    #: light; see :meth:`_lighting_effects`.
    _LIGHTING_EFFECTS = ("shadows", "multishadow", "quality_of_shadows",
                         "ms_map_size", "ms_depth_bias")
    #: What ``lighting shadows=...`` accepts.
    _SHADOW_MODES = ("auto", "baked", "map", "map+contact", "off")

    #: The parameters ``lighting key=value`` accepts, with the type each one is
    #: parsed as. The command line hands over strings, so ``silhouette=off`` has
    #: to be coerced here -- ``bool('off')`` is ``True`` -- and a name that is
    #: not in this table is a typo the renderer would otherwise drop silently.
    _LIGHTING_TYPES: dict[str, type] = {
        "key_light_intensity": float,
        "fill_light_intensity": float,
        "ambient_light_intensity": float,
        "specular_strength": float,
        "shininess": float,
        "rim_strength": float,
        "rim_power": float,
        "silhouette": bool,
        "silhouette_thickness": float,
        "depth_jump": float,
        # PRD-128 WP7 (ChimeraX's names): colours by name or RGB, directions
        # as `[x,y,z]` (the way the light travels), depth-cue planes as
        # fractions of the scene's depth, front 0 to back 1.
        "key_color": "color",
        "fill_color": "color",
        "ambient_color": "color",
        "depth_cue_color": "color_or_none",
        "direction": "vector",
        "fill_direction": "vector",
        "move_with_camera": bool,
        "depth_cue": bool,
        "depth_cue_start": float,
        "depth_cue_end": "float_or_none",
    }

    @command("lighting")
    def lighting(self, preset: str = "", **overrides) -> None:
        """Set the lighting, by preset or by parameter (ChimeraX ``lighting``).

        Not a PyMOL command: PyMOL has no equivalent outside its ray tracer, and
        this is one of the places ChiMOL is deliberately ahead of it. The preset
        names and parameter names are ChimeraX's.

        Parameters
        ----------
        preset : str, optional
            ``simple``, ``full``, ``soft``, ``gentle``, ``flat`` or ``default``.
            With no argument the current settings are reported.
        **overrides
            Individual parameters, applied after the preset, as
            ``lighting soft, ambient_light_intensity=1.2``. The accepted names
            and their types are :attr:`_LIGHTING_TYPES`:
            ``key_light_intensity``, ``fill_light_intensity``,
            ``ambient_light_intensity``, ``specular_strength``, ``shininess``,
            ``rim_strength``, ``rim_power``, ``silhouette``,
            ``silhouette_thickness`` and ``depth_jump``. An unknown name is an
            error rather than a silent no-op.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        renderer = viewer.renderer
        if renderer is None or not hasattr(renderer, "set_lighting"):
            self._emit_error(tr("lighting: this renderer has no lighting controls"))
            return

        name = str(preset).strip().lower()
        if not name and not overrides:
            state = renderer.lighting_state()
            self._emit_message(
                tr("lighting: ")
                + ", ".join(f"{k}={v}" for k, v in sorted(state.items()))
            )
            return

        values: dict = {}
        effects: dict = {}
        if name:
            settings = self.LIGHTING_PRESETS.get(name)
            if settings is None:
                self._emit_error(
                    tr("lighting: unknown preset '{preset}'. Use one of: ").format(preset=preset)
                    + ", ".join(sorted(self.LIGHTING_PRESETS))
                )
                return
            for key, value in settings.items():
                if key in self._LIGHTING_EFFECTS:
                    effects[key] = value
                    continue
                values[key] = value

        explicit: dict = {}
        for key, value in overrides.items():
            if key in self._LIGHTING_EFFECTS:
                explicit[key] = value
                continue
            kind = self._LIGHTING_TYPES.get(key)
            if kind is None:
                self._emit_error(
                    tr("lighting: unknown parameter '{key}'. Use one of: ").format(key=key)
                    + ", ".join(sorted(self._LIGHTING_TYPES))
                )
                return
            try:
                values[key] = self._lighting_value(value, kind)
            except (CommandError, ValueError) as exc:
                self._emit_error(tr("lighting: {key}: {exc}").format(key=key, exc=exc))
                return

        if not self._lighting_effects(viewer, name, effects, explicit):
            return
        renderer.set_lighting(**values)
        self._emit_message(
            tr("lighting: {value} applied").format(value=name or 'parameters')
            + (tr(" ({n_overrides} overrides)").format(n_overrides=len(overrides)) if overrides else "")
        )

    def _lighting_value(self, value, kind):
        """One ``lighting key=value`` coerced: the scalar kinds, colours, vectors."""
        text = str(value).strip()
        if kind in ("color_or_none", "float_or_none") and text.lower() in ("none", "off", "default"):
            return None
        if kind in ("color", "color_or_none"):
            return tuple(float(c) for c in self._parse_color_spec(text)[:3])
        if kind == "vector":
            parts = [p for p in text.strip("[]()").replace(",", " ").split() if p]
            if len(parts) != 3:
                raise ValueError(tr("expected three numbers, like [1,0,-1]"))
            return tuple(float(p) for p in parts)
        if kind == "float_or_none":
            return float(text)
        return coerce_value(value, kind)

    #: ``material`` presets and options: :data:`chimol.render.lighting.MATERIAL_PRESETS`.
    _MATERIAL_OPTIONS = ("reflectivity", "specular_reflectivity", "exponent",
                         "ambient_reflectivity")

    @command("material")
    def material(self, preset: str = "", selection: Selection = "", **options) -> None:
        """Set how surfaces reflect light (ChimeraX ``material``).

        Presets ``default``, ``shiny``, ``dull`` and ``classic``, and the options
        ``reflectivity``, ``specular_reflectivity``, ``exponent`` and
        ``ambient_reflectivity`` in ChimeraX's terms (reflectivities 0..1,
        ChimeraX's defaults 0.8 / 0.3 / 30 / 0.8). With a selection it applies
        to the objects the selection reaches and nothing else; without one, to
        everything. With no arguments the current material is reported.
        """
        from ...render.lighting import MATERIAL_PRESETS  # noqa: PLC0415

        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        from ...core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

        name = str(preset).strip().lower()
        if not name and not options and not str(selection).strip():
            current = dict(MATERIAL_PRESETS["default"])
            current.update(_DISPLAY_CONFIG.get("material") or {})
            self._emit_message(tr("material: ") + ", ".join(
                f"{k}={v}" for k, v in sorted(current.items())))
            return
        values: dict = {}
        if name:
            chosen = MATERIAL_PRESETS.get(name)
            if chosen is None:
                self._emit_error(
                    tr("material: unknown preset '{preset}'. Use one of: ").format(preset=preset)
                    + ", ".join(sorted(MATERIAL_PRESETS)))
                return
            values.update(chosen)
        for key, value in options.items():
            if key not in self._MATERIAL_OPTIONS:
                self._emit_error(
                    tr("material: unknown option '{key}'. Use one of: ").format(key=key)
                    + ", ".join(self._MATERIAL_OPTIONS))
                return
            try:
                values[key] = float(value)
            except ValueError:
                self._emit_error(tr("material: {key} must be a number").format(key=key))
                return
        target = str(selection).strip()
        if target:
            try:
                hits = self._resolve_selection_to_atom_masks(viewer, target)
            except ValueError as exc:
                self._emit_error(tr("material: {exc}").format(exc=exc))
                return
            for obj_id, _obj_name, _mask in hits:
                entry = viewer.objects.get(obj_id)
                if entry is None:
                    continue
                merged = dict(getattr(entry.state, "material", None) or {})
                merged.update(values)
                entry.state.material = merged
            if not hits:
                self._emit_error(tr("material: the selection matches nothing"))
                return
        else:
            section = _DISPLAY_CONFIG.get("material")
            if not isinstance(section, dict):
                _DISPLAY_CONFIG["material"] = {}
                section = _DISPLAY_CONFIG["material"]
            section.update(values)
            # Per-object materials stay where they are: an object's own
            # material is the more specific statement.
        update = getattr(viewer, "update_view", None)
        if callable(update):
            update()
        self._emit_message(tr("material: {value} applied").format(value=name or "options"))

    #: ``transparency target=`` families and what ``all`` stands for.
    _TRANSPARENCY_TARGETS = ("surface", "cartoon", "atoms")

    @command("transparency")
    def transparency(self, percent: float, selection: Selection = "",
                     target: str = "surface") -> None:
        """Make objects see-through, per representation (ChimeraX ``transparency``).

        ``percent`` 0 is opaque and 100 invisible; ``target`` is ``surface``
        (the default, as in ChimeraX), ``cartoon``, ``atoms`` (spheres, sticks,
        lines, dots) or ``all``. It applies to the objects the selection
        reaches (every object without one). How translucent layers combine is
        ``transparency_mode``: 1 the nearest layer of each surface, 2 every
        layer, order-independently.

        Not PyMOL's ``set transparency``, which stays the global surface
        setting.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            value = float(percent)
        except (TypeError, ValueError):
            self._emit_error(tr("transparency: percent must be a number"))
            return
        alpha = 1.0 - min(max(value, 0.0), 100.0) / 100.0
        wanted = str(target or "surface").strip().lower()
        aliases = {"s": "surface", "surfaces": "surface", "c": "cartoon", "a": "atoms",
                   "atom": "atoms", "spheres": "atoms", "sticks": "atoms"}
        wanted = aliases.get(wanted, wanted)
        if wanted == "all":
            families = self._TRANSPARENCY_TARGETS
        elif wanted in self._TRANSPARENCY_TARGETS:
            families = (wanted,)
        else:
            self._emit_error(tr("transparency: target must be one of {targets}").format(
                targets=", ".join((*self._TRANSPARENCY_TARGETS, "all"))))
            return
        text = str(selection).strip()
        if text:
            try:
                ids = [obj_id for obj_id, _n, _m in
                       self._resolve_selection_to_atom_masks(viewer, text)]
            except ValueError as exc:
                self._emit_error(tr("transparency: {exc}").format(exc=exc))
                return
        else:
            ids = list(viewer.objects)
        if not ids:
            self._emit_error(tr("transparency: the selection matches nothing"))
            return
        for obj_id in ids:
            entry = viewer.objects.get(obj_id)
            if entry is None:
                continue
            current = dict(getattr(entry.state, "transparency", None) or {})
            for family in families:
                current[family] = alpha
            entry.state.transparency = current
        update = getattr(viewer, "update_view", None)
        if callable(update):
            update()
        self._emit_message(tr("transparency: {percent}% on {target}").format(
            percent=f"{value:g}", target=", ".join(families)))

    def _lighting_effects(self, viewer, name: str, preset: dict, explicit: dict) -> bool:
        """Turn a preset's (and the line's) shadow keys into effect settings.

        PRD-128 WP5 and the owner's ruling: under ``render_mode performance``
        a preset's shadows and multishadow are the baked per-vertex ones --
        the settings are left alone and the command says so in one line --
        while under ``balanced``/``quality`` ``shadows`` selects the shadow
        map (``auto`` follows the preset; ``off`` when the preset has none)
        and ``multishadow`` the screen-space occlusion on top of the baked.
        An explicit ``shadows=``, ``multishadow=`` or ``quality_of_shadows=``
        always applies. Returns ``False`` after reporting a bad value.
        """
        from ...core.settings import registry as _settings  # noqa: PLC0415
        from ...render.presets import current_mode  # noqa: PLC0415
        from ..apply import apply_config_path  # noqa: PLC0415

        changes: dict = {}
        mode = current_mode()
        if preset and name:
            if mode == "performance":
                if preset.get("shadows") or preset.get("multishadow"):
                    self._emit_message(tr(
                        "lighting: {name} -- shadows and multishadow come from the "
                        "baked per-vertex shadow and occlusion in render_mode "
                        "performance (not applied as maps); set render_mode quality "
                        "for shadow maps and screen-space occlusion").format(name=name))
            else:
                changes["shadow_mode"] = "auto" if preset.get("shadows") else "off"
                changes["ao_mode"] = "auto" if preset.get("multishadow") else "baked"
                # The multishadow bake: the preset's directions (auto: 64 in
                # quality, none in balanced), or none.
                changes["multishadow"] = "auto" if preset.get("multishadow") else "0"
        if preset and name:
            # How a preset's multishadow is baked (map size, bias): what makes
            # `soft` and `gentle` differ. Settings of the bake, applied in
            # every render_mode; whether the bake runs is decided above.
            for key in ("ms_map_size", "ms_depth_bias"):
                if key in preset:
                    changes[key] = preset[key]
        if "shadows" in explicit:
            value = str(explicit["shadows"]).strip().lower()
            aliases = {"on": "auto", "true": "auto", "1": "auto", "false": "off", "0": "off"}
            value = aliases.get(value, value)
            if value not in self._SHADOW_MODES:
                self._emit_error(tr("lighting: shadows must be one of {modes}").format(
                    modes=", ".join(self._SHADOW_MODES)))
                return False
            changes["shadow_mode"] = value
        if "multishadow" in explicit:
            try:
                count = int(float(explicit["multishadow"]))
            except ValueError:
                self._emit_error(tr("lighting: multishadow must be a number of directions"))
                return False
            changes["ao_mode"] = ("baked" if count <= 0
                                  else "baked+gtao_low" if count <= 32 else "baked+gtao_high")
            # And the bake itself, from that many directions.
            changes["multishadow"] = str(max(0, min(count, 1024)))
        for key, kind in (("ms_map_size", int), ("ms_depth_bias", float)):
            if key in explicit:
                try:
                    changes[key] = kind(float(explicit[key]))
                except ValueError:
                    self._emit_error(tr("lighting: {key} must be a number").format(key=key))
                    return False
        if "quality_of_shadows" in explicit:
            changes["shadow_quality"] = str(explicit["quality_of_shadows"]).strip().lower()
        for setting, value in changes.items():
            try:
                spec, coerced = _settings.set_setting(setting, value)
            except Exception as exc:  # noqa: BLE001 - report, never half-apply
                self._emit_error(tr("lighting: {exc}").format(exc=exc))
                return False
            apply_config_path(viewer, spec.path, spec.to_config(coerced), rebuild=False)
        if changes:
            # The baked shadow is part of the geometry: a switch to or from it
            # needs the geometry rebuilt.
            update = getattr(viewer, "update_view", None)
            if callable(update):
                update()
        return True

    @command("show")
    def show(self, representation: str, selection: Selection = "") -> None:
        """Show a representation (PyMOL ``show rep [, selection]``)."""
        self._toggle_representation(str(representation), str(selection), visible=True)

    @command("surface", pymol=False)
    def surface(self, selection: Selection = "", by_chain: str = "") -> None:
        """Show the molecular surface, one patch per chain with ``by_chain=1``.

        ``surface [selection][, by_chain=0|1]`` is ``show surface`` plus the
        ``surface_by_chain`` setting (ChimeraX's ``surface``, which encloses each
        chain separately), so each chain's patch can be coloured, hidden or made
        transparent on its own.
        """
        from ...core.settings.registry import set_setting

        if str(by_chain).strip():
            flag = str(by_chain).strip().lower() not in ("0", "false", "off", "no")
            set_setting("surface_by_chain", flag)
        self._toggle_representation("surface", str(selection), visible=True)

    @command("resolution")
    def resolution(self, value: str = "", name: str = "") -> None:
        """Choose which depiction of a multi-resolution model is drawn.

        An integrative model (RMF) can carry the same complex several times
        over at different coarseness -- IMP states resolution as residues per
        bead, so a bigger number is coarser. This picks one, and ``all``
        superimposes them, which is occasionally wanted for comparison and is
        never a sensible default.

        It is the **depiction**, not visibility: what the hierarchy switched
        off stays off, so going from coarse to fine does not bring back a chain
        you hid.

        As a command it works on every host, in a script and in a demo.

        Parameters
        ----------
        value : str, optional
            The resolution, or ``all``. Omitted, the available ones are listed.
        name : str, optional
            Which object; the active one by default.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        info = self._find_object_by_name(viewer, name) if name else None
        if name and info is None:
            self._emit_error(tr("resolution: no object called {name!r}").format(name=name))
            return
        object_id = str(info["id"]) if info is not None else None
        available = list(viewer.available_resolutions(object_id=object_id) or [])
        wanted = str(value).strip().lower()
        if not wanted:
            if not available:
                self._emit_message(tr("resolution: this model states a single representation"))
                return
            self._emit_message(
                tr("resolution: ") + ", ".join(f"{v:g}" for v in available) + tr(", all")
            )
            return
        if wanted in ("all", "*"):
            chosen = None
        else:
            try:
                chosen = [float(wanted)]
            except ValueError:
                self._emit_error(tr("resolution: {value!r} is not a number or 'all'").format(value=value))
                return
        rows = viewer.set_visible_resolutions(chosen, object_id=object_id)
        if not rows:
            self._emit_error(
                tr("resolution: nothing is drawn at {value!r}").format(value=value)
                + (tr(" (have ") + ", ".join(f"{v:g}" for v in available) + ")" if available else "")
            )
            return
        viewer.update_view()
        self._emit_message(tr("resolution: {wanted} ({rows} rows)").format(wanted=wanted, rows=rows))

    @command("toggle_rep")
    def toggle_rep(self, rep: str, sel: Selection = "") -> None:
        """Flip a representation on or off.

        What a toolbar button needs and neither `show` nor `hide` is: a button
        that only ever shows is a button you press once. The button is one
        press of this command.

        Parameters
        ----------
        rep : str
            The representation, as `show`/`hide` name it.
        sel : str, optional
            Which atoms; the whole object by default.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        flag = {
            "cartoon": "_show_cartoon", "ribbon": "_show_cartoon",
            "trace": "_show_trace",
            "lines": "_show_lines", "wire": "_show_lines",
            "atoms": "_show_atoms", "spheres": "_show_atoms",
            "balls": "_show_atoms", "ball": "_show_atoms",
            "sticks": "_show_sticks", "bonds": "_show_sticks",
            "dots": "_show_dots", "points": "_show_dots",
            "surface": "_surface_visible", "surf": "_surface_visible",
            "plane": "_grid_visible", "grid": "_grid_visible",
            "nonbonded": "_show_nonbonded",
            "metaball": "_metaballs_visible", "metaballs": "_metaballs_visible",
        }.get(str(rep).strip().lower())
        if flag is None:
            spec = REPRESENTATIONS.get(str(rep))
            if spec is None:
                self._emit_error(tr("toggle_rep: unknown representation {rep!r}").format(rep=rep))
                return
            on = viewer.rep_visible(spec.name)
            self._toggle_representation(spec.name, str(sel), visible=not on)
            return
        on = bool(getattr(viewer, flag, False))
        self._toggle_representation(str(rep), str(sel), visible=not on)

    @command("hide")
    def hide(self, representation: str, selection: Selection = "") -> None:
        """Hide a representation (PyMOL ``hide rep [, selection]``)."""
        self._toggle_representation(str(representation), str(selection), visible=False)

    @command("as", aliases=("show_as",))
    def show_as(self, representation: str, selection: Selection = "") -> None:
        """Show one representation and hide the rest (PyMOL ``as rep [, sel]``).

        PyMOL's ``as`` takes a selection, and rejecting one made every
        ``as cartoon, polymer`` in a script a syntax error rather than a
        narrowing. The selection scopes which atoms end up shown.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        rep = str(representation).strip().lower()
        if not rep:
            self._emit_error(
                tr("Usage: as <cartoon|trace|lines|atoms|sticks|dots|surface|"
                "metaball|nonbonded|plane>[, selection]")
            )
            return

        # `as` is "show this, hide everything else": hide every representation
        # (scoped to the selection when one is given), then show the one
        # requested. Routing through `_toggle_representation` gives `as` every
        # alias and selection rule show/hide accept, so the menu and the command
        # line cannot drift apart -- before this, `as` understood four
        # representations while the menu it lived in grew to ten, and the ones
        # the command rejected were the ones the object menu shipped.
        selection = str(selection).strip()
        # One rebuild, not eleven. `as` hides ten representations and shows one,
        # and each of those eleven setters triggered a full `update_view` --
        # measured on a profile of a single `as sticks`, which called it eleven
        # times and rebuilt the atoms, the occlusion and the shadows on each.
        # Ten of those scenes are never seen by anybody.
        with _batched(viewer):
            self._toggle_representation("everything", selection, visible=False)
            self._toggle_representation(rep, selection, visible=True)

    #: Every representation ``everything`` stands for, in the order applied.
    def _toggle_representation(self, rep: str, sel: str, *, visible: bool) -> None:
        rep_target = (rep or "").strip().lower()
        if not rep_target:
            self._emit_error(tr("Usage: show/hide <cartoon|trace|atoms|sticks|dots|surface|metaball|plane|everything>[, selection]"))
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        selection = (sel or "").strip() or None
        vis = bool(visible)

        # `hide water` is the obvious thing to type and PyMOL rejects it too
        # ("unknown representation"), because the representation slot is not a
        # selection slot. Rather than repeat that, take the hint: if the word is
        # not a representation but does name a selection, treat it as
        # `everything, <selection>` and say what was assumed, so the PyMOL
        # spelling is still learned.
        if rep_target not in REPRESENTATIONS and rep_target not in (
            "everything", "all", "*",
        ):
            # An *object* name first, and a selection second. `hide av_*` on a
            # scene of dye clouds means "put those objects away", and reading
            # it as "hide everything in the atoms they cover" hides nothing at
            # all -- an accessible volume has no atoms. Both readings are
            # reasonable; only one of them does something.
            if selection is None and self._objects_named(viewer, rep_target, visible=vis):
                return
            if selection is None and self._names_a_selection(viewer, rep_target):
                self._emit_message(
                    tr("'{rep_target}' is a selection, not a representation; showing/hiding everything in it (PyMOL spelling: hide everything, {rep_target}).").format(rep_target=rep_target)
                )
                selection = rep_target
                rep_target = "everything"

        if rep_target == "everything":
            # Also batched: `hide everything` on its own is ten rebuilds for one
            # command, and it is what every script starts with.
            with _batched(viewer):
                for name in REPRESENTATIONS.names():
                    self._toggle_representation(name, selection or "", visible=vis)
            return

        # A representation a plugin registered: its own per-object state, the
        # same scoping rule as the built-ins (see core/services/representations.py).
        # A spec that *declares* state fields (`flag_field`) keeps the built-in
        # routing below even when a plugin builds its geometry -- that is the
        # bond family's shape since it moved to the ``representations``
        # plugin: the geometry is the plugin's, the state is the object's, and
        # a scoped `show sticks, resi 5` has to keep writing what the session
        # and the loader read.
        registered = REPRESENTATIONS.get(rep_target)
        if registered is not None and registered.build is not None and registered.flag_field is None:
            self._toggle_registered_representation(viewer, registered, selection, visible=vis)
            return

        if rep_target in ("all", "*"):
            # If selection given, maybe support it? For now, object-level visibility
            try:
                objects = viewer.list_objects()
            except Exception as exc:
                self._emit_error(tr("Failed to list objects: {exc}").format(exc=exc))
                return
            for obj in objects:
                oid = obj.get("id")
                if not oid:
                    continue
                try:
                    if hasattr(window, "set_object_visible"):
                        window.set_object_visible(str(oid), vis)
                    else:
                        viewer.set_object_visible(str(oid), vis)
                except Exception:
                    continue
            return

        if selection:
            # One lookup. This was three tables: a residue-level special case
            # for cartoon and trace, an eighteen-entry name-to-(mask, flag) map
            # for the atom-level reps, and a separate list of the names that
            # were allowed at all. The registry says which state a
            # representation scopes itself with and which rows that state is
            # indexed by, so `show <anything>, <selection>` is the same three
            # lines for every representation there is -- including the ones the
            # map had never heard of.
            spec = REPRESENTATIONS.scoped(rep_target)
            if spec is not None:
                self._set_scoped_rep(
                    viewer, selection, spec.mask_field, spec.flag_field,
                    visible=vis, residue_level=(spec.domain == RESIDUES),
                )
                return

        # No selection: PyMOL's `hide everything` means *everything*, so the
        # toggle runs on every object rather than on whichever one is active.
        # Only `spheres` used to span them (it had its own `_all` setter), which
        # is why `hide everything` left a second molecule's cartoon on screen
        # while reporting that it had hidden it.
        spec = REPRESENTATIONS.get(rep_target)
        setter = spec.setter if spec is not None else None
        if setter is None:
            # Not a representation -- but `hide av_*` is what somebody with
            # thirty dye clouds on screen actually types, and answering
            # "unsupported representation" to it is answering a question they
            # did not ask. A word that names objects (a name, a group, a
            # pattern) hides *those objects*, which is `disable`, and the
            # message says so rather than doing it silently.
            if self._objects_named(viewer, rep_target, visible=vis):
                return
            self._emit_error(
                tr("Unsupported representation for show/hide: {rep_target}").format(rep_target=rep_target)
            )
            return

        try:
            # The loop over objects lives in the viewer, not here. This file
            # used to write it -- and so did the session reset, and so did a
            # `set_atoms_visible_all` that existed for spheres alone -- which
            # is three answers to "what does *every object* mean" and was two
            # too many.
            viewer.set_representation_visible(rep_target, vis, every_object=True)
        except Exception as exc:
            self._emit_error(tr("Failed to update representation '{rep_target}': {exc}").format(rep_target=rep_target, exc=exc))

    def _objects_named(self, viewer, text: str, *, visible: bool) -> bool:
        """Show or hide the objects *text* names. Returns whether any matched.

        The names, groups and ``*`` patterns every other object command takes,
        resolved by the same function they use
        (:meth:`~chimol.commands.builtin.lifecycle.LifecycleCommands._object_ids_for_names`)
        so "which objects does this name" has one answer.
        """
        text = str(text or "").strip()
        if not text:
            return False
        resolve = getattr(self, "_object_ids_for_names", None)
        if not callable(resolve):
            return False
        try:
            found, _missing = resolve(viewer, text, patterns=True)
        except Exception:  # noqa: BLE001 - a name that will not resolve is not one
            return False
        if not found:
            return False
        for object_id in found:
            try:
                viewer.set_object_visible(str(object_id), bool(visible))
            except Exception:  # noqa: BLE001 - one object is not the command
                continue
        template = (tr("Showed {count} object(s) matching {text!r}") if visible
                    else tr("Hid {count} object(s) matching {text!r}"))
        self._emit_message(template.format(count=len(found), text=text))
        return True

    def _toggle_registered_representation(self, viewer, spec, selection, *, visible: bool) -> None:
        """``show``/``hide`` for a representation from the registry.

        Without a selection: every object. With one: the objects the selection
        reaches, each scoped to its atoms -- a hide narrows the mask, a show
        widens it, ``None`` meaning every atom.
        """
        vis = bool(visible)
        if not selection:
            with _batched(viewer):
                for object_id in list(viewer.objects.keys()):
                    viewer.set_rep_visible(spec.name, vis, object_id)
            return
        try:
            masks = self._resolve_selection_to_atom_masks(viewer, selection)
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            self._emit_error(f"{'show' if vis else 'hide'} {spec.name}: {exc}")
            return
        with _batched(viewer):
            for object_id, _name, mask in masks:
                state = viewer.rep_state(spec.name, object_id)
                if state is None:
                    continue
                n = int(np.asarray(mask).shape[0])
                current = state.mask
                if current is None:
                    current = np.ones(n, dtype=bool) if state.visible else np.zeros(n, dtype=bool)
                current = current.copy()
                if vis:
                    current |= np.asarray(mask, dtype=bool)
                else:
                    current &= ~np.asarray(mask, dtype=bool)
                on = bool(current.any())
                viewer.set_rep_visible(spec.name, on, object_id, mask=current if on else None)

    def _names_a_selection(self, viewer, token: str) -> bool:
        """Report whether ``token`` resolves to a non-empty atom selection.

        Used only to turn an unknown representation into a helpful action rather
        than an error; a token that selects nothing is left to fail as a
        representation, which is the more useful message in that case.
        """
        try:
            return bool(self._resolve_selection_to_atom_masks(viewer, token))
        except Exception:
            return False

    def _set_scoped_rep(
        self,
        viewer,
        selection: str,
        field: str,
        flag: str,
        *,
        visible: bool,
        residue_level: bool = False,
    ) -> None:
        """Apply one scoped show/hide to an object representation.

        ``field`` is the per-atom or per-residue mask that picks which entities
        draw, ``flag`` the boolean that decides whether the representation draws
        at all -- the scene builder wants both. ``None`` means *everything
        draws*; a mask that ends up covering no entity is dropped back to
        ``None`` with the flag cleared.

        The flag decides what ``None`` means on the way in, so the two senses
        of "no mask" do not blur:

        * ``flag`` set, ``None`` mask -- the representation is on everywhere,
          so scoped show is a no-op and scoped hide materialises to "everything
          minus the selection";
        * ``flag`` clear, ``None`` mask -- the representation is off everywhere,
          so scoped hide is a no-op and scoped show materialises to "just the
          selection".

        Scoping changes exactly the entities the selection names and leaves
        everything outside it alone, which is the PyMOL contract ``show X, sele``
        and ``as X, sele`` make. A selection reaching several objects -- a group
        name, or a plain ``chain A`` across two structures -- is applied to each
        of them. Errors are emitted through the command channel rather than
        raised.
        """
        try:
            if residue_level:
                hits = self._resolve_selection_to_residue_indices_multi(
                    viewer, selection
                )
            else:
                hits = self._resolve_selection_to_atom_masks(viewer, selection)
        except Exception as exc:
            self._emit_error(str(exc))
            return

        # One redraw for the command, not one per object it touches: the
        # per-object helper ends in `update_view()`, so `show sticks, chain A`
        # across twelve objects paid for twelve whole passes over the scene and
        # showed eleven of them to nobody.
        with viewer.suspend_updates():
            for obj_id, _obj_name, matched in hits:
                self._apply_scoped_rep_to_object(
                    viewer,
                    obj_id,
                    matched,
                    field,
                    flag,
                    visible=visible,
                    residue_level=residue_level,
                )

    def _apply_scoped_rep_to_object(
        self,
        viewer,
        obj_id: str,
        matched,
        field: str,
        flag: str,
        *,
        visible: bool,
        residue_level: bool,
    ) -> None:
        """The per-object half of :meth:`_set_scoped_rep`.

        ``matched`` is the object's atom mask, or its residue row indices when
        ``residue_level``. See :meth:`_set_scoped_rep` for what ``field`` and
        ``flag`` mean and why both are written.
        """
        try:
            entry = viewer.objects.get(obj_id)
            if residue_level:
                res_indices = matched
                atom_mask = None
                ids = getattr(entry.state, "residue_ids", None)
                n_items = int(ids.shape[0]) if ids is not None else 0
            else:
                atom_mask = np.asarray(matched, dtype=bool)
                n_items = int(atom_mask.shape[0])

            cur_mask = getattr(entry.state, field)
            cur_flag = bool(getattr(entry.state, flag, False))

            if not residue_level:
                # Bring a stored mask into the atom domain this field lives in.
                # The global toggles write residue-length masks (one row per CA)
                # while a scoped atom representation is per-atom; combining the
                # two lengths would broadcast and fail -- one rep, one domain.
                cur_mask = self._expand_mask_to_atoms(entry.state, cur_mask, n_items)

            # The flag decides what the stored mask *means*, and it is the flag
            # that must be read first. While the representation is off, its mask
            # is not observable, so whatever is in it is stale -- it is whatever
            # was showing when the representation was last turned off. Reading
            # the mask first, and treating only ``None`` as "off everywhere",
            # made `hide everything; show cartoon, <sele>` show **everything**:
            # a loaded object carries an all-True mask rather than ``None``, so
            # `hide everything` cleared the flag, left 2028/2028 residues set,
            # and the scoped show OR-ed the selection onto a mask that already
            # covered the whole structure. The ``None`` case the code did handle
            # was one a real object never reaches.
            if visible:
                if cur_flag:
                    if cur_mask is None:
                        # On everywhere already -- nothing to widen.
                        viewer.update_view()
                        return
                    mask = cur_mask.copy()
                else:
                    # Off everywhere, so a scoped show means *just* the
                    # selection.
                    mask = np.zeros(n_items, dtype=bool)
                if residue_level:
                    for ri in res_indices:
                        if 0 <= ri < n_items:
                            mask[ri] = True
                else:
                    mask |= atom_mask
                setattr(entry.state, field, mask)
                setattr(entry.state, flag, True)
                viewer.update_view()
                return

            if not cur_flag:
                # Off everywhere: nothing is drawn, so there is nothing for a
                # scoped hide to take away.
                viewer.update_view()
                return
            if cur_mask is None:
                mask = np.ones(n_items, dtype=bool)
            else:
                mask = cur_mask.copy()
            if residue_level:
                for ri in res_indices:
                    if 0 <= ri < n_items:
                        mask[ri] = False
            else:
                mask &= ~atom_mask
            setattr(entry.state, field, mask if mask.any() else None)
            setattr(entry.state, flag, bool(mask.any()))
            viewer.update_view()
        except Exception as exc:
            self._emit_error(str(exc))

    def _expand_mask_to_atoms(self, state, cur_mask, n_atoms: int):
        """Bring a stored representation mask into the atom domain.

        Masks written by the global toggles are per-residue (one row per trace
        point), while scoped atom representations are per-atom. ``None`` stays
        ``None``, an atom-length mask passes through, a residue-length mask is
        expanded to atoms through the object's residue ids, and anything else
        degrades to *all atoms* when it names any entity -- a mismatched legacy
        mask must not silently clear the representation.
        """
        if cur_mask is None:
            return None
        cur_mask = np.asarray(cur_mask, dtype=bool)
        if cur_mask.size == n_atoms:
            return cur_mask
        res_ids = getattr(state, "residue_ids", None)
        atom_res_ids = getattr(state, "all_atom_res_ids", None)
        if (
            res_ids is not None
            and atom_res_ids is not None
            and cur_mask.size == res_ids.shape[0]
            and atom_res_ids.shape[0] == n_atoms
        ):
            return np.isin(atom_res_ids, res_ids[cur_mask])
        if not cur_mask.any():
            return np.zeros(n_atoms, dtype=bool)
        return np.ones(n_atoms, dtype=bool)

    @command("center")
    def center(self, selection: Selection = "") -> None:
        """Center view on selection or all objects."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        selection = str(selection).strip() or None
        if not selection:
            viewer.center()
            return
        # Atoms, not residue positions -- see Viewer._selection_coords.
        try:
            hits = self._resolve_selection_to_atom_masks(viewer, selection)
        except Exception as exc:
            self._emit_error(tr("center: {exc}").format(exc=exc))
            return
        if not viewer.center(selections=[(oid, m) for oid, _n, m in hits]):
            self._emit_error(tr("center: '{selection}' yielded no coordinates").format(selection=selection))

    @command("orient")
    def orient(self, selection: Selection = "") -> None:
        """Orient view on selection."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        selection = str(selection).strip() or None
        if not selection:
            if not viewer.orient():
                self._emit_error(tr("orient: nothing to orient"))
            return

        # Atoms, not residue indices: residue positions are one CA-trace point
        # each, so a ligand collapsed to a single point and `orient resn NAG`
        # only framed. It reported success either way, which is why running it
        # proved nothing.
        try:
            hits = self._resolve_selection_to_atom_masks(viewer, selection)
        except Exception as exc:
            self._emit_error(tr("orient: {exc}").format(exc=exc))
            return
        import numpy as _np

        n_atoms = sum(int(_np.asarray(m, dtype=bool).sum()) for _o, _n, m in hits)
        if n_atoms < 2:
            self._emit_error(
                tr("orient: '{selection}' matched fewer than two atoms; there is no orientation to align").format(selection=selection)
            )
            return
        if not viewer.orient(selections=[(oid, m) for oid, _n, m in hits]):
            self._emit_error(tr("orient: could not orient on '{selection}'").format(selection=selection))

    @command("zoom")
    def zoom(self, selection: Selection = "", buffer: float = 0.0, complete: bool = False) -> None:
        """Zoom view to fit a selection (PyMOL ``zoom [sel [, buffer [, complete]]]``).

        ``buffer`` adds room around the fit; ``complete`` guarantees nothing is
        clipped by fitting the bounding sphere instead of the bounding box.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        selection = str(selection).strip() or None
        if not selection:
            viewer.zoom(buffer=float(buffer), complete=bool(complete))
            return
        # Atoms, not residue positions -- see Viewer._selection_coords. With
        # residue positions `zoom resn NAG` did nothing at all: a ligand has no
        # CA, so the trace contributed no points and the camera never moved.
        try:
            hits = self._resolve_selection_to_atom_masks(viewer, selection)
        except Exception as exc:
            self._emit_error(tr("zoom: {exc}").format(exc=exc))
            return
        import numpy as _np

        if not sum(int(_np.asarray(m, dtype=bool).sum()) for _o, _n, m in hits):
            # A voxel map has no atoms, so a selection cannot match it -- but
            # `zoom all` on a scene holding one plainly means "fit that too".
            # Refusing was how a loaded map ended up off screen with a message
            # about atoms, which explains nothing to someone looking at a map.
            has_map = any(
                getattr(entry.state, "volume", None) is not None
                for entry in viewer.objects.values()
                if entry.visible
            )
            if has_map and selection in ("all", "*", "everything"):
                viewer.zoom(buffer=float(buffer), complete=bool(complete))
                return
            self._emit_error(tr("zoom: '{selection}' matched no atoms").format(selection=selection))
            return
        viewer.zoom(
            buffer=float(buffer), complete=bool(complete),
            selections=[(oid, m) for oid, _n, m in hits],
        )

    @command("scene", echo=False)
    def scene(
        self,
        key: str = "",
        action: str = "recall",
        message: str = "",
        view: str = "1",
        color: str = "1",
        active: str = "1",
        rep: str = "1",
    ) -> "list[str] | None":
        """Store and recall named scenes (PyMOL ``scene``).

        A scene bookmarks more than a camera: which objects are enabled, how each
        is drawn, and what colour it is. That is the difference from
        ``get_view``/``set_view``, and it is what makes a scene able to reproduce a
        figure rather than just a viewpoint.

        ``scene`` with no arguments lists the stored scenes.

        Parameters
        ----------
        key : str
            Scene name. ``auto`` steps to the next one; ``*`` with
            ``action=delete`` clears them all.
        action : str
            ``store``, ``recall`` (the default), ``delete``, ``rename``,
            ``next``, ``previous``.
        message : str, optional
            Text carried with the scene, or the new name when renaming.
        view, color, active, rep : str, optional
            Per-aspect flags, as in PyMOL. Set one to ``0`` to leave that aspect
            alone, so a scene can carry only an orientation or only a colouring.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        store = self._scene_store
        verb = str(action).strip().lower() or "recall"
        name = str(key).strip()

        if not name and verb == "recall":
            names = store.names()
            self._emit_message(
                tr("scene: ") + (", ".join(names) if names else tr("no scenes stored"))
            )
            return list(names)

        aspects = tuple(
            aspect
            for aspect, flag in (
                ("view", view), ("color", color), ("active", active), ("rep", rep)
            )
            if str(flag).strip().lower() not in ("0", "off", "false", "no")
        )

        if verb == "store":
            if not name or name == "auto":
                name = f"scene_{len(store) + 1:03d}"
            store.store(viewer, name, aspects=aspects, message=message)
            self._emit_message(
                tr("scene: stored '{name}' ({value})").format(name=name, value=', '.join(aspects) or 'nothing')
            )
            self._last_scene = name
            return

        if verb == "delete":
            if store.delete(name):
                self._emit_message(tr("scene: deleted '{name}'").format(name=name))
            else:
                self._emit_error(tr("scene: no scene named '{name}'").format(name=name))
            return

        if verb == "rename":
            if store.rename(name, str(message).strip()):
                self._emit_message(tr("scene: renamed '{name}' to '{message}'").format(name=name, message=message))
            else:
                self._emit_error(tr("scene: cannot rename '{name}'").format(name=name))
            return

        if verb in ("next", "previous") or name == "auto":
            step = -1 if verb == "previous" else 1
            name = store.step(self._last_scene, step)
            if name is None:
                self._emit_error(tr("scene: no scenes stored"))
                return

        if name not in store:
            self._emit_error(tr("scene: no scene named '{name}'").format(name=name))
            return

        restored, missing = store.recall(viewer, name, aspects=aspects)
        self._last_scene = name
        note = ""
        if missing:
            # A scene recalled against a changed session is a common surprise;
            # silence makes it look as though the scene itself was wrong.
            note = f" ({len(missing)} gone: {', '.join(sorted(missing)[:3])})"
        text = store.get(name).message
        self._emit_message(
            tr("scene: recalled '{name}', {restored} objects{note}").format(name=name, restored=restored, note=note)
            + (f" -- {text}" if text else "")
        )


    @property
    def _last_scene(self) -> str | None:
        """Which scene was last stored or recalled, for ``scene next``."""
        return getattr(self, "_last_scene_name", None)

    @_last_scene.setter
    def _last_scene(self, value: str | None) -> None:
        self._last_scene_name = value

    @command("undo")
    def undo(self) -> None:
        """Take back the last change -- coordinates, or the object list.

        Two stacks, tried in that order, and the order is the whole design.
        PyMOL's ``undo`` walks a ring of *coordinate* snapshots per object:
        ``translate`` and ``rotate`` push one before they move anything. That
        is asked first because it is the finer-grained of the two and the one a
        user who just dragged something means.

        With nothing on that ring, the **object list** is undone instead --
        a deletion comes back where it was, a load goes away again. Keeping
        them apart rather than interleaving them is deliberate: "put those
        atoms back" and "put that object back" are different acts, and one
        stack answering both would have to guess which was meant.
        """
        if self._step_undo(-1, "undo"):
            return
        self._undo_object_list("undo")

    @command("redo")
    def redo(self) -> None:
        """Re-apply what ``undo`` took back, in the same order."""
        if self._step_undo(1, "redo"):
            return
        self._undo_object_list("redo")

    def _undo_object_list(self, direction: str) -> None:
        """Undo or redo one change to the object list, reporting what moved."""
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        method = getattr(viewer, "undo_objects" if direction == "undo" else "redo_objects", None)
        change = method() if callable(method) else None
        if change is None:
            self._emit_message(tr("{direction}: nothing to {direction}").format(direction=direction))
            return
        self._emit_message(f"{direction}: {change.label}")

    @command("push_undo")
    def push_undo(self, sel: Selection = "") -> None:
        """Snapshot coordinates onto the undo ring (PyMOL ``push_undo``).

        Parameters
        ----------
        sel : str, optional
            Selection naming the object to snapshot; the whole object is stored
            either way, since the ring is per object.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        object_id = self._resolve_object_id(viewer, str(sel) or None)
        if not viewer.push_undo(object_id=object_id):
            self._emit_error(tr("push_undo: that object has no coordinates to store"))
            return
        self._emit_message(
            tr("push_undo: {undo_depth} snapshots stored").format(undo_depth=viewer.undo_depth(object_id=object_id))
        )

    def _step_undo(self, direction: int, label: str) -> bool:
        """Walk the coordinate ring one step. Returns whether it did anything.

        The return value is what lets the caller fall through to the object
        list: an exhausted ring is *ordinary* -- it is what "nothing has been
        dragged" looks like -- so it is no longer reported as an error. The two
        outcomes that are genuinely wrong still are.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return True
        object_id = self._resolve_object_id(viewer, None)
        outcome = viewer.undo(direction=direction, object_id=object_id)
        if outcome == "restored":
            self._emit_message(tr("{label}: coordinates restored").format(label=label))
            return True

        # The ways this fails mean different things to a user, so they are
        # reported separately: a refused restore is worth saying out loud, and
        # an empty ring is not -- the object list is asked next.
        if outcome == "resized":
            self._emit_error(
                tr("{label}: the atom count has changed since that snapshot, so it cannot be restored").format(label=label)
            )
            return True
        return False

    @command("origin")
    def origin(self, selection: Selection = "", position: str = "") -> None:
        """Set the point the camera rotates about (PyMOL ``origin``).

        ``origin [selection]`` pivots about the centre of a selection;
        ``origin position=[x,y,z]`` about an explicit point in Angstrom. With
        neither, the pivot returns to the centre of everything, as PyMOL's default
        selection of ``all`` does.

        Nothing appears to happen until the next rotation: PyMOL always preserves
        the current view when it moves the origin, so the pivot changes while the
        picture stays put. Rotating afterwards is what shows the difference.

        Parameters
        ----------
        selection : str, optional
            Selection whose centre becomes the pivot.
        position : str, optional
            Explicit pivot as ``[x, y, z]``, in Angstrom. Overrides ``selection``, which
            is what PyMOL does -- it blanks the selection when a position is given.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        point = None
        if str(position).strip():
            try:
                point = self._parse_vector(str(position))
            except ValueError as exc:
                self._emit_error(tr("origin: {exc}").format(exc=exc))
                return
            if point is None:
                self._emit_error(tr("origin: position must be three numbers, [x, y, z]"))
                return
        else:
            try:
                point = self._selection_centre(viewer, str(selection).strip())
            except Exception as exc:
                self._emit_error(tr("origin: {exc}").format(exc=exc))
                return
            if point is None:
                self._emit_error(tr("origin: could not determine a centre"))
                return

        if not viewer.set_rotation_origin(point):
            self._emit_error(tr("origin: this renderer cannot move the pivot"))
            return
        self._emit_message(
            tr("origin: rotating about ({point:.3f}, {point2:.3f}, {point3:.3f})").format(point=point[0], point2=point[1], point3=point[2])
        )

    @staticmethod
    def _parse_vector(text: str) -> np.ndarray | None:
        """Read a ``[x, y, z]`` argument, in any of the spellings PyMOL accepts.

        Brackets and commas are optional, so ``[1,2,3]``, ``1 2 3`` and ``1, 2, 3``
        all work.

        Parameters
        ----------
        text : str
            The argument as typed.

        Returns
        -------
        numpy.ndarray or None
            Three floats, or ``None`` when fewer than three numbers were given.

        Raises
        ------
        ValueError
            If the values are present but not numbers.
        """
        tokens = [
            t
            for t in str(text).replace("[", " ").replace("]", " ").replace(",", " ").split()
            if t
        ]
        if len(tokens) < 3:
            return None
        try:
            return np.array([float(t) for t in tokens[:3]], dtype=float)
        except ValueError as exc:
            raise ValueError("expected three numbers, [x, y, z]") from exc

    def _selection_centre(self, viewer, selection: str) -> np.ndarray | None:
        """Centre of a selection in Angstrom, the way ``ExecutiveOrigin`` finds it.

        PyMOL takes the midpoint of a *weighted* extent, which re-centres the
        bounding box on the mean of the coordinates -- so the answer is the
        centroid, not the midpoint of the raw box. The same rule frames ``zoom``.
        """
        from ...core.camera.view_state import framing_centre

        if selection:
            # Every object the selection reaches contributes, so the pivot of a
            # group sits between its members rather than inside the first one.
            picked: list[np.ndarray] = []
            for object_id, _name, mask in self._resolve_selection_to_atom_masks(
                viewer, selection
            ):
                entry = viewer.objects.get(object_id)
                atoms = getattr(getattr(entry, "state", None), "atoms", None)
                if atoms is None or "xyz" not in (atoms.dtype.names or ()):
                    continue
                chosen = np.asarray(mask, dtype=bool)
                if chosen.any():
                    picked.append(np.asarray(atoms["xyz"], dtype=float)[chosen])
            if not picked:
                raise ValueError(f"selection '{selection}' matched no atoms")
            return framing_centre(np.concatenate(picked, axis=0))

        atoms = getattr(viewer.active_state(), "atoms", None)
        if atoms is None or "xyz" not in (atoms.dtype.names or ()):
            return None
        return framing_centre(np.asarray(atoms["xyz"], dtype=float))

    @command("reset")
    def reset(self) -> None:
        """Reset view to default orientation and center."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        viewer.reset_view()

    @command("turn")
    def turn(self, axis: str, angle: float) -> None:
        """Rotate the camera about a screen axis (PyMOL ``turn axis, angle``)."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            viewer.turn(str(axis).lower(), float(angle))
        except Exception as exc:
            self._emit_error(tr("turn failed: {exc}").format(exc=exc))

    @command("move")
    def move(self, axis: str, distance: float) -> None:
        """Translate the camera along a screen axis (PyMOL ``move axis, dist``)."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            viewer.move(str(axis).lower(), float(distance))
        except Exception as exc:
            self._emit_error(tr("move failed: {exc}").format(exc=exc))

    @command("clip")
    def clip(self, mode: str, distance: float = 0.0) -> None:
        """Move the clipping planes (PyMOL ``clip mode, dist``).

        ``clip reset`` (also ``off``/``none``) puts them back where framing left
        them, and takes no distance -- which matters because it is what someone
        types when they do not know what they pressed. A slab cut into a closed
        surface does not look cut: it looks as though transparency stopped
        working, since everything inside is suddenly unblended.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            viewer.clip(str(mode).lower(), float(distance))
        except Exception as exc:
            self._emit_error(tr("clip failed: {exc}").format(exc=exc))

    #: The axis names `slice` accepts, and their world normals.
    _SLICE_AXES = {
        "x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0),
        "-x": (-1.0, 0.0, 0.0), "-y": (0.0, -1.0, 0.0), "-z": (0.0, 0.0, -1.0),
    }

    @command("section")
    def section_panel(self, action: str = "") -> None:
        """Open the section panel: cut the model open and slide the cuts.

        A section is *positioned* rather than declared. ``slice`` can put a
        plane at an exact coordinate, which is what you want once you know the
        coordinate; finding the interesting depth means sliding a plane and
        watching, and typing a number between each look is not that.

        Parameters
        ----------
        action : str, optional
            ``toggle`` (the default), ``on``/``show``, or ``off``/``hide``.
        """
        self.panels.toggle(self, "section", action)

    @command("slice")
    def slice_(self, axis: str = "", where: str = "", position: str = "",
               object: str = "", caps: str = "") -> None:
        """Cut the scene with planes and look inside.

        ``slice x|y|z|-x|-y|-z[, position]``  replace the cut with this one
        ``slice view[, position]``            cut facing the camera
        ``slice add, <axis>``                 add another plane (up to six)
        ``slice ..., object=<name>``          cut only that object
        ``slice caps, on|off``                cap the cut faces (on by default)
        ``slice list``                        what is cutting right now
        ``slice off[, index]``                remove one plane, or all of them
        ``slice show|hide|toggle, <index>``   stop a plane cutting, keeping it

        Several planes intersect, so a model can be opened from two sides at
        once -- one plane is only ever a half-space, which is why ``add`` is
        here and not a convenience.

        Why this is not `clip`
        ----------------------
        ``clip`` moves the near and far planes, so it can only cut
        perpendicular to the view: to see a different section you fly the
        camera, and the cut follows when you orbit. These planes are fixed in
        the **model**, so you can cut the spine along its axis and then walk
        around the cut face.

        It is a real section rather than a cull: the shader tests each ray's
        hit against the planes, so an atom a plane passes through shows its cut
        edge instead of disappearing whole. Chunks entirely outside are dropped
        before drawing, so cutting into a structure is *cheaper* than not.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        name = str(axis).strip().lower()
        rest = str(where).strip()

        if name == "caps" or str(caps).strip():
            # PRD-128 WP9: whether a cut face is drawn solid (spheres, sticks,
            # closed surfaces) or left open.
            value = (rest if name == "caps" else str(caps)).strip().lower()
            if value not in ("on", "off", "1", "0", "true", "false", ""):
                self._emit_error(tr("slice: caps must be on or off"))
                return
            from ...core.settings import registry as _settings  # noqa: PLC0415
            from ..apply import apply_config_path  # noqa: PLC0415

            on = value not in ("off", "0", "false")
            spec, coerced = _settings.set_setting("section_caps", on)
            apply_config_path(viewer, spec.path, spec.to_config(coerced), rebuild=False)
            if name == "caps":
                self._emit_message(tr("slice: caps {value}").format(value="on" if on else "off"))
                return

        target_id = ""
        if str(object).strip():
            found = self._find_object_by_name(viewer, str(object))
            if found is None:
                self._emit_error(tr("slice: no object called {name}").format(name=object))
                return
            target_id = str(found.get("id", ""))

        if name in ("", "off", "none", "reset"):
            try:
                viewer.remove_section(int(rest) if rest else None)
            except (ValueError, IndexError) as exc:
                self._emit_error(tr("slice: {exc}").format(exc=exc))
                return
            left = len(viewer.sections)
            self._emit_message(tr("slice: off") if not left else tr("slice: {left} left").format(left=left))
            return

        if name in ("show", "hide", "toggle"):
            # `slice hide, 1` -- hiding keeps the plane, its id and its offset,
            # so turning it back on returns the same cut rather than a new one.
            try:
                index = int(rest) if rest else 0
                on = viewer.enable_section(
                    index, None if name == "toggle" else name == "show")
            except (ValueError, IndexError, AttributeError) as exc:
                self._emit_error(tr("slice: {exc}").format(exc=exc))
                return
            self._emit_message(tr("slice: plane {index} {value}").format(index=index, value='shown' if on else 'hidden'))
            return

        if name == "list":
            planes = viewer.section_planes
            if not planes:
                self._emit_message(tr("slice: none"))
                return
            for index, plane in enumerate(planes):
                nx, ny, nz, d = plane.vector
                self._emit_message(
                    tr("  [{index}] normal ({nx:+.2f} {ny:+.2f} {nz:+.2f}) offset {value:.1f}{value2}").format(index=index, nx=nx, ny=ny, nz=nz, value=-d, value2='' if plane.enabled else '   (hidden)')
                )
            return

        adding = name == "add"
        if adding:
            # `slice add, z, 200` -- the axis lands in `where` and the position
            # in the third slot, because the command parser splits on commas.
            name, rest = rest.lower(), str(position).strip()
            if not name:
                self._emit_error(tr("Usage: slice add, x|y|z|-x|-y|-z|view[, position]"))
                return

        normal = self._slice_normal(name, viewer)
        if normal is None:
            self._emit_error(
                tr("Usage: slice x|y|z|-x|-y|-z|view[, position] | add | list | off")
            )
            return
        if rest:
            try:
                position = float(rest)
            except ValueError:
                self._emit_error(tr("slice: '{rest}' is not a position").format(rest=rest))
                return
        else:
            position = float(np.dot(normal, self._section_centre(viewer)))

        # Keep the half-space `n . x >= position`, i.e. d = -position.
        from ...core.camera.section import SectionPlane  # noqa: PLC0415

        plane = SectionPlane(normal=tuple(normal), offset=-position, object=target_id)
        try:
            index = viewer.add_section(plane) if adding else (
                viewer.set_section(plane) and 0)
        except ValueError as exc:
            self._emit_error(tr("slice: {exc}").format(exc=exc))
            return
        self._emit_message(
            tr("slice[{value}]: {name} at {position:.1f}").format(value=index if adding else 0, name=name, position=position)
        )

    def _slice_normal(self, name: str, viewer):
        """A world normal for an axis name, or for ``view`` the camera's own.

        ``view`` is the one you want to look *inside*: it cuts the half nearest
        the camera away, so the cut face is square to you. An axis plane is
        what you want once you are looking at the right thing and want the cut
        to stay put while you orbit.
        """
        if name in self._SLICE_AXES:
            return np.asarray(self._SLICE_AXES[name], dtype=float)
        if name != "view":
            return None
        try:
            state = viewer.get_view_state()
            rotation = np.asarray(state[:9], dtype=float).reshape(3, 3)
        except Exception:  # noqa: BLE001 - no camera to ask
            return None
        # Row-major PyMOL rotation: world -> camera. The camera looks down -z,
        # so the world direction it faces is the third row negated, and keeping
        # `n . x + d >= 0` with that normal keeps the *far* half.
        return rotation[2] * -1.0

    @staticmethod
    def _section_centre(viewer):
        """Where a cut goes when the user did not say: the middle of the scene."""
        container = getattr(viewer, "container", None)
        if container is not None:
            return np.asarray(container.center, dtype=float)
        state = viewer.active_state()
        coords = getattr(state, "all_atom_coords", None) if state else None
        if coords is not None and len(coords):
            return np.asarray(coords, dtype=float).mean(axis=0)
        return np.zeros(3)

    @command("rotate")
    def rotate(self, axis: str, angle: float, selection: Selection = "") -> None:
        """Rotate object coordinates (PyMOL ``rotate axis, angle [, selection]``)."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        axis_map = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
        ax = axis_map.get(str(axis).lower())
        if ax is None:
            self._emit_error(tr("rotate axis must be x, y or z"))
            return
        a = np.radians(float(angle))
        kx, ky, kz = ax
        k = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
        rot = np.eye(3) + np.sin(a) * k + (1.0 - np.cos(a)) * (k @ k)
        object_id = self._resolve_object_id(viewer, str(selection) or None)
        restore = self._hold_protected_atoms(viewer, object_id)
        try:
            viewer.apply_transform_to_object(rot, np.zeros(3), object_id=object_id)
        except Exception as exc:
            self._emit_error(tr("rotate failed: {exc}").format(exc=exc))
            return
        if restore is not None:
            self._emit_message(tr("rotate: {restore} protected atoms held").format(restore=restore()))

    @command("translate")
    def translate(self, vector: str, selection: Selection = "") -> None:
        """Translate object coordinates (PyMOL ``translate [x,y,z] [, selection]``)."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            vec = self._parse_vector(str(vector))
        except ValueError as exc:
            self._emit_error(tr("translate: {exc}").format(exc=exc))
            return
        if vec is None:
            self._emit_error(tr("Usage: translate [x, y, z] [, selection]"))
            return
        # PyMOL's `translate` is in Angstrom, but apply_transform_to_object
        # works on the scene-unit arrays the renderer holds. Without this the
        # molecule moves by `vector / scale` -- `translate [100,0,0]` shifted it
        # 10 A, which only shows up once the result is written to a file.
        vec = vec * viewer.scale_factor
        object_id = self._resolve_object_id(viewer, str(selection) or None)
        restore = self._hold_protected_atoms(viewer, object_id)
        try:
            viewer.apply_transform_to_object(np.eye(3), vec, object_id=object_id)
        except Exception as exc:
            self._emit_error(tr("translate failed: {exc}").format(exc=exc))
            return
        if restore is not None:
            self._emit_message(tr("translate: {restore} protected atoms held").format(restore=restore()))

    def _hold_protected_atoms(self, viewer, object_id):
        """Return a restore callable that puts protected atoms back after a transform.

        ``apply_transform_to_object`` moves every array at once, which is right
        for an unprotected object and wrong the moment `protect` has been used.
        Rather than teach the transform about protection -- it would have to know
        which arrays are atom-indexed and which are derived -- the atoms are
        snapshotted here and written back afterwards, and the derived arrays are
        rebuilt from them. That keeps the knowledge of what is derived in the one
        place that already has it.

        Returns None when nothing is protected, so the common path is untouched.
        """
        entry = viewer.objects.get(object_id)
        state = getattr(entry, "state", None)
        mask = getattr(state, "protected_mask", None)
        atoms = getattr(state, "atoms", None)
        if mask is None or atoms is None:
            return None
        mask = np.asarray(mask, dtype=bool)
        if mask.shape[0] != len(atoms) or not mask.any():
            return None
        held = np.asarray(atoms["xyz"], dtype=float)[mask].copy()

        def restore():
            current = state.atoms
            if current is None or len(current) != mask.shape[0]:
                return 0
            xyz = np.asarray(current["xyz"], dtype=float)
            xyz[mask] = held
            current["xyz"] = xyz
            self._rebuild_after_coordinate_change(viewer, object_id)
            return int(mask.sum())

        return restore


    @command("cartoon")
    def cartoon(self, type: str, selection: Selection = "") -> None:
        """Set cartoon display type similar to PyMOL ``cartoon``."""
        type = str(type).strip().lower()
        from ...core.settings.config import _DISPLAY_CONFIG
        from ...core.settings.registry import note_settings_change
        cfg = _DISPLAY_CONFIG.setdefault("cartoon", {})
        note_settings_change()
        if type in ("automatic", "auto", "default", "oval", "rect", "rectangle", "arrow", "loop"):
            cfg["style"] = "ribbon"
        elif type in ("tube", "trace"):
            cfg["style"] = "tube"
        elif type == "putty":
            # A tube whose thickness carries the b-factor -- or whatever was
            # written into it, which is usually the point: an accessibility from
            # `get_area`, a fitted lifetime, a per-residue efficiency.
            cfg["style"] = "putty"
        else:
            self._emit_error(tr("Unsupported cartoon type: {type}").format(type=type))
            return
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            viewer.set_cartoon_visible(True)
            viewer.update_view()
        except Exception:
            pass
        self._emit_message(tr("Cartoon type set to {type}").format(type=type))

    @command("dss")
    def dss(self) -> None:
        """Recompute the secondary structure from the coordinates (PyMOL ``dss``).

        Loading a PDB file adopts its deposited ``HELIX``/``SHEET`` records; this
        throws those away and derives H/E/C from the backbone geometry instead,
        which is what you want when the records are missing, stale, or describe a
        conformation the model has since left.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        assign = getattr(viewer, "recompute_secondary_structure", None)
        if not callable(assign):
            self._emit_error(tr("This viewer cannot recompute secondary structure"))
            return
        try:
            n_assigned = int(assign())
        except Exception as exc:
            self._emit_error(tr("dss failed: {exc}").format(exc=exc))
            return

        if not n_assigned:
            self._emit_error(tr("dss: no backbone to assign from"))
            return
        try:
            viewer.update_view()
        except Exception:
            pass
        self._emit_message(tr("dss: assigned secondary structure for {n_assigned} residues").format(n_assigned=n_assigned))

    @command("get_view")
    def get_view(self) -> "ViewTuple | None":
        """The 18-number view (PyMOL ``get_view``).

        A tuple, as PyMOL's API returns -- ``v = cmd.get_view(); v[11]`` is the
        camera distance -- that prints as the ``set_view (...)`` line to paste
        back, which is what PyMOL shows at the prompt.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return None
        try:
            return ViewTuple(float(v) for v in viewer.get_view_state())
        except Exception as exc:
            self._emit_error(tr("Failed to get view: {exc}").format(exc=exc))
            return None

    @command("view")
    def view(self, key: str = "", action: str = "recall", animate: float = -1) -> None:
        """Store, recall or clear a named view (PyMOL ``view key [, action]``).

        ``action`` is ``store``, ``recall`` or ``clear``; ``key`` ``*`` lists
        the stored names, and ``view *, clear`` forgets them all. A view is the
        camera only -- ``scene`` is the command that also keeps colours and
        representations.
        """
        views = self.__dict__.setdefault("_named_views", {})
        key, action = str(key).strip(), str(action).strip().lower()
        if not key:
            raise CommandError(tr("usage: view key [, store|recall|clear]"))
        if key == "*":
            if action == "clear":
                views.clear()
            else:
                self._emit_message(tr("views: ") + (", ".join(sorted(views)) or "(none)"))
            return
        if action == "store":
            state = self.get_view()
            if state is not None:
                views[key] = tuple(state)
                self._emit_message(tr("view: {key} stored").format(key=key))
        elif action == "clear":
            views.pop(key, None)
        elif action == "recall":
            if key not in views:
                raise CommandError(tr("view '{key}' is not defined").format(key=key))
            self.set_view(views[key])
        else:
            raise CommandError(tr("unknown action '{action}'; use store, recall or clear").format(action=action))

    @command("set_view")
    def set_view(self, view: str = "") -> None:
        """Restore an 18-float view tuple (PyMOL ``set_view (...)``).

        Accepts the parenthesised string form from the command line, or a
        list/tuple of 18 numbers from the Python API.
        """
        if isinstance(view, (list, tuple)):
            view = ", ".join(str(v) for v in view)
        joined = str(view).strip()
        if not joined:
            self._emit_error(tr("Usage: set_view (<18 floats>)"))
            return
        text = joined.replace("set_view", " ").replace("(", " ").replace(")", " ")
        text = text.replace("\\", " ").replace(",", " ")
        try:
            vals = [float(tok) for tok in text.split()]
        except Exception:
            self._emit_error(tr("set_view requires 18 numeric values"))
            return
        if len(vals) != 18:
            self._emit_error(tr("set_view requires 18 numeric values"))
            return
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            viewer.set_view_state(vals)
        except Exception as exc:
            self._emit_error(tr("Failed to set view: {exc}").format(exc=exc))

    # ------------------------------------------------------------------ #
    # Color handling
    # ------------------------------------------------------------------ #
    def _update_sequence_view_safe(self, window) -> None:
        try:
            if window is not None:
                window.update_sequence_view()
        except Exception:
            pass

    @command("color")
    def color(self, color: str = "", selection: Selection = "") -> None:
        """Set a color mode or per-selection color (PyMOL ``color``)."""
        spec = str(color).strip()
        selection = str(selection).strip()
        if not spec:
            self._emit_error(
                tr("Usage: color <single|by_residue|by_ss|by_sequence>[, selection] "
                "or color <color>, selection")
            )
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        # ChimeraX's `color atomic` (alias `byhetero`): heteroatoms by
        # element, carbons keep their colour -- per atom, over the selection,
        # which is what `util.cnc` already does. `byelement`
        # (carbons too) stays the by-element mode below.
        if spec.lower() in ("radial", "cylindrical", "height"):
            # ChimeraX's surface colouring by geometry.
            self.invoke("surface_color", spec.lower(), selection or "all")
            return
        if spec.lower() in ("atomic", "byhetero", "by_hetero", "het"):
            self.invoke("util.cnc", selection or "all")
            self._update_sequence_view_safe(window)
            return

        # With a selection: either mode+selection or color+selection.
        if selection:
            try:
                mode = self._normalize_color_mode(spec.lower())
            except ValueError:
                mode = None
            if mode is not None:
                try:
                    self._apply_color_mode(viewer, mode, selection=selection)
                except ValueError as exc:
                    self._emit_error(str(exc))
                else:
                    self._update_sequence_view_safe(window)
                return

            rgba = None
            sele_expr = None
            try:
                rgba = self._parse_color_spec(spec)
                sele_expr = selection
            except ValueError:
                # Fallback for the user's original order: color selection, color
                try:
                    rgba = self._parse_color_spec(selection)
                    sele_expr = spec
                except ValueError:
                    self._emit_error(
                        tr("Usage: color <single|by_residue|by_ss|by_sequence>[, selection] "
                        "or color <color>, selection")
                    )
                    return
            try:
                self._apply_color_to_selection(viewer, sele_expr, rgba)
            except ValueError as exc:
                self._emit_error(str(exc))
            else:
                self._update_sequence_view_safe(window)
            return

        # No selection: mode toggle or uniform color on the active object.
        raw = spec.lower()
        try:
            mode = self._normalize_color_mode(raw)
        except ValueError:
            try:
                self._parse_color_spec(raw)
            except ValueError:
                self._emit_error(
                    tr("Unrecognized color '{raw}'. Use a color name, #hex, or one of: single, by_residue, by_ss, by_sequence, by_element, by_chain, spectrum.").format(raw=raw)
                )
                return
            self.invoke("color", raw, "all")  # uniform colour to every object
            return

        try:
            self._apply_color_mode(viewer, mode, selection=None)
        except ValueError as exc:
            self._emit_error(str(exc))
        else:
            self._update_sequence_view_safe(window)

    @command("spectrum")
    def spectrum(
        self,
        expression: str = "count",
        palette: str = "rainbow",
        selection: Selection = "",
        minimum: str = "",
        maximum: str = "",
    ) -> None:
        """Colour atoms by a property (PyMOL ``spectrum``).

        ``spectrum b, blue_white_red, polymer`` ramps b-factor across the palette
        over the selection only. The range is taken from the data unless given.

        Parameters
        ----------
        expression : str, optional
            Per-atom property: ``count`` (position in the selection), ``b``,
            ``q``, ``resi``, ``index``, ``pc``/``partial_charge``,
            ``fc``/``formal_charge``, or any other name ``iterate`` understands.
            Non-numeric values are enumerated, so ``spectrum resn`` works.
        palette : str, optional
            A named palette, or colour names joined by underscores such as
            ``blue_white_red``.
        selection : str, optional
            Atoms to colour; the rest keep their colours.
        minimum, maximum : str, optional
            Range ends. Taken from the data when omitted.
        """
        from ...analysis.labels import atom_namespace
        from ...analysis.spectrum import EXPRESSION_ALIASES, palette_colors, spectrum_colors

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        selection = str(selection).strip() or "all"
        try:
            hits = self._resolve_selection_to_atom_masks(viewer, selection)
        except Exception as exc:
            self._emit_error(tr("spectrum: {exc}").format(exc=exc))
            return

        # One ramp over the whole selection, however many objects it spans --
        # PyMOL takes the range from the selection, so colouring a group by
        # b-factor must not restart the palette at each member. The per-object
        # index arrays are kept so the colours can be handed back in pieces.
        parts: list[tuple[str, np.ndarray, np.ndarray]] = []
        no_atoms = False
        for object_id, _name, mask in hits:
            entry = viewer.objects.get(object_id)
            atoms = getattr(getattr(entry, "state", None), "atoms", None)
            if atoms is None:
                no_atoms = True
                continue
            chosen = np.nonzero(np.asarray(mask, dtype=bool))[0]
            if chosen.size:
                parts.append((object_id, atoms, chosen))

        if not parts:
            if no_atoms:
                self._emit_error(tr("spectrum: that object has no atoms to colour"))
            else:
                self._emit_error(tr("spectrum: '{selection}' matched no atoms").format(selection=selection))
            return

        n_total = int(sum(c.size for _o, _a, c in parts))

        try:
            names = palette_colors(palette)
            colors = np.array([self._parse_color_spec(n) for n in names], dtype=float)
        except (ValueError, KeyError) as exc:
            self._emit_error(tr("spectrum: {exc}").format(exc=exc))
            return

        prop = EXPRESSION_ALIASES.get(str(expression).strip().lower(),
                                      str(expression).strip().lower())
        if prop in ("", "count"):
            values = list(range(n_total))
        elif prop in ("molecule", "chain_node", "state", "copy"):
            # Levels of the structure's own hierarchy rather than fields of the
            # atom array. `molecule` is the useful one: every copy of a
            # nucleoporin shares a colour, so an assembly's symmetry shows as a
            # repeating pattern instead of a mosaic of unrelated hues.
            level = {"molecule": "MOLECULE", "chain_node": "CHAIN",
                     "state": "STATE", "copy": "CHAIN"}[prop]
            values = []
            for object_id, _atoms, chosen in parts:
                labels = viewer.hierarchy_labels(level, object_id=object_id)
                if labels is None:
                    self._emit_error(
                        tr("spectrum: this object has no {prop} hierarchy to colour by").format(prop=prop)
                    )
                    return
                values.extend(labels[int(i)] for i in chosen)
        else:
            try:
                values = [
                    atom_namespace(atoms, int(i), None)[prop]
                    for _object_id, atoms, chosen in parts
                    for i in chosen
                ]
            except KeyError:
                self._emit_error(
                    tr("spectrum: '{expression}' is not a per-atom property").format(expression=expression)
                )
                return

        try:
            ramped, lo, hi = spectrum_colors(
                values,
                colors,
                float(minimum) if str(minimum).strip() else None,
                float(maximum) if str(maximum).strip() else None,
            )
        except ValueError as exc:
            self._emit_error(tr("spectrum: {exc}").format(exc=exc))
            return

        offset = 0
        for object_id, _atoms, chosen in parts:
            piece = ramped[offset:offset + chosen.size]
            offset += chosen.size
            if not viewer.set_atom_color_override(
                chosen, piece, object_id=object_id
            ):
                self._emit_error(
                    tr("spectrum: this object cannot carry per-atom colours")
                )
                return
        # The sequence strip draws its own copy of the colours, so it keeps
        # showing the load-time gradient unless it is told to re-read them --
        # `color` does this and `spectrum` did not, which left the 3D view and
        # the sequence disagreeing about what colour a residue is.
        self._update_sequence_view_safe(window)
        # PRD-128 WP10: what `key auto` shows -- the palette and the range.
        figure_of = getattr(viewer, "figure", None)
        if isinstance(figure_of, dict):
            figure_of["spectrum"] = {
                "colors": [[float(v) for v in c[:3]] for c in colors],
                "lo": float(lo), "hi": float(hi)}
            viewer.set_figure(figure_of)
        self._emit_message(
            tr("spectrum: {n_total} atoms by {value} over {lo:.4g} to {hi:.4g}").format(n_total=n_total, value=prop or 'count', lo=lo, hi=hi)
        )

    @command("set_color", mode="raw1")
    def set_color(self, name: str, rgb: str) -> None:
        """Define a named color (PyMOL ``set_color name, [r,g,b] | #hex``)."""
        name_part = str(name).strip()
        color_part = str(rgb).strip()
        if not name_part or not color_part:
            self._emit_error(tr("Usage: set_color <name>, <r,g,b> or <#hex>"))
            return
        try:
            rgba = self._parse_color_spec(color_part)
        except (ValueError, KeyError) as exc:
            self._emit_error(tr("Cannot parse color value: {exc}").format(exc=exc))
            return
        self._user_colors[name_part.lower()] = rgba
        self._emit_message(tr("Defined color '{name_part}' = {rgba}").format(name_part=name_part, rgba=rgba[:3]))

    @command("get_color_index")
    def get_color_index(self, name: str) -> int | None:
        """Return the internal index for a named color (always 0 for compat)."""
        name = str(name).strip().lower()
        if name in _PYMOL_COLORS or name in self._user_colors:
            # PyMOL returns -1 for unknown colors; Chimol returns 0 for known.
            self._emit_message(tr("Color index for '{name}': 0").format(name=name))
            return 0
        self._emit_error(tr("Unknown color: {name}").format(name=name))
        return None

    def _normalize_color_mode(self, raw: str) -> str:
        token = (raw or "").strip().lower()
        if token in ("single", "uniform"):
            return "single"
        if token in ("by_residue", "residue", "aa", "by_aa", "byresidue"):
            return "by_residue"
        if token in (
            "by_ss",
            "ss",
            "secondary",
            "by_secondary_structure",
        ):
            return "by_secondary_structure"
        if token in ("by_sequence", "sequence", "seq", "bysequence"):
            return "by_sequence"
        if token in ("by_element", "element", "elem", "cpk", "by_elem", "byelement"):
            return "by_element"
        if token in ("by_chain", "chain", "bychain"):
            return "by_chain"
        if token in ("spectrum", "rainbow"):
            return "spectrum"
        raise ValueError(
            "Unsupported color mode. Use one of: "
            "single, by_residue, by_ss, by_sequence, by_element, by_chain, spectrum."
        )

    def _apply_color_mode(self, viewer, mode: str, *, selection: str | None) -> None:
        # Clear any explicit overrides so the mode is visible.
        clear_overrides = getattr(viewer, "clear_color_overrides", None)

        if not selection:
            if callable(clear_overrides):
                try:
                    clear_overrides()
                except Exception:
                    pass
            viewer.set_color_mode(mode)
            self._emit_message(tr("Color mode set to {mode}").format(mode=mode))
            return

        # The colour *mode* is a property of an object, not of individual atoms,
        # so a selection here picks which objects it is set on -- and a group
        # name picks all of them.
        hits = self._resolve_selection_to_atom_masks(viewer, selection)
        if not hits:
            raise ValueError("Selection did not resolve to an object")

        activate = getattr(viewer, "activate_object", None)
        for obj_id, obj_name, _mask in hits:
            if callable(activate):
                try:
                    with activate(obj_id):
                        if callable(clear_overrides):
                            try:
                                clear_overrides()
                            except Exception:
                                pass
                        viewer.set_color_mode(mode)
                except Exception as exc:
                    raise ValueError(f"Failed to set color mode on {obj_name}: {exc}")
            else:
                try:
                    viewer.set_active_object(obj_id)
                    if callable(clear_overrides):
                        try:
                            clear_overrides()
                        except Exception:
                            pass
                    viewer.set_color_mode(mode)
                except Exception as exc:
                    raise ValueError(f"Failed to set color mode on {obj_name}: {exc}")

        names = ", ".join(name for _oid, name, _m in hits)
        self._emit_message(tr("Color mode for {names} set to {mode}").format(names=names, mode=mode))

    def _parse_color_spec(self, spec: str) -> np.ndarray:
        text = (spec or "").strip()
        if not text:
            raise ValueError("Empty color specification")

        name = text.lower()

        # Check built-in PyMOL colors
        if name in _PYMOL_COLORS:
            r, g, b = _PYMOL_COLORS[name]
            return np.array([r, g, b, 1.0], dtype=float)

        # Check user-defined colors
        if name in self._user_colors:
            return self._user_colors[name].copy()

        if name.startswith("#") and len(name) in (7, 9):
            try:
                r = int(name[1:3], 16) / 255.0
                g = int(name[3:5], 16) / 255.0
                b = int(name[5:7], 16) / 255.0
                a = (
                    int(name[7:9], 16) / 255.0
                    if len(name) == 9
                    else 1.0
                )
            except Exception:
                raise ValueError(f"Invalid hex color: {spec!r}")
            return np.array([r, g, b, a], dtype=float)

        # Fallback: try comma- or space-separated numeric triplet/quadruplet.
        # PyMOL writes the list form (`set_color mine, [0.2, 0.4, 0.9]`, which
        # this command's own help shows); the brackets are packaging.
        if text[:1] in "[(" and text[-1:] in "])":
            text = text[1:-1].strip()
        for sep in (",", " "):
            if sep in text:
                parts = [p for p in text.replace(",", " ").split() if p]
                if not parts:
                    break
                vals: list[float] = []
                for p in parts:
                    try:
                        v = float(p)
                    except Exception:
                        raise ValueError(f"Invalid color component {p!r} in {spec!r}")
                    if v > 1.0:
                        v = v / 255.0
                    vals.append(v)
                if len(vals) == 3:
                    vals.append(1.0)
                if len(vals) != 4:
                    raise ValueError(f"Color spec {spec!r} must have 3 or 4 components")
                return np.asarray(vals, dtype=float)

        raise ValueError(f"Unrecognized color specification: {spec!r}")

    def _apply_color_to_selection(
        self,
        viewer,
        sele_expr: str,
        rgba: np.ndarray,
    ) -> None:
        """Paint every object the selection reaches.

        ``color red, ligands`` names a group and must colour all of its members;
        the per-object work is in :meth:`_color_one_object`.
        """
        # An object with no atoms -- a map, an accessible volume -- cannot be
        # reached by an atom mask, but the object menu's C entries say
        # ``color red, <object>`` like they do for everything else, and the
        # answer has to be the same: recolour what the object draws, which
        # for a density is its contour levels. The resolver's own error is
        # re-raised when nothing density-side matched either: "nothing is
        # loaded" says more than "did not resolve" on an empty viewer.
        try:
            hits = self._resolve_selection_to_atom_masks(viewer, sele_expr)
        except ValueError as original:
            if self._color_density_objects(viewer, sele_expr, rgba):
                return
            raise original
        if not hits:
            # An object with no atoms resolves to *no* hits rather than
            # raising -- the empty-list spelling of the same case above.
            if self._color_density_objects(viewer, sele_expr, rgba):
                return
            raise ValueError("Selection did not resolve to an object")
        for obj_id, obj_name, atom_mask in hits:
            self._color_one_object(viewer, obj_id, obj_name, atom_mask, rgba)

    def _color_density_objects(self, viewer, sele_expr: str, rgba) -> int:
        """Recolour the contour levels of density objects a selection names.

        A map or an AV has no atoms for ``color`` to paint; its colour *is*
        the colour of its levels. Returns how many objects were recoloured,
        so the caller knows whether this handled the selection at all.
        """
        wanted = str(sele_expr).strip().lower().lstrip("@")
        painted = 0
        rgba = np.asarray(rgba, dtype=float).reshape(-1)
        if rgba.shape[0] < 4:
            rgba = np.concatenate([rgba, [1.0]])[:4]
        for obj_id, entry in list(viewer.objects.items()):
            name = str(getattr(entry, "name", "") or "").strip().lower()
            if wanted not in (name, str(obj_id).lower()):
                continue
            if getattr(entry.state, "volume", None) is None:
                continue
            state = entry.state
            levels = list(getattr(state, "volume_levels", None) or [])
            if not levels:
                continue
            keep_alpha = [
                float(level.get("color", (1, 1, 1, 1))[3])
                if isinstance(level.get("color"), (tuple, list))
                and len(level.get("color", ())) > 3
                else 0.35
                for level in levels
            ]
            state.volume_levels = [
                dict(level, color=tuple(rgba[:3]) + (alpha,))
                for level, alpha in zip(levels, keep_alpha)
            ]
            state.av_color = tuple(rgba[:3]) + (float(rgba[3]),)
            painted += 1
        if painted:
            viewer.update_view()
        return painted

    def _color_one_object(
        self,
        viewer,
        obj_id: str,
        obj_name: str,
        atom_mask: np.ndarray,
        rgba: np.ndarray,
    ) -> None:
        """Write one object's per-atom and per-residue colour overrides."""
        try:
            entry = viewer.objects.get(obj_id)
        except Exception:
            entry = None
        if entry is None:
            raise ValueError(f"Unknown object in selection: {obj_name}")

        state = getattr(entry, "state", None)
        if state is None:
            raise ValueError(f"Object {obj_name} has no state")

        all_atom_res_ids = getattr(state, "all_atom_res_ids", None)
        residue_ids = getattr(state, "residue_ids", None)
        all_atom_coords = getattr(state, "all_atom_coords", None)

        # Only the coordinates are needed to colour *atoms*. Requiring a residue
        # table as well meant no object made by `create` could be coloured at
        # all -- a ligand copied out of a structure has no CA trace, so
        # `residue_ids` is None -- and the refusal blamed missing coordinates
        # that were in fact right there. The per-residue override below is the
        # optional half and is skipped when there is no residue table.
        if all_atom_coords is None:
            raise ValueError(
                f"Object {obj_name} does not expose atom-level coordinates for coloring"
            )

        try:
            n_atoms = int(np.asarray(all_atom_coords).shape[0])
            atom_mask = np.asarray(atom_mask, dtype=bool)
            if atom_mask.shape[0] != n_atoms:
                 # This shouldn't happen if Evaluator is correct
                 raise ValueError("Internal error: atom mask size mismatch")
        except Exception as exc:
            raise ValueError(f"Invalid atom data for coloring: {exc}")

        # Build/extend per-atom override array with NaN -> no override.
        try:
            cur_atom = np.asarray(state.colors_per_atom_override, dtype=float)
        except Exception:
            cur_atom = None
        if cur_atom is None or cur_atom.ndim != 2 or cur_atom.shape[0] != n_atoms:
            cur_atom = np.full((n_atoms, 4), np.nan, dtype=float)
        else:
            # A **copy**, then the assignment below. State is replaced rather
            # than edited in place, because that is what makes "has this object
            # changed?" answerable without comparing megabytes: the scene cache
            # reads the identity of what a builder was given (see
            # `object_state.build_fingerprint`), and an array edited in place
            # and put back is the same object -- a colour change that the
            # picture never showed.
            cur_atom = cur_atom.copy()

        rgba4 = np.asarray(rgba, dtype=float).reshape(4)

        # Apply to atoms
        cur_atom[atom_mask, :] = rgba4
        state.colors_per_atom_override = cur_atom

        # Update per-residue override for residues where atoms were colored.
        # This keeps the cartoon view mostly consistent with the atom view.
        if all_atom_res_ids is None or residue_ids is None:
            try:
                viewer.update_view()
            except Exception:
                pass
            return

        try:
            n_res = int(residue_ids.shape[0])
            cur_res = np.asarray(state.colors_per_residue_override, dtype=float)
        except Exception:
            cur_res = None
        if cur_res is None or cur_res.ndim != 2 or cur_res.shape[0] != n_res:
            cur_res = np.full((n_res, 4), np.nan, dtype=float)
        else:
            cur_res = cur_res.copy()          # replaced, not edited: see above

        # Find which residue IDs have at least one colored atom
        res_ids_arr = np.asarray(residue_ids)
        atom_res_ids_arr = np.asarray(all_atom_res_ids)
        affected_rid = np.unique(atom_res_ids_arr[atom_mask])

        # Map affected global residue IDs to indices
        affected_res_mask = np.isin(res_ids_arr, affected_rid)
        cur_res[affected_res_mask, :] = rgba4
        state.colors_per_residue_override = cur_res

        try:
            viewer.update_view()
        except Exception:
            pass


