"""The ``set`` / ``get`` / ``unset`` / ``toggle`` commands.

These resolve names through :mod:`chimol.core.settings.registry`, which owns the mapping from
PyMOL's flat setting namespace onto chimol's nested display config. The commands
themselves only parse, apply, and push the change to the live viewer.
"""

from __future__ import annotations

import pathlib

import numpy as np

from typing import Any

from chimol.i18n import tr

from ...core.settings import registry as _settings
from ...core.settings.registry import (
    SettingSpec,
    SettingValueError,
    UnknownSettingError,
)
from ..base import BaseCmd
from ..registry import command


class SettingsMixin(BaseCmd):
    """PyMOL-compatible access to the display settings."""

    # ------------------------------------------------------------------ #
    # Commands
    # ------------------------------------------------------------------ #
    @command("set")
    def set(self, name: str = "", value: str = "") -> None:
        """Set a display setting (PyMOL ``set <name>, <value>``).

        Accepts any registered PyMOL setting name, an unambiguous prefix of one,
        or a dotted path into the display config such as ``metaball.alpha``.
        Boolean settings take ``on``/``off``.
        """
        name = str(name).strip().rstrip(",")
        value = str(value).strip()
        if not name:
            self._emit_error(tr("Usage: set <name>, <value>"))
            return

        # Representation toggles are commands in PyMOL (`show cartoon`), but
        # chimol has long accepted `set cartoon, on` and scripts rely on it.
        if self._apply_representation_toggle(name, value):
            return

        # The volume's slices and mode are properties of the open `.tomo.pto`,
        # not of the display config -- they are intercepts for the same
        # reason the representation toggles are: a script says `set slice_z`.
        if self._apply_volume_setting(name, value):
            return

        if not value:
            self._emit_error(tr("Usage: set <name>, <value>"))
            return

        try:
            spec, coerced = _settings.set_setting(name, value)
        except (UnknownSettingError, SettingValueError) as exc:
            self._emit_error(str(exc))
            return

        self._apply_setting(spec, coerced)
        self._emit_message(tr("{name} set to {format}").format(name=spec.name, format=_format(coerced)))

    @command("get")
    def get(self, name: str = "") -> None:
        """Print the value of a display setting (PyMOL ``get <name>``)."""
        name = str(name).strip().rstrip(",")
        if not name:
            self._emit_error(tr("Usage: get <name>"))
            return
        try:
            spec = _settings.resolve(name)
            value = _settings.get_setting(name)
        except UnknownSettingError as exc:
            self._emit_error(str(exc))
            return
        self._emit_message(f"{spec.name} = {_format(value)}")

    @command("unset")
    def unset(self, name: str = "") -> None:
        """Restore a display setting to its default (PyMOL ``unset <name>``)."""
        name = str(name).strip().rstrip(",")
        if not name:
            self._emit_error(tr("Usage: unset <name>"))
            return
        try:
            spec, value = _settings.unset_setting(name)
        except UnknownSettingError as exc:
            self._emit_error(str(exc))
            return
        self._apply_setting(spec, value)
        self._emit_message(tr("{name} reset to {format}").format(name=spec.name, format=_format(value)))

    @command("config")
    def config(self) -> None:
        """Open the settings editor **in the viewport**.

        The same as `settings_panel on`: the toolbar's *Cfg*, the menu bar's
        *Edit All...* and a typed `config` all open the same panel.
        """
        self.settings_panel("on")

    @command("settings_panel")
    def settings_panel(self, action: str = "toggle") -> None:
        """Show, hide or toggle the settings editor **inside the viewport**.

        Every entry of the display configuration, grouped by section, edited
        with the same controls the rest of the chrome is drawn from, in the view
        it changes, which is where the effect of a change is.

        Parameters
        ----------
        action : str, optional
            ``toggle`` (the default), ``on``/``show``, or ``off``/``hide``.
        """

        self.panels.toggle(self, "settings", action)

    @command("fov", aliases=("field_of_view",))
    def fov(self, angle: str = "") -> None:
        """Read or set the vertical field of view, in degrees.

        The lens, not the zoom: the camera moves to keep the molecule the same
        size on screen, so a wider angle exaggerates perspective and a narrower
        one flattens it towards an orthographic view.

        A command as well as a setting because ``fov`` is what it is called
        everywhere else, and ``set field_of_view, 60`` is the only spelling
        that worked -- ``fov 60`` was "not implemented" and ``set fov, 60``
        "unknown setting", which between them read as the feature being
        missing.

        Parameters
        ----------
        angle : str, optional
            Degrees. Omitted, the current value is reported.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        text = str(angle).strip()
        if not text:
            self._emit_message(
                tr("field_of_view = {get_setting:g} deg").format(get_setting=_settings.get_setting('field_of_view'))
            )
            return
        try:
            value = float(text)
        except ValueError:
            self._emit_error(tr("fov: '{angle}' is not an angle in degrees").format(angle=angle))
            return
        if not 1.0 <= value <= 175.0:
            self._emit_error(
                tr("fov: {value:g} is outside 1-175 degrees; a lens outside that shows nothing").format(value=value)
            )
            return
        self.do(f"set field_of_view, {value:g}")

    @command("form")
    def form(self, path: str = "", title: str = "") -> None:
        """Open a ChiSurf ``view.json`` as a painted form in the viewport.

        ChiSurf tools declare their interface as data -- nested sections, each
        naming the model attribute it edits, its label, its range and its
        one-line description. The same file is read here and drawn with the
        chrome's own controls, on the desktop and in the browser.

        The model is the viewer, so a spec written against it edits the scene
        live. Anything the spec asks for that a painted panel cannot draw -- a
        plot, a parameter table, an attribute the model does not have -- is
        **reported** rather than dropped in silence.

        Parameters
        ----------
        path : str
            The ``*.view.json`` to read.
        title : str, optional
            Window title; the spec's own, or the model's class, by default.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        gui = viewer.gui
        if gui is None:
            self._emit_error(tr("form: this renderer draws no chrome"))
            return
        if not str(path).strip():
            self._emit_error(tr("Usage: form <file.view.json> [, title]"))
            return

        from ...ui.panels.form import FormWindow, model_for
        from emtk.widgets.view_spec import load_view_spec

        redraw = lambda _key, _value: viewer.update_view()  # noqa: E731
        try:
            spec = load_view_spec(self._unquote_name(path))
            panel = FormWindow(
                spec, model_for(spec, viewer, redraw),
                title=self._unquote_name(title),
                key=f"form:{pathlib.Path(str(path)).stem}",
                on_change=redraw,
            )
        except (FileNotFoundError, ValueError) as exc:
            self._emit_error(tr("form: {exc}").format(exc=exc))
            return

        panel.attach(gui)
        # Kept on the chrome so it outlives this call: the window holds bound
        # methods and nothing else keeps the panel alive.
        gui.panels[panel.key] = panel

        existing = gui.window(panel.key)
        if existing is None:
            existing = gui.add_window(panel.window())
        existing.visible = True
        gui.raise_window(panel.key)
        gui.layout(gui._width, gui._height)
        viewer.update_view()

        rows = len(panel.model.settings)
        message = tr("form: {title} -- {count} control(s)").format(title=tr(panel.title), count=rows)
        if panel.missing:
            message += tr("; {count} section(s) not drawn: {sections}").format(
                count=len(panel.missing), sections="; ".join(panel.missing[:3]))
        self._emit_message(message)

    @command("debug_mode", aliases=("debug",))
    def debug_mode(self, state: str = "") -> None:
        """Show or hide the developer instruments (``debug [on|off]``).

        The instruments are the frame-rate readout and the chrome-size slider,
        bottom-right. They are hidden by default: a permanent number and a
        permanent slider in the corner of a figure are chrome that earns its
        space only while somebody is measuring.

        With no argument this **toggles**, which is what a menu entry needs.

        Parameters
        ----------
        state : str, optional
            ``on``/``1``/``true`` or ``off``/``0``/``false``. Empty toggles.
        """
        from ...core.settings.config import _DISPLAY_CONFIG, save_user_display_config  # noqa: PLC0415
        from ...core.settings.registry import note_settings_change  # noqa: PLC0415

        layout = _DISPLAY_CONFIG.setdefault("layout", {})
        note_settings_change()
        current = bool(layout.get("debug", False))
        text = str(state or "").strip().lower()
        if not text:
            wanted = not current
        elif text in ("on", "1", "true", "yes"):
            wanted = True
        elif text in ("off", "0", "false", "no"):
            wanted = False
        else:
            self._emit_error(tr("Usage: debug [on|off]"))
            return

        layout["debug"] = wanted
        # Persisted, like every other setting: a mode that has to be switched
        # on again every launch is one nobody leaves on while working.
        try:
            save_user_display_config()
        except Exception:  # noqa: BLE001 - an unwritable settings dir
            pass
        _window, viewer = self._require_window_and_viewer()
        if viewer is not None:
            try:
                viewer.update_view()
            except Exception:  # noqa: BLE001
                pass
        self._emit_message(
            tr("debug: developer instruments on (frame rate, chrome-size slider)")
            if wanted else tr("debug: developer instruments off")
        )

    @command("window_reset", aliases=("reset_windows",))
    def window_reset(self) -> None:
        """Put every in-viewport window back to its default place and size.

        And forget the saved layout, so the next run starts from the defaults
        too -- restoring only this session would let a bad layout return on the
        next start, which is the case this exists for.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        gui = viewer.gui
        if gui is None:
            self._emit_error(tr("window_reset: this renderer draws no chrome"))
            return
        count = gui.reset_windows()
        viewer.update_view()
        self._emit_message(
            tr("window_reset: {count} window(s) restored, saved layout cleared").format(count=count)
        )

    @command("toggle", pymol=False)
    def toggle(self, name: str = "") -> None:
        """Flip a boolean display setting (PyMOL ``toggle <name>``)."""
        name = str(name).strip().rstrip(",")
        if not name:
            self._emit_error(tr("Usage: toggle <name>"))
            return
        try:
            spec, value = _settings.toggle_setting(name)
        except (UnknownSettingError, SettingValueError) as exc:
            self._emit_error(str(exc))
            return
        self._apply_setting(spec, value)
        self._emit_message(tr("{name} set to {format}").format(name=spec.name, format=_format(value)))

    @command("help_setting", aliases=("help_settings",))
    def help_setting(self, name: str = "") -> str:
        """Describe a setting, or list every setting when given no name.

        Into the **info panel**, for the same reason `help` goes there: there
        are 85 settings and the prompt's feedback line shows one at a time, so
        the answer scrolled straight past. The text is still returned, so a
        script or the console sees it too.
        """
        name = str(name).strip().rstrip(",")
        if not name:
            names = _settings.setting_names()
            text = tr("Settings ({count}):").format(count=len(names)) + "\n\n" + "\n".join(
                "  " + line for line in self._columns(names)
            )
        else:
            try:
                spec = _settings.resolve(name)
            except UnknownSettingError as exc:
                text = str(exc)
            else:
                text = (
                    tr("{name} ({kind}, default {default})").format(
                        name=spec.name, kind=spec.kind, default=_format(spec.default)) + "\n"
                    f"  {tr(spec.doc)}\n"
                    "  " + tr("stored at {path}").format(path=".".join(spec.path))
                )
        self._show_in_info_panel(text)
        return text

    # ------------------------------------------------------------------ #
    # Applying a change to the live viewer
    # ------------------------------------------------------------------ #
    def _apply_setting(self, spec: SettingSpec, value: Any) -> None:
        """Push a changed setting to the attached viewer, and remember it.

        Autosaved: a setting the user changed is a preference, and one that is
        forgotten when the window closes is not a preference at all. The write
        is best-effort -- a read-only home stops settings persisting rather
        than stopping the session.

        Only a `set` the user issued is saved -- one at the top of the command
        stack (:func:`~chimol.commands.base.command_depth`). A demo, a preset,
        a script or a plugin command that sets something is choosing a look
        for this session: saving it made one run of the NPC demo shrink every
        later session's spheres to a quarter (`sphere_scale, 0.25`).
        """
        from ...core.settings.config import save_user_display_config  # noqa: PLC0415
        from ..base import command_depth  # noqa: PLC0415

        if command_depth() <= 1:
            try:
                save_user_display_config()
            except Exception:  # noqa: BLE001 - never fail a `set` over a file
                pass

        viewer = getattr(self.window, "viewer", None)
        if viewer is None:
            return

        # One push path, shared with `bg_color` and with `reinitialize`. It
        # lived here, which made it reachable from `set` alone -- so every other
        # route either wrote the renderer and left the config disagreeing, or
        # wrote the config and left the screen unchanged.
        from ..apply import apply_config_path  # noqa: PLC0415

        apply_config_path(viewer, spec.path, spec.to_config(value))

    def _apply_volume_setting(self, name: str, value: str) -> bool:
        """``set slice_x/y/z``, ``set volume_mode``, ``set slice_alpha``.

        Slice positions are fractions of the volume's extent (0..1), because
        a script should not have to know where in the world the tomogram was
        placed. ``volume_mode`` is the renderer's own vocabulary —
        ``slices``, ``mip``, ``composite``, ``slices+mip`` — with the
        historical spellings (``raymarch``, ``both``) mapped onto it; the old
        writer set ``raymarch``/``slice_axes`` attributes nothing reads
       . ``volume_channel``/``volume_time`` switch a v2
        container's axes (WP4/WP5).
        """
        key = name.lower()
        if key not in ("slice_x", "slice_y", "slice_z", "volume_mode",
                        "slice_alpha", "volume_channel", "volume_time",
                        "volume_crosshair", "volume_tilt", "volume_lit"):
            return False
        viewer = getattr(self.window, "viewer", None)
        view = getattr(viewer, "volume", None)
        if view is None:
            self._emit_error(tr("{key}: no volume is open (`volume <file>)").format(key=key))
            return True
        if key == "volume_lit":
            # PRD-128 WP12: gradient-lit composite rendering.
            view.lit = str(value).strip().lower() in ("on", "1", "true", "yes")
            self._emit_message(tr("volume_lit {value}").format(value="on" if view.lit else "off"))
            viewer.update_view()
            return True
        if key == "volume_crosshair":
            wanted = str(value).strip().lower()
            view.crosshair = wanted in ("on", "1", "true", "yes")
            self._emit_message(
                tr("volume_crosshair {value}").format(value='on' if view.crosshair else 'off'))
            viewer.update_view()
            return True
        if key == "volume_tilt":
            # The reslice (WP12): ``set volume_tilt, "<pitch> <yaw>"`` in
            # radians (degrees accepted with a 'd' suffix, Vaa3D-style).
            parts = str(value).replace(",", " ").split()
            def _angle(text):
                text = str(text).strip().lower()
                if text.endswith("d"):
                    return np.deg2rad(float(text[:-1]))
                return float(text)
            try:
                pitch = _angle(parts[0]) if parts else 0.0
                yaw = _angle(parts[1]) if len(parts) > 1 else 0.0
            except (TypeError, ValueError):
                self._emit_error(tr("volume_tilt: give angles, "
                                 "e.g. `set volume_tilt, 45d 0`"))
                return True
            view.reslice_pitch = float(pitch)
            view.reslice_yaw = float(yaw)
            self._emit_message(
                tr("volume_tilt -> {rad2deg:.1f}d {rad2deg2:.1f}d").format(rad2deg=np.rad2deg(pitch), rad2deg2=np.rad2deg(yaw)))
            viewer.update_view()
            return True
        if key == "volume_channel":
            if viewer.set_volume_channel(value):
                self._emit_message(
                    tr("volume_channel -> {channel} of {list}").format(channel=view.channel, list=list(view.index.channels)))
            else:
                self._emit_error(tr("no such channel: {value}").format(value=value))
            viewer.update_view()
            return True
        if key == "volume_time":
            if viewer.set_volume_time(value):
                self._emit_message(tr("volume_time -> {time}").format(time=view.time))
            else:
                self._emit_error(tr("bad timepoint: {value}").format(value=value))
            viewer.update_view()
            return True
        if key == "volume_mode":
            wanted = str(value).strip().lower()
            mapping = {"slices": "slices", "slice": "slices",
                       "mip": "mip", "raymarch": "mip",
                       "composite": "composite",
                       "slices+mip": "slices+mip", "both": "slices+mip"}
            view.render_mode = mapping.get(wanted, "slices")
            self._emit_message(tr("volume_mode set to {render_mode}").format(render_mode=view.render_mode))
        elif key == "slice_alpha":
            view.slice_alpha = max(min(float(value), 1.0), 0.0)
            self._emit_message(tr("slice_alpha set to {slice_alpha:.2f}").format(slice_alpha=view.slice_alpha))
        else:
            axis = "xyz".index(key[-1])
            fraction = max(min(float(value), 1.0), 0.0)
            lo, hi = view.index.meta["world_bounds"]
            positions = np.asarray(
                view.slice_positions if view.slice_positions is not None
                else view.center, dtype=float).copy()
            positions[axis] = float(lo[axis]) + fraction * float(
                hi[axis] - lo[axis])
            view.slice_positions = positions
            self._emit_message(tr("{key} set to {fraction:.2f}").format(key=key, fraction=fraction))
        viewer.update_view()
        return True

    def _apply_representation_toggle(self, name: str, value: str) -> bool:
        """Handle the legacy ``set <representation>, on|off`` spelling.

        Returns ``True`` when ``name`` was a representation and the toggle was
        applied (or rejected), so the caller stops.
        """
        key = name.lower()
        if key in ("bg_color", "bg_colour"):
            self.invoke("bg_color", value)
            return True
        if key in ("color_mode",):
            self.invoke("color", value)
            return True
        if key not in (
            "cartoon", "trace", "ca_trace", "atoms",
            "sticks", "surface", "dots", "plane", "grid",
        ):
            return False

        try:
            visible = _settings.coerce(value, "bool")
        except SettingValueError:
            self._emit_error(tr("Value for set {key} must be one of: on, off, true, false, 1, 0").format(key=key))
            return True
        (self.show if visible else self.hide)(key)
        return True


def _format(value: Any) -> str:
    """Render a setting value the way PyMOL echoes it."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format(v) for v in value) + "]"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


__all__ = ["SettingsMixin"]
