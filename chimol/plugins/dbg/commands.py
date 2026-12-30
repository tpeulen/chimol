"""``dbg``, ``nerd_mode``, ``panels_all``: the debug window and its switches."""
from __future__ import annotations

from chimol.i18n import tr

from ...ui.panels import PanelContext
from ...commands.registry import CommandGroup, command


def make_dbg_panel(ctx: PanelContext):
    """The window, reading the stats of whatever is drawing *now*.

    A callable, not the object: the panel used to be handed
    ``viewer.renderer._gpu.stats`` once, at the moment it was opened. A
    renderer built later (the first surface configure), replaced later (a
    resize, a lost device), or not the one drawing at all (in the browser the
    viewer's renderer rasterises nothing -- the page owns the real one) left
    the window holding a dead object and reporting zeros for ever.
    """
    from .window import DbgWindow  # noqa: PLC0415

    viewer = ctx.viewer

    def stats():
        renderer = getattr(viewer, "renderer", None)
        reader = getattr(renderer, "frame_stats", None)
        return reader() if callable(reader) else None

    def container():
        return getattr(viewer, "container", None)

    return DbgWindow(ctx.cmd.do, stats, container)


class DbgCommands(CommandGroup):
    """The dbg window, and the nerd-mode switch it carries."""

    @command("dbg", aliases=("dbg_panel", "debug_window"))
    def dbg(self, action: str = "toggle") -> None:
        """Show, hide or toggle the dbg window (``dbg on``).

        What **Help → dbg** opens: five tabs -- what the last frame cost, every
        panel the viewer has, the shipped demos, the ported widgets running
        live, and the WGSL the renderer is actually using. One window rather
        than five scattered entries, and it **stays open**, because every
        action taken in it is one you want to take again.

        Parameters
        ----------
        action : str, optional
            ``toggle`` (the default), ``on``/``show``, or ``off``/``hide``.
        """
        from .window import DbgWindow  # noqa: PLC0415

        self.cmd.panels.toggle(self.cmd, DbgWindow.KEY, action)

    #: The live LOD knobs, as ``name -> (attribute, low, high)``. One table so
    #: the command, the slider and the readout cannot disagree about a range.
    LOD_KNOBS = {
        "detail": ("detail_px", 2.0, 32.0),
        "fade": ("fade_band", 1.0, 4.0),
        "bead": ("max_bead_px", 4.0, 64.0),
    }

    @command("lod", aliases=("lod_ctrl",))
    def lod(self, name: str = "", value: str = "") -> None:
        """Read or set a streaming LOD knob on the open container.

        ``lod`` alone reports every knob and what the last frame did with them.
        ``lod detail 8`` sets one. The knobs:

        * ``detail`` -- bead size in pixels at which a chunk hands over to its
          children. Small is fine detail and a slower frame.
        * ``fade`` -- width of the cross-fade, as a **multiple** of ``detail``.
          1.0 is no fade at all, which is a hard switch at every level change.
        * ``bead`` -- the ceiling on ``detail``; the traversal threshold is
          ``min(detail, bead)``.
        * ``adaptive on|off`` -- whether ``detail`` is steered by frame time.

        Parameters
        ----------
        name : str, optional
            ``detail``, ``fade``, ``bead``, ``adaptive``, or empty to report.
        value : str, optional
            The new value. Omit to report just that knob.
        """
        _window, viewer = self._require_window_and_viewer()
        container = getattr(viewer, "container", None) if viewer is not None else None
        if container is None:
            self._emit_error(tr("lod: no container is open (see `stream`)"))
            return
        if not name:
            for key, (attribute, low, high) in self.LOD_KNOBS.items():
                self._emit_message(
                    f"  {key:<7} {getattr(container, attribute):>6.2f}"
                    f"   [{low:g}..{high:g}]")
            self._emit_message(f"  {'adaptive':<7} "
                             f"{'on' if container.adaptive else 'off':>6}")
            stats = getattr(container, "stats", {}) or {}
            if stats:
                self._emit_message(
                    tr("  last frame: {get:,} atoms, {get2} chunks fading, levels {dict}").format(get=stats.get('atoms', 0), get2=stats.get('fading', 0), dict=dict(stats.get('levels', {}))))
            return
        if name == "adaptive":
            if value:
                container.adaptive = value.lower() not in ("off", "0", "false")
            self._emit_message(tr("lod adaptive {value}").format(value='on' if container.adaptive else 'off'))
            return
        if name not in self.LOD_KNOBS:
            self._emit_error(tr("lod: no such knob {name!r}; try {join} or adaptive").format(name=name, join=', '.join(self.LOD_KNOBS)))
            return
        attribute, low, high = self.LOD_KNOBS[name]
        if value:
            try:
                wanted = float(value)
            except ValueError:
                self._emit_error(tr("lod {name}: {value!r} is not a number").format(name=name, value=value))
                return
            setattr(container, attribute, min(max(wanted, low), high))
            if name == "detail":
                # Setting it by hand and then having the frame-time steering
                # move it back is not a control, it is a suggestion.
                container.adaptive = False
        self._emit_message(tr("lod {name} {getattr:.2f}").format(name=name, getattr=getattr(container, attribute)))

    @command("cel", aliases=("toon", "cell"))
    def cel(self, bands: str = "") -> None:
        """Quantise the lighting into bands (``cel 4``); ``cel off`` restores it.

        The same light rig, sampled at a few levels instead of continuously.
        It is the *lit weight* that is banded, not the final colour, so
        ambient, rim and the depth cue stay smooth and a banded molecule still
        belongs in the same scene as everything drawn beside it.

        Parameters
        ----------
        bands : str, optional
            How many bands, 2 or more. ``off`` (or ``0``) turns it off,
            ``on`` gives four, and no argument toggles between the two.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        gpu = getattr(getattr(viewer, "renderer", None), "_gpu", None) \
            or getattr(viewer, "renderer", None)
        if gpu is None or not hasattr(type(gpu), "CEL_BANDS"):
            self._emit_error(tr("cel: this renderer does not shade"))
            return
        wanted = str(bands).strip().lower()
        current = float(type(gpu).CEL_BANDS)
        if wanted in ("", "toggle"):
            level = 0.0 if current >= 2.0 else 4.0
        elif wanted in ("off", "no", "0", "hide"):
            level = 0.0
        elif wanted in ("on", "yes", "show"):
            level = 4.0
        else:
            try:
                level = float(wanted)
            except ValueError:
                self._emit_error(tr("Usage: cel [off|on|<bands>]"))
                return
            if level and level < 2.0:
                self._emit_error(tr("cel: two bands at least, or off"))
                return
        type(gpu).CEL_BANDS = level
        self._emit_message(
            tr("cel off") if level < 2.0 else tr("cel {level:.0f} bands").format(level=level))
        update = getattr(viewer, "update_view", None)
        if callable(update):
            update()

    @command("splat", aliases=("chunk_splat",))
    def splat(self, state: str = "") -> None:
        """Draw the streaming container as Gaussian splats (``splat on``).

        The reason is the level handover, not the look. Impostor spheres are
        opaque, so a chunk and the children replacing it *compete* for the
        pixel: weighting alpha washes the model out and depends on submission
        order, so it smears under rotation, and a stochastic dither keeps them
        opaque but leaves holes, because a 31 A Gaussian and the 7 A atoms it
        stands for do not cover the same pixels.

        Splats compose. They sum into an offscreen field with `one, one`
        blending, so a parent at weight *w* and its children at *1-w* add to
        one region's worth of density in any order -- which is what makes
        ``lod fade`` a dissolve rather than a switch.

        **Unfinished**: the field is resolved by the shader written for a
        molecular surface of a few thousand atoms, and at container scale its
        screen-space normals -- the gradient of an accumulated depth field --
        come out noisy and the picture dark. And the fade is *still* not right
        here: the levels compose in density but not in depth, so a handover
        blends two surfaces that sit at different distances. ``lod fade`` is
        left at 1.0.

        Parameters
        ----------
        state : str, optional
            ``toggle`` (the default), ``on``, or ``off``.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        gpu = getattr(getattr(viewer, "renderer", None), "_gpu", None) \
            or getattr(viewer, "renderer", None)
        if gpu is None or not hasattr(type(gpu), "CONTAINER_SPLAT"):
            self._emit_error(tr("splat: this renderer has no streaming path"))
            return
        wanted = str(state).strip().lower()
        if wanted in ("", "toggle"):
            on = not bool(type(gpu).CONTAINER_SPLAT)
        elif wanted in ("on", "yes", "1", "show"):
            on = True
        elif wanted in ("off", "no", "0", "hide"):
            on = False
        else:
            self._emit_error(tr("Usage: splat [on|off|toggle]"))
            return
        # On the class: the viewer may hold more than one renderer (a resize
        # builds a fresh one) and a flag set on the instance would be lost.
        type(gpu).CONTAINER_SPLAT = on
        # **The fade is not turned on with it.** Splats compose where spheres
        # compete, which was the reason for this mode -- but measured in it,
        # fading still darkens: mean luma 75 -> 70 -> 67 and pixels under 40
        # rising 2.3% -> 4.3% -> 6.1% at fade 1, 2 and 3. It is not the iso cut
        # (dropping iso from 0.5 to 0.02 recovers the coverage and leaves the
        # darkening exactly where it was). It is the *depth* field: a coarse
        # Gaussian's front surface is not at the same depth as the atoms it
        # stands for, so a weighted mean of the two lands between them and the
        # resolve's normals are taken across a surface that is not there.
        # `lod fade 2` still turns it on for anyone measuring it.
        self._emit_message(tr("splat {value}").format(value='on' if on else 'off'))
        update = getattr(viewer, "update_view", None)
        if callable(update):
            update()

    @command("nerd_mode", aliases=("nerd",))
    def nerd_mode(self, state: str = "") -> None:
        """Show or hide the frame instrumentation (``nerd on``).

        The block in the top-left of the backdrop: frame rate and where the
        frame's milliseconds went, how many draw calls and instances were
        submitted, how many quads the chrome cost, which pipelines ran, the
        ambient-occlusion strengths, and what the machine is.

        It answers one question -- *why is this frame slow* -- and it answers
        it in the place the question is asked, over the scene being driven,
        rather than in a window that would have to be dragged out of the way of
        the thing being measured.

        With no argument this **toggles**, which is what a checkbox needs.

        Parameters
        ----------
        state : str, optional
            ``on``/``1``/``true`` or ``off``/``0``/``false``. Empty toggles.

        Notes
        -----
        The counters are off until this is on, so nothing is paid for an
        instrument nobody is reading -- and the readout is re-published a few
        times a second rather than every frame, because it is drawn as chrome
        and chrome that changes every frame is rebuilt every frame. An
        instrument that costs a rebuild per frame reports the cost of switching
        it on.

        It is **session** state and is not written to disk. It was a saved
        setting once, and that is how it came to be reported as "always on,
        and on/off not working": switching it on persisted it, so it was on
        again at the next launch, and at every launch after. It belongs to the
        viewer you switched it on in -- ``reinit`` clears it, a second viewer
        does not inherit it, and closing the program forgets it.
        """
        _window, viewer = self._require_window_and_viewer()
        gui = getattr(viewer, "gui", None) if viewer is not None else None
        if gui is None:
            self._emit_error(tr("nerd mode needs a viewer"))
            return
        current = bool(getattr(gui, "nerd", False))
        text = str(state or "").strip().lower()
        if not text:
            wanted = not current
        elif text in ("on", "1", "true", "yes"):
            wanted = True
        elif text in ("off", "0", "false", "no"):
            wanted = False
        else:
            self._emit_error(tr("Usage: nerd [on|off]"))
            return

        gui.nerd = wanted
        if not wanted:
            # Cleared here rather than left for the next publish: with the
            # readout off, nothing republishes, and the block would keep the
            # last frame's numbers to draw if anything switched it back on.
            gui.nerd_lines = ()
            gui.nerd_graphs = ()
        viewer.update_view()
        self._emit_message(tr("nerd mode {value}").format(value='on' if wanted else 'off'))

    @command("panels_all", aliases=("open_all_panels",))
    def panels_all(self, action: str = "on") -> None:
        """Open every panel the viewer has, or close them again.

        The *try all* button. A viewer's panels are discoverable only if you
        know they exist, and reading a menu is not the same as seeing them --
        so this puts all of them on screen at once, which is also the fastest
        way to find the one that is broken.

        Parameters
        ----------
        action : str, optional
            ``on`` (the default) or ``off``.
        """
        from .window import PANELS

        wanted = str(action).strip().lower() or "on"
        closing = wanted in ("off", "hide", "0", "false")
        opened = 0
        for entry in PANELS:
            name = entry[0].split()[0]
            try:
                self.do(f"{name} {'off' if closing else 'on'}")
                opened += 1
            except Exception as problem:  # noqa: BLE001 - one dead panel is not all of them
                self._emit_error(f"{name}: {problem}")
        self._emit_message(
            tr("{value} {opened} panel(s)").format(value='closed' if closing else 'opened', opened=opened)
        )


__all__ = ["DbgCommands", "make_dbg_panel"]
