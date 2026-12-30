"""The dbg window: everything you need to find out what the viewer is doing.

Not a demo, and not a mode
--------------------------
It started as *Help → Demo Mode*, a menu entry that silently toggled a
frame-rate readout: it did not run a demo, it did not say what it had done, and
the other two things anybody wants at the same moment -- run a demo, open every
panel -- were somewhere else. It is a **debugger's window**, so it is called
that, and it stays open: a panel you have to re-open after every action you
take with it is a panel that gets used once.

Tabs, because these are different questions
-------------------------------------------
======== ===============================================================
Frame    What the last frame cost, and the switch that puts it on screen
Panels   Every window the viewer has, and *Open all*
Demos    The shipped scripts
Widgets  The ported controls, **live**, driven inside this window
Shaders  The WGSL the renderer is actually running
======== ===============================================================

The last two are the ones that did not exist. **Widgets** matters because half
of ``emtk`` is reachable only from the panel that happens to use it --
the code editor and the hex view were ported and could not be *tried* without
writing a script -- so it hosts them directly, with their real state, driven by
real presses. **Shaders** matters because the WGSL is the part of the renderer
with no Python to read: when a surface comes out wrong the first question is
what the shader says, and until now the answer was to go and find the file.

Everything is a command
-----------------------
Every row issues one, which is the same thing the user could have typed. That
is what keeps the window from drifting away from what the viewer actually does
-- and it means anything the window can do is reproducible in a script.
"""
from __future__ import annotations

from typing import Optional

from chimol.i18n import mark, tr

from ...ui import palette, parts
from ...ui.gui import GuiWindow, code_face
from emtk import boxes, style
from emtk.painter import ALIGN_LEFT, ALIGN_RIGHT, ALIGN_VCENTER
from emtk.style import fit_text

__all__ = ["PANELS", "TABS", "DbgWindow"]

_PAD = 8.0
_ROW = 16.0
_GAP = 6.0
_TAB_H = 20.0

#: Every panel the viewer can open, as ``(command, title, note)``.
#:
#: Commands, not window keys: opening a panel is something the command layer
#: already knows how to do -- including creating it the first time and raising
#: it if it exists -- and duplicating that here would be a second way for the
#: same window to appear, which is how two of them end up on screen at once.
PANELS: tuple[tuple[str, str, str], ...] = (
    ("settings_panel on", mark("Settings"), mark("Every display setting, grouped.")),
    ("hierarchy_panel on", mark("Hierarchy"), mark("Chains, residues and atoms as a tree.")),
    ("density_panel on", mark("Density"), mark("Contour level and rendering for a map.")),
    ("history_panel on", mark("History"), mark("What happened, and what undo takes back.")),
    ("mouse_panel on", mark("Mouse modes"), mark("What each button does.")),
    ("object_panel on", mark("Objects"), mark("The object list, as a window.")),
)

#: The tabs, in the order they are drawn.
#: Identities as well as captions (``TABS.index("Widgets")``): translated
#: where the strip is painted, never here.
TABS: tuple[str, ...] = (
    mark("Frame"), mark("LOD"), mark("Panels"), mark("Demos"), mark("Widgets"), mark("Shaders"),
)

#: The streaming knobs the LOD tab drives, as
#: ``(knob, label, low, high, note)``. ``knob`` is what the ``lod`` command
#: takes; the ranges are its, so the slider cannot offer a value the command
#: would clamp.
LOD_SLIDERS: tuple[tuple[str, str, float, float, str], ...] = (
    ("detail", mark("Detail"), 2.0, 32.0,
     mark("bead pixels at which a chunk opens; small is fine and slow")),
    ("fade", mark("Fade band"), 1.0, 4.0,
     mark("cross-fade width, as a multiple of detail; 1.0 is a hard switch")),
    ("bead", mark("Bead ceiling"), 4.0, 64.0,
     mark("the cap on detail; the threshold is min(detail, bead)")),
)


class DbgWindow:
    """The dbg window's contents, as a viewport panel.

    Parameters
    ----------
    run_command : callable
        ``(str) -> None``. Every row issues one, which is what
        :class:`~.internal_gui.InternalGui` already holds and what the menu bar
        uses. Taking the callable rather than the viewer keeps this panel
        testable without a renderer, and keeps it honest: there is nothing it
        can do that the user could not have typed.
    stats : FrameStats or callable, optional
        Read by the Frame tab, and read **per draw**: a callable is asked each
        time, so the window follows the renderer that is drawing rather than
        the one that existed when it was opened. Optional so the window works
        before a frame has been drawn, which is exactly when somebody opens it
        to find out why.
    """

    KEY = "dbg"

    def __init__(self, run_command, stats=None, container=None) -> None:
        self.run_command = run_command
        #: The open container, or a callable answering with it. A callable is
        #: what a live viewer passes, for the same reason `stats` is one: the
        #: container is opened, closed and replaced while this window is up,
        #: and binding it once would leave the LOD tab driving a dead object.
        self._container_source = container
        #: The frame stats, or a callable answering with them. A callable is
        #: what a live viewer passes: see `make_dbg_panel`.
        self._stats = stats
        self.tab = 0
        #: Row rectangles from the last draw, as ``(y0, y1, command)``. The
        #: press handler needs to know what was drawn where, and drawing is
        #: the only thing that knows -- the lists are generated, so their
        #: geometry is not a constant anyone could write down.
        self._rows: list[tuple[float, float, str]] = []
        self._tab_rects: list[tuple[float, float, int]] = []
        #: Slider tracks from the last draw, as
        #: ``(y0, y1, track_x, track_w, knob, low, high)``.
        self._slider_rects: list[tuple[float, float, float, float, str,
                                       float, float]] = []
        #: Which slider a drag is holding, so leaving the track mid-drag keeps
        #: driving that knob instead of jumping to whichever row is under the
        #: pointer -- the thing that makes a slider feel broken.
        self._dragging: Optional[str] = None
        self._hover = -1.0
        #: The hosted controls. Built on first use, then kept: they hold real
        #: state -- a cursor, a selection, an undo stack -- and rebuilding them
        #: per frame would make them impossible to actually try.
        self._widgets: dict[str, object] = {}
        self._widget_box: tuple[float, float, float, float] = (0, 0, 0, 0)
        self._active_widget = "text_editor"
        #: The chrome this window is drawn in, set by the panel registry. The
        #: nerd switch is read off it: the switch is session state of *this*
        #: viewer, not a setting, so the window reports what is on screen here.
        self._gui = None

    def attach(self, gui) -> None:
        """Remember the chrome this panel is drawn in."""
        self._gui = gui

    # -- the frame ------------------------------------------------------ #
    def window(self, **kwargs) -> GuiWindow:
        """A :class:`GuiWindow` wired to this panel.

        Not ``transient``: it is a workbench, and every action taken in it --
        opening a panel, running a demo -- is one you want to take again
        without re-opening the window that offers it.
        """
        options = dict(
            key=self.KEY, title="dbg", x=60.0, y=90.0, w=520.0, h=440.0,
            transient=False, resizable=True,
        )
        options.update(kwargs)
        # `on_key=self`: pressing in the body focuses this panel, and the
        # chrome's key route then hands it every keystroke -- which is what
        # makes the hosted editors typable.
        return GuiWindow(
            body=self.draw, on_press=self.press, on_drag=self.drag, on_release=self.release,
            on_wheel=self.wheel, on_key=self, **options,
        )

    # -- data ----------------------------------------------------------- #
    @staticmethod
    def _demos() -> tuple[tuple[str, str, str], ...]:
        """The shipped demos, or nothing if the catalogue cannot be read."""
        try:
            from ..demos.catalog import available_demos  # noqa: PLC0415

            return available_demos()
        except Exception:  # noqa: BLE001 - a panel is not worth a frame
            return ()

    @staticmethod
    def shaders() -> tuple[str, ...]:
        """The WGSL files the renderer draws with, by name.

        Read from the directory rather than listed here: a shader added and
        not listed is one nobody can look at, and the directory is the only
        thing that knows what is really there.
        """
        import pathlib  # noqa: PLC0415

        from ...render.wgpu_backend import WGSL_DIR as folder
        try:
            return tuple(sorted(one.name for one in folder.glob("*.wgsl")))
        except OSError:
            return ()

    def _nerd_is_on(self) -> bool:
        """Whether nerd mode is switched on **in this viewer**.

        Read from the chrome that draws it rather than from the display
        config: the switch is session state, and asking the settings would
        report what was saved rather than what is on screen.
        """
        return bool(getattr(self._gui, "nerd", False))

    @property
    def stats(self):
        """The frame stats as of now (the callable is asked every draw)."""
        source = self._stats
        if callable(source):
            try:
                return source()
            except Exception:  # noqa: BLE001 - a readout is not worth the frame
                return None
        return source

    # -- drawing -------------------------------------------------------- #
    def draw(self, p, rect) -> None:
        """Paint the tab strip and whichever tab is open."""
        self._rows = []
        self._tab_rects = []
        x = rect.x + _PAD
        width = rect.w - 2 * _PAD
        y = self._tabs(p, x, rect.y + 4.0, width)

        body = (
            self._frame_tab, self._lod_tab, self._panels_tab, self._demos_tab,
            self._widgets_tab, self._shaders_tab,
        )[min(self.tab, len(TABS) - 1)]
        body(p, x, y, width, rect)

    def _tabs(self, p, x: float, y: float, width: float) -> float:
        """The tab strip; returns the top of the body."""
        self._tab_rects.extend(
            parts.tabs(p, x, y, width, _TAB_H, [tr(title) for title in TABS], self.tab))
        self._tab_top = y
        return y + _TAB_H + _GAP

    # -- the tabs ------------------------------------------------------- #
    def _frame_tab(self, p, x: float, y: float, width: float, rect) -> None:
        """The switch, and the numbers it puts on screen."""
        on = self._nerd_is_on()
        y = self._section(p, x, y, width, tr("Nerd mode"))
        y = self._toggle(p, x, y, width, tr("Frame rate, CPU, GPU, quads, pipelines"), on)
        p.text(x + _PAD, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
               tr("drawn into the backdrop, top-left"), style.DIM)
        y += _ROW + _GAP

        y = self._section(p, x, y, width, tr("Last frame"))
        stats = self.stats
        lines = stats.lines() if stats is not None else ()
        if not lines:
            p.text(x + _PAD, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
                   tr("no frame drawn yet"), style.DIM)
            return
        with code_face(p):              # the numbers stand in columns
            for line in lines:
                p.text(x + _PAD, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
                       fit_text(p, line, width - _PAD), style.TEXT)
                y += _ROW

    def _lod_tab(self, p, x: float, y: float, width: float, rect) -> None:
        """The streaming LOD knobs, live, with what the last frame did.

        These are the numbers that decide whether a level change is a dissolve
        or a pop, and they were previously reachable only by editing the class.
        `fade_band` in particular sat at 1.0 -- a band of zero width, so no
        transition was ever blended -- and nothing on screen said so.
        """
        self._slider_rects = []
        container = self._container()
        y = self._section(p, x, y, width, tr("Level of detail"))
        if container is None:
            p.text(x + _PAD, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
                   tr("no container open -- try Demo > Gigastructure streaming"), style.DIM)
            return
        for knob, label, low, high, note in LOD_SLIDERS:
            value = float(getattr(container, self._KNOB_ATTR[knob], low))
            y = self._slider(p, x, y, width, knob, tr(label), value, low, high, tr(note))
            y += _GAP

        # The representation, above the knobs that steer it: splat or sphere
        # decides whether a level change can dissolve at all, and `fade`
        # underneath it is meaningless while the levels cannot compose.
        splat = bool(self._splat_on())
        self._ground(p, x, y, width)
        p.text(x + _PAD, y, width * 0.6, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
               tr("Draw as Gaussian splats"), style.TEXT)
        p.text(x, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_RIGHT,
               tr("on") if splat else tr("off"), style.TEXT_TIP if splat else style.DIM)
        self._rows.append((y, y + _ROW, f"splat {'off' if splat else 'on'}"))
        y += _ROW
        p.text(x + _PAD, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
               fit_text(p, tr("spheres compete for a pixel; splats compose -- "
                              "what makes fade a dissolve"), width - _PAD), style.DIM)
        y += _ROW + _GAP

        # Cel shading sits with the representation, not the LOD knobs: it
        # changes how the same geometry is lit, and it applies whichever way
        # the container is drawn.
        cel = self._cel_bands()
        self._ground(p, x, y, width)
        p.text(x + _PAD, y, width * 0.6, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
               tr("Cel shading"), style.TEXT)
        p.text(x, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_RIGHT,
               tr("{cel:.0f} bands").format(cel=cel) if cel >= 2.0 else tr("off"),
               style.TEXT_TIP if cel >= 2.0 else style.DIM)
        # Clicking walks off -> 3 -> 4 -> 6 -> off, which is the whole useful
        # range; `cel <n>` sets any number.
        nxt = {0: 3, 3: 4, 4: 6}.get(int(cel), 0)
        self._rows.append((y, y + _ROW, f"cel {nxt if nxt else 'off'}"))
        y += _ROW
        p.text(x + _PAD, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
               fit_text(p, tr("the same light rig, sampled at a few levels "
                              "instead of continuously"), width - _PAD), style.DIM)
        y += _ROW + _GAP

        adaptive = bool(getattr(container, "adaptive", False))
        self._ground(p, x, y, width)
        p.text(x + _PAD, y, width * 0.6, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
               tr("Steer detail by frame time"), style.TEXT)
        p.text(x, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_RIGHT,
               tr("on") if adaptive else tr("off"), style.TEXT_TIP if adaptive else style.DIM)
        self._rows.append((y, y + _ROW,
                           f"lod adaptive, {'off' if adaptive else 'on'}"))
        y += _ROW + _GAP

        y = self._section(p, x, y, width, tr("Last selection"))
        stats = getattr(container, "stats", {}) or {}
        levels = stats.get("levels", {}) or {}
        for line in (
            tr("{atoms:,} atoms in {visited:,} visited").format(
                atoms=stats.get("atoms", 0), visited=stats.get("visited", 0)),
            tr("{fading:,} chunks cross-fading").format(fading=stats.get("fading", 0)),
            tr("{resident:.1f} MB resident of {budget:.0f}").format(
                resident=stats.get("bytes", 0) / 1e6,
                budget=getattr(container, "budget_bytes", 0) / 1e6),
            tr("levels {levels}").format(
                levels=" ".join(f"L{k}:{v}" for k, v in sorted(levels.items())) or tr("none")),
        ):
            p.text(x + _PAD, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
                   fit_text(p, line, width - _PAD), style.TEXT)
            y += _ROW

    #: ``lod`` knob name -> the attribute on the container it names.
    _KNOB_ATTR = {"detail": "detail_px", "fade": "fade_band",
                  "bead": "max_bead_px"}

    def _cel_bands(self) -> float:
        """How many bands the shading is quantised into; 0 when it is not."""
        try:
            from ...render.wgpu_backend import WgpuMeshRenderer  # noqa: PLC0415

            return float(WgpuMeshRenderer.CEL_BANDS)
        except Exception:  # noqa: BLE001 - no renderer here is not an error
            return 0.0

    def _splat_on(self) -> bool:
        """Whether the renderer is splatting the container, or ``False``."""
        try:
            from ...render.wgpu_backend import WgpuMeshRenderer  # noqa: PLC0415

            return bool(WgpuMeshRenderer.CONTAINER_SPLAT)
        except Exception:  # noqa: BLE001 - no renderer here is not an error
            return False

    def _container(self):
        """The open container, or ``None``. Read every draw, never cached."""
        source = self._container_source
        if source is None:
            return None
        return source() if callable(source) else source

    def _slider(self, p, x: float, y: float, width: float, knob: str,
                label: str, value: float, low: float, high: float,
                note: str) -> float:
        """One labelled slider; records its track for `press`/`drag`."""
        p.text(x + _PAD, y, width * 0.6, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
               label, style.TEXT)
        p.text(x, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_RIGHT,
               f"{value:.2f}", style.TEXT)
        y += _ROW
        track_x = x + _PAD
        track_w = width - 2 * _PAD
        share = (value - low) / max(high - low, 1e-9)
        parts.slider(p, track_x, y, track_w, _ROW, share)
        self._slider_rects.append(
            (y, y + _ROW, track_x, track_w, knob, low, high))
        y += _ROW
        p.text(x + _PAD, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
               fit_text(p, note, width - _PAD), style.DIM)
        return y + _ROW

    def _slider_at(self, x: float, y: float):
        """``(command)`` for a press or drag on a slider track, or ``None``."""
        for top, bottom, track_x, track_w, knob, low, high in self._slider_rects:
            if top <= y < bottom:
                share = (x - track_x) / max(track_w, 1e-9)
                share = min(max(share, 0.0), 1.0)
                # Commas: the command layer splits arguments on them, not on
                # spaces, so `lod fade 1.94` arrives as a single argument named
                # "fade 1.94" and is refused.
                return f"lod {knob}, {low + share * (high - low):.3f}"
        return None

    def _panels_tab(self, p, x: float, y: float, width: float, rect) -> None:
        """Every window the viewer has."""
        y = self._section(p, x, y, width, tr("Panels"))
        y = self._row(p, x, y, width, "panels_all", tr("Open all"), tr("every panel at once"))
        y = self._row(p, x, y, width, "panels_all off", tr("Close all"), tr("and put them away"))
        for command, title, note in PANELS:
            y = self._row(p, x, y, width, command, tr(title), tr(note))

    def _demos_tab(self, p, x: float, y: float, width: float, rect) -> None:
        """The shipped scripts."""
        y = self._section(p, x, y, width, tr("Demos"))
        for key, title, note in self._demos():
            y = self._row(p, x, y, width, f"demo {key}", title, note)

    def _widgets_tab(self, p, x: float, y: float, width: float, rect) -> None:
        """The ported controls, live, driven inside this window.

        Hosted rather than screenshotted: a control that can be looked at but
        not *used* tells you nothing about whether its keys work, and these two
        -- the code editor and the hex view -- have no other way in.
        """
        y = self._section(p, x, y, width, tr("Widgets"))
        for name, label in (("text_editor", tr("Text editor")),
                            ("memory_editor", tr("Hex editor"))):
            hot = name == self._active_widget
            self._ground(p, x, y, width, hot)
            p.text(x + _PAD, y, width * 0.5, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
                   label, style.TEXT if hot else style.DIM)
            p.text(x, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_RIGHT,
                   tr("shown") if hot else tr("show"), style.TEXT_TIP if hot else style.DIM)
            self._rows.append((y, y + _ROW, f"__widget__ {name}"))
            y += _ROW
        y += _GAP

        control = self._widget(self._active_widget)
        if control is None:
            p.text(x + _PAD, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
                   tr("control unavailable"), style.DIM)
            return
        height = max(rect.y + rect.h - y - _PAD, _ROW * 4)
        self._widget_box = (x, y, width, height)
        control.draw(p, x, y, width, height)

    def _shaders_tab(self, p, x: float, y: float, width: float, rect) -> None:
        """The WGSL the renderer is running, opened in the code editor."""
        y = self._section(p, x, y, width, tr("Shaders"))
        names = self.shaders()
        if not names:
            p.text(x + _PAD, y, width - _PAD, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
                   tr("no wgsl found"), style.DIM)
            return
        for name in names:
            y = self._row(p, x, y, width, f"__shader__ {name}", name,
                          tr("open in the editor"))

    # -- pieces --------------------------------------------------------- #
    def _section(self, p, x: float, y: float, width: float, title: str) -> float:
        """The heading of a part of the tab."""
        parts.section(p, x, y, width, _ROW, title)
        return y + _ROW + 2.0

    @staticmethod
    def _ground(p, x: float, y: float, width: float, hot: bool = False) -> None:
        """The box behind a row that can be pressed, lighter under the pointer."""
        boxes.row(p, x, y + 0.5, width, _ROW - 1.0,
                  palette.ROW_HOVER_BG if hot else style.FRAME_BG)

    def _toggle(self, p, x: float, y: float, width: float, label: str, on: bool) -> float:
        """A checkbox row: a box, a label, and the word for its state."""
        hot = y <= self._hover < y + _ROW
        self._ground(p, x, y, width, hot)
        box = _ROW - 6.0
        parts.check_box(p, x + 3.0, y + 3.0, box, on)
        # The state word gets its own column and the label the rest, measured
        # rather than guessed: drawn over each other, the label ran into the
        # word and both stopped being readable.
        state = tr("on") if on else tr("off")
        left = x + box + 10.0
        room = width - (left - x) - (p.text_width(state) + _PAD)
        p.text(left, y, room, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
               fit_text(p, label, room), style.TEXT)
        p.text(x, y, width - 4.0, _ROW, ALIGN_VCENTER | ALIGN_RIGHT,
               state, style.TEXT_TIP if on else style.DIM)
        self._rows.append((y, y + _ROW, f"nerd_mode {'off' if on else 'on'}"))
        return y + _ROW

    def _row(
        self, p, x: float, y: float, width: float, command: str, title: str, note: str
    ) -> float:
        """One actionable row: what it is called, and what it does."""
        hot = y <= self._hover < y + _ROW
        self._ground(p, x, y, width, hot)
        # Two columns, split where the *longest title* needs it rather than at
        # a fixed fraction: the titles are generated from the catalogues, so a
        # fraction that fits today is one a new demo breaks. The note is
        # truncated to what is left, and dropped when that is nothing -- half a
        # word of explanation is worse than none.
        title_w = min(p.text_width(title) + _PAD * 2, width * 0.6)
        p.text(x + _PAD, y, title_w, _ROW,
               ALIGN_VCENTER | ALIGN_LEFT, fit_text(p, title, title_w), style.TEXT)
        room = width - title_w - _PAD
        if room > p.text_width("...."):
            p.text(x + title_w, y, room, _ROW,
                   ALIGN_VCENTER | ALIGN_RIGHT, fit_text(p, note, room), style.DIM)
        self._rows.append((y, y + _ROW, command))
        return y + _ROW

    # -- the hosted controls -------------------------------------------- #
    def _widget(self, name: str):
        """Return the hosted control called *name*, building it once."""
        if name in self._widgets:
            return self._widgets[name]
        try:
            if name == "text_editor":
                from emtk.widgets import text_editor as te  # noqa: PLC0415

                from ...ui.panels.editor import chimol_language  # noqa: PLC0415

                control = te.TextEditor(
                    "# " + tr("the code editor, live in the dbg window") + "\\n"
                    "# " + tr("open a shader from the Shaders tab to read the WGSL") + "\\n"
                    "fetch 148L\\n"
                    "show cartoon\\n",
                    chimol_language(),
                )
            elif name == "memory_editor":
                from emtk.widgets import memory_editor as me  # noqa: PLC0415

                control = me.MemoryEditor(
                    me.BufferSource(bytes(range(256)) * 4, "scratch"),
                    columns=16, read_only=False,
                )
            else:
                return None
        except Exception:  # noqa: BLE001 - a dead widget is not the window
            return None
        self._widgets[name] = control
        return control

    def open_shader(self, name: str) -> None:
        """Load a shader into the hosted code editor and show it.

        In *this* window rather than a new one: the question -- what does the
        shader actually say -- is asked while looking at the frame it drew, and
        a second window would be one more thing to place.
        """
        import pathlib  # noqa: PLC0415

        editor = self._widget("text_editor")
        if editor is None:
            return
        from ...render.wgpu_backend import WGSL_DIR

        path = WGSL_DIR / name
        try:
            editor.set_text(path.read_text(errors="replace", encoding="utf-8"))
        except OSError as problem:
            editor.set_text(f"// {name}: {problem}")
        try:
            from emtk.widgets import text_editor as te  # noqa: PLC0415

            editor.set_language(te.Language.glsl())
        except Exception:  # noqa: BLE001
            pass
        self._active_widget = "text_editor"
        self.tab = TABS.index("Widgets")

    # -- input ---------------------------------------------------------- #
    def press(self, x: float, y: float, rect) -> bool:
        """Switch tab, run a row, or hand the press to a hosted control."""
        for left, right, index in self._tab_rects:
            if left <= x < right and self._tab_top <= y < self._tab_top + _TAB_H:
                self.tab = index
                return True

        # Sliders first: a track occupies a row's worth of height, and the
        # row list must not swallow it.
        command = self._slider_at(x, y)
        if command is not None:
            self._dragging = command.split()[1].rstrip(",")
            self._act(command)
            return True

        for top, bottom, command in self._rows:
            if top <= y < bottom:
                self._act(command)
                return True

        box_x, box_y, box_w, box_h = self._widget_box
        if (
            TABS[self.tab] == "Widgets"
            and box_x <= x < box_x + box_w
            and box_y <= y < box_y + box_h
        ):
            control = self._widget(self._active_widget)
            press = getattr(control, "press", None)
            if callable(press):
                press(x, y, box_x, box_y, box_w, box_h)
            return True
        return bool(rect.contains(x, y))

    def _hosted(self):
        """The control showing on the Widgets tab, or ``None``."""
        if TABS[self.tab] != "Widgets":
            return None
        return self._widget(self._active_widget)

    def drag(self, x: float, y: float, rect) -> bool:
        """Drive the held slider, or hand the drag to the hosted control."""
        if self._dragging is not None:
            for _t, _b, track_x, track_w, knob, low, high in self._slider_rects:
                if knob != self._dragging:
                    continue
                share = min(max((x - track_x) / max(track_w, 1e-9), 0.0), 1.0)
                self._act(f"lod {knob}, {low + share * (high - low):.3f}")
                return True
            return True

        control = self._hosted()
        drag = getattr(control, "drag", None)
        if not callable(drag):
            return False
        box_x, box_y, box_w, box_h = self._widget_box
        drag(x, y, box_x, box_y, box_w, box_h)
        return True

    def release(self) -> None:
        """Let go of any slider, then hand the release to the hosted control."""
        self._dragging = None
        release = getattr(self._hosted(), "release", None)
        if callable(release):
            release()

    def wheel(self, x: float, y: float, steps: int, rect) -> bool:
        """Scroll the hosted control by three lines a notch."""
        control = self._hosted()
        scroll = getattr(control, "scroll", None)
        box_x, box_y, box_w, box_h = self._widget_box
        if not callable(scroll) or not (box_x <= x < box_x + box_w and box_y <= y < box_y + box_h):
            return False
        scroll(3 * int(steps))
        return True

    def wants_keys(self) -> bool:
        """Whether a keystroke has anywhere to go in this window right now.

        Only the Widgets tab hosts something typable. Answering *yes* on the
        other four took the keyboard away from the command line the moment
        anybody clicked a row -- and the prompt is the one thing in the
        viewport that must never stop accepting typing.
        """
        return TABS[self.tab] == "Widgets" and self._widget(self._active_widget) is not None

    def key(self, key: int, text: str = "", modifiers: int = 0) -> bool:
        """Hand a keystroke to the hosted control, if one is showing.

        This is what makes *try the widget* mean something: a text editor you
        cannot type into has not been tried.
        """
        if TABS[self.tab] != "Widgets":
            return False
        control = self._widget(self._active_widget)
        handler = getattr(control, "key", None)
        return bool(callable(handler) and handler(key, text, modifiers))

    def hover(self, y: float) -> None:
        """Remember where the pointer is, so the row under it lights up."""
        self._hover = float(y)

    def _act(self, command: str) -> None:
        """Run a row: an internal action, or a real command."""
        if command.startswith("__widget__ "):
            self._active_widget = command.split(" ", 1)[1]
            return
        if command.startswith("__shader__ "):
            self.open_shader(command.split(" ", 1)[1])
            return
        if callable(self.run_command):
            self.run_command(command)
