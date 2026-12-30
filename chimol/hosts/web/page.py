"""chimol in a page: the real viewer, on a browser's own WebGPU.

What this is
------------
A host. The viewer is :class:`chimol.core.viewer.Viewer` -- the same object
the desktop drives -- with a windowless renderer, and the command layer is
:class:`chimol.commands.Cmd` -- the same hundred-odd commands. This module supplies
what a page has that a desktop does not: a canvas to draw the built scene into,
DOM events to drive it with, and the handful of application-level calls the
commands make (loading a file, refreshing the object list).

That is the whole design. The page has no scene builder, trackball or command
set of its own: that would be every representation and every command twice, in
two spellings, with two sets of defaults. The viewer imports without a toolkit
(``chimol.core.toolkit``), so the browser runs the same one.

The molecule is parsed **in the browser**, by chimol's own reader, and drawn by
the same nineteen WGSL files the desktop compiles -- reaching a driver through
:mod:`emtk.gpu.browser` instead of ``wgpu-py``.

The page itself is emtk's
-------------------------
Loading Pyodide, packing the archive, forwarding DOM events and running the
frame loop are not chimol's: they are :mod:`emtk.web` (``boot.js``,
:mod:`emtk.web.page`, :mod:`emtk.web.serve`), the same host every emtk app
runs in a browser. chimol plugs in as an :class:`emtk.app.Surface` --
:class:`Page` below -- through the factory :func:`make_app`::

    python -m chimol.hosts.web.serve        # chimol's bundle, emtk's server

emtk translates each DOM event (``emtk.events.button_from_dom``,
``emtk.keys.key_from_dom``, the wheel's sign) before :class:`Page` sees it, so
every handler here receives the engine's own values and forwards them to the
renderer's ``on_*`` methods -- the ones the desktop hosts call.
"""
from __future__ import annotations

import logging
import pathlib
import time
from typing import cast

from emtk.app import Surface
from emtk.web.page import DROP_DIR, MOUNT_DIR

from ..base import (
    ViewerHost,
    apply_sequence_selection,
    connect_info_panel,
    connect_sequence_mirror,
    consume_object_changes,
    panels_animating,
    sync_panel,
)

__all__ = ["BrowserHost", "Page", "demo_pdb_path", "make_app"]


#: The structure the page opens with. T4 lysozyme, the structure this project
#: uses for every protein rendering check -- and the one the shipped demos
#: load, so it lives with them (``chimol/demos/data``) and the page and the
#: demos read one copy rather than each carrying its own.
DEMO_PDB = "../../data/demos/148l.pdb"


def demo_pdb_path() -> str:
    """Absolute path of the bundled structure, for the opening ``load``."""
    return str(pathlib.Path(__file__).resolve().parent / DEMO_PDB)

class BrowserHost(ViewerHost):
    """A page, in the host role -- see :class:`chimol.hosts.base.ViewerHost`.

    Nothing differs. This class used to override the structure reader with a
    PDB-only one ("the core reader is not there in a page") -- and so a page
    could not open an mmCIF, a trajectory or a frozen RMF, and every demo
    past the first four failed on its first line. The shared reader already
    handles a host without the core structure factory: it falls back to
    chimol's own parsers, which is what the desktop hosts run too when
    ChiSurf is not around.

    Parameters
    ----------
    viewer : chimol.core.viewer.Viewer
        The viewer, built with a windowless renderer.
    """


logger = logging.getLogger(__name__)


class Page(Surface):
    """One interactive viewer in a page: the real viewer, as an emtk surface.

    The state a browser frame needs between events is the same state a desktop
    frame needs, and it lives in the same object -- ``Viewer``. What differs is
    only where the pixels go and where the events come from, and both of those
    are :mod:`emtk.web`'s: it hands this surface a device, a texture view per
    frame, and events already translated into the engine's vocabulary.

    It used to hold its own scene builder, its own trackball and its own
    command set, which meant every representation, every command and every
    default existed twice. ``Viewer`` imports without a toolkit now (see
    ``chimol.core.toolkit``), so the browser runs **the** viewer and **the**
    command layer, with a windowless renderer whose scene this draws.

    Built empty by :func:`make_app`; everything is assembled in
    :meth:`attach`, once the page has a GPU device.
    """

    #: What this host delivers, as :data:`chimol.testing.parity.HOST_FEATURES`
    #: names them. Read against :class:`~chimol.hosts.native.canvas.CanvasView`'s
    #: set, which is the toolkit-free desktop host and therefore the like-for-
    #: like reference -- and identical to it, because the events are answered
    #: by the same handlers rather than by a copy of them.
    #:
    #: ``labels`` and ``ray_image`` come from the frame description both hosts
    #: draw (:meth:`~chimol.viewport.canvas.CanvasRenderer.frame_arguments`:
    #: label quads in ``chrome``, a traced frame in ``overlay``), so this host
    #: has them exactly when the desktop does.
    supported_features = frozenset({
        "press", "double_click", "move", "release", "wheel", "wheel_modifiers",
        "key", "resize", "context_menu", "picking", "box_select",
        "labels", "ray_image",
        # emtk's `boot.js` listens for the DOM's `drop`, writes the bytes into
        # the Pyodide filesystem and calls `on_files_dropped`, which is this
        # host's half of a gesture every host delivers.
        "file_drop",
    })

    #: Where the page puts what the user hands it -- :mod:`emtk.web.page`'s
    #: directories, ordinary paths on Pyodide's filesystem afterwards, so
    #: ``load`` and the in-viewport file dialog reach them like any other.
    MOUNT_DIR = MOUNT_DIR
    DROP_DIR = DROP_DIR

    def __init__(self) -> None:
        self.renderer = None
        self.view = None
        self.sink = None

    def attach(self, device, format, width, height, ratio) -> None:
        """Build the viewer, the command layer and the renderer on *device*."""
        from ...commands import Cmd
        from ...core.settings.logging import configure_logging
        from ...core.viewer import HeadlessViewer as Viewer
        from ...plugins.demos.catalog import set_data_dirs
        from ...render.wgpu_backend import WgpuMeshRenderer
        from ...ui import theme
        from ...viewport.headless import SceneSink

        # No log file in a page -- Pyodide's filesystem is in-memory and the
        # rotated file would be a write nobody can ever read. The in-memory
        # tail still fills, so the `log` command works here exactly as on the
        # desktop.
        configure_logging(log_file=False)

        # Before the first layout, which measures its text in the theme's face.
        theme.start()

        # The page's demo material. A browser has no host to inject sample-data
        # directories and no checkout to walk to, so without this the demo
        # scripts' ``load 148l.pdb`` resolved to nothing. The demos' own data
        # directory, which ships in this bundle.
        set_data_dirs(pathlib.Path(__file__).resolve().parents[2] / "data" / "demos")

        # Device pixels for the surface, CSS pixels for the layout -- the same
        # split the desktop has between `_physical_size()` and a mouse event.
        self.width, self.height = int(width), int(height)
        self.dpr = float(ratio) if float(ratio or 0.0) > 0.0 else 1.0
        self.device = device
        self.format = str(format)
        self.renderer = WgpuMeshRenderer(
            self.width, self.height, format=self.format, device=self.device
        )
        # PRD-128 WP6/WP16, as the desktop canvas does: anti-aliasing from the
        # render_mode preset, and the frame's other passes compiled at
        # start-up rather than in the first frame needing one.
        from ...render.presets import apply_to_renderer

        apply_to_renderer(self.renderer)
        self.renderer.warm_pipelines()
        # PRD-129 N1: the page steers the Nanite `tau` from its frame time.
        self.renderer.nanite_adaptive = True
        self._last_view: tuple | None = None
        self._moved_at = float("-inf")

        # The viewer, with the windowless renderer: it builds scenes, lays out
        # the chrome and resolves every gesture against the mouse-mode table,
        # and rasterises nothing. This class rasterises what it built.
        #
        # The renderer is told the device ratio and sized in **device** pixels,
        # as a window is: it divides back to logical pixels for the chrome's
        # layout, the scene column and the projection, which is the unit a DOM
        # pointer event arrives in.
        self.view = Viewer(renderer_factory=SceneSink)
        # Annotated as what it *is*. `Viewer.renderer` is declared as the
        # renderer ABC, which is the contract the GPU backends satisfy -- it
        # has no `resize_viewport`, no `update_count`, no `on_files_dropped`,
        # because those belong to the *canvas* half. The page built a
        # `SceneSink` and then read the canvas half off it through a name typed
        # as the other half, so every such line was an error the type checker
        # reported and nobody could act on.
        # `cast`, because this line is where the knowledge is: the factory two
        # lines up is `SceneSink`, so `view.renderer` is one -- but `Viewer`
        # declares it as the renderer ABC, which every GPU backend also
        # satisfies and which has none of the canvas half this page reads.
        self.sink = cast(SceneSink, self.view.renderer)
        self.sink.set_pixel_ratio(self.dpr)
        self.sink.resize_viewport(self.width, self.height)
        # The frames the page draws are drawn by `self.renderer`, and the
        # counters live with it -- so the sink is told where they are. Without
        # this, "stats for nerds" was switched on and drew nothing at all here
        # (`_publish_nerd` looked for a GPU renderer the sink does not have),
        # and the dbg window's Frame tab reported zeros for the counted rows
        # while the timings ticked: the one arrangement where an instrument
        # says "0 draws" about a page that is drawing.
        self.sink.stats = self.renderer.stats
        # The device the frames are drawn with: the progressive trace keeps
        # its mean there, so the renderer can draw it without a readback.
        self.sink.render_device = self.renderer.device

        self.host = BrowserHost(self.view)
        self.cmd = Cmd(self.host)
        # The host replays scripts and demos through the same command layer a
        # typed line takes. Without this `demo <name>` ran *nothing* in the
        # page -- `run_script_text` had no command layer to hand the lines to
        # and said so to no one -- while the Demo menu listed every demo.
        self.host.cmd = self.cmd
        self.host.on_objects_changed = self._sync_panel
        # And every *other* route to a new object -- `load_map`, `molmap`,
        # `create`, `delete` -- which the host's own callback never saw. The
        # browser consumes the object list's revision, exactly as the two
        # desktop hosts do; see `chimol.hosts.base.consume_object_changes`.
        consume_object_changes(self.cmd, self.view, self._sync_panel)

        # The renderer's own chrome, not a second one. A page that built its
        # own `InternalGui` had a panel the renderer's hit-testing, its
        # scene column and its projection knew nothing about -- which is one
        # half of why clicks landed in the wrong place.
        self.gui = self.sink.internal_gui
        self.gui.visible = True
        self.gui.sequence_visible = True
        # The menu bar and the toolbar, from the same data the desktop window
        # draws. The panel renders them whenever `gui.menubar` is filled --
        # `menubar_visible` and `toolbar_visible` are True by default.
        from ...ui.menus.bar import TOOLBAR, menu_bar

        # The boot's `chrome` stage: built from what the plugins registered,
        # so it runs after they have (`chimol.boot`).
        def _chrome() -> str:
            self.gui.menubar = [
                (title, entries) for title, entries in menu_bar() if entries
            ]
            self.gui.toolbar = list(TOOLBAR)
            return f"{len(self.gui.menubar)} menus, {len(self.gui.toolbar)} toolbar rows"

        record = getattr(self.cmd, "boot", None)
        record.add("chrome", _chrome) if record is not None else _chrome()
        self.gui.set_run_command(self.cmd.do)
        self.gui.command_line.completions = self._completions
        self.cmd.set_message_callback(self.gui.command_line.append_message)
        self.cmd.set_error_callback(self.gui.command_line.append_error)
        # What the *host* has to say -- "demo: <why the material is missing>",
        # a script with nowhere to run -- reaches the prompt too, as it does on
        # the desktop hosts. Unset, those went to a logger nobody in a page
        # reads and a failed demo looked like a demo that did nothing.
        self.host.on_error = self.gui.command_line.append_error
        self.gui.on_select = self._on_select
        # And the other direction: a pick in the viewport highlights the strip.
        connect_sequence_mirror(self.view, self.gui)
        # The info panel, which every load raises: closing it has to reach the
        # viewer, or it comes back with the next frame and eats every click.
        connect_info_panel(self.gui, self.view, self.cmd)
        # Open and Save reach the **in-viewport** file dialog -- the same one
        # the desktop window opens. A browser cannot show the system's panel
        # (nothing in a page may spawn a process); this one is drawn by the
        # engine like the menus are, so it works in a page too. Pyodide's
        # filesystem is what the dialog browses -- the shipped demo data,
        # plus whatever a mount puts there.
        from ...ui.dialogs.prompts import file_prompt, open_structure_dialog

        def _open_structure() -> None:
            open_structure_dialog(
                self.gui, self.cmd, start_dir=self.user_files_dir(),
            )

        def _file_prompt(line: str, mode: str, title: str,
                         name_filter: str) -> None:
            file_prompt(
                self.gui, self.cmd, line, mode, title, name_filter,
                start_dir=self.user_files_dir(),
            )

        self.host.on_open_structure = _open_structure
        self.gui.on_file_prompt = _file_prompt

        self.startup()

    def startup(self) -> None:
        """What the page does once it is built: chimol opens its demo structure.

        An application built on chimol's page -- a plugin that *is* the app --
        overrides this to open its own panel instead, through the same command
        layer a user types into.
        """
        # The bundled structure, through the same command a user would type.
        self.cmd.do(f"load {demo_pdb_path()}")
        self.cmd.do("as cartoon")
        self.gui.command_line.append(
            "chimol in the browser -- type 'help' for the commands", "message"
        )

    # -- the panel ----------------------------------------------------------

    def _completions(self, line: str, cursor: int):
        """Complete a command name or an argument, as the console does."""
        from ...commands import completion

        head = line[:cursor].lstrip()
        parts = [p for p in head.replace(",", " ").split() if p]
        if not parts or (len(parts) == 1 and not head.endswith((" ", ","))):
            prefix = (parts[0] if parts else "").lower()
            return [n for n in completion.command_names(self.cmd)
                    if n.startswith(prefix)]
        prefix = "" if head.endswith((" ", ",")) else parts[-1].lower()
        pool = completion.argument_pool(parts[0], self.cmd)
        return [item for item in pool if item.lower().startswith(prefix)]

    def _sync_panel(self) -> None:
        """Mirror the viewer's objects and sequences into the in-viewport panel.

        The same job as the desktop window's ``ChimolApp.sync_panel``, and
        literally the same code -- see :func:`chimol.hosts.base.sync_panel`. The
        panel is a *view* of the object list, so it is fed from the list rather
        than kept in step by hand.
        """
        sync_panel(self.view, self.gui)

    def _on_select(self, name: str, indices, additive: bool) -> None:
        """Turn a sequence-strip selection into the viewer's own selection.

        The strip names the row by its object *id* when it has one (see
        ``InternalGui._emit_select``) and by its label otherwise; matching on
        the label alone, as this used to, meant a click in the strip selected
        nothing whenever the id and the name differed -- which is always. The
        shared resolver tries both.
        """
        apply_sequence_selection(self.view, name, indices, additive)

    # -- the user's own files ----------------------------------------------

    def user_files_dir(self) -> str:
        """Where the file dialog should open: the mount, else drops, else demos.

        A dialog that opens on Pyodide's root shows ``/lib`` and ``/proc`` and
        makes the reader hunt; the folder they just mounted is what they came
        to open.
        """
        from emtk.web.page import user_files_dir

        return user_files_dir(
            str(pathlib.Path(__file__).resolve().parents[2] / "data" / "demos"))

    def on_files_dropped(self, paths) -> bool:
        """Open files the page put on the filesystem -- a drop, or a pick.

        Through :meth:`~chimol.viewport.canvas.CanvasRenderer.on_files_dropped`,
        which is the same seam glfw's drop callback hands its paths to, so a
        dropped file behaves identically on every host -- it goes through
        ``load``, which dispatches by suffix and reports to the prompt. Nothing
        here decides what the file is.

        Returns
        -------
        bool
            Whether a frame is due.
        """
        before = self.sink.update_count
        self.sink.on_files_dropped([str(p) for p in paths])
        return self._redrawn(before)

    # -- geometry ----------------------------------------------------------

    @property
    def logical_width(self) -> int:
        """Canvas width in CSS pixels, as the renderer reports it."""
        return int(self.sink.width())

    @property
    def logical_height(self) -> int:
        """Canvas height in CSS pixels, as the renderer reports it."""
        return int(self.sink.height())

    def scene_width(self) -> int:
        """Width of the part of the canvas the molecule gets, in CSS pixels.

        The renderer's answer, not a second one computed here. The page used to
        subtract ``gui.column_width`` unconditionally while the renderer's
        projection reserved nothing, so the frame was drawn into a rectangle
        220 CSS pixels narrower than the one clicks were projected into.
        """
        return int(self.sink.scene_width())

    def scene_height(self) -> int:
        """Height of the part of the canvas the molecule gets, in CSS pixels."""
        return int(self.sink.scene_height())

    def on_resize(self, width: int, height: int, ratio: float) -> bool:
        """Take a new backing-store size (device pixels) and device ratio.

        The page has already resized the canvas; this resizes everything
        measured against it -- the chrome re-flows and the camera re-frames.
        """
        self.width, self.height = int(width), int(height)
        self.dpr = float(ratio) if float(ratio or 0.0) > 0.0 else self.dpr
        self.renderer.resize(self.width, self.height)
        self.sink.set_pixel_ratio(self.dpr)
        self.sink.resize_viewport(self.width, self.height)
        return True

    # -- events ------------------------------------------------------------
    #
    # Every one of these delegates, with the values emtk has already
    # translated from the DOM. The renderer this host holds *is* a
    # `CanvasRenderer`, so the panel-first routing, the mouse-mode table, the
    # box-selection actions, the deferred right-click menu and the click
    # tolerance are the desktop's -- not a second implementation that agrees
    # with it for as long as someone remembers to update both.
    #
    # What each returns is "did the frame change", taken from the renderer's own
    # repaint counter rather than from the handler's "was it consumed": a press
    # on the molecule is consumed and changes no pixels, and redrawing on it
    # would put a frame on the page for every mouse-down.
    #
    # They translate one event into one engine call and do nothing else. A
    # release that also rebuilt the panel ("so the strip follows the pick")
    # closed every menu the press had just opened; the strip follows the pick
    # through `connect_sequence_mirror`, as on every host.

    def _redrawn(self, before: int) -> bool:
        """Whether the renderer asked for a repaint since ``before``."""
        return int(self.sink.update_count) != int(before)

    def on_pointer_press(self, x, y, button, modifiers, double=False) -> bool:
        """A press; ``double`` for the second press of a double click."""
        before = self.sink.update_count
        self.sink.on_pointer_press(
            float(x), float(y), int(button), int(modifiers), double=bool(double)
        )
        return self._redrawn(before)

    def on_pointer_move(self, x, y, buttons, modifiers) -> bool:
        """A move, dragging the camera, a box, or hovering the panel."""
        before = self.sink.update_count
        self.sink.on_pointer_move(float(x), float(y), int(buttons), int(modifiers))
        return self._redrawn(before)

    def on_pointer_release(self, x, y, button, modifiers) -> bool:
        """A release -- a press that never moved is a **click**, and picks."""
        before = self.sink.update_count
        try:
            self.sink.on_pointer_release(float(x), float(y), int(button), int(modifiers))
        except Exception:  # noqa: BLE001 - a failed pick must not kill the page
            logger.exception("chimol: the release handler raised")
        return self._redrawn(before)

    def on_wheel(self, x, y, steps, modifiers) -> bool:
        """Dolly the camera, or scroll whatever the pointer is over.

        The position matters: over an open menu the wheel scrolls the menu,
        over the ``help`` listing the listing, over the sequence strip the
        sequence.
        """
        before = self.sink.update_count
        self.sink.on_wheel(float(x), float(y), int(steps), int(modifiers))
        return self._redrawn(before)

    def on_key_press(self, key, text, modifiers) -> bool:
        """A key -- through the renderer, so the viewer's own keys and the
        prompt's share one path. Returns whether it was consumed, which the
        page turns into ``preventDefault``.
        """
        return bool(self.sink.on_key_press(int(key), str(text or ""), int(modifiers)))

    def parity_report(self) -> str:
        """The A/B report for this host, as JSON.

        What ``test/web_parity.py`` evaluates in the page
        (``emtkApp.parity_report()``). It was calling a method that did not
        exist -- the browser half of the comparison could only fail, and did so
        with a JavaScript ``TypeError`` rather than with anything about chimol.

        Returns
        -------
        str
            :func:`chimol.testing.parity.report`, serialised, because one half
            of the comparison has to cross out of a browser as a string.
        """
        import json

        from ...testing import parity

        def reload() -> None:
            """Rebuild the session after a destructive probe."""
            self.cmd.do(f"load {demo_pdb_path()}")
            self.cmd.do("as cartoon")

        report = parity.report(
            gui=self.gui,
            cmd=self.cmd,
            host=self,
            reload=reload,
            size=(self.logical_width, self.logical_height),
        )
        reload()
        self._sync_panel()
        return json.dumps(report)

    def prompt_state(self) -> str:
        """Return the prompt as one plain string: focus, the line, the log.

        For the page and for a test driving it. Everything else about the
        command line is Python objects, and a proxy of a list of dataclasses is
        not something a browser test can read -- so the one thing that crosses
        the boundary is a string.
        """
        line = self.gui.command_line
        parts = [f"focused={int(line.focused)}", f"line={line.text}"]
        parts += [f"{entry.kind}: {entry.text}" for entry in line.log[-8:]]
        return "\n".join(parts)

    # -- the clock ----------------------------------------------------------

    def animating(self) -> bool:
        """Whether anything wants frames continuously: the movie, or a busy panel.

        A page draws **on demand**; emtk's ``boot.js`` asks this after every
        frame and keeps a ``requestAnimationFrame`` loop going while it answers
        ``True``. A page has no threads, so a panel running long work
        (an :mod:`emtk.tasks` task) advances it a slice per frame, and says so
        with ``animating()``; without this the work stalls until the next
        pointer event.
        """
        try:
            if self.view.playback.running:
                return True
        except Exception:  # noqa: BLE001 - a missing clock is not animating
            pass
        # PRD-128 WP6: a still view accumulates jittered samples until the
        # picture has converged, then the loop stops.
        if self.renderer.accumulating():
            return True
        # PRD-128 round 5: the progressive trace (``render_mode quality``)
        # adds a sample per frame until its mean has converged.
        if getattr(self, "_progressive_pending", False):
            return True
        # A picture that motion made coarse is drawn once more at rest.
        if self.renderer.coarse_from_motion():
            return True
        return panels_animating(getattr(self, "gui", None))

    # -- drawing -----------------------------------------------------------

    def render(self, view) -> int:
        """Render one frame into *view*; returns the chrome's quad count.

        The frame's *description* comes from the renderer
        (:meth:`~chimol.viewport.canvas.CanvasRenderer.frame_arguments`) and
        only the target comes from here. That is the whole difference between
        this host and a windowed one, and keeping it to that is what stops the
        page drawing into a different rectangle than it picks in.

        The frame's *bookkeeping* is shared as well, through
        :meth:`~chimol.viewport.canvas.CanvasRenderer.frame`: the movie is
        advanced, the counters roll over and the frame is timed by the same
        code the two windowed hosts run.
        """
        with self.sink.frame():
            # One progressive trace sample, if the quality preset asks: traced
            # and accumulated on the GPU, drawn through `frame_arguments`.
            self._progressive_pending = bool(self.sink._progressive_ray_frame())
            arguments = self.sink.frame_arguments()
            scene = arguments.pop("scene")
            view_state = arguments.pop("view_state")
            chrome = arguments.get("chrome")
            from ...render.presets import apply_to_renderer
            from ...viewport.canvas import _IDLE_GAP

            apply_to_renderer(self.renderer)
            # As the desktop canvas does: coarser in motion, full detail once the camera rests.
            now = time.perf_counter()
            if self._last_view is not None and tuple(view_state) != self._last_view:
                self._moved_at = now
            self._last_view = tuple(view_state)
            self.renderer.camera_at_rest = now - self._moved_at > _IDLE_GAP
            self.renderer.render_into(view, scene, view_state, **arguments)
        return int(len(chrome) // 6) if chrome is not None else 0


def make_app() -> Page:
    """chimol's factory for the emtk hosts: ``chimol.hosts.web.page:make_app``."""
    return Page()
