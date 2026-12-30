"""Run chimol as a desktop application, with no GUI toolkit.

What this is
------------
:func:`run` is chimol's **default** entry point. It builds the real viewer on a
``rendercanvas`` surface, wires the real command layer to the in-viewport
command line, loads whatever was named on the command line, and pumps the
canvas' loop. Nothing in this path imports a GUI toolkit
(``tests/test_viewer_is_toolkit_free.py``).

There is no second viewer and no second command set here. The window that opens
has the same :class:`~chimol.core.viewer.Viewer` and the same ``Cmd`` the
browser page runs; what differs is a canvas and five event handlers, which is
the whole point of :mod:`chimol.viewport.canvas`.

Where the pixels go
-------------------
An OS window when this machine can open one without a toolkit, which today means
the ``glfw`` backend and therefore the ``glfw`` package. Where that is missing
the offscreen canvas is used instead: every frame is still rendered, and
:func:`run` says so and draws one frame rather than blocking on a loop that can
show nothing. That distinction is reported rather than hidden, because "chimol
opened and I saw no window" is a much harder question than "chimol said it had
no windowing backend".
"""
from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from chimol.i18n import tr

__all__ = ["ChimolApp", "main", "run"]

logger = logging.getLogger(__name__)


class ChimolApp:
    """A viewer, a command layer and a window, assembled.

    Parameters
    ----------
    size : tuple of int, optional
        Window size in logical pixels.
    backend : str, optional
        A ``rendercanvas`` backend name; see
        :func:`chimol.hosts.native.canvas.canvas_module`.
    title : str, optional
        Window title.

    Attributes
    ----------
    viewer : chimol.core.viewer.Viewer
        The viewer.
    renderer : chimol.hosts.native.canvas.CanvasView
        The renderer drawing it, and the owner of the canvas.
    cmd : chimol.commands.Cmd
        The command layer, wired to the in-viewport prompt.
    """

    def __init__(
        self,
        size: tuple[int, int] = (1280, 860),
        backend: str | None = None,
        title: str = "chimol",
        **viewer_options,
    ) -> None:
        from ...commands import Cmd
        from ...core.settings.logging import configure_logging
        from .canvas import renderer_factory
        from ...core.viewer import HeadlessViewer as Viewer
        from ...ui import theme
        from ..base import ViewerHost, connect_info_panel, connect_sequence_mirror, sync_panel

        # First thing, not last: everything below may have something to say
        # about why it went wrong, and a viewer that fails before this line
        # is the one that most needs the log.
        configure_logging()

        # Before the first layout, which measures its text in the theme's face.
        theme.start()

        # viewer_options go to the Viewer as they are: an embedder whose
        # coordinates are in Angstrom passes scale_factor=1.0.
        self.viewer = Viewer(
            renderer_factory=renderer_factory(backend=backend, size=size, title=title),
            **viewer_options,
        )
        self.renderer = self.viewer.renderer
        if self.renderer is None:
            raise RuntimeError(
                f"chimol could not create a renderer: {self.viewer.renderer_error}. It needs a "
                "WebGPU adapter and, for a window, `glfw`; CHIMOL_CANVAS=offscreen renders "
                "without one."
            ) from self.viewer.renderer_error

        self.host = ViewerHost(self.viewer)
        self.cmd = Cmd(self.host)
        # The host replays scripts and demos through the same command layer a
        # typed line takes; without this `demo` reports that the host cannot
        # run scripts, which is what it did before `run_demo` existed here.
        self.host.cmd = self.cmd
        self._sync_panel = sync_panel
        self.host.on_objects_changed = self.sync_panel

        gui = self.renderer._internal_gui
        gui.visible = True
        gui.sequence_visible = True
        gui.set_run_command(self.cmd.do)
        # The stride and averaging cells in the mouse block. The block is drawn
        # by the chrome, which every host shares; the callback is the host's to
        # connect. Without it a click on `Avg` changes the number in the panel
        # and no smoothing is applied.
        gui.on_playback_change = self._apply_playback_settings
        gui.command_line.completions = self._completions
        self.cmd.set_message_callback(gui.command_line.append_message)
        self.cmd.set_error_callback(gui.command_line.append_error)
        self.host.on_error = gui.command_line.append_error
        gui.on_select = self._on_select
        # And the other direction: a pick in the viewport highlights the strip.
        connect_sequence_mirror(self.viewer, gui)
        connect_info_panel(gui, self.viewer, self.cmd)
        # The `chrome` stage of the boot (`chimol.boot`): the menus are built
        # from what the plugins registered, so it runs after they have. The
        # order used to be whatever the constructors happened to do, and the
        # Preset menu came up empty the first time its section belonged to a
        # plugin.
        record = getattr(self.cmd, "boot", None)
        if record is not None:
            def _chrome() -> str:
                self._install_menus(gui)
                return tr("{menus} menus, {toolbar} toolbar rows").format(
                    menus=len(gui.menubar), toolbar=len(gui.toolbar))

            record.add("chrome", _chrome)
        else:
            self._install_menus(gui)
        # Open and Save are the **in-viewport** file dialog -- one code path
        # for every host, drawn by the engine like the menus are: a browser
        # cannot spawn the process a system dialog needs. These two hooks are
        # every route a file choice takes: `load` with no path, and a menu
        # entry carrying a ``file_prompt``.
        self.host.on_open_structure = self._open_structure_dialog
        gui.on_file_prompt = self._on_file_prompt
        # Remember where the user put the windows. `enable_persistence` both
        # loads the saved layout and starts saving changes (a drag or a resize
        # calls `persist_windows` on its own), and it is deliberately opt-in so
        # that a bare panel built by a test never reads -- or on the first drag
        # rewrites -- the preferences of whoever runs the suite.
        self._apply_display_scale(gui)
        gui.enable_persistence()
        self.sync_panel()
        # The object list is a *view* of the objects, and the viewer now says
        # when they change. Consumed, not dispatched -- see
        # `core/model/objects.py` -- through the rule the three hosts
        # share.
        from ..base import consume_object_changes

        consume_object_changes(self.cmd, self.viewer, self.sync_panel)

    def _apply_display_scale(self, gui) -> None:
        """Pick a chrome scale for this display, unless the user set one.

        The chrome is drawn at the device pixel ratio, so on a HiDPI screen the
        effective magnification is ``ratio * ui_scale``; text is crisp only when
        that lands on a whole number. On an ordinary display and on a clean 2x
        one the answer is 1.0 -- the size the glyph atlas was baked at -- and
        only a fractional ratio needs a correction.

        Deliberately skipped when the configuration already differs from the
        default: guessing over a value somebody chose is worse than not
        guessing at all.

        Parameters
        ----------
        gui : chimol.ui.gui.InternalGui
            The chrome to scale.
        """
        from ...core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

        section = _DISPLAY_CONFIG.get("layout")
        current = section.get("ui_scale") if isinstance(section, dict) else None
        if current is not None and abs(float(current) - gui.DEFAULT_UI_SCALE) > 1e-6:
            return          # the user has an opinion; leave it alone

        ratio = 1.0
        for source in (self.renderer, getattr(self.renderer, "_canvas", None)):
            getter = getattr(source, "get_pixel_ratio", None) or getattr(source, "_ratio", None)
            if callable(getter):
                try:
                    ratio = float(getter()) or 1.0
                    break
                except Exception:  # noqa: BLE001 - a guess is not worth a frame
                    continue
        wanted = gui.suggest_ui_scale(ratio)
        if abs(wanted - float(gui.ui_scale)) > 1e-6:
            logger.info(
                "chimol: display pixel ratio %.3g, chrome scale %.3g", ratio, wanted
            )
            gui.set_ui_scale(wanted)

    # -- the chrome ----------------------------------------------------------

    def _open_structure_dialog(self) -> None:
        """Open the in-viewport file dialog and load what it returns.

        What ``load`` with no path calls on this host, and therefore what
        File ▸ Open and the toolbar's Open button reach. The dialog and its
        wiring are shared with the other two hosts
        (:mod:`chimol.ui.dialogs.prompts`), so the chooser is the same
        wherever the viewer is running.
        """
        from ...ui.dialogs.prompts import open_structure_dialog

        open_structure_dialog(
            self.renderer._internal_gui, self.cmd, start_dir=self._last_open_dir(),
        )

    def _on_file_prompt(self, line: str, mode: str, title: str,
                        name_filter: str) -> None:
        """Ask the in-viewport dialog for one file and run the entry's command."""
        from ...ui.dialogs.prompts import file_prompt

        file_prompt(
            self.renderer._internal_gui, self.cmd, line, mode, title, name_filter,
            start_dir=self._last_open_dir(),
        )

    def _last_open_dir(self) -> str:
        """Where a file dialog opens: the active object's directory, or home.

        A viewer's file choices cluster -- one session loads from one project
        folder -- so the folder the current structure came from is the best
        first guess anyone has.
        """
        try:
            active = self.host.viewer.get_active_object_id()
            entry = self.host.viewer.objects.get(str(active)) if active else None
            source = getattr(entry, "source_path", None) if entry else None
            if source:
                parent = Path(source).expanduser().parent
                if parent.is_dir():
                    return str(parent)
        except Exception:  # noqa: BLE001 - a guess is not worth a failure
            pass
        return str(Path.home())

    def _install_menus(self, gui) -> None:
        """Put the menu bar and the toolbar into the viewport.

        Both are plain tables (:mod:`chimol.ui.menus.bar`), and every entry is
        a command line, so the same bar works here and in a browser -- and a
        press is echoed at the prompt exactly like a typed one.

        Parameters
        ----------
        gui : chimol.ui.gui.InternalGui
            The in-viewport chrome to install them into.
        """
        from ...ui.menus.bar import TOOLBAR, menu_bar

        gui.menubar = [(title, entries) for title, entries in menu_bar() if entries]
        gui.toolbar = list(TOOLBAR)

    def _apply_playback_settings(self, stride: int, average: int) -> None:
        """Apply the stride and averaging window chosen in the mouse block.

        Parameters
        ----------
        stride : int
            Play every Nth frame.
        average : int
            Frames to average over; 0 or 1 is off.
        """
        try:
            self.viewer.set_frame_step(int(stride))
            self.viewer.set_trajectory_smoothing(int(average))
            self.viewer.update()
        except Exception:  # noqa: BLE001 - a playback setting is not worth a crash
            logging.getLogger(__name__).debug(
                "could not apply playback settings", exc_info=True
            )

    def sync_panel(self) -> None:
        """Re-read the object list into the in-viewport panel."""
        gui = self.renderer._internal_gui
        self._sync_panel(self.viewer, gui)
        # And the info panel's text, which nothing else in this host produced.
        self.host.update_system_info()
        try:
            gui.selecting = str(self.viewer.selection_mode)
        except Exception:
            pass
        self.renderer.update()

    def _completions(self, line: str, cursor: int):
        """Complete a command name or an argument, as the console does.

        Parameters
        ----------
        line : str
            The whole prompt line.
        cursor : int
            Caret position within it.

        Returns
        -------
        list of str
        """
        from ...commands import completion

        head = line[:cursor].lstrip()
        parts = [p for p in head.replace(",", " ").split() if p]
        if not parts or (len(parts) == 1 and not head.endswith((" ", ","))):
            prefix = (parts[0] if parts else "").lower()
            return [n for n in completion.command_names(self.cmd) if n.startswith(prefix)]
        prefix = "" if head.endswith((" ", ",")) else parts[-1].lower()
        pool = completion.argument_pool(parts[0], self.cmd)
        return [item for item in pool if item.lower().startswith(prefix)]

    def _on_select(self, name: str, indices, additive: bool) -> None:
        """Turn a sequence-strip selection into the viewer's own selection.

        Parameters
        ----------
        name : str
            The object the strip row belongs to.
        indices : iterable of int
            Residue columns.
        additive : bool
            Whether the selection adds to what is there.
        """
        # The strip names the row by its object *id* when it has one and by
        # its label otherwise; the shared resolver tries both.
        from ..base import apply_sequence_selection

        apply_sequence_selection(self.viewer, name, indices, additive)

    # -- running -------------------------------------------------------------

    def load(self, paths: str | Iterable[str]) -> int:
        """Load structures, through the same command a user would type.

        Parameters
        ----------
        paths : str or iterable of str
            One path, or several. A bare string is treated as a single path --
            a string *is* an iterable of characters, so without this
            ``load("x.pdb")`` quietly tries to load ``"x"``, then ``"."``, then
            ``"p"``, and reports six failures for one file. It logs rather than
            raises, so the mistake looks like a broken file instead of a
            misused signature.

        Returns
        -------
        int
            How many loaded.
        """
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        loaded = 0
        for path in paths:
            try:
                self.cmd.do(f"load {path}")
            except Exception as exc:  # noqa: BLE001 - one bad file, not the session
                logger.error("chimol could not load %s: %s", path, exc)
                continue
            loaded += 1
        return loaded

    def offer_display_defaults(self):
        """Ask (in the viewport) whether to take the shipped display defaults.

        Once per start, when the user's display settings differ from the ones
        this version ships with and they have not opted out of the question:
        :func:`chimol.ui.dialogs.display_defaults.offer_package_display_defaults`.
        :func:`run` asks it for the interactive window, and an embedder asks it
        when its surface is first shown; a test or a capture never does.

        Returns
        -------
        chimol.ui.dialogs.choice.ChoiceDialog or None
            The question now showing, or ``None`` when there is nothing to ask.
        """
        from ...ui.dialogs.display_defaults import offer_package_display_defaults

        try:
            view_width = float(self.renderer.width())
        except Exception:  # noqa: BLE001 - a canvas without a size yet
            view_width = None
        return offer_package_display_defaults(
            self.renderer._internal_gui, view_width=view_width
        )

    def is_interactive(self) -> bool:
        """Whether this window can actually be looked at and driven.

        Returns
        -------
        bool
            ``False`` on the offscreen canvas, which renders every frame and
            shows none.
        """
        return bool(self.renderer.is_interactive())

    def draw_frame(self):
        """Render one frame now.

        Returns
        -------
        object
            The offscreen canvas returns the image; a window returns ``None``.
        """
        return self.renderer.draw_frame()

    def run(self) -> None:
        """Show the window and pump its loop until it closes."""
        self.renderer.run()

    def close(self) -> None:
        """Close the window."""
        self.renderer.close()


def run(
    paths: Sequence[str] = (),
    size: tuple[int, int] = (1280, 860),
    backend: str | None = None,
    once: bool = False,
    commands: Sequence[str] = (),
) -> int:
    """Open chimol's desktop window and run it.

    Parameters
    ----------
    paths : sequence of str, optional
        Structures to load at start-up.
    size : tuple of int, optional
        Window size in logical pixels.
    backend : str, optional
        A ``rendercanvas`` backend name. ``None`` picks a windowing backend if
        one is installed and the offscreen canvas otherwise.
    once : bool, optional
        Build everything, render **one** frame and return, instead of entering
        the event loop. This is what ``--check`` runs: it exercises the whole
        default path -- the viewer, the command layer, the panel, the shaders --
        in a process that then exits, which is the only way a guard test can
        assert that the default entry point never imports a toolkit.
    commands : sequence of str, optional
        Command lines to run after the structures are loaded (``-c``), as if
        typed: how an application built on chimol opens its own panel.

    Returns
    -------
    int
        A process exit code: ``0`` when the window ran, ``1`` when chimol could
        not build a renderer at all.
    """
    try:
        app = ChimolApp(size=size, backend=backend)
    except Exception as exc:  # noqa: BLE001 - report, do not traceback at a user
        logger.error("chimol could not start: %s", exc)
        return 1

    app.load(paths)
    # `-c` lines, as if typed after the load. They were parsed and documented
    # and then never run: `chimol -c "agent on"` opened a window that did not
    # listen, and said nothing.
    for line in commands:
        app.cmd.do(line)

    if once:
        app.draw_frame()
        logger.info("chimol rendered one frame and is exiting (--check)")
        app.close()
        return 0

    if not app.is_interactive():
        # Starting chimol means opening a window. Falling back to the offscreen
        # canvas here would "succeed" by rendering one frame into a buffer
        # nobody can see and exiting 0 -- which is indistinguishable, from the
        # outside, from a window that opened and closed instantly. So this is
        # an error, and it names the one thing that fixes it.
        #
        # The offscreen canvas is still reachable, deliberately and only when
        # asked for: `--backend offscreen`, `CHIMOL_CANVAS=offscreen`, or
        # `--check`. Those are the paths the tests use.
        app.close()
        logger.error(
            "chimol has no toolkit-free windowing backend, so there is no "
            "window to open. Install `glfw` (it is declared in pixi.toml and "
            "pyproject.toml), or use `--backend offscreen` if you meant to "
            "render without one."
        )
        return 1

    app.offer_display_defaults()
    app.run()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse a command line and :func:`run`.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments after the program name; ``sys.argv[1:]`` by default.

    Returns
    -------
    int
        A process exit code.
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="chimol",
        description="chimol's molecular viewer, without a GUI toolkit.",
    )
    parser.add_argument("paths", nargs="*", help="structure files to load")
    parser.add_argument(
        "--backend",
        default=None,
        help=(
            "rendercanvas backend to draw on (glfw, offscreen, ...); a "
            "windowing one is used when installed, offscreen otherwise"
        ),
    )
    parser.add_argument(
        "--size",
        default=None,
        help="window size as WIDTHxHEIGHT, e.g. 1280x860",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="build everything, render one frame and exit; opens no loop",
    )
    parser.add_argument(
        "-c", "--command",
        action="append",
        default=[],
        help="a command to run after loading, as if typed; repeatable",
    )
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))

    size = (1280, 860)
    if args.size:
        try:
            width, height = (int(part) for part in str(args.size).lower().split("x"))
            size = (width, height)
        except ValueError:
            parser.error(f"--size must look like 1280x860, not {args.size!r}")

    # basicConfig only where nothing has configured the root logger yet --
    # configure_logging adds chimol's file and decides its own console, and a
    # root handler here means non-chimol libraries also reach the screen
    # exactly once.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    from ...core.settings.logging import configure_logging  # noqa: PLC0415

    configure_logging()
    return run(
        paths=args.paths, size=size, backend=args.backend, once=bool(args.check),
        commands=args.command,
    )
