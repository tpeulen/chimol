"""The application around the viewer, with no toolkit in it.

What a host actually is
-----------------------
``Cmd`` drives a *viewer* -- sixty-seven of :class:`~chimol.core.viewer.Viewer`'s
methods -- and reaches past it to the surrounding application for a short,
countable list: loading a file, refreshing the object list, going full screen,
closing.

:class:`ViewerHost` is that role and nothing else. The desktop window, the
browser page and the notebook all run it, so there is one answer to "what does
``load`` do?" rather than one per host.

It is deliberately **not** a stand-in that swallows everything. An earlier
version answered every attribute with a no-op, and ``load`` then reported
success while registering nothing -- the command delegates the actual read to
the host, and a host that silently accepts it produces a viewer with no objects
and no error.
"""
from __future__ import annotations

import contextlib
import logging
import pathlib
import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from chimol.i18n import tr

__all__ = [
    "HostServices",
    "ViewerHost",
    "connect_info_panel",
    "connect_sequence_mirror",
    "consume_object_changes",
    "mirror_selection_in_sequence",
    "panels_animating",
    "sync_panel",
]


logger = logging.getLogger(__name__)


#: Shortest gap between progress repaints, in seconds. A bar that updates
#: fifteen times a second reads as continuous; one that updates per record
#: spends the load drawing itself.
_PROGRESS_REDRAW_INTERVAL = 1.0 / 15.0


@runtime_checkable
class HostServices(Protocol):
    """What the engine asks of a host: the toolkit-side services, as one contract.

    Every host (``hosts/native/app.py``, ``hosts/web/page.py``) is a
    :class:`ViewerHost` and so provides these;
    the command layer and the plugins reach the host through ``cmd.window`` /
    ``api.host`` and may rely on exactly this. Optional hooks (``on_open_
    structure``, ``on_open_fps_editor``, ``edit_demo_script``) are looked up
    with ``getattr`` -- a host without a script editor is not broken.
    """

    viewer: Any
    cmd: Any

    def load_structure_from_path(self, path, *, name: str | None = None) -> str: ...
    def refresh_objects(self) -> None: ...
    def set_object_visible(self, object_id, visible: bool) -> None: ...
    def select_object(self, object_id) -> None: ...
    def update_sequence_view(self, object_id=None) -> None: ...
    def run_script_text(self, text: str) -> None: ...
    def run_demo(self, key: str) -> None: ...
    def isFullScreen(self) -> bool: ...  # noqa: N802
    def showFullScreen(self) -> None: ...  # noqa: N802
    def showNormal(self) -> None: ...  # noqa: N802
    def close(self) -> None: ...


class ViewerHost:
    """The application the command layer reaches past the viewer for.

    The default :class:`HostServices` implementation, and the wiring every
    host shares.

    Parameters
    ----------
    viewer : chimol.core.viewer.Viewer
        The viewer this host owns.
    """

    def __init__(self, viewer) -> None:
        self.viewer = viewer
        #: Embedders may keep structure loading quiet while retaining the same
        #: reader, scene construction and object-change notifications.
        self.show_load_info = True
        #: Called after anything that changes the object list, so the host can
        #: re-read it into the in-viewport panel.
        self.on_objects_changed: Callable[[], None] | None = None
        #: The command layer, set by whoever builds it. Scripts and demos are
        #: replayed through this, so they take exactly the route a typed line
        #: takes -- which is what keeps a demo an honest demonstration.
        self.cmd = None
        #: Where a demo's failure is reported: the command line's error channel.
        self.on_error: Callable[[str], None] | None = None

    # -- what the commands actually call -------------------------------------

    @contextlib.contextmanager
    def _reporting(self, title: str, *, cancellable: bool = False):
        """Show the modal progress overlay for the duration of a block.

        Yields a ``report(fraction, message)`` callable. The overlay is torn
        down in a ``finally``: an exception mid-load must not leave a scrim
        over a viewport that no longer has anything to wait for, which would
        be a hang with no way out.

        Parameters
        ----------
        title : str
            What is happening, shown as the heading.
        cancellable : bool, optional
            Offer a Cancel button. Only pass this when the caller actually
            polls ``overlay.cancelled`` -- a button that does nothing is worse
            than none.

        Yields
        ------
        callable
            ``report(fraction=None, message=None)``. Safe to call when there is
            no chrome at all, which is the headless case.
        """
        overlay = self._progress_overlay()
        if overlay is None:
            yield lambda *_args, **_kwargs: None
            return

        overlay.begin(title, cancellable=cancellable)
        self._redraw()
        try:
            last_drawn = [0.0]

            def report(fraction=None, message=None):
                overlay.update(fraction, message)
                # Drawn synchronously: the load holds the thread, so nothing
                # else is going to pump a frame before it finishes. Without
                # this the bar would only ever be painted once, at the end,
                # which is the same as not having one.
                #
                # Throttled, because a frame is not free -- for a large scene
                # it is tens of milliseconds -- and a caller reporting per
                # record would otherwise spend the whole load redrawing the
                # thing that says how the load is going.
                now = time.monotonic()
                if now - last_drawn[0] < _PROGRESS_REDRAW_INTERVAL:
                    return
                last_drawn[0] = now
                self._redraw()

            yield report
        finally:
            overlay.end()
            self._redraw()

    def _progress_overlay(self):
        """The chrome's progress overlay, or ``None`` when there is no chrome."""
        gui = self.viewer.gui
        return getattr(gui, "progress", None)

    def _redraw(self) -> None:
        """Paint one frame now, if the host can."""
        renderer = self.viewer.renderer
        for name in ("draw_frame", "update"):
            method = getattr(renderer, name, None)
            if callable(method):
                try:
                    method()
                except Exception:  # noqa: BLE001 - a frame is not worth the load
                    logger.debug("could not redraw during progress", exc_info=True)
                return

    def load_structure_from_path(self, path, *, name: str | None = None) -> str:
        """Read a structure file and register it as an object.

        Parameters
        ----------
        path : str or pathlib.Path
            A file to read.
        name : str, optional
            Object name; the file's stem otherwise.

        Returns
        -------
        str
            The new object's id.

        Raises
        ------
        ValueError
            If the file yields no coordinates. Raised rather than swallowed:
            a ``load`` that reports success and shows nothing is the single
            most expensive failure mode this host has.
        """
        from ..io.structure import load_structure_payload, structure_factory

        source = pathlib.Path(str(path))
        label = str(name or source.stem or "molecule")

        # Reading a structure is the longest thing chimol does without saying
        # anything -- seconds for an integrative model -- so it reports. The
        # steps are named rather than numbered because the fractions are a
        # guess and the *names* are not: what takes the time is the read and
        # the scene build, in that order.
        with self._reporting(tr("Opening {name}").format(name=source.name)) as report:
            report(0.05, tr("reading the file"))
            structure, payload = load_structure_payload(
                source, structure_factory=structure_factory()
            )

            report(0.55, tr("building the scene"))
            if structure is not None:
                # The one route a full ``Structure`` takes in: it also lays the
                # deposited secondary structure on, which ``set_structure``
                # alone does not.
                object_id = self.viewer.add_structure(
                    structure, name=label, source_path=str(source)
                )
                self.viewer.set_active_object(object_id)
            else:
                if payload is None or payload.coords is None or not len(payload.coords):
                    raise ValueError(f"no coordinates in {source.name}")
                # An mmCIF or RMF is *routed* to its own reader, which read it;
                # anything else here means the injected reader gave up.
                if structure_factory() is not None and getattr(
                    payload, "reader", "pdb"
                ) not in ("mmcif", "rmf"):
                    self.report_degraded_load(source)
                entry = self.viewer.create_object(name=label, source_path=str(source))
                object_id = entry.object_id
                self.viewer.set_active_object(object_id)
                # `apply_payload` is the viewer's documented single route from a
                # file in: it is what builds the residues, the CA trace and the
                # secondary structure a cartoon needs. Going in through
                # `set_structure` instead is how a structure arrives as bare
                # points and every feature keyed on atom identity degrades
                # silently.
                self.viewer.apply_payload(payload, object_id=object_id)
            report(0.95, tr("listing the objects"))
            self.refresh_objects()
        # Show what just arrived. A structure carries facts nobody can read off
        # the picture -- how many atoms, its radius of gyration, which chains --
        # and the moment they are wanted is the moment it appears. Left
        # *unpinned*, so a click anywhere puts it away again; only the Info
        # button pins it open.
        if self.show_load_info:
            try:
                self.viewer.set_system_info_text(self.system_info_text())
                self.viewer.set_system_info_visible(True)
            except Exception:  # noqa: BLE001 - a panel is not worth the load
                logger.debug("could not show the system info", exc_info=True)
        return object_id

    def report_degraded_load(self, path, exc: BaseException | None = None) -> None:
        """Say that the structure reader gave up on *path*, and why.

        The built-in parser recovers the backbone, secondary structure and
        hetero atoms on its own, so this costs metadata rather than the
        picture. It is still worth saying: a bare "reader unavailable" leaves
        nobody able to act, which is why the cause is quoted when it is known.

        Parameters
        ----------
        path : str or pathlib.Path
            File that fell back to the built-in parser.
        exc : BaseException, optional
            Why the reader failed on this file, when that is known.
        """
        if exc is not None:
            reason = f": {type(exc).__name__}: {exc}"
        else:
            reason = " (the structure reader failed; see the log)"
        message = (
            f"{pathlib.Path(str(path)).name} loaded with the built-in parser{reason}. "
            "The cartoon, secondary structure and hetero atoms are recovered "
            "from the file, but sequence metadata and the radius of gyration "
            "are not available."
        )
        logger.warning(message)
        if self.on_error is not None:
            try:
                self.on_error(message)
            except Exception:  # noqa: BLE001 - the log above always has it
                logger.debug("could not report the degraded load", exc_info=True)

    def refresh_objects(self) -> None:
        """Tell the host the object list changed."""
        if self.on_objects_changed is not None:
            self.on_objects_changed()

    def set_object_visible(self, object_id, visible: bool) -> None:
        """Show or hide an object, then refresh the panel.

        Parameters
        ----------
        object_id : str
            The object to show or hide.
        visible : bool
            Whether it is drawn.
        """
        self.viewer.set_object_visible(object_id, bool(visible))
        self.refresh_objects()

    def select_object(self, object_id) -> None:
        """Make an object current in the host's panel.

        Parameters
        ----------
        object_id : str
            The object that became current.
        """
        self.refresh_objects()

    def update_sequence_view(self, object_id=None) -> None:
        """Rebuild the sequence strip.

        Parameters
        ----------
        object_id : str, optional
            Not used: the strip is rebuilt from the whole object list.
        """
        self.refresh_objects()

    def system_info_text(self) -> str:
        """What the info panel says about the loaded system.

        The panel draws nothing without text, so a host that does not produce
        it has an Info button that looks broken.

        Returns
        -------
        str
            One block of lines, or a sentence saying nothing is loaded.
        """
        viewer = self.viewer
        active = viewer.get_active_object_id()
        entry = None
        for candidate in viewer.list_objects():
            if candidate.get("id") == active:
                entry = candidate
                break
        if entry is None:
            return tr("(no system loaded)")

        lines = [tr("System: {name}").format(name=entry.get("name", "?"))]
        seq_codes, res_names = viewer.get_sequence_arrays(active)
        residues = None
        for source in (seq_codes, res_names):
            if source is not None:
                residues = len(source)
                break
        # Atoms and the radius of gyration, from the active object's own
        # coordinates. `get_atom_sphere_data` takes no object id -- it is always
        # the active one -- and passing one positionally raises, which is how
        # the atom count went missing without anything being logged.
        try:
            positions, _colours, _radii = viewer.get_atom_sphere_data()
        except Exception:  # noqa: BLE001 - not every object has atoms
            positions = None
        if positions is not None and len(positions):
            lines.append(tr("Atoms: {count}").format(count=len(positions)))
            # Computed rather than read off the structure: the built-in PDB
            # parser is used whenever the core Structure is unavailable, and it
            # says so ("no radius of gyration"). The definition is the same
            # either way, and the coordinates are right here.
            import numpy as np  # noqa: PLC0415

            coords = np.asarray(positions, dtype=float)
            # Back to Angstrom. These are **scene** coordinates:
            # `(xyz - object_centre) * scale_factor`, and the factor is 10 by
            # default -- so a radius of gyration taken straight off them reads
            # 162 A for T4 lysozyme, which is ten times the real 16 A and just
            # plausible enough to be believed.
            scale = float(getattr(viewer, "_scale_factor", 1.0)) or 1.0
            centre = coords.mean(axis=0)
            r_g = float(np.sqrt(((coords - centre) ** 2).sum(axis=1).mean())) / scale
            lines.append(tr("Radius of gyration: {r_g:.1f} A").format(r_g=r_g))
        if residues is not None:
            lines.append(tr("Residues: {count}").format(count=residues))
        try:
            chains = viewer.get_chain_ids(active)
            if chains is not None and len(chains):
                unique = sorted({str(c) for c in chains})
                lines.append(tr("Chains: {count} ({chains})").format(
                    count=len(unique), chains=", ".join(unique)))
        except Exception:  # noqa: BLE001
            pass
        # Whatever else this object is. A map and a trajectory are the two
        # things whose *content* is not visible from the atom counts, and they
        # are exactly what someone opens the panel to check.
        try:
            grid = viewer.get_volume(active)
        except Exception:  # noqa: BLE001 - not a map
            grid = None
        if grid is not None:
            shape = getattr(grid, "shape", None)
            step = getattr(grid, "step", None)
            if shape is not None:
                lines.append(tr("Map: {shape}").format(shape="x".join(str(int(n)) for n in shape)))
            if step is not None:
                lines.append(tr("Step: {step}").format(step="/".join(f"{float(v):.3g}" for v in step)))
            try:
                low, high = grid.value_range()
                lines.append(tr("Values: {low:.4g} to {high:.4g}").format(low=low, high=high))
            except Exception:  # noqa: BLE001
                pass
            try:
                levels = viewer.get_volume_levels(active)
                if levels:
                    lines.append(tr("Levels: {levels}").format(
                        levels=", ".join(f"{float(v):.4g}" for v in levels)))
            except Exception:  # noqa: BLE001
                pass
        try:
            frames = int(viewer.get_frame_count(active))
            if frames > 1:
                current = int(viewer.get_active_frame_index(active)) + 1
                lines.append(tr("Frames: {current} / {total}").format(current=current, total=frames))
        except Exception:  # noqa: BLE001 - not a trajectory
            pass

        path = entry.get("source_path")
        if path:
            lines.append(tr("File: {path}").format(path=path))
        return "\n".join(lines)

    def update_system_info(self) -> None:
        """Refresh the info panel's text, when it is showing the system.

        Left alone while a *listing* owns the panel: `help` writes there too,
        and refreshing over it would wipe the answer the user just asked for.
        """
        gui = self.viewer.gui
        if getattr(gui, "_info_items", None):
            return
        try:
            self.viewer.set_system_info_text(self.system_info_text())
        except Exception:  # noqa: BLE001 - the panel is not worth a frame
            logger.debug("could not build the system info", exc_info=True)

    # -- scripts and demos ---------------------------------------------------

    def run_script_text(self, text: str) -> None:
        """Run chimol script text, one command per line.

        The rule ``@file`` uses: blank lines and ``#`` comments skipped, every
        other line handed to the command layer.

        Parameters
        ----------
        text : str
            The script.
        """
        run = getattr(self, "run_command", None)
        if not callable(run) and self.cmd is None:
            # Loudly. A host that forgot `host.cmd = cmd` used to run a demo
            # as a silent no-op -- the menu worked, the command "worked", and
            # the scene did not change.
            self._report("this host has no command layer to run a script with")
            return
        for line in str(text).splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if callable(run):
                run(stripped)
            else:
                self.cmd.do(stripped)

    def run_demo(self, key: str) -> None:
        """Run a shipped demo script by name.

        It lives on the host base because the ``demo`` command asks the *host*
        for ``run_demo`` and reports "this host cannot run demo scripts" when
        it is missing: every host has to have it.

        The whole body is reading a file, rewriting the loader lines, and
        replaying them through the command layer.

        Parameters
        ----------
        key : str
            A demo name from ``demo_catalog.DEMOS``.
        """
        from ..plugins.demos.catalog import read_demo, resolve_structure
        from ..plugins.demos.material import DemoDataUnavailable

        text = read_demo(key)
        if not text:
            self._report(f"demo: no demo named {key!r}")
            return

        # A demo says `load 148l.pdb` so it reads like something a person would
        # type; the name is resolved here so that works from any working
        # directory. Every command whose first argument names a shipped file
        # belongs in this tuple -- `load_traj` was once missed, and the demo
        # then failed on a file sitting right there.
        loaders = ("load", "load_traj")
        lines = []
        for line in text.splitlines():
            stripped = line.strip()
            verb, _, rest = stripped.partition(" ")
            if verb in loaders and rest.strip() and "," not in stripped:
                try:
                    lines.append(f"{verb} " + resolve_structure(rest.strip()))
                except DemoDataUnavailable as exc:
                    # One demo's material is computed rather than shipped, so it
                    # can fail for a reason no file error explains. Say the
                    # reason: "cannot read file" sends the reader looking for a
                    # download that was never meant to exist.
                    self._report(f"demo: {exc}")
                    return
            else:
                lines.append(line)

        # Start from an empty viewer: without this each demo adds its structure
        # to the last one's, and by the seventh the scene is a pile of seven
        # molecules demonstrating nothing. A demo is a *scene*, not an increment.
        self.run_script_text("delete all\n" + "\n".join(lines))

    def _report(self, message: str) -> None:
        """Send a message to whatever is listening, or to the log.

        Parameters
        ----------
        message : str
            What to say.
        """
        sink = getattr(self, "on_error", None)
        if callable(sink):
            sink(message)
        else:
            logger.warning("%s", message)

    def isFullScreen(self) -> bool:  # noqa: N802
        """Whether the window is full screen."""
        return False

    def showFullScreen(self) -> None:  # noqa: N802
        """Go full screen."""

    def showNormal(self) -> None:  # noqa: N802
        """Leave full screen."""

    def close(self) -> None:
        """Close the window."""


def consume_object_changes(cmd, viewer, resync) -> object:
    """Call *resync* after any command that changed the object list.

    The rule, written once, for the hosts that each have their own view of the
    list: the desktop window, the browser and the notebook. Each consumes; none
    is dispatched to. See :mod:`~chimol.core.model.objects` for why that
    direction.

    It covers the commands that create objects without loading a file
    (``load_map``, ``molmap``, ``create``, ``delete``) too, so a density map
    appears in the object list without the command having to say so.

    Parameters
    ----------
    cmd : chimol.commands.command.Cmd
        The command layer; every route through the viewer ends there.
    viewer : chimol.core.viewer.Viewer
        Read for :meth:`~chimol.core.viewer.Viewer.objects_revision`.
    resync : callable
        Called with no arguments when the revision moved.

    Returns
    -------
    object
        The observer, so a caller can remove it again.
    """
    seen: dict[str, int | None] = {"revision": None}

    def observer(_line: str) -> None:
        try:
            revision = int(viewer.objects_revision())
        except Exception:  # noqa: BLE001 - a stale view beats a broken command
            return
        if revision != seen["revision"]:
            seen["revision"] = revision
            resync()

    cmd.add_command_observer(observer)
    return observer



def grouped_display_order(objects: list) -> list:
    """Order objects so each group's members are contiguous.

    A group's block goes where its *first* member sits in the registry, and
    within the block the members keep their registry order. Ungrouped objects
    keep their positions. Nothing is reordered in the viewer -- this is only
    how the rows are laid out, so ``order`` still means what it says.

    Shared by all hosts, because it is a fact about *lists*, not about windows.

    Parameters
    ----------
    objects : list of dict
        Entries as returned by ``Viewer.list_objects``.

    Returns
    -------
    list of dict
        The same entries, reordered for display.
    """
    blocks: list[tuple] = []
    index: dict = {}
    for obj in objects:
        group = obj.get("group")
        if not group:
            blocks.append((None, [obj]))
            continue
        slot = index.get(group)
        if slot is None:
            index[group] = len(blocks)
            blocks.append((group, [obj]))
        else:
            blocks[slot][1].append(obj)
    return [obj for _group, members in blocks for obj in members]


def panels_animating(gui) -> bool:
    """Whether any chrome panel asks for continuous frames (``animating()``).

    A panel that runs long work beside the frame loop -- an
    :mod:`emtk.tasks` task polled from its ``draw`` -- answers ``True`` while
    the work is running. A host without threads (the page) must keep drawing
    then, or the work only advances when the pointer moves.
    """
    panels = getattr(gui, "panels", None) or {}
    for panel in list(panels.values()):
        hook = getattr(panel, "animating", None)
        try:
            if callable(hook) and hook():
                return True
        except Exception:  # noqa: BLE001 - a broken panel asks for nothing
            continue
    return False


def sync_panel(viewer, gui) -> None:
    """Mirror the viewer's objects and sequences into the in-viewport panel.

    The panel is a *view* of the object list, so it is fed from the list rather
    than kept in step by hand.

    Parameters
    ----------
    viewer : chimol.core.viewer.Viewer
        The viewer to read from.
    gui : chimol.ui.gui.InternalGui
        The panel to fill, in place.
    """
    from ..ui.gui import GuiRow, SequenceRow

    rows = [GuiRow(name="all", is_header=True)]
    sequences = []
    seen_groups: set[str] = set()
    for entry in grouped_display_order(viewer.list_objects()):
        name = str(entry.get("name") or entry.get("id"))
        # Groups are rows, and a closed one stands for its members. A flat list
        # is thirty-four rows for a labelling network that has two things in it.
        group = entry.get("group")
        if group:
            is_open = bool(entry.get("group_open", True))
            if group not in seen_groups:
                seen_groups.add(group)
                rows.append(GuiRow(name=str(group), is_group=True, group_open=is_open))
            if not is_open:
                continue
        visible = bool(entry.get("visible", True))
        rows.append(GuiRow(
            name=name, enabled=visible,
            indent=1 if group else 0,
            image=_volume_thumbnail(viewer, entry.get("id")),
        ))
        # Hiding an object hides its sequence with it: the strip describes what
        # is on screen, and a row for something invisible is a row you cannot
        # relate to anything.
        if not visible:
            continue
        codes, numbers, colours, chains = _sequence_of(viewer, entry.get("id"))
        if codes:
            sequences.extend(
                sequence_rows_for_object(
                    entry.get("id"), name, codes, numbers, colours, chains, SequenceRow
                )
            )
    # PyMOL pins the `sele` selection object to the bottom of its object list,
    # below every real object and the `all` header.
    # Its eye needs a *state*, not a constant: it hides the atoms the selection
    # covers, so a row that always reads "shown" repeats the hide on the next
    # click instead of undoing it.
    try:
        sele_shown = bool(viewer.selection_is_visible())
    except Exception:  # noqa: BLE001 - a viewer without the query
        sele_shown = True
    rows.append(GuiRow(name="sele", enabled=sele_shown, is_selection=True))
    # And the measurements below that. A `distance` **is an object** in PyMOL --
    # it has a name, a row and an on/off switch, and that switch is the only way
    # to put one away without deleting it.
    rows.extend(_measurement_rows(viewer, GuiRow))
    gui.set_rows(rows)
    # The strip follows `seq_view`, the setting `set` and the View menu both
    # write, so the two cannot disagree about whether it is shown.
    try:
        from ..core.settings.registry import get_setting

        gui.sequence_visible = bool(get_setting("seq_view"))
    except Exception:  # noqa: BLE001 - a registry without the setting
        gui.sequence_visible = True
    gui.set_sequences(sequences)


def mirror_selection_in_sequence(viewer, gui, object_id, indices) -> None:
    """Show the viewer's residue selection in the sequence strip.

    The viewer's selection is the single source of truth and the strip
    mirrors it -- that is what makes a click on empty space clear the strip's
    highlight too: the miss already emptied the selection, and the strip has
    no idea of its own to keep. Do not rebuild the whole panel on a release
    instead: that resets the highlight it means to show **and closes every
    menu the press has just opened** (``set_rows`` dismisses menus). One
    mirror, for every host.

    Parameters
    ----------
    viewer : chimol.core.viewer.Viewer
        The viewer whose renderer draws the strip.
    gui : chimol.ui.gui.InternalGui
        The panel holding the strip.
    object_id : str
        The object the selection belongs to.
    indices : sequence of int
        The selected residue indices in that object.
    """
    chosen = {int(i) for i in (indices or [])}
    for row in gui.sequences:
        # By object id, and mapped back into the row's own columns: a row is
        # one chain, so the object's residue indices are not its column
        # numbers.
        if str(getattr(row, "object_id", "")) == str(object_id):
            mapping = getattr(row, "residue_indices", None) or []
            if mapping:
                row.selected = {
                    column for column, residue in enumerate(mapping)
                    if int(residue) in chosen
                }
            else:
                row.selected = set(chosen)
        elif not chosen:
            row.selected = set()
    renderer = viewer.renderer
    if renderer is not None:
        try:
            renderer.update()
        except Exception:  # noqa: BLE001 - a repaint request must not raise
            logger.debug("could not request a repaint after a selection", exc_info=True)


def connect_sequence_mirror(viewer, gui) -> bool:
    """Wire :func:`mirror_selection_in_sequence` to the viewer's selection signal.

    Returns whether the connection was made. Every host that shows the strip
    calls this once; the mirror is then driven by the viewer, not by the host
    guessing after each release.
    """
    signal = getattr(viewer, "objectResidueSelectionChanged", None)
    if signal is None:
        return False
    try:
        signal.connect(
            lambda object_id, indices: mirror_selection_in_sequence(
                viewer, gui, object_id, indices
            )
        )
    except Exception:  # noqa: BLE001 - a viewer whose signal cannot connect
        logger.debug("could not connect the sequence mirror", exc_info=True)
        return False
    return True


def apply_sequence_selection(viewer, name, indices, additive: bool = False) -> bool:
    """Apply a selection made in the sequence strip to the 3-D view.

    The strip identifies a row by its **object id** when it has one --
    ``InternalGui._emit_select`` sends ``row.object_id or row.name``, because the
    label carries the chain (``1f5n/A``). So the id is looked up first and the
    name second; looking up the name alone finds nothing, and a click in the
    strip then does nothing. An empty set clears the selection
    (``clear_selection`` reports one through the same callback).

    One implementation, every host calling it.

    Parameters
    ----------
    viewer : chimol.core.viewer.Viewer
        The viewer to select in.
    name : str
        The row's object id, or its label for a row built without one.
    indices : iterable of int
        Residue indices, already mapped out of the row's columns by
        ``_emit_select``. Empty clears the selection.
    additive : bool, optional
        Accepted for the callback's signature. The strip resolves additive
        selection into the full set it emits, so there is nothing to merge here.

    Returns
    -------
    bool
        Whether an object was matched. ``False`` still applies the selection to
        the active object, which is what the row would have meant.
    """
    columns = [int(i) for i in (indices or [])]
    target = str(name)
    object_id = None
    entries = list(viewer.list_objects())
    for entry in entries:
        if str(entry.get("id")) == target:
            object_id = entry.get("id")
            break
    else:
        for entry in entries:
            if str(entry.get("name")) == target:
                object_id = entry.get("id")
                break
    try:
        viewer.set_selected_residues(columns, object_id=object_id)
        viewer.update()
    except Exception:  # noqa: BLE001 - a refused selection is not a crash
        logger.debug("could not apply a sequence-strip selection", exc_info=True)
        return False
    return object_id is not None


def _volume_thumbnail(viewer, object_id, width: int = 48, height: int = 14):
    """A volume object's MIP as a small strip (Vaa3D's data-manager thumb).

    The max projection down z of a coarse level, grey-scaled -- the picture
    that says "this is the tomogram with the bright thing in the middle"
    at a glance. Built per panel refresh, not per frame: the MIP does not
    move with the camera or the slices, and the thumbnail is meant to be
    as static as the reference viewer's.
    """
    if not object_id:
        return None
    try:
        from ..render.vol import is_vol_view

        entry = viewer.objects.get(str(object_id))
        view = getattr(getattr(entry, "state", None), "volume", None)
        if not is_vol_view(view):
            return None
        import numpy as np

        level = max(view.index.levels - 2, 0)
        shape = view.index.level_shape(level)
        data = view.read_level_box(level, [(0, int(n)) for n in shape])
        projected = data.max(axis=2) if data.ndim == 3 else data
        low, high = view.sample_stats()[:2]
        span = max(float(high) - float(low), 1e-12)
        t = np.clip((projected - low) / span, 0.0, 1.0)
        # down to the strip's size, nearest-bin
        rows = np.linspace(0, t.shape[0] - 1, height).round().astype(int)
        cols = np.linspace(0, t.shape[1] - 1, width).round().astype(int)
        small = t[np.ix_(rows, cols)]
        strip = np.zeros((height, width, 4), dtype=np.uint8)
        shade = (small ** (1.0 / float(getattr(view, "gamma", 1.0) or 1.0)))
        strip[..., :3] = (shade * 255).astype(np.uint8)
        strip[..., 3] = (0.25 + 0.75 * small * 255).astype(np.uint8)
        from ..render.chrome_images import ChromeImage

        return ChromeImage((id(view), "thumb"), strip)
    except Exception:  # noqa: BLE001 - a thumbnail is never worth a crash
        return None


def _measurement_rows(viewer, GuiRow) -> list:
    """One row per measurement, for the object list.

    Kept beside :func:`sync_panel` rather than in each host, so that every host
    lists them.
    """
    try:
        measurements = dict(viewer.measurements or {})
    except Exception:  # noqa: BLE001 - a viewer without measurements is fine
        return []

    rows = []
    for name in sorted(measurements):
        data = measurements[name] or {}
        label = str(data.get("label") or "")
        if not label:
            labels = data.get("labels") or []
            label = f"{len(labels)} contacts" if labels else ""
        rows.append(
            GuiRow(
                name=str(name),
                enabled=bool(data.get("visible", True)),
                is_measurement=True,
                detail=label,
            )
        )
    return rows


def _sequence_of(viewer, object_id):
    """One-letter codes, residue numbers, colours and chains for one object.

    From the viewer's own accessors -- deriving the sequence here from the
    payload instead is how the strip ends up disagreeing with the molecule
    about what a residue is coloured.

    Parameters
    ----------
    viewer : chimol.core.viewer.Viewer
        The viewer holding the object.
    object_id : str
        Which object to describe.

    Returns
    -------
    tuple
        ``(codes, numbers, colours, chains)``; ``chains`` is ``None`` when the
        object has none.
    """
    try:
        codes, _names = viewer.get_sequence_arrays(object_id)
        numbers = viewer.get_residue_numbers(object_id)
        colours = viewer.get_residue_colors(object_id)
    except Exception:  # noqa: BLE001 - an object with no sequence
        return "", [], [], None
    if codes is None or not len(codes):
        return "", [], [], None
    try:
        chains = viewer.get_residue_chains(object_id)
    except Exception:  # noqa: BLE001 - a viewer or object with no chains
        chains = None
    return (
        "".join(str(c) for c in codes),
        [int(n) for n in (numbers if numbers is not None else [])],
        [
            tuple(float(c) for c in rgba[:3])
            for rgba in (colours if colours is not None else [])
        ],
        chains,
    )


def sequence_rows_for_object(
    object_id, object_name, codes, numbers, colors, chains, row_class=None
):
    """**One row per object**, with the chain id inline -- PyMOL's own shape.

    Checked against `Seeker.cpp` rather than assumed: PyMOL creates one row
    per object (`nRow++` closes the per-object loop) and shows chains *within*
    it -- `seq_view_format 3` writes the chain id as its own column at each
    boundary. A row per chain reads fine on a four-chain protein and fills the
    whole viewport on an integrative model with two hundred and fifty.

    The chain markers are columns like any other, so they need a residue to
    point at and have none: their ``residue_indices`` entry is **-1**, and
    everything downstream drops negatives. Without that, clicking a chain
    label would select whatever residue happened to share its column index.

    Parameters
    ----------
    object_id, object_name : str
        The object the row describes.
    codes : sequence of str
        One-letter residue codes.
    numbers : sequence of int
        Residue numbers.
    colors : sequence
        Per-residue RGB(A) colours.
    chains : sequence of str or None
        Per-residue chain ids.
    row_class : type, optional
        The row type; :class:`chimol.ui.gui.SequenceRow` by default.

    Returns
    -------
    list
        One row.
    """
    import numpy as np

    if row_class is None:
        from ..ui.gui import SequenceRow as row_class

    codes = [str(c) for c in codes]
    numbers = list(numbers) if numbers is not None else []
    colors = list(colors) if colors is not None else []
    chain_ids = [str(c).strip() for c in chains] if chains is not None else []

    letters: list[str] = []
    row_numbers: list[int] = []
    row_colors: list[tuple] = []
    mapping: list[int] = []
    last_chain = None
    for index, code in enumerate(codes):
        chain = chain_ids[index] if index < len(chain_ids) else ""
        if chain and chain != last_chain:
            last_chain = chain
            # The boundary marker: the chain id, then a space. Columns that
            # name no residue, which is what the -1 records.
            for character in f"{chain} ":
                letters.append(character)
                row_numbers.append(0)
                row_colors.append((0.55, 0.55, 0.6))
                mapping.append(-1)
        letters.append(code)
        row_numbers.append(int(numbers[index]) if index < len(numbers) else index + 1)
        row_colors.append(
            tuple(float(c) for c in colors[index][:3])
            if index < len(colors) else (0.8, 0.8, 0.85)
        )
        mapping.append(index)

    distinct = len(np.unique(np.asarray(chain_ids))) if chain_ids else 0
    return [
        row_class(
            name=str(object_name),
            object_id=str(object_id),
            chain="" if distinct != 1 else chain_ids[0],
            codes="".join(letters),
            numbers=row_numbers,
            colors=row_colors,
            residue_indices=mapping,
        )
    ]


# --------------------------------------------------------------------------- #
# The info panel: describing a word, typing a word -- one wiring for every host
# --------------------------------------------------------------------------- #
def _plain(text: str | None) -> str:
    """A docstring's first meaning, without its markup.

    The docs are reStructuredText, so a tooltip that shows them verbatim reads
    ``Change atom properties (PyMOL ``alter``)`` -- the backticks are for a
    documentation build, not for someone hovering a name in a listing.

    Parameters
    ----------
    text : str or None
        A docstring, or ``None``.

    Returns
    -------
    str
        The text with inline literal and emphasis markers removed, collapsed
        onto one line.
    """
    if not text:
        return ""
    # The *first* line, taken before the markup is stripped: stripping first
    # collapses the whole docstring onto one line, and the "summary" then runs
    # to several sentences -- which is a paragraph in a tooltip.
    for line in str(text).splitlines():
        if line.strip():
            plain = line.replace("``", "").replace("**", "").replace("*", "")
            return " ".join(plain.split())
    return ""


def describe_token(cmd, token: str) -> str | None:
    """One line on what ``token`` is: a command, or a setting.

    Parameters
    ----------
    cmd : chimol.commands.Cmd
        The command layer whose registry names the commands.
    token : str
        A word clicked or hovered in the info panel.

    Returns
    -------
    str or None
        A short description, or ``None`` when the word names neither.
    """
    spec = cmd._registry.resolve(str(token).lower())
    if spec is not None:
        from ..commands.registry import translated_summary  # noqa: PLC0415

        first = _plain(translated_summary(spec.doc))
        return (f"{spec.name} -- {first}" if first
                else tr("{name}: a command").format(name=spec.name))

    # Settings come from the registry rather than from `_DISPLAY_CONFIG`:
    # the registry is what carries the one-line `doc`, and a setting's name
    # is not always its config key (`depth_cue` lives at
    # `depth_cue.enabled`), so walking the config finds neither the text nor
    # reliably the setting.
    from ..core.settings import registry as _settings

    try:
        spec = _settings.resolve(str(token))
    except Exception:  # noqa: BLE001 - not a setting either
        return None
    doc = _plain(tr(spec.doc) if spec.doc else "")
    return (f"{spec.name} -- {doc}" if doc
            else tr("{name}: a {kind} setting").format(name=spec.name, kind=spec.kind))


def type_token_at_prompt(gui, cmd, renderer, token: str) -> None:
    """Put ``token`` at the command line rather than running it.

    A listing is something you browse: a click that *ran* the name under it
    would eventually run `delete`. So the name is typed, the prompt takes
    focus, and the reader decides.
    """
    line = gui.command_line
    spec = cmd._registry.resolve(str(token).lower())
    # A setting is edited with `set`; a command is typed as itself.
    text = f"{token} " if spec is not None else f"set {token}, "
    line.text = text
    line.cursor = len(text)
    gui.focus_command(True)
    renderer.update()


def connect_info_panel(gui, viewer, cmd) -> None:
    """Wire the in-viewport info panel to the viewer and the command layer.

    The panel is chrome every host draws, and these four hooks are what make
    it *work*: closing it must clear the viewer's own "show system info"
    state (or the next frame shows it again -- and while it is up every press
    on the scene dismisses it instead of picking, so a host that forgot this
    hook had a viewer where nothing could be clicked after the first load,
    which is what the page was), its text comes from the viewer, and a word
    in a listing is described on hover and typed on click.

    Parameters
    ----------
    gui : chimol.ui.gui.InternalGui
    viewer : chimol.core.viewer.Viewer
    cmd : chimol.commands.Cmd
    """
    renderer = viewer.renderer
    gui.info_describe = lambda token: describe_token(cmd, token)
    gui.on_info_close = lambda: viewer.set_system_info_visible(False)
    gui.on_info_text = viewer.set_system_info_text
    gui.on_info_activate = lambda token: type_token_at_prompt(gui, cmd, renderer, token)
