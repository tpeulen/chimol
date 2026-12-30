from __future__ import annotations

import logging
import os
import re
import tempfile
import urllib.error
import urllib.request
import time
from pathlib import Path

import numpy as np

from chimol.i18n import tr

from ...io.registry import FETCH, FORMATS, FetchSource
from ...io.registry import names_a_session
from ..base import BaseCmd, unquote_argument
from ..registry import command

logger = logging.getLogger(__name__)

#: File suffixes `load` hands to `load_map` rather than the structure reader.
#: The map suffixes; the registry (``chimol.io.registry.FORMATS``) is what
#: ``load`` routes on -- this name is kept for the callers that filter dialogs.
MAP_SUFFIXES = (".map", ".map.gz", ".mrc", ".mrc.gz", ".ccp4", ".ccp4.gz")


def _download_dir() -> Path:
    """Return the directory where fetched entries are kept.

    A real cache directory, not the shared temp dir. ``fetch`` re-uses what it
    has already downloaded, and a *scratch* path is the wrong place to do that:
    the name is guessable, anything may write it, and a leftover from an
    unrelated program or an interrupted download would be handed to the reader
    as though it were the entry. Under the user's own ``.chisurf`` it is a cache
    they own and can clear.

    ``CHISURF_SETTINGS_DIR``, when set, takes the place of ``~/.chisurf`` -- the
    override ChiSurf's own settings honour, and the one a test session sets so
    nothing it runs writes the user's real folder.

    Returns
    -------
    pathlib.Path
        The directory, created if it does not exist. Falls back to the temp
        directory when the home directory cannot be written.
    """
    try:
        root = os.environ.get("CHISURF_SETTINGS_DIR") or str(Path.home() / ".chisurf")
        directory = Path(root) / "structures" / "chimol"
        directory.mkdir(parents=True, exist_ok=True)
        return directory
    except Exception:  # pragma: no cover - unwritable home
        return Path(tempfile.gettempdir())


def _tls_context():
    """Build a verifying TLS context that ignores the ambient CA store.

    ``urlopen`` with no context trusts whatever OpenSSL was compiled to look at,
    which on a machine running the app from a packaged or framework interpreter
    is routinely a path with no certificates in it -- and then every ``fetch``
    fails with ``CERTIFICATE_VERIFY_FAILED`` while the same URL downloads fine
    in a browser. ``certifi`` ships the bundle the rest of the Python ecosystem
    verifies against, so use it when it is installed.

    Returns
    -------
    ssl.SSLContext or None
        A context built from certifi's bundle, or ``None`` to let ``urlopen``
        use its default when certifi is unavailable. Verification is never
        turned off: a fetch that cannot be verified is a fetch that fails.
    """
    # Both imports are local. ``ssl`` is not built into every Python that runs
    # this: Pyodide ships it as a *loadable package*, so importing it at module
    # scope made the whole command layer -- and therefore the viewer -- fail to
    # import in a browser, with a message about ssl and nothing about chimol.
    try:
        import ssl

        import certifi
    except Exception:  # pragma: no cover - certifi is a normal dependency
        return None
    try:
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # pragma: no cover - unreadable bundle
        return None


#: Used when the API cannot be reached. The version here will go stale -- that
#: is the point of asking the API first -- but a stale URL that 404s with a
#: clear message beats no attempt at all when someone is offline.
_ALPHAFOLD_FALLBACK_URL = "https://alphafold.ebi.ac.uk/files/AF-{id}-F1-model_v6.cif"


def _alphafold_url(accession: str) -> str | None:
    """The current mmCIF URL for a UniProt accession, from AlphaFold's own API.

    Returns
    -------
    str or None
        ``None`` when the API cannot be reached or does not know the
        accession, so the caller falls back to the template rather than
        failing on a network hiccup.
    """
    import json as _json  # noqa: PLC0415

    from ...io.net import download  # noqa: PLC0415 - a page has no sockets for urllib

    url = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"
    try:
        entries = _json.loads(download(url, timeout=15).decode("utf-8"))
    except Exception:  # noqa: BLE001 - offline is not an error worth raising
        return None
    if not entries:
        return None
    return str(entries[0].get("cifUrl") or "") or None


def _shareloc_file_url(record_id: str) -> str | None:
    """The localization file of a ShareLoc dataset (a Zenodo record).

    ShareLoc.XYZ deposits each dataset as a Zenodo record; the record's
    files carry the localizations as native ShareLoc ``.smlm``, picasso HDF5,
    or a CSV table. The
    record API is asked rather than a URL guessed: file names differ per
    dataset. Returns ``None`` when the record holds nothing readable, and
    raises ``OSError`` when the record cannot be read: there is no address to
    guess, and the record's own page saved as the data was a file that no
    later `fetch` could load.
    """
    import json  # noqa: PLC0415

    from ...io.net import download  # noqa: PLC0415 - a page has no sockets for urllib

    record = json.loads(download(f"https://zenodo.org/api/records/{record_id}", timeout=30).decode("utf-8"))
    files = record.get("files") or []
    best = None
    for entry in files:
        key = str(entry.get("key", "")).lower()
        link = entry.get("links", {}).get("self")
        if not link:
            continue
        if key.endswith((".smlm", ".h5", ".hdf5", ".csv")):
            # prefer the biggest table: the localizations, not a thumbnail
            size = int(entry.get("size", 0))
            # Native `.smlm` is lossless, compact, and preserves ShareLoc's
            # own metadata; prefer it even when a CSV copy is larger.
            rank = 1 if key.endswith(".smlm") else 0
            candidate = (rank, size, link)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    return best[2] if best else None


def _shareloc_record_id(code: str) -> str:
    """Canonical numeric Zenodo record id from ``shareloc-<id>``."""
    match = re.search(r"\d+", str(code))
    return match.group(0) if match else str(code).strip()


def _npc_cell_id(code: str) -> str:
    """``npc-cell2`` -> ``2``: the S-BIAD563 cell number for the URL."""
    digits = "".join(ch for ch in str(code).lower() if ch.isdigit())
    return digits or "1"


def _ihm_accession(code: str) -> str:
    """The canonical PDB-IHM accession for whatever spelling was typed.

    ``ihm-12``, ``IHM_12`` and ``PDBDEV_00000012`` all mean one entry, and only
    the last is a name the server answers to: the number is zero-padded to
    eight digits behind ``pdbdev_``.
    """
    import re as _re  # noqa: PLC0415

    text = str(code).strip()
    # Only the short spellings are expanded. Anything else is passed through
    # as typed: `fetch 8zzz, type=pdb-ihm` names an entry directly, and rewriting a
    # code that merely *contains* a digit would ask the server for something
    # nobody typed.
    match = _re.fullmatch(r"(?:ihm|pdbdev)[-_]?(\d+)", text, flags=_re.IGNORECASE)
    if match is None:
        return text.lower()
    return f"pdbdev_{int(match.group(1)):08d}"


def _uniprot_accession(code: str) -> str:
    """The UniProt accession inside an AlphaFold identifier.

    ``AF-P69905-F1-model_v4``, ``AF-P69905-F1``, ``af_p69905`` -> ``P69905``.
    Upper-cased, because that is how UniProt writes an accession and the file
    server is case-sensitive.
    """
    import re as _re  # noqa: PLC0415

    body = _re.sub(r"^af[-_]", "", str(code).strip(), flags=_re.IGNORECASE)
    body = _re.split(r"[-_]", body)[0]
    return body.upper()


class LoaderCommands(BaseCmd):
    """Loading and remote fetch commands."""

    @command("demo")
    def demo(self, key: str = "") -> None:
        """Run a shipped demo scene, or list them.

        The in-viewport Demo menu issues `demo <key>`, and typing it does the
        same thing.

        Parameters
        ----------
        key : str, optional
            Which demo. Omitted, the demos are listed in the info panel -- the
            same filterable window `help` uses -- and a click on a name runs
            that demo.
        """
        from ...plugins.demos.catalog import DEMOS, LEFT_OUT_NOTE, available_demos

        offered = available_demos()
        note_below = tr(LEFT_OUT_NOTE) if len(offered) < len(DEMOS) else ""
        wanted = str(key).strip().lower()
        if not wanted:
            # Into the info panel, the same window `help` uses: the prompt's
            # feedback line holds one line at a time and a demo list is ten of
            # them. Each entry carries its `demo <key>` command, so a click on
            # the name *runs* the demo -- a demo is an action being chosen,
            # not a word to type.
            items = [
                (name, f"{title} -- {note}", f"demo {name}")
                for name, title, note in offered
            ]
            if self._show_listing_in_info_panel(tr("Demos"), items):
                if note_below:
                    self._emit_message(note_below)
                return
            width = max(len(name) for name, _t, _n in offered)
            for name, title, note in offered:
                self._emit_message(f"  {name:<{width}}  {title} -- {note}")
            if note_below:
                self._emit_message(f"  {note_below}")
            return

        known = {name for name, _title, _note in DEMOS}
        if wanted not in known:
            self._emit_error(
                tr("demo: no demo called {key!r}. `demo` lists them.").format(key=key)
            )
            return
        if wanted not in {name for name, _title, _note in offered}:
            self._emit_error(
                tr("demo: the data of {key!r} are not in this page. The desktop program loads them.")
                .format(key=key)
            )
            return

        window = self.window
        runner = getattr(window, "run_demo", None)
        if not callable(runner):
            self._emit_error(tr("demo: this host cannot run demo scripts"))
            return
        runner(wanted)

    @command("tour")
    def tour(self, name: str = "") -> None:
        """Start a guided tour, or list them.

        A demo runs itself and shows a finished result; a tour points at the
        real controls, one at a time, and **waits for you to use them**. Nothing
        is pressed on your behalf -- watching a button being pressed does not
        teach anyone where it is.

        ``tour stop`` ends the running one, and so does Close in the bubble.

        Parameters
        ----------
        name : str, optional
            Which tour. Omitted, the names and what each covers are listed.
        """
        from ...ui.tours import available_tours, load_tour

        gui = self._internal_gui()
        wanted = str(name).strip().lower()

        if wanted in ("stop", "off", "done", "end"):
            if gui is not None:
                gui.end_tour()
            self._emit_message(tr("tour: stopped"))
            return

        tours = available_tours()
        if not wanted:
            if not tours:
                self._emit_message(tr("tour: none are installed"))
                return
            width = max(len(key) for key, _title in tours)
            for key, title in tours:
                self._emit_message(f"  {key:<{width}}  {title}")
            self._emit_message(tr("  Start one with: tour <name>"))
            return

        if gui is None:
            self._emit_error(tr("tour: this host has no viewport chrome to draw in"))
            return
        try:
            running = load_tour(wanted)
        except FileNotFoundError:
            self._emit_error(tr("tour: no tour called {name!r}. `tour` lists them.").format(name=name))
            return
        except ValueError as exc:
            self._emit_error(tr("tour: {exc}").format(exc=exc))
            return

        gui.start_tour(running)
        # The tour watches the commands rather than the chrome, so it advances
        # whether a step is done from the menu, the toolbar or the prompt.
        self.add_command_observer(gui.observe_command)
        self._emit_message(tr("tour: {title} -- {n_steps} steps").format(title=running.title, n_steps=len(running.steps)))

    def _internal_gui(self):
        """The viewport chrome, or ``None`` on a host that has none."""
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return None
        renderer = viewer.renderer or viewer
        return getattr(renderer, "_internal_gui", None)

    @command("demo_edit")
    def demo_edit(self, what: str = "") -> None:
        """Open a demo script in the editor, or start a blank one.

        A demo is a starting point rather than a fixed recital, which is why
        the editor is on the menu beside them -- and it is **chimol's own**
        editor on every host: the in-viewport panel the ``editor`` command
        opens, with the command language coloured from the live registry, a
        scrollbar and a Save button.

        Parameters
        ----------
        what : str, optional
            ``new`` for a blank script, or the name of a demo. Omitted, the
            first demo opens -- something to read rather than a blank page.
        """
        from ...plugins.demos.catalog import DEMOS, demo_path

        wanted = str(what).strip().lower()
        blank = wanted in ("new", "blank")
        key = ""
        if not blank:
            known = {name for name, _t, _n in DEMOS}
            key = wanted if wanted in known else (DEMOS[0][0] if DEMOS else "")
            if wanted and wanted not in known:
                self._emit_error(tr("demo_edit: no demo called {what!r}; opening {key}").format(what=what, key=key))
        if blank or not key:
            self.invoke("editor", "")
            return
        # Through the `editor` command so the language, the Save button and the
        # scrollbar are the one implementation rather than a second copy.
        path = demo_path(key)
        if path is None or not path.is_file():
            self._emit_error(tr("demo_edit: the script for {key!r} is not on disk").format(key=key))
            return
        self.invoke("editor", str(path))

    @command("load", aliases=("open",))
    def load(self, filename: str = "", object: str = "") -> None:
        """Load a file (PyMOL ``load filename [, object]``).

        ``object`` names what the file becomes -- ``load 148l.pdb, lyso`` makes
        ``lyso`` -- as in PyMOL, where the second argument has always been the
        object name. (chimol once read further arguments as further files, so
        every ``load file, name`` from a PyMOL script tried to open ``name``.)
        """
        args = [filename] if str(filename).strip() else []
        object_name = self._unquote_name(str(object)) or None
        window = self.window
        if window is None:
            self._emit_error(tr("No viewer window is attached"))
            return

        if not args:
            # `open` with no path means "ask me" -- that is what File > Open and
            # the toolbar's Open button send, and without this they answered
            # with a usage line. Only when the host has a dialog to offer;
            # a browser or a headless run still gets the usage message.
            chooser = getattr(window, "on_open_structure", None)
            if callable(chooser):
                chooser()
                return
            self._emit_error(tr("Usage: load filename [, object]"))
            return

        for raw in args:
            path = Path(unquote_argument(raw)).expanduser()
            # A running @-script's own directory resolves a bare name before
            # anything else -- a shipped example must open from any working
            # directory, and the files it loads sit beside the script that
            # names them. This runs ahead of every dispatch below (a session,
            # an fps.json plan, a structure) so they all see a real path.
            if not path.is_absolute() and not path.is_file():
                for script_dir in reversed(getattr(self, "_script_dirs", [])):
                    beside = Path(script_dir) / path
                    if beside.is_file():
                        path = beside
                        break
            # Routed by kind (see io/registry.py): a session replaces the whole
            # viewer, a plan is a labelling document, a map is a map object;
            # everything else -- built-in structure formats and any a plugin
            # registered -- goes through the structure reader.
            kind = FORMATS.kind_of(path)
            if kind == "session" or names_a_session(path):
                self.invoke("session_load", str(path))
                continue
            # An fps.json is not a structure but a labelling plan: the document
            # is handed to `fps_load`, which computes every position's
            # accessible volume on the structure the document names (or the
            # active one), draws its distances, and offers the document to the
            # host's editor -- `on_open_fps_editor` -- so a host that has one
            # opens it populated. Only the compound suffix: a bare `.json` is
            # not chimol's to interpret.
            if kind == "plan" or path.name.lower().endswith(".fps.json"):
                self.fps_load(str(path))
                continue
            # A density map is not a structure: `load_map` reads it as a map
            # object with a contour. Routed here, for every host. PyMOL's
            # `load` opens maps too.
            if kind == "map":
                self.invoke("load_map", str(path), object_name or "")
                continue
            # A `.chm.pto` is not a structure the viewer holds but a container
            # it flies through: 10^9 atoms stay on disk and the frame decides
            # which of them exist. `stream` opens it; `load` routes here so the
            # same line a demo types works at the prompt.
            if kind == "container":
                self.invoke("stream", str(path))
                continue
            # A `.tomo.pto` is the volume twin of the same arrangement:
            # tomogram tiles stay on disk, the frame picks a mip level.
            if kind == "volume":
                self.invoke("volume", str(path))
                continue
            # An IMOD ``.mod`` is annotations against the open volume, not a
            # structure: the annotations plugin places its contours, meshes
            # and points in the tomogram's own coordinates.
            if kind == "annotation":
                self.invoke("annotations_load", str(path))
                continue
            try:
                # A bare name the working directory does not have is tried
                # against the demo data directories -- `load 148l.pdb` is what
                # the shipped demos and tours type, and it resolving only when
                # a demo runner rewrote it first meant the same line worked
                # from the Demo menu and failed at the prompt. An absolute or
                # existing path is never touched.
                if not path.is_absolute() and not path.is_file():
                    from ...plugins.demos.catalog import data_dirs, resolve_structure  # noqa: PLC0415

                    try:
                        resolved = resolve_structure(str(path))
                    except Exception:
                        resolved = str(path)
                    if Path(resolved).is_file():
                        logger.info("load: %s resolved to %s", raw, resolved)
                        path = Path(resolved)
                    else:
                        # Say where it looked. "no such file" sends whoever
                        # hit it hunting a typo when the name was right and
                        # the *directory* was the problem -- and a bare name
                        # in a demo or a tour is exactly that case. Only the
                        # directories that exist: the walked ones can be
                        # stale (a checkout moved, an env var pointed away)
                        # and listing those is a wild-goose chase.
                        looked = ", ".join(
                            str(directory)
                            for directory in data_dirs()
                            if Path(directory).is_dir()
                        ) or tr("nowhere (no data directories exist)")
                        raise FileNotFoundError(
                            tr("'{name}' not found; looked in: {looked}").format(
                                name=raw, looked=looked)
                        )
                window.load_structure_from_path(path, name=object_name)
            except Exception as exc:
                logger.warning("load failed: %s", exc)
                self._emit_error(tr("Failed to load '{path}': {exc}").format(path=path, exc=exc))
            else:
                self._emit_message(tr("Loaded: {path}").format(path=path))

    def _warn_if_building(self, target) -> None:
        """Report an impending container build before it blocks the viewport."""
        try:
            from ...core.settings.dirs import settings_dir  # noqa: PLC0415
            from ...plugins.demos.material import _container_is_current  # noqa: PLC0415

            # The *cache*, not the shipped data directory: a container is
            # generated material, and that is where `build_container` puts it.
            cached = settings_dir(create=False) / "chimol_demos" / Path(target).name
            if cached.is_file() and _container_is_current(cached):
                return
            why = (tr("the format changed since it was written")
                   if cached.is_file() else tr("it has not been built here yet"))
            self._emit_message(
                tr("Building {name} -- {why}. First run only; this takes about a minute and the window will not respond.").format(name=Path(target).name, why=why)
            )
        except Exception:  # noqa: BLE001 - a warning must never break the open
            return

    @command("stream")
    def stream(self, path: str = "", detail: str = "", budget: str = "") -> None:
        """Open a `.chm.pto` container and fly the camera to it.

        ``stream <file> [detail_px] [budget_MB]``. The container's atoms stay on
        disk: each frame cuts the level tree to what is on screen and streams
        those chunks to the GPU, so the cost is what you are looking at rather
        than what the file holds. ``load`` routes `.chm.pto` here too.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        if not path:
            if getattr(viewer, "container", None) is not None:
                viewer.close_container()
                self._emit_message(tr("Container closed"))
            else:
                self._emit_error(tr("Usage: stream <file.chm.pto> [detail_px] [budget_MB]"))
            return

        target = Path(unquote_argument(path)).expanduser()
        if not target.is_absolute() and not target.is_file():
            for script_dir in reversed(getattr(self, "_script_dirs", [])):
                beside = Path(script_dir) / target
                if beside.is_file():
                    target = beside
                    break
        if not target.is_file():
            from ...plugins.demos.catalog import resolve_structure  # noqa: PLC0415

            # **Say so before a rebuild, not after.** Resolving a container by
            # name builds it when the cache is missing or was written by an
            # older format, and that takes tens of seconds with the viewport
            # frozen and nothing on screen. Three times now that has been
            # reported as the demo hanging, because from the outside it is
            # indistinguishable from one. The check is a stat and an eight-byte
            # read, so it is free next to what it is warning about.
            self._warn_if_building(target)
            started = time.perf_counter()
            try:
                resolved = resolve_structure(str(target))
            except Exception as exc:  # noqa: BLE001 - say why, not just "missing"
                self._emit_error(tr("Cannot open '{path}': {exc}").format(path=path, exc=exc))
                return
            spent = time.perf_counter() - started
            if spent > 2.0:
                self._emit_message(tr("Built {name} in {spent:.0f}s").format(name=Path(resolved).name, spent=spent))
            target = Path(resolved)
        if not target.is_file():
            self._emit_error(tr("No such container: {path}").format(path=path))
            return

        try:
            name = viewer.open_container(
                target,
                detail_px=float(detail) if detail else None,
                budget_bytes=int(float(budget) * (1 << 20)) if budget else None,
            )
        except Exception as exc:  # noqa: BLE001 - a bad container is a message
            logger.warning("stream failed: %s", exc)
            self._emit_error(tr("Failed to open '{target}': {exc}").format(target=target, exc=exc))
            return
        meta = viewer.container.index.meta
        self._emit_message(
            tr("Streaming {name}: {get:,} atoms, {get2:,} chunks over {get3} levels").format(name=name, get=int(meta.get('n_atoms', 0)), get2=int(meta.get('n_chunks', 0)), get3=int(meta.get('levels', 0)))
        )
        if window is not None:
            refresh = getattr(window, "refresh_objects", None)
            if callable(refresh):
                refresh()

    @staticmethod
    def _names_a_loaded_map(viewer, name: str) -> bool:
        """Whether *name* is a loaded map object's id or name (case-insensitive)."""
        wanted = unquote_argument(name).strip().lower()
        for object_id, entry in viewer.objects.items():
            if getattr(entry.state, "volume", None) is None:
                continue
            if wanted in (str(object_id).lower(), str(getattr(entry, "name", "")).lower()):
                return True
        return False

    @command("volume")
    def volume(self, name: str = "", map: str = "") -> None:  # noqa: A002 - PyMOL's name
        """Open a `.tomo.pto` volume: tomogram slices / raymarch.

        ``volume <file>`` opens it, ``volume`` closes it. The tiles stay on
        disk; each frame picks the mip level the screen error asks for and
        uploads the visible bricks. ``load`` routes `.tomo.pto` here too.
        The second argument is a convenience for scripts: ``slices`` (the
        default view, the three orthoplanes), ``raymarch`` (direct volume
        rendering) or ``both``. The parameters carry PyMOL's names, ``name``
        and ``map``: a command PyMOL also has binds its arguments by PyMOL's
        signature (``commands/pymol_keywords.py``).

        ``volume <new_name>, <map>`` or ``volume <map>`` -- where a loaded map
        is named rather than a file -- is PyMOL's ``volume`` and switches that
        map to direct volume rendering (:meth:`VolumeMixin.volume`). Both commands are
        called ``volume``; this one was added later and shadowed PyMOL's, so
        ``volume v, blob`` went looking for a file named ``v``.
        """
        path, mode = name, map
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        if path and not Path(unquote_argument(path)).expanduser().is_file() and (
                self._names_a_loaded_map(viewer, path)
                or (mode and self._names_a_loaded_map(viewer, mode))):
            from .volumes import VolumeMixin  # noqa: PLC0415

            VolumeMixin.volume(self, path, mode)
            return
        if not path:
            if getattr(viewer, "volume", None) is not None:
                viewer.close_volume()
                self._emit_message(tr("Volume closed"))
            else:
                self._emit_error(tr("Usage: volume <file.tomo.pto>"))
            return
        target = Path(unquote_argument(path)).expanduser()
        if not target.is_absolute() and not target.is_file():
            for script_dir in reversed(getattr(self, "_script_dirs", [])):
                beside = Path(script_dir) / target
                if beside.is_file():
                    target = beside
                    break
        if not target.is_file():
            # The same fallback `load` and `stream` have: a demo script says
            # `volume cryoet.tomo.pto`, and that must work from any working
            # directory -- resolving only against the script's own directory
            # made the shipped demo fail at the prompt with "No such volume".
            from ...plugins.demos.catalog import resolve_structure  # noqa: PLC0415

            try:
                resolved = resolve_structure(str(target))
            except Exception as exc:  # noqa: BLE001 - say why, not just "missing"
                self._emit_error(tr("Cannot open '{path}': {exc}").format(path=path, exc=exc))
                return
            if resolved:
                target = Path(resolved)
        if not target.is_file():
            self._emit_error(tr("No such volume: {path}").format(path=path))
            return
        try:
            name = viewer.open_volume(target)
        except Exception as exc:  # noqa: BLE001 - a bad container is a message
            logger.warning("volume failed: %s", exc)
            self._emit_error(tr("Failed to open '{target}': {exc}").format(target=target, exc=exc))
            return
        view = viewer.volume
        if mode:
            wanted = str(mode).lower()
            aliases = {"raymarch": "mip", "volume": "mip", "mip": "mip",
                       "composite": "composite", "slices": "slices",
                       "slices+mip": "slices+mip", "both": "slices+mip"}
            view.render_mode = aliases.get(wanted, "mip")
        self._emit_message(
            tr("Volume {name}: {join} voxels over {levels} levels, {get:,} tiles").format(name=name, join='x'.join(str(n) for n in view.index.shape), levels=view.index.levels, get=int(view.index.meta.get('n_tiles', 0)))
        )

    @command("load_traj")
    def load_traj(self, filename: str = "", object: str = "") -> None:
        """Read coordinate frames onto an object that already has atoms.

        PyMOL's ``load_traj file [, object]``, and the only way to open a DCD or
        a DCD usefully: it stores coordinates and *nothing else* -- no atom
        names, no residues, no chains. Loaded on their own they arrive as a bare
        point cloud, and everything keyed on atom identity degrades without
        erroring: the cartoon splines through every atom instead of the CA
        trace, a selection resolves to nothing, the sequence view is empty.

        So the topology comes from a structure file loaded first, and the frames
        are laid onto it here -- the same split the trajectory tools make with
        their topology picker.

        Parameters
        ----------
        path : str
            The trajectory. See :data:`~chimol.io.structure.TRAJECTORY_SUFFIXES`.
        obj : str, optional
            Which object to lay the frames onto. Defaults to the active one.
        """
        if not str(filename).strip():
            self._emit_error(tr("Usage: load_traj <path> [, object]"))
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        from ...io.structure import (
            TrajectoryFormatError,
            load_trajectory_cell,
            load_trajectory_frames,
        )

        resolved = Path(str(filename).strip()).expanduser()
        try:
            frames = load_trajectory_frames(resolved)
        except TrajectoryFormatError as exc:
            self._emit_error(tr("load_traj: {exc}").format(exc=exc))
            return
        except Exception as exc:
            self._emit_error(tr("load_traj: could not read '{resolved}': {exc}").format(resolved=resolved, exc=exc))
            return

        obj_id = str(object).strip() or None
        if obj_id is not None:
            obj_id = self._object_id_for_name(viewer, obj_id)
            if obj_id is None:
                self._emit_error(tr("load_traj: there is no object named '{object}'").format(object=object))
                return
        else:
            obj_id = viewer.get_active_object_id()
        if obj_id is None:
            self._emit_error(
                tr("load_traj: nothing is loaded to lay the frames onto -- load the "
                "structure that names the atoms first")
            )
            return

        # The atom counts must agree, and this is the check worth having: a
        # mismatch is silent otherwise. The frames simply replace the
        # coordinates, so a topology with a different number of atoms relabels
        # every position with the wrong atom's name and draws a plausible,
        # entirely wrong molecule.
        entry = viewer.objects.get(obj_id)
        obj_name = getattr(entry, "name", str(obj_id))
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        if atoms is not None and len(atoms) != int(frames.shape[1]):
            self._emit_error(
                tr("load_traj: '{name}' has {shape} atoms per frame but {obj_name} has {n_atoms}; they are not the same molecule").format(name=resolved.name, shape=frames.shape[1], obj_name=obj_name, n_atoms=len(atoms))
            )
            return

        try:
            # The periodic box travels with the frames. Without it the averaging
            # below cannot tell a molecule that crossed the wall from one that
            # teleported across the cell.
            viewer.set_frames(
                frames, object_id=obj_id, cell=load_trajectory_cell(resolved)
            )
        except Exception as exc:
            self._emit_error(tr("load_traj: could not store the frames: {exc}").format(exc=exc))
            return
        self._emit_message(
            tr("load_traj: {shape} states of {shape2} atoms onto {obj_name}").format(shape=frames.shape[0], shape2=frames.shape[1], obj_name=obj_name)
        )

    @staticmethod
    def _object_id_for_name(viewer, name: str) -> str | None:
        """Return the id of the object called ``name``, or ``None``."""
        for object_id, entry in viewer.objects.items():
            if str(getattr(entry, "name", object_id)) == name:
                return object_id
        return name if name in viewer.objects else None

    #: The repositories `fetch` knows. One table rather than three near-identical
    #: commands: the three that were here had drifted, and one of them had never
    #: worked at all.
    #:
    #: **Order matters, and ``pdb`` must come last.** Its pattern is the loosest
    #: -- any four characters -- so anything ahead of it in this table is only
    #: reachable if it is tried first. PDB-IHM used to sit *after* ``pdb`` with
    #: the pattern ``^\d[0-9a-z]{3}$``, which is a strict subset of "any four
    #: characters": unreachable, and wrong even if reached, since `148l` and
    #: `8zzc` are ordinary PDB codes that happen to start with a digit.
    REPOSITORIES = {
        "emdb": {
            "label": "EMDB",
            "url": (
                "https://files.wwpdb.org/pub/emdb/structures/"
                "EMD-{num}/map/emd_{num}.map.gz"
            ),
            "mirrors": (
                "https://ftp.ebi.ac.uk/pub/databases/emdb/structures/"
                "EMD-{num}/map/emd_{num}.map.gz",
            ),
            "suffix": ".map.gz",
            "normalise": str.upper,
            #: ``emdb-3061`` as well as ``EMD-3061``. The accession is written
            #: ``EMD-3061`` and the database is called EMDB, so both spellings
            #: are what people type -- and the one that did not match fell
            #: through to the PDB and came back as "RCSB PDB has no entry
            #: emdb-3061", which names the wrong database and offers no way to
            #: guess the right spelling.
            "pattern": r"^emdb?[-_]?\d{4,5}$",
        },
        "pdb-ihm": {
            "label": "PDB-IHM",
            "url": "https://pdb-ihm.org/cif/{id}.cif",
            "suffix": ".cif",
            #: The short ``ihm-12`` spelling routed here correctly and then
            #: asked for `ihm-12.cif`, which is a 404: the server only knows the
            #: canonical `PDBDEV_00000012`. Routing an identifier to the right
            #: repository and then requesting a name it does not use is the
            #: worst of both -- the error blames the database.
            "normalise": _ihm_accession,
            #: ``PDBDEV_00000012`` is the canonical form -- it is what the entry
            #: is called on the site, in our own demo and in the guide -- and it
            #: matched nothing here, so `fetch PDBDEV_00000012` asked RCSB for a
            #: PDB entry and reported a PDB failure. The short ``ihm-12`` spelling
            #: is kept because it was already accepted.
            "pattern": r"^pdbdev[-_]?\d+$|^ihm[-_]?\d+$",
        },
        "alphafold": {
            "label": "AlphaFold DB",
            #: The predicted model, as mmCIF so the per-residue confidence
            #: comes with it: AlphaFold writes pLDDT into the B-factor column,
            #: which is what `spectrum b` then colours by -- and reading a
            #: prediction without looking at its confidence is the one mistake
            #: this database invites.
            #:
            #: The **version is asked for, not assumed**. This template is the
            #: fallback; `_alphafold_url` reads the entry's own API and uses the
            #: URL it reports. Pinning a version is how this breaks: v4 was
            #: current when it was written down and is a 404 today, because the
            #: database is on v6 -- and every prediction moves together, so a
            #: pinned version fails for every accession at once.
            "url": _ALPHAFOLD_FALLBACK_URL,
            "resolve": lambda accession: _alphafold_url(accession),
            "suffix": ".cif",
            "normalise": _uniprot_accession,
            #: ``AF-P69905-F1``, ``AF-P69905``, ``AF_P69905`` and the full
            #: ``AF-P69905-F1-model_v4`` all name one entry, and all four are
            #: what people paste. A **bare** UniProt accession is deliberately
            #: not matched: it would be a guess about which database was meant,
            #: and the six-character ones are unreachable behind the PDB
            #: catch-all anyway.
            "pattern": r"^af[-_][a-z0-9]{6,10}(?:[-_]f\d+)?(?:[-_]model[-_]v\d+)?$",
        },
        "shareloc": {
            "label": "ShareLoc.XYZ",
            "url": "",  # only the record names its file: `resolve`
            "suffix": ".smlm",
            "normalise": _shareloc_record_id,
            #: ``shareloc-<record id>``: ShareLoc datasets are Zenodo
            #: records, and the record number is the only stable handle.
            "resolve": lambda identifier: _shareloc_file_url(identifier),
            "pattern": r"^shareloc[-_]?\d{4,9}$",
        },
        #: The Ries lab Nup96 NPC localization tables (Wu et al., Nat. Methods
        #: 20:139, 2023; BioImage Archive S-BIAD563). ``fetch npc-cell2`` pulls
        #: that cell's SMAP ``_sml.csv``, converts it to a `.smlm.pto`
        #: container and streams it -- the full-cell tables are 10-35 MB of
        #: localizations, exactly the size a container is for.
        "npc": {
            "label": "NPC SMLM (S-BIAD563)",
            "url": ("https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/563/"
                    "S-BIAD563/Files/nuclear_pore_complex/"
                    "210121_U2OS_Nup96-SNAP-AF647_cell{num}_sml.csv"),
            "suffix": "_sml.csv",
            "normalise": _npc_cell_id,
            "pattern": r"^npc[-_]?cell[-_]?\d$",
        },
        "pdb": {
            "label": "RCSB PDB",
            "url": "https://files.rcsb.org/download/{id}.pdb",
            "suffix": ".pdb",
            "normalise": str.lower,
            #: 4-character PDB codes, and the newer extended ones. Deliberately
            #: last: this is the catch-all.
            "pattern": r"^[0-9a-z]{4}$|^pdb_[0-9a-z]{8}$",
        },
    }

    @command("fetch")
    def fetch(self, code: str = "", name: str = "", type: str = "", async_: str = "0") -> None:
        """Fetch entries from the PDB, EMDB, PDB-IHM, AlphaFold... (PyMOL ``fetch``).

        ``fetch code [, name [, ..., type ]]`` as in PyMOL: *code* may hold several
        whitespace-separated ids, *name* names the object, and ``type`` picks the
        repository when the id does not say it (``fetch 148l`` is a structure,
        ``fetch EMD-3061`` a density map)::

            fetch 148l
            fetch 1abc 2xyz
            fetch 148l, lyso
            fetch EMD-3061
            fetch 8zzz, type=pdb-ihm

        An EMDB map arrives as a **map object** with a contour on it, not as a
        structure -- see the Map panel. ``async`` is accepted for PyMOL's
        spelling; chimol's fetch finishes before the next command either way,
        which is what ``async=0`` asks for.
        """
        codes = str(code).split()
        if not codes:
            self._emit_error(
                tr("Usage: fetch code [, name [, type=repository]]  (repositories: {join})").format(join=', '.join(FETCH.names()))
            )
            return
        forced = self._fetch_repository_for_type(str(type).strip().lower())
        if str(type).strip() and forced is None:
            self._emit_error(
                tr("fetch: unknown type {type!r}; repositories: {join}").format(type=type, join=', '.join(FETCH.names()))
            )
            return
        object_name = self._unquote_name(str(name)) if len(codes) == 1 else ""
        for one in codes:
            self._fetch_one(one, forced, object_name)

    @staticmethod
    def _fetch_repository_for_type(kind: str) -> str | None:
        """The repository PyMOL's ``fetch ..., type=`` names, or a chimol repository name.

        PyMOL's types are file kinds on its default servers: ``pdb``/``cif``/
        ``mmtf``/``bcif`` are the PDB, ``emd`` is EMDB. chimol's own
        repository names (``pdb-ihm``, ``alphafold``...) are accepted as well.
        """
        if not kind:
            return None
        if kind in ("pdb", "cif", "mmtf", "bcif", "pdb1"):
            return "pdb" if FETCH.get("pdb") is not None else None
        if kind == "emd":
            return "emdb"
        return FETCH.get(kind).name if FETCH.get(kind) is not None else None

    @command("fetch_emdb")
    def fetch_emdb(self, *emdb_ids: str) -> None:
        """Fetch EMDB density maps (``fetch_emdb id[, ...]``)."""
        for code in [str(v).strip() for v in emdb_ids if str(v).strip()]:
            self._fetch_one(code, "emdb")

    @command("fetch_ihm")
    def fetch_ihm(self, *entry_ids: str) -> None:
        """Fetch integrative-model structures from PDB-IHM."""
        for code in [str(v).strip() for v in entry_ids if str(v).strip()]:
            self._fetch_one(code, "pdb-ihm")

    def _load_fetched(self, window, destination, display: str, repository: str) -> None:
        """Load a fetched file through the reader its *repository* implies.

        A density map is not a structure. Both fetch paths -- cached and freshly
        downloaded -- called ``load_structure_from_path`` unconditionally, so
        ``fetch EMD-3061`` handed a gzipped CCP4 map to the structure readers,
        which fell through to the built-in PDB parser, found no ATOM records and
        reported *"No atom coordinates found"*. Everything after it in the demo
        then failed in a way that named the wrong cause: ``map_info`` and
        ``isosurface`` said *"no maps are loaded"*, and ``zoom all`` said
        *"nothing is loaded"* -- three messages, none of them pointing at the
        fetch that had actually gone wrong.

        This command's own docstring already promised the right behaviour: *"An
        EMDB map arrives as a map object with a contour on it, not as a
        structure."*

        Parameters
        ----------
        window : object
            The host, for the structure path.
        destination : pathlib.Path
            The downloaded file.
        display : str
            Object name.
        repository : str
            Which repository it came from; ``"emdb"`` means a map.
        """
        if repository == "emdb" or FORMATS.kind_of(destination) == "map":
            # `load_map` is a sibling mixin on the same command object, and it
            # is what knows to ask EMDB for the deposited contour level.
            self.invoke("load_map", str(destination), display)
            return
        if repository in ("npc", "shareloc"):
            # A fetched localization table is converted to its container and
            # streamed -- the whole reason these sources exist.
            from .convert import convert_smlm  # noqa: PLC0415

            try:
                container = convert_smlm(destination, destination.with_suffix(""))
            except ValueError as error:
                self._emit_error(tr("fetch {repository}: {error}").format(repository=repository, error=error))
                return
            self.invoke("stream", str(container))
            return
        window.load_structure_from_path(destination, name=display)

    def _loaded_name(self, requested: str) -> str:
        """The name the object ended up with, which may carry a ``_2`` suffix.

        Reported rather than the requested name because they differ exactly
        when it matters: a second copy of one entry is addressed as ``148l_2``,
        and a message saying ``148l`` sends the user to the first one.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return requested
        try:
            active = viewer.get_active_object_id()
            entry = viewer.objects.get(active)
            name = str(getattr(entry, "name", "") or "")
        except Exception:  # noqa: BLE001
            return requested
        return name or requested

    def _repository_for(self, code: str) -> str:
        """Which repository an identifier looks like it belongs to.

        First match wins, so :data:`REPOSITORIES` is ordered specific-first with
        ``pdb`` last -- see the note there.

        Parameters
        ----------
        code : str
            The identifier as typed.

        Returns
        -------
        str
            A key of :data:`REPOSITORIES`; ``"pdb"`` when nothing matches, since
            a bare code is a PDB code far more often than anything else.
        """
        lowered = code.lower()
        for source in FETCH.sources():
            if source.pattern and re.match(source.pattern, lowered):
                return source.name
        return "pdb"

    def _fetch_one(self, code: str, repository: str | None = None, object_name: str = "") -> None:
        """Download one entry and load it, reporting what went wrong if it did."""
        window = self.window
        if window is None:
            self._emit_error(tr("No viewer window is attached"))
            return

        name = repository or self._repository_for(code)
        source = FETCH.get(name)
        if source is None:
            self._emit_error(
                tr("fetch: unknown repository {name!r}; known: {join}").format(name=name, join=', '.join(FETCH.names()))
            )
            return
        name = source.name
        spec = {"label": source.label, "url": source.url, "suffix": source.suffix,
                "normalise": source.normalise, "resolve": source.resolve,
                "mirrors": source.mirrors}

        identifier = spec["normalise"](code)
        digits = re.search(r"\d+", code)
        if name == "emdb":
            if digits is None:
                self._emit_error(
                    tr("fetch: could not read an EMDB number from {code!r} (expected something like EMD-3061)").format(code=code)
                )
                return
            url = spec["url"].format(num=digits.group(0), id=identifier)
            display = f"EMD-{digits.group(0)}"
        else:
            url = spec["url"].format(id=identifier, num=digits.group(0) if digits else "")
            # A repository that knows its own current URL is asked for it. Only
            # AlphaFold does, and only because its files carry a version number
            # that moves.
            resolver = spec.get("resolve")
            if resolver is not None:
                try:
                    resolved = resolver(identifier)
                except (OSError, ValueError) as exc:
                    self._emit_error(
                        tr("fetch: could not reach {spec} for {display}: {reason}").format(
                            spec=spec["label"], display=identifier, reason=exc)
                    )
                    return
                if resolved:
                    url = resolved
            if not url:
                self._emit_error(
                    tr("fetch: {spec} has no entry {display}").format(spec=spec["label"], display=identifier)
                )
                return
            display = identifier
        object_label = object_name or display

        destination = (
            _download_dir()
            / f"chimol_{name.replace('-', '_')}_{identifier}{spec['suffix']}"
        )
        # Re-use a copy already downloaded. `fetch` is what the demos and the
        # docs tell people to type, and the eight-spoke nuclear pore is 31.5 MB:
        # fetching it again on every run costs the download and gains nothing,
        # since an entry at a given accession does not change under you.
        if destination.is_file() and destination.stat().st_size > 0:
            try:
                self._load_fetched(window, destination, object_label, name)
            except Exception as exc:
                self._emit_error(
                    tr("fetch: the cached {display} would not load ({exc}); delete it and try again.").format(display=display, exc=exc)
                )
                return
            self._emit_message(tr("fetch: loaded {loaded_name} (cached)").format(loaded_name=self._loaded_name(object_label)))
            return

        # Downloaded beside the destination and moved into place only once it is
        # complete. Writing straight to the cache path left a **zero-byte file**
        # behind whenever a download failed part-way -- in the user's own cache
        # directory, where the next run would find it sitting where the entry
        # should be. A cache that can contain half an entry is worse than no
        # cache.
        partial = destination.with_name(destination.name + ".part")
        try:
            # Through the host seam, not `urllib` directly: a browser tab has
            # no sockets, and this command has to be the same command there.
            mirrors = [m.format(num=digits.group(0) if digits else "", id=identifier)
                       for m in spec.get("mirrors", ())]
            partial.write_bytes(_download_from([url, *mirrors], timeout=60))
            partial.replace(destination)
        except urllib.error.HTTPError as exc:
            partial.unlink(missing_ok=True)
            if exc.code == 404:
                self._emit_error(
                    tr("fetch: {spec} has no entry {display}").format(spec=spec['label'], display=display)
                )
            else:
                self._emit_error(
                    tr("fetch: {spec} returned {code} for {display}").format(spec=spec['label'], code=exc.code, display=display)
                )
            return
        except urllib.error.URLError as exc:
            partial.unlink(missing_ok=True)
            # A certificate failure is not a missing entry and not a network
            # outage, and the raw OpenSSL string says so to nobody. Name it.
            reason = exc.reason
            import ssl

            if isinstance(reason, ssl.SSLError):
                self._emit_error(
                    tr("fetch: could not verify {spec}'s certificate. This Python has no usable CA bundle -- installing 'certifi' in the environment running ChiSurf fixes it.").format(spec=spec['label'])
                )
            else:
                self._emit_error(
                    tr("fetch: could not reach {spec} for {display}: {reason}").format(spec=spec['label'], display=display, reason=reason)
                )
            return
        except Exception as exc:
            partial.unlink(missing_ok=True)
            self._emit_error(
                tr("fetch: could not get {display} from {spec}: {exc}").format(display=display, spec=spec['label'], exc=exc)
            )
            return

        try:
            self._load_fetched(window, destination, object_label, name)
        except Exception as exc:
            self._emit_error(tr("fetch: {display} downloaded but would not load: {exc}").format(display=display, exc=exc))
            return
        self._emit_message(
            tr("fetch: loaded {loaded_name} from {spec}").format(loaded_name=self._loaded_name(object_label), spec=spec['label'])
        )


def _download_from(urls: list[str], timeout: float) -> bytes:
    """The file from the first of *urls* that has it.

    A server that answers "no such entry" is believed. When none can be reached the
    error is that of the first one, the address a reader expects to see.
    """
    from ...io.net import download

    first: Exception | None = None
    for url in urls:
        try:
            return download(url, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - any failure is a reason to ask the next one
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
                raise
            first = first or exc
    assert first is not None
    raise first


def _fetch_emdb_contour_level(num: str) -> float | None:
    """Fetch the author-recommended contour level for an EMDB map."""
    try:
        header = f"structures/EMD-{num}/header/emd-{num}.xml"
        raw = _download_from([f"https://files.wwpdb.org/pub/emdb/{header}",
                              f"https://ftp.ebi.ac.uk/pub/databases/emdb/{header}"], timeout=10)
        if raw:
            import xml.etree.ElementTree as ET

            root = ET.fromstring(raw)
            for el in root.iter():
                if el.tag.lower() == "level" and el.text:
                    try:
                        val = float(el.text.strip())
                        if np.isfinite(val):
                            return val
                    except ValueError:
                        pass
    except Exception:
        pass
    return None


__all__ = ["LoaderCommands", "_fetch_emdb_contour_level"]


def _register_builtin_fetch_sources() -> None:
    """The ``REPOSITORIES`` table, as fetch sources -- in its order (PDB last, the catch-all)."""
    for name, spec in LoaderCommands.REPOSITORIES.items():
        FETCH.register(FetchSource(
            name=name, label=spec["label"], url=spec["url"], suffix=spec["suffix"],
            mirrors=spec.get("mirrors", ()),
            normalise=spec["normalise"], pattern=spec.get("pattern"), resolve=spec.get("resolve"),
        ), owner="core")


_register_builtin_fetch_sources()
