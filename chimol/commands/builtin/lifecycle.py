from __future__ import annotations

import copy

from chimol.i18n import tr

from ..base import BaseCmd
from ..registry import command
from ...core.selection.types import Selection


class LifecycleMixin(BaseCmd):
    """Object and session lifecycle commands."""


    @command("doctor", aliases=("diagnose",))
    def doctor(self) -> None:
        """Print what this viewer actually is, in one paste-able block.

        For the reports that begin "X does not work here": which chimol is
        running and from where, which host, whether there is a chrome to draw
        panels on, which plugins loaded and which failed *and why*, what is
        registered (panels, commands, menu rows, formats, representations),
        what is open, and what the movie clock is doing.

        Every one of those has been the answer to a report at least once, and
        none of them is visible from a screenshot -- which is why "no such
        panel" was a dead end and this is not.
        """
        import platform  # noqa: PLC0415
        import sys  # noqa: PLC0415

        import chimol  # noqa: PLC0415
        from ...core.services.representations import REPRESENTATIONS  # noqa: PLC0415
        from ...io.registry import FETCH, FORMATS  # noqa: PLC0415
        from ...plugins.api import holds  # noqa: PLC0415
        from ...ui.menus import bar as menus  # noqa: PLC0415

        say = self._emit_message
        version = getattr(chimol, "__version__", "")
        if not version:
            try:
                from importlib.metadata import version as _version  # noqa: PLC0415

                version = _version("chimol")
            except Exception:  # noqa: BLE001 - a source checkout has no metadata
                version = tr("(source checkout)")
        say(tr("chimol {version} from {path}").format(version=version, path=chimol.__file__))
        say(tr("python {version} on {platform}").format(version=sys.version.split()[0], platform=platform.platform()))

        window, viewer = self.window, getattr(self.window, "viewer", None)
        gui = getattr(viewer, "gui", None) if viewer is not None else None
        say(tr("host: {host}; viewer: {viewer}; chrome: {chrome}").format(
            host=type(window).__name__, viewer=type(viewer).__name__,
            chrome=tr("yes") if gui is not None else tr("NO -- panels cannot draw")))
        try:
            from ...core.settings.dirs import settings_dir  # noqa: PLC0415

            say(tr("settings: {settings_dir}").format(settings_dir=settings_dir()))
        except Exception:  # noqa: BLE001 - a missing settings dir is itself news
            say(tr("settings: unavailable"))

        loaded = getattr(self, "plugins", None)
        if loaded is None:
            say(tr("plugins: none (this command object was built with plugins=False)"))
        else:
            names = ", ".join(f"{n}({holds('plugin:' + n)})" for n in sorted(loaded.loaded))
            say(tr("plugins: {count} loaded -- {names}").format(count=len(loaded.loaded), names=names or tr("none")))
            for name, why in loaded.failed.items():
                say(tr("  FAILED {name}: {why}").format(name=name, why=why))

        # How this viewer came up, stage by stage. The first question asked of
        # a viewer that is missing a menu or a command is "did that feature
        # load, and when" -- and the answer is an ordering, not a list.
        record = getattr(self, "boot", None)
        if record is not None and record.stages:
            say(tr("boot: ") + " | ".join(
                f"{stage.name} {stage.ms:.0f}ms" + (f" FAILED {stage.error}" if stage.error else "")
                for stage in record.stages
            ))

        say(tr("panels: {names}").format(names=", ".join(self.panels.keys()) or tr("none")))
        say(tr("commands: {commands}; plugin representations: {representations}; formats: {formats}; fetch: {fetch}").format(
            commands=len(self.command_names()), representations=len(REPRESENTATIONS.names()),
            formats=len(FORMATS.suffixes()), fetch=len(FETCH.names())))
        rows = ", ".join(f"{title}({len(entries)})" for title, entries in menus.menu_bar())
        say(tr("menus: {rows}").format(rows=rows))

        # PRD-128: what the GPU renderer does with a frame.
        gpu = getattr(getattr(viewer, "renderer", None), "_gpu", None) if viewer is not None else None
        caps = getattr(gpu, "capabilities", None)
        if callable(caps):
            try:
                say(tr("rendering: {details}").format(details="; ".join(
                    f"{key} {value}" for key, value in caps().items())))
            except Exception as exc:  # noqa: BLE001 - a report must not raise
                say(tr("rendering: unavailable ({exc})").format(exc=exc))

        if gui is not None:
            open_windows = ", ".join(w.key for w in gui.windows if getattr(w, "visible", False))
            say(tr("windows open: {names}").format(names=open_windows or tr("none")))
        if viewer is not None:
            try:
                objects = ", ".join(
                    str(getattr(entry, "name", oid)) for oid, entry in viewer.objects.items()
                )
            except Exception:  # noqa: BLE001
                objects = "?"
            say(tr("objects: {names}").format(names=objects or tr("none")))
            playback = getattr(viewer, "playback", None)
            if playback is not None:
                say((tr("movie: playing at frame {frame:g} of {total}") if playback.running
                     else tr("movie: stopped at frame {frame:g} of {total}")).format(
                    frame=viewer.get_frame_position(), total=viewer.get_total_frames()))

    @command("plugins")
    def plugins(self, action: str = "list", argument: str = "") -> None:
        """List, reload or find the plugins (``plugins``, ``plugins reload``, ``plugins dir``).

        Plugins load from ``chimol/plugins/`` (built-in and any folder copied
        there), from ``~/.chimol/plugins`` and ``CHIMOL_PLUGIN_DIRS`` (drop-in:
        a folder with an ``__init__.py`` defining ``plugin``), and from the
        ``chimol.plugins`` entry-point group. ``plugins dir`` prints (and
        creates) the user folder; ``plugins reload`` re-scans everything.
        """
        from ...plugins import plugin_dirs, reload_plugins, user_plugin_dir  # noqa: PLC0415

        wanted = str(action or "list").strip().lower()
        loaded = getattr(self, "plugins", None)
        if wanted in ("list", "ls", ""):
            if loaded is None or not loaded.loaded:
                self._emit_message(tr("plugins: none loaded"))
            for name, entry in (loaded.loaded.items() if loaded else ()):
                self._emit_message(f"  {name:<14} {entry.source:<12} {entry.ref}")
            for name, why in (loaded.failed.items() if loaded else ()):
                self._emit_message(tr("  {name:<14} FAILED       {why}").format(name=name, why=why))
            dirs = ", ".join(str(d) for d in plugin_dirs())
            self._emit_message(tr("plugins: drop-in folders: {dirs}").format(dirs=dirs))
            return
        if wanted == "dir":
            folder = user_plugin_dir()
            folder.mkdir(parents=True, exist_ok=True)
            self._emit_message(tr("plugins: {folder}").format(folder=folder))
            return
        if wanted == "reload":
            fresh = reload_plugins(self)
            names = ", ".join(fresh.names()) or "none"
            self._emit_message(tr("plugins: reloaded -- {names}").format(names=names))
            for name, why in fresh.failed.items():
                self._emit_error(tr("plugins: {name} failed: {why}").format(name=name, why=why))
            return
        self._emit_error(tr("Usage: plugins [list|dir|reload]"))

    @command("activate")
    def activate(self, name: str = "") -> None:
        """Make an object the active one (``activate name``).

        What a click on a name in the object list does now that visibility
        moved onto the eye: the active object is the one the density panel,
        the hierarchy and the per-object commands act on by default.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        wanted = self._unquote_name(name).strip()
        if not wanted:
            self._emit_error(tr("Usage: activate <object>"))
            return
        # `LoaderCommands`, not `LoaderMixin`: the class was renamed and this
        # call site was not, so `activate` raised ImportError on every run --
        # including from the object list, which is how a density map could not
        # be made the active one and the density panel could not be switched to
        # it. The stale name survived in `loader.__all__` too, where nothing
        # imports it and nothing checked.
        from .loader import LoaderCommands

        object_id = LoaderCommands._object_id_for_name(viewer, wanted)
        if object_id is None:
            self._emit_error(tr("activate: no object called {wanted!r}").format(wanted=wanted))
            return
        try:
            viewer.set_active_object(str(object_id))
        except Exception as exc:
            self._emit_error(tr("activate: {exc}").format(exc=exc))
            return
        self._emit_message(tr("activate: {wanted} is the active object").format(wanted=wanted))

    @command("create")
    def create(self, name: str = "", selection: Selection = "") -> None:
        """Make a new object from a selection (PyMOL ``create name, selection``).

        The new object sits exactly where the selected atoms are, so it overlays
        the structure it came from; ``extract`` is the same but also removes the
        atoms from the source.
        """
        self._create_or_extract(name, selection, extract=False)

    @command("extract")
    def extract(self, name: str = "", selection: Selection = "") -> None:
        """Move a selection into a new object (PyMOL ``extract``).

        Unlike ``create`` this **removes** the atoms from the source, which is how
        you pull a ligand or a chain out for separate treatment rather than
        duplicating it.
        """
        self._create_or_extract(name, selection, extract=True)

    def _create_or_extract(self, name: str, sel, *, extract: bool) -> None:
        verb = "extract" if extract else "create"
        target = str(name).strip()
        selection = str(sel).strip()
        if not target or not selection:
            self._emit_error(tr("Usage: {verb} <name>, <selection>").format(verb=verb))
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        try:
            source_id, _, mask = self._resolve_selection_to_atom_mask(
                viewer, selection
            )
        except Exception as exc:
            self._emit_error(f"{verb}: {exc}")
            return

        import numpy as np

        if mask is None or not np.asarray(mask, dtype=bool).any():
            self._emit_error(tr("{verb}: '{selection}' matched no atoms").format(verb=verb, selection=selection))
            return

        n = int(np.count_nonzero(np.asarray(mask, dtype=bool)))
        try:
            new_id = viewer.create_from_selection(
                mask, name=target, source_id=source_id, extract=extract
            )
        except Exception as exc:
            self._emit_error(tr("{verb} failed: {exc}").format(verb=verb, exc=exc))
            return

        if new_id is None:
            self._emit_error(tr("{verb}: could not build '{target}'").format(verb=verb, target=target))
            return

        # The object list is the window's, not the viewer's, so it has to be told.
        refresh = getattr(window, "refresh_objects", None)
        if callable(refresh):
            try:
                refresh()
            except Exception:
                pass

        moved = "moved" if extract else "copied"
        # The name it *got*, which carries a `_2` when the one asked for was
        # taken. Reporting the requested name sends the user to the object that
        # was already there.
        try:
            made = str(getattr(viewer.objects.get(new_id), "name", "") or target)
        except Exception:  # noqa: BLE001
            made = target
        self._emit_message(tr("{verb}: {moved} {n} atoms into '{made}'").format(verb=verb, moved=moved, n=n, made=made))

    @command("delete", aliases=("del",))
    def delete(self, *targets_in: str) -> None:
        """Delete objects by id/name, or delete all loaded objects."""
        if not targets_in:
            self._emit_error(tr("Usage: delete <object_name|id|all> [more ...]"))
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        targets = [(token or "").strip() for token in targets_in if (token or "").strip()]
        if not targets:
            self._emit_error(tr("Usage: delete <object_name|id|all> [more ...]"))
            return

        removed: list[str] = []
        failed: list[str] = []

        if any(target.lower() in ("all", "*") for target in targets):
            # A streaming container is not an object, so nothing below reaches
            # it -- and "delete all" that leaves 10^9 atoms streaming is not
            # what anyone means. Every demo starts with this line.
            closer = getattr(viewer, "close_container", None)
            if callable(closer) and getattr(viewer, "container", None) is not None:
                closer()
                removed.append("container")
            try:
                objects = list(viewer.list_objects())
            except Exception as exc:
                self._emit_error(tr("Failed to list objects: {exc}").format(exc=exc))
                return
            for obj in objects:
                oid = str(obj.get("id", "")).strip()
                if not oid:
                    continue
                if oid not in viewer.objects:
                    # Removed as a side effect of an earlier one -- a dye
                    # takes its mean bead with it, and `delete all` walking
                    # the list then meets the bead already gone. That is the
                    # delete succeeding, not failing.
                    continue
                oname = str(obj.get("name") or oid).strip()
                try:
                    ok = bool(viewer.remove_object(oid))
                except Exception:
                    ok = False
                if ok:
                    removed.append(f"{oname} ({oid})")
                else:
                    failed.append(oname)
            self._named_selections.clear()
        else:
            for target in targets:
                obj = self._find_object_by_name(viewer, target)
                if obj is None:
                    if target.lower() in self._named_selections:
                        del self._named_selections[target.lower()]
                        removed.append(target)
                    elif self._delete_measurement(viewer, target):
                        # A measurement is an object in PyMOL's sense -- it has
                        # a name, a row in the object list and an on/off switch
                        # -- and `delete` is how you get rid of one. It was not
                        # in `_objects`, so this reported "Not found" for a name
                        # sitting in the list the user was reading it from.
                        removed.append(target)
                    else:
                        failed.append(target)
                    continue

                oid = str(obj.get("id", "")).strip()
                oname = str(obj.get("name") or oid).strip()
                if not oid:
                    failed.append(target)
                    continue

                try:
                    ok = bool(viewer.remove_object(oid))
                except Exception:
                    ok = False

                if ok:
                    removed.append(f"{oname} ({oid})")
                else:
                    failed.append(target)

        self._refresh_window_objects(window)

        if removed:
            self._emit_message(tr("Deleted: ") + ", ".join(removed))
        if failed:
            self._emit_error(tr("Not found or failed: ") + ", ".join(failed))

    @staticmethod
    def _delete_measurement(viewer, name: str) -> bool:
        """Remove a named measurement, if that is what *name* is.

        Assigned through the viewer's ``measurements`` property so the object
        list notices -- which is the whole point of that property existing.
        """
        try:
            current = dict(viewer.measurements or {})
        except Exception:  # noqa: BLE001
            return False
        key = next((k for k in current if str(k) == str(name)), None)
        if key is None:
            return False
        current.pop(key, None)
        viewer.measurements = current
        try:
            viewer.update_view()
        except Exception:  # noqa: BLE001 - the row is gone either way
            pass
        return True

    #: PyMOL's group actions, from ``creating.py::group_action_dict``. ``auto``
    #: is resolved before dispatch, and ``ungroup`` is deprecated there in favour
    #: of the standalone command, so neither appears here.
    _GROUP_ACTIONS = (
        "add", "remove", "open", "close", "toggle", "auto",
        "ungroup", "empty", "purge", "excise", "raise",
    )

    @command("group")
    def group(self, name: str = "", members: str = "", action: str = "auto") -> None:
        """Collect objects under one panel row (PyMOL ``group``).

        ``group kinases, 1oky 1pkg`` puts those objects in a group; ``group
        kinases, close`` collapses it. With no members and an existing name the
        default ``auto`` toggles it open or closed, which is what PyMOL does.

        Parameters
        ----------
        name : str
            Group name. It is a row in the object panel, not an object.
        members : str, optional
            Space-separated object names. When this names an *action* instead --
            ``group kinases, close`` -- it is read as one, matching PyMOL's own
            two-meanings-for-one-argument behaviour.
        action : str, optional
            One of ``add``, ``remove``, ``open``, ``close``, ``toggle``,
            ``auto``, ``empty``, ``purge``, ``excise``, ``raise``.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        group_name = str(name).strip().rstrip(",")
        if not group_name:
            self._emit_error(tr("Usage: group <name> [, <members> | <action>]"))
            return

        member_text = str(members).strip()
        act = str(action).strip().lower() or "auto"

        # PyMOL lets the second argument carry an action -- `group kinases,
        # close` -- because that is how the menu writes it. Honour that before
        # treating the text as object names, or "close" becomes a missing object.
        if member_text.lower() in self._GROUP_ACTIONS and act == "auto":
            act = member_text.lower()
            member_text = ""

        if act not in self._GROUP_ACTIONS:
            self._emit_error(
                tr("Unknown group action '{act}'. Use one of: ").format(act=act)
                + ", ".join(self._GROUP_ACTIONS)
            )
            return

        if act == "ungroup":
            self._emit_message(
                tr("action=ungroup is deprecated; use the 'ungroup' command")
            )
            act = "remove"

        existing = viewer.group_names()
        if act == "auto":
            act = "add" if member_text else ("toggle" if group_name in existing else "add")

        if act in ("open", "close", "toggle"):
            if group_name not in existing:
                self._emit_error(tr("No group named '{group_name}'").format(group_name=group_name))
                return
            want = (
                True if act == "open"
                else False if act == "close"
                else not viewer.is_group_open(group_name)
            )
            viewer.set_group_open(group_name, want)
            self._refresh_object_panel()
            self._emit_message(
                tr("group {group_name} {value}").format(group_name=group_name, value='opened' if want else 'closed')
            )
            return

        if act in ("empty", "purge", "excise"):
            ids = viewer.group_members(group_name)
            if not ids:
                self._emit_error(tr("No group named '{group_name}'").format(group_name=group_name))
                return
            for oid in ids:
                if act == "empty":
                    viewer.set_object_group(oid, None)
                else:
                    viewer.remove_object(oid)
            self._refresh_object_panel()
            verb = {"empty": "emptied", "purge": "purged", "excise": "excised"}[act]
            self._emit_message(tr("group {group_name} {verb} ({n_ids} objects)").format(group_name=group_name, verb=verb, n_ids=len(ids)))
            return

        if act == "raise":
            ids = viewer.group_members(group_name)
            if not ids:
                self._emit_error(tr("No group named '{group_name}'").format(group_name=group_name))
                return
            viewer.move_objects_to_edge(ids, top=True)
            self._refresh_object_panel()
            self._emit_message(tr("group {group_name} raised").format(group_name=group_name))
            return

        # add / remove
        if not member_text:
            self._emit_error(tr("Usage: group {group_name}, <members>").format(group_name=group_name))
            return
        wanted, missing = self._object_ids_for_names(viewer, member_text)
        if missing:
            self._emit_error(tr("No such object: ") + ", ".join(missing))
            return

        target = group_name if act == "add" else None
        rejected = [
            oid for oid in wanted if not viewer.set_object_group(oid, target)
        ]
        if rejected and act == "add":
            self._emit_error(tr("'{group_name}' cannot contain itself").format(group_name=group_name))
            return
        self._refresh_object_panel()
        template = (tr("{count} objects added to group {group}") if act == "add"
                    else tr("{count} objects removed from group {group}"))
        self._emit_message(template.format(count=len(wanted), group=group_name))

    @command("ungroup")
    def ungroup(self, members: str = "") -> None:
        """Take objects out of whatever group they are in (PyMOL ``ungroup``).

        Parameters
        ----------
        members : str
            Space-separated object names. A *group* name here empties that
            group, since that is the obvious reading and PyMOL accepts it.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        text = str(members).strip()
        if not text:
            self._emit_error(tr("Usage: ungroup <members>"))
            return

        released: list[str] = []
        unknown: list[str] = []
        for token in text.split():
            group_ids = viewer.group_members(token)
            if group_ids:
                released.extend(group_ids)
                continue
            obj = self._find_object_by_name(viewer, token)
            if obj is None:
                unknown.append(token)
                continue
            released.append(str(obj.get("id")))

        if unknown:
            self._emit_error(tr("No such object or group: ") + ", ".join(unknown))
            return
        for oid in released:
            viewer.set_object_group(oid, None)
        self._refresh_object_panel()
        self._emit_message(tr("{n_released} objects ungrouped").format(n_released=len(released)))

    @command("order")
    def order(self, names: str = "", sort: str = "", location: str = "current") -> None:
        """Reorder rows in the object panel (PyMOL ``order``).

        ``order 1dn2 1fgh 1rnd`` sets those three into that order; ``order *,
        yes`` sorts everything; ``order 1frg, location=top`` moves one to the
        top.

        Parameters
        ----------
        names : str
            Space-separated object names, or a pattern with ``*``.
        sort : str, optional
            ``yes`` to sort the matched names alphabetically instead of using
            the order given.
        location : str, optional
            ``current`` (default), ``top`` or ``bottom``.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        text = str(names).strip()
        if not text:
            self._emit_error(tr("Usage: order <names> [, <sort> [, <location>]]"))
            return

        where = str(location).strip().lower() or "current"
        if where not in ("current", "top", "bottom"):
            self._emit_error(tr("location must be one of: current, top, bottom"))
            return
        do_sort = str(sort).strip().lower() in ("yes", "1", "on", "true")

        matched, missing = self._object_ids_for_names(viewer, text, patterns=True)
        if missing:
            self._emit_error(tr("No such object: ") + ", ".join(missing))
            return
        if not matched:
            self._emit_error(tr("'{text}' matched no objects").format(text=text))
            return

        if do_sort:
            by_name = {
                str(o.get("id")): str(o.get("name", "")) for o in viewer.list_objects()
            }
            matched = sorted(matched, key=lambda oid: by_name.get(oid, "").lower())

        if where == "current":
            viewer.reorder_objects(matched)
        else:
            viewer.move_objects_to_edge(matched, top=(where == "top"))
        self._refresh_object_panel()
        self._emit_message(tr("order: {n_matched} objects, {where}").format(n_matched=len(matched), where=where))

    # ------------------------------------------------------------------ #
    # Group/order helpers
    # ------------------------------------------------------------------ #
    def _object_ids_for_names(
        self, viewer, text: str, *, patterns: bool = False
    ) -> tuple[list[str], list[str]]:
        """Resolve space-separated object names to ids, in panel order.

        A group name expands to its members, so every command that takes object
        names takes a group too -- which is what PyMOL means by "a group can be
        used as an argument to a command".

        Parameters
        ----------
        viewer : Viewer
            The viewer to resolve against.
        text : str
            Space-separated names.
        patterns : bool, optional
            Allow ``*`` wildcards, as ``order`` does.

        Returns
        -------
        tuple of list of str
            ``(ids in the order the names were given, names that matched
            nothing)``. The *given* order is kept because ``order lig nag``
            means exactly that -- resolving to panel order instead made the
            command a no-op whenever the names were already in panel order,
            which is most of the time. A group or pattern expands to several
            ids, and those take panel order among themselves, since the name
            said nothing about how to arrange them.
        """
        import fnmatch

        objects = viewer.list_objects()
        panel = [str(o.get("id")) for o in objects]
        names = {str(o.get("id")): str(o.get("name", "")) for o in objects}

        found: list[str] = []
        missing: list[str] = []

        def _extend(ids: list[str]) -> None:
            for oid in ids:
                if oid not in found:
                    found.append(oid)

        for token in str(text).split():
            if patterns and ("*" in token or "?" in token):
                hits = [
                    oid for oid in panel
                    if fnmatch.fnmatch(names.get(oid, "").lower(), token.lower())
                ]
                # A pattern matching nothing is not a typo the way a plain name
                # is; `order 1dn2_*, yes` on a session without them is harmless.
                _extend(hits)
                continue
            group_ids = viewer.group_members(token)
            if group_ids:
                _extend([oid for oid in panel if oid in set(group_ids)])
                continue
            obj = self._find_object_by_name(viewer, token)
            if obj is None:
                missing.append(token)
                continue
            _extend([str(obj.get("id"))])
        return found, missing

    def _refresh_object_panel(self) -> None:
        """Ask the window to redraw its object list, if there is one."""
        window = getattr(self, "window", None)
        method = getattr(window, "refresh_objects", None)
        if callable(method):
            try:
                method()
            except Exception:
                pass

    @command("reinitialize", aliases=("reinit",))
    def reinitialize(self, what: str = "everything") -> None:
        """Reset Chimol, as PyMOL's ``reinitialize`` does.

        Three steps, and each belongs to whoever owns the state:

        1. the **viewer** forgets the session -- ``reset_session``, in
           ``core/viewer/session.py`` -- which stops its clock, ends its wizard, empties its object store,
           puts its display and camera back, tells the chrome to reset itself
           -- the chrome closes the windows commands opened, because it is the
           chrome that knows which those are -- and publishes ``session.reset``
           for anything else that is holding something;
        2. the **settings** go back to what the package ships;
        3. the **host** re-reads its object list.

        This command used to be the inventory itself: delete the objects, put
        back these eight flags, that camera, those overrides, close this panel,
        stop that clock. An inventory kept by the caller is a list of what
        somebody remembered, which is why every round of "reinit does not reset
        X" was answered by another line rather than by the reset being right.

        Parameters
        ----------
        what : str, optional
            ``everything`` (the default, also spelled ``all``) or ``settings``.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        what = (what or "everything").strip().lower()
        if what in ("all", "*"):
            what = "everything"
        if what not in ("everything", "settings", "store_defaults", "original_settings", "purge_defaults"):
            self._emit_error(tr("Usage: reinitialize [everything|settings]"))
            return

        everything = what == "everything"
        try:
            viewer.reset_session(keep_objects=not everything)
        except Exception as exc:  # noqa: BLE001 - report it, do not half-reset silently
            self._emit_error(tr("Failed to reinitialize: {exc}").format(exc=exc))
            return
        if everything:
            self._named_selections.clear()

        restored = self._restore_shipped_settings(viewer) if everything else 0
        self._refresh_window_objects(window)
        note = tr("; {count} setting(s) back to defaults").format(count=restored) if restored else ""
        self._emit_message(tr("Reinitialized {what}{note}").format(what=what, note=note))

    @command("copy")
    def copy(self, target: str = "", source: str = "") -> None:
        """Create a new object by copying an existing object."""
        target = (target or "").strip()
        source = (source or "").strip()
        if not target or not source:
            self._emit_error(tr("Usage: copy target, source"))
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        src = self._find_object_by_name(viewer, source)
        if src is None:
            self._emit_error(tr("Unknown source object: {source}").format(source=source))
            return

        src_id = str(src.get("id", "")).strip()
        if not src_id:
            self._emit_error(tr("Unknown source object: {source}").format(source=source))
            return

        # `copy_object` is declared in `ViewerAPI`, so it is there. This asked
        # whether it was, and kept a `_copy_object_fallback` -- a second, worse
        # implementation of copying, reachable on no host -- against the answer
        # "no". A caller that re-asks whether a declared name exists is a
        # caller carrying a branch nothing can run and nothing can test.
        try:
            new_id = viewer.copy_object(src_id, name=target)
        except Exception as exc:
            self._emit_error(tr("Failed to copy {source}: {exc}").format(source=source, exc=exc))
            return

        if not new_id:
            self._emit_error(tr("Failed to copy {source}").format(source=source))
            return

        self._refresh_window_objects(window)
        self._emit_message(tr("Copied {source} to {target}").format(source=source, target=target))

    @command("set_name")
    def set_name(self, old_name: str = "", new_name: str = "") -> None:
        """Rename a loaded object (PyMOL ``set_name old, new``)."""
        old_name = (old_name or "").strip()
        new_name = (new_name or "").strip()
        if not old_name or not new_name:
            self._emit_error(tr("Usage: set_name old_name, new_name"))
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        obj = self._find_object_by_name(viewer, old_name)
        if obj is None:
            self._emit_error(tr("Unknown object: {old_name}").format(old_name=old_name))
            return

        oid = str(obj.get("id", "")).strip()
        entry = viewer.objects.get(oid)
        if entry is None:
            self._emit_error(tr("Unknown object: {old_name}").format(old_name=old_name))
            return

        # Through the viewer, which keeps names unique: renaming one object
        # onto another's name is the same defect as loading two with one name,
        # and this was the other way in.
        try:
            chosen = viewer.rename_object(oid, new_name)
        except Exception:  # noqa: BLE001 - a viewer without the method
            entry.name = new_name
            chosen = new_name
        self._refresh_window_objects(window)
        if chosen != new_name:
            self._emit_message(
                tr("Renamed {old_name} to {chosen} ({new_name} was taken)").format(old_name=old_name, chosen=chosen, new_name=new_name)
            )
        else:
            self._emit_message(tr("Renamed {old_name} to {chosen}").format(old_name=old_name, chosen=chosen))

    def _restore_shipped_settings(self, viewer) -> int:
        """Put every display setting back to the value the package ships.

        The settings are a store of their own with a lifetime of their own --
        `reinitialize settings` resets them and nothing else -- so this stays
        here rather than in ``Viewer.reset_session`` (``core/viewer/session.py``),
        which is about the *session*.

        Restoring the config is not the same as restoring the viewer: a handful
        of values are held by the renderer rather than re-read (the background
        above all), so putting `k` back in the config left the screen exactly
        as red as it was and the reset reported a number while changing nothing
        anyone could see. Each restored key is applied.

        Returns
        -------
        int
            How many settings were put back.
        """
        restored = 0
        try:
            from ..apply import apply_config_path  # noqa: PLC0415
            from ...core.settings.config import _DISPLAY_CONFIG, restore_package_defaults  # noqa: PLC0415

            names = restore_package_defaults()
            restored = len(names)
            for name in names:
                path = tuple(p for p in str(name).split(".") if p)
                node, found = _DISPLAY_CONFIG, True
                for part in path:
                    if not isinstance(node, dict) or part not in node:
                        found = False
                        break
                    node = node[part]
                if found:
                    apply_config_path(viewer, path, node, rebuild=False)
        except Exception:  # noqa: BLE001 - a reset must not fail half-way
            pass

        # The window layout is not a display *setting* -- it is saved
        # separately -- so restoring the config does not touch it.
        reset = getattr(viewer.gui, "reset_windows", None)
        if callable(reset):
            try:
                reset()
            except Exception:  # noqa: BLE001
                pass
        return restored

    def _refresh_window_objects(self, window) -> None:
        try:
            if window is not None:
                window.refresh_objects()
        except Exception:
            pass

    @command("split_chains", pymol=False)
    def split_chains(self, prefix: str = "", group: str = "") -> None:
        """Split the active object into one object per chain (PyMOL ``split_chains``).

        Parameters
        ----------
        prefix : str, optional
            Name prefix for the new objects; the source object's name by default.
        group : str, optional
            Collect the new objects into this group, as PyMOL's ``group``
            argument does.

        Notes
        -----
        The source object is **hidden** afterwards, which is what PyMOL does
        (``_self.disable(model)`` at the end of its own ``split_chains``).
        Leaving it visible draws the whole structure on top of every chain copy:
        two cartoons per residue, in the same place, fighting for the depth
        buffer. That is not a subtle difference -- it is what "the cartoons look
        weird after split_chains" is.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        try:
            active_id = viewer.get_active_object_id()
        except Exception:
            active_id = None
        if active_id is None:
            self._emit_error(tr("No active object for split_chains"))
            return

        before = {str(o.get("id")) for o in viewer.list_objects()}
        prefix = (prefix or "").strip() or None

        try:
            viewer.split_chains(prefix=prefix, object_ids=[active_id])
        except Exception as exc:
            self._emit_error(tr("Failed to split chains: {exc}").format(exc=exc))
            return

        created = [
            str(o.get("id")) for o in viewer.list_objects()
            if str(o.get("id")) not in before
        ]

        # Hide the source, as PyMOL does. Not delete: the split is meant to be
        # undoable by re-enabling it, and the original still carries anything the
        # per-chain copies do not (inter-chain measurements, say).
        if created:
            try:
                if window is not None and hasattr(window, "set_object_visible"):
                    window.set_object_visible(active_id, False)
                else:
                    viewer.set_object_visible(active_id, False)
            except Exception:
                pass

        target = str(group).strip()
        if target and created:
            for object_id in created:
                viewer.set_object_group(object_id, target)

        self._refresh_window_objects(window)
        self._emit_message(
            tr("split_chains: {n_created} chains").format(n_created=len(created))
            + (tr(" in group {target}").format(target=target) if target and created else "")
            + (tr(" (source hidden)") if created else "")
        )
