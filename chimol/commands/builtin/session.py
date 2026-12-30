"""Session commands: ``session_save``, ``session_load``, and the ``.pse`` hook.

PyMOL keeps a whole working state in one file and reaches it through ``save`` and
``load`` by extension. Both spellings exist here: the explicit
``session_save``/``session_load`` pair, and the extension dispatch that lets
``save figure.pse`` do what a PyMOL user expects it to.
"""

from __future__ import annotations

from pathlib import Path

from chimol.i18n import tr

import numpy as np

from ...core.services.session import (
    register_session_section,
    SessionError,
    load_session,
    read_manifest,
    save_session,
)
from ..base import BaseCmd
from ..registry import command

#: Extensions that mean "a whole session" rather than "a structure".
SESSION_SUFFIXES = (".pse", ".cms", ".chimol")


class SessionMixin(BaseCmd):
    """Save and restore everything the viewer holds."""

    @command("session_save", aliases=("save_session",))
    def session_save(self, filename: str = "") -> None:
        """Write the whole session -- objects, colours, camera, scenes, settings.

        Parameters
        ----------
        filename : str
            Destination. ``.pse``, ``.cms`` and ``.chimol`` all mean a session;
            ``save`` routes those extensions here too.

        Notes
        -----
        The file is **chimol's own format**, not PyMOL's ``.pse`` (which is a
        pickle of PyMOL's C structures). Writing to ``.pse`` is allowed because
        that is the extension a PyMOL user will type, and it says so rather than
        letting the file be discovered as unreadable later.
        """
        if not str(filename).strip():
            self._emit_error(tr("Usage: session_save <filename>"))
            return
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        path = Path(str(filename)).expanduser()
        if not path.suffix:
            path = path.with_suffix(".cms")
        try:
            result = save_session(viewer, path, scenes=self._scene_store, owner=self)
        except Exception as exc:
            self._emit_error(tr("session_save: {exc}").format(exc=exc))
            return

        message = tr("session_save: {count} objects -> {path}").format(
            count=result["objects"], path=path)
        if path.suffix.lower() == ".pse":
            message += tr(" (chimol's own session format; PyMOL cannot read it)")
        self._emit_message(message)
        if result["skipped"]:
            # Naming what could not be carried beats a session that silently
            # comes back missing something.
            self._emit_message(
                tr("session_save: not saved -- ") + ", ".join(result["skipped"])
            )

    @command("session_load", aliases=("load_session",))
    def session_load(self, filename: str = "") -> None:
        """Restore a session written by ``session_save``, replacing the current one.

        Parameters
        ----------
        filename : str
            A chimol session file.
        """
        if not str(filename).strip():
            self._emit_error(tr("Usage: session_load <filename>"))
            return
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        path = Path(str(filename)).expanduser()
        if not path.exists():
            self._emit_error(tr("session_load: no such file: {path}").format(path=path))
            return
        try:
            result = load_session(viewer, path, scenes=self._scene_store, owner=self)
        except SessionError as exc:
            self._emit_error(tr("session_load: {exc}").format(exc=exc))
            return
        except Exception as exc:
            self._emit_error(tr("session_load: could not read {path}: {exc}").format(path=path, exc=exc))
            return

        if window is not None:
            for attr in ("refresh_objects", "update_sequence_view"):
                method = getattr(window, attr, None)
                if callable(method):
                    try:
                        method()
                    except Exception:
                        pass
        # The settings came back into the config, but the few that the viewer
        # holds itself (the background above all) are pushed by `set`, not
        # read per frame: a session saved on white reloaded on black.
        self._reapply_viewer_settings(viewer)
        # After the refresh, not before: rebuilding the panel re-zooms, which
        # replaced the session's camera distance and clip planes with ones
        # derived from the molecule's bounding sphere. The rotation and pivot
        # survived, so the view looked restored while the framing was not.
        if result.get("view"):
            try:
                viewer.set_view_state([float(v) for v in result["view"]])
            except Exception:
                pass
        self._emit_message(tr("session_load: {result} objects from {path}").format(result=result['objects'], path=path))
        if result["skipped"]:
            self._emit_message(
                tr("session_load: was not in the session -- ")
                + ", ".join(result["skipped"])
            )

    def _reapply_viewer_settings(self, viewer) -> None:
        """Push the config values the viewer caches (background, lens) back into it."""
        from ..apply import apply_config_path  # noqa: PLC0415
        from ...core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

        for path in (("background",), ("camera", "field_of_view"), ("camera", "orthoscopic"),
                     ("selection", "mouse_selection_mode"), ("renderer", "max_fps")):
            node = _DISPLAY_CONFIG
            for part in path:
                node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                continue
            try:
                apply_config_path(viewer, path, node, rebuild=False)
            except Exception:  # noqa: BLE001 - one setting must not stop the load
                pass
        try:
            viewer.update_view()
        except Exception:  # noqa: BLE001
            pass

    @command("session_info")
    def session_info(self, filename: str = "") -> None:
        """Report what a session file holds, without loading it.

        Parameters
        ----------
        filename : str
            A chimol session file.
        """
        if not str(filename).strip():
            self._emit_error(tr("Usage: session_info <filename>"))
            return
        path = Path(str(filename)).expanduser()
        if not path.exists():
            self._emit_error(tr("session_info: no such file: {path}").format(path=path))
            return
        try:
            manifest, arrays = read_manifest(path)
        except SessionError as exc:
            self._emit_error(tr("session_info: {exc}").format(exc=exc))
            return

        objects = manifest.get("objects") or []
        names = ", ".join(str(o.get("name")) for o in objects) or "none"
        groups = sorted({o.get("group") for o in objects if o.get("group")})
        self._emit_message(
            tr("session_info: version {get}, {n_objects} objects ({names}), {n_value} scenes, {n_groups} groups, {n_arrays} arrays").format(get=manifest.get('version'), n_objects=len(objects), names=names, n_value=len(manifest.get('scenes') or []), n_groups=len(groups), n_arrays=len(arrays))
        )

    # ------------------------------------------------------------------ #
    # Extension dispatch, so `save x.pse` / `load x.pse` work
    # ------------------------------------------------------------------ #


# -- named selections travel with the session ------------------------------- #
#
# They live on the command layer (`_named_selections`), not on the viewer, so
# `session_save` never wrote them: a reloaded session answered `count_atoms
# site` with "Invalid selection name". Stored as per-object atom masks keyed by
# object *name* -- ids are reassigned on load, names are what a session keeps.

def _save_named_selections(_viewer, owner):
    stored = getattr(owner, "_named_selections", None) or {}
    out = {}
    for key, entry in stored.items():
        parts = entry.get("objects") or [entry]
        rows = [{"name": str(p.get("name") or ""),
                 "mask": np.asarray(p.get("mask") or [], dtype=bool)}
                for p in parts if p.get("name")]
        if rows:
            out[str(key)] = rows
    return out or None


def _restore_named_selections(viewer, owner, data) -> None:
    stored = getattr(owner, "_named_selections", None)
    if stored is None:
        return
    stored.clear()
    if not isinstance(data, dict):
        return
    by_name = {}
    for object_id, entry in getattr(viewer, "objects", {}).items():
        by_name.setdefault(str(getattr(entry, "name", "") or object_id), object_id)
    for key, rows in data.items():
        parts = []
        for row in rows or ():
            obj_id = by_name.get(str(row.get("name")))
            if obj_id is None:
                continue
            mask = np.asarray(row.get("mask") if row.get("mask") is not None else [], dtype=bool)
            try:
                indices = list(owner._residue_indices_for_atom_mask(viewer, obj_id, row["name"], mask))
            except Exception:  # noqa: BLE001 - the atoms are what matter
                indices = []
            parts.append({"object_id": obj_id, "name": row["name"],
                          "mask": [bool(v) for v in mask], "indices": indices})
        if parts:
            first = parts[0]
            stored[str(key)] = {"object_id": first["object_id"], "name": first["name"],
                                "mask": list(first["mask"]), "indices": list(first["indices"]),
                                "objects": parts}


register_session_section("selections", _save_named_selections, _restore_named_selections)
