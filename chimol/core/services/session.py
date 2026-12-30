"""Saving and restoring a whole chimol session.

PyMOL's ``save x.pse`` writes every object, its representations, its colours, the
camera and the settings, and ``load x.pse`` puts them all back. That is the unit
of work people actually keep -- a figure in progress is a session, not a PDB file
plus a note about what was typed.

Format
------
A zip container holding

* ``manifest.json`` -- everything JSON can carry: names, groups, flags, the view,
  the scene table, the display settings, and the list of anything that could not
  be carried;
* ``arrays.npz`` -- every NumPy array, keyed by where it came from.

Not PyMOL's ``.pse``, which is a pickle of PyMOL's own C structures; nothing
outside PyMOL can read one and chimol does not pretend to. Saving to ``.pse``
therefore says so, and loading a real PyMOL session reports that plainly instead
of failing with a decoding error.

The object field list is **derived from the state dataclass**, not written out
here. A hand-kept list of 53 fields drifts the first time one is added, and the
drift is silent: the session saves, reloads, and quietly lacks whatever was new.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import zipfile
from typing import Any

import numpy as np

from ..model.object_state import _MolViewObjectState

logger = logging.getLogger(__name__)

#: Bumped when the layout changes in a way an older reader cannot handle.
SESSION_VERSION = 1

#: Marker for a value that lives in the npz rather than the manifest.
_ARRAY = "__array__"
_SET = "__set__"
_TUPLE = "__tuple__"
#: A plugin representation's per-object state (``RepState``): its visibility
#: and ``show rep, sele`` mask. Its ``cache`` is the builder's and is rebuilt.
_REP = "__rep__"
_PAIRS = "__pairs__"


#: Sections that things outside the viewer's own stores keep in a session -- a plugin's document, a
#: panel's selection: ``key -> (save, restore)``. ``save(viewer, owner)`` returns something
#: :func:`_encode` can carry (``None``: nothing to keep); ``restore(viewer, owner, data)`` puts it
#: back, and is called with ``None`` for a session that has no such section, so a document the
#: previous session left behind does not outlive the load. *owner* is the command layer that
#: ``session_save`` / ``session_load`` were typed into (a plugin keeps its state there).
_SECTIONS: dict[str, tuple[Any, Any]] = {}


def register_session_section(key: str, save, restore) -> None:
    """Make *key* part of every saved session (see :data:`_SECTIONS`); registering again replaces."""
    _SECTIONS[str(key)] = (save, restore)


class SessionError(Exception):
    """Raised when a file is not a chimol session, with the reason in the text."""


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #
def _encode(value: Any, key: str, arrays: dict[str, np.ndarray], skipped: list[str]):
    """Turn one value into something JSON can hold, banking arrays as we go.

    Anything neither JSON-able nor an array is **skipped by name** rather than
    dropped silently: the manifest carries the list, so a reloaded session can
    say what it could not bring back.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            # ``np.load(allow_pickle=False)`` refuses object arrays, so one in the file made the
            # whole session unreadable ("Object arrays cannot be loaded"): the built-in PDB
            # parser's residue names are such arrays. Text becomes a fixed-width string array.
            if not all(isinstance(item, str) for item in value.ravel()):
                skipped.append(f"{key} (object array)")
                return None
            value = value.astype(str)
        arrays[key] = value
        return {_ARRAY: key}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        if all(isinstance(name, str) for name in value):
            return {
                name: _encode(item, f"{key}.{name}", arrays, skipped)
                for name, item in value.items()
            }
        # JSON objects only have string keys, and some of ours are tuples: the
        # bond-edit map is keyed by an ``(i, j)`` atom pair. Skipping those keys
        # dropped every recorded bond *order* while keeping the bonds, so a
        # reloaded session had single bonds where doubles had been set. Stored as
        # key/value pairs instead, which any encodable key survives.
        return {
            _PAIRS: [
                [
                    _encode(name, f"{key}.k{i}", arrays, skipped),
                    _encode(item, f"{key}.v{i}", arrays, skipped),
                ]
                for i, (name, item) in enumerate(value.items())
            ]
        }
    if isinstance(value, set):
        return {
            _SET: [
                _encode(v, f"{key}.{i}", arrays, skipped)
                for i, v in enumerate(sorted(value, key=repr))
            ]
        }
    if isinstance(value, tuple):
        return {
            _TUPLE: [
                _encode(v, f"{key}.{i}", arrays, skipped)
                for i, v in enumerate(value)
            ]
        }
    if isinstance(value, list):
        return [
            _encode(v, f"{key}.{i}", arrays, skipped) for i, v in enumerate(value)
        ]
    from .representations import RepState  # noqa: PLC0415 - sibling, late

    if isinstance(value, RepState):
        # Every plugin representation (ellipsoids, ...) keeps one of these per
        # object; skipping them made *every* session_save report "not saved --
        # obj0.reps.ellipsoids" and come back with plugin reps hidden.
        return {_REP: {"visible": bool(value.visible),
                       "mask": _encode(value.mask, f"{key}.mask", arrays, skipped)}}
    skipped.append(f"{key} ({type(value).__name__})")
    return None


def _decode(value: Any, arrays: dict[str, np.ndarray]):
    """Inverse of :func:`_encode`."""
    if isinstance(value, dict):
        if _ARRAY in value:
            return arrays.get(value[_ARRAY])
        if _SET in value:
            return {_decode(v, arrays) for v in value[_SET]}
        if _TUPLE in value:
            return tuple(_decode(v, arrays) for v in value[_TUPLE])
        if _REP in value:
            from .representations import RepState  # noqa: PLC0415

            body = value[_REP]
            return RepState(visible=bool(body.get("visible")),
                            mask=_decode(body.get("mask"), arrays))
        if _PAIRS in value:
            return {
                _decode(k, arrays): _decode(v, arrays) for k, v in value[_PAIRS]
            }
        return {name: _decode(item, arrays) for name, item in value.items()}
    if isinstance(value, list):
        return [_decode(v, arrays) for v in value]
    return value


# --------------------------------------------------------------------------- #
# Save
# --------------------------------------------------------------------------- #
def save_session(viewer, path, *, scenes=None, owner=None) -> dict:
    """Write the viewer's whole session to ``path``.

    Parameters
    ----------
    viewer : Viewer
        The viewer to capture.
    path : str or pathlib.Path
        Destination file.
    scenes : SceneStore, optional
        The named scenes to include. They live on the command layer rather than
        on the viewer, so the caller has to hand them over.
    owner : object, optional
        The command layer; handed to the registered session sections
        (:func:`register_session_section`).

    Returns
    -------
    dict
        ``{"objects": n, "skipped": [...]}`` -- what went in, and by name
        anything that could not.
    """
    arrays: dict[str, np.ndarray] = {}
    skipped: list[str] = []
    state_fields = [f.name for f in dataclasses.fields(_MolViewObjectState)]

    from ...render.vol import is_vol_view  # noqa: PLC0415

    objects = []
    for index, (object_id, entry) in enumerate(viewer.objects.items()):
        if entry.placeholder:
            continue
        record = {
            "id": object_id,
            "name": entry.name,
            "visible": bool(entry.visible),
            "source_path": entry.source_path,
            "group": entry.group,
            "state": {},
        }
        for field_name in state_fields:
            value = getattr(entry.state, field_name, None)
            if field_name == "stream_view" or is_vol_view(value):
                continue  # an open file, noted by its path below
            record["state"][field_name] = _encode(
                value, f"obj{index}.{field_name}", arrays, skipped
            )
        # A `.tomo.pto` volume object: the VolView itself is a live handle
        # (an mmap, a residency cache) and encodes as nothing -- the session
        # carries its *path* and everything the user set on it, and the load
        # reopens the container into the same entry.
        if is_vol_view(getattr(entry.state, "volume", None)):
            view = entry.state.volume
            record["volume"] = {
                "path": str(view.index.path),
                "view": {
                    name: (list(value) if isinstance(value, tuple) else value)
                    for name, value in (
                        ("render_mode", view.render_mode),
                        ("colormap", view.colormap),
                        ("gamma", view.gamma),
                        ("slice_alpha", view.slice_alpha),
                        ("slice_mip", view.slice_mip),
                        ("crosshair", view.crosshair),
                        ("channel", view.channel),
                        ("time", view.time),
                    )
                },
                "slice_positions": _encode(
                    view.slice_positions, f"obj{index}.slice_positions",
                    arrays, skipped),
                "lut_levels": [
                    {**stop, "color": list(stop["color"])}
                    for stop in (view.lut_levels or [])
                ] or None,
                "channel_levels": [
                    [int(channel), [{**stop, "color": list(stop["color"])} for stop in stops or []]]
                    for channel, stops in (view.channel_levels or {}).items()
                ] or None,
                "channels_visible": (
                    [bool(v) for v in view.channels_visible]
                    if view.channels_visible is not None else None),
                "channel_colormaps": {
                    str(k): v for k, v in
                    (view.channel_colormaps or {}).items()
                } or None,
            }
            record["state"]["volume"] = None
            record["state"]["volume_levels"] = []
        # A streamed container likewise: its file, and what was asked of it.
        streamed = getattr(entry.state, "stream_view", None)
        if streamed is not None:
            record["container"] = {
                "path": str(streamed.index.path),
                "budget_bytes": int(streamed.budget_bytes),
                # A detail that was not pinned is found again by the frame rate.
                "detail_px": None if streamed.adaptive else float(streamed.detail_px),
            }
        objects.append(record)

    manifest: dict[str, Any] = {
        "version": SESSION_VERSION,
        "objects": objects,
        "active_object": viewer._active_object_id,
        "groups_open": dict(getattr(viewer, "_group_open", {}) or {}),
        "skipped": sorted(set(skipped)),
    }

    # The camera, as the 18-float view tuple -- the same numbers `get_view`
    # prints, so a session and a pasted view agree about what a view is.
    # ``get_view`` is a *command*; the viewer's own accessor is
    # ``get_view_state``, and reaching for the command name here silently stored
    # a null view behind the except clause.
    try:
        manifest["view"] = [float(v) for v in viewer.get_view_state()]
    except Exception as exc:
        manifest["view"] = None
        skipped.append(f"view ({exc})")

    # Named scenes. Stored as a list rather than a dict so the recall order --
    # which is what `scene next` walks -- survives the round trip.
    if scenes is not None:
        try:
            manifest["scenes"] = [
                _encode(
                    dataclasses.asdict(scenes.get(name)),
                    f"scene.{name}", arrays, skipped,
                )
                for name in scenes.names()
                if scenes.get(name) is not None
            ]
        except Exception:
            skipped.append("scenes")

    # Display settings travel with the session, as they do in PyMOL: a figure
    # depends on them as much as on the coordinates.
    try:
        from ..settings.config import _DISPLAY_CONFIG

        manifest["settings"] = _encode(
            json.loads(json.dumps(_DISPLAY_CONFIG, default=str)),
            "settings", arrays, skipped,
        )
    except Exception:
        skipped.append("settings")

    sections: dict[str, Any] = {}
    for key, (save, _restore) in list(_SECTIONS.items()):
        try:
            data = save(viewer, owner)
        except Exception:  # noqa: BLE001 - name it rather than lose the session
            logger.warning("session: section %s did not save", key, exc_info=True)
            skipped.append(f"section {key}")
            continue
        if data is not None:
            sections[key] = _encode(data, f"section.{key}", arrays, skipped)
    if sections:
        manifest["sections"] = sections

    manifest["skipped"] = sorted(set(skipped))

    import io

    buffer = io.BytesIO()
    if arrays:
        np.savez_compressed(buffer, **arrays)

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=1))
        if arrays:
            archive.writestr("arrays.npz", buffer.getvalue())

    return {"objects": len(objects), "skipped": manifest["skipped"]}


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def read_manifest(path) -> tuple[dict, dict[str, np.ndarray]]:
    """Read a session file, or explain what it is instead.

    Raises
    ------
    SessionError
        When the file is not a chimol session. A PyMOL ``.pse`` is named as such
        rather than reported as corrupt, because that is the mistake a PyMOL user
        will actually make.
    """
    if not zipfile.is_zipfile(path):
        with open(path, "rb") as handle:
            head = handle.read(2)
        if head[:1] in (b"\x80", b"(") or head[:2] == b"\x1f\x8b":
            raise SessionError(
                "this looks like a PyMOL .pse (a pickle of PyMOL's own "
                "structures); chimol sessions are its own format and the two "
                "cannot be exchanged"
            )
        raise SessionError("not a chimol session file")

    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if "manifest.json" not in names:
            raise SessionError("no manifest.json: not a chimol session file")
        manifest = json.loads(archive.read("manifest.json"))
        arrays: dict[str, np.ndarray] = {}
        if "arrays.npz" in names:
            import io

            with np.load(io.BytesIO(archive.read("arrays.npz")),
                         allow_pickle=False) as data:
                arrays = {key: data[key] for key in data.files}

    version = int(manifest.get("version", 0))
    if version > SESSION_VERSION:
        raise SessionError(
            f"session version {version} is newer than this chimol understands "
            f"({SESSION_VERSION})"
        )
    return manifest, arrays


def load_session(viewer, path, *, scenes=None, owner=None) -> dict:
    """Replace the viewer's contents with a saved session.

    Parameters
    ----------
    viewer : Viewer
        Viewer to restore into; its current objects are discarded.
    path : str or pathlib.Path
        A file written by :func:`save_session`.
    scenes : SceneStore, optional
        Store to refill with the session's named scenes.
    owner : object, optional
        The command layer; handed to the registered session sections.

    Returns
    -------
    dict
        ``{"objects": n, "skipped": [...]}``.
    """
    manifest, arrays = read_manifest(path)
    state_fields = {f.name for f in dataclasses.fields(_MolViewObjectState)}

    # Settings first: object state is interpreted against them, and restoring
    # them afterwards would rebuild the scene twice. Updated *in place* -- eight
    # modules hold this dict by reference and would keep the old one otherwise.
    settings = manifest.get("settings")
    if isinstance(settings, dict):
        try:
            from ..settings.config import _DISPLAY_CONFIG
            from ..settings.registry import note_settings_change

            restored = _decode(settings, arrays)
            if isinstance(restored, dict):
                _DISPLAY_CONFIG.clear()
                _DISPLAY_CONFIG.update(restored)
                note_settings_change()
        except Exception:
            pass

    # The open files go with their objects: a container left open is still drawn.
    for close in ("close_container", "close_volume"):
        getattr(viewer, close, lambda: None)()
    viewer.objects.clear()
    viewer._active_object_id = None
    if hasattr(viewer, "_group_open"):
        viewer._group_open = {}

    unknown: list[str] = []
    unrestored: list[str] = []
    containers: list[tuple[Any, dict]] = []
    #: saved object id -> the id its object has now (ids are regenerated on create)
    id_map: dict[str, str] = {}
    for record in manifest.get("objects", []):
        entry = viewer.create_object(name=str(record.get("name") or "object"))
        if record.get("id") is not None:
            id_map[str(record["id"])] = entry.object_id
        entry.visible = bool(record.get("visible", True))
        entry.source_path = record.get("source_path")
        entry.group = record.get("group")
        for field_name, encoded in (record.get("state") or {}).items():
            if field_name not in state_fields:
                # A session from a newer chimol: name it rather than crash.
                unknown.append(field_name)
                continue
            setattr(entry.state, field_name, _decode(encoded, arrays))
        # A volume object: reopen its container into the entry, then put
        # back everything the user set on the view. A missing file is a
        # named skip, not a dead session -- the other objects still load.
        volume_record = record.get("volume")
        if isinstance(volume_record, dict):
            path = volume_record.get("path")
            try:
                viewer.open_volume(path, fit_camera=False, entry=entry)
                view = entry.state.volume
                for name, value in (volume_record.get("view") or {}).items():
                    if hasattr(view, name) and value is not None:
                        setattr(view, name, value)
                positions = volume_record.get("slice_positions")
                if positions is not None:
                    positions = _decode(positions, arrays)
                if positions is not None:
                    view.slice_positions = np.asarray(positions, dtype=float)
                stops = volume_record.get("lut_levels")
                if stops:
                    view.set_lut_levels(stops)
                levels = volume_record.get("channel_levels")
                if levels:
                    view.channel_levels = {
                        int(channel): [{**stop, "color": tuple(stop["color"])} for stop in kept]
                        for channel, kept in levels}
                channels = volume_record.get("channels_visible")
                if channels is not None:
                    view.channels_visible = [bool(v) for v in channels]
                colormaps = volume_record.get("channel_colormaps")
                if colormaps:
                    view.channel_colormaps = {
                        int(k): v for k, v in colormaps.items()}
            except Exception as exc:            # noqa: BLE001 - name it
                entry.state.volume = None
                logger.warning("session: volume %s did not reopen: %s",
                               path, exc)
                unrestored.append(f"{entry.name}: {path} ({exc})")
        if isinstance(record.get("container"), dict):
            containers.append((entry, record["container"]))

    # Containers after all objects: they are placed by the origin of the structures beside them.
    for entry, saved in containers:
        try:
            viewer.open_container(saved.get("path"), entry=entry, fit_camera=False,
                                  budget_bytes=saved.get("budget_bytes"),
                                  detail_px=saved.get("detail_px"))
        except Exception as exc:  # noqa: BLE001 - name it; the other objects still load
            logger.warning("session: container %s did not reopen: %s", saved.get("path"), exc)
            unrestored.append(f"{entry.name}: {saved.get('path')} ({exc})")

    _remap_pseudobonds(viewer, id_map)

    groups_open = manifest.get("groups_open") or {}
    if hasattr(viewer, "_group_open") and isinstance(groups_open, dict):
        viewer._group_open = {str(k): bool(v) for k, v in groups_open.items()}

    # Re-point the active object by *name*: ids are regenerated on create, so the
    # saved id means nothing in this viewer.
    wanted = manifest.get("active_object")
    by_id = {rec["id"]: rec.get("name") for rec in manifest.get("objects", [])}
    target_name = by_id.get(wanted)
    for object_id, entry in viewer.objects.items():
        if target_name is not None and entry.name == target_name:
            viewer._active_object_id = object_id
            break
    else:
        if viewer.objects:
            viewer._active_object_id = next(iter(viewer.objects))

    # The sections of what lives beside the viewer (a labelling plan), after the objects they refer
    # to exist. A registered section the file lacks is told so, to forget the previous session's.
    saved_sections = manifest.get("sections") or {}
    for key, (_save, restore) in list(_SECTIONS.items()):
        encoded = saved_sections.get(key)
        try:
            restore(viewer, owner, None if encoded is None else _decode(encoded, arrays))
        except Exception:  # noqa: BLE001 - name it; the objects still load
            logger.warning("session: section %s did not restore", key, exc_info=True)
            unrestored.append(f"section {key}")
    unrestored.extend(
        f"section {key} (no plugin for it)" for key in saved_sections if key not in _SECTIONS
    )

    viewer.update_view()

    # The view goes on last: rebuilding the scene moves the camera, so restoring
    # it earlier is undone by the work that follows. The same ordering trick the
    # scene store needs.
    view = manifest.get("view")
    if view:
        try:
            viewer.set_view_state([float(v) for v in view])
        except Exception:
            pass

    # Scenes, in the saved order.
    saved_scenes = manifest.get("scenes")
    if scenes is not None and isinstance(saved_scenes, list):
        from .views import Scene

        scenes._scenes.clear()
        scenes._order.clear()
        for encoded in saved_scenes:
            fields = _decode(encoded, arrays)
            if not isinstance(fields, dict) or not fields.get("name"):
                continue
            name = str(fields["name"])
            scenes._scenes[name] = Scene(**fields)
            scenes._order.append(name)

    skipped = list(manifest.get("skipped") or []) + unrestored
    if unknown:
        skipped.append(
            "unknown state fields from a newer session: "
            + ", ".join(sorted(set(unknown)))
        )
    # The view is handed back as well as applied: a caller that refreshes a GUI
    # afterwards re-zooms, which silently replaced the restored camera distance
    # and clip planes with ones computed from the bounding sphere. Whoever
    # touches the view last has to be the one restoring it.
    return {
        "objects": len(viewer.objects),
        "skipped": skipped,
        "view": [float(v) for v in view] if view else None,
    }


def _remap_pseudobonds(viewer, id_map: dict[str, str]) -> None:
    """Point every pseudobond group's atom references at the reloaded objects.

    A group stores ``(object_id, row, object_id, row)`` per bond, and object
    ids are regenerated on load: without this a reloaded group referred to
    objects that no longer exist and drew nothing. A bond whose object did not
    come back is dropped with its colour and radius.
    """
    for entry in viewer.objects.values():
        group = getattr(entry.state, "pseudobonds", None)
        if not isinstance(group, dict):
            continue
        bonds = list(group.get("bonds") or [])
        keep = []
        remapped = []
        for i, bond in enumerate(bonds):
            a, ra, b, rb = bond
            if str(a) in id_map and str(b) in id_map:
                keep.append(i)
                remapped.append((id_map[str(a)], int(ra), id_map[str(b)], int(rb)))
        group["bonds"] = remapped
        for key in ("colors", "radii"):
            if group.get(key) is not None:
                group[key] = np.asarray(group[key])[keep]
        if isinstance(group.get("notes"), list) and len(group["notes"]) == len(bonds):
            group["notes"] = [group["notes"][i] for i in keep]
        group.pop("lengths", None)


# --------------------------------------------------------------------------- #
# Built-in sections
# --------------------------------------------------------------------------- #
def _save_lighting(viewer, _owner):
    """The `lighting` overrides (``lighting soft`` and friends; PRD-128 WP7).

    They live on the renderer, not in the display settings, so the settings
    section never carried them: a session saved under `lighting soft` came
    back under the configured rig.
    """
    parameters = getattr(getattr(viewer, "renderer", None), "lighting_parameters", None)
    if not callable(parameters):
        return None
    values = {str(k): float(v) for k, v in parameters().items()}
    return values or None


def _restore_lighting(viewer, _owner, data) -> None:
    overrides = getattr(getattr(viewer, "renderer", None), "_lighting_overrides", None)
    if not isinstance(overrides, dict):
        return
    overrides.clear()
    if isinstance(data, dict):
        overrides.update({str(k): float(v) for k, v in data.items()})


register_session_section("lighting", _save_lighting, _restore_lighting)


def _save_figure(viewer, _owner):
    """The figure overlays: colour key, scale bar, 2-D labels and arrows."""
    from ...render.figure import is_empty  # noqa: PLC0415

    figure = getattr(viewer, "figure", None)
    if not isinstance(figure, dict) or is_empty(figure):
        return None
    return figure


def _restore_figure(viewer, _owner, data) -> None:
    setter = getattr(viewer, "set_figure", None)
    if callable(setter):
        setter(data if isinstance(data, dict) else None)


register_session_section("figure", _save_figure, _restore_figure)
