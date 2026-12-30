"""The labelling plan as an editable document: positions, distances, score sets, FlexFit.

:class:`~chimol.plugins.labelling.fps.FpsModel` is the fps.json document;
this is the *editor* over it -- the rules a table of positions needs that a
plain mapping does not have, kept out of any window so the commands
(``fps_position``, ``fps_compute``, ``fps_mrc``...), the panel's forms and the
tests all drive the same code:

* a row the user has started but not named yet (a *draft*) becomes a position
  as soon as it has a chain and a residue, and is named from them (``A132``);
* renaming a position renames it in every distance that uses it;
* removing a position removes the distances that use it, and its dye cloud;
* changing what an accessible volume is computed from recomputes it -- off the
  frame (:mod:`emtk.tasks`), so a spin box held down does not freeze the view --
  and the scene shows the result as an AV object named after the position;
* a declared ``allowed_sphere_radius`` is honoured; an undeclared one shows the
  value the AV backend will use, FPS's ``0.5 * linker_width``.

The scene is the editor's other half. A position's dye cloud is an AV object in
the viewer (:meth:`~chimol.core.viewer.volumes.VolumesMixin.add_av`), its
*Show* box is that object's visibility, and each distance whose two positions
have clouds is a line between their means -- the same objects ``fps_load`` makes,
so a plan loaded by command and one built here are one kind of thing. While
nothing has been edited the editor *follows* the scene (attach a dye with
``add_dye`` and it appears); the first edit, load or ``Clear`` makes the
document its own.

What each position field is -- its kind, range, label and one-line description
-- is declared once, in :data:`POSITION_FIELDS`. The forms are generated from it
and the record editors read it, so a new fps.json field is one row there.
"""
from __future__ import annotations

import copy
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from chimol.i18n import mark, tr

from .dyes import AV_DEFAULTS
from .fps import FpsModel

logger = logging.getLogger(__name__)

__all__ = [
    "ALL_DISTANCES",
    "DISTANCE_DEFAULTS",
    "DISTANCE_TYPES",
    "DYE_MODELS",
    "FIELD_GROUPS",
    "FpsEditor",
    "POSITION_FIELDS",
    "Rows",
    "available_fields",
    "default_label_name",
    "editor_for",
    "field_meta",
    "unique_label_name",
]


class Rows(list):
    """A table source: a list whose ``revision`` tells a table it was rebuilt."""

    revision = 0


#: The groups the position fields are shown in: ``(key, title, description, collapsed)``.
FIELD_GROUPS: tuple = (
    ("dimensions", mark("Dye dimensions"), mark("Size of the dye and its linker, in angstrom."), False),
    ("simulation", mark("Simulation"), mark("How the accessible volume is sampled."), True),
    ("advanced", mark("Advanced"), mark("Contact volume, chain weighting and the smallest accepted sphere."), True),
)

#: Every position field the editor shows a control for, one row each.
#:
#: ``kind`` is the view-spec kind (``float``, ``int``, ``str``, ``toggle``);
#: ``minimum``/``maximum``/``step``/``decimals`` are the spec's own spellings;
#: ``default`` is what a new row starts with and what an absent field shows.
#: ``requires`` names an ``IMP.bff`` constant: the row is shown only when the
#: installed IMP.bff has it, and its value is the row's default -- so a field
#: IMP.bff is about to gain is declared here once and appears the day it lands.
POSITION_FIELDS: tuple = (
    {"key": "linker_length", "group": "dimensions", "kind": "float",
     "label": mark("Linker length"), "minimum": 0.0, "maximum": 200.0, "step": 1.0, "decimals": 2,
     "default": AV_DEFAULTS["linker_length"],
     "description": mark("Length of the flexible linker, in angstrom.")},
    {"key": "linker_width", "group": "dimensions", "kind": "float",
     "label": mark("Linker width"), "minimum": 0.0, "maximum": 50.0, "step": 0.5, "decimals": 2,
     "default": AV_DEFAULTS["linker_width"],
     "description": mark("Width (diameter) of the linker, in angstrom.")},
    {"key": "radius1", "group": "dimensions", "kind": "float",
     "label": mark("Radius 1"), "minimum": 0.0, "maximum": 50.0, "step": 0.5, "decimals": 2,
     "default": AV_DEFAULTS["radius1"],
     "description": mark("First dye radius, in angstrom.")},
    {"key": "radius2", "group": "dimensions", "kind": "float",
     "label": mark("Radius 2"), "minimum": 0.0, "maximum": 50.0, "step": 0.5, "decimals": 2,
     "default": 0.0, "description": mark("Second dye radius (AV3 only).")},
    {"key": "radius3", "group": "dimensions", "kind": "float",
     "label": mark("Radius 3"), "minimum": 0.0, "maximum": 50.0, "step": 0.5, "decimals": 2,
     "default": 0.0, "description": mark("Third dye radius (AV3 only).")},
    {"key": "simulation_grid_resolution", "group": "simulation", "kind": "float",
     "label": mark("Grid resolution"), "minimum": 0.1, "maximum": 10.0, "step": 0.1, "decimals": 2,
     "default": AV_DEFAULTS["simulation_grid_resolution"],
     "description": mark("Grid spacing of the accessible volume, in angstrom.")},
    {"key": "allowed_sphere_radius", "group": "simulation", "kind": "float",
     "label": mark("Allowed sphere"), "minimum": -1.0, "maximum": 50.0, "step": 0.5, "decimals": 2,
     "default": AV_DEFAULTS["allowed_sphere_radius"],
     "description": mark("Radius around the attachment atom inside which the linker ignores "
                         "obstacles, so it can leave the atom it is tied to. On by default: until "
                         "set, FPS's 0.5 x the linker width (2.25 A at 4.5 A).")},
    {"key": "radius_scale", "group": "simulation", "kind": "float",
     "label": mark("Obstacle radius scale"), "minimum": 0.0, "maximum": 2.0, "step": 0.05,
     "decimals": 2, "requires": "AV_DEFAULT_RADIUS_SCALE",
     "description": mark("Factor on IMP's united-atom van der Waals radii when they are "
                         "obstacles to the linker and the dye. The default, 0.84, matches "
                         "FPS's smaller Bondi radii (T4L CB-site volumes agree with FPS's own "
                         "routine); 1.0 uses IMP's radii as they are.")},
    {"key": "body_id", "group": "simulation", "kind": "int",
     "label": mark("Body ID"), "minimum": 0, "maximum": 10000, "step": 1, "default": 0,
     "description": mark("The rigid body the position belongs to (docking).")},
    {"key": "anchor_atoms", "group": "simulation", "kind": "str",
     "label": mark("Anchor atoms"), "default": "",
     "description": mark("Atoms the linker is anchored to, if not the attachment atom.")},
    {"key": "strip_mask", "group": "simulation", "kind": "str",
     "label": mark("Strip mask"), "default": "",
     "description": mark("Atoms removed before the volume is computed (a selection).")},
    {"key": "chain_weighting", "group": "advanced", "kind": "toggle",
     "label": mark("Chain weighting"), "default": False,
     "description": mark("Weight the sampled positions by the chain length.")},
    {"key": "contact_volume_thickness", "group": "advanced", "kind": "float",
     "label": mark("Contact thickness"), "minimum": 0.0, "maximum": 50.0, "step": 0.5, "decimals": 2,
     "default": 0.0, "description": mark("Thickness of the contact volume around the surface, "
                                        "in angstrom; 0 = no contact volume.")},
    {"key": "contact_volume_trapped_fraction", "group": "advanced", "kind": "float",
     "label": mark("Contact trapped"), "minimum": -1.0, "maximum": 1.0, "step": 0.05, "decimals": 2,
     "default": -1.0, "description": mark("Fraction of dyes trapped in the contact volume; "
                                         "-1 = not used.")},
    {"key": "min_sphere_volume_fraction", "group": "advanced", "kind": "float",
     "label": mark("Min sphere volume"), "minimum": 0.0, "maximum": 1.0, "step": 0.05, "decimals": 2,
     "default": 0.0, "description": mark("Smallest accepted fraction of the sphere volume.")},
)

#: The dye models a position can use; the computable ones are the
#: registry's (:mod:`.models`), AV0 is an AV1 with a point dye.
DYE_MODELS = ("AV1", "AV0", "AV3", "ROTAMER")

#: The distance types as the table shows them, and as fps.json spells them.
DISTANCE_TYPES = {"dRDA": "RDAMean", "dRDAE": "RDAMeanE", "dRMP": "Rmp", "pRDA": "pRDA"}
DISTANCE_TYPE_NAMES = {v: k for k, v in DISTANCE_TYPES.items()}
DISTANCE_DEFAULTS = {"Forster_radius": 52.0, "distance": 50.0, "error_neg": 5.0, "error_pos": 5.0}

#: The score-set filter that shows every distance.
ALL_DISTANCES = mark("All distances")

#: Distinguishable colours for the positions' clouds, the next one per new row.
PALETTE = (
    (0.89, 0.10, 0.11, 0.35), (0.12, 0.47, 0.71, 0.35), (0.20, 0.63, 0.17, 0.35),
    (1.00, 0.50, 0.00, 0.35), (0.42, 0.24, 0.60, 0.35), (0.69, 0.35, 0.16, 0.35),
    (0.97, 0.51, 0.75, 0.35), (0.00, 0.75, 0.75, 0.35), (0.87, 0.87, 0.00, 0.35),
    (0.50, 0.50, 0.50, 0.35),
)

#: A four-character RCSB identifier.
PDB_ID = re.compile(r"^[A-Za-z0-9]{4}$")

#: The fields an accessible volume is computed from: a change to one recomputes it.
_AV_INPUTS = ("pdb_path", "chain_identifier", "residue_seq_number", "atom_name",
              "simulation_type", "linker_length", "linker_width", "radius1", "radius2",
              "radius3", "simulation_grid_resolution", "allowed_sphere_radius", "strip_mask",
              "contact_volume_thickness", "contact_volume_trapped_fraction", "radius_scale",
              "rotamer_library")


def _imp_bff():
    try:  # pragma: no cover - depends on the environment
        import IMP.bff  # noqa: PLC0415

        return IMP.bff
    except Exception:  # noqa: BLE001
        return None


def available_fields() -> list:
    """:data:`POSITION_FIELDS` that this installation can honour, with defaults filled.

    A row that ``requires`` an IMP.bff constant is kept only when IMP.bff has it,
    and takes that constant as its default.
    """
    out = []
    bff = None
    for row in POSITION_FIELDS:
        wanted = row.get("requires")
        if wanted:
            bff = bff or _imp_bff()
            if bff is None or not hasattr(bff, wanted):
                continue
            row = dict(row, default=float(getattr(bff, wanted)))
        out.append(row)
    return out


def field_meta(key: str) -> dict | None:
    """The :data:`POSITION_FIELDS` row of *key*, or ``None``."""
    for row in POSITION_FIELDS:
        if row["key"] == key:
            return row
    return None


def default_label_name(chain: Any, residue: Any) -> str:
    """A position's name from its chain and residue: ``A132`` (either alone when the other is missing)."""
    chain_text = str(chain).strip() if chain is not None else ""
    residue_text = str(residue).strip() if residue is not None else ""
    if chain_text and residue_text:
        return f"{chain_text}{residue_text}"
    return chain_text or residue_text


def unique_label_name(base: str, existing: Iterable[str]) -> str:
    """*base*, or ``base_2``, ``base_3``... when it is taken."""
    base = str(base).strip()
    taken = {str(n).strip() for n in existing}
    if not base or base not in taken:
        return base
    n = 2
    while f"{base}_{n}" in taken:
        n += 1
    return f"{base}_{n}"


def normalize_rgba(value: Any, default=PALETTE[0]) -> tuple:
    """An RGBA tuple in 0..1 from 3 or 4 channels (8-bit channels accepted)."""
    try:
        channels = [float(v) for v in list(value)[:4]]
    except (TypeError, ValueError):
        return tuple(default)
    if len(channels) == 3:
        channels.append(default[3])
    if len(channels) != 4:
        return tuple(default)
    if any(v > 1.0 for v in channels):
        channels = [v / 255.0 if v > 1.0 else v for v in channels]
    return tuple(min(max(v, 0.0), 1.0) for v in channels)


def hex_colour(rgba) -> str:
    """``#rrggbb`` of an RGBA tuple."""
    r, g, b, _a = normalize_rgba(rgba)
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def colour_from_hex(text: str, alpha: float) -> tuple:
    """An RGBA tuple from ``#rrggbb`` and an alpha. Raises ``ValueError`` on anything else."""
    text = str(text).strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"not a colour: {text!r}")
    r, g, b = (int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (r, g, b, float(alpha))


def safe_stem(name: str) -> str:
    """A file-system-safe stem for a position name."""
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name).strip()).strip("._")
    return stem or "av"


def _int_or(value: Any, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def editor_for(cmd) -> "FpsEditor":
    """The session's labelling-plan editor, made on first use.

    One per command layer: the commands, the panel and the loader all edit the
    same document, which is what makes the panel show what a command did.
    """
    editor = getattr(cmd, "_fps_editor", None)
    if editor is None:
        viewer = getattr(getattr(cmd, "window", None), "viewer", None)
        editor = FpsEditor(viewer=viewer, cmd=cmd)
        cmd._fps_editor = editor
    elif editor.viewer is None:
        editor.viewer = getattr(getattr(cmd, "window", None), "viewer", None)
    return editor


def session_save(viewer, owner):
    """The labelling plan, for a saved session (``None`` when there is none to keep).

    The scene carries the dye clouds themselves; what only the document holds -- the scoring
    groups, the FlexFit sets, the distances typed in, which group is shown -- is lost with the
    editor unless the session carries it.
    """
    editor = getattr(owner, "_fps_editor", None)
    if editor is None:
        return None
    if editor.follow_scene:
        editor.refresh()
    payload = copy.deepcopy(editor.doc.payload)
    if not (payload.get("Positions") or payload.get("Distances") or editor.doc.score_sets
            or editor.doc.extra_sections):
        return None
    return {
        "payload": payload,
        "path": editor.path,
        "structure_override": editor.structure_override,
        "score_filter": editor.score_filter,
        "flexfit_set": editor.flexfit_set,
        "follow_scene": bool(editor.follow_scene),
    }


def session_restore(viewer, owner, data) -> None:
    """Put a saved labelling plan back; ``None`` (a session without one) forgets the old plan."""
    editor = getattr(owner, "_fps_editor", None)
    if data is None:
        if editor is not None:
            editor.forget_plan()
        return
    editor_for(owner).restore_plan(data)


class FpsEditor:
    """One fps.json document being edited, and its accessible volumes in the scene.

    Parameters
    ----------
    viewer : Viewer, optional
        Where the dye clouds and distance lines are shown. Without one the
        editor is a document editor only (tests, a host without a scene).
    cmd : Cmd, optional
        The command layer, for ``fetch``.
    """

    def __init__(self, viewer=None, cmd=None) -> None:
        self.viewer = viewer
        self.cmd = cmd
        self.doc = FpsModel()
        #: Read the plan from the scene until something makes it a document of its own.
        self.follow_scene = True
        self.path = ""
        self.status = ""
        self.status_error = False
        #: Bumped by every change; the tables and the JSON text rebuild on it.
        self.revision = 0
        self.pos_drafts: dict[str, dict] = {}
        self.dist_drafts: dict[str, dict] = {}
        self._draft_counter = 0
        self.selected_pos = ""
        self.selected_dist = ""
        self.score_filter = ALL_DISTANCES
        self.flexfit_set = ""
        self.selected_residue = -1
        self.selected_bond = -1
        #: Recompute a position's AV when what it is computed from changes.
        self.auto_av = True
        #: ``emtk.tasks`` mode for the AV work; ``None`` is the platform default.
        self.task_mode: str | None = None
        #: ``name -> inputs`` an AV in the scene was computed from.
        self.av_signatures: dict[str, tuple] = {}
        #: ``name -> "computing" | error text``; absent once it is in the scene.
        self.av_state: dict[str, str] = {}
        self.av_message = ""
        self._tasks: dict[str, Any] = {}
        #: Lines this editor drew, so a distance removed takes its line along.
        self._lines: set[str] = set()
        #: Scene clouds the editor has been told to leave out of the document.
        self._dropped: set[str] = set()
        #: A structure every position is computed on instead of its own
        #: ``pdb_path`` (``fps_load plan, structure.pdb``); empty: each its own.
        self.structure_override = ""
        self.on_change: Callable[[], None] = lambda: None
        self._rows_cache: dict[str, tuple] = {}
        self._json_cache: tuple = (-1, "")

    # ------------------------------------------------------------------ status
    def say(self, text: str, error: bool = False) -> None:
        """Report *text* (already translated) where the user is looking."""
        self.status, self.status_error = str(text), bool(error)
        if error:
            logger.info("fps editor: %s", text)

    def _changed(self) -> None:
        self.revision += 1
        self.on_change()

    # ------------------------------------------------------------------ the document
    def refresh(self) -> None:
        """Re-read the plan from the scene while the editor follows it."""
        if self.viewer is None:
            return
        from .fps import model_from_scene  # noqa: PLC0415

        if not self.follow_scene:
            # A document of its own still hears the scene: a dye attached with
            # `add_dye` or the wizard is a position of the plan being edited.
            added = False
            for object_id, entry in (getattr(self.viewer, "objects", None) or {}).items():
                av = getattr(getattr(entry, "state", None), "av", None)
                if av is None:
                    continue
                name = getattr(av, "position_name", "") or str(getattr(entry, "name", object_id))
                if name in self.doc.positions or name in self._dropped:
                    continue
                params = {k: v for k, v in dict(getattr(av, "params", None) or {}).items()
                          if not str(k).startswith("_")}
                params.setdefault("chain_identifier", params.pop("chain", ""))
                self.doc.add_position(name, params)
                self.av_signatures[name] = self._signature(name)
                added = True
            if added:
                self._changed()
            return
        fresh = model_from_scene(self.viewer)
        if fresh.payload != self.doc.payload:
            self.doc = fresh
            for name in fresh.positions:
                self.av_signatures.setdefault(name, self._signature(name))
            self._changed()

    def restore_plan(self, data: dict) -> None:
        """Edit the document a session saved (:func:`session_save`), selections and all.

        The positions' clouds are already in the scene (the session restored the objects), so
        those positions count as computed and nothing is recomputed.
        """
        model = FpsModel()
        model.payload = copy.deepcopy(dict(data.get("payload") or {}))
        self._lines.clear()
        self._dropped.clear()
        computed = [name for name in model.positions if self.viewer is not None
                    and self.scene_av(name) is not None]
        self.adopt(model, str(data.get("path") or ""), computed)
        self.structure_override = str(data.get("structure_override") or "")
        flt = str(data.get("score_filter") or ALL_DISTANCES)
        self.score_filter = flt if flt in model.score_sets else ALL_DISTANCES
        flex = str(data.get("flexfit_set") or "")
        self.flexfit_set = flex if flex in self.flexfit else ""
        self.follow_scene = bool(data.get("follow_scene"))
        self._changed()

    def forget_plan(self) -> None:
        """A session without a plan was loaded: the previous session's plan must not outlive it."""
        self.doc = FpsModel()
        self.follow_scene = True
        self.path = ""
        self.structure_override = ""
        self.pos_drafts.clear()
        self.dist_drafts.clear()
        self.selected_pos = self.selected_dist = ""
        self.score_filter = ALL_DISTANCES
        self.flexfit_set = ""
        self.av_signatures.clear()
        self.av_state.clear()
        self._lines.clear()
        self._dropped.clear()
        self._changed()

    def detach(self) -> None:
        """Make the document the editor's own: the scene stops overwriting it."""
        if self.follow_scene:
            self.refresh()
            self.follow_scene = False

    def adopt(self, model: FpsModel, path: str = "", computed: Iterable[str] = ()) -> None:
        """Edit *model*; the positions named in *computed* already have their AV in the scene."""
        self.doc = model
        self.follow_scene = False
        self.path = str(path or "")
        self.pos_drafts.clear()
        self.dist_drafts.clear()
        self.selected_pos = self.selected_dist = ""
        if self.score_filter not in model.score_sets:
            self.score_filter = ALL_DISTANCES
        self.av_state.clear()
        self.av_signatures = {name: self._signature(name) for name in computed
                              if name in model.positions}
        for name in self.av_signatures:
            self._lines_for(name)
        self._changed()

    def load(self, path: str, compute: bool = True, structure: str = "") -> bool:
        """Read an fps.json into the editor; a failure leaves the document as it was.

        Each position is computed on the structure it names (relative paths are
        relative to the document), or on *structure* when one is given; the
        structures are loaded into the scene, once each.
        """
        from .fps import load_fps  # noqa: PLC0415

        try:
            model = load_fps(path)
        except Exception as exc:  # noqa: BLE001 - reported
            self.say(tr("Could not read {path}: {exc}").format(path=path, exc=exc), True)
            return False
        # The clouds already in the scene stay where the new document defines their position the
        # same way: opening the network on the plan `fps_load` just computed (what `demo
        # t4l_network` does next) used to delete all seventeen volumes and their means.
        before = {name: self._signature(name) for name in self.doc.positions
                  if self.av_object(name) is not None}
        self.structure_override = str(Path(structure).expanduser()) if structure else ""
        self.adopt(model, path)
        kept = [name for name, signature in before.items()
                if name in model.positions and self._signature(name) == signature]
        self._drop_scene([name for name in before if name not in kept])
        for name in kept:
            self.av_signatures[name] = self._signature(name)
            self._lines_for(name)
        self.show_structures()
        self.say(tr("Loaded {name}: {n_positions} positions, {n_distances} distances.").format(
            name=Path(path).name, n_positions=len(model.positions),
            n_distances=len(model.distances)))
        if compute:
            self.compute()
        return True

    def load_payload(self, payload: dict, compute: bool = True) -> None:
        """Edit a document that is already in memory (a host handed it over)."""
        model = FpsModel()
        model.payload = copy.deepcopy(dict(payload or {}))
        self._drop_scene(list(self.doc.positions))
        self.structure_override = ""
        self.adopt(model)
        self.show_structures()
        if compute:
            self.compute()

    def save(self, path: str = "") -> bool:
        """Write the document (to *path*, else to the file it came from)."""
        target = str(path or self.path)
        if not target:
            self.say(tr("No file to save to: give a path."), True)
            return False
        if not target.endswith(".json"):
            target += ".fps.json"
        self.detach()
        try:
            self.doc.save_file(target)
        except Exception as exc:  # noqa: BLE001
            self.say(tr("Could not save: {exc}").format(exc=exc), True)
            return False
        self.path = target
        self.say(tr("Saved {name}.").format(name=Path(target).name))
        self._changed()
        return True

    def clear(self) -> None:
        """Forget the plan and take its clouds and lines out of the scene."""
        self._drop_scene(list(self.doc.positions))
        self.doc = FpsModel()
        self.follow_scene = False
        self.pos_drafts.clear()
        self.dist_drafts.clear()
        self.selected_pos = self.selected_dist = ""
        self.score_filter = ALL_DISTANCES
        self.flexfit_set = ""
        self.av_signatures.clear()
        self.av_state.clear()
        self.say(tr("Cleared."))
        self._changed()

    @property
    def json_text(self) -> str:
        """The document as the JSON tab shows it (rebuilt when the document changes)."""
        if self._json_cache[0] != self.revision:
            text = json.dumps(self.doc.payload, sort_keys=True, indent=4,
                              separators=(",", ": "), ensure_ascii=False)
            self._json_cache = (self.revision, text)
        return self._json_cache[1]

    @json_text.setter
    def json_text(self, text: str) -> None:
        # Typing is kept, not applied: Apply reads it back (`apply_json_text`).
        self._json_cache = (self.revision, str(text))

    def apply_json_text(self, text: str | None = None) -> bool:
        """Rebuild the document from JSON text; invalid text changes nothing."""
        source = self.json_text if text is None else str(text)
        try:
            payload = json.loads(source)
        except json.JSONDecodeError as exc:
            self.say(tr("That is not valid JSON: {exc}").format(exc=exc), True)
            return False
        if not isinstance(payload, dict):
            self.say(tr("That is not valid JSON: the document must be an object."), True)
            return False
        model = FpsModel()
        model.payload = payload
        old = self.doc
        self.doc = model
        self.follow_scene = False
        self.pos_drafts.clear()
        self.dist_drafts.clear()
        gone = [n for n in old.positions if n not in model.positions]
        self._drop_scene(gone)
        self.say(tr("Updated the document from the JSON text."))
        self._changed()
        self._schedule_stale()
        return True

    # ------------------------------------------------------------------ positions
    def _new_draft(self) -> str:
        self._draft_counter += 1
        return f"#new{self._draft_counter}"

    @staticmethod
    def is_draft(rid: str) -> bool:
        return str(rid).startswith("#")

    def position(self, rid: str) -> dict | None:
        """The fields of position (or draft row) *rid*."""
        return self.pos_drafts.get(rid) if self.is_draft(rid) else self.doc.positions.get(rid)

    @property
    def position_names(self) -> list[str]:
        return list(self.doc.positions)

    def colour_of(self, rid: str) -> tuple:
        """A position's cloud colour: its ``av_color``, else the palette's by row."""
        params = self.position(rid) or {}
        if params.get("av_color") is not None:
            return normalize_rgba(params["av_color"])
        names = [*self.doc.positions, *self.pos_drafts]
        index = names.index(rid) if rid in names else 0
        return PALETTE[index % len(PALETTE)]

    def position_field(self, rid: str, key: str, default: Any = None) -> Any:
        """One field of a position, with the default it computes with when absent."""
        params = self.position(rid)
        if params is None:
            return default
        if key == "allowed_sphere_radius" and key not in params:
            width = params.get("linker_width", AV_DEFAULTS["linker_width"])
            try:
                return AV_DEFAULTS["linker_initial_sphere"] * float(width)
            except (TypeError, ValueError):
                return AV_DEFAULTS["allowed_sphere_radius"]
        if key in params:
            return params[key]
        meta = next((row for row in available_fields() if row["key"] == key), None)
        if meta is not None and "default" in meta:
            return meta["default"]
        return default

    def _new_fields(self, structure: str) -> dict:
        """What a new row starts with: the AV defaults, the next colour, *structure*."""
        index = len(self.doc.positions) + len(self.pos_drafts)
        return {
            "pdb_path": structure,
            "chain_identifier": "",
            "residue_seq_number": "",
            "atom_name": "",
            "simulation_type": "AV1",
            "dye_preset": "Custom",
            "linker_length": AV_DEFAULTS["linker_length"],
            "linker_width": AV_DEFAULTS["linker_width"],
            "radius1": AV_DEFAULTS["radius1"],
            "simulation_grid_resolution": AV_DEFAULTS["simulation_grid_resolution"],
            "visible": True,
            "av_color": [round(c, 4) for c in PALETTE[index % len(PALETTE)]],
        }

    def add_position_row(self, compute: bool = True) -> str:
        """An empty row on the current structure; named from its chain and residue once it has them."""
        self.detach()
        rid = self._new_draft()
        structure = self.default_structure()
        self.pos_drafts[rid] = self._new_fields(structure)
        self.selected_pos = rid
        if structure:
            self._after_structure(rid)
            self._auto_name(rid)
        self.say(tr("Added a row: give it a chain and a residue, or a name."))
        self._changed()
        if compute and self.auto_av and self.selected_pos in self.doc.positions:
            self.schedule_av(self.selected_pos)
        return self.selected_pos

    def add_position(self, name: str, chain: str, residue: Any, atom: str = "",
                     structure: str = "", **fields: Any) -> str:
        """A named position at ``chain residue atom`` in one call (the ``fps_position`` command).

        An empty *name* is made from the chain and residue (``A132``); an empty
        *atom* is CB (else CA) of that residue; an empty *structure* the
        current one. The accessible volume is scheduled.
        """
        self.detach()
        rid = self._new_draft()
        params = self._new_fields(str(structure or self.default_structure()))
        params["chain_identifier"] = str(chain).strip()
        params["residue_seq_number"] = _int_or(residue, 0)
        params["atom_name"] = str(atom).strip()
        self.pos_drafts[rid] = params
        self._after_residue(rid)
        params.update(fields)
        target = str(name).strip() or unique_label_name(
            default_label_name(params["chain_identifier"], params["residue_seq_number"]),
            self.doc.positions)
        if not self._rename(rid, target):
            self.pos_drafts.pop(rid, None)
            return ""
        self.selected_pos = target
        self._commit_position(target)
        return target

    def set_position(self, rid: str, key: str, value: Any) -> bool:
        """Change one field of a position row (``name`` renames it)."""
        params = self.position(rid)
        if params is None:
            return False
        self.detach()
        params = self.position(rid)
        if key == "name":
            return self._rename(rid, str(value).strip())
        if key == "pdb_path":
            params["pdb_path"] = str(value).strip()
            params.pop("pdb_id", None)
            self._after_structure(rid)
        elif key == "residue_seq_number":
            text = str(value).strip()
            if text and not text.lstrip("-").isdigit():
                self.say(tr("A residue is a whole number, not {text!r}.").format(text=text), True)
                return False
            params[key] = int(text) if text else ""
            self._after_residue(rid)
        elif key == "chain_identifier":
            params[key] = str(value).strip()
            self._after_chain(rid)
        elif key == "atom_name":
            params[key] = str(value).strip()
        elif key == "visible":
            params[key] = value in (True, 1, "1", "true", "True", "on")
            self._show(rid, params[key])
        elif key == "av_color":
            params[key] = [round(c, 4) for c in normalize_rgba(value)]
            self._recolour(rid)
        elif key == "dye_preset":
            params[key] = str(value)
            self._apply_preset(rid, str(value))
        elif key == "simulation_type":
            params[key] = str(value).upper()
        else:
            meta = field_meta(key)
            kind = meta.get("kind") if meta else None
            try:
                if kind == "float":
                    value = float(value)
                elif kind == "int":
                    value = int(float(value))
                elif kind == "toggle":
                    value = value in (True, 1, "1", "true", "True", "on")
                elif kind == "str":
                    value = str(value)
            except (TypeError, ValueError):
                self.say(tr("{key}: not a number: {value!r}").format(key=key, value=value), True)
                return False
            params[key] = value
        self._auto_name(rid)
        self._commit_position(self.selected_pos if self.is_draft(rid) and
                              rid not in self.pos_drafts else rid)
        return True

    def _apply_preset(self, rid: str, preset: str) -> None:
        params = self.position(rid)
        if params is None or preset in ("", "Custom"):
            return
        from .dyes import get_dye  # noqa: PLC0415

        dye = get_dye(preset)
        if dye is None:
            self.say(tr("No dye preset named {preset!r}.").format(preset=preset), True)
            return
        params.update(dye.to_position_params())

    def _auto_name(self, rid: str) -> None:
        """Name a draft from its chain and residue, unique among the positions."""
        if not self.is_draft(rid):
            return
        params = self.pos_drafts.get(rid)
        if params is None:
            return
        base = default_label_name(params.get("chain_identifier"), params.get("residue_seq_number"))
        if base and str(params.get("residue_seq_number", "")) != "":
            self._rename(rid, unique_label_name(base, self.doc.positions))

    def _rename(self, rid: str, new: str) -> bool:
        params = self.position(rid)
        if params is None:
            return False
        if not new:
            if self.is_draft(rid):
                return True
            self.say(tr("A position needs a name; Delete removes it."), True)
            return False
        if new == rid:
            return True
        if new in self.doc.positions:
            self.say(tr("There is already a position named {name!r}.").format(name=new), True)
            return False
        if self.is_draft(rid):
            del self.pos_drafts[rid]
            self.doc.positions[new] = params
        else:
            self.doc.positions = {(new if k == rid else k): v for k, v in self.doc.positions.items()}
            for dist in self.doc.distances.values():
                for field in ("position1_name", "position2_name"):
                    if dist.get(field) == rid:
                        dist[field] = new
            for cache in (self.av_signatures, self.av_state):
                if rid in cache:
                    cache[new] = cache.pop(rid)
            self._rename_scene(rid, new)
        if self.selected_pos == rid:
            self.selected_pos = new
        self._changed()
        return True

    def rename_position(self, old: str, new: str) -> bool:
        """Rename a position; the distances that use it follow."""
        self.detach()
        return self._rename(old, str(new).strip())

    def _commit_position(self, rid: str) -> None:
        self._changed()
        if self.auto_av and rid in self.doc.positions:
            self.schedule_av(rid)

    def delete_positions(self, rids: Iterable[str]) -> int:
        """Remove rows; a named position takes its distances and its cloud with it."""
        self.detach()
        removed = 0
        for rid in list(rids):
            if self.is_draft(rid):
                removed += int(self.pos_drafts.pop(rid, None) is not None)
                continue
            if rid not in self.doc.positions:
                continue
            self._drop_scene([rid])
            self.doc.positions.pop(rid, None)
            for key in self.doc.distances_referencing(rid):
                self._remove_distance(key)
            for cache in (self.av_signatures, self.av_state):
                cache.pop(rid, None)
            removed += 1
        if self.selected_pos not in self.doc.positions and self.selected_pos not in self.pos_drafts:
            self.selected_pos = ""
        self.say(tr("Removed {n} row(s).").format(n=removed))
        self._changed()
        return removed

    def delete_avs(self, rids: Iterable[str]) -> int:
        """Take the computed clouds of *rids* out of the scene; the positions stay."""
        names = [r for r in rids if r in self.doc.positions]
        for name in names:
            task = self._tasks.pop(name, None)
            if task is not None:
                task.cancel()
        dropped = self._drop_scene(names)
        for name in names:
            self.av_signatures.pop(name, None)
            self.av_state.pop(name, None)
        self.av_message = (tr("Deleted {n} accessible volume(s).").format(n=dropped) if dropped
                           else tr("None of those positions has a computed volume."))
        self.say(self.av_message, not dropped)
        self._changed()
        return dropped

    def step_residue(self, rid: str, step: int) -> bool:
        """Move a position to the previous/next residue of its chain; its AV follows."""
        params = self.position(rid)
        if params is None:
            return False
        residues = self.residues(self.structure_path(rid), str(params.get("chain_identifier", "")))
        if not residues:
            self.say(tr("{rid}: no structure to step along.").format(rid=rid), True)
            return False
        try:
            at = residues.index(int(params.get("residue_seq_number")))
        except (TypeError, ValueError):
            at = -1 if step > 0 else len(residues)
        to = min(max(at + int(step), 0), len(residues) - 1)
        if to == at:
            return False
        return self.set_position(rid, "residue_seq_number", residues[to])

    # ------------------------------------------------------------------ structures
    def default_structure(self) -> str:
        """A structure file for a new row: the last row's, else the scene's active structure."""
        for params in reversed([*self.doc.positions.values(), *self.pos_drafts.values()]):
            path = str(params.get("pdb_path") or "")
            if path:
                return path
        return self._scene_structure()

    def _scene_structure(self) -> str:
        viewer = self.viewer
        if viewer is None:
            return ""
        try:
            active = viewer.get_active_object_id()
        except Exception:  # noqa: BLE001
            active = None
        order = ([active] if active else []) + list(getattr(viewer, "objects", {}) or {})
        for object_id in order:
            entry = viewer.objects.get(object_id) if object_id else None
            state = getattr(entry, "state", None)
            if state is None or getattr(state, "av", None) is not None:
                continue
            source = getattr(entry, "source_path", None)
            if source and Path(source).is_file() and source.lower().endswith((".pdb", ".ent")):
                return str(source)
        return ""

    def show_structures(self) -> list[str]:
        """Load every structure the plan's positions name into the scene, once each.

        A plan is labels *on structures*: drawn without them it is clouds in
        empty space. A structure already in the scene (by its file) is not
        loaded again. Returns the files loaded.
        """
        viewer, cmd = self.viewer, self.cmd
        if viewer is None or cmd is None:
            return []
        present = set()
        for entry in (getattr(viewer, "objects", None) or {}).values():
            source = getattr(entry, "source_path", None)
            if source:
                try:
                    present.add(str(Path(source).expanduser().resolve()))
                except OSError:
                    pass
        loaded: list[str] = []
        for name in list(self.doc.positions):
            path = self.structure_path(name)
            if not path:
                continue
            key = str(Path(path).resolve())
            if key in present:
                continue
            present.add(key)
            cmd.do(f'load "{path}"')
            loaded.append(path)
        return loaded

    def structure_path(self, rid: str) -> str:
        """The PDB file a position's AV is computed on ("" when there is none)."""
        if self.structure_override and Path(self.structure_override).is_file():
            return self.structure_override
        params = self.position(rid) or {}
        candidate = str(params.get("pdb_path") or params.get("pdb_id") or "").strip()
        if candidate:
            path = Path(candidate).expanduser()
            if not path.is_absolute() and self.path and not path.is_file():
                beside = Path(self.path).expanduser().resolve().parent / path
                if beside.is_file():
                    return str(beside)
            if path.is_file():
                return str(path)
            if PDB_ID.match(candidate):
                cached = fetched_pdb_path(candidate)
                if cached.is_file():
                    return str(cached)
            return ""
        return self._scene_structure()

    @staticmethod
    def _records(path: str):
        if not path:
            return ()
        try:
            from .av import _cached_pdb_records  # noqa: PLC0415

            return _cached_pdb_records(path)
        except Exception:  # noqa: BLE001 - not a readable structure
            return ()

    def chains(self, path: str) -> list[str]:
        return sorted({r[0] for r in self._records(path)})

    def residues(self, path: str, chain: str) -> list[int]:
        return sorted({int(r[1]) for r in self._records(path) if r[0] == str(chain)})

    def atoms(self, path: str, chain: str, residue: Any) -> list[str]:
        if str(residue).strip() == "":
            return []
        number = _int_or(residue, -10 ** 9)
        names: list[str] = []
        for r in self._records(path):
            if r[0] == str(chain) and int(r[1]) == number and r[2] not in names:
                names.append(r[2])
        return names

    def _after_structure(self, rid: str) -> None:
        params = self.position(rid)
        chains = self.chains(self.structure_path(rid))
        if chains and params.get("chain_identifier") not in chains:
            params["chain_identifier"] = chains[0]
        self._after_chain(rid)

    def _after_chain(self, rid: str) -> None:
        params = self.position(rid)
        residues = self.residues(self.structure_path(rid), params.get("chain_identifier", ""))
        if residues and params.get("residue_seq_number", "") not in residues:
            params["residue_seq_number"] = residues[0]
        self._after_residue(rid)

    def _after_residue(self, rid: str) -> None:
        params = self.position(rid)
        names = self.atoms(self.structure_path(rid), params.get("chain_identifier", ""),
                           params.get("residue_seq_number", ""))
        if names and params.get("atom_name", "") not in names:
            params["atom_name"] = "CB" if "CB" in names else "CA" if "CA" in names else names[0]

    def set_structure(self, rid: str, source: str) -> bool:
        """Give a position (a new row when *rid* is empty) a structure file, or a PDB ID fetched from the RCSB."""
        source = str(source).strip()
        if not source:
            return False
        if PDB_ID.match(source) and not Path(source).is_file():
            path = self.fetch(source)
            if not path:
                return False
            source = path
        elif not Path(source).expanduser().is_file():
            self.say(tr("No such file: {path}").format(path=source), True)
            return False
        if not rid or self.position(rid) is None:
            rid = self.add_position_row()
        return self.set_position(rid, "pdb_path", str(Path(source).expanduser()))

    def fetch(self, pdb_id: str) -> str:
        """Download a structure by its RCSB ID through chimol's ``fetch``; returns its file."""
        if not PDB_ID.match(str(pdb_id)):
            self.say(tr("{pdb_id!r} is not a PDB ID (4 characters, such as 1R0A).").format(
                pdb_id=pdb_id), True)
            return ""
        target = fetched_pdb_path(pdb_id)
        if not target.is_file() and self.cmd is not None:
            self.cmd.do(f"fetch {pdb_id.lower()}")
        if not target.is_file():
            self.say(tr("Could not fetch {pdb_id}.").format(pdb_id=pdb_id), True)
            return ""
        self.say(tr("Fetched {pdb_id}.").format(pdb_id=pdb_id.upper()))
        return str(target)

    # ------------------------------------------------------------------ accessible volumes
    def _signature(self, rid: str) -> tuple:
        params = self.position(rid) or {}
        return (self.structure_path(rid),) + tuple(repr(params.get(k)) for k in _AV_INPUTS)

    def _av_params(self, rid: str) -> tuple[str, dict] | None:
        params = self.position(rid)
        if params is None:
            return None
        path = self.structure_path(rid)
        if not path:
            self.av_message = tr("{rid}: no structure file, so no accessible volume.").format(rid=rid)
            return None
        if str(params.get("residue_seq_number", "")) == "" or not params.get("atom_name"):
            self.av_message = tr("{rid} needs a residue and an atom.").format(rid=rid)
            return None
        fields = {k: v for k, v in params.items() if k not in ("av_color", "visible", "dye_preset")}
        fields["_position_name"] = rid
        if str(fields.get("simulation_type", "AV1")).upper() == "AV0":
            # A point dye: AV1 with no fluorophore radius.
            fields.update(simulation_type="AV1", radius1=0.0, radius2=0.0, radius3=0.0)
        return path, fields

    def schedule_av(self, rid: str, force: bool = False) -> bool:
        """Queue position *rid*'s accessible volume (nothing when it is current or cannot be computed)."""
        job = self._av_params(rid)
        if job is None:
            return False
        signature = self._signature(rid)
        if not force and self.av_signatures.get(rid) == signature and self.av_object(rid):
            return False
        old = self._tasks.pop(rid, None)
        if old is not None:
            old.cancel()
        self.av_signatures[rid] = signature
        self.av_state[rid] = "computing"
        self.av_message = tr("Computing {rid}...").format(rid=rid)
        path, fields = job

        def work(task, pdb_path, params):
            from .av import compute_av  # noqa: PLC0415

            return compute_av(pdb_path, params)

        from emtk import tasks  # noqa: PLC0415

        self._tasks[rid] = tasks.start(work, path, fields, mode=self.task_mode, name=f"av-{rid}")
        self._task_signatures = getattr(self, "_task_signatures", {})
        self._task_signatures[rid] = signature
        if self.task_mode == "inline":
            self.poll()
        return True

    def compute(self, names: Iterable[str] | None = None, wait: bool = False) -> int:
        """Recompute the AVs of *names* (every position when omitted)."""
        self.detach()
        wanted = list(self.doc.positions) if names is None else [n for n in names if n in self.doc.positions]
        if not wanted:
            self.say(tr("No positions to compute."), True)
            return 0
        n = sum(1 for name in wanted if self.schedule_av(name, force=True))
        if wait:
            self.wait()
        return n

    def _schedule_stale(self) -> None:
        if not self.auto_av:
            return
        for name in self.doc.positions:
            if self.av_signatures.get(name) != self._signature(name) or not self.av_object(name):
                self.schedule_av(name)

    @property
    def busy(self) -> bool:
        return any(task.running for task in self._tasks.values())

    def poll(self) -> bool:
        """Advance the AV work and put finished clouds into the scene (main thread)."""
        changed = False
        for name, task in list(self._tasks.items()):
            task.poll()
            if task.running:
                continue
            self._tasks.pop(name, None)
            signature = getattr(self, "_task_signatures", {}).pop(name, None)
            if name not in self.doc.positions or self.av_signatures.get(name) != signature:
                continue
            if task.state == "done" and task.result is not None:
                self._put_av(name, task.result)
                self.av_state.pop(name, None)
                self.av_message = tr("{rid}: {volume:.0f} A^3, {n:,} points").format(
                    rid=name, volume=self.volume_of(name) or 0.0, n=int(task.result.n_points))
            elif task.state == "failed":
                self.av_state[name] = task.error or tr("failed")
                self.av_message = tr("{rid}: {error}").format(rid=name, error=task.error)
                self.say(self.av_message, True)
            changed = True
        if changed:
            self.sync_lines()
            self._changed()
        return changed

    def wait(self, timeout: float = 120.0) -> bool:
        """Block until queued AV work is in (commands without a panel, tests)."""
        import time  # noqa: PLC0415

        end = time.monotonic() + timeout
        while self.busy and time.monotonic() < end:
            for task in list(self._tasks.values()):
                task.wait(0.05) if task.mode == "thread" else task.poll(0.05)
        self.poll()
        return not self.busy

    # -- the scene half -------------------------------------------------- #
    def av_object(self, name: str) -> str | None:
        """The scene object carrying position *name*'s cloud."""
        viewer = self.viewer
        for object_id, entry in (getattr(viewer, "objects", None) or {}).items():
            av = getattr(getattr(entry, "state", None), "av", None)
            if av is None:
                continue
            if getattr(av, "position_name", "") == name or str(getattr(entry, "name", "")) == name:
                return object_id
        return None

    def scene_av(self, name: str):
        object_id = self.av_object(name)
        if object_id is None:
            return None
        return getattr(self.viewer.objects[object_id].state, "av", None)

    def volume_of(self, name: str) -> float | None:
        """The computed cloud's volume, in cubic angstrom."""
        av = self.scene_av(name)
        if av is None:
            return None
        density = getattr(av, "density", None)
        step = float(getattr(av, "grid_step", 1.0))
        if density is not None and np.size(density) > 8:
            return float(np.count_nonzero(np.asarray(density) > 0)) * step ** 3
        return float(av.n_points) * step ** 3

    def _put_av(self, name: str, av) -> None:
        viewer = self.viewer
        if viewer is None:
            return
        old = self.av_object(name)
        if old is not None:
            viewer.remove_object(old)
        av.position_name = name
        # How a cloud is drawn depends on how many there are. Transparency
        # compounds -- seventeen clouds at one cloud's alpha leave nothing of
        # the structure visible -- so a network is drawn as wireframes, which
        # are mostly gaps and keep a fixed alpha, and a few as faint surfaces.
        style, colour = self._cloud_look(name)
        new_id = viewer.add_av(av, name=name, color=colour, style=style)
        visible = bool((self.doc.positions.get(name) or {}).get("visible", True))
        if not visible:
            self._show(name, False)
        entry = viewer.objects.get(new_id)
        mean_id = getattr(getattr(entry, "state", None), "av_mean_object_id", None)
        if mean_id and mean_id in viewer.objects:
            try:
                viewer.set_labels([0], [name], object_id=mean_id)
            except Exception:  # noqa: BLE001 - a label is not the volume
                pass

    def _cloud_look(self, name: str) -> tuple:
        """``(style, rgba)`` of a position's cloud, from how many clouds the plan has."""
        count = len(self.doc.positions)
        colour = self.colour_of(name)
        if count > 4:
            return "mesh", colour[:3] + (0.55,)
        return "surface", colour[:3] + (min(float(colour[3]), max(0.05, 1.0 / max(count, 1))),)

    def _drop_scene(self, names: Iterable[str]) -> int:
        viewer = self.viewer
        dropped = 0
        if viewer is None:
            return 0
        for name in list(names):
            object_id = self.av_object(name)
            if object_id is not None:
                viewer.remove_object(object_id)
                dropped += 1
        self.sync_lines()
        return dropped

    def _rename_scene(self, old: str, new: str) -> None:
        object_id = self.av_object(old)
        if object_id is None or self.viewer is None:
            return
        entry = self.viewer.objects[object_id]
        av = entry.state.av
        av.position_name = new
        try:
            entry.name = new
        except Exception:  # noqa: BLE001
            pass
        self.sync_lines()

    def _show(self, name: str, visible: bool) -> None:
        viewer = self.viewer
        object_id = self.av_object(name)
        if viewer is None or object_id is None:
            return
        viewer.set_object_visible(object_id, bool(visible))
        mean_id = getattr(viewer.objects[object_id].state, "av_mean_object_id", None)
        if mean_id and mean_id in viewer.objects:
            viewer.set_object_visible(mean_id, bool(visible))
        self.sync_lines()

    def _recolour(self, name: str) -> None:
        viewer = self.viewer
        object_id = self.av_object(name)
        if viewer is None or object_id is None:
            return
        state = viewer.objects[object_id].state
        rgba = self._cloud_look(name)[1]
        state.av_color = rgba
        state.volume_levels = [dict(level, color=rgba) for level in (state.volume_levels or [])]
        viewer.update_view()

    def _lines_for(self, name: str) -> None:
        for key in self.doc.distances_referencing(name):
            self._lines.add(key)

    def sync_lines(self) -> None:
        """One line per distance whose two positions have a visible cloud, between their means."""
        viewer = self.viewer
        if viewer is None:
            return
        current = dict(getattr(viewer, "measurements", None) or {})
        wanted: dict[str, tuple] = {}
        for key, dist in self.doc.distances.items():
            one, two = str(dist.get("position1_name", "")), str(dist.get("position2_name", ""))
            a, b = self.scene_av(one), self.scene_av(two)
            if a is None or b is None or one == two:
                continue
            if not (self.doc.positions.get(one, {}).get("visible", True)
                    and self.doc.positions.get(two, {}).get("visible", True)
                    and dist.get("visible", True)):
                continue
            wanted[key] = (one, two, np.stack([np.asarray(a.mean_position, float).reshape(3),
                                               np.asarray(b.mean_position, float).reshape(3)]))
        changed = False
        for key in list(self._lines):
            if key not in wanted and key in current:
                current.pop(key, None)
                changed = True
        self._lines &= set(wanted) | {k for k in self._lines if k in current}
        for key, (one, two, points) in wanted.items():
            fields = dict(self.doc.distances[key])
            old = current.get(key)
            if isinstance(old, dict) and np.allclose(np.asarray(old.get("positions")), points) \
                    and old.get("fps_fields") == fields and old.get("positions_named") == (one, two):
                self._lines.add(key)
                continue
            if self.viewer is not None:
                from .commands import _distance_label  # noqa: PLC0415

                declared = fields.get("distance")
                experiment = float(declared) if isinstance(declared, (int, float)) else None
                viewer.measurements = current
                viewer.add_measurement(key, "distance", points,
                                       label=_distance_label(key, points, experiment))
                current = dict(viewer.measurements)
                if isinstance(current.get(key), dict):
                    current[key] = dict(current[key], positions_named=(one, two), fps_fields=fields)
                self._lines.add(key)
                changed = True
        if changed:
            viewer.measurements = current
            try:
                viewer.update_view()
            except Exception:  # noqa: BLE001
                pass

    def write_mrc(self, names: Iterable[str], target: str) -> list[str]:
        """Write the clouds of *names* as MRC maps: one file, or one per position into a folder."""
        from ...io.mrc import write_mrc  # noqa: PLC0415

        names = [n for n in names if self.scene_av(n) is not None]
        if not names:
            self.say(tr("No computed accessible volumes to write."), True)
            return []
        target_path = Path(target).expanduser()
        written: list[str] = []
        for name in names:
            av = self.scene_av(name)
            if len(names) == 1 and target_path.suffix:
                out = target_path
            else:
                # Several maps go beside each other: into the folder named, or
                # beside the file named (the save dialog names a file).
                folder = target_path.parent if target_path.suffix else target_path
                folder.mkdir(parents=True, exist_ok=True)
                out = folder / f"{safe_stem(name)}.mrc"
            write_mrc(out, np.asarray(av.density, dtype=np.float32),
                      np.asarray(av.grid_origin, dtype=float), float(av.grid_step))
            written.append(str(out))
        self.av_message = tr("Saved {n} MRC map(s).").format(n=len(written))
        self.say(self.av_message)
        return written

    # ------------------------------------------------------------------ distances
    def distance(self, rid: str) -> dict | None:
        return self.dist_drafts.get(rid) if self.is_draft(rid) else self.doc.distances.get(rid)

    @property
    def score_set_names(self) -> list[str]:
        return list(self.doc.score_sets)

    def distance_set(self, rid: str) -> str:
        """The first score set that lists distance *rid*."""
        if self.is_draft(rid):
            return str(self.dist_drafts.get(rid, {}).get("_set", ""))
        for name, group in self.doc.score_sets.items():
            if isinstance(group, dict) and rid in group.get("distances", []):
                return name
        return ""

    def add_distance_row(self) -> str:
        self.detach()
        rid = self._new_draft()
        self.dist_drafts[rid] = {**DISTANCE_DEFAULTS, "position1_name": "", "position2_name": "",
                                 "distance_type": "RDAMean", "_set": ""}
        self.selected_dist = rid
        self.say(tr("Added a distance row: choose its two positions."))
        self._changed()
        return rid

    def add_distance(self, one: str, two: str, kind: str = "dRDA", forster_radius: Any = None,
                     distance: Any = None, error_neg: Any = None, error_pos: Any = None,
                     score_set: str = "", name: str = "") -> str:
        """A distance between two positions in one call (the ``fps_distance`` command)."""
        rid = self.add_distance_row()
        params = self.dist_drafts[rid]
        params["distance_type"] = DISTANCE_TYPES.get(kind, kind if kind in DISTANCE_TYPE_NAMES else "RDAMean")
        for key, value in (("Forster_radius", forster_radius), ("distance", distance),
                           ("error_neg", error_neg), ("error_pos", error_pos)):
            if value not in (None, ""):
                params[key] = float(value)
        params["_set"] = score_set
        params["position1_name"], params["position2_name"] = str(one), str(two)
        return self._commit_distance(rid, name=name)

    def set_distance(self, rid: str, key: str, value: Any) -> bool:
        """Change a distance: its positions, ``type``, ``score_set``, ``visible``, ``name`` or a number."""
        params = self.distance(rid)
        if params is None:
            return False
        self.detach()
        params = self.distance(rid)
        if key == "name":
            return bool(self._rename_distance(rid, str(value).strip()))
        if key in ("type", "distance_type"):
            params["distance_type"] = DISTANCE_TYPES.get(str(value), str(value)) \
                if str(value) in DISTANCE_TYPES or str(value) in DISTANCE_TYPE_NAMES else "RDAMean"
        elif key == "score_set":
            return self._set_distance_set(rid, str(value))
        elif key in DISTANCE_DEFAULTS:
            try:
                params[key] = float(value)
            except (TypeError, ValueError):
                self.say(tr("{key}: not a number: {value!r}").format(key=key, value=value), True)
                return False
        elif key == "visible":
            params[key] = value in (True, 1, "1", "true", "True", "on")
        else:
            params[key] = value
        if key in ("position1_name", "position2_name"):
            return bool(self._commit_distance(rid))
        self._changed()
        self.sync_lines()
        return True

    def _commit_distance(self, rid: str, name: str = "") -> str:
        params = self.distance(rid)
        one, two = params.get("position1_name", ""), params.get("position2_name", "")
        if not one or not two:
            self._changed()
            return rid
        if one == two:
            self.say(tr("A distance joins two different positions."), True)
            self._changed()
            return rid
        if self.is_draft(rid):
            new = name or f"{one}_{two}"
            if new in self.doc.distances:
                self.say(tr("The distance {name} already exists.").format(name=new), True)
                self._changed()
                return rid
            group = params.pop("_set", "")
            del self.dist_drafts[rid]
            self.doc.add_distance(new, params, group or None)
            if self.selected_dist == rid:
                self.selected_dist = new
            rid = new
        self._changed()
        self.sync_lines()
        return rid

    def _rename_distance(self, rid: str, new: str) -> str:
        if not new or new == rid or self.is_draft(rid):
            return rid
        if new in self.doc.distances:
            self.say(tr("The distance {name} already exists.").format(name=new), True)
            return ""
        self.doc.distances = {(new if k == rid else k): v for k, v in self.doc.distances.items()}
        for group in self.doc.score_sets.values():
            if isinstance(group, dict):
                group["distances"] = [new if d == rid else d for d in group.get("distances", [])]
        if self.selected_dist == rid:
            self.selected_dist = new
        self._drop_line(rid)
        self._changed()
        self.sync_lines()
        return new

    def _set_distance_set(self, rid: str, group: str) -> bool:
        if self.is_draft(rid):
            self.dist_drafts[rid]["_set"] = group
            self._changed()
            return True
        for name, members in self.doc.score_sets.items():
            if isinstance(members, dict) and name != group:
                members["distances"] = [d for d in members.get("distances", []) if d != rid]
        if group and group in self.doc.score_sets:
            members = self.doc.score_sets[group].setdefault("distances", [])
            if rid not in members:
                members.append(rid)
        self._changed()
        return True

    def _remove_distance(self, rid: str) -> None:
        self.doc.distances.pop(rid, None)
        for group in self.doc.score_sets.values():
            if isinstance(group, dict):
                group["distances"] = [d for d in group.get("distances", []) if d != rid]
        self._drop_line(rid)

    def _drop_line(self, rid: str) -> None:
        viewer = self.viewer
        if viewer is None:
            return
        current = dict(getattr(viewer, "measurements", None) or {})
        if rid in current and (rid in self._lines or isinstance(current[rid], dict)
                               and current[rid].get("fps_fields") is not None):
            current.pop(rid)
            viewer.measurements = current
        self._lines.discard(rid)

    def delete_distances(self, rids: Iterable[str]) -> int:
        self.detach()
        removed = 0
        for rid in list(rids):
            if self.is_draft(rid):
                removed += int(self.dist_drafts.pop(rid, None) is not None)
            elif rid in self.doc.distances:
                self._remove_distance(rid)
                removed += 1
        if self.selected_dist not in self.doc.distances and self.selected_dist not in self.dist_drafts:
            self.selected_dist = ""
        self.say(tr("Removed {n} distance(s).").format(n=removed))
        self._changed()
        return removed

    def load_distribution(self, rid: str, path: str) -> bool:
        """A pRDA distance's distribution: R_DA in the first column, p(R_DA) in the second, one header line."""
        params = self.distance(rid)
        if params is None:
            self.say(tr("No distance named {name!r}.").format(name=rid), True)
            return False
        try:
            text = Path(path).expanduser().read_text(encoding="utf-8", errors="replace").splitlines()[1:]
            rows = [re.split(r"[,;\s]+", line.strip()) for line in text if line.strip()]
            data = np.asarray([[float(v) for v in row[:2]] for row in rows], dtype=float)
            if data.ndim != 2 or data.shape[1] != 2 or not len(data):
                raise ValueError(tr("expected two columns"))
        except Exception as exc:  # noqa: BLE001
            self.say(tr("Could not read the distribution: {exc}").format(exc=exc), True)
            return False
        self.detach()
        params = self.distance(rid)
        params["rda"] = [float(v) for v in data[:, 0]]
        params["prda"] = [float(v) for v in data[:, 1]]
        params["distance_type"] = "pRDA"
        self.say(tr("Loaded {n} points into {name}.").format(n=len(data), name=rid))
        self._changed()
        return True

    # -- score sets -------------------------------------------------------- #
    def add_score_set(self, name: str) -> bool:
        name = str(name).strip()
        if not name:
            self.say(tr("A scoring group needs a name."), True)
            return False
        if name in (ALL_DISTANCES, tr(ALL_DISTANCES)) or name in self.doc.score_sets:
            self.say(tr("There is already a scoring group named {name!r}.").format(name=name), True)
            return False
        self.detach()
        self.doc.add_score_set(name)
        self.say(tr("Added the scoring group {name}.").format(name=name))
        self._changed()
        return True

    def remove_score_set(self, name: str) -> bool:
        if name not in self.doc.score_sets:
            return False
        self.detach()
        self.doc.score_sets.pop(name, None)
        if self.score_filter == name:
            self.score_filter = ALL_DISTANCES
        self.say(tr("Removed the scoring group {name}.").format(name=name))
        self._changed()
        return True

    def set_score_filter(self, name: str) -> None:
        self.score_filter = name if name in self.doc.score_sets else ALL_DISTANCES
        self._changed()

    # ------------------------------------------------------------------ FlexFit
    @property
    def flexfit(self) -> dict:
        flex = self.doc.extra_sections.get("FlexFit")
        return flex if isinstance(flex, dict) else {}

    @property
    def flexfit_names(self) -> list[str]:
        return list(self.flexfit)

    def flexfit_entry(self) -> dict | None:
        names = self.flexfit_names
        if not names:
            return None
        if self.flexfit_set not in names:
            self.flexfit_set = names[0]
        entry = self.flexfit.get(self.flexfit_set)
        return entry if isinstance(entry, dict) else None

    def select_flexfit_set(self, name: str) -> None:
        if name in self.flexfit:
            self.flexfit_set = name
            self.selected_residue = self.selected_bond = -1
            self._changed()

    def add_flexfit_set(self, name: str) -> bool:
        name = str(name).strip()
        if not name or name in self.flexfit:
            if name:
                self.say(tr("There is already a FlexFit set named {name!r}.").format(name=name), True)
            else:
                self.say(tr("A FlexFit set needs a name."), True)
            return False
        self.detach()
        flex = self.doc.extra_sections.get("FlexFit")
        if not isinstance(flex, dict):
            flex = self.doc.extra_sections["FlexFit"] = {}
        flex[name] = {"Flexible residues": [], "Bonds": []}
        self.flexfit_set = name
        self.say(tr("Added the FlexFit set {name}.").format(name=name))
        self._changed()
        return True

    def remove_flexfit_set(self, name: str = "") -> bool:
        name = name or self.flexfit_set
        if name not in self.flexfit:
            return False
        self.detach()
        del self.flexfit[name]
        self.say(tr("Removed the FlexFit set {name}.").format(name=name))
        self.flexfit_set = ""
        self._changed()
        return True

    def add_flexfit_residue(self, chain: str = "", residue: Any = 0) -> bool:
        entry = self.flexfit_entry()
        if entry is None:
            self.say(tr("Add a FlexFit set first."), True)
            return False
        entry.setdefault("Flexible residues", []).append(
            {"chain_identifier": str(chain), "residue_seq_number": _int_or(residue)})
        self.selected_residue = len(entry["Flexible residues"]) - 1
        self._changed()
        return True

    def remove_flexfit_residue(self, index: int) -> bool:
        residues = (self.flexfit_entry() or {}).get("Flexible residues", [])
        if not 0 <= int(index) < len(residues):
            return False
        del residues[int(index)]
        self.selected_residue = -1
        self._changed()
        return True

    def add_flexfit_bond(self, first: tuple = ("", 0, ""), second: tuple = ("", 0, "")) -> bool:
        entry = self.flexfit_entry()
        if entry is None:
            self.say(tr("Add a FlexFit set first."), True)
            return False

        def end(spec):
            chain, residue, atom = (list(spec) + ["", 0, ""])[:3]
            return {"chain_identifier": str(chain), "residue_seq_number": _int_or(residue),
                    "atom_name": str(atom)}

        entry.setdefault("Bonds", []).append([end(first), end(second)])
        self.selected_bond = len(entry["Bonds"]) - 1
        self._changed()
        return True

    def remove_flexfit_bond(self, index: int) -> bool:
        bonds = (self.flexfit_entry() or {}).get("Bonds", [])
        if not 0 <= int(index) < len(bonds):
            return False
        del bonds[int(index)]
        self.selected_bond = -1
        self._changed()
        return True

    def edit_flexfit_residue(self, index: int, key: str, value: Any) -> bool:
        residues = (self.flexfit_entry() or {}).get("Flexible residues", [])
        if not 0 <= int(index) < len(residues):
            return False
        if key == "chain":
            residues[int(index)]["chain_identifier"] = str(value).strip()
        else:
            residues[int(index)]["residue_seq_number"] = _int_or(value)
        self._changed()
        return True

    def edit_flexfit_bond(self, index: int, key: str, value: Any) -> bool:
        bonds = (self.flexfit_entry() or {}).get("Bonds", [])
        if not 0 <= int(index) < len(bonds):
            return False
        end = bonds[int(index)][0 if key.endswith("1") else 1]
        field = key.rstrip("12")
        if field == "chain":
            end["chain_identifier"] = str(value).strip()
        elif field == "residue":
            end["residue_seq_number"] = _int_or(value)
        else:
            end["atom_name"] = str(value).strip()
        self._changed()
        return True

    # ------------------------------------------------------------------ table rows
    def _cached(self, key: str, token: tuple, build: Callable[[], Rows]) -> Rows:
        held = self._rows_cache.get(key)
        if held is not None and held[0] == token:
            return held[1]
        rows = build()
        rows.revision = (held[1].revision + 1) if held is not None else 1
        self._rows_cache[key] = (token, rows)
        return rows

    def _scene_token(self) -> tuple:
        viewer = self.viewer
        if viewer is None:
            return ()
        out = []
        for object_id, entry in (getattr(viewer, "objects", None) or {}).items():
            av = getattr(getattr(entry, "state", None), "av", None)
            if av is not None:
                out.append((object_id, getattr(av, "position_name", ""), id(av),
                            bool(getattr(entry, "visible", True))))
        return tuple(out)

    def position_rows(self) -> Rows:
        """The Positions table: one record per position and draft row."""
        token = (self.revision, self._scene_token(), tuple(sorted(self.av_state.items())))

        def build() -> Rows:
            rows = Rows()
            for rid, params in [*self.doc.positions.items(), *self.pos_drafts.items()]:
                volume = self.volume_of(rid) if not self.is_draft(rid) else None
                state = self.av_state.get(rid, "")
                pdb = str(params.get("pdb_path") or params.get("pdb_id") or "")
                rows.append({
                    "row": rid,
                    "name": "" if self.is_draft(rid) else rid,
                    "show": bool(params.get("visible", True)),
                    "pdb": Path(pdb).name if ("/" in pdb or "\\" in pdb) else pdb,
                    "pdb_full": pdb,
                    "chain": str(params.get("chain_identifier", "")),
                    "res": str(params.get("residue_seq_number", "")),
                    "atom": str(params.get("atom_name", "")),
                    "preset": str(params.get("dye_preset", "Custom")),
                    "dye_model": str(params.get("simulation_type", "AV1")),
                    "color": hex_colour(self.colour_of(rid)),
                    "volume": (f"{volume:.0f}" if volume is not None
                               else "..." if state == "computing"
                               else "!" if state else ""),
                })
            return rows

        return self._cached("positions", token, build)

    def distance_rows(self) -> Rows:
        """The Distances table, narrowed to the score-set filter."""
        token = (self.revision, self.score_filter)

        def build() -> Rows:
            rows = Rows()
            sets = self.doc.score_sets
            if self.score_filter in sets:
                keys = [k for k in sets[self.score_filter].get("distances", []) if k in self.doc.distances]
            else:
                keys = list(self.doc.distances)
            for rid, params in [*((k, self.doc.distances[k]) for k in keys), *self.dist_drafts.items()]:
                kind = DISTANCE_TYPE_NAMES.get(params.get("distance_type", "RDAMean"), "dRDA")
                rows.append({
                    "row": rid,
                    "name": "" if self.is_draft(rid) else rid,
                    "show": bool(params.get("visible", True)),
                    "label1": str(params.get("position1_name", "")),
                    "label2": str(params.get("position2_name", "")),
                    "type": kind,
                    "R0": _num(params.get("Forster_radius")),
                    "d": "" if kind == "pRDA" else _num(params.get("distance")),
                    "err_neg": "" if kind == "pRDA" else _num(params.get("error_neg")),
                    "err_pos": "" if kind == "pRDA" else _num(params.get("error_pos")),
                    "points": len(params.get("rda", []) or []) if kind == "pRDA" else "",
                    "score_set": self.distance_set(rid),
                })
            return rows

        return self._cached("distances", token, build)

    def flexfit_rows(self) -> tuple[Rows, Rows]:
        token = (self.revision, self.flexfit_set)

        def residues() -> Rows:
            rows = Rows()
            for i, res in enumerate((self.flexfit_entry() or {}).get("Flexible residues", []) or []):
                rows.append({"row": i, "chain": str(res.get("chain_identifier", "")),
                             "residue": str(res.get("residue_seq_number", ""))})
            return rows

        def bonds() -> Rows:
            rows = Rows()
            for i, bond in enumerate((self.flexfit_entry() or {}).get("Bonds", []) or []):
                if not (isinstance(bond, list) and len(bond) >= 2):
                    continue
                e1, e2 = bond[0] or {}, bond[1] or {}
                rows.append({"row": i,
                             "chain1": str(e1.get("chain_identifier", "")),
                             "residue1": str(e1.get("residue_seq_number", "")),
                             "atom1": str(e1.get("atom_name", "")),
                             "chain2": str(e2.get("chain_identifier", "")),
                             "residue2": str(e2.get("residue_seq_number", "")),
                             "atom2": str(e2.get("atom_name", ""))})
            return rows

        return self._cached("residues", token, residues), self._cached("bonds", token, bonds)


def _num(value: Any) -> str:
    return f"{float(value):g}" if isinstance(value, (int, float)) else ""


def fetched_pdb_path(pdb_id: str) -> Path:
    """Where chimol's ``fetch`` keeps a structure from the RCSB."""
    from ...commands.builtin.loader import _download_dir  # noqa: PLC0415

    return _download_dir() / f"chimol_pdb_{str(pdb_id).lower()}.pdb"
