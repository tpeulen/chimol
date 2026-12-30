"""fps.json documents: positions, distances, and score sets.

An fps.json describes labelling positions on a structure and distance
measurements between them — the same document the ChiSurf fps_json_editor
plugin edited and the IMP.bff FRET machinery reads. This module is chimol's
own reader/writer for it, so a chimol session can open an existing fps.json,
add positions and distances with native selections, and write the result back
with nothing lost.

The schema authority is IMP.bff's fps schema (``IMP.bff.fps_schema_validate``) — the single authored
definition of the position/distance fields, with flrCIF provenance — so when
IMP.bff is importable this module validates against it. Without IMP.bff the
model still loads and saves: the structure of the document (top-level
``Positions`` / ``Distances`` / ``χ²`` sections plus preserved extra keys) is
the same either way, and only field-level checking is skipped.

Top-level layout::

    {
      "FormatVersion": "1.0",
      "Positions":  {"<name>": {<position fields>}, ...},
      "Distances":  {"<name>": {<distance fields>}, ...},
      "χ²":         {"<set name>": {"distances": ["<name>", ...]}, ...},
      ...extra keys preserved verbatim...
    }
"""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "FpsModel",
    "load_fps",
    "model_from_scene",
    "normalize_payload",
    "save_fps",
    "summarize_payload",
    "validate_payload",
]

_FORMAT_VERSION = "1.0"
_FORMAT_VERSION_KEY = "FormatVersion"
_RESERVED = {_FORMAT_VERSION_KEY, "Distances", "Positions", "χ²"}


def _schema() -> Any | None:
    """IMP.bff, whose fps.json schema validates documents, or ``None`` without it.

    The schema used to be the ``IMP.bff.fret.fps_schema`` Python module; IMP.bff
    now declares it in C++ and exposes it flat (``IMP.bff.fps_schema_validate``),
    and the old import failed -- so validation was silently skipped everywhere.
    """
    try:  # pragma: no cover - depends on the environment
        import IMP.bff  # noqa: PLC0415

        IMP.bff.fps_schema_validate  # noqa: B018
        return IMP.bff
    except Exception as err:  # noqa: BLE001
        logger.warning("fps.json validation skipped: IMP.bff not usable (%s)", err)
        return None


class FpsModel:
    """In-memory fps.json document.

    Attributes
    ----------
    positions : dict[str, dict]
        Position name -> position fields (linker, site, radii).
    distances : dict[str, dict]
        Distance name -> distance fields (the two position names, the value).
    score_sets : dict[str, dict]
        Score-set name -> ``{"distances": [...], ...}``.
    extra_sections : dict
        Every top-level key other than the reserved three, preserved verbatim
        on save.
    """

    def __init__(self) -> None:
        self.positions: dict[str, dict[str, Any]] = {}
        self.distances: dict[str, dict[str, Any]] = {}
        self.score_sets: dict[str, dict[str, Any]] = {}
        self.extra_sections: dict[str, Any] = {}
        self.format_version = _FORMAT_VERSION

    # -- construction ------------------------------------------------------
    def add_position(self, name: str, params: dict[str, Any]) -> None:
        """Add or replace one labelling position."""
        self.positions[str(name)] = dict(params)

    def add_distance(
        self,
        name: str,
        params: dict[str, Any],
        score_set: str | None = None,
    ) -> None:
        """Add or replace one distance, optionally into a score set."""
        self.distances[str(name)] = dict(params)
        if score_set and score_set in self.score_sets:
            group = self.score_sets[score_set]
            if isinstance(group, dict):
                group.setdefault("distances", [])
                if name not in group["distances"]:
                    group["distances"].append(name)

    def add_score_set(self, name: str, distances: list[str] | None = None) -> None:
        """Add a score set, with an optional initial distance list."""
        if name not in self.score_sets:
            self.score_sets[str(name)] = {"distances": list(distances or [])}

    def remove_position(self, name: str) -> None:
        """Remove a position and every distance that references it."""
        self.positions.pop(name, None)
        for distance_name in self.distances_referencing(name):
            self.remove_distance(distance_name)

    def remove_distance(self, name: str) -> None:
        """Remove a distance and take it out of every score set."""
        self.distances.pop(name, None)
        for group in self.score_sets.values():
            if isinstance(group, dict) and "distances" in group:
                group["distances"] = [d for d in group["distances"] if d != name]

    def remove_score_set(self, name: str) -> None:
        """Remove a score set (its distances stay)."""
        self.score_sets.pop(name, None)

    # -- queries -----------------------------------------------------------
    def distances_referencing(self, position_name: str) -> list[str]:
        """Distance keys whose position1_name or position2_name is the given one."""
        return [
            dn for dn, d in self.distances.items()
            if d.get("position1_name") == position_name
            or d.get("position2_name") == position_name
        ]

    # -- serialisation -----------------------------------------------------
    @property
    def payload(self) -> dict[str, Any]:
        """The full document as a plain dict, for saving or embedding."""
        p: dict[str, Any] = {_FORMAT_VERSION_KEY: self.format_version}
        p.update(self.extra_sections)
        p["Distances"] = self.distances
        p["Positions"] = self.positions
        if self.score_sets:
            p["χ²"] = self.score_sets
        return p

    @payload.setter
    def payload(self, payload: dict[str, Any]) -> None:
        """Load a full document dict into the model."""
        if not isinstance(payload, dict):
            payload = {}
        self.format_version = str(payload.get(_FORMAT_VERSION_KEY, _FORMAT_VERSION))
        self.positions = dict(payload.get("Positions", {}) or {})
        self.distances = dict(payload.get("Distances", {}) or {})
        self.score_sets = dict(payload.get("χ²", {}) or {})
        self.extra_sections = {
            k: v for k, v in payload.items() if k not in _RESERVED
        }

    def validate(self) -> tuple[list[str], list[str]]:
        """Validate the document against the fps.json schema, if available.

        Returns
        -------
        tuple
            ``(errors, warnings)``. Without IMP.bff, ``([], [])`` — the
            document still loaded; only field-level checking was skipped.
        """
        schema = _schema()
        if schema is None:
            return [], []
        report = schema.fps_schema_validate(json.dumps(self.payload))
        return list(report.errors), list(report.warnings)

    def load_file(self, path: str | Path) -> None:
        """Read an fps.json (or ``.fps.json.gz``) file into the model.

        A position's ``pdb_path`` relative to the file is resolved against the
        file's folder when a file of that name is there, so a plan that ships
        its structures beside it opens wherever it is unpacked; anything else
        (a PDB ID, a structure elsewhere) is kept as written.
        """
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fp:
            payload = json.load(fp)
        self.payload = payload
        folder = path.resolve().parent
        for params in self.positions.values():
            pdb = str((params or {}).get("pdb_path") or "").strip() if isinstance(params, dict) else ""
            if pdb and not Path(pdb).is_absolute() and (folder / pdb).is_file():
                params["pdb_path"] = str(folder / pdb)

    def save_file(self, path: str | Path) -> None:
        """Write the model to an fps.json file, sorted and indented."""
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(self.payload, fp, sort_keys=True, indent=4, separators=(",", ": "))


def load_fps(path: str | Path) -> FpsModel:
    """Load an fps.json file into a fresh :class:`FpsModel`.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the fps.json file.

    Returns
    -------
    FpsModel
    """
    model = FpsModel()
    model.load_file(path)
    return model


def model_from_scene(viewer) -> FpsModel:
    """The scene, as an fps document: every AV a position, every pair a distance.

    What ``fps_save`` writes, and what the circular view draws when no file has
    been loaded -- one answer to "what does this scene say as a plan", rather
    than the writer's answer and the viewer's answer drifting apart.

    Distances come from the measurements the loader itself created between the
    dye clouds' means, so a plan that was loaded and then edited in the scene
    reads back the way it looks.

    Parameters
    ----------
    viewer : Viewer
        The scene to read.

    Returns
    -------
    FpsModel
        Empty when nothing in the scene carries an accessible volume.
    """
    model = FpsModel()
    for object_id, entry in getattr(viewer, "objects", {}).items():
        av = getattr(getattr(entry, "state", None), "av", None)
        if av is None:
            continue
        name = getattr(av, "position_name", "") or str(getattr(entry, "name", object_id))
        params = dict(getattr(av, "params", None) or {})
        params.pop("_position_name", None)
        params.setdefault("chain_identifier", params.pop("chain", ""))
        model.add_position(name, params)

    known = set(model.positions)
    for measurement_name, fields in (getattr(viewer, "measurements", None) or {}).items():
        if not isinstance(fields, dict) or fields.get("kind") != "distance":
            continue
        # Which positions the line joins is *recorded* on the measurement by
        # the loader (``positions_named``); the name is only a fallback, for a
        # line drawn by hand between two dye clouds. A real document names its
        # distances after the experiment ("19-119_C1"), so reading the pair out
        # of the name works exactly until it meets a real document.
        pair = fields.get("positions_named")
        if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
            one, _, two = str(measurement_name).partition("_")
            pair = (one, two)
        one, two = str(pair[0]), str(pair[1])
        if one in known and two in known:
            # A distance the loader drew carries its document fields; one drawn
            # by hand has only its pair.
            declared = fields.get("fps_fields")
            record = dict(declared) if isinstance(declared, dict) else {}
            record.update(position1_name=one, position2_name=two)
            model.add_distance(measurement_name, record)
    return model


def save_fps(model: FpsModel, path: str | Path) -> None:
    """Write an :class:`FpsModel` to an fps.json file.

    Parameters
    ----------
    model : FpsModel
        The document to write.
    path : str or pathlib.Path
        Destination path.
    """
    model.save_file(path)


# -- payload inspection (headless: the CLI, scripts, a host's RPC) ------------
def normalize_payload(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """A canonical fps.json payload, read through :class:`FpsModel`.

    Parameters
    ----------
    payload : Mapping or None
        An fps.json-like document.

    Returns
    -------
    dict
        The document with the standard top-level sections.
    """
    model = FpsModel()
    model.payload = dict(payload or {})
    return model.payload


def summarize_payload(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Counts and reference diagnostics of an fps.json payload.

    Parameters
    ----------
    payload : Mapping or None
        An fps.json-like document.

    Returns
    -------
    dict
        Positions, distances, score sets and extra sections (names and counts),
        the positions no distance uses, distances naming a missing position and
        score sets naming a missing distance. JSON-serialisable.
    """
    model = FpsModel()
    model.payload = dict(payload or {})
    position_names = set(model.positions)
    used: set[str] = set()
    dangling = []
    for distance_name, distance in model.distances.items():
        if not isinstance(distance, Mapping):
            dangling.append({"distance": distance_name,
                             "missing_positions": ["<invalid-distance-payload>"]})
            continue
        missing = []
        for field in ("position1_name", "position2_name"):
            name = distance.get(field)
            if not name:
                missing.append(field)
            elif name in position_names:
                used.add(str(name))
            else:
                missing.append(str(name))
        if missing:
            dangling.append({"distance": distance_name, "missing_positions": missing})
    missing_in_sets = []
    for set_name, group in model.score_sets.items():
        if not isinstance(group, Mapping):
            missing_in_sets.append({"score_set": set_name,
                                    "missing_distances": ["<invalid-score-set-payload>"]})
            continue
        missing = [str(d) for d in group.get("distances", []) if d not in model.distances]
        if missing:
            missing_in_sets.append({"score_set": set_name, "missing_distances": missing})
    return {
        "format_version": model.format_version,
        "n_positions": len(model.positions),
        "n_distances": len(model.distances),
        "n_score_sets": len(model.score_sets),
        "n_extra_sections": len(model.extra_sections),
        "position_names": sorted(model.positions),
        "distance_names": sorted(model.distances),
        "score_set_names": sorted(model.score_sets),
        "extra_section_names": sorted(model.extra_sections),
        "used_positions": sorted(used),
        "unused_positions": sorted(position_names - used),
        "dangling_distances": dangling,
        "missing_score_set_distances": missing_in_sets,
    }


def validate_payload(payload: Any) -> dict[str, Any]:
    """Check an fps.json payload's structure and references.

    Errors: a section of the wrong type, a distance naming a missing position,
    a score set naming a missing distance. Warnings: positions no distance
    uses. Field-level checking against the schema is :meth:`FpsModel.validate`.

    Parameters
    ----------
    payload : Any
        The document to check.

    Returns
    -------
    dict
        ``valid``, ``errors``, ``warnings`` and the ``summary``.
    """
    if not isinstance(payload, Mapping):
        return {"valid": False, "errors": ["payload must be a JSON object"],
                "warnings": [], "summary": summarize_payload({})}
    errors: list[str] = []
    warnings: list[str] = []
    positions = payload.get("Positions", {})
    distances = payload.get("Distances", {})
    score_sets = payload.get("χ²", {})
    if not isinstance(positions, Mapping):
        errors.append("Positions must be an object")
        positions = {}
    if not isinstance(distances, Mapping):
        errors.append("Distances must be an object")
        distances = {}
    if score_sets and not isinstance(score_sets, Mapping):
        errors.append("χ² must be an object when present")
        score_sets = {}
    normalized = dict(payload)
    normalized["Positions"] = dict(positions)
    normalized["Distances"] = dict(distances)
    if score_sets:
        normalized["χ²"] = dict(score_sets)
    summary = summarize_payload(normalized)
    for item in summary["dangling_distances"]:
        errors.append(f"Distance '{item['distance']}' references missing position(s): "
                      + ", ".join(item["missing_positions"]))
    for item in summary["missing_score_set_distances"]:
        errors.append(f"Score set '{item['score_set']}' references missing distance(s): "
                      + ", ".join(item["missing_distances"]))
    if summary["unused_positions"]:
        warnings.append("Unused position(s): " + ", ".join(summary["unused_positions"]))
    return {"valid": not errors, "errors": errors, "warnings": warnings, "summary": summary}
