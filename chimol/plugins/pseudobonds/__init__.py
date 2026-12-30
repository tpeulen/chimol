"""Pseudobonds: crosslinks, FRET pairs and restraints as dashed bonds.

A **pseudobond group** is an object of its own -- a row in the object list
that hides, shows and deletes like any other -- whose ``state.pseudobonds``
holds atom references into the structures (see ``geometry/pseudobonds.py``).
The scene builder draws each group as dashed cylinders, re-measured from the
current frame, with the length written at each bond's middle; this plugin
owns everything else:

``pbond_load <file>[, name=][, radius=][, dashes=][, color=]``
    a pair list or a crosslink table (``files.py`` describes both)
``pbond <sele1>, <sele2>[, name=][, color=][, radius=]``
    one bond, added to a group (``pbonds`` by default)
``pbond_color <color>[, <group>]`` / ``pbond_color satisfied, <A>[, <group>]``
    one colour, or green within ``A`` angstroms and red beyond -- judged on
    every frame
``pbond_style [<group>], radius=, dashes=, labels=on|off``
``pbond_list [<group>]``
    each bond's length on the current frame (and whether it is satisfied)
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from chimol.i18n import mark, tr

from ..api import PluginAPI
from ...commands.registry import CommandGroup, command
from ...core.colors import as_rgba
from ...geometry.pseudobonds import (
    DEFAULT_DASHES, DEFAULT_RADIUS, DEFAULT_RGBA, SATISFIED_RGBA, VIOLATED_RGBA,
)
from .files import PairRecord, spec_to_selection, read_pseudobond_file

logger = logging.getLogger(__name__)

__all__ = ["PseudobondCommands", "plugin"]


def _colour(text: str):
    """RGBA from a colour name or ``r,g,b[,a]`` (0-1, or 0-255); ``None`` if empty."""
    text = (text or "").strip()
    if not text:
        return None
    if "," in text:
        try:
            values = [float(v) for v in text.split(",") if v.strip()]
        except ValueError:
            values = []
        if len(values) in (3, 4):
            if max(values[:3]) > 1.0:
                values = [v / 255.0 for v in values[:3]] + values[3:]
            return tuple(values + [1.0] * (4 - len(values)))
    rgba = as_rgba(text)
    if rgba is None:
        raise ValueError(tr("unknown colour {color!r}").format(color=text))
    return tuple(float(v) for v in rgba)


def _flag(text: str) -> bool:
    return str(text).strip().lower() in ("1", "on", "true", "yes")


class PseudobondCommands(CommandGroup):
    """The pseudobond commands; see the module docstring."""

    # -- the groups ------------------------------------------------------- #
    def _pbond_groups(self, viewer, name: str = ""):
        """``[(entry, group)]`` -- every pseudobond group, or the one named."""
        out = []
        for entry in list(viewer.objects.values()):
            group = getattr(entry.state, "pseudobonds", None)
            if group is None:
                continue
            if name and getattr(entry, "name", "") != name:
                continue
            out.append((entry, group))
        return out

    def _pbond_group(self, viewer, name: str, *, replace: bool = False) -> dict:
        """The group called ``name``, created (as an object) if missing."""
        for entry, group in self._pbond_groups(viewer, name):
            if replace:
                group = self._empty_group()
                entry.state.pseudobonds = group
            return group
        entry = viewer.create_object(name=name)
        entry.placeholder = False
        group = self._empty_group()
        entry.state.pseudobonds = group
        return group

    @staticmethod
    def _empty_group() -> dict:
        return {"bonds": [], "colors": np.zeros((0, 4)), "radii": np.zeros(0),
                "dashes": DEFAULT_DASHES, "labels": True, "color_mode": None,
                "notes": []}

    @staticmethod
    def _append(group: dict, bonds, colours, radii, notes=None) -> None:
        group["bonds"] = list(group["bonds"]) + [tuple(b) for b in bonds]
        group["colors"] = np.vstack([np.asarray(group["colors"], float).reshape(-1, 4),
                                     np.asarray(colours, float).reshape(-1, 4)])
        group["radii"] = np.concatenate([np.asarray(group["radii"], float).reshape(-1),
                                         np.asarray(radii, float).reshape(-1)])
        group["notes"] = list(group.get("notes") or []) + list(notes or [{}] * len(bonds))

    # -- resolving atoms -------------------------------------------------- #
    def _pbond_atom(self, viewer, expr: str):
        """``(object_id, atom_row)`` of one atom specification.

        A specification reaching several atoms (a residue) takes its CA, or
        its first atom; several objects, the first in panel order.
        """
        names = [str(o.get("name") or o.get("id")) for o in viewer.list_objects()]
        hits = self._resolve_selection_to_atom_masks(viewer, spec_to_selection(expr, names))
        for obj_id, _name, mask in hits:
            rows = np.flatnonzero(np.asarray(mask, dtype=bool))
            if rows.size == 0:
                continue
            if rows.size > 1:
                atoms = getattr(viewer.objects[obj_id].state, "atoms", None)
                try:
                    atom_names = np.char.strip(np.asarray(atoms["atom_name"][rows]).astype(str))
                    ca = rows[atom_names == "CA"]
                    if ca.size:
                        return obj_id, int(ca[0])
                except Exception:  # noqa: BLE001 - no atom table: the first row
                    pass
            return obj_id, int(rows[0])
        return None

    def _crosslink_atom(self, viewer, protein: str, residue: str):
        """The Calpha of ``residue`` in ``protein`` (a chain, else an object)."""
        for expr in (f"chain {protein} and resi {residue} and name CA",
                     f"{protein} and resi {residue} and name CA"):
            try:
                hit = self._pbond_atom(viewer, expr)
            except ValueError:
                continue
            if hit is not None:
                return hit
        return None

    def _resolve_records(self, viewer, records: list[PairRecord], default_rgba, default_radius):
        bonds, colours, radii, notes, missing = [], [], [], [], []
        for rec in records:
            try:
                if rec.residues is not None:
                    a = self._crosslink_atom(viewer, rec.a, rec.residues[0])
                    b = self._crosslink_atom(viewer, rec.b, rec.residues[1])
                else:
                    a = self._pbond_atom(viewer, rec.a)
                    b = self._pbond_atom(viewer, rec.b)
            except ValueError:
                a = b = None
            if a is None or b is None:
                missing.append(rec.line)
                continue
            bonds.append((a[0], a[1], b[0], b[1]))
            colours.append(_colour(rec.color) or default_rgba)
            radii.append(rec.radius if rec.radius is not None else default_radius)
            notes.append(dict(rec.notes))
        return bonds, colours, radii, notes, missing

    # -- commands --------------------------------------------------------- #
    @command("pbond_load", pymol=False)
    def pbond_load(self, filename: str = "", name: str = "", radius: str = "",
                   dashes: str = "", color: str = "") -> None:
        """Load pseudobonds from a pair list or a crosslink table: ``pbond_load xl.csv``.

        ``pbond_load <file>[, name=<group>][, radius=<A>][, dashes=<n>][, color=<c>]``

        A pair list has two atom specifications per line (``A/124/CA``, or
        ChimeraX's ``/A:124@CA``) and an optional colour; a crosslink table
        has columns ``prot1, res1, prot2, res2`` and is drawn Calpha to
        Calpha. The group is an object named after the file.
        """
        if not filename:
            self._emit_error(tr("Usage: pbond_load <file>"))
            return
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        path = Path(filename).expanduser()
        if not path.is_file():
            self._emit_error(tr("No such file: {filename}").format(filename=filename))
            return
        try:
            parsed = read_pseudobond_file(path)
            rgba = _colour(color) or DEFAULT_RGBA
            r = float(radius) if radius else DEFAULT_RADIUS
        except (OSError, ValueError) as exc:
            self._emit_error(tr("pbond_load: {exc}").format(exc=exc))
            return
        bonds, colours, radii, notes, missing = self._resolve_records(
            viewer, parsed.records, rgba, r)
        group = self._pbond_group(viewer, name or path.stem, replace=True)
        self._append(group, bonds, colours, radii, notes)
        if parsed.dashes is not None:
            group["dashes"] = parsed.dashes
        if dashes:
            group["dashes"] = int(float(dashes))
        viewer.update_view()
        self._emit_message(tr("{name}: {count} pseudobond(s) from {file}").format(
            name=name or path.stem, count=len(bonds), file=path.name))
        if missing:
            shown = ", ".join(str(n) for n in missing[:10])
            self._emit_error(tr("pbond_load: {count} line(s) matched no atom: {lines}").format(
                count=len(missing), lines=shown))

    @command("pbond", pymol=False)
    def pbond(self, sele1: str = "", sele2: str = "", name: str = "", color: str = "",
              radius: str = "") -> None:
        """Add one pseudobond: ``pbond A/10/CA, B/7/CA[, name=][, color=][, radius=]``."""
        if not sele1 or not sele2:
            self._emit_error(tr("Usage: pbond sele1, sele2"))
            return
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            rgba = _colour(color) or DEFAULT_RGBA
            r = float(radius) if radius else DEFAULT_RADIUS
        except ValueError as exc:
            self._emit_error(tr("pbond: {exc}").format(exc=exc))
            return
        bonds, colours, radii, notes, missing = self._resolve_records(
            viewer, [PairRecord(a=sele1, b=sele2)], rgba, r)
        if missing:
            self._emit_error(tr("pbond: a selection matched no atom"))
            return
        group = self._pbond_group(viewer, name or "pbonds")
        self._append(group, bonds, colours, radii, notes)
        viewer.update_view()

    @command("pbond_color", pymol=False)
    def pbond_color(self, *tokens: str) -> None:
        """Colour pseudobonds: ``pbond_color red`` or ``pbond_color satisfied, 30``.

        ``pbond_color <color>[, <group>]``  one colour for every bond
        ``pbond_color satisfied, <A>[, <group>]``  green where a bond is no
        longer than ``A`` angstroms, red where it is longer -- on every frame
        """
        args = [str(t).strip() for t in tokens if str(t).strip()]
        if not args:
            self._emit_error(tr("Usage: pbond_color <color>|satisfied, <distance>[, <group>]"))
            return
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        mode = args[0].lower()
        try:
            if mode == "satisfied":
                if len(args) < 2:
                    raise ValueError(tr("a distance threshold is needed"))
                threshold = float(args[1])
                name = args[2] if len(args) > 2 else ""
                spec = {"mode": "satisfied", "threshold": threshold,
                        "ok": SATISFIED_RGBA, "bad": VIOLATED_RGBA}
                rgba = None
            else:
                rgba = _colour(args[0])
                name = args[1] if len(args) > 1 else ""
                spec = None
        except ValueError as exc:
            self._emit_error(tr("pbond_color: {exc}").format(exc=exc))
            return
        groups = self._pbond_groups(viewer, name)
        if not groups:
            self._emit_error(tr("pbond_color: no pseudobonds"))
            return
        for _entry, group in groups:
            group["color_mode"] = spec
            if rgba is not None:
                group["colors"] = np.tile(np.asarray(rgba, float), (len(group["bonds"]), 1))
        viewer.update_view()

    @command("pbond_style", pymol=False)
    def pbond_style(self, name: str = "", radius: str = "", dashes: str = "",
                    labels: str = "") -> None:
        """Change how pseudobonds are drawn: ``pbond_style radius=0.4, dashes=0, labels=off``."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        groups = self._pbond_groups(viewer, name)
        if not groups:
            self._emit_error(tr("pbond_style: no pseudobonds"))
            return
        try:
            for _entry, group in groups:
                if radius:
                    group["radii"] = np.full(len(group["bonds"]), float(radius))
                if dashes:
                    group["dashes"] = int(float(dashes))
                if labels:
                    group["labels"] = _flag(labels)
        except ValueError as exc:
            self._emit_error(tr("pbond_style: {exc}").format(exc=exc))
            return
        viewer.update_view()

    @command("pbond_list", pymol=False)
    def pbond_list(self, name: str = "") -> None:
        """Report each pseudobond's length on the current frame."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        groups = self._pbond_groups(viewer, name)
        if not groups:
            self._emit_message(tr("no pseudobonds"))
            return
        for entry, group in groups:
            lengths = np.asarray(group.get("lengths", ()), dtype=float)
            mode = group.get("color_mode") or {}
            line = tr("{name}: {count} pseudobond(s)").format(
                name=entry.name, count=len(group["bonds"]))
            if lengths.size:
                line += tr(", {lo:.1f}-{hi:.1f} A").format(lo=lengths.min(), hi=lengths.max())
            if mode.get("mode") == "satisfied" and lengths.size:
                ok = int((lengths <= float(mode["threshold"])).sum())
                line += tr(", {ok} of {count} within {threshold:g} A").format(
                    ok=ok, count=lengths.size, threshold=float(mode["threshold"]))
            self._emit_message(line)


class _Plugin:
    name = "pseudobonds"

    def register(self, api: PluginAPI) -> None:
        api.add_group(PseudobondCommands)
        from ...ui.menus.bar import MenuEntry  # noqa: PLC0415

        # Tools > Pseudobonds: everything the commands do, findable.
        api.add_menu(mark("Tools"), [MenuEntry(
            mark("Pseudobonds"), None,
            mark("Crosslinks, FRET pairs and restraints as dashed bonds"),
            children=(
                MenuEntry(mark("Load pseudobonds\u2026"), "pbond_load {text}",
                          mark("A pair list or a crosslink table (prot1, res1, prot2, res2)"),
                          file_prompt=("open", mark("Load pseudobonds"),
                                       "Pseudobonds (*.pb *.csv *.txt)")),
                MenuEntry(mark("Add a pseudobond\u2026"), "pbond {text}",
                          mark("Between two atoms: sele1, sele2"),
                          prompt=(mark("Pseudobond"), mark("Two atoms, e.g. A/10/CA, A/80/CA:"))),
                MenuEntry(mark("Colour by satisfaction\u2026"), "pbond_color satisfied, {text}",
                          mark("Green within the distance, red beyond -- on every frame"),
                          prompt=(mark("Satisfied within"), mark("Distance in angstrom:"))),
                MenuEntry(mark("Lengths"), "pbond_list",
                          mark("Each group's lengths on the current frame")),
                MenuEntry(mark("Labels off"), "pbond_style labels=off"),
                MenuEntry(mark("Labels on"), "pbond_style labels=on"),
            ),
        )])
        # The A menu of a pseudobond group's row (any row: a structure's
        # answers "no pseudobonds").
        api.add_menu("object:Action", [MenuEntry(
            mark("pseudobonds"), None, "",
            children=(
                MenuEntry(mark("lengths"), "pbond_list {sele}"),
                MenuEntry(mark("colour by satisfaction"),
                          "pbond_color satisfied, {text}, {sele}",
                          prompt=(mark("Satisfied within"), mark("Distance in angstrom:"))),
                MenuEntry(mark("labels on"), "pbond_style {sele}, labels=on"),
                MenuEntry(mark("labels off"), "pbond_style {sele}, labels=off"),
                MenuEntry(mark("dashed"), "pbond_style {sele}, dashes=9"),
                MenuEntry(mark("solid"), "pbond_style {sele}, dashes=0"),
            ),
        )])


plugin = _Plugin()
