from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from chimol.i18n import tr

from ...analysis.labels import (
    ATOM_PROPERTIES,
    DERIVED_PROPERTIES,
    atom_namespace,
    evaluate_labels,
)
from ...io.atoms import ATOM_DTYPE
from ..base import BaseCmd, _residue_keys, secondary_structure_by_residue
from ..registry import command

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


#: A pseudoatom is an atom row like any other. This used to be a *transcription*
#: of the reader dtype -- one of three in chimol, none of them agreeing -- which
#: is exactly how a pseudoatom ends up incompatible with everything that reads
#: atoms. Imported now, so it cannot drift.
PSEUDOATOM_DTYPE = ATOM_DTYPE


def _fmt(pos) -> str:
    """Format a position for a message."""
    return "(" + ", ".join(f"{float(v):.3f}" for v in pos) + ")"


def _pseudoatom_array(
    dtype: np.dtype,
    pos,
    bfactor: float,
    occupancy: float,
    res_id: int,
) -> np.ndarray:
    """Build a one-atom array in ``dtype``, filling only fields it has.

    Taking the dtype from the object being appended to, rather than assuming one,
    is what lets a pseudoatom join a structure read by any reader.
    """
    atom = np.zeros(1, dtype=dtype)
    values = {
        "xyz": np.asarray(pos, dtype=float),
        "atom_name": "PS1",
        "res_name": "PSD",
        "res_id": int(res_id),
        "chain": "P",
        "element": "P",
        "bfactor": float(bfactor),
        "occupancy": float(occupancy),
        "radius": 1.0,
        "mass": 0.0,
        "charge": 0.0,
    }
    for field_name, value in values.items():
        if field_name in (dtype.names or ()):
            atom[field_name][0] = value
    return atom


def _coerce_field(dtype: np.dtype, value: object):
    """Cast a value assigned in an expression to the atom field's own type.

    A structured array silently truncates or raises depending on the field, so the
    cast is done here where a bad assignment can be reported against the property
    the user actually named.
    """
    if dtype.kind in ("U", "S"):
        text = str(value)
        return text.encode() if dtype.kind == "S" else text
    if dtype.kind in ("i", "u"):
        return int(round(float(value)))
    return value






#: chimol's per-residue codes as PyMOL's ``ss`` property spells them (H, S, L);
#: a residue with no assignment (a ligand, a water) reads as ``""``, as in PyMOL.
_SS_TO_PYMOL = {"H": "H", "G": "H", "I": "H", "E": "S", "B": "S", "S": "S"}
#: and back, for ``alter ..., ss='H'``
_SS_FROM_PYMOL = {"H": "H", "G": "H", "I": "H", "S": "E", "E": "E", "B": "E"}


def _atom_ss_letters(state, atoms) -> np.ndarray | None:
    """PyMOL's ``ss`` letter per atom of *state*, or ``None`` with no residue table."""
    keys = _residue_keys(state)
    if keys is None or not {"chain", "res_id"} <= set(atoms.dtype.names or ()):
        return None
    by_key = secondary_structure_by_residue(state) or {}
    known = set(keys)
    chains = np.char.strip(atoms["chain"].astype(str))
    res_ids = np.asarray(atoms["res_id"]).astype(int)
    out = []
    for c, r in zip(chains, res_ids):
        key = (str(c), int(r))
        if key not in known:
            out.append("")
            continue
        code = str(by_key.get(key, "")).strip().upper()[:1]
        out.append(_SS_TO_PYMOL.get(code, "L") if by_key else "")
    return np.asarray(out, dtype="U1")


class EditingMixin(BaseCmd):
    """Commands that change what a structure *is*, rather than how it looks."""

    #: Namespace persisting across commands, so results can be accumulated the way
    #: PyMOL's ``pymol.stored`` is used: ``iterate name CA, stored.setdefault(...)``.
    #: Without somewhere to put them, ``iterate`` can only print.
    @property
    def _stored(self) -> dict:
        store = getattr(self, "_stored_namespace", None)
        if store is None:
            store = {}
            self._stored_namespace = store
        return store

    @command("pseudoatom", pymol=False)
    def pseudoatom(
        self,
        name: str = "",
        selection: str = "none",
        label: str = "",
        pos: str = "",
        b: float = 0.0,
        q: float = 1.0,
        color: str = "",
        state: int = 0,
        mode: str = "",
        quiet: bool = True,
    ) -> None:
        """Create/append a pseudoatom (PyMOL ``pseudoatom name[, selection, ...]``)."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        if not name:
             self._emit_error(tr("pseudoatom name is required"))
             return

        pos_val = pos
        b_factor = float(b) if b is not None else 0.0
        occupancy = float(q) if q is not None else 1.0

        pos: list[float] | None = None
        if isinstance(pos_val, str):
             if pos_val.startswith("[") and pos_val.endswith("]"):
                  try:
                       pos = [float(x) for x in pos_val[1:-1].replace(",", " ").split()]
                  except Exception:
                       pos = None
        elif isinstance(pos_val, (list, tuple)) and len(pos_val) == 3:
             pos = [float(x) for x in pos_val]

        # If selection center logic
        if not pos and selection.lower() != "none" and selection:
             try:
                  obj_id, _, mask = self._resolve_selection_to_atom_mask(viewer, selection)
                  entry = viewer.objects.get(obj_id)
                  if entry and entry.state.atoms is not None:
                       coords = entry.state.all_atom_coords[mask]
                       if coords.size > 0:
                            pos = np.mean(coords, axis=0).tolist()
             except Exception:
                  pass

        # One atom array shape, matching what every reader produces. This used to
        # build its own dtype naming `chain_id`, `b_factor` and `occupancy` -- none
        # of which are fields -- so the resulting object was incompatible with
        # everything downstream and the command crashed before it finished.
        if not pos:
            pos = [0.0, 0.0, 0.0]

        obj_info = self._find_object_by_name(viewer, name)
        if obj_info is None:
            atoms = _pseudoatom_array(PSEUDOATOM_DTYPE, pos, b_factor, occupancy, 1)

            class _Pseudo:
                """The shape :meth:`set_structure` reads."""

            structure = _Pseudo()
            structure.atoms = atoms
            structure.xyz = np.asarray(atoms["xyz"], dtype=float)
            structure.n_atoms = 1

            entry = viewer.create_object(name=name)
            viewer.set_active_object(entry.object_id)
            viewer.set_structure(structure)
            if window is not None and hasattr(window, "refresh_objects"):
                window.refresh_objects()
            self._emit_message(tr("pseudoatom: created {name} at {fmt}").format(name=name, fmt=_fmt(pos)))
            return

        object_id = str(obj_info["id"])
        entry = viewer.objects.get(object_id)
        existing = getattr(getattr(entry, "state", None), "atoms", None)
        if existing is None:
            self._emit_error(tr("pseudoatom: {name} carries no atoms to append to").format(name=name))
            return

        next_res = int(np.max(existing["res_id"])) + 1 if len(existing) else 1
        addition = _pseudoatom_array(
            existing.dtype, pos, b_factor, occupancy, next_res
        )
        entry.state.atoms = np.concatenate([existing, addition])
        self._rebuild_after_coordinate_change(viewer, object_id)
        if window is not None and hasattr(window, "refresh_objects"):
            window.refresh_objects()
        self._emit_message(
            tr("pseudoatom: appended to {name} at {fmt}").format(name=name, fmt=_fmt(pos))
        )
        return



    @command("label", mode="raw1")
    def label(self, selection: str = "", expression: str = "") -> None:
        """Label atoms with a Python expression (PyMOL ``label sel, expr``).

        The second argument is an **expression**, not a template: it is evaluated
        once per atom with that atom's properties in scope, so
        ``label name CA, "%s-%s" % (resn, resi)`` works exactly as it does in
        PyMOL. An empty expression clears, matching ``cmd.label(sel, "")``.

        Available names are PyMOL's: ``name``, ``resn``, ``resi``, ``chain``,
        ``segi``, ``elem``, ``b``, ``q``, ``vdw``, ``index``, ``oneletter`` and
        ``x``/``y``/``z``.
        """
        if not selection:
            self._emit_error(tr('Usage: label <selection>, <expression>'))
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        try:
            hits = self._resolve_selection_to_atom_masks(viewer, selection)
        except Exception as exc:
            self._emit_error(tr("label: {exc}").format(exc=exc))
            return

        expr = (expression or "").strip().strip('"').strip("'") \
            if (expression or "").strip() in ('""', "''") else (expression or "")

        if not expr.strip():
            for obj_id, _name, _mask in hits:
                viewer.clear_labels(object_id=obj_id)
            self._emit_message(tr("Cleared labels"))
            return

        labelled = 0
        total = 0
        no_atoms = False
        # One redraw for the whole command, not one per object: both
        # `set_labels` and `set_labels_visible` end in `update_view()`, so
        # labelling a selection that spans K objects paid for 2K whole
        # passes over the scene and showed 2K-1 of them to nobody.
        with viewer.suspend_updates():
            for obj_id, _name, atom_mask in hits:
                entry = viewer.objects.get(obj_id)
                state = getattr(entry, "state", None) if entry is not None else None
                atoms = getattr(state, "atoms", None)
                coords = getattr(state, "all_atom_coords", None)
                if atoms is None:
                    no_atoms = True
                    continue
                try:
                    indices, texts = evaluate_labels(atoms, coords, expr, atom_mask)
                except SyntaxError as exc:
                    self._emit_error(tr("label: could not parse {expr!r}: {exc}").format(expr=expr, exc=exc))
                    return
                if not len(indices):
                    continue
                total = viewer.set_labels(indices, texts, object_id=obj_id)
                labelled += len(indices)

            if not labelled:
                if no_atoms:
                    self._emit_error(tr("label: the object has no atoms"))
                else:
                    self._emit_error(
                        tr("label: '{expr}' produced no labels (the expression may not apply to these atoms)").format(expr=expr)
                    )
                return

            # PyMOL's `label` turns the label representation on as part of labelling:
            # `ExecutiveLabel` follows the text with `OMOP_VISI(cRepLabelBit,
            # cVis_SHOW)` (layer3/Executive.cpp). Without that step the text was
            # stored and nothing appeared, and the fix was a `show labels` the user
            # had to know to type -- so `label` reported success over a blank view.
            #
            # On the objects that were labelled, and no others: `show_labels` is
            # per-object state, so calling this outside an activation turned the
            # labels on for whatever object happened to be active -- not the one
            # named -- and dirtied it into the bargain.
            for obj_id, _name, _atom_mask in hits:
                try:
                    with viewer.activate_object(obj_id):
                        viewer.set_labels_visible(True)
                except Exception as exc:  # a viewer without the representation
                    logger.debug("label: could not show the labels: %s", exc)
        self._emit_message(tr("Labelled {labelled} atoms ({total} in total)").format(labelled=labelled, total=total))

    @command("iterate", mode="raw1")
    def iterate(self, selection: str = "", expression: str = "") -> None:
        """Run a read-only Python statement per selected atom (PyMOL ``iterate``).

        The atom's properties are in scope under PyMOL's names -- ``name``,
        ``resn``, ``resi``, ``chain``, ``segi``, ``elem``, ``b``, ``q``, ``vdw``,
        ``index``, ``oneletter`` -- so published snippets work unchanged.
        Coordinates are **not** in scope; that is ``iterate_state``, as in PyMOL.

        A persistent ``stored`` namespace is available for accumulating results,
        which is what makes the command useful for pulling data out::

            iterate name CA, stored.setdefault('b', []).append(b)
        """
        self._alter_or_iterate(selection, expression, write=False, coordinates=False)

    @command("alter", mode="raw1")
    def alter(self, selection: str = "", expression: str = "") -> None:
        """Change atom properties per selected atom (PyMOL ``alter``).

        Assigning to a property name writes it back: ``alter chain E, b=42``.
        Coordinates cannot be changed here -- PyMOL keeps that in ``alter_state``,
        because moving atoms invalidates geometry that properties do not.
        """
        self._alter_or_iterate(selection, expression, write=True, coordinates=False)

    @command("iterate_state", mode="raw2")
    def iterate_state(
        self, state: str = "", selection: str = "", expression: str = ""
    ) -> None:
        """Run a read-only statement per atom, with coordinates in scope.

        ``iterate_state 1, name CA, stored.setdefault('xs', []).append(x)``.
        chimol holds one coordinate set per object, so the state argument is
        accepted for compatibility and only ``1`` (or ``0``, meaning "all") is
        meaningful.
        """
        if not self._check_state(state, "iterate_state"):
            return
        self._alter_or_iterate(selection, expression, write=False, coordinates=True)

    @command("alter_state", mode="raw2")
    def alter_state(
        self, state: str = "", selection: str = "", expression: str = ""
    ) -> None:
        """Change atom coordinates per selected atom (PyMOL ``alter_state``).

        ``alter_state 1, all, x = x + 10`` moves the selection ten Angstrom.
        Coordinates are in Angstrom in the structure's own frame; the render-space
        arrays are rebuilt afterwards, which is the step that makes this differ
        from ``alter``.
        """
        if not self._check_state(state, "alter_state"):
            return
        self._alter_or_iterate(selection, expression, write=True, coordinates=True)

    def _check_state(self, state: str, label: str) -> bool:
        """Accept PyMOL's state argument, which chimol has only one of."""
        text = str(state).strip()
        if not text:
            self._emit_error(tr("Usage: {label} state, selection, expression").format(label=label))
            return False
        try:
            index = int(float(text))
        except ValueError:
            self._emit_error(tr("{label}: state must be a number, got {state!r}").format(label=label, state=state))
            return False
        if index not in (0, 1, -1):
            self._emit_error(
                tr("{label}: this object has one coordinate set, so state {index} does not exist").format(label=label, index=index)
            )
            return False
        return True

    def _alter_or_iterate(
        self,
        sele_expr: str,
        python_expr: str,
        *,
        write: bool,
        coordinates: bool,
    ) -> None:
        """Run a Python statement once per selected atom.

        The four commands are one routine over two flags: ``write`` distinguishes
        ``alter`` from ``iterate``, ``coordinates`` distinguishes the ``_state``
        pair from the plain one. That split is PyMOL's, and it is not cosmetic --
        changing coordinates invalidates every array derived from them, and
        changing a b-factor does not.

        Parameters
        ----------
        sele_expr : str
            Selection expression.
        python_expr : str
            Python statement evaluated per atom.
        write : bool
            Persist assignments back to the atom array.
        coordinates : bool
            Put ``x``/``y``/``z`` in scope, and persist them when ``write``.
        """
        label = ("alter" if write else "iterate") + ("_state" if coordinates else "")
        if not sele_expr or not python_expr:
            self._emit_error(tr("Usage: {label} selection, expression").format(label=label))
            return

        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        try:
            hits = self._resolve_selection_to_atom_masks(viewer, sele_expr)
        except Exception as exc:
            self._emit_error(f"{label}: {exc}")
            return

        try:
            code = compile(python_expr, "<chimol>", "exec")
        except SyntaxError as exc:
            self._emit_error(tr("{label}: could not parse {python_expr!r}: {exc}").format(label=label, python_expr=python_expr, exc=exc))
            return

        globals_ = {"stored": self._stored, "np": np}
        changed_fields: set[str] = set()
        ignored: set[str] = set()
        count = 0
        moved_any = False
        no_atoms: str | None = None

        # Every object the selection reached, in turn -- `alter all, b=0` means
        # all of them, and `iterate <group>, ...` is the ordinary way to pull
        # data out of several molecules at once. The `stored` namespace is shared
        # across them, which is what makes that accumulation work.
        for obj_id, obj_name, atom_mask in hits:
            entry = viewer.objects.get(obj_id)
            atoms = getattr(getattr(entry, "state", None), "atoms", None)
            if atoms is None:
                no_atoms = obj_name
                continue

            indices = np.nonzero(np.asarray(atom_mask, dtype=bool))[0]
            if indices.size == 0:
                continue

            # Only fields this structure actually carries, so an assignment to
            # one it lacks is reported rather than silently dropped. Recomputed
            # per object: two structures need not carry the same fields.
            fields = set(atoms.dtype.names or ())
            writable = {
                name: field
                for name, field in ATOM_PROPERTIES.items()
                if field in fields
            }
            xyz = np.asarray(atoms["xyz"], dtype=float) if "xyz" in fields else None
            moved = False
            # `ss` is per residue, not a field of the atom table: read it out
            # through the residue identity, and collect what `alter` assigns.
            state = getattr(entry, "state", None)
            ss_letters = _atom_ss_letters(state, atoms)
            ss_writes: dict[tuple[str, int], str] = {}

            try:
                for index in indices:
                    namespace = atom_namespace(
                        atoms, int(index), xyz if coordinates else None
                    )
                    namespace["ss"] = (
                        str(ss_letters[index]) if ss_letters is not None else ""
                    )
                    before = dict(namespace)

                    exec(code, globals_, namespace)  # noqa: S102 -- PyMOL's API is Python
                    count += 1

                    if not write:
                        continue

                    for name, value in namespace.items():
                        if name not in before or value == before[name]:
                            continue
                        if coordinates and name in ("x", "y", "z"):
                            xyz[index, "xyz".index(name)] = float(value)
                            moved = True
                            continue
                        if name == "ss" and ss_letters is not None:
                            letter = str(value).strip().upper()[:1]
                            key = (
                                str(atoms["chain"][index]).strip(),
                                int(atoms["res_id"][index]),
                            )
                            ss_writes[key] = _SS_FROM_PYMOL.get(letter, "C")
                            continue
                        field = writable.get(name)
                        if field is None:
                            # Either a derived name, or one this structure lacks.
                            if name in DERIVED_PROPERTIES or name in ATOM_PROPERTIES:
                                ignored.add(name)
                            continue
                        atoms[field][index] = _coerce_field(atoms.dtype[field], value)
                        changed_fields.add(field)
            except NameError as exc:
                # The commonest mistake is reaching for a coordinate from
                # `alter`, where PyMOL does not put one in scope. Say which
                # command does.
                if not coordinates and any(
                    f"'{axis}'" in str(exc) for axis in ("x", "y", "z")
                ):
                    self._emit_error(
                        tr("{label}: coordinates are not in scope here -- use {value}, as in PyMOL").format(label=label, value='alter_state' if write else 'iterate_state')
                    )
                else:
                    self._emit_error(f"{label}: {exc}")
                return
            except Exception as exc:
                self._emit_error(
                    tr("{label}: {error_type} at atom {count}: {exc}").format(label=label, error_type=type(exc).__name__, count=count, exc=exc)
                )
                return

            if ss_writes:
                keys = _residue_keys(state) or []
                old = getattr(state, "secondary_structure", None)
                codes = (
                    np.asarray(old, dtype="U1").copy()
                    if old is not None and len(old) == len(keys)
                    else np.full(len(keys), "C", dtype="U1")
                )
                for slot, key in enumerate(keys):
                    if key in ss_writes:
                        codes[slot] = ss_writes[key]
                state.secondary_structure = codes
                changed_fields.add("ss")

            if write and moved:
                atoms["xyz"] = xyz
                self._rebuild_after_coordinate_change(viewer, obj_id)
                moved_any = True

        if not count:
            if no_atoms is not None:
                self._emit_error(tr("{label}: object {no_atoms} has no atoms").format(label=label, no_atoms=no_atoms))
            else:
                self._emit_error(tr("{label}: '{sele_expr}' matched no atoms").format(label=label, sele_expr=sele_expr))
            return

        if write and changed_fields and not moved_any:
            # Properties only: the geometry is untouched, so nothing derived from
            # coordinates may be recomputed. Assigning raw Angstrom into the
            # render-space array here shrank the molecule tenfold and moved it off
            # centre on every `alter`, however innocent.
            viewer.update_view()

        if ignored:
            self._emit_error(
                tr("{label}: cannot write {join} -- ").format(label=label, join=', '.join(sorted(ignored)))
                + (
                    tr("coordinates need alter_state")
                    if ignored & {"x", "y", "z"}
                    else tr("this structure has no such field")
                )
            )

        if not write:
            self._emit_message(tr("Iterated over {count} atoms").format(count=count))
        else:
            parts = sorted(changed_fields) + (["coordinates"] if moved_any else [])
            detail = f" ({', '.join(parts)})" if parts else tr(" (nothing changed)")
            self._emit_message(tr("Altered {count} atoms{detail}").format(count=count, detail=detail))


    @command("sort")
    def sort(self, object: str = "") -> None:
        """Reorder atoms canonically (PyMOL ``sort [object]``).

        Mainly needed after ``alter`` has changed the names the order depends on.
        With no argument every object is sorted.

        Parameters
        ----------
        object : str, optional
            Object to sort; all of them when omitted.

        Notes
        -----
        PyMOL's order puts the side chain **before** the carbonyl: ``N, CA, CB,
        CG, ..., C, O, OXT``, because a one-character ``C`` and ``O`` score 997
        and 998 in its priority table. That is not the order a PDB file is
        written in, so sorting a freshly loaded structure does change it.
        """
        from ...analysis.atom_order import permute_atom_state, sort_order

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        wanted = str(object).strip()
        targets = []
        if wanted:
            info = self._find_object_by_name(viewer, wanted)
            if info is None:
                self._emit_error(tr("sort: no such object: {wanted}").format(wanted=wanted))
                return
            targets.append(str(info.get("id")))
        else:
            targets = [
                str(o.get("id")) for o in viewer.list_objects()
            ]

        total_moved = 0
        for object_id in targets:
            entry = viewer.objects.get(object_id)
            state = getattr(entry, "state", None)
            atoms = getattr(state, "atoms", None)
            if atoms is None or len(atoms) == 0:
                continue
            order = sort_order(atoms)
            if np.array_equal(order, np.arange(len(atoms))):
                continue
            permute_atom_state(state, order)
            total_moved += int((order != np.arange(len(atoms))).sum())
            self._rebuild_after_coordinate_change(viewer, object_id)

        if window is not None and hasattr(window, "refresh_objects"):
            window.refresh_objects()
        if total_moved:
            self._emit_message(tr("sort: {total_moved} atoms moved").format(total_moved=total_moved))
        else:
            self._emit_message(tr("sort: already in order"))

    @command("mask")
    def mask(self, selection: str = "all") -> None:
        """Make atoms unpickable (PyMOL ``mask``).

        Useful when one molecule sits in front of another and you want to stop
        clicking through to the one behind.

        Parameters
        ----------
        selection : str, optional
            Atoms to mask; everything by default.
        """
        self._set_masking(str(selection), masked=True)

    @command("unmask")
    def unmask(self, selection: str = "all") -> None:
        """Make atoms pickable again (PyMOL ``unmask``).

        Parameters
        ----------
        selection : str, optional
            Atoms to unmask; everything by default.
        """
        self._set_masking(str(selection), masked=False)

    def _set_masking(self, selection: str, *, masked: bool) -> None:
        verb = "mask" if masked else "unmask"
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            hits = self._resolve_selection_to_atom_masks(viewer, selection or "all")
        except Exception as exc:
            self._emit_error(f"{verb}: {exc}")
            return

        # Every object, because the whole point of masking is that one molecule
        # sits in front of another: `mask` with its default `all` reaching only
        # the active one leaves exactly the molecule you were clicking through.
        touched = 0
        total = 0
        no_atoms: str | None = None
        for obj_id, obj_name, sel_mask in hits:
            entry = viewer.objects.get(obj_id)
            atoms = getattr(getattr(entry, "state", None), "atoms", None)
            if atoms is None:
                no_atoms = obj_name
                continue

            sel_mask = np.asarray(sel_mask, dtype=bool)
            current = entry.state.masked_mask
            if current is None or np.asarray(current).shape[0] != len(atoms):
                current = np.zeros(len(atoms), dtype=bool)
            else:
                current = np.asarray(current, dtype=bool).copy()
            current[sel_mask] = masked
            entry.state.masked_mask = current
            touched += int(sel_mask.sum())
            total += int(current.sum())

        if not hits or (touched == 0 and no_atoms is not None):
            self._emit_error(tr("{verb}: {value} carries no atoms").format(verb=verb, value=no_atoms or selection))
            return
        self._emit_message(
            tr("{verb}: {touched} atoms; {total} now unpickable").format(verb=verb, touched=touched, total=total)
        )

    @command("protect")
    def protect(self, selection: str = "all") -> None:
        """Hold atoms still during transforms (PyMOL ``protect``).

        ``protect`` then ``translate`` moves everything *except* the protected
        atoms, which is how part of a structure is moved while the rest stays.

        Parameters
        ----------
        selection : str, optional
            Atoms to hold; everything by default.
        """
        self._set_protection(str(selection), protected=True)

    @command("deprotect")
    def deprotect(self, selection: str = "all") -> None:
        """Release atoms held by ``protect`` (PyMOL ``deprotect``).

        Parameters
        ----------
        selection : str, optional
            Atoms to release; everything by default.
        """
        self._set_protection(str(selection), protected=False)

    def _set_protection(self, selection: str, *, protected: bool) -> None:
        verb = "protect" if protected else "deprotect"
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            hits = self._resolve_selection_to_atom_masks(viewer, selection or "all")
        except Exception as exc:
            self._emit_error(f"{verb}: {exc}")
            return

        # As with masking: the default is `all`, and `all` is every object.
        touched = 0
        total = 0
        no_atoms: str | None = None
        for obj_id, obj_name, mask in hits:
            entry = viewer.objects.get(obj_id)
            atoms = getattr(getattr(entry, "state", None), "atoms", None)
            if atoms is None:
                no_atoms = obj_name
                continue

            mask = np.asarray(mask, dtype=bool)
            current = entry.state.protected_mask
            if current is None or np.asarray(current).shape[0] != len(atoms):
                current = np.zeros(len(atoms), dtype=bool)
            else:
                current = np.asarray(current, dtype=bool).copy()
            current[mask] = protected
            entry.state.protected_mask = current
            touched += int(mask.sum())
            total += int(current.sum())

        if not hits or (touched == 0 and no_atoms is not None):
            self._emit_error(tr("{verb}: {value} carries no atoms").format(verb=verb, value=no_atoms or selection))
            return
        self._emit_message(tr("{verb}: {touched} atoms; {total} now protected").format(verb=verb, touched=touched, total=total))

    @command("smooth")
    def smooth(
        self,
        selection: str = "all",
        passes: str = "1",
        window: str = "5",
        first: str = "1",
        last: str = "0",
        ends: str = "0",
        cutoff: str = "-1",
    ) -> None:
        """Window-average the coordinate states (PyMOL ``smooth``).

        Suppresses high-frequency vibration in a trajectory so a movie shows the
        motion rather than the noise.

        Parameters
        ----------
        selection : str, optional
            Atoms to smooth; the rest keep their coordinates.
        passes : str, optional
            How many times to apply the average. Each pass reads the previous
            pass's output, so two passes differ from one wider window.
        window : str, optional
            Total window width, at least 2.
        first, last : str, optional
            State range, **1-based** as PyMOL's are; ``last=0`` means the end.
        ends : str, optional
            ``0`` leaves one state at each end alone, ``1`` smooths to the ends,
            ``2`` leaves a half-window, ``3`` wraps the trajectory.
        cutoff : str, optional
            Maximum distance an atom may move between states before the window
            stops extending; negative disables it.
        """
        from ...analysis.smoothing import smooth_frames

        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            n_passes = int(str(passes).strip() or 1)
            n_window = int(str(window).strip() or 5)
            n_first = int(str(first).strip() or 1)
            n_last = int(str(last).strip() or 0)
            n_ends = int(str(ends).strip() or 0)
            n_cutoff = float(str(cutoff).strip() or -1)
        except ValueError as exc:
            self._emit_error(tr("smooth: {exc}").format(exc=exc))
            return

        try:
            obj_id, obj_name, mask = self._resolve_selection_to_atom_mask(
                viewer, selection or "all"
            )
        except Exception as exc:
            self._emit_error(tr("smooth: {exc}").format(exc=exc))
            return

        entry = viewer.objects.get(obj_id)
        frames = getattr(getattr(entry, "state", None), "frames_raw", None)
        if frames is None:
            frames = getattr(getattr(entry, "state", None), "frames", None)
        if frames is None:
            self._emit_error(
                tr("smooth: {obj_name} has a single state; smoothing averages over a trajectory").format(obj_name=obj_name)
            )
            return

        # PyMOL's first/last are 1-based and 0 means "the end"; the analysis
        # function works in 0-based indices like every other array here.
        zero_first = max(0, n_first - 1)
        zero_last = None if n_last <= 0 else n_last - 1
        try:
            smoothed = smooth_frames(
                np.asarray(frames, dtype=float),
                passes=n_passes,
                window=n_window,
                first=zero_first,
                last=zero_last,
                ends=n_ends,
                cutoff=n_cutoff,
                mask=np.asarray(mask, dtype=bool),
            )
        except ValueError as exc:
            self._emit_error(tr("smooth: {exc}").format(exc=exc))
            return

        try:
            viewer.set_frames(smoothed, object_id=obj_id)
        except Exception as exc:
            self._emit_error(tr("smooth: could not store the result: {exc}").format(exc=exc))
            return
        self._emit_message(
            tr("smooth: {shape} states, window {n_window}, {n_passes} pass{value} on {obj_name}").format(shape=smoothed.shape[0], n_window=n_window, n_passes=n_passes, value='es' if n_passes != 1 else '', obj_name=obj_name)
        )

    @command("h_add")
    def h_add(self, selection: str = "all") -> None:
        """Add missing hydrogens (PyMOL ``h_add [selection]``).

        Parameters
        ----------
        selection : str, optional
            Atoms to hydrogenate; everything by default.

        Notes
        -----
        Hydrogen counts come from a **residue template**, not from counting free
        valences. PyMOL works from bond valences and warns in ``h_add``'s own
        help that PDB files do not carry them; measured on a fully hydrogenated
        protein, ``valence - heavy neighbours`` is wrong for 41.6% of atoms,
        because a double bond looks like a free valence when no orders are known.
        A residue without a template is **reported** rather than guessed at.

        Histidine is treated as ND1-protonated unless the file already carries a
        hydrogen on NE2. Without any hydrogens to go on, the tautomer cannot be
        determined from coordinates -- so it is stated rather than implied.
        """
        self._add_hydrogens(str(selection), reposition=False)

    @command("h_fill")
    def h_fill(self, selection: str = "all") -> None:
        """Replace the hydrogens on a selection (PyMOL ``h_fill``).

        Existing hydrogens are removed and put back at the template geometry,
        which is what makes it useful after moving a heavy atom: ``h_add`` leaves
        an already-hydrogenated atom alone, ``h_fill`` re-places it.

        Parameters
        ----------
        selection : str, optional
            Atoms whose hydrogens should be replaced.
        """
        self._add_hydrogens(str(selection), reposition=True)

    def _add_hydrogens(self, selection: str, *, reposition: bool) -> None:
        """Shared body of ``h_add`` and ``h_fill``."""
        from ...analysis.hydrogens import TAUTOMER_NOTES, plan_hydrogens

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        verb = "h_fill" if reposition else "h_add"

        try:
            obj_id, obj_name, mask = self._resolve_selection_to_atom_mask(
                viewer, selection or "all"
            )
        except Exception as exc:
            self._emit_error(f"{verb}: {exc}")
            return

        entry = viewer.objects.get(obj_id)
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        if atoms is None:
            self._emit_error(tr("{verb}: {obj_name} carries no atoms").format(verb=verb, obj_name=obj_name))
            return

        mask = np.asarray(mask, dtype=bool)
        elements = np.char.strip(np.asarray(atoms["element"]).astype(str))
        is_hydrogen = np.char.upper(elements) == "H"

        if reposition:
            # Drop the selection's hydrogens first, so the plan places all of
            # them rather than topping up whatever happened to be there.
            doomed = mask & is_hydrogen
            # A hydrogen bonded to a selected heavy atom also goes, or moving the
            # parent leaves its hydrogens behind.
            parents = set(np.nonzero(mask & ~is_hydrogen)[0].tolist())
            with viewer.activate_object(obj_id):
                for a, b in viewer.bond_list():
                    for x, y in ((a, b), (b, a)):
                        if int(x) in parents and is_hydrogen[int(y)]:
                            doomed[int(y)] = True
            if doomed.any():
                keep = ~doomed
                entry.state.atoms = atoms[keep].copy()
                # Every array indexed by atom has to follow, which
                # _rebuild_after_coordinate_change does from the atom array.
                self._rebuild_after_coordinate_change(viewer, obj_id)
                atoms = entry.state.atoms
                mask = mask[keep]

        with viewer.activate_object(obj_id):
            bonds = viewer.bond_list()
        plan, unknown = plan_hydrogens(atoms, bonds, mask)

        if not plan:
            note = ""
            if unknown:
                note = tr("; no template for {residues}").format(residues=", ".join(sorted(unknown)))
            self._emit_message(tr("{verb}: nothing to add to {obj_name}{note}").format(verb=verb, obj_name=obj_name, note=note))
            return

        # One block of new atoms, appended in the object's own dtype so the
        # result is compatible with everything that reads atoms.
        additions = np.zeros(len(plan), dtype=atoms.dtype)
        names = atoms.dtype.names or ()
        for k, item in enumerate(plan):
            parent = atoms[item["parent"]]
            for field_name in names:
                # Inherit the parent's residue identity, then override.
                additions[field_name][k] = parent[field_name]
            if "xyz" in names:
                additions["xyz"][k] = item["xyz"]
            if "atom_name" in names:
                additions["atom_name"][k] = item["name"]
            if "element" in names:
                additions["element"][k] = "H"
            if "radius" in names:
                additions["radius"][k] = 1.2
            if "mass" in names:
                additions["mass"][k] = 1.008
            if "atom_id" in names:
                additions["atom_id"][k] = int(len(atoms)) + k + 1
            if "i" in names:
                additions["i"][k] = int(len(atoms)) + k

        entry.state.atoms = np.concatenate([atoms, additions])
        self._rebuild_after_coordinate_change(viewer, obj_id)
        if window is not None and hasattr(window, "refresh_objects"):
            window.refresh_objects()

        message = tr("{verb}: added {count} hydrogens to {obj_name}").format(
            verb=verb, count=len(plan), obj_name=obj_name)
        self._emit_message(message)
        if unknown:
            # Named, not silently skipped: a ligand left unhydrogenated is a
            # result the user has to know about.
            self._emit_message(
                tr("{verb}: no template for {residues} -- these need bond orders, "
                   "which PDB files do not carry").format(
                    verb=verb,
                    residues=", ".join(tr("{residue} ({count} atoms)").format(residue=k, count=v)
                                       for k, v in sorted(unknown.items())))
            )
        residues = set(
            np.char.strip(np.asarray(atoms["res_name"]).astype(str)).tolist()
        )
        for residue, note in TAUTOMER_NOTES.items():
            if residue in residues:
                self._emit_message(f"{verb}: {note}")

    @command("bond")
    def bond(self, atom1: str = "", atom2: str = "", order: str = "1") -> None:
        """Bond two atoms (PyMOL ``bond atom1, atom2 [, order]``).

        Each selection must match exactly one atom, and both must be in the same
        object -- PyMOL's own restriction, since a bond is stored inside an
        object's connectivity table and cannot span two.

        Repeating ``bond`` on an already-bonded pair sets its order, which is how
        a single bond is promoted to a double one.

        Parameters
        ----------
        atom1, atom2 : str
            Selections, each matching one atom.
        order : str, optional
            Bond order, 1 by default.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        if not str(atom1).strip() or not str(atom2).strip():
            self._emit_error(tr("Usage: bond atom1, atom2 [, order]"))
            return
        try:
            order_value = int(str(order).strip() or 1)
        except ValueError:
            self._emit_error(tr("bond: order must be a whole number, not {order!r}").format(order=order))
            return

        picked = self._one_atom_each(viewer, atom1, atom2)
        if picked is None:
            return
        obj_name, i, j = picked
        if i == j:
            # add_bond also refuses, but it answers False for "already bonded"
            # too, and reporting that here would be a plainly wrong diagnosis.
            self._emit_error(
                tr("bond: both selections matched the same atom ({i}); an atom cannot be bonded to itself").format(i=i)
            )
            return

        if viewer.add_bond(i, j, order_value):
            self._emit_message(
                tr("bond: {obj_name} atoms {i} and {j} bonded").format(obj_name=obj_name, i=i, j=j)
                + (tr(" (order {order_value})").format(order_value=order_value) if order_value != 1 else "")
            )
        else:
            self._emit_message(
                tr("bond: {obj_name} atoms {i} and {j} were already bonded; order set to {order_value}").format(obj_name=obj_name, i=i, j=j, order_value=order_value)
            )

    @command("unbond")
    def unbond(self, atom1: str = "", atom2: str = "") -> None:
        """Remove every bond between two selections (PyMOL ``unbond``).

        Unlike ``bond`` this takes selections of any size and removes *all*
        bonds running between them, which is what PyMOL documents. Pairs that
        are not bonded are simply not affected.

        Parameters
        ----------
        atom1, atom2 : str
            Selections; every bond from one to the other is removed.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        if not str(atom1).strip() or not str(atom2).strip():
            self._emit_error(tr("Usage: unbond atom1, atom2"))
            return

        try:
            id1, name1, mask1 = self._resolve_selection_to_atom_mask(
                viewer, str(atom1)
            )
            id2, name2, mask2 = self._resolve_selection_to_atom_mask(
                viewer, str(atom2)
            )
        except Exception as exc:
            self._emit_error(tr("unbond: {exc}").format(exc=exc))
            return

        if id1 != id2:
            self._emit_error(
                tr("unbond: '{name1}' and '{name2}' are different objects; a bond exists inside one object").format(name1=name1, name2=name2)
            )
            return

        first = set(np.nonzero(np.asarray(mask1, dtype=bool))[0].tolist())
        second = set(np.nonzero(np.asarray(mask2, dtype=bool))[0].tolist())
        if not first or not second:
            self._emit_error(tr("unbond: a selection matched no atoms"))
            return

        with viewer.activate_object(id1):
            # Only bonds that actually run between the two selections, in either
            # direction -- not the cross product, which would try to remove
            # bonds that were never there.
            doomed = [
                (int(a), int(b))
                for a, b in viewer.bond_list()
                if (int(a) in first and int(b) in second)
                or (int(b) in first and int(a) in second)
            ]
            gone = viewer.remove_bonds(doomed)
        self._emit_message(tr("unbond: {gone} bonds removed from {name1}").format(gone=gone, name1=name1))

    @command("get_bonds", aliases=("get_bond_list",))
    def get_bonds(self, selection: str = "all") -> list[tuple[int, int, int]]:
        """List the bonds within a selection (PyMOL ``get_bonds``).

        Parameters
        ----------
        selection : str, optional
            Atoms to report bonds for; both ends must be inside it.

        Returns
        -------
        list of tuple
            ``(atm1, atm2, order)`` triples.

        Notes
        -----
        ``atm1``/``atm2`` are **0-based positions within the selection**, not the
        ``index`` property -- PyMOL says the same, in capitals, because the two
        coincide for ``all`` and diverge for everything else, which is exactly
        the kind of difference that is discovered late.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return []
        try:
            obj_id, obj_name, mask = self._resolve_selection_to_atom_mask(
                viewer, str(selection).strip() or "all"
            )
        except Exception as exc:
            self._emit_error(tr("get_bonds: {exc}").format(exc=exc))
            return []

        chosen = np.nonzero(np.asarray(mask, dtype=bool))[0]
        if chosen.size == 0:
            self._emit_error(tr("get_bonds: '{selection}' matched no atoms").format(selection=selection))
            return []
        # Position within the selection, which is what the indices mean.
        position = {int(a): k for k, a in enumerate(chosen)}

        with viewer.activate_object(obj_id):
            out = [
                (position[int(a)], position[int(b)], viewer.bond_order(a, b))
                for a, b in viewer.bond_list()
                if int(a) in position and int(b) in position
            ]
        return out

    def _one_atom_each(
        self, viewer, atom1: str, atom2: str
    ) -> tuple[str, int, int] | None:
        """Resolve two one-atom selections in the same object to their indices.

        Returns None and reports why when either selection is not exactly one
        atom, or when the two land in different objects.
        """
        resolved = []
        for text in (atom1, atom2):
            try:
                obj_id, obj_name, mask = self._resolve_selection_to_atom_mask(
                    viewer, str(text)
                )
            except Exception as exc:
                self._emit_error(tr("bond: {exc}").format(exc=exc))
                return None
            hits = np.nonzero(np.asarray(mask, dtype=bool))[0]
            if hits.size != 1:
                self._emit_error(
                    tr("bond: '{text}' matched {size} atoms; each selection must name exactly one").format(text=text, size=hits.size)
                )
                return None
            resolved.append((obj_id, obj_name, int(hits[0])))

        (id1, name1, i), (id2, name2, j) = resolved
        if id1 != id2:
            self._emit_error(
                tr("bond: '{name1}' and '{name2}' are different objects; both atoms must be in the same one").format(name1=name1, name2=name2)
            )
            return None
        return name1, i, j

    @command("remove", aliases=("rm",))
    def remove(self, selection: str = "") -> None:
        """Delete the atoms matched by ``selection``.

        Every object the selection reaches, since ``remove solvent`` means the
        waters wherever they are -- and the object panel's *remove waters* entry
        sends exactly that, with a group name for the target when the menu was
        opened on a group row.
        """
        if not selection:
            self._emit_error(tr("Usage: remove selection"))
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        try:
            hits = self._resolve_selection_to_atom_masks(viewer, selection)
        except Exception as exc:
            self._emit_error(str(exc))
            return

        for obj_id, obj_name, atom_mask in hits:
            self._remove_from_object(viewer, obj_id, obj_name, atom_mask)

    def _remove_from_object(
        self, viewer, obj_id: str, obj_name: str, atom_mask: np.ndarray
    ) -> None:
        """Delete one object's matched atoms and re-derive what depended on them."""
        entry = viewer.objects.get(obj_id)
        if entry is None or entry.state.atoms is None:
            return

        atom_mask = np.asarray(atom_mask, dtype=bool)
        keep_mask = ~atom_mask
        if np.all(keep_mask):
            return

        removed = int(np.sum(atom_mask))

        if not np.any(keep_mask):
            # PyMOL keeps the object and empties it rather than deleting it, so
            # a mistaken `remove all` is undone by reloading rather than by
            # rebuilding the session.
            entry.state.atoms = np.array([], dtype=entry.state.atoms.dtype)
            entry.state.all_atom_coords = None
            entry.state.coords = None
            viewer.update_view()
            self._emit_message(tr("Removed {removed} atoms from {obj_name} (now empty)").format(removed=removed, obj_name=obj_name))
            return

        # Trim *every* array indexed by atom, and remap the bond indices --
        # the same list `sort` permutes, so the two cannot disagree about what
        # is atom-indexed.
        #
        # The hand-written list this replaces named three masks, one of which
        # (`cartoon_mask`) is per *residue* and so never matched, and missed
        # `colors_per_atom_override`, `protected_mask` and `masked_mask`
        # entirely. The colour array was the visible one: it kept the old
        # length, so after `remove solvent` the remaining atoms were painted
        # with colours belonging to atoms that no longer existed, and a sphere
        # stayed on screen where a deleted water had been.
        from ...analysis.atom_order import subset_atom_state

        subset_atom_state(entry.state, keep_mask)

        # Everything derived from the coordinates -- the render-space positions,
        # the trace, the bonds, the bounding sphere -- is now stale. This used to
        # assign the raw Angstrom coordinates straight into the render array
        # (which is scaled and centred) and then hand `set_structure` the live
        # state, which begins by clearing the very arrays it is about to read.
        self._rebuild_after_coordinate_change(viewer, obj_id)

        self._emit_message(tr("Removed {removed} atoms from {obj_name}").format(removed=removed, obj_name=obj_name))

    @command("instances")
    def instances(self, obj: str = "", layout: str = "", spacing: str = "") -> None:
        """Draw an object many times from one upload.

        ``instances obj, grid 3x3x2, 60`` places a lattice.  ``instances obj,
        ring 8, [0,0,0]`` applies eightfold rotational symmetry around a z-axis
        through the given **world-coordinate** pivot.

        The gigastructure seam at the prompt: ``instances 148l, grid 4x4x1, 50``
        places 16 copies of the object's cartoon/surface on a lattice, drawn
        with **one** draw call per mesh (and one per copy for spheres, sticks
        and lines) -- what a symmetry expansion or an assembly will produce
        without copying atoms. ``instances 148l, off`` draws it once again.

        Parameters
        ----------
        obj : str
            Object name or id (the active object when empty).
        layout : str
            ``off``, ``grid AxBxC`` or ``ring N``.
        spacing : str
            Grid spacing in Angstrom (default 50), or the ring's world-space
            pivot as ``[x,y,z]`` (default origin).
        """
        from ...core.model.instances import InstanceSet  # noqa: PLC0415

        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        name = str(obj or "").strip()
        object_id = None
        if name:
            found = self._find_object_by_name(viewer, name)
            if found is None:
                self._emit_error(tr("instances: no object called {name!r}").format(name=name))
                return
            object_id = str(found.get("id"))
        else:
            object_id = viewer.get_active_object_id()
        text = str(layout or "").strip().lower()
        if not text or text in ("off", "none", "0", "1"):
            viewer.set_instances(object_id, None)
            self._emit_message(tr("instances: {value} drawn once").format(value=name or object_id))
            return
        parts = text.split()
        if parts[0] == "grid" and len(parts) == 2:
            try:
                nx, ny, nz = (int(v) for v in parts[1].lower().split("x"))
                step = float(spacing) if str(spacing).strip() else 50.0
            except ValueError:
                self._emit_error(tr("Usage: instances <object>, grid AxBxC [, spacing]"))
                return
            grid = InstanceSet.grid(max(1, nx), max(1, ny), max(1, nz), step)
            viewer.set_instances(object_id, grid)
            self._emit_message(tr("instances: {value} x {count} on a {nx}x{ny}x{nz} grid, {step:g} A apart").format(value=name or object_id, count=grid.count, nx=nx, ny=ny, nz=nz, step=step))
            return
        if parts[0] in ("ring", "cyclic") and len(parts) == 2:
            try:
                count = int(parts[1])
                if count < 1:
                    raise ValueError
                pivot_world = (
                    self._parse_vector(str(spacing))
                    if str(spacing).strip()
                    else np.zeros(3, dtype=float)
                )
                if pivot_world is None:
                    raise ValueError
            except ValueError:
                self._emit_error(
                    tr("Usage: instances <object>, ring N [, [pivot_x,pivot_y,pivot_z]]")
                )
                return
            raw_center = viewer.object_raw_center(object_id)
            if raw_center is None:
                pivot_scene = np.asarray(pivot_world, dtype=float)
            else:
                pivot_scene = (
                    np.asarray(pivot_world, dtype=float)
                    - np.asarray(raw_center, dtype=float)
                ) * float(viewer.scale_factor)
            ring = InstanceSet.cyclic(count, pivot=pivot_scene)
            viewer.set_instances(object_id, ring)
            self._emit_message(
                tr("instances: {value} x {count} around z at [{pivot_world:g},{pivot_world2:g},{pivot_world3:g}] A").format(value=name or object_id, count=ring.count, pivot_world=pivot_world[0], pivot_world2=pivot_world[1], pivot_world3=pivot_world[2])
            )
            return
        self._emit_error(
            tr("Usage: instances <object>, off | grid AxBxC [, spacing] | "
            "ring N [, [pivot_x,pivot_y,pivot_z]]")
        )
