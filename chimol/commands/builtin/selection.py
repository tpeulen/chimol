from __future__ import annotations

import re
from shlex import split as shlex_split

import numpy as np

from chimol.i18n import tr

from ..argparse2 import CommandError
from ..base import _NOTHING_LOADED, BaseCmd, _opens_with_keyword
from ..registry import command
from ...core.selection.keywords import split_keyword
from ...core.selection.types import Selection


class Shown(list):
    """A getter's value -- a list, as PyMOL's API returns -- printed as the
    prompt has always shown it (``[a, b]``, not ``['a', 'b']``).

    The getters below used to *print* their answer and return nothing, so a
    script (``chains = cmd.get_chains()``) and an agent (``chimol run``'s
    ``values``) got ``None``. Returning a plain list would have changed the
    prompt's text; this keeps it and gives callers the data.
    """

    _print_whole = True

    def __init__(self, items, text: str) -> None:
        super().__init__(items)
        self._text = text

    def __str__(self) -> str:
        return self._text


class ShownFloat(float):
    """A float a getter returns, printed as the getter's report line."""

    def __new__(cls, value: float, text: str):
        self = super().__new__(cls, value)
        self._text = text
        return self

    def __str__(self) -> str:
        return self._text


class ShownStr(str):
    """A string a getter returns (``get_title``); prints as itself."""


#: What an empty viewer says, once, instead of describing a molecule that is
#: not there. It is phrased to carry the way out with it: the two commands that
#: put something in the viewer are named in it.




class SelectionMixin(BaseCmd):
    """Selection handling, object listing, and visibility toggles."""

    # ------------------------------------------------------------------ #
    # Commands
    # ------------------------------------------------------------------ #
    @command("enable")
    def enable(self, name: str = "all") -> None:
        """Show an object (PyMOL ``enable [all|name]``)."""
        self._enable_disable(str(name), visible=True)

    @command("disable")
    def disable(self, name: str = "all") -> None:
        """Hide an object (PyMOL ``disable [all|name]``)."""
        self._enable_disable(str(name), visible=False)

    def _enable_disable(self, target: str, *, visible: bool) -> None:
        target = (target or "").strip()
        if not target:
            self._emit_error(tr("Usage: enable/disable <all|object_name>"))
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        vis = bool(visible)

        if target.lower() in ("all", "*"):
            try:
                objects = viewer.list_objects()
            except Exception as exc:
                self._emit_error(tr("Failed to list objects: {exc}").format(exc=exc))
                return
            for obj in objects:
                oid = obj.get("id")
                if not oid:
                    continue
                try:
                    if hasattr(window, "set_object_visible"):
                        window.set_object_visible(str(oid), vis)
                    else:
                        viewer.set_object_visible(str(oid), vis)
                except Exception:
                    continue
            return

        # A pattern or a group name: the same resolution `delete` and `order`
        # use, so `disable av_*` works wherever `delete av_*` does.
        if any(ch in target for ch in "*?") or viewer.group_members(target):
            resolve = getattr(self, "_object_ids_for_names", None)
            found = []
            if callable(resolve):
                found, _missing = resolve(viewer, target, patterns=True)
            if found:
                for object_id in found:
                    try:
                        viewer.set_object_visible(str(object_id), vis)
                    except Exception:  # noqa: BLE001 - one object is not the command
                        continue
                self._emit_message(
                    tr("{value} {n_found} object(s) matching {target!r}").format(value='Enabled' if vis else 'Disabled', n_found=len(found), target=target)
                )
                return

        obj_info = self._find_object_by_name(viewer, target)
        if obj_info is None:
            # Not an object: a **selection**, hiding the atoms it covers.
            #
            # The object list gives every row an eye, including `sele`, and
            # `sele` is not an object -- so clicking that eye answered "unknown
            # object: sele" and the one row a user reaches for most did
            # nothing. It is not a naming slip either: hiding a selection is a
            # different operation from hiding an object, and the row was drawn
            # as though they were the same.
            #
            # Row visibility rather than representations, so it round-trips: a
            # boolean mask restores exactly what was there, where `hide
            # everything` followed by `show` would guess which representations
            # to bring back.
            if self._set_selection_hidden(viewer, target, hidden=not vis):
                return
            self._emit_error(tr("Unknown object: {target}").format(target=target))
            return

        obj_id = str(obj_info.get("id"))
        try:
            if hasattr(window, "set_object_visible"):
                window.set_object_visible(obj_id, vis)
            else:
                viewer.set_object_visible(obj_id, vis)
        except Exception as exc:
            action = "enable" if vis else "disable"
            self._emit_error(tr("Failed to {action} object {target}: {exc}").format(action=action, target=target, exc=exc))

    def _set_selection_hidden(self, viewer, expr: str, *, hidden: bool) -> bool:
        """Hide or show the atoms a selection covers. False if it is not one.

        Parameters
        ----------
        viewer : Viewer
            The viewer holding the objects.
        expr : str
            A selection expression or a stored selection name.
        hidden : bool
            True to take the atoms out of the picture, False to bring them
            back.

        Returns
        -------
        bool
            Whether *expr* resolved to a selection at all -- ``False`` lets the
            caller report "unknown object", which is still the right message
            for a word that is neither.
        """
        try:
            hits = self._resolve_selection_to_atom_masks(viewer, expr)
        except Exception:  # noqa: BLE001 - a parse error is "not a selection"
            return False
        if not hits:
            return False

        setter = getattr(viewer, "set_rows_hidden", None)
        if not callable(setter):
            return False

        touched = 0
        for object_id, _name, mask in hits:
            rows = np.flatnonzero(np.asarray(mask, dtype=bool))
            if rows.size == 0:
                continue
            setter(rows, hidden, object_id=object_id)
            touched += int(rows.size)
        if not touched:
            return False
        self._emit_message(
            tr("{value} {touched} atom(s) in {expr}").format(value='Hid' if hidden else 'Showed', touched=touched, expr=expr)
        )
        return True

    @command("select")
    def select(self, name: str = "", selection: Selection = "") -> None:
        """Create or recall a named selection (PyMOL ``select [name,] expr``)."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        a1 = str(name).strip()
        a2 = str(selection).strip()
        if not a1 and not a2:
            self._emit_error(
                tr("Usage: select [sel_name,] selection_expr | select sel_name")
            )
            return

        sel_name: str | None
        if a2:
            sel_name = a1
            expr_text = a2
        else:
            # Single argument: recall a stored selection, else anonymous
            # expression.
            key = a1.lower()
            if key in self._named_selections:
                self._apply_named_selection(key)
                return
            # PyMOL's `ExecutiveSelectPrepareArgs` names an anonymous expression
            # `sele` (unless auto-numbering is on), so clicks and anonymous
            # selects accumulate in one named selection rather than evaporating.
            sel_name = "sele"
            expr_text = a1

        try:
            hits = self._resolve_selection_to_atom_masks(viewer, expr_text)
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        # A PyMOL selection spans objects -- `select ligs, organic` after
        # loading three structures names atoms in all three -- so the entry
        # keeps one record per object. The single-object keys stay beside them
        # pointing at the first, which is what a stored session and the older
        # readers expect.
        parts: list[dict] = []
        for obj_id, obj_name, atom_mask in hits:
            try:
                res_indices = self._residue_indices_for_atom_mask(
                    viewer, obj_id, obj_name, atom_mask
                )
            except Exception:
                res_indices = []
            parts.append({
                "object_id": obj_id,
                "name": obj_name,
                "mask": [bool(v) for v in np.asarray(atom_mask, dtype=bool)],
                "indices": list(res_indices),
            })

        primary = parts[0] if parts else {
            "object_id": "", "name": "", "mask": [], "indices": []
        }
        obj_id = str(primary["object_id"])
        obj_name = str(primary["name"] or obj_id)
        res_indices = list(primary["indices"])

        # The GUI highlight works on residues; the stored selection records both
        # so a representation applied to the name reaches the same atoms.
        if sel_name:
            key = sel_name.strip().lower()
            self._named_selections[key] = {
                "object_id": obj_id,
                "name": obj_name,
                "mask": list(primary["mask"]),
                "indices": res_indices,
                "objects": parts,
            }

        try:
            viewer.set_selected_residues(res_indices, object_id=obj_id)
        except Exception:
            pass

        n = sum(int(np.count_nonzero(mask)) for _, _, mask in hits)
        if sel_name:
            self._emit_message(
                tr("Selector: selection '{sel_name}' defined with {n} atoms.").format(sel_name=sel_name, n=n)
            )
        else:
            self._emit_message(tr("Selected {obj_name}: {n} atoms").format(obj_name=obj_name, n=n))

    @command("objects", echo=False)
    def objects(self) -> "list[dict] | None":
        """List loaded objects (PyMOL ``objects``)."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        try:
            objects = viewer.list_objects()
        except Exception as exc:
            self._emit_error(tr("Failed to list objects: {exc}").format(exc=exc))
            return

        if not objects:
            self._emit_message(tr("No objects loaded."))
            return []

        lines: list[str] = []
        for idx, obj in enumerate(objects, start=1):
            oid = obj.get("id", "?")
            name = obj.get("name", oid)
            visible = obj.get("visible", True)
            path = obj.get("source_path") or obj.get("path") or "?"
            vis_flag = "on" if visible else "off"
            lines.append(f"{idx}: {name} (id={oid}, visible={vis_flag}, path={path})")

        self._emit_message(tr("Objects:\n") + "\n".join(lines))
        return [{"id": str(obj.get("id", "")), "name": str(obj.get("name", obj.get("id", ""))),
                 "visible": bool(obj.get("visible", True)),
                 "path": str(obj.get("source_path") or obj.get("path") or "")}
                for obj in objects]

    @command("get_names")
    def get_names(self) -> "list[str] | None":
        """Print the list of object names (PyMOL ``get_names``)."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        try:
            objects = viewer.list_objects()
        except Exception as exc:
            self._emit_error(tr("Failed to list objects: {exc}").format(exc=exc))
            return

        names = []
        for obj in objects:
            oid = str(obj.get("id", ""))
            name = str(obj.get("name") or oid)
            names.append(name)

        return Shown(names, "[" + ", ".join(names) + "]")

    @command("get_chains")
    def get_chains(self, selection: Selection = "") -> "list[str] | None":
        """Print the chain identifiers in a selection (PyMOL ``get_chains``)."""
        atoms, mask, _ = self._selection_atoms(selection, "get_chains")
        if atoms is None:
            return
        if "chain" not in (atoms.dtype.names or ()):
            self._emit_error(tr("get_chains: this structure carries no chain field"))
            return
        chains = np.char.strip(atoms["chain"][mask].astype(str))
        found = sorted({c for c in chains.tolist() if c})
        return Shown(found, "[" + ", ".join(found) + "]")

    @command("get_extent")
    def get_extent(self, selection: Selection = "") -> "list[list[float]] | None":
        """Print the bounding box of a selection (PyMOL ``get_extent``).

        Two corners in Angstrom, ``[[min_x, min_y, min_z], [max_x, ...]]`` -- the
        *raw* box, not the symmetric one ``zoom`` frames with.
        """
        atoms, mask, _ = self._selection_atoms(selection, "get_extent")
        if atoms is None:
            return
        if "xyz" not in (atoms.dtype.names or ()):
            self._emit_error(tr("get_extent: this object carries no coordinates"))
            return
        xyz = np.asarray(atoms["xyz"], dtype=float)[mask]
        low, high = xyz.min(axis=0), xyz.max(axis=0)
        return Shown(
            [low.tolist(), high.tolist()],
            "[[%.3f, %.3f, %.3f], [%.3f, %.3f, %.3f]]"  # noqa: UP031
            % (low[0], low[1], low[2], high[0], high[1], high[2]),
        )

    @command("get_title")
    def get_title(self, object: Selection = "") -> "str | None":
        """Print an object's title (PyMOL ``get_title``)."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        object_id = self._resolve_object_id(viewer, str(object) or None)
        entry = viewer.objects.get(object_id)
        if entry is None:
            self._emit_error(tr("get_title: no such object"))
            return
        return ShownStr(str(entry.source_path or entry.name))

    @command("get_area")
    def get_area(self, selection: Selection = "", state: str = "1", load_b: str = "0") -> "float | None":
        """Print the surface area of a selection (PyMOL ``get_area``).

        Which surface is measured follows the ``dot_solvent`` setting, as in
        PyMOL: off (the default) gives the van der Waals surface area, on gives
        the solvent-accessible surface. ``dot_density`` controls the sampling and
        ``solvent_radius`` the probe.

        Every atom of the object occludes, not only the selected ones -- the area
        of a residue *in* a protein is not its area in isolation, and that
        difference is the whole reason to compute it.

        Parameters
        ----------
        sel : str, optional
            Atoms to total the area over.
        state : str, optional
            Accepted for compatibility; chimol holds one coordinate set.
        load_b : str, optional
            When true, write each atom's own area into its b-factor, so
            ``spectrum b`` then colours by accessibility.
        """
        from ...analysis.surface_area import atom_surface_areas
        from ...core.settings.registry import get_setting

        atoms, mask, object_id = self._selection_atoms(selection, "get_area")
        if atoms is None:
            return
        fields = atoms.dtype.names or ()
        if "xyz" not in fields:
            self._emit_error(tr("get_area: this object carries no coordinates"))
            return
        if "radius" not in fields:
            self._emit_error(
                tr("get_area: this structure carries no van der Waals radii")
            )
            return

        radii = np.asarray(atoms["radius"], dtype=float)
        if not np.any(radii > 0):
            self._emit_error(tr("get_area: every van der Waals radius is zero"))
            return

        try:
            areas = atom_surface_areas(
                np.asarray(atoms["xyz"], dtype=float),
                radii,
                solvent_radius=float(get_setting("solvent_radius")),
                dot_solvent=bool(get_setting("dot_solvent")),
                dot_density=int(get_setting("dot_density")),
                mask=mask,
            )
        except Exception as exc:
            self._emit_error(tr("get_area: {exc}").format(exc=exc))
            return

        if str(load_b).strip().lower() not in ("", "0", "false", "no"):
            if "bfactor" in fields:
                atoms["bfactor"][mask] = areas[mask]
                _, viewer = self._require_window_and_viewer()
                if viewer is not None:
                    viewer.update_view()
            else:
                self._emit_error(
                    tr("get_area: load_b needs a b-factor field to write into")
                )

        kind = tr("solvent-accessible") if get_setting("dot_solvent") else tr("van der Waals")
        total = float(areas.sum())  # what the line reports; unselected atoms carry 0
        return ShownFloat(total, tr("get_area: {area:.3f} A^2 ({kind}, {count} atoms)").format(
            area=areas.sum(), kind=kind, count=int(np.count_nonzero(mask))))


    @command("deselect")
    def deselect(self) -> None:
        """Clear the active object's residue selection (PyMOL ``deselect``)."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        # Clear 3D residue selection on the active object
        try:
            viewer.set_selected_residues([])
        except Exception:
            pass

        # Also clear sequence selection in the UI if available
        try:
            seq_list = getattr(window, "seq_list", None)
            if seq_list is not None:
                seq_list.clearSelection()
        except Exception:
            pass

        self._emit_message(tr("Deselected residues on active object"))

    @command("clear")
    def clear(self) -> None:
        """Clear the current selection and transient selection UI state.

        PyMOL uses ``clear`` in interactive contexts to clear current user
        input/selection state. In Chimol this is intentionally non-destructive:
        it does not delete loaded molecules. Use ``delete`` for that.
        """
        self.deselect()
        self._emit_message(tr("Cleared current selection"))

    @command("count_atoms")
    def count_atoms(self, selection: str = "all") -> int:
        """Report and return the number of atoms matched by ``selection``.

        Every object is counted, not just the active one: PyMOL's selector runs
        over one table spanning them all, so ``count_atoms polymer`` after
        loading two structures answers about both.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return 0

        try:
            hits = self._resolve_selection_to_atom_masks(
                viewer, selection or "all"
            )
        except Exception as exc:
            self._emit_error(str(exc))
            return 0

        count = sum(int(np.count_nonzero(mask)) for _, _, mask in hits)
        self._emit_message(tr("count_atoms: {count} atoms in ({value})").format(count=count, value=selection or 'all'))
        return count

    # ------------------------------------------------------------------ #
    # Helpers used by other command groups
    # ------------------------------------------------------------------ #
    def _apply_named_selection(self, name: str) -> None:
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        entry = self._named_selections.get(name.lower())
        if not isinstance(entry, dict):
            self._emit_error(tr("Unknown selection: {name}").format(name=name))
            return

        obj_id = str(entry.get("object_id", ""))
        if not obj_id:
            self._emit_error(tr("Selection '{name}' has no associated object").format(name=name))
            return

        indices = entry.get("indices")
        if not isinstance(indices, list):
            indices = []

        # Ensure object still exists and is visible/active
        obj_info = self._find_object_by_name(viewer, obj_id)
        obj_name = obj_id
        if obj_info is not None:
            obj_name = str(obj_info.get("name") or obj_id)

        try:
            if hasattr(window, "set_object_visible"):
                window.set_object_visible(obj_id, True)
            else:
                viewer.set_object_visible(obj_id, True)
        except Exception:
            pass

        try:
            if hasattr(window, "select_object"):
                window.select_object(obj_id)
            else:
                viewer.set_active_object(obj_id)
        except Exception:
            pass

        try:
            viewer.set_selected_residues(indices, object_id=obj_id)
        except Exception:
            return

        if indices:
            self._emit_message(
                tr("Recalled selection {name} on {obj_name} residues ").format(name=name, obj_name=obj_name)
                + ",".join(str(i + 1) for i in indices)
            )
        else:
            self._emit_message(tr("Recalled selection {name} on object {obj_name}").format(name=name, obj_name=obj_name))

    def _parse_residue_indices(
        self,
        expr: str,
        *,
        residue_numbers: np.ndarray | None = None,
    ) -> list[int] | None:
        """Parse a simple residue expression into 0-based indices."""
        text = (expr or "").strip()
        if not text:
            return None

        # Helper to map a single residue number to indices
        def _map_single(num: int) -> list[int]:
            if residue_numbers is not None:
                try:
                    arr = np.asarray(residue_numbers)
                except Exception:
                    return []
                if arr.ndim != 1 or arr.size == 0:
                    return []
                idx_list: list[int] = []
                for i, v in enumerate(arr):
                    try:
                        rv = int(v)
                    except Exception:
                        continue
                    if rv == num:
                        idx_list.append(int(i))
                return idx_list
            # Fallback: 1-based sequence index semantics
            if num <= 0:
                return []
            return [num - 1]

        # Single integer (positive or negative)
        m_single = re.fullmatch(r"(-?\d+)", text)
        if m_single:
            try:
                val = int(m_single.group(1))
            except Exception:
                return None
            indices = _map_single(val)
            return indices or None

        # Range "start-end" with optional negatives and optional spaces
        m_range = re.fullmatch(r"(-?\d+)\\s*-\\s*(-?\\d+)", text)
        if m_range:
            try:
                start = int(m_range.group(1))
                end = int(m_range.group(2))
            except Exception:
                return None
            if start > end:
                start, end = end, start
            if residue_numbers is not None:
                try:
                    arr = np.asarray(residue_numbers)
                except Exception:
                    return None
                if arr.ndim != 1 or arr.size == 0:
                    return None
                idx_list: list[int] = []
                for i, v in enumerate(arr):
                    try:
                        rv = int(v)
                    except Exception:
                        continue
                    if start <= rv <= end:
                        idx_list.append(int(i))
                return idx_list or None
            # Fallback to 1-based sequence indices
            if end <= 0:
                return None
            out: list[int] = []
            for i in range(start, end + 1):
                if i > 0:
                    out.append(i - 1)
            return out or None

        return None



    def _selected_residues_atom_mask(self, viewer, obj_id: str) -> np.ndarray | None:
        """Atom mask matching the viewer's live residue selection.

        PyMOL's ``sele`` always exists and is what the mouse writes to, so when
        no explicit ``sele`` entry is stored the name resolves to the current
        viewport selection -- clicking or box-selecting residues then makes
        ``show sticks, sele`` reach exactly those residues. Returns ``None``
        when the object has no residue / atom tables to map through, letting
        callers fall back to the parser.
        """
        try:
            entry = viewer.objects.get(obj_id)
            state = getattr(entry, "state", None)
            residue_ids = getattr(state, "residue_ids", None)
            all_atom_res_ids = getattr(state, "all_atom_res_ids", None)
            if residue_ids is None or all_atom_res_ids is None:
                return None
            residue_ids = np.asarray(residue_ids)
            all_atom_res_ids = np.asarray(all_atom_res_ids)
        except Exception:
            return None

        # At the `Atoms` selection level the mouse picked *atoms*, and `sele`
        # must mean exactly those atoms. The residue list still exists at that
        # level -- it drives the sequence-strip highlight -- and resolving
        # through it here is what silently widened `show sticks, sele` to the
        # whole residue after a single atom was clicked.
        try:
            level = str(getattr(viewer, "selection_mode", "Residues"))
            chosen = viewer.selected_atoms
            if level == "Atoms" and chosen:
                count = int(all_atom_res_ids.shape[0])
                indices = np.asarray(sorted(chosen), dtype=int)
                indices = indices[(indices >= 0) & (indices < count)]
                mask = np.zeros(count, dtype=bool)
                mask[indices] = True
                return mask if mask.size else None
        except Exception:
            pass

        try:
            sel = viewer.selected_residues
            n_res = int(residue_ids.shape[0])
            sel_ids = set(
                int(residue_ids[int(i)])
                for i in sel
                if int(i) >= 0 and int(i) < n_res
            )
            if sel_ids:
                mask = np.isin(all_atom_res_ids, list(sel_ids))
            else:
                mask = np.zeros(int(all_atom_res_ids.shape[0]), dtype=bool)
        except Exception:
            return None
        if mask.size == 0:
            return None
        return mask


    def _stored_selection_hits(
        self, viewer, entry: dict
    ) -> list[tuple[str, str, np.ndarray]]:
        """Per-object hits of a stored named selection, live objects only."""
        from ...core.selection.parser import Evaluator

        out: list[tuple[str, str, np.ndarray]] = []
        for part in Evaluator._selection_parts(entry):
            obj_id = str(part.get("object_id", ""))
            mask = np.asarray(part.get("mask"), dtype=bool)
            if not obj_id or mask.ndim != 1 or not mask.size:
                continue
            info = self._find_object_by_name(viewer, obj_id)
            if info is None:
                # The object was deleted since the selection was made; PyMOL
                # drops those atoms rather than resurrecting them.
                continue
            name = str(part.get("name") or info.get("name") or obj_id)
            out.append((obj_id, name, mask))
        return out

    def _selection_candidates(self, viewer, text: str) -> list[tuple[str, str]]:
        """Objects an expression could touch, in panel order.

        A leading object name still narrows to that object -- ``1oky and resi
        10`` is one molecule -- because that is the cheap and unambiguous case.
        Everything else is offered every loaded object, which is what makes a
        group name, or a plain ``chain A``, reach past the active one.
        """
        try:
            tokens = shlex_split(text)
        except Exception as exc:
            raise ValueError(f"Could not parse selection {text!r}: {exc}")
        if not tokens:
            raise ValueError("Empty selection")

        first = tokens[0]
        if not _opens_with_keyword(first):
            info = self._find_object_by_name(viewer, first)
            if info is not None:
                obj_id = str(info.get("id"))
                return [(obj_id, str(info.get("name") or obj_id))]

        try:
            objects = list(viewer.list_objects())
        except Exception:
            objects = []
        candidates = [
            (str(o.get("id")), str(o.get("name") or o.get("id")))
            for o in objects
            if o.get("id")
        ]
        if candidates:
            return candidates

        # Nothing listable: fall back to the active object so that an empty
        # viewer still reports "nothing is loaded" rather than a silent [].
        info = self._active_object_info(viewer)
        obj_id = str(info.get("id"))
        return [(obj_id, str(info.get("name") or obj_id))]



    def _residue_indices_for_atom_mask(
        self, viewer, obj_id: str, obj_name: str, atom_mask: np.ndarray
    ) -> list[int]:
        """Row indices of every residue holding a selected atom.

        A residue counts as selected when *any* of its atoms is, which is how
        PyMOL's per-residue representations read an atom selection: ``show
        cartoon, resi 10 and name CA`` draws the whole residue.

        An object with no residue table -- anything ``create`` copied out that
        has no CA trace, such as a ligand -- contributes no residues. That is an
        answer, not a failure: raising here made ``show cartoon, <group>`` fail
        on the whole group because one member was a ligand.

        A residue is identified by ``(chain, res_id)``, never by ``res_id``
        alone. A residue number is only unique within its chain, so matching on
        the number made every selection reach into every other chain that
        happens to number a residue the same: ``show cartoon, polymer.nucleic``
        on 1RTD selected 194 residue rows for ~92 nucleotides, and the 102
        amino acids that came with them were drawn as loose loops beside the
        duplex. Only the chain array's absence falls back to the number, and
        then a single-chain object is the only case that can be right anyway.
        """
        atom_mask = np.asarray(atom_mask, dtype=bool)
        if not atom_mask.any():
            return []
        try:
            state = getattr(viewer.objects.get(obj_id), "state", None)
            all_atom_res_ids = getattr(state, "all_atom_res_ids", None)
            residue_ids = getattr(state, "residue_ids", None)
            if all_atom_res_ids is None or residue_ids is None:
                return []
            atom_res_ids = np.asarray(all_atom_res_ids)
            res_ids = np.asarray(residue_ids)

            atom_chains = self._atom_chain_ids(state, atom_res_ids.shape[0])
            res_chains = getattr(state, "residue_chain_ids", None)
            if atom_chains is not None and res_chains is not None:
                res_chains = np.char.strip(np.asarray(res_chains).astype(str))
                if res_chains.shape[0] == res_ids.shape[0]:
                    selected = set(
                        zip(
                            atom_chains[atom_mask].tolist(),
                            atom_res_ids[atom_mask].tolist(),
                        )
                    )
                    return [
                        i
                        for i, key in enumerate(
                            zip(res_chains.tolist(), res_ids.tolist())
                        )
                        if key in selected
                    ]

            selected = np.unique(atom_res_ids[atom_mask])
            return np.where(np.isin(res_ids, selected))[0].tolist()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Failed to extract residue indices: {exc}")

    @staticmethod
    def _atom_chain_ids(state, n_atoms: int):
        """Per-atom chain ids as stripped strings, or None if unavailable.

        Parameters
        ----------
        state : object
            The object's renderer state.
        n_atoms : int
            Expected length; a mismatch is treated as unavailable rather than
            broadcast against the wrong domain.

        Returns
        -------
        np.ndarray or None
        """
        atoms = getattr(state, "atoms", None)
        if atoms is None:
            return None
        try:
            chains = np.asarray(atoms["chain"]).astype(str)
        except Exception:
            return None
        if chains.shape[0] != n_atoms:
            return None
        return np.char.strip(chains)



