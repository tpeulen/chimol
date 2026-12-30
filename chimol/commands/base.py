from __future__ import annotations

import contextlib
import contextvars
import time
from shlex import split as shlex_split

import numpy as np

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from chimol.i18n import mark, tr

from .argparse2 import CommandError, bind_and_call, pymol_pairs, split_statements, tokenize
from .registry import CommandSpec, collect_commands, command, translated_doc, translated_summary
from ..core.selection.keywords import split_keyword

#: How many commands are running, outermost first: 1 inside a command the user
#: issued, more inside one that a demo, a preset, a script or a plugin command
#: runs on their behalf. `set` saves to the user's settings only at depth 1:
#: a demo's `set sphere_scale, 0.25` is that demo's look, not a preference,
#: and saving it shrank every later session's spheres.
_COMMAND_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar(
    "chimol_command_depth", default=0)


def command_depth() -> int:
    """How deeply the running command is nested; 0 outside any command."""
    return _COMMAND_DEPTH.get()


@contextlib.contextmanager
def _one_command_deeper():
    token = _COMMAND_DEPTH.set(_COMMAND_DEPTH.get() + 1)
    try:
        yield
    finally:
        _COMMAND_DEPTH.reset(token)


def unquote_argument(text: str) -> str:
    """Strip one pair of surrounding quotes from an argument value.

    The tokenizer keeps a value verbatim -- a path may contain commas inside
    quotes, so it must not split or strip anything itself -- which means the
    *command* receives the quotes a typed line, a menu entry or a host dialog
    put around a path with spaces. ``Path('"x.pdb"')`` is a filename that
    begins with a quote, and the load fails with a path that looks right in
    the error and names no file. One place, both quote characters.
    """
    text = (text or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text

if TYPE_CHECKING:
    from ..hosts.base import ViewerHost


MessageCallback = Callable[[str], None]


#: Shortest gap between progress repaints, in seconds. Fifteen a second reads
#: as continuous; one per item spends the operation drawing itself.
_PROGRESS_REDRAW_INTERVAL = 1.0 / 15.0


#: Longest result echoed verbatim. Past this the log gets a summary instead.
_RESULT_ECHO_LIMIT = 160


def _summarise_result(result) -> str:
    """A command's return value, in a form a feedback log can hold.

    A command's return value is for the *caller* -- ``rms = cmd.intra_rms(...)``
    -- and echoing it was useful right up until a command returned something
    big. ``intra_rms`` on a 464-frame trajectory returns 464 floats, and the
    whole repr went into the viewport's log as one line: several thousand
    characters, drawn as chrome text, in a panel three lines tall.

    So a short result is still printed exactly, because that is the useful case
    -- a distance, an area, a count. A long one is described instead: what it
    is, how many, and the range, which is what anybody reads off a list of
    numbers anyway.

    Parameters
    ----------
    result : object

    Returns
    -------
    str
    """
    text = str(result)
    if len(text) <= _RESULT_ECHO_LIMIT or getattr(result, "_print_whole", False):
        # A getter's report line (`selection.Shown`) is the answer the prompt
        # has always printed in full -- forty object names, not "40 items".
        return text

    if isinstance(result, (list, tuple)):
        numbers = [x for x in result if isinstance(x, (int, float))]
        if len(numbers) == len(result) and numbers:
            return tr("{count} values, min {low:.4g}, max {high:.4g}, mean {mean:.4g}").format(
                count=len(result), low=min(numbers), high=max(numbers),
                mean=sum(numbers) / len(numbers))
        return tr("{type} of {count} items").format(type=type(result).__name__, count=len(result))
    if isinstance(result, dict):
        return tr("dict of {count} entries").format(count=len(result))
    # Anything else: the head of it, marked as truncated rather than silently
    # cut, so nobody reads a clipped number as the whole answer.
    return text[: _RESULT_ECHO_LIMIT - 3] + "..."


# -- what a rebuild after a coordinate change needs ------------------------- #
#
# Module-level, and here rather than in the editing group, because
# `BaseCmd._rebuild_after_coordinate_change` is the only caller and every group
# that edits coordinates calls *that*. They stayed behind when the method moved
# and nothing noticed until three commands answered "name '_residue_keys' is
# not defined" -- which the every-command sweep caught, and a reader would not
# have.

def _residue_keys(state) -> list[tuple[str, int]] | None:
    """``(chain, resi)`` per residue of *state*, or ``None`` when it has no residue table."""
    ids = getattr(state, "residue_ids", None)
    if ids is None:
        return None
    ids = np.asarray(ids)
    chains = getattr(state, "residue_chain_ids", None)
    chains = np.asarray(chains) if chains is not None and len(chains) == len(ids) else np.array([""] * len(ids))
    return [(str(c).strip(), int(r)) for c, r in zip(chains, ids)]

def secondary_structure_by_residue(state) -> dict[tuple[str, int], str] | None:
    """``{(chain, resi): code}`` for *state*'s per-residue secondary structure.

    The viewer holds the codes as an array parallel to the residue table; a
    writer and ``iterate`` address residues by identity instead, through the
    atoms' own ``chain``/``res_id``. ``None`` when nothing is assigned.
    """
    codes = getattr(state, "secondary_structure", None)
    keys = _residue_keys(state)
    if codes is None or keys is None or len(codes) != len(keys):
        return None
    return {key: str(code) for key, code in zip(keys, np.asarray(codes))}

def _carry_secondary_structure(secondary, keys_before, keys_after):
    """The per-residue codes re-addressed by residue identity (``C`` for a residue that had none)."""
    codes = np.asarray(secondary)
    if keys_before is None or keys_after is None or len(codes) != len(keys_before):
        # nothing to key on: only an unchanged residue list can take the array as is
        return codes if keys_after is not None and len(codes) == len(keys_after) else None
    if keys_before == keys_after:
        return codes
    by_key = {key: str(code) for key, code in zip(keys_before, codes)}
    return np.array([by_key.get(key, "C") for key in keys_after], dtype="U1")


def _opens_with_keyword(token: str) -> bool:
    """Report whether an expression opens with a keyword rather than an object name.

    Asked of the keyword table rather than a local list, because a keyword missing
    from such a list is silently read as an object name: that is how ``resn NAG``
    came to look for an object called ``resn``. The same list had been copied to
    three call sites, so it could drift three ways at once.

    Parameters
    ----------
    token : str
        The first token of the expression.

    Returns
    -------
    bool
        True when the token is a selection keyword or one of its abbreviations.
    """
    return split_keyword(token) is not None


#: What a command says when it is asked about a scene with nothing in it.
#: Beside the vocabulary that raises it, not in the selection group it was
#: written in -- that group is one caller of many.
#: A source string: translated where it is raised or emitted.
_NOTHING_LOADED = mark("nothing is loaded -- use 'load <file>' or 'fetch <id>' first")


class CommandCapture:
    """What a :meth:`BaseCmd.capture` block heard, in order.

    Attributes
    ----------
    events : list of tuple
        ``(kind, payload)``: ``("message", str)``, ``("error", str)`` or
        ``("value", (command_name, value))``.
    """

    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    def add(self, kind: str, payload) -> None:
        """Append one event."""
        self.events.append((kind, payload))

    @property
    def messages(self) -> list[str]:
        """The messages, in order."""
        return [p for k, p in self.events if k == "message"]

    @property
    def errors(self) -> list[str]:
        """The errors, in order."""
        return [p for k, p in self.events if k == "error"]

    @property
    def values(self) -> list[tuple[str, object]]:
        """``(command, value)`` for every command that returned something."""
        return [p for k, p in self.events if k == "value"]


class BaseCmd:
    """Shared infrastructure for the chimol command layer."""

    def __init__(self, window: ViewerHost | None = None) -> None:
        self.window = window
        self._message_callback: MessageCallback | None = None
        self._error_callback: MessageCallback | None = None
        self._named_selections: dict[str, dict[str, object]] = {}
        # Directories of the @-scripts currently running, innermost last.
        # ``load`` consults them so a script's bare filenames resolve beside
        # the script (see :meth:`_run_script_file`).
        self._script_dirs: list[str] = []
        # Declarative registry built from every @command-decorated method on the
        # MRO (see registry.py / argparse2.py).
        self._registry = collect_commands(self)
        # This viewer's in-viewport panels. Owned here, one per command object
        # and therefore one per viewer, because plugins register *per viewer*:
        # a module-global table meant registration and lookup had no shared
        # owner, and any teardown anywhere emptied it for everyone (see
        # `ui/panels/registry.py`). Created empty, filled by the core and then
        # by this viewer's plugins, collected with this object.
        from ..ui.panels import PanelRegistry, register_core  # noqa: PLC0415

        self.panels = register_core(PanelRegistry())

    def invoke(self, name: str, *args, **kwargs):
        """Run another command by name, through the registry.

        How one command composes another. ``save foo.pse`` is ``session_save``,
        ``load foo.ccp4`` is ``load_map``, ``set bg_rgb, white`` is
        ``bg_color`` -- PyMOL's commands have always dispatched to each other
        and there is nothing wrong with it.

        What is wrong is doing it as ``self.session_save(...)``. That is a
        Python attribute on whichever group happens to define it, and it works
        by :meth:`~chimol.commands.registry.CommandGroup.__getattr__` forwarding
        to the ``Cmd`` -- so it keeps working right up to the moment that group
        becomes a plugin, and then fails as ``AttributeError`` at the call
        site, in a command that has nothing to do with the one that moved.

        Through the registry, the same call says what it means: the command is
        either registered or it is not, and if it is not, the caller reports
        *that*.

        Parameters
        ----------
        name : str
            The command's registered name, alias or unique prefix.
        *args, **kwargs
            Passed to the command.

        Returns
        -------
        object
            Whatever the command returns; ``None`` when it is not registered,
            after an error naming it.
        """
        spec = self._registry.resolve(name)
        if spec is None:
            self._emit_error(
                tr("{name}: no such command -- the plugin that provides it is not loaded (`plugins` lists what is)").format(name=name)
            )
            return None
        with _one_command_deeper():
            return spec.func(*args, **kwargs)

    # ------------------------------------------------------------------ #
    # The command layer's shared vocabulary
    # ------------------------------------------------------------------ #
    #
    # Turning a selection into rows, an object name into an id, an object's
    # atoms into one table: what a *command* needs before it can do anything,
    # asked by nearly every group there is.
    #
    # These lived in whichever feature group happened to define them first --
    # selection resolution in the `selection` group, the object-id lookup in
    # `rendering`, the atom table in `measurements`, the post-edit rebuild in
    # `editing` -- and eight of the fifteen groups reached across for them.
    # That worked only because every group was a mixin of one class. It is
    # also why a group could not become a plugin: `CommandGroup` forwards an
    # unknown name to the `Cmd`, so a plugin kept working *until* the group
    # holding the helper became a plugin too, and then stopped -- silently, in
    # the case the mutagenesis wizard's Apply hit.
    #
    # So they are here, on the base every group already has, core or plugin.
    # This is the command-layer contract, and it is the only thing a group may
    # assume about the object it is bound to.

    def _active_object_info(self, viewer) -> dict:
        """The object a selection without an object name applies to.

        Raises rather than returning the *placeholder* a viewer keeps when it
        holds nothing. A placeholder exists so that settings made before
        anything is loaded survive the first load; it is not a molecule, and
        treating it as one is why an empty viewer answered ``zoom all`` with
        "matched no atoms" and ``spectrum`` with "that object has no atoms to
        colour" -- both describing a broken molecule where there is none.

        Parameters
        ----------
        viewer : Viewer
            The viewer to look in.

        Returns
        -------
        dict
            ``{"id": ..., "name": ...}`` for the active object.

        Raises
        ------
        CommandError
            When nothing is loaded. Callers wrap it as ``<command>: <message>``,
            so the whole line reads ``zoom: nothing is loaded ...`` -- and a
            caller that does *not* wrap it still reads that way, because
            ``do()`` frames a :class:`CommandError` the same. It stays a
            ``ValueError`` by inheritance, so the callers that catch one are
            unaffected; before this the colour helpers (``util.cbc`` and its
            family) let the bare ``ValueError`` through and an empty viewer
            answered them with ``Error in command 'util.cbc': ...``, which
            reads as a crash rather than as "load something first".
        """
        is_empty = getattr(viewer, "is_empty", None)
        if callable(is_empty) and is_empty():
            raise CommandError(tr(_NOTHING_LOADED))
        try:
            active_id = viewer.get_active_object_id()
        except Exception:
            active_id = None
        if active_id is None:
            raise CommandError(tr(_NOTHING_LOADED))
        info = self._find_object_by_name(viewer, str(active_id))
        if info is None:
            info = {"id": active_id, "name": str(active_id)}
        return info

    def _selection_atoms(self, sel, label: str):
        """Resolve a selection to ``(atoms, mask, object_id)``, reporting failures.

        The whole atom array comes back, not the selected slice: a query about part
        of a structure usually still needs the rest of it -- surface area is
        occluded by neighbours the selection does not contain.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return None, None, None

        selection = str(sel).strip() or "all"
        try:
            object_id, _, mask = self._resolve_selection_to_atom_mask(
                viewer, selection
            )
        except Exception as exc:
            self._emit_error(f"{label}: {exc}")
            return None, None, None

        entry = viewer.objects.get(object_id)
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        if atoms is None:
            self._emit_error(tr("{label}: that object has no atoms").format(label=label))
            return None, None, None

        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            self._emit_error(tr("{label}: '{selection}' matched no atoms").format(label=label, selection=selection))
            return None, None, None
        return atoms, mask, object_id

    def _parse_measurement_selections(
        self,
        args: list[str],
        *,
        expected_count: int,
        cmd: str,
    ) -> tuple[str | None, list[str]]:
        pattern = ", ".join(f"sele{i + 1}" for i in range(expected_count))
        parts = [str(part).strip() for part in args if part and str(part).strip()]
        if not parts:
            raise ValueError(f"Usage: {cmd} {pattern}")

        if len(parts) == expected_count:
            return None, parts
        if len(parts) >= expected_count + 1:
            name = parts[0]
            return name, parts[1 : 1 + expected_count]

        raise ValueError(f"Usage: {cmd} {pattern}")

    def _resolve_selection_to_atom_masks(
        self,
        viewer,
        expr: str,
    ) -> list[tuple[str, str, np.ndarray]]:
        """Every object a selection reaches, each with its own atom mask.

        PyMOL's selector runs over one global atom table spanning every loaded
        object, so ``chain A`` means chain A *wherever it is* and a **group name
        is an ordinary selection word** covering all of its members. chimol
        evaluates per object instead, which is why this walks them: the union is
        assembled here rather than inside the evaluator.

        Objects contributing no atom are dropped, so the length of the result is
        "how many objects this selection touched" -- but an expression that
        matches nothing anywhere still returns an empty list rather than raising.
        A *name* that resolves to nothing does raise; that distinction is the
        whole point (see :class:`~.sele_parser.UnknownSelectionName`).

        Parameters
        ----------
        viewer : Viewer
            The viewer holding the objects.
        expr : str
            A PyMOL selection expression.

        Returns
        -------
        list of tuple
            ``(object_id, object_name, atom_mask)`` in panel order.

        Raises
        ------
        ValueError
            On a parse error, an unknown selection name, or an empty expression.
        """
        text = (expr or "").strip()
        if not text:
            raise ValueError("Empty selection")

        # A bare stored selection name resolves to the atoms it captured, in
        # every object it captured them from, the way a PyMOL selection object
        # does. Without this the name would fall through to the evaluator, which
        # only knows object names, and `show sticks, mysel` would silently match
        # nothing while `show sticks, chain E` worked.
        entry = self._named_selections.get(text.lower())
        if isinstance(entry, dict):
            hits = self._stored_selection_hits(viewer, entry)
            if hits:
                return hits

        # PyMOL's `sele` is a selection that always exists and that the mouse
        # writes into. When no explicit entry is stored (the block above would
        # have returned), resolve it to the viewer's live viewport selection, so
        # a mouse-clicked or box-selected set is usable as `sele` right away.
        if text.lower() == "sele":
            obj_info = self._active_object_info(viewer)
            if obj_info is not None:
                obj_id = str(obj_info.get("id"))
                obj_name = str(obj_info.get("name") or obj_id)
                mask = self._selected_residues_atom_mask(viewer, obj_id)
                if mask is not None:
                    return [(obj_id, obj_name, mask)] if mask.any() else []

        from ..core.selection.parser import Evaluator, ParserError, UnknownSelectionName

        hits: list[tuple[str, str, np.ndarray]] = []
        unknown: UnknownSelectionName | None = None
        for obj_id, obj_name in self._selection_candidates(viewer, text):
            try:
                evaluator = Evaluator(
                    viewer, obj_id, named_selections=self._named_selections
                )
                atom_mask = evaluator.evaluate(text)
            except UnknownSelectionName as exc:
                # Every object rejects the same word, so remember it once and
                # only report it if *no* object accepted the expression.
                unknown = exc
                continue
            except ParserError as exc:
                raise ValueError(f"Selection parse error: {exc}")
            except NotImplementedError as exc:
                raise ValueError(f"Selection evaluation error: {exc}")
            atom_mask = np.asarray(atom_mask, dtype=bool)
            if atom_mask.size and atom_mask.any():
                hits.append((obj_id, obj_name, atom_mask))

        if unknown is not None and not hits:
            raise ValueError(str(unknown))
        return hits

    def _resolve_selection_to_atom_mask(
        self,
        viewer,
        expr: str,
    ) -> tuple[str, str, np.ndarray]:
        """One object's worth of a selection, for commands that want exactly one.

        The active object wins when the selection reaches it, so a command like
        ``get_area`` keeps answering about the molecule in front of the user
        rather than whichever object happens to sort first. Commands that should
        act on *everything* a selection names use
        :meth:`_resolve_selection_to_atom_masks` instead.
        """
        hits = self._resolve_selection_to_atom_masks(viewer, expr)
        if not hits:
            # An expression that matched nothing still has to name an object for
            # the caller's "matched no atoms" message; the active one is the
            # honest answer and keeps the mask the right length.
            info = self._active_object_info(viewer)
            obj_id = str(info.get("id"))
            obj_name = str(info.get("name") or obj_id)
            n_atoms = 0
            try:
                n_atoms = int(viewer.objects[obj_id].state.atoms.shape[0])
            except Exception:
                pass
            return obj_id, obj_name, np.zeros(n_atoms, dtype=bool)

        try:
            active = str(viewer.get_active_object_id())
        except Exception:
            active = ""
        for hit in hits:
            if hit[0] == active:
                return hit
        return hits[0]

    def _resolve_selection_to_residue_indices_multi(
        self,
        viewer,
        expr: str,
    ) -> list[tuple[str, str, list[int]]]:
        """Residue rows a selection reaches, per object, in panel order.

        The residue view of :meth:`_resolve_selection_to_atom_masks`; both go
        through the one evaluator so a selection cannot mean different things to
        an atom representation and a residue one.
        """
        out: list[tuple[str, str, list[int]]] = []
        for obj_id, obj_name, atom_mask in self._resolve_selection_to_atom_masks(
            viewer, expr
        ):
            indices = self._residue_indices_for_atom_mask(
                viewer, obj_id, obj_name, atom_mask
            )
            if indices:
                out.append((obj_id, obj_name, indices))
        return out

    def _resolve_selection_to_residue_indices(
        self,
        viewer,
        expr: str,
    ) -> tuple[str, str, list[int]]:
        """One object's residue rows, preferring the active object."""
        obj_id, obj_name, atom_mask = self._resolve_selection_to_atom_mask(
            viewer, expr
        )
        return (
            obj_id,
            obj_name,
            self._residue_indices_for_atom_mask(viewer, obj_id, obj_name, atom_mask),
        )

    def _resolve_selection_to_atom(
        self,
        viewer,
        expr: str,
    ) -> tuple[str, str, int, str | None, np.ndarray]:
        text = (expr or "").strip()
        if not text:
            raise ValueError("Empty selection")

        # Basic object resolution
        try:
            tokens = shlex_split(text)
        except Exception as exc:
            raise ValueError(f"Could not parse selection {expr!r}: {exc}")

        if not tokens:
            raise ValueError("Empty selection")

        obj_info = None
        first = tokens[0]
        if not _opens_with_keyword(first):
            obj_info = self._find_object_by_name(viewer, first)

        if obj_info is None:
            obj_info = self._active_object_info(viewer)

        obj_id = str(obj_info.get("id"))
        obj_name = str(obj_info.get("name") or obj_id)

        from ..core.selection.parser import Evaluator, ParserError
        try:
            evaluator = Evaluator(viewer, obj_id)
            atom_mask = evaluator.evaluate(text)
        except ParserError as exc:
            raise ValueError(f"Selection parse error: {exc}")
        except NotImplementedError as exc:
            raise ValueError(f"Selection evaluation error: {exc}")

        if not np.any(atom_mask):
            raise ValueError(f"Selection {expr!r} matched no atoms")

        # Pick the first matching atom
        try:
            entry = viewer.objects.get(obj_id)
            state = getattr(entry, "state", None)
            all_coords = getattr(state, "all_atom_coords", None)
            all_res_ids = getattr(state, "all_atom_res_ids", None)
            residue_ids = getattr(state, "residue_ids", None)
            atoms = getattr(state, "atoms", None)

            if all_coords is None:
                raise ValueError(f"Object {obj_name} missing coordinate data")

            # Get first index where mask is True
            first_idx = np.where(atom_mask)[0][0]

            coord = all_coords[first_idx]

            # Map back to residue index
            res_idx = -1
            if all_res_ids is not None and residue_ids is not None:
                rid = all_res_ids[first_idx]
                res_indices = np.where(residue_ids == rid)[0]
                if len(res_indices) > 0:
                    res_idx = int(res_indices[0])

            atom_name = None
            if atoms is not None:
                 atom_name = str(atoms["atom_name"][first_idx]).strip()

            return obj_id, obj_name, res_idx, atom_name, coord

        except Exception as exc:
            raise ValueError(f"Failed to resolve atom coordinate: {exc}")

    @property
    def _scene_store(self):
        """The session's scenes, created on first use."""
        store = getattr(self, "_scenes", None)
        if store is None:
            from ..core.services.views import SceneStore

            store = SceneStore()
            self._scenes = store
        return store

    def _resolve_object_id(self, viewer, selection: str | None):
        """Resolve a selection/object name to an object id, or the active one."""
        if selection:
            try:
                obj_id, _, _ = self._resolve_selection_to_residue_indices(viewer, selection)  # type: ignore
                if obj_id:
                    return obj_id
            except Exception:
                pass
            try:
                entry = self._find_object_by_name(selection)  # type: ignore
                if entry is not None:
                    return getattr(entry, "id", None) or getattr(entry, "object_id", None)
            except Exception:
                pass
        try:
            return viewer.get_active_object_id()
        except Exception:
            return None

    def _combined_atom_table(self, viewer, sele1: str, sele2: str):
        """Both selections over one atom table, PyMOL-style.

        PyMOL's selector runs over a single global table spanning every loaded
        object, which is what lets ``dist`` measure between two molecules.
        chimol evaluates per object, so the tables are concatenated here and the
        bond lists offset with them. There is deliberately **no** edge between
        two objects' blocks: that is what stops the neighbour-exclusion rule
        from treating atoms in different molecules as bonded neighbours.

        Returns
        -------
        tuple
            ``(atoms, bonds, mask1, mask2, names)`` where ``names`` maps each
            row back to ``(object_name, atom_index)`` for the summary line, or
            ``None`` when neither selection reached an object with atoms.
        """
        hits1 = self._resolve_selection_to_atom_masks(viewer, sele1)
        hits2 = self._resolve_selection_to_atom_masks(viewer, sele2)
        by_object: dict[str, str] = {}
        for obj_id, obj_name, _mask in list(hits1) + list(hits2):
            by_object[obj_id] = obj_name
        if not by_object:
            return None

        masks1 = {obj_id: mask for obj_id, _n, mask in hits1}
        masks2 = {obj_id: mask for obj_id, _n, mask in hits2}

        tables, bonds, m1, m2, names = [], [], [], [], []
        offset = 0
        for obj_id, obj_name in by_object.items():
            state = getattr(viewer.objects.get(obj_id), "state", None)
            atoms = getattr(state, "atoms", None)
            if atoms is None or len(atoms) == 0:
                continue
            n = len(atoms)
            tables.append(atoms)
            pairs = getattr(state, "bond_pairs", None)
            if pairs is not None and len(pairs):
                bonds.append(np.asarray(pairs, dtype=int)[:, :2] + offset)
            m1.append(self._padded(masks1.get(obj_id), n))
            m2.append(self._padded(masks2.get(obj_id), n))
            names.append((obj_name, offset, n))
            offset += n

        if not tables:
            return None
        atoms = np.concatenate(tables) if len(tables) > 1 else tables[0]
        bond_pairs = (
            np.concatenate(bonds) if bonds else np.zeros((0, 2), dtype=int)
        )
        return (
            atoms,
            bond_pairs,
            np.concatenate(m1),
            np.concatenate(m2),
            names,
        )

    def _atom_masses(self, atoms, chosen: np.ndarray):
        """Masses of the chosen atoms, and how many elements were unrecognised.

        The element column is the authority; where a structure carries none, the
        *atom name* is not guessed from -- PyMOL's own reader derives an element
        when it must, and inventing a second, worse guesser here would make two
        answers to one question.
        """
        from ..analysis.elements import masses_for

        fields = atoms.dtype.names or ()
        if "element" not in fields:
            return np.zeros(int(chosen.sum()), dtype=float), int(chosen.sum())
        symbols = [str(v) for v in np.asarray(atoms["element"])[chosen]]
        return masses_for(symbols)

    def _rebuild_after_coordinate_change(self, viewer, object_id: str) -> None:
        """Re-derive everything that depends on coordinates, after moving atoms.

        The render-space positions, the backbone trace, the bond list and the
        bounding sphere are all functions of the coordinates, so a moved atom
        invalidates them together. ``set_structure`` is the one path that rebuilds
        the lot; the secondary structure is carried across it by hand, since which
        residue is a helix does not depend on where the molecule sits.
        """
        entry = viewer.objects.get(object_id)
        state = getattr(entry, "state", None)
        if state is None:
            return
        secondary = getattr(state, "secondary_structure", None)
        # Keyed by residue identity, not by position: `set_structure` derives
        # its residue list from the atoms it is given and can count a HETATM
        # peptide (a bound substrate) that the file loader did not, so a code
        # array carried across by index lands one residue off from there on
        # -- which is how `remove resn HOH` broke the cartoon's helices.
        keys_before = _residue_keys(state)

        # A detached holder, not the live state: `set_structure` begins by
        # clearing the active object's arrays, so handing it that same object
        # nulls the atoms it is about to read and it reports an unsupported type.
        class _Rebuilt:
            """The shape :meth:`set_structure` reads: an atoms array."""

        rebuilt = _Rebuilt()
        rebuilt.atoms = state.atoms
        rebuilt.xyz = np.asarray(state.atoms["xyz"], dtype=float)
        rebuilt.n_atoms = int(len(state.atoms))

        # `fit_camera=False`: this is the load path being reused to re-derive,
        # not a load. `auto_zoom` frames a *new* object, and `h_add` on a
        # residue you have zoomed into is not one.
        with viewer.activate_object(object_id):
            viewer.set_structure(rebuilt, fit_camera=False)
            if secondary is not None:
                carried = _carry_secondary_structure(secondary, keys_before, _residue_keys(viewer.active_state()))
                if carried is not None:
                    viewer.set_secondary_structure_codes(carried)
        viewer.update_view()

    # ------------------------------------------------------------------ #
    # Public API and core plumbing
    # ------------------------------------------------------------------ #
    def set_window(self, window: ViewerHost | None) -> None:
        self.window = window

    def set_message_callback(self, callback: MessageCallback | None) -> None:
        self._message_callback = callback

    def set_error_callback(self, callback: MessageCallback | None) -> None:
        self._error_callback = callback

    @contextlib.contextmanager
    def capture(self):
        """Record what the commands run inside the block say and return.

        Yields a :class:`CommandCapture`: every message, every error and every
        command's return value, in order, *as well as* passing them on to the
        callbacks -- the prompt still shows them. This is the seam an agent
        reads results through (``chimol.agent``): a command's return value
        used to reach a caller of :meth:`do` only as the text it was echoed
        as, so ``count_atoms`` answered a script with the string ``'1363'``.
        Captures nest; the innermost and every outer one see the same events.
        """
        record = CommandCapture()
        stack = self.__dict__.setdefault("_captures", [])
        stack.append(record)
        try:
            yield record
        finally:
            stack.remove(record)

    def _captured(self, kind: str, payload) -> None:
        """Hand an event to every open :meth:`capture`."""
        for record in self.__dict__.get("_captures", ()):
            record.add(kind, payload)

    def command_names(self) -> list[str]:
        """Return every registered command name and alias (for completion/help)."""
        return self._registry.names()

    # -- runtime registration (plugins) --------------------------------------
    def register_group(self, group, *, owner: str) -> None:
        """Add every ``@command`` method of *group* under *owner*.

        *group* is a :class:`~chimol.commands.registry.CommandGroup` (or any
        object carrying decorated methods); its methods stay bound to it.
        """
        self._registry.add_group(group, owner=owner)

    def register(self, fn, *, owner: str) -> None:
        """Add one ``@command``-decorated callable under *owner*."""
        self._registry.add_function(fn, owner=owner)

    def unregister(self, owner: str) -> None:
        """Remove every command *owner* registered."""
        self._registry.remove_owner(owner)

    def __getattr__(self, name: str):
        """``cmd.add_dye(...)``: a registered command reached as an attribute.

        Only for names no method provides -- the core commands are real
        methods; this is what makes a plugin's command callable the way a
        script and a test call the built-ins.
        """
        if name.startswith("_") or name in ("window", "_registry"):
            raise AttributeError(name)
        registry = self.__dict__.get("_registry")
        if registry is not None:
            spec = registry.specs.get(name.lower())
            if spec is not None:
                return spec.func
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @contextlib.contextmanager
    def progress(self, title: str, *, message: str = "", cancellable: bool = False):
        """Show the modal progress overlay for the duration of a block.

        Every command slow enough to be noticed should go through this. The
        viewport keeps drawing the previous scene while a command runs, so a
        slow one is indistinguishable from a hang -- and the reasonable
        response to a hang is to click again, which starts a second one.

        Reached through the *viewer*, not through the window, so it works on
        every host: the windows differ, the renderer is the same.

        Yields
        ------
        callable
            ``report(fraction=None, message=None)``. Safe to call when there is
            no chrome, which is the headless case.

        Notes
        -----
        The overlay is torn down in a ``finally``. A command that raises
        half-way must not leave a scrim over a viewport with nothing left to
        wait for -- that is a hang with no way out, which is worse than the one
        this exists to prevent.
        """
        overlay = self._progress_overlay()
        if overlay is None:
            yield lambda *_a, **_k: None
            return

        overlay.begin(title, message=message, cancellable=cancellable)
        self._progress_redraw()
        last = [0.0]
        try:
            def report(fraction=None, message=None):
                overlay.update(fraction, message)
                # Throttled: a frame is tens of milliseconds on a large scene,
                # and a caller reporting per item would spend the operation
                # drawing the thing that says how the operation is going.
                now = time.monotonic()
                if now - last[0] < _PROGRESS_REDRAW_INTERVAL:
                    return
                last[0] = now
                self._progress_redraw()

            yield report
        finally:
            overlay.end()
            self._progress_redraw()

    def _progress_overlay(self):
        """The chrome's progress overlay, or ``None`` when there is no chrome."""
        viewer = getattr(self.window, "viewer", None)
        if viewer is None:
            viewer = getattr(self.window, "_viewer", None)
        gui = viewer.gui
        return getattr(gui, "progress", None)

    def _progress_redraw(self) -> None:
        """Paint one frame now, so the overlay is actually seen."""
        viewer = getattr(self.window, "viewer", None) or getattr(
            self.window, "_viewer", None
        )
        renderer = viewer.renderer
        for name in ("draw_frame", "update"):
            method = getattr(renderer, name, None)
            if callable(method):
                try:
                    method()
                except Exception:  # noqa: BLE001 - a frame is not worth the command
                    pass
                return

    def do(self, line: str) -> None:
        """Execute *line*, which may hold several ``;``-separated statements.

        The line is read the way PyMOL's parser reads it (see
        :mod:`~chimol.commands.pymol_language`): an open ``python``/``skip``
        block takes the raw line, a trailing backslash continues it, ``@file``
        runs a script, and each statement is a command, an alias, or Python.
        """
        session = self._python_session()
        raw = line or ""
        if session.block is not None:
            session.feed_block(raw.rstrip("\r\n"))
            return
        text = raw.rstrip()
        if text.endswith("\\"):
            session.continued += text[:-1] + "\n"
            return
        if session.continued:
            text, session.continued = session.continued + text, ""
        line = text.strip()
        if not line:
            return

        # Script execution: '@filename' runs a text file with one command per line.
        if line.startswith("@"):
            script_path = line[1:].strip()
            if not script_path:
                self._emit_error(tr("Usage: @<script_file>"))
                return
            self._run_script_file(script_path)
            return

        for statement in self._statements(line):
            self._do_one(statement)

    def _python_session(self):
        """This command object's Python namespace and block state, made on first use."""
        session = self.__dict__.get("_python")
        if session is None:
            from .pymol_language import PythonSession  # noqa: PLC0415

            session = PythonSession(self)
            self.__dict__["_python"] = session
        return session

    def _statements(self, line: str) -> list[str]:
        """Split *line* on top-level ``;``, unless the command captures it.

        A command whose tail is taken verbatim (``mode="raw1"``/``"raw2"`` —
        ``iterate``, ``alter``, ``mdo``, …) is handed a Python expression or a
        command list of its own, and a ``;`` in there is part of the argument.
        """
        if ";" not in line:
            return [line]
        spec = self._registry.resolve(line.split(None, 1)[0].lower())
        if spec is not None and spec.mode != "normal":
            return [line]
        return split_statements(line)

    def _resolve_command(self, name: str):
        """The command *name* means: exact, alias, or an unambiguous prefix.

        A prefix never stands for a name PyMOL defines: without ``fit``, the
        prefix rule turned ``fit a, b`` into ``fitmap a, b`` -- a different
        command, run silently with the wrong meaning.
        """
        from .pymol_language import is_pymol_name  # noqa: PLC0415

        exact = self._registry.specs.get(name)
        if exact is not None:
            return exact
        if is_pymol_name(name):
            return None
        return self._registry.resolve(name)

    def _do_one(self, line: str) -> None:
        """Execute a single statement (no ``;`` handling — see :meth:`do`)."""
        from .pymol_language import (  # noqa: PLC0415
            is_pymol_name, looks_like_python, pymol_keyword, usage,
        )

        session = self._python_session()
        head_rest = line.split(None, 1)
        name = head_rest[0].lower()
        rest = head_rest[1] if len(head_rest) > 1 else ""

        if line.startswith("/"):
            session.run(line[1:].strip())
            self._notify_command(line)
            return
        if name in ("python", "skip") and not self._registry.specs.get(name):
            sentinel = rest.strip() or f"{name} end"
            if name == "python" and rest.strip() == "end" or name == "skip" and rest.strip() == "end":
                return  # a stray terminator, as PyMOL ignores it
            session.open_block("python" if name == "python" else "skip", sentinel)
            return
        if looks_like_python(line, head_rest[0]):
            session.run(line)
            self._notify_command(line)
            return

        spec = self._resolve_command(name)
        if spec is None:
            first = head_rest[0].split("(", 1)[0].split(".", 1)[0]
            if not is_pymol_name(name) and session.run(line, fallback_for=first):
                self._notify_command(line)
                return
            self._emit_error(self._unknown_command(name))
            return

        try:
            pairs = tokenize(rest, spec.mode)
            if pairs == [(None, "?")]:
                self._emit_message(usage(spec))
                return
            keyword = pymol_keyword(spec)
            if keyword is not None:
                pairs = pymol_pairs(pairs, keyword, spec.func, spec.name)
            with _one_command_deeper():
                result = bind_and_call(spec.func, pairs)
        except CommandError as exc:
            self._emit_error(f"{spec.name}: {exc}")
            return
        except Exception as exc:
            self._emit_error(tr("Error in command '{name}': {exc}").format(name=spec.name, exc=exc))
            return

        if result is not None:
            # The value itself, before it is flattened into a log line: an
            # open `capture()` (an agent, a script runner) wants the 464
            # floats, not their summary.
            self._captured("value", (spec.name, result))
            if spec.echo:
                self._emit_message(_summarise_result(result))

        # Every route through this viewer ends here -- a menu entry, a toolbar
        # button and a typed line all arrive as one command -- which is what
        # makes this the place a guided tour watches. A tour step waiting for
        # `fetch EMD-3061` is then satisfied whichever way the user got there.
        self._notify_command(line)

    @command("alias", mode="raw1")
    def alias(self, name: str = "", command: str = "") -> None:
        """Make *name* a command that runs the command line *command* (PyMOL ``alias``).

        ``alias go, hide everything; show cartoon; orient`` -- the rest of the
        line is taken verbatim, ``;`` included, and runs through :meth:`do`
        each time, so an alias may use anything a typed line may.
        """
        name = str(name).strip()
        if not name or not str(command).strip():
            raise CommandError(tr("usage: alias name, command-line"))
        line = str(command).strip()

        def run_alias() -> None:
            self.do(line)

        # PyMOL's alias writes the keyword table unconditionally: a second
        # `alias` replaces the first, and an alias may shadow a command.
        self._registry.replace_spec(
            CommandSpec(name=name.lower(), func=run_alias, mode="normal",
                        doc=f"alias for: {line}", pymol=False),
            owner="user",
        )

    @command("run")
    def run(self, filename: str = "", namespace: str = "global") -> None:
        """Run a Python file, or a command script (PyMOL ``run``).

        A ``.py``/``.pym`` file executes in the namespace typed Python lines
        share, where ``cmd`` is bound the PyMOL way; a ``.pml`` runs as ``@``
        does. ``namespace`` is accepted for PyMOL's spelling; every choice uses
        that one namespace.
        """
        path = Path(self._unquote_name(str(filename))).expanduser()
        if not str(filename).strip():
            raise CommandError(tr("usage: run filename"))
        if not path.is_file():
            raise CommandError(tr("no such file: {path}").format(path=path))
        if path.suffix.lower() not in (".py", ".pym"):
            self._run_script_file(str(path))
            return
        session = self._python_session()
        previous = session.namespace.get("__file__")
        session.namespace["__file__"] = str(path)
        try:
            session.run(path.read_text(encoding="utf-8"))
        finally:
            if previous is None:
                session.namespace.pop("__file__", None)
            else:
                session.namespace["__file__"] = previous

    def _unknown_command(self, name: str) -> str:
        """What to say about a name this session does not have.

        "Not implemented" is true and useless. Two things are worth saying and
        both are cheap: what it might have been meant to be, and -- when the
        name is one a *plugin* provides -- that plugins can be reloaded. The
        report this exists for was a command added to a plugin an hour into a
        running session: it was implemented, in the file on disk, and the
        message gave no hint that the session was simply older than the code.
        """
        import difflib  # noqa: PLC0415

        known = sorted(self._registry.names())
        near = difflib.get_close_matches(name, known, n=3, cutoff=0.6)
        if not near:
            near = [one for one in known if one.startswith(name[:3])][:3]
        message = tr(
            "Command '{name}' is unknown."
        ).format(name=name)
        if near:
            message += " " + tr("Did you mean: {names}?").format(names=", ".join(near))
        loaded = getattr(getattr(self, "plugins", None), "loaded", None)
        if loaded:
            message += " " + tr(
                "Plugins loaded: {plugins}. `plugins reload` re-imports them, which is "
                "what a chimol updated since this session started needs."
            ).format(plugins=", ".join(sorted(loaded)))
        return message

    def add_command_observer(self, callback) -> None:
        """Call *callback* with every command line that ran without erroring.

        Used by the guided tour. Kept as a list rather than a single slot so a
        second observer -- a macro recorder, say -- does not silently displace
        the first.
        """
        observers = getattr(self, "_command_observers", None)
        if observers is None:
            observers = []
            self._command_observers = observers
        if callback not in observers:
            observers.append(callback)

    def remove_command_observer(self, callback) -> None:
        """Stop calling *callback*. Unknown callbacks are ignored."""
        observers = getattr(self, "_command_observers", None) or []
        if callback in observers:
            observers.remove(callback)

    def _notify_command(self, line: str) -> None:
        """Tell the observers that *line* ran.

        An observer that raises is dropped rather than allowed to break the
        command that triggered it: watching commands is a convenience, and a
        broken watcher must not make the viewer unusable.
        """
        for callback in list(getattr(self, "_command_observers", None) or []):
            try:
                callback(line)
            except Exception:  # noqa: BLE001
                self.remove_command_observer(callback)
        bus = getattr(getattr(self.window, "viewer", None), "bus", None) if self.window is not None else None
        if bus is not None:
            bus.publish("command.executed", line)

    def _run_script_file(self, path: str) -> None:
        """Execute a simple cmd script file, one command per non-empty line.

        Lines starting with '#' are treated as comments and skipped. This is
        PyMOL's ``@script.pml``: commands, Python lines, ``python``/``python end``
        blocks (read raw, so indentation survives), ``\\`` continuations, the
        ``_ `` echo prefix and ``abort``.

        While the script runs, its directory is pushed onto
        :attr:`_script_dirs`, so commands that open files -- ``load`` above all
        -- can resolve a bare name against the script's own folder first. That
        is what lets a shipped example run from any working directory: the
        script's `load example.fps.json` finds the file *beside the script*,
        the way a shell script's `$0` knows where it lives. Nested scripts
        stack, so one demo calling another keeps both directories.
        """
        try:
            p = Path(path).expanduser()
        except Exception as exc:
            self._emit_error(tr("Invalid script path {path!r}: {exc}").format(path=path, exc=exc))
            return

        if not p.exists():
            self._emit_error(tr("Script file not found: {p}").format(p=p))
            return

        self._script_dirs.append(str(p.resolve().parent))
        session = self._python_session()
        try:
            with p.open("rt", encoding="utf-8") as fh:
                for raw in fh:
                    raw = raw.rstrip("\r\n")
                    if session.block is not None:
                        self.do(raw)  # a block keeps its indentation and blank lines
                        continue
                    line = raw.strip()
                    if not line or line.startswith("#"):
                        continue
                    # PyMOL's `_ ` prefix only silences the echo.
                    if line.startswith("_ ") or line == "_":
                        line = line[2:]
                    if line.split(None, 1)[0].lower() == "abort":
                        break
                    self.do(raw if raw.rstrip().endswith("\\") else line)
        except Exception as exc:
            self._emit_error(tr("Failed to run script {p!s}: {exc}").format(p=p, exc=exc))
        finally:
            self._script_dirs.pop()

    # ------------------------------------------------------------------ #
    # Shared helpers
    # ------------------------------------------------------------------ #
    def _require_window_and_viewer(self):
        window = self.window
        if window is None:
            self._emit_error(tr("No viewer window is attached"))
            return None, None
        viewer = getattr(window, "viewer", None)
        if viewer is None:
            self._emit_error(tr("Attached window has no 'viewer' attribute"))
            return window, None
        return window, viewer

    @staticmethod
    def _unquote_name(name: str) -> str:
        """Strip the quotes a name may arrive in.

        A name that is not a bare identifier -- an EMDB map is called
        `EMD-3061`, and the hyphen is the selection grammar's range operator --
        has to be quoted to survive the parser. The commands that look an object
        up **by name** never reach the parser, so they see the quotes and match
        nothing: `zoom "EMD-3061"` reported *matched no atoms* about an object
        that was right there.
        """
        text = (name or "").strip()
        if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
            return text[1:-1]
        return text

    def _find_object_by_name(self, viewer, name: str) -> dict | None:
        target = self._unquote_name(name).lower()
        if not target:
            return None
        try:
            objects = viewer.list_objects()
        except Exception:
            return None
        for obj in objects:
            obj_id = str(obj.get("id", ""))
            obj_name = str(obj.get("name", ""))
            if not obj_id and not obj_name:
                continue
            if target == obj_id.lower() or target == obj_name.lower():
                return obj
        return None

    def _emit_message(self, text: str) -> None:
        self._captured("message", text)
        callback = self._message_callback
        if callback is not None:
            callback(text)

    def _emit_error(self, text: str) -> None:
        self._captured("error", text)
        callback = self._error_callback or self._message_callback
        if callback is not None:
            callback(text)

    # ------------------------------------------------------------------ #
    # Common commands
    # ------------------------------------------------------------------ #
    @command("help", aliases=("?",))
    def help(self, command: str = "") -> str:
        """Show available commands, or the help for one, in the info panel.

        Into the **info panel** rather than only the prompt's feedback line,
        which shows one line at a time: the command list is over a hundred
        names and a docstring is a paragraph, so the answer scrolled straight
        past. The panel holds it and scrolls, and the text is still returned so
        a script or the console sees it too.
        """
        if not command:
            names = self._registry.names()
            # Hand the panel the names *and* their summaries, so its filter can
            # search what a command does as well as what it is called.
            items = []
            for one in sorted(names):
                spec = self._registry.resolve(one)
                items.append((one, translated_summary(spec.doc) if spec else ""))
            if self._show_listing_in_info_panel(tr("Commands"), items):
                return tr("Commands ({count})").format(count=len(names))
            text = tr("Commands ({count}):").format(count=len(names)) + "\n\n" + "\n".join(
                "  " + line for line in self._columns(names)
            )
        else:
            spec = self._registry.resolve(command.lower())
            if spec is None:
                text = tr("No help available for unknown command: {command}").format(command=command)
            elif not spec.doc:
                text = tr("No detailed help available for '{name}'").format(name=spec.name)
            else:
                text = (tr("Help for '{name}':").format(name=spec.name) + "\n" + "-" * 20 + "\n"
                        + translated_doc(spec.doc))
        self._show_in_info_panel(text)
        return text

    @command("keys", aliases=("keybindings",))
    def keys(self) -> str:
        """Show the single-key viewport shortcuts, pinned in the info overlay.

        The same overlay ``help`` uses, and for the same reason: this is a
        table to read, not a line of feedback. Every row comes from
        ``chimol.ui.input.keybindings``, so it lists what the viewer will actually do
        rather than what a docstring once said -- rebind a key in the settings
        panel (or ``set keys.<action>, <key>``) and this reflects it.

        The overlay opens **pinned**: it stays floating while the keys are
        being tried in the view, because a reference that vanishes the moment
        you click the scene is a reference you cannot use. Escape, or the pin
        box in the panel's corner, puts it away.
        """
        from ..ui.input.keybindings import bindings, conflicts  # noqa: PLC0415

        rows = bindings()
        width = max((len(one.action) for one in rows), default=0)
        # Prose, not `_show_listing_in_info_panel`. A listing lays its entries
        # out in columns and shows only their first element, which is right
        # for the hundred-odd command names it was built for and wrong here:
        # it dropped every description, and "what does this key do" is the
        # entire question this overlay answers. Six rows also do not need the
        # filter a listing brings. Caught by rendering it and looking.
        lines = [
            f"  {(one.key or '-'):>3}   {one.action.ljust(width)}   {tr(one.label)}"
            for one in rows
        ]
        for key, actions in sorted(conflicts().items()):
            lines.append(
                f"  {key:>3}   {tr('(conflict)').ljust(width)}   "
                + tr("bound to {actions} -- the first wins; change one in Settings").format(
                    actions=", ".join(sorted(actions)))
            )
        lines.append("")
        lines.append("  " + tr("Rebind under Settings (keys.*), or: set keys.<action>, <key>"))
        lines.append("  " + tr("An empty value unbinds."))
        text = tr("Keyboard bindings:") + "\n" + "-" * 20 + "\n" + "\n".join(lines)
        self._show_in_info_panel(text, pin=True)
        return text

    @command("log", aliases=("logs",))
    def log(self, count: str = "") -> str:
        """Show the viewer's recent log, pinned in the info overlay.

        The same overlay ``help`` and ``keys`` use, and for the same reason:
        a log is a *page* to read backwards from the end, not a line of
        feedback. The lines are the session's own -- an in-memory tail, so
        this works identically where no log file can exist (the browser) and
        where one rotates on disk; the file, when there is one, holds the
        same lines for after the session closes.

        The overlay opens **pinned**, like ``keys``: a log is read while
        doing things to the view, and one that vanishes on the first click
        in the scene is useless for exactly that.

        Parameters
        ----------
        count : str, optional
            How many lines from the end. Defaults to the last 200.
        """
        from ..core.settings.logging import recent_lines  # noqa: PLC0415

        try:
            wanted = max(int(str(count).strip()), 1)
        except ValueError:
            wanted = 200
        lines = recent_lines(wanted)
        body = ("\n".join("  " + line for line in lines) if lines
                else "  " + tr("(nothing logged yet)"))
        text = (
            tr("chimol log (last {count} lines):").format(count=len(lines)) + "\n"
            + "-" * 20 + "\n" + body
        )
        self._show_in_info_panel(text, pin=True)
        return text

    @staticmethod
    def _columns(names, per_row: int = 3) -> list[str]:
        """Lay names out in even columns, so a long list stays readable."""
        ordered = sorted(names)
        width = max((len(n) for n in ordered), default=0) + 2
        return [
            "".join(n.ljust(width) for n in ordered[i:i + per_row])
            for i in range(0, len(ordered), per_row)
        ]

    def _show_listing_in_info_panel(self, title: str, items, pin: bool = False) -> bool:
        """Put a *filterable* listing in the info panel. False without one.

        Distinct from :meth:`_show_in_info_panel`, which takes finished text: a
        listing keeps its items, so the panel can re-lay them as the user types
        into its filter. Falls back to the plain text when the renderer draws no
        chrome (a script, the console, the headless sink).

        Parameters
        ----------
        title : str
            The listing's heading.
        items : iterable of (str, str)
            ``(name, description)`` pairs.
        pin : bool, optional
            Open the panel pinned, so a click in the scene does not put it
            away. For a reference the reader keeps beside the view; an answer
            they glance at once stays unpinned.
        """
        viewer = getattr(self.window, "viewer", None)
        gui = viewer.gui
        setter = getattr(gui, "set_info_listing", None)
        if not callable(setter):
            return False
        try:
            setter(title, items)
            viewer.set_system_info_visible(True)
            if gui is not None:
                gui.info_pinned = bool(pin)
        except Exception:
            return False
        return True

    def _show_in_info_panel(self, text: str, pin: bool = False) -> bool:
        """Put *text* in the info panel and open it. False without a viewer.

        Parameters
        ----------
        text : str
            The prose to show.
        pin : bool, optional
            Open the panel pinned, so a click in the scene does not put it
            away -- see :meth:`_show_listing_in_info_panel`.
        """
        viewer = getattr(self.window, "viewer", None)
        setter = getattr(viewer, "set_system_info_text", None)
        if not callable(setter):
            return False
        try:
            # Prose replaces a listing, and has to say so: the listing owns the
            # panel's text while it is active.
            gui = viewer.gui
            clear = getattr(gui, "clear_info_listing", None)
            if callable(clear):
                clear()
            setter(str(text))
            viewer.set_system_info_visible(True)
            if gui is not None:
                gui.info_pinned = bool(pin)
        except Exception:
            return False
        return True

    @command("quit", aliases=("exit",))
    def quit(self) -> None:
        """Close the viewer window."""
        window = self.window
        if window is None:
            return
        try:
            window.close()
        except Exception:
            pass
