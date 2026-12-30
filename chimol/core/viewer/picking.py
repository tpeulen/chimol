"""Viewer: the picking methods (a mixin; see viewer.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    CONTROL_MODIFIER,
    SceneObject,
    _DISPLAY_CONFIG,
    _get_picking_module,
    logger,
    np,
)
from ._surface import Base


class PickingMixin(Base):
    def _pick_surface(self):
        """What screen-space picking projects through.

        Returns
        -------
        object or None
            The renderer, when it can project. "Is there a window?" would be
            the wrong question: a windowless backend that can project is
            perfectly good for a picker.
        """
        renderer = self.renderer
        if renderer is None:
            return None
        return renderer if callable(getattr(renderer, "project_to_screen", None)) else None
    def _close_window(self) -> None:
        """Close the containing window, if there is one to close."""
        w = self.window()
        if w is not None:
            try:
                w.close()
            except Exception:
                pass
    def handle_key_event(self, ev) -> bool:
        """Run whatever single-key shortcut ``ev`` is bound to.

        The bindings are **not** written here. ``chimol.ui.input.keybindings`` holds the
        table of actions and what each one is for, and the key on each is a
        display setting like any other (``keys.*``), so the same information
        reaches the ``keys`` overlay and the settings panel without being
        typed out three times. This method is only the half that knows how to
        *perform* an action.

        Returns
        -------
        bool
            Whether the key was consumed.
        """
        from ...ui.input.keybindings import action_for_key  # noqa: PLC0415

        try:
            ch = ev.text()
        except Exception:
            return False

        action = action_for_key(ch)
        if action is None:
            return False

        # Kept beside the table rather than inside it: `keybindings` is
        # deliberately free of any viewer, so it can be read by the overlay and
        # the settings panel in hosts that have no `Viewer` at all.
        runners = {
            "cartoon": lambda: self.set_representation("cartoon"),
            "ca_trace": lambda: self.set_representation("ca_trace"),
            "atoms": lambda: self.set_representation("atoms"),
            "dots": self.toggle_dots,
            "sidechains": self.toggle_sidechains,
            "close": self._close_window,
            # Vaa3D's volume keys: no-ops — returning False —
            # when no `.tomo.pto` is open, so the keys stay free for
            # whatever else wants them.
            "slice_down": lambda: self.step_volume_slice(2, -1),
            "slice_up": lambda: self.step_volume_slice(2, 1),
            "volume_slices": lambda: self.set_volume_render_mode("slices"),
            "volume_mip": lambda: self.set_volume_render_mode("mip"),
            "volume_composite": lambda: self.set_volume_render_mode(
                "composite"),
        }
        runner = runners.get(action)
        if runner is None:
            # An action a plugin bound runs its command line through the chrome.
            from ...ui.input.keybindings import command_for  # noqa: PLC0415

            line = command_for(action)
            run = getattr(self.gui, "_run_command", None) if line else None
            if line and callable(run):
                run(line)
                return True
            # A bound action with nothing to run is a table that has grown a
            # row this method has not caught up with -- say so rather than
            # swallowing the key, or the shortcut looks broken from outside.
            logger.warning("chimol: no handler for key action %r", action)
            return False
        runner()
        return True
    def handle_mouse_click(self, ev, action: str | None = None) -> None:
        """Handle a mouse-click in the GL view for atom picking.

        A left-click near an atom picks it and toggles its residue in and out
        of the selection -- PyMOL's ``+/-``, the single-left action of both the
        viewing and selecting modes. Clicking in empty space deactivates the
        selection, as PyMOL does ("left-clicking away from any atom should
        deactivate the selection" -- ``mouse:selecting``): with nothing picked
        there is nothing to toggle, so ``+/-`` and ``sele`` clear instead.
        Updates both atom and residue selection states.
        """
        atom_indices = []
        residue_indices = []
        mods = None
        # `_gl_enabled` was the gate here and **no code has ever set it**: the
        # `getattr` default made every click skip the whole picking block, on
        # top of the projection below raising. Two independent reasons the
        # viewport could not select anything. What actually has to hold is that
        # there is a widget able to project.
        surface = self._pick_surface()
        if surface is not None:
            picking_mod = _get_picking_module()
            try:
                sel_cfg = _DISPLAY_CONFIG.get("selection", {})
            except Exception:
                sel_cfg = {}
            try:
                radius_px = float(sel_cfg.get("click_radius_px", 8.0))
            except Exception:
                radius_px = 8.0
            if not np.isfinite(radius_px) or radius_px <= 0.0:
                radius_px = 8.0

            try:
                mods = ev.modifiers()
            except Exception:
                mods = None

            picked_atom_idx = None
            if picking_mod is not None and self._all_atom_coords is not None:
                try:
                    picked_atom_idx = picking_mod.pick_atom_from_click(
                        self._all_atom_coords,
                        surface,
                        ev,
                        radius_px,
                        # PyMOL's `mask`: these atoms are not selectable, which
                        # is how a click stops reaching the molecule behind.
                        unpickable=self._masked_mask,
                    )
                except Exception:
                    picked_atom_idx = None

            # A wizard that collects atoms -- the measurement one -- gets the
            # pick before the selection does, and a truthy return means it
            # consumed the click. The hook is a plain callable rather than a
            # wizard reference on purpose: this class knows nothing about
            # wizards, and clicking to measure must not also toggle the residue
            # in and out of `sele`, which is what PyMOL's wizard does too.
            #
            # A wizard may ask for **scene-wide** picks (`_wizard_pick_all`):
            # measuring a FRET distance means clicking a dye's mean bead in
            # one object and an atom in another, and the ordinary pick only
            # searches the active object. Other visible objects are tried in
            # turn -- active first -- and the address handed to the hook is
            # ``<object id>:<atom index>``. The first object with an atom
            # under the cursor wins, which in a cloud of one 2.5 A bead
            # surrounded by empty space is the bead.
            if picked_atom_idx is not None:
                hook = getattr(self, "_wizard_pick", None)
                if callable(hook):
                    try:
                        consumed = bool(hook(int(picked_atom_idx)))
                    except Exception:
                        consumed = False
                    if consumed:
                        return
            elif getattr(self, "_wizard_pick_all", False):
                hook = getattr(self, "_wizard_pick", None)
                if callable(hook) and picking_mod is not None:
                    for oid, entry in self.objects.items():
                        if oid == self.get_active_object_id() or not entry.visible:
                            continue
                        with self.activate_object(oid):
                            if self._all_atom_coords is None:
                                continue
                            try:
                                other_idx = picking_mod.pick_atom_from_click(
                                    self._all_atom_coords,
                                    surface,
                                    ev,
                                    radius_px,
                                    unpickable=self._masked_mask,
                                )
                            except Exception:
                                other_idx = None
                        if other_idx is not None:
                            try:
                                if hook(f"{oid}:{int(other_idx)}"):
                                    return
                            except Exception:
                                return

            # Fallback for regular selection when active object had no hit:
            # check other visible objects so clicking a molecule activates and selects it
            if picked_atom_idx is None and picking_mod is not None:
                for oid, entry in self.objects.items():
                    if oid == self.get_active_object_id() or not entry.visible:
                        continue
                    with self.activate_object(oid):
                        if self._all_atom_coords is None:
                            continue
                        try:
                            cand_idx = picking_mod.pick_atom_from_click(
                                self._all_atom_coords,
                                surface,
                                ev,
                                radius_px,
                                unpickable=self._masked_mask,
                            )
                        except Exception:
                            cand_idx = None
                    if cand_idx is not None:
                        self.set_active_object(oid)
                        picked_atom_idx = cand_idx
                        break

            if picked_atom_idx is not None:
                atom_indices = [picked_atom_idx]
                # The selection *level* decides how far the pick spreads --
                # PyMOL's `mouse_selection_mode`, the word in the block's
                # "Selecting" row. `Atoms` keeps the pick itself; the coarser
                # levels grow it to the residue, the chain or the object.
                residue_indices = self._residues_for_pick(picked_atom_idx)
            # No atom picked. PyMOL's default left click is `+/-`, which toggles
            # the *picked* residue -- with nothing picked there is nothing to
            # toggle, and PyMOL deactivates the selection instead ("left-clicking
            # away from any atom should deactivate the selection"). `sele` (set)
            # on nothing is the same empty set. `pkat` is an editing pick that
            # highlights but never owns the selection, so it leaves it alone.
            if not residue_indices and not atom_indices:
                if action in ("+/-", "sele"):
                    try:
                        self._apply_selection_indices([], mods, mode="set")
                    except Exception:
                        pass
                try:
                    self.atomSelectionChanged.emit([])
                except Exception:
                    pass
                if action in ("+/-", "sele") and self._coords is not None:
                    try:
                        self.update_view()
                    except Exception:
                        pass
                return

        try:
            self.atomSelectionChanged.emit(atom_indices)
        except Exception:
            pass

        # `Orig` is not a selection at all: it moves the point the camera turns
        # about to the atom under the cursor, which is how PyMOL re-centres a
        # rotation without typing anything. The cell was in the block on screen
        # and wired to nothing, so ctrl-shift-middle silently did nothing.
        if action == "orig" and atom_indices:
            try:
                raw = self._atoms["xyz"][atom_indices[0]]
            except Exception:
                raw = None
            if raw is not None:
                try:
                    self.set_rotation_origin(np.asarray(raw, dtype=float))
                except Exception:
                    pass
            return

        # The action, not the modifier, carries the meaning -- PyMOL's cells:
        #   +/-   -- the clicked residue toggles in/out of the selection
        #   Sele  -- the clicked residue becomes the selection
        #   PkAt  -- editing pick: highlight only, the selection is untouched
        mode = {
            "sele": "set",
            "+/-": "toggle",
            "pkat": "pick",
            # PyMOL's `pk1` names one atom for an editing command to act on.
            # There is no bond editing here, so what survives of it is the
            # highlight -- the same "pick, but the selection is not yours"
            # that `pkat` gets.
            "pk1": "pick",
            # A box action that was clicked rather than dragged is the same
            # operation on one atom -- see the release handler in `wgpu_view`.
            "+box": "add",
            "-box": "subtract",
        }.get(action, "toggle")
        try:
            if getattr(self, "selection_mode", "Residues") == "Atoms":
                # The click's operation applies to the *atoms*; the residue
                # list is then **set** to whatever those atoms occupy. It
                # cannot take the operation as well -- toggling the last
                # selected atom out of a residue has to take the residue with
                # it, and a toggle on the residue list would put it back.
                self._apply_atom_selection(atom_indices, mode=mode)
                self._apply_selection_indices(
                    self._residues_holding_selected_atoms(residue_indices),
                    mods,
                    mode="set",
                )
                self.refresh_selection_highlight()
                return
            # Redraws itself when the selection actually changed.
            self._apply_selection_indices(residue_indices, mods, mode=mode)
        except Exception:
            pass
    def selection_is_visible(self) -> bool:
        """Whether the current selection's atoms are drawn, in any object.

        What the object list's ``sele`` eye reads back. The row needs a state,
        or its next click repeats the last one -- which is what happened when
        the eye first learned to hide a selection: it hid, and clicking again
        hid the same atoms a second time instead of bringing them back.

        True when **nothing is selected**, so an empty selection shows an open
        eye rather than a shut one: there is nothing hidden to report.

        Returns
        -------
        bool
            False only when every selected atom, in every object that holds
            one, is hidden.
        """
        selected_any = False
        for entry in (getattr(self, "objects", None) or {}).values():
            state = getattr(entry, "state", None)
            residues = getattr(state, "selected_residues", None)
            if not residues:
                continue
            selected_any = True
            hidden = getattr(state, "hidden_mask", None)
            if hidden is None:
                return True
            with self.activate_object(str(getattr(entry, "id", "") or "")):
                per_atom = self._atom_residue_indices()
            if per_atom is None:
                return True
            wanted = np.isin(per_atom, np.asarray(list(residues), dtype=int))
            hidden_arr = np.asarray(hidden, dtype=bool)
            if len(hidden_arr) != len(wanted):
                return True
            if not hidden_arr[wanted].all():
                return True
        return not selected_any
    def _residues_holding_selected_atoms(self, fallback) -> list[int]:
        """Residue indices the atom-level selection currently touches.

        The residue list has to be *set* to these rather than merged with the
        click, because taking the last selected atom out of a residue has to
        take the residue out too -- and the click's own operation, applied to
        the residue list, would put it back.
        """
        chosen = getattr(self, "_selected_atoms", None)
        if not chosen:
            return []
        per_atom = self._atom_residue_indices()
        if per_atom is None:
            return list(fallback)
        try:
            hit = np.unique(per_atom[np.asarray(chosen, dtype=int)])
            return [int(i) for i in hit if i >= 0]
        except Exception:
            return list(fallback)
    def set_selection_level(self, level: str) -> None:
        """Set what a viewport click selects. PyMOL's ``mouse_selection_mode``.

        Parameters
        ----------
        level : str
            ``"Atoms"``, ``"Residues"``, ``"Chains"`` or ``"Objects"``; PyMOL's
            numbering is accepted too. Anything else falls back to
            ``"Residues"``.
        """
        from ...ui.input.mouse_modes import normalize_selection_level

        self.selection_mode = normalize_selection_level(level)
        # Atom-level marks mean nothing at a coarser level, and leaving them
        # behind would draw a selection the residue list does not agree with.
        if self.selection_mode != "Atoms" and self._selected_atoms:
            self._selected_atoms = []
            try:
                self.refresh_selection_highlight()
            except Exception:
                pass
    def _atom_residue_indices(self) -> np.ndarray | None:
        """Index into ``_residue_ids`` for each atom, keyed on chain *and* id.

        A residue id is **not unique across chains** -- 1RTD has eight chains
        numbering from 1 -- so matching atoms to a residue on ``res_id`` alone
        pulls in every chain's copy. Measured on 1RTD: selecting one residue
        marked 104 atoms rather than 13, and one picked *atom* mapped back to
        eight residues. The chain is the missing half of the key, and
        ``_residue_chain_ids`` carries it alongside ``_residue_ids``.

        Returns ``None`` when the object has no residue table, or when an atom
        cannot be placed -- callers keep their id-only behaviour then, which is
        right for a single-chain object where the two agree anyway.
        """
        cached = self._atom_res_index
        if cached is not None:
            return cached

        res_ids = self._all_atom_res_ids
        residue_ids = self._residue_ids
        if res_ids is None or residue_ids is None:
            return None
        try:
            atom_res = np.asarray(res_ids, dtype=np.int64)
            res_key = np.asarray(residue_ids, dtype=np.int64)
        except Exception:
            return None

        atom_chains = None
        atoms = self._atom_rows_of_object()
        if atoms is not None and "chain" in (atoms.dtype.names or ()):
            atom_chains = np.asarray(atoms["chain"]).astype(str)
        res_chains = getattr(self, "_residue_chain_ids", None)

        if atom_chains is not None and res_chains is not None:
            try:
                res_chains = np.asarray(res_chains).astype(str)
                if len(atom_chains) == len(atom_res) and len(res_chains) == len(res_key):
                    # One integer key per (chain, residue) pair, so the lookup
                    # stays a searchsorted rather than a Python dict over
                    # tens of thousands of atoms.
                    codes, inverse = np.unique(
                        np.concatenate([atom_chains, res_chains]),
                        return_inverse=True,
                    )
                    span = int(max(atom_res.max(), res_key.max())) + 1
                    atom_key = inverse[: len(atom_chains)] * span + atom_res
                    res_full = inverse[len(atom_chains):] * span + res_key
                else:
                    atom_key, res_full = atom_res, res_key
            except Exception:
                atom_key, res_full = atom_res, res_key
        else:
            atom_key, res_full = atom_res, res_key

        try:
            order = np.argsort(res_full, kind="stable")
            sorted_keys = res_full[order]
            slot = np.searchsorted(sorted_keys, atom_key)
            slot = np.clip(slot, 0, len(sorted_keys) - 1)
            out = order[slot]
            # An atom whose residue is not in the table -- a ligand where the
            # trace is protein-only -- must not silently borrow its neighbour's.
            out = np.where(sorted_keys[slot] == atom_key, out, -1)
            # Cached: this is O(n log n) over *every* atom and was recomputed on
            # every selection refresh and every pick. On a 234k-atom integrative
            # model that is a per-click cost, and it cannot change without the
            # structure changing -- which is where it is cleared.
            result = out.astype(int)
            self._atom_res_index = result
            return result
        except Exception:
            return None
    def _atom_rows_of_object(self) -> np.ndarray | None:
        """The active object's atom table, or ``None`` when it has none."""
        entry = self.objects.get(self.get_active_object_id())
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        if atoms is None or not len(atoms):
            return None
        return atoms
    def _residues_for_pick(self, atom_index: int) -> list[int]:
        """Residue indices a pick selects, given the current level.

        ``Atoms`` still returns the picked atom's own residue: the residue list
        is what the sequence strip, ``sele`` and the object panel read, so it
        has to stay consistent -- the finer set lives in ``_selected_atoms``
        beside it, and only the markers and ``sele``'s atom expression use it.
        """
        res_ids = self._all_atom_res_ids
        residue_ids = self._residue_ids
        if res_ids is None or residue_ids is None:
            return []
        try:
            residue_ids = np.asarray(residue_ids, dtype=int)
            res_ids = np.asarray(res_ids, dtype=int)
            picked_res = int(res_ids[atom_index])
        except Exception:
            return []

        level = getattr(self, "selection_mode", "Residues")
        if level == "Objects":
            return [int(i) for i in range(len(residue_ids))]

        per_atom = self._atom_residue_indices()

        if level == "Chains":
            atoms = self._atom_rows_of_object()
            if atoms is not None and "chain" in (atoms.dtype.names or ()):
                try:
                    chains = np.asarray(atoms["chain"]).astype(str)
                    wanted = str(chains[atom_index])
                    res_chains = getattr(self, "_residue_chain_ids", None)
                    if res_chains is not None and len(res_chains) == len(residue_ids):
                        # The residue table names its own chains, so the answer
                        # is a straight comparison -- no going through residue
                        # ids, which repeat across chains.
                        chosen = np.asarray(res_chains).astype(str) == wanted
                        return [int(i) for i in np.nonzero(chosen)[0]]
                    if per_atom is not None:
                        hit = np.unique(per_atom[chains == wanted])
                        return [int(i) for i in hit if i >= 0]
                except Exception:
                    pass
            # No chain column: a chain is the whole object, which is the
            # honest answer rather than silently selecting one residue.
            return [int(i) for i in range(len(residue_ids))]

        if per_atom is not None:
            try:
                index = int(per_atom[atom_index])
            except Exception:
                index = -1
            if index >= 0:
                return [index]
        matches = np.nonzero(residue_ids == picked_res)[0]
        return [int(matches[0])] if len(matches) else []
    def _apply_atom_selection(self, atom_indices, mode=None) -> None:
        """Merge picked *atoms* into the fine-grained selection.

        The same four operations as :meth:`_apply_selection_indices`, over atom
        indices. Only the ``Atoms`` level writes here.
        """
        try:
            wanted = {int(i) for i in atom_indices if int(i) >= 0}
        except Exception:
            wanted = set()
        current = {int(i) for i in getattr(self, "_selected_atoms", []) or []}
        if mode == "toggle":
            merged = current.symmetric_difference(wanted)
        elif mode == "add":
            merged = current | wanted
        elif mode == "subtract":
            merged = current - wanted
        elif wanted:
            merged = set(wanted)
        else:
            merged = set()
        self._selected_atoms = sorted(merged)
    def _apply_selection_indices(self, indices, modifiers=None, mode=None) -> None:
        """Merge ``indices`` into the selection the way PyMOL's mouse does.

        PyMOL's selection mouse has four operations, named by the action codes
        in its mode matrix, and the whole point of matching it is that the
        modifier does not carry the meaning -- the *action* does:

        * ``+/-``      -- ``toggle``: the clicked atoms switch state.
        * ``+Box``     -- ``add``: the rectangle joins the selection.
        * ``-Box``     -- ``subtract``: the rectangle leaves the selection.
        * ``Sele``     -- ``set``: the rectangle becomes the selection.
        * ``PkAt``     -- ``pick``: like ``set``; editing-mode pick highlights.

        ``mode=None`` keeps the old single-click behaviour (a plain click
        replaces, ctrl toggles) for callers that predate the action wiring.
        """
        try:
            mods = modifiers
            ctrl = bool(mods & CONTROL_MODIFIER) if mods is not None else False
        except Exception:
            ctrl = False

        try:
            idx_list = [int(i) for i in list(indices)]
        except Exception:
            idx_list = []

        current = set(
            int(i) for i in getattr(self, "_selected_residues", []) if int(i) >= 0
        )
        region = set(i for i in idx_list if i >= 0)

        if mode == "toggle":
            new_sel = sorted(current.symmetric_difference(region))
        elif mode == "add":
            new_sel = sorted(current | region)
        elif mode == "subtract":
            new_sel = sorted(current - region)
        elif idx_list:
            # mode is None (legacy) or "set"
            if ctrl:
                new_sel = sorted(current.symmetric_difference(region))
            else:
                new_sel = sorted(region)
        else:
            # An explicit "set" with nothing to select clears; a legacy call
            # with no indices clears too.
            new_sel = []

        previous = sorted(current)
        self._selected_residues = new_sel
        selection = list(self._selected_residues)
        try:
            self.residueSelectionChanged.emit(selection)
        except Exception:
            pass
        try:
            self.objectResidueSelectionChanged.emit(self.get_active_object_id(), selection)
        except Exception:
            pass
        self.bus.publish("selection.changed", {
            "object_id": self.get_active_object_id(), "residues": selection,
            "atoms": list(getattr(self, "_selected_atoms", None) or []),
        })
        # Redraw here, in the one place the selection changes, rather than at
        # each caller. `handle_mouse_click` did it and `handle_rect_selection`
        # did not, so a box select updated the sequence strip -- which is
        # repainted every frame -- while the molecule showed no markers at all
        # until something unrelated rebuilt the scene. A box that appears to
        # select nothing reads as a box select that does not work.
        #
        # The marker-only path, not `update_view`: the same swap the sequence
        # strip has always used, 0.01 ms against 88 ms, and a box drag is as
        # much a per-mouse-move gesture as dragging over a sequence is.
        if new_sel != previous and self._coords is not None:
            try:
                self.refresh_selection_highlight()
            except Exception:
                pass
    def handle_rect_selection(self, rect, modifiers=None, action: str | None = None) -> None:
        """Select residues inside a screen rectangle, PyMOL-box style.

        The meaning is carried by the mouse *action*, not the modifier, exactly
        as in PyMOL's mode matrix:

        * ``Sele``/``set``  -- the rectangle becomes the selection.
        * ``+Box``/``add``  -- the rectangle joins the selection.
        * ``-Box``/``sub``  -- the rectangle leaves the selection.
        * ``+/-``/``toggle`` -- residues in the rectangle switch state.

        ``action=None`` keeps the legacy behaviour: the rectangle replaces.
        """
        surface = self._pick_surface()
        if self._coords is None or surface is None:
            return

        picking_mod = _get_picking_module()
        if picking_mod is not None:
            try:
                idx_arr = picking_mod.pick_residues_in_rect(self._coords, surface, rect)
            except Exception:
                idx_arr = np.zeros(0, dtype=int)
        else:
            idx_arr = np.zeros(0, dtype=int)

        try:
            indices = [int(i) for i in np.asarray(idx_arr, dtype=int) if int(i) >= 0]
        except Exception:
            indices = []

        mode = {
            "add": "add",
            "+box": "add",
            "subtract": "subtract",
            "-box": "subtract",
            "toggle": "toggle",
            "+/-": "toggle",
        }.get(str(action).lower() if action else None, "set")
        try:
            self._apply_selection_indices(indices, modifiers, mode=mode)
        except Exception:
            pass
    def set_selected_residues(self, indices, *, object_id: str | None = None) -> None:
        """Set one object's selection from outside -- a sequence view, a script.

        Goes through the same merge as a click or a box does, because there is
        one selection and every view of it has to agree. This used to assign
        `_selected_residues` directly and refresh the marker, emitting nothing:
        a residue picked in the *sequence strip* therefore never reached the
        docked sequence list (or anything else listening), and the two
        sequence views showed different selections of the same molecule.
        """
        try:
            idx_iter = list(indices)
        except Exception:
            idx_iter = []

        with self.activate_object(object_id):
            coords = self._coords
            n = int(coords.shape[0]) if coords is not None else 0
            if n <= 0:
                self._selected_residues = []
                return

            idx_list: list[int] = []
            for idx in idx_iter:
                try:
                    i = int(idx)
                except Exception:
                    continue
                if 0 <= i < n:
                    idx_list.append(i)

            self._apply_selection_indices(idx_list, None, mode="set")
    @staticmethod
    def _is_selection_object(object_id: str) -> bool:
        """Whether a scene-object id is a selection marker, prefixed or not."""
        name = str(object_id)
        return name == "selection" or name.endswith(":selection")
    def refresh_selection_highlight(self) -> None:
        """Redraw the selection markers, not the whole scene.

        Selecting used to go through `update_view`, which rebuilds every
        representation: 88 ms on a small protein, against 0.01 ms for the marker
        itself. Dragging a range over a sequence fires one of those per mouse
        move, so the selection lagged the cursor by a rebuild each step, and the
        cost had nothing to do with what changed.

        **Every object's marker, and matched by the same id the full rebuild
        gives it.** `_build_scene_for_current_object` prefixes every scene
        object with its object id, so the old `id != "selection"` filter matched
        nothing: the stale marker was never dropped and a fresh, *unprefixed*
        one was appended beside it. Deselecting therefore left the markers on
        screen, and a selection in a second molecule was drawn while the first
        one's ghost stayed -- the sequence and the view disagreeing, which is
        the one thing they may never do.
        """
        scene = getattr(self, "_scene", None)
        renderer = self.renderer
        if scene is None or renderer is None:
            self.update_view()
            return

        fresh: list[SceneObject] = []
        for entry in self.objects.values():
            if not entry.visible:
                continue
            with self.activate_object(entry.object_id):
                coords = self._coords
                if coords is None:
                    continue
                marks = self._update_selection_highlight(
                    np.asarray(coords, dtype=float)
                ) or []
            for obj in marks:
                obj.id = f"{entry.object_id}:{obj.id}"
            fresh.extend(marks)

        objects = [
            obj for obj in scene.objects
            if not self._is_selection_object(getattr(obj, "id", ""))
        ]
        objects.extend(fresh)
        scene.objects = objects
        try:
            renderer.set_scene(scene)
        except Exception:
            self.update_view()
            return
        try:
            renderer.update()
        except Exception:
            pass
    def set_pick_markers(self, atom_indices) -> None:
        """Mark atoms a wizard has picked, alongside the selection.

        Separate from the selection on purpose: a measurement pick is not a
        selection -- it must not end up in ``sele``, and it disappears the
        moment the group it belongs to becomes a measurement. What it borrows
        is only the *marker*, so a picked atom looks picked the way everything
        else in the viewer does.

        Parameters
        ----------
        atom_indices : sequence of int
            Indices into the active object's atom table. Empty clears them.
        """
        try:
            self._pick_markers = [int(i) for i in atom_indices]
        except Exception:
            self._pick_markers = []
        try:
            self.refresh_selection_highlight()
        except Exception:
            pass
    @property
    def wizard(self):
        """The running wizard (a ``chrome.wizards.Wizard``), or ``None``."""
        return getattr(self, "_wizard", None)
    @wizard.setter
    def wizard(self, value) -> None:
        self._wizard = value
    @property
    def pick_hook(self):
        """The callable a viewport pick is offered to first (a wizard's), or ``None``."""
        return getattr(self, "_wizard_pick", None)
    def set_pick_hook(self, hook, *, scene_wide: bool = False) -> None:
        """Route picks to *hook(atom_index) -> consumed* (``None`` gives them back to the selection).

        *scene_wide*: search every visible object, not only the active one;
        the hook then receives ``"<object id>:<atom index>"`` for a foreign hit.
        """
        self._wizard_pick = hook
        self._wizard_pick_all = bool(scene_wide) if hook is not None else False

    def world_point_at(self, x: float, y: float, axis=None,
                       object_id: str | None = None):
        """The world-space point a click means, on a volume's orthoplane.

        The inverse of the frame's projection (``unproject_to_ray``) joined
        with the volume's slice planes: a landmark, a ROI corner and a voxel
        readout are all "where did the click land in the data". ``axis``
        names the plane (0/1/2); without it the ray's **first** hit among
        the three planes wins, clamped into the volume's world bounds.

        Returns ``(point, axis)`` or ``(None, None)`` -- no surface that
        can unproject, no open volume, or a ray that misses everything.
        """
        surface = self._pick_surface()
        unproject = getattr(surface, "unproject_to_ray", None)
        if not callable(unproject):
            return None, None
        from ..camera.state import CameraState  # noqa: PLC0415

        volview = self._volview_for(object_id)
        if volview is None:
            return None, None
        ray = unproject(float(x), float(y))
        if ray is None:
            return None, None
        origin, direction = ray
        positions = np.asarray(
            volview.slice_positions if volview.slice_positions is not None
            else volview.center, dtype=float)
        lo, hi = volview.index.meta["world_bounds"]
        axes = [int(axis) % 3] if axis is not None else [0, 1, 2]
        best = None
        for a in axes:
            point = CameraState.ray_axis_plane(origin, direction, a,
                                               float(positions[a]))
            if point is None:
                continue
            inside = np.all((point >= np.asarray(lo, dtype=float) - 1e-6)
                            & (point <= np.asarray(hi, dtype=float) + 1e-6))
            if not inside:
                continue
            depth = float(np.dot(point - origin, direction))
            if best is None or depth < best[0]:
                best = (depth, point, a)
        if best is None:
            return None, None
        return best[1], best[2]

    def voxel_at(self, point, object_id: str | None = None):
        """The voxel value at a world point, or ``None`` outside the data."""
        volview = self._volview_for(object_id)
        if volview is None or point is None:
            return None
        sample = volview.sample_at(np.asarray(point, dtype=float).reshape(1, 3))
        value = float(sample[0]) if len(sample) else float("nan")
        return value if np.isfinite(value) else None

    def voxel_readout(self, x: float, y: float,
                      object_id: str | None = None) -> str | None:
        """The status-line text for a hover: ``x y z = value``.

        Vaa3D's pixel inspector: what the pointer is over, in the data's
        own units. ``None`` when there is nothing to say (no volume, no
        hit, or no unprojector), which the caller takes as "say nothing".
        """
        point, _axis = self.world_point_at(x, y, object_id=object_id)
        if point is None:
            return None
        value = self.voxel_at(point, object_id)
        if value is None:
            return None
        return (f"({point[0]:.0f}, {point[1]:.0f}, {point[2]:.0f})"
                f" = {value:.3g}")
    @property
    def selected_residues(self) -> list[int]:
        """The active object's selected residue indices (a copy)."""
        return list(getattr(self, "_selected_residues", None) or [])
    @property
    def selected_atoms(self) -> list[int]:
        """The active object's selected atom indices (a copy)."""
        return list(getattr(self, "_selected_atoms", None) or [])
