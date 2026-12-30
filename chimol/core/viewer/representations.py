"""Viewer: the representations methods (a mixin; see viewer.py)."""
from __future__ import annotations

from ..services.representations import RESIDUES
from ._common import (  # noqa: F401
    REPRESENTATIONS,
    RepState,
    _MolViewObjectState,
    logger,
    np,
    rep_view,
)
from ._surface import Base


class RepresentationsMixin(Base):
    # ------------------------------------------------------------------
    # Representation / interaction helpers
    # ------------------------------------------------------------------
    # `set_residue_representation` stood here: "enable/disable cartoon and ball
    # view for selected residues", a second implementation of a residue-level
    # representation change, with its own residue-to-atom translation
    # (`_atoms_of_residue_rows`, removed with it). Nothing in the product has
    # called it since the sequence strip and the object menu started issuing
    # `as atoms, resi N` like everything else -- only a test did, so the
    # translation it exercised was one no user could reach, while the
    # translation users *do* reach went unasked.

    def _hetero_atom_mask(self, atoms, n_atoms: int) -> np.ndarray:
        """Mark the atoms that no cartoon or trace will draw.

        An atom is "hetero" here if its residue never appears in the backbone
        trace — waters, ions, ligands and sugars. Defining it by absence from the
        trace rather than by a residue-name table means modified residues that do
        get traced are correctly treated as polymer.

        Parameters
        ----------
        atoms : numpy.ndarray or None
            The structured atom array, needing ``res_id`` and (ideally) ``chain``.
        n_atoms : int
            Length of the returned mask.

        Returns
        -------
        numpy.ndarray
            Boolean mask of length ``n_atoms``; all-False when the residues
            cannot be matched up.
        """
        mask = np.zeros(max(int(n_atoms), 0), dtype=bool)
        if atoms is None or mask.size == 0 or self._residue_ids is None:
            return mask
        names = getattr(atoms, "dtype", None)
        names = set(names.names or ()) if names is not None else set()
        if "res_id" not in names or len(atoms) != mask.size:
            return mask

        def _keys(res_ids, chain_ids):
            res = np.asarray(res_ids).astype(int, copy=False)
            if chain_ids is None:
                return [(None, int(r)) for r in res]
            chains = np.asarray(chain_ids).astype(str, copy=False)
            return [(str(c).strip(), int(r)) for c, r in zip(chains, res)]

        try:
            traced = set(_keys(
                self._residue_ids,
                getattr(self, "_residue_chain_ids", None) if "chain" in names else None,
            ))
            atom_keys = _keys(
                atoms["res_id"],
                atoms["chain"] if "chain" in names else None,
            )
        except Exception:
            return mask

        for i, key in enumerate(atom_keys):
            if key not in traced:
                mask[i] = True
        return mask
    def set_plane_visible(self, visible: bool) -> None:
        """Show or hide the reference plane (grid)."""
        self._grid_visible = bool(visible)
        if self.renderer is not None:
            try:
                self.renderer.set_grid_visible(self._grid_visible)
            except Exception:
                pass
    def toggle_plane(self) -> None:
        self.set_plane_visible(not self._grid_visible)
    def set_surface_visible(self, visible: bool) -> None:
        self.set_representation_visible("surface", visible)
    def set_metaballs_visible(self, visible: bool) -> None:
        self.set_representation_visible("metaball", visible)
    #: What the mode-style API's four words mean, as registered representation
    #: names. ``lines`` brings the nonbonded crosses with it, because PyMOL
    #: pairs the two and a wireframe without them loses its ions.
    _MODES: dict[str, tuple[str, ...]] = {
        "cartoon": ("cartoon",),
        "ca_trace": ("trace",),
        "atoms": ("atoms",),
        "lines": ("lines", "nonbonded"),
    }

    def set_representation(self, mode: str, *, object_id: str | None = None) -> None:
        """Legacy mode-style API: show one of four, hide the rest.

        Used by the keyboard shortcuts (``c``, ``r``, ``s``) and by ChiSurf's
        proteinMC plot. It is ``as <rep>`` by another name, so it is that:
        every flag and every scope is written by
        :meth:`set_representation_visible`, once.

        It used to write them itself, and wrote one of them in the wrong
        domain: ``ball_mask`` is indexed by **atom**, and this sized it from
        ``self._coords`` -- the per-residue guide trace -- so pressing the
        spheres shortcut on 148L put 163 booleans in a field 1363 readers index
        by atom. Nothing raised, because every reader checks the length and
        falls back to "all rows" when it disagrees; the scope was simply
        silently gone, which is the same defect as the one the registry was
        introduced to end, in the one path that had not been converted.
        """
        mode_l = str(mode).lower()
        wanted = self._MODES.get(mode_l)
        if wanted is None:
            return
        with self.activate_object(object_id):
            self._representation_mode = mode_l
            if self._coords is None or self._coords.shape[0] <= 0:
                return
            # Exclusive, as `as` is: the ones this API can name are turned off
            # and the requested one on. Representations it cannot name -- a
            # surface, a plugin's -- are left alone, which is what a shortcut
            # bound to "show the cartoon" should do to a map you loaded.
            with self.suspend_updates():
                for name in {rep for reps in self._MODES.values() for rep in reps}:
                    self.set_representation_visible(name, name in wanted)
    def set_rows_hidden(
        self,
        indices,
        hidden: bool,
        *,
        object_id: str | None = None,
    ) -> None:
        """Hide or show rows of the coordinate array.

        This is *visibility*, not representation: a row switched off here is not
        drawn by anything. It is what the hierarchy panel's check boxes act on,
        so that switching off ``Nup84`` removes its 10,560 beads from the picture
        without changing how anything else is depicted.

        Parameters
        ----------
        indices : iterable of int
            Rows to act on. Out-of-range entries are ignored rather than
            raising, because a tree built by one reader can outlive the
            coordinates set by another.
        hidden : bool
            True to hide them, False to show them again.
        object_id : str, optional
            Which object; the active one by default.
        """
        with self.activate_object(object_id):
            coords = self._all_atom_coords
            if coords is None:
                return
            n = int(np.asarray(coords).shape[0])
            if n == 0:
                return
            mask = self._hidden_mask
            if mask is None or len(mask) != n:
                mask = np.zeros(n, dtype=bool)
            else:
                mask = np.asarray(mask, dtype=bool).copy()
            idx = np.asarray(list(indices), dtype=int)
            idx = idx[(idx >= 0) & (idx < n)]
            if idx.size == 0:
                return
            mask[idx] = bool(hidden)
            self._hidden_mask = mask
            touched = str(getattr(self, "_active_object_id", "") or object_id or "")
        # A visibility change, so the views of the object list have to re-read:
        # the `sele` eye shows whether the selection's atoms are drawn, and
        # without this the row kept its old state and the next click repeated
        # the hide instead of undoing it. Rebuilding the scene is not enough --
        # the panel is rebuilt from `objects_revision`, not per frame.
        try:
            self.objects.touch("visibility", touched, detail="rows")
        except Exception:  # noqa: BLE001 - a viewer built from a plain dict
            pass
        self.update_view()
    def set_hidden_rows(self, rows, *, object_id: str | None = None) -> int:
        """Hide exactly *rows* of one object, and show everything else.

        The whole set each time rather than the difference, so the picture
        always matches whatever switched it: a partial update drifts out of
        step the first time a change is missed or a node is re-checked from a
        parent. It is the operation the hierarchy panel needs, and it belongs
        here because hiding rows of an object is the *viewer's* business, on
        every host.

        Parameters
        ----------
        rows : iterable of int
            Rows to leave undrawn. Everything else is shown.
        object_id : str, optional
            Which object; the active one by default.

        Returns
        -------
        int
            How many rows are hidden afterwards.
        """
        with self.activate_object(object_id):
            coords = self._all_atom_coords
            n = 0 if coords is None else int(np.asarray(coords).shape[0])
        if n == 0:
            return 0
        wanted = sorted({int(r) for r in rows if 0 <= int(r) < n})
        self.set_rows_hidden(range(n), False, object_id=object_id)
        if wanted:
            self.set_rows_hidden(wanted, True, object_id=object_id)
        return len(wanted)

    def _set_representations(
        self,
        n_rows: int,
        resolutions: np.ndarray | None,
        default_mask: np.ndarray | None,
    ) -> None:
        """Record which resolutions this object holds, and show the default one.

        Parameters
        ----------
        n_rows : int
            Rows of the coordinate array the masks must match.
        resolutions : numpy.ndarray or None
            Per-row resolution, or ``None`` for a single-representation file.
        default_mask : numpy.ndarray or None
            Per-row mask of the representation to show. Everything is shown when
            it is missing, which is the right answer for a file that offers one.
        """
        if resolutions is None:
            self._resolutions = None
            self._representation_mask = None
            self._rmf_resolutions = []
            return

        values = np.asarray(resolutions, dtype=float).ravel()
        if values.shape[0] != n_rows:
            logger.warning(
                "resolutions has %d entries for %d coordinates; ignoring them.",
                values.shape[0],
                n_rows,
            )
            self._resolutions = None
            self._representation_mask = None
            self._rmf_resolutions = []
            return

        self._resolutions = values
        # NaN is "the file did not say", and it is not a resolution anyone can
        # choose, so it must not appear in the chooser.
        self._rmf_resolutions = sorted(
            {float(v) for v in np.unique(values) if np.isfinite(v)}
        )

        if default_mask is not None and len(default_mask) == n_rows:
            self._representation_mask = np.asarray(default_mask, dtype=bool).copy()
        else:
            self._representation_mask = np.ones(n_rows, dtype=bool)
    def hierarchy_labels(
        self,
        node_type: str = "MOLECULE",
        *,
        object_id: str | None = None,
    ) -> np.ndarray | None:
        """One label per coordinate row, naming the node of *node_type* it is under.

        The tree already knows which rows belong to each node -- that is what
        makes it useful rather than decorative -- so this is the same knowledge
        the panel's check boxes use, read out per row. It is what lets colour be
        assigned by **molecule** rather than by chain: every copy of a
        nucleoporin then shares a colour, and the eight-fold symmetry of a pore
        appears as a repeating pattern instead of a mosaic of 544 unrelated
        hues.

        Parameters
        ----------
        node_type : str
            Which level to label by; one of
            :data:`~chimol.core.model.hierarchy.NODE_TYPES`.
        object_id : str, optional
            Which object; the active one by default.

        Returns
        -------
        numpy.ndarray or None
            Labels of length ``n_rows``, or ``None`` when the object has no
            hierarchy or no node of that type. Rows under no such node get an
            empty string rather than being dropped, so the array always lines up
            with the coordinates.
        """
        with self.activate_object(object_id):
            root = self._rmf_hierarchy
            coords = self._all_atom_coords
            if root is None or coords is None:
                return None
            n_rows = int(np.asarray(coords).shape[0])
            if n_rows == 0:
                return None

            labels = np.full(n_rows, "", dtype=object)
            wanted = str(node_type).upper()
            found = False
            for node in [root, *root.descendants()]:
                if str(getattr(node, "node_type", "")).upper() != wanted:
                    continue
                rows = np.asarray(getattr(node, "atom_indices", ()), dtype=int)
                rows = rows[(rows >= 0) & (rows < n_rows)]
                if rows.size == 0:
                    continue
                found = True
                labels[rows] = str(getattr(node, "name", "") or "")
            return labels if found else None
    def available_resolutions(self, *, object_id: str | None = None) -> list[float]:
        """The resolutions this object holds, coarsest last.

        Parameters
        ----------
        object_id : str, optional
            Which object; the active one by default.

        Returns
        -------
        list of float
            Empty when the file states a single representation -- which is the
            signal to offer no choice at all rather than a choice of one.
        """
        with self.activate_object(object_id):
            return list(self._rmf_resolutions or [])
    def set_visible_resolutions(
        self,
        resolutions,
        *,
        object_id: str | None = None,
    ) -> int:
        """Choose which resolution(s) of a multi-resolution model are drawn.

        This is the *depiction*, not visibility: it never touches what the
        hierarchy panel switched off, and the two are combined when drawing. So
        switching from a coarse depiction to a fine one leaves a molecule you
        hid still hidden.

        Parameters
        ----------
        resolutions : iterable of float or None
            The resolutions to show. ``None`` shows every row the file holds,
            which superimposes the representations -- occasionally wanted for
            comparison, never a sensible default.
        object_id : str, optional
            Which object; the active one by default.

        Returns
        -------
        int
            How many rows the chosen representation covers. Zero means the
            request matched nothing and the previous choice was kept, rather
            than the model being silently emptied.
        """
        with self.activate_object(object_id):
            values = self._resolutions
            if values is None:
                return 0
            n_rows = int(np.asarray(values).shape[0])

            if resolutions is None:
                self._representation_mask = np.ones(n_rows, dtype=bool)
                self.update_view()
                return n_rows

            wanted = [float(v) for v in resolutions]
            mask = np.zeros(n_rows, dtype=bool)
            for value in wanted:
                mask |= np.isclose(values, value, rtol=0.0, atol=1e-9)
            if not mask.any():
                return 0

            self._representation_mask = mask
            self.update_view()
            return int(mask.sum())
    def visible_row_mask(self, n_rows: int) -> np.ndarray | None:
        """Which rows may be drawn: everything not hidden, in the chosen depiction.

        Three independent questions are answered here, and they have to be
        answered together. ``hidden_mask`` is what the hierarchy panel's check
        boxes set -- the parts of the model you switched off.
        ``representation_mask`` is which depiction of it is selected, when the
        file offers several resolutions. ``absent_mask`` is what does not exist
        in the frame being shown, which a simulation states by giving a particle
        no radius. Compose them in one place, or picking a resolution quietly
        un-hides what you had hidden, stepping the movie does the same, and
        every drawing path has to remember to consult all three.

        Parameters
        ----------
        n_rows : int
            Length the masks must have to apply to this array.

        Returns
        -------
        numpy.ndarray or None
            A boolean mask of rows that may be drawn, or ``None`` when
            everything is visible -- which lets callers skip the work entirely.
        """
        visible = None

        hidden = self._hidden_mask
        if hidden is not None and len(hidden) == n_rows:
            hidden_arr = np.asarray(hidden, dtype=bool)
            if hidden_arr.any():
                visible = ~hidden_arr

        chosen = self._representation_mask
        if chosen is not None and len(chosen) == n_rows:
            chosen_arr = np.asarray(chosen, dtype=bool)
            if not chosen_arr.all():
                visible = chosen_arr if visible is None else (visible & chosen_arr)

        absent = self._absent_mask
        if absent is not None and len(absent) == n_rows:
            absent_arr = np.asarray(absent, dtype=bool)
            if absent_arr.any():
                present = ~absent_arr
                visible = present if visible is None else (visible & present)

        return visible
    def drawable_rows(self, mask, n_rows: int):
        """Which rows a depiction draws: its own scope, narrowed to the visible.

        Every scene builder starts by asking which rows it covers, and the
        answer has two halves that were never joined. Its own mask
        (``cartoon_mask``, ``ball_mask``, ``lines_mask`` …) says which rows the
        depiction was scoped to, with ``None`` meaning *all of them*.
        :meth:`visible_row_mask` says which rows may be drawn at all -- what
        the hierarchy switched off, which resolution is chosen, what is absent
        from this frame. A builder that asks only the first draws rows that are
        switched off.

        Which is what they did. Three of the nineteen builders consulted
        visibility and the rest did not, so the hierarchy's check boxes emptied
        `get_atom_sphere_data` and changed nothing in the picture: cartoon,
        spheres, lines, surface and dots carried on drawing the chain that had
        just been switched off. The ``None`` half is the trap -- "no scope" was
        read as "every row" rather than "every row I am allowed to draw" -- and
        it is a trap a new builder, or a plugin's, falls into by writing the
        obvious thing.

        So the question has one answer in one place, and asking it is one call.

        Parameters
        ----------
        mask : numpy.ndarray or None
            The depiction's own mask. ``None``, or a length that does not match
            *n_rows*, means it is not scoped.
        n_rows : int
            Rows of the array being drawn from -- residues for a per-residue
            depiction, atoms for a per-atom one.

        Returns
        -------
        numpy.ndarray or None
            A boolean mask of the rows to draw, or ``None`` when that is all of
            them -- which lets a builder skip the indexing entirely, as it
            already does for an unscoped depiction.
        """
        n_rows = int(n_rows)
        allowed = self.visible_row_mask(n_rows)
        if allowed is None:
            allowed = self._visible_residue_rows(n_rows)
        if mask is not None and len(mask) == n_rows:
            chosen = np.asarray(mask, dtype=bool)
            return chosen if allowed is None else (chosen & allowed)
        return allowed

    def _visible_residue_rows(self, n_rows: int) -> np.ndarray | None:
        """The visible rows of a **per-residue** depiction, from the per-atom mask.

        Hiding is per atom -- a hierarchy node names coordinate rows -- and half
        the depictions are per residue: the cartoon runs through CA points, and
        so do the trace and the per-residue ball path. The two mask lengths
        never match, so composing them by length alone silently answered "no
        opinion", and switching a chain off left its cartoon and its spheres
        exactly where they were. That was the visible half of the report:
        everything unchecked, the ribbon still drawn.

        A residue is drawn while **any** of its atoms is: hiding a chain hides
        all of them and takes the ribbon with it, and hiding a single atom does
        not silently delete the residue it belongs to.

        Returns ``None`` when the object carries no atom-to-residue map, or when
        *n_rows* is not the residue count -- the honest answer for a row space
        this cannot speak about.
        """
        index = self._atom_residue_indices()
        if index is None:
            return None
        per_atom = self.visible_row_mask(len(index))
        if per_atom is None:
            return None
        residues = self._residue_ids
        if residues is None or len(residues) != n_rows:
            return None
        placed = np.asarray(index, dtype=int)
        keep = np.asarray(per_atom, dtype=bool) & (placed >= 0)
        out = np.zeros(n_rows, dtype=bool)
        if keep.any():
            out[np.unique(placed[keep])] = True
        return out

    def rows_in_domain(self, domain: str, state=None) -> int:
        """How many rows a mask in *domain* must have for this object.

        A representation's scope mask is indexed either by atom or by the
        residues of the guide trace -- 1363 and 163 of them for 148L -- and
        which one is a property of the representation, declared once in
        :data:`~chimol.core.services.representations.BUILTIN_REPRESENTATIONS`.
        Before that, each writer sized its mask from whichever array was to
        hand: the global atom toggle used ``state.coords``, the *residue*
        trace, and wrote 163 booleans into the per-atom ``ball_mask``. Nothing
        raised -- every reader guards on the length and falls back when it does
        not match -- so the spheres silently stopped being scoped and the ray
        tracer traced the whole molecule for a scene showing one ligand.
        """
        if state is None:
            state = self._get_active_state()
        array = state.coords if domain == RESIDUES else state.all_atom_coords
        if not isinstance(array, np.ndarray) or array.ndim != 2:
            return 0
        return int(array.shape[0])

    def set_representation_visible(
        self,
        name: str,
        visible: bool,
        *,
        object_id: str | None = None,
        every_object: bool = False,
    ) -> bool:
        """Turn one representation on or off for a whole object.

        The one door for the unscoped case, for every representation there is.
        There were eleven of them -- ``set_cartoon_visible``,
        ``set_atoms_visible``, ... -- and they disagreed about what "show this
        globally" means: some set only the flag, some rebuilt the mask, one
        sized that mask in the wrong domain. So ``show cartoon`` after ``hide
        cartoon, resi 5`` left the residue hidden, because the scoped hide and
        the global show wrote different state and only one of them was read.

        Parameters
        ----------
        name : str
            A registered representation, or any of its aliases.
        visible : bool
            Whether it draws.
        object_id : str, optional
            Which object. Defaults to the active one.
        every_object : bool, optional
            Apply to every loaded object instead. ``hide everything`` means
            every molecule on screen, and so does a session reset -- and each
            of them used to write that loop itself: the show/hide command
            iterated `viewer.objects` around this call, the reset relied on a
            single ``set_atoms_visible_all`` that only *spheres* had, and the
            other ten representations were reset on the active object alone.
            One loop, here, so "every object" cannot mean three things.

        Returns
        -------
        bool
            Whether *name* is a representation.
        """
        spec = REPRESENTATIONS.get(name)
        if spec is None:
            return False
        if spec.flag_field is None:
            # No per-object state of its own -- the reference plane lives on
            # the renderer -- so its own setter *is* the implementation.
            method = getattr(self, spec.setter, None) if spec.setter else None
            if method is None:
                return False
            method(bool(visible))
            return True
        if every_object:
            targets: list[str | None] = list(self.objects.keys())
            if not targets:
                # Nothing loaded: still write the flag, so a representation
                # switched on before a molecule arrives is on when it does.
                targets = [None]
            # One rebuild for the sweep, not one per object: each single-object
            # pass below ends in `update_view()`, so `hide everything` over a
            # dozen molecules would otherwise pay for a dozen whole scenes and
            # show eleven of them to nobody. The command layer batches its own
            # loop for exactly this reason; the loop moved here, so the
            # batching does too.
            with self.suspend_updates():
                for target in targets:
                    self.set_representation_visible(name, visible, object_id=target)
            return True
        with self.activate_object(object_id):
            state = self._get_active_state()
            if spec.flag_field:
                setattr(state, spec.flag_field, bool(visible))
            if spec.mask_field and visible:
                # An unscoped show means the **whole object**, so it writes a
                # scope that says so: every row of the representation's own
                # domain, True.
                #
                # Only dropping an all-False mask was not enough, and the case
                # it missed is the ordinary one: a structure loads with
                # `ball_mask` already narrowed to its ligands (64 atoms of
                # 148L's 1363), so `as spheres` turned the flag on, left that
                # scope in place, and drew a space-filling model of the zinc
                # site while hiding the protein it had just replaced. Partial
                # masks are the normal state -- `hide spheres, resi 5` writes
                # one -- and the docstring above already promises that a global
                # show undoes a scoped hide.
                #
                # Written out rather than cleared to `None`. "No mask" reads as
                # "all rows" to a builder, but it is *also* what an untouched
                # object carries, and the loader re-derives its defaults from
                # exactly that: on the next frame a bead model's absent scope
                # came back as the hetero-atom default, which for a simulation
                # of 2600 beads and no ligands is empty -- `as spheres` on the
                # biofilm demo drew nothing at all. An explicit mask fits, so
                # nothing re-derives it.
                #
                # Hiding still does *not* touch the mask: the flag already says
                # nothing draws, and the scope is what a later scoped show
                # comes back to.
                rows = self.rows_in_domain(spec.domain, state)
                setattr(
                    state,
                    spec.mask_field,
                    np.ones(rows, dtype=bool) if rows > 0 else None,
                )
        self.update_view()
        return True

    # The eleven whole-object toggles are one implementation with eleven
    # names. They used to be eleven implementations: some set only the flag,
    # some rebuilt the mask, one built it in the wrong domain -- so `show
    # cartoon` did not undo `hide cartoon, resi 5` while `show spheres` did
    # undo `hide spheres, resi 5`, and no rule said which.
    def set_cartoon_visible(self, visible: bool) -> None:
        """Enable or disable the cartoon tube globally."""
        self.set_representation_visible("cartoon", visible)
    def set_trace_visible(self, visible: bool) -> None:
        """Enable or disable the CA trace line globally."""
        self.set_representation_visible("trace", visible)
    def set_atoms_visible(self, visible: bool) -> None:
        """Enable or disable the atom/ball representation globally."""
        self.set_representation_visible("atoms", visible)
    def set_atom_gaussians_visible(self, visible: bool) -> None:
        self._show_atom_gaussians = bool(visible)
        if self._coords is not None:
            self.update_view()
    def set_dots_visible(self, visible: bool) -> None:
        self.set_representation_visible("dots", visible)
    def toggle_dots(self) -> None:
        self.set_dots_visible(not self._show_dots)
    def toggle_sidechains(self) -> None:
        """Toggle side chains in the atom view (the ``s`` shortcut)."""
        self._sidechains_visible = not bool(
            getattr(self, "_sidechains_visible", True))
        self.update_view()
    # `set_atoms_visible_all` and `_set_state_atoms_visible` stood here: a
    # second implementation of "for every object", and a second implementation
    # of what showing writes, for spheres alone. Both are
    # `set_representation_visible(..., every_object=True)` now. The privilege
    # was invisible and load-bearing: the reset table called the `_all` variant
    # for spheres and the plain setter for everything else, so a reset put the
    # spheres back on every molecule and the cartoon back on one of them.
    def set_lines_visible(self, visible: bool) -> None:
        """Show or hide the per-bond wireframe (PyMOL ``lines``)."""
        self.set_representation_visible("lines", visible)
    def set_nonbonded_visible(self, visible: bool) -> None:
        """Show or hide crosses on the atoms that draw no bond."""
        self.set_representation_visible("nonbonded", visible)
    def set_sticks_visible(self, visible: bool) -> None:
        """Enable or disable the sticks (bond) representation globally."""
        self.set_representation_visible("sticks", visible)
    # ------------------------------------------------------------------ #
    # Registered (plugin) representations -- see core/services/representations.py
    # ------------------------------------------------------------------ #
    def rep_state(self, name: str, object_id: str | None = None) -> RepState | None:
        """The :class:`RepState` of registered representation *name* on an object.

        Created on first ask, from the spec's default; ``None`` when *name* is
        not a registered representation or the object does not exist.
        """
        spec = REPRESENTATIONS.get(name)
        if spec is None:
            return None
        oid = object_id or self._active_object_id
        entry = self.objects.get(oid) if oid else None
        if entry is None:
            return None
        reps = entry.state.reps
        state = reps.get(spec.name)
        if state is None:
            state = reps[spec.name] = RepState(visible=spec.default_visible)
        return state
    def rep_visible(self, name: str, object_id: str | None = None) -> bool:
        spec = REPRESENTATIONS.get(name)
        if spec is None:
            return False
        if spec.flag_field is not None:
            # A representation whose state is the object's named fields
            # (``show_sticks`` ...) -- the bond family's shape since it moved
            # to the ``representations`` plugin. Ask where the spec says the
            # state lives, not ``state.reps``, or `rep_visible("sticks")`
            # would answer False about a sticks model on screen.
            oid = object_id or self._active_object_id
            entry = self.objects.get(oid) if oid else None
            if entry is None:
                return False
            return rep_view(entry.state, spec).visible
        state = self.rep_state(name, object_id)
        return bool(state is not None and state.visible)
    def set_rep_visible(self, name: str, visible: bool, object_id: str | None = None,
                        mask: np.ndarray | None = None) -> bool:
        """Show or hide a registered representation on one object (or the active one).

        *mask*, when given, scopes the representation to those atoms (``show
        rep, selection``); ``None`` means the whole object -- an unscoped show
        or hide forgets any earlier scope, as the built-ins do. Returns
        ``False`` for an unknown representation or object.
        """
        state = self.rep_state(name, object_id)
        if state is None:
            return False
        state.visible = bool(visible)
        state.mask = None if mask is None else np.asarray(mask, dtype=bool)
        self.update_view()
        return True
    def _cartoon_config(self, config: dict) -> dict:
        """The cartoon settings to draw with, coarsened while scrubbing."""
        if not getattr(self, "_draft_quality", False):
            return config
        coarse = dict(config)
        coarse.update(self._DRAFT_CARTOON)
        return coarse
    def _metaball_config(self, config: dict) -> dict:
        """The metaball settings to draw with, coarsened while scrubbing."""
        if not getattr(self, "_draft_quality", False):
            return config
        coarse = dict(config)
        coarse.update(self._DRAFT_METABALL)
        return coarse
