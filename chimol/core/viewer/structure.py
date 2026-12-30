"""Viewer: the structure methods (a mixin; see viewer.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    _DISPLAY_CONFIG,
    _copy_array,
    assign_ss_c3_from_atoms,
    classify_atoms,
    hidden_backbone_bonds,
    MMCIF_SUFFIXES,
    logger,
    np,
    parse_mmcif_secondary_structure,
    parse_pdb_secondary_structure,
)
from ._surface import Base


class StructureMixin(Base):
    def recompute_secondary_structure(self) -> int:
        """Recompute the secondary structure from the coordinates (PyMOL ``dss``).

        Discards whatever the object is currently annotated with — including a
        depositor's ``HELIX``/``SHEET`` records — and derives H/E/C from the
        backbone geometry instead. This is the escape hatch for structures whose
        records are absent, stale, or disagree with the model, and for
        trajectory frames where the conformation has moved on.

        Returns
        -------
        int
            Number of residues assigned, or 0 when there is nothing to work on.
        """
        atoms = getattr(self, "_atoms", None)
        coords = getattr(self, "_coords", None)
        if atoms is None or coords is None:
            return 0
        try:
            n_res = int(coords.shape[0])
        except Exception:
            return 0
        if n_res <= 0:
            return 0

        try:
            codes = assign_ss_c3_from_atoms(atoms, n_res, verbose=False)
        except Exception:
            logger.warning("Secondary-structure assignment failed", exc_info=True)
            return 0
        if not codes:
            return 0

        self.set_secondary_structure_codes(codes)
        return len(codes)
    def set_secondary_structure_codes(self, codes) -> None:
        """Set per-residue secondary-structure codes for coloring.

        Parameters
        ----------
        codes:
            Iterable of single-character secondary-structure labels (e.g.
            'H', 'E', 'C') aligned to the CA trace.
        """
        try:
            arr = np.asarray(list(codes), dtype="U1")
        except Exception:
            return
        if arr.size == 0:
            self._secondary_structure = None
            return
        self._secondary_structure = arr
        if self._coords is not None and self._coords.shape[0] > 0:
            self.update_view()
    def _apply_deposited_secondary_structure(self, source_path: str | None) -> bool:
        """Prefer a file's own secondary-structure records over the computed codes.

        The depositor's annotation is the authority for a deposited structure,
        and it is also what PyMOL displays — PyMOL only recomputes when asked
        with ``dss``, or when the file carries no records. A PDB file's are
        its ``HELIX``/``SHEET`` records, an mmCIF file's its ``_struct_conf``
        and ``_struct_sheet_range`` rows -- which is also what ``save`` writes,
        so an assignment survives a round trip through either format. Files
        without them keep the computed assignment.

        Parameters
        ----------
        source_path : str or None
            Path the object was loaded from; anything that is not a readable
            PDB or mmCIF simply leaves the computed codes in place.

        Returns
        -------
        bool
            Whether the file had an assignment for this object.
        """
        if not source_path or self._residue_ids is None:
            return False
        res_ids = np.asarray(self._residue_ids)
        chain_ids = getattr(self, "_residue_chain_ids", None)
        keys = []
        for i in range(res_ids.shape[0]):
            chain = ""
            if chain_ids is not None and i < len(chain_ids):
                chain = str(chain_ids[i]).strip()
            keys.append((chain, int(res_ids[i])))

        # Both parsers log and return None on any failure, so a malformed
        # header degrades to the computed assignment.
        if str(source_path).lower().endswith(MMCIF_SUFFIXES):
            # chimol's mmCIF readers number residues by label_*; a reader that
            # used the author's numbering would match the auth_* columns
            # instead, so take whichever matches more of this object.
            candidates = [
                parse_mmcif_secondary_structure(source_path, numbering)
                for numbering in ("label", "auth")
            ]
        else:
            candidates = [parse_pdb_secondary_structure(source_path)]

        best, matched = None, 0
        for records in candidates:
            if not records:
                continue
            hits = sum(1 for key in keys if key in records)
            if hits > matched:
                best, matched = records, hits
        if best is None:
            return False
        self.set_secondary_structure_codes([best.get(key, "C") for key in keys])
        return True
    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _has_nucleic_acids(self, residue_names: np.ndarray | None = None) -> bool:
        """Check if the current structure contains nucleic acid residues."""
        if residue_names is None:
            residue_names = getattr(self, "_residue_names", None)
        if residue_names is None:
            return False
        try:
            names_arr = np.asarray(residue_names, dtype=str)
            names_upper = np.char.upper(names_arr)
            # Check for common nucleic acid residue names
            nucleic_names = {"DA", "DC", "DG", "DT", "A", "C", "G", "T", "U"}
            return bool(nucleic_names.intersection(set(names_upper)))
        except Exception:
            return False
    # ------------------------------------------------------------------
    # Public properties for accessing CA trace data
    # ------------------------------------------------------------------
    @property
    def ca_indices(self):
        """NumPy array of indices into the atoms array for CA atoms, or None."""
        return self._ca_indices
    @property
    def residue_ids_for_ca_trace(self):
        """NumPy array of residue ids for the CA trace, or None."""
        return self._residue_ids
    def _ca_coords_2d(self) -> np.ndarray | None:
        """Return the per-residue coordinates as ``(n_residues, 3)``, or None.

        ``_coords`` is ``(n_frames, n_residues, 3)`` for a trajectory, and the
        residue count is what every per-residue array is sized by -- so reading
        ``shape[0]`` off the raw attribute gives the *frame* count on exactly
        the objects where getting it wrong matters. One definition, because two
        readings of this drifted once already.

        Read-only: unlike the scene builder's own resolution, this does not move
        the state's active frame, so a colour query cannot advance a trajectory.
        """
        coords = getattr(self, "_coords", None)
        if coords is None or getattr(coords, "size", 0) <= 0:
            return None
        arr = np.asarray(coords, dtype=float)
        if arr.ndim == 3:
            state = self._get_active_state()
            frame = getattr(state, "coords", None)
            if frame is None:
                return None
            arr = np.asarray(frame, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3:
            return None
        return arr
    def get_sequence_arrays(
        self, object_id: str | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        with self.activate_object(object_id):
            seq = _copy_array(self._residue_oneletter)
            res = _copy_array(self._residue_names)
        return seq, res
    def get_residue_numbers(self, object_id: str | None = None) -> np.ndarray | None:
        with self.activate_object(object_id):
            ids = _copy_array(self._residue_ids)
        return ids
    def get_residue_chains(self, object_id: str | None = None) -> np.ndarray | None:
        """Chain identifier per residue, parallel to :meth:`get_residue_numbers`.

        Loaded at every ``set_structure`` and, until the sequence strip needed
        it, read nowhere -- which is also how a residue id got treated as
        unique when it is only unique *within* a chain.
        """
        with self.activate_object(object_id):
            chains = _copy_array(getattr(self, "_residue_chain_ids", None))
        return chains
    def _residue_projection(self, atoms, res_ids, n_points):
        """Which residue slot each atom belongs to, and which atoms are CAs.

        Parameters
        ----------
        atoms : numpy.ndarray
            The atom record array.
        res_ids : numpy.ndarray
            ``(n_points,)`` residue ids, one per residue slot.
        n_points : int
            Number of residue slots.

        Returns
        -------
        tuple
            ``(is_ca, matched, i_res)`` — a per-atom CA mask, a per-atom mask of
            atoms whose residue id was found, and the slot each belongs to.

        Notes
        -----
        Cached, because none of it depends on the *colours* and all of it is
        expensive: uppercasing a quarter of a million atom names is 50 ms and
        the sort behind `np.unique` another 22, paid on every chrome repaint
        because the sequence strip re-reads the colouring every frame. Keyed on
        the arrays' addresses -- a structure change replaces them.

        ``res_ids`` is **not** unique. An integrative model numbers residues
        within each chain, so the eight-spoke nuclear pore has 234,184 residue
        slots carrying 1,667 distinct ids, and the dict this grew out of mapped
        an id to whichever slot came *last* -- which is why almost every residue
        of that structure projects to NaN. That is a real defect, recorded in
        known-issues; what matters here is that a rewrite for speed returns the
        same arbitrary answer, so ``target`` reproduces last-wins exactly rather
        than the first-wins a plain ``searchsorted`` would give.
        """
        atom_res = np.asarray(atoms["res_id"])
        names = atoms.dtype.names or ()
        key = (
            atoms.ctypes.data, atoms.shape,
            res_ids.ctypes.data, res_ids.shape, int(n_points),
        )
        cached = getattr(self, "_residue_projection_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]

        if "atom_name" in names:
            labels = np.asarray(atoms["atom_name"]).astype(str)
            is_ca = np.char.upper(np.char.strip(labels)) == "CA"
        else:
            is_ca = np.zeros(atom_res.shape[0], dtype=bool)

        distinct, inverse = np.unique(res_ids, return_inverse=True)
        target = np.zeros(distinct.shape[0], dtype=np.int64)
        target[inverse] = np.arange(n_points)

        slot = np.searchsorted(distinct, atom_res)
        within = slot < distinct.shape[0]
        matched = np.zeros(atom_res.shape[0], dtype=bool)
        matched[within] = distinct[slot[within]] == atom_res[within]
        i_res = np.where(matched, target[np.clip(slot, 0, distinct.shape[0] - 1)], 0)

        projection = (is_ca, matched, i_res)
        self._residue_projection_cache = (key, projection)
        return projection
    def _cartoon_atom_mask(self) -> np.ndarray | None:
        """Whether a cartoon is drawn over each atom.

        chimol's cartoon visibility is a flag plus a *per-residue* mask, so it
        has to be expanded through the atoms' residue ids before it can be asked
        about an atom -- which is the domain PyMOL's ``visRep`` answers in.
        """
        coords = self._all_atom_coords
        if coords is None:
            return None
        n_atoms = int(np.asarray(coords).shape[0])
        if not self._show_cartoon:
            return np.zeros(n_atoms, dtype=bool)

        mask = getattr(self, "_cartoon_mask", None)
        res_ids = self._residue_ids
        atom_res = self._all_atom_res_ids
        if mask is None or res_ids is None or atom_res is None:
            return np.ones(n_atoms, dtype=bool)
        mask = np.asarray(mask, dtype=bool)
        res_ids = np.asarray(res_ids)
        atom_res = np.asarray(atom_res)
        if mask.shape[0] != res_ids.shape[0] or atom_res.shape[0] != n_atoms:
            return np.ones(n_atoms, dtype=bool)
        return np.isin(atom_res, res_ids[mask])
    def _apply_side_chain_helper(self, bonds: np.ndarray) -> np.ndarray:
        """Drop the backbone bonds ``cartoon_side_chain_helper`` hides.

        A no-op when the setting is off, which is PyMOL's default. See
        :mod:`chimol.analysis.side_chain_helper` for the rule and why it is a
        bond filter rather than an atom filter.

        The bond-family representations moved to the ``representations``
        plugin (``chimol.plugins.representations``), which composes this
        filter itself from :meth:`cartoon_atom_mask` and
        :mod:`chimol.analysis.side_chain_helper` -- so the rule lives here
        once and both callers share it.
        """
        if bonds.size == 0:
            return bonds
        cartoon_cfg = _DISPLAY_CONFIG.get("cartoon", {})
        if not bool(cartoon_cfg.get("side_chain_helper", False)):
            return bonds
        atoms = self._atoms
        if atoms is None:
            return bonds
        cartoon = self._cartoon_atom_mask()
        if cartoon is None or not cartoon.any():
            return bonds
        try:
            classes = classify_atoms(atoms)
            polymer = np.asarray(classes.polymer, dtype=bool)
        except Exception:
            return bonds
        if polymer.shape[0] != cartoon.shape[0]:
            return bonds
        hidden = hidden_backbone_bonds(atoms, bonds, cartoon, polymer)
        return bonds[~hidden]

    def cartoon_atom_mask(self) -> np.ndarray | None:
        """Whether a cartoon is drawn over each atom, as a per-atom mask.

        The public door the bond-family builders need for
        ``cartoon_side_chain_helper`` (see
        :mod:`chimol.analysis.side_chain_helper`): a stick over an atom the
        cartoon already covers is the one thing the setting removes. ``None``
        when the object carries no atoms.
        """
        return self._cartoon_atom_mask()
    def _trace_bfactors(self, residue_indices) -> np.ndarray | None:
        """The b-factor of each traced residue, for a putty cartoon.

        A putty tube's thickness is a *per-residue* number, so the per-atom
        b-factors are reduced to one value per residue — the guide atom's, since
        that is the atom the cartoon path runs through.

        Parameters
        ----------
        residue_indices : sequence of int
            Indices into the residue arrays for this cartoon segment.

        Returns
        -------
        numpy.ndarray or None
            One value per residue, or ``None`` when the structure carries no
            b-factors, which draws a uniform tube rather than failing.
        """
        atoms = self._atoms
        if atoms is None or "bfactor" not in (atoms.dtype.names or ()):
            return None
        res_ids = self._all_atom_res_ids
        residue_ids = self._residue_ids
        if res_ids is None or residue_ids is None:
            return None

        try:
            wanted = np.asarray(residue_ids)[np.asarray(residue_indices, dtype=int)]
        except Exception:
            return None

        bfactor = np.asarray(atoms["bfactor"], dtype=float)
        per_atom_res = np.asarray(res_ids)
        # Mean over the residue's atoms: the guide atom alone would be noisier,
        # and for a property written in by `alter` it is usually constant across
        # the residue anyway.
        out = np.zeros(len(wanted), dtype=float)
        for position, residue in enumerate(wanted):
            chosen = per_atom_res == residue
            if np.any(chosen):
                out[position] = float(bfactor[chosen].mean())
        return out
    def sphere_visible_mask(self) -> np.ndarray | None:
        """Which atoms are currently drawn as something the ray tracer can trace.

        The tracer knows spheres, so this covers the representations built out of
        them -- spheres/atoms, sticks and nonbonded -- and deliberately not the
        cartoon, whose ribbon geometry the tracer has no primitive for.

        Returns
        -------
        numpy.ndarray or None
            Boolean per-atom mask, or ``None`` when the object has no atoms.

        Notes
        -----
        Without this, ``ray`` traced every atom in every state: ``hide
        everything`` and ``show spheres, resn NAG`` produced the identical
        picture of the whole molecule.
        """
        coords = self._all_atom_coords
        if coords is None:
            return None
        n_atoms = int(np.asarray(coords).shape[0])
        mask = np.zeros(n_atoms, dtype=bool)

        # A representation contributes its atoms only when it is **on**: the
        # flag says whether it draws at all, and the mask says which rows it
        # draws when it does. Reading the mask on its own traced a
        # representation that was switched off -- `hide spheres` leaves the
        # scope behind on purpose, because it is what `show spheres` brings
        # back, so a mask outliving its flag is the normal state and not a
        # sign that anything is shown.
        #
        # A mask that does not fit the atoms describes some earlier structure
        # and cannot be trusted; the flag alone then means "all of them".
        for flag, mask_attr in (
            ("_show_atoms", "_ball_mask"),
            ("_show_sticks", "_sticks_mask"),
            ("_show_nonbonded", None),
        ):
            if not bool(getattr(self, flag, False)):
                continue
            selected = getattr(self, mask_attr, None) if mask_attr else None
            if selected is not None:
                selected = np.asarray(selected)
                if selected.shape[0] == n_atoms:
                    mask |= selected.astype(bool)
                    continue
            mask[:] = True
            break

        # ...and then only the rows that are visible at all. A representation
        # mask says *how* a row would be drawn; this says whether it is drawn.
        # Without it `ray` traced molecules switched off in the hierarchy panel
        # and every resolution of a multi-resolution model at once, so the
        # traced image disagreed with the picture on screen -- silently, since
        # both are pictures of the same thing.
        visible = self.visible_row_mask(n_atoms)
        if visible is not None:
            mask &= visible
        return mask
    # -- state readers the command layer and the plugins are allowed ------- #
    @property
    def scale_factor(self) -> float:
        """Scene units per Angstrom: the render coordinates are the file's times this."""
        return float(getattr(self, "_scale_factor", 1.0) or 1.0)
