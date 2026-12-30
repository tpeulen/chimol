"""Viewer: the colors methods (a mixin; see viewer.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    _DISPLAY_CONFIG,
    _build_chain_color_array,
    _build_element_color_array,
    _build_residue_color_array,
    _build_sequence_gradient_colors,
    _build_ss_color_array,
    _copy_array,
    as_rgba,
    hashlib,
    np,
)
from ._surface import Base


class ColorsMixin(Base):
    def clear_color_overrides(self) -> None:
        self._colors_per_residue_override = None
        self._colors_per_atom_override = None
        if self._coords is not None:
            self.update_view()
    def set_atom_features(
        self,
        features: dict[str, object] | None,
        *,
        meta: dict[str, dict] | None = None,
        object_id: str | None = None,
    ) -> None:
        """Attach arbitrary per-atom feature payloads to the active object."""

        def _sanitize_dict(data: dict[str, object] | None) -> dict[str, object]:
            if not data:
                return {}
            cleaned: dict[str, object] = {}
            for key, value in data.items():
                cleaned[str(key)] = _copy_array(value)
            return cleaned

        with self.activate_object(object_id):
            state = self._get_active_state()
            state.atom_features = _sanitize_dict(features)
            if meta is None:
                state.atom_feature_meta = {}
            else:
                cleaned_meta: dict[str, dict] = {}
                for key, info in meta.items():
                    if not isinstance(info, dict):
                        continue
                    cleaned_meta[str(key)] = {
                        str(sub_key): _copy_array(sub_val)
                        for sub_key, sub_val in info.items()
                    }
                state.atom_feature_meta = cleaned_meta

        if self._coords is not None:
            self.update_view()
    def clear_atom_features(self, *, object_id: str | None = None) -> None:
        self.set_atom_features(None, object_id=object_id)
    def set_atom_colors(self, colors: np.ndarray | None) -> None:
        if colors is None:
            self._colors_per_atom_override = None
        else:
            arr = np.asarray(colors, dtype=float)
            if arr.ndim != 2 or arr.shape[1] < 3:
                return
            if self._all_atom_coords is None:
                return
            n_atoms = int(np.asarray(self._all_atom_coords).shape[0])
            if arr.shape[0] != n_atoms:
                return
            if arr.shape[1] == 3:
                alpha = np.ones((arr.shape[0], 1), dtype=float)
                arr = np.concatenate([arr, alpha], axis=1)
            self._colors_per_atom_override = arr
        if self._coords is not None:
            self.update_view()
    def set_atom_color_override(
        self,
        indices: np.ndarray,
        colors: np.ndarray,
        *,
        object_id: str | None = None,
    ) -> bool:
        """Colour some atoms without disturbing the rest.

        :meth:`set_atom_colors` replaces the whole array, so it cannot express
        "colour this selection": everything outside it would have to be supplied
        too, and would be lost if it were not. Commands that colour a selection --
        ``spectrum``, ``color`` -- need this instead.

        Parameters
        ----------
        indices : numpy.ndarray
            Atom indices to set.
        colors : numpy.ndarray
            ``(len(indices), 3)`` or ``(len(indices), 4)`` colours.
        object_id : str, optional
            Object to colour; defaults to the active one.

        Returns
        -------
        bool
            False when the object carries no per-atom coordinates to colour.
        """
        with self.activate_object(object_id):
            coords = self._all_atom_coords
            if coords is None:
                return False
            n_atoms = int(np.asarray(coords).shape[0])

            current = self._colors_per_atom_override
            if current is None or np.asarray(current).shape[0] != n_atoms:
                # Start from whatever the object is currently drawn with, so
                # colouring a selection does not blank everything else.
                base = self._atom_rgba_array(n_atoms)
            else:
                base = np.asarray(current, dtype=float).copy()

            arr = np.asarray(colors, dtype=float)
            if arr.ndim != 2 or arr.shape[1] < 3:
                return False
            if arr.shape[1] == 3:
                arr = np.column_stack([arr, np.ones(arr.shape[0])])

            picked = np.asarray(indices, dtype=int)
            base[picked] = arr[:, :4]
            self._colors_per_atom_override = base

        self.update_view()
        return True
    def _representation_color(self, name: str) -> np.ndarray | None:
        """PyMOL's per-representation colour override, as RGBA, or ``None``.

        ``stick_color``, ``cartoon_color`` and ``surface_color`` each say "draw
        this representation in *this* colour, whatever the atoms are". PyMOL
        stores the absence of an override as the sentinel ``cColorDefault``
        (-1) and every representation applies the same one-line rule --
        ``c != cColorDefault ? c : ai->color`` (`RepCylBond.cpp`,
        `RepSurface.cpp`, `RepRibbon.cpp`) -- so there is one rule here too,
        read by each representation as it assembles its colours.

        Parameters
        ----------
        name : str
            ``"stick"``, ``"cartoon"`` or ``"surface"``.

        Returns
        -------
        numpy.ndarray or None
            ``(4,)`` RGBA, or ``None`` for "no override" -- which is the whole
            point: the caller then leaves the per-atom colours it already built
            exactly as they are.

        Notes
        -----
        Read from the configuration **here, where it is used**, so a live
        ``set stick_color, red`` reaches the next redraw. Caching it on the
        object at load time is what made three other settings inert.
        """
        spec = (_DISPLAY_CONFIG.get("colors") or {}).get(f"{name}_color")
        if spec is None:
            return None
        parsed = as_rgba(spec)
        if parsed is None:
            return None
        rgba = np.asarray(parsed, dtype=float)
        return rgba if np.isfinite(rgba).all() else None
    def _atom_rgba_array(self, n_atoms: int) -> np.ndarray:
        """Per-atom colours as currently drawn, as an ``(n, 4)`` array."""
        try:
            rgba = self._atom_rgba(self._colors_per_ca)
            arr = np.asarray(rgba, dtype=float)
            if arr.ndim == 2 and arr.shape[0] == n_atoms:
                if arr.shape[1] == 3:
                    return np.column_stack([arr, np.ones(n_atoms)])
                return arr[:, :4].copy()
        except Exception:
            pass
        return np.ones((n_atoms, 4), dtype=float)
    def set_residue_colors(self, colors: np.ndarray | None) -> None:
        if colors is None:
            self._colors_per_residue_override = None
        else:
            arr = np.asarray(colors, dtype=float)
            if arr.ndim != 2 or arr.shape[1] < 3:
                return
            if self._residue_ids is None:
                return
            n_res = int(np.asarray(self._residue_ids).shape[0])
            if arr.shape[0] != n_res:
                return
            if arr.shape[1] == 3:
                alpha = np.ones((arr.shape[0], 1), dtype=float)
                arr = np.concatenate([arr, alpha], axis=1)
            self._colors_per_residue_override = arr
        if self._coords is not None:
            self.update_view()
    def set_color_mode(self, mode: str) -> None:
        """Set coloring mode.

        Parameters
        ----------
        mode:
            "single" for uniform coloring, "by_residue" to color amino
            acids differently, or "by_secondary_structure" to color by
            secondary-structure state.
        """
        if mode not in (
            "single",
            "by_residue",
            "by_secondary_structure",
            "by_sequence",
            "by_element",
            "by_chain",
            "spectrum",
        ):
            return
        self._color_mode = mode
        if self._coords is not None:
            self.update_view()
    def get_residue_colors(
        self, object_id: str | None = None
    ) -> np.ndarray | None:
        """Return per-residue RGBA colors for an object.

        The result matches the colors used for the CA trace and other
        residue-based representations, including the current ``color_mode``
        and any explicit per-residue overrides.
        """
        with self.activate_object(object_id):
            try:
                coords = self._ca_coords_2d()
            except Exception:
                return None
            if coords is None:
                return None
            n_points = int(coords.shape[0])
            if n_points <= 0:
                return None

            # The same colour computation the scene builder uses, and *only*
            # that. This used to call `_build_scene_for_current_object`, which
            # rebuilds every representation to recover one array -- and the
            # sequence strip asks for these colours once per object on every
            # frame, from inside `paintGL`. With a surface shown that meant a
            # density grid, marching cubes, gradients and ambient occlusion
            # sixty times a second.
            try:
                self._recompute_colors_per_ca(n_points)
            except Exception:
                pass

            cols = getattr(self, "_colors_per_ca", None)
            if cols is None:
                return None
            try:
                arr = np.asarray(cols, dtype=float)
            except Exception:
                return None
            if arr.ndim != 2 or arr.shape[0] != n_points:
                return None
            return arr.copy()
    def _atom_rgba(self, colors_per_ca: np.ndarray | None) -> np.ndarray | None:
        """Per-atom RGBA, expanded from the per-residue colours when needed."""
        if self._all_atom_coords is None:
            return None
        n_atoms = self._all_atom_coords.shape[0]

        override = getattr(self, "_colors_per_atom_override", None)
        if override is not None:
            arr = np.asarray(override, dtype=float)
            if arr.ndim == 2 and arr.shape[0] == n_atoms:
                # NaN rows mean "no override here" (`color red, chain E`
                # leaves chain S's rows NaN). Returned as they were, they
                # reached the sticks as NaN colours and the whole scene
                # failed to upload -- the view froze on the previous frame.
                unset = ~np.isfinite(arr).all(axis=1)
                if not unset.any():
                    return arr
                base = self._atom_rgba_base(colors_per_ca, n_atoms)
                arr = arr.copy()
                if base is not None and base.shape[0] == n_atoms:
                    arr[unset] = base[unset, : arr.shape[1]] if base.shape[1] >= arr.shape[1] \
                        else np.column_stack([base[unset], np.ones(int(unset.sum()))])
                else:
                    arr[unset] = np.asarray(self._base_color_single, dtype=float)[: arr.shape[1]]
                return arr
        return self._atom_rgba_base(colors_per_ca, n_atoms)

    def _atom_rgba_base(self, colors_per_ca, n_atoms: int):
        """Per-atom RGBA before any per-atom override (residue, else element colours)."""
        atoms = self._atoms
        if (
            colors_per_ca is not None
            and atoms is not None
            and self._residue_ids is not None
            and "res_id" in (atoms.dtype.names or ())
        ):
            try:
                lookup = {
                    int(rid): colors_per_ca[i]
                    for i, rid in enumerate(np.asarray(self._residue_ids))
                    if i < len(colors_per_ca)
                }
                base = np.asarray(self._base_color_single, dtype=float)
                return np.array(
                    [lookup.get(int(r), base) for r in np.asarray(atoms["res_id"])],
                    dtype=float,
                )
            except Exception:
                pass

        # Element colours are the useful fallback for a wireframe: it is how you
        # read atom identity when there is no shading to go on.
        if atoms is not None and "element" in (atoms.dtype.names or ()):
            try:
                return _build_element_color_array(
                    np.asarray(atoms["element"]), n_atoms
                )
            except Exception:
                pass
        return None
    def _ca_rgba(self, n_points: int) -> np.ndarray | None:
        """Per-residue RGBA projected down from the per-atom override.

        The mirror image of :meth:`_atom_rgba`, and it exists for the same
        reason: there are two colour arrays -- one per atom, one per residue --
        and a command that writes only one of them silently fails to colour
        whatever reads the other. ``spectrum`` writes per-atom colours, the
        cartoon and the trace read per-residue ones, so ``spectrum count,
        rainbow`` left the cartoon showing the load-time gradient. Nothing
        errored; the picture was simply the wrong colours.

        A residue takes its CA atom's colour where there is one -- that is the
        atom the cartoon spline is drawn through -- and the mean of its atoms
        otherwise, which is what a ligand or a nucleic acid residue gets.

        Parameters
        ----------
        n_points : int
            Number of residues, i.e. the length of the per-residue arrays.

        Returns
        -------
        numpy.ndarray or None
            ``(n_points, 4)`` colours, or None when there is no per-atom
            override to project or the arrays do not line up. A residue no
            overridden atom belongs to is NaN, i.e. it abstains -- the caller
            blends on the finite mask so that a partial override leaves the
            rest of the colouring alone.
        """
        override = getattr(self, "_colors_per_atom_override", None)
        if override is None:
            return None
        atoms = self._atoms
        res_ids = self._residue_ids
        if atoms is None or res_ids is None:
            return None
        names = atoms.dtype.names or ()
        if "res_id" not in names:
            return None

        ov = np.asarray(override, dtype=float)
        atom_res = np.asarray(atoms["res_id"])
        if ov.ndim != 2 or ov.shape[0] != atom_res.shape[0]:
            return None

        res_ids = np.asarray(res_ids)
        if res_ids.shape[0] != n_points:
            return None

        # The sequence strip re-reads this on every chrome repaint -- colouring
        # is a *command* and there is no signal for it -- so on a quarter of a
        # million residues the whole projection was being redone sixty times a
        # second.
        #
        # Keyed on the state's assignment counters. This used to hash the
        # override's 7.5 MB of content on every chrome repaint -- ~3 ms -- and
        # the comment explaining why said the array was "re-derived in place by
        # the colour commands, so its identity survives a change it must not
        # survive". It is not, any more: the colour commands copy before they
        # edit and assign the result, the state counts the assignment
        # (`_MolViewObjectState.__setattr__`), and a counter cannot be reused
        # the way an address can.
        state = self._get_active_state()
        revisions = state.__dict__.get("_field_revisions") or {}
        result_key = (
            tuple(revisions.get(name, 0) for name in
                  ("colors_per_atom_override", "atoms", "residue_ids")),
            ov.shape, int(n_points),
        )
        cached = getattr(self, "_ca_rgba_cache", None)
        if cached is not None and cached[0] == result_key:
            return cached[1]

        is_ca, matched, i_res = self._residue_projection(atoms, res_ids, n_points)

        # Every step below used to be a Python loop over the atoms, and on an
        # integrative model that is a quarter of a million of them -- 683 ms,
        # paid on *every chrome repaint*, which is what made rotating the
        # nuclear pore run at 8 fps while the molecule itself drew in 2 ms.
        # There is nothing sequential here; it is a scatter and two reductions.
        usable = matched & np.isfinite(ov).all(axis=1)
        counts = np.bincount(i_res[usable], minlength=n_points)
        sums = np.empty((n_points, 4), dtype=float)
        for channel in range(4):
            sums[:, channel] = np.bincount(
                i_res[usable], weights=ov[usable, channel], minlength=n_points
            )

        # The CA of a residue wins over the mean of its atoms, and the *first*
        # CA wins over any later one -- `np.unique` on a stable order is what
        # picks that out, where the loop relied on a `ca_seen` flag.
        ca_atoms = np.flatnonzero(usable & is_ca)
        ca_seen = np.zeros(n_points, dtype=bool)
        ca_cols = np.zeros((n_points, 4), dtype=float)
        if ca_atoms.size:
            first_residues, first_atoms = np.unique(i_res[ca_atoms], return_index=True)
            ca_seen[first_residues] = True
            ca_cols[first_residues] = ov[ca_atoms[first_atoms]]

        out = np.empty((n_points, 4), dtype=float)
        empty = counts == 0
        with np.errstate(invalid="ignore"):
            out[:] = sums / np.maximum(counts, 1)[:, None]
        out[ca_seen] = ca_cols[ca_seen]
        out[:, 3] = 1.0
        # A residue no overridden atom belongs to abstains -- it must not be
        # given the base colour here. The override is normally partial (``color
        # red, resi 4`` touches one residue), and the caller assigns this array
        # wholesale, so a fallback colour would flatten the colour mode and the
        # per-residue override for every residue the user did not name.
        out[empty] = np.nan
        out.flags.writeable = False
        self._ca_rgba_cache = (result_key, out)
        return out
    #: The state `_recompute_colors_per_ca` reads, and nothing else.
    _CA_COLOUR_INPUTS = (
        "color_mode", "secondary_structure", "residue_names",
        "residue_chain_ids", "atoms", "residue_ids",
        "colors_per_residue_override", "colors_per_atom_override",
    )

    def _ca_colour_inputs(self, n_points: int) -> tuple:
        """Everything :meth:`_recompute_colors_per_ca` reads, as one value.

        The state's own assignment counters, not the addresses of the arrays:
        an address is reused. Keyed on addresses, `color green` freed one
        override array, numpy handed the replacement the same address and the
        same size, and the cache below served the colour before it -- yellow,
        confidently.
        """
        state = self._get_active_state()
        revisions = state.__dict__.get("_field_revisions") or {}
        base = self._base_color_single
        return (
            int(n_points),
            str(self._color_mode),
            tuple(np.asarray(base, dtype=float).ravel().tolist()) if base is not None else None,
            tuple(revisions.get(name, 0) for name in self._CA_COLOUR_INPUTS),
        )

    def _recompute_colors_per_ca(self, n_points: int) -> np.ndarray | None:
        """Recompute ``_colors_per_ca`` from the colour mode and the overrides.

        Split out of :meth:`_build_scene_for_current_object` because
        :meth:`get_residue_colors` needs *only this*. It used to get it by
        calling the scene builder, which rebuilds every representation to
        recover one array -- and the sequence strip asks for those colours
        **once per object, every frame**, from inside ``paintGL``. On a surface
        that meant re-running the density grid, marching cubes, the gradients
        and the ambient occlusion sixty times a second: 86 ms of the 82 ms
        frame, and the reason frame time did not move when the window was
        resized. The comment at the call site said reading them back "is a
        cached array copy, which costs nothing".

        Parameters
        ----------
        n_points : int
            Number of residues the array must cover.

        Returns
        -------
        numpy.ndarray or None
            The finalised ``(n_points, 4)`` colours, also stored on the viewer.
        """
        # A read must not be a write. The sequence strip asks for these colours
        # once per object on every repaint, and this method *assigns* on every
        # branch -- so every object was permanently dirty, and colouring one
        # object of seven rebuilt six of them. Keyed on the inputs, the
        # repeated call recomputes nothing and announces nothing.
        state = self._get_active_state()
        key = self._ca_colour_inputs(n_points)
        if (
            getattr(state, "_colors_per_ca_key", None) == key
            and getattr(self, "_colors_per_ca", None) is not None
        ):
            return self._colors_per_ca

        if (
            self._color_mode == "by_secondary_structure"
            and self._secondary_structure is not None
        ):
            self._colors_per_ca = _build_ss_color_array(
                self._secondary_structure, n_points
            )
        elif self._color_mode == "by_residue" and self._residue_names is not None:
            self._colors_per_ca = _build_residue_color_array(
                self._residue_names, n_points
            )
        elif self._color_mode == "by_sequence":
            self._colors_per_ca = _build_sequence_gradient_colors(n_points)
        elif self._color_mode == "by_element":
            elements = None
            if self._atoms is not None and "element" in self._atoms.dtype.names:
                elements = self._atoms["element"]
            self._colors_per_ca = _build_element_color_array(elements, n_points)
        elif self._color_mode == "by_chain":
            self._colors_per_ca = _build_chain_color_array(self._residue_chain_ids, n_points)
        elif self._color_mode == "spectrum":
            # PyMOL 'spectrum' usually defaults to b-factor or sequence.
            # For now, let's use sequence gradient if no values provided.
            # In a fuller impl, we'd check for B-factor data.
            self._colors_per_ca = _build_sequence_gradient_colors(n_points)
        else:
            base = np.asarray(self._base_color_single, dtype=float)
            self._colors_per_ca = np.tile(base, (n_points, 1))

        # Apply optional per-residue color overrides on top of the base colors.
        try:
            ov = getattr(self, "_colors_per_residue_override", None)
        except Exception:
            ov = None
        if ov is not None:
            try:
                ov_arr = np.asarray(ov, dtype=float)
            except Exception:
                ov_arr = None
            if (
                ov_arr is not None
                and ov_arr.ndim == 2
                and ov_arr.shape[0] == n_points
            ):
                base_cols = self._colors_per_ca
                if base_cols is None or base_cols.shape != ov_arr.shape:
                    base = np.asarray(self._base_color_single, dtype=float)
                    base_cols = np.tile(base, (n_points, 1))
                # A *copy*, because the overrides below are written in place and
                # the array underneath may be shared -- the sequence gradient is
                # cached and handed out read-only, so `asarray` here (which does
                # not copy an array that is already float64) would either raise
                # or, without the read-only flag, silently bake one object's
                # overrides into every later caller's colours.
                base_cols = np.array(base_cols, dtype=float, copy=True)
                mask = np.all(np.isfinite(ov_arr), axis=1)
                if mask.any():
                    base_cols[mask] = ov_arr[mask]
                self._colors_per_ca = base_cols

        # And the per-*atom* override on top of that. It has to be folded in
        # here, at the one place the per-residue array is finalised, because the
        # cartoon and the trace read only that array -- see _ca_rgba.
        projected = self._ca_rgba(n_points)
        if projected is not None:
            base_cols = self._colors_per_ca
            # A copy, always: `asarray` hands back the *same* array when it is
            # already float64, so the blend below edited the stored colours in
            # place and then assigned them to themselves -- a change with no
            # new address and no bumped revision, which nothing downstream can
            # see now that identity is what says "this changed".
            base_cols = (
                np.array(base_cols, dtype=float, copy=True)
                if base_cols is not None and np.shape(base_cols) == projected.shape
                else np.tile(np.asarray(self._base_color_single, dtype=float), (n_points, 1))
            )
            mask = np.all(np.isfinite(projected), axis=1)
            base_cols[mask] = projected[mask]
            self._colors_per_ca = base_cols

        state._colors_per_ca_key = key      # underscored: bookkeeping, not state
        return self._colors_per_ca
