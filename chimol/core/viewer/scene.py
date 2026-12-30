"""Viewer: the scene methods (a mixin; see viewer.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    Any,
    BuildContext,
    Geometry,
    Material,
    REPRESENTATIONS,
    SURFACE_QUALITY,
    Scene,
    SceneObject,
    _DISPLAY_CONFIG,
    _MolViewObjectState,
    _bead_mask,
    _build_element_color_array,
    _build_sphere_mesh,
    _coerce_covariance_array,
    _dash_segments,
    _estimate_ambient_occlusion,
    _expand_occlusion,
    _generate_cartoon_tube_arrays,
    _generate_cartoon_tube_arrays_many,
    _generate_nucleic_cartoon_arrays,
    _generate_surface_mesh_edt,
    _generate_surface_mesh_from_density,
    _generate_surface_mesh_from_gaussians,
    _generate_surface_mesh_from_points,
    _generate_trace_arrays,
    _get_surface_atom_mask,
    _is_bead_model,
    occlusion_wanted,
    _surface_grid_cap,
    apply_surface_quality,
    contextmanager,
    directional_occlusion,
    is_splat_quality,
    logger,
    np,
    occlusion_from_spheres,
    rep_view,
    shade_from_atoms,
)
from ._surface import Base


#: Which `transparency` family a scene object belongs to, by the name its
#: builder gives it (``<object>:<name>``).
_SURFACE_PARTS = ("surface", "metaballs", "mesh", "isosurface")
_CARTOON_PARTS = ("cartoon", "trace", "nucleic", "ribbon", "tube")


def transparency_family(object_id: str) -> str:
    """``surface``, ``cartoon`` or ``atoms`` for a scene object id."""
    name = str(object_id).split(":", 1)[-1].lower()
    if name.startswith(_SURFACE_PARTS):
        return "surface"
    if name.startswith(_CARTOON_PARTS):
        return "cartoon"
    return "atoms"


def _with_object_look(objects, entry):
    """``objects`` carrying the entry's own ``material`` and
    ``transparency`` (WP8).

    Applied after the geometry cache, on copies: neither is geometry, and
    changing either must not rebuild a cartoon.
    """
    state = getattr(entry, "state", None)
    material = getattr(state, "material", None)
    transparency = getattr(state, "transparency", None)
    if not material and not transparency:
        return objects
    import dataclasses  # noqa: PLC0415

    out = []
    for obj in objects:
        base = obj.material if obj.material is not None else Material()
        if material:
            base = dataclasses.replace(base, lighting=dict(material))
        changes = {"material": base}
        alpha = (transparency or {}).get(transparency_family(obj.id))
        if alpha is not None and obj.render_mode != "overlay":
            alpha = float(min(max(alpha, 0.0), 1.0))
            geometry = obj.geometry
            colors = getattr(geometry, "colors", None)
            if colors is not None and len(colors) and np.asarray(colors).shape[-1] >= 4:
                # The alpha is the object's, not a factor on the builder's: a
                # surface shipped at 0.85 is made opaque by `transparency 0`.
                colors = np.array(colors, dtype=np.float32, copy=True)
                colors[:, 3] = 1.0
                changes["geometry"] = dataclasses.replace(geometry, colors=colors)
            changes["material"] = dataclasses.replace(base, opacity=alpha)
            changes["render_mode"] = "transparent" if alpha < 0.999 else "opaque"
        out.append(dataclasses.replace(obj, **changes))
    return out



def _segment_bounds_vectorised(res_ids, chain_ids, n: int):
    """The cartoon's chain segments -- a break where the chain changes or the
    residue number does not step by one -- without a Python loop per residue.

    Returns ``None`` when the arrays cannot be read as strings and integers;
    the caller's per-residue loop is the definition and handles those.
    """
    if res_ids is None and chain_ids is None:
        return None
    try:
        gap = np.zeros(max(n - 1, 0), dtype=bool)
        if chain_ids is not None:
            chains = np.char.strip(np.asarray(chain_ids).astype(str))
            gap |= chains[:-1] != chains[1:]
        if res_ids is not None:
            res = np.asarray(res_ids)
            if res.dtype.kind not in "iu":
                return None
            res = res.astype(np.int64)
            gap |= (res[1:] - res[:-1]) != 1
    except Exception:  # noqa: BLE001 - the loop decides
        return None
    starts = np.concatenate(([0], np.flatnonzero(gap) + 1))
    ends = np.concatenate((starts[1:], [n]))
    bounds = [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= 2]
    if not bounds and n >= 2:
        bounds = [(0, n)]
    return bounds

class SceneMixin(Base):
    def _clear_items(self) -> None:
        if self.renderer is not None:
            try:
                self.renderer.clear()
            except Exception:
                pass
    @contextmanager
    def suspend_updates(self):
        """Collapse every redraw inside the block into one at the end.

        A command that touches several things -- a frame, an overlay and a
        panel -- otherwise pays for a full scene rebuild per touch, and the
        first two are never seen. Counted, so nesting is safe, and the redraw
        still happens if the block raises: a half-drawn scene left behind
        because something failed is worse than the failure. A redraw that was
        to frame the model does so at the end.
        """
        self._update_depth = getattr(self, "_update_depth", 0) + 1
        try:
            yield
        finally:
            self._update_depth -= 1
            if self._update_depth <= 0:
                self._update_depth = 0
                fit, self._fit_when_resumed = getattr(self, "_fit_when_resumed", False), False
                self.update_view(fit_camera=fit)
    def _occlusion_occluders(
        self, override: str | None = None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return what casts the ambient occlusion, with radii, in scene units.

        By default this is the **residue trace**, not the atoms. A cartoon
        ribbon threads straight through its own side chains, so occluding it
        with every atom buries the whole molecule in shadow — the ribbon is
        surrounded by geometry that is not being drawn. Coarse residue-sized
        occluders stand for the bulk of the fold instead, which is what should
        darken a groove between two helices.

        Set ``occlusion.occluders`` to ``"atoms"`` for the all-atom set, which
        suits space-filling representations where the atoms *are* the picture.

        Parameters
        ----------
        override : str or None
            ``"atoms"`` or ``"residues"``, taking precedence over the config.
            Representations that know which is right for them pass it.

        Returns
        -------
        tuple or None
            ``(centres, radii)``, or ``None`` when there is nothing to occlude
            with.
        """
        cfg = _DISPLAY_CONFIG.get("occlusion") or {}
        scale = float(getattr(self, "_scale_factor", 1.0) or 1.0)
        choice = override or str(cfg.get("occluders", "residues"))
        use_atoms = choice.lower() == "atoms"

        centres = radii = None
        if use_atoms:
            centres = getattr(self, "_all_atom_coords", None)
            radii = getattr(self, "_all_atom_radii", None)
        if centres is None:
            centres = getattr(self, "_coords", None)
            radii = None
        if centres is None:
            return None

        pts = np.asarray(centres, dtype=float)
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] != 3:
            return None

        if radii is not None:
            rad = np.asarray(radii, dtype=float).reshape(-1)
            if rad.shape[0] != pts.shape[0]:
                rad = None
        else:
            rad = None
        if rad is None:
            # One sphere standing in for a whole residue, so it is sized like a
            # residue rather than like an atom.
            rad = np.full(
                pts.shape[0], float(cfg.get("residue_radius", 3.2)) * scale
            )
        return pts, rad
    def _per_vertex_occlusion_available(self) -> bool:
        """Whether the fine per-vertex bake will actually shade a mesh.

        Mirrors :meth:`_shade_by_occlusion`'s preconditions so a caller can ask,
        *before* a mesh exists, whether that mesh will come back shaded. The
        coarse per-residue estimate is the fallback for precisely this question
        and must not run alongside the fine bake, or the geometry darkens twice.

        Keeping the two in one place is the point: they were separate conditions
        that disagreed, which is how switching occlusion off became the only way
        to see any.

        Returns
        -------
        bool
            ``True`` when a call to :meth:`_shade_by_occlusion` would return a
            non-``None`` occlusion array.
        """
        if not occlusion_wanted(getattr(self, "_draft_quality", False)):
            return False
        cfg = _DISPLAY_CONFIG.get("occlusion") or {}
        if float(cfg.get("darkness", 0.7)) <= 0.0:
            return False
        try:
            return self._occlusion_occluders() is not None
        except Exception:
            return False
    def _shade_by_occlusion(
        self,
        verts: np.ndarray,
        norms: np.ndarray,
        cols: np.ndarray | None,
        *,
        occluders: str | None = None,
        self_radii: np.ndarray | None = None,
        casters: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Darken mesh vertex colours by their ambient occlusion.

        With ``multishadow`` > 0 (PRD-128 WP5: ``lighting multishadow=N``, or
        ``render_mode quality``) the occlusion is the multi-direction shadow
        bake (:mod:`chimol.render.multishadow`) instead of the neighbourhood
        estimate; ``self_radii`` says the points are sphere centres (the
        impostor atoms) rather than surface vertices.

        Baked here rather than computed per frame: the occlusion of a rigid
        molecule does not depend on the camera, so paying for it once per rebuild
        costs nothing while the view moves and cannot shimmer the way a
        screen-space estimate does.

        A mesh above :attr:`_OCCLUSION_SAMPLE_FLOOR` vertices is not baked in
        full. Every *stride*-th vertex is shaded and the rest are filled by
        nearest-sampled interpolation, because the occlusion field varies
        smoothly over a surface and a sphere mesh has far more vertices than
        smoothness demands. The bake's cost then follows the sampled count,
        which is also what is charged against
        :attr:`_OCCLUSION_VERTEX_BUDGET`.

        Parameters
        ----------
        verts, norms : numpy.ndarray
            ``(N, 3)`` mesh vertices and their normals, in scene units.
        cols : numpy.ndarray or None
            ``(N, 4)`` RGBA vertex colours to modulate.
        occluders : str or None
            ``"atoms"`` or ``"residues"``; see :meth:`_occlusion_occluders`.
        casters : tuple or None
            ``(centres, radii)`` to occlude with instead of either set: the
            sticks bake against the atoms they draw, so three
            residues shown alone are not darkened by a protein that is hidden.

        Returns
        -------
        tuple
            ``(colours, occlusion)``. The occlusion is handed on to the backend
            as well, so it can damp the light that does not come from the surface
            colour; it is ``None`` when occlusion is off or could not be
            computed.
        """
        return self._shade_by_occlusion_batch(
            [(verts, norms, cols)], occluders=occluders, self_radii=self_radii,
            casters=casters)[0]

    def _shade_by_occlusion_batch(
        self,
        items,
        *,
        occluders: str | None = None,
        self_radii: np.ndarray | None = None,
        casters: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> list:
        """:meth:`_shade_by_occlusion` for several meshes with one bake.

        Each ``(verts, norms, cols)`` is sampled and charged against the
        vertex budget exactly as a call of its own would be, in order; the
        vertices that are shaded are then baked **together** -- one occlusion
        dispatch and one shadow dispatch over the same casters instead of one
        each per mesh -- and split back. The bake is per vertex (the casters
        are the atoms, not the meshes), so the values are the ones the
        separate calls computed. The cartoon of a structure with a hundred
        chain segments made a hundred of each (PRD-128, cartoon build speed).
        """
        out = [(cols, None) for _verts, _norms, cols in items]
        live = [i for i, item in enumerate(items) if item[2] is not None]
        if not live:
            return out
        if not occlusion_wanted(getattr(self, "_draft_quality", False)):
            # Off, or mid-scrub with `occlusion.during_playback` unset: this
            # frame is about to be replaced, and `_note_frame_change` schedules
            # the full-quality redraw for when it stops.
            return out
        cfg = _DISPLAY_CONFIG.get("occlusion") or {}

        darkness = float(cfg.get("darkness", 0.7))
        if darkness <= 0.0:
            return out

        if casters is None:
            casters = self._occlusion_occluders(occluders)
        if casters is None:
            return out
        centres, radii = casters
        # The gigastructure guard: baking occlusion over millions of occluders
        # builds a neighbour grid measured in gigabytes before a single shade
        # is computed. The 3.45M-atom postsynapse died here; the 234k-bead
        # nuclear pore (the largest thing that baked before) stays under the cap.
        if centres.shape[0] > 400_000:
            logger.info(
                "skipping ambient-occlusion bake over %d occluders "
                "(gigastructure guard)",
                centres.shape[0],
            )
            return out

        # The bake costs vertices times occluder neighbourhood, so a sphere mesh
        # for a protein of a few thousand atoms is over a million vertices and
        # tens of seconds of bake. The occlusion field varies smoothly along a
        # surface, so sampling every *stride*-th vertex and interpolating the
        # gaps loses almost nothing while cutting the cost by the stride.
        # ``None`` means the mesh is small enough to shade in full.
        floor = int(self._OCCLUSION_SAMPLE_FLOOR)
        jobs = []
        for i in live:
            verts, norms, cols = items[i]
            n_verts = int(verts.shape[0])
            sample = None
            if n_verts > floor:
                stride = max(1, int(np.ceil(n_verts / float(floor))))
                sample = np.arange(0, n_verts, stride, dtype=int)
                verts_use = verts[sample]
                norms_use = norms[sample]
            else:
                verts_use = verts
                norms_use = norms
            if not self._occlusion_within_budget(verts_use.shape[0]):
                continue
            jobs.append((i, sample, n_verts, verts_use, norms_use))
        if not jobs:
            return out

        all_verts = np.concatenate([np.asarray(j[3], dtype=float) for j in jobs]) \
            if len(jobs) > 1 else jobs[0][3]
        all_norms = np.concatenate([np.asarray(j[4], dtype=float) for j in jobs]) \
            if len(jobs) > 1 else jobs[0][4]
        own = None
        if self_radii is not None:
            # Only a single mesh carries per-vertex radii (the impostor atoms).
            own = self_radii if len(jobs) == 1 else None

        scale = float(getattr(self, "_scale_factor", 1.0) or 1.0)
        try:
            occ_all = self._multishadow(all_verts, all_norms, centres, radii, cfg,
                                        self_radii=own,
                                        sample=jobs[0][1] if len(jobs) == 1 else None)
            if occ_all is None:
                occ_all = occlusion_from_spheres(
                    all_verts,
                    all_norms,
                    centres,
                    radii,
                    max_distance=float(cfg.get("max_distance", 10.0)) * scale,
                    strength=float(cfg.get("strength", 1.4)),
                )
        except Exception:
            logger.warning("Ambient occlusion failed; drawing unshaded",
                           exc_info=True)
            return out
        if occ_all is None:
            return out

        shadow_all = self._directional_shadow(
            all_verts, all_norms, centres, radii, cfg, scale
        )

        offset = 0
        for i, sample, n_verts, verts_use, _norms_use in jobs:
            count = int(verts_use.shape[0])
            occ = occ_all[offset:offset + count]
            shadow = None if shadow_all is None else shadow_all[offset:offset + count]
            offset += count
            cols = items[i][2]
            if sample is not None:
                occ = _expand_occlusion(occ, sample, n_verts)
                if shadow is not None:
                    shadow = _expand_occlusion(shadow, sample, n_verts)

            if occ.shape[0] != cols.shape[0]:
                continue

            shaded = np.array(cols, dtype=float, copy=True)
            shaded[:, :3] *= (1.0 - darkness * occ)[:, None]

            # Ambient occlusion says how *enclosed* a point is; a cast shadow
            # says whether anything stands between it and the light. They are
            # different cues and the second is what PyMOL's interactive view
            # has no equivalent of at all -- it casts shadows only when
            # raytracing.
            if shadow is not None:
                shadow_darkness = float(cfg.get("shadow_darkness", 0.45))
                shaded[:, :3] *= (1.0 - shadow_darkness * shadow)[:, None]
                # Fold the shadow into the occlusion channel the backend damps
                # its non-surface lighting by, so a shadowed crevice does not
                # get its ambient and rim light back.
                occ = np.clip(occ + (1.0 - occ) * shadow, 0.0, 1.0)

            out[i] = (np.clip(shaded, 0.0, 1.0), occ)
        return out
    def _multishadow(self, verts, norms, centres, radii, cfg, *, self_radii=None,
                     sample=None) -> np.ndarray | None:
        """The multishadow bake's occlusion, or ``None`` when it is not selected.

        ``None`` also when the machine has no GPU: the caller then takes the
        neighbourhood estimate, as before.
        """
        from ...render.presets import multishadow_directions  # noqa: PLC0415

        count = multishadow_directions()
        if count <= 0:
            return None
        from ...render.multishadow import multishadow_occlusion  # noqa: PLC0415

        own = None
        if self_radii is not None:
            own = np.asarray(self_radii, dtype=float).reshape(-1)
            if sample is not None and own.shape[0] != verts.shape[0]:
                own = own[sample]
        return multishadow_occlusion(
            verts, norms, centres, radii, directions=count,
            map_size=int(cfg.get("ms_map_size", 512) or 512),
            depth_bias=float(cfg.get("ms_depth_bias", 0.01) or 0.0),
            self_radii=own)
    def _occlusion_within_budget(self, vertex_count: int) -> bool:
        """Whether this object is small enough to be worth shading.

        Bounded by a setting rather than by the file, as the map voxel budget is.
        Reported once per object, because silently dropping a visual is how a
        renderer ends up with a look nobody can account for. ``vertex_count`` is
        the number of vertices that would actually be baked -- already sampled,
        for a mesh above ``_OCCLUSION_SAMPLE_FLOOR``.
        """
        try:
            per_segment = int(vertex_count)
        except Exception:
            return True
        total = int(getattr(self, "_occlusion_vertices_this_build", 0)) + per_segment
        self._occlusion_vertices_this_build = total
        if total <= self._OCCLUSION_VERTEX_BUDGET:
            return True
        if not getattr(self, "_occlusion_budget_reported", False):
            self._occlusion_budget_reported = True
            logger.info(
                "chimol: past %d shaded vertices; drawing without baked "
                "occlusion. It costs more than it shows on a model this large.",
                self._OCCLUSION_VERTEX_BUDGET,
            )
        return False
    def _directional_shadow(
        self,
        verts: np.ndarray,
        norms: np.ndarray,
        centres: np.ndarray,
        radii: np.ndarray,
        cfg: dict,
        scale: float,
    ) -> np.ndarray | None:
        """Per-vertex shadowing of the key light, or ``None`` when disabled."""
        if not bool(cfg.get("shadows", True)):
            return None
        # PRD-128 WP5: the baked shadow is the performance path. A frame that
        # takes its shadows from the map (or none) must not get them twice.
        from ...render.presets import effective  # noqa: PLC0415

        if str(effective("shadows")) != "baked":
            return None
        # PyMOL's `light` default is (-0.4, -0.4, -1): the direction the light
        # *travels*, so the shadow ray runs the other way, toward the source. A
        # pure headlight casts almost nothing the camera can see, which is why
        # this is off-axis rather than reusing the viewport's light direction.
        light = cfg.get("shadow_direction", [0.4, 0.4, 1.0])
        try:
            shadow = directional_occlusion(
                verts,
                norms,
                centres,
                radii,
                np.asarray(light, dtype=float),
                max_distance=float(cfg.get("shadow_distance", 20.0)) * scale,
                softness=float(cfg.get("shadow_softness", 1.6)),
                strength=float(cfg.get("shadow_strength", 1.0)),
            )
        except Exception:
            logger.warning("Directional shadowing failed", exc_info=True)
            return None
        if shadow is None or shadow.shape[0] != verts.shape[0]:
            return None
        return shadow
    def _update_cartoon(
        self, coords: np.ndarray, n_points: int, config: dict, colors: np.ndarray | None
    ) -> list[SceneObject]:
        scene_objects: list[SceneObject] = []
        if not self._show_cartoon:
            return scene_objects

        ao_radius = float(config.get("ao_radius", 4.0))
        ao_max = int(config.get("ao_max_neighbors", 16))
        ao_strength = float(config.get("ao_strength", 0.45))

        # Check for nucleic acid residues to exclude them from the regular cartoon path
        nucleic_names = {
            "DA", "DC", "DG", "DT", "A", "C", "G", "T", "U",
            "2DA", "2DC", "2DG", "2DT",
            "RA", "RC", "RG", "RU", "I",
            "5MC", "5HC", "OMC", "H2U", "PSU", "M2G", "1MA", "7MG",
            "D2A", "D2C", "D2G", "D2T", "R2A", "R2C", "R2G", "R2U",
        }
        # Which residues are nucleic is a fact about the residue *names*, so it
        # is the same in every frame of a trajectory -- but this walked all 570
        # of them in Python, with a str/strip/upper each, on every redraw.
        is_nuc_residue = np.zeros(n_points, dtype=bool)
        if self._residue_names is not None and len(self._residue_names) == n_points:
            try:
                names = np.asarray(self._residue_names)
                upper = np.char.upper(np.char.strip(names.astype(str)))
                is_nuc_residue = np.isin(upper, tuple(nucleic_names))
            except Exception:
                # A name array NumPy cannot coerce; fall back per residue rather
                # than treating everything as protein.
                for i, rname in enumerate(self._residue_names):
                    try:
                        rname_str = str(rname).strip().upper()
                    except Exception:
                        rname_str = ""
                    if rname_str in nucleic_names:
                        is_nuc_residue[i] = True

        non_nuc_mask = ~is_nuc_residue

        coords_cartoon = coords
        colors_for_tube = colors
        # `cartoon_color` applies to the cartoon and to nothing else, so it is
        # read here rather than folded into `_colors_per_ca` -- that array is
        # shared with the trace, which PyMOL colours through `ribbon_color`.
        cartoon_override = self._representation_color("cartoon")
        if cartoon_override is not None:
            colors_for_tube = np.tile(cartoon_override, (n_points, 1))
        idx_all = np.arange(n_points, dtype=int)
        idx_cartoon = idx_all

        # Apply per-residue cartoon mask by subselecting the CA points
        # used to build the tube, and exclude nucleic residues.
        cartoon_rows = self.drawable_rows(self._cartoon_mask, n_points)
        mask = non_nuc_mask if cartoon_rows is None else (cartoon_rows & non_nuc_mask)

        coords_cartoon = coords[mask]
        idx_cartoon = idx_all[mask]
        if colors_for_tube is not None:
            colors_for_tube = colors_for_tube[mask]

        # The per-residue neighbour count here is superseded by the per-vertex
        # occlusion applied to the finished mesh, which is normal-aware and an
        # order of magnitude finer. Running both would darken the cartoon twice,
        # so this is a *fallback* -- it runs only when the fine bake will not.
        #
        # It was gated on `not enabled`, which made switching occlusion **off**
        # the only way to see any: the fine bake contributes nothing to a tube
        # cartoon, so the fallback was the sole source of shading and appeared
        # exactly when the user asked for none. Asking "is occlusion on, and is
        # the fine bake going to run?" gets both directions right, and keeps the
        # mutual exclusion the comment above is about.
        occ_ca = None
        # Not while frames are arriving faster than anyone can look at them.
        # `_shade_by_occlusion` has always asked this; these direct calls did
        # not, so a playing trajectory paid for an ambient-occlusion estimate
        # per frame -- 6.5 ms of a 46 ms frame, measured on a 464-frame
        # trajectory -- for shading that is replaced 30 times a second. The
        # settle timer bakes the good version as soon as the frames stop, so
        # what anyone actually looks at is unchanged.
        if (
            occlusion_wanted(getattr(self, "_draft_quality", False))
            and not self._per_vertex_occlusion_available()
        ):
            try:
                occ_ca = _estimate_ambient_occlusion(
                    coords_cartoon,
                    radius=ao_radius,
                    max_neighbors=ao_max,
                )
            except Exception:
                occ_ca = None

        if (
            occ_ca is not None
            and np.asarray(occ_ca).shape[0] == coords_cartoon.shape[0]
            and colors_for_tube is not None
        ):
            colors_for_tube = colors_for_tube.copy()
            occ_ca_arr = np.asarray(occ_ca, dtype=float)
            shade = (1.0 - ao_strength) + ao_strength * (1.0 - occ_ca_arr)
            colors_for_tube[:, :3] *= shade.reshape(-1, 1)
            colors_for_tube = np.clip(colors_for_tube, 0.0, 1.0)

        if coords_cartoon is not None and coords_cartoon.shape[0] >= 2:
            n_cartoon = coords_cartoon.shape[0]
            idx_cartoon_arr = np.asarray(idx_cartoon, dtype=int)
            if idx_cartoon_arr.shape[0] != n_cartoon:
                idx_cartoon_arr = np.arange(n_cartoon, dtype=int)

            res_ids_full = getattr(self, "_residue_ids", None)
            chain_ids_full = getattr(self, "_residue_chain_ids", None)
            ss_full = getattr(self, "_secondary_structure", None)
            trace_ups_full = getattr(self, "_trace_ups", None)

            res_ids_cartoon = None
            if res_ids_full is not None:
                try:
                    res_full_arr = np.asarray(res_ids_full)
                    if res_full_arr.shape[0] == n_points:
                        res_ids_cartoon = res_full_arr[idx_cartoon_arr]
                except Exception:
                    res_ids_cartoon = None

            chain_ids_cartoon = None
            if chain_ids_full is not None:
                try:
                    chain_full_arr = np.asarray(chain_ids_full)
                    if chain_full_arr.shape[0] == n_points:
                        chain_ids_cartoon = chain_full_arr[idx_cartoon_arr]
                except Exception:
                    chain_ids_cartoon = None

            seg_bounds = [(0, n_cartoon)]
            fast_bounds = _segment_bounds_vectorised(res_ids_cartoon, chain_ids_cartoon,
                                                     n_cartoon)
            if fast_bounds is not None:
                seg_bounds = fast_bounds
            elif res_ids_cartoon is not None or chain_ids_cartoon is not None:
                seg_bounds = []
                start = 0
                for i in range(n_cartoon - 1):
                    gap = False
                    if chain_ids_cartoon is not None:
                        try:
                            ch0 = str(chain_ids_cartoon[i]).strip()
                            ch1 = str(chain_ids_cartoon[i + 1]).strip()
                        except Exception:
                            ch0 = ch1 = ""
                        if ch0 != ch1:
                            gap = True
                    if not gap and res_ids_cartoon is not None:
                        try:
                            r0 = int(res_ids_cartoon[i])
                            r1 = int(res_ids_cartoon[i + 1])
                            if (r1 - r0) != 1:
                                gap = True
                        except Exception:
                            pass
                    if gap:
                        if i + 1 - start >= 2:
                            seg_bounds.append((start, i + 1))
                        start = i + 1
                if n_cartoon - start >= 2:
                    seg_bounds.append((start, n_cartoon))
                if not seg_bounds and n_cartoon >= 2:
                    seg_bounds = [(0, n_cartoon)]

            ss_full_arr = None
            if ss_full is not None:
                try:
                    ss_full_arr = np.asarray(ss_full)
                except Exception:
                    ss_full_arr = None

            trace_ups_cartoon = None
            if trace_ups_full is not None:
                try:
                    ups_full_arr = np.asarray(trace_ups_full, dtype=float)
                    if ups_full_arr.shape[0] == n_points:
                        trace_ups_cartoon = ups_full_arr[idx_cartoon_arr]
                except Exception:
                    trace_ups_cartoon = None

            calls: list = []
            seg_config = {**config, "coordinate_scale": float(self._scale_factor)}
            for start, end in seg_bounds:
                seg_coords = coords_cartoon[start:end]
                if seg_coords.shape[0] < 2:
                    continue

                if colors_for_tube is not None:
                    seg_colors = colors_for_tube[start:end]
                else:
                    seg_colors = None

                if trace_ups_cartoon is not None and trace_ups_cartoon.shape[0] == n_cartoon:
                    seg_trace_ups = trace_ups_cartoon[start:end]
                else:
                    seg_trace_ups = None

                seg_ss = None
                if ss_full_arr is not None and ss_full_arr.shape[0] == n_points:
                    seg_indices = idx_cartoon_arr[start:end]
                    seg_ss = ss_full_arr[seg_indices]

                seg_putty = None
                if str(config.get("style", "tube")).lower() == "putty":
                    seg_putty = self._trace_bfactors(idx_cartoon_arr[start:end])

                calls.append(dict(
                    coords=seg_coords,
                    colors=seg_colors,
                    trace_ups=seg_trace_ups,
                    base_radius=float(config.get("tube_radius", 0.5)),
                    style=str(config.get("style", "tube")),
                    ss_codes=seg_ss,
                    config=seg_config,
                    putty_values=seg_putty,
                ))

            # Every segment's extrusions in one batch (PRD-128, cartoon build
            # speed): the meshes are the separate calls', bit for bit.
            built = [arrays for arrays in _generate_cartoon_tube_arrays_many(calls)
                     if arrays is not None]

            # One occlusion bake for every segment (PRD-128, cartoon build
            # speed): same values, one dispatch instead of one per segment.
            shaded = self._shade_by_occlusion_batch(
                [(verts, norms, cols) for verts, norms, _faces, cols in built])
            for (verts, norms, faces_arr, _cols), (cols, occ) in zip(built, shaded):
                geom = Geometry(
                    kind="mesh",
                    positions=verts,
                    indices=faces_arr,
                    normals=norms,
                    colors=cols,
                    occlusion=occ,
                )
                scene_objects.append(
                    SceneObject(id="cartoon", geometry=geom, render_mode="opaque")
                )

        # Generate nucleic cartoon for DNA/RNA structures
        if self._has_nucleic_acids() and self._atoms is not None and self._all_atom_coords is not None:
            nuc_arrays = _generate_nucleic_cartoon_arrays(
                self._atoms,
                self._all_atom_coords,
                getattr(self, "_residue_ids", None),
                getattr(self, "_residue_chain_ids", None),
                colors,
                config={**config, "coordinate_scale": float(self._scale_factor)},
            )
            if nuc_arrays is not None:
                nuc_verts, nuc_norms, nuc_faces, nuc_cols = nuc_arrays
                nuc_cols, nuc_occ = self._shade_by_occlusion(
                    nuc_verts, nuc_norms, nuc_cols
                )
                nuc_geom = Geometry(
                    kind="mesh",
                    positions=nuc_verts,
                    indices=nuc_faces,
                    normals=nuc_norms,
                    colors=nuc_cols,
                    occlusion=nuc_occ,
                    # Flat base-ring plates need two-sided lighting so they are
                    # not dark from the anti-light face.
                    meta={"two_sided": True},
                )
                scene_objects.append(
                    SceneObject(id="cartoon_nucleic", geometry=nuc_geom, render_mode="opaque")
                )

        return scene_objects
    def _update_trace(self, coords: np.ndarray, colors: np.ndarray | None) -> list[SceneObject]:
        scene_objects: list[SceneObject] = []
        if not self._show_trace:
            return scene_objects

        res_ids = getattr(self, "_residue_ids", None)
        chain_ids = getattr(self, "_residue_chain_ids", None)

        # A scoped trace (``as trace, sele``) runs through only the selected
        # residues. The mask is residue-length, the same alignment as `coords`,
        # so the segment builder below sees a coherent subset.
        trace_mask = self.drawable_rows(self._trace_mask, coords.shape[0])
        if trace_mask is not None:
            keep = np.asarray(trace_mask, dtype=bool)
            if not keep.any():
                return scene_objects
            coords = coords[keep]
            if colors is not None and len(colors) == keep.shape[0]:
                colors = colors[keep]
            if res_ids is not None and len(res_ids) == keep.shape[0]:
                res_ids = res_ids[keep]
            if chain_ids is not None and len(chain_ids) == keep.shape[0]:
                chain_ids = chain_ids[keep]

        # Build segment boundaries at chain/residue-number breaks
        n = coords.shape[0]
        seg_bounds = [(0, n)]
        if n >= 2 and (res_ids is not None or chain_ids is not None):
            seg_bounds = []
            start = 0
            for i in range(n - 1):
                gap = False
                if chain_ids is not None and i < len(chain_ids) and (i + 1) < len(chain_ids):
                    ch0 = str(chain_ids[i]).strip()
                    ch1 = str(chain_ids[i + 1]).strip()
                    if ch0 != ch1:
                        gap = True
                if not gap and res_ids is not None and i < len(res_ids) and (i + 1) < len(res_ids):
                    try:
                        r0 = int(res_ids[i])
                        r1 = int(res_ids[i + 1])
                        if (r1 - r0) != 1:
                            gap = True
                    except Exception:
                        pass
                if gap:
                    if i + 1 - start >= 2:
                        seg_bounds.append((start, i + 1))
                    start = i + 1
            if n - start >= 2:
                seg_bounds.append((start, n))
            if not seg_bounds and n >= 2:
                seg_bounds = [(0, n)]

        for s, e in seg_bounds:
            seg_coords = coords[s:e]
            seg_colors = colors[s:e] if colors is not None and s < len(colors) else None
            coords_line, colors_line = _generate_trace_arrays(seg_coords, seg_colors)
            if colors_line is None:
                colors_line = seg_colors
            geom = Geometry(kind="line", positions=coords_line, colors=colors_line)
            scene_objects.append(SceneObject(id="trace", geometry=geom, render_mode="opaque"))

        return scene_objects
    def _shade_beads_by_crowding(
        self,
        pts: np.ndarray,
        rgb: np.ndarray,
        balls_cfg: dict,
        precomputed: dict | None = None,
        radii: np.ndarray | None = None,
    ) -> np.ndarray:
        """Darken crowded spheres, leaving exposed ones bright.

        With ``multishadow`` > 0 and ``radii`` given, the multi-direction shadow
        bake answers instead of the neighbour count.

        The estimate counts neighbours within a radius rather than sampling a
        hemisphere: for a cloud of spheres that *is* the question, since a bead
        surrounded on all sides is buried whichever way its surface faces. It is
        also O(n) through a cell list, which matters at 234,184 beads.

        Baked into the colours rather than sent as a separate attribute, so it
        reaches every backend that draws the result -- the mesh path, the
        impostor path, and the ray tracer, which reads the same colours.

        Parameters
        ----------
        pts : numpy.ndarray
            ``(N, 3)`` sphere centres, in scene coordinates.
        rgb : numpy.ndarray
            ``(N, 3)`` colours to shade.
        balls_cfg : dict
            The ``balls`` section: ``ao_strength`` (0 disables), ``ao_radius``
            and ``ao_max_neighbors``.

        Returns
        -------
        numpy.ndarray
            The shaded colours, or ``rgb`` unchanged when occlusion is off or
            could not be computed.
        """
        strength = float(balls_cfg.get("ao_strength", 0.5))
        if strength <= 0.0 or pts.shape[0] < 2:
            return rgb

        # The scene is scaled, so a radius written in Angstrom has to be scaled
        # with it or the neighbourhood is the wrong size -- too small and every
        # bead reads as exposed, too large and the whole model darkens evenly.
        # Both failures look like "the occlusion does nothing".
        radius = float(balls_cfg.get("ao_radius", 4.0))
        try:
            spread = float(np.percentile(np.linalg.norm(pts - pts.mean(axis=0), axis=1), 95))
        except Exception:
            spread = 0.0
        if spread > 0.0:
            radius = max(radius, spread * float(balls_cfg.get("ao_radius_fraction", 0.02)))

        # The same question the mesh path asks, and for the same two reasons:
        # occlusion is off, or frames are arriving faster than anyone can look
        # at them and the settle timer will bake the good one. This asked only
        # the second half, so beads were crowd-shaded with the switch off --
        # which is what the docstring above already promised it did not do.
        if not occlusion_wanted(getattr(self, "_draft_quality", False)):
            return rgb
        max_neighbors = int(balls_cfg.get("ao_max_neighbors", 24))
        occ = None
        if radii is not None and pts.shape[0] <= 400_000:
            try:
                outward = pts - pts.mean(axis=0)
                length = np.linalg.norm(outward, axis=1, keepdims=True)
                normals = np.divide(outward, np.where(length > 1e-6, length, 1.0))
                cfg = _DISPLAY_CONFIG.get("occlusion") or {}
                bead_radii = np.asarray(radii, dtype=float).reshape(-1)
                occ = self._multishadow(pts, normals, pts, bead_radii, cfg,
                                        self_radii=bead_radii)
            except Exception:
                logger.warning("multishadow bake failed; neighbour count instead",
                               exc_info=True)
                occ = None
        if occ is None and precomputed is not None:
            try:
                expected_radius = (
                    float(precomputed.get("radius", 0.0))
                    * float(getattr(self, "_scale_factor", 1.0) or 1.0)
                )
                same_query = (
                    np.isclose(radius, expected_radius, rtol=1e-6, atol=1e-6)
                    and max_neighbors == int(precomputed.get("max_neighbors", -1))
                )
                if same_query:
                    occ = np.asarray(precomputed.get("values"), dtype=float)
            except Exception:
                occ = None
        if occ is None:
            try:
                occ = _estimate_ambient_occlusion(
                    pts, radius=radius, max_neighbors=max_neighbors,
                )
            except Exception:
                return rgb
        if occ is None:
            # Occlusion is switched off, or the estimate declined. Unshaded is
            # the right answer; `np.asarray(None)` is 0-d and the shape check
            # below would raise on it.
            return rgb
        occ = np.asarray(occ, dtype=float)
        if occ.shape[0] != pts.shape[0]:
            return rgb

        shade = (1.0 - strength) + strength * (1.0 - occ)
        return np.clip(rgb * shade.reshape(-1, 1), 0.0, 1.0)
    @staticmethod
    def _balls_sphere_segments() -> tuple[int, int]:
        """Return the (lat, lon) tessellation for atom-ball glyphs.

        Atom balls are drawn thousands at a time and small on screen, so they use
        a much coarser sphere than the 16x32 default; the resolution is
        config-tunable via the ``balls`` section.
        """
        balls_cfg = _DISPLAY_CONFIG.get("balls", {})
        lat = int(balls_cfg.get("sphere_lat", 10))
        lon = int(balls_cfg.get("sphere_lon", 16))
        return max(3, lat), max(3, lon)
    def _build_balls_mesh(
        self,
        pts: np.ndarray,
        colors_rgb: np.ndarray,
        radii: np.ndarray,
        *,
        occluders: str | None = None,
        impostor_min: int | None = None,
    ) -> SceneObject | None:
        """Merge per-atom spheres into a single ``atoms_mesh`` scene object.

        This was written twice -- once here and once inline in the scene builder,
        sixty lines of the same tessellation with its own duplicated guard. The
        copies had already diverged (only one baked occlusion), and a duplicated
        builder does not merely drift: it cannot *receive* what the other learns,
        so the sphere-centre record added for the ray tracer reached the copy
        nobody was calling. One builder now, with the bake as an argument.

        Parameters
        ----------
        pts : numpy.ndarray
            Atom centres of shape ``(N, 3)``, already centred and scaled.
        colors_rgb : numpy.ndarray
            Per-atom RGB colours of shape ``(N, 3)``.
        radii : numpy.ndarray
            Per-atom sphere radii of shape ``(N,)``.
        occluders : str, optional
            Bake ambient occlusion into the vertex colours against this occluder
            set (:meth:`_shade_by_occlusion`); ``None`` leaves them unshaded.
            Space-filling spheres shade against ``"atoms"``, because there the
            atoms *are* the picture rather than hidden bulk.

        Returns
        -------
        SceneObject or None
            The merged mesh, or ``None`` when no geometry could be built.
        """
        n_atoms = int(pts.shape[0])
        if n_atoms == 0:
            return None

        if self._spheres_as_impostors(n_atoms, impostor_min):
            return self._build_balls_impostors(
                pts, colors_rgb, radii, occluders=occluders
            )

        lat, lon = self._balls_sphere_segments()
        sphere_mesh = _build_sphere_mesh(1.0, lat, lon)
        if sphere_mesh is None:
            return None
        base_verts = sphere_mesh.get("vertices")
        base_norms = sphere_mesh.get("normals")
        base_faces = sphere_mesh.get("faces")
        if (
            base_verts is None
            or base_faces is None
            or base_norms is None
            or not base_verts.size
            or not base_faces.size
            or not base_norms.size
        ):
            return None
        n_verts = base_verts.shape[0]
        verts = base_verts[np.newaxis, :, :] * np.asarray(radii, dtype=float)[
            :, np.newaxis, np.newaxis
        ]
        verts += np.asarray(pts, dtype=float)[:, np.newaxis, :]
        verts = verts.reshape(-1, 3)
        # Broadcasting avoids the intermediate copies that np.repeat allocates.
        offsets = (np.arange(n_atoms, dtype=base_faces.dtype) * n_verts)[
            :, np.newaxis, np.newaxis
        ]
        faces = (base_faces[np.newaxis, :, :] + offsets).reshape(-1, 3)
        norms = np.broadcast_to(
            base_norms[np.newaxis, :, :], (n_atoms, n_verts, 3)
        ).reshape(-1, 3)
        rgba = np.ones((n_atoms, 4), dtype=float)
        rgba[:, :3] = np.clip(np.asarray(colors_rgb, dtype=float)[:, :3], 0.0, 1.0)
        vcols = np.broadcast_to(
            rgba[:, np.newaxis, :], (n_atoms, n_verts, 4)
        ).reshape(-1, 4)
        occlusion = None
        if occluders is not None:
            vcols, occlusion = self._shade_by_occlusion(
                verts, norms, vcols, occluders=occluders
            )
        geom = Geometry(
            kind="mesh",
            positions=verts,
            indices=faces,
            normals=norms,
            colors=vcols,
            occlusion=occlusion,
            # The spheres this mesh *is*, carried alongside it. A rasteriser needs
            # the triangles; a ray tracer has an exact sphere primitive and is
            # far better off with the centres -- 1363 atoms of 148L take 0.3 s as
            # spheres against 114 s as their 210 240 triangles, for the same
            # picture, and the tessellation's facets besides. Recorded here rather
            # than rebuilt by the tracer from `get_atom_sphere_data`, because a
            # second source for "which atoms are drawn" is a second answer.
            meta={
                "spheres": {
                    "centers": np.asarray(pts, dtype=float),
                    "radii": np.asarray(radii, dtype=float),
                    "colors": rgba[:, :3],
                }
            },
        )
        return SceneObject(id="atoms_mesh", geometry=geom, render_mode="opaque")
    @staticmethod
    def _spheres_as_impostors(n_atoms: int, floor: int | None = None) -> bool:
        """Whether to draw *n_atoms* spheres as impostors rather than a mesh.

        Parameters
        ----------
        n_atoms : int
            How many spheres are to be drawn.
        floor : int, optional
            The caller's own ``impostor_min_atoms``. The bead path carries a
            settings dict of its own and hands it down, and reading the global
            configuration instead would silently ignore it -- which is exactly
            what a caller passing a threshold is asking not to happen.

        Returns
        -------
        bool

        Notes
        -----
        An impostor is not the cheaper approximation of the two: it is the
        **exact** sphere, where a tessellation is a polyhedron. It costs two
        triangles instead of ~92, so `show spheres` on 148L is 2,726 triangles
        instead of 124,704 -- and the build that produced those triangles, 94 ms
        of NumPy per rebuild, does not happen at all.

        This was already the bead path's rule and applied to nothing else:
        ``balls.impostor_min_atoms`` defaults to 20,000, which no atomic
        structure's *atom* path ever consulted. The setting still decides, so a
        profile that wants the mesh can have it, but the floor for it is now
        low: the impostor pipeline is verified against the mesh at silhouette
        IoU > 0.97 (`test_wgsl_parity.py::TestImpostorsOnTheGpu`), so there is
        nothing to gain by tessellating a hundred spheres either.
        """
        if floor is None:
            try:
                from ..settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

                balls_cfg = _DISPLAY_CONFIG.get("balls", {}) or {}
                floor = int(balls_cfg.get("impostor_min_atoms", 0))
            except Exception:
                floor = 0
        return int(floor) <= 0 or n_atoms >= int(floor)
    def _build_balls_impostors(
        self,
        pts: np.ndarray,
        colors_rgb: np.ndarray,
        radii: np.ndarray,
        *,
        occluders: str | None = None,
    ) -> SceneObject | None:
        """The same spheres as :meth:`_build_balls_mesh`, as impostors.

        Parameters
        ----------
        pts : numpy.ndarray
            ``(n, 3)`` centres.
        colors_rgb : numpy.ndarray
            ``(n, 3)`` colours.
        radii : numpy.ndarray
            ``(n,)`` radii, in model units.
        occluders : str, optional
            Bake ambient occlusion against this occluder set.

        Returns
        -------
        SceneObject

        Notes
        -----
        Occlusion is baked **per atom**, not per vertex -- there are no vertices
        to bake it into. The mesh path shades each of a sphere's ninety-odd
        vertices separately, which is a gradient across one atom that nothing
        at this scale can see; one value per atom is what the impostor shader
        reads anyway.

        The normal handed to the occlusion is the outward direction from the
        centroid. A sphere impostor has no vertex normal at all -- its normal is
        computed per *fragment* -- and pointing outward is right for the surface
        atoms, which are the ones whose brightness carries the shape.
        """
        centres = np.ascontiguousarray(pts, dtype=float).reshape(-1, 3)
        rgba = np.ones((centres.shape[0], 4), dtype=float)
        rgba[:, :3] = np.clip(np.asarray(colors_rgb, dtype=float)[:, :3], 0.0, 1.0)
        radius = np.asarray(radii, dtype=float).reshape(-1, 1)

        colours = rgba
        occlusion = None
        if occluders is not None:
            outward = centres - centres.mean(axis=0)
            length = np.linalg.norm(outward, axis=1, keepdims=True)
            normals = np.divide(outward, np.where(length > 1e-6, length, 1.0))
            colours, occlusion = self._shade_by_occlusion(
                centres, normals, rgba, occluders=occluders,
                self_radii=np.asarray(radii, dtype=float).reshape(-1),
            )

        geom = Geometry(
            kind="points",
            positions=centres,
            colors=colours,
            radii=radius,
            occlusion=occlusion,
            # `world_radius` is what says these are model units and not point
            # sizes. Without it the shader reads the radius as a screen-space
            # sprite size and the molecule comes out as a scatter of dots --
            # which looks like a framing bug and is a units bug.
            meta={
                "glyph": "sphere",
                "world_radius": True,
                # The ray tracer wants the spheres, not their silhouettes, and
                # it is the same record the mesh path carries.
                "spheres": {
                    "centers": centres,
                    "radii": np.asarray(radii, dtype=float),
                    "colors": rgba[:, :3],
                },
            },
        )
        return SceneObject(id="atoms_mesh", geometry=geom, render_mode="opaque")
    def _bead_scene_object(
        self,
        balls_cfg: dict,
        colors_per_ca: np.ndarray | None,
    ) -> SceneObject | None:
        """Draw an integrative model's beads, or return ``None`` if it is not one.

        Two depictions, chosen by count. Up to ``impostor_min_atoms`` beads the
        merged sphere mesh is used, which is what every other sphere in chimol
        is. Past it the beads are drawn as **sphere impostors**: one vertex each,
        shaded in the fragment shader as a sphere. That is not a degraded
        picture -- an impostor is a mathematically exact sphere where a
        tessellation is a polyhedron -- but it costs one vertex instead of the
        ~160 a mesh sphere costs. At 234,184 beads the difference is 234k
        vertices against 37 million, which is the difference between opening the
        eight-spoke nuclear pore and running the machine out of memory.

        Parameters
        ----------
        balls_cfg : dict
            The ``balls`` section of the display config.
        colors_per_ca : numpy.ndarray or None
            Per-residue RGBA colours. For a bead model one bead is one residue,
            so these are per-bead and need no residue lookup.

        Returns
        -------
        SceneObject or None
            The bead rows, or ``None`` when the object holds no beads (or none
            of them are selected).
        """
        atoms = self._atoms
        beads = _bead_mask(atoms)
        if beads is None or not beads.any():
            return None
        pts_all = self._all_atom_coords
        if pts_all is None:
            return None
        pts_all = np.asarray(pts_all, dtype=float)
        n_beads = pts_all.shape[0]
        if n_beads == 0 or beads.shape[0] != n_beads:
            return None

        # Only the bead rows, and only the selected ones. An entry that also
        # holds resolved atoms keeps them out of here: they are drawn by the
        # generic ball path, which knows about elements, waters and ligands.
        sel = beads.copy()
        rows = self.drawable_rows(self._ball_mask, n_beads)
        if rows is not None:
            sel &= rows
        if not sel.any():
            return None

        pts = pts_all[sel]
        radii = self._all_atom_radii
        if radii is not None and len(radii) == n_beads:
            radii_sel = np.asarray(radii, dtype=float)[sel]
        else:
            radii_sel = np.full(
                pts.shape[0],
                max(self._radius * float(balls_cfg.get("size_scale", 0.04)),
                    float(balls_cfg.get("min_size", 3.0))),
                dtype=float,
            )
        radii_sel = radii_sel * float(balls_cfg.get("radius_multiplier", 1.0))
        bad = (~np.isfinite(radii_sel)) | (radii_sel <= 0.0)
        if bad.any():
            radii_sel[bad] = float(np.median(radii_sel[~bad])) if (~bad).any() else 1.0

        # One bead is one residue, so the per-residue colours are already
        # per-bead: no residue-id lookup, and no Python loop over 234k rows.
        rgb = np.tile(
            np.asarray(self._base_color_single, dtype=float)[:3], (pts.shape[0], 1)
        )
        if colors_per_ca is not None and len(colors_per_ca) == n_beads:
            rgb = np.asarray(colors_per_ca, dtype=float)[sel][:, :3]
        elif colors_per_ca is not None:
            # A model that also holds resolved atoms has more rows than trace
            # points, so the identity above does not hold. Each bead is still
            # exactly one trace point: take them in order.
            res_beads = self._residue_bead_mask(self._residue_names)
            if res_beads is not None and len(colors_per_ca) == res_beads.shape[0]:
                bead_res = np.nonzero(res_beads)[0]
                if bead_res.shape[0] == int(beads.sum()):
                    per_row = np.zeros(n_beads, dtype=int)
                    per_row[beads] = bead_res
                    rgb = np.asarray(colors_per_ca, dtype=float)[per_row[sel]][:, :3]
        override = getattr(self, "_colors_per_atom_override", None)
        if override is not None and len(override) == n_beads:
            ov = np.asarray(override, dtype=float)[sel]
            good = np.isfinite(ov).all(axis=1)
            rgb = rgb.copy()
            rgb[good] = ov[good, :3]
        rgb = np.clip(rgb, 0.0, 1.0)

        # Ambient occlusion, baked into the colours. Every other sphere path in
        # the viewer does this and the bead path did not, which is why an
        # integrative model came out as a flat sheet of coloured dots: with no
        # shadow, no specular separation between neighbours and no perspective
        # cue at this scale, *nothing* in the picture said which beads were in
        # front. A crowding estimate is the right one here -- a bead deep inside
        # the assembly has neighbours in every direction and darkens, one on the
        # outside stays bright -- and it costs one scalar per bead, so it works
        # for impostors exactly as it does for a mesh.
        precomputed = None
        feature = (getattr(self, "_atom_features", None) or {}).get(
            "bead_occlusion"
        )
        if isinstance(feature, dict):
            values = np.asarray(feature.get("values", ()), dtype=float)
            if len(values) == n_beads:
                precomputed = dict(feature)
                precomputed["values"] = values[sel]
        rgb = self._shade_beads_by_crowding(
            pts, rgb, balls_cfg, precomputed=precomputed, radii=radii_sel
        )

        impostor_min = int(balls_cfg.get("impostor_min_atoms", 20000))
        if impostor_min > 0 and pts.shape[0] >= impostor_min:
            rgba = np.ones((pts.shape[0], 4), dtype=float)
            rgba[:, :3] = rgb
            geom = Geometry(
                kind="points",
                positions=pts,
                colors=rgba,
                radii=radii_sel,
                meta={"glyph": "sphere", "world_radius": True},
            )
            return SceneObject(id="atoms_points", geometry=geom, render_mode="opaque")

        # The bead path has its own threshold and has just decided against
        # impostors, so the shared builder must not decide again.
        return self._build_balls_mesh(
            pts, rgb, radii_sel, impostor_min=max(impostor_min, 1)
        )
    def _update_atoms(
        self,
        coords: np.ndarray,
        n_points: int,
        balls_cfg: dict,
        colors_per_ca: np.ndarray | None
    ) -> list[SceneObject] | None:
        scene_objects: list[SceneObject] = []
        if not self._show_atoms:
            return scene_objects

        balls_size_scale = float(balls_cfg.get("size_scale", 0.04))
        balls_min_size = float(balls_cfg.get("min_size", 3.0))
        balls_radius_multiplier = float(balls_cfg.get("radius_multiplier", 1.0))
        balls_ao_radius = float(balls_cfg.get("ao_radius", 4.0))
        balls_ao_max = int(balls_cfg.get("max_neighbors", 24))
        balls_ao_strength = float(balls_cfg.get("ao_strength", 0.5))
        balls_max_atoms = int(balls_cfg.get("max_atoms", 8000))
        base_global_radius = max(self._radius * balls_size_scale, balls_min_size)

        # Beads get their own path: one row each, their own radius, and no atoms
        # underneath to fall back on. The generic path below would subsample
        # them to `max_atoms` -- for the nuclear pore, 8,000 of 234,184 beads
        # presented as the model. It draws only the bead rows, so an entry that
        # also holds resolved atoms falls through and has them drawn too.
        # Narrowed to the drawable rows here, at the top, because this mask is
        # read by four branches below and the row count it is measured against
        # differs between them (residues on one path, atoms on another) -- so
        # its own length is the only one that answers for all four.
        ball_mask = self._ball_mask
        if ball_mask is not None:
            ball_mask = self.drawable_rows(ball_mask, len(ball_mask))
        beads = self._bead_scene_object(balls_cfg, colors_per_ca)
        if beads is not None:
            scene_objects.append(beads)
            if _is_bead_model(self._atoms):
                return scene_objects
            # A hybrid entry continues into the generic path for its resolved
            # atoms -- with the beads taken out of the mask, or they would be
            # drawn a second time as a merged mesh on top of their own
            # impostors.
            bead_rows = _bead_mask(self._atoms)
            if (
                bead_rows is not None
                and ball_mask is not None
                and len(ball_mask) == bead_rows.shape[0]
            ):
                ball_mask = np.asarray(ball_mask, dtype=bool) & ~bead_rows
                if not ball_mask.any():
                    return scene_objects

        # From here on, no mask means **every atom**, and it has to be spelled
        # that way: `sphere_visible_mask` already reads an absent scope as "all
        # rows", so the ray tracer and the picture agreed only while a scope
        # happened to be present. An unscoped `as spheres` leaves this `None`,
        # the merged per-atom mesh below refuses `None`, and the object fell
        # through to the sparse fifty-point sampling at the bottom -- a scatter
        # of dots where a space-filling model was asked for, while `ray` drew
        # the whole molecule. `_show_atoms` is already known true here (the
        # guard at the top returns otherwise), so an absent mask cannot mean
        # "nothing"; it means the scope was never narrowed.
        #
        # Below the bead branch on purpose. Beads carry no scope of their own,
        # and handing that branch a full mask made a bead model subtract its
        # own rows from it, find nothing left, and return before drawing --
        # which is the whole biofilm demo, blank.
        if ball_mask is None and self._all_atom_coords is not None:
            n_all = int(np.asarray(self._all_atom_coords).shape[0])
            if n_all > 0:
                ball_mask = self.drawable_rows(np.ones(n_all, dtype=bool), n_all)

        # Raw-coordinate objects (the PDB fallback) have no structured ``_atoms``
        # array, so the per-residue ball path below is skipped and only a sparse
        # CA sampling of the trace would be drawn. Render every atom straight
        # from the all-atom coordinates instead, mirroring get_atom_sphere_data.
        if self._atoms is None and self._all_atom_coords is not None:
            pts, colors_rgb, radii = self.get_atom_sphere_data()
            if pts.shape[0] == 0:
                return scene_objects
            # The rows this depiction draws: its own selection when it has one,
            # and in either case only what may be drawn at all.
            sel = self.drawable_rows(ball_mask, pts.shape[0])
            if sel is not None:
                pts = pts[sel]
                colors_rgb = colors_rgb[sel]
                radii = radii[sel]
                if pts.shape[0] == 0:
                    return scene_objects
            if (
                pts.shape[0]
                and balls_max_atoms > 0
                and pts.shape[0] > balls_max_atoms
                and not self._spheres_as_impostors(int(pts.shape[0]))
            ):
                # A budget for the *tessellated* mesh only: see the atom path.
                step = max(1, pts.shape[0] // balls_max_atoms)
                pts = pts[::step]
                colors_rgb = colors_rgb[::step]
                radii = radii[::step]
            obj = self._build_balls_mesh(pts, colors_rgb, radii)
            if obj is not None:
                scene_objects.append(obj)
            return scene_objects

        used_all_atoms_for_balls = False
        # The body below handles both a per-atom and a per-residue mask; this
        # guard used to admit only the per-residue length, so a per-atom
        # selection (which is what `show spheres, <sel>` and the hetero-atom
        # default produce) fell through to the coarse per-CA sampling instead.
        n_all_atoms = (
            self._all_atom_coords.shape[0]
            if self._all_atom_coords is not None
            else -1
        )
        if (
            ball_mask is not None
            and len(ball_mask) in (n_points, n_all_atoms)
            and ball_mask.any()
            and self._atoms is not None
            and self._residue_ids is not None
        ):
            atoms = self._atoms
            fields_atoms = set(atoms.dtype.fields or {})
            atom_names = None
            if "res_id" in fields_atoms:
                try:
                    atom_res_id = np.asarray(atoms["res_id"])
                except Exception:
                    atom_res_id = None
            else:
                atom_res_id = None

            # Prefer the already-centered and scaled all-atom coordinates so
            # atoms and cartoon/surface share the exact same frame.
            if self._all_atom_coords is not None:
                atom_xyz = np.asarray(self._all_atom_coords, dtype=float)
            elif "xyz" in fields_atoms:
                try:
                    atom_xyz = np.asarray(atoms["xyz"], dtype=float)
                except Exception:
                    atom_xyz = None
            else:
                atom_xyz = None

            if "atom_name" in fields_atoms:
                try:
                    atom_names = np.char.strip(atoms["atom_name"].astype(str))
                except Exception:
                    atom_names = None

            if atom_xyz is not None and atom_res_id is not None:
                n_atoms_total = atom_xyz.shape[0]

                if ball_mask is not None and len(ball_mask) == n_atoms_total:
                    # Per-atom mask
                    atom_mask = ball_mask.astype(bool)
                elif ball_mask is not None and len(ball_mask) == n_points:
                    # Legacy: residue-level mask
                    sel_idx = np.nonzero(ball_mask)[0]
                    sel_res_ids = np.unique(self._residue_ids[sel_idx])
                    atom_mask = np.isin(atom_res_id, sel_res_ids)
                else:
                    atom_mask = np.zeros(n_atoms_total, dtype=bool)

                # Optionally hide sidechains and keep only backbone atoms
                if not getattr(self, "_sidechains_visible", True) and atom_names is not None:
                    backbone_names = np.array(["N", "CA", "C", "O", "CB"], dtype=atom_names.dtype)
                    backbone_mask = np.isin(atom_names, backbone_names)
                    atom_mask = atom_mask & backbone_mask

                pts = atom_xyz[atom_mask]
                if pts.size:
                    pts = np.asarray(pts, dtype=float)
                    radii_sel: np.ndarray | None
                    if (
                        self._all_atom_radii is not None
                        and len(self._all_atom_radii) == atom_xyz.shape[0]
                    ):
                        try:
                            radii_sel = np.asarray(self._all_atom_radii, dtype=float)[atom_mask]
                        except Exception:
                            radii_sel = None
                    else:
                        radii_sel = None

                    colors = np.zeros((pts.shape[0], 4), dtype=float)
                    colors[:] = np.asarray(self._base_color_single, dtype=float)

                    # Start from per-residue colors_per_ca if present.
                    if (
                        colors_per_ca is not None
                        and len(colors_per_ca) == len(self._residue_ids)
                    ):
                        color_map = {rid: colors_per_ca[i_res] for i_res, rid in enumerate(self._residue_ids)}
                    else:
                        color_map = {}

                    # Atoms the cartoon never colours -- waters, ions, ligands --
                    # get their element's CPK colour instead of the flat base
                    # colour, so a water oxygen reads as red the way it does in
                    # every other viewer rather than as an anonymous grey ball.
                    #
                    # Vectorised: a per-atom Python loop over a gigastructure's
                    # millions of rows was seconds of pure interpreter time on
                    # open. A row whose residue has a colour takes it; every
                    # other row keeps its own element colour (or the flat
                    # base) -- exactly what the loop did, without the loop.
                    sel_atom_res = atom_res_id[atom_mask]
                    element_colors = None
                    if "element" in fields_atoms:
                        try:
                            element_colors = _build_element_color_array(
                                np.asarray(atoms["element"])[atom_mask], pts.shape[0]
                            )
                        except Exception:
                            element_colors = None
                    fallback = (
                        element_colors
                        if element_colors is not None
                        else np.broadcast_to(
                            np.asarray(self._base_color_single, dtype=float),
                            (pts.shape[0], 4),
                        )
                    )
                    if color_map:
                        uniq, inverse = np.unique(sel_atom_res, return_inverse=True)
                        mapped = np.array(
                            [rid in color_map for rid in uniq], dtype=bool
                        )
                        if mapped.any():
                            lut = np.zeros((uniq.shape[0], 4), dtype=float)
                            lut[mapped] = np.array(
                                [color_map[rid] for rid in uniq[mapped]]
                            )
                            take = mapped[inverse]
                            colors = np.where(
                                take[:, None], lut[inverse], fallback
                            )
                        else:
                            colors = fallback.copy()
                    else:
                        colors = fallback.copy()

                    # Apply per-atom override if present.
                    if (
                        getattr(self, "_colors_per_atom_override", None) is not None
                        and len(self._colors_per_atom_override) == atom_res_id.shape[0]
                    ):
                        ov = np.asarray(self._colors_per_atom_override, dtype=float)
                        ov_sel = ov[atom_mask]
                        ok = np.isfinite(ov_sel).reshape(ov_sel.shape[0], -1).all(axis=1)
                        colors[ok, :] = ov_sel[ok]

                    # Make balls fully opaque
                    colors[:, 3] = 1.0

                    # Lightweight ambient-occlusion style darkening to
                    # improve depth perception in ball view. Skipped at
                    # gigastructure scale: the neighbour grid over millions
                    # of points is gigabytes for a shade the eye reads as
                    # gentle darkening (and the cap sits above the 234k-bead
                    # nuclear pore, which bakes today).
                    occ_balls = None
                    if pts.shape[0] <= 400_000:
                        try:
                            occ_balls = _estimate_ambient_occlusion(
                                pts,
                                radius=balls_ao_radius,
                                max_neighbors=balls_ao_max,
                            )
                        except Exception:
                            occ_balls = None
                    if (
                        occ_balls is not None
                        and np.asarray(occ_balls).shape[0] == pts.shape[0]
                    ):
                        occ_b = np.asarray(occ_balls, dtype=float)
                        shade_balls = (1.0 - balls_ao_strength) + (
                            balls_ao_strength * (1.0 - occ_b)
                        )
                        colors[:, :3] *= shade_balls.reshape(-1, 1)
                        colors = np.clip(colors, 0.0, 1.0)

                    # `balls.max_atoms` is a budget for the *tessellated* mesh,
                    # ~92 triangles a sphere. Impostors -- the default since
                    # `impostor_min_atoms` is 1 -- cost two triangles each and are
                    # GPU-culled, and subsampling them drew every 19th atom of
                    # 3J9M: 8,336 of 158,384, a different molecule. The bead path
                    # learned this first (chisurf test_bead_model).
                    max_atoms = max(1, balls_max_atoms)
                    if pts.shape[0] > max_atoms and not self._spheres_as_impostors(
                        int(pts.shape[0])
                    ):
                        step = max(1, pts.shape[0] // max_atoms)
                        pts = pts[::step]
                        colors = colors[::step]
                        if radii_sel is not None and radii_sel.shape[0] >= pts.shape[0]:
                            radii_sel = radii_sel[::step]

                    if radii_sel is not None and radii_sel.shape[0] == pts.shape[0]:
                        radii_for_mesh = radii_sel * balls_radius_multiplier
                    else:
                        radii_for_mesh = np.full(
                            pts.shape[0], base_global_radius, dtype=float
                        )

                    invalid_r = (~np.isfinite(radii_for_mesh)) | (radii_for_mesh <= 0.0)
                    if invalid_r.any():
                        radii_for_mesh[invalid_r] = base_global_radius
                    radii_for_mesh = np.maximum(radii_for_mesh, balls_min_size)

                    # PyMOL's nonbonded_size applies to atoms that have no bonds
                    # -- waters and free ions -- so a shell of full-size solvent
                    # spheres does not bury the molecule it surrounds. It is
                    # *not* a non-polymer rule: a bonded ligand is drawn at full
                    # van-der-Waals radius, exactly as the protein is. Testing
                    # "not in the polymer colour map" instead shrank every
                    # ligand to a quarter of its size, which is why `show
                    # spheres, organic` came out as a scatter of dots.
                    nonbonded_scale = float(balls_cfg.get("nonbonded_size", 0.25))
                    if 0.0 < nonbonded_scale < 1.0:
                        unbonded = self._unbonded_atom_mask()
                        if unbonded is not None and atom_mask is not None:
                            try:
                                sel_unbonded = unbonded[atom_mask]
                            except Exception:
                                sel_unbonded = None
                            if (
                                sel_unbonded is not None
                                and sel_unbonded.shape[0] == radii_for_mesh.shape[0]
                                and sel_unbonded.any()
                            ):
                                radii_for_mesh[sel_unbonded] *= nonbonded_scale

                    # One merged mesh for every ball in the selection: far
                    # cheaper than a mesh item per atom, and shaded like a real
                    # sphere. Built by the shared helper -- this was a second,
                    # inline copy of it.
                    colors_rgb_balls = np.asarray(colors, dtype=float)[:, :3] \
                        if colors is not None else None
                    if colors_rgb_balls is None or colors_rgb_balls.shape[0] != pts.shape[0]:
                        colors_rgb_balls = np.tile(self._base_color_single, (pts.shape[0], 1))
                    ball_obj = self._build_balls_mesh(
                        pts, colors_rgb_balls, radii_for_mesh, occluders="atoms",
                    )
                    if ball_obj is not None:
                        scene_objects.append(ball_obj)
                        used_all_atoms_for_balls = True

        if self._show_atoms and not used_all_atoms_for_balls:
            sphere_radius = max(self._radius * balls_size_scale * 0.5, balls_min_size * 0.1)
            sphere = _build_sphere_mesh(radius=sphere_radius)
            # The rows this may draw, before deciding how many of them to
            # sample. Asking afterwards is what made the hierarchy look inert
            # on a bead simulation: switching a subtree off empties
            # `ball_mask`, an empty mask failed the `any()` test, and the
            # sampling below read that as "nothing was selected, so show a
            # sample of everything" -- putting fifty arbitrary rows back into
            # the picture, absent particles among them. A default has no
            # business out-voting an explicit "do not draw this".
            allowed = self.drawable_rows(ball_mask, n_points)
            if allowed is not None:
                indices = np.nonzero(allowed)[0]
                if indices.size > 50 and (ball_mask is None
                                          or len(ball_mask) != n_points):
                    # Unscoped: the same sparse sampling as below, over the
                    # rows that are left rather than over all of them.
                    indices = indices[:: max(1, indices.size // 50)]
            else:
                # Default: sparse sampling along the chain
                step = max(1, n_points // 50)
                indices = np.arange(0, n_points, step, dtype=int)

            point_positions: list[np.ndarray] = []
            point_colors: list[np.ndarray] = []

            # `color` writes a per-atom override, and this path drew from
            # `colors_per_ca` alone -- so every object that lands here (anything
            # `create` copied out, which has no residue table and therefore
            # cannot take the merged-mesh branch above) ignored `color`
            # completely and stayed its default colour. It reported success, so
            # the only symptom was a molecule that would not change.
            override = getattr(self, "_colors_per_atom_override", None)
            if override is not None:
                override = np.asarray(override, dtype=float)
                if override.ndim != 2 or override.shape[0] != len(coords):
                    override = None

            # Vectorised: the loop this replaced iterated once per selected
            # row, which for an unscoped gigastructure mask is every atom in
            # the file -- seconds of interpreter time building two lists.
            idx = np.asarray(indices, dtype=int)
            n_sel = int(idx.shape[0])
            point_positions = np.asarray(coords, dtype=float)[idx]
            point_colors = np.tile(
                np.asarray(self._base_color_single, dtype=float), (n_sel, 1)
            )[:, :4]
            if colors_per_ca is not None and len(colors_per_ca) == len(coords):
                ca = np.asarray(colors_per_ca, dtype=float)
                if ca.ndim == 2:
                    point_colors = ca[idx][:, : min(4, ca.shape[1])]
                    if point_colors.shape[1] < 4:
                        point_colors = np.pad(point_colors, ((0, 0), (0, 4 - point_colors.shape[1])))
            if override is not None and n_sel:
                ov_sel = override[idx][:, :4]
                good = np.isfinite(ov_sel).all(axis=1)
                point_colors[good] = ov_sel[good]
            point_colors[:, 3] = 1.0

            if n_sel:
                radii_vals = None
                sizes = self._all_atom_radii
                # The radii cover the *coordinates*, and `indices` selects into
                # them. Comparing the array against the length of the selection
                # only held when everything was selected, so any narrower
                # selection silently lost the per-bead sizes and drew one size
                # for all of them.
                if sizes is not None and len(sizes) == n_points:
                    radii_vals = np.asarray(sizes, dtype=float)[idx]

                geom = Geometry(
                    kind="points",
                    positions=np.asarray(point_positions, dtype=float),
                    colors=np.asarray(point_colors, dtype=float),
                    radii=radii_vals,
                    # `set_coordinates` has already multiplied these by
                    # `_scale_factor`, so they are distances in the scene, not
                    # pixel counts. Without saying so a 20 A bead was drawn as a
                    # 200-pixel dot that did not change when you zoomed.
                    meta={
                        "glyph": "sphere",
                        "radius": sphere_radius,
                        "world_radius": radii_vals is not None,
                    },
                )
                scene_objects.append(
                    SceneObject(id="atoms_points", geometry=geom, render_mode="opaque")
                )

        return scene_objects if scene_objects else None
    def get_atom_sphere_data(
        self, *, visible_only: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract atom positions, colors (RGB), and radii for ray tracing.

        By default returns ALL atoms of the active object regardless of
        representation, which is what the atom-gaussian overlay wants. Pass
        ``visible_only`` for what is actually *drawn* as spheres -- ``ray`` needs
        that, or it traces a hidden molecule.  Radii are
        estimated from the ``radius`` field or the bounding sphere when per-atom
        radii are unavailable.

        Returns three arrays suitable for building a list of :class:`Sphere`:
        (positions, colors, radii) where positions is (N, 3), colors (N, 3),
        and radii (N,) — all in world / model coordinates.  If no atom data
        is available, returns empty arrays.
        """
        positions = np.zeros((0, 3), dtype=float)
        colors_rgb = np.zeros((0, 3), dtype=float)
        radii_arr = np.zeros((0,), dtype=float)

        balls_cfg = _DISPLAY_CONFIG.get("balls", {})
        balls_size_scale = float(balls_cfg.get("size_scale", 0.04))
        balls_min_size = float(balls_cfg.get("min_size", 3.0))
        balls_radius_multiplier = float(balls_cfg.get("radius_multiplier", 1.0))
        base_global_radius = max(self._radius * balls_size_scale, balls_min_size)

        atoms = self._atoms
        atom_xyz = self._all_atom_coords
        if atom_xyz is None and atoms is not None and "xyz" in (atoms.dtype.fields or {}):
            atom_xyz = np.asarray(atoms["xyz"], dtype=float)
        if atom_xyz is None:
            return positions, colors_rgb, radii_arr
        pts = np.asarray(atom_xyz, dtype=float)

        n_atoms_total = pts.shape[0]

        # --- Radii ---
        if (
            self._all_atom_radii is not None
            and len(self._all_atom_radii) == n_atoms_total
        ):
            radii_arr = np.asarray(self._all_atom_radii, dtype=float)
            radii_arr = radii_arr * balls_radius_multiplier
        else:
            radii_arr = np.full(n_atoms_total, base_global_radius, dtype=float)
        radii_arr[np.isnan(radii_arr) | (radii_arr <= 0.0)] = base_global_radius

        # --- Colors ---
        colors_4 = np.zeros((n_atoms_total, 4), dtype=float)
        colors_4[:] = np.asarray(self._base_color_single, dtype=float)

        if atoms is not None:
            n_points = len(self._residue_ids) if self._residue_ids is not None else 0
            if (
                self._colors_per_ca is not None
                and len(self._colors_per_ca) == n_points
            ):
                atom_res_id = None
                if "res_id" in (atoms.dtype.fields or {}):
                    try:
                        atom_res_id = np.asarray(atoms["res_id"])
                    except Exception:
                        atom_res_id = None
                if atom_res_id is not None and n_points > 0:
                    # Each atom takes the colour of the *first* residue row whose
                    # id it matches. Written as a per-atom `np.where` over the
                    # whole residue array it is quadratic, and it was: for the
                    # 234,184-bead nuclear pore that is 5.5e10 comparisons, and
                    # this one function was 89 of the demo's 113 seconds.
                    #
                    # A sort plus a binary search is the same answer in N log N.
                    # The sort must be *stable*: equal ids then keep their
                    # original order, so the leftmost slot of a run of equal ids
                    # carries the lowest original index -- which is exactly the
                    # "first match" the loop took.
                    residue_ids = np.asarray(self._residue_ids)
                    colors_per_ca = np.asarray(self._colors_per_ca, dtype=float)
                    atom_res_id = np.asarray(atom_res_id)
                    order = np.argsort(residue_ids, kind="stable")
                    sorted_ids = residue_ids[order]
                    slot = np.searchsorted(sorted_ids, atom_res_id, side="left")
                    # `searchsorted` returns len() for an id past the end, which
                    # would be an out-of-bounds read; clip, then let the equality
                    # test below reject it.
                    safe = np.clip(slot, 0, len(sorted_ids) - 1)
                    found = sorted_ids[safe] == atom_res_id
                    colors_4[:, :3] = np.asarray(self._base_color_single, dtype=float)[:3]
                    if np.any(found):
                        colors_4[found, :3] = colors_per_ca[order[safe[found]], :3]

            # Per-atom overrides
            ov = getattr(self, "_colors_per_atom_override", None)
            if ov is not None and len(ov) == n_atoms_total:
                ov_arr = np.asarray(ov, dtype=float)
                # An override row counts only when every one of its components is
                # finite -- a NaN is how "no override for this atom" is spelled.
                usable = np.isfinite(ov_arr).all(axis=1)
                if np.any(usable):
                    colors_4[usable, :3] = ov_arr[usable, :3]

        colors_rgb = np.clip(colors_4[:, :3], 0.0, 1.0)

        if visible_only:
            shown = self.sphere_visible_mask()
            if shown is not None and shown.shape[0] == n_atoms_total:
                return pts[shown], colors_rgb[shown], radii_arr[shown]

        return pts, colors_rgb, radii_arr
    def get_current_scene(self) -> Scene | None:
        """Return the currently visible scene description.

        Returns
        -------
        Scene or None
            Current backend-neutral scene object used by the OpenGL renderer.
        """
        return self._scene
    def show_ray_overlay(self, image) -> bool:
        """Show a traced image in place of the live scene.

        Parameters
        ----------
        image:
            Rendered image to display.

        Returns
        -------
        bool
            ``True`` when the image was shown.

        Notes
        -----
        The renderer draws it *inside* its paint pass, under the chrome: the
        panel is drawn in the viewport, not beside it, so anything laid over
        the scene covers the A/S/H/L/C menus, the mouse-mode block and the
        sequence strip -- and the panel is the only way to switch a
        representation back on. The chrome should be missing from the *file*,
        which it is, and never from the window.
        """
        renderer = self.renderer
        show = getattr(renderer, "show_ray_image", None)
        if not callable(show):
            return False
        return bool(show(image))
    def hide_ray_overlay(self) -> None:
        """Go back to the live scene if a traced image is showing."""
        renderer = self.renderer
        clear = getattr(renderer, "clear_ray_image", None)
        if callable(clear):
            clear()
    def _update_atom_gaussians(self, config: dict) -> list[SceneObject] | None:
        if not self._show_atom_gaussians:
            return None

        features = getattr(self, "_atom_features", None) or {}
        covariances = features.get("gaussian_covariances")
        if covariances is None:
            return None

        coords = self._all_atom_coords
        if coords is None:
            coords = self._coords
        if coords is None:
            return None
        coords = np.asarray(coords, dtype=float)
        cov_arr = _coerce_covariance_array(covariances)
        if cov_arr is None:
            return None

        n_atoms = coords.shape[0]
        if n_atoms == 0:
            return None
        if cov_arr.shape[0] != n_atoms:
            count = min(n_atoms, cov_arr.shape[0])
            coords = coords[:count]
            cov_arr = cov_arr[:count]
            n_atoms = count

        valid = np.isfinite(coords).all(axis=1) & np.isfinite(cov_arr.reshape(n_atoms, -1)).all(axis=1)
        if not valid.any():
            return None

        meta_map = getattr(self, "_atom_feature_meta", None) or {}
        feature_meta = meta_map.get("gaussian_covariances", {}) or {}

        idx_override = feature_meta.get("indices") if isinstance(feature_meta, dict) else None
        if idx_override is not None:
            try:
                idx_override = np.asarray(idx_override, dtype=int)
                idx_override = idx_override[(idx_override >= 0) & (idx_override < n_atoms)]
            except Exception:
                idx_override = None

        indices = np.nonzero(valid)[0]
        if idx_override is not None and idx_override.size:
            indices = np.intersect1d(indices, idx_override, assume_unique=False)
        if indices.size == 0:
            return None

        def _resolve_float(key: str, default: float) -> float:
            value = default
            if isinstance(feature_meta, dict) and key in feature_meta:
                value = feature_meta[key]
            elif key in config:
                value = config[key]
            try:
                return float(value)
            except Exception:
                return float(default)

        scale = _resolve_float("scale", float(config.get("scale", 1.0)))
        min_axis = _resolve_float("min_axis", float(config.get("min_axis", 0.15)))
        max_axis = _resolve_float("max_axis", float(config.get("max_axis", 5.0)))
        max_atoms = int(_resolve_float("max_atoms", float(config.get("max_atoms", 256))))

        if max_atoms > 0 and indices.size > max_atoms:
            indices = indices[:max_atoms]

        color_default = config.get("color", [1.0, 0.5, 0.2, 0.35])
        if isinstance(feature_meta, dict) and "color" in feature_meta:
            color_default = feature_meta["color"]
        base_color = np.asarray(color_default, dtype=float)
        if base_color.shape[0] != 4:
            base_color = np.array([1.0, 0.5, 0.2, 0.35], dtype=float)

        per_atom_colors = None
        if isinstance(feature_meta, dict) and "colors" in feature_meta:
            try:
                per_atom_colors = np.asarray(feature_meta["colors"], dtype=float)
            except Exception:
                per_atom_colors = None

        sphere_mesh = _build_sphere_mesh(radius=1.0)
        if sphere_mesh is None:
            return None
        base_verts = np.asarray(sphere_mesh.get("vertices"))
        base_normals = np.asarray(sphere_mesh.get("normals"))
        base_faces = np.asarray(sphere_mesh.get("faces"), dtype=int)
        if base_verts.size == 0 or base_faces.size == 0:
            return None

        n_sel = indices.size
        n_verts = base_verts.shape[0]
        positions = np.zeros((n_sel * n_verts, 3), dtype=float)
        normals = np.zeros_like(positions)
        colors = np.zeros((n_sel * n_verts, 4), dtype=float)

        def _color_for_atom(idx_atom: int) -> np.ndarray:
            if per_atom_colors is not None and 0 <= idx_atom < per_atom_colors.shape[0]:
                col = np.asarray(per_atom_colors[idx_atom], dtype=float)
                if col.shape[0] == 3:
                    col = np.concatenate([col, np.array([base_color[3]])])
                return col
            return base_color

        for i, atom_idx in enumerate(indices):
            center = coords[atom_idx]
            cov_local = cov_arr[atom_idx]
            cov_local = 0.5 * (cov_local + cov_local.T)
            try:
                evals, evecs = np.linalg.eigh(cov_local)
            except np.linalg.LinAlgError:
                continue
            evals = np.clip(evals, 0.0, None)
            axes = np.sqrt(evals) * scale
            axes = np.clip(axes, min_axis, None)
            axes = np.clip(axes, None, max_axis)
            axes[axes <= 0.0] = min_axis

            transform = evecs @ np.diag(axes)
            verts_local = base_verts @ transform.T + center

            try:
                inv_t = np.linalg.pinv(transform).T
            except np.linalg.LinAlgError:
                inv_t = np.linalg.pinv(transform + np.eye(3) * 1e-6).T
            normals_local = base_normals @ inv_t
            norms = np.linalg.norm(normals_local, axis=1, keepdims=True)
            normals_local = normals_local / np.clip(norms, 1e-6, None)

            start = i * n_verts
            end = start + n_verts
            positions[start:end] = verts_local
            normals[start:end] = normals_local
            colors[start:end] = np.clip(_color_for_atom(atom_idx), 0.0, 1.0)

        if positions.size == 0:
            return None

        faces = np.repeat(base_faces[np.newaxis, :, :], n_sel, axis=0)
        offsets = (np.arange(n_sel, dtype=base_faces.dtype) * n_verts)[:, np.newaxis, np.newaxis]
        faces = (faces + offsets).reshape(-1, 3)

        geom = Geometry(
            kind="mesh",
            positions=positions,
            indices=faces,
            normals=normals,
            colors=colors,
        )
        render_mode = "transparent" if np.any(colors[:, 3] < 0.999) else "opaque"
        return [SceneObject(id="atom_gaussians", geometry=geom, render_mode=render_mode)]
    def _update_labels(self) -> list[SceneObject]:
        """Text at the labelled atoms, drawn as an overlay.

        One SceneObject per label rather than one for all of them: the backends
        render ``kind="text"`` a label at a time anyway, and keeping them separate
        means a label can be removed without rebuilding the rest.
        """
        labels = self._labels or {}
        if not labels or not self._show_labels:
            return []
        if self._all_atom_coords is None:
            return []

        n_atoms = self._all_atom_coords.shape[0]
        # A scoped ``labels`` (``show labels, sele``) draws only the labels of
        # the masked atoms. ``None`` means no scoping -- every label.
        label_mask = self.drawable_rows(self._label_mask, n_atoms)
        if label_mask is not None:
            lm = np.asarray(label_mask, dtype=bool)
            labels = {
                idx: text for idx, text in labels.items() if lm[int(idx)]
            }
        if not labels:
            return []

        cfg = _DISPLAY_CONFIG.get("label", {})
        colour = np.asarray(
            cfg.get("color", [1.0, 1.0, 1.0, 1.0]), dtype=float
        ).reshape(1, 4)

        out: list[SceneObject] = []
        for index, text in sorted(labels.items()):
            if not (0 <= int(index) < n_atoms):
                continue
            out.append(
                SceneObject(
                    id=f"label:{int(index)}",
                    geometry=Geometry(
                        kind="text",
                        positions=self._all_atom_coords[int(index)].reshape(1, 3),
                        colors=colour,
                        meta={"labels": [str(text)]},
                    ),
                    render_mode="overlay",
                )
            )
        return out
    def _update_cell(self, state: _MolViewObjectState) -> list[SceneObject] | None:
        """The unit cell as a wireframe box, when the object has one and it is on.

        PyMOL draws the cell as its twelve edges, which is what makes a
        crystallographic view legible: the mates `symexp` generates are
        meaningless without the box they tile. The geometry is not transcribed
        from anywhere -- a cell is fully determined by its six parameters, and
        `UnitCell.frac_to_real` already turns fractional coordinates into
        Cartesian ones, so the box is that matrix applied to the eight corners
        of the unit cube.

        Parameters
        ----------
        state : _MolViewObjectState
            The object; drawn only when it carries ``symmetry`` and
            ``show_cell``.

        Returns
        -------
        list of SceneObject or None
            One line object, or ``None`` when there is no cell to draw.

        Notes
        -----
        Placed in the object's own render frame: everything is drawn centred on
        the object's centroid and scaled, so a box built in Angstrom around the
        origin would sit somewhere else entirely. The corners go through the
        same transform the coordinates did.
        """
        if not getattr(state, "show_cell", False):
            return None
        symmetry = getattr(state, "symmetry", None) or {}
        cell = symmetry.get("cell")
        if cell is None:
            return None
        try:
            basis = np.asarray(cell.frac_to_real(), dtype=float)
        except Exception:
            return None
        if basis.shape != (3, 3) or not np.isfinite(basis).all():
            return None

        corners = np.array(
            [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)],
            dtype=float,
        ) @ basis.T
        # The twelve edges of a parallelepiped: every pair of corners differing
        # in exactly one fractional coordinate.
        keys = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        edges = [
            (i, j)
            for i, a in enumerate(keys)
            for j, b in enumerate(keys)
            if i < j and sum(int(p != q) for p, q in zip(a, b)) == 1
        ]
        segments = np.empty((len(edges) * 2, 3), dtype=float)
        for n, (i, j) in enumerate(edges):
            segments[2 * n] = corners[i]
            segments[2 * n + 1] = corners[j]

        segments = self._transform_world_coords_to_scene(segments)

        colour = self._representation_color("cell")
        if colour is None:
            colour = np.array([0.6, 0.6, 0.6, 1.0], dtype=float)
        geom = Geometry(
            kind="line",
            positions=segments.astype(np.float32),
            colors=np.tile(colour, (segments.shape[0], 1)).astype(np.float32),
        )
        return [SceneObject(id="cell", geometry=geom, render_mode="opaque")]
    def _update_restraints(self, state: _MolViewObjectState) -> list[SceneObject] | None:
        """Build geometry for RMF restraint pseudobonds."""
        if not state.restraints or state.all_atom_coords is None:
            return None

        pts = state.all_atom_coords
        n_restraints = len(state.restraints)
        seg_pos = np.empty((n_restraints * 2, 3), dtype=np.float32)

        for i, r in enumerate(state.restraints):
            idx1, idx2 = r["indices"]
            if idx1 < pts.shape[0] and idx2 < pts.shape[0]:
                seg_pos[i*2] = pts[idx1]
                seg_pos[i*2 + 1] = pts[idx2]
            else:
                seg_pos[i*2] = [0, 0, 0]
                seg_pos[i*2 + 1] = [0, 0, 0]

        geom = Geometry(kind="line", positions=seg_pos)
        # Warm orange/yellow for restraints
        geom.colors = np.tile([1.0, 0.6, 0.2, 1.0], (n_restraints * 2, 1)).astype(np.float32)

        return [SceneObject(id="restraints", geometry=geom, render_mode="opaque")]
    def _update_metaballs(
        self,
        coords: np.ndarray,
        cfg: dict,
        colors_per_ca: np.ndarray | None,
    ) -> list[SceneObject] | None:
        if not getattr(self, "_metaballs_visible", False):
            return None

        iso_value = float(cfg.get("iso_value", 0.15))
        grid_spacing = float(cfg.get("grid_spacing", 0.6))
        padding = float(cfg.get("padding", 4.0))
        max_dim = int(cfg.get("max_dim", 128))
        alpha = float(cfg.get("alpha", 0.6))

        ao_strength = float(cfg.get("ao_strength", 0.5))
        ao_radius = float(cfg.get("ao_radius", 4.5))

        surface_only = bool(cfg.get("surface_only", True))
        surface_radius = float(cfg.get("surface_radius", 5.0))
        surface_max_neighbors = int(cfg.get("surface_max_neighbors", 20))

        lighting_cfg = _DISPLAY_CONFIG.get("lighting", {})
        # A `Material`, not the dict this used to be. `SceneObject.material` is
        # typed `Optional[Material]` and the backend reads `.opacity` off it to
        # decide whether the object belongs in the transparent pass -- so a dict
        # here did not merely mistype the field, it raised `AttributeError` the
        # first time a metaball reached the WebGPU renderer, and left the
        # metaball's own alpha out of the sort order before that.
        material = Material(
            shininess=float(cfg.get("shininess", lighting_cfg.get("shininess", 38.0))),
            specular=float(
                cfg.get("specular_strength", lighting_cfg.get("specular_strength", 0.18))
            ),
            rim_strength=float(
                cfg.get("rim_strength", lighting_cfg.get("rim_strength", 0.18))
            ),
            rim_power=float(cfg.get("rim_power", lighting_cfg.get("rim_power", 2.4))),
            opacity=alpha,
        )

        if self._all_atom_coords is not None:
            pts_all = np.asarray(self._all_atom_coords, dtype=float)
        else:
            pts_all = coords.copy()

        if pts_all.size == 0:
            return None

        n_all = pts_all.shape[0]

        # Larger sigmas fuse neighbouring atoms into rounder blobs; the factor is
        # config-tunable so the "blobbiness" can be dialled without touching the
        # per-atom radii (which the balls/surface representations also use).
        sigma_factor = float(cfg.get("sigma_factor", 1.5))
        if self._all_atom_radii is not None and self._all_atom_radii.shape[0] == n_all:
            sigmas_all = np.asarray(self._all_atom_radii, dtype=float) * sigma_factor
        else:
            sigmas_all = np.ones(n_all, dtype=float) * sigma_factor

        # Computed once. This was evaluated twice with identical arguments --
        # here, and again below to index the colours -- and it was the single
        # most expensive thing in the whole representation: 2.7 s of a 4.0 s
        # build, for a result that was already in hand.
        surf_mask = None
        if surface_only and n_all > surface_max_neighbors:
            surf_mask = _get_surface_atom_mask(
                pts_all,
                radius=self.scene_radius_for(pts_all, surface_radius),
                max_neighbors=surface_max_neighbors,
            )
            if not surf_mask.any():
                surf_mask = None

        # A scoped ``metaball`` (``show metaball, sele``) builds the blob from
        # the masked atoms only, so the iso field is *driven by* the selection.
        # ``None`` means no scoping -- every atom. Combined with the surface
        # mask (when ``surface_only``) so the two keep the same indexing into
        # the per-atom colours below.
        metaball_mask = self.drawable_rows(self._metaball_mask, n_all)
        if metaball_mask is not None:
            mm = np.asarray(metaball_mask, dtype=bool)
            surf_mask = mm if surf_mask is None else (surf_mask & mm)
            if not surf_mask.any():
                return None

        if surf_mask is not None:
            pts_surface = pts_all[surf_mask]
            sigmas = sigmas_all[surf_mask]
        else:
            pts_surface = pts_all
            sigmas = sigmas_all

        n_pts = pts_surface.shape[0]

        field_function = cfg.get("field_function", "wyvill")
        mesh_data = _generate_surface_mesh_from_density(
            pts_surface,
            sigmas,
            grid_spacing=grid_spacing,
            padding=padding,
            iso_value=iso_value,
            max_dim=max_dim,
            field_function=field_function,
        )

        if mesh_data is None:
            return None

        verts, faces, norms = mesh_data

        base_color = np.asarray(self._base_color_single, dtype=float)
        if base_color.shape[0] != 4:
            base_color = np.array([1.0, 1.0, 1.0, 1.0], dtype=float)

        atom_colors = np.tile(base_color, (n_pts, 1))

        # The same mask as above, not a second computation of it.
        if surf_mask is not None:
            surf_indices = np.where(surf_mask)[0]
        else:
            surf_indices = np.arange(n_all)

        if (
            self._all_atom_res_ids is not None
            and self._residue_ids is not None
            and colors_per_ca is not None
            and len(colors_per_ca) == len(self._residue_ids)
        ):
            res_id_to_color = {}
            for i_res, rid in enumerate(self._residue_ids):
                res_id_to_color[rid] = colors_per_ca[i_res]

            for i_local, i_global in enumerate(surf_indices):
                if i_global < len(self._all_atom_res_ids):
                    rid = self._all_atom_res_ids[i_global]
                    if rid in res_id_to_color:
                        atom_colors[i_local] = res_id_to_color[rid]

        if getattr(self, "_colors_per_atom_override", None) is not None:
            ov = np.asarray(self._colors_per_atom_override, dtype=float)
            for i_local, i_global in enumerate(surf_indices):
                if i_global < ov.shape[0] and np.isfinite(ov[i_global]).all():
                    atom_colors[i_local] = ov[i_global]

        # While the frame is being scrubbed, the per-vertex transfer from atoms
        # is the whole cost of a rebuild -- and it is spent on a picture that is
        # replaced before anyone can look at it. Draft keeps the geometry, which
        # is what actually moves, and takes its colour and normals from the
        # isosurface itself. The settle timer bakes the good version as soon as
        # the frame stops changing, so what you end up *looking* at is never the
        # draft. This is the same trade the cartoon makes; see
        # `_note_frame_change`.
        # Draft is only available when one flat colour is the *truth*. Averaging
        # the atom colours was the first attempt and it is wrong for anything
        # coloured per atom: the mean of a spectrum is **grey**, so a rainbow
        # trajectory went grey the moment it started playing and came back on
        # settle. A uniformly coloured model loses nothing to a flat colour, so
        # it keeps the fast path; a spectrum-coloured one pays for the transfer
        # that spreads its colours over the surface, because that transfer *is*
        # the picture.
        draft = getattr(self, "_draft_quality", False)
        if draft and len(atom_colors):
            colours = np.asarray(atom_colors, dtype=float)
            spread = float(np.abs(colours[:, :3] - colours[0, :3]).max())
            draft = spread <= 1e-6
        if draft:
            draft_color = (
                np.asarray(atom_colors, dtype=float)[0]
                if len(atom_colors)
                else base_color
            )
            mesh_colors = np.tile(draft_color, (verts.shape[0], 1))
            mesh_colors[:, 3] = alpha if alpha < 1.0 else 1.0
            geom = Geometry(
                kind="mesh",
                positions=verts,
                indices=faces,
                normals=norms,
                colors=mesh_colors,
            )
            return [SceneObject(
                id="metaballs",
                geometry=geom,
                render_mode="transparent" if alpha < 1.0 else "opaque",
                material=material,
            )]

        try:
            max_sigma = float(np.max(sigmas))
            cutoff = max_sigma * 2.5

            # Gaussian-weighted colour + gradient normal per vertex via a numba
            # cell list (no scipy). ``col_sum``/``wsum`` give the weighted colour;
            # ``grad_sum`` the density gradient; ``nearest`` the closest atom for
            # vertices with no atom inside the cutoff.
            col_sum, wsum, grad_sum, nearest = shade_from_atoms(
                verts, pts_surface, atom_colors, sigmas, cutoff
            )
            w_safe = np.where(wsum > 0.0, wsum, 1.0)
            mesh_colors = col_sum / w_safe[:, np.newaxis]
            no_neighbors = wsum <= 0.0
            if no_neighbors.any():
                mesh_colors[no_neighbors] = atom_colors[nearest[no_neighbors]]

            # `shade_from_atoms` accumulates ``(vertex - atom) * w``, which is
            # **minus** the density gradient -- so it already points away from
            # the matter, i.e. outward. Negating it turned two thirds of the
            # normals inward (measured: 35% outward, mean dot -0.22 against the
            # outward direction), and a surface lit from inside its own volume
            # renders nearly black. The surface builder, which uses the same
            # helper, had the sign right; these two disagreed.
            # The isosurface's own normals are sampled from the density field
            # at the vertex; these are a Gaussian-weighted average over a cutoff
            # of several bead radii, which is far smoother. Smoother is not
            # better here: it airbrushes the surface into a soft glow and no
            # specular highlight survives it, which is why a metaball never
            # looked wet. `metaball.normals` chooses; the isosurface wins by
            # default.
            if str(cfg.get("normals", "isosurface")).lower() != "isosurface":
                mag = np.linalg.norm(grad_sum, axis=1, keepdims=True)
                good = mag[:, 0] > 1e-6
                new_norms = norms.copy()
                new_norms[good] = grad_sum[good] / mag[good]
                norms = new_norms

            if ao_strength > 0:
                occ = _estimate_ambient_occlusion(
                    verts,
                    radius=self.scene_radius_for(verts, ao_radius),
                    max_neighbors=32,
                )
                if occ is not None:
                    darken = 1.0 - (occ * ao_strength)
                    mesh_colors[:, :3] *= darken[:, np.newaxis]

        except Exception:
            mesh_colors = np.tile(base_color, (verts.shape[0], 1))

        render_mode = "opaque"
        if alpha < 1.0:
            mesh_colors[:, 3] = alpha
            render_mode = "transparent"

        geom = Geometry(
            kind="mesh",
            positions=verts,
            indices=faces,
            normals=norms,
            colors=mesh_colors,
        )
        return [SceneObject(
            id="metaballs",
            geometry=geom,
            render_mode=render_mode,
            material=material
        )]
    def _update_surface(
        self,
        coords: np.ndarray,
        surface_cfg: dict,
        colors_per_ca: np.ndarray | None,
        state: Any = None,
        rows: np.ndarray | None = None,
    ) -> list[SceneObject] | None:
        if not self._surface_visible:
            return None
        if bool(surface_cfg.get("by_chain", False)) and rows is None:
            per_chain = self._surface_by_chain(coords, surface_cfg, colors_per_ca, state)
            if per_chain is not None:
                return per_chain

        surface_alpha = float(surface_cfg.get("alpha", 0.85))
        surface_ao_radius = float(surface_cfg.get("ao_radius", 4.5))
        surface_ao_strength = float(surface_cfg.get("ao_strength", 0.6))
        surface_base_color = np.asarray(
            surface_cfg.get("base_color", self._base_color_single), dtype=float
        )
        if surface_base_color.shape[0] != 4:
            surface_base_color = np.asarray(self._base_color_single, dtype=float)

        state_all_atoms = getattr(state, "all_atom_coords", None) if state is not None else None
        if state_all_atoms is not None and getattr(state_all_atoms, "size", 0) > 0:
            pts_surface = np.asarray(state_all_atoms, dtype=float)
        elif coords is not None and getattr(coords, "size", 0) > 0:
            pts_surface = np.asarray(coords, dtype=float)
        elif self._all_atom_coords is not None:
            pts_surface = np.asarray(self._all_atom_coords, dtype=float)
        else:
            return None

        if pts_surface.size == 0:
            return None

        n_pts = pts_surface.shape[0]

        # A scoped ``surface`` (``show surface, sele``) builds the surface from
        # the masked atoms only. ``None`` means no scoping -- all atoms. The
        # per-atom colour/radius inputs are filtered to match, so the positions
        # stay aligned with their res ids and overrides downstream.
        surface_mask = self.drawable_rows(
            getattr(state, "surface_mask", None) if state is not None
            else self._surface_mask,
            n_pts,
        )
        res_ids_surface = getattr(state, "all_atom_res_ids", None) if state is not None else self._all_atom_res_ids
        radii_surface = getattr(state, "all_atom_radii", None) if state is not None else self._all_atom_radii
        override_surface = (
            getattr(state, "colors_per_atom_override", None)
            if state is not None and getattr(state, "colors_per_atom_override", None) is not None
            else getattr(self, "_colors_per_atom_override", None)
        )
        if rows is not None:
            # One chain's patch (PRD-128 WP11, `surface_by_chain`).
            chain_rows = np.asarray(rows, dtype=bool)
            if chain_rows.shape[0] != n_pts:
                return None
            surface_mask = (chain_rows if surface_mask is None
                            else np.asarray(surface_mask, dtype=bool) & chain_rows)
            if not surface_mask.any():
                return None
        if surface_mask is not None:
            sm = np.asarray(surface_mask, dtype=bool)
            pts_surface = pts_surface[sm]
            if res_ids_surface is not None and len(res_ids_surface) == len(sm):
                res_ids_surface = res_ids_surface[sm]
            if radii_surface is not None and len(radii_surface) == len(sm):
                radii_surface = radii_surface[sm]
            if override_surface is not None and len(override_surface) == len(sm):
                override_surface = np.asarray(override_surface)[sm]
            if pts_surface.size == 0:
                return None
            n_pts = pts_surface.shape[0]

        # --- The quality level decides whether a mesh is built at all ---
        quality = str(surface_cfg.get("quality", "fast")).strip().lower()
        surface_cfg = apply_surface_quality(surface_cfg, quality)
        if is_splat_quality(quality) or quality not in SURFACE_QUALITY:
            splat = self._build_surface_splat(
                pts_surface, radii_surface, surface_cfg, colors_per_ca,
                surface_base_color, surface_alpha,
                res_ids=res_ids_surface, override=override_surface,
            )
            if splat is not None:
                return splat
            # No splat means no atoms to splat; fall through rather than
            # returning an empty scene, so the mesh path can say why.

        # --- Try mesh surface via Gaussian density + marching cubes ---
        # The spacing is an *Angstrom* quantity and `pts_surface` is in scene
        # units, which are Angstrom times `_scale_factor` (10). Passing the
        # configured number straight through asked for a grid ten times finer
        # than it says -- 0.08 A rather than 0.8 -- and `max_dim` then clamped it
        # back, which is why the spacing had no measurable effect at all and the
        # cap was doing the whole job. The volume path already converts
        # (`add_volume`); this one did not.
        scene_scale = float(getattr(self, "_scale_factor", 1.0) or 1.0)
        grid_spacing = float(surface_cfg.get("grid_spacing", 0.8)) * scene_scale
        iso_value = float(surface_cfg.get("iso_value", 0.5))
        padding = float(surface_cfg.get("padding", 3.0))
        max_dim = _surface_grid_cap(
            pts_surface, grid_spacing, padding,
            int(surface_cfg.get("max_dim", 96)),
        )
        mesh_sigma_factor = float(surface_cfg.get("mesh_sigma_factor", 1.0))
        # Scene units, like the coordinates and the per-atom radii it stands in
        # for. Written as an Angstrom vdW radius (1.8) and used unscaled, this
        # fallback made a blob a tenth the size it should be -- reachable by any
        # object whose atom array carries no `radius` field, where the surface
        # would come out as spikes rather than an envelope. The real radii are
        # already scaled (measured: 15-20 for a protein, i.e. 1.5-2.0 A x 10),
        # so the stand-in has to be too.
        mesh_sigma_default = (
            float(surface_cfg.get("mesh_sigma_default", 1.8)) * scene_scale
        )
        # `probe_radius` is an Angstrom quantity for the same reason.
        probe_radius_scene = (
            float(surface_cfg.get("probe_radius", 1.4)) * scene_scale
        )

        method = str(surface_cfg.get("method", "gaussian")).lower()

        if method in ("sas", "ses"):
            if radii_surface is not None and radii_surface.shape[0] == n_pts:
                atom_radii = np.asarray(radii_surface, dtype=float)
            else:
                atom_radii = np.full(n_pts, mesh_sigma_default, dtype=float)

            mesh_data = _generate_surface_mesh_edt(
                pts_surface,
                atom_radii,
                method=method,
                probe_radius=probe_radius_scene,
                grid_spacing=grid_spacing,
                padding=padding,
                max_dim=max_dim,
            )
            mesh_sigmas = atom_radii
        else:
            if radii_surface is not None and radii_surface.shape[0] == n_pts:
                sigmas = np.asarray(radii_surface, dtype=float) * mesh_sigma_factor
            else:
                sigmas = np.full(n_pts, mesh_sigma_default, dtype=float)

            mesh_data = _generate_surface_mesh_from_gaussians(
                pts_surface,
                sigmas,
                grid_spacing=grid_spacing,
                padding=padding,
                iso_value=iso_value,
                max_dim=max_dim,
            )
            mesh_sigmas = sigmas

        if mesh_data is not None:
            verts, faces, norms = mesh_data
            return self._build_surface_mesh_scene(
                verts, faces, norms, pts_surface, mesh_sigmas,
                surface_cfg, colors_per_ca, surface_base_color, surface_alpha,
                res_ids=res_ids_surface, override=override_surface,
            )

        # --- Fallback: point-cloud surface ---
        surface_size_scale = float(surface_cfg.get("size_scale", 0.03))
        surface_min_size = float(surface_cfg.get("min_size", 2.5))
        surface_ao_max = int(surface_cfg.get("max_neighbors", 24))
        surface_max_points = int(surface_cfg.get("max_points", 10000))
        surface_color_mode = str(surface_cfg.get("color_mode", "ao_gray")).lower()

        colors_surface = self._build_surface_atom_colors(
            pts_surface, surface_cfg, colors_per_ca, surface_base_color,
            res_ids=res_ids_surface, override=override_surface,
        )
        if colors_surface is None:
            colors_surface = np.tile(surface_base_color, (pts_surface.shape[0], 1))

        max_pts = max(1, surface_max_points)
        if pts_surface.shape[0] > max_pts:
            step = max(1, pts_surface.shape[0] // max_pts)
            pts_surface = pts_surface[::step]
            colors_surface = colors_surface[::step]

        colors_surface = colors_surface.copy()

        try:
            occ_surf = _estimate_ambient_occlusion(
                pts_surface,
                radius=surface_ao_radius,
                max_neighbors=surface_ao_max,
            )
        except Exception:
            occ_surf = None
        if (
            occ_surf is not None
            and np.asarray(occ_surf).shape[0] == pts_surface.shape[0]
        ):
            occ_s = np.asarray(occ_surf, dtype=float)
            shade_surf = (1.0 - surface_ao_strength) + (
                surface_ao_strength * (1.0 - occ_s)
            )
            colors_surface[:, :3] *= shade_surf.reshape(-1, 1)

        colors_surface = np.clip(colors_surface, 0.0, 1.0)
        colors_surface[:, 3] *= surface_alpha

        size_world = max(self._radius * surface_size_scale, surface_min_size)
        meta = {"size": float(size_world), "glyph": "sphere"}

        geom = Geometry(
            kind="points",
            positions=pts_surface,
            colors=colors_surface,
            meta=meta,
        )
        return [SceneObject(id="surface", geometry=geom, render_mode="transparent")]
    def _surface_coloring(self, verts: np.ndarray, colors: np.ndarray) -> np.ndarray:
        """The active object's surface colouring spec applied to ``colors`` (WP12)."""
        state = self._get_active_state()
        spec = getattr(state, "surface_coloring", None) if state is not None else None
        if not spec:
            return colors
        from ...geometry import surface_coloring as sc  # noqa: PLC0415

        scale = float(self._world_to_scene_scale())
        raw = getattr(self, "_raw_center", None)
        world = np.asarray(verts, dtype=float) / scale
        if raw is not None:
            world = world + np.asarray(raw, dtype=float).reshape(3)
        sample = None
        if str(spec.get("mode")) == "map":
            grid = None
            for entry in self.objects.values():
                if str(entry.name) == str(spec.get("map")):
                    grid = getattr(entry.state, "volume", None)
                    break
            if grid is None or not hasattr(grid, "values"):
                return colors
            if not np.allclose(np.asarray(getattr(grid, "rotation", np.eye(3))), np.eye(3)):
                return colors

            def sample(points, grid=grid):
                return sc.trilinear(grid.values, grid.origin, grid.step, points)
        values = sc.vertex_values(spec, world, unit=1.0, sample=sample)
        if values is None:
            return colors
        try:
            out = sc.ramp(values, spec.get("palette", ""), spec.get("range"),
                          fallback=colors)
        except ValueError:
            return colors
        out[:, 3] = colors[:, 3]
        return out
    def _surface_by_chain(self, coords, surface_cfg, colors_per_ca, state):
        """One surface per chain (PRD-128 WP11, ``surface_by_chain``).

        Each chain is enclosed on its own, ChimeraX's default, so the interface
        between two chains is two facing patches rather than buried inside one
        envelope, and each patch is a scene object of its own
        (``surface_<chain>``). ``None`` when the atoms carry no chains, or only
        one -- the ordinary surface is then the same thing.
        """
        atoms = getattr(state, "atoms", None) if state is not None else None
        if atoms is None:
            atoms = getattr(self, "_atoms", None)
        if atoms is None or "chain" not in (atoms.dtype.names or ()):
            return None
        chains = np.char.strip(np.asarray(atoms["chain"]).astype(str))
        names = list(dict.fromkeys(chains.tolist()))
        if len(names) < 2:
            return None
        objects: list[SceneObject] = []
        for name in names:
            part = self._update_surface(coords, surface_cfg, colors_per_ca, state,
                                        rows=chains == name)
            for obj in part or []:
                obj.id = f"{obj.id}_{name or '_'}"
                objects.append(obj)
        return objects
    def _build_surface_atom_colors(
        self,
        pts_surface: np.ndarray,
        surface_cfg: dict,
        colors_per_ca: np.ndarray | None,
        surface_base_color: np.ndarray,
        res_ids: np.ndarray | None = None,
        override: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Build per-atom/point colors for the surface representation.

        ``res_ids``/``override`` default to the object's own arrays and are
        threaded in by ``_update_surface`` so a scoped surface (``show surface,
        sele``) colours the filtered atom set correctly.
        """
        surface_color_mode = str(surface_cfg.get("color_mode", "default")).lower()
        n_pts = pts_surface.shape[0]
        colors = np.zeros((n_pts, 4), dtype=np.float32)

        res_ids = self._all_atom_res_ids if res_ids is None else res_ids
        if (
            res_ids is not None
            and getattr(self, "_residue_ids", None) is not None
            and colors_per_ca is not None
            and len(colors_per_ca) == len(self._residue_ids)
        ):
            color_map = {rid: colors_per_ca[i_res] for i_res, rid in enumerate(self._residue_ids)}
            for i_atom, rid in enumerate(res_ids[:n_pts]):
                colors[i_atom, :] = color_map.get(rid, surface_base_color)
        else:
            colors[:, :] = surface_base_color

        if override is None:
            override = getattr(self, "_colors_per_atom_override", None)
        if override is not None:
            ov = np.asarray(override, dtype=np.float32)
            n_ov = min(colors.shape[0], ov.shape[0])
            if n_ov > 0:
                valid = np.isfinite(ov[:n_ov]).all(axis=1)
                colors[:n_ov][valid] = ov[:n_ov][valid]

        surface_override = self._representation_color("surface")
        if surface_override is not None:
            colors[:, :] = surface_override

        return colors
    def _build_surface_splat(
        self,
        pts_surface: np.ndarray,
        radii_surface: np.ndarray | None,
        surface_cfg: dict,
        colors_per_ca: np.ndarray | None,
        surface_base_color: np.ndarray,
        surface_alpha: float,
        res_ids: np.ndarray | None = None,
        override: np.ndarray | None = None,
    ) -> list[SceneObject] | None:
        """The surface as screen-space Gaussian splats: no grid, no mesh.

        Parameters
        ----------
        pts_surface : numpy.ndarray
            ``(n, 3)`` atom centres, in scene units.
        radii_surface : numpy.ndarray or None
            Per-atom radii; the configured default stands in where absent.
        surface_cfg : dict
            The ``surface`` section of the display configuration.
        colors_per_ca, res_ids, override
            Whatever the mesh path would colour the surface by, so the two
            quality levels agree about colour.
        surface_base_color : numpy.ndarray
            RGBA fallback.
        surface_alpha : float
            Opacity of the resolved surface.

        Returns
        -------
        list of SceneObject or None

        Notes
        -----
        The whole quality level is this function and two shaders. There is no
        density grid to allocate, no iso-surface to extract and no mesh to
        rebuild when an atom moves -- the field is evaluated per *pixel*, so it
        also stays smooth at any zoom, where a mesh at a 0.5 A spacing shows its
        facets. What it gives up is geometry: nothing to export, nothing to
        measure a volume from, and no depth of its own, which is why it is a
        *view* setting and the mesh levels remain the default.
        """
        centres = np.ascontiguousarray(pts_surface, dtype=np.float32).reshape(-1, 3)
        if not len(centres):
            return None

        scene_scale = float(getattr(self, "_scale_factor", 1.0) or 1.0)
        default_sigma = (
            float(surface_cfg.get("mesh_sigma_default", 1.8)) * scene_scale
        )
        if radii_surface is not None and len(radii_surface) == len(centres):
            radii = np.asarray(radii_surface, dtype=np.float32).reshape(-1, 1)
        else:
            radii = np.full((len(centres), 1), default_sigma, dtype=np.float32)
        radii = radii * float(surface_cfg.get("splat_scale", 1.0))

        colours = self._build_surface_atom_colors(
            centres, surface_cfg, colors_per_ca, surface_base_color,
            res_ids=res_ids, override=override,
        )
        if colours is None:
            colours = np.tile(
                np.asarray(surface_base_color, dtype=float), (len(centres), 1)
            )
        colours = np.ascontiguousarray(colours, dtype=np.float32).reshape(-1, 4)

        geom = Geometry(
            kind="gauss",
            positions=centres,
            colors=colours,
            radii=radii,
            meta={
                "world_radius": True,
                "gauss": {
                    "decay": float(surface_cfg.get("splat_decay", 2.0)),
                    "iso": float(surface_cfg.get("splat_iso", 0.7)),
                    "opacity": float(surface_alpha),
                },
            },
        )
        return [SceneObject(id="surface", geometry=geom, render_mode="overlay")]
    def _build_surface_mesh_scene(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        norms: np.ndarray,
        pts_surface: np.ndarray,
        sigmas: np.ndarray,
        surface_cfg: dict,
        colors_per_ca: np.ndarray | None,
        surface_base_color: np.ndarray,
        surface_alpha: float,
        res_ids: np.ndarray | None = None,
        override: np.ndarray | None = None,
    ) -> list[SceneObject] | None:
        """Build a colored mesh SceneObject for the Gaussian surface."""
        surface_ao_radius = float(surface_cfg.get("ao_radius", 4.5))
        surface_ao_strength = float(surface_cfg.get("ao_strength", 0.6))

        base_color = np.asarray(self._base_color_single, dtype=float)
        if base_color.shape[0] != 4:
            base_color = np.array([1.0, 1.0, 1.0, 1.0], dtype=float)

        n_pts = pts_surface.shape[0]
        mesh_colors = np.zeros((verts.shape[0], 4), dtype=float)

        atom_colors = self._build_surface_atom_colors(
            pts_surface, surface_cfg, colors_per_ca, surface_base_color,
            res_ids=res_ids, override=override,
        )
        if atom_colors is None:
            atom_colors = np.tile(base_color, (n_pts, 1))

        try:
            max_sigma = float(np.max(sigmas))
            cutoff = max_sigma * 2.5

            # Gaussian-weighted colour + analytical normal per vertex via a numba
            # cell list (no scipy); atoms beyond the cutoff contribute ~0.
            col_sum, wsum, grad_sum, nearest = shade_from_atoms(
                verts, pts_surface, atom_colors, sigmas, cutoff
            )
            w_safe = np.where(wsum > 0.0, wsum, 1.0)
            mesh_colors = col_sum / w_safe[:, np.newaxis]
            no_nb = wsum <= 0.0
            if no_nb.any():
                mesh_colors[no_nb] = atom_colors[nearest[no_nb]]

            # Analytical normals from the Gaussian gradient (density methods only).
            method = str(surface_cfg.get("method", "gaussian")).lower()
            if method not in ("sas", "ses"):
                mag = np.linalg.norm(grad_sum, axis=1, keepdims=True)
                good = mag[:, 0] > 1e-6
                new_norms = norms.copy()
                new_norms[good] = grad_sum[good] / mag[good]
                norms = new_norms

            # PRD-128 WP12: `color radial|cylindrical|height`, `color_by_map`.
            mesh_colors = self._surface_coloring(verts, mesh_colors)

            if surface_ao_strength > 0:
                occ = _estimate_ambient_occlusion(
                    verts,
                    radius=self.scene_radius_for(verts, surface_ao_radius),
                    max_neighbors=32,
                )
                if occ is not None:
                    darken = 1.0 - (occ * surface_ao_strength)
                    mesh_colors[:, :3] *= darken[:, np.newaxis]

        except Exception:
            mesh_colors[:, :] = base_color

        render_mode = "opaque"
        if surface_alpha < 1.0:
            mesh_colors[:, 3] = surface_alpha
            render_mode = "transparent"

        geom = Geometry(
            kind="mesh",
            positions=verts,
            indices=faces,
            normals=norms,
            colors=mesh_colors,
            # PyMOL's `two_sided_lighting`, and it only matters once you can see
            # through the surface: a back face has its normal pointing away, so
            # the inside of the shell comes out unlit black without it. That is
            # why PyMOL's own ligand-site preset turns it on in the same breath
            # as the transparency.
            meta={"two_sided": bool(surface_cfg.get("two_sided", False))},
        )
        return [SceneObject(id="surface", geometry=geom, render_mode=render_mode)]
    def _update_dots(
        self,
        coords: np.ndarray,
        colors_per_ca: np.ndarray | None,
    ) -> list[SceneObject] | None:
        if not self._show_dots:
            return None

        dots_cfg = _DISPLAY_CONFIG.get("dots", {})
        try:
            max_points = int(dots_cfg.get("max_points", 250_000))
        except Exception:
            max_points = 250_000
        try:
            size_px = float(dots_cfg.get("size_px", 8.0))
        except Exception:
            size_px = 8.0
        try:
            alpha = float(dots_cfg.get("alpha", 1.0))
        except Exception:
            alpha = 1.0
        try:
            px_mode = bool(dots_cfg.get("px_mode", False))
        except Exception:
            px_mode = False
        try:
            size_scale = float(dots_cfg.get("size_scale", 0.04))
        except Exception:
            size_scale = 0.04
        try:
            min_size = float(dots_cfg.get("min_size", 3.0))
        except Exception:
            min_size = 3.0

        positions: np.ndarray | None
        colors_local: np.ndarray | None

        if self._all_atom_coords is not None and self._all_atom_coords.size:
            positions = np.asarray(self._all_atom_coords, dtype=float)
            base_col = np.asarray(self._base_color_single, dtype=float)
            colors_local = np.tile(base_col, (positions.shape[0], 1))

            # Per-atom residue colouring needs a per-atom res-id array, which
            # only the structured loader supplies. The raw-coordinate fallback
            # has none (its res ids are per-CA), so it keeps the base colour
            # rather than iterating a 0-d ``asarray(None)``.
            atom_res = (
                np.asarray(self._all_atom_res_ids)
                if self._all_atom_res_ids is not None
                else None
            )

            if (
                atom_res is not None
                and self._residue_ids is not None
                and colors_per_ca is not None
                and len(colors_per_ca) == len(self._residue_ids)
            ):
                color_map = {rid: colors_per_ca[i_res] for i_res, rid in enumerate(self._residue_ids)}
                for i_atom, rid in enumerate(atom_res):
                    colors_local[i_atom, :] = color_map.get(rid, self._base_color_single)

            if (
                atom_res is not None
                and getattr(self, "_colors_per_atom_override", None) is not None
                and len(self._colors_per_atom_override) == atom_res.shape[0]
            ):
                ov = np.asarray(self._colors_per_atom_override, dtype=float)
                for i_atom in range(atom_res.shape[0]):
                    col_ov = ov[i_atom]
                    if np.isfinite(col_ov).all():
                        colors_local[i_atom, :] = col_ov
        else:
            positions = np.asarray(coords, dtype=float) if coords is not None else None
            colors_local = None if colors_per_ca is None else np.asarray(colors_per_ca, dtype=float)

        if positions is None or positions.size == 0:
            return None

        # A scoped ``dots`` (``show dots, sele``) draws dots on the masked
        # atoms only. ``None`` means no scoping -- all atoms.
        dots_mask = self.drawable_rows(self._dots_mask, positions.shape[0])
        if dots_mask is not None:
            dm = np.asarray(dots_mask, dtype=bool)
            if colors_local is not None and len(colors_local) == len(dm):
                colors_local = colors_local[dm]
            positions = positions[dm]
            if positions.size == 0:
                return None

        if max_points > 0 and positions.shape[0] > max_points:
            step = max(1, positions.shape[0] // max_points)
            positions = positions[::step]
            if colors_local is not None and colors_local.shape[0] >= positions.shape[0]:
                colors_local = colors_local[::step]

        if colors_local is None:
            base = np.asarray(dots_cfg.get("base_color", self._base_color_single), dtype=float)
            if base.shape[0] != 4:
                base = np.asarray(self._base_color_single, dtype=float)
            colors_local = np.tile(base, (positions.shape[0], 1))
        else:
            colors_local = np.asarray(colors_local, dtype=float)

        if colors_local.shape[0] != positions.shape[0]:
            colors_local = np.resize(colors_local, (positions.shape[0], colors_local.shape[1]))

        colors_local = colors_local.copy()
        colors_local[:, 3] = np.clip(colors_local[:, 3] * alpha, 0.0, 1.0)

        if px_mode:
            size_value = size_px
            meta = {"size": size_value, "px_mode": True, "glyph": "sphere"}
        else:
            size_world = max(self._radius * size_scale, min_size)
            size_world = max(size_world, 0.5)
            meta = {"size": size_world, "glyph": "sphere"}

        geom = Geometry(
            kind="points",
            positions=positions,
            colors=colors_local,
            meta=meta,
        )
        return [SceneObject(id="dots", geometry=geom, render_mode="opaque")]
    def _update_custom_overlays(self, surface_cfg: dict) -> list[SceneObject] | None:
        overlays = getattr(self, "_point_overlays", None)
        if not overlays:
            return None

        surface_size_scale = float(surface_cfg.get("size_scale", 0.03))
        surface_min_size = float(surface_cfg.get("min_size", 2.5))

        scene_objects = []
        for key, overlay in list(overlays.items()):
            try:
                pts_ov = np.asarray(overlay.get("coords"), dtype=float)
            except Exception:
                continue
            if pts_ov.ndim != 2 or pts_ov.shape[0] == 0 or pts_ov.shape[1] != 3:
                continue

            if overlay.get("overlay_kind") == "surface":
                surface_objects = self._build_surface_overlay_scene(key, overlay, pts_ov)
                if surface_objects:
                    scene_objects += surface_objects
                    continue

            try:
                col = overlay.get("color", None)
                if col is None:
                    base_col = np.asarray(self._base_color_single, dtype=float)
                    colors_ov = np.tile(base_col, (pts_ov.shape[0], 1))
                else:
                    arr_col = np.asarray(col, dtype=float)
                    if arr_col.ndim == 1 and arr_col.shape[0] == 4:
                        colors_ov = np.tile(arr_col, (pts_ov.shape[0], 1))
                    elif (
                        arr_col.ndim == 2
                        and arr_col.shape[1] == 4
                        and arr_col.shape[0] == pts_ov.shape[0]
                    ):
                        colors_ov = arr_col
                    else:
                        base_col = np.asarray(self._base_color_single, dtype=float)
                        colors_ov = np.tile(base_col, (pts_ov.shape[0], 1))
            except Exception:
                base_col = np.asarray(self._base_color_single, dtype=float)
                colors_ov = np.tile(base_col, (pts_ov.shape[0], 1))

            try:
                size_scale_ov = float(overlay.get("size_scale", surface_size_scale))
            except Exception:
                size_scale_ov = surface_size_scale
            try:
                min_size_ov = float(overlay.get("min_size", surface_min_size))
            except Exception:
                min_size_ov = surface_min_size
            try:
                alpha_ov = float(overlay.get("alpha", 1.0))
            except Exception:
                alpha_ov = 1.0
            try:
                px_mode_ov = bool(overlay.get("px_mode", False))
            except Exception:
                px_mode_ov = False

            size_ov = max(self._radius * size_scale_ov, min_size_ov)
            colors_ov = np.asarray(colors_ov, dtype=float).copy()
            if colors_ov.shape[1] >= 4:
                colors_ov[:, 3] *= alpha_ov

            geom = Geometry(
                kind="points",
                positions=pts_ov,
                colors=colors_ov,
                meta={"size": size_ov, "glyph": overlay.get("glyph", "sphere")},
            )
            scene_objects.append(SceneObject(id=f"overlay:{key}", geometry=geom, render_mode="transparent"))

            if overlay.get("label"):
                label_geom = Geometry(
                    kind="text",
                    positions=pts_ov[0].reshape(1, 3),
                    colors=colors_ov[0].reshape(1, 4),
                    meta={"labels": [overlay["label"]]},
                )
                scene_objects.append(SceneObject(id=f"overlay_label:{key}", geometry=label_geom, render_mode="overlay"))

        return scene_objects
    def _build_surface_overlay_scene(
        self,
        key: str,
        overlay: dict,
        points: np.ndarray,
    ) -> list[SceneObject] | None:
        """Build mesh or point fallback objects for a surface overlay.

        Parameters
        ----------
        key : str
            Overlay identifier.
        overlay : dict
            Overlay style and meshing parameters.
        points : numpy.ndarray
            Surface point cloud with shape ``(N, 3)``.

        Returns
        -------
        list of SceneObject or None
            Scene objects representing the surface overlay.
        """
        try:
            grid_spacing = float(overlay.get("grid_spacing", 1.0))
        except Exception:
            grid_spacing = 1.0
        try:
            padding = float(overlay.get("padding", 1.5))
        except Exception:
            padding = 1.5
        try:
            smoothing_sigma = float(overlay.get("smoothing_sigma", 0.75))
        except Exception:
            smoothing_sigma = 0.75
        try:
            dilation_iterations = int(overlay.get("dilation_iterations", 1))
        except Exception:
            dilation_iterations = 1
        try:
            max_dim = int(overlay.get("max_dim", 96))
        except Exception:
            max_dim = 96
        try:
            alpha = float(overlay.get("alpha", 1.0))
        except Exception:
            alpha = 1.0

        mesh_data = _generate_surface_mesh_from_points(
            points,
            grid_spacing=grid_spacing,
            padding=padding,
            smoothing_sigma=smoothing_sigma,
            dilation_iterations=dilation_iterations,
            max_dim=max_dim,
        )

        color = overlay.get("color", (0.0, 1.0, 0.0, 0.62))
        try:
            base_color = np.asarray(color, dtype=float).reshape(-1)
            if base_color.shape[0] < 4:
                base_color = np.array(
                    [base_color[0], base_color[1], base_color[2], 1.0],
                    dtype=float,
                )
            else:
                base_color = base_color[:4]
        except Exception:
            base_color = np.array([0.0, 1.0, 0.0, 0.62], dtype=float)
        base_color = np.clip(base_color, 0.0, 1.0)
        base_color[3] = np.clip(base_color[3] * alpha, 0.0, 1.0)

        if mesh_data is None:
            try:
                size_scale = float(overlay.get("size_scale", 0.025))
            except Exception:
                size_scale = 0.025
            try:
                min_size = float(overlay.get("min_size", 2.0))
            except Exception:
                min_size = 2.0
            size = max(self._radius * size_scale, min_size)
            colors = np.tile(base_color, (points.shape[0], 1))
            geom = Geometry(
                kind="points",
                positions=points,
                colors=colors,
                meta={"size": size, "glyph": "sphere"},
            )
            return [
                SceneObject(
                    id=f"overlay_surface_points:{key}",
                    geometry=geom,
                    render_mode="transparent",
                )
            ]

        verts, faces, norms = mesh_data
        colors = np.tile(base_color, (verts.shape[0], 1))
        geom = Geometry(
            kind="mesh",
            positions=verts,
            indices=faces,
            normals=norms,
            colors=colors,
        )
        return [
            SceneObject(
                id=f"overlay_surface:{key}",
                geometry=geom,
                render_mode="transparent",
            )
        ]
    def _scene_dash_length(self) -> float:
        """``dash_length`` in scene units.

        The setting is in Angstrom and the scene is the molecule scaled about
        its centre, so the dash has to be scaled with it or a large structure
        gets a solid line and a small one gets dust.
        """
        cfg = _DISPLAY_CONFIG.get("dash", {}) or {}
        return float(cfg.get("length", 0.15)) * float(
            getattr(self, "_scale_factor", 1.0) or 1.0
        )
    def _scene_dash_gap(self) -> float:
        """``dash_gap`` in scene units; see :meth:`_scene_dash_length`."""
        cfg = _DISPLAY_CONFIG.get("dash", {}) or {}
        return float(cfg.get("gap", 0.45)) * float(
            getattr(self, "_scale_factor", 1.0) or 1.0
        )
    def _dash_width(self) -> float:
        """``dash_width`` in pixels.

        Unlike the dash *length*, this is not scaled: a line width is a screen
        property, not a molecular one.
        """
        cfg = _DISPLAY_CONFIG.get("dash", {}) or {}
        return float(cfg.get("width", 2.5))
    def _update_measurements(self) -> list[SceneObject]:
        measurements = getattr(self, "_measurements", None)
        if not measurements:
            return []

        scene_objects = []
        for mid, mdata in measurements.items():
            kind = mdata.get("kind", "distance")
            if not bool(mdata.get("visible", True)):
                # Switched off from its row in the object list. Off, not gone:
                # a measurement is an object, and turning one off is how PyMOL
                # takes it out of the picture without losing it.
                continue
            coords = np.asarray(mdata.get("positions", []), dtype=float)
            if coords.size == 0:
                continue

            if mdata.get("transform_to_scene", True):
                coords = self._transform_world_coords_to_scene(coords)

            color = np.asarray(mdata.get("color", [1.0, 1.0, 1.0, 1.0]), dtype=float)
            label = str(mdata.get("label", ""))

            if kind == "contacts" and coords.shape[0] >= 2:
                # A bump check: solid segments, one colour *per segment*, from
                # green where the contact is comfortable to red where the two
                # atoms are inside each other. Not dashed -- PyMOL's
                # `sculpt_vdw_vis` draws a solid line (mode 2) or a cylinder
                # (mode 1), and a dashed one would read as a measurement.
                pairs = coords[: (coords.shape[0] // 2) * 2]
                per_vertex = mdata.get("colors")
                if per_vertex is None:
                    colours = np.tile(color, (pairs.shape[0], 1))
                else:
                    colours = np.asarray(per_vertex, dtype=float)[: pairs.shape[0]]
                line_geom = Geometry(
                    kind="line", positions=pairs, colors=colours,
                    meta={"width": float(mdata.get("width", 2.0))},
                )
                scene_objects.append(SceneObject(
                    id=f"meas_line_{mid}", geometry=line_geom, render_mode="overlay"
                ))
                continue

            if kind in ("distance", "dashes") and coords.shape[0] >= 2:
                 # PyMOL draws a measurement dashed, and a polar-contact object
                 # holds many segments at once, so both go through the same
                 # path: an even number of points read as consecutive pairs.
                 pairs = coords[: (coords.shape[0] // 2) * 2].reshape(-1, 2, 3)
                 dashes = _dash_segments(pairs, self._scene_dash_length(),
                                         self._scene_dash_gap())
                 if dashes.size:
                     # A measurement may say how thick it is drawn. The global
                     # dash width is the default and stays the default; what
                     # this adds is the ability to make *one* line stand out --
                     # the distances of the labelling position being looked at
                     # are the case it exists for, and a colour alone does not
                     # carry across a scene with a hundred lines in it.
                     line_geom = Geometry(kind="line", positions=dashes,
                                          colors=np.tile(color, (dashes.shape[0], 1)),
                                          meta={"width": float(
                                              mdata.get("width", self._dash_width())
                                          )})
                     scene_objects.append(SceneObject(id=f"meas_line_{mid}", geometry=line_geom, render_mode="overlay"))

                 # One label per segment, at its midpoint. `label=0` on the
                 # command leaves the list empty, which is how PyMOL's presets
                 # draw a hundred contacts without a hundred numbers over them.
                 labels = mdata.get("labels")
                 if labels is None:
                     labels = [label] if label else []
                 # A number with no dashes under it is a number floating over
                 # the molecule attached to nothing, which is indistinguishable
                 # from a label that has come adrift. `_dash_segments` returns
                 # nothing for a zero-length segment, so the two atoms have to
                 # be distinguishable before their distance is written down.
                 if not dashes.size:
                     labels = []
                 if labels:
                     mids = pairs.mean(axis=1)[: len(labels)]
                     label_geom = Geometry(
                         kind="text", positions=mids,
                         colors=np.tile(color, (mids.shape[0], 1)),
                         meta={"labels": [str(t) for t in labels[: mids.shape[0]]], "spread": True},
                     )
                     scene_objects.append(SceneObject(id=f"meas_text_{mid}", geometry=label_geom, render_mode="overlay"))

            elif kind == "angle" and coords.shape[0] >= 3:
                 # Lines 0-1, 1-2
                 line_coords = np.array([coords[0], coords[1], coords[1], coords[2]])
                 line_geom = Geometry(kind="line", positions=line_coords, colors=np.tile(color, (4, 1)))
                 scene_objects.append(SceneObject(id=f"meas_line_{mid}", geometry=line_geom, render_mode="overlay"))

                 # Label at center point (1)
                 label_geom = Geometry(kind="text", positions=coords[1].reshape(1, 3), colors=color.reshape(1, 4), meta={"labels": [label], "spread": True})
                 scene_objects.append(SceneObject(id=f"meas_text_{mid}", geometry=label_geom, render_mode="overlay"))

            elif kind == "dihedral" and coords.shape[0] >= 4:
                 # Lines 0-1, 1-2, 2-3
                 line_coords = np.array([coords[0], coords[1], coords[1], coords[2], coords[2], coords[3]])
                 line_geom = Geometry(kind="line", positions=line_coords, colors=np.tile(color, (6, 1)))
                 scene_objects.append(SceneObject(id=f"meas_line_{mid}", geometry=line_geom, render_mode="overlay"))

                 # Label at midpoint of central bond (1-2)
                 midpoint = np.mean(coords[1:3], axis=0)
                 label_geom = Geometry(kind="text", positions=midpoint.reshape(1, 3), colors=color.reshape(1, 4), meta={"labels": [label], "spread": True})
                 scene_objects.append(SceneObject(id=f"meas_text_{mid}", geometry=label_geom, render_mode="overlay"))

        return scene_objects
    def _selection_atom_positions(self, coords: np.ndarray) -> np.ndarray | None:
        """Where the selection indicators go: every atom of every selected residue.

        PyMOL marks **atoms** (``ObjectMoleculeRenderSele`` walks the object's
        atom table), not one point per residue. The difference is what makes a
        selection read as a region of the molecule rather than a sprinkle of
        dots along the backbone -- a selected residue is a dozen markers
        clustered on it, which is visible against a cartoon at a glance.

        Falls back to the per-residue positions when the object carries no atom
        table (a bead model, a trajectory read as coordinates only).
        """
        # Atoms a wizard has picked but not yet used are marked like a
        # selection, on top of whatever is selected: the click has to be
        # acknowledged somewhere, and a measurement's first pick otherwise
        # draws nothing at all until the second one completes it.
        marked = self._selected_marker_positions(coords)
        pending = self._pick_marker_positions()
        if pending is None:
            return marked
        if marked is None or not len(marked):
            return pending
        return np.vstack([marked, pending])
    def _pick_marker_positions(self) -> np.ndarray | None:
        """Positions of atoms a wizard has picked but not yet consumed."""
        rows = getattr(self, "_pick_markers", None)
        atom_xyz = getattr(self, "_all_atom_coords", None)
        if not rows or atom_xyz is None:
            return None
        try:
            atom_xyz = np.asarray(atom_xyz, dtype=float)
            idx = np.asarray(rows, dtype=int)
            idx = idx[(idx >= 0) & (idx < len(atom_xyz))]
            return atom_xyz[idx] if idx.size else None
        except Exception:
            return None
    def _selected_marker_positions(self, coords: np.ndarray) -> np.ndarray | None:
        """Where the *selection's* markers go; see the caller for the picks."""
        # At the `Atoms` level the marks are the picked atoms themselves, which
        # is the whole visible difference between that level and `Residues`:
        # marking the residue would make the two look identical and the level
        # pointless.
        chosen_atoms = getattr(self, "_selected_atoms", None)
        if chosen_atoms and getattr(self, "selection_mode", "") == "Atoms":
            atom_xyz = getattr(self, "_all_atom_coords", None)
            if atom_xyz is not None:
                try:
                    rows = np.asarray(chosen_atoms, dtype=int)
                    atom_xyz = np.asarray(atom_xyz, dtype=float)
                    rows = rows[(rows >= 0) & (rows < len(atom_xyz))]
                    if rows.size:
                        return atom_xyz[rows]
                except Exception:
                    pass

        sel = getattr(self, "_selected_residues", None)
        if not sel or coords is None or not len(coords):
            return None
        try:
            idx_sel = np.asarray(list(sel), dtype=int)
        except Exception:
            return None
        n = len(coords)
        idx_sel = idx_sel[(idx_sel >= 0) & (idx_sel < n)]
        if not idx_sel.size:
            return None

        atom_xyz = getattr(self, "_all_atom_coords", None)
        if atom_xyz is not None:
            # By residue *index*, not residue id: ids repeat across chains, so
            # matching on them marked every chain's copy of the residue -- 104
            # atoms instead of 13 on an eight-chain structure.
            per_atom = self._atom_residue_indices()
            try:
                if per_atom is not None:
                    mask = np.isin(per_atom, idx_sel)
                    if mask.any():
                        return np.asarray(atom_xyz, dtype=float)[mask]
            except Exception:
                pass
        try:
            return np.asarray(coords, dtype=float)[idx_sel]
        except Exception:
            return None
    def _selection_marker_width(self) -> float:
        """Indicator size in pixels, by PyMOL's rule.

        The rule itself lives in :mod:`chimol.render.markers`, where a browser
        can reach it; this reads the camera it needs out of the widget.

        PyMOL recomputes it every frame and chimol computes it when the
        selection changes; between the two, the clamp band is three to ten
        pixels, so the drift a zoom introduces is at most that.
        """
        from ...render.markers import marker_width, screen_vertex_scale

        renderer = self.renderer
        try:
            v_scale = screen_vertex_scale(
                float(renderer._fov),
                float(renderer._distance),
                max(int(renderer.scene_height()), 1),
            )
        except Exception:
            v_scale = 0.0
        return marker_width(v_scale, _DISPLAY_CONFIG.get("selection", {}) or {})
    def _update_selection_highlight(self, coords: np.ndarray) -> list[SceneObject] | None:
        """Mark the selected atoms, the way PyMOL marks a selection.

        PyMOL's indicator (``ExecutiveSetupIndicatorPassMultipassImmediate``) is
        three concentric filled squares at each selected atom: pink
        ``(1.0, 0.2, 0.6)`` at the full width, black at about half of it, and
        white in the middle. It is loud on purpose -- a selection you have to
        hunt for is one you act on by mistake.

        What stood here was a thin green ring at each *residue*, argued for as
        Chimera's outline. It is the better idea and it was not what it drew:
        the middle of a ring is only covered when the marker is depth-tested
        against the geometry it hugs, this one is an overlay, and at one point
        per residue there was nothing to hug. Reported as "the rect select does
        not show the selection", which is what a scatter of thin rings over a
        cartoon looks like. A real silhouette needs the selected geometry's
        depth rendered to a texture and the existing outline shader
        (``wgsl/silhouette.wgsl``) run over it; until that second depth
        target exists, PyMOL's marker is the honest option.

        The geometry itself is built by :mod:`chimol.render.markers`; what is
        left here is finding the selected atoms.
        """
        from ...render.markers import selection_markers

        centers = self._selection_atom_positions(coords)
        if centers is None or not len(centers):
            return None

        try:
            sel_cfg = _DISPLAY_CONFIG.get("selection", {})
        except Exception:
            sel_cfg = {}
        return selection_markers(
            centers,
            self._selection_marker_width(),
            sel_cfg.get("color"),
        ) or None
    def update_view(self, fit_camera: bool = False, *, visibility_only: bool = False) -> None:
        """Rebuild the scene, leaving the camera where the user put it.

        A rebuild is what colouring, a representation change, a label, a bond
        edit and **every** ``set`` all trigger. While this defaulted to ``True``
        each of those refitted the camera to the whole molecule, so framing a
        binding site and then adjusting a stick radius threw the framing away --
        measured at 12 of 12 ordinary commands, `zoom resi 20-26` at distance
        357 and the next command back at 1730. PyMOL moves the camera only for a
        camera command or a load, and so does this now.

        The three load paths (:meth:`set_structure`, :meth:`set_coordinates`,
        :meth:`add_volume`) pass ``True`` explicitly, which is the whole of
        PyMOL's ``auto_zoom``.

        **Why this could not be flipped before.** The attempt is recorded as
        reverted because `ray` then traced an empty image for every
        representation -- the load-time fit looked as though it had nothing to
        measure. It measured fine; the *aspect* was wrong. A window that is
        never shown has no viewport, and `_aspect` read 1/30 off the one-pixel
        column that left, putting the camera thirty times too far away. Refitting
        on every rebuild hid that, because the last rebuild landed after the
        widget had a size. With :meth:`CameraState._aspect` fixed there is
        nothing left to hide.

        Parameters
        ----------
        fit_camera : bool, optional
            Refit the camera distance to the scene radius afterwards. Only a
            load path or a camera command should ask for this.
        visibility_only : bool, optional
            Only an object's ``visible`` flag changed -- :meth:`set_object_visible`
            is the one caller. Every representation, colour, edit and `set`
            path still asks for the unconditional rebuild (the default), and
            that is what makes this safe: a *general* rebuild bumps
            :attr:`_scene_build_generation` and always rebuilds every visible
            entry for real, so nothing this flag skips can go stale. Skipping
            here means: for an entry whose cached scene was built at the
            *current* generation, hand that list back instead of re-deriving
            it -- the marching-cubes surface, the cartoon spline, the impostor
            buffers, all of it, unchanged by a boolean. An entry with no
            current-generation cache (never built, or a general rebuild
            happened since -- including one that skipped it *because* it was
            disabled) is built for real, same as always; the flag only ever
            skips work it can prove is still correct.
        """
        if self.renderer is None:
            return
        if getattr(self, "_update_depth", 0) > 0:
            # Inside `suspend_updates`: the caller will ask once at the end.
            self._fit_when_resumed = fit_camera or getattr(self, "_fit_when_resumed", False)
            return

        if not visibility_only:
            # The one and only place this counter moves. Every entry rebuilt
            # below is stamped with the new value, so "built at the current
            # generation" means, transitively, "built by the most recent
            # general rebuild" -- which is the only kind of rebuild that can
            # happen for a reason other than this object's own visibility.
            self._scene_build_generation += 1
        generation = self._scene_build_generation

        self._occlusion_vertices_this_build = 0
        visible_entries = [
            entry
            for entry in self.objects.values()
            if entry.visible
            and (
                (
                    entry.state.coords is not None
                    and getattr(entry.state.coords, "size", 0) > 0
                )
                # A voxel map has no coordinates at all. Testing only for those
                # would drop it from the scene without a word.
                or getattr(entry.state, "volume", None) is not None
                # Nor does an accessible volume: it is a point cloud plus a
                # density grid on an object of its own, drawn by
                # `_update_av_objects` on the same coords-less path a map
                # takes. Left out here, a dye attached to the *active*
                # structure still never rendered -- the composition loop
                # never reached the AV object, and the viewport showed the
                # molecule with nothing on it.
                or getattr(entry.state, "av", None) is not None
                # Nor an annotation set: landmarks, IMOD
                # contours, ROI boxes -- world-space geometry on a
                # coords-less object of its own.
                or getattr(entry.state, "annotations", None)
            )
        ]

        if not visible_entries:
            self._clear_items()
            # A container is not an object, so it does not make `visible_entries`
            # -- but it still needs a scene, because the scene is what carries
            # the **anchor** every coordinate is drawn relative to. Without one
            # a container 6x10^5 A from the origin is drawn against (0, 0, 0),
            # which is the float32 jitter PRD-103 Phase A exists to prevent.
            self._scene = self._container_only_scene()
            return

        self._clear_items()

        scene_objects: list[SceneObject] = []
        centers: list[np.ndarray] = []
        radii: list[float] = []

        # What every builder reads besides the object itself: the display
        # settings (stick radius, cartoon quality, occlusion), the scene scale,
        # and the selection highlight. A change to any of those invalidates
        # every object, which is what the whole-scene generation used to do for
        # *all* changes.
        from ..model.object_state import build_fingerprint  # noqa: PLC0415
        from ..settings.registry import settings_revision  # noqa: PLC0415

        # What every object's geometry depends on and no object owns. It must
        # contain nothing per-object: read outside an activation, a per-object
        # field answers for whichever object happens to be active, so the key
        # changes when the *active object* changes and every object rebuilds.
        shared = (
            settings_revision(),
            round(float(getattr(self, "_scale_factor", 1.0) or 1.0), 9),
        )

        for entry in visible_entries:
            with self.activate_object(entry.object_id):
                fingerprint = (shared, build_fingerprint(entry))
                if (
                    entry.built_scene_objects is not None
                    and getattr(entry, "built_fingerprint", None) == fingerprint
                ):
                    # The generation counter is not consulted any more: it said
                    # "a general rebuild happened", which is true of every
                    # rebuild and therefore never let anything be reused. What
                    # matters is whether *this object's* inputs moved.
                    # Nothing this object is built from has changed. Colouring
                    # one object of thirty-five must cost one object, not
                    # thirty-five: the geometry here is a cartoon extrusion and
                    # an occlusion neighbour search, ~110 ms apiece.
                    objects = entry.built_scene_objects
                else:
                    objects = self._build_scene_for_current_object(object_prefix=entry.object_id)
                    entry.built_scene_objects = objects
                    # Taken **after** the build, not before: building writes
                    # derived state of its own (the per-residue colours, the
                    # absent-row mask), and a key taken beforehand therefore
                    # never matched again -- a cache that misses every time.
                    # Compare before, store after, and a derived field costs
                    # nothing and needs no list of exceptions.
                    entry.built_fingerprint = (shared, build_fingerprint(entry))
                entry.built_generation = generation
                if objects:
                    scene_objects.extend(_with_object_look(objects, entry))
                center = (
                    np.asarray(self._center, dtype=float)
                    if isinstance(self._center, np.ndarray)
                    else np.zeros(3, dtype=float)
                )
                centers.append(center)
                try:
                    object_radius = float(self._radius)
                    instances = getattr(entry.state, "instances", None)
                    if instances is not None:
                        object_radius = instances.bounds_radius(object_radius)
                    radii.append(object_radius)
                except Exception:
                    radii.append(1.0)

        if not radii:
            self._scene = None
            return

        scene_objects += self._update_pseudobonds()

        radius = max(radii)
        try:
            centers_arr = np.vstack(centers)
            center = centers_arr.mean(axis=0)
        except Exception:
            center = np.zeros(3, dtype=float)

        if fit_camera:
            self._fit_camera_to_radius(radius)

        self._scene = Scene(objects=scene_objects, center=center, radius=radius)
        try:
            self.renderer.set_scene(self._scene)
        except Exception:
            # A scene that fails to upload must not vanish silently: "the
            # sticks stopped drawing" with an empty viewport and a clean log
            # is a pack-shape bug wearing a rendering bug's clothes.
            logger.warning("chimol: scene upload failed", exc_info=True)
        if self.__dict__.get("_map_volume_views") is not None:
            # In-memory maps on the raymarch ride the volume
            # push the containers use; a map's visibility, style or levels
            # changed with this build.
            self._push_volumes(self._visible_volume_views())
    def _update_pseudobonds(self) -> list[SceneObject]:
        """Every visible pseudobond group, measured on the current frame.

        Built per scene, not per object: a group joins atoms of other objects,
        so the per-object cache (keyed on the group's own state) could not see
        a trajectory frame of the structures it joins. It is cheap -- one
        gather and a few array operations per group. A bond is drawn while
        both of its atoms' objects are visible.
        """
        from ...geometry.pseudobonds import pseudobond_geometry  # noqa: PLC0415

        out: list[SceneObject] = []
        scale = float(getattr(self, "_scale_factor", 1.0) or 1.0)
        for entry in list(self.objects.values()):
            group = getattr(entry.state, "pseudobonds", None)
            if not group or not entry.visible:
                continue
            bonds = list(group.get("bonds") or [])
            if not bonds:
                continue
            starts, ok_a = self._pseudobond_ends([b[0] for b in bonds], [b[1] for b in bonds])
            ends, ok_b = self._pseudobond_ends([b[2] for b in bonds], [b[3] for b in bonds])
            idx = np.flatnonzero(ok_a & ok_b)
            if not idx.size:
                continue
            colours = np.asarray(group.get("colors"), dtype=float).reshape(-1, 4)[idx]
            radii = np.asarray(group.get("radii"), dtype=float).reshape(-1)[idx]
            built = pseudobond_geometry(
                starts[idx], ends[idx], colours=colours, radii=radii,
                scale=scale, dashes=int(group.get("dashes", 9)),
                labels=bool(group.get("labels", True)), color_mode=group.get("color_mode"))
            group["lengths"] = built["lengths"]
            oid = entry.object_id
            out.append(SceneObject(
                id=f"{oid}:pseudobonds",
                geometry=Geometry(kind="cylinders", positions=built["positions"],
                                  colors=built["colors"], radii=built["radii"],
                                  meta={"cap_style": "round"}),
                render_mode="opaque"))
            if built["labels"]:
                out.append(SceneObject(
                    id=f"{oid}:pseudobond_labels",
                    geometry=Geometry(kind="text", positions=built["label_positions"],
                                      colors=built["label_colors"],
                                      meta={"labels": built["labels"], "spread": True}),
                    render_mode="overlay"))
        return out

    def _pseudobond_ends(self, object_ids, rows) -> tuple[np.ndarray, np.ndarray]:
        """Atoms ``rows`` of ``object_ids`` in scene coordinates, on the
        current frame, one gather per object: ``(xyz (n, 3), found (n,))``.
        An atom is not found when its object is gone, hidden, or shorter."""
        ids = np.asarray([str(o) for o in object_ids])
        rows = np.asarray(rows, dtype=np.intp)
        xyz = np.zeros((rows.shape[0], 3))
        found = np.zeros(rows.shape[0], dtype=bool)
        for oid in np.unique(ids):
            entry = self.objects.get(str(oid))
            if entry is None or not entry.visible:
                continue
            coords = getattr(entry.state, "all_atom_coords", None)
            if coords is None:
                continue
            coords = np.asarray(coords, dtype=float)
            if coords.ndim != 2:
                continue
            mine = np.flatnonzero((ids == oid) & (rows >= 0) & (rows < coords.shape[0]))
            xyz[mine] = coords[rows[mine]]
            found[mine] = True
        return xyz, found

    def _update_registered_reps(self, state, coords, object_prefix) -> list[SceneObject]:
        """Build every visible registered representation of the active object."""
        out: list[SceneObject] = []
        # The registry also holds the scene builder's own representations, for
        # the mapping the commands and the session read; those are drawn by
        # this method's neighbours. Everything else -- including the bond
        # family, which moved to the ``representations`` plugin -- builds here.
        specs = REPRESENTATIONS.built()
        if not specs:
            return out
        oid = self._active_object_id or ""
        for spec in specs:
            rep = rep_view(state, spec)
            if not rep.visible:
                continue
            ctx = BuildContext(
                viewer=self, state=state, object_id=oid, coords=coords,
                atoms=self._atoms, all_atom_coords=self._all_atom_coords,
                residue_colors=self._colors_per_ca, rep=rep,
                config=_DISPLAY_CONFIG, prefix=object_prefix,
            )
            try:
                built = spec.build(ctx) or []
            except Exception:  # noqa: BLE001 - one broken representation is not the scene
                logger.warning("chimol: representation %r failed to build", spec.name, exc_info=True)
                continue
            for obj in built:
                if not str(obj.id).startswith(f"{spec.name}:"):
                    obj.id = f"{spec.name}:{obj.id}"
            out.extend(built)
        return out
    def _container_only_scene(self):
        """An empty scene carrying an open container's centre and radius.

        ``None`` when no container is open, which is what "nothing to draw"
        has always meant here.
        """
        view = getattr(self, "container", None)
        if view is None:
            return None
        try:
            return Scene(objects=[], center=np.asarray(view.center, dtype=float),
                         radius=float(view.radius))
        except Exception:  # noqa: BLE001 - a half-open container is not a frame
            logger.debug("container: could not describe the scene", exc_info=True)
            return None

    def _build_scene_for_current_object(self, object_prefix: str | None = None) -> list[SceneObject]:
        volume_objects = self._update_volume(object_prefix)
        if self._coords is None or self._coords.size == 0:
            # A map on its own is a complete object; it does not need atoms.
            # Its ids still have to be qualified -- the prefix loop below is not
            # reached on this path, and two maps would both be "volume_0".
            if object_prefix:
                for obj in volume_objects:
                    obj.id = f"{object_prefix}:{obj.id}"
            return (volume_objects + self._update_av_objects(object_prefix)
                    + self._update_annotations(object_prefix))

        state = self._get_active_state()
        coords = np.asarray(self._coords, dtype=float)
        if coords.ndim == 3:
            idx = self._select_state_frame(state, getattr(state, "active_frame", 0))
            coords = np.asarray(state.coords, dtype=float)
            state.active_frame = idx
        if coords.ndim != 2 or coords.shape[1] != 3:
            return []
        coords = coords.copy()
        n_points = coords.shape[0]

        cartoon_cfg = self._cartoon_config(_DISPLAY_CONFIG.get("cartoon", {}))
        balls_cfg = _DISPLAY_CONFIG.get("balls", {})
        surface_cfg = _DISPLAY_CONFIG.get("surface", {})

        self._recompute_colors_per_ca(n_points)

        scene_objects: list[SceneObject] = []
        scene_objects += self._update_cartoon(coords, n_points, cartoon_cfg, self._colors_per_ca)
        scene_objects += self._update_trace(coords, self._colors_per_ca)
        scene_objects += self._update_atoms(coords, n_points, balls_cfg, self._colors_per_ca) or []
        if self._show_atom_gaussians:
            feature_cfg = _DISPLAY_CONFIG.get("atom_features", {})
            gaussian_cfg = feature_cfg.get("gaussian_covariances", {})
            if not isinstance(gaussian_cfg, dict):
                gaussian_cfg = {}
            scene_objects += self._update_atom_gaussians(gaussian_cfg) or []
        scene_objects += self._update_labels()
        scene_objects += self._update_surface(coords, surface_cfg, self._colors_per_ca, state=state) or []

        metaball_cfg = self._metaball_config(_DISPLAY_CONFIG.get("metaball", {}))
        scene_objects += self._update_metaballs(coords, metaball_cfg, self._colors_per_ca) or []

        scene_objects += self._update_dots(coords, self._colors_per_ca) or []
        scene_objects += self._update_custom_overlays(surface_cfg) or []
        scene_objects += self._update_measurements() or []
        scene_objects += self._update_av_objects(object_prefix) or []
        scene_objects += self._update_restraints(self._get_active_state()) or []
        scene_objects += self._update_cell(self._get_active_state()) or []
        scene_objects += self._update_selection_highlight(coords) or []
        scene_objects += self._update_registered_reps(state, coords, object_prefix)
        scene_objects += volume_objects

        # Instancing: every mesh this object produced is drawn once per
        # transform (see core/model/instances.py). Attached here, after the builders,
        # so no builder has to know.
        instances = getattr(state, "instances", None)
        if instances is not None:
            block = instances.block()
            for obj in scene_objects:
                if obj.geometry.kind != "text":
                    obj.geometry.instances = block

        if object_prefix:
            for obj in scene_objects:
                obj.id = f"{object_prefix}:{obj.id}"

        # Annotations ride a coords-bearing object too (a landmark on a
        # molecule), on the same world-space terms.
        return scene_objects + self._update_annotations(object_prefix)

    def _update_annotations(self, object_prefix: str | None = None) -> list:
        """Build the active object's world-space annotations (WP6).

        One :class:`SceneObject` per annotation record: ``point`` sets draw
        as unlit sphere impostors (a marker must not shade away), ``line``
        records as polylines through the existing line pipeline, ``mesh``
        records as meshes. Positions are **world** coordinates and pass
        through the same transform overlays use, so an annotation placed
        against a tomogram lands on the tomogram whatever the scene anchor
        is.
        """
        state = self._get_active_state() if self.objects else None
        records = list(getattr(state, "annotations", None) or []) \
            if state is not None else []
        if not records:
            return []
        objects: list = []
        for index, record in enumerate(records):
            try:
                positions = np.asarray(record["positions"], dtype=float)
                if positions.ndim != 2 or positions.shape[1] != 3 \
                        or not len(positions):
                    continue
                kind = str(record.get("kind", "point"))
                colour = record.get("color", (1.0, 0.8, 0.2, 1.0))
                rgba = np.tile(np.asarray(colour, dtype=float)[:4], 
                               (len(positions), 1))
                rgba[:, 3:4] = np.clip(rgba[:, 3:4], 0.0, 1.0)
                scene_positions = self._transform_world_coords_to_scene(
                    positions)
                label = str(record.get("name") or f"annotation_{index}")
                if kind == "line":
                    segments = np.asarray(
                        record.get("indices"), dtype=np.intp) \
                        if record.get("indices") is not None else None
                    if segments is None:
                        # A polyline: pairs of neighbours.
                        if len(positions) < 2:
                            continue
                        segments = np.stack(
                            [np.arange(len(positions) - 1),
                             np.arange(1, len(positions))], axis=1).ravel()
                    objects.append(SceneObject(
                        id=f"annotation_{index}",
                        geometry=Geometry(
                            kind="line", positions=scene_positions,
                            indices=np.ascontiguousarray(
                                segments.astype(np.intp)),
                            colors=rgba,
                            meta={"mode": "lines",
                                  "width": float(record.get("width", 1.5)),
                                  "unlit": True},
                        )))
                elif kind == "mesh":
                    faces = record.get("indices")
                    if faces is None:
                        continue
                    objects.append(SceneObject(
                        id=f"annotation_{index}",
                        geometry=Geometry(
                            kind="mesh", positions=scene_positions,
                            indices=np.ascontiguousarray(
                                np.asarray(faces, dtype=np.intp)),
                            colors=rgba,
                        )))
                else:                                   # a point set
                    radius = record.get("radii", 2.5)
                    radii = (np.broadcast_to(
                        np.asarray(radius, dtype=float), (len(positions),))
                        if np.ndim(radius) == 0 else
                        np.asarray(radius, dtype=float))
                    objects.append(SceneObject(
                        id=f"annotation_{index}",
                        geometry=Geometry(
                            kind="points", positions=scene_positions,
                            colors=rgba, radii=radii,
                            meta={"world_radius": True, "unlit": True},
                        )))
            except Exception:  # noqa: BLE001 - one bad record, not a frame
                logger.debug("annotation %d failed to build", index,
                             exc_info=True)
        if object_prefix:
            for obj in objects:
                obj.id = f"{object_prefix}:{obj.id}"
        return objects
