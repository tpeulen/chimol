"""Viewer: the overlays methods (a mixin; see viewer.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    Sequence,
    _DISPLAY_CONFIG,
    _apply_rigid_transform,
    _coerce_rotation_translation,
    _compute_center_radius,
    logger,
    np,
)
from ._surface import Base


class OverlaysMixin(Base):
    def get_residue_positions(self, indices, *, object_id: str | None = None) -> np.ndarray:
        with self.activate_object(object_id):
            coords = self._coords
            if coords is None:
                return np.zeros((0, 3), dtype=float)
            arr = np.asarray(coords, dtype=float)
            if arr.ndim != 2 or arr.shape[1] != 3:
                return np.zeros((0, 3), dtype=float)
            if indices is None:
                idx = np.arange(arr.shape[0], dtype=int)
            else:
                try:
                    idx = np.asarray(list(indices), dtype=int)
                except Exception:
                    idx = np.zeros(0, dtype=int)
            if idx.size:
                idx = idx[(idx >= 0) & (idx < arr.shape[0])]
            if idx.size == 0:
                return np.zeros((0, 3), dtype=float)
            return arr[idx].copy()
    @staticmethod
    def _transform_pivot(state) -> np.ndarray | None:
        """Return the atom-space point the render arrays rotate about.

        The renderer stores ``(xyz - raw_center) * scale``, so every render-space
        rotation happens about ``raw_center`` expressed in Angstrom.

        Parameters
        ----------
        state : object
            The per-object state whose ``raw_center`` is read.

        Returns
        -------
        numpy.ndarray or None
            The ``(3,)`` pivot, or ``None`` when the object carries no centering
            metadata (then the render arrays are the raw coordinates and the
            origin is the pivot).
        """
        raw_center = getattr(state, "raw_center", None)
        if raw_center is None:
            return None
        try:
            return np.asarray(raw_center, dtype=float).reshape(3)
        except Exception:
            return None
    def _adopt_scene_frame(
        self, points, center: np.ndarray, radius: float
    ) -> tuple[np.ndarray, float]:
        """Put a newly loaded object into the frame the scene already uses.

        Every object was being centred on **itself**: scene coordinates are
        ``(xyz - raw_center) * scale``, and each `set_structure` computed its
        own `raw_center`. Two structures loaded one after the other therefore
        both landed on the origin, interpenetrating -- which reads as *"fetch on
        top of another breaks the entire geometry"*, and is why a second
        structure appeared as torn cartoons through the first.

        PyMOL keeps every object in one world frame and aims the camera at all
        of them; this is that rule. The **first** object still defines the
        origin, so nothing changes for the single-object case. Later ones
        borrow it and land where their own coordinates actually put them,
        relative to what is already loaded.

        The radius is re-derived about the borrowed centre rather than kept:
        `update_view` frames the camera from the largest object radius, and a
        radius measured about a centre the object no longer uses would clip it.

        Parameters
        ----------
        points : array_like
            The object's raw coordinates, used to re-measure the radius.
        center, radius
            What the object computed for itself.

        Returns
        -------
        tuple
            The centre and radius to use.
        """
        shared = self._shared_raw_center()
        if shared is None:
            return center, radius
        try:
            arr = np.asarray(points, dtype=float).reshape(-1, 3)
            radius = float(np.linalg.norm(arr - shared, axis=1).max())
        except Exception:
            logger.debug("chimol: could not re-measure the radius", exc_info=True)
        return shared, radius
    def _shared_raw_center(self) -> np.ndarray | None:
        """The world origin the scene is already built around, or ``None``.

        Read from the *other* objects, because the one being loaded is already
        active and its own `raw_center` is either absent or stale.
        """
        active = self.get_active_object_id()
        for object_id, entry in self.objects.items():
            if object_id == active:
                continue
            centre = getattr(getattr(entry, "state", None), "raw_center", None)
            if centre is not None:
                return np.asarray(centre, dtype=float).reshape(3)
        # A streamed container has no in-memory coordinates and therefore no
        # object-state `raw_center`, but it still establishes the world frame.
        # A structure loaded on top of SMLM data must adopt that origin or its
        # own centring silently moves an otherwise registered model.
        container = getattr(self, "container", None)
        centre = getattr(container, "scene_origin", None)
        if centre is not None:
            return np.asarray(centre, dtype=float).reshape(3)
        return None
    def object_raw_center(self, object_id: str | None = None) -> np.ndarray | None:
        """Return the Angstrom point an object's scene coordinates are centred on.

        Callers that compute a transform in Angstrom (``align``, ``pair_fit``)
        need this to express it in the scene units
        :meth:`apply_transform_to_object` takes.

        Parameters
        ----------
        object_id : str, optional
            Object to query; the active one by default.

        Returns
        -------
        numpy.ndarray or None
            The ``(3,)`` centre, or ``None`` for an unknown object or one
            without centering metadata.
        """
        entry = self.objects.get(object_id or self._active_object_id)
        if entry is None:
            return None
        return self._transform_pivot(entry.state)
    def apply_transform_to_object(
        self,
        rotation: np.ndarray,
        translation: np.ndarray,
        *,
        object_id: str | None = None,
    ) -> None:
        """Move one object rigidly, in **scene** units.

        The atom array follows in Angstrom, about the same pivot, so the two
        copies keep describing one geometry. A caller holding an Angstrom-space
        transform converts it with :meth:`object_raw_center` first.

        Parameters
        ----------
        rotation : (3, 3) ndarray
            Rotation applied to the scene coordinates.
        translation : (3,) ndarray
            Translation in scene units, applied after the rotation.
        object_id : str, optional
            Object to move; the active one by default.
        """
        rot, trans = _coerce_rotation_translation(rotation, translation)
        target_id = object_id if object_id is not None else self._active_object_id

        # PyMOL's editor snapshots coordinates before it moves them, which is what
        # makes `undo` mean anything: the ring is filled by the operations, not by
        # the undo command.
        self.push_undo(object_id=target_id)

        with self.activate_object(object_id):
            state = self._get_active_state()
            state.coords = _apply_rigid_transform(state.coords, rot, trans)
            state.center = _apply_rigid_transform(state.center, rot, trans)
            state.all_atom_coords = _apply_rigid_transform(state.all_atom_coords, rot, trans)
            state.frames = _apply_rigid_transform(state.frames, rot, trans)

            # The atom array is in Angstrom while everything above is in scene
            # units, so the translation has to come back through the scale. The
            # rotation is scale-free. Leaving the atom array untransformed --
            # which is what happened before -- desynchronised the two, and
            # `align`, `get_area`, `alter_state` and the distance selections all
            # read the stale one.
            #
            # The scene arrays are `(xyz - raw_center) * scale`, so a scene
            # transform (R, t) rotates the molecule about its *own centre*: in
            # atom space it reads `x' = R (x - c) + c + t / s`. Rotating the atom
            # array about the PDB origin instead leaves the two arrays describing
            # geometries that differ by `(I - R) c` -- tens of Angstrom for any
            # structure deposited away from the origin.
            scale = float(getattr(self, "_scale_factor", 1.0) or 1.0)
            atom_trans = trans / scale if scale else trans
            pivot = self._transform_pivot(state)
            if pivot is not None:
                atom_trans = atom_trans + pivot - rot @ pivot
            state.atoms = _apply_rigid_transform(state.atoms, rot, atom_trans)

            if state.coords is not None:
                center, radius = _compute_center_radius(state.coords)
                state.center = center
                state.radius = float(radius)

            # Keep global mirrors in sync when transforming the active object.
            if target_id == self._active_object_id:
                self._coords = state.coords
                self._center = state.center
                self._radius = state.radius

        self.update_view()
    def add_point_overlay(
        self,
        key: str,
        coords: np.ndarray,
        color: np.ndarray | Sequence[float] = (0.0, 1.0, 0.5, 0.6),
        size_scale: float = 0.03,
        min_size: float = 2.5,
        alpha: float = 0.6,
        transform_to_scene: bool = True,
        max_points: int | None = None,
    ) -> None:
        """Add or replace a named point-cloud overlay in the 3D view.

        The overlay is rendered as transparent spheres on top of the structure.
        Suitable for displaying AV point clouds, dye density distributions, or
        any set of 3D positions.

        Parameters
        ----------
        key : str
            Unique identifier for this overlay. Calling again with the same key
            replaces the existing overlay.
        coords : (N, 3) ndarray
            3D coordinates of the overlay points.
        color : (4,) array-like or (N, 4) array-like
            RGBA colour in [0, 1]. Broadcast scalar or per-point.
        size_scale : float
            Point size relative to the scene radius.
        min_size : float
            Minimum point size in world units.
        alpha : float
            Global alpha multiplier applied on top of the per-point alpha.
        transform_to_scene : bool, optional
            Whether to convert raw molecular coordinates into Chimol scene
            coordinates.
        max_points : int, optional
            Cap on the number of rendered points. A dense accessible-volume cloud
            is thousands of *transparent* sphere sprites, and the cost is fragment
            overdraw — proportional to the point count — not the CPU build. When
            the cloud exceeds the cap it is uniformly random-subsampled; the alpha
            is left untouched so the cloud stays see-through (a thinned cloud reads
            as slightly lighter, not opaque). Raise the cap for more density.
            Defaults to the ``overlay.max_points`` config value.
        """
        if self._point_overlays is None:
            self._point_overlays = {}
        scene_scale = self._world_to_scene_scale()
        if transform_to_scene:
            coords = self._transform_world_coords_to_scene(coords)

        coords = np.asarray(coords, dtype=float)
        color_arr = np.asarray(color, dtype=float)
        per_point_color = (
            color_arr.ndim == 2
            and color_arr.shape[0] == coords.shape[0]
        )

        if max_points is None:
            overlay_cfg = _DISPLAY_CONFIG.get("overlay", {})
            try:
                max_points = int(overlay_cfg.get("max_points", 30000))
            except Exception:
                max_points = 30000

        n = coords.shape[0]
        if max_points and n > max_points and coords.ndim == 2:
            rng = np.random.default_rng(0)
            idx = np.sort(rng.choice(n, int(max_points), replace=False))
            coords = coords[idx]
            if per_point_color:
                color = color_arr[idx]

        self._point_overlays[key] = {
            "coords": coords,
            "color": color,
            "size_scale": size_scale,
            "min_size": min_size * scene_scale,
            "alpha": alpha,
        }
        self.update_view()
    def add_surface_overlay(
        self,
        key: str,
        coords: np.ndarray,
        color: np.ndarray | Sequence[float] = (0.0, 1.0, 0.0, 0.35),
        alpha: float = 0.35,
        grid_spacing: float = 1.0,
        padding: float = 1.5,
        smoothing_sigma: float = 0.75,
        dilation_iterations: int = 1,
        max_dim: int = 96,
        fallback_size_scale: float = 0.025,
        fallback_min_size: float = 2.0,
    ) -> None:
        """Add or replace a named point-cloud surface overlay.

        Parameters
        ----------
        key : str
            Unique identifier for this overlay. Calling again with the same key
            replaces the existing overlay.
        coords : (N, 3) ndarray
            3D point cloud used to build the surface.
        color : (4,) array-like
            RGBA surface colour in [0, 1].
        alpha : float, optional
            Global alpha multiplier applied to the surface colour.
        grid_spacing : float, optional
            Target voxel spacing for point-cloud meshing.
        padding : float, optional
            Empty border around the point cloud before meshing.
        smoothing_sigma : float, optional
            Gaussian smoothing sigma in voxel units.
        dilation_iterations : int, optional
            Number of binary dilation passes before smoothing.
        max_dim : int, optional
            Maximum mesh grid dimension.
        fallback_size_scale : float, optional
            Point size scale if a mesh cannot be generated.
        fallback_min_size : float, optional
            Minimum point size if a mesh cannot be generated.
        """
        if self._point_overlays is None:
            self._point_overlays = {}
        scene_scale = self._world_to_scene_scale()
        coords = self._transform_world_coords_to_scene(coords)
        self._point_overlays[key] = {
            "coords": coords,
            "color": color,
            "alpha": alpha,
            "overlay_kind": "surface",
            "grid_spacing": grid_spacing * scene_scale,
            "padding": padding * scene_scale,
            "smoothing_sigma": smoothing_sigma,
            "dilation_iterations": dilation_iterations,
            "max_dim": max_dim,
            "size_scale": fallback_size_scale,
            "min_size": fallback_min_size * scene_scale,
        }
        self.update_view()
    def _transform_world_coords_to_scene(self, coords: np.ndarray) -> np.ndarray:
        """Transform raw molecular coordinates into Chimol scene coordinates.

        Parameters
        ----------
        coords : numpy.ndarray
            Raw world coordinates in the same units as the loaded structure.

        Returns
        -------
        numpy.ndarray
            Centered and scaled scene coordinates.
        """
        arr = np.asarray(coords, dtype=float)
        raw_center = getattr(self, "_raw_center", None)
        if raw_center is None:
            return arr
        try:
            center = np.asarray(raw_center, dtype=float).reshape(3)
        except Exception:
            return arr
        return (arr - center) * float(self._scale_factor)
    def _world_to_scene_scale(self) -> float:
        """Return the coordinate scale used for raw-to-scene overlays.

        Returns
        -------
        float
            The active structure scale if raw centering metadata is available,
            otherwise ``1.0``.
        """
        if getattr(self, "_raw_center", None) is None:
            return 1.0
        return float(self._scale_factor)
    def update_point_overlay(
        self,
        key: str,
        coords: np.ndarray,
        **kwargs,
    ) -> None:
        """Update the coordinates (and optionally style) of an existing overlay.

        If no overlay with *key* exists, behaves identically to
        :meth:`add_point_overlay`.
        """
        if self._point_overlays is None:
            self._point_overlays = {}
        if key not in self._point_overlays:
            self.add_point_overlay(key, coords, **kwargs)
        else:
            self._point_overlays[key]["coords"] = coords
            for k, v in kwargs.items():
                self._point_overlays[key][k] = v
            self.update_view()
    def remove_point_overlay(self, key: str) -> bool:
        """Remove a named point-cloud overlay.

        Returns True if the overlay existed and was removed.
        """
        if self._point_overlays is not None and key in self._point_overlays:
            del self._point_overlays[key]
            self.update_view()
            return True
        return False
    def clear_point_overlays(self) -> None:
        """Remove all point-cloud overlays from the view."""
        self._point_overlays = {}
        self.update_view()
    def add_annotation(self, kind: str, positions, *, indices=None,
                       radii=None, color=None, width: float = 1.5,
                       name: str = "",
                       object_id: str | None = None) -> str:
        """Append one world-space annotation; returns its id.

        ``kind`` is ``"point"``, ``"line"`` or ``"mesh"``; ``positions`` are
        **world** coordinates (Å), rendered wherever the scene's anchor is.
        The annotations live as a coords-less object's ``state.annotations``
        list -- by default the shared ``"annotations"`` object, created on
        first use; ``object_id`` targets another one. Plugins own the
        features (landmarks, IMOD contours, ROI boxes); this is the one
        generic payload they all write through.
        """
        record = {
            "kind": str(kind),
            "positions": np.asarray(positions, dtype=float).reshape(-1, 3),
            "indices": (np.asarray(indices, dtype=np.intp)
                        if indices is not None else None),
            "radii": radii,
            "color": tuple(color) if color is not None else (1.0, 0.8, 0.2, 1.0),
            "width": float(width),
            "name": str(name or ""),
        }
        if object_id is None:
            entry = self._annotations_entry()
            if entry is None:
                entry = self.create_object(name="annotations")
                entry.placeholder = False
            object_id = entry.object_id
        entry = self.objects.get(object_id)
        if entry is None:
            raise KeyError(f"no object {object_id!r} to annotate")
        entry.state.annotations = list(
            getattr(entry.state, "annotations", None) or []) + [record]
        self.update_view()
        return f"{object_id}:{len(entry.state.annotations) - 1}"

    def _annotations_entry(self, object_id: str | None = None):
        """The entry holding annotations: the shared one by name, or by id."""
        if object_id is not None:
            return self.objects.get(object_id)
        entry = next(
            (e for e in self.objects.values()
             if getattr(e, "name", "") == "annotations"
             and getattr(e.state, "coords", None) is None),
            None)
        return entry

    def clear_annotations(self, object_id: str | None = None) -> int:
        """Drop every annotation on one object (the shared set by default)."""
        entry = self._annotations_entry(object_id)
        if entry is None:
            return 0
        count = len(getattr(entry.state, "annotations", None) or [])
        entry.state.annotations = []
        if count:
            self.update_view()
        return count

    def add_sphere(
        self,
        center: np.ndarray,
        radius: float = 1.5,
        color: Sequence[float] = (1.0, 0.8, 0.2, 0.9),
        label: str | None = None,
        key: str | None = None,
        transform_to_scene: bool = True,
    ) -> str:
        """Place a single sphere at *center* (e.g. an AV mean position or attachment point).

        Parameters
        ----------
        center : (3,) array-like
            Sphere centre in Å.
        radius : float
            Sphere radius in Å (default 1.5 — about a Cβ).
        color : (4,) array-like
            RGBA colour in [0, 1].
        label : str, optional
            Text label placed next to the sphere.
        key : str, optional
            Overlay key; auto-generated as ``'sphere_<n>'`` if not provided.
        transform_to_scene : bool, optional
            Whether to convert raw molecular coordinates into Chimol scene
            coordinates.

        Returns
        -------
        key : str
            The overlay key used, for subsequent removal.
        """
        if self._point_overlays is None:
            self._point_overlays = {}
        if key is None:
            n = len([k for k in self._point_overlays if k.startswith("sphere_")])
            key = f"sphere_{n}"

        coords = np.asarray(center, dtype=float).reshape(1, 3)
        scene_scale = self._world_to_scene_scale()
        if transform_to_scene:
            coords = self._transform_world_coords_to_scene(coords)
        self._point_overlays[key] = {
            "coords": coords,
            "color": color,
            "size_scale": 0.0,
            "min_size": 2 * radius * scene_scale,
            "alpha": color[3] if len(color) > 3 else 1.0,
            "glyph": "sphere",
        }
        if label is not None:
            self._point_overlays[key]["label"] = label
        self.update_view()
        return key
