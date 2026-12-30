"""Viewer: the volumes methods (a mixin; see viewer.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    _DEFAULT_MAP_COLOR,
    _SOLID_TRANSPARENCY_DEPTH,
    _SOLID_VOXEL_LIMIT_M,
    _VOLUME_PREVIEW_LIMIT_M,
    _VOLUME_QUALITY_PRESETS,
    Geometry,
    Scene,
    SceneObject,
    _default_volume_levels,
    _solid_transfer_points,
    _square_mesh_edges,
    _triangle_edges,
    geometry_dust,
    geometry_refine,
    logger,
    np,
)
from ._surface import Base
from .density import resolve_density


class VolumesMixin(Base):
    def add_volume(self, grid, *, name: str | None = None,
                   levels=None, object_id: str | None = None) -> str:
        """Put a voxel map into the scene as an object of its own.

        Parameters
        ----------
        grid : chimol.core.model.volume.VolumeGrid
            The map. It carries its own placement, so nothing here has to know
            whether it came from a file, from atoms, or from an array a plugin
            handed over.
        name : str, optional
            Object name; the grid's own name by default.
        levels : list of dict, optional
            Contours to draw. One derived from the data when omitted, because an
            accessible volume, a cryo-EM map and a photon-count stack share no
            scale and a fixed number would land off at least two of them.
        object_id : str, optional
            Reuse an existing object instead of creating one.
        style : str, optional
            ``surface`` (the default) or ``mesh`` -- how the cloud's contour is
            drawn. A network of clouds is drawn as mesh, because seventeen
            solid ones are a fog with a structure somewhere inside it.

        Returns
        -------
        str
            The object id.
        """
        display_name = name or getattr(grid, "name", "map")
        if object_id is None:
            entry = self.create_object(name=display_name)
            object_id = entry.object_id
        self.set_active_object(object_id)

        state = self._get_active_state()
        state.volume = grid
        # Materialise the opening contours rather than deriving them at draw
        # time. Leaving the list empty meant the map was *drawn* with levels the
        # object did not *have*, so the panel and every `get_volume_levels`
        # caller saw none -- two answers to one question.
        state.volume_levels = (
            list(levels) if levels else _default_volume_levels(grid)
        )

        # Scene coordinates are `(world - raw_center) * scale`, per object. A map
        # that centred on *itself* would therefore be drawn at the middle of the
        # scene whatever its true position -- which is how the first version of
        # this put a density that wraps a structure inside it as a small blob.
        # Adopt an existing object's frame so the two land together; only define
        # the frame when this map is the first thing in the scene.
        low, high = grid.extent()
        centre_world = (np.asarray(low, dtype=float) + np.asarray(high, dtype=float)) * 0.5
        shared_centre = None
        for other_id, other in self.objects.items():
            if other_id == object_id:
                continue
            other_centre = getattr(other.state, "raw_center", None)
            if other_centre is not None:
                shared_centre = np.asarray(other_centre, dtype=float).reshape(3)
                break
        state.raw_center = centre_world if shared_centre is None else shared_centre

        scale = float(getattr(self, "_scale_factor", 1.0) or 1.0)
        state.center = (centre_world - state.raw_center) * scale
        radius = float(np.linalg.norm(np.asarray(high, dtype=float) - centre_world))
        state.radius = max(radius * scale, 1e-3)

        self.update_view(fit_camera=True)
        return object_id
    def add_av(self, av, *, name: str | None = None,
               color=None, object_id: str | None = None,
               style: str = "surface") -> str:
        """Put an accessible volume into the scene as an object of its own.

        An AV (see :mod:`chimol.plugins.labelling.av`) is a point cloud plus a density
        grid and an attachment point, so it is drawn from its sampled points
        rather than from atom coordinates -- the scene builder's ``_update_av``
        path handles that. Like :meth:`add_volume`, the AV adopts an existing
        object's coordinate frame so a dye cloud drawn beside its structure
        lands where the structure is, not at the middle of the scene.

        Parameters
        ----------
        av : chimol.plugins.labelling.av.AccessibleVolume
            The accessible volume to show.
        name : str, optional
            Object name; the AV's ``position_name`` by default.
        color : tuple, optional
            RGBA surface colour. A default is chosen from the AV's position
            name so two AVs in one scene are distinguishable.
        object_id : str, optional
            Reuse an existing object instead of creating one.
        style : str, optional
            ``surface`` (the default) or ``mesh`` -- how the cloud's contour is
            drawn. A network of clouds is drawn as mesh, because seventeen
            solid ones are a fog with a structure somewhere inside it.

        Returns
        -------
        str
            The object id.
        """
        display_name = name or getattr(av, "position_name", "") or "av"
        # The AV must not end up the active object. A dye is added to the
        # structure being looked at, and that structure is what the user goes
        # on selecting from, labelling, orienting -- the camera commands with
        # no selection measure the active object, and `create_object` makes
        # its new object active, so without this `orient` after `add_dye`
        # reported "nothing to orient": it measured the dye cloud, which
        # carries no atoms. The AV is a byproduct of labelling, not the new
        # subject, so the previous active object is handed the role back.
        previous_active = self.get_active_object_id()
        if object_id is None:
            entry = self.create_object(name=display_name)
            object_id = entry.object_id
        else:
            entry = self.objects[object_id]
        if previous_active and previous_active != object_id:
            self.set_active_object(previous_active)

        state = entry.state
        state.av = av
        state.av_color = tuple(float(c) for c in color) if color else None

        # The AV **is** a density object: its dye cloud is handed to the same
        # volume machinery a map gets, so the Density panel contours it, the
        # level/alpha/quality controls apply to it, and `color` reaches it
        # through its contour levels like any object-menu colour. The
        # backends binarise the grid (measured: values {0, 1}), so the
        # default contour is the 0.5 envelope -- the surface representation
        # -- at the position's own colour.
        from ..model.volume import VolumeGrid  # noqa: PLC0415

        density = np.asarray(getattr(av, "density", None), dtype=np.float32)
        if density.ndim == 3 and density.size > 8:
            # An AV represents the accessible volume: any voxel with density > 0
            # is part of the accessible volume. Contouring a binary mask at 0.5
            # ensures the entire accessible volume envelope is visible by default.
            binary_density = (np.nan_to_num(density) > 0.0).astype(np.float32)
            grid = VolumeGrid.from_array(
                binary_density,
                origin=np.asarray(av.grid_origin, dtype=float),
                step=(float(av.grid_step),) * 3,
                name=display_name,
            )
            state.volume = grid
            levels = [
                {
                    "level": 0.5,
                    "color": tuple(state.av_color or (0.25, 0.65, 0.9, 0.35)),
                    # ``mesh`` for a cloud you have to see *through*: a dye
                    # volume is drawn around the structure it is attached to,
                    # and a solid contour hides exactly the thing it is there
                    # to be measured against. One or two clouds can afford to
                    # be solid; a labelling network of seventeen cannot, and
                    # the caller knows which it is making.
                    "style": str(style or "surface"),
                }
            ]
            state.volume_levels = levels

        # The frame first, because children adopt it: the dye cloud, the
        # mean-position bead, and any rotamers conformers must land where
        # the structure is, not where either of them happens to be centred on itself.
        shared_centre = None
        parent_object_id = None
        for other_id, other in self.objects.items():
            if other_id == object_id:
                continue
            other_state = getattr(other, "state", None)
            if other_state is None:
                continue
            # Prefer a real structure object (not another AV or marker)
            if getattr(other_state, "av", None) is not None or getattr(other_state, "mp_for_av", None) is not None or getattr(other_state, "rotamers_for_av", None) is not None:
                continue
            other_centre = getattr(other_state, "raw_center", None)
            if other_centre is not None:
                shared_centre = np.asarray(other_centre, dtype=float).reshape(3)
                parent_object_id = other_id
                break
        if shared_centre is None:
            for other_id, other in self.objects.items():
                if other_id == object_id:
                    continue
                other_centre = getattr(getattr(other, "state", None), "raw_center", None)
                if other_centre is not None:
                    shared_centre = np.asarray(other_centre, dtype=float).reshape(3)
                    parent_object_id = other_id
                    break

        # The density-weighted mean position, as an **object of its own** --
        # ``av_<position>_mp`` -- because that one point is what a FRET
        # distance attaches to, and as an object it can be selected,
        # measured to (``distance av_X_mp, av_Y_mp``) and coloured from the
        # object menu like everything else. One bead at the mean, sphere
        # representation, the position's own colour.
        mp_id = self._add_av_mean_object(
            display_name, av, color, av_object_id=object_id,
            shared_centre=shared_centre,
        )
        state.av_mean_object_id = mp_id

        # Rotamers conformer ensemble, as states/frames of an object of its own:
        # ``<position>_rotamers``, sticks representation.
        conformer_coords = getattr(av, "conformer_coords", None)
        if (
            conformer_coords is not None
            and getattr(conformer_coords, "ndim", 0) == 3
            and conformer_coords.shape[0] > 0
            and conformer_coords.shape[1] > 0
        ):
            rot_id = self._add_av_rotamers_object(
                display_name, av, color, av_object_id=object_id,
                shared_centre=shared_centre,
                parent_object_id=parent_object_id,
            )
            state.av_rotamers_object_id = rot_id

        if shared_centre is not None:
            state.raw_center = shared_centre
            scale = float(getattr(self, "_scale_factor", 1.0) or 1.0)
            centre = np.asarray(av.mean_position, dtype=float).reshape(3)
            state.center = (centre - shared_centre) * scale
            state.radius = max(float(np.linalg.norm(centre - shared_centre)) * scale, 1e-3)

        self.update_view(fit_camera=True)
        return object_id
    def _add_av_mean_object(self, display_name: str, av, color, av_object_id=None, shared_centre=None) -> str | None:
        """One bead at the AV's mean position: ``av_<position>_mp``, spheres.

        The mean position is the point a FRET distance attaches to, and it
        has to be addressable -- selectable, measurable, colourable -- which
        as a scene-only marker it never was. As a one-bead object it is
        ordinary: ``distance av_X_mp, av_Y_mp`` connects two of them, the
        object menu's colour entries reach it, and its row in the object
        list names it.
        """
        try:
            from ...io.atoms import make_bead_rows  # noqa: PLC0415
            from ...io.structure import StructurePayload  # noqa: PLC0415
        except Exception:
            return None
        mean = np.asarray(av.mean_position, dtype=float).reshape(1, 3)
        try:
            beads = make_bead_rows(mean)
            beads["radius"] = 2.5
        except Exception:
            beads = None
        payload = StructurePayload(coords=mean.copy(), atoms=beads)
        # `create_object` makes its new object active; the bead must not
        # steal the role (camera commands with no selection measure the
        # active object, and one bead has no orientation -- the same lesson
        # `add_av` already learned for the dye itself).
        previous_active = self.get_active_object_id()
        existing = [
            entry for entry in self.objects.values()
            if entry.name == f"av_{display_name}_mp"
        ]
        if existing:
            entry = existing[0]
        else:
            entry = self.create_object(name=f"av_{display_name}_mp")
        if previous_active and previous_active != entry.object_id:
            # A plain assignment, not `set_active_object`: the add is not
            # finished, and the rebuild it triggers here would be thrown away
            # by the one `add_av` does at the end.
            self._active_object_id = previous_active
        with self.activate_object(entry.object_id):
            self.apply_payload(payload, fit_camera=False)
            state = self._get_active_state()
            state.show_cartoon = False
            state.show_trace = False
            state.show_sticks = False
            state.show_lines = False
            state.show_atoms = True
            rgba = np.asarray(
                color if color is not None else (0.25, 0.65, 0.9, 0.9),
                dtype=float,
            ).reshape(-1)
            if rgba.shape[0] < 4:
                rgba = np.concatenate([rgba, [0.9]])[:4]
            state.colors_per_atom_override = rgba.reshape(1, 4).copy()
            # Back-link: a wizard pick on this bead resolves the dye cloud.
            state.mp_for_av = av_object_id
            # The structure's frame, not the bead's own: `apply_payload`
            # centres a single-point object on itself, which puts the bead at
            # the scene origin -- a dye marker floating in the corner of the
            # view, the axis/offset bug one level up. Same adoption the AV
            # itself performs.
            if shared_centre is not None:
                mean = np.asarray(
                    getattr(av, "mean_position", mean.reshape(3)), dtype=float
                ).reshape(3)
                scale = float(getattr(self, "_scale_factor", 1.0) or 1.0)
                state.raw_center = shared_centre
                state.center = (mean - shared_centre) * scale
                state.radius = max(
                    float(np.linalg.norm(mean - shared_centre)) * scale, 1e-3
                )
                state.coords = ((mean.reshape(1, 3) - shared_centre) * scale).astype(float)
                if state.all_atom_coords is not None:
                    state.all_atom_coords = state.coords.copy()
        # The link both ways: the AV's density object owns the mean object's
        # id (so deleting a dye can take its marker with it), and the marker
        # names its position in its own name.
        return entry.object_id

    def _add_av_rotamers_object(
        self, display_name: str, av, color=None, av_object_id=None,
        shared_centre=None, parent_object_id=None,
    ) -> str | None:
        """Create a multi-frame rotamers object with sticks representation: ``<position>_rotamers``."""
        try:
            from ...io.structure import StructurePayload  # noqa: PLC0415
        except Exception:
            return None

        coords = getattr(av, "conformer_coords", None)
        if coords is None:
            return None
        frames = np.asarray(coords, dtype=float)
        if frames.ndim != 3 or frames.shape[0] == 0 or frames.shape[1] == 0:
            return None

        n_frames, n_atoms, _ = frames.shape
        names = list(getattr(av, "conformer_atom_names", []))
        if len(names) != n_atoms:
            names = [f"A{i+1}" for i in range(n_atoms)]
        resnames = list(getattr(av, "conformer_resnames", []))
        if len(resnames) != n_atoms:
            resnames = ["DYE"] * n_atoms

        def _elem(n: str) -> str:
            letters = "".join(ch for ch in n if ch.isalpha()).upper()
            if len(letters) >= 2 and letters[:2] in ("CL", "BR", "FE", "ZN", "MG", "NA", "CA", "SE"):
                return letters[:2]
            return letters[:1] if letters else "C"

        elements = [_elem(n) for n in names]
        first = frames[0]

        chain = str(av.params.get("chain_identifier", "") or "A")
        resi = int(av.params.get("residue_seq_number", 0) or 1)
        dtype = [
            ("atom_name", "U4"),
            ("res_name", "U4"),
            ("res_id", int),
            ("chain", "U4"),
            ("element", "U2"),
            ("xyz", float, (3,)),
        ]
        rows = np.array(
            [
                (name[:4], resn[:4], resi, chain[:4], elem[:2], tuple(xyz))
                for name, resn, elem, xyz in zip(names, resnames, elements, first)
            ],
            dtype=dtype,
        )

        payload = StructurePayload(
            coords=first.copy(),
            atoms=rows,
            frames=frames.copy(),
            reader="rotamers",
        )

        previous_active = self.get_active_object_id()
        rot_name = f"{display_name}_rotamers"
        existing = [
            entry for entry in self.objects.values()
            if entry.name == rot_name
        ]
        if existing:
            entry = existing[0]
        else:
            entry = self.create_object(name=rot_name)

        if previous_active and previous_active != entry.object_id:
            self._active_object_id = previous_active

        with self.activate_object(entry.object_id):
            self.apply_payload(payload, fit_camera=False)
            self.set_frames(
                frames,
                object_id=entry.object_id,
                active_frame=0,
                share_frame_with=parent_object_id,
            )
            state = self._get_active_state()
            state.show_cartoon = False
            state.show_trace = False
            state.show_atoms = False
            state.show_surface = False
            state.show_sticks = True
            state.show_lines = False
            state.show_nonbonded = False
            state.rotamers_for_av = av_object_id

        # Update viewer timeline to encompass the rotamer conformers
        self._total_frames = max(self._total_frames, int(n_frames))
        return entry.object_id
    def set_volume_levels(
        self, levels, object_id: str | None = None, *,
        rebuild: bool = True, preview: bool = False,
    ) -> bool:
        """Replace the contours drawn on this object's map.

        Returns ``False`` when the object has no map, rather than quietly doing
        nothing -- a level set on the wrong object is otherwise invisible.

        Parameters
        ----------
        rebuild : bool, optional
            Re-contour now. **False stores the level and draws nothing**, which
            is what a slider being dragged needs: a contour is marching cubes
            over the whole grid, and running that per mouse move is what made
            the map panel lag and stick. The caller rebuilds once, on release.
        preview : bool, optional
            Contour under the reduced drag budget
            (:data:`_VOLUME_PREVIEW_LIMIT_M`) instead of the full one -- the
            reference viewer's move: while a level is being dragged the surface
            follows at a coarser step, and the release redraws it in full. The
            flag is stored on the object, so the release (``preview=False``)
            also clears it.

        A rebuild here touches **only this object's map geometry**. Re-running
        the whole scene build for a contour change re-meshed every
        representation of every object -- cartoon, sticks, surface -- to move
        one isosurface, which is most of why dragging a level next to a loaded
        structure stuttered.
        """
        with self.activate_object(object_id):
            state = self._get_active_state()
            if getattr(state, "volume", None) is None:
                return False
            state.volume_levels = list(levels)
            state.volume_preview = bool(preview)
            # A `.tomo.pto` volume: the levels ARE the transfer function.
            # Store them and push to the LUT -- no contouring, no scene
            # rebuild, the frame picks up the new LUT from the version bump.
            if hasattr(state.volume, "set_lut_levels"):
                state.volume.set_lut_levels(list(levels))
                resolved = self.get_active_object_id()
                self.update_view()
                return True
            resolved = self.get_active_object_id()
        if rebuild and not self._refresh_volume_objects(resolved):
            self.update_view()
        return True
    def _refresh_volume_objects(self, object_id: str | None) -> bool:
        """Swap one object's ``volume_*`` scene objects into the live scene.

        Returns ``False`` when there is no scene to patch (nothing drawn yet,
        or the object is hidden) -- the caller falls back to a full rebuild.
        Inside ``suspend_updates`` it returns ``True`` and does nothing, the
        same contract :meth:`update_view` honours.
        """
        if getattr(self, "_update_depth", 0) > 0:
            return True
        scene = getattr(self, "_scene", None)
        if scene is None or self.renderer is None or object_id is None:
            return False
        entry = self.objects.get(object_id)
        if entry is None or not entry.visible:
            return False
        with self.activate_object(object_id):
            fresh = self._update_volume(object_prefix=object_id)
        for obj in fresh:
            obj.id = f"{object_id}:{obj.id}"
        marker = f"{object_id}:volume_"
        kept = [obj for obj in scene.objects if not obj.id.startswith(marker)]
        # The camera stays put: a level change does not move the map, so the
        # scene keeps its centre and radius rather than being re-measured.
        self._scene = Scene(
            objects=kept + fresh, center=scene.center, radius=scene.radius
        )
        try:
            self.renderer.set_scene(self._scene)
        except Exception:
            return False
        if self.__dict__.get("_map_volume_views") is not None:
            # Fog is no scene object: the renderer is told of it, or that it is gone.
            self._push_volumes(self._visible_volume_views())
        return True
    def get_volume_mode(self, object_id: str | None = None) -> str:
        """How this object's map is drawn: ``surface``, ``mesh`` or ``voxel``.

        For a `.tomo.pto` volume, reads back the render mode mapped to the
        closest panel button: slices → surface, MIP → solid.
        """
        volview = self._volview_for(object_id)
        if volview is not None:
            mode = getattr(volview, "render_mode", "slices")
            return "solid" if "mip" in mode or "composite" in mode else "surface"
        levels = self.get_volume_levels(object_id)
        for entry in levels:
            style = str(entry.get("style", "") or "").lower()
            if style:
                # Legacy spellings of the volume-rendering style read back as
                # the reference tool's name, so the panel highlights one
                # button rather than none.
                return "solid" if style in ("voxel", "image") else style
        return "surface"
    def set_volume_mode(self, mode: str, object_id: str | None = None) -> bool:
        """Draw the map as a filled surface, a wireframe, or translucent fog.

        For a `.tomo.pto` volume object the buttons map to rendering modes:
        ``surface`` → orthoplane slices, ``mesh`` → MIP, ``solid`` →
        composite alpha blend.
        """
        wanted = str(mode).strip().lower()
        # A `.tomo.pto` volume: the buttons select the rendering mode.
        volview = self._volview_for(object_id)
        if volview is not None:
            mapping = {"surface": "slices", "mesh": "slices+mip",
                       "solid": "mip", "voxel": "mip", "image": "mip"}
            volview.render_mode = mapping.get(wanted, "slices")
            self.update_view()
            return True
        if wanted in ("voxel", "image"):
            wanted = "solid"
        if wanted not in ("surface", "mesh", "solid"):
            return False
        with self.activate_object(object_id):
            state = self._get_active_state()
            if getattr(state, "volume", None) is None:
                return False
            state.volume_levels = [
                {**entry, "style": wanted}
                for entry in (getattr(state, "volume_levels", []) or [])
            ]
            resolved = self.get_active_object_id()
        if not self._refresh_volume_objects(resolved):
            self.update_view()
        return True
    def get_volume_quality(self, object_id: str | None = None) -> str:
        """This map's surface-quality preset: coarse, normal, smooth or fine."""
        with self.activate_object(object_id):
            quality = str(
                getattr(self._get_active_state(), "volume_quality", "") or ""
            ).lower()
        return quality if quality in _VOLUME_QUALITY_PRESETS else "normal"
    def set_volume_smoothing(
        self, passes: int, object_id: str | None = None, *,
        rebuild: bool = True, preview: bool = False,
    ) -> bool:
        """Pin this object's contour smoothing, in relaxation passes.

        The Density panel's Smooth slider: a continuous control over how
        coarse the contour is drawn, from the raw staircase (0) to heavily
        relaxed (N). ``-1`` hands the choice back to the quality preset.

        A *smoothing* change is geometry-only cheap compared with a level
        change -- the marching-cubes contour itself is memoised per level, so
        only the relaxation chain re-runs -- but it is still geometry: unlike
        an alpha edit it cannot be patched onto the live mesh.

        Returns
        -------
        bool
            ``False`` when the object has no map.
        """
        with self.activate_object(object_id):
            state = self._get_active_state()
            if getattr(state, "volume", None) is None:
                return False
            state.volume_smoothing = max(int(passes), -1)
            resolved = self.get_active_object_id()
        if rebuild and not self._refresh_volume_objects(resolved):
            self.update_view()
        return True
    def get_volume_smoothing(self, object_id: str | None = None) -> int:
        """The pinned contour smoothing, or ``-1`` when the preset decides."""
        with self.activate_object(object_id):
            return int(getattr(self._get_active_state(), "volume_smoothing", -1))
    def recolor_volume(self, object_id: str | None = None) -> bool:
        """Recolour this object's contours **without re-contouring them**.

        The alpha slider's fast path: an alpha or colour edit changes no
        geometry at all -- the marching-cubes mesh, the dust mask, the
        subdivide and the smoothing are all functions of the *level*, which
        did not move -- so the full rebuild the panel used to ask for bought
        exactly nothing. Here the live scene objects' colour arrays are
        rewritten in place and handed back to the renderer; nothing else is
        touched.

        Returns
        -------
        bool
            ``False`` when there is no scene to patch (nothing drawn, object
            hidden, or the solid transfer function -- which bakes colours
            into geometry -- asks for a real rebuild instead).
        """
        scene = getattr(self, "_scene", None)
        if scene is None or self.renderer is None or object_id is None:
            return False
        entry = self.objects.get(object_id)
        if entry is None or not entry.visible:
            return False
        with self.activate_object(object_id):
            state = self._get_active_state()
            if getattr(state, "volume", None) is None:
                return False
            styles = [
                str(e.get("style", "surface")).lower()
                for e in (getattr(state, "volume_levels", None) or [])
            ]
            if any(s == "solid" for s in styles):
                return False
            colors = [
                np.asarray(e.get("color", (0.5, 0.7, 1.0, 1.0)), dtype=float).reshape(-1)
                for e in (getattr(state, "volume_levels", None) or [])
            ]
        marker = f"{object_id}:volume_"
        patched = False
        for obj in scene.objects:
            if not obj.id.startswith(marker) or obj.geometry is None:
                continue
            try:
                index = int(obj.id[len(marker):])
            except ValueError:
                continue
            if not (0 <= index < len(colors)):
                continue
            color = colors[index]
            if color.shape[0] < 4:
                color = np.concatenate([color, [1.0]])[:4]
            geom = obj.geometry
            n = np.asarray(geom.positions).shape[0]
            if getattr(geom, "colors", None) is None or n == 0:
                continue
            geom.colors = np.tile(np.clip(color, 0.0, 1.0), (n, 1)).astype(np.float32)
            patched = True
        if not patched:
            return False
        try:
            self.renderer.set_scene(scene)
        except Exception:
            return False
        return True
    def set_volume_quality(self, quality: str, object_id: str | None = None) -> bool:
        """Re-contour this object's map under a surface-quality preset.

        The presets are the reference viewer's rendering options with names:
        ``coarse`` trades detail for speed, ``normal`` is the raw contour,
        ``smooth`` relaxes the marching-cubes staircase and noise glitter
        (its ``surface_smoothing``), ``fine`` subdivides first (its
        ``subdivide_surface``). Returns ``False`` for an unknown preset or an
        object with no map.
        """
        wanted = str(quality).strip().lower()
        if wanted not in _VOLUME_QUALITY_PRESETS:
            return False
        with self.activate_object(object_id):
            state = self._get_active_state()
            if getattr(state, "volume", None) is None:
                return False
            state.volume_quality = wanted
            resolved = self.get_active_object_id()
        if not self._refresh_volume_objects(resolved):
            self.update_view()
        return True
    def get_volume_dust(self, object_id: str | None = None) -> float:
        """The Hide Dust threshold on this map, 0 when everything is shown."""
        with self.activate_object(object_id):
            try:
                return float(
                    getattr(self._get_active_state(), "volume_dust_size", 0.0)
                    or 0.0
                )
            except (TypeError, ValueError):
                return 0.0
    def set_volume_dust(self, size: float, object_id: str | None = None) -> bool:
        """Hide contour pieces smaller than ``size`` (the reference's Hide Dust).

        ``size`` is the largest bounding-box extent a connected piece must
        reach to stay visible, in the map's placement units; 0 shows
        everything again. Returns ``False`` for an object with no map.
        """
        try:
            size = max(float(size), 0.0)
        except (TypeError, ValueError):
            return False
        with self.activate_object(object_id):
            state = self._get_active_state()
            if getattr(state, "volume", None) is None:
                return False
            state.volume_dust_size = size
            resolved = self.get_active_object_id()
        if not self._refresh_volume_objects(resolved):
            self.update_view()
        return True
    def _volview_for(self, object_id: str | None = None):
        """The object's `.tomo.pto` VolView, or ``None`` when it is a map.

        The VolView lives in ``state.volume`` beside the map grids
        (:func:`chimol.render.vol.is_vol_view` tells them apart) — the
        former ``state.volume_view`` readers were dead branches nothing
        ever assigned.
        """
        from ...render.vol import is_vol_view  # noqa: PLC0415

        if object_id is not None:
            try:
                entry = self._resolve_entry(object_id)
            except Exception:
                return None
            volume = getattr(entry.state, "volume", None) if entry else None
            if volume is None or not is_vol_view(volume):
                return None
            return volume
        # No name given: the one shared policy (chimol.core.viewer.density).
        # An object created after the volume opened (the shared "annotations"
        # entry a landmark wizard makes on first placement) carries no
        # volume, so it cannot steal "the volume" out from under the next
        # click -- the gestures mean the most recently opened one, exactly
        # as the density panel does.
        _, volume = resolve_density(
            self.objects, self.get_active_object_id(), predicate=is_vol_view)
        return volume

    def set_volume_render_mode(self, mode: str,
                               object_id: str | None = None) -> bool:
        """Set a `.tomo.pto` volume's render mode directly; ``False`` if none.

        The `1`/`2`/`3` viewport keys land here (Vaa3D's mode switches);
        ``set_volume_mode`` maps its panel vocabulary onto the same field.
        """
        view = self._volview_for(object_id)
        if view is None or mode not in (
                "slices", "mip", "composite", "slices+mip"):
            return False
        view.render_mode = mode
        self.update_view()
        return True

    def set_volume_channel(self, channel: int,
                           object_id: str | None = None) -> bool:
        """Switch a `.tomo.pto` volume's active channel (its stats, stops).

        The channel *draws* are governed by ``channels_visible``; the active
        channel is the one the panel edits and the ``set slice_*``-style
        commands act on. ``False`` when there is no volume or no such
        channel.
        """
        view = self._volview_for(object_id)
        if view is None:
            return False
        channels = getattr(view.index, "channels", None) or ["0"]
        try:
            channel = int(channel)
        except (TypeError, ValueError):
            return False
        if not 0 <= channel < len(channels):
            return False
        view.channel = channel
        self.update_view()
        return True

    def set_volume_time(self, time: int, object_id: str | None = None) -> bool:
        """Step a time-series volume to timepoint ``time`` (WP5's seam)."""
        view = self._volview_for(object_id)
        if view is None:
            return False
        n_t = int(getattr(view.index, "n_t", 1))
        try:
            time = int(time) % max(n_t, 1)
        except (TypeError, ValueError):
            return False
        view.time = time
        self.update_view()
        return True

    def step_volume_slice(self, axis: int, steps: int,
                          object_id: str | None = None) -> bool:
        """Move one orthoplane by ``steps`` voxels (Vaa3D's slice stepping).

        The wheel and the ``[``/`]`` keys land here; ``True`` when a volume
        took the step, ``False`` when there is nothing to step (so a key
        stays unconsumed for whatever else might want it).
        """
        view = self._volview_for(object_id)
        if view is None or not steps:
            return False
        axis = int(axis) % 3
        positions = np.asarray(
            view.slice_positions if view.slice_positions is not None
            else view.center, dtype=float).copy()
        lo, hi = view.index.meta["world_bounds"]
        voxel = float(np.asarray(view.index.step, dtype=float)[axis])
        positions[axis] = float(np.clip(
            positions[axis] + int(steps) * voxel, lo[axis], hi[axis]))
        view.slice_positions = positions
        self.update_view()
        return True

    def _resolve_entry(self, object_id: str | None = None):
        """The object entry for ``object_id``, or the active one."""
        oid = object_id or self.get_active_object_id()
        return self.objects.get(oid) if oid else None

    def get_volume_levels(self, object_id: str | None = None) -> list:
        """The contours drawn on this object's map; empty when it has none."""
        volview = self._volview_for(object_id)
        if volview is not None:
            stops = getattr(volview, "lut_levels", None)
            return list(stops) if stops is not None else list(
                volview.default_levels())
        with self.activate_object(object_id):
            return list(getattr(self._get_active_state(), "volume_levels", []) or [])
    def get_volume(self, object_id: str | None = None):
        """This object's voxel map, or ``None`` when it is not a map."""
        with self.activate_object(object_id):
            return getattr(self._get_active_state(), "volume", None)
    def _volume_solid_object(self, grid, levels):
        """Build the whole map as translucent emission — the reference's *image*.

        The style the ``solid`` button asks for. The first attempt drew a lit,
        opaque box per voxel, which from any angle is a wall of cubes saying
        nothing about the interior; what the reference viewer draws instead is
        **direct volume rendering**: the histogram markers become a colour and
        opacity transfer function, and the map is composited through it, so
        density reads as fog thickening toward the cores.

        Its renderer samples a 3-D texture on view-aligned planes. This engine
        has no volume textures, so the same picture is built from what it does
        have: **three axis-aligned stacks of per-vertex-coloured planes**, one
        per grid axis, each carrying a third of the opacity. Whatever the
        camera does, one stack is always roughly face-on, which is what keeps
        the fog from striping edge-on — the trick predates 3-D textures and is
        exactly what those textures replaced. Per-plane opacity follows the
        reference's accumulation rule ``1-(1-a)^(1/planes)``, so the *total*
        opacity along a ray matches the transfer function regardless of how
        many planes sample it. Cells that the transfer function leaves
        transparent produce no geometry at all, which is what makes the dense
        core affordable: a typical map is overwhelmingly empty.

        The slices carry ``meta["unlit"]`` — they are emission, and lighting
        them would shade fog like a surface.
        """
        try:
            g = grid.strided(_SOLID_VOXEL_LIMIT_M)
            values = np.asarray(g.values, dtype=np.float32)
            points = _solid_transfer_points(
                levels, grid.value_range(), _DEFAULT_MAP_COLOR, values=values
            )
            if not points or min(values.shape) < 2:
                return None
            knots = np.array([p[0] for p in points], dtype=np.float64)
            knot_rgba = np.array([p[1] for p in points], dtype=np.float64)

            flat = values.ravel().astype(np.float64)
            shape = values.shape
            red = np.interp(flat, knots, knot_rgba[:, 0]).reshape(shape)
            green = np.interp(flat, knots, knot_rgba[:, 1]).reshape(shape)
            blue = np.interp(flat, knots, knot_rgba[:, 2]).reshape(shape)
            # Transparent below the lowest node — the reference's rule; without
            # it the background level would paint the whole box.
            alpha = np.interp(flat, knots, knot_rgba[:, 3], left=0.0).reshape(shape)

            verts_parts: list[np.ndarray] = []
            color_parts: list[np.ndarray] = []
            normal_parts: list[np.ndarray] = []
            index_parts: list[np.ndarray] = []
            base = 0
            eye = np.eye(3, dtype=np.float32)
            for axis in range(3):
                n_planes = shape[axis]
                # The reference's `transparency_depth`: full transfer-function
                # opacity accumulates over this fraction of the volume. The
                # three stacks are deliberately *not* divided out — a ray only
                # crosses one stack face-on, and the two oblique stacks'
                # contribution stands in for the brightness the reference gets
                # from its denser view-aligned sampling.
                planes = max(_SOLID_TRANSPARENCY_DEPTH * n_planes, 1.0)
                others = [a for a in range(3) if a != axis]
                for j in range(n_planes):
                    a_slice = np.take(alpha, j, axis=axis)
                    a_plane = 1.0 - np.power(
                        1.0 - np.minimum(a_slice, 0.999), 1.0 / planes
                    )
                    # Per-plane opacity is a fraction of a percent by design;
                    # an eight-bit cull here is what erased the fog entirely.
                    visible = a_plane > (1.0 / 1024.0)
                    if not visible.any():
                        continue
                    cell = (
                        visible[:-1, :-1] | visible[1:, :-1]
                        | visible[:-1, 1:] | visible[1:, 1:]
                    )
                    if not cell.any():
                        continue
                    vmask = np.zeros_like(visible)
                    vmask[:-1, :-1] |= cell
                    vmask[1:, :-1] |= cell
                    vmask[:-1, 1:] |= cell
                    vmask[1:, 1:] |= cell
                    count = int(vmask.sum())
                    vertex_id = np.full(vmask.shape, -1, dtype=np.int64)
                    vertex_id[vmask] = np.arange(count)

                    bi, ci = np.nonzero(vmask)
                    idx3 = np.empty((count, 3), dtype=np.float64)
                    idx3[:, axis] = j
                    idx3[:, others[0]] = bi
                    idx3[:, others[1]] = ci
                    verts_parts.append(g.index_to_world(idx3))
                    color_parts.append(np.stack(
                        [
                            np.take(red, j, axis=axis)[vmask],
                            np.take(green, j, axis=axis)[vmask],
                            np.take(blue, j, axis=axis)[vmask],
                            a_plane[vmask],
                        ],
                        axis=1,
                    ))
                    normal_parts.append(np.tile(eye[axis], (count, 1)))

                    ca, cb = np.nonzero(cell)
                    q00 = vertex_id[ca, cb]
                    q10 = vertex_id[ca + 1, cb]
                    q01 = vertex_id[ca, cb + 1]
                    q11 = vertex_id[ca + 1, cb + 1]
                    index_parts.append(base + np.concatenate([
                        np.stack([q00, q10, q11], axis=1),
                        np.stack([q00, q11, q01], axis=1),
                    ]))
                    base += count

            if not verts_parts:
                return None
            positions = self._transform_world_coords_to_scene(
                np.concatenate(verts_parts)
            ).astype(np.float32)
            colors = np.concatenate(color_parts).astype(np.float32)
            normals = np.concatenate(normal_parts).astype(np.float32)
            indices = np.concatenate(index_parts).astype(np.uint32).reshape(-1)
        except Exception:
            logger.warning(
                "chimol: could not build the solid rendering of %s", grid.name,
                exc_info=True,
            )
            return None

        geometry = Geometry(
            kind="mesh",
            positions=positions,
            normals=normals,
            colors=colors,
            indices=indices,
            meta={"unlit": True, "map_solid": True},
        )
        return SceneObject(
            id="volume_0", geometry=geometry, render_mode="transparent"
        )

    def _update_volume(self, object_prefix: str | None = None) -> list[SceneObject]:
        """Contour this object's voxel map, if it has one.

        One scene object per level, so a dense core can be drawn inside a diffuse
        shell in different colours -- which is how an accessible volume or an
        occupancy density is actually read.
        """
        grid = getattr(self._get_active_state(), "volume", None) \
            if self.objects else None
        if grid is None:
            return []
        # A `.tomo.pto` volume object carries a VolView in `state.volume`:
        # it draws through the renderer's streaming path, never through
        # contouring. (This guard is what used to be a crash.)
        if hasattr(grid, "set_lut_levels"):
            return []
        state = self._get_active_state()
        levels = list(getattr(state, "volume_levels", []) or [])
        if not levels:
            levels = _default_volume_levels(grid)
        # While a marker is being dragged the contour runs under a reduced
        # budget so the surface can follow the mouse; release clears the flag.
        preview = bool(getattr(state, "volume_preview", False))

        styles = {
            str(entry.get("style", "") or "").lower() for entry in levels
        }
        map_views = self.__dict__.setdefault("_map_volume_views", {})
        object_id = getattr(self, "_active_object_id", None)
        if styles & {"solid", "voxel", "image"}:
            # The reference tool's image mode is a property of the *map*, not
            # of one threshold: every marker is a node of one transfer
            # function, composited in a single pass.
            #
            # PRD-128 WP12, one volume renderer: on the GPU raymarch the
            # `.tomo.pto` containers use, placed in this object's scene frame
            # (`render/map_volume.py`). The CPU planes stay for what the
            # raymarch cannot place (a rotated grid) or when it fails.
            from ...render.map_volume import map_volume_view  # noqa: PLC0415

            try:
                view = map_volume_view(
                    grid, getattr(self, "_raw_center", None),
                    float(getattr(self, "_scale_factor", 1.0) or 1.0), levels,
                    previous=map_views.get(object_id))
            except Exception:  # noqa: BLE001 - the planes still draw it
                logger.warning("chimol: map raymarch failed; drawing planes",
                               exc_info=True)
                view = None
            if view is not None:
                map_views[object_id] = view
                return []
            map_views.pop(object_id, None)
            solid = self._volume_solid_object(grid, levels)
            return [solid] if solid is not None else []
        map_views.pop(object_id, None)

        quality = _VOLUME_QUALITY_PRESETS.get(
            str(getattr(state, "volume_quality", "") or "").lower(),
            _VOLUME_QUALITY_PRESETS["normal"],
        )
        subdivisions = 0 if preview else int(quality["subdivisions"])
        smoothing = 0 if preview else int(quality["smoothing_iterations"])
        smoothing_factor = float(quality["smoothing_factor"])
        # The panel's continuous override: a smoothing pinned by hand wins
        # over whatever the preset says, so "smooth" the preset and 6 the
        # slider are two reachable settings rather than one.
        smoothing_override = int(getattr(state, "volume_smoothing", -1) or -1)
        if smoothing_override >= 0:
            smoothing = 0 if preview else smoothing_override

        objects: list[SceneObject] = []
        for index, entry in enumerate(levels):
            try:
                level = float(entry.get("level"))
            except (TypeError, ValueError):
                continue
            try:
                if preview:
                    surface = grid.isosurface(
                        level, voxel_limit_m=_VOLUME_PREVIEW_LIMIT_M
                    )
                elif quality["voxel_limit_m"] is not None:
                    surface = grid.isosurface(
                        level, voxel_limit_m=float(quality["voxel_limit_m"])
                    )
                else:
                    surface = grid.isosurface(level)
            except Exception:
                logger.warning(
                    "chimol: could not contour %s at %g", grid.name, level,
                    exc_info=True,
                )
                continue
            if surface is None:
                # The level sits outside the data; that is an answer, not a
                # failure, and drawing nothing is the honest result.
                continue
            verts, faces, normals = surface
            zone = getattr(state, "volume_zone", None)
            if zone:
                # PRD-128 WP12 (`volume_zone`): only the contour near the
                # atoms -- a triangle stays when all three corners do.
                from ...geometry.surface_coloring import within  # noqa: PLC0415

                keep_v = within(verts, zone["points"], float(zone["range"]))
                faces = np.asarray(faces)
                faces = faces[keep_v[faces].all(axis=1)]
                if faces.size == 0:
                    continue
            # Hide Dust first, on the raw contour: the pieces are the same
            # before and after refinement, and dropping them here means the
            # crumbs are never subdivided or smoothed at all.
            dust_size = 0.0 if preview else float(
                getattr(state, "volume_dust_size", 0.0) or 0.0
            )
            if dust_size > 0.0:
                faces, _hidden = geometry_dust.dust_faces(verts, faces, dust_size)
                if faces.size == 0:
                    continue
            # The reference tool's rendering-option order: subdivide first,
            # mask the square mesh on the *unsmoothed* vertices (smoothing
            # destroys the coordinate identity the mask tests), smooth last.
            for _ in range(subdivisions):
                verts, faces, normals = geometry_refine.subdivide_triangles(
                    verts, faces, normals
                )
            # Into the same scene frame the structure is drawn in. A uniform
            # scale and a translation leave the normals alone.
            verts = self._transform_world_coords_to_scene(
                np.asarray(verts, dtype=float)
            ).astype(np.float32)
            square_edges = None
            style = str(entry.get("style", "surface")).lower()
            if style == "mesh":
                square_edges = _square_mesh_edges(verts, faces)
            if smoothing:
                verts = geometry_refine.smooth_vertex_positions(
                    verts, faces, smoothing_factor, smoothing
                )
                normals = geometry_refine.smooth_vertex_positions(
                    normals, faces, smoothing_factor, smoothing
                )
                length = np.linalg.norm(normals, axis=1, keepdims=True)
                normals = (
                    normals / np.where(length > 1e-12, length, 1.0)
                ).astype(np.float32)
            color = np.asarray(entry.get("color", (0.5, 0.7, 1.0, 1.0)), dtype=float)
            if color.size < 4:
                color = np.concatenate([color.reshape(-1), np.ones(4)])[:4]
            colors = np.tile(color.astype(np.float32), (verts.shape[0], 1))
            if style == "mesh":
                # A real wireframe, drawn as lines. Setting a "wireframe" flag on
                # a triangle mesh looked right and drew a solid surface, because
                # nothing downstream reads such a flag -- the contour has to
                # become line geometry to be one.
                #
                # Two of the reference tool's mesh defaults make it legible
                # where a raw wireframe is a scribble that hides the shape:
                #
                # * ``square_mesh``: only edges lying in principal grid planes
                #   are drawn -- the net of contour lines, not every sliver;
                # * ``mesh_lighting``: the lines are shaded by the surface
                #   normal, so the far side darkens and the eye can separate
                #   front from back. The line pipeline is deliberately unlit
                #   (a measurement dash has no meaningful normal), so the
                #   shading is baked into the vertex colours here, where the
                #   contour's real normals are in hand. Baked at build rather
                #   than live per frame -- the light is fixed to the model, and
                #   the depth cue carries the view-dependent half.
                edges = square_edges
                if edges is None:
                    edges = _triangle_edges(faces)
                light = np.array([0.35, 0.45, 0.85])
                light /= np.linalg.norm(light)
                lambert = np.abs(np.asarray(normals, dtype=float) @ light)
                lit = colors.copy()
                lit[:, :3] *= (0.30 + 0.70 * lambert)[:, None].astype(np.float32)
                geometry = Geometry(
                    kind="line",
                    positions=verts,
                    indices=edges,
                    normals=normals,
                    colors=lit,
                    meta={"mode": "lines", "width": 1.0, "map_level": level},
                )
            else:
                geometry = Geometry(
                    kind="mesh",
                    positions=verts,
                    indices=faces,
                    normals=normals,
                    colors=colors,
                    meta={"map_level": level},
                )
            objects.append(
                SceneObject(
                    id=f"volume_{index}",
                    geometry=geometry,
                    render_mode="transparent" if color[3] < 1.0 else "opaque",
                )
            )
        return objects
    def _update_av_objects(self, object_prefix: str | None = None) -> list[SceneObject]:
        """Nothing to draw here any more: the AV is a density object.

        The shell is the volume machinery's contour and the mean position is
        its own one-bead object (``av_<position>_mp``, sphere representation,
        created by :meth:`add_av`) -- so this hook stays only so every call
        site that asked for "the AV part of the scene" keeps a place to ask,
        and answers nothing.
        """
        return []
