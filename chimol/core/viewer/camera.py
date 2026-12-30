"""Viewer: the camera methods (a mixin; see viewer.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    Sequence,
    framing_centre,
    framing_radius,
    instanced_framing_points,
    logging,
    np,
)
from ._surface import Base


class CameraMixin(Base):
    def set_background_color(self, color) -> bool:
        """Set the viewer background color. False when it could not be applied.

        This is a thin wrapper around the renderer's ``set_background_color``
        method and accepts the same color values (strings like "black" or
        RGB(A) tuples).
        """
        renderer = self.renderer
        if renderer is None:
            return False
        try:
            renderer.set_background_color(color)
        except Exception as exc:
            # Not swallowed: a bare `except: pass` here is why `bg_color` failed
            # silently for so long -- the colour arrived as a numpy array, the
            # renderer raised, and the command reported success anyway.
            import logging

            logging.getLogger(__name__).warning(
                "chimol: could not set the background to %r (%s)", color, exc
            )
            return False
        return True
    def get_background_color(self):
        """The background now in force, as RGBA in ``0..1``, or ``None``.

        ``bg_color`` writes to the renderer, so the renderer is the only place
        that knows the answer. Anything that draws the scene by another route --
        the ray tracer above all -- has to ask here rather than read the
        configuration, which holds the value the session *started* with: that
        gap is why a traced figure came out on black however the viewport was
        set.
        """
        renderer = self.renderer
        getter = getattr(renderer, "get_background_color", None) if renderer else None
        if not callable(getter):
            return None
        try:
            return getter()
        except Exception:  # pragma: no cover - a renderer without a colour yet
            return None
    def set_field_of_view(self, fov: float) -> None:
        """Set the camera's vertical field of view in degrees.

        Delegates to the renderer, which re-frames the scene so the molecule
        keeps its on-screen size (see
        :meth:`~.camera_state.CameraState.set_field_of_view`).
        """
        renderer = self.renderer
        if renderer is None:
            return
        setter = getattr(renderer, "set_field_of_view", None)
        if callable(setter):
            setter(fov)
    def set_orthoscopic(self, enabled: bool) -> None:
        """Switch between a parallel and a perspective projection.

        Delegates to the renderer's camera state, the way the field of view
        does. Until this existed the setting was written to the config and read
        back into a saved view, and nothing between the two ever looked at it
        -- so ticking the box changed a file and not the screen.
        """
        renderer = self.renderer
        if renderer is None:
            return
        setter = getattr(renderer, "set_orthoscopic", None)
        if callable(setter):
            setter(bool(enabled))

    def set_max_fps(self, max_fps: float) -> None:
        """Re-throttle the window's frame-rate ceiling without reopening it.

        Delegates to :meth:`~.canvas_base.CanvasRenderer.set_max_fps`, which
        is where the actual ``rendercanvas`` call lives -- see its docstring
        for why this can be live rather than construction-only.
        """
        renderer = self.renderer
        if renderer is None:
            return
        setter = getattr(renderer, "set_max_fps", None)
        if callable(setter):
            setter(max_fps)
    def _framing_radius(self, complete: bool = False) -> float:
        """Radius the camera should fit, over whichever coordinates we have.

        Prefers the all-atom coordinates, since that is what PyMOL measures;
        falls back to the CA trace and finally to the scene's bounding-sphere
        radius when neither is available. An instanced object is measured as
        its whole assembly -- every copy the scene draws -- not the prototype.
        """
        radius = 0.0
        try:
            instances = getattr(self._get_active_state(), "instances", None)
        except RuntimeError:
            instances = None
        transforms = getattr(instances, "transforms", None)
        for attr in ("_all_atom_coords", "_coords"):
            pts = getattr(self, attr, None)
            if pts is None:
                continue
            try:
                if transforms is not None:
                    pts = instanced_framing_points(pts, transforms)
                candidate = framing_radius(
                    pts, complete=complete,
                    scale=float(getattr(self, '_scale_factor', 1.0) or 1.0),
                )
            except Exception:
                continue
            radius = max(radius, float(candidate))

        # The scene's bounding sphere is the fallback for "no coordinates at all", not a floor: taken as
        # a maximum it overrode the box rule (``complete=False``) with the sphere's radius, so ``reset``
        # framed a molecule 25% smaller than ``zoom`` did.
        scene = self._scene
        if radius <= 0.0 and scene is not None:
            try:
                radius = float(getattr(scene, "radius", 0.0))
            except Exception:
                pass
        return radius
    def reset_view(self) -> None:
        """Reset the camera to show all visible objects at default orientation."""
        if self.renderer is None:
            return

        radius = 0.0
        try:
            radius = self._framing_radius()
        except Exception:
            pass

        if radius <= 0.0:
            # `_radius` is None once everything is deleted; an empty viewer
            # resets to the default framing rather than raising out of
            # `orient`/`zoom` -- which is what a demo does first, and it
            # surfaced as a TypeError in the prompt after `delete all`.
            fallback = getattr(self, "_radius", None)
            radius = float(fallback) if fallback else 10.0

        # The distance is recomputed from the field of view by fit_to_radius
        # immediately afterwards; this only establishes the orientation.
        self.renderer.reset_view(
            distance=max(radius * 3.0, 5.0),
            elevation=float(self._default_elevation),
            azimuth=float(self._default_azimuth)
        )
        self.renderer.fit_to_radius(radius)
    def turn(self, axis: str, angle: float) -> None:
        """Rotate the camera about a screen axis (PyMOL ``turn``)."""
        r = self.renderer
        if r is not None and hasattr(r, "turn"):
            r.turn(axis, angle)
    def move(self, axis: str, dist: float) -> None:
        """Translate the camera along a screen axis (PyMOL ``move``)."""
        r = self.renderer
        if r is not None and hasattr(r, "move"):
            r.move(axis, dist)
    def reset_clipping(self) -> None:
        """Put the clip planes back where framing left them."""
        r = self.renderer
        if r is not None and hasattr(r, "reset_clipping"):
            r.reset_clipping()
    def clip(self, mode: str, dist: float) -> None:
        """Move the clipping planes (PyMOL ``clip``)."""
        r = self.renderer
        if r is not None and hasattr(r, "adjust_clip"):
            r.adjust_clip(mode, dist)
    def get_view_state(self) -> list[float]:
        """Return an 18-float view tuple for PyMOL-style ``get_view``."""
        renderer = self.renderer
        if renderer is not None and hasattr(renderer, "get_view_state"):
            return list(renderer.get_view_state())
        return [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            float(self._radius * 3.0), 20.0, 45.0,
            0.0, 0.0, 0.0,
            float(self._camera_near_clip), float(self._camera_far_clip), 45.0,
        ]
    def set_view_state(self, view) -> None:
        """Restore an 18-float view tuple from PyMOL-style ``set_view``."""
        vals = [float(v) for v in view]
        if len(vals) != 18:
            raise ValueError("view must contain 18 floats")
        renderer = self.renderer
        if renderer is not None and hasattr(renderer, "set_view_state"):
            renderer.set_view_state(vals)
    def set_rotation_origin(self, point: Sequence[float]) -> bool:
        """Move the point the camera rotates about (PyMOL ``origin``).

        The picture does not move: PyMOL's ``origin`` always preserves the current
        view, so nothing appears to happen until the next rotation, which then
        pivots about the chosen point.

        Parameters
        ----------
        point : sequence of float
            The new pivot, in **Angstrom** in the structure's own frame. Converted
            to the renderer's scene units here, which is the seam every command
            taking a length has to respect.

        Returns
        -------
        bool
            False when there is no renderer to tell.
        """
        renderer = self.renderer
        if renderer is None or not hasattr(renderer, "set_origin"):
            return False
        scene = self._transform_world_coords_to_scene(
            np.asarray(point, dtype=float).reshape(1, 3)
        )
        renderer.set_origin(np.asarray(scene, dtype=float).reshape(3))
        return True
    def get_rotation_origin(self) -> np.ndarray | None:
        """Return the current pivot in Angstrom, or ``None`` without a renderer."""
        renderer = self.renderer
        if renderer is None or not hasattr(renderer, "get_origin"):
            return None
        scene = np.asarray(renderer.get_origin(), dtype=float)
        centre = self._raw_center
        scale = float(getattr(self, "_scale_factor", 1.0) or 1.0)
        out = scene / scale if scale else scene
        return out + np.asarray(centre, dtype=float) if centre is not None else out
    def world_to_screen(self, coords) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where points in Angstrom (the structure's own coordinates) land in the widget, in widget pixels.

        For a host that hit-tests its own overlays (a sphere it placed with
        :meth:`add_sphere`) against a click: the same projection the picker
        uses, so a hit here is where the sphere is drawn.

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, visible)`` as :meth:`project_to_screen` of the pick
            surface; all empty without a renderer.
        """
        pts = np.asarray(coords, dtype=float).reshape(-1, 3)
        empty = (np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool))
        if self.renderer is None or not len(pts):
            return empty
        surface = self._pick_surface()
        if surface is None or not hasattr(surface, "project_to_screen"):
            return empty
        return surface.project_to_screen(self._transform_world_coords_to_scene(pts))
    def center_on_point(self, point) -> bool:
        """Centre the camera on a point in Angstrom (``center`` for a place that is not an atom).

        Returns
        -------
        bool
            False without a renderer.
        """
        renderer = self.renderer
        if renderer is None or not hasattr(renderer, "look_at"):
            return False
        scene = self._transform_world_coords_to_scene(np.asarray(point, dtype=float).reshape(1, 3))
        renderer.look_at(np.asarray(scene, dtype=float).reshape(3))
        return True
    def center(
        self,
        indices: Sequence[int] | None = None,
        *,
        object_id: str | None = None,
        atom_mask: np.ndarray | None = None,
        selections: Sequence[tuple[str, np.ndarray]] | None = None,
    ) -> bool:
        """Centre the camera on a selection's centre (PyMOL ``center``).

        Returns
        -------
        bool
            False when the selection yielded no coordinates, so a caller can
            report that rather than a success.

        See Also
        --------
        _selection_coords : why this takes atoms rather than residue positions,
            and what ``selections`` is for.
        """
        coords = self._selection_coords(
            indices, object_id=object_id, atom_mask=atom_mask,
            selections=selections,
        )
        if coords.size == 0 or self.renderer is None:
            return False
        self.renderer.look_at(coords.mean(axis=0))
        return True
    def _selection_coords(
        self,
        indices=None,
        *,
        object_id: str | None = None,
        atom_mask: np.ndarray | None = None,
        selections: Sequence[tuple[str, np.ndarray]] | None = None,
    ) -> np.ndarray:
        """Coordinates a camera command should measure, in render space.

        Prefers the selection's **atoms**. Residue positions are one CA-trace
        point per residue, so any residue without a CA -- a ligand, an ion, a
        water -- reduced to nothing, and `zoom resn NAG`, `center resn NAG` and
        `orient resn NAG` all silently did nothing while reporting success. A
        ligand is exactly what those commands are usually pointed at.

        Parameters
        ----------
        selections : sequence of (str, ndarray), optional
            ``(object_id, atom_mask)`` for every object the selection reached.
            A selection is not confined to one object -- a group name covers
            several -- and framing must measure all of them, or ``zoom
            <group>`` frames whichever member happened to come first.
        """
        if selections:
            parts = []
            for oid, mask in selections:
                with self.activate_object(oid):
                    all_atoms = getattr(self, "_all_atom_coords", None)
                if all_atoms is None:
                    continue
                array = np.asarray(all_atoms, dtype=float)
                mask = np.asarray(mask, dtype=bool)
                if mask.shape[0] == array.shape[0] and mask.any():
                    parts.append(array[mask])
            if parts:
                return np.concatenate(parts, axis=0)
            return np.zeros((0, 3), dtype=float)

        if atom_mask is not None:
            with self.activate_object(object_id):
                all_atoms = getattr(self, "_all_atom_coords", None)
            if all_atoms is not None:
                array = np.asarray(all_atoms, dtype=float)
                mask = np.asarray(atom_mask, dtype=bool)
                if mask.shape[0] == array.shape[0] and mask.any():
                    return array[mask]
        if indices is None and object_id is None:
            all_atoms = getattr(self, "_all_atom_coords", None)
            if all_atoms is not None and np.asarray(all_atoms).size:
                return np.asarray(all_atoms, dtype=float)
        return np.asarray(
            self.get_residue_positions(indices, object_id=object_id), dtype=float
        )
    def zoom(
        self,
        indices: Sequence[int] | None = None,
        *,
        buffer: float = 0.0,
        complete: bool = False,
        object_id: str | None = None,
        atom_mask: np.ndarray | None = None,
        selections: Sequence[tuple[str, np.ndarray]] | None = None,
    ) -> None:
        """Zoom the camera to fit target residues (PyMOL ``zoom``).

        Parameters
        ----------
        indices : sequence of int or None
            Residue indices to fit; ``None`` fits everything.
        buffer : float, optional
            Extra room around the fitted radius, in scene units. PyMOL's default
            is 0, which frames tightly and may clip a corner.
        complete : bool, optional
            Fit the bounding sphere rather than the bounding box, so that no atom
            centre can be clipped at any orientation.
        object_id : str or None
            Object to take the residues from.
        selections : sequence of (str, ndarray), optional
            Every object the selection reached; see :meth:`_selection_coords`.

        See Also
        --------
        chimol.core.camera.view_state.framing_radius : the two fitting rules.
        """
        # With no selection, fit every atom rather than the CA trace: PyMOL
        # measures the whole molecule, and a trace-only fit reads ~20% small
        # because the side chains reaching furthest out are exactly the ones
        # left out of it.
        coords = self._selection_coords(
            indices, object_id=object_id, atom_mask=atom_mask,
            selections=selections,
        )
        # A displayed cell belongs in the fit. Framing only the atoms puts a box
        # that is much larger than its contents off the edge of the viewport --
        # which is exactly the case a periodic box is: a protein in a water box
        # occupies a fraction of it. Only when it is *shown*, so this cannot
        # move the camera for anyone who has not asked to see it.
        cell_corners = self._displayed_cell_corners(object_id)
        if cell_corners is not None and cell_corners.size:
            coords = (
                cell_corners if coords.size == 0
                else np.vstack((coords, cell_corners))
            )

        if coords.size == 0:
            self.reset_view()
            return

        # The centroid, not the box centre: PyMOL asks for a *weighted* extent
        # and re-centres the box on the average of the atom coordinates. See
        # view_state.framing_centre.
        center = framing_centre(coords)
        radius = framing_radius(
            coords, complete=complete,
            scale=float(getattr(self, '_scale_factor', 1.0) or 1.0),
        )

        if self.renderer is not None:
            self.renderer.look_at(center)
            self.renderer.fit_to_radius(radius + float(buffer))
    def _displayed_cell_corners(self, object_id: str | None = None):
        """The eight corners of every shown unit cell, in scene coordinates.

        Returns
        -------
        numpy.ndarray or None
            ``(8k, 3)`` for the *k* objects drawing a cell, or ``None``.

        Notes
        -----
        In the same frame the atoms are in. The cell is stored in the file's own
        units and the scene is centred and scaled, so a corner used raw would
        drag the camera to wherever the unscaled box happens to sit.
        """
        objects = self.objects or {}
        if object_id is not None:
            entries = [objects.get(object_id)]
        else:
            entries = list(objects.values())

        scale = float(getattr(self, "_scale_factor", 1.0) or 1.0)
        found = []
        for entry in entries:
            state = getattr(entry, "state", None)
            if state is None or not getattr(state, "show_cell", False):
                continue
            symmetry = getattr(state, "symmetry", None) or {}
            cell = symmetry.get("cell")
            if cell is None:
                continue
            try:
                matrix = np.asarray(cell.frac_to_real(), dtype=float)
            except Exception:  # noqa: BLE001 - a cell that cannot transform
                continue
            corners = np.array(
                [(i, j, k) for i in (0.0, 1.0) for j in (0.0, 1.0) for k in (0.0, 1.0)],
                dtype=float,
            )
            raw = corners @ matrix.T
            centre = getattr(state, "raw_center", None)
            if centre is not None:
                raw = raw - np.asarray(centre, dtype=float).reshape(3)
            found.append(raw * scale)
        if not found:
            return None
        return np.vstack(found)
    def orient(
        self,
        indices: Sequence[int] | None = None,
        *,
        object_id: str | None = None,
        atom_mask: np.ndarray | None = None,
        selections: Sequence[tuple[str, np.ndarray]] | None = None,
    ) -> bool:
        """Align the selection's principal axes with the screen (PyMOL ``orient``).

        Follows ``ExecutiveOrient``: build the **inertia tensor** of the selection
        about its own centre, eigensolve it, use the eigenvectors as the camera
        basis, force the result right-handed, then frame it.

        The sign convention matters and is easy to invert. For an inertia tensor
        the **smallest** eigenvalue belongs to the **longest** axis -- a rod has
        almost no moment about its own length -- so the longest extent goes on
        screen x, the next on y, the shortest into the screen. Sorting the other
        way puts the molecule end-on, which looks like a failure to orient at all.

        Returns
        -------
        bool
            False when there is nothing to orient, so a caller can say so rather
            than report success.

        Notes
        -----
        This was a stub for a long time -- it called :meth:`zoom` and returned,
        behind a TODO saying the renderer could not take an arbitrary rotation. It
        can (``set_view_state`` takes the full 3x3), so the note outlived the
        limitation. It reported no error either way, which is why running the
        command proved nothing.

        PyMOL reaches the same place by loading the eigenvector matrix and then
        applying a sequence of 90-degree rotations chosen from the eigenvalue
        ordering -- with a comment in its own source that there must be a more
        elegant way. Sorting the eigenvectors *is* that permutation, so it is done
        directly here and the observable contract is asserted instead: the
        extents, measured in the camera frame, come out descending.
        """
        coords = self._selection_coords(
            indices, object_id=object_id, atom_mask=atom_mask,
            selections=selections,
        )
        if coords.size == 0 or coords.shape[0] < 2:
            # One point has no orientation; framing is all that is meaningful.
            self.zoom(indices, object_id=object_id, selections=selections)
            return False

        centred = coords - coords.mean(axis=0)
        # The inertia tensor, exactly as OMOP_CSetMoment accumulates it:
        # sum over atoms of |r|^2 * I - r (outer) r.
        squared = float(np.sum(centred * centred))
        tensor = np.eye(3) * squared - centred.T @ centred

        try:
            eigenvalues, eigenvectors = np.linalg.eigh(tensor)
        except np.linalg.LinAlgError:
            self.zoom(indices, object_id=object_id, selections=selections)
            return False

        # Ascending eigenvalue: smallest moment first, which is the longest axis.
        order = np.argsort(eigenvalues)
        basis = eigenvectors[:, order]

        # Right-handed, or the view is mirrored: PyMOL negates the third column
        # when the cross product of the first two points the other way.
        if float(np.dot(np.cross(basis[:, 0], basis[:, 1]), basis[:, 2])) < 0.0:
            basis[:, 2] = -basis[:, 2]

        # Of the equivalent orientations, take the one closest to where the camera
        # already is, so `orient` does not spin the molecule through half a turn
        # for no reason. PyMOL does this with a 180-degree flip chosen from the
        # signs of the per-axis dot products; flipping two columns at once is the
        # same thing and keeps the matrix right-handed.
        try:
            current = np.asarray(self.get_view_state(), dtype=float)[:9].reshape(3, 3)
        except Exception:
            current = None
        if current is not None:
            best, best_score = basis, -np.inf
            for flip in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
                candidate = basis * np.asarray(flip, dtype=float)
                score = float(np.sum(candidate * current))
                if score > best_score:
                    best, best_score = candidate, score
            basis = best

        view = list(self.get_view_state())
        # Slots 0-8 hold the camera basis in columns, which is what `basis` is.
        view[:9] = [float(v) for v in basis.flatten()]
        try:
            self.set_view_state(view)
        except Exception:
            return False
        # Frame it afterwards: the rotation changes which extent faces the camera,
        # so a zoom computed before it would fit the wrong silhouette.
        self.zoom(
            indices, object_id=object_id, atom_mask=atom_mask,
            selections=selections,
        )
        return True
    def get_ray_view_state(self) -> list[float]:
        """Return the current 18-float view tuple for ray-traced camera setup."""
        renderer = self.renderer
        if renderer is not None and hasattr(renderer, "get_view_state"):
            return renderer.get_view_state()
        return [1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
                50.0, 20.0, 45.0,
                0.0, 0.0, 0.0,
                0.1, 100.0, 45.0]
    def _fit_camera_to_radius(self, radius: float) -> None:
        if self.renderer is None:
            return
        self.renderer.fit_to_radius(radius)
    @staticmethod
    def scene_radius_for(points: np.ndarray, configured: float, fraction: float = 0.02) -> float:
        """Turn a radius written in Angstrom into one that means something here.

        Every neighbourhood radius in the display configuration -- the ambient
        occlusion radii, the surface-only cull, the shadow reach -- is written
        in Angstrom, and every one of them is then applied to **scaled scene
        coordinates**. On one spoke of the nuclear pore that is a 5 A
        neighbourhood inside a 6,000-unit model, and it fails twice over:

        * it selects nothing, so the work it guards is not skipped. The
          "surface only" cull kept **100%** of 29,273 beads -- it had never
          culled anything;
        * it is *slow*, because a cell list built at 5 units across a 6,000-unit
          model is millions of near-empty cells. That mask cost **2.0 s**; at a
          radius the model's own size it costs 0.03 s and keeps 3%.

        So the radius is the larger of what was configured and a fraction of the
        model's own extent. Configured values still win on a model small enough
        for them to mean what they say -- a protein a few tens of Angstrom
        across -- which is the case they were chosen for.

        Parameters
        ----------
        points : numpy.ndarray
            ``(N, 3)`` positions the neighbourhood will be searched over.
        configured : float
            The radius from the display configuration, in Angstrom.
        fraction : float
            Share of the model's spread to use as the floor.

        Returns
        -------
        float
            A radius in the same units as ``points``.
        """
        radius = float(configured)
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 2:
            return radius
        try:
            spread = float(
                np.percentile(np.linalg.norm(pts - pts.mean(axis=0), axis=1), 95)
            )
        except Exception:
            return radius
        if spread <= 0.0:
            return radius
        return max(radius, spread * float(fraction))
