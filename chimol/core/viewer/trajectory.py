"""Viewer: the trajectory methods (a mixin; see viewer.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    Timer,
    _DISPLAY_CONFIG,
    _MolViewObjectState,
    _align_ups_to_previous,
    _apply_frame_appearance,
    _build_trace_ups,
    _ca_indices_for,
    _compute_center_radius,
    _frame_blend,
    _publish_frame_cell,
    _smooth_frame,
    backbone_index_map,
    logger,
    np,
    time,
)
from ._surface import Base


class TrajectoryMixin(Base):
    # ------------------------------------------------------------------
    # Animation API
    # ------------------------------------------------------------------
    def get_total_frames(self) -> int:
        return self._total_frames
    def set_total_frames(self, count: int) -> None:
        self._total_frames = max(1, int(count))
        if self._current_frame >= self._total_frames:
            self._current_frame = self._total_frames - 1
        self.update_view()
    def get_current_frame(self) -> int:
        return self._current_frame
    def get_frame_position(self) -> float:
        """Where playback actually is, which may be between two frames."""
        return float(getattr(self, "_frame_position", self._current_frame))
    def set_frame_position(self, position: float) -> None:
        """Show a possibly fractional point on the timeline.

        A whole number is a stored frame; anything between two is interpolated.
        This is what lets playback advance by less than a frame at a time, so a
        trajectory whose frames are far apart still moves smoothly.
        """
        self._sync_timeline_length()
        limit = max(self._total_frames - 1, 0)
        try:
            pos = float(position)
        except (TypeError, ValueError):
            return
        if not np.isfinite(pos):
            return
        pos = min(max(pos, 0.0), float(limit))
        if abs(pos - self.get_frame_position()) < 1e-9:
            return
        self._frame_position = pos
        self._current_frame = int(np.floor(pos))
        self._apply_frame_states()
        self._note_frame_change()
        self.bus.publish("frame.changed", pos)
        self.update_view()
        self._frame_change_done()
    def _sync_timeline_length(self) -> None:
        """Grow the timeline to fit frames attached outside it."""
        try:
            active_state = self._get_active_state()
            state_frames = getattr(active_state, "frames", None)
        except Exception:
            state_frames = None
        if state_frames is not None and getattr(state_frames, "ndim", 0) == 3:
            try:
                n_states = int(state_frames.shape[0])
            except Exception:
                n_states = 0
            if n_states > self._total_frames:
                self._total_frames = n_states
        # A time-series volume grows the same timeline: the
        # playback clock asks only this number, so a 4-D container steps
        # with the same play/pause/scrub as a trajectory.
        from ...render.vol import is_vol_view  # noqa: PLC0415

        for entry in self.objects.values():
            view = getattr(getattr(entry, "state", None), "volume", None)
            if is_vol_view(view):
                n_t = int(getattr(view.index, "n_t", 1))
                if n_t > self._total_frames:
                    self._total_frames = n_t
    def set_current_frame(self, frame_idx: int) -> None:
        """Jump the timeline to a whole frame.

        Delegates, rather than keeping its own idea of where playback is: a
        second copy of the position is exactly the thing that drifts, and the
        symptom would be a spinbox and a picture disagreeing about which frame
        is on screen.
        """
        try:
            self.set_frame_position(int(frame_idx))
        except (TypeError, ValueError):
            return
    def set_trajectory_smoothing(self, frames: int) -> None:
        """Average each frame with its neighbours over a window of *frames*.

        A trajectory sampled often enough to be smooth in time is rarely smooth
        to *look* at: thermal motion moves every atom a little in every frame,
        so the picture jitters even when nothing is happening. A running mean
        over a few frames removes that without touching the slower motion, which
        is what anyone is watching for.

        The average is over the **stored** frames around the one shown, centred,
        and it never changes which frame is current -- only what is drawn -- so
        measurements, exports and the frame number all continue to mean what
        they say.

        Parameters
        ----------
        frames : int
            Window width in frames. ``0`` or ``1`` shows the trajectory as
            recorded; larger values average more and lag more.
        """
        self._trajectory_smoothing = max(0, int(frames))
        try:
            state = self._get_active_state()
            self._select_state_frame(state, getattr(state, "active_frame", 0))
            self.update_view()
        except Exception:
            logger.debug("chimol: could not re-apply smoothing", exc_info=True)
    def get_trajectory_smoothing(self) -> int:
        """The smoothing window in frames; 0 or 1 means none."""
        return int(getattr(self, "_trajectory_smoothing", 0))
    def set_frame_step(self, step: int) -> None:
        """How many frames playback advances per step.

        This is the same setting the ``mplay`` command drives, so the control
        beside the slider and the command line cannot disagree about it. It
        *skips* frames rather than averaging them -- the two knobs answer
        different questions, and a long trajectory usually wants both: step to
        cover it in reasonable time, smoothing to stop it shimmering.

        Parameters
        ----------
        step : int
            Frames per step; at least 1.
        """
        self.movie_step = max(1, int(step))
    def get_frame_step(self) -> float:
        """Frames advanced per playback step.

        ``mplay 0.5`` plays half a frame per step, so this can be below 1.
        """
        step = float(getattr(self, "movie_step", 1.0) or 1.0)
        return step if step > 0 else 1.0
    def _select_state_frame(
        self,
        state: _MolViewObjectState,
        index: int,
    ) -> int:
        """Select one trajectory frame and expose it as render geometry.

        Chimol stores trajectories in ``state.frames`` but all render paths
        consume ``state.coords`` / ``state.all_atom_coords``. Keeping that
        derived state in one place prevents accidental rendering of the whole
        ``(T, N, 3)`` trajectory array.
        """
        frames = getattr(state, "frames", None)
        if frames is None:
            return 0
        try:
            arr = np.asarray(frames, dtype=float)
        except Exception:
            return 0
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] == 0:
            return 0

        n_frames = int(arr.shape[0])
        idx, blend, next_idx = _frame_blend(index, n_frames)
        if blend > 0.0:
            # Between two stored frames: straight-line interpolation of every
            # atom. Motion between saved frames is not linear in truth, but over
            # one frame's worth of it the error is far smaller than the jump the
            # eye sees without it -- and it lets playback be smooth without
            # storing, or recomputing, more frames than there are.
            frame = (1.0 - blend) * arr[idx] + blend * arr[next_idx]
        else:
            frame = np.asarray(arr[idx], dtype=float)

        # `getattr` rather than `self.`: `_select_state_frame` is also driven
        # unbound (`Viewer._select_state_frame(None, state, i)`) by tests that
        # exercise the frame maths without building a widget.
        # The render array is centred and scaled, so the box has to be scaled
        # with it or the minimum image is computed against the wrong size.
        cell = getattr(state, "cell", None)
        scaled_cell = None
        if cell is not None:
            try:
                factor = float(getattr(self, "_scale_factor", 1.0)) or 1.0
                scaled_cell = (np.asarray(cell[0], dtype=float) * factor, cell[1])
            except Exception:  # noqa: BLE001
                scaled_cell = None
        frame = _smooth_frame(
            arr, idx, frame, getattr(self, "_trajectory_smoothing", 0), scaled_cell
        )

        state.active_frame = idx
        state.frame_position = float(idx) + blend
        _publish_frame_cell(state, idx)
        # Coordinate-only trajectories should not leave stale all-atom data in
        # atom rendering paths. Reuse all-atom coords only when dimensions match.
        all_atom_coords = getattr(state, "all_atom_coords", None)
        frame_matches_all_atoms = False
        if all_atom_coords is None:
            state.all_atom_coords = frame
        else:
            try:
                all_atom_arr = np.asarray(all_atom_coords)
                if all_atom_arr.ndim == 2 and all_atom_arr.shape == frame.shape:
                    state.all_atom_coords = frame
                    frame_matches_all_atoms = True
                elif all_atom_arr.ndim == 3 and all_atom_arr.shape[1:] == frame.shape:
                    state.all_atom_coords = np.asarray(all_atom_arr[idx], dtype=float)
                    frame_matches_all_atoms = True
                else:
                    state.all_atom_coords = frame
            except Exception:
                state.all_atom_coords = frame

        if state.atoms is not None and not frame_matches_all_atoms:
            try:
                atoms_xyz = np.asarray(state.atoms["xyz"], dtype=float)
                if atoms_xyz.shape != frame.shape:
                    state.atoms = None
                    state.all_atom_res_ids = None
                    state.all_atom_radii = None
                    state.bond_pairs = None
                    if state.residue_ids is not None and len(state.residue_ids) != frame.shape[0]:
                        state.residue_ids = None
                        state.residue_names = None
                        state.residue_oneletter = None
                        state.residue_chain_ids = None
                        state.secondary_structure = None
                        state.trace_ups = None
            except Exception:
                state.atoms = None
                state.all_atom_res_ids = None
                state.all_atom_radii = None
                state.bond_pairs = None
                if state.residue_ids is not None and len(state.residue_ids) != frame.shape[0]:
                    state.residue_ids = None
                    state.residue_names = None
                    state.residue_oneletter = None
                    state.residue_chain_ids = None
                    state.secondary_structure = None
                    state.trace_ups = None

        # All-atom frames: set_frames already re-centered and scaled them.
        # Extract the CA trace so residue-level rendering (cartoon, trace,
        # labels) stays intact. Always replace state.coords; frames usually
        # have the same shape, so a shape-change guard would keep rendering
        # the first conformation while only all-atom overlays move.
        selected_coords = None
        if frame_matches_all_atoms and state.residue_ids is not None:
            try:
                ca_idx = _ca_indices_for(state)
                if ca_idx is not None and len(ca_idx) > 0 and ca_idx.max() < frame.shape[0]:
                    ca_coords = frame[ca_idx]
                    if ca_coords.shape[0] == len(state.residue_ids):
                        selected_coords = ca_coords
            except Exception:
                pass
        if selected_coords is None:
            selected_coords = frame
        state.coords = selected_coords

        # Sync atoms["xyz"] to the raw (unscaled) frame coordinates so that
        # _build_trace_ups uses the current backbone geometry rather than the
        # stale coordinates from the initial add_structure call.  Without this,
        # the ribbon normals (C→O vectors) are frozen at the starting
        # conformation and the cartoon appears twisted/tangled as the MC moves
        # the backbone.
        # Residue ids are *not* required here. They were, because this started
        # life as a fix for cartoon ribbon normals -- but `atoms["xyz"]` is what
        # `zoom`, `distance` and `select ... within` read, so an object with
        # atoms and no residues had every measurement silently frozen at the
        # first frame while the picture moved. Only the backbone map, below,
        # genuinely needs residues.
        if frame_matches_all_atoms and state.atoms is not None:
            try:
                frames_raw = getattr(state, "frames_raw", None)
                if frames_raw is not None:
                    raw_arr = np.asarray(frames_raw, dtype=float)
                    if raw_arr.ndim == 3 and raw_arr.shape[0] > idx and raw_arr.shape[1:] == frame.shape:
                        # Interpolated exactly like the render coordinates were.
                        # Taking the floor frame here instead would orient the
                        # ribbon from one frame while drawing it at another.
                        raw_blend = float(getattr(state, "frame_position", idx)) - idx
                        if raw_blend > 0.0 and raw_arr.shape[0] > idx + 1:
                            raw_frame = (
                                (1.0 - raw_blend) * raw_arr[idx]
                                + raw_blend * raw_arr[idx + 1]
                            )
                        else:
                            raw_frame = raw_arr[idx]
                        # ...and **smoothed** exactly like them too. The comment
                        # above claimed this was already the case, and the
                        # interpolation matched while the averaging did not:
                        # `frame` above goes through `_smooth_frame`, these
                        # coordinates did not.
                        #
                        # These are what `_build_trace_ups` orients the ribbon
                        # from. So with `Avg` on, the cartoon's *path* was
                        # averaged and its *twist* was not -- the ribbon kept
                        # every frame's jitter in the one degree of freedom the
                        # eye reads as flicker, and turning averaging up did
                        # nothing about it.
                        raw_frame = _smooth_frame(
                            raw_arr,
                            idx,
                            raw_frame,
                            getattr(self, "_trajectory_smoothing", 0),
                            # Unscaled here: `frames_raw` is in the file's own
                            # units, and so is the box.
                            getattr(state, "cell", None),
                        )
                    else:
                        raw_frame = None
                else:
                    raw_frame = None
                if raw_frame is not None and raw_frame.shape == state.atoms["xyz"].shape:
                    state.atoms = state.atoms.copy()
                    state.atoms["xyz"] = raw_frame
                    # Only ``xyz`` changed, so which atom is which residue's
                    # backbone N/C/O is still true. Rebuilding that map was the
                    # single most expensive part of a frame change -- it costs
                    # ``n_res * n_atoms`` comparisons and a full string
                    # conversion of every atom name.
                    if state.residue_ids is not None:
                        if state.backbone_map is None:
                            state.backbone_map = backbone_index_map(
                                state.atoms,
                                state.residue_ids,
                                state.residue_chain_ids,
                            )
                        state.trace_ups = _align_ups_to_previous(
                            _build_trace_ups(
                                state.atoms,
                                state.residue_ids,
                                selected_coords,
                                state.residue_chain_ids,
                                index_map=state.backbone_map,
                            ),
                            state.trace_ups,
                        )
            except Exception:
                pass

        # Whether the camera follows the frame. For a molecule that wanders
        # across a box, following its centroid is what keeps it in view; for
        # anything that *grows*, or that is attached to something, it slides the
        # scene out from under it -- playing the biofilm demo swung the scene
        # centre from 0 to -21 to +52 scene units and the radius from 174 to 88
        # to 137, so the substratum drifted about beneath a film that was
        # supposed to be growing off it. PyMOL never re-centres; this is
        # ChiMOL's, on by default because the molecular case is the common one.
        #
        # Read from the configuration *here*, where it is used, so that `set
        # movie_recenter, off` reaches an open viewer and there is no second
        # copy to leave stale.
        if bool((_DISPLAY_CONFIG.get("camera") or {}).get("recenter_on_frame", True)):
            try:
                center, radius = _compute_center_radius(
                    state.all_atom_coords
                    if frame_matches_all_atoms and state.all_atom_coords is not None
                    else state.coords
                )
                state.center = center
                state.radius = float(radius)
            except Exception:
                pass

        _apply_frame_appearance(state, idx, blend, next_idx)

        coords_len = state.coords.shape[0] if state.coords is not None else frame.shape[0]
        all_atom_len = (
            np.asarray(state.all_atom_coords).shape[0]
            if state.all_atom_coords is not None
            else coords_len
        )

        if state.cartoon_mask is None or len(state.cartoon_mask) != coords_len:
            state.cartoon_mask = np.ones(coords_len, dtype=bool)
        if state.ball_mask is None or len(state.ball_mask) not in (coords_len, all_atom_len):
            state.ball_mask = np.zeros(coords_len, dtype=bool)
        return idx
    def select_state_frame(self, state, frame) -> int:
        """Show *frame* of a multi-state object *state*; returns the frame index chosen."""
        return self._select_state_frame(state, frame)
    def _apply_frame_states(self) -> None:
        """Update scene objects based on the current frame position."""
        # For objects with 'frames' coordinate sets, update their active_frame
        position = float(getattr(self, "_frame_position", self._current_frame))
        from ...render.vol import is_vol_view  # noqa: PLC0415

        for entry in self.objects.values():
            state = entry.state
            if state.frames is not None and state.frames.ndim == 3:
                # If the object has frames, map the global timeline to its states.
                # Simplest mapping: state_idx = global_idx % n_states
                n_states = state.frames.shape[0]
                # Modulo on the *fractional* position, so interpolation survives
                # the wrap instead of snapping to a whole frame at the seam.
                self._select_state_frame(state, position % n_states)
            # A time-series volume steps its timepoint on the same clock
            #: the container's tiles for (c, t) are a table
            # lookup away, so a step is a re-selection, never a re-read.
            view = getattr(state, "volume", None)
            if is_vol_view(view):
                n_t = int(getattr(view.index, "n_t", 1))
                if n_t > 1:
                    view.time = int(position) % n_t
    def set_frames(
        self,
        frames: np.ndarray,
        *,
        object_id: str | None = None,
        active_frame: int | None = None,
        share_frame_with: str | None = None,
        cell=None,
    ) -> None:
        """Attach a trajectory to an object.

        Parameters
        ----------
        frames : numpy.ndarray
            ``(T, N, 3)`` raw coordinates.
        object_id : str, optional
            Which object. The active one by default.
        active_frame : int, optional
            Which frame to show.
        share_frame_with : str, optional
            Put the frames in **another object's** render frame instead of
            centring them on themselves. An object built beside an existing one
            -- a mutation preview, a docked copy -- has to be drawn where it
            belongs relative to that one, and centring it on its own centroid
            puts a fourteen-atom residue at the middle of the scene. The
            stored raw coordinates are untouched, as in :meth:`reframe_to`;
            only the render arrays move.
        """
        arr = np.asarray(frames, dtype=float)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("frames must have shape (T, N, 3)")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("frames must contain at least one frame and one point")

        flat = arr.reshape(-1, 3)
        center, radius = _compute_center_radius(flat)
        center, radius = self._adopt_scene_frame(flat, center, radius)
        if share_frame_with:
            borrowed = self.object_raw_center(share_frame_with)
            if borrowed is not None:
                center = np.asarray(borrowed, dtype=float).reshape(3)
        scale = float(self._scale_factor)
        arr_scaled = (arr - center) * scale

        with self.activate_object(object_id):
            state = self._get_active_state()
            state.frames = arr_scaled
            state.frames_raw = arr
            # ``(lengths, angles)`` per frame, in the file's own units, or
            # ``None``. Kept unscaled beside ``frames_raw``, which is what the
            # minimum-image averaging works in.
            state.cell = cell
            idx = 0 if active_frame is None else int(active_frame)
            idx = self._select_state_frame(state, idx)
            self._center = np.zeros(3, dtype=float)
            self._radius = float(radius * scale)
            self._selected_residues = []
            if share_frame_with:
                # The object now lives in the other's frame, so its own record
                # of where the origin is has to say the same -- everything that
                # converts world coordinates for this object reads it.
                self._raw_center = np.asarray(center, dtype=float)
                # And its *scene* centre and radius are the parent's, not its
                # own. `update_view` averages the objects' centres to aim the
                # camera and takes the largest radius to frame it, so a
                # fourteen-atom object claiming the origin as its centre drags
                # the camera target halfway there and the clip slab with it --
                # the molecule goes dark and half of it is clipped away.
                parent = self.objects.get(share_frame_with)
                parent_state = getattr(parent, "state", None)
                if parent_state is not None:
                    if getattr(parent_state, "center", None) is not None:
                        self._center = np.asarray(parent_state.center, dtype=float)
                    if getattr(parent_state, "radius", None) is not None:
                        self._radius = float(parent_state.radius)
            # Keep the global timeline in sync with the new trajectory so
            # ``set_current_frame`` / ``get_total_frames`` reflect reality.
            self._total_frames = max(self._total_frames, int(arr.shape[0]))
            self._current_frame = idx
            if self._current_frame >= self._total_frames:
                self._current_frame = self._total_frames - 1
            try:
                self.update_view()
            except Exception:
                pass
    def append_frame(self, frame: np.ndarray, *, object_id: str | None = None) -> int:
        """Append one raw coordinate frame to an object's trajectory.

        Parameters
        ----------
        frame : np.ndarray
            Coordinate array with shape ``(N, 3)`` in Angstrom.
        object_id : str, optional
            Object to update. The active object is used by default.

        Returns
        -------
        int
            Number of frames after appending.
        """
        arr = np.asarray(frame, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("frame must have shape (N, 3)")
        with self.activate_object(object_id):
            state = self._get_active_state()
            raw = getattr(state, "frames_raw", None)
            if raw is None:
                frames = arr[np.newaxis, :, :]
            else:
                raw_arr = np.asarray(raw, dtype=float)
                if raw_arr.ndim != 3 or raw_arr.shape[1:] != arr.shape:
                    raise ValueError("frame shape does not match existing trajectory")
                frames = np.concatenate([raw_arr, arr[np.newaxis, :, :]], axis=0)
        self.set_frames(frames, object_id=object_id)
        self.set_active_frame(frames.shape[0] - 1, object_id=object_id)
        return int(frames.shape[0])
    def set_active_frame(self, index: int, *, object_id: str | None = None) -> None:
        with self.activate_object(object_id):
            state = self._get_active_state()
            frames = getattr(state, "frames", None)
            if frames is None:
                return
            try:
                arr = np.asarray(frames, dtype=float)
            except Exception:
                return
            if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] == 0:
                return
            n_frames = arr.shape[0]
            # A fractional position is legitimate: it means "between these two
            # frames", and `_select_state_frame` interpolates there.
            idx, _blend, _next = _frame_blend(index, n_frames)
            self._note_frame_change()
            self._select_state_frame(state, index)
            # Keep ``_total_frames`` consistent with the trajectory length
            # so the public ``get_total_frames`` / ``set_current_frame`` API
            # behaves correctly for externally attached frames.
            self._total_frames = max(self._total_frames, n_frames)
            self._current_frame = idx
            if self._current_frame >= self._total_frames:
                self._current_frame = self._total_frames - 1
            try:
                self.update_view()
            except Exception:
                pass
            self._frame_change_done()
    def get_frame_count(self, object_id: str | None = None) -> int:
        with self.activate_object(object_id):
            state = self._get_active_state()
            frames = getattr(state, "frames", None)
            if frames is None:
                return 0
            try:
                arr = np.asarray(frames, dtype=float)
            except Exception:
                return 0
            if arr.ndim != 3 or arr.shape[2] != 3:
                return 0
            return int(arr.shape[0])
    def get_active_frame_index(self, object_id: str | None = None) -> int:
        with self.activate_object(object_id):
            state = self._get_active_state()
            try:
                idx = int(getattr(state, "active_frame", 0))
            except Exception:
                idx = 0
            frames = getattr(state, "frames", None)
            if frames is None:
                return 0
            try:
                n = int(np.asarray(frames).shape[0])
            except Exception:
                return max(idx, 0)
            if n <= 0:
                return 0
            if idx < 0:
                idx = 0
            if idx >= n:
                idx = n - 1
            return idx
    def _note_frame_change(self) -> None:
        """Record a frame change and decide whether to bake occlusion for it.

        Baking ambient occlusion and cast shadows into the vertex colours costs
        more than everything else in a cartoon rebuild put together, and during
        playback it is wasted: the result is replaced before anyone can look at
        it. Skipping it while frames are arriving quickly is the same trade
        every viewer makes when you drag the mouse.

        The decision is made on the **pause** since the last frame was ready, not
        on a mode flag, so that a single frame change -- a headless render, one
        click of a frame spinner -- is never quietly downgraded. (From start to
        start, a computer that takes long for a frame would never be playing: it
        would bake every one and take longer still.) Only a frame that follows
        hard on the heels of another skips the bake, and a settle timer restores
        full quality once the scrubbing stops, so what you end up looking at is
        always the good version.
        """
        now = time.perf_counter()
        previous = getattr(self, "_last_frame_change", None)
        self._last_frame_change = now
        self._draft_quality = (
            previous is not None and (now - previous) < self._SCRUB_INTERVAL_S
        )
        if not self._draft_quality:
            return
        self._bake_when_settled()
    def _frame_change_done(self) -> None:
        """The frame is ready: the pause to the next one, and to the good picture, starts here."""
        self._last_frame_change = time.perf_counter()
        if self._draft_quality:
            self._bake_when_settled()
    def _bake_when_settled(self) -> None:
        try:
            timer = getattr(self, "_settle_timer", None)
            if timer is None:
                timer = self.timer_class(self)
                timer.setSingleShot(True)
                timer.timeout.connect(self._bake_after_settling)
                self._settle_timer = timer
            timer.start(self._SETTLE_MS)
        except Exception:
            # No event loop to settle into (headless stepping). Leave the flag
            # to the rate test alone -- the next unhurried frame bakes anyway.
            logger.debug("chimol: no settle timer available", exc_info=True)
    def begin_scrub(self) -> None:
        """Declare that redraws are about to arrive faster than anyone can look.

        :meth:`_note_frame_change` decides this from the *rate* of frame
        changes, which cannot help a caller whose own updates are slow because
        the bake is what makes them slow -- stepping a rotamer took a second,
        so no two steps ever arrived close enough together to count as
        scrubbing, and every one of them paid for an ambient-occlusion bake of
        a molecule that had not moved. A caller that knows it is scrubbing says
        so, and the same settle timer restores full quality when it stops.
        """
        self._draft_quality = True
        self._last_frame_change = time.perf_counter()
        self._bake_when_settled()
    def end_scrub(self) -> None:
        """Leave draft quality now: the next redraw is full quality."""
        self._draft_quality = False
        self._last_frame_change = None
    def _bake_after_settling(self) -> None:
        """Redraw at full quality once the frame has stopped changing."""
        if not getattr(self, "_draft_quality", False):
            return
        self._draft_quality = False
        self._last_frame_change = None
        try:
            self.update_view()
        except Exception:
            logger.warning("chimol: full-quality redraw failed", exc_info=True)
