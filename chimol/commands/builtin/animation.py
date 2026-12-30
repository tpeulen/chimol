from __future__ import annotations

import numpy as np

from chimol.i18n import tr

from ..base import BaseCmd
from ..registry import command


class AnimationMixin(BaseCmd):
    """Timeline control and keyframe animation commands."""

    @command("count_states", aliases=("count_frames",))
    def count_states(self, selection: str = "all") -> int:
        """How many coordinate states an object has (PyMOL ``count_states``).

        Parameters
        ----------
        selection : str, optional
            Object to ask about.

        Returns
        -------
        int
            The number of states; 1 for a static structure.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return 0
        try:
            obj_id, _name, _mask = self._resolve_selection_to_atom_mask(
                viewer, selection or "all"
            )
        except Exception:
            # A coarse-grained object has no atoms to select over; the question
            # "how many states" is still meaningful.
            obj_id = viewer.get_active_object_id()
        state = getattr(viewer.objects.get(obj_id), "state", None)
        frames = getattr(state, "frames_raw", None)
        if frames is None:
            frames = getattr(state, "frames", None)
        return 1 if frames is None else int(np.asarray(frames).shape[0])

    @command("get_state")
    def get_state(self) -> int:
        """The state currently displayed, 1-based (PyMOL ``get_state``)."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return 0
        return int(viewer.get_current_frame()) + 1

    @command("intra_fit")
    def intra_fit(self, selection: str = "all", state: str = "1") -> None:
        """Fit every state of an object onto one of them (PyMOL ``intra_fit``).

        The command that makes a trajectory watchable: without it a movie shows
        the molecule tumbling through the box, and the internal motion -- which
        is the thing being looked at -- is buried under rigid-body drift.

        Parameters
        ----------
        selection : str, optional
            Atoms to fit **on**. The whole object moves; only these decide the
            superposition, so ``intra_fit polymer and name CA`` fits on the
            backbone and lets side chains and ligands move freely.
        state : str, optional
            The state to fit onto, 1-based.
        """
        self._intra_superpose(selection, state, report_only=False)

    @command("intra_rms")
    def intra_rms(self, selection: str = "all", state: str = "1") -> list:
        """RMS of every state against one, **without** moving anything.

        PyMOL's ``intra_rms``: the measurement half of ``intra_fit``. Useful for
        finding where in a trajectory something happens.

        Returns
        -------
        list of float
            One RMS per state, in Angstrom; the reference state reads 0.
        """
        return self._intra_superpose(selection, state, report_only=True) or []

    def _intra_superpose(
        self, selection: str, state: str, *, report_only: bool
    ) -> list | None:
        """Shared body: Kabsch-fit every state onto the reference.

        Fitting and measuring differ only in whether the result is written back,
        so they share this rather than growing two implementations that drift.
        """
        verb = "intra_rms" if report_only else "intra_fit"
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return None
        try:
            reference_index = int(str(state).strip() or 1) - 1
        except ValueError:
            self._emit_error(tr("{verb}: state must be a whole number").format(verb=verb))
            return None

        # A coarse-grained model -- which is what chisurf's modelling produces --
        # has coordinates and no atom array, so the selection machinery has
        # nothing to resolve against. Fall back to "every point" rather than
        # refusing: a bead trajectory is exactly the case these commands are
        # wanted for, and `intra_fit` on it is well defined.
        obj_id = obj_name = None
        mask = None
        try:
            obj_id, obj_name, mask = self._resolve_selection_to_atom_mask(
                viewer, selection or "all"
            )
        except Exception as exc:
            if str(selection or "all").strip().lower() not in ("", "all", "*"):
                self._emit_error(f"{verb}: {exc}")
                return None
        if obj_id is None:
            obj_id = viewer.get_active_object_id()
            entry_now = viewer.objects.get(obj_id)
            obj_name = getattr(entry_now, "name", str(obj_id))

        entry = viewer.objects.get(obj_id)
        state_obj = getattr(entry, "state", None)
        frames = getattr(state_obj, "frames_raw", None)
        if frames is None:
            self._emit_error(
                tr("{verb}: {obj_name} has a single state; there is nothing to fit").format(verb=verb, obj_name=obj_name)
            )
            return None

        frames = np.asarray(frames, dtype=float)
        n_states = frames.shape[0]
        if not (0 <= reference_index < n_states):
            self._emit_error(
                tr("{verb}: state {value} is outside 1..{n_states}").format(verb=verb, value=reference_index + 1, n_states=n_states)
            )
            return None

        n_points = int(frames.shape[1])
        if mask is None or np.asarray(mask).shape[0] != n_points:
            # No atom array, or a mask that does not describe these points:
            # fit on everything, which is the only well-defined choice.
            chosen = np.ones(n_points, dtype=bool)
        else:
            chosen = np.asarray(mask, dtype=bool)
        if int(chosen.sum()) < 3:
            self._emit_error(
                tr("{verb}: '{selection}' matched fewer than three points of {obj_name}; a superposition needs three").format(verb=verb, selection=selection, obj_name=obj_name)
            )
            return None

        reference = frames[reference_index][chosen]
        reference_centre = reference.mean(axis=0)
        reference_centred = reference - reference_centre

        rms_values: list[float] = []
        fitted = frames.copy()
        for index in range(n_states):
            moving = frames[index][chosen]
            centre = moving.mean(axis=0)
            rotation = _kabsch(moving - centre, reference_centred)
            aligned = (moving - centre) @ rotation.T
            difference = aligned - reference_centred
            rms_values.append(
                float(np.sqrt((difference * difference).sum() / difference.shape[0]))
            )
            if not report_only:
                fitted[index] = (frames[index] - centre) @ rotation.T + reference_centre

        if report_only:
            self._emit_message(
                tr("intra_rms: {n_states} states, max {max:.3f} A from state {value}").format(n_states=n_states, max=max(rms_values), value=reference_index + 1)
            )
            return rms_values

        try:
            viewer.set_frames(fitted, object_id=obj_id)
        except Exception as exc:
            self._emit_error(tr("intra_fit: could not store the result: {exc}").format(exc=exc))
            return None
        self._emit_message(
            tr("intra_fit: {n_states} states fitted on {sum} atoms of {obj_name}; max {max:.3f} A").format(n_states=n_states, sum=int(chosen.sum()), obj_name=obj_name, max=max(rms_values))
        )
        return rms_values

    @command("mset")
    def mset(self, *tokens: str) -> None:
        """Set the movie timeline length (e.g. ``mset 1 x100``)."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        args = list(tokens)
        if not args:
            self._emit_error(tr("Usage: mset specification"))
            return

        spec = " ".join(args).strip()
        # Simple parser for "1 x100" or just "100"
        try:
            if "x" in spec.lower():
                parts = spec.lower().split("x")
                count = int(parts[1].strip())
            else:
                count = int(spec)

            viewer.set_total_frames(count)
            self._emit_message(tr("Timeline set to {count} frames.").format(count=count))
        except Exception:
            self._emit_error(tr("Invalid mset specification: {spec}").format(spec=spec))

    @command("frame")
    def frame(self, frame: str = "") -> None:
        """Jump the movie timeline to a 1-based frame (also ``+N``/``-N``/``last``)."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        val = str(frame).strip()
        if not val:
            self._emit_error(tr("Usage: frame index"))
            return

        try:
            curr = viewer.get_current_frame()
            total = viewer.get_total_frames()

            val_l = val.lower()
            if val_l in {"last", "end"}:
                viewer.set_current_frame(total - 1)
            elif val.startswith("+"):
                viewer.set_current_frame((curr + int(val[1:])) % total)
            elif val.startswith("-"):
                viewer.set_current_frame((curr + int(val)) % total)
            else:
                frame_no = int(val)
                # Ensure 1-based to 0-based conversion and wrapping
                viewer.set_current_frame((frame_no - 1) % total)
        except Exception:
            self._emit_error(tr("Frame index must be an integer (e.g., 10, +1, -1)."))

    @command("mplay")
    def mplay(self, step: str = "", fps: str = "") -> None:
        """Start movie playback (~30 fps).

        ``mplay`` alone behaves as PyMOL's does. The two optional arguments are
        additions: ``mplay 5`` advances five trajectory frames per displayed
        step, and ``mplay 5, 60`` also asks for 60 steps a second.

        A step larger than one is how a long trajectory is watched end to end
        without waiting -- and it pairs with ``minterpolate``, which fills the
        gap in with intermediate positions so a big step still moves smoothly
        rather than jumping.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        if step:
            try:
                value = float(step)
            except ValueError:
                self._emit_error(tr("mplay: step must be a number, not {step!r}").format(step=step))
                return
            if value <= 0:
                self._emit_error(tr("mplay: step must be greater than zero"))
                return
            viewer.movie_step = value

        interval = 33
        if fps:
            try:
                rate = float(fps)
            except ValueError:
                self._emit_error(tr("mplay: fps must be a number, not {fps!r}").format(fps=fps))
                return
            if rate <= 0:
                self._emit_error(tr("mplay: fps must be greater than zero"))
                return
            interval = max(1, int(round(1000.0 / rate)))

        viewer.playback.play(interval)
        detail = f" (step {viewer.movie_step:g}"
        sub = int(getattr(viewer, "movie_interpolate", 1) or 1)
        if sub > 1:
            detail += f", {sub} interpolated"
        detail += ")"
        self._emit_message(tr("Playing movie...{detail}").format(detail=detail))

    @command("minterpolate")
    def minterpolate(self, sub_steps: str = "") -> None:
        """Draw ``n`` interpolated positions between successive frames.

        ``minterpolate 4`` moves a quarter of a step at a time, straight-lining
        each atom between the two stored frames it lies between. ``minterpolate
        1`` turns it off; with no argument it reports the current setting.

        This is what makes a coarse ``mplay`` step look like motion instead of a
        slideshow -- and on a trajectory whose frames are far apart it is worth
        having even at step 1.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        if not sub_steps:
            self._emit_message(
                tr("minterpolate: {value}").format(value=int(getattr(viewer, 'movie_interpolate', 1) or 1))
            )
            return
        try:
            value = int(float(sub_steps))
        except ValueError:
            self._emit_error(
                tr("minterpolate: expected a whole number, not {sub_steps!r}").format(sub_steps=sub_steps)
            )
            return
        if value < 1:
            self._emit_error(tr("minterpolate: need at least 1 (1 means no interpolation)"))
            return
        viewer.movie_interpolate = value
        self._emit_message(
            tr("minterpolate: off") if value == 1
            else tr("minterpolate: {value} steps between frames").format(value=value)
        )

    @command("mpause")
    def mpause(self) -> None:
        """Pause movie playback."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        viewer.playback.pause()
        self._emit_message(tr("Movie paused."))

    @command("mstop")
    def mstop(self) -> None:
        """Stop playback and rewind to the first frame."""
        self.mpause()
        window, viewer = self._require_window_and_viewer()
        if viewer is not None:
            viewer.set_current_frame(0)

    @command("mdo", mode="raw1")
    def mdo(self, frame: str = "", command: str = "") -> None:
        """Attach a command to a movie frame (``mdo frame, command``)."""
        self._emit_error(tr("mdo is not yet implemented (deferred to Phase 5.2)"))

    @command("mview")
    def mview(self, *tokens: str) -> None:
        """Store/interpolate camera keyframes (``mview action [, target]``)."""
        self._emit_error(tr("mview (keyframes) is not yet implemented (deferred to Phase 5.2)"))

    @command("mclear")
    def mclear(self) -> None:
        """Clear all animation data."""
        window, viewer = self._require_window_and_viewer()
        if viewer is not None:
            viewer.playback.keyframes.clear()
            viewer.set_total_frames(1)
            self._emit_message(tr("Animation cleared."))



    # Rocking and full screen sit behind the buttons PyMOL puts at the right of
    # its movie transport -- `S`, `▼` and `F`. The first is the sequence, which
    # chimol already had as a setting; these two were missing, so those buttons
    # had nothing to call.

    #: Degrees either side of centre, and how far each step turns. PyMOL's
    #: ``rock`` sweeps 30 degrees by default (``movie.rock``'s ``angle``).
    ROCK_ANGLE = 30.0
    ROCK_STEP = 1.5

    @command("rock")
    def rock(self, mode: str = "") -> None:
        """Rock the view back and forth about the vertical axis.

        ``rock`` toggles; ``rock on`` / ``rock off`` are explicit. PyMOL's
        equivalent oscillates the camera rather than spinning it, which is what
        makes a shape readable without anyone touching the mouse -- a full spin
        keeps turning the far side towards you and reads as motion for its own
        sake.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        wanted = str(mode).strip().lower()
        running = bool(getattr(window, "_rock_timer", None))
        if wanted in ("on", "1", "true"):
            turn_on = True
        elif wanted in ("off", "0", "false"):
            turn_on = False
        elif wanted:
            self._emit_error(tr("rock: expected on or off"))
            return
        else:
            turn_on = not running

        if not turn_on:
            timer = getattr(window, "_rock_timer", None)
            if timer is not None:
                timer.stop()
                window._rock_timer = None
            self._emit_message(tr("rock: off"))
            return
        if running:
            return

        # Same reasoning as the playback timer above: the host decides what a
        # clock is.
        from ...core.toolkit import make_timer

        window._rock_phase = 0.0
        window._rock_direction = 1.0
        timer = make_timer(viewer)

        def step() -> None:
            phase = getattr(window, "_rock_phase", 0.0)
            direction = getattr(window, "_rock_direction", 1.0)
            if abs(phase) >= self.ROCK_ANGLE:
                direction = -direction
                window._rock_direction = direction
            window._rock_phase = phase + direction * self.ROCK_STEP
            try:
                viewer.turn("y", direction * self.ROCK_STEP)
            except Exception:
                timer.stop()
                window._rock_timer = None

        timer.timeout.connect(step)
        timer.start(33)                     # ~30 steps a second, as playback is
        window._rock_timer = timer
        self._emit_message(tr("rock: on"))

    @command("full_screen", aliases=("fullscreen",))
    def full_screen(self, toggle: str = "") -> None:
        """Toggle full screen (PyMOL's ``full_screen``)."""
        window, viewer = self._require_window_and_viewer()
        if window is None:
            return
        wanted = str(toggle).strip().lower()
        if wanted in ("on", "1", "true"):
            window.showFullScreen()
        elif wanted in ("off", "0", "false"):
            window.showNormal()
        elif wanted:
            self._emit_error(tr("full_screen: expected on or off"))
            return
        elif window.isFullScreen():
            window.showNormal()
        else:
            window.showFullScreen()
        self._emit_message(
            tr("full_screen: {value}").format(value='on' if window.isFullScreen() else 'off')
        )


def _kabsch(moving: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The rotation taking ``moving`` onto ``target``, both already centred.

    Kabsch by SVD, with the reflection guard: without correcting for a negative
    determinant the "best fit" can be a mirror image, which superposes the atoms
    beautifully and inverts the chirality of the molecule.
    """
    covariance = moving.T @ target
    u, _s, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, sign if sign else 1.0])
    return vt.T @ correction @ u.T
