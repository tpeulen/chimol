"""``reset_session``: the viewer forgets the session, one owner at a time.

Why this is a method of the viewer rather than a list in ``reinitialize``
-----------------------------------------------------------------------
``reinitialize`` is "make this viewer what a fresh one is", and it used to be
written as an inventory: delete the objects, then put back these eight display
flags, then the lighting overrides, then the camera, then the chrome flags --
and, as each thing was found still standing afterwards, another line. The
report that followed each round was always the same shape ("some parts reinit
but not all"), because an inventory kept by the *caller* is a list of what
somebody remembered, and every new panel, plugin or clock is a thing nobody
remembered yet.

So the knowledge moves to the owners. Each store resets **itself** --
:meth:`chimol.core.services.playback.Playback.reset`,
:meth:`chimol.ui.gui.InternalGui.reset_session`, the wizard's own ``finish`` --
and this walks that short list of owners. A store that appears here does so
because it *is* an owner, not because a symptom was reported; a panel does not
appear at all, because the chrome owns its windows and a plugin's panel is one
of them.

The last step is a ``session.reset`` on the event bus, which is how anything
that is not one of the viewer's own stores -- a plugin holding a cache, a host
holding a path -- hears about it without this file naming it.
"""
from __future__ import annotations

from ._common import REPRESENTATIONS, np  # noqa: F401 - the mixins share one module level
from ._surface import Base

__all__ = ["SessionMixin"]

#: The bus topic. Published *after* the viewer's own stores are clear, so a
#: listener sees an empty viewer rather than one mid-teardown.
SESSION_RESET = "session.reset"


class SessionMixin(Base):
    """What a viewer forgets when it is reinitialised."""

    def reset_session(self, *, keep_objects: bool = False) -> None:
        """Return to the state a freshly started viewer is in.

        Parameters
        ----------
        keep_objects : bool, optional
            Leave what is loaded alone and reset everything around it -- what
            ``reinitialize settings`` means. The default clears the scene too.

        Notes
        -----
        Order matters in one place: what is *running* stops before what it runs
        on is deleted, so a movie does not advance into a half-emptied scene
        and a wizard does not pick at atoms that are being removed.
        """
        self._stop_running_things()
        if not keep_objects:
            # Before the objects go: a selection is *of* something, and the
            # viewer answers "no active object" to anything asked of an empty
            # one -- which is how a reset that cleared the selection last threw
            # half-way and left the panels it had not reached still open.
            self._forget_selection()
            self.remove_all_objects()
        self._reset_display_state()
        gui = self.gui
        reset = getattr(gui, "reset_session", None)
        if callable(reset):
            try:
                reset()
            except Exception:  # noqa: BLE001 - a chrome that will not reset is not fatal
                self._log_reset_failure("chrome")
        bus = getattr(self, "bus", None)
        if bus is not None:
            try:
                bus.publish(SESSION_RESET, {"viewer": self})
            except Exception:  # noqa: BLE001 - one listener must not stop the reset
                self._log_reset_failure("session.reset listeners")
        redraw = getattr(self, "request_chrome_redraw", None)
        if callable(redraw):
            try:
                redraw()      # the chrome changed shape; it has to be rebuilt
            except Exception:  # noqa: BLE001
                self._log_reset_failure("chrome redraw")

    # -- the owners --------------------------------------------------------- #

    def _stop_running_things(self) -> None:
        """Stop the clock and end the wizard -- before anything is deleted."""
        playback = getattr(self, "playback", None)
        reset = getattr(playback, "reset", None)
        if callable(reset):
            try:
                reset()
            except Exception:  # noqa: BLE001
                self._log_reset_failure("playback")
        self.movie_step = 1.0
        self.movie_interpolate = 1

        running = getattr(self, "wizard", None)
        if running is not None:
            cmd = getattr(self, "cmd", None)
            try:
                running.finish(cmd, self, keep=False)
            except Exception:  # noqa: BLE001 - a wizard that will not finish still goes
                self.wizard = None

    def _forget_selection(self) -> None:
        """Drop what is selected and picked, while there is still something to drop."""
        for method, args in (("set_selected_residues", ([],)),
                             ("set_selected_atoms", ([],)),
                             ("clear_measurements", ())):
            call = getattr(self, method, None)
            if not callable(call):
                continue
            try:
                call(*args)
            except Exception:  # noqa: BLE001 - nothing selected is the same answer
                self._log_reset_failure(method)

    def remove_all_objects(self) -> int:
        """Delete every object. Returns how many went.

        The viewer's own door for "empty this". ``delete all`` keeps its own
        loop because it reports each name as it goes; this one is silent and
        forgiving, which is what a reset wants -- an object that removes
        another as a side effect (a dye takes its mean bead with it) leaves an
        id in the snapshot that is already gone, and that is the delete
        succeeding rather than failing.
        """
        removed = 0
        for object_id in [str(oid) for oid, _entry in list(self.objects.items())]:
            if object_id not in self.objects:
                continue
            try:
                self.remove_object(object_id)
                removed += 1
            except Exception:  # noqa: BLE001 - one bad object is not the rest
                self._log_reset_failure(f"object {object_id}")
        return removed

    def _reset_display_state(self) -> None:
        """Representations, colours, the camera, and the renderer's overrides.

        The representations come from the registry, which already records what
        each one starts as. A hand-written table stood here instead -- eight
        setter names and their startup values, introduced as "a table, because
        a loop over a table cannot forget one" -- and it had forgotten three:
        ``lines``, ``nonbonded`` and ``labels`` were registered afterwards and
        nobody added them, so a reset left them exactly as the last session had
        them. A table beside the registry is a list that can disagree with it;
        reading the registry is the only spelling that cannot.
        """
        with self.suspend_updates():          # every representation, one scene
            for spec in REPRESENTATIONS.specs():
                if not spec.setter:
                    continue
                try:
                    self.set_representation_visible(
                        spec.name, spec.default_visible, every_object=True
                    )
                except Exception:  # noqa: BLE001
                    self._log_reset_failure(f"representation {spec.name}")
        for method, args in (("clear_color_overrides", ()),
                             ("set_color_mode", ("by_sequence",))):
            call = getattr(self, method, None)
            if callable(call):
                try:
                    call(*args)
                except Exception:  # noqa: BLE001
                    self._log_reset_failure(method)

        renderer = self.renderer
        overrides = getattr(renderer, "_lighting_overrides", None)
        if isinstance(overrides, dict):
            # `lighting soft` writes a layer that shadows the config-derived
            # rig, so a preset outlives a settings restore unless it is dropped.
            overrides.clear()
        # Restored, not re-framed: `reset_view` frames on what is loaded, and
        # by here nothing is -- an emptied viewer kept the distance of the
        # molecule that had just been deleted.
        restore = getattr(renderer, "restore_camera_baseline", None)
        if callable(restore):
            try:
                restore()
            except Exception:  # noqa: BLE001
                self._log_reset_failure("camera baseline")

    def _log_reset_failure(self, what: str) -> None:
        """One place for "this store would not reset", so a reset never raises."""
        import logging  # noqa: PLC0415

        logging.getLogger(__name__).debug("reset_session: %s refused", what, exc_info=True)
