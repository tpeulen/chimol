"""``Playback``: the movie clock -- start, tick, stop -- owned by the viewer.

The loop used to be four private attributes the ``mplay`` command parked on
the viewer (``_animation_timer/_running/_busy/_interval``) and a tick method
on the command object. It is a service of the viewer: ``viewer.playback``.
The command layer says ``play(interval)`` / ``pause()``; the host's timer
calls :meth:`tick`.

Why single-shot, rescheduled after each frame rather than a repeating timer:
a repeating 33 ms timer driving a redraw that takes longer than 33 ms never
gives the event loop an idle moment -- the window stops answering the mouse
and looks hung. Asking for the next frame only once the last one is on
screen means playback runs at whatever rate the machine sustains and the UI
keeps its turn. The re-entrancy guard is for the same reason: a tick that
arrives while the previous redraw is running would recurse into the renderer.
"""
from __future__ import annotations

import logging
import time
from typing import Any

log = logging.getLogger(__name__)


class Playback:
    """The movie clock of one viewer."""

    def __init__(self, viewer: Any, timer_factory=None) -> None:
        self._viewer = viewer
        self._timer_factory = timer_factory
        self.timer = None            # created on first play; a host toolkit Timer
        self.running: bool = False
        self.busy: bool = False
        self.interval_ms: int = 33
        #: When the next step is due, on ``time.perf_counter``'s clock. Read by
        #: :meth:`pump`, which is how a host with no timer runs the movie.
        self._due_at: float = 0.0
        #: Camera keyframes (``mview``); kept here so ``mclear`` has one home.
        self.keyframes: dict[int, dict] = {}

    # -- control ------------------------------------------------------------ #
    def play(self, interval_ms: int) -> None:
        """Start (or re-time) playback at *interval_ms* between frames."""
        if self.timer is None:
            self.timer = self._make_timer()
            if self.timer is not None:
                self.timer.timeout.connect(self.tick)
        self.interval_ms = max(1, int(interval_ms))
        self.busy = False
        self.running = True
        self._due_at = time.perf_counter() + self.interval_ms / 1000.0
        if self.timer is not None:
            self.timer.setSingleShot(True)
            self.timer.start(self.interval_ms)

    def pause(self) -> None:
        """Stop the clock where it is -- and draw that frame at full quality.

        A playing movie draws draft frames (no occlusion bake, see
        :meth:`_advance`); the frame it stops on is the one people look at.
        """
        if self.timer is not None:
            self.timer.stop()
        was_running, self.running = self.running, False
        if was_running:
            viewer = self._viewer
            end = getattr(viewer, "end_scrub", None)
            if callable(end):
                end()
                try:
                    viewer.update_view()
                except Exception:  # noqa: BLE001 - a viewer without a scene has nothing to bake
                    pass

    def reset(self) -> None:
        """Stop, rewind, and forget the keyframes.

        What a *started* viewer's clock looks like. The command layer used to
        do this in pieces (pause here, rewind there, clear the keyframes in
        ``mclear``), which is how a ``reinitialize`` left a movie paused
        mid-trajectory with the old step size still set.
        """
        self.pause()
        self.keyframes.clear()
        self.interval_ms = 33
        self.busy = False
        self._due_at = 0.0
        try:
            self._viewer.set_frame_position(0.0)
        except Exception:  # noqa: BLE001 - a viewer with no frames is already at 0
            pass

    def pump(self, now: float | None = None) -> bool:
        """Advance if a step is due. Returns whether the movie moved.

        The other half of :meth:`tick`, for a host whose clock **is** its frame
        loop. A browser has no toolkit timer and no ``rendercanvas`` loop -- it
        draws from ``requestAnimationFrame`` -- so ``mplay`` there started a
        movie that never advanced a frame: the timer stand-in had nowhere to
        schedule itself and quietly did nothing. A host that draws in a loop
        calls this once per frame instead, and redraws when it returns ``True``.

        Safe to call on a viewer that is not playing, and safe to call
        alongside a real timer: whichever gets there first moves the clock on,
        and the other finds nothing due.
        """
        if not self.running or self.busy:
            return False
        now = time.perf_counter() if now is None else float(now)
        if now < self._due_at:
            return False
        self._due_at = now + self.interval_ms / 1000.0
        return self._advance()

    def _make_timer(self):
        if self._timer_factory is not None:
            return self._timer_factory()
        # Local: a clock is the one thing this needs from the toolkit, and a
        # module-scope import would make the whole core require a window system.
        from ..toolkit import make_timer  # noqa: PLC0415

        return make_timer(self._viewer)

    # -- the tick ------------------------------------------------------------ #
    def tick(self) -> None:
        """Advance one playback step, then schedule the next."""
        if not self.running or self.busy:
            return
        started = time.perf_counter()
        self._due_at = started + self.interval_ms / 1000.0
        self._advance()
        if not self.running or self.timer is None:
            return
        # Whatever is left of the frame's budget, and never zero -- a zero-delay
        # timer would monopolise the loop just as the repeating one did.
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.timer.start(max(1, int(round(self.interval_ms - elapsed_ms))))

    def _advance(self) -> bool:
        """One step of the movie. Returns whether the position moved."""
        viewer = self._viewer
        self.busy = True
        try:
            total = viewer.get_total_frames()
            if total <= 0:
                return False
            sub_steps = max(1, int(getattr(viewer, "movie_interpolate", 1) or 1))
            advance = float(getattr(viewer, "movie_step", 1.0) or 1.0) / sub_steps
            position = viewer.get_frame_position() + advance
            if position > total - 1:
                position = position % max(total - 1, 1e-9) if total > 1 else 0.0
            # A playing movie is a scrub, whatever its rate. The viewer decides
            # draft quality from how fast frames *arrive* -- which fails exactly
            # where the bake is slow: in a browser the occlusion bake made each
            # frame take ~0.8 s, so no two frames ever came close enough to
            # count as playback and every one of them baked again (1 frame/s,
            # the interface frozen between). Saying so skips the bake.
            scrub = getattr(viewer, "begin_scrub", None)
            if callable(scrub):
                scrub()
            viewer.set_frame_position(position)
            return True
        except Exception:  # noqa: BLE001 - a broken step must not spin the clock
            log.warning("chimol: playback step failed; stopping", exc_info=True)
            self.running = False
            return False
        finally:
            self.busy = False


__all__ = ["Playback"]
