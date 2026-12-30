"""``Capture``: which gesture owns the pointer, in one slot.

The chrome grew a flag per draggable thing -- ``_dragging_splitter``,
``_dragging_thumb``, ``_dragging_timeline``, ``_dragging_ui_scale``,
``_seq_drag``, ``_nerd_drag``, ``_window_drag``, ``_window_resize``,
``_window_body_drag``, ``_dragging_playback`` -- and three places that had to
agree about them: ``is_dragging`` (an OR of nine), ``drag`` (a ladder over the
same nine) and ``release`` (clearing all ten, in a different order). A gesture
missing from any one of the three reads as an unresponsive control, and both
BUG-001 and BUG-002 lived in that gap.

One slot instead: :class:`Capture` names the gesture and carries its payload,
``is_dragging`` is "is there one", and ``release`` is "there is not". The
flags stay as **properties** over the slot, so the fifty-odd call sites that
ask ``self._dragging_thumb`` keep working and cannot disagree with it.

This is the chrome-side half of what :mod:`emtk.router` does for a
toolkit-level control tree; the chrome moves onto that next.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
from ._surface import Base

__all__ = ["Capture", "CaptureMixin"]


@dataclass
class Capture:
    """The gesture holding the pointer: its *kind* and whatever it needs."""

    kind: str
    data: Any = None


class CaptureMixin(Base):
    """One capture slot, with the old flags as properties over it."""

    #: The gesture that owns the pointer, or ``None``.
    _capture: Optional[Capture] = None

    # -- the slot ---------------------------------------------------------- #
    def capture(self, kind: str, data: Any = None) -> None:
        """Give the pointer to *kind* (replacing any gesture already holding it)."""
        self._capture = Capture(kind, data)

    def captured(self, kind: str) -> bool:
        return self._capture is not None and self._capture.kind == kind

    def capture_data(self, kind: str) -> Any:
        return self._capture.data if self.captured(kind) else None

    def is_dragging(self) -> bool:
        """Whether a drag the panel owns is in progress."""
        return self._capture is not None

    def _clear_capture(self) -> None:
        self._capture = None

    # -- the old flags, as properties over the slot -------------------------- #
    @property
    def _dragging_splitter(self) -> bool:
        return self.captured("splitter")

    @_dragging_splitter.setter
    def _dragging_splitter(self, value: bool) -> None:
        self._set_flag("splitter", value)

    @property
    def _dragging_thumb(self) -> bool:
        return self.captured("thumb")

    @_dragging_thumb.setter
    def _dragging_thumb(self, value: bool) -> None:
        self._set_flag("thumb", value)

    @property
    def _dragging_timeline(self) -> bool:
        return self.captured("timeline")

    @_dragging_timeline.setter
    def _dragging_timeline(self, value: bool) -> None:
        self._set_flag("timeline", value)

    @property
    def _dragging_ui_scale(self) -> bool:
        return self.captured("ui_scale")

    @_dragging_ui_scale.setter
    def _dragging_ui_scale(self, value: bool) -> None:
        self._set_flag("ui_scale", value)

    @property
    def _seq_drag(self):
        return self.capture_data("sequence")

    @_seq_drag.setter
    def _seq_drag(self, value) -> None:
        self._set_payload("sequence", value)

    @property
    def _nerd_drag(self):
        return self.capture_data("nerd")

    @_nerd_drag.setter
    def _nerd_drag(self, value) -> None:
        self._set_payload("nerd", value)

    @property
    def _window_drag(self):
        return self.capture_data("window_move")

    @_window_drag.setter
    def _window_drag(self, value) -> None:
        self._set_payload("window_move", value)

    @property
    def _window_resize(self):
        return self.capture_data("window_resize")

    @_window_resize.setter
    def _window_resize(self, value) -> None:
        self._set_payload("window_resize", value)

    @property
    def _window_body_drag(self):
        return self.capture_data("window_body")

    @_window_body_drag.setter
    def _window_body_drag(self, value) -> None:
        self._set_payload("window_body", value)

    @property
    def _dragging_playback(self):
        return self.capture_data("playback")

    @_dragging_playback.setter
    def _dragging_playback(self, value) -> None:
        self._set_payload("playback", value)

    # -- helpers ------------------------------------------------------------- #
    def _set_flag(self, kind: str, value) -> None:
        if value:
            self.capture(kind)
        elif self.captured(kind):
            self._clear_capture()

    def _set_payload(self, kind: str, value) -> None:
        if value is not None:
            self.capture(kind, value)
        elif self.captured(kind):
            self._clear_capture()
