"""InternalGui: the windows methods (a mixin; see gui.py).

The geometry of stickiness -- snapping to the viewport's edges and to other
windows, anchoring, which windows are stuck together and travel as a group,
and the layout file's JSON -- is :mod:`emtk.docking`'s; this mixin paints the
windows, hit-tests them and routes their input, and asks emtk where a dragged
window goes.
"""
from __future__ import annotations

from pathlib import Path

from emtk.docking import (
    WindowDrag,
    anchored_position,
    load_states,
    save_states,
)

from ._common import (  # noqa: F401
    ALIGN_LEFT,
    ALIGN_VCENTER,
    GuiWindow,
    Hit,
    Rect,
    SNAP_HINT_BAND,
    _WINDOW_BODY,
    _WINDOW_CLOSE,
    _WINDOW_COLLAPSE,
    _WINDOW_RESIZE,
    _WINDOW_TITLE,
    logger,
)

from emtk import boxes, style

from chimol.i18n import tr

from .. import palette, parts
from ._surface import Base

#: The fields worth remembering about a window. Size is restored for
#: resizable windows only -- an auto-sized panel's size is derived from its
#: content and restoring a stale one would fight the layout.
_STATE_FIELDS = ("x", "y", "w", "h", "visible", "collapsed", "anchor")


def window_state_path() -> Path | None:
    """Where the window layout lives: ``chimol_windows.json`` in the settings folder.

    ``~/.chisurf`` inside a ChiSurf install, ``~/.chimol`` standalone -- see
    :mod:`chimol.core.settings.dirs`.
    """
    from ...core.settings.dirs import settings_path  # noqa: PLC0415

    return settings_path("chimol_windows.json")


def _frame(rect) -> tuple:
    return (rect.x, rect.y, rect.w, rect.h)


class WindowsMixin(Base):
    def window_min_w(self, win) -> float:
        """The floor a resize or a restored layout may not take *win* below."""
        return max(float(getattr(win, "min_w", 0.0) or 0.0), self.WINDOW_MIN_W)
    def window_min_h(self, win) -> float:
        """The floor a resize or a restored layout may not take *win* below.

        Per window (`GuiWindow.min_h`), never lower than the framework's
        32-pixel floor -- so a panel that declares the height at which its
        controls still work cannot be dragged or restored below it, on any
        host, and a panel that declares nothing keeps ImGui's floor.
        """
        return max(float(getattr(win, "min_h", 0.0) or 0.0), self.WINDOW_MIN_H)
    def add_window(self, window: GuiWindow) -> GuiWindow:
        """Add or replace a window by key, on top. Returns it.

        A placement saved by a previous run is applied here, so every window
        comes back where the user left it -- including hidden, which is what
        makes closing a panel stick across restarts.
        """
        # Snapshot what the window was *authored* with, before a saved state
        # overwrites it. This is what `reset_windows` puts back, and it has to
        # be taken here because nothing else remembers it: the panels build
        # their window fresh each time, so the defaults live only in the call
        # that made it.
        if window.defaults is None:
            window.defaults = {
                "x": float(window.x), "y": float(window.y),
                "w": float(window.w), "h": float(window.h),
                "visible": bool(window.visible),
                "collapsed": bool(window.collapsed),
                "anchor": window.anchor,
            }
        self._apply_saved_state(window)
        if not window.desired_w:
            window.desired_w = float(window.w)
        if not window.desired_h:
            window.desired_h = float(window.h)
        self.windows = [w for w in self.windows if w.key != window.key]
        self.windows.append(window)
        return window
    def _apply_saved_state(self, window: GuiWindow) -> None:
        """Restore one window's remembered placement, if there is one."""
        saved = self._window_states.get(window.key)
        if not isinstance(saved, dict):
            return
        for field_name in ("x", "y"):
            if field_name in saved:
                try:
                    setattr(window, field_name, float(saved[field_name]))
                except (TypeError, ValueError):
                    pass
        if window.resizable:
            # A saved size below the window's own floor was never asked for:
            # it is what a narrow viewport squeezed the window to, saved by a
            # run that persisted the squeezed size. Restoring it opened the
            # labelling editor at 309 x 316 -- a ten-column table shown as
            # "Na. Str. Dy." -- so it is ignored and the authored size stands.
            floors = {"w": self.window_min_w(window), "h": self.window_min_h(window)}
            for field_name in ("w", "h"):
                if field_name in saved:
                    try:
                        value = float(saved[field_name])
                    except (TypeError, ValueError):
                        continue
                    if value + 0.5 >= floors[field_name]:
                        setattr(window, field_name, value)
        if "visible" in saved:
            window.visible = bool(saved["visible"])
        if "collapsed" in saved:
            window.collapsed = bool(saved["collapsed"])
        if "anchor" in saved:
            anchor = saved["anchor"]
            window.anchor = str(anchor) if anchor else None
    def enable_persistence(self) -> None:
        """Load saved window states and start saving changes.

        Called by the shipped application, deliberately not by the
        constructor: window states live beside the user's real settings, and
        every test that builds a bare panel would otherwise read -- and on the
        first drag, rewrite -- the preferences of whoever runs the suite.
        """
        self._window_states = load_states(window_state_path(), fields=_STATE_FIELDS)
        self._persist_enabled = True
        for win in self.windows:
            self._apply_saved_state(win)
    def persist_windows(self) -> None:
        """Save every window's placement for the next run, when enabled."""
        if not self._persist_enabled:
            return
        for win in self.windows:
            # The size the user asked for (`desired_*`), not the one the
            # layout squeezed it to for this viewport: a window narrowed by a
            # small window must come back full size in a large one.
            asked_w = float(win.desired_w or win.w) if win.resizable else float(win.w)
            asked_h = float(win.desired_h or win.h) if win.resizable else float(win.h)
            self._window_states[win.key] = {
                "x": float(win.x), "y": float(win.y),
                "w": asked_w, "h": asked_h,
                "visible": bool(win.visible),
                # A fold the layout made for a narrow viewport is not the user's choice.
                "collapsed": bool(win.collapsed) and not win.narrow_auto,
                "anchor": win.anchor,
            }
        save_states(self._window_states, window_state_path())
    def window(self, key: str) -> GuiWindow | None:
        """The window with *key*, or ``None``."""
        for win in self.windows:
            if win.key == key:
                return win
        return None
    def remove_window(self, key: str) -> bool:
        """Drop a window. Returns whether there was one."""
        before = len(self.windows)
        self.windows = [w for w in self.windows if w.key != key]
        return len(self.windows) != before
    def raise_window(self, key: str) -> None:
        """Bring a window to the front."""
        found = self.window(key)
        if found is None or self.windows[-1] is found:
            return
        self.windows = [w for w in self.windows if w is not found] + [found]
    def window_frame(self, win: GuiWindow) -> Rect:
        """The window's outline, collapsed to its title bar when folded."""
        height = self.WINDOW_TITLE_H if win.collapsed else max(
            win.h, self.WINDOW_TITLE_H
        )
        return Rect(win.x, win.y, win.w, height)
    def window_body(self, win: GuiWindow) -> Rect:
        """Where the contents go; empty while collapsed."""
        if win.collapsed:
            return Rect(0, 0, 0, 0)
        return Rect(
            win.x, win.y + self.WINDOW_TITLE_H,
            win.w, max(win.h - self.WINDOW_TITLE_H, 0.0),
        )
    def _toggle_collapse(self, win: GuiWindow) -> None:
        """Fold or unfold *win* by hand; a panel the user unfolds in a narrow viewport stays unfolded."""
        win.collapsed = not win.collapsed
        win.narrow_user = bool(win.narrow_auto or win.narrow_user) and not win.collapsed
        win.narrow_auto = False
    def layout_windows(self, width: int, height: int) -> None:
        """Keep every window inside the viewport, and no smaller than the floor.

        Clamped rather than free: a window dragged off the edge of a viewport
        that is then resized smaller is unreachable, and there is no window
        manager underneath to get it back.
        """
        if width <= 0 or height <= 0:
            # No viewport yet -- every window is created before the first frame
            # is laid out, and clamping against 0 collapses them all.
            return
        floor = float(height) - self._bottom_chrome_height()
        for win in self.windows:
            limits = self.NARROW_FOLDED.get(win.key)
            if limits is not None:
                narrow = width < limits[0] or height < limits[1]
                # A narrow viewport keeps the interface at its size and folds what it can do without, instead
                # of shrinking everything until it cannot be read: the user unfolds a panel when they want it.
                if narrow and not win.collapsed and not win.narrow_user:
                    win.collapsed, win.narrow_auto = True, True
                elif not narrow:
                    if win.narrow_auto:
                        win.collapsed = False
                    win.narrow_auto = win.narrow_user = False
            if win.resizable:
                # A user-sized window is restored from what it asked for, not
                # from what it was last squeezed to, so widening the viewport
                # gives the width back.
                if not win.desired_w:
                    win.desired_w = float(win.w)
                if not win.desired_h:
                    win.desired_h = float(win.h)
                win.w = float(win.desired_w)
                win.h = float(win.desired_h)
            # An auto-sized window (`resizable=False`) is measured from its
            # contents by `layout_block` / `layout_panel` every frame, and that
            # measurement is the authority -- restoring a remembered size here
            # overwrote it with the dataclass default, which drew the mouse
            # block's first row underneath its own title bar and made the mode
            # line unclickable.
            win.w = max(float(win.w), self.window_min_w(win))
            win.h = max(float(win.h), self.window_min_h(win))
            win.w = min(win.w, max(float(width) - 2 * self.MARGIN, self.WINDOW_MIN_W))
            if win.anchor:
                self._apply_window_anchor(win, width, height)
            frame = self.window_frame(win)
            # The bands a window may not land in: the menu bar, the toolbar and
            # the sequence strip along the top, and the prompt and status line
            # along the bottom. Only *anchored* windows respected the top band
            # (through `_apply_window_anchor`), so a window dragged upwards
            # parked its title bar under the menus -- where its own close box
            # and drag handle are unreachable, because the menu bar is hit-
            # tested first and takes the press.
            ceiling = self._top_chrome_height()
            win.x = min(max(float(win.x), 0.0), max(float(width) - frame.w, 0.0))
            win.y = min(
                max(float(win.y), ceiling),
                max(floor - frame.h, ceiling),
            )
    def _top_chrome_height(self) -> float:
        """Where the top-anchored windows begin: below the fixed top chrome.

        The menu bar, the toolbar and the sequence strip all live along the
        top edge; a window anchored "top-right" that ignored them would sit on
        the sequence it is not about.
        """
        top = float(self.menubar_height() + self.toolbar_height())
        if self.sequence_visible and self.sequences:
            try:
                top += float(self.sequence_height())
            except Exception:
                pass
        return top
    def _bottom_chrome_height(self) -> float:
        """Where the windows must stop: above the prompt and the status line.

        A window dragged over the command row hides the one place errors are
        reported, and one over the status line hides what the app is saying
        about itself -- so the band is out of bounds for windows the same way
        the top chrome is.
        """
        # The prompt and the status line **stack**; they do not overlap. This
        # took the `max` of the two and counted one row for whichever was
        # showing, so a window snapped to the bottom edge sat squarely on the
        # status line -- the one place the app reports what it just did.
        #
        # `command_area_height` is the authority for the prompt, because it
        # reserves the feedback log's rows as well: a prompt that has just
        # printed three lines is three rows taller than one that has not, and
        # a band measured at one row is wrong the moment anything is echoed.
        bottom = self.command_area_height()
        if self.status_visible and self.status_text:
            bottom += float(self.CMD_ROW_H)
        if bottom:
            bottom += 4.0        # a hair of air above the band
        return bottom
    def _apply_window_anchor(self, win: GuiWindow, width: int, height: int) -> None:
        """Glue an anchored window to its corner of this viewport."""
        if not win.anchor:
            return
        frame_h = self.WINDOW_TITLE_H if win.collapsed else win.h
        win.x, win.y = anchored_position(
            win.anchor, win.x, win.y, win.w, frame_h,
            float(width), float(height) - self._bottom_chrome_height(),
            self._top_chrome_height(),
        )
    def _window_hit(self, x: float, y: float) -> Hit | None:
        """What a press at ``(x, y)`` would do to a window, front to back."""
        if not self.draw_windows:
            return None
        for win in reversed(self.windows):
            if not win.visible:
                continue
            if self._window_suppressed(win):
                continue
            frame = self.window_frame(win)
            if win.resizable and not win.collapsed:
                grip = Rect(
                    frame.x + frame.w - self.WINDOW_GRIP,
                    frame.y + frame.h - self.WINDOW_GRIP,
                    self.WINDOW_GRIP + self.WINDOW_GRAB_PAD,
                    self.WINDOW_GRIP + self.WINDOW_GRAB_PAD,
                )
                if grip.contains(x, y):
                    return Hit("window", key=win.key, row=_WINDOW_RESIZE)
            if not frame.contains(x, y):
                continue
            if y <= frame.y + self.WINDOW_TITLE_H:
                right = frame.x + frame.w
                if win.closable and x >= right - self.WINDOW_TITLE_H:
                    return Hit("window", key=win.key, row=_WINDOW_CLOSE)
                if x <= frame.x + self.WINDOW_TITLE_H:
                    return Hit("window", key=win.key, row=_WINDOW_COLLAPSE)
                return Hit("window", key=win.key, row=_WINDOW_TITLE)
            if win.key == "objects":
                # The body is the object list; resolve its rows and buttons
                # here, where the window's z-order has already been decided --
                # falling through to the flat hit list let an overlapping
                # block eat the row underneath it on a small viewport.
                return self._panel_sub_hit(x, y)
            if win.key == "mouse":
                return self._block_sub_hit(x, y)
            return Hit("window", key=win.key, row=_WINDOW_BODY)
        return None
    def _window_frames(self, movable: bool = False) -> dict:
        """``{key: (x, y, w, h)}`` of the windows on duty -- what emtk snaps against.

        *movable* keeps only those a drag can carry along (a stuck group).
        """
        return {
            win.key: _frame(self.window_frame(win)) for win in self.windows
            if win.visible and not self._window_suppressed(win)
            and (win.movable or not movable)
        }
    def _window_suppressed(self, win: GuiWindow) -> bool:
        """Whether a window is off-duty in the current chrome mode.

        The object-list and mouse windows stand down when the panel column is
        docked (the column already shows their content) or when the panel as a
        whole is hidden (`internal_gui off` hides the reference chrome, and a
        floating copy of it defeats the point).
        """
        return win.key in ("objects", "mouse") and (self.docked or not self.visible)
    def _press_window(self, hit: Hit, x: float, y: float, double: bool,
                      right: bool = False) -> bool:
        """Apply a press that landed on a window."""
        win = self.window(hit.key)
        if win is None:
            return False
        self.raise_window(win.key)
        zone = hit.row
        if zone == _WINDOW_CLOSE:
            win.visible = False
            self.persist_windows()
            return True
        if zone == _WINDOW_COLLAPSE:
            self._toggle_collapse(win)
            self.persist_windows()
            return True
        if zone == _WINDOW_TITLE:
            if double:
                # ImGui folds on a double-click of the title bar, which is the
                # gesture people already try.
                self._toggle_collapse(win)
                return True
            if win.movable:
                self._window_drag = (win.key, x - win.x, y - win.y)
                # Windows that touch the dragged one move with it -- stuck is
                # geometric, read off the frames at the moment the drag
                # starts, so nothing has to be linked or unlinked explicitly.
                # A shift-drag takes the window alone, which is how a stuck
                # pair is pulled apart.
                frames = self._window_frames(movable=True)
                frames[win.key] = _frame(self.window_frame(win))
                self._drag_followers = WindowDrag.start(
                    win.key, x, y, frames, alone=bool(self._press_shift),
                ).followers
            return True
        if zone == _WINDOW_RESIZE and win.resizable:
            self._window_resize = (win.key, x, y, win.w, win.h)
            return True
        if zone == _WINDOW_BODY and double and win.on_double is not None:
            # The hook gets **first refusal**, not the press: a double is
            # two presses, and the first of the pair already went through
            # `on_press` -- if the pair lands on a drag control (a slider,
            # a marker) the second must reach it too, or quick clicking a
            # slider steals its own drag. Only a *handled* double (the level
            # picker's add) consumes the press here.
            win.body_revision = win.body_revision + 1
            handled = False
            try:
                handled = bool(win.on_double(x, y, self.window_body(win)))
            except Exception:
                logger.warning("window body refused a double press", exc_info=True)
            if handled:
                return True
        if zone == _WINDOW_BODY and right and win.on_context is not None:
            win.body_revision = win.body_revision + 1
            try:
                win.on_context(x, y, self.window_body(win))
            except Exception:
                logger.warning("window body refused a context press", exc_info=True)
            return True
        if zone == _WINDOW_BODY and win.on_press is not None:
            # Routed input invalidates the body **here**, by the framework,
            # before the body hears about it: a body's picture is a callback
            # the fingerprint cannot see into, and this is the architectural
            # half of the frozen-dialog bug -- a panel that forgot to bump
            # its revision after a press froze on the screen while its model
            # moved. Over-bumping is always safe (the fingerprint's own
            # rule: it merely rebuilds, coalesced to the frame at the draw).
            win.body_revision = win.body_revision + 1
            # The contents get the press in the window's own coordinates. A
            # panel that can be drawn and not touched is a picture.
            try:
                if win.on_press(x, y, self.window_body(win)):
                    self._window_body_drag = win.key
            except Exception:
                logger.warning("window body refused a press", exc_info=True)
            # A window whose contents can take **keys** gets them from here on,
            # through the same `focused_field` route a search box uses. Without
            # it a hosted text editor can be clicked into and not typed into,
            # which is the whole of "try the widget".
            #
            # Asked, not assumed: a panel is only focused while it actually has
            # somewhere for a keystroke to go. Focusing it unconditionally made
            # clicking anywhere in the window take the keyboard away from the
            # command line, which is the one thing in the viewport that must
            # never stop accepting typing.
            keyed = getattr(win, "on_key", None)
            wants = getattr(keyed, "wants_keys", None)
            if keyed is not None and (wants is None or wants()):
                self.focus_field(keyed)
        return True
    def _drag_window(self, x: float, y: float) -> bool:
        """Continue a window move or resize. Returns whether anything moved."""
        if self._window_body_drag is not None:
            win = self.window(self._window_body_drag)
            if win is None or win.on_drag is None:
                self._window_body_drag = None
                return False
            win.body_revision = win.body_revision + 1
            try:
                return bool(win.on_drag(x, y, self.window_body(win)))
            except Exception:
                logger.warning("window body refused a drag", exc_info=True)
                return False

        if self._window_drag is not None:
            key, dx, dy = self._window_drag
            win = self.window(key)
            if win is None:
                self._window_drag = None
                return False
            followers = [
                (other_key, offx, offy)
                for other_key, offx, offy in (self._drag_followers or [])
                if self.window(other_key) is not None
            ]
            if not self.window_snap:
                # Snapping is off: the window goes exactly where it is
                # dropped, owns its position, and follows no edge. Stuck
                # windows still travel with it -- stickiness and snapping
                # are different promises.
                win.x, win.y = x - dx, y - dy
                win.anchor = None
                self._snap_hint = ()
                self._snap_hint_keys = set()
            else:
                frame = self.window_frame(win)
                top = self._top_chrome_height()
                floor = float(self._height) - self._bottom_chrome_height()
                step = WindowDrag(key, (dx, dy), followers).move(
                    x, y, (frame.w, frame.h), self._window_frames(),
                    bounds=(0.0, top, float(self._width), floor - top),
                    stick=self.WINDOW_STICK,
                )
                anchor, stuck_keys = step.anchor, step.stuck
                win.x, win.y = step.x, step.y
                # A drag onto an edge or into a corner glues the window
                # there; a drag anywhere else frees it. The anchor is what
                # keeps the object list on the top-right through a resize.
                win.anchor = anchor
                # The visual hints: bands along glued viewport edges, and an
                # accent border on the windows this one is stuck to.
                self._snap_hint = tuple(anchor.split("-")) if anchor else ()
                self._snap_hint_keys = stuck_keys
            # The stuck group rides along at its offsets from the lead.
            for other_key, offx, offy in followers:
                other = self.window(other_key)
                other.x = win.x + offx
                other.y = win.y + offy
                other.anchor = None
            self.layout_windows(self._width, self._height)
            return True
        if self._window_resize is not None:
            key, ox, oy, ow, oh = self._window_resize
            win = self.window(key)
            if win is None:
                self._window_resize = None
                return False
            win.w = max(ow + (x - ox), self.window_min_w(win))
            win.h = max(oh + (y - oy), self.window_min_h(win))
            # A drag is the user *asking* for this size, so it becomes the size
            # the clamp works from. Without this the next layout would restore
            # whatever the window was created with and the resize would appear
            # to snap back.
            win.desired_w = win.w
            win.desired_h = win.h
            self.layout_windows(self._width, self._height)
            return True
        return False
    def _paint_windows(self, p, only=None) -> None:
        """Draw the windows back to front, as emtk draws its own.

        *only* limits the pass to one window, which is what makes a window's
        quads cacheable on their own: a scroll in one panel must not cost a
        repaint of every other panel on screen. ``None`` draws them all, which
        is what a painter with no cache (the tests' recorder) wants.
        """
        if not self.draw_windows:
            return
        active = self.windows[-1] if self.windows else None
        for win in (self.windows if only is None else only):
            if not win.visible:
                continue
            if self._window_suppressed(win):
                continue
            frame = self.window_frame(win)
            body = self.window_body(win)
            title_h = self.WINDOW_TITLE_H
            rounding = style.METRICS["window_rounding"]
            boxes.shadow(p, frame.x, frame.y, frame.w, frame.h, rounding)
            if not win.collapsed:
                boxes.fill(p, frame.x, frame.y, frame.w, frame.h, palette.WINDOW_BG, rounding)
            boxes.fill(
                p, frame.x, frame.y, frame.w, title_h,
                palette.WINDOW_TITLE_ACTIVE_BG if win is active else palette.WINDOW_TITLE_BG,
                rounding, boxes.ALL if win.collapsed else boxes.TOP,
            )

            # The fold arrow, in the square at the left of the title bar, and the cross that
            # closes the window at its right end.
            under = self._window_control_hover(win)
            if under is not None:
                left = 0.0 if under == _WINDOW_COLLAPSE else frame.w - title_h
                boxes.fill(p, frame.x + left + 2.0, frame.y + 2.0, title_h - 4.0, title_h - 4.0,
                           palette.HOVER_BG, "frame_rounding")
            parts.arrow(p, frame.x, frame.y, title_h, title_h,
                        "right" if win.collapsed else "down", palette.WINDOW_DIM_FG)
            title = tr(win.title) if win.title else win.key
            room = max(frame.w - 2 * title_h, 1.0)
            p.text(
                frame.x + title_h, frame.y, room, title_h, ALIGN_VCENTER | ALIGN_LEFT,
                style.fit_text(p, title, room), palette.WINDOW_FG,
            )
            if win.closable:
                parts.cross(p, frame.x + frame.w - title_h, frame.y, title_h, title_h,
                            palette.WINDOW_FG)

            if not win.collapsed:
                p.push_clip(body.x, body.y, body.w, body.h)
                try:
                    if win.body is not None:
                        win.body(p, body)
                    else:
                        for index, line in enumerate(win.lines):
                            top = body.y + self.PAD + index * self.CMD_ROW_H
                            if top > body.y + body.h:
                                break
                            p.text(
                                body.x + self.PAD, top,
                                body.w - 2 * self.PAD, float(self.CMD_ROW_H),
                                ALIGN_VCENTER | ALIGN_LEFT, line, palette.WINDOW_FG,
                            )
                finally:
                    p.pop_clip()
                if win.resizable:
                    boxes.grip(p, frame.x + frame.w, frame.y + frame.h, self.WINDOW_GRIP,
                               palette.WINDOW_GRIP)
            dragging_this = (
                self._window_drag is not None and self._window_drag[0] == win.key
            )
            glued = dragging_this and (self._snap_hint or self._snap_hint_keys)
            partner = (
                self._window_drag is not None
                and win.key in self._snap_hint_keys
            )
            if glued or partner:
                # The glued window -- and the window it stuck to -- announce
                # themselves in the accent colour while the drag lasts.
                edge = palette.SNAP_HINT
            else:
                edge = palette.WINDOW_BORDER
            boxes.outline(p, frame.x, frame.y, frame.w, frame.h, edge, rounding)
        self._paint_snap_hint(p)
    def _window_control_hover(self, win) -> int | None:
        """The control of *win*'s title bar under the pointer: its fold arrow or its cross."""
        hit = self._hover
        if hit.kind == "window" and hit.key == win.key and hit.row in (
            _WINDOW_COLLAPSE, _WINDOW_CLOSE,
        ):
            return hit.row
        return None
    def _paint_snap_hint(self, p) -> None:
        """Bands along the edges a dragged window is snapped against.

        The visual half of stickiness: without it a snap is a small jump the
        eye may miss, and whether the window is *glued* (will follow the edge
        through resizes) or merely *near* is invisible. A lit band along the
        edge, live while the drag lasts, is the difference stated out loud.
        """
        if not self._snap_hint or self._window_drag is None:
            return
        width = float(self._width)
        height = float(self._height)
        top = self._top_chrome_height()
        band = SNAP_HINT_BAND
        for edge in self._snap_hint:
            if edge == "left":
                p.fill_rect(0.0, top, band, height - top, palette.SNAP_HINT)
            elif edge == "right":
                p.fill_rect(width - band, top, band, height - top, palette.SNAP_HINT)
            elif edge == "top":
                p.fill_rect(0.0, top, width, band, palette.SNAP_HINT)
            elif edge == "bottom":
                p.fill_rect(0.0, height - band, width, band, palette.SNAP_HINT)
    def wheel_window(self, x: float, y: float, steps: int) -> bool:
        """Give a wheel notch to the topmost window under the pointer.

        A window body that scrolls (a file dialog's list, an editor) must not
        lose its notches to the camera: zooming the molecule *behind* a list
        the reader is scrolling is the same failure the menu and info-panel
        scrolls exist to stop, and a window is just one more thing the pointer
        can be over.

        Returns
        -------
        bool
            Whether a window took it, so the caller knows not to dolly.
        """
        for win in reversed(self.windows):
            if not win.visible or win.collapsed:
                continue
            if self._window_suppressed(win):
                continue
            body = self.window_body(win)
            if not body.contains(x, y):
                continue
            # The notch belongs to the window the pointer is over, whether or
            # not that window scrolls. Offering it only to windows carrying an
            # `on_wheel` made the behaviour depend on each panel remembering a
            # hook: over a panel that had one the wheel scrolled, and over the
            # panel beside it the same gesture dollied the molecule *behind*
            # the panel -- which reads as the wheel working sometimes.
            if win.on_wheel is None:
                return True
            win.body_revision = win.body_revision + 1
            try:
                # A body that does not use the notch has still had it: the
                # camera must not get a second chance at it.
                win.on_wheel(x, y, steps, body)
            except Exception:
                logger.debug("window body refused a wheel notch", exc_info=True)
            return True
        return False
    def capture_baseline(self) -> dict:
        """Snapshot the chrome flags, for :meth:`restore_baseline`.

        The toolbar's lights are **not** captured: they are derived, each one
        read back from the thing it toggles (``info_panel`` from
        ``info_visible``, a window button from that window's visibility). So
        restoring the flags restores the lights, and capturing them separately
        would be a second copy able to disagree with the first.
        """
        return {
            name: getattr(self, name)
            for name in self.BASELINE_FIELDS
            if hasattr(self, name)
        }
    def reset_session(self) -> None:
        """Forget the session: the chrome's half of ``reinitialize``.

        The chrome owns three kinds of thing, and it is the only place that
        knows all three -- which is why the reset lives here and not in the
        command that asks for it:

        * **windows a command opened**. ``self.panels`` *is* that list: a panel
          is parked there when it is opened (see
          :class:`~chimol.ui.panels.registry.PanelRegistry` and the editor),
          and the chrome's own furniture -- the object list, the mouse block --
          never is. So "close what a command opened" is a walk of one dict
          rather than a list of keys somebody has to keep up to date as
          plugins are added;
        * **overlays**: a tour part-way through, an open menu, a tooltip;
        * **the flags and the panel text**, which is what
          :meth:`restore_baseline` puts back.
        """
        for key in list(getattr(self, "panels", {}) or {}):
            try:
                self.remove_window(key)
            except Exception:  # noqa: BLE001 - a window that will not close is not fatal
                logger.debug("reset_session: window %r refused", key, exc_info=True)
        try:
            self.panels.clear()
        except Exception:  # noqa: BLE001
            pass
        for method in ("end_tour", "close_menus", "clear_tooltip"):
            call = getattr(self, method, None)
            if callable(call):
                try:
                    call()
                except Exception:  # noqa: BLE001
                    logger.debug("reset_session: %s refused", method, exc_info=True)
        self.restore_baseline()

    def restore_baseline(self) -> None:
        """Put the chrome flags back to how the panel was built.

        What `reinitialize` needs from the chrome. Deleting the objects leaves
        the panel describing them: the info panel stayed open on an atom count
        for a structure that is gone, its toolbar light stayed lit, and the
        sequence strip kept the rows and the scroll position of a chain nobody
        can select any more.
        """
        for name, value in (self._baseline or {}).items():
            setattr(self, name, value)
        self.sequences = []
        # Text and all: the panel had been closed but still *held* the last
        # `help` listing, so the next thing to open it showed a command list
        # from before the reset.
        self.clear_info_listing(text=True)

        # `info_visible` is a **mirror**: `refresh_gui_state` re-asserts it from
        # the viewer's own flag on every frame, so assigning it above closes the
        # panel for exactly one frame and the next one puts it back. The owner
        # has to be told, through the same hook `close_info` uses -- see the
        # comment there, which records this being found the first time.
        if not self.info_visible and self.on_info_close is not None:
            try:
                self.on_info_close()
            except Exception:  # noqa: BLE001 - a reset must not raise
                logger.debug("info close callback failed", exc_info=True)
    def reset_windows(self) -> int:
        """Put every window back where it was authored, and forget the saved layout.

        The escape hatch for a layout that has gone wrong: a window dragged
        off-screen, collapsed and forgotten, or -- as happened here -- saved at
        a size a bug produced. Without it the only remedy is finding and
        deleting a JSON file, which is not a remedy a user has.

        Both halves are needed. Restoring the windows fixes *this* session;
        clearing the saved states is what stops the bad layout coming back on
        the next run, since the placement is re-applied from that file whenever
        a window is added.

        Returns
        -------
        int
            How many windows were restored.
        """
        restored = 0
        for win in self.windows:
            if not win.defaults:
                continue
            win.x = float(win.defaults["x"])
            win.y = float(win.defaults["y"])
            win.w = float(win.defaults["w"])
            win.h = float(win.defaults["h"])
            win.visible = bool(win.defaults["visible"])
            win.collapsed = bool(win.defaults["collapsed"])
            win.anchor = win.defaults["anchor"]
            # Cleared, not restored: an auto-sized window measures itself again
            # on the next layout, and a stale desired size would fight it.
            win.desired_w = 0.0
            win.desired_h = 0.0
            restored += 1

        self._window_states = {}
        path = window_state_path()
        try:
            if path is not None and path.is_file():
                path.unlink()
        except OSError:
            logger.debug("could not remove the saved window layout", exc_info=True)

        if self._width and self._height:
            self.layout_windows(self._width, self._height)
        return restored
