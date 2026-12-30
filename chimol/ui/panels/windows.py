"""Putting a panel -- an editor, a hex view, a form -- on the chrome.

Functions, in the module that owns the panel, because two features open the
same editor window: `editor` (the inspect plugin) and `fps_edit` (the labelling
plugin, on a labelling plan). It was a private method on whichever command
group defined it first, and the second feature reached across the command layer
for it -- which broke the moment that group became a plugin.

The chrome can hold any `emtk` control, so these are windows of the viewport --
one implementation for every host.
"""

from __future__ import annotations

from chimol.i18n import tr

from .editor import EditorPanel


def open_editor_window(cmd, editor, path, *, on_save=None) -> None:
    """Open the code editor as a viewport window -- on every host."""
    open_panel_window(cmd, EditorPanel(editor, path, on_save=on_save))

def open_panel_window(cmd, panel) -> None:
    """Put a panel object on the chrome, replacing any window it already has.

    The chrome can hold any ``emtk`` control, and a window of the chrome is
    part of its z-order, persistence and layout -- on every host.
    """
    _window, viewer = cmd._require_window_and_viewer()
    gui = getattr(viewer, "gui", None) if viewer is not None else None
    if gui is None:
        cmd._emit_error(tr("this renderer draws no chrome; use the text form instead"))
        return
    key = panel.window_key
    if gui.window(key) is not None:
        gui.remove_window(key)      # a fresh view on the same thing replaces the old
    panel.attach(gui)
    gui.panels[key] = panel
    win = gui.add_window(panel.window())
    win.visible = True
    gui.raise_window(key)
    gui.layout(gui._width, gui._height)
    viewer.update_view()