"""An emtk ImApp hosted as a chimol window: draws in the body, takes and returns the keyboard."""
from types import SimpleNamespace

from chimol.ui.panels.im_panel import ImPanel


class FakeApp:
    def __init__(self):
        self.io = SimpleNamespace(want_text_input=False, want_capture_keyboard=False)
        self.events = []

    def draw(self, p, x, y, w, h):
        self.events.append(("draw", x, y, w, h))

    def on_pointer_press(self, x, y, button, modifiers, double=False):
        self.events.append(("press", x, y, double))
        return True

    def on_pointer_move(self, x, y, buttons, modifiers):
        self.events.append(("move", x, y, buttons))
        return True

    def on_pointer_release(self, x, y, button, modifiers):
        self.events.append(("release", x, y))
        return True

    def on_wheel(self, x, y, steps, modifiers):
        self.events.append(("wheel", steps))
        return True

    def on_key_press(self, key, text, modifiers):
        self.events.append(("key", text))
        return True

    def on_key_release(self, key, text, modifiers):
        return True


class FakeGui:
    def __init__(self):
        self.focused_field = None

    def focus_field(self, field):
        self.focused_field = field


RECT = SimpleNamespace(x=10.0, y=20.0, w=300.0, h=200.0)


def test_body_events_reach_the_app():
    app = FakeApp()
    panel = ImPanel(app, key="t", title="T")
    win = panel.window()
    assert (win.key, win.title, win.on_key) == ("t", "T", panel)
    panel.draw(None, RECT)
    panel.press(50, 60, RECT)
    panel.drag(55, 65, RECT)
    panel.release()
    panel.wheel(50, 60, -1, RECT)
    kinds = [e[0] for e in app.events]
    assert kinds == ["draw", "press", "move", "release", "wheel"]
    assert app.events[0] == ("draw", 10.0, 20.0, 300.0, 200.0)
    assert app.events[3] == ("release", 55, 65)


def test_keyboard_is_held_only_while_a_field_has_focus():
    app, gui = FakeApp(), FakeGui()
    panel = ImPanel(app, key="t", title="T")
    panel.attach(gui)
    panel.press(50, 60, RECT)
    assert panel.wants_keys()          # before the app's next frame: claimed
    gui.focus_field(panel)
    app.io.want_text_input = True       # the press focused a field
    panel.draw(None, RECT)
    assert gui.focused_field is panel
    panel.key(65, "a")
    assert ("key", "a") in app.events
    app.io.want_text_input = False      # Enter: the field let go
    panel.draw(None, RECT)
    assert gui.focused_field is None and not panel.wants_keys()
