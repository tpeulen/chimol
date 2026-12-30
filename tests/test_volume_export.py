"""``volume_png`` and ``movie``: the volume exports.

The frame grabs are the ``png`` path's (already proved); these pin the
*command* behaviour: ``volume_png`` refuses without a volume instead of
writing an empty scene, and ``movie`` turns the camera, writes one PNG per
frame plus the GIF, and puts the view back where it found it.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from chimol.plugins.exporting.commands import ExportCommands


class _Window:
    viewer = None


class _Renderer:
    """Grabs frames of a rising grey, so the orbit is visible in the files."""

    def __init__(self):
        self.grabbed = 0

    def grab_image(self, chrome: bool = True):
        self.grabbed += 1
        step = min(self.grabbed * 20, 255)
        frame = np.full((16, 24, 3), step, dtype=np.uint8)
        return frame

    def __getattr__(self, name):
        return lambda *a, **k: None


class _Viewer:
    def __init__(self, renderer):
        self.renderer = renderer
        self.turns = []
        self.view_state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -50.0,
                           0.0, 0.0, 0.0, 0.1, 500.0, 45.0]
        self.objects = {}

    def turn(self, axis, angle):
        self.turns.append((axis, angle))

    def update_view(self, *args, **kwargs):
        pass

    def get_view_state(self):
        return list(self.view_state)

    def set_view_state(self, state):
        self.view_state = list(state)


class _Cmd:
    """The BaseCmd surface the group uses, over the doubles above."""

    def __init__(self, viewer):
        self.window = _Window()
        self.window.viewer = viewer
        self.viewer = viewer
        self.messages = []
        self.errors = []

    def _emit_message(self, text):
        self.messages.append(text)

    def _emit_error(self, text):
        self.errors.append(text)

    def _require_window_and_viewer(self):
        return self.window, self.viewer

    def invoke(self, name, *args):
        self.messages.append(f"invoked {name} {args}")


@pytest.fixture()
def harness():
    renderer = _Renderer()
    viewer = _Viewer(renderer)
    return _Cmd(viewer), renderer


def _windows_hidden_shim():
    # The group's context manager hides real chrome; a double has none.
    from contextlib import contextmanager

    @contextmanager
    def _hide(renderer):
        yield
    return _hide


def test_volume_png_refuses_without_a_volume(harness):
    cmd, _renderer = harness
    group = ExportCommands(cmd)
    group._windows_hidden = staticmethod(_windows_hidden_shim())
    group.volume_png("/tmp/never.png")
    assert any("no volume" in e for e in cmd.errors)
    assert not any("invoked png" in m for m in cmd.messages)


def test_movie_writes_frames_gif_and_restores_the_view(harness, tmp_path):
    cmd, renderer = harness
    viewer = cmd.viewer
    before = viewer.get_view_state()
    group = ExportCommands(cmd)
    group._windows_hidden = staticmethod(_windows_hidden_shim())

    out = tmp_path / "orbit.gif"
    group.movie(str(out), frames=6)
    assert renderer.grabbed == 6
    frames = sorted(tmp_path.glob("orbit_*.png"))
    assert len(frames) == 6
    gif = tmp_path / "orbit.gif"
    assert gif.is_file()
    with Image.open(gif) as opened:
        assert opened.n_frames == 6
    # the orbit was a full turn and the camera came home
    angles = [angle for _axis, angle in viewer.turns]
    assert pytest.approx(sum(angles), abs=0.01) == 360.0
    assert viewer.get_view_state() == before
