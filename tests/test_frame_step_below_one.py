"""`mplay 0.5` plays half a frame per step, and the viewer says so.

`get_frame_step()` answered 1 for every step below 1, while the movie moved by the real step.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("emtk")


@pytest.fixture
def app(tmp_path, monkeypatch):
    from chimol.hosts.native.app import ChimolApp

    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    path = tmp_path / "five.pdb"
    path.write_text("".join(
        f"ATOM  {n:5d}  CA  ALA A{n:4d}    {3.8 * n:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C  \n"
        for n in range(1, 6)), encoding="utf-8")
    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # no WebGPU adapter on this machine
        pytest.skip(str(exc))
    app.cmd.do(f"load {path}")
    first = np.array([[3.8 * n, 0.0, 0.0] for n in range(1, 6)])
    for shift in range(4):
        app.viewer.append_frame(first + [0.0, shift, 0.0])
    assert app.viewer.get_total_frames() == 4
    yield app
    app.viewer.playback.pause()
    app.close()


@pytest.mark.parametrize("step", [0.5, 1.0, 1.5, 3.0])
def test_the_step_that_is_told_is_the_step_that_is_played(app, step):
    viewer = app.viewer
    app.cmd.do(f"mplay {step:g}")
    viewer.playback.pause()
    viewer.set_frame_position(0.0)
    assert viewer.playback._advance()
    assert viewer.get_frame_position() == pytest.approx(step)
    assert viewer.get_frame_step() == pytest.approx(step)


def test_the_control_beside_the_slider_keeps_whole_frames(app):
    app.viewer.set_frame_step(0)
    assert app.viewer.get_frame_step() == 1
    app.viewer.set_frame_step(7)
    assert app.viewer.get_frame_step() == 7
