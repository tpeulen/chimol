"""Motion may coarsen a large model; the camera at rest gets the detail back.

``nanite`` steers its pixel error from the frame time. The error it had
reached in motion used to stay in the picture that was then looked at.
"""
from __future__ import annotations

import pytest

from chimol.render.nanite.lod import REST_GAIN, TauController, base_tau


def _slow_motion(frames=40, ms=80.0):
    controller = TauController()
    now = 0.0
    for _ in range(frames):
        now += ms / 1000.0
        controller.note_frame(now)
    return controller, now


def test_a_resting_camera_draws_finer_than_a_moving_one():
    controller, _ = _slow_motion()
    moving = controller.tau()
    assert moving == pytest.approx(8.0 * base_tau())
    controller.at_rest = True
    assert controller.tau() == pytest.approx(moving / REST_GAIN)
    controller.factor = 3.0
    assert controller.tau() == controller.raw_tau() == pytest.approx(base_tau())
    controller.factor = 0.5  # a container that motion let refine keeps what it has
    assert controller.raw_tau() == pytest.approx(0.5 * base_tau())


def test_frames_at_rest_teach_the_controller_nothing():
    controller, now = _slow_motion()
    factor = controller.factor
    controller.at_rest = True
    for step in range(8):
        controller.note_frame(now + 0.001 * step)
    assert controller.factor == factor
    controller.at_rest = False
    controller.note_frame(now + 1.5)  # the pause before a drag is no slow frame
    controller.note_frame(now + 1.516)
    assert controller.factor == factor


def test_the_window_says_when_the_camera_rests(monkeypatch):
    pytest.importorskip("wgpu")
    from chimol.viewport import canvas as module

    clock = [100.0]
    monkeypatch.setattr("time.perf_counter", lambda: clock[0])

    class Gpu:
        camera_at_rest = None
        gpu_timer = None

    class Canvas:
        _MOTION_SCALE_FLOOR = module.CanvasRenderer._MOTION_SCALE_FLOOR
        _MOTION_BUDGET_MS = module.CanvasRenderer._MOTION_BUDGET_MS
        _scale_view_state = _scale_frame_at = None
        _moved_at = float("-inf")
        _gpu = Gpu()

    canvas = Canvas()
    seen = []
    for step, view in ((0.0, 1.0), (0.02, 2.0), (0.02, 2.0), (0.02, 3.0), (0.3, 3.0)):
        clock[0] += step
        module.CanvasRenderer._render_scale(canvas, [view])
        seen.append(canvas._gpu.camera_at_rest)
    # opened, moved, redrawn between two mouse moves, moved, settled
    assert seen == [True, False, False, False, True]


def test_the_page_draws_once_more_after_motion():
    pytest.importorskip("wgpu")
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    try:
        renderer = WgpuMeshRenderer(64, 48)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    assert not renderer.coarse_from_motion()
    renderer.nanite_adaptive = True
    renderer._nanite_controller().factor = 4.0
    assert renderer.coarse_from_motion()
    renderer.camera_at_rest = True
    assert not renderer.coarse_from_motion()
