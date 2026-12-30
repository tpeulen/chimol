"""A graphics device can be taken away: a driver is reset, a card is removed, Windows suspends its
software adapter. The next picture then takes a new device; before, every later ``ray`` and every
surface failed until the program was started again."""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render import compute


@pytest.fixture
def device():
    dev = compute.device()
    if dev is None:
        pytest.skip("no WebGPU adapter")
    return dev


def _distances():
    centres = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    radii = np.array([1.0, 1.5])
    return compute.distance_to_spheres(centres, radii, (16, 12, 12), (-4.0, -3.0, -3.0), 0.5, 4.0)


def test_the_next_call_after_a_loss_takes_a_new_device(device):
    assert not compute.is_lost(device)
    before = compute._DEVICE
    before.destroy()
    if not compute.is_lost(before):
        pytest.skip("this driver keeps a destroyed device usable")
    after = compute.device()
    assert after is not None and after is not before and not compute.is_lost(after)
    assert compute.device() is after


def test_kernels_compile_again_on_the_new_device(device, monkeypatch):
    monkeypatch.setattr(compute, "_declines", lambda count: False)  # small, yet on the GPU
    first = _distances()
    assert first is not None
    device.destroy()
    second = _distances()
    assert second is not None, "the kernel was given up after the loss"
    np.testing.assert_allclose(second, first, rtol=1e-6)


def test_a_renderer_that_cannot_start_says_why():
    from chimol.core.viewer import HeadlessViewer

    def broken(controller=None, parent=None):
        raise OSError("the card is in use")

    viewer = HeadlessViewer(renderer_factory=broken)
    assert viewer.renderer is None
    assert "the card is in use" in str(viewer.renderer_error)


def test_an_open_window_goes_on_with_the_next_device(device, tmp_path, monkeypatch):
    from chimol.hosts.native.app import ChimolApp

    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    app = ChimolApp(size=(320, 240), backend="offscreen")
    try:
        app.renderer._internal_gui._persist_enabled = False
        app.cmd.do("pseudoatom a, pos=[0, 0, 0]")
        app.cmd.do("show spheres")
        for _ in range(3):
            before = np.asarray(app.renderer.draw_frame())
        old = app.renderer._device
        old.destroy()
        app.renderer.draw_frame()
        after = np.asarray(app.renderer.draw_frame())
        assert app.renderer._device is not old
        assert app.renderer._device is compute.device()
        assert before.std() > 0 and np.abs(after.astype(int) - before.astype(int)).mean() < 1.0
    finally:
        app.close()
