"""All windows draw with one GPU device, and the last one to close takes the pipelines along.

A device per window cost ~50 MB of pipelines (half a gigabyte with a software adapter) and a
polling thread each, and Windows' software adapter refused the fortieth.
"""
from __future__ import annotations

import gc
import threading
import weakref

import pytest


def _open():
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # no WebGPU adapter on this machine
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    assert app.renderer.draw_frame() is not None
    return app


def _open_draw_close():
    app = _open()
    refs = [weakref.ref(o) for o in (app.renderer._gpu, app.renderer)]
    app.close()
    app.renderer._draw()  # a frame that was still queued draws nothing
    return refs


def test_a_closed_window_frees_what_it_drew_with(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    _open_draw_close()  # the device of the process starts here
    gc.collect()
    threads = threading.active_count()
    for _ in range(3):
        gpu, renderer = _open_draw_close()
        assert gpu() is None, "the mesh renderer goes with the window, without a collection"
        gc.collect()
        assert renderer() is None
    assert threading.active_count() == threads


def test_windows_share_the_device_and_the_last_one_drops_the_pipelines(tmp_path, monkeypatch):
    from chimol.render import compute

    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    gc.collect()  # windows of earlier tests that were not closed
    first, second = _open(), _open()
    device = first.renderer._device
    assert second.renderer._device is device is compute.device()
    assert second.renderer._gpu._pipelines is first.renderer._gpu._pipelines
    first.close()
    assert device.__dict__["_chimol_state"], "the other window still draws with them"
    assert second.renderer.draw_frame() is not None
    second.close()
    assert "_chimol_state" not in device.__dict__


def test_two_renderers_of_one_device_share_their_pipelines():
    from chimol.render.wgpu_backend import WgpuMeshRenderer, drop_device_state

    try:
        first = WgpuMeshRenderer(64, 48)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    second = WgpuMeshRenderer(32, 24, format=first.format, device=first.device)
    assert second._pipelines is first._pipelines
    drop_device_state(first.device)
    third = WgpuMeshRenderer(32, 24, format=first.format, device=first.device)
    assert third._pipelines is not first._pipelines
