"""A shader the graphics card refuses: the processor does its work, one warning names the shader and the
compiler's reason, the shader is not compiled again, and the frame statistics list it. Before, nothing
said so: the vertices of every surface were computed on the processor on all Windows computers."""
from __future__ import annotations

import logging

import numpy as np
import pytest

from chimol.render import compute
from chimol.render.frame_stats import FrameStats

DIRECT3D = """Validation Error

Caused by:
  In wgpuDeviceCreateComputePipeline
    Internal error in ShaderStages(COMPUTE) shader: FXC D3DCompile error (0x80004005): (54,9): error X3500: array reference cannot be used as an l-value
(48,9): error X3511: forced to unroll loop, but unrolling failed.
"""


@pytest.fixture
def device(monkeypatch):
    dev = compute.device()
    if dev is None:
        pytest.skip("no WebGPU adapter")
    monkeypatch.setenv(compute.BACKEND_ENV, "gpu")  # small cases dispatch too
    for name in ("_MODULES", "_PIPELINES", "_REFUSED", "ON_PROCESSOR"):
        monkeypatch.setattr(compute, name, {})
    monkeypatch.setattr(compute, "_SAID", set())
    return dev


def _refuse(monkeypatch, shader):
    """Valid WGSL that has no ``main``: the system refuses the pipeline, not the module."""
    original = compute.load_compute_wgsl

    def load(name):
        source = original(name)
        return source.replace("fn main(", "fn other(") if name == shader else source

    monkeypatch.setattr(compute, "load_compute_wgsl", load)


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def _vertices():
    grid = np.random.default_rng(1).normal(size=(6, 6, 6)).astype(np.float32)
    return compute.isosurface_vertices(compute.as_volume(grid), np.arange(20), 0.1)


def test_one_warning_names_the_shader_and_the_reason(device, monkeypatch, caplog):
    assert _vertices() is not None and not compute.ON_PROCESSOR
    _refuse(monkeypatch, "mc_vertices.wgsl")
    asked = []
    real = compute._pipeline
    monkeypatch.setattr(compute, "_pipeline", lambda dev, *a: asked.append(len(compute._REFUSED)) or real(dev, *a))
    with caplog.at_level(logging.WARNING, logger="chimol"):
        assert _vertices() is None and _vertices() is None
    assert asked == [0, 1], "the second call must find the refusal, not compile again"
    said = _warnings(caplog)
    reason = compute.ON_PROCESSOR["mc_vertices.wgsl"]
    assert said == [f"the graphics card refuses mc_vertices.wgsl, the processor does its work: {reason}"]
    assert reason and reason != "Validation Error" and "\n" not in reason


def test_the_statistics_list_what_the_processor_does(device, monkeypatch):
    assert not [line for line in FrameStats().lines() if "refused" in line]
    _refuse(monkeypatch, "mc_vertices.wgsl")
    _vertices()
    assert "on the cpu, refused by the gpu: mc_vertices" in FrameStats().lines()
    from chimol.ui.gui.gui import InternalGui

    kernels = ("shade_atoms", "shadow_rays", "distance_grid", "density_grid", "occlusion", "volume_ops")
    monkeypatch.setattr(compute, "ON_PROCESSOR", {f"{name}.wgsl": "refused" for name in kernels})
    row = FrameStats().lines()[-1]
    assert row.endswith("density_grid, distance_grid +4") and len(row) <= InternalGui.NERD_WIDTH_CHARS


def test_a_surface_is_the_same_without_the_volume_kernels(device, monkeypatch, caplog):
    from chimol.geometry import surface

    centres = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    arguments = (centres, np.array([1.5, 1.5]), (24, 20, 20), np.array([-5.0, -5.0, -5.0]), 0.5, "ses", 1.4)
    assert surface._resident_field(*arguments)[0] is not None
    monkeypatch.setattr(
        compute, "_volume_op", lambda *a: (_ for _ in ()).throw(compute.PipelineRefused(DIRECT3D)))
    with caplog.at_level(logging.WARNING, logger="chimol"):
        assert surface._resident_field(*arguments) == (None, 0.0)
    assert "volume_ops.wgsl" in compute.ON_PROCESSOR and len(_warnings(caplog)) == 1


def test_the_reason_is_the_compilers_line():
    said = compute._reason(RuntimeError(DIRECT3D))
    assert "error X3500: array reference cannot be used as an l-value" in said


def test_too_little_memory_is_not_a_refusal(device, caplog):
    with caplog.at_level(logging.WARNING, logger="chimol"):
        for _ in range(2):
            compute._on_processor("edt.wgsl", MemoryError("Not enough memory left"))
    assert not compute.ON_PROCESSOR
    assert _warnings(caplog) == [
        "edt.wgsl failed on the graphics card, the processor did its work: Not enough memory left"]
