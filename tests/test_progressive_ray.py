"""PRD-128: progressive ray tracing in the viewport (the quality preset).

Asserted on traced pixels: each idle step adds one jittered sample, and the
running mean shown in the viewport converges toward a supersampled trace
(the edge error falls more than 2x from one sample to sixteen); moving the
camera or interacting drops the traced frame and starts over; the preset
decides whether the frame loop runs it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("wgpu")


@pytest.fixture(autouse=True)
def _restore_display_config():
    """The display config is process-wide: undo what a test `set`."""
    import copy

    from chimol.core.settings.config import _DISPLAY_CONFIG

    before = copy.deepcopy(dict(_DISPLAY_CONFIG))
    yield
    _DISPLAY_CONFIG.clear()
    _DISPLAY_CONFIG.update(before)

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(240, 180), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    errors = []
    app.cmd.set_error_callback(errors.append)
    app.errors = errors
    app.cmd.do(f"load {PDB}")
    app.cmd.do("hide everything")
    app.cmd.do("show spheres")
    app.cmd.do("set depth_cue, 0")
    yield app
    app.cmd.do("set render_mode, performance")
    app.close()


def _reference(canvas):
    from chimol.render.progressive_ray import trace_settings
    from chimol.render.raytracer import _camera_from_view_state, render_scene

    w, h = canvas.scene_pixel_size()
    bg = tuple(int(round(c * 255)) for c in canvas._background_rgb())
    return render_scene(canvas.scene, _camera_from_view_state(canvas.get_view_state()),
                        width=w, height=h, background=bg, ssaa=6,
                        **trace_settings()).astype(float)[..., :3]


def test_the_idle_mean_converges_to_a_supersampled_trace(app):
    canvas = app.renderer
    assert canvas.progressive_ray_step()          # records the view; nothing traced
    assert canvas.progressive_image() is None
    errors = []
    reference = _reference(canvas)
    edge = np.abs(np.diff(reference.mean(-1), axis=1)).max() > 0  # sanity
    assert edge
    for n in range(1, 17):
        canvas.progressive_ray_step()
        image = np.asarray(canvas.progressive_image(), dtype=float)[..., :3]
        assert image.shape == reference.shape
        errors.append(np.abs(image - reference).mean())
    assert canvas.__dict__["_progressive"].count == 16
    assert errors[-1] < 0.5 * errors[0], (errors[0], errors[-1])


def test_moving_or_touching_the_view_starts_over(app):
    canvas = app.renderer
    for _ in range(4):
        canvas.progressive_ray_step()
    assert canvas.progressive_image() is not None
    assert canvas.frame_arguments()["progressive"] is not None
    app.cmd.do("turn y, 20")
    canvas.progressive_ray_step()                  # the view moved: dropped
    assert canvas.progressive_image() is None
    assert canvas.frame_arguments()["progressive"] is None
    assert canvas.__dict__["_progressive"].count == 0
    for _ in range(3):
        canvas.progressive_ray_step()
    assert canvas.__dict__["_progressive"].count == 3
    assert canvas.clear_ray_image()                # what a press or a wheel does
    assert canvas.__dict__["_progressive"].count == 0
    assert canvas.frame_arguments()["progressive"] is None


def test_the_preset_decides_and_ray_stills_win(app, monkeypatch):
    from chimol.render import progressive_ray

    canvas = app.renderer
    assert not progressive_ray.wanted()            # performance
    app.cmd.do("set render_mode, quality")
    assert progressive_ray.wanted()
    app.cmd.do("set viewport_ray, off")
    assert not progressive_ray.wanted()
    app.cmd.do("set viewport_ray, auto")
    # A `ray` still on screen is the picture: the progressive mean waits.
    still = np.zeros((10, 10, 3), np.uint8)
    canvas.show_ray_image(still)
    assert not canvas.progressive_ray_step()
    assert canvas._ray_image is still
    assert canvas.frame_arguments()["progressive"] is None
    # The offscreen canvas never runs it from its frame loop.
    monkeypatch.setattr(canvas, "is_interactive", lambda: False, raising=False)
    assert not canvas._progressive_ray_frame()


# -- round 5: the mean on the GPU ------------------------------------------- #

def _cpu_mean(canvas, n):
    """The round-4 definition: the host-finished traces, averaged on the CPU."""
    from chimol.render.progressive_ray import halton, trace_settings
    from chimol.render.raytracer import _camera_from_view_state, render_scene, trace

    w, h = canvas.scene_pixel_size()
    bg = tuple(int(round(c * 255)) for c in canvas._background_rgb())
    call = render_scene(canvas.scene, _camera_from_view_state(canvas.get_view_state()),
                        width=w, height=h, background=bg, ssaa=1, prepare=True,
                        **trace_settings())
    total = None
    for k in range(1, n + 1):
        frame = trace(**{**call, "jitter": (halton(k, 2), halton(k, 3)), "seed": k})
        rgb = np.asarray(frame, dtype=np.float64)[..., :3]
        total = rgb if total is None else total + rgb
    return np.clip(np.rint(total / n), 0, 255).astype(np.uint8)


def test_the_gpu_mean_is_the_host_finished_mean(app):
    """The accumulator finishes each sample as `trace` does on the host (hit
    mask, background, colour blend) and the mean is the CPU mean's."""
    canvas = app.renderer
    app.cmd.do("bg_color grey50")                  # a background the blend touches
    canvas.progressive_ray_step()
    for _ in range(5):
        canvas.progressive_ray_step()
    gpu = canvas.progressive_image().astype(int)
    cpu = _cpu_mean(canvas, 5).astype(int)
    assert gpu.shape == cpu.shape
    assert np.abs(gpu - cpu).max() <= 1
    assert (np.abs(gpu - cpu) > 0).mean() < 0.001


def test_the_window_draws_the_mean_without_reading_it_back(app, monkeypatch):
    """The frame lays the GPU mean into the scene column; no step reads back."""
    from chimol.render import progressive_ray

    canvas = app.renderer
    canvas.progressive_ray_step()
    reads = []
    real = progressive_ray.GpuAccumulator.read
    monkeypatch.setattr(progressive_ray.GpuAccumulator, "read",
                        lambda self: reads.append(1) or real(self))
    for _ in range(8):
        canvas.progressive_ray_step()
    assert not reads, "a progressive step read the GPU back"
    accumulator = canvas.frame_arguments()["progressive"]
    assert accumulator is not None and accumulator.device is canvas._gpu.device
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    def frame():
        args = canvas.frame_arguments()
        r = WgpuMeshRenderer(canvas._gpu.width, canvas._gpu.height,
                             device=canvas._gpu.device, format=canvas._gpu.format)
        r.set_volumes([])
        img = r.render(args["scene"], args["view_state"], viewport=args["viewport"],
                       background=args["background"], lighting=args["lighting"],
                       target_radius=args["target_radius"],
                       progressive=args["progressive"])
        return args, img.astype(int)

    args, img = frame()
    mean = canvas.progressive_image().astype(int)
    x, y, w, h = (int(round(v)) for v in args["viewport"])
    column = img[y:y + h, x:x + w]
    assert column.shape == mean.shape
    assert np.abs(column - mean).max() <= 1        # the column is the traced mean
    canvas.clear_ray_image()
    args, raster = frame()
    assert args["progressive"] is None
    assert np.abs(raster[y:y + h, x:x + w] - mean).mean() > 1.0   # and not the raster
