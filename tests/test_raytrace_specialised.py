"""PRD-128: the ray tracer's options cost nothing when they are off.

WP13 put ambient occlusion, the thin lens, the orthographic camera and (with
WP9) the section planes behind uniform flags in one shader, and a plain trace
paid for that code. The tracer is now compiled per option set: a plain trace
runs a shader whose options are compile-time ``false``, and draws the picture
the all-options shader draws with every option off.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("wgpu")


def _spheres():
    from chimol.render.raytracer import Sphere

    rng = np.random.default_rng(3)
    return [Sphere(center=rng.uniform(-3, 3, 3), radius=float(rng.uniform(0.6, 1.4)),
                   color=rng.uniform(0.2, 1.0, 3)) for _ in range(30)]


def _camera(**kw):
    from chimol.render.raytracer import RayCamera

    return RayCamera(origin=np.array([0.0, 0.0, 16.0]), forward=np.array([0.0, 0.0, -1.0]),
                     up=np.array([0.0, 1.0, 0.0]), fov_degrees=35.0, far_clip=40.0, **kw)


def _trace(**kw):
    from chimol.render.raytracer import NoComputeDevice, trace

    common = dict(light_directions=np.array([[0.3, 0.4, 0.86], [-0.5, 0.2, 0.84]]),
                  width=160, height=120, ssaa=2, background=(0, 0, 0), depth_cue=False,
                  color_blend=False, shadow=True, gamma=0.0)
    common.update(kw)
    try:
        return trace(spheres=_spheres(), camera=_camera(), **common)
    except NoComputeDevice as exc:  # pragma: no cover
        pytest.skip(str(exc))


@pytest.fixture
def sources(monkeypatch):
    """The WGSL each tracer dispatch compiles."""
    from chimol.render import compute

    seen = []
    real = compute._Job

    class Spy(real):
        def __init__(self, shader, entry_point):
            seen.append(shader)
            super().__init__(shader, entry_point)

    monkeypatch.setattr(compute, "_Job", Spy)
    return seen


def _flags(source):
    return {name: f"const FEAT_{name}: bool = true;" in source
            for name in ("AO", "LENS", "ORTHO", "CLIP")}


def test_a_plain_trace_compiles_none_of_the_options(sources):
    _trace()
    traced = [s for s in sources if "fn ambient_visibility" in s]
    assert traced, "the tracer did not dispatch"
    assert _flags(traced[-1]) == {"AO": False, "LENS": False, "ORTHO": False, "CLIP": False}

    _trace(ao_samples=8, ao_distance=3.0)
    assert _flags(sources[-1])["AO"] and not _flags(sources[-1])["LENS"]


def test_the_plain_variant_draws_the_all_options_picture(monkeypatch):
    """Specialising changes no pixel: the shader with every option compiled in
    (and switched off in the uniform, as WP13 ran it) draws the same image."""
    from chimol.render import compute

    plain = _trace().astype(int)
    real = compute.raytrace_source
    monkeypatch.setattr(compute, "raytrace_source",
                        lambda **kw: real(ao=True, lens=True, ortho=True, clip=True))
    general = _trace().astype(int)
    assert (plain[..., :3].max(-1) > 0).sum() > 2000
    diff = np.abs(plain - general).max(-1)
    assert diff.max() <= 1, diff.max()
