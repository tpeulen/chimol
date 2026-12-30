"""PRD-128: wide lines drawn cheaply, with WP11's picture.

The forward pass draws a ``line_wide`` geometry as one indexed triangle list
whose vertices pull their segment from the line buffer (``vs_wide_pull``),
passing on the view position only when a section plane cuts the object; a
line that comes out narrower than 1.5 drawn pixels is drawn as the line list.
Asserted on pixels: the pulled quads draw what WP11's instanced strip drew
(depth cue on, two-coloured segments, with and without a section plane), and
a line of width 1.2 draws what the line list draws.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("wgpu")


def _scene(width, n=400, seed=5):
    from chimol.render import pack, scene

    rng = np.random.default_rng(seed)
    pts = rng.uniform(-9.0, 9.0, (2 * n, 3)).astype(np.float32)
    cols = np.ones((2 * n, 4), np.float32)
    cols[:, :3] = rng.uniform(0.2, 1.0, (2 * n, 3))
    obj = scene.SceneObject("l", scene.Geometry(
        kind="line", positions=pts, colors=cols, meta={"width": width}))
    return pack.pack_scene(scene.Scene(objects=[obj], center=(0, 0, 0), radius=16.0))


def _render(monkeypatch, how, width, **kw):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    monkeypatch.setenv("CHIMOL_WIDE_LINES", how)
    try:
        r = WgpuMeshRenderer(320, 240)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -45.0, 0, 0, 0, 25.0, 70.0, -45.0]
    return r.render(_scene(width), state, **kw)[:, :, :3].astype(int)


@pytest.mark.parametrize("width", [2.0, 5.0])
def test_pulled_quads_draw_the_instanced_picture(monkeypatch, width):
    cue = {"enabled": True}
    pulled = _render(monkeypatch, "pull", width, depth_cue=cue)
    strip = _render(monkeypatch, "instanced", width, depth_cue=cue)
    drawn = pulled.max(-1) > 0
    assert drawn.mean() > 0.05
    diff = np.abs(pulled - strip).max(-1)
    assert diff.max() <= 1, (diff.max(), (diff > 1).sum())


def test_pulled_quads_honour_a_section_plane(monkeypatch):
    section = [(1.0, 0.0, 0.0, 0.0)]
    cut = _render(monkeypatch, "pull", 3.0, depth_cue={"enabled": False}, section=section)
    strip = _render(monkeypatch, "instanced", 3.0, depth_cue={"enabled": False},
                    section=section)
    whole = _render(monkeypatch, "pull", 3.0, depth_cue={"enabled": False})
    assert np.abs(cut - strip).max() <= 1
    # The plane removed something.
    assert (whole.max(-1) > 0).sum() > (cut.max(-1) > 0).sum() * 1.3


def test_a_line_under_one_and_a_half_pixels_is_the_line_list(monkeypatch):
    narrow = _render(monkeypatch, "pull", 1.2, depth_cue={"enabled": False})
    listed = _render(monkeypatch, "pull", 1.0, depth_cue={"enabled": False})
    assert (listed.max(-1) > 0).mean() > 0.02
    assert np.abs(narrow - listed).max() == 0
