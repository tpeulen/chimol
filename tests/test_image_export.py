"""PRD-128 WP1: ``png`` at any size -- supersampled, tiled, transparent, with dpi.

Asserted on the written pixels: an export at the window's size is the frame
the window draws; a tiled export is the whole one; supersampling reduces the
edge error against a much finer render; the transparent background has alpha
0 and the atoms alpha 1; the PNG carries the dpi; and ``png a.png, W, H``
writes exactly ``W x H``.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    import os

    os.environ.setdefault("CHIMOL_SETTINGS_DIR", str(tmp_path_factory.mktemp("settings")))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(480, 320), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    from pathlib import Path

    pdb = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"
    app.cmd.do(f"load {pdb}")
    app.cmd.do("as spheres")
    app.cmd.do("bg_color black")
    app.draw_frame()
    yield app
    app.close()


def _frame(app):
    canvas = app.renderer
    return dict(scene=canvas._frame_scene(), view_state=canvas.get_view_state(),
                background=canvas._background_rgb(), lighting=canvas._resolved_rig(),
                target_radius=canvas._target_radius, container=None, section=None)


def test_an_export_at_the_window_size_is_the_window_frame(app):
    from chimol.render.export import render_image

    canvas = app.renderer
    w, h = canvas._gpu.width, canvas._gpu.height
    grabbed = canvas.grab_image(chrome=False)
    exported = render_image(canvas._gpu.device, _frame(app), w, h, supersample=1)
    assert exported.shape == (h, w, 3)
    assert np.abs(grabbed.astype(int) - exported.astype(int)).max() <= 1


def test_a_tiled_export_is_the_whole_one(app):
    from chimol.render.export import render_image

    device = app.renderer._gpu.device
    whole = render_image(device, _frame(app), 300, 200, supersample=2)
    tiled = render_image(device, _frame(app), 300, 200, supersample=2, max_tile=64)
    assert (whole != whole[0, 0]).any()
    diff = np.abs(whole.astype(int) - tiled.astype(int)).max(-1)
    # Off-axis windows of one projection meet exactly; what may differ is a
    # depth tie two sphere draws resolve in a different order per tile.
    assert (diff > 1).mean() < 0.002, (diff > 1).sum()


def test_supersampling_reduces_edge_error(app):
    from chimol.render.export import render_image

    device = app.renderer._gpu.device
    fine = render_image(device, _frame(app), 160, 100, supersample=8).astype(float)
    coarse = render_image(device, _frame(app), 160, 100, supersample=1).astype(float)
    smooth = render_image(device, _frame(app), 160, 100, supersample=3).astype(float)
    edge = np.abs(fine - coarse).max(-1) > 24
    assert edge.sum() > 100
    err1 = np.abs(fine - coarse)[edge].mean()
    err3 = np.abs(fine - smooth)[edge].mean()
    assert err1 / err3 >= 2.0, (err1, err3)


def test_transparent_background_and_opaque_atoms(app):
    from chimol.render.export import render_image

    rgba = render_image(app.renderer._gpu.device, _frame(app), 240, 160,
                        supersample=2, transparent=True)
    assert rgba.shape == (160, 240, 4)
    alpha = rgba[..., 3]
    assert alpha[0, 0] == 0 and alpha[-1, -1] == 0
    covered = alpha > 0
    assert covered.mean() > 0.05
    # Away from the silhouette the atoms are opaque; along it, partial.
    interior = covered.copy()
    for shift in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
        interior &= np.roll(covered, shift, axis=(0, 1))
    assert (alpha[interior] >= 250).mean() > 0.99
    edge = covered & ~interior
    assert ((alpha[edge] > 0) & (alpha[edge] < 255)).any()


def test_the_png_command_writes_the_size_and_the_dpi(app, tmp_path):
    from PIL import Image

    app.cmd.do(f"png {tmp_path / 'big.png'}, 1200, 900, dpi=300, supersample=2")
    image = Image.open(tmp_path / "big.png")
    assert image.size == (1200, 900) and image.mode == "RGB"
    assert round(image.info["dpi"][0]) == 300
    app.cmd.do(f"png {tmp_path / 'clear.png'}, 300, transparent=1")
    clear = Image.open(tmp_path / "clear.png")
    assert clear.mode == "RGBA" and clear.size[0] == 300
    assert np.asarray(clear)[0, 0, 3] == 0
