"""PRD-128 WP10 follow-ups: the key's ticks and title, a 2-D label's box, and
the overlays of a traced image larger than the GPU's texture limit.

Asserted on exported pixels (the scene hidden, so only the figure draws) and
on the overlay layer `ray` composites.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"
W, H = 480, 320


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(W, H), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    errors = []
    app.cmd.set_error_callback(errors.append)
    app.errors = errors
    app.cmd.do(f"load {PDB}")
    app.cmd.do("hide everything")
    app.cmd.do("bg_color black")
    yield app
    app.close()


def _export(app):
    return app.renderer.export_image(W, H, supersample=1)[:, :, :3].astype(int)


def _key_box():
    """The key's bar in image pixels: (x0, x1, top, bottom), the defaults."""
    from chimol.render.figure import KEY_DEFAULTS

    x0 = KEY_DEFAULTS["pos"][0] * W
    bottom = (1.0 - KEY_DEFAULTS["pos"][1]) * H
    return x0, x0 + KEY_DEFAULTS["size"][0] * W, bottom - KEY_DEFAULTS["size"][1] * H, bottom


def test_the_key_draws_ticks_to_its_labels(app):
    app.cmd.do("key red:low white: blue:high")
    plain = _export(app)
    app.cmd.do("key ticks=on")
    ticked = _export(app)
    assert not app.errors, app.errors
    x0, x1, _top, bottom = _key_box()
    step = (x1 - x0) / 3
    rows = slice(int(bottom) + 1, int(bottom) + 4)
    for i, labelled in ((0, True), (1, False), (2, True)):
        cx = int(x0 + (i + 0.5) * step)
        band = ticked[rows, cx - 1:cx + 2].max(-1)
        if labelled:
            assert band.max() > 200, (i, band)
        else:
            assert band.max() < 40, (i, band)
        assert plain[rows, cx - 1:cx + 2].max() < 40


def test_the_key_draws_a_title_over_the_bar(app):
    app.cmd.do("key red:low white: blue:high")
    plain = _export(app)
    app.cmd.do("key title=Charge")
    titled = _export(app)
    x0, x1, top, _bottom = _key_box()
    above = (slice(int(top) - 24, int(top) - 1), slice(int(x0), int(x1)))
    assert plain[above].max() < 40
    assert (titled[above].max(-1) > 200).sum() > 20
    app.cmd.do("key title=off")
    assert np.array_equal(_export(app), plain)


def test_a_2d_label_can_have_a_box(app):
    app.cmd.do("label2d t, Lysozyme, x=0.4, y=0.5, size=20, color=white")
    plain = _export(app)
    app.cmd.do("label2d t, bg_color=blue, margin=6")
    boxed = _export(app)
    assert not app.errors, app.errors

    def blue(img):
        return (img[..., 2] > 200) & (img[..., 0] < 40) & (img[..., 1] < 40)

    assert blue(plain).sum() == 0
    ys, xs = np.nonzero(blue(boxed))
    assert ys.size > 500
    # The box surrounds the text: the white glyphs sit inside its extent.
    gy, gx = np.nonzero(plain.min(-1) > 200)
    assert xs.min() < gx.min() and xs.max() > gx.max()
    assert ys.min() < gy.min() and ys.max() > gy.max()
    app.cmd.do("label2d t, bg_color=off")
    assert np.array_equal(_export(app), plain)


def test_an_overlay_layer_past_the_texture_limit_is_tiled(app, monkeypatch):
    """A traced image larger than the GPU allows keeps its overlays."""
    from chimol.render import export

    app.cmd.do("label2d t, Lysozyme, x=0.1, y=0.5, size=28, color=magenta")
    app.cmd.do("key red:low white: blue:high, ticks=on, title=Charge")
    app.cmd.do("arrow2d a, 0.5, 0.2, 0.9, 0.8, color=yellow")
    canvas = app.renderer
    whole = canvas.figure_layer(W, H)
    assert whole is not None and whole[..., 3].max() > 0
    monkeypatch.setattr(export, "max_texture_side", lambda device: 128)
    tiled = canvas.figure_layer(W, H)
    assert tiled is not None, "the layer gave up past the texture limit"
    differs = np.abs(tiled.astype(int) - whole.astype(int)).max(-1) > 2
    assert differs.mean() < 0.002, differs.sum()
