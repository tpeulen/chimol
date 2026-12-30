"""PRD-128 WP7: lighting and material completeness, asserted on rendered pixels.

Light colours tint what they light; lights fixed in the scene stay put while
the camera turns; ``material`` changes the highlight, globally or for the
objects a selection reaches only; the depth cue fogs towards its own colour;
``lighting`` with no argument reports everything; and a session brings the
lighting and the materials back.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"


@pytest.fixture
def app(tmp_path):
    import os

    os.environ.setdefault("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.core.settings.config import _DISPLAY_CONFIG
    from chimol.hosts.native.app import ChimolApp

    saved = {k: (dict(v) if isinstance(v, dict) else v)
             for k, v in _DISPLAY_CONFIG.items() if k in ("lighting", "depth_cue", "material")}
    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    messages: list[str] = []
    app.cmd._message_callback = messages.append
    app.cmd._error_callback = messages.append
    app.messages = messages
    app.cmd.do(f"load {PDB}")
    app.cmd.do("as spheres")
    app.cmd.do("bg_color black")
    yield app
    app.close()
    for key in ("lighting", "depth_cue", "material"):
        if key in saved:
            _DISPLAY_CONFIG[key] = saved[key]
        else:
            _DISPLAY_CONFIG.pop(key, None)


def _img(app):
    return app.renderer.grab_image(chrome=False)[:, :, :3].astype(float)


def _drawn(img):
    return img.max(-1) > 8


def test_a_coloured_key_light_tints_what_it_lights_and_default_restores(app):
    base = _img(app)
    app.cmd.do("lighting key_color=red")
    red = _img(app)
    mask = _drawn(base)
    gain_r = red[mask, 0].mean() / base[mask, 0].mean()
    gain_g = red[mask, 1].mean() / base[mask, 1].mean()
    assert gain_r > 0.97 and gain_g < 0.9, (gain_r, gain_g)
    assert app.renderer.lighting_state()["key_color"] == (1.0, 0.0, 0.0)
    app.cmd.do("lighting default")
    app.cmd.do("lighting key_light_intensity=1.0, fill_light_intensity=0.5, ambient_light_intensity=0.41")
    restored = _img(app)
    assert np.abs(restored - base).max() <= 1


def _lean(img):
    """How far the brightness leans from the drawn area's centre, in pixels (x)."""
    lum = img.mean(-1)
    ys, xs = np.nonzero(_drawn(img))
    w = lum[ys, xs]
    return float((xs * w).sum() / w.sum() - xs.mean())


def test_lights_fixed_in_the_scene_stay_while_the_camera_turns():
    """One sphere, one light travelling +x (so lit from the left), half a turn."""
    from chimol.render import pack, scene
    from chimol.render.lighting import LightRig
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    try:
        renderer = WgpuMeshRenderer(160, 120)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    ball = scene.SceneObject("ball", scene.Geometry(
        kind="points", positions=np.zeros((1, 3), np.float32),
        colors=np.array([[0.8, 0.8, 0.8, 1.0]], np.float32),
        radii=np.array([5.0], np.float32), meta={"world_radius": True}))
    packed = pack.pack_scene(scene.Scene(objects=[ball], center=(0, 0, 0), radius=6.0))

    def state(turned):
        c = -1.0 if turned else 1.0
        return [c, 0, 0, 0, 1, 0, 0, 0, c, 0, 0, -30.0, 0, 0, 0, 5.0, 60.0, -40.0]

    leans = {}
    for fixed in (False, True):
        rig = LightRig(light_dir=(-1.0, 0.0, 0.0), fill=0.0, move_with_camera=not fixed)
        for turned in (False, True):
            img = renderer.render(packed, state(turned), lighting=rig,
                                  depth_cue={"enabled": False})[:, :, :3].astype(float)
            leans[(fixed, turned)] = _lean(img)
    assert leans[(False, False)] < -2 and leans[(False, True)] < -2, leans
    assert leans[(True, False)] < -2 and leans[(True, True)] > 2, leans


def test_lighting_move_with_camera_reaches_the_rig(app):
    app.cmd.do("lighting move_with_camera=0, direction=[1,0,0]")
    rig = app.renderer._resolved_rig()
    assert rig.move_with_camera is False and rig.light_dir == pytest.approx((-1.0, 0.0, 0.0))


def test_material_presets_change_the_highlight(app):
    base = _img(app)
    app.cmd.do("material dull")
    dull = _img(app)
    app.cmd.do("material shiny")
    shiny = _img(app)
    mask = _drawn(base)
    # The highlight is white: it lifts the *smallest* channel of the
    # brightest pixels.

    def glints(img):
        px = img[mask]
        top = px.mean(-1) >= np.percentile(px.mean(-1), 98)
        return float(px[top].min(-1).mean())

    assert glints(dull) + 3 < glints(base) < glints(shiny) - 3, (
        glints(dull), glints(base), glints(shiny))
    app.cmd.do("material default")
    assert np.abs(_img(app) - base).max() <= 1


def test_a_material_for_a_selection_changes_only_that_object(app):
    app.cmd.do(f"load {PDB}, other")
    app.cmd.do("as spheres")
    app.cmd.do("translate [60, 0, 0], other")
    app.cmd.do("zoom all")
    base = _img(app)
    app.cmd.do("material dull, other")
    after = _img(app)
    changed = np.abs(after - base).max(-1) > 2
    ys, xs = np.nonzero(changed)
    assert len(xs) > 50
    # Everything that changed is on one side: the other object.
    side = xs.mean() > base.shape[1] / 2
    assert ((xs > base.shape[1] / 2) == side).mean() > 0.98


def test_the_depth_cue_has_a_colour_of_its_own(app):
    app.cmd.do("bg_color white")
    base = _img(app)
    app.cmd.do("lighting depth_cue_color=red, depth_cue_start=0.0, depth_cue_end=1.0")
    fogged = _img(app)
    mask = np.abs(base - 255).max(-1) > 8
    redness = lambda img: (img[mask, 0] - img[mask, 1]).mean()  # noqa: E731
    assert redness(fogged) > redness(base) + 10


def test_lighting_reports_everything(app):
    app.messages.clear()
    app.cmd.do("lighting")
    text = app.messages[-1]
    for key in ("key_color", "fill_color", "ambient_color", "direction", "fill_direction",
                "move_with_camera", "depth_cue_color", "depth_cue_start", "depth_cue_end",
                "multishadow", "key_light_intensity"):
        assert key in text, key


def test_a_session_brings_lighting_and_materials_back(app, tmp_path):
    app.cmd.do(f"load {PDB}, other")
    app.cmd.do("as spheres")
    app.cmd.do("translate [60, 0, 0], other")
    app.cmd.do("zoom all")
    app.cmd.do("lighting soft")
    app.cmd.do("lighting key_color=orange, direction=[1,-1,-1]")
    app.cmd.do("material shiny, other")
    state = app.renderer.lighting_state()
    image = _img(app)
    path = tmp_path / "lit.chimol"
    app.cmd.do(f"save {path}")
    app.cmd.do("lighting default")
    app.cmd.do("material default")
    app.cmd.do("delete all")
    app.cmd.do(f"load {path}")
    assert app.renderer.lighting_state() == state
    assert np.abs(_img(app) - image).max() <= 2
