"""PRD-128 WP2: the selection halo (``selection_indicator halo|both``).

Asserted on rendered pixels: the halo hugs the selected geometry where it is
the visible surface, is absent around a selected atom hidden behind another,
replaces the square markers in ``halo`` mode and joins them in ``both``; it
works through the visibility buffer, for sticks, and for the small-structure
path that draws its spheres as one mesh.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H = 320, 240
PINK = np.array([255, 51, 153])


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        return gpu_api.gpu.request_adapter_sync(power_preference="high-performance").request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


@pytest.fixture
def indicator(monkeypatch):
    from chimol.core.settings.config import _DISPLAY_CONFIG

    section = dict(_DISPLAY_CONFIG.get("selection") or {})
    monkeypatch.setitem(_DISPLAY_CONFIG, "selection", section)
    section = _DISPLAY_CONFIG["selection"]     # the config wraps what it is given

    def set_(mode, width=3.0):
        section["indicator"] = mode
        section["halo_width"] = width
        section["color"] = [1.0, 0.2, 0.6, 1.0]
    return set_


def _scene(selected, *, n_extra=0):
    """Sphere A left (selected), B right, C behind B (selected, hidden)."""
    from chimol.render import pack, scene
    from chimol.render.markers import selection_markers

    # C on the eye ray through B, farther away: wholly behind it.
    centres = [(-6.0, 0.0, 0.0), (6.0, 0.0, 0.0), (6.0 * 53.0 / 45.0, 0.0, -8.0)]
    rng = np.random.default_rng(1)
    extra = rng.uniform(-1, 1, (n_extra, 3)) * [3, 3, 1] + [0.0, -40.0, 0.0]
    pts = np.asarray(centres + [tuple(p) for p in extra], np.float32)
    cols = np.tile([[0.3, 0.6, 0.9, 1.0]], (len(pts), 1)).astype(np.float32)
    spheres = scene.SceneObject("spheres", scene.Geometry(
        kind="points", positions=pts, colors=cols,
        radii=np.full(len(pts), 3.0, np.float32), meta={"world_radius": True}))
    marks = selection_markers(pts[list(selected)], 7.0)
    return pack.pack_scene(scene.Scene(objects=[spheres, *marks], center=(0, 0, 0), radius=20.0))


def _state():
    return [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -45.0, 0.0, 0.0, 0.0, 20.0, 120.0, -40.0]


def _pink(img):
    return np.abs(img[:, :, :3].astype(int) - PINK).max(-1) <= 6


def _render(device, packed, **kw):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    return WgpuMeshRenderer(W, H, device=device).render(
        packed, _state(), depth_cue={"enabled": False}, **kw)


@pytest.mark.parametrize("through_visbuffer", [False, True])
def test_the_halo_hugs_what_is_selected_and_visible(device, indicator, monkeypatch,
                                                    through_visbuffer):
    from chimol.render import visbuffer

    monkeypatch.setattr(visbuffer, "MIN_ATOMS", 3 if through_visbuffer else 10**9)
    packed = _scene(selected=(0, 2))
    indicator("halo")
    img = _render(device, packed)
    pink = _pink(img)
    left, right = pink[:, : W // 2], pink[:, W // 2:]
    # A ring round A: pixels on both sides of it, none at its centre.
    assert left.sum() > 150, left.sum()
    cy, cx = np.argwhere(left).mean(axis=0)
    assert not left[int(cy) - 3:int(cy) + 4, int(cx) - 3:int(cx) + 4].any()
    # C is selected but hidden behind B: no halo, and (halo mode) no marker.
    assert right.sum() == 0, right.sum()

    indicator("markers")
    marked = _pink(_render(device, packed))
    # The square markers draw over everything, C's included.
    assert marked[:, W // 2:].sum() > 0
    assert marked.sum() < pink.sum() or marked[:, W // 2:].sum() > 0

    indicator("both")
    both = _pink(_render(device, packed))
    assert both[:, W // 2:].sum() > 0 and both[:, : W // 2].sum() >= left.sum()


def test_off_by_default(device, indicator):
    packed = _scene(selected=(0,))
    indicator("markers")
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    renderer = WgpuMeshRenderer(W, H, device=device)
    renderer.render(packed, _state(), depth_cue={"enabled": False})
    assert renderer.__dict__.get("_halo_draw") is None
    assert "_halo_state" not in renderer.__dict__


def test_sticks_and_the_sphere_mesh_get_a_halo(tmp_path_factory, indicator):
    """The application path: a small structure's spheres are one mesh, sticks are half-bonds."""
    import os
    from pathlib import Path

    os.environ.setdefault("CHIMOL_SETTINGS_DIR", str(tmp_path_factory.mktemp("settings")))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(360, 260), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    try:
        app.renderer._internal_gui._persist_enabled = False
        pdb = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"
        app.cmd.do(f"load {pdb}")
        app.cmd.do("bg_color black")
        app.cmd.do("select sele, resi 20-40")
        for rep in ("spheres", "sticks"):
            app.cmd.do(f"as {rep}")
            counts = {}
            for mode in ("markers", "halo"):
                app.cmd.do(f"set selection_indicator, {mode}")
                app.draw_frame()
                counts[mode] = (app.renderer.grab_image(chrome=False), app.renderer._gpu.__dict__.get("_halo_draw"))
            markers_img, halo_img = counts["markers"][0], counts["halo"][0]
            assert counts["markers"][1] is None and counts["halo"][1] is not None, rep
            assert _pink(halo_img).sum() > 300, (rep, _pink(halo_img).sum())
            # The markers are gone: the black core of PyMOL's square marker.
            changed = np.abs(markers_img[:, :, :3].astype(int) - halo_img[:, :, :3].astype(int)).max(-1)
            assert (changed > 30).sum() > 300, rep
    finally:
        app.close()
