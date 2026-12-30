"""PRD-128 WP5: the quality lighting path, and the baked path left alone.

On rendered pixels: the shadow map's shadow lands where a float64 ray toward
the key light says it should, in two camera orientations 90 degrees apart --
the light turns with the camera and the shadow must follow it, which the
baked (model-space) shadow cannot; screen-space occlusion darkens the cleft
between two spheres and not their open faces; the baked/performance path
builds and runs nothing. And the ``lighting`` command maps the ChimeraX
presets onto the effect settings per ``render_mode``.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H = 320, 240


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
        return adapter.request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


def _packed(centres, radii):
    from chimol.render import pack, scene

    n = len(centres)
    geom = scene.Geometry(kind="points", positions=np.asarray(centres, np.float32),
                          colors=np.tile([[0.8, 0.8, 0.8, 1.0]], (n, 1)).astype(np.float32),
                          radii=np.asarray(radii, np.float32), meta={"world_radius": True})
    return pack.pack_scene(scene.Scene(objects=[scene.SceneObject("s", geom)],
                                       center=(0.0, 0.0, 0.0), radius=10.0))


def _state(yaw_deg):
    a = np.radians(yaw_deg)
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    # Perspective (PyMOL: a negative slot 17).
    return [*rot.ravel().tolist(), 0.0, 0.0, -40.0, 0.0, 0.0, 0.0, 10.0, 100.0, -45.0]


def _render(device, packed, state, shadows, ao="baked"):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    renderer = WgpuMeshRenderer(W, H, device=device)
    renderer.shadows_mode, renderer.ao_mode = shadows, ao
    img = renderer.render(packed, state, depth_cue={"enabled": False}, target_radius=10.0)
    return renderer, img.astype(float)


def _expected_shadow(packed, state, light_dir):
    """Pixels of the big sphere whose ray toward the light meets the small one."""
    from chimol.core.camera.view_state import unpack_view_state
    from chimol.render.wgpu_backend import perspective, view_matrix

    vs = unpack_view_state(state)
    anchor = np.asarray(packed.center_f64, np.float64)
    view = view_matrix(vs.rotation, np.asarray(vs.target, np.float64) - anchor, vs.distance, vs.shift)
    proj = perspective(vs.fov, W / H, vs.near, vs.far)
    geom = packed.objects[0].geometry
    centres = (view[:3, :3] @ np.asarray(geom.positions, np.float64).T).T + view[:3, 3]
    radii = np.asarray(geom.radii, np.float64).reshape(-1)
    big, small = centres[0], centres[1]
    inv = np.linalg.inv(proj)
    L = np.asarray(light_dir, np.float64)
    L /= np.linalg.norm(L)
    mask = np.zeros((H, W), bool)
    for y in range(H):
        for x in range(W):
            p = inv @ np.array([(x + 0.5) / W * 2 - 1, 1 - (y + 0.5) / H * 2, 0.5, 1.0])
            d = p[:3] / p[3]
            d /= np.linalg.norm(d)
            tc = big @ d
            disc = radii[0] ** 2 - (big @ big - tc * tc)
            if disc < 0:
                continue
            hit = d * (tc - np.sqrt(disc))
            # the small sphere must not be in front of the big one here
            ts = small @ d
            if small @ small - ts * ts <= radii[1] ** 2 and ts - np.sqrt(radii[1] ** 2 - (small @ small - ts * ts)) < tc - np.sqrt(disc):
                continue
            n = (hit - big) / radii[0]
            if n @ L <= 0.35:      # the shader fades shadows in from the terminator
                continue
            rel = small - hit
            along = rel @ L
            if along > 0 and rel @ rel - along * along <= radii[1] ** 2:
                mask[y, x] = True
    return mask


@pytest.mark.parametrize("yaw", [0.0, 90.0])
def test_the_map_shadow_follows_the_light_after_a_turn(device, yaw):
    from chimol.render.lighting import resolve_light_rig

    # A small sphere between the key light (upper left, in front) and a big one.
    light = np.asarray(resolve_light_rig().light_dir, np.float64)
    packed = _packed([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [6.0, 1.5])
    # Place the occluder along the light from the big sphere's surface, in
    # *view* space for this camera, then take it back to the world.
    state = _state(yaw)
    from chimol.core.camera.view_state import unpack_view_state

    rot = np.asarray(unpack_view_state(state).rotation, np.float64)
    occluder_view = light / np.linalg.norm(light) * 9.0
    occluder_world = rot.T @ occluder_view
    packed = _packed([[0.0, 0.0, 0.0], occluder_world], [6.0, 1.5])
    _r, lit = _render(device, packed, state, "off")
    _r, shadowed = _render(device, packed, state, "map")
    dark = (lit - shadowed).mean(-1) > 6.0
    expected = _expected_shadow(packed, state, light)
    assert expected.sum() > 150, expected.sum()
    iou = (dark & expected).sum() / max((dark | expected).sum(), 1)
    assert iou >= 0.6, (iou, dark.sum(), expected.sum())


def test_occlusion_darkens_the_cleft_not_the_open_face(device):
    packed = _packed([[-3.2, 0.0, 0.0], [3.2, 0.0, 0.0]], [3.5, 3.5])
    state = _state(0.0)
    _r, plain = _render(device, packed, state, "off", "baked")
    _r, occluded = _render(device, packed, state, "off", "baked+gtao_high")
    covered = plain.sum(-1) > 0
    darker = (plain - occluded).mean(-1)
    ys, xs = np.nonzero(covered)
    cx = W // 2
    cleft = covered & (np.abs(np.arange(W)[None, :] - cx) < 6)
    outer = covered & (np.abs(np.arange(W)[None, :] - cx) > 30)
    assert cleft.sum() > 20 and outer.sum() > 200
    assert darker[cleft].mean() > 3.0 * max(darker[outer].mean(), 0.5), (
        darker[cleft].mean(), darker[outer].mean())


def test_the_baked_path_builds_and_runs_nothing(device):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed = _packed([[0.0, 0.0, 0.0], [3.0, 3.0, 5.0]], [6.0, 1.5])
    state = _state(0.0)
    plain = WgpuMeshRenderer(W, H, device=device).render(packed, state)
    renderer, baked = _render(device, packed, state, "baked", "baked")
    assert "_postlight" not in renderer.__dict__
    assert np.array_equal(plain.astype(float), baked)


def test_the_lighting_command_follows_render_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    from chimol.core.settings.registry import get_setting, set_setting
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(240, 160), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    messages, errors = [], []
    app.cmd.set_message_callback(messages.append)
    app.cmd.set_error_callback(errors.append)
    try:
        set_setting("render_mode", "performance")
        set_setting("shadow_mode", "auto")
        app.cmd.do("lighting full")
        assert any("baked" in m and "render_mode" in m for m in messages)
        assert get_setting("shadow_mode") == "auto"
        app.draw_frame()
        assert app.renderer._gpu.shadows_mode == "baked"

        set_setting("render_mode", "quality")
        app.cmd.do("lighting full")
        app.draw_frame()
        assert app.renderer._gpu.shadows_mode == "map+contact"
        app.cmd.do("lighting soft")
        app.draw_frame()
        assert app.renderer._gpu.shadows_mode == "off"
        assert app.renderer._gpu.ao_mode == "baked+gtao_high"

        app.cmd.do("lighting shadows=map, multishadow=16, quality_of_shadows=fine")
        app.draw_frame()
        gpu = app.renderer._gpu
        assert (gpu.shadows_mode, gpu.ao_mode, gpu.shadow_quality) == ("map", "baked+gtao_low", "fine")
        errors.clear()
        app.cmd.do("lighting shadows=sometimes")
        assert errors and "shadows" in errors[-1]
    finally:
        set_setting("render_mode", "performance")
        set_setting("shadow_mode", "auto")
        set_setting("ao_mode", "auto")
        set_setting("shadow_quality", "normal")
        app.close()
