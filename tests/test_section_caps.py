"""PRD-128 WP9: section planes, complete -- caps, every shader, per-object planes.

Asserted on rendered pixels: a cut through a sphere, a stick, a closed mesh
and a space-fill protein shows a solid face (no background inside the cut
outline) and with `section_caps` off it does not; lines, instanced meshes and
markers are cut too; a plane naming one object cuts only that object.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H = 200, 160
PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"


@pytest.fixture
def caps(monkeypatch):
    from chimol.core.settings.config import _DISPLAY_CONFIG

    monkeypatch.setitem(_DISPLAY_CONFIG, "section", {"caps": True})
    section = _DISPLAY_CONFIG["section"]

    def set_(on):
        section["caps"] = bool(on)
    return set_


def _render(objects, section, **kw):
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed = pack.pack_scene(scene.Scene(objects=list(objects), center=(0, 0, 0), radius=10.0))
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -40.0, 0, 0, 0, 10.0, 80.0, -40.0]
    try:
        r = WgpuMeshRenderer(W, H)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    return r.render(packed, state, depth_cue={"enabled": False}, section=section,
                    **kw)[:, :, :3].astype(int)


def _drawn(img):
    return img.max(-1) > 6


def _disc(radius_world, distance=40.0):
    """Pixels inside the projection of a centred circle of this radius at z=0, shrunk 2 px."""
    from chimol.render.wgpu_backend import perspective

    P = perspective(40.0, W / H, 10.0, 80.0)
    r_px = radius_world * P[1, 1] * 0.5 * H / distance - 2.0
    ys, xs = np.mgrid[0:H, 0:W]
    return np.hypot(xs + 0.5 - W / 2, ys + 0.5 - H / 2) < r_px


# Keep the far half (z <= 0): normal -z, d = 0.
FACING = [(0.0, 0.0, -1.0, 0.0)]


def _sphere():
    from chimol.render import scene

    return scene.SceneObject("ball", scene.Geometry(
        kind="points", positions=np.zeros((1, 3), np.float32),
        colors=np.array([[0.9, 0.3, 0.2, 1.0]], np.float32),
        radii=np.array([6.0], np.float32), meta={"world_radius": True}))


def test_a_cut_sphere_shows_a_solid_disc(caps):
    capped = _render([_sphere()], FACING)
    disc = _disc(6.0)
    assert _drawn(capped)[disc].all()
    # Flat: the cap faces the camera, so its shading is even across it.
    assert capped[disc].std(axis=0).max() < 6
    caps(False)
    hollow = _render([_sphere()], FACING)
    assert not _drawn(hollow)[disc].any()


def test_a_cut_stick_and_a_cut_closed_mesh_are_solid(caps):
    from chimol.render import scene
    from chimol.render.scene import Geometry

    stick = scene.SceneObject("stick", scene.Geometry(
        kind="cylinders", positions=np.array([[0, -8, 0], [0, 8, 0]], np.float32),
        colors=np.array([[0.2, 0.8, 0.2, 1.0]] * 2, np.float32), meta={"radius": 3.0}))
    capped = _render([stick], FACING)
    # The cut face of a stick lying across the view: a 6-wide band.
    band = np.zeros((H, W), bool)
    band[H // 2 - 25:H // 2 + 25, W // 2 - 5:W // 2 + 5] = True
    assert _drawn(capped)[band].all()
    caps(False)
    assert not _drawn(_render([stick], FACING))[band].all()

    # A closed mesh: a tessellated sphere.
    from chimol.core.viewer._common import _build_sphere_mesh  # noqa: F401
    lat, lon = 32, 48
    th = np.linspace(0, np.pi, lat)
    ph = np.linspace(0, 2 * np.pi, lon, endpoint=False)
    t, p = np.meshgrid(th, ph, indexing="ij")
    pts = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1).reshape(-1, 3) * 6.0
    idx = []
    for i in range(lat - 1):
        for j in range(lon):
            a, b = i * lon + j, i * lon + (j + 1) % lon
            c, d = a + lon, b + lon
            idx += [a, c, b, b, c, d]
    mesh = scene.SceneObject("shell", Geometry(
        kind="mesh", positions=pts.astype(np.float32), indices=np.asarray(idx, np.uint32),
        normals=(pts / 6.0).astype(np.float32),
        colors=np.tile([[0.3, 0.4, 0.9, 1.0]], (len(pts), 1)).astype(np.float32)))
    caps(True)
    capped = _render([mesh], FACING)
    disc = _disc(5.6)
    assert _drawn(capped)[disc].all()
    caps(False)
    open_ = _render([mesh], FACING)
    # Open: the inside of the shell shows, shaded as a surface, not as a flat cap.
    assert capped[disc].std(axis=0).max() < open_[disc].std(axis=0).max()


def test_a_cut_space_fill_protein_shows_solid_discs(tmp_path, caps):
    """148L as spheres, cut through its middle facing the camera.

    Every atom the plane passes through leaves a disc on the plane; inside
    those discs (shrunk by a pixel and a half) no pixel may be background.
    With caps off the same discs are open.
    """
    import os

    from chimol.render.wgpu_backend import WgpuMeshRenderer, perspective

    os.environ.setdefault("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(160, 120), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    try:
        app.cmd.do(f"load {PDB}")
        app.cmd.do("as spheres")
        scene = app.renderer._frame_scene()
    finally:
        app.close()
    atoms = [o for o in scene.objects if o.geometry.kind == "points"][0].geometry
    centre = np.asarray(scene.center, dtype=float)
    # Positions are anchor-relative in the packed scene; the camera looks at
    # the anchor down -z from 3 radii.
    pos = np.asarray(atoms.positions, dtype=float)
    radii = np.asarray(atoms.radii, dtype=float).reshape(-1)
    distance = float(scene.radius) * 3.0
    w_, h_ = 320, 240
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -distance, *centre,
             distance * 0.5, distance * 2.0, -40.0]
    # Keep the far half, z <= 0 relative to the anchor (world d = n . anchor).
    plane = (0.0, 0.0, -1.0, float(centre[2]))
    renderer = WgpuMeshRenderer(w_, h_)
    capped = renderer.render(scene, state, depth_cue={"enabled": False},
                             section=[plane])[:, :, :3].astype(int)
    caps(False)
    open_ = renderer.render(scene, state, depth_cue={"enabled": False},
                            section=[plane])[:, :, :3].astype(int)
    caps(True)

    P = perspective(40.0, w_ / h_, distance * 0.5, distance * 2.0)
    rel = pos - (centre - np.asarray(getattr(scene, "center_f64", centre)))
    # The atoms' z in the anchor frame is rel z; the cut is z = 0.
    cut = np.abs(rel[:, 2]) < radii
    disc_r = np.sqrt(np.maximum(radii[cut] ** 2 - rel[cut, 2] ** 2, 0.0))
    f = P[1, 1] * 0.5 * h_ / distance
    cx = w_ / 2 + rel[cut, 0] * f
    cy = h_ / 2 - rel[cut, 1] * f
    ys, xs = np.mgrid[0:h_, 0:w_]
    inside = np.zeros((h_, w_), bool)
    for x, y, r in zip(cx, cy, disc_r * f - 1.5):
        if r > 0.5:
            inside |= np.hypot(xs + 0.5 - x, ys + 0.5 - y) < r
    assert inside.sum() > 1500, inside.sum()
    assert (~_drawn(capped))[inside].sum() == 0, (~_drawn(capped))[inside].sum()
    assert (~_drawn(open_))[inside].sum() > 0.05 * inside.sum() or (
        np.abs(open_ - capped)[inside].max(-1) > 30).mean() > 0.3


def test_lines_instanced_meshes_and_markers_are_cut(caps):
    from chimol.render import scene
    from chimol.render.markers import selection_markers

    x = np.linspace(-9, 9, 40, dtype=np.float32)
    pts = np.zeros((len(x) * 2, 3), np.float32)
    pts[0::2, 0], pts[1::2, 0] = x, x
    pts[0::2, 1], pts[1::2, 1] = -6, 6
    lines = scene.SceneObject("lines", scene.Geometry(
        kind="line", positions=pts, colors=np.ones((len(pts), 4), np.float32)))
    marks = selection_markers(np.stack([x, np.zeros_like(x), np.zeros_like(x)], 1), 6.0)
    # Keep x >= 0: the left of the frame empties.
    keep_right = [(1.0, 0.0, 0.0, 0.0)]
    for objects in ([lines], marks):
        whole = _render(objects, None)
        cut = _render(objects, keep_right)
        left = (slice(None), slice(0, W // 2 - 4))
        assert _drawn(whole)[left].sum() > 50
        assert _drawn(cut)[left].sum() == 0

    quad = np.array([[-9, -6, 0], [9, -6, 0], [9, 6, 0], [-9, 6, 0]], np.float32)
    inst = scene.SceneObject("tiles", scene.Geometry(
        kind="mesh", positions=quad, indices=np.array([0, 1, 2, 0, 2, 3], np.uint32),
        normals=np.tile([[0, 0, 1.0]], (4, 1)).astype(np.float32),
        colors=np.ones((4, 4), np.float32),
        instances=scene.InstanceBlock(transforms=np.stack([np.eye(4, dtype=np.float32)] * 2))))
    whole = _render([inst], None)
    cut = _render([inst], keep_right)
    left = (slice(None), slice(0, W // 2 - 4))
    assert _drawn(whole)[left].sum() > 50 and _drawn(cut)[left].sum() == 0


def test_a_plane_naming_one_object_cuts_only_it(caps):
    from chimol.render import scene

    def ball(name, x):
        return scene.SceneObject(name, scene.Geometry(
            kind="points", positions=np.array([[x, 0, 0]], np.float32),
            colors=np.array([[0.8, 0.8, 0.8, 1.0]], np.float32),
            radii=np.array([3.0], np.float32), meta={"world_radius": True}))

    objects = [ball("left:balls", -6.0), ball("right:balls", 6.0)]
    whole = _render(objects, None)
    # Keep z <= -1 (cut the near caps off), for the object "right" only.
    cut = _render(objects, [(0.0, 0.0, -1.0, -1.0, "right")])
    left_half = (slice(None), slice(0, W // 2))
    right_half = (slice(None), slice(W // 2, W))
    assert np.abs(cut[left_half] - whole[left_half]).max() <= 1
    assert np.abs(cut[right_half] - whole[right_half]).max() > 20


def test_the_command_takes_an_object_and_caps(tmp_path):
    import os

    os.environ.setdefault("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.core.settings.registry import get_setting
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(160, 120), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    try:
        app.cmd.do(f"load {PDB}")
        name = app.viewer.objects[next(iter(app.viewer.objects))].name if hasattr(app, "viewer") else None
        objects = app.renderer._frame_scene().objects
        target = objects[0].id.split(":", 1)[0]
        entry_name = None
        for oid, entry in app.cmd._viewer.objects.items() if hasattr(app.cmd, "_viewer") else []:
            if oid == target:
                entry_name = entry.name
        app.cmd.do(f"slice add, z, 0, object={entry_name or name or '148l'}")
        rows = app.renderer._section
        assert rows and len(rows[0]) == 5 and rows[0][4] == target
        app.cmd.do("slice caps, off")
        assert get_setting("section_caps") is False
        app.cmd.do("slice caps, on")
        app.cmd.do("set depth_cue, 1")
        assert get_setting("section_caps") is True
    finally:
        app.close()
