"""PRD-128 WP14: stereo in the live viewport, not only in `png`.

Asserted on rendered pixels: side by side, the left and right halves of the
frame are exactly the two eyes rendered on their own at half width; top over
bottom likewise; the anaglyph's red is the left eye's luminance and its green
and blue the right eye's; a sphere nearer than the convergence point moves
between the eyes and one on it does not; and `camera sbs` reaches the frame
the window draws (``frame_arguments``), `camera mono` takes it away.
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
W, H = 320, 200


def _scene():
    from chimol.render import pack, scene

    pts = np.array([[-6.0, 0.0, 0.0], [6.0, 0.0, 12.0]], np.float32)   # on / in front
    cols = np.array([[1, 0.2, 0.2, 1], [0.2, 0.9, 0.3, 1]], np.float32)
    obj = scene.SceneObject("s", scene.Geometry(
        kind="points", positions=pts, colors=cols,
        radii=np.array([[3.0], [2.0]], np.float32), meta={"world_radius": True}))
    return pack.pack_scene(scene.Scene(objects=[obj], center=(0, 0, 0), radius=15.0))


STATE = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -60.0, 0, 0, 0, 30.0, 90.0, -40.0]


def _renderer(w=W, h=H):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    try:
        return WgpuMeshRenderer(w, h)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


def _eyes(r, size, sep=4.0):
    from chimol.render.stereo import eye_states
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    left, right = eye_states(STATE, sep, 60.0)
    out = []
    for state in (left, right):
        eye = WgpuMeshRenderer(*size, device=r.device, format=r.format)
        out.append(eye.render(_scene(), state, depth_cue={"enabled": False}).astype(int))
    return out


def test_side_by_side_is_the_two_eyes(tmp_path):
    r = _renderer()
    img = r.render(_scene(), STATE, depth_cue={"enabled": False},
                   stereo={"mode": "sbs", "separation": 4.0, "convergence": 60.0}).astype(int)
    left, right = _eyes(r, (W // 2, H))
    assert np.abs(img[:, : W // 2] - left).max() <= 1
    assert np.abs(img[:, W // 2:] - right).max() <= 1

    # The near (green) sphere moves between the eyes; the red one, on the
    # convergence point, does not.
    def centre(eye, channel):
        other = [c for c in range(3) if c != channel]
        mask = (eye[..., channel] > 120) & (eye[..., other].max(-1) < 0.6 * eye[..., channel])
        return np.nonzero(mask)[1].mean()

    assert abs(centre(left, 1) - centre(right, 1)) > 3.0
    assert abs(centre(left, 0) - centre(right, 0)) < 0.75


def test_top_bottom_and_anaglyph(tmp_path):
    r = _renderer()
    tb = r.render(_scene(), STATE, depth_cue={"enabled": False},
                  stereo={"mode": "tb", "separation": 4.0, "convergence": 60.0}).astype(int)
    left, right = _eyes(r, (W, H // 2))
    assert np.abs(tb[: H // 2] - left).max() <= 1
    assert np.abs(tb[H // 2:] - right).max() <= 1

    ana = r.render(_scene(), STATE, depth_cue={"enabled": False},
                   stereo={"mode": "anaglyph", "separation": 4.0, "convergence": 60.0}).astype(int)
    left, right = _eyes(r, (W, H))
    luma = left[..., :3] @ np.array([0.299, 0.587, 0.114])
    assert np.abs(ana[..., 0] - luma).max() <= 2
    assert np.abs(ana[..., 1:] - right[..., 1:]).max() <= 1


def test_the_camera_command_reaches_the_window(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    try:
        app = ChimolApp(size=(400, 300), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    try:
        app.cmd.do(f"load {PDB}")
        canvas = app.renderer

        def frame():
            args = canvas.frame_arguments()
            r = WgpuMeshRenderer(canvas._gpu.width, canvas._gpu.height,
                                 device=canvas._gpu.device, format=canvas._gpu.format)
            r.set_volumes([])
            img = r.render(args["scene"], args["view_state"], viewport=args["viewport"],
                           background=args["background"], lighting=args["lighting"],
                           target_radius=args["target_radius"], stereo=args["stereo"])
            return args, img.astype(int)

        args, mono = frame()
        assert args["stereo"] is None
        app.cmd.do("camera sbs")
        args, sbs = frame()
        assert args["stereo"]["mode"] == "sbs"
        x, y, w, h = (int(v) for v in args["viewport"])
        column = sbs[y:y + h, x:x + w]
        half = w // 2
        lhs = (column[:, :half].max(-1) > 40).sum()
        rhs = (column[:, half:2 * half].max(-1) > 40).sum()
        assert lhs > 500 and rhs > 500
        # Two squeezed molecules, not the one the mono frame draws.
        assert np.abs(sbs - mono).max() > 100
        app.cmd.do("camera mono")
        assert canvas.frame_arguments()["stereo"] is None
    finally:
        app.close()
