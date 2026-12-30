"""The reslice and the ROI clip.

The reslice is the oblique plane: a volume of **diagonal sheets** (value
driven by ``x - y``) cut by a 45-degree tilt shows one uniform sheet,
where the axis-aligned slice shows stripes -- asserted on rendered pixels,
which is the only honest way to test a shader. The ROI clip is six section
planes: with the box over half the volume, the other half stops drawing.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.core.model.volume import VolumeGrid
from chimol.render.vol import build_volume, VolView

wgpu = pytest.importorskip("wgpu")


def _sheets(n=64):
    """A bright slab whose normal is ``(0, 1, 1)`` -- 45 degrees in y-z.

    Mind the array convention: a volume array is ``(x, y, z)`` with axis 0
    = x, and unpacking ``mgrid`` carelessly (as ``(zz, yy, xx)``) silently
    builds the slab in ``x + y`` instead -- a diagonal that no tilt of the
    z-plane can align with, and an afternoon of accusing a correct shader
    (the mistake is written down here on purpose).

    The untilted z-slice crosses the slab as one thin diagonal bar; a
    slice tilted ``yaw = +45 deg`` has normal ``(0, 1, 1)/sqrt(2)`` --
    it lies *in* the slab, and its whole face lights up.
    """
    _x, y, z = np.mgrid[0:n, 0:n, 0:n].astype(np.float32)
    field = np.zeros((n,) * 3, dtype=np.float32)
    field[np.abs((y + z) - n) < 3.0] = 1.0
    return field


@pytest.fixture(scope="module")
def sheets_path(tmp_path_factory):
    return build_volume(
        VolumeGrid.from_array(_sheets(), name="sheets"),
        tmp_path_factory.mktemp("wp12") / "sheets")


def _slice_frame(path, pitch=0.0, yaw=0.0):
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    renderer = WgpuMeshRenderer(320, 240)
    view = VolView.open(path)
    try:
        view.render_mode = "slices"
        view.reslice_pitch = float(pitch)
        view.reslice_yaw = float(yaw)
        # Park the x and y planes at the volume's edges: edge-on from this
        # camera, they leave the central square to the z-plane alone, so
        # the window measures one plane's cut.
        lo, hi = view.index.meta["world_bounds"]
        centre = np.asarray(view.center, dtype=float)
        view.slice_positions = np.array(
            [float(lo[0]), float(lo[1]), float(centre[2])])
        lo, hi = view.value_range()
        view.set_lut_levels([
            {"level": lo + 0.1 * (hi - lo), "color": (0, 0, 0, 0.0)},
            {"level": lo + 0.5 * (hi - lo), "color": (1, 1, 1, 1.0)},
        ])
        renderer.set_volume(view)
        centre = tuple(float(c) for c in view.center)
        empty = pack.pack_scene(scene.Scene(objects=[], center=centre,
                                            radius=view.radius))
        state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0,
                 -float(view.radius * 2.2), *centre,
                 0.1, float(view.radius * 20.0), 45.0]
        # Two section walls take the tilted x/y planes out of the picture
        # entirely (a tilted plane's face swings toward the camera); the
        # z-plane the test measures is untouched at x, y > 1.
        return renderer.render(
            empty, state, section=[(1.0, 0.0, 0.0, -1.0),
                                   (0.0, 1.0, 0.0, -1.0)])[..., :3] \
            .astype(float)
    finally:
        renderer.set_volume(None)
        view.close()


def test_the_oblique_reslice_aligns_with_the_slab(sheets_path):
    untilted = _slice_frame(sheets_path)                 # crosses the slab
    tilted = _slice_frame(sheets_path, yaw=np.deg2rad(45.0))  # lies in it

    def lit_in_face(img):
        # The z-slice's face owns the frame's central square. The flat cut
        # lights a thin bar; the cut that lies in the slab lights the face.
        h, w = img.shape[:2]
        window = img[h // 2 - 45: h // 2 + 45,
                     w // 2 - 45: w // 2 + 45, :].mean(axis=2)
        return int((window > 100).sum())

    flat_lit = lit_in_face(untilted)
    tilt_lit = lit_in_face(tilted)
    assert flat_lit > 40, flat_lit           # the bar is there
    assert tilt_lit > flat_lit * 3.0, (flat_lit, tilt_lit)


def test_roi_clip_takes_half_the_view_away(sheets_path):
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    renderer = WgpuMeshRenderer(320, 240)
    view = VolView.open(sheets_path)
    try:
        view.render_mode = "slices"
        lo, hi = view.value_range()
        view.set_lut_levels([
            {"level": lo + 0.1 * (hi - lo), "color": (0, 0, 0, 0.0)},
            {"level": lo + 0.5 * (hi - lo), "color": (1, 1, 1, 1.0)},
        ])
        renderer.set_volume(view)
        centre = tuple(float(c) for c in view.center)
        empty = pack.pack_scene(scene.Scene(objects=[], center=centre,
                                            radius=view.radius))
        state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0,
                 -float(view.radius * 2.2), *centre,
                 0.1, float(view.radius * 20.0), 45.0]

        class _Sections:
            """The frame's section planes, exactly as render_into sends."""

            def __init__(self):
                self.planes = []

        sections = _Sections()
        before = renderer.render(empty, state, section=sections.planes)
        # clip to the left half (x < centre) -- three walls would do, but
        # the box takes six (and six is the new budget)
        box_lo = np.zeros(3)
        box_hi = np.array([32.0, 64.0, 64.0])
        planes = []
        for axis in range(3):
            n = np.zeros(3)
            n[axis] = 1.0
            planes.append(tuple(n) + (-float(box_lo[axis]),))
            planes.append(tuple(-n) + (float(box_hi[axis]),))
        clipped = renderer.render(empty, state, section=planes)

        def lit_half(img):
            lit = img.mean(axis=2) > 40
            h, w = lit.shape
            return int(lit[:, : w // 2].sum()), int(lit[:, w // 2:].sum())

        left_before, right_before = lit_half(before)
        left_after, right_after = lit_half(clipped)
        assert left_after > 100                       # the kept half draws
        assert right_after < right_before * 0.1, (right_before, right_after)
    finally:
        renderer.set_volume(None)
        view.close()
