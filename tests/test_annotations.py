"""Annotations: unproject, the gesture hook, landmarks, .mod, crosshair.

PRD-126 WP6's pieces, each gated at the layer it lives in: the camera's
unproject is proved against its own projection (a landmark placed where the
user clicked is only as good as that inverse), the viewer's ``world_point_at``
picks the right orthoplane, the annotations payload builds real scene
geometry, the landmark wizard turns a gesture into an annotation against a
real volume, an IMOD ``.mod`` lands in the tomogram's own coordinates, and
the shader crosshair shows up as pixels.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from chimol.core.model.volume import VolumeGrid
from chimol.render.vol import build_volume, VolView

wgpu = pytest.importorskip("wgpu")

sys.path.insert(0, str(Path(__file__).parent))          # for the imod writers
from test_imod_model import (  # noqa: E402
    _chunks_contour,
    _chunks_model,
    _chunks_object,
    _write,
)


# --------------------------------------------------------------------------- #
# The camera's inverse
# --------------------------------------------------------------------------- #
@pytest.fixture()
def camera():
    from chimol.core.camera.state import CameraState

    cam = CameraState()
    cam.init_camera_state((320, 240))
    cam.reset_view(150.0, 15.0, -30.0)
    return cam


def test_unproject_inverts_projection(camera):
    rng = np.random.default_rng(4)
    points = rng.uniform(-20.0, 20.0, size=(24, 3))
    x, y, visible = camera.project_to_screen(points)
    hits = 0
    for point, px, py, ok in zip(points, x, y, visible):
        if not ok:
            continue
        ray = camera.unproject_to_screen_ray(px, py) \
            if hasattr(camera, "unproject_to_screen_ray") \
            else camera.unproject_to_ray(px, py)
        assert ray is not None
        origin, direction = ray
        # the point lies ON the ray: its offset from the origin is parallel
        # to the direction
        offset = point - origin
        along = float(offset @ direction)
        assert along > 0.0                     # in front of the eye
        miss = np.linalg.norm(offset - along * direction)
        assert miss < 1e-6, (point, px, py, miss)
        hits += 1
    assert hits >= 12                          # enough of them were in front


def test_ray_axis_plane_math():
    from chimol.core.camera.state import CameraState

    origin = np.array([0.0, 0.0, 10.0])
    hit = CameraState.ray_axis_plane(origin, np.array([0.0, 0.0, -1.0]), 2, 4.0)
    assert hit is not None and hit[2] == pytest.approx(4.0)
    assert hit[0] == pytest.approx(0.0)
    # parallel -> None; behind the eye -> None
    assert CameraState.ray_axis_plane(origin, np.array([1.0, 0.0, 0.0]),
                                      2, 4.0) is None
    assert CameraState.ray_axis_plane(origin, np.array([0.0, 0.0, 1.0]),
                                      2, 4.0) is None


# --------------------------------------------------------------------------- #
# The viewer seam and the annotations payload
# --------------------------------------------------------------------------- #
class _Surface:
    """A pick surface whose ray hits the z plane at ``at`` (mutable in tests).

    Also the renderer of record: it answers the volume-slot pushes, so the
    viewer's `_pick_surface()` and the push tests share one stub.
    """

    def __init__(self, at=(16.0, 16.0, 32.0)):
        self.at = np.asarray(at, dtype=float)
        self.volumes = []

    def set_volumes(self, views):
        self.volumes.append(list(views))

    def project_to_screen(self, points):
        return np.zeros(len(points)), np.zeros(len(points)), np.zeros(
            len(points), dtype=bool)

    def unproject_to_ray(self, x, y):
        return (np.array([self.at[0], self.at[1], 200.0]),
                np.array([0.0, 0.0, -1.0]))


@pytest.fixture()
def viewer(tmp_path):
    from chimol.core.viewer.viewer import Viewer

    sink = _Surface()
    v = Viewer(parent=None, renderer_factory=lambda *a, **k: sink)
    v._test_sink = sink
    values = np.random.default_rng(8).normal(size=(64, 64, 64)) \
        .astype(np.float32) * 0.05
    values[24:40, 24:40, 24:40] += 1.0
    v.open_volume(build_volume(
        VolumeGrid.from_array(values, origin=(0.0, 0.0, 0.0),
                              step=(1.0, 1.0, 1.0), name="v"),
        tmp_path / "v"), fit_camera=False)
    return v


def test_world_point_at_hits_the_z_plane(viewer):
    point, axis = viewer.world_point_at(160.0, 120.0)
    assert axis == 2
    assert point is not None
    assert point[0] == pytest.approx(16.0, abs=1e-6)
    assert point[1] == pytest.approx(16.0, abs=1e-6)
    assert point[2] == pytest.approx(32.0, abs=1e-6)   # the centre plane
    # an explicit axis that the ray never crosses: no answer
    point, axis = viewer.world_point_at(160.0, 120.0, axis=0)
    assert point is None and axis is None


def test_voxel_readout_under_the_pointer(viewer):
    # the stub ray lands on (16, 16, 32): the value is whatever the volume
    # holds there (noise, finite) -- and the blob's centre reads bright.
    text = viewer.voxel_readout(160.0, 120.0)
    assert text is not None and "=" in text
    value = viewer.voxel_at(np.array([32.0, 32.0, 32.0]))
    assert value is not None and value > 0.5
    assert viewer.voxel_at(np.array([500.0, 0.0, 0.0])) is None


def _annotations_entry(viewer):
    return next(e for e in viewer.objects.values()
                if getattr(e, "name", "") == "annotations"
                and getattr(e.state, "coords", None) is None)


def test_annotations_build_scene_geometry(viewer):
    viewer.add_annotation("point", [(32.0, 32.0, 32.0)], radii=1.5)
    viewer.add_annotation("line", [(10.0, 10.0, 32.0), (10.0, 54.0, 32.0),
                                   (54.0, 54.0, 32.0)])
    scene = viewer.get_current_scene()
    kinds = {}
    for obj in (scene.objects if scene else []):
        if ":annotation_" in obj.id:
            kinds.setdefault(obj.geometry.kind, 0)
            kinds[obj.geometry.kind] += 1
    assert kinds.get("points") == 1
    assert kinds.get("line") == 1
    # the line became two segments (a polyline of three points)
    line = next(obj.geometry for obj in scene.objects
                if obj.geometry.kind == "line" and ":annotation_" in obj.id)
    assert len(line.indices) == 4
    assert viewer.clear_annotations() == 2
    assert viewer.clear_annotations() == 0


def test_landmark_wizard_places_on_gesture(viewer):
    from chimol.plugins.annotations import LandmarkWizard

    class _Cmd:
        def __init__(self):
            self.errors, self.messages = [], []

        def _emit_error(self, text):
            self.errors.append(text)

        def _emit_message(self, text):
            self.messages.append(text)

    wizard = LandmarkWizard()
    wizard.start(_Cmd(), viewer)
    from emtk.events import LEFT_BUTTON, NO_MODIFIER

    assert wizard.on_gesture("press", 160.0, 120.0, LEFT_BUTTON,
                             NO_MODIFIER) is True
    assert wizard.on_gesture("move", 170.0, 130.0, LEFT_BUTTON,
                             NO_MODIFIER) is True
    entry = _annotations_entry(viewer)
    assert entry is not None and len(entry.state.annotations) == 1
    placed = np.asarray(entry.state.annotations[0]["positions"])
    assert placed[0, 0] == pytest.approx(16.0, abs=1e-6)
    assert placed[0, 2] == pytest.approx(32.0, abs=1e-6)


def test_mod_loads_against_the_volume(viewer, tmp_path):
    from chimol.plugins.annotations import load_imod_annotations

    points = np.array([[16.0, 16.0, 10.0], [32.0, 20.0, 10.0],
                       [40.0, 30.0, 10.0]], dtype=np.float32)
    blob = (_chunks_model(pixsize=1.0, units=0)          # pixel units
            + _chunks_object(b"membrane", 0, (0.2, 0.8, 0.4))
            + _chunks_contour(points))
    path = tmp_path / "m.mod"
    _write(path, blob)

    message = load_imod_annotations(path, viewer)
    assert "1 annotation" in message
    entry = _annotations_entry(viewer)
    record = entry.state.annotations[-1]
    world = np.asarray(record["positions"])
    # pixel coordinates placed on the volume's own grid: origin + p * step
    assert world[0] == pytest.approx(points[0], abs=1e-5)
    assert world[1] == pytest.approx(points[1], abs=1e-5)
    # it is a line record through the scene's line pipeline
    scene = viewer.get_current_scene()
    assert any(obj.geometry.kind == "line" and ":annotation_" in obj.id
               for obj in scene.objects)


# --------------------------------------------------------------------------- #
# The ROI wizard and the crop
# --------------------------------------------------------------------------- #
def test_roi_wizard_records_the_box(viewer):
    from chimol.plugins.annotations import roi as roi_mod

    class _Cmd:
        def __init__(self):
            self.errors, self.messages = [], []

        def _emit_error(self, text):
            self.errors.append(text)

        def _emit_message(self, text):
            self.messages.append(text)

    wizard = roi_mod.RoiWizard()
    wizard.start(_Cmd(), viewer)
    from emtk.events import LEFT_BUTTON, NO_MODIFIER

    viewer.renderer.at = (16.0, 16.0, 32.0)     # the press anchors here
    assert wizard.on_gesture("press", 100.0, 100.0, LEFT_BUTTON,
                             NO_MODIFIER) is True
    viewer.renderer.at = (48.0, 32.0, 32.0)     # the drag ends here
    assert wizard.on_gesture("move", 140.0, 110.0, LEFT_BUTTON,
                             NO_MODIFIER) is True
    assert wizard.on_gesture("release", 140.0, 110.0, LEFT_BUTTON,
                             NO_MODIFIER) is True
    box = roi_mod.last_box()
    assert box is not None
    lo, hi = np.minimum(box[0], box[1]), np.maximum(box[0], box[1])
    assert lo[0] == pytest.approx(16.0) and hi[0] == pytest.approx(48.0)
    assert lo[2] == pytest.approx(32.0) and hi[2] == pytest.approx(32.0)
    # the live rectangle was drawn while dragging
    entry = next(e for e in viewer.objects.values()
                 if getattr(e, "name", "") == "roi")
    assert entry.state.annotations


def test_crop_writes_a_volume_of_its_own(viewer, tmp_path):
    from chimol.plugins.annotations.roi import crop_volume

    n_before = len(viewer._test_sink.volumes[-1])
    path = crop_volume(viewer, ((20.0, 20.0, 20.0), (44.0, 44.0, 44.0)),
                       tmp_path / "crop1")
    assert path.name.endswith(".tomo.pto")
    # a second volume object opened beside the first
    views = viewer._test_sink.volumes[-1]
    assert len(views) == n_before + 1
    cropped = viewer.volume                      # the most recent is the crop
    lo, hi = cropped.index.meta["world_bounds"]
    assert lo[0] == pytest.approx(20.0, abs=1.0)
    assert hi[0] == pytest.approx(44.0, abs=1.0)
    # the blob (24..40) survived into the crop: its centre reads bright
    value = cropped.sample_at(np.array([[32.0, 32.0, 32.0]]))[0]
    assert value > 0.5
    viewer.close_volume(cropped)


# --------------------------------------------------------------------------- #
# The isosurface (WP9)
# --------------------------------------------------------------------------- #
def test_isosurface_marches_the_volume(viewer, tmp_path):
    """WP9: the volume's own data marches into a world-space mesh."""
    from chimol.geometry.marching_cubes import marching_cubes  # noqa: PLC0415

    view = viewer.volume
    low, high = view.sample_stats()[:2]
    data = view.read_level_box(0, [(0, 64)] * 3)
    verts, faces, _n = marching_cubes(data, (low + high) / 2.0,
                                      spacing=(1.0, 1.0, 1.0))
    assert len(verts) > 20 and len(faces) > 20
    # as the command builds it: an annotation mesh in world space
    viewer.add_annotation("mesh", verts, indices=faces,
                          color=(0.5, 0.7, 1.0, 0.9), name="iso")
    scene = viewer.get_current_scene()
    assert any(obj.geometry.kind == "mesh" and ":annotation_" in obj.id
               for obj in scene.objects)
    assert viewer.clear_annotations() >= 1


# --------------------------------------------------------------------------- #
# The crosshair, as pixels
# --------------------------------------------------------------------------- #
def _crosshair_image(tmp_path, on, seed=6):
    from chimol.render.wgpu_backend import WgpuMeshRenderer
    from chimol.render import pack, scene as scene_mod

    rng = np.random.default_rng(seed)
    values = rng.normal(size=(96, 96, 96)).astype(np.float32) * 0.05
    values[30:66, 30:66, 30:66] += 0.8
    path = build_volume(VolumeGrid.from_array(values, name="c"),
                        tmp_path / f"c{int(on)}")
    renderer = WgpuMeshRenderer(320, 240)
    view = VolView.open(path)
    try:
        view.render_mode = "slices"
        view.crosshair = bool(on)
        renderer.set_volume(view)
        centre = tuple(float(c) for c in view.center)
        empty = pack.pack_scene(scene_mod.Scene(
            objects=[], center=centre, radius=view.radius))
        state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0,
                 -float(view.radius * 2.2), *centre,
                 0.1, float(view.radius * 20.0), 45.0]
        return renderer.render(empty, state)
    finally:
        renderer.set_volume(None)
        view.close()


def test_crosshair_draws_yellow_lines(tmp_path):
    off = _crosshair_image(tmp_path, False)
    on = _crosshair_image(tmp_path, True)

    def yellow(img):
        r, g, b = (img[..., i].astype(int) for i in range(3))
        return int(((r > 200) & (g > 170) & (b < 140)).sum())

    base, marked = yellow(off), yellow(on)
    assert marked - base > 60, (base, marked)
    # and the lines run through the centre: a column and a row of them
    img = on
    r, g, b = (img[..., i].astype(int) for i in range(3))
    mask = (r > 200) & (g > 170) & (b < 140)

    def _longest_run(flags):
        best = run = 0
        for flag in flags:
            run = run + 1 if flag else 0
            best = max(best, run)
        return best

    columns = mask.any(axis=0)          # a vertical line covers a run of cols
    rows = mask.any(axis=1)             # a horizontal line covers a run of rows
    assert _longest_run(columns) >= 3, int(columns.sum())
    assert _longest_run(rows) >= 3, int(rows.sum())
