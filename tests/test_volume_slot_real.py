"""The volume slot on the **real** Viewer, and the PRD-122 regression.

The stub-based slot test (`test_volume_slot.py`) passed while the app
crashed, because the real `Viewer` declares `_volume = _StateField("volume")`
— a descriptor that forwards writes of that name into the *active object's*
state. `open_volume` wrote the VolView there; the scene builder then
contoured it as a map (`'VolView' object has no attribute 'default_level'`),
the density panel adopted it, and every following `stream` died the same
way. These tests run the real Viewer class so a descriptor clash can never
hide again.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chimol.core.viewer.viewer import Viewer
from chimol.core.model.volume import VolumeGrid
from chimol.render.vol import build_volume, VolView

DEMO_DIR = Path(__file__).parents[1] / "chimol" / "data" / "demos"


class _RecordingSink:
    """A renderer stand-in that records the slots and no-ops the rest."""

    def __init__(self):
        self.volumes = []
        self.containers = []

    def set_volumes(self, views):
        self.volumes.append(list(views))

    def set_container(self, view):
        self.containers.append(view)

    def look_at(self, target):
        pass

    def fit_to_radius(self, radius):
        pass

    def __getattr__(self, name):
        def _noop(*args, **kwargs):
            return None
        return _noop


@pytest.fixture()
def viewer():
    sink = _RecordingSink()
    viewer = Viewer(parent=None, renderer_factory=lambda *a, **k: sink)
    viewer._test_sink = sink
    return viewer


def test_open_volume_does_not_poison_an_object_state(viewer, tmp_path):
    """PRD-122: the VolView must never land in an object's `state.volume`.

    The `Viewer._volume` name is a `_StateField` descriptor (the map
    objects'); writing it forwarded the VolView into the active object, the
    scene builder contoured it as a map, and both the `volume` command and
    every later `stream` failed with
    `'VolView' object has no attribute 'default_level'`.
    """
    rng = np.random.default_rng(1)
    values = rng.normal(size=(64, 64, 64)).astype(np.float32)
    path = build_volume(VolumeGrid.from_array(values, name="t"), tmp_path / "t")
    viewer.open_volume(path)
    assert viewer.volume is not None
    # The volume object CARRIES the VolView in state.volume (by design);
    # what must not happen is the _StateField clash putting it on a
    # *different* object's state.
    vol_entries = [oid for oid, e in viewer.objects.items()
                   if e.state.volume is not None]
    assert len(vol_entries) == 1, (
        f"expected 1 volume entry, got {vol_entries}")


def test_volume_then_stream_the_user_sequence(viewer, tmp_path):
    """The exact order from the crash log: volume open, then `stream`."""
    rng = np.random.default_rng(2)
    values = rng.normal(size=(64, 64, 64)).astype(np.float32)
    volume_path = build_volume(
        VolumeGrid.from_array(values, name="t"), tmp_path / "t")
    viewer.open_volume(volume_path)

    from chimol.plugins.density.model import VolumeViewModel

    # The panel deliberately adopts the volume (its histogram and markers
    # drive the transfer function) -- what must not happen is a *crash*:
    # the old failure was `value_range` on a VolView.
    grid = VolumeViewModel(viewer)._grid()
    assert grid is viewer.volume
    low, high = grid.value_range()
    assert high > low
    counts, _ = grid.histogram(bins=64)
    assert counts.sum() > 0

    viewer.open_container(DEMO_DIR / "npc.smlm.pto")
    assert viewer.container is not None
    assert viewer.volume is not None          # both slots live side by side
    assert viewer._test_sink.volumes[-1] == [viewer.volume]
    assert viewer._test_sink.containers[-1] is viewer.container


def test_close_volume_clears_only_the_slot(viewer, tmp_path):
    rng = np.random.default_rng(3)
    values = rng.normal(size=(64, 64, 64)).astype(np.float32)
    path = build_volume(VolumeGrid.from_array(values, name="t"), tmp_path / "t")
    viewer.open_volume(path)
    viewer.close_volume()
    assert viewer.volume is None
    assert viewer._test_sink.volumes[-1] == []
    viewer.close_volume()                     # twice is quiet


def _open_tomo(viewer, tmp_path, seed):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(64, 64, 64)).astype(np.float32)
    path = build_volume(VolumeGrid.from_array(values, name="t"), tmp_path / "t")
    viewer.open_volume(path)
    return next(oid for oid, e in viewer.objects.items()
                if e.state.volume is viewer.volume)


def test_eye_toggle_reaches_the_volume_draw(viewer, tmp_path):
    """PRD-126 WP0: hiding a volume object must push ``set_volume(None)``.

    ``_sync_streaming_slots`` used to read ``state.volume_view`` — a field
    nothing ever assigned — so an eye toggle on a volume row never reached
    the draw and the volume stayed on screen while the list claimed
    otherwise.
    """
    oid = _open_tomo(viewer, tmp_path, 4)
    sink = viewer._test_sink
    n = len(sink.volumes)
    viewer.set_object_visible(oid, False)
    assert sink.volumes[n:] == [[]]
    viewer.set_object_visible(oid, True)
    assert sink.volumes[-1] and sink.volumes[-1][0] is viewer.volume


def test_volume_mode_drives_render_mode(viewer, tmp_path):
    """PRD-126 WP0: the mode buttons/commands reach ``VolView.render_mode``.

    ``_volview_for`` used to read the never-assigned ``state.volume_view``,
    so ``set_volume_mode``'s VolView branch (and the density menu's mode
    rows through it) were silent no-ops for `.tomo.pto` objects.
    """
    oid = _open_tomo(viewer, tmp_path, 5)
    assert viewer.set_volume_mode("solid", oid) is True
    assert viewer.volume.render_mode == "mip"
    assert viewer.get_volume_mode(oid) == "solid"
    assert viewer.set_volume_mode("surface", oid) is True
    assert viewer.volume.render_mode == "slices"
    assert viewer.get_volume_mode(oid) == "surface"
    # the levels read back from the VolView's transfer function, not []
    levels = viewer.get_volume_levels(oid)
    assert levels and "level" in levels[0]


def test_two_volumes_both_render(tmp_path):
    """PRD-126 WP3's acceptance: two `.tomo.pto` side by side, both visible.

    Pixel-level, per the house rule: two volumes placed apart in the world
    must each light their own side of the frame, and hiding one must take
    exactly its side away.
    """
    wgpu = pytest.importorskip("wgpu")
    try:
        from chimol.render.wgpu_backend import WgpuMeshRenderer

        renderer = WgpuMeshRenderer(320, 240)
    except Exception as exc:             # pragma: no cover - no adapter
        pytest.skip(f"no GPU adapter: {exc}")

    def blob(seed, origin):
        rng = np.random.default_rng(seed)
        values = rng.normal(size=(64, 64, 64)).astype(np.float32) * 0.05
        values[24:40, 24:40, 24:40] += 1.0
        return VolumeGrid.from_array(values, origin=origin,
                                     step=(1.0, 1.0, 1.0), name="v")

    left = build_volume(blob(11, (0.0, 0.0, 0.0)), tmp_path / "left")
    right = build_volume(blob(12, (200.0, 0.0, 0.0)), tmp_path / "right")
    views = [VolView.open(left), VolView.open(right)]
    try:
        for v in views:
            v.render_mode = "mip"
        renderer.set_volumes(views)
        from chimol.render import pack, scene

        centre = (132.0, 32.0, 32.0)
        radius = float(np.linalg.norm(np.array([168.0, 32, 32])))
        empty = pack.pack_scene(scene.Scene(objects=[], center=centre,
                                            radius=radius))
        state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -radius * 2.5,
                 *centre, 0.1, radius * 20.0, 45.0]
        img = renderer.render(empty, state)[..., :3].astype(int)
        lit = img.sum(axis=2) > 30
        h, w = lit.shape
        left_lit = lit[:, : w // 2].sum()
        right_lit = lit[:, w // 2:].sum()
        assert left_lit > 200 and right_lit > 200, (left_lit, right_lit)
        # hiding one side takes exactly that side away
        renderer.set_volumes([views[1]])
        img2 = renderer.render(empty, state)[..., :3].astype(int)
        lit2 = img2.sum(axis=2) > 30
        assert lit2[:, w // 2:].sum() > 200
        assert lit2[:, : w // 2].sum() < left_lit * 0.2
    finally:
        renderer.set_volumes([])
        for v in views:
            v.close()


def test_render_mode_and_slice_step(viewer, tmp_path):
    """PRD-126 WP1: the `1`/`2`/`3` keys and the `[`/`]` stepping.

    ``set_volume_render_mode`` is what the keys run; ``step_volume_slice``
    is what the wheel scrubs and `[`/`]` step. Both are no-ops (return
    ``False``) without a volume, so the keys stay free for other things.
    """
    from chimol.ui.input.keybindings import action_for_key

    assert action_for_key("[") == "slice_down"
    assert action_for_key("]") == "slice_up"
    assert action_for_key("1") == "volume_slices"
    assert action_for_key("2") == "volume_mip"
    assert action_for_key("3") == "volume_composite"

    # no volume open: the actions decline rather than consume
    assert viewer.set_volume_render_mode("mip") is False
    assert viewer.step_volume_slice(2, 1) is False

    _open_tomo(viewer, tmp_path, 6)
    view = viewer.volume
    view.render_mode = "slices"
    assert viewer.set_volume_render_mode("mip") is True
    assert view.render_mode == "mip"
    assert viewer.set_volume_render_mode("nonsense") is False

    start = np.asarray(view.slice_positions
                       if view.slice_positions is not None else view.center,
                       dtype=float).copy()
    voxel_z = float(np.asarray(view.index.step, dtype=float)[2])
    assert viewer.step_volume_slice(2, 3) is True
    moved = np.asarray(view.slice_positions, dtype=float)
    assert moved[2] == pytest.approx(start[2] + 3 * voxel_z, abs=1e-3)
    # clamped at the volume's own bounds
    for _ in range(500):
        viewer.step_volume_slice(2, 5)
    lo, hi = view.index.meta["world_bounds"]
    assert float(view.slice_positions[2]) <= float(hi[2]) + 1e-6
