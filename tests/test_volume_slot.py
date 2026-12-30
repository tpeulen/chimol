"""The volume slots and format routing: `.tomo.pto` and `.smlm.pto` open.

The viewer-side wiring (open/push/close, camera framing) and the registry's
suffix routing, with a recording renderer stub -- the pixel behaviour is
covered by the render tests, and the command layer is a thin dispatch on
exactly the kind asserted here.

PRD-126 WP3: the slots are a *list* now (volumes open side by side); the
push carries every visible view and an eye toggle re-pushes without the
others.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.core.model.volume import VolumeGrid
from chimol.core.viewer._surface import Base
from chimol.core.viewer.container import ContainerMixin
from chimol.io.registry import FORMATS
from chimol.render.vol import build_volume


class _RecordingRenderer:
    """Accepts volumes and remembers what it was handed."""

    def __init__(self):
        self.volumes = []
        self.containers = []
        self.looked_at = None
        self.fitted = None

    def set_volumes(self, views):
        self.volumes.append(list(views))

    def set_container(self, view):
        self.containers.append(view)

    def look_at(self, target):
        self.looked_at = np.asarray(target)

    def fit_to_radius(self, radius):
        self.fitted = float(radius)


class _Viewer(ContainerMixin, Base):
    """The real container mixin over a recording renderer; nothing else."""

    def __init__(self):
        self.renderer = _RecordingRenderer()
        self._container = None
        self._volume_views = []
        self.objects = {}        # real entries land here via open_volume

    def update_view(self, *args, **kwargs) -> None:
        pass

    def set_object_visible(self, object_id, visible):
        """The real seam's shape: toggle, then re-push the streaming slots."""
        entry = self.objects.get(object_id)
        if entry is None:
            return
        entry.visible = bool(visible)
        self._sync_streaming_slots()

    def _ensure_active_entry(self):
        """Minimal stand-in: create-and-return a bare entry for the slot."""
        class _Entry:
            def __init__(self):
                from chimol.core.model.object_state import _MolViewObjectState
                self.state = _MolViewObjectState()
                self.placeholder = True
                self.name = "Object 1"
                self.visible = True
        entry = _Entry()
        self.objects["obj1"] = entry
        return entry

    def create_object(self, name=None, **kwargs):
        class _E:
            def __init__(self, name):
                from chimol.core.model.object_state import _MolViewObjectState
                self.state = _MolViewObjectState()
                self.placeholder = False
                self.name = name or "Object"
                self.visible = True
        entry = _E(name)
        self.objects[len(self.objects)] = entry
        return entry


@pytest.fixture()
def tomo_path(tmp_path):
    rng = np.random.default_rng(2)
    values = rng.normal(size=(70, 70, 70)).astype(np.float32)
    return build_volume(VolumeGrid.from_array(values, name="t"), tmp_path / "t")


@pytest.fixture()
def tomo_path2(tmp_path):
    rng = np.random.default_rng(3)
    values = rng.normal(size=(64, 64, 64)).astype(np.float32)
    return build_volume(VolumeGrid.from_array(values, name="u"), tmp_path / "u")


def test_registry_routes_the_new_suffixes():
    assert FORMATS.match("demo.smlm.pto").kind == "container"
    assert FORMATS.match("demo.tomo.pto").kind == "volume"
    assert FORMATS.match("demo.chm.pto").kind == "container"
    assert FORMATS.match("demo.mrc").kind == "map"


def test_open_volume_pushes_and_frames(tomo_path):
    viewer = _Viewer()
    name = viewer.open_volume(tomo_path)
    assert name == "t.tomo.pto"
    assert viewer.volume is not None
    # the push carries the list -- one volume in it
    assert viewer.renderer.volumes == [[viewer.volume]]
    # the camera was framed on the volume's own extent
    assert viewer.renderer.looked_at is not None
    assert viewer.renderer.fitted > 0


def test_a_second_volume_opens_beside_the_first(tomo_path, tomo_path2):
    """PRD-126 WP3: opening keeps the previous volume (Vaa3D side by side)."""
    viewer = _Viewer()
    viewer.open_volume(tomo_path)
    first = viewer.volume
    viewer.open_volume(tomo_path2, fit_camera=False)
    second = viewer.volume
    assert second is not first
    assert viewer.volume is second              # the most recent is *the* volume
    # the last push carries both, in open order
    assert viewer.renderer.volumes[-1] == [first, second]


def test_eye_toggle_repushes_without_the_hidden(tomo_path, tomo_path2):
    """Each volume's eye reaches the draw on its own."""
    viewer = _Viewer()
    viewer.open_volume(tomo_path)
    viewer.open_volume(tomo_path2, fit_camera=False)
    first = viewer.renderer.volumes[-1][0]
    oid = next(oid for oid, e in viewer.objects.items()
               if e.state.volume is first)
    viewer.set_object_visible(oid, False)
    assert viewer.renderer.volumes[-1] == [viewer.volume]   # only the visible
    viewer.set_object_visible(oid, True)
    assert len(viewer.renderer.volumes[-1]) == 2


def test_close_volume_closes_them_all(tomo_path, tomo_path2):
    viewer = _Viewer()
    viewer.open_volume(tomo_path)
    viewer.open_volume(tomo_path2, fit_camera=False)
    viewer.close_volume()
    assert viewer.volume is None
    assert viewer.renderer.volumes[-1] == []
    viewer.close_volume()                     # twice is quiet


def test_closing_one_named_view_keeps_the_rest(tomo_path, tomo_path2):
    viewer = _Viewer()
    viewer.open_volume(tomo_path)
    viewer.open_volume(tomo_path2, fit_camera=False)
    first = viewer.renderer.volumes[-1][0]
    viewer.close_volume(first)
    assert viewer.volume is not first and viewer.volume is not None
    assert len(viewer.renderer.volumes[-1]) == 1
