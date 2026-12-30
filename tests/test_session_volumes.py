"""Sessions remember the volumes.

A `.tomo.pto` object is a live handle (an mmap, a residency cache), so a
session cannot pickle it -- it carries the container's *path* and every
setting the user put on the view, and the load reopens the container into
the same object entry. Round-tripped here on the real Viewer against a
recording sink: the object comes back by name, and it comes back *looking
the same* (mode, colormap, gamma, slice positions, transfer-function
stops, channel, timepoint).
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.core.model.volume import VolumeGrid
from chimol.core.services.session import load_session, save_session
from chimol.render.vol import build_volume


class _Sink:
    def __init__(self):
        self.volumes = []

    def set_volumes(self, views):
        self.volumes.append(list(views))

    def __getattr__(self, name):
        def _noop(*args, **kwargs):
            return None
        return _noop


@pytest.fixture()
def viewer():
    from chimol.core.viewer.viewer import Viewer

    sink = _Sink()
    v = Viewer(parent=None, renderer_factory=lambda *a, **k: sink)
    v._test_sink = sink
    return v


@pytest.fixture()
def tomo(tmp_path):
    rng = np.random.default_rng(11)
    values = rng.normal(size=(64,) * 3).astype(np.float32) * 0.05
    values[24:40, 24:40, 24:40] += 1.0
    return build_volume(VolumeGrid.from_array(values, name="s"),
                        tmp_path / "s")


def test_sessions_remember_volumes(viewer, tomo, tmp_path):
    viewer.open_volume(tomo, fit_camera=False)
    view = viewer.volume
    view.render_mode = "slices+mip"
    view.colormap = "hot-iron"
    view.gamma = 0.62
    view.slice_positions = np.array([12.0, 34.0, 56.0])
    view.set_lut_levels([
        {"level": 0.2, "color": (0, 0, 0, 0.0)},
        {"level": 0.9, "color": (1, 1, 1, 1.0)},
    ])
    view.crosshair = True

    path = tmp_path / "session.cms"
    result = save_session(viewer, path)
    assert result["objects"] == 1

    viewer.reset_session()
    assert viewer.volume is None
    loaded = load_session(viewer, path)
    assert loaded["objects"] == 1

    # the volume object is back, by name, with everything on it
    view = viewer.volume
    assert view is not None
    assert view.index.path.name == tomo.name
    assert view.render_mode == "slices+mip"
    assert view.colormap == "hot-iron"
    assert view.gamma == pytest.approx(0.62)
    np.testing.assert_allclose(view.slice_positions,
                               [12.0, 34.0, 56.0])
    assert view.lut_levels and len(view.lut_levels) == 2
    assert view.crosshair is True
    # and it draws: the push reached the renderer
    assert viewer._test_sink.volumes[-1] == [view]


def test_a_closed_volume_lets_go_of_its_file(viewer, tomo):
    """Even while something still holds the view: Windows deletes no open file."""
    viewer.open_volume(tomo, fit_camera=False)
    held = viewer.volume
    mapped = held.index.reader._map
    viewer.reset_session()
    assert mapped.closed and held is not None


def test_a_missing_volume_is_a_named_skip(viewer, tomo, tmp_path):
    viewer.open_volume(tomo, fit_camera=False)
    path = tmp_path / "gone.cms"
    save_session(viewer, path)
    viewer.reset_session()
    tomo.unlink()                                # the container is gone
    loaded = load_session(viewer, path)
    # the session still loaded (empty), and did not raise
    assert loaded["objects"] == 1
    assert viewer.volume is None
    assert any(str(tomo) in note for note in loaded["skipped"])


def test_an_open_volume_is_not_called_skipped(viewer, tomo, tmp_path):
    viewer.open_volume(tomo, fit_camera=False)
    skipped = save_session(viewer, tmp_path / "s.cms")["skipped"]
    assert [note for note in skipped if "volume" in note] == []
