"""A contour level that the drawn, thinned map does not reach is refused.

A map above the voxel budget is contoured from every second (third, ...) voxel. A narrow peak can lie
between them: `isosurface m, 50` then reported a surface and drew nothing.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("emtk")

N = 260  # 17.6 million voxels, the budget is 16


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from chimol.hosts.native.app import ChimolApp

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path_factory.mktemp("settings")))
        try:
            app = ChimolApp(size=(320, 240), backend="offscreen")
        except RuntimeError as exc:  # no WebGPU adapter on this machine
            pytest.skip(str(exc))
        yield app
        app.close()


@pytest.fixture
def sharp(app):
    """The map with its peak at an odd index, which a stride of two skips; the errors, the messages."""
    from chimol.core.model.volume import VolumeGrid

    values = np.random.default_rng(1).normal(0.0, 1.0, (N, N, N)).astype(np.float32)
    values[101, 101, 101] = 100.0
    grid = VolumeGrid(values=values, origin=np.zeros(3), step=np.ones(3), name="sharp")
    assert grid.stride_for_limit() == 2 and grid.value_range()[1] == 100.0
    object_id = app.viewer.add_volume(grid, name="sharp")
    errors, messages = [], []
    app.cmd.set_error_callback(errors.append)
    app.cmd.set_message_callback(messages.append)
    yield object_id, grid, errors, messages
    app.cmd.do("delete all")


@pytest.mark.parametrize("line", ["isosurface m, sharp, 50", "isomesh m, sharp, 50", "volume_level sharp, 50"])
def test_a_level_between_the_voxels_is_refused(app, sharp, line):
    object_id, grid, errors, messages = sharp
    before = app.viewer.get_volume_levels(object_id)
    app.cmd.do(line)
    assert grid.isosurface(50.0) is None, "the level would be drawn, so there is nothing to refuse"
    low, high = grid.strided().value_range()
    assert len(errors) == 1 and "50" in errors[0], (errors, messages)
    assert f"{low:.4g}" in errors[0] and f"{high:.4g}" in errors[0], "the range that can be drawn is named"
    assert app.viewer.get_volume_levels(object_id) == before and not messages


def test_a_level_that_can_be_drawn_is_taken(app, sharp):
    object_id, grid, errors, _messages = sharp
    app.cmd.do("volume_level sharp, 3")
    assert not errors and [entry["level"] for entry in app.viewer.get_volume_levels(object_id)] == [3.0]
    assert grid.isosurface(3.0) is not None


def test_the_fog_takes_every_value_of_the_map(app, sharp):
    object_id, _grid, errors, _messages = sharp
    app.cmd.do("volume sharp")
    app.cmd.do("volume_level sharp, 50")
    assert not errors and app.viewer.get_volume_levels(object_id)[0]["level"] == 50.0


def test_the_coarse_preset_is_checked_with_its_own_budget(app):
    from chimol.core.model.volume import VolumeGrid

    values = np.zeros((170, 170, 170), dtype=np.float32)  # 4.9 million: thinned by "coarse" only
    values[::2, ::2, ::2] = 1.0
    values[81, 81, 81] = 100.0
    object_id = app.viewer.add_volume(VolumeGrid(values=values, origin=np.zeros(3), step=np.ones(3), name="mid"),
                                      name="mid")
    errors: list[str] = []
    app.cmd.set_error_callback(errors.append)
    app.cmd.do("isosurface m, mid, 50")
    assert not errors
    assert app.viewer.set_volume_quality("coarse", object_id=object_id)
    app.cmd.do("isosurface m, mid, 60")
    assert len(errors) == 1 and "60" in errors[0]
    app.cmd.do("delete all")
