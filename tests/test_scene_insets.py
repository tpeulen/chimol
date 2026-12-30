"""scene_insets: a host's panels at the sides, the molecule framed and picked between them."""
from __future__ import annotations

import numpy as np

from chimol.viewport.headless import SceneSink


def _sink(insets=None):
    sink = SceneSink()
    sink.resize_viewport(1500, 900)
    if insets is not None:
        sink.scene_insets = insets
    return sink


def test_no_insets_changes_nothing():
    a, b = _sink(), _sink((0, 0))
    assert a.scene_width() == b.scene_width() and a.scene_origin_x() == 0
    assert a._scene_viewport() == b._scene_viewport()


def test_insets_narrow_and_shift_the_scene_column():
    s = _sink((380, 540))
    assert s.scene_origin_x() == 380
    assert s.scene_width() == s.width() - 920
    x0, _, w, _ = s._scene_viewport()
    ratio = s._ratio()
    assert x0 == 380 * ratio and w == s.scene_width() * ratio
    assert s.scene_rect()[0] == 380


def test_picking_round_trips_inside_the_column():
    s = _sink((380, 540))
    point = np.array([[1.0, -2.0, 0.5]])
    x, y, visible = s.project_to_screen(point)
    assert visible[0] and 380 <= x[0] <= 380 + s.scene_width()
    origin, direction = s.unproject_to_ray(float(x[0]), float(y[0]))
    # the ray through the projected pixel passes through the point
    v = point[0] - origin
    distance = np.linalg.norm(v - np.dot(v, direction) * direction)
    assert distance < 1e-3


def test_the_column_centre_is_the_view_centre():
    s = _sink((380, 540))
    x, _, _ = s.project_to_screen(np.array([s._target]))
    assert abs(x[0] - (380 + s.scene_width() / 2)) < 1.0
