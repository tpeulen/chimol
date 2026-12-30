"""``origin`` moves the pivot beside the middle of the window; framing puts the middle back.

PyMOL's ``center``, ``zoom`` and ``reset`` set slots 9 and 10 of the view to zero. Without a
window: only the camera's own numbers.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.core.camera.state import CameraState


class Camera(CameraState):
    def __init__(self):
        self.init_camera_state()

    def update(self):
        """No frame to ask for."""


@pytest.fixture
def camera():
    camera = Camera()
    camera.look_at([1.0, 2.0, 3.0])
    camera.set_origin([11.0, -4.0, 3.0])
    assert np.allclose(camera.get_view_state()[9:11], [10.0, -6.0])
    return camera


def test_aiming_at_a_point_puts_it_in_the_middle(camera):
    camera.look_at([5.0, 5.0, 5.0])
    assert np.allclose(camera.get_view_state()[9:11], 0.0)
    assert np.allclose(camera.get_view_state()[12:15], 5.0)


def test_a_reset_view_has_no_offset(camera):
    camera.reset_view(30.0, 20.0, 45.0)
    assert np.allclose(camera.get_view_state()[9:11], 0.0)


def test_a_moved_pivot_alone_does_not_move_the_picture(camera):
    state = camera.get_view_state()
    rotation, shift = np.reshape(state[:9], (3, 3)), np.array([*state[9:11], 0.0])
    point = np.array([1.0, 2.0, 3.0])
    assert np.allclose((rotation @ (point - state[12:15]) + shift)[:2], 0.0)
