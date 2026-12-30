"""Jobs of more items than one axis of a dispatch takes (65535 workgroups of 64)."""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render import compute


def test_workgroups_cover_every_item():
    for count in (0, 1, 64, 65, 65535 * 64, 65535 * 64 + 1, 19_282_560):
        x, y = compute.workgroups(count)
        assert 1 <= x <= 65535 and 1 <= y <= 65535
        assert x * y * compute.WORKGROUP >= count


def test_a_density_grid_past_the_limit_is_made_on_the_graphics_card(caplog):
    if not compute.available():
        pytest.skip("no graphics card")
    compute._SAID.discard(("density_grid.wgsl", False))
    shape = (170, 160, 160)
    assert np.prod(shape) > 65535 * 64
    points = np.array([[1.0, 1.0, 1.0], [168.0, 158.0, 157.0]])  # the last planes are in the second row
    grid = compute.density_grid(points, np.array([1.5, 1.5]), shape, np.zeros(3), 1.0)
    assert grid is not None and grid.shape == shape
    assert "processor" not in caplog.text
    assert grid[1, 1, 1] == pytest.approx(1.0, abs=1e-5)
    assert grid[168, 158, 157] == pytest.approx(1.0, abs=1e-5)
    assert np.count_nonzero(grid > 1e-3) < 1000
