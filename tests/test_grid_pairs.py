"""Neighbours are counted as the pairs would be, without the pairs being kept."""
from __future__ import annotations

import numpy as np
import pytest


@pytest.mark.parametrize("radius", [0.7, 2.0, 9.0, 60.0])
def test_counted_neighbours_are_the_pairs_counted(radius):
    from chimol.geometry.grid_pairs import neighbour_counts

    rng = np.random.default_rng(3)
    # uneven density, points on a lattice (distances of exactly the radius) and doubled points
    points = np.concatenate([rng.normal(size=(900, 3)) * 4.0, rng.uniform(-30, 30, (600, 3)),
                             np.stack(np.meshgrid(*[np.arange(7.0)] * 3), -1).reshape(-1, 3),
                             np.zeros((5, 3))])
    d2 = ((points[:, None] - points[None]) ** 2).sum(-1)
    assert np.array_equal(neighbour_counts(points, radius), (d2 < radius * radius).sum(1) - 1)


def test_counting_neighbours_of_few_points():
    from chimol.geometry.grid_pairs import neighbour_counts

    assert neighbour_counts(np.zeros((0, 3)), 1.0).tolist() == []
    assert neighbour_counts([[0, 0, 0]], 1.0).tolist() == [0]
    assert neighbour_counts([[0, 0, 0], [0, 0, 0.5]], 1.0).tolist() == [1, 1]
    assert neighbour_counts([[0, 0, 0], [0, 0, 0.5]], np.nan).tolist() == [0, 0]
