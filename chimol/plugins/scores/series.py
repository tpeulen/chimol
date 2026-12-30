"""Per-frame series: the ones a file records, and the ones a trajectory implies.

Chimera's RMF Viewer plots *features* -- the restraint scores an integrative
model writes into the file. chimol reads those (the RMF ``stat`` keys, see
:mod:`chimol.io.rmf`) and plots them the same way, but most trajectories carry
none at all: the shipped biofilm simulation, for one, records radii and colours
per frame and not a single score. A graph that is empty for the file everybody
opens first teaches the wrong lesson about the panel.

So the panel also offers what the *motion itself* says, computed from the
frames that are already in memory and marked with a leading dot so nobody
mistakes a derived quantity for one the file recorded:

* ``· Rg`` -- radius of gyration, the usual one-number summary of how spread
  out a structure is. A folding trajectory falls, a growing colony rises;
* ``· RMSD to frame 1`` -- how far every particle has moved from where it
  started, in the file's own frame of reference (no superposition: for a
  simulation on a substratum, aligning the frames would hide the growth);
* ``· thickness`` -- the extent along the longest axis of the first frame,
  which is what "the film thickens" looks like as a number;
* ``· particles`` -- how many beads are actually there, when the file stores a
  radius per frame. The biofilm's cells appear over time (a bead with no radius
  has not divided off yet), and this is that story in one line.

Everything here is vectorised over the whole trajectory: the panel asks once
per object and caches, so a sixty-frame colony of 2600 cells costs one pass.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["COMPUTED_MARK", "computed_series", "file_series", "series_of"]

#: What marks a series this module worked out rather than read. One character,
#: because it prefixes every row of the list.
COMPUTED_MARK = "· "      # "· "


def file_series(state: Any) -> dict[str, np.ndarray]:
    """The per-frame series the file itself recorded, cleaned of empty ones."""
    series = getattr(state, "rmf_frame_series", None)
    if not isinstance(series, dict):
        return {}
    out: dict[str, np.ndarray] = {}
    for name, values in series.items():
        array = np.asarray(values, dtype=float).ravel()
        if array.size and np.isfinite(array).any():
            out[str(name)] = array
    return out


def computed_series(state: Any) -> dict[str, np.ndarray]:
    """What the trajectory implies: ``Rg``, ``RMSD``, ``thickness``, ``particles``.

    Parameters
    ----------
    state : ObjectState
        The active object's state. Anything without usable ``frames`` returns
        an empty mapping -- a single-frame structure has no series.

    Returns
    -------
    dict
        ``name -> values`` with one value per frame, every name carrying
        :data:`COMPUTED_MARK`.
    """
    frames = getattr(state, "frames", None)
    if frames is None:
        return {}
    try:
        coordinates = np.asarray(frames, dtype=np.float32)
    except Exception:  # noqa: BLE001 - a strange frame store is not a series
        return {}
    if coordinates.ndim != 3 or coordinates.shape[0] < 2 or coordinates.shape[1] == 0:
        return {}

    live = _live_mask(state, coordinates.shape)
    out: dict[str, np.ndarray] = {}
    out[COMPUTED_MARK + "Rg"] = _radius_of_gyration(coordinates, live)
    out[COMPUTED_MARK + "RMSD to frame 1"] = _rmsd_to_first(coordinates, live)
    thickness = _thickness(coordinates, live)
    if thickness is not None:
        out[COMPUTED_MARK + "thickness"] = thickness
    if live is not None:
        out[COMPUTED_MARK + "particles"] = live.sum(axis=1).astype(float)
    return {name: values for name, values in out.items()
            if values is not None and np.isfinite(values).any()}


def series_of(state: Any) -> dict[str, np.ndarray]:
    """Everything worth plotting for one object: recorded first, computed after."""
    series = file_series(state)
    for name, values in computed_series(state).items():
        series.setdefault(name, values)
    return series


# -- the arithmetic ---------------------------------------------------------- #


def _live_mask(state: Any, shape: tuple[int, int, int]) -> np.ndarray | None:
    """Which particles exist in each frame, from per-frame radii, or ``None``.

    A file that stores a radius per frame (RMF does) can say "this bead is not
    there yet" with a zero, and the biofilm demo does exactly that. Without
    such radii every particle counts in every frame, which is the ordinary
    case for a molecular trajectory.
    """
    radii = getattr(state, "frame_radii", None)
    if radii is None:
        return None
    try:
        array = np.asarray(radii, dtype=np.float32)
    except Exception:  # noqa: BLE001
        return None
    if array.shape[:2] != shape[:2]:
        return None
    return array > 1e-6


def _weighted_mean(coordinates: np.ndarray, live: np.ndarray | None) -> np.ndarray:
    counts = (live.sum(axis=1) if live is not None else
              np.full(coordinates.shape[0], coordinates.shape[1]))
    counts = np.maximum(counts, 1).astype(np.float32)
    if live is None:
        return coordinates.mean(axis=1)
    return (coordinates * live[:, :, None]).sum(axis=1) / counts[:, None]


def _radius_of_gyration(coordinates: np.ndarray, live: np.ndarray | None) -> np.ndarray:
    centre = _weighted_mean(coordinates, live)
    delta = coordinates - centre[:, None, :]
    squared = (delta * delta).sum(axis=2)
    if live is not None:
        counts = np.maximum(live.sum(axis=1), 1).astype(np.float32)
        return np.sqrt((squared * live).sum(axis=1) / counts)
    return np.sqrt(squared.mean(axis=1))


def _rmsd_to_first(coordinates: np.ndarray, live: np.ndarray | None) -> np.ndarray:
    delta = coordinates - coordinates[0][None, :, :]
    squared = (delta * delta).sum(axis=2)
    if live is not None:
        both = live & live[0][None, :]
        counts = np.maximum(both.sum(axis=1), 1).astype(np.float32)
        return np.sqrt((squared * both).sum(axis=1) / counts)
    return np.sqrt(squared.mean(axis=1))


def _thickness(coordinates: np.ndarray, live: np.ndarray | None) -> np.ndarray | None:
    """Extent along whichever axis the *last* frame is longest in.

    The axis is chosen once, from the finished state, so the series measures
    one thing across the trajectory rather than swapping axes mid-way.
    """
    last = coordinates[-1]
    if live is not None:
        keep = live[-1]
        if not keep.any():
            return None
        last = last[keep]
    spans = last.max(axis=0) - last.min(axis=0)
    axis = int(np.argmax(spans))
    values = np.empty(coordinates.shape[0], dtype=float)
    for index in range(coordinates.shape[0]):
        column = coordinates[index, :, axis]
        if live is not None:
            keep = live[index]
            column = column[keep]
        values[index] = float(column.max() - column.min()) if column.size else np.nan
    return values
