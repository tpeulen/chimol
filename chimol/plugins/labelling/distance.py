"""Distance measurements between two accessible volumes.

A FRET distance measurement is between two dyes, so in chimol it is an object
that references two :class:`~chimol.plugins.labelling.av.AccessibleVolume` objects and
computes the distance(s) between them. The distance reported depends on the
measurement's ``distance_type``:

* ``"Rmp"`` — the distance between the two density-weighted *mean* positions,
  the classic "mean of the two dye clouds" number.
* ``"RDAMean"`` — the mean donor-acceptor distance, ``<R_DA>``, estimated by
  Monte-Carlo sampling points from both distributions. This is the number a
  FRET experiment reports, because it is the average over every possible dye
  configuration.
* ``"RDAMeanE"`` — the FRET-averaged distance ``<R_DA>_E``, weighted by the
  transfer rate (``1/R**6``) so that short distances dominate.

The object also carries the fps.json distance fields (the reported value and
errors, the Förster radius) so it round-trips through an fps.json document.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from .av import AccessibleVolume

__all__ = [
    "Distance",
    "mean_distance",
    "fret_averaged_distance",
    "DISTANCE_TYPES",
]

#: How many Monte-Carlo samples per AV the stochastic distance estimates draw.
_DEFAULT_NSAMPLES = 20_000

#: Distance types and their fps.json spellings.
DISTANCE_TYPES = ("RDAMean", "RDAMeanE", "Rmp")


@dataclass
class Distance:
    """A distance measurement between two labelled positions.

    Attributes
    ----------
    name : str
        The distance's name (e.g. ``"5-44"``).
    position1 : AccessibleVolume
        The donor's AV object.
    position2 : AccessibleVolume
        The acceptor's AV object.
    distance : float
        The reported distance in Angstrom, computed for ``distance_type``.
    error_neg : float
        Negative error of the reported distance (fps.json field).
    error_pos : float
        Positive error of the reported distance (fps.json field).
    distance_type : str
        ``"RDAMean"``, ``"RDAMeanE"`` or ``"Rmp"``.
    forster_radius : float
        Förster radius in Angstrom (fps.json field, informational here).
    nsamples : int
        Monte-Carlo samples per AV for the stochastic distance estimates.
    """

    name: str
    position1: AccessibleVolume
    position2: AccessibleVolume
    distance: float = 0.0
    error_neg: float = 0.0
    error_pos: float = 0.0
    distance_type: str = "RDAMean"
    forster_radius: float = 52.0
    nsamples: int = _DEFAULT_NSAMPLES

    def __post_init__(self) -> None:
        self.distance = self.compute_distance()

    @property
    def rmp(self) -> float:
        """Distance between the two mean positions, ``R_mp``."""
        return float(
            np.linalg.norm(self.position1.mean_position - self.position2.mean_position)
        )

    @property
    def rda_mean(self) -> float:
        """Mean donor-acceptor distance ``<R_DA>`` by Monte-Carlo sampling."""
        return mean_distance(
            self.position1.points,
            self.position2.points,
            nsamples=self.nsamples,
        )

    @property
    def rda_mean_e(self) -> float:
        """FRET-averaged donor-acceptor distance ``<R_DA>_E``."""
        return fret_averaged_distance(
            self.position1.points,
            self.position2.points,
            self.forster_radius,
            nsamples=self.nsamples,
        )

    def compute_distance(self) -> float:
        """The distance reported for this object's ``distance_type``."""
        if self.distance_type == "Rmp":
            return self.rmp
        if self.distance_type == "RDAMeanE":
            return self.rda_mean_e
        return self.rda_mean

    def to_distance_params(self) -> Dict[str, Any]:
        """The fps.json distance fields for this measurement.

        Returns
        -------
        dict
            ``position1_name``, ``position2_name``, ``distance``,
            ``error_neg``, ``error_pos``, ``distance_type`` and
            ``Forster_radius``.
        """
        return {
            "position1_name": self.position1.position_name,
            "position2_name": self.position2.position_name,
            "distance": self.distance,
            "error_neg": self.error_neg,
            "error_pos": self.error_pos,
            "distance_type": self.distance_type,
            "Forster_radius": self.forster_radius,
        }


def _sample_points(points: np.ndarray, nsamples: int, rng: np.random.Generator) -> np.ndarray:
    """Draw *nsamples* points from a weighted point set, with replacement."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
        return np.zeros((0, 3), dtype=float)
    w = pts[:, 3] if pts.shape[1] >= 4 else np.ones(pts.shape[0])
    if w.sum() <= 0:
        w = np.ones(pts.shape[0])
    idx = rng.choice(pts.shape[0], size=nsamples, replace=True, p=w / w.sum())
    return pts[idx, :3]


def mean_distance(
    points1: np.ndarray,
    points2: np.ndarray,
    nsamples: int = _DEFAULT_NSAMPLES,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Estimate the mean inter-dye distance ``<R_DA>`` by random sampling.

    Parameters
    ----------
    points1, points2 : numpy.ndarray
        ``(N, 4)`` weighted point sets of the two AVs.
    nsamples : int
        Samples drawn per AV.
    rng : numpy.random.Generator, optional
        Random source; a fresh one is created when omitted.

    Returns
    -------
    float
        ``<R_DA>`` in Angstrom. ``0.0`` when either AV has no points.
    """
    if rng is None:
        rng = np.random.default_rng()
    a = _sample_points(points1, nsamples, rng)
    b = _sample_points(points2, nsamples, rng)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return 0.0
    d = np.linalg.norm(a - b, axis=1)
    return float(np.mean(d))


def fret_averaged_distance(
    points1: np.ndarray,
    points2: np.ndarray,
    forster_radius: float,
    nsamples: int = _DEFAULT_NSAMPLES,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Estimate the FRET-averaged distance ``<R_DA>_E``.

    Each sampled donor-acceptor pair contributes to the average weighted by the
    transfer rate ``(R0 / R)**6``, which is the weight a FRET efficiency
    carries — short separations dominate.

    Parameters
    ----------
    points1, points2 : numpy.ndarray
        ``(N, 4)`` weighted point sets of the two AVs.
    forster_radius : float
        R0 in Angstrom.
    nsamples : int
        Samples drawn per AV.
    rng : numpy.random.Generator, optional
        Random source.

    Returns
    -------
    float
        ``<R_DA>_E`` in Angstrom. ``0.0`` when either AV has no points.
    """
    if rng is None:
        rng = np.random.default_rng()
    a = _sample_points(points1, nsamples, rng)
    b = _sample_points(points2, nsamples, rng)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return 0.0
    r = np.linalg.norm(a - b, axis=1)
    rate = (forster_radius / np.maximum(r, 1e-6)) ** 6
    if rate.sum() <= 0:
        return float(np.mean(r))
    return float(np.average(r, weights=rate))
