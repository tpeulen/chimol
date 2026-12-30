"""Accessible-volume objects and their computation backends.

An accessible volume is the 3D distribution of where a dye's fluorophore can be
given its linker and the structure around the attachment site. In chimol an AV
is a first-class **object**: it holds its sampled points, its density grid and
its attachment point, and a labelling position in the viewer stores one.

The computation is delegated to a backend, because the AV algorithms live
outside chimol:

* **IMP.bff** (macOS / Linux) — ``IMP.bff.get_av_from_pdb``, which computes an
  AV on IMP.bff's own path-map machinery. This is the preferred backend on platforms
  where IMP is available.
* **LabelLib** (Windows) — the ``LabelLib`` compiled extension
  (``dyeDensityAV1``/``dyeDensityAV3``). Used where IMP.bff is not importable.

:func:`available_backends` and :func:`select_backend` let a host (or a user
script) choose; the default picks the first available backend in the order
above. Each backend computes from a PDB file plus the position's fields; the
PDB-side helpers (xyzr load, attachment lookup, residue stripping) live here
in pure Python so the LabelLib path has no IMP dependency at all.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

import numpy as np

from chimol.i18n import tr

logger = logging.getLogger(__name__)

__all__ = [
    "AccessibleVolume",
    "translate_strip_mask",
    "compute_av",
    "compute_avs_for_structure",
    "available_backends",
    "select_backend",
    "active_backend",
    "imp_bff_absent_reason",
    "load_structure_with_vdw",
    "find_attachment_point",
    "strip_residue_atoms",
]

#: How many points an AV's stored sample may carry before it is down-sampled.
#: A fine grid can yield hundreds of thousands of points; drawing every one of
#: them costs a frame that nothing reads.
_MAX_STORED_POINTS = 50_000


#: How much of the cloud a grid has to account for before it is believed.
#: A grid that is merely smoother or coarser than the points still contains
#: them; one that is oriented differently contains almost none of them. The two
#: cases are orders of magnitude apart, so the threshold does not need to be
#: delicate -- see :meth:`AccessibleVolume._grid_describes_the_cloud`.
_GRID_AGREEMENT = 0.9


def _voxelise(points: np.ndarray, step: float):
    """The grid a point cloud makes: one voxel per point, weights summed.

    The single implementation of a derivation that was written out four times
    -- once per backend adapter -- with four sets of rounding and padding
    decisions, which is how three of them binarised and one did not.

    Parameters
    ----------
    points : numpy.ndarray
        ``(N, 4)``: x, y, z, weight.
    step : float
        Voxel size, in Angstrom.

    Returns
    -------
    tuple
        ``(density, origin)`` -- ``(nx, ny, nz)`` float32 and the world
        position of voxel ``(0, 0, 0)``.
    """
    xyz = np.asarray(points, dtype=float)[:, :3]
    weights = np.asarray(points, dtype=float)[:, 3] if points.shape[1] > 3 else None
    step = float(step) if float(step) > 0.0 else 1.0
    lo = xyz.min(axis=0) - step
    hi = xyz.max(axis=0) + step
    shape = np.maximum(np.rint((hi - lo) / step).astype(int) + 1, 2)
    ijk = np.clip(np.rint((xyz - lo) / step).astype(int), 0, shape - 1)
    density = np.zeros(tuple(int(n) for n in shape), dtype=np.float32)
    np.add.at(
        density,
        tuple(ijk.T),
        np.ones(xyz.shape[0], dtype=np.float32) if weights is None
        else weights.astype(np.float32),
    )
    return density, lo.astype(float)


def _cloud_from_grid(density: np.ndarray, origin: np.ndarray, step: float) -> np.ndarray:
    """The points a grid describes: the centres of its non-empty voxels.

    The inverse of :func:`_voxelise`, for a backend that returns a grid and no
    samples (LabelLib's ``Grid3D`` can be asked for either).
    """
    filled = np.nonzero(np.asarray(density) > 0.0)
    if not len(filled[0]):
        return np.zeros((0, 4), dtype=float)
    ijk = np.stack(filled, axis=1).astype(float)
    xyz = np.asarray(origin, dtype=float).reshape(1, 3) + ijk * float(step)
    weights = np.asarray(density)[filled].astype(float).reshape(-1, 1)
    return np.hstack([xyz, weights])


@dataclass
class AccessibleVolume:
    """The 3D positional distribution of one dye label.

    The cloud and the grid are **one** distribution described twice, and the
    class keeps them that way. A backend hands over whichever it computes --
    IMP.bff and the numpy fallback sample points, LabelLib fills a grid -- and
    :meth:`__post_init__` derives the other from it, so nothing downstream has
    to ask which backend it came from.

    When a backend supplies both, they are *checked* rather than trusted, and a
    grid that does not describe the cloud is rebuilt from it. That check is the
    point of this class. The AV is drawn twice over -- the cloud as points, the
    grid as a contoured density (see
    :meth:`chimol.core.viewer.Viewer.add_av`) -- so the two disagreeing is not
    an internal detail but a dye shell floating 11 A away from its own dye.
    That is what happened: IMP.bff returned its tiles x/z-swapped, a
    compensating ``transpose(2, 1, 0)`` was measured and hard-coded at the
    seam, the library was later fixed upstream, and the compensation became the
    fault it had been correcting -- with nothing to notice, because the two
    representations were never compared. Deriving one from the other where we
    can, and comparing where we cannot, is what makes an orientation change at
    a backend a non-event.

    Attributes
    ----------
    points : numpy.ndarray
        ``(N, 4)`` float64 — sampled x, y, z plus weight per point.
    density : numpy.ndarray, optional
        ``(nx, ny, nz)`` float32 — the AV density on a regular grid. ``None``
        to have it built from *points*.
    grid_origin : numpy.ndarray, optional
        ``(3,)`` float64 — grid voxel (0,0,0) world position. Derived with the
        density when that is.
    grid_step : float
        Grid spacing in Angstrom.
    grid_shape : tuple
        ``(nx, ny, nz)``. **Derived** from ``density.shape``: a shape stored
        beside the array it describes is a second truth, and the transpose
        above updated the array and left the shape behind.
    attachment_point : numpy.ndarray
        ``(3,)`` float64 — the site atom's world coordinates.
    position_name : str
        The labelling position this AV belongs to (empty when computed ad hoc).
    params : dict
        The position fields the AV was computed from (linker, radii, site).
    """

    points: np.ndarray
    density: Optional[np.ndarray] = None
    grid_origin: Optional[np.ndarray] = None
    grid_step: float = 1.5
    grid_shape: Optional[Tuple[int, int, int]] = None
    attachment_point: Optional[np.ndarray] = None
    position_name: str = ""
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Make the two descriptions of the cloud one description.

        Runs at *every* construction, which is the whole point: a backend
        adapter cannot deliver a pair that disagree, because there is nowhere
        for such a pair to come into being.
        """
        self.points = self._as_cloud(self.points)
        self.grid_step = float(self.grid_step) if float(self.grid_step) > 0.0 else 1.5
        self.attachment_point = (
            np.zeros(3, dtype=float) if self.attachment_point is None
            else np.asarray(self.attachment_point, dtype=float).reshape(3)
        )

        density = self.density
        if density is not None:
            density = np.asarray(density, dtype=np.float32)
            if density.ndim != 3 or density.size == 0:
                density = None
        origin = (
            None if self.grid_origin is None
            else np.asarray(self.grid_origin, dtype=float).reshape(3)
        )

        if density is None or origin is None:
            density, origin = self._grid_for_the_cloud()
        elif self.n_points == 0:
            # A grid and no samples: LabelLib fills one and can be asked for
            # the other, and a caller that hands over only the grid still gets
            # an AV whose `mean_position`, `subset_points` and drawn cloud
            # work -- all of which read the points.
            self.points = _cloud_from_grid(density, origin, self.grid_step)
        elif not self._grid_describes_the_cloud(density, origin):
            logger.warning(
                "AV %s: the %s grid from backend %r does not describe its own "
                "%d samples -- rebuilt from them. A backend whose axis order "
                "changed is the usual cause.",
                self.position_name or "(unnamed)", "x".join(str(n) for n in density.shape),
                active_backend(), self.n_points,
            )
            density, origin = self._grid_for_the_cloud()

        self.density = density
        self.grid_origin = origin
        # Derived, never stored beside the array: see the class docstring.
        self.grid_shape = tuple(int(n) for n in density.shape)

    @staticmethod
    def _as_cloud(points) -> np.ndarray:
        """*points* as an ``(N, 4)`` float array, whatever arrived.

        Backends disagree about which way round a cloud is written. LabelLib
        speaks in columns both ways -- it is *given* atoms as ``(4, n_atoms)``
        and returns samples as ``(4, n_points)`` -- while IMP.bff and the numpy
        fallback return rows. Read the wrong way round, a 4817-point cloud
        becomes four points of 4817 coordinates: a *valid* AV of four samples,
        in the wrong place, which nothing downstream can tell is wrong. Four
        rows and many columns is never a cloud anybody meant, so it is read as
        the transpose it is, here, once, for every backend.
        """
        if points is None:
            return np.zeros((0, 4), dtype=float)
        cloud = np.asarray(points, dtype=float)
        if cloud.ndim != 2 or cloud.size == 0:
            return np.zeros((0, 4), dtype=float)
        if cloud.shape[0] in (3, 4) and cloud.shape[1] > 4:
            cloud = cloud.T
        if cloud.shape[1] == 3:      # unweighted: every sample counts once
            return np.hstack([cloud, np.ones((cloud.shape[0], 1), dtype=float)])
        return cloud if cloud.shape[1] == 4 else cloud[:, :4]

    def _grid_for_the_cloud(self):
        """The grid of :attr:`points`, or an empty one when there are none."""
        if self.n_points:
            return _voxelise(self.points, self.grid_step)
        return (
            np.zeros((2, 2, 2), dtype=np.float32),
            np.asarray(self.attachment_point, dtype=float).reshape(3) - self.grid_step,
        )

    def _grid_describes_the_cloud(self, density: np.ndarray, origin: np.ndarray) -> bool:
        """Whether *density* accounts for the samples this AV carries.

        Asked of the samples rather than of the array: how many of them land in
        a voxel this grid says is occupied. A grid that is smoother, coarser or
        differently normalised than the cloud still passes -- it contains the
        points. One that is transposed, offset or scaled differently does not,
        and by a wide margin (the measured case: 0.64 against 1.00), so nothing
        rests on where exactly :data:`_GRID_AGREEMENT` sits between them.
        """
        ijk = np.rint(
            (self.points[:, :3] - origin.reshape(1, 3)) / self.grid_step
        ).astype(int)
        inside = np.all((ijk >= 0) & (ijk < np.asarray(density.shape)), axis=1)
        if not inside.any():
            return False
        accounted = np.zeros(self.n_points, dtype=bool)
        accounted[inside] = density[tuple(ijk[inside].T)] > 0.0
        return float(accounted.mean()) >= _GRID_AGREEMENT

    @property
    def n_points(self) -> int:
        """How many sampled points the AV carries."""
        return self.points.shape[0] if self.points.ndim == 2 else 0

    @property
    def mean_position(self) -> np.ndarray:
        """The density-weighted mean of the sampled points, ``(3,)``.

        Falls back to the attachment point when there are no samples, which is
        the sensible meaning of "the mean position of nothing".
        """
        if self.n_points == 0:
            return np.asarray(self.attachment_point, dtype=float).reshape(3).copy()
        w = np.asarray(self.points[:, 3], dtype=float)
        if w.sum() <= 0:
            return np.asarray(self.attachment_point, dtype=float).reshape(3).copy()
        return np.average(self.points[:, :3], axis=0, weights=w)

    @property
    def has_volume(self) -> bool:
        """Whether any sample points were computed."""
        return self.n_points > 0

    @property
    def mean_distance_from_attachment(self) -> float:
        """Mean distance from the attachment atom to the sampled points, in A."""
        if self.n_points == 0:
            return 0.0
        d = np.linalg.norm(
            self.points[:, :3] - np.asarray(self.attachment_point, dtype=float).reshape(3),
            axis=1,
        )
        return float(np.average(d, weights=self.points[:, 3]))

    def subset_points(self, max_points: int = _MAX_STORED_POINTS) -> np.ndarray:
        """Return the sample points, uniformly down-sampled to *max_points*.

        Parameters
        ----------
        max_points : int
            Longest array returned. The original points are kept untouched.

        Returns
        -------
        numpy.ndarray
            ``(M, 4)`` with ``M <= max_points``.
        """
        if self.n_points <= max_points:
            return self.points
        step = max(1, self.n_points // max_points)
        return self.points[::step]

    def rotamer_pdb(self) -> str:
        """Return the placed rotamer conformers formatted as a multi-MODEL PDB string, or empty string."""
        coords = getattr(self, "conformer_coords", None)
        if coords is None or len(coords) == 0:
            return ""
        names = getattr(self, "conformer_atom_names", []) or [f"A{i+1}" for i in range(coords.shape[1])]
        resnames = getattr(self, "conformer_resnames", []) or ["DYE"] * coords.shape[1]
        rot_weights = self.points[:, 3] if self.points.shape[0] == coords.shape[0] else None

        lines = []
        for i in range(coords.shape[0]):
            lines.append(f"MODEL     {i + 1}")
            if rot_weights is not None:
                lines.append(f"REMARK weight {rot_weights[i]:.6e}")
            for j in range(coords.shape[1]):
                xyz = coords[i, j]
                name = names[j] if j < len(names) else f"A{j+1}"
                resn = resnames[j] if j < len(resnames) else "DYE"
                element = name[:1].upper()
                lines.append(
                    f"HETATM{j + 1:5d} {name:<4s} {resn:3s} A   1    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           {element}"
                )
            lines.append("ENDMDL")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# PDB-side helpers, pure Python (no IMP / LabelLib dependency)
# ---------------------------------------------------------------------------

#: The obstacle radii are not chimol's: an accessible volume's obstacles are
#: IMP's radii times IMP.bff's one declared scale, ``AV_DEFAULT_RADIUS_SCALE``
#: (owner, 2026-10-12: one atom-radius set for AVs everywhere). The records
#: below carry identity only -- chain, residue, atom name, coordinates -- for
#: resolving a site and stripping its residue; :func:`load_structure_with_vdw`
#: takes the radii from IMP.bff.


def first_model_lines(lines):
    """The lines of a PDB file up to the end of its first model.

    The models of an ensemble are alternatives. Read together they would be one
    structure with all its atoms on top of each other, and the volume of a dye
    would be cut by every one of them. IMP.bff's reader stops at the same place:
    at the first ``ENDMDL`` after an atom, or at the next ``MODEL`` where a file
    leaves ``ENDMDL`` out.
    """
    models = 0
    atoms = False
    for line in lines:
        begins = line.startswith("MODEL ")
        if atoms and (line.startswith("ENDMDL") or (begins and models > 0)):
            return
        models += begins
        atoms = atoms or line.startswith(("ATOM  ", "HETATM"))
        yield line


def _pdb_cache_token(pdb_path: str) -> tuple[str, int, int]:
    """A cache token that changes when the PDB file changes."""
    import os

    path = os.path.abspath(pdb_path)
    stat = os.stat(path)
    return path, stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=32)
def _load_pdb_records_cached(
    pdb_path: str,
    mtime_ns: int,
    size: int,
) -> tuple[tuple[str, int, str, float, float, float], ...]:
    """Read the ATOM/HETATM records of the first model: chain, resseq, atom name, xyz."""
    del mtime_ns, size
    rows = []
    with open(pdb_path, encoding="utf-8", errors="replace") as f:
        for line in first_model_lines(f):
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                resseq = int(line[22:26].strip())
            except ValueError:
                continue
            chain = line[21].strip()
            atom_name = line[12:16].strip()
            rows.append((chain, resseq, atom_name, xyz[0], xyz[1], xyz[2]))
    if not rows:
        raise ValueError(f"No ATOM/HETATM coordinates found in '{pdb_path}'")
    return tuple(rows)


def _cached_pdb_records(pdb_path: str) -> tuple[tuple[str, int, str, float, float, float], ...]:
    return _load_pdb_records_cached(*_pdb_cache_token(pdb_path))


def load_structure_with_vdw(pdb_path: str, radius_scale: Optional[float] = None) -> np.ndarray:
    """Load a PDB as ``(N, 4)``: x, y, z, obstacle radius.

    The radius is IMP's for the atom's residue and name times IMP.bff's one
    scale -- ``IMP.bff.load_structure_with_vdw``, the same radius set every AV
    door uses, for every backend here. It used to be FPS's Bondi element table,
    a second radius set; there is none now. Without IMP.bff (the browser page)
    the same table is read from ``imp_atom_radii.json``, written from IMP.bff's.

    Parameters
    ----------
    pdb_path : str
        Path to the structure file.
    radius_scale : float, optional
        The factor on IMP's radii; ``None`` takes ``AV_DEFAULTS["radius_scale"]``
        (IMP.bff's ``AV_DEFAULT_RADIUS_SCALE``).

    Returns
    -------
    numpy.ndarray
        ``(N, 4)`` float64, one row per ATOM/HETATM record of the first model,
        in file order.

    """
    from .dyes import AV_DEFAULTS  # noqa: PLC0415

    scale = float(AV_DEFAULTS["radius_scale"] if radius_scale is None else radius_scale)
    try:
        import IMP.bff  # noqa: PLC0415
    except ImportError:
        # No IMP (the browser page): the same radii, from IMP.bff's table as
        # shipped data -- not a second radius set.
        return _load_structure_with_imp_table(str(pdb_path), scale)
    xyzr = IMP.bff.load_structure_with_vdw(str(pdb_path), scale)
    return np.ascontiguousarray(np.asarray(xyzr, dtype=np.float64).reshape(-1, 4))


@lru_cache(maxsize=1)
def _imp_atom_radii() -> tuple[dict, float]:
    """IMP.bff's ``imp_atom_radius`` table, ``{(residue, atom): radius}``, and its default.

    Written by ``tools/imp_atom_radii.py`` from IMP.bff's own table and checked
    value by value against the installed library; ``tests/test_av_radii_without_imp.py``
    keeps the two equal where IMP.bff is importable.
    """
    import json  # noqa: PLC0415

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imp_atom_radii.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    table = {
        (res, atom): float(value)
        for res, atoms in data["radii"].items()
        for atom, value in atoms.items()
    }
    return table, float(data["default"])


def _load_structure_with_imp_table(pdb_path: str, scale: float) -> np.ndarray:
    """``IMP.bff.load_structure_with_vdw`` without IMP: its records, its radii.

    The records are the ones IMP.bff's reader keeps (ATOM/HETATM lines of the
    first model, of at least 54 characters, whose residue number and coordinates
    parse), in file order; the radius is ``imp_atom_radius(residue, atom) * scale``.
    """
    if not scale > 0.0:
        raise ValueError(f"load_structure_with_vdw: radius_scale must be positive, got {scale}")
    table, default = _imp_atom_radii()
    rows = []
    with open(pdb_path, encoding="utf-8", errors="replace") as f:
        for line in first_model_lines(f):
            line = line.rstrip("\r\n")
            if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
                continue
            try:
                int(line[22:26].strip())
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            radius = table.get((line[17:20].strip(), line[12:16].strip()), default)
            rows.append((xyz[0], xyz[1], xyz[2], radius * scale))
    if not rows:
        raise ValueError(f"No ATOM/HETATM coordinates found in '{pdb_path}'")
    return np.ascontiguousarray(np.asarray(rows, dtype=np.float64).reshape(-1, 4))


def find_attachment_point(
    atoms: np.ndarray,
    chain: str,
    resseq: int,
    atom_name: str,
    pdb_path: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Find the coordinates of an attachment atom, or ``None`` if not found.

    When a PDB path is given the atom is resolved by identity (chain, residue
    sequence number, atom name) and a miss stays a miss — an unresolvable site
    returns ``None`` rather than a positional guess. Without a PDB file the
    atoms array carries no identity, so ``resseq`` is used as a proxy row index.

    Parameters
    ----------
    atoms : (N, 4) ndarray
        xyzr.
    chain : str
        Chain identifier; empty matches any chain.
    resseq : int
        Author residue sequence number.
    atom_name : str
        e.g. ``'CA'``, ``'CB'``.
    pdb_path : str, optional
        Structure path for exact matching.

    Returns
    -------
    numpy.ndarray or None
        ``(3,)`` coordinates, or ``None``.
    """
    import os

    if pdb_path and os.path.exists(pdb_path):
        try:
            records = _cached_pdb_records(pdb_path)
        except Exception:
            return None
        for line_chain, line_resseq, line_atom_name, x, y, z in records:
            if line_resseq == resseq and line_atom_name == atom_name:
                if not chain or line_chain == chain:
                    return np.array([x, y, z], dtype=np.float64)
        return None
    return atoms[resseq - 1, :3] if resseq > 0 and resseq <= atoms.shape[0] else None


def strip_residue_atoms(
    atoms: np.ndarray,
    chain: str,
    resseq: int,
    pdb_path: Optional[str] = None,
) -> np.ndarray:
    """Remove the attachment residue's atoms from the coordinate array.

    Parameters
    ----------
    atoms : (N, 4) ndarray
        xyzr.
    chain : str
        Chain identifier; empty matches any chain.
    resseq : int
        Residue sequence number to strip.
    pdb_path : str, optional
        Structure path for exact matching of residue atoms.

    Returns
    -------
    numpy.ndarray
        ``(M, 4)`` with the residue's atoms removed (or *atoms* unchanged when
        the residue cannot be identified).
    """
    import os

    if not pdb_path or not os.path.exists(pdb_path):
        return atoms
    try:
        records = _cached_pdb_records(pdb_path)
    except Exception:
        return atoms
    if len(records) == atoms.shape[0]:
        keep_mask = np.asarray(
            [
                not (line_resseq == resseq and (not chain or line_chain == chain))
                for line_chain, line_resseq, _, _, _, _ in records
            ],
            dtype=bool,
        )
        return atoms[keep_mask]
    coords_to_exclude = [
        [x, y, z]
        for line_chain, line_resseq, _, x, y, z in records
        if line_resseq == resseq and (not chain or line_chain == chain)
    ]
    if not coords_to_exclude:
        return atoms
    coords_arr = np.array(coords_to_exclude, dtype=np.float64)
    distances = np.linalg.norm(atoms[:, None, :3] - coords_arr[None, :, :], axis=2)
    return atoms[~np.any(distances < 0.01, axis=1)]


# ---------------------------------------------------------------------------
# Backend registry
# ---------------------------------------------------------------------------

#: Stripped-PDB cache, keyed like the record cache plus the site and mask. The
#: IMP.bff backend resolves the attachment atom by identity from the *file* (its
#: ``atoms`` argument is decorative), so the FPS convention -- the residue a
#: dye hangs from does not wall in its own dye -- has to reach it as a file:
#: the original with the stripped records removed, the attachment atom kept
#: (the backend looks it up by chain/residue/name, and the free sphere it
#: carves around the source neutralizes it as an obstacle anyway). One file
#: per distinct (structure, site, mask) per process; they are small and live
#: in the system temp.
_STRIPPED_PDB_CACHE: Dict[tuple, str] = {}

#: The atoms of a peptide backbone. A strip keeps these plus the attachment
#: atom and removes the rest of the attachment residue's side chain.
_BACKBONE_ATOM_NAMES = ("N", "CA", "C", "O")


def default_strip_mask(
    chain: str,
    resseq: int,
    atom_name: str,
) -> str:
    """The side-chain strip for an attachment site, as a selection expression.

    Selects the atoms the FPS convention removes as obstacles: the attachment
    residue's side chain minus the attachment atom itself (the backbone
    stays). The expression is ordinary PyMOL selection syntax, the same
    vocabulary a document's ``strip_mask`` field uses, so both paths --
    declared and default -- are evaluated by the same parser.

    Parameters
    ----------
    chain : str
        Chain identifier; empty matches any chain.
    resseq : int
        Residue sequence number of the attachment site.
    atom_name : str
        Name of the attachment atom (kept, never stripped).

    Returns
    -------
    str
        A selection expression naming the atoms to remove.
    """
    keep = "+".join(dict.fromkeys(_BACKBONE_ATOM_NAMES + (atom_name,)))
    parts = []
    if chain:
        parts.append(f"chain {chain}")
    parts.append(f"resid {int(resseq)}")
    parts.append(f"not name {keep}")
    return " and ".join(parts)


#: The per-atom fields the selection evaluator reads, as a structured-array
#: dtype. This is the same column vocabulary the viewer's atom table carries
#: (see ``sele_parser.Evaluator._STRING_FIELDS``), so a mask means the same
#: thing evaluated headlessly here as it does in the viewer.
_MASK_ATOM_DTYPE = np.dtype([
    ("atom_name", "U8"),
    ("res_name", "U8"),
    ("chain", "U4"),
    ("res_id", "i8"),
    ("segi", "U8"),
    ("altloc", "U2"),
    ("i", "i8"),
])


class _MaskAtomState:
    """Atom-table holder for :class:`_MaskAtomViewer`."""

    __slots__ = ("atoms",)

    def __init__(self, atoms: np.ndarray):
        self.atoms = atoms


class _MaskAtomEntry:
    """Object-entry holder for :class:`_MaskAtomViewer`."""

    __slots__ = ("state",)

    def __init__(self, atoms: np.ndarray):
        self.state = _MaskAtomState(atoms)


class _MaskAtomViewer:
    """The sliver of a viewer the selection evaluator needs, and nothing more.

    The evaluator only reaches for ``viewer.objects[id].state.atoms`` (plus
    ``list_objects`` for bare names, which a strip mask must not contain), so
    a structured array wrapped in this shape evaluates a mask against records
    that were never loaded into a scene.
    """

    def __init__(self, atoms: np.ndarray, object_id: str = "av-strip"):
        self.objects = {object_id: _MaskAtomEntry(atoms)}

    def list_objects(self):
        return []


def evaluate_selection_mask(
    mask: str,
    atom_fields,
) -> np.ndarray:
    """Evaluate a PyMOL-style selection against per-atom record fields.

    Uses the viewer's own selection parser and evaluator, so a mask means the
    same thing here as in a ``select`` command; the only difference is the
    atom table it runs on, which is built from PDB records instead of a
    loaded object.

    Parameters
    ----------
    mask : str
        Selection expression, e.g.
        ``chain E and resid 3 and not name N+CA+C+O+CB``.
    atom_fields : iterable of tuple
        One ``(atom_name, res_name, chain, res_id, segi, altloc, index)``
        tuple per atom, in file order.

    Returns
    -------
    numpy.ndarray
        ``(N,)`` bool — ``True`` where the atom is selected.

    Raises
    ------
    ValueError
        When the expression cannot be parsed or evaluated (an unknown name,
        an unsupported property). A bad mask must fail loudly, not select
        nothing.
    """
    from ...core.selection.parser import Evaluator  # noqa: PLC0415

    atoms = np.array(list(atom_fields), dtype=_MASK_ATOM_DTYPE)
    viewer = _MaskAtomViewer(atoms)
    try:
        selected = Evaluator(
            viewer, default_object_id=next(iter(viewer.objects))
        ).evaluate(mask)
    except Exception as err:
        raise ValueError(f"cannot evaluate selection {mask!r}: {err}") from err
    return np.asarray(selected, dtype=bool)


#: Selection keywords that take a *list* of values. An fps.json's strip masks
#: are written in the dialect the tool that produced them evaluates -- IMP.bff
#: reads them with MDAnalysis, where ``resname HOH SOL WAT`` is a list -- and
#: chimol's selector is PyMOL's, where a list is ``resname HOH+SOL+WAT`` and
#: the space form is an error (PyMOL says ``Invalid selection name "SOL"``, and
#: so does chimol, deliberately: see `core/selection/parser.py`).
_LIST_KEYWORDS = frozenset({
    "name", "resn", "resname", "resi", "resid", "chain", "segi", "segid",
    "elem", "element", "type", "alt", "flag", "rep", "ss",
})

#: Words that end a value list rather than extending it.
_MASK_OPERATORS = frozenset({"and", "or", "not", "within", "around", "of",
                             "expand", "byres", "bychain", "in", "like"})


def translate_strip_mask(mask: str) -> str:
    """An fps.json strip mask, in the selection language chimol speaks.

    The documents in the wild are written for MDAnalysis, which reads
    ``resname HOH SOL WAT DU CL NA`` as a list of six residue names. chimol's
    selector is PyMOL's, which reads the same text as "residue name HOH, and
    then a selection called SOL", and refuses. Loosening the selector to accept
    both was the wrong place to put this: PyMOL itself rejects the space form
    (measured), and the grammar is a contract the rest of chimol keeps. The
    dialect belongs at the seam that reads the foreign documents -- here.

    Values are joined with ``+``; a quoted value is dropped, because the
    selector has no quoting and a name like ``'Na+'`` cannot be written in it
    at all -- and dropping one *widens* the strip by nothing: those entries are
    ions and waters that a structure being labelled either does not have or
    does not miss.

    Parameters
    ----------
    mask : str
        The document's mask.

    Returns
    -------
    str
        The same selection, in PyMOL's spelling.
    """
    out: list[str] = []
    listing = False
    for raw in str(mask or "").replace("(", " ( ").replace(")", " ) ").split():
        word = raw.strip()
        if not word:
            continue
        lowered = word.lower().strip("()")
        if word.startswith(("'", '"')) or word.endswith(("'", '"')):
            continue                      # unquotable in this grammar; see above
        if lowered in _LIST_KEYWORDS:
            out.append(word)
            listing = True
            continue
        if lowered in _MASK_OPERATORS or word in ("(", ")"):
            out.append(word)
            listing = False
            continue
        if listing and out and not out[-1].lower().strip("()") in _LIST_KEYWORDS:
            # A second bare value after a list keyword: PyMOL wants it joined.
            out[-1] = f"{out[-1]}+{word}"
            continue
        out.append(word)
    return " ".join(out)


def _stripped_pdb_for(
    pdb_path: str,
    chain: str,
    resseq: int,
    atom_name: str,
    strip_mask: Optional[str] = None,
) -> str:
    """A copy of the first model of *pdb_path* with the atoms selected by *strip_mask* removed.

    The strip is the FPS convention -- the residue a dye hangs from does not
    wall in its own dye -- expressed as a PyMOL-style selection of the atoms
    to remove. *strip_mask* defaults to :func:`default_strip_mask`: the
    attachment residue's side chain minus the attachment atom, so the
    backbone stays (a document's ``strip_mask`` field is the same vocabulary
    and is honoured as given).

    The attachment atom itself is always kept, whatever the mask selects:
    the IMP.bff backend selects the source by ``(chain, residue, atom name)``
    from the file it is given, and a strip that removed it would make every
    computation on this file fail rather than change the AV.

    Falls back to the original path when the file cannot be read or rewritten
    -- a cloud computed against the unstripped structure beats no cloud. A
    mask that cannot be evaluated is *not* that case and raises.
    """
    mask = translate_strip_mask(
        (strip_mask or "").strip() or default_strip_mask(chain, resseq, atom_name)
    )
    key = (*_pdb_cache_token(pdb_path), chain, int(resseq), atom_name, mask)
    cached = _STRIPPED_PDB_CACHE.get(key)
    if cached is not None and os.path.exists(cached):
        return cached
    try:
        import tempfile

        with open(pdb_path, encoding="utf-8", errors="replace") as source:
            lines = list(first_model_lines(source))
        # The mask sees the well-formed atom records the record-parser also
        # sees, so index those lines and map the verdict back onto the file;
        # a record the parser skips must not shift the mask by one atom.
        atom_line_indices = []
        atom_fields = []
        for i, line in enumerate(lines):
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            try:
                line_resseq = int(line[22:26].strip())
            except ValueError:
                continue
            atom_line_indices.append(i)
            atom_fields.append((
                line[12:16].strip(),
                line[17:20].strip(),
                line[21].strip(),
                line_resseq,
                line[72:76].strip(),
                line[26:27].strip(),
                len(atom_fields) + 1,
            ))
        drop = evaluate_selection_mask(mask, atom_fields)
        drop_lines = {
            line_index
            for j, line_index in enumerate(atom_line_indices)
            if drop[j]
        }
        # The attachment atom survives any mask (see docstring).
        for j, line_index in enumerate(atom_line_indices):
            line = lines[line_index]
            if (
                line[12:16].strip() == atom_name
                and line[22:26].strip() == str(int(resseq))
                and (not chain or line[21].strip() == chain)
            ):
                drop_lines.discard(line_index)
        kept = [l for i, l in enumerate(lines) if i not in drop_lines]
        with tempfile.NamedTemporaryFile(
            "w", suffix=".pdb", prefix="chimol_av_", delete=False, encoding="utf-8"
        ) as handle:
            handle.writelines(kept)
            stripped = handle.name
    except OSError:
        return str(pdb_path)
    _STRIPPED_PDB_CACHE[key] = stripped
    return stripped


_BACKENDS: list[dict] = []
_ACTIVE: str = "auto"
#: Why the IMP.bff backend is disabled, or ``None`` when it is not. Kept so the
#: fallback can say so: a broken import here once sent every AV to LabelLib or
#: the coarse numpy model for months with nothing in the log.
_IMP_BFF_ABSENT: Optional[str] = None
_FALLBACK_WARNED = False
#: The positions of a document are computed at the same time, each in a thread.
_BACKENDS_LOCK = threading.Lock()


#: The position fields the IMP.bff solver may read from ``source_info``.
#:
#: A strict whitelist, because a document's fields and a solver's knobs are
#: different vocabularies that share names -- only the fields the solver
#: genuinely reads cross this seam (read out of bff's own ``_av_imp_bff``),
#: and ``allowed_sphere_radius`` is one of them **by design**: fps.json's
#: schema field and bff's source clearance are the same physical quantity,
#: the free sphere carved around the attachment atom, so a declared value
#: is the caller's clearance and is honoured exactly.
#:
#: The trap the whitelist still guards against: bff *derives* a sound
#: clearance (FPS's seed, ``0.5 * linker_width``) when the
#: field is absent, and the ChiSurf editor used to stamp ``1.5`` into every
#: position -- under a 4.5-A linker that walls the source tile in and the
#: AV comes back **empty** (measured: 1203 points bare, 0 with 1.5), so
#: every editor-written document drew its "dye means" at the attachment
#: atoms. Declared is honoured; undeclared means the derived default, not
#: an editor's placeholder; and an empty result is reported as the honest
#: answer for those parameters (with a logged warning), never silently
#: retried at different ones.
_BFF_SOLVER_FIELDS = frozenset({
    "chain_identifier",
    "residue_seq_number",
    "atom_name",
    "contact_volume_thickness",
    "contact_volume_trapped_fraction",
    "allowed_sphere_radius",
    "link_search",
    "radius_scale",
})


def _radius_scale(solver_info: Dict[str, Any]) -> float:
    """The position's factor on IMP's radii, else the declared default.

    Parameters
    ----------
    solver_info : dict
        The position's solver fields.

    Returns
    -------
    float
        ``radius_scale`` if the position declares a positive one, else
        ``AV_DEFAULTS["radius_scale"]`` (IMP.bff's ``AV_DEFAULT_RADIUS_SCALE``).
    """
    from .dyes import AV_DEFAULTS  # noqa: PLC0415

    value = solver_info.get("radius_scale")
    if isinstance(value, (int, float)) and float(value) > 0.0:
        return float(value)
    return float(AV_DEFAULTS["radius_scale"])


def _derived_clearance(linker_width: float) -> float:
    """The allowed sphere of a position that declares none: FPS's ``0.5 * linker_width``."""
    from .dyes import AV_DEFAULTS  # noqa: PLC0415

    return AV_DEFAULTS["linker_initial_sphere"] * float(linker_width)


def _imp_bff_compute(
    pdb_path: str,
    source_info: Dict[str, Any],
    linker_length: float,
    linker_width: float,
    radii: Tuple[float, float, float],
    disc_step: float,
) -> AccessibleVolume:
    """An AV through IMP.bff's file door, ``IMP.bff.get_av_from_pdb``.

    The door this seam used to call, ``IMP.bff.fret.av``, was a Python
    subpackage that IMP.bff no longer ships: the builder moved into the C++
    surface (``get_av`` / ``get_av_from_pdb``, the same one ChiSurf's
    ``chisurf.core.structure.av`` reads). The import failed, the backend
    registered as disabled, and every AV silently came from LabelLib or the
    coarse numpy model -- so this is the door IMP.bff actually has.

    ``get_av_from_pdb`` reads the structure with IMP's radii times the
    position's ``radius_scale`` (the one AV radius set) and resolves the attachment atom by ``(chain, residue, name)``, so the
    FPS strip reaches it as a file (see :func:`_stripped_pdb_for`). An omitted
    parameter is never invented here: the clearance is FPS's allowed sphere
    for the position's width (``0.5 * linker_width``, 2.25 A at the default,
    IMP.bff's ``AV_DEFAULT_ALLOWED_SPHERE``) unless the position declares one.
    """
    import IMP.bff  # noqa: PLC0415

    # ``strip_mask`` is read *before* the whitelist: it is not a solver knob
    # but this side's expression of the FPS strip (PyMOL selection syntax),
    # consumed by ``_stripped_pdb_for`` below.
    strip_mask = str(source_info.get("strip_mask") or "").strip()
    solver_info = {k: v for k, v in source_info.items() if k in _BFF_SOLVER_FIELDS}
    chain = str(solver_info.get("chain_identifier", ""))
    resseq = int(solver_info.get("residue_seq_number", 0))
    atom_name = str(solver_info.get("atom_name", "CA"))

    # The *original* file is the one the user named; a miss is a miss in it.
    atoms_xyzr = load_structure_with_vdw(pdb_path)
    if find_attachment_point(
        atoms_xyzr, chain, resseq, atom_name, pdb_path=pdb_path
    ) is None:
        raise ValueError(_attachment_error(solver_info, pdb_path))

    # The backend keeps only a small free sphere around the attachment, so the
    # attachment residue would wall the dye in against the FPS convention.
    # Hand it the structure with the strip mask applied -- the strip is the
    # convention, the file is the only way in.
    stripped = _stripped_pdb_for(
        pdb_path, chain, resseq, atom_name, strip_mask=strip_mask
    )

    # The declared clearance, honoured exactly (a negative one asks IMP.bff to
    # derive it). Undeclared, the allowed sphere is on at FPS's rule for this
    # position's width, ``0.5 * linker_width`` -- 2.25 A at the default width,
    # IMP.bff's ``AV_DEFAULT_ALLOWED_SPHERE`` -- passed as the number it is.
    # No escalation: an empty result is reported empty, not retried at
    # invented parameters.
    declared = solver_info.get("allowed_sphere_radius")
    clearance = (
        float(declared)
        if isinstance(declared, (int, float)) and float(declared) != 0.0
        else _derived_clearance(linker_width)
    )
    r1, r2, r3 = (float(v) for v in radii)
    thickness = float(solver_info.get("contact_volume_thickness") or 0.0)
    if thickness > 0.0:
        # (The structure door routes the linker by IMP.bff's default link
        # search; a position's ``link_search`` reaches the file door only.)
        # An accessible contact volume is a weighting only the structure door
        # applies. That door strips by itself as well; on the already-stripped
        # copy its default strip (the attachment side chain) removes nothing
        # the FPS convention keeps.
        result = IMP.bff.get_av_from_structure(
            str(stripped), chain, resseq, atom_name,
            float(linker_length), float(linker_width), r1, r2, r3,
            float(disc_step), "", clearance, thickness,
            float(solver_info.get("contact_volume_trapped_fraction", -1.0)),
            # IMP's radii times the one declared factor fitted to FPS's
            _radius_scale(solver_info),
        )
    else:
        # How the linker is routed: the position's fps.json ``link_search``
        # ("fps": FPS's cube hop from every node; "fast": the hop out of the
        # seed only, then the 74 stencil), else IMP.bff's default.
        link_search = str(solver_info.get("link_search") or IMP.bff.av_default_link_search())
        result = IMP.bff.get_av_from_pdb(
            str(stripped), chain, resseq, atom_name,
            float(linker_length), float(linker_width), r1, r2, r3,
            float(disc_step), clearance,
            int(IMP.bff.av_link_search_stencil(link_search)),
            # IMP's radii times the one declared factor, as at the structure door
            _radius_scale(solver_info),
        )
    if int(result.n_points) <= 0:
        logger.warning(
            "imp-bff AV for %s:%s:%s is empty at clearance %.2f; the free "
            "sphere is walled in -- check the site's neighbourhood and the "
            "declared allowed_sphere_radius",
            chain, resseq, atom_name,
            clearance if clearance > 0 else _derived_clearance(linker_width),
        )
    if str(stripped) != str(pdb_path):
        logger.info(
            "imp-bff AV for %s:%s:%s computed on stripped copy %s",
            chain, resseq, atom_name, stripped,
        )
    # No axis fixing here. `AccessibleVolume` compares the grid against the
    # samples it came with and rebuilds it if they disagree, so an orientation
    # change upstream is a log line, not a wrong picture. (Measured against
    # IMP.bff c34e625c2: the flat density read in C order holds 1.000 of the
    # samples, in Fortran order 0.464.)
    return _from_imp_bff(result, solver_info)


def _from_imp_bff(result: Any, source_info: Dict[str, Any]) -> AccessibleVolume:
    """An ``IMP.bff.ProbeAccessibleVolume`` as an :class:`AccessibleVolume`."""
    ng = int(result.ng)
    density = np.asarray(result.get_density(), dtype=np.float32)
    density = density.reshape(ng, ng, ng) if density.size == ng ** 3 and ng else None
    return AccessibleVolume(
        points=np.asarray(result.points, dtype=float),
        density=density,
        grid_origin=np.asarray(result.get_grid_origin(), dtype=float).reshape(3),
        grid_step=float(result.grid_step),
        attachment_point=np.asarray(result.attachment_point, dtype=float).reshape(3),
        params=dict(source_info),
    )


def _labellib_compute(
    pdb_path: str,
    source_info: Dict[str, Any],
    linker_length: float,
    linker_width: float,
    radii: Tuple[float, float, float],
    disc_step: float,
) -> AccessibleVolume:
    import LabelLib  # noqa: PLC0415

    atoms_xyzr = load_structure_with_vdw(pdb_path, _radius_scale(source_info))
    source_xyz = find_attachment_point(
        atoms_xyzr,
        str(source_info.get("chain_identifier", "")),
        int(source_info.get("residue_seq_number", 0)),
        str(source_info.get("atom_name", "CA")),
        pdb_path=pdb_path,
    )
    if source_xyz is None:
        raise ValueError(_attachment_error(source_info, pdb_path))
    clean_atoms = strip_residue_atoms(
        atoms_xyzr,
        str(source_info.get("chain_identifier", "")),
        int(source_info.get("residue_seq_number", 0)),
        pdb_path=pdb_path,
    )
    xyzr = np.ascontiguousarray(clean_atoms[:, :4], dtype=np.float32).T
    src = np.ascontiguousarray(source_xyz, dtype=np.float32).reshape(3, 1)
    r1, r2, r3 = radii
    grid = LabelLib.dyeDensityAV1(
        xyzr, src, linker_length, linker_width, r1, disc_step
    )
    return _coerce_labellib_grid(grid, source_xyz, source_info)


def _read(obj: Any, name: str, default=None):
    """Read *name* off *obj*, calling it when it is a method.

    ``LabelLib.Grid3D`` exposes ``grid_arr``, ``origin_arr`` and ``points`` as
    **methods** in current builds and exposed them as attributes in older
    ones. Read as attributes, they came back as bound methods, and
    ``np.asarray(<method>, dtype=np.float32)`` raises ``TypeError: float()
    argument must be ... not 'method'`` -- so this backend raised on every
    call, on the platform where it is the *only* backend (Windows has no
    IMP.bff). Reading a value that may be a method is one line; a backend that
    cannot run at all is a labelling plugin that cannot run at all.
    """
    value = getattr(obj, name, default)
    if callable(value):
        try:
            return value()
        except Exception:  # noqa: BLE001 - a probe, not a contract
            return default
    return value


def _coerce_labellib_grid(
    grid: Any, source_xyz: np.ndarray, source_info: Dict[str, Any]
) -> AccessibleVolume:
    """LabelLib's ``Grid3D`` as an :class:`AccessibleVolume`.

    Only what LabelLib actually says is passed on; the grid/cloud pair is
    reconciled by ``AccessibleVolume`` itself, including the case this backend
    is the reason for -- a filled grid and no samples, from which the cloud is
    derived.
    """
    # The grid comes back flat, to be read against `shape`; the samples come
    # back in columns, which `AccessibleVolume._as_cloud` turns the right way
    # round for every backend rather than each adapter doing it.
    density = np.asarray(_read(grid, "grid_arr"), dtype=np.float32)
    shape = _read(grid, "shape")
    if density.size == 0:
        density = None
    elif density.ndim == 1 and shape is not None:
        # Fortran order, measured against the grid's own samples: 1.000 of
        # them land in an occupied voxel read this way and 0.512 read in C
        # order. On a cubic grid the two differ by exactly the transpose that
        # was once hard-coded at the IMP.bff seam -- the same mistake wearing
        # a different hat, which is why neither is a special case any more:
        # `AccessibleVolume` checks the result whatever this line does.
        density = density.reshape(tuple(int(v) for v in shape), order="F")
        # LabelLib marks obstacles in the same array it puts dye weight in:
        # the returned grid holds -4 and -1 alongside the weights. They mean
        # "protein here", not "negative dye", and this array is handed to the
        # contouring machinery as a density -- so they are floored away rather
        # than left to drag the default contour level below zero.
        density = np.maximum(density, 0.0, dtype=np.float32)
    points = _read(grid, "points")
    origin = _read(grid, "origin_arr")
    return AccessibleVolume(
        points=points,
        density=density,
        grid_origin=None if origin is None else np.asarray(origin, dtype=float).reshape(3),
        grid_step=float(_read(grid, "discStep", 1.0) or 1.0),
        attachment_point=np.asarray(source_xyz, dtype=float).reshape(3),
        params=dict(source_info),
    )


def _numpy_compute(
    pdb_path: str,
    source_info: Dict[str, Any],
    linker_length: float,
    linker_width: float,
    radii: Tuple[float, float, float],
    disc_step: float,
) -> AccessibleVolume:
    """A coarse geometric AV that needs nothing but NumPy.

    The third backend, and last in the preference order: where IMP.bff and
    LabelLib cannot run -- Pyodide in the browser is the case that matters,
    where the demo scripts also live -- the alternative to this is no
    accessible volume at all and every ``add_dye`` failing.

    The model is the geometric one the AV algorithms approximate: the dye
    centre may sit anywhere in the ball of radius *linker_length* around the
    attachment atom, minus the points whose distance to another atom is less
    than that atom's van der Waals radius plus the dye radius. Rejection
    sampled uniformly, so the mean of the samples is the **geometric** mean of
    the accessible volume, which is not the dye-density-weighted mean the real
    backends give. Good enough to look at and to plan with; not the number to
    publish. The seed is fixed, so the same site gives
    the same cloud every time -- a demo, a round trip and a test all need
    that.

    Uses only ``radius1`` of an AV3 spec, and ignores *linker_width*: those
    refine the excluded volume near the linker, which this model does not
    carry.
    """
    atoms = load_structure_with_vdw(pdb_path, _radius_scale(source_info))
    chain = str(source_info.get("chain_identifier", ""))
    resseq = int(source_info.get("residue_seq_number", 0))
    atom_name = str(source_info.get("atom_name", "CA"))
    source_xyz = find_attachment_point(
        atoms, chain, resseq, atom_name, pdb_path=pdb_path
    )
    if source_xyz is None:
        raise ValueError(_attachment_error(source_info, pdb_path))
    clean = strip_residue_atoms(atoms, chain, resseq, pdb_path=pdb_path)

    rng = np.random.default_rng(0)
    length = float(linker_length)
    dye_r = max(float(radii[0]), 0.1)
    xyz = np.asarray(clean[:, :3], dtype=float)
    clearance = np.asarray(clean[:, 3], dtype=float) + dye_r

    target = 20_000
    give_up_after = 300_000        # a fully buried site keeps what it has
    batch = 4_096
    source = np.asarray(source_xyz, dtype=float).reshape(3)
    accepted: list[np.ndarray] = []
    n_tried = 0
    while sum(len(a) for a in accepted) < target and n_tried < give_up_after:
        directions = rng.normal(size=(batch, 3))
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        directions /= np.maximum(norms, 1e-12)
        distances = length * np.cbrt(rng.random(batch))
        candidates = source.reshape(1, 3) + directions * distances[:, None]
        n_tried += batch
        # Chunked over the atoms: a (batch x atoms) distance tensor in one
        # piece is hundreds of megabytes for an ordinary protein.
        ok = np.ones(batch, dtype=bool)
        for start in range(0, len(xyz), 256):
            block = xyz[start:start + 256]
            gap = np.linalg.norm(
                candidates[:, None, :] - block[None, :, :], axis=2
            )
            ok &= (gap >= clearance[None, start:start + 256]).all(axis=1)
        accepted.append(candidates[ok])

    if accepted:
        pts = np.concatenate(accepted, axis=0)
        points = np.column_stack([
            pts, np.ones(len(pts), dtype=float)
        ])
    else:
        points = np.zeros((0, 4), dtype=float)
    step = float(disc_step) if disc_step and disc_step > 0 else 1.0

    # The grid is not built here. The AV is drawn and contoured as a density,
    # so it needs one -- but "the grid of these points" is one derivation with
    # one right answer, and it was written out once per backend until three
    # spellings of it disagreed on rounding and on whether to binarise.
    # `AccessibleVolume` derives it (see `_voxelise`).
    return AccessibleVolume(
        points=points,
        grid_step=step,
        attachment_point=source.copy(),
        position_name=str(source_info.get("_position_name", "") or ""),
        params=dict(source_info),
    )


def _attachment_error(source_info: Dict[str, Any], pdb_path: str) -> str:
    return tr("attachment point {chain}:{residue}:{atom} not found in {path}").format(
        chain=source_info.get("chain_identifier") or "",
        residue=source_info.get("residue_seq_number"),
        atom=source_info.get("atom_name", "CA"),
        path=pdb_path,
    )


def _init_backends() -> None:
    """Discover the AV backends once; nobody sees the list before it is complete."""
    if not _BACKENDS:
        with _BACKENDS_LOCK:
            if not _BACKENDS:
                _BACKENDS.extend(_find_backends())


def _find_backends() -> list[dict]:
    """Every backend in the order of preference, with whether it can be used here."""
    global _IMP_BFF_ABSENT
    found: list[dict] = []

    def add(name: str, enabled: bool, compute: Any) -> None:
        found.append({"name": name, "enabled": enabled, "compute": compute})

    try:  # pragma: no cover - depends on the environment
        import IMP.bff  # noqa: PLC0415

        # The door this backend calls; an IMP.bff too old to have it is as
        # absent as no IMP.bff at all, and is reported as such.
        IMP.bff.get_av_from_pdb  # noqa: B018
        add("imp-bff", True, _imp_bff_compute)
    except Exception as err:  # noqa: BLE001 - the reason is reported, not swallowed
        _IMP_BFF_ABSENT = f"{type(err).__name__}: {err}"
        add("imp-bff", False, _imp_bff_compute)

    try:  # pragma: no cover - depends on the environment
        import LabelLib  # noqa: F401, PLC0415

        add("labellib", True, _labellib_compute)
    except Exception:
        add("labellib", False, _labellib_compute)

    # Always present, and always last in the order: where neither library
    # exists (the browser), this is what stands between `add_dye` and a
    # refusal -- a coarse cloud beats no cloud, and the real backend takes
    # over the moment it is installed.
    add("numpy", True, _numpy_compute)
    return found


def _warn_fallback(chosen: str) -> None:
    """Say, once, that the preferred backend is absent and why."""
    global _FALLBACK_WARNED
    if chosen == "imp-bff" or _FALLBACK_WARNED or _IMP_BFF_ABSENT is None:
        return
    _FALLBACK_WARNED = True
    logger.warning(
        "IMP.bff is not usable (%s); accessible volumes fall back to the %r "
        "backend%s",
        _IMP_BFF_ABSENT, chosen,
        " -- a coarse geometric model, not the number to publish"
        if chosen == "numpy" else "",
    )


def imp_bff_absent_reason() -> Optional[str]:
    """Why the IMP.bff backend is disabled here, or ``None`` when it is usable."""
    _init_backends()
    return _IMP_BFF_ABSENT


def available_backends() -> list[str]:
    """Names of the AV backends present and importable on this machine."""
    _init_backends()
    return [b["name"] for b in _BACKENDS if b["enabled"]]


def select_backend(name: str) -> str:
    """Choose the active AV backend by name, raising on an unknown one.

    Parameters
    ----------
    name : str
        ``"auto"`` (the default preference order), ``"imp-bff"`` or
        ``"labellib"``.

    Returns
    -------
    str
        The chosen backend's name.
    """
    global _ACTIVE
    _init_backends()
    if name == "auto":
        for b in _BACKENDS:
            if b["enabled"]:
                _ACTIVE = b["name"]
                _warn_fallback(b["name"])
                return b["name"]
        raise RuntimeError("no AV backend is available (neither IMP.bff nor LabelLib)")
    for b in _BACKENDS:
        if b["name"] == name:
            if not b["enabled"]:
                raise RuntimeError(f"AV backend '{name}' is not importable here")
            _ACTIVE = name
            return name
    raise ValueError(f"unknown AV backend: {name!r} (have {available_backends()})")


def active_backend() -> str:
    """The backend currently selected for AV computation."""
    _init_backends()
    if _ACTIVE == "auto":
        select_backend("auto")
    return _ACTIVE


def _backend_compute() -> Any:
    name = active_backend()
    for b in _BACKENDS:
        if b["name"] == name:
            return b["compute"]
    raise RuntimeError(f"backend {name!r} is not registered")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_av(
    pdb_path: str,
    source_info: Dict[str, Any],
    linker_length: float | None = None,
    linker_width: float | None = None,
    radii: Tuple[float, float, float] | None = None,
    disc_step: float | None = None,
    *,
    backend: str = "auto",
) -> AccessibleVolume:
    """Compute an accessible volume for one labelling position.

    Parameters
    ----------
    pdb_path : str
        The structure the dye is attached to. Atom identity is resolved from
        this file.
    source_info : dict
        The fps.json position fields: ``chain_identifier``,
        ``residue_seq_number``, ``atom_name`` and the linker/radius
        parameters. The position's own linker values win over the explicit
        ``linker_length``/``linker_width``/``radii`` arguments, which is what
        makes loading an fps.json and recomputing its AVs faithful.
    linker_length : float, optional
        Overrides ``source_info["linker_length"]``.
    linker_width : float, optional
        Overrides ``source_info["linker_width"]``.
    radii : tuple of float, optional
        Overrides the position's ``radius1``/``2``/``3``.
    disc_step : float, optional
        Grid spacing; ``source_info["simulation_grid_resolution"]`` by default.
    backend : str
        ``"auto"``, ``"imp-bff"`` or ``"labellib"``.

    Returns
    -------
    AccessibleVolume

    Raises
    ------
    ValueError
        When the attachment atom cannot be found in the structure.
    RuntimeError
        When no AV backend is importable.
    """
    params = dict(source_info or {})
    kind = str(params.get("simulation_type", "AV1")).upper()
    if kind not in ("AV1", "AV3"):
        # Another dye model (a rotamer library, a plugin's): the registry
        # in :mod:`.models` computes it; the result is the same AV type.
        from .models import compute_positions  # noqa: PLC0415

        params.setdefault("simulation_type", kind)
        result = compute_positions(pdb_path, params)
        result.position_name = str(params.get("_position_name", result.position_name))
        return result
    from .dyes import AV_DEFAULTS  # noqa: PLC0415

    ll = float(
        linker_length if linker_length is not None
        else params.get("linker_length", AV_DEFAULTS["linker_length"])
    )
    lw = float(
        linker_width if linker_width is not None
        else params.get("linker_width", AV_DEFAULTS["linker_width"])
    )
    # An AV3 that leaves its radii out takes the three AV3 radii, an AV1 one
    # radius: zero is the "unused" sentinel, so AV1 defaults would make it an AV1.
    r1_default, r2_default, r3_default = (
        AV_DEFAULTS["av3_radii"] if kind == "AV3" else (AV_DEFAULTS["radius1"], 0.0, 0.0)
    )
    r = tuple(
        float(v)
        for v in (
            radii if radii is not None
            else (params.get("radius1", r1_default), params.get("radius2", r2_default),
                  params.get("radius3", r3_default))
        )
    )
    ds = float(
        disc_step if disc_step is not None
        else params.get("simulation_grid_resolution", AV_DEFAULTS["simulation_grid_resolution"])
    )

    select_backend(backend)
    compute = _backend_compute()
    result = compute(pdb_path, params, ll, lw, r, ds)
    result.position_name = str(params.get("_position_name", result.position_name))
    result.params = params
    return result


def compute_avs_for_structure(
    pdb_path: str,
    positions: Dict[str, Dict[str, Any]],
    *,
    backend: str = "auto",
) -> Dict[str, AccessibleVolume]:
    """Compute an AV for every position in an fps.json ``Positions`` section.

    Parameters
    ----------
    pdb_path : str
        The structure every position labels.
    positions : dict
        fps.json Positions section (name -> position fields).
    backend : str
        As :func:`compute_av`.

    Returns
    -------
    dict
        Position name -> its computed :class:`AccessibleVolume`.
    """
    out: Dict[str, AccessibleVolume] = {}
    for pname, pdef in positions.items():
        params = dict(pdef)
        params["_position_name"] = pname
        av = compute_av(pdb_path, params, backend=backend)
        av.position_name = pname
        out[pname] = av
    return out


def _compute_av_model(pdb_path: str, params: dict) -> AccessibleVolume:
    """The AV1/AV3 computation, as the models registry calls it."""
    return compute_av(pdb_path, params)
