r"""Hydrogen bond and polar contact analysis.

This module provides detection of hydrogen bonds and polar contacts based on
stereochemical coordination geometry, angular directionality, and adaptive
sliding distance thresholds.

Physical and Geometric Principles
---------------------------------
A hydrogen bond forms between an electronegative donor heavy atom :math:`D`
carrying a proton :math:`H` (either an experimentally resolved coordinate or a
virtually projected open valence) and an electronegative acceptor atom :math:`A`.

The interaction geometry is evaluated against three coupled criteria:

1. **Acceptor Lone-Pair Cone**:
   The acceptor's lone-pair orientation :math:`\mathbf{v}_{\text{acc}}` is
   estimated by averaging unit vectors pointing away from its bonded neighbors.
   The approach vector from the proton to the acceptor must satisfy:
   :math:`\hat{\mathbf{r}}_{H \to A} \cdot \hat{\mathbf{v}}_{\text{acc}} \le -\cos(\theta_{\text{cone}} / 2)`.
   When :math:`\theta_{\text{cone}} = 180^\circ`, this requires the proton to lie
   in the front hemisphere of the acceptor lone-pair orientation.

2. **Angular Directionality**:
   The angle :math:`\theta_{A-D-H}` between the donor-to-acceptor vector
   :math:`\mathbf{r}_{D \to A}` and the donor-to-proton vector
   :math:`\mathbf{r}_{D \to H}` must not exceed :attr:`HBondCriteria.max_angle`
   (default :math:`63^\circ`). Angles at or exceeding :math:`90^\circ` are
   strictly rejected.

3. **Adaptive Sliding Distance Cutoff**:
   Rather than applying a rigid step-function cutoff, the maximum allowable
   donor–acceptor separation :math:`d_{\text{cutoff}}(\theta)` slides
   monotonically from :attr:`HBondCriteria.cutoff_center` (3.6 Å) for collinear
   alignments (:math:`\theta = 0^\circ`) down to :attr:`HBondCriteria.cutoff_edge`
   (3.2 Å) at the angular limit :math:`\theta = \theta_{\text{max}}`:

   .. math::
       w(\theta) = 0.5 \left(\frac{\theta}{\theta_{\text{max}}}\right)^{p_a}
                 + 0.5 \left(\frac{\theta}{\theta_{\text{max}}}\right)^{p_b}

   .. math::
       d_{\text{cutoff}}(\theta) = d_{\text{edge}} \, w(\theta)
                                 + d_{\text{center}} \, (1 - w(\theta))

   If :attr:`HBondCriteria.cutoff_edge` is set to 0, distance interpolation is
   disabled and a flat threshold of :attr:`HBondCriteria.cutoff_center` is used.

Virtual Proton Placement & Water-Mediated Contacts
--------------------------------------------------
Experimental structures (such as standard X-ray crystallographic models) often
lack explicit hydrogen coordinates. When an atom carries unfulfilled valence,
virtual protons are positioned according to local hybridization geometry:

* **0 neighbors (e.g. water oxygen)**: Virtual protons aim directly along the
  donor-to-acceptor vector, resulting in :math:`\theta = 0^\circ` and allowing
  water-mediated contacts to be captured within the full 3.6 Å radius.
* **1 neighbor**: The proton is projected onto a cone corresponding to
  tetrahedral (:math:`109.5^\circ`), planar (:math:`120^\circ`), or linear
  (:math:`180^\circ`) hybridization, tilted optimally towards the acceptor.
* **2 neighbors**: Planar centers place the proton along the opposing bisector;
  tetrahedral centers resolve out-of-plane lone-pair orientations.
* **3 neighbors**: Tetrahedral centers place the proton opposing the tripod base.

Where explicit hydrogen coordinates are present in the structure, they take
strict precedence over virtual placements.

Chemical Typing & Residue Templates
-----------------------------------
Valences and hybridization geometry are assigned using a tiered strategy:

* **Macromolecular templates**: Standard amino acid and nucleic acid residues are
  resolved via :data:`~chimol.analysis.hydrogens.RESIDUE_TEMPLATES`. This avoids
  valence ambiguity, correctly identifying backbone carbonyl oxygens as acceptors
  only.
* **Proline nitrogen**: In accordance with chemical structure, proline possesses a
  tertiary amide nitrogen without a proton. Residue templates define 0 hydrogens,
  preventing false donor classification.
* **Untemplated ligands and heteroatoms**: Valences are derived from expected
  elemental valences (:data:`EXPECTED_VALENCE`), while hybridization is inferred
  from empirical bond angles via the coplanarity of bond vector cross products.
* **Lewis acids / metal cations**: Specified cations (:data:`DONOR_METALS`) are
  classified as donors for coordinate-covalent interaction tracking.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .hydrogens import LINEAR, PLANAR, RESIDUE_TEMPLATES, TETRAHEDRAL

__all__ = [
    "HBondCriteria",
    "HBond",
    "AtomTyping",
    "DONOR_METALS",
    "EXPECTED_VALENCE",
    "type_atoms",
    "find_hydrogen_bonds",
    "neighbour_lists",
    "within_n_bonds",
]

#: Metal cations and Lewis acids that act as coordination interaction partners.
DONOR_METALS: frozenset[str] = frozenset(
    {"FE", "CA", "CU", "K", "NA", "MG", "ZN", "HG", "SR", "BA"}
)

#: Standard elemental valences used for fallback valence arithmetic.
EXPECTED_VALENCE: dict[str, int] = {
    "H": 1, "D": 1, "C": 4, "N": 3, "O": 2, "S": 2, "P": 3, "SE": 2,
    "F": 1, "CL": 1, "BR": 1, "I": 1,
    "NA": 1, "K": 1, "CA": 1, "MG": 1, "ZN": 1, "FE": 1, "CU": 1,
    "MN": 1, "HG": 1, "SR": 1, "BA": 1, "CO": 1, "NI": 1, "CD": 1,
}

#: Hybridization assumed for isolated heteroatoms with < 2 neighbors.
_LONELY_GEOM: dict[str, str] = {"O": TETRAHEDRAL, "N": PLANAR}

_EPS: float = 1e-6


# --------------------------------------------------------------------------- #
# Criteria & Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HBondCriteria:
    """Geometric thresholds and parameters governing hydrogen bond detection.

    Attributes
    ----------
    max_angle : float
        Maximum allowable A–D–H angle in degrees (default: 63.0°).
    cutoff_center : float
        Donor–acceptor distance cutoff at 0° angle in Angstroms (default: 3.6 Å).
    cutoff_edge : float
        Donor–acceptor distance cutoff at ``max_angle`` in Angstroms (default: 3.2 Å).
        A value of 0.0 disables interpolation, using a constant ``cutoff_center``.
    power_a : float
        Exponent for the primary power-law interpolation component (default: 1.6).
    power_b : float
        Exponent for the secondary power-law interpolation component (default: 5.0).
    cone : float
        Acceptor lone-pair cone angle in degrees (default: 180.0°).
    exclusion : int
        Topological exclusion bond distance. Pairs separated by this many bonds or
        fewer are excluded (default: 3 bonds, excluding 1-2, 1-3, and 1-4 pairs).
    from_proton : bool
        Whether visualization lines emanate from the proton (True) or donor heavy atom.
    """

    max_angle: float = 63.0
    cutoff_center: float = 3.6
    cutoff_edge: float = 3.2
    power_a: float = 1.6
    power_b: float = 5.0
    cone: float = 180.0
    exclusion: int = 3
    from_proton: bool = True

    @classmethod
    def from_config(cls) -> HBondCriteria:
        """Create criteria populated from the current display configuration."""
        from ..core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

        cfg = _DISPLAY_CONFIG.get("hbond", {}) or {}
        defaults = cls()
        return cls(
            max_angle=float(cfg.get("max_angle", defaults.max_angle)),
            cutoff_center=float(cfg.get("cutoff_center", defaults.cutoff_center)),
            cutoff_edge=float(cfg.get("cutoff_edge", defaults.cutoff_edge)),
            power_a=float(cfg.get("power_a", defaults.power_a)),
            power_b=float(cfg.get("power_b", defaults.power_b)),
            cone=float(cfg.get("cone", defaults.cone)),
            exclusion=int(cfg.get("exclusion", defaults.exclusion)),
            from_proton=bool(cfg.get("from_proton", defaults.from_proton)),
        )

    @property
    def factor_a(self) -> float:
        """Precomputed factor ``0.5 / (max_angle ** power_a)``."""
        return 0.5 / (self.max_angle ** self.power_a)

    @property
    def factor_b(self) -> float:
        """Precomputed factor ``0.5 / (max_angle ** power_b)``."""
        return 0.5 / (self.max_angle ** self.power_b)

    @property
    def cone_dangle(self) -> float:
        """Threshold dot product :math:`\\cos(\\theta_{\\text{cone}} / 2)`."""
        return math.cos(math.pi * 0.5 * self.cone / 180.0)

    @property
    def search_cutoff(self) -> float:
        """Maximum possible donor–acceptor distance across all angles."""
        return max(self.cutoff_center, self.cutoff_edge)


@dataclass(frozen=True)
class HBond:
    """Identified polar contact between a donor and acceptor atom.

    Attributes
    ----------
    donor : int
        Index of the donor heavy atom.
    acceptor : int
        Index of the acceptor atom.
    hydrogen : int or None
        Index of the participating real hydrogen atom, or ``None`` if virtually placed.
    hydrogen_xyz : numpy.ndarray
        3D coordinates of the participating hydrogen (real or virtual).
    distance : float
        Donor-to-acceptor Euclidean distance in Angstroms.
    """

    donor: int
    acceptor: int
    hydrogen: int | None
    hydrogen_xyz: np.ndarray
    distance: float


# --------------------------------------------------------------------------- #
# Chemical Typing & Hybridization
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AtomTyping:
    """Chemical valence, coordination geometry, and donor/acceptor classifications.

    Attributes
    ----------
    valence : numpy.ndarray
        Total expected coordination count (heavy atoms plus hydrogens) per atom.
    geometry : numpy.ndarray
        Inferred hybridization string (``"tetrahedral"``, ``"planar"``, ``"linear"``,
        or ``""`` for undetermined).
    donor : numpy.ndarray
        Boolean array indicating hydrogen bond donor capability.
    acceptor : numpy.ndarray
        Boolean array indicating hydrogen bond acceptor capability.
    templated : numpy.ndarray
        Boolean array indicating whether atom properties were defined by a residue
        template rather than heuristic fallback.
    """

    valence: np.ndarray
    geometry: np.ndarray
    donor: np.ndarray
    acceptor: np.ndarray
    templated: np.ndarray


def _column(atoms: np.ndarray, name: str, fill: str = "") -> np.ndarray:
    """Extract a stripped upper-case string column from a structured array."""
    if name in (atoms.dtype.names or ()):
        return np.char.upper(np.char.strip(np.asarray(atoms[name]).astype(str)))
    return np.full(len(atoms), fill, dtype=object)


def neighbour_lists(n_atoms: int, bond_pairs) -> list[list[int]]:
    """Construct an adjacency list mapping each atom index to its bonded neighbors.

    Parameters
    ----------
    n_atoms : int
        Total number of atoms.
    bond_pairs : array-like or None
        Array of shape ``(M, 2)`` containing bonded atom index pairs.

    Returns
    -------
    list of list of int
        Adjacency list of length ``n_atoms``.
    """
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    if bond_pairs is None:
        return adj
    pairs = np.asarray(bond_pairs, dtype=int)
    if pairs.ndim != 2 or pairs.shape[0] == 0 or pairs.shape[1] < 2:
        return adj
    for u, v in pairs[:, :2]:
        if 0 <= u < n_atoms and 0 <= v < n_atoms and u != v:
            adj[int(u)].append(int(v))
            adj[int(v)].append(int(u))
    return adj


def within_n_bonds(
    a: int, b: int, max_dist: int, neighbours: list[list[int]]
) -> bool:
    """Determine whether atom `b` is within `max_dist` covalent bonds of atom `a`.

    Parameters
    ----------
    a, b : int
        Indices of the two atoms.
    max_dist : int
        Maximum topological distance (number of bonds) to inspect.
    neighbours : list of list of int
        Bond adjacency list.

    Returns
    -------
    bool
        True if the shortest path between `a` and `b` has length <= `max_dist`.
    """
    if max_dist <= 0:
        return False
    # Breadth-first search guarantees visiting shortest graph paths first
    queue = deque([(a, 0)])
    visited = {a}
    while queue:
        curr, dist = queue.popleft()
        if dist >= max_dist:
            continue
        next_dist = dist + 1
        for nbr in neighbours[curr]:
            if nbr == b:
                return True
            if nbr not in visited:
                visited.add(nbr)
                queue.append((nbr, next_dist))
    return False


def atom_geometry_from_angles(
    index: int, xyz: np.ndarray, neighbours: list[list[int]]
) -> str:
    """Infer local coordination geometry from empirical bond angles.

    Evaluates the geometric arrangement of bonded neighbors:
    * 4 neighbors: Tetrahedral geometry.
    * 3 neighbors: Trigonal planar if the normals of the three adjacent bond
      planes show high mutual correlation (average dot product > 0.75),
      otherwise tetrahedral/pyramidal.
    * 2 neighbors: Linear if the bond vectors directly oppose each other
      (dot product < -0.75), otherwise undetermined.
    * < 2 neighbors: Undetermined from coordinates alone.

    Parameters
    ----------
    index : int
        Atom index to evaluate.
    xyz : (N, 3) numpy.ndarray
        Cartesian coordinate array.
    neighbours : list of list of int
        Bond adjacency list.

    Returns
    -------
    str
        One of ``"tetrahedral"``, ``"planar"``, ``"linear"``, or ``""``.
    """
    nbrs = neighbours[index]
    nn = len(nbrs)
    if nn == 4:
        return TETRAHEDRAL

    origin = xyz[index]
    if nn == 3:
        bonds = xyz[nbrs] - origin
        normals = np.array([
            np.cross(bonds[0], bonds[1]),
            np.cross(bonds[1], bonds[2]),
            np.cross(bonds[2], bonds[0]),
        ])
        mags = np.linalg.norm(normals, axis=1)
        if np.any(mags < _EPS):
            return TETRAHEDRAL
        normals = normals / mags[:, None]
        mean_correlation = float(
            normals[0] @ normals[1] + normals[1] @ normals[2] + normals[2] @ normals[0]
        ) / 3.0
        return PLANAR if mean_correlation > 0.75 else TETRAHEDRAL

    if nn == 2:
        bonds = xyz[nbrs] - origin
        mags = np.linalg.norm(bonds, axis=1)
        if np.any(mags < _EPS):
            return ""
        bonds = bonds / mags[:, None]
        if float(bonds[0] @ bonds[1]) < -0.75:
            return LINEAR

    return ""


def type_atoms(atoms: np.ndarray, bond_pairs) -> AtomTyping:
    """Assign expected valence, geometry, and donor/acceptor roles to every atom.

    Parameters
    ----------
    atoms : numpy.ndarray
        Structured array containing atomic information (requires ``xyz``, plus
        ``atom_name``/``element``, ``res_name``, and optional ``charge``).
    bond_pairs : array-like or None
        Bonded atom pairs.

    Returns
    -------
    AtomTyping
        Parallel classification arrays for all atoms.
    """
    n = len(atoms)
    xyz = np.asarray(atoms["xyz"], dtype=float)
    names = _column(atoms, "atom_name")
    res_names = _column(atoms, "res_name")
    elements = _column(atoms, "element")
    if "element" not in (atoms.dtype.names or ()):
        elements = np.array([str(x)[:1] for x in names])

    charges = (
        np.asarray(atoms["charge"], dtype=float)
        if "charge" in (atoms.dtype.names or ())
        else np.zeros(n)
    )

    neighbours = neighbour_lists(n, bond_pairs)
    is_h = np.isin(elements, ("H", "D"))

    valence = np.zeros(n, dtype=int)
    geometry = np.empty(n, dtype=object)
    geometry[:] = ""
    donor = np.zeros(n, dtype=bool)
    acceptor = np.zeros(n, dtype=bool)
    templated = np.zeros(n, dtype=bool)

    for i in range(n):
        elem = str(elements[i])
        nbrs = neighbours[i]
        nn = len(nbrs)
        n_explicit_h = int(sum(1 for j in nbrs if is_h[j]))

        template = RESIDUE_TEMPLATES.get(str(res_names[i]))
        entry = template.get(str(names[i])) if template else None

        if is_h[i]:
            # Hydrogens are terminal bond partners; marked templated if in standard residue
            templated[i] = template is not None
            valence[i] = 1
            continue

        if entry is not None:
            templated[i] = True
            n_template_h, geom = entry
            heavy_count = nn - n_explicit_h
            effective_h = max(n_template_h, n_explicit_h)
            valence[i] = heavy_count + effective_h
            geometry[i] = geom
            has_hydrogen = effective_h > 0
        else:
            expected = EXPECTED_VALENCE.get(elem, 0)
            valence[i] = max(expected, nn)
            geom = atom_geometry_from_angles(i, xyz, neighbours)
            if not geom:
                geom = _LONELY_GEOM.get(elem, TETRAHEDRAL)
            geometry[i] = geom
            has_hydrogen = (nn < valence[i]) or (n_explicit_h > 0)

        # Coordinate-covalent donor cations
        if elem in DONOR_METALS and elem not in ("C", "N", "O"):
            donor[i] = True
            continue

        if elem == "N":
            if has_hydrogen:
                donor[i] = True
            elif charges[i] <= 0 and geometry[i] == PLANAR and (nn - n_explicit_h) < 3:
                # Planar nitrogen with an open coordination site (e.g. unprotonated histidine ring N)
                acceptor[i] = True
        elif elem == "O":
            if charges[i] <= 0:
                acceptor[i] = True
            if has_hydrogen:
                donor[i] = True

    return AtomTyping(
        valence=valence,
        geometry=geometry,
        donor=donor,
        acceptor=acceptor,
        templated=templated,
    )


# --------------------------------------------------------------------------- #
# Directional Vector Geometry & Virtual Proton Placement
# --------------------------------------------------------------------------- #
def _unit(v: np.ndarray) -> np.ndarray:
    """Return a normalized 3D unit vector, or a zero vector if norm <= epsilon."""
    norm = float(np.linalg.norm(v))
    if norm <= _EPS:
        return np.zeros(3)
    return np.asarray(v, dtype=float) / norm


def _open_valence_vector(
    index: int,
    seek: np.ndarray,
    xyz: np.ndarray,
    neighbours: list[list[int]],
    geometry: np.ndarray,
) -> np.ndarray | None:
    """Compute the displacement vector for an implicit proton along an open valence.

    Parameters
    ----------
    index : int
        Donor atom index.
    seek : (3,) numpy.ndarray
        Direction towards the target acceptor atom (unnormalized vector).
    xyz : (N, 3) numpy.ndarray
        Cartesian coordinates.
    neighbours : list of list of int
        Bond adjacency list.
    geometry : numpy.ndarray
        Per-atom geometry classifications.

    Returns
    -------
    numpy.ndarray or None
        Displacement vector from the donor to the virtual proton position, or None
        if no open valence is geometrically accessible.
    """
    origin = xyz[index]
    occ: list[np.ndarray] = []
    for nbr in neighbours[index]:
        d = _unit(xyz[nbr] - origin)
        if np.any(d):
            occ.append(d)
        if len(occ) == 4:
            break

    geom = str(geometry[index])
    if not occ or len(occ) > 4 or not geom:
        # Isolated atom (e.g. water oxygen): aim virtual proton directly towards acceptor
        return np.asarray(seek, dtype=float)

    if len(occ) == 1:
        u = occ[0]
        # Project seek onto plane perpendicular to existing bond u
        z = _unit(np.cross(np.cross(u, seek), u))
        if geom == TETRAHEDRAL:
            # Tetrahedral angle 109.5°: cos(109.5°) ≈ -0.334, sin(109.5°) ≈ 0.943
            return -0.334 * u + 0.943 * z
        if geom == PLANAR:
            # Trigonal planar angle 120°: cos(120°) = -0.5, sin(120°) = sqrt(3)/2 ≈ 0.866
            return -0.500 * u + 0.866 * z
        if geom == LINEAR:
            return -u
        return None

    if len(occ) == 2:
        t = occ[0] + occ[1]
        if geom == TETRAHEDRAL:
            # Perpendicular to bond plane bisector, oriented towards seek
            z = _unit(np.cross(np.cross(t, occ[0]), t))
            if float(z @ seek) < 0.0:
                z = -z
            return -t + 1.41 * z
        if geom == PLANAR:
            # Opposes the sum of the two 120° bonds
            return -t
        return None

    if len(occ) == 3:
        if geom == TETRAHEDRAL:
            # Opposes the tripod formed by the three bonds
            return -(occ[0] + occ[1] + occ[2])
        return None

    return None


def _best_donor_h(
    donor_index: int,
    seek: np.ndarray,
    xyz: np.ndarray,
    neighbours: list[list[int]],
    typing: AtomTyping,
    is_h: np.ndarray,
) -> tuple[np.ndarray, int | None] | None:
    """Identify the optimal proton coordinate (real or virtual) for a donor.

    Explicit protons take priority over virtual placements. Among multiple real
    protons, the one with the highest alignment with the target vector ``seek``
    is selected.

    Returns
    -------
    tuple of (numpy.ndarray, int or None) or None
        ``(proton_xyz, hydrogen_atom_index)``, where index is ``None`` for virtual.
    """
    origin = xyz[donor_index]
    best_pos: np.ndarray | None = None
    best_alignment = 0.0
    h_real_idx: int | None = None

    # Check open valence placement
    nn = len(neighbours[donor_index])
    if nn < int(typing.valence[donor_index]) or bool(typing.donor[donor_index]):
        disp = _open_valence_vector(
            donor_index, seek, xyz, neighbours, typing.geometry
        )
        if disp is not None:
            best_alignment = float(np.dot(disp, seek))
            best_pos = origin + disp

    # Explicit protons take absolute priority
    for nbr in neighbours[donor_index]:
        if not is_h[nbr]:
            continue
        h_pos = xyz[nbr]
        alignment = float(np.dot(_unit(h_pos - origin), seek))
        if best_pos is None or h_real_idx is None or best_alignment < alignment:
            best_pos = h_pos
            best_alignment = alignment
            h_real_idx = int(nbr)

    if best_pos is None:
        return None
    return best_pos, h_real_idx


def _avg_hbond_vector(
    index: int,
    incoming: np.ndarray,
    xyz: np.ndarray,
    neighbours: list[list[int]],
    typing: AtomTyping,
    elements: np.ndarray,
    is_h: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Estimate the acceptor's lone-pair direction vector.

    Constructed from the average outward-pointing unit vector from all bonded
    neighbors. For rotatable single-neighbor acceptors (such as hydroxyl oxygen
    or planar nitrogen), tilts the lone-pair orientation towards the incoming
    hydrogen.

    Returns
    -------
    tuple of (float, numpy.ndarray)
        ``(strength, direction_vector)``.
    """
    atom_pos = xyz[index]
    elem = str(elements[index])
    is_planar = str(typing.geometry[index]) == PLANAR

    acc_vec = np.zeros(3)
    count = 0
    for nbr in neighbours[index]:
        # Exclude protons from acceptor lone-pair orientation, except for oxygen
        if is_h[nbr] and elem != "O":
            continue
        outward = _unit(atom_pos - xyz[nbr])
        if np.any(outward):
            acc_vec += outward
            count += 1

    if not count:
        return 0.0, acc_vec

    strength = float(np.linalg.norm(acc_vec)) / count
    norm_vec = _unit(acc_vec)

    # Rotatable acceptor adjustment
    if count == 1 and abs(float(np.dot(norm_vec, incoming))) < 0.99:
        if (elem == "O" and not is_planar) or (elem == "N" and is_planar):
            v_perp = _unit(incoming - norm_vec * float(np.dot(incoming, norm_vec)))
            norm_vec = _unit(norm_vec - (0.333644 * norm_vec + 0.942699 * v_perp))

    return strength, norm_vec


# --------------------------------------------------------------------------- #
# Geometric Validation
# --------------------------------------------------------------------------- #
def _test_hbond(
    don_to_acc: np.ndarray,
    don_to_h: np.ndarray,
    h_to_acc: np.ndarray,
    acc_plane: np.ndarray | None,
    hbc: HBondCriteria,
) -> bool:
    """Evaluate whether a candidate donor–proton–acceptor triad satisfies criteria."""
    # 1. Acceptor lone-pair cone check
    if acc_plane is not None:
        n_h_to_acc = _unit(h_to_acc)
        n_acc_plane = _unit(acc_plane)
        if float(np.dot(n_h_to_acc, n_acc_plane)) > -hbc.cone_dangle:
            return False

    # 2. A–D–H angle directionality check
    n_don_to_h = _unit(don_to_h)
    n_don_to_acc = _unit(don_to_acc)
    cos_angle = float(np.dot(n_don_to_h, n_don_to_acc))
    if 0.0 < cos_angle < 1.0:
        angle = math.degrees(math.acos(cos_angle))
    elif cos_angle >= 1.0:
        angle = 0.0
    else:
        # Angles at or behind right angle rejected
        angle = 90.0

    if angle > hbc.max_angle:
        return False

    # 3. Adaptive sliding distance cutoff
    if hbc.cutoff_edge != 0.0:
        curve = (
            (angle ** hbc.power_a) * hbc.factor_a
            + (angle ** hbc.power_b) * hbc.factor_b
        )
        cutoff = hbc.cutoff_edge * curve + hbc.cutoff_center * (1.0 - curve)
    else:
        cutoff = hbc.cutoff_center

    # 4. Donor–acceptor distance constraint
    return float(np.linalg.norm(don_to_acc)) <= cutoff


def _check_pair(
    don: int,
    acc: int,
    xyz: np.ndarray,
    neighbours: list[list[int]],
    typing: AtomTyping,
    elements: np.ndarray,
    is_h: np.ndarray,
    hbc: HBondCriteria,
) -> HBond | None:
    """Check a directional pair (donor -> acceptor) against hydrogen bond criteria."""
    if not (typing.donor[don] and typing.acceptor[acc]):
        return None

    don_pos = xyz[don]
    acc_pos = xyz[acc]
    don_to_acc = acc_pos - don_pos

    best_h = _best_donor_h(don, don_to_acc, xyz, neighbours, typing, is_h)
    if best_h is None:
        return None
    h_pos, h_atom_idx = best_h

    don_to_h = h_pos - don_pos
    h_to_acc = acc_pos - h_pos

    strength, plane_vec = _avg_hbond_vector(
        acc, h_to_acc, xyz, neighbours, typing, elements, is_h
    )
    acc_plane = plane_vec if strength > 0.1 else None

    if not _test_hbond(don_to_acc, don_to_h, h_to_acc, acc_plane, hbc):
        return None

    return HBond(
        donor=don,
        acceptor=acc,
        hydrogen=h_atom_idx,
        hydrogen_xyz=h_pos,
        distance=float(np.linalg.norm(don_to_acc)),
    )


# --------------------------------------------------------------------------- #
# Primary Finder
# --------------------------------------------------------------------------- #
def find_hydrogen_bonds(
    atoms: np.ndarray,
    bond_pairs,
    mask_a: np.ndarray | None = None,
    mask_b: np.ndarray | None = None,
    criteria: HBondCriteria | None = None,
    cutoff: float | None = None,
    typing: AtomTyping | None = None,
) -> list[HBond]:
    """Identify every polar contact / hydrogen bond between two atom selections.

    Pairs are evaluated symmetrically in both donor/acceptor orientations.

    Parameters
    ----------
    atoms : numpy.ndarray
        Structured atom coordinate array.
    bond_pairs : array-like or None
        Bonded atom pairs.
    mask_a, mask_b : numpy.ndarray, optional
        Boolean masks selecting atoms on side A and side B. Default to all atoms.
    criteria : HBondCriteria, optional
        Geometric thresholds and tolerances. Defaults to live configuration.
    cutoff : float, optional
        Upper bound search distance override. If negative or None, uses criteria default.
    typing : AtomTyping, optional
        Precomputed atom typing to bypass recalculation.

    Returns
    -------
    list of HBond
        Sorted list of discovered hydrogen bonds ordered by donor, then acceptor.
    """
    n = len(atoms)
    if n == 0:
        return []

    hbc = criteria or HBondCriteria.from_config()
    atom_typing = typing or type_atoms(atoms, bond_pairs)

    xyz = np.asarray(atoms["xyz"], dtype=float)
    elements = _column(atoms, "element")
    if "element" not in (atoms.dtype.names or ()):
        elements = np.array([str(x)[:1] for x in _column(atoms, "atom_name")])
    is_h = np.isin(elements, ("H", "D"))
    neighbours = neighbour_lists(n, bond_pairs)

    mask_a = (
        np.ones(n, dtype=bool) if mask_a is None else np.asarray(mask_a, dtype=bool)
    )
    mask_b = (
        np.ones(n, dtype=bool) if mask_b is None else np.asarray(mask_b, dtype=bool)
    )

    search_dist = (
        hbc.search_cutoff if cutoff is None or cutoff < 0 else float(cutoff)
    )

    # Restrict spatial query to polar heavy atoms (donors or acceptors)
    polar = (atom_typing.donor | atom_typing.acceptor) & ~is_h
    side_a = np.nonzero(mask_a & polar)[0]
    side_b = np.nonzero(mask_b & polar)[0]
    if not side_a.size or not side_b.size:
        return []

    from ..geometry.neighbors import ball_lists  # noqa: PLC0415

    near = ball_lists(xyz[side_a], xyz[side_b], search_dist)
    found: dict[tuple[int, int], HBond] = {}

    for local_a, atom_a in enumerate(side_a):
        for local_b in near[local_a]:
            atom_b = int(side_b[local_b])
            if atom_a == atom_b:
                continue

            # Ensure symmetric selection pairs are visited once in canonical index order
            if mask_a[atom_b] and mask_b[atom_a] and atom_b < atom_a:
                continue

            pair_key = (min(int(atom_a), atom_b), max(int(atom_a), atom_b))
            if pair_key in found:
                continue

            # Topological distance exclusion (covalent neighbours)
            if hbc.exclusion and within_n_bonds(
                int(atom_a), atom_b, hbc.exclusion, neighbours
            ):
                continue

            # Test atom_a donating to atom_b, then fallback to atom_b donating to atom_a
            bond = _check_pair(
                int(atom_a), atom_b, xyz, neighbours, atom_typing, elements, is_h, hbc
            )
            if bond is None:
                bond = _check_pair(
                    atom_b, int(atom_a), xyz, neighbours, atom_typing, elements, is_h, hbc
                )
            if bond is not None:
                found[pair_key] = bond

    return sorted(found.values(), key=lambda b: (b.donor, b.acceptor))
