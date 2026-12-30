"""Non-covalent interaction detectors: salt bridges, halogen bonds, and pi interactions.

This module provides detection routines for electrostatic salt bridges,
directional halogen bonds, aromatic pi-pi stacking (face-to-face and edge-to-face),
and pi-cation interactions in biomolecular structures.

Clean-room reimplementation for MIT relicensing.
Behavioral specification derived from test contracts and published chemical
literature. All data tables represent published IUPAC/wwPDB physical constants
and nomenclature rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .hbonds import _column, neighbour_lists, type_atoms

__all__ = [
    "HalogenBondCriteria",
    "SaltBridgeCriteria",
    "PiCriteria",
    "Interaction",
    "PDB_FORMAL_CHARGES",
    "HALOGENS",
    "formal_charges",
    "find_rings",
    "find_salt_bridges",
    "find_halogen_bonds",
    "find_pi_interactions",
]

# --------------------------------------------------------------------------- #
# Published Physical & Chemical Data Tables
# Primary sources:
# - IUPAC Compendium of Chemical Terminology & Periodic Table (Group 17 Halogens)
# - wwPDB Chemical Component Dictionary & PDB exchange dictionary standards
# - Standard biochemical protonation states at physiological pH (~7.4)
# --------------------------------------------------------------------------- #

#: Halogen elements considered for halogen bonding (Group 17, IUPAC).
HALOGENS: frozenset[str] = frozenset({"F", "CL", "BR", "I", "AT"})

#: Mapping of (residue_name, atom_name) -> formal charge.
#: Sources: wwPDB Chemical Component Dictionary and standard macromolecular
#: charge accounting at neutral pH:
#: - Carboxylates carry a net -1 formal charge assigned to a single terminal oxygen
#:   (OD2 in ASP, OE2 in GLU, OXT for C-terminal residue carboxylates) to prevent
#:   double-counting symmetric salt bridges.
#: - Guanidinium groups carry a net +1 formal charge assigned to NH1, with NH2
#:   explicitly set to 0.
#: - Lysine amino group (NZ) carries +1 formal charge.
#: - Histidine imidazole is neutral at neutral pH by default; protonated histidinium
#:   forms with both ND1 and NE2 protonated are designated by residue names
#:   HIP, HISP, or HISH with +1 formal charge assigned to ND1.
PDB_FORMAL_CHARGES: dict[tuple[str, str], int] = {
    # C-terminal carboxylate on any amino acid residue
    ("", "OXT"): -1,
    # Arginine guanidinium
    ("ARG", "NH1"): +1,
    ("ARG", "NH2"): 0,
    ("ARGP", "NH1"): +1,
    ("ARGP", "NH2"): 0,
    # Aspartate carboxylate
    ("ASP", "OD2"): -1,
    ("ASPM", "OD2"): -1,
    # Glutamate carboxylate
    ("GLU", "OE2"): -1,
    ("GLUM", "OE2"): -1,
    # Lysine ammonium
    ("LYS", "NZ"): +1,
    ("LYSP", "NZ"): +1,
    # Protonated histidine (histidinium cation)
    ("HIP", "ND1"): +1,
    ("HISP", "ND1"): +1,
    ("HISH", "ND1"): +1,
}

#: Nucleic acid residue names with phosphate diester backbones carrying a -1 formal charge
#: on non-bridging phosphate oxygens (OP2 / O2P).
_NUCLEOTIDES: frozenset[str] = frozenset(
    {"A", "C", "G", "T", "U", "I", "DA", "DC", "DG", "DT", "DU", "DI"}
)
_PHOSPHATE_OXYGENS: tuple[str, str] = ("OP2", "O2P")


# --------------------------------------------------------------------------- #
# Criteria Dataclasses
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SaltBridgeCriteria:
    """Geometric criteria for salt bridge detection.

    Attributes
    ----------
    distance : float
        Maximum interatomic distance in Angstroms between oppositely charged
        heavy atoms (default 5.0 A; e.g. Barlow & Thornton, J. Mol. Biol. 1983).
    """

    distance: float = 5.0


@dataclass(frozen=True)
class HalogenBondCriteria:
    """Geometric criteria for halogen bond detection.

    Attributes
    ----------
    distance : float
        Maximum distance between halogen X and partner atom (default 3.5 A).
    as_donor_min_donor_angle : float
        Minimum D-X...A angle in degrees when halogen acts as donor (default 140.0 deg,
        reflecting sigma-hole directionality; Auffinger et al., PNAS 2004).
    as_donor_min_acceptor_angle : float
        Minimum X...A-B angle in degrees when halogen acts as donor (default 90.0 deg).
    as_acceptor_min_donor_angle : float
        Minimum D-H...X angle in degrees when halogen acts as acceptor (default 120.0 deg).
    as_acceptor_min_acceptor_angle : float
        Minimum H...X-B angle in degrees when halogen acts as acceptor (default 90.0 deg).
    as_acceptor_max_acceptor_angle : float
        Maximum H...X-B angle in degrees when halogen acts as acceptor (default 170.0 deg,
        bounding side-on lone-pair acceptance away from the electropositive sigma-hole).
    """

    distance: float = 3.5
    as_donor_min_donor_angle: float = 140.0
    as_donor_min_acceptor_angle: float = 90.0
    as_acceptor_min_donor_angle: float = 120.0
    as_acceptor_min_acceptor_angle: float = 90.0
    as_acceptor_max_acceptor_angle: float = 170.0


@dataclass(frozen=True)
class PiCriteria:
    """Geometric criteria for aromatic pi-pi and pi-cation interactions.

    Attributes
    ----------
    ring_alignment_max_angle : float
        Maximum angle in degrees between ring normal and inter-centroid vector
        for collinearity rejection (default 40.0 deg; two coplanar rings side-by-side
        are rejected when both normals are > 40 deg from the centroid line).
    face_to_face_max_distance : float
        Maximum centroid separation for parallel face-to-face stacking (default 4.4 A).
    face_to_face_max_angle : float
        Maximum angle between normals for parallel stacking (default 30.0 deg).
    edge_to_face_max_distance : float
        Maximum centroid separation for T-shaped edge-to-face stacking (default 5.5 A).
    edge_to_face_min_angle : float
        Minimum angle between normals for T-shaped edge-to-face stacking (default 60.0 deg).
    cation_max_distance : float
        Maximum distance between ring centroid and cation (default 6.6 A).
    cation_max_angle : float
        Maximum angle between ring normal and centroid-to-cation vector (default 30.0 deg).
    max_ring_size : int
        Maximum number of atoms in an aromatic ring (default 7).
    """

    ring_alignment_max_angle: float = 40.0
    face_to_face_max_distance: float = 4.4
    face_to_face_max_angle: float = 30.0
    edge_to_face_max_distance: float = 5.5
    edge_to_face_min_angle: float = 60.0
    cation_max_distance: float = 6.6
    cation_max_angle: float = 30.0
    max_ring_size: int = 7


@dataclass(frozen=True)
class Interaction:
    """Detected non-covalent interaction representation.

    Attributes
    ----------
    kind : str
        Type of interaction: ``"salt-bridge"``, ``"halogen-bond"``,
        ``"face-to-face"``, ``"edge-to-face"``, or ``"pi-cation"``.
    start : numpy.ndarray
        Coordinates of the start point (atom position or ring centroid).
    end : numpy.ndarray
        Coordinates of the end point (atom position or ring centroid).
    i : int
        First atom index, or -1 if the start point is a ring centroid.
    j : int
        Second atom index, or -1 if the end point is a ring centroid.
    distance : float
        Euclidean distance between start and end in Angstroms.
    """

    kind: str
    start: np.ndarray
    end: np.ndarray
    i: int
    j: int
    distance: float


# --------------------------------------------------------------------------- #
# Vector Geometry Helpers
# --------------------------------------------------------------------------- #

def _acute_angle(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Compute the acute angle in degrees between two 3D vectors, in [0, 90].

    Since ring normal axes are undirected lines, angles theta and 180 - theta
    represent the same relative orientation.
    """
    len1 = float(np.linalg.norm(vec1))
    len2 = float(np.linalg.norm(vec2))
    if len1 < 1e-9 or len2 < 1e-9:
        return 90.0
    cos_val = abs(float(np.dot(vec1, vec2)) / (len1 * len2))
    return math.degrees(math.acos(min(1.0, cos_val)))


def _angle_degrees(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Compute the standard angle in degrees between two 3D vectors, in [0, 180]."""
    len1 = float(np.linalg.norm(vec1))
    len2 = float(np.linalg.norm(vec2))
    if len1 < 1e-9 or len2 < 1e-9:
        return 0.0
    cos_val = float(np.dot(vec1, vec2)) / (len1 * len2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_val))))


def _ring_centre_and_normal(
    ring: Sequence[int], xyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate the geometric centroid and surface normal for a ring.

    Parameters
    ----------
    ring : sequence of int
        Atom indices forming the ring.
    xyz : numpy.ndarray
        (N, 3) coordinate array.

    Returns
    -------
    centre : numpy.ndarray
        (3,) ring centroid.
    normal : numpy.ndarray
        (3,) unit normal vector (calculated from the first three ring atoms).
    """
    coords = xyz[list(ring)]
    centre = coords.mean(axis=0)
    normal = np.zeros(3, dtype=float)
    if len(ring) >= 3:
        v01 = coords[1] - coords[0]
        v12 = coords[2] - coords[1]
        cross = np.cross(v01, v12)
        norm = float(np.linalg.norm(cross))
        if norm > 1e-9:
            normal = cross / norm
    return centre, normal


# --------------------------------------------------------------------------- #
# Public Detection API
# --------------------------------------------------------------------------- #

# ===========================================================================
# BEHAVIOURAL SPECIFICATION: formal_charges
# ---------------------------------------------------------------------------
# Contract:
# - Input: structured numpy array `atoms` containing `res_name` and `atom_name`,
#   with optional explicit charge fields (`formal_charge` or `charge`).
# - Output: 1D int array of length len(atoms) giving formal charge per atom.
# - Explicit charges: If an explicit charge column exists and contains finite,
#   non-zero values, these override table-derived charges.
# - Table lookup: Uncharged/unspecified atoms look up (res_name, atom_name),
#   then ("", atom_name) in PDB_FORMAL_CHARGES.
# - Nucleic acid phosphates: Phosphate oxygens (OP2, O2P) of standard nucleotides
#   receive a formal charge of -1.
# - Neutral defaults: Atoms not matching any rule remain 0 (neutral).
# ===========================================================================
def formal_charges(atoms: np.ndarray) -> np.ndarray:
    """Determine per-atom formal charges from explicit fields or chemical nomenclature.

    Parameters
    ----------
    atoms : numpy.ndarray
        Structured array containing at least ``res_name`` and ``atom_name`` columns,
        and optionally ``formal_charge`` or ``charge``.

    Returns
    -------
    numpy.ndarray
        1D array of integers giving each atom's formal charge.
    """
    num_atoms = len(atoms)
    charges = np.zeros(num_atoms, dtype=int)
    field_names = atoms.dtype.names or ()

    # Check for explicit charge data in input array
    explicit_vals = None
    for col in ("formal_charge", "charge"):
        if col in field_names:
            try:
                explicit_vals = np.asarray(atoms[col], dtype=float)
            except (TypeError, ValueError):
                explicit_vals = None
            break

    res_names = _column(atoms, "res_name")
    atom_names = _column(atoms, "atom_name")

    for idx in range(num_atoms):
        res = str(res_names[idx])
        atom = str(atom_names[idx])
        chg = PDB_FORMAL_CHARGES.get((res, atom))
        if chg is None:
            chg = PDB_FORMAL_CHARGES.get(("", atom))
        if chg is None and res in _NUCLEOTIDES and atom in _PHOSPHATE_OXYGENS:
            chg = -1
        if chg is not None:
            charges[idx] = chg

    if explicit_vals is not None:
        valid_mask = np.isfinite(explicit_vals) & (np.abs(explicit_vals) > 1e-9)
        charges[valid_mask] = np.rint(explicit_vals[valid_mask]).astype(int)

    return charges


# ===========================================================================
# BEHAVIOURAL SPECIFICATION: find_rings
# ---------------------------------------------------------------------------
# Contract:
# - Input: n_atoms integer count, bond_pairs graph edges, optional include mask,
#   max_size integer cycle limit (default 7).
# - Output: list of sorted lists of atom indices, one per detected simple ring,
#   ordered lexicographically without duplicates.
# - Filtering: Only atoms where include[atom] is True may participate in rings.
# - Enumeration: Explores simple graph cycles from length 3 up to max_size.
# ===========================================================================
def find_rings(
    n_atoms: int,
    bond_pairs,
    *,
    include: np.ndarray | None = None,
    max_size: int = 7,
) -> list[list[int]]:
    """Enumerate all simple rings up to ``max_size`` in the molecular graph.

    Parameters
    ----------
    n_atoms : int
        Total number of atoms.
    bond_pairs : array-like
        List or array of (i, j) covalent bonds.
    include : numpy.ndarray, optional
        Boolean mask of allowed atoms (e.g. planar atoms).
    max_size : int, optional
        Maximum ring size to detect (default 7).

    Returns
    -------
    list of list of int
        Unique detected rings, each represented as an ascending list of atom
        indices, sorted lexicographically.
    """
    adj = neighbour_lists(n_atoms, bond_pairs)
    allowed = (
        np.ones(n_atoms, dtype=bool)
        if include is None
        else np.asarray(include, dtype=bool)
    )
    detected_rings: set[tuple[int, ...]] = set()

    for root in range(n_atoms):
        if not allowed[root] or len(adj[root]) < 2:
            continue

        # DFS traversal starting from root. Restricting search to nodes >= root
        # guarantees each cycle is explored from its minimum index, preventing
        # duplicate rotational/reverse cycle generation.
        stack: list[tuple[int, list[int]]] = [(root, [root])]
        while stack:
            curr_atom, path = stack.pop()
            for neighbor in adj[curr_atom]:
                if neighbor == root and len(path) >= 3:
                    detected_rings.add(tuple(sorted(path)))
                    continue
                if neighbor <= root or neighbor in path or not allowed[neighbor]:
                    continue
                if len(path) < max_size:
                    stack.append((neighbor, path + [neighbor]))

    return [list(r) for r in sorted(detected_rings)]


# ===========================================================================
# BEHAVIOURAL SPECIFICATION: find_salt_bridges
# ---------------------------------------------------------------------------
# Contract:
# - Input: atoms array, selection masks mask1 and mask2, optional precomputed
#   charges, optional criteria (SaltBridgeCriteria, default distance 5.0 A).
# - Output: list of Interaction instances (kind="salt-bridge").
# - Heavy atom requirement: Excludes hydrogen atoms (element != "H").
# - Charge requirement: Pair must have opposite non-zero formal charges
#   (charges[i] * charges[j] < 0).
# - Distance requirement: Distance between atoms <= criteria.distance.
# - Selection filter: One atom must match mask1 and the other mask2
#   ((mask1[i] and mask2[j]) or (mask2[i] and mask1[j])).
# ===========================================================================
def find_salt_bridges(
    atoms: np.ndarray,
    mask1: np.ndarray | None = None,
    mask2: np.ndarray | None = None,
    *,
    charges: np.ndarray | None = None,
    criteria: SaltBridgeCriteria | None = None,
) -> list[Interaction]:
    """Identify salt bridge interactions between oppositely charged heavy atoms.

    Parameters
    ----------
    atoms : numpy.ndarray
        Structured atom array with ``xyz`` and ``element``.
    mask1, mask2 : numpy.ndarray, optional
        Boolean selection masks. None selects all atoms.
    charges : numpy.ndarray, optional
        Precomputed formal charges. Defaults to :func:`formal_charges(atoms)`.
    criteria : SaltBridgeCriteria, optional
        Distance threshold criteria (default 5.0 A).

    Returns
    -------
    list of Interaction
        Detected salt bridges with ``kind="salt-bridge"``.
    """
    criteria = criteria or SaltBridgeCriteria()
    xyz = np.asarray(atoms["xyz"], dtype=float)
    n = len(atoms)

    if charges is None:
        charges = formal_charges(atoms)

    elements = _column(atoms, "element")
    side1 = np.ones(n, dtype=bool) if mask1 is None else np.asarray(mask1, bool)
    side2 = np.ones(n, dtype=bool) if mask2 is None else np.asarray(mask2, bool)

    heavy = elements != "H"
    pos_indices = np.nonzero((charges > 0) & heavy)[0]
    neg_indices = np.nonzero((charges < 0) & heavy)[0]

    if not len(pos_indices) or not len(neg_indices):
        return []

    results: list[Interaction] = []
    cutoff = float(criteria.distance)

    for p in pos_indices:
        deltas = xyz[neg_indices] - xyz[p]
        dists = np.linalg.norm(deltas, axis=1)
        close_mask = dists <= cutoff

        for q, dist in zip(neg_indices[close_mask], dists[close_mask]):
            if (side1[p] and side2[q]) or (side2[p] and side1[q]):
                results.append(
                    Interaction(
                        kind="salt-bridge",
                        start=xyz[p],
                        end=xyz[q],
                        i=int(p),
                        j=int(q),
                        distance=float(dist),
                    )
                )

    return results


# ===========================================================================
# BEHAVIOURAL SPECIFICATION: find_halogen_bonds
# ---------------------------------------------------------------------------
# Contract:
# - Input: atoms array, bond_pairs, masks mask1/mask2, optional criteria.
# - Output: list of Interaction instances (kind="halogen-bond").
# - Halogen criteria:
#   * Halogen donating (D-X...A-B): D-X...A angle >= as_donor_min_donor_angle (140 deg),
#     and X...A-B angle >= as_donor_min_acceptor_angle (90 deg) for partner neighbor B.
#   * Halogen accepting (D-H...X-B): D-H...X angle >= as_acceptor_min_donor_angle (120 deg),
#     and H...X-B angle in [as_acceptor_min_acceptor_angle, as_acceptor_max_acceptor_angle]
#     (90 to 170 deg).
# - Distance: 0.001 < dist <= criteria.distance (3.5 A).
# ===========================================================================
def find_halogen_bonds(
    atoms: np.ndarray,
    bond_pairs,
    mask1: np.ndarray | None = None,
    mask2: np.ndarray | None = None,
    *,
    criteria: HalogenBondCriteria | None = None,
) -> list[Interaction]:
    """Identify directional halogen bonds where halogens act as donors or acceptors.

    Parameters
    ----------
    atoms : numpy.ndarray
        Structured atom array with ``xyz`` and ``element``.
    bond_pairs : array-like
        Bonded atom pairs.
    mask1, mask2 : numpy.ndarray, optional
        Selection masks.
    criteria : HalogenBondCriteria, optional
        Distance and angular cutoff criteria.

    Returns
    -------
    list of Interaction
        Detected halogen bonds with ``kind="halogen-bond"``.
    """
    criteria = criteria or HalogenBondCriteria()
    xyz = np.asarray(atoms["xyz"], dtype=float)
    n = len(atoms)
    elements = _column(atoms, "element")
    adj = neighbour_lists(n, bond_pairs)
    typing = type_atoms(atoms, bond_pairs)

    side1 = np.ones(n, dtype=bool) if mask1 is None else np.asarray(mask1, bool)
    side2 = np.ones(n, dtype=bool) if mask2 is None else np.asarray(mask2, bool)

    halogen_indices = np.nonzero(np.isin(elements, list(HALOGENS)))[0]
    if not len(halogen_indices):
        return []

    cutoff = float(criteria.distance)
    results: list[Interaction] = []
    registered_pairs: set[tuple[int, int]] = set()

    for hal in halogen_indices:
        hal_neighbors = adj[int(hal)]
        if not hal_neighbors:
            continue
        d_atom = hal_neighbors[0]

        deltas = xyz - xyz[hal]
        distances = np.linalg.norm(deltas, axis=1)
        candidates = np.nonzero((distances <= cutoff) & (distances > 1e-3))[0]

        for target in candidates:
            target = int(target)
            if target == int(hal) or target in hal_neighbors:
                continue
            if not ((side1[hal] and side2[target]) or (side2[hal] and side1[target])):
                continue

            pair_key = (min(int(hal), target), max(int(hal), target))
            if pair_key in registered_pairs:
                continue

            is_halogen_bond = False

            # Case 1: Halogen acts as donor (D-X···A-B)
            if typing.acceptor[target]:
                v_x_a = xyz[target] - xyz[hal]     # vector X -> A
                v_x_d = xyz[d_atom] - xyz[hal]    # vector X -> D
                donor_ang = _angle_degrees(v_x_a, v_x_d)
                if donor_ang >= criteria.as_donor_min_donor_angle:
                    target_neighbors = adj[target] or []
                    for b_atom in target_neighbors:
                        v_b_a = xyz[target] - xyz[b_atom]  # vector B -> A
                        if (
                            _angle_degrees(v_x_a, v_b_a)
                            >= criteria.as_donor_min_acceptor_angle
                        ):
                            is_halogen_bond = True
                            break

            # Case 2: Halogen acts as acceptor (D-H···X-B)
            if not is_halogen_bond and typing.donor[target]:
                v_h_x = xyz[hal] - xyz[target]    # vector H/target -> X
                heavy_donors = [nb for nb in adj[target] if elements[nb] != "H"]
                v_h_d = (
                    xyz[heavy_donors[0]] - xyz[target]
                    if heavy_donors
                    else -v_h_x
                )
                donor_ang = _angle_degrees(v_h_x, v_h_d)
                if donor_ang >= criteria.as_acceptor_min_donor_angle:
                    v_b_x = xyz[hal] - xyz[d_atom]  # vector B -> X
                    acc_ang = _angle_degrees(v_h_x, v_b_x)
                    if (
                        criteria.as_acceptor_min_acceptor_angle
                        <= acc_ang
                        <= criteria.as_acceptor_max_acceptor_angle
                    ):
                        is_halogen_bond = True

            if is_halogen_bond:
                registered_pairs.add(pair_key)
                results.append(
                    Interaction(
                        kind="halogen-bond",
                        start=xyz[hal],
                        end=xyz[target],
                        i=int(hal),
                        j=target,
                        distance=float(distances[target]),
                    )
                )

    return results


# ===========================================================================
# BEHAVIOURAL SPECIFICATION: find_pi_interactions
# ---------------------------------------------------------------------------
# Contract:
# - Input: atoms array, bond_pairs, mask1, mask2, pipi=True, pication=True,
#   charges, criteria (PiCriteria).
# - Output: list of Interaction instances with kind in:
#   * "face-to-face": parallel stacking (tilt < 30 deg, dist < 4.4 A).
#   * "edge-to-face": T-shaped stacking (tilt > 60 deg, dist <= 5.5 A).
#   * "pi-cation": cation over face (dist <= 6.6 A, cone angle <= 30 deg).
# - Collinearity exclusion: Reject pi-pi if both ring normals are > 40 deg
#   from the line connecting their centroids (coplanar rings side-by-side).
# - Fused ring exclusion: Rings sharing atoms are not considered stacked.
# - Coordinates: Pi-pi start/end are ring centroids with i=-1, j=-1.
#   Pi-cation start is ring centroid (i=-1), end is cation position (j=cation_idx).
# ===========================================================================
def find_pi_interactions(
    atoms: np.ndarray,
    bond_pairs,
    mask1: np.ndarray | None = None,
    mask2: np.ndarray | None = None,
    *,
    pipi: bool = True,
    pication: bool = True,
    charges: np.ndarray | None = None,
    criteria: PiCriteria | None = None,
) -> list[Interaction]:
    """Detect aromatic pi-pi stacking and pi-cation interactions.

    Parameters
    ----------
    atoms : numpy.ndarray
        Structured atom array with ``xyz``, ``element``, ``res_name``, and ``atom_name``.
    bond_pairs : array-like
        Bond pairs in the structure.
    mask1, mask2 : numpy.ndarray, optional
        Selection masks.
    pipi : bool, optional
        Whether to search for pi-pi interactions (face-to-face and edge-to-face).
    pication : bool, optional
        Whether to search for pi-cation interactions.
    charges : numpy.ndarray, optional
        Precomputed formal charges. Defaults to :func:`formal_charges(atoms)`.
    criteria : PiCriteria, optional
        Geometric thresholds for pi interactions.

    Returns
    -------
    list of Interaction
        Detected interactions of kind ``"face-to-face"``, ``"edge-to-face"``,
        or ``"pi-cation"``.
    """
    criteria = criteria or PiCriteria()
    xyz = np.asarray(atoms["xyz"], dtype=float)
    n = len(atoms)

    side1 = np.ones(n, dtype=bool) if mask1 is None else np.asarray(mask1, bool)
    side2 = np.ones(n, dtype=bool) if mask2 is None else np.asarray(mask2, bool)

    typing = type_atoms(atoms, bond_pairs)
    planar_mask = typing.geometry == "planar"
    rings = find_rings(
        n, bond_pairs, include=planar_mask, max_size=criteria.max_ring_size
    )
    if not rings:
        return []

    geom_info = [_ring_centre_and_normal(ring, xyz) for ring in rings]
    results: list[Interaction] = []

    def _ring_matches_mask(ring: list[int], mask: np.ndarray) -> bool:
        return bool(mask[ring].any())

    # Pi-Pi interactions (parallel face-to-face and T-shaped edge-to-face)
    if pipi:
        for a_idx in range(len(rings)):
            for b_idx in range(a_idx + 1, len(rings)):
                ring_a = rings[a_idx]
                ring_b = rings[b_idx]

                # Exclude fused rings that share common atoms (e.g. tryptophan indole)
                if set(ring_a) & set(ring_b):
                    continue

                if not (
                    (_ring_matches_mask(ring_a, side1) and _ring_matches_mask(ring_b, side2))
                    or (_ring_matches_mask(ring_b, side1) and _ring_matches_mask(ring_a, side2))
                ):
                    continue

                (c1, norm1), (c2, norm2) = geom_info[a_idx], geom_info[b_idx]
                disp = c2 - c1
                dist = float(np.linalg.norm(disp))

                if dist < 1e-2 or dist > criteria.edge_to_face_max_distance:
                    continue

                # Collinearity check: two rings side-by-side in the same plane
                # have both their normals nearly perpendicular to the line between centroids.
                if (
                    _acute_angle(norm1, disp) > criteria.ring_alignment_max_angle
                    and _acute_angle(norm2, disp) > criteria.ring_alignment_max_angle
                ):
                    continue

                tilt_angle = _acute_angle(norm1, norm2)

                if (
                    tilt_angle < criteria.face_to_face_max_angle
                    and dist < criteria.face_to_face_max_distance
                ):
                    kind = "face-to-face"
                elif tilt_angle > criteria.edge_to_face_min_angle:
                    kind = "edge-to-face"
                else:
                    continue

                results.append(
                    Interaction(
                        kind=kind,
                        start=c1,
                        end=c2,
                        i=-1,
                        j=-1,
                        distance=dist,
                    )
                )

    # Pi-Cation interactions
    if pication:
        if charges is None:
            charges = formal_charges(atoms)
        cation_indices = np.nonzero(charges > 0)[0]

        for r_idx, (centroid, normal) in enumerate(geom_info):
            ring = rings[r_idx]
            for cat in cation_indices:
                cat = int(cat)
                if cat in ring:
                    continue

                if not (
                    (_ring_matches_mask(ring, side1) and side2[cat])
                    or (_ring_matches_mask(ring, side2) and side1[cat])
                ):
                    continue

                vec_to_cat = xyz[cat] - centroid
                dist = float(np.linalg.norm(vec_to_cat))
                if dist > criteria.cation_max_distance:
                    continue

                if _acute_angle(normal, vec_to_cat) > criteria.cation_max_angle:
                    continue

                results.append(
                    Interaction(
                        kind="pi-cation",
                        start=centroid,
                        end=xyz[cat],
                        i=-1,
                        j=cat,
                        distance=dist,
                    )
                )

    return results
