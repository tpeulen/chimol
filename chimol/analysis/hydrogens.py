"""Adding hydrogens to molecular structures using template-directed geometry.

Standard residues determine hydrogen counts and coordination geometry (tetrahedral,
planar, linear) from predefined chemical valence templates. The spatial positions
of added hydrogens are computed analytically from vector algebra first principles:

* Planar centres (sp2):
  Three coplanar directions separated by 120°. With two existing bonds, the missing
  direction is the negative normalized bisector. With one existing bond, the two
  missing directions lie in an orthogonal plane at ±120°.

* Tetrahedral centres (sp3):
  Ideal bond angle θ_tet = arccos(-1/3) ≈ 109.47°.
  - With three existing bonds: the fourth direction opposes their centroid.
  - With two existing bonds: the two missing directions lie in the plane
    perpendicular to the existing bond plane, symmetrically spanning the
    negative bisector by ±θ_tet/2 (with tan(θ_tet/2) = √2).
  - With one existing bond: three directions are distributed evenly at 120°
    intervals on a cone of opening angle θ_tet around the bond axis.

* Linear centres (sp):
  Two collinear directions separated by 180°.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "TETRAHEDRAL",
    "PLANAR",
    "LINEAR",
    "RESIDUE_TEMPLATES",
    "X_H_BOND_LENGTH",
    "open_valence_directions",
    "plan_hydrogens",
]

TETRAHEDRAL = "tetrahedral"
PLANAR = "planar"
LINEAR = "linear"

# Ideal bond angle trigonometric constants derived from geometry
# Tetrahedral: cos(θ) = -1/3, sin(θ) = sqrt(8)/3
_COS_TET = -1.0 / 3.0
_SIN_TET = np.sqrt(8.0) / 3.0
# Half-angle tetrahedral spread: cos(θ/2) = 1/sqrt(3), sin(θ/2) = sqrt(2/3)
_COS_TET_HALF = 1.0 / np.sqrt(3.0)
_SIN_TET_HALF = np.sqrt(2.0 / 3.0)

# Trigonal planar: 120°
_COS_120 = -0.5
_SIN_120 = np.sqrt(3.0) / 2.0

#: Standard X-H covalent bond lengths by parent element (Angstroms).
X_H_BOND_LENGTH = {"C": 1.09, "N": 1.01, "O": 0.96, "S": 1.34, "P": 1.44}
_DEFAULT_X_H = 1.09

#: Standard polypeptide backbone atoms common to standard amino acids.
_BACKBONE = {
    "N": (1, PLANAR),
    "CA": (1, TETRAHEDRAL),
    "C": (0, PLANAR),
    "O": (0, PLANAR),
    "OXT": (0, PLANAR),
}

#: Side chain hydrogen counts and hybridization geometries by residue:
#: ``atom_name -> (n_hydrogens, geometry)``.
_SIDE_CHAINS: dict[str, dict[str, tuple[int, str]]] = {
    "ALA": {"CB": (3, TETRAHEDRAL)},
    "ARG": {
        "CB": (2, TETRAHEDRAL), "CG": (2, TETRAHEDRAL), "CD": (2, TETRAHEDRAL),
        "NE": (1, PLANAR), "CZ": (0, PLANAR),
        "NH1": (2, PLANAR), "NH2": (2, PLANAR),
    },
    "ASN": {
        "CB": (2, TETRAHEDRAL), "CG": (0, PLANAR),
        "OD1": (0, PLANAR), "ND2": (2, PLANAR),
    },
    "ASP": {
        "CB": (2, TETRAHEDRAL), "CG": (0, PLANAR),
        "OD1": (0, PLANAR), "OD2": (0, PLANAR),
    },
    "CYS": {"CB": (2, TETRAHEDRAL), "SG": (1, TETRAHEDRAL)},
    "GLN": {
        "CB": (2, TETRAHEDRAL), "CG": (2, TETRAHEDRAL), "CD": (0, PLANAR),
        "OE1": (0, PLANAR), "NE2": (2, PLANAR),
    },
    "GLU": {
        "CB": (2, TETRAHEDRAL), "CG": (2, TETRAHEDRAL), "CD": (0, PLANAR),
        "OE1": (0, PLANAR), "OE2": (0, PLANAR),
    },
    "GLY": {"CA": (2, TETRAHEDRAL)},
    "HIS": {
        "CB": (2, TETRAHEDRAL), "CG": (0, PLANAR), "ND1": (1, PLANAR),
        "CD2": (1, PLANAR), "CE1": (1, PLANAR), "NE2": (0, PLANAR),
    },
    "ILE": {
        "CB": (1, TETRAHEDRAL), "CG1": (2, TETRAHEDRAL),
        "CG2": (3, TETRAHEDRAL), "CD1": (3, TETRAHEDRAL),
    },
    "LEU": {
        "CB": (2, TETRAHEDRAL), "CG": (1, TETRAHEDRAL),
        "CD1": (3, TETRAHEDRAL), "CD2": (3, TETRAHEDRAL),
    },
    "LYS": {
        "CB": (2, TETRAHEDRAL), "CG": (2, TETRAHEDRAL), "CD": (2, TETRAHEDRAL),
        "CE": (2, TETRAHEDRAL), "NZ": (3, TETRAHEDRAL),
    },
    "MET": {
        "CB": (2, TETRAHEDRAL), "CG": (2, TETRAHEDRAL),
        "SD": (0, TETRAHEDRAL), "CE": (3, TETRAHEDRAL),
    },
    "PHE": {
        "CB": (2, TETRAHEDRAL), "CG": (0, PLANAR),
        "CD1": (1, PLANAR), "CD2": (1, PLANAR),
        "CE1": (1, PLANAR), "CE2": (1, PLANAR), "CZ": (1, PLANAR),
    },
    "PRO": {
        "N": (0, PLANAR), "CB": (2, TETRAHEDRAL),
        "CG": (2, TETRAHEDRAL), "CD": (2, TETRAHEDRAL),
    },
    "SER": {"CB": (2, TETRAHEDRAL), "OG": (1, TETRAHEDRAL)},
    "THR": {
        "CB": (1, TETRAHEDRAL), "OG1": (1, TETRAHEDRAL),
        "CG2": (3, TETRAHEDRAL),
    },
    "TRP": {
        "CB": (2, TETRAHEDRAL), "CG": (0, PLANAR), "CD1": (1, PLANAR),
        "NE1": (1, PLANAR), "CD2": (0, PLANAR), "CE2": (0, PLANAR),
        "CE3": (1, PLANAR), "CZ2": (1, PLANAR), "CZ3": (1, PLANAR),
        "CH2": (1, PLANAR),
    },
    "TYR": {
        "CB": (2, TETRAHEDRAL), "CG": (0, PLANAR),
        "CD1": (1, PLANAR), "CD2": (1, PLANAR),
        "CE1": (1, PLANAR), "CE2": (1, PLANAR),
        "CZ": (0, PLANAR), "OH": (1, TETRAHEDRAL),
    },
    "VAL": {
        "CB": (1, TETRAHEDRAL), "CG1": (3, TETRAHEDRAL),
        "CG2": (3, TETRAHEDRAL),
    },
}

#: Ambiguities a template cannot settle from residue identity alone.
TAUTOMER_NOTES = {
    "HIS": "histidine is treated as ND1-protonated (HID); NE2 tautomers and "
           "the charged form need the hydrogen placed by hand",
}

#: Complete residue templates mapping residue names to atom specifications.
RESIDUE_TEMPLATES: dict[str, dict[str, tuple[int, str]]] = {
    name: {**_BACKBONE, **side} for name, side in _SIDE_CHAINS.items()
}
RESIDUE_TEMPLATES["HOH"] = {"O": (2, TETRAHEDRAL)}
RESIDUE_TEMPLATES["WAT"] = {"O": (2, TETRAHEDRAL)}


# --------------------------------------------------------------------------- #
# Vector algebra geometry
# --------------------------------------------------------------------------- #
def _normalize(v: np.ndarray) -> np.ndarray:
    """Return a unit vector along v, or zeros if degenerate."""
    v = np.asarray(v, dtype=float)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-12 else np.zeros_like(v)


def _perpendicular_basis(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct an orthonormal pair (e1, e2) forming a right-handed frame with v."""
    v = _normalize(v)
    helper = np.zeros(3, dtype=float)
    helper[int(np.argmin(np.abs(v)))] = 1.0
    e1 = np.cross(v, helper)
    e1 = _normalize(e1)
    e2 = _normalize(np.cross(v, e1))
    return e1, e2


def open_valence_directions(
    neighbour_dirs: list[np.ndarray] | np.ndarray,
    geometry: str,
    n_wanted: int,
) -> list[np.ndarray]:
    """Compute unit vectors for the unfulfilled valence directions of an atom.

    Parameters
    ----------
    neighbour_dirs : list of numpy.ndarray or (M, 3) ndarray
        Vectors pointing from the central atom towards its existing neighbours.
    geometry : str
        Target coordination geometry: ``TETRAHEDRAL``, ``PLANAR``, or ``LINEAR``.
    n_wanted : int
        Maximum number of directions requested.

    Returns
    -------
    list of numpy.ndarray
        Up to ``n_wanted`` unit vectors, bounded by the maximum coordination slots
        available for the specified geometry minus already occupied directions.
    """
    if n_wanted <= 0:
        return []

    slots = {TETRAHEDRAL: 4, PLANAR: 3, LINEAR: 2}.get(geometry, 4)
    dirs = [_normalize(d) for d in neighbour_dirs]
    n_present = len(dirs)
    if n_present >= slots:
        return []

    needed = min(n_wanted, slots - n_present)

    # When no existing neighbours are present, anchor deterministically along [1, 0, 0]
    if n_present == 0:
        v0 = np.array([1.0, 0.0, 0.0])
        if geometry == LINEAR:
            all_dirs = [v0, -v0]
        elif geometry == PLANAR:
            e1, _ = _perpendicular_basis(v0)
            w1 = _COS_120 * v0 + _SIN_120 * e1
            w2 = _COS_120 * v0 - _SIN_120 * e1
            all_dirs = [v0, w1, w2]
        else:  # TETRAHEDRAL
            e1, e2 = _perpendicular_basis(v0)
            w1 = _COS_TET * v0 + _SIN_TET * e1
            w2 = _COS_TET * v0 + _SIN_TET * (_COS_120 * e1 + _SIN_120 * e2)
            w3 = _COS_TET * v0 + _SIN_TET * (_COS_120 * e1 - _SIN_120 * e2)
            all_dirs = [v0, w1, w2, w3]
        return all_dirs[:needed]

    if geometry == LINEAR:
        return [-dirs[0]][:needed]

    if geometry == PLANAR:
        if n_present == 1:
            v0 = dirs[0]
            e1, _ = _perpendicular_basis(v0)
            w1 = _COS_120 * v0 + _SIN_120 * e1
            w2 = _COS_120 * v0 - _SIN_120 * e1
            return [w1, w2][:needed]
        else:  # n_present == 2
            v0, v1 = dirs[0], dirs[1]
            s = v0 + v1
            norm_s = float(np.linalg.norm(s))
            if norm_s > 1e-12:
                w = -s / norm_s
            else:
                e1, _ = _perpendicular_basis(v0)
                w = e1
            return [w][:needed]

    # TETRAHEDRAL
    if n_present == 1:
        v0 = dirs[0]
        e1, e2 = _perpendicular_basis(v0)
        w1 = _COS_TET * v0 + _SIN_TET * e1
        w2 = _COS_TET * v0 + _SIN_TET * (_COS_120 * e1 + _SIN_120 * e2)
        w3 = _COS_TET * v0 + _SIN_TET * (_COS_120 * e1 - _SIN_120 * e2)
        return [w1, w2, w3][:needed]

    if n_present == 2:
        v0, v1 = dirs[0], dirs[1]
        s = v0 + v1
        norm_s = float(np.linalg.norm(s))
        b = s / norm_s if norm_s > 1e-12 else np.array([1.0, 0.0, 0.0])
        p = np.cross(v0, v1)
        norm_p = float(np.linalg.norm(p))
        if norm_p > 1e-12:
            n = p / norm_p
        else:
            n, _ = _perpendicular_basis(b)
        w1 = _COS_TET_HALF * (-b) + _SIN_TET_HALF * n
        w2 = _COS_TET_HALF * (-b) - _SIN_TET_HALF * n
        return [w1, w2][:needed]

    if n_present == 3:
        v0, v1, v2 = dirs[0], dirs[1], dirs[2]
        s = v0 + v1 + v2
        norm_s = float(np.linalg.norm(s))
        w = -s / norm_s if norm_s > 1e-12 else np.array([0.0, 0.0, 1.0])
        return [w][:needed]

    return []


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #
def plan_hydrogens(
    atoms: np.ndarray,
    bond_pairs: np.ndarray | None,
    mask: np.ndarray | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Determine all missing hydrogens to place according to template geometry.

    Parameters
    ----------
    atoms : numpy.ndarray
        Structured array containing atomic information, minimally including
        ``"xyz"`` and ``"atom_name"``.
    bond_pairs : numpy.ndarray or None
        ``(N, 2)`` array of covalent bonds between atom indices.
    mask : numpy.ndarray, optional
        Boolean array specifying which atoms to consider. When omitted, all
        atoms are considered.

    Returns
    -------
    tuple of (list of dict, dict)
        ``(plan, unknown)`` where each element of ``plan`` is a dictionary:
        ``{"parent": int, "res_id": int, "name": str, "xyz": ndarray}``,
        and ``unknown`` counts untemplated residues by name.
    """
    names = atoms.dtype.names or ()
    if "xyz" not in names or "atom_name" not in names:
        return [], {}

    xyz = np.asarray(atoms["xyz"], dtype=float)
    atom_names = np.char.strip(np.asarray(atoms["atom_name"]).astype(str))
    res_names = (
        np.char.strip(np.asarray(atoms["res_name"]).astype(str))
        if "res_name" in names
        else np.array([""] * len(atoms))
    )
    res_ids = (
        np.asarray(atoms["res_id"]) if "res_id" in names
        else np.zeros(len(atoms), dtype=int)
    )
    elements = (
        np.char.strip(np.asarray(atoms["element"]).astype(str)).astype("U2")
        if "element" in names
        else np.array([n[:1] for n in atom_names])
    )

    neighbours: dict[int, list[int]] = {}
    if bond_pairs is not None:
        pairs = np.asarray(bond_pairs, dtype=int)
        if pairs.ndim == 2 and pairs.shape[1] >= 2:
            for a, b in pairs[:, :2]:
                neighbours.setdefault(int(a), []).append(int(b))
                neighbours.setdefault(int(b), []).append(int(a))

    consider = (
        np.ones(len(atoms), dtype=bool) if mask is None
        else np.asarray(mask, dtype=bool)
    )

    plan: list[dict] = []
    unknown: dict[str, int] = {}

    for index in np.nonzero(consider)[0]:
        element = str(elements[index]).upper()
        if element == "H":
            continue

        res_name = str(res_names[index]).upper()
        template = RESIDUE_TEMPLATES.get(res_name)
        if template is None:
            key = res_name or "?"
            unknown[key] = unknown.get(key, 0) + 1
            continue

        atom_name = str(atom_names[index])
        entry = template.get(atom_name)
        if entry is None:
            continue
        n_hydrogens, geometry = entry

        existing = neighbours.get(int(index), [])
        heavy_dirs = []
        heavy_neighbours: list[int] = []
        n_existing_h = 0
        for other in existing:
            if str(elements[other]).upper() == "H":
                n_existing_h += 1
                continue
            heavy_neighbours.append(int(other))
            heavy_dirs.append(xyz[other] - xyz[index])

        n_hydrogens, geometry = _adjust_for_context(
            residue=res_name,
            atom=atom_name,
            n_hydrogens=n_hydrogens,
            geometry=geometry,
            heavy_neighbours=heavy_neighbours,
            index=int(index),
            atom_names=atom_names,
            res_ids=res_ids,
            elements=elements,
            neighbours=neighbours,
        )
        if n_hydrogens <= 0:
            continue

        wanted = n_hydrogens - n_existing_h
        if wanted <= 0:
            continue

        directions = open_valence_directions(heavy_dirs, geometry, wanted)
        length = X_H_BOND_LENGTH.get(element, _DEFAULT_X_H)
        for k, direction in enumerate(directions):
            plan.append({
                "parent": int(index),
                "res_id": int(res_ids[index]),
                "name": _hydrogen_name(atom_name, k, len(directions)),
                "xyz": xyz[index] + direction * length,
            })

    return plan, unknown


def _adjust_for_context(
    *,
    residue: str,
    atom: str,
    n_hydrogens: int,
    geometry: str,
    heavy_neighbours: list[int],
    index: int,
    atom_names: np.ndarray,
    res_ids: np.ndarray,
    elements: np.ndarray,
    neighbours: dict[int, list[int]],
) -> tuple[int, str]:
    """Apply chemical context adjustments for termini and tautomeric states."""
    # N-terminal amino acid: lacking a preceding carbonyl carbon bond,
    # the nitrogen acts as an ammonium group rather than an amide.
    if atom == "N" and residue != "PRO":
        has_preceding_c = any(
            str(atom_names[n]) == "C" and int(res_ids[n]) != int(res_ids[index])
            for n in heavy_neighbours
        )
        if not has_preceding_c and heavy_neighbours:
            return 3, TETRAHEDRAL
    elif atom == "N" and residue == "PRO":
        has_preceding_c = any(
            str(atom_names[n]) == "C" and int(res_ids[n]) != int(res_ids[index])
            for n in heavy_neighbours
        )
        if not has_preceding_c and heavy_neighbours:
            return 2, TETRAHEDRAL

    # Histidine tautomers: if NE2 already bears a hydrogen in the coordinate file,
    # ND1 must remain unprotonated.
    if residue == "HIS" and atom == "ND1":
        for other, others_neighbours in neighbours.items():
            if (
                str(atom_names[other]) == "NE2"
                and int(res_ids[other]) == int(res_ids[index])
                and any(
                    str(elements[h]).upper() == "H" for h in others_neighbours
                )
            ):
                return 0, geometry

    return n_hydrogens, geometry


def _hydrogen_name(parent_name: str, k: int, total: int) -> str:
    """Standard naming convention for placed hydrogens."""
    suffix = parent_name[1:] if len(parent_name) > 1 else ""
    base = f"H{suffix}"
    if total <= 1:
        return base[:4]
    return f"{base}{k + 1}"[:4]
