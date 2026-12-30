"""Canonical atom ordering and state permutation for molecular structures.

Provides canonical sorting order for molecular structures compatible with PyMOL's
``sort`` convention, together with state synchronization utilities that update
atom-indexed arrays, coordinates, simulation frames, and topological bond definitions
following index permutations or atom deletions.

Canonical Ordering Specification
--------------------------------
Atoms are ordered hierarchically by:
1. Segment identifier (``segi``)
2. Chain identifier (``chain``)
3. Record type (standard ``ATOM`` precedes ``HETATM``)
4. Residue sequence identifier (``res_id``)
5. PDB insertion code (``inscode``)
6. Residue name (``res_name``)
7. Priority rank (:func:`atom_priority`)
8. Atom name string comparison (resolves ties within priority groups)
9. Alternate location indicator (``altloc``)

Priority Rank Rules
-------------------
Within each residue:
* The backbone amine nitrogen (``N``) leads with priority 1.
* The alpha carbon (``CA``) has priority 3, and beta carbon (``CB``) priority 4.
* Side-chain positions follow by Greek alphabetical sequence (Gamma=5, Delta=6,
  Epsilon=7, Zeta=8, Eta=9, etc.). The priority depends solely on the Greek position,
  not on branch numbers (e.g. ``CG1`` and ``CG2`` share priority 5). Ties within the
  same priority rank are settled alphabetically by atom name (e.g. ``CG2`` precedes
  ``OG1``).
* The backbone carbonyl carbon (``C``) and oxygen (``O``) sort *after* the side chain
  (priorities 997 and 998).
* Terminal carboxylate oxygen (``OXT``) sorts last among heavy atoms with priority 999.
* Numbered carbon/nitrogen/oxygen atoms (e.g. ``C1``, ``C2``, ``C12``) are evaluated
  numerically so that ``C2`` precedes ``C12``.
* Phosphate atoms (``P``) receive priority 20, ensuring they precede numbered
  nucleotide ribose carbons (such as ``C1'``).
* Hydrogens and deuteriums occupy the 1000-series (1001-1999) to ensure they follow
  all heavy atoms. The amide hydrogen (``HN``) has priority 1002, followed by
  alpha/beta/gamma hydrogens (1003-1013), generic/numbered hydrogens, and terminal
  hydrogen (``HXT`` at 1999).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ATOM_INDEXED_FIELDS",
    "GREEK_PRIORITY",
    "HYDROGEN_PRIORITY",
    "NON_ATOM_INDEXED_FIELDS",
    "atom_priority",
    "permute_atom_state",
    "sort_order",
    "subset_atom_state",
]

#: Mapping of Greek position letter (second character of heavy atom name) to sort priority.
GREEK_PRIORITY: dict[str, int] = {
    "A": 3,
    "B": 4,
    "G": 5,
    "D": 6,
    "E": 7,
    "Z": 8,
    "H": 9,
    "I": 10,
    "J": 11,
    "K": 12,
    "L": 13,
    "M": 14,
    "N": 15,
}

#: Mapping of position letter for hydrogens and deuteriums to 1000-series sort priority.
HYDROGEN_PRIORITY: dict[str, int] = {
    "N": 1002,
    "A": 1003,
    "B": 1003,
    "G": 1004,
    "D": 1005,
    "E": 1006,
    "Z": 1007,
    "H": 1008,
    "I": 1009,
    "J": 1010,
    "K": 1011,
    "L": 1012,
    "M": 1013,
}

#: Single-character heavy atom priorities.
_SINGLE_CHAR_HEAVY: dict[str, int] = {
    "N": 1,
    "C": 997,
    "O": 998,
}


def _parse_digits_priority(tail: str, base_val: int) -> int:
    """Accumulate consecutive leading digits from tail into base_val, adding 25."""
    accum = base_val
    for ch in tail:
        if not ch.isdigit():
            break
        accum = accum * 10 + int(ch)
    return accum + 25


def atom_priority(name: str) -> int:
    """Compute canonical sort priority rank for an atom name.

    Lower integer values sort earlier. Heavy atoms precede hydrogens, and
    backbone / side-chain positions follow standard macromolecular convention:
    amide nitrogen -> alpha/beta/gamma side chain -> carbonyl carbon -> carbonyl oxygen.

    Parameters
    ----------
    name : str
        Atom name (e.g. 'CA', 'CB', 'C', 'O', 'OXT', 'P', 'H', 'HA').

    Returns
    -------
    int
        Priority score used for canonical sorting.
    """
    token = str(name).strip()
    if not token:
        return 1000

    lead = token[0].upper()
    second = token[1].upper() if len(token) > 1 else ""

    # Hydrogens and deuteriums (1000-series ensures they follow heavy atoms)
    if lead in ("H", "D"):
        if not second:
            return 1001
        if second == "X":
            return 1999  # Terminal hydrogen (e.g. HXT)
        if second.isdigit():
            return _parse_digits_priority(token[1:], 1020)
        return HYDROGEN_PRIORITY.get(second, 1500)

    # Nucleic acid phosphate precedes numbered sugar/base carbons
    if lead == "P":
        return 20

    # Organic / macromolecular heavy atoms (N, C, O, S)
    if lead in ("N", "C", "O", "S"):
        if not second:
            return _SINGLE_CHAR_HEAVY.get(lead, 1000)
        if second == "X":
            # Terminal carboxyl/polar oxygen (e.g. OXT) sorts at the end of the residue
            return 999 if len(token) > 2 and token[2].upper() == "T" else 16
        if second.isdigit():
            return _parse_digits_priority(token[1:], 0)
        return GREEK_PRIORITY.get(second, 500)

    return 1000


def sort_order(atoms: np.ndarray) -> np.ndarray:
    """Return index permutation putting ``atoms`` into canonical order.

    The sort key compares:
    1. Segment identifier (``segi``)
    2. Chain identifier (``chain``)
    3. HETATM record flag (ATOM precedes HETATM)
    4. Residue sequence identifier (``res_id``)
    5. PDB insertion code (``inscode``)
    6. Residue name (``res_name``)
    7. Atom priority rank (:func:`atom_priority`)
    8. Atom name (plain string comparison to settle priority ties)
    9. Alternate location indicator (``altloc``)

    Parameters
    ----------
    atoms : numpy.ndarray
        Structured array of atom records.

    Returns
    -------
    numpy.ndarray
        Integer index array. The sort is stable.
    """
    n_atoms = len(atoms)
    if n_atoms == 0:
        return np.empty(0, dtype=int)

    names = atoms.dtype.names or ()
    name_col = "atom_name" if "atom_name" in names else ("name" if "name" in names else None)
    if name_col is None:
        return np.arange(n_atoms, dtype=int)

    def _extract_str(keys: tuple[str, ...], default: str = "") -> list[str]:
        for k in keys:
            if k in names:
                return np.char.strip(np.asarray(atoms[k]).astype(str)).tolist()
        return [default] * n_atoms

    def _extract_int(keys: tuple[str, ...], default: int = 0) -> list[int]:
        for k in keys:
            if k in names:
                try:
                    return np.asarray(atoms[k], dtype=int).tolist()
                except (ValueError, TypeError):
                    pass
        return [default] * n_atoms

    def _extract_hetatm() -> list[int]:
        if "hetatm" in names:
            col = atoms["hetatm"]
            if col.dtype.kind in ("b", "i", "u"):
                return np.asarray(col, dtype=int).tolist()
            return [1 if str(x).strip().upper() in ("1", "TRUE", "HETATM") else 0 for x in col]
        if "record_name" in names:
            return [1 if str(x).strip().upper() == "HETATM" else 0 for x in atoms["record_name"]]
        return [0] * n_atoms

    segis = _extract_str(("segi", "segid", "segment"))
    chains = _extract_str(("chain", "chain_id"))
    hetatms = _extract_hetatm()
    res_ids = _extract_int(("res_id", "resi", "resseq", "residue_seq_number"))
    inscodes = _extract_str(("inscode", "ins_code", "insertion_code"))
    res_names = _extract_str(("res_name", "resn", "resname"))
    atom_names = _extract_str((name_col,))
    altlocs = _extract_str(("altloc", "alt_loc", "alt"))
    priorities = [atom_priority(n) for n in atom_names]

    sort_keys = list(
        zip(
            segis,
            chains,
            hetatms,
            res_ids,
            inscodes,
            res_names,
            priorities,
            atom_names,
            altlocs,
        )
    )

    return np.array(sorted(range(n_atoms), key=lambda idx: sort_keys[idx]), dtype=int)


#: Every state field indexed by atom on its first axis, invalidated by a reorder.
ATOM_INDEXED_FIELDS: tuple[str, ...] = (
    "atoms",
    "all_atom_coords",
    "colors_per_atom_override",
    "ball_mask",
    "sticks_mask",
    "lines_mask",
    "nonbonded_mask",
    "label_mask",
    "dots_mask",
    "surface_mask",
    "metaball_mask",
    "protected_mask",
    "masked_mask",
    "hidden_mask",
    "resolutions",
    "representation_mask",
    "absent_mask",
    "atom_res_index",
)

#: Array fields on object state that are not indexed by atom on their first axis.
NON_ATOM_INDEXED_FIELDS: tuple[str, ...] = (
    "coords",
    "colors_per_residue_override",
    "colors_per_ca",
    "cartoon_mask",
    "trace_mask",
    "residue_ids",
    "residue_names",
    "residue_chain_ids",
    "center",
    "bond_pairs",
    "frames",
    "frames_raw",
    "frame_radii",
    "frame_colors",
    "all_atom_radii",
    "all_atom_res_ids",
    "secondary_structure",
    "ss_codes",
    "raw_center",
    "residue_oneletter",
    "trace_ups",
    "backbone_map",
)


def _drop_backbone_map(state) -> None:
    """Clear cached backbone topology lookup referencing atom indices."""
    if getattr(state, "backbone_map", None) is not None:
        state.backbone_map = None


def _move_labels(state, new_index: np.ndarray) -> None:
    """Take the label texts, ``{atom index: text}``, along to the atoms' new indices.

    The label of an atom without a new index (-1, it was removed) goes with it.
    """
    labels = getattr(state, "labels", None)
    if not labels:
        return
    moved = {}
    for index, text in labels.items():
        index = int(index)
        if 0 <= index < len(new_index) and new_index[index] >= 0:
            moved[int(new_index[index])] = text
    state.labels = moved


def permute_atom_state(state, order: np.ndarray) -> dict[str, int]:
    """Apply an atom permutation to all atom-indexed state arrays.

    Parameters
    ----------
    state : _MolViewObjectState
        Object state holding molecular representations and topology.
    order : numpy.ndarray
        Permutation indices produced by :func:`sort_order`.

    Returns
    -------
    dict
        ``{"fields": count, "bonds": count}`` summary of permuted arrays
        and remapped bonds.
    """
    order = np.asarray(order, dtype=int)
    n_atoms = order.shape[0]
    moved_fields = 0
    _drop_backbone_map(state)

    for field_name in ATOM_INDEXED_FIELDS:
        val = getattr(state, field_name, None)
        if val is None:
            continue
        arr = np.asarray(val)
        if arr.shape[0] != n_atoms:
            continue
        setattr(state, field_name, arr[order])
        moved_fields += 1

    # Invert permutation to map old atom index -> new atom index
    inverse = np.empty(n_atoms, dtype=int)
    inverse[order] = np.arange(n_atoms)
    _move_labels(state, inverse)

    remapped_bonds = 0
    pairs = getattr(state, "bond_pairs", None)
    if pairs is not None:
        arr = np.asarray(pairs, dtype=int)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            state.bond_pairs = inverse[arr[:, :2]]
            remapped_bonds = int(arr.shape[0])

    edits = getattr(state, "bond_edits", None)
    if isinstance(edits, dict):
        def _remap_pair(pair: tuple[int, int]) -> tuple[int, int]:
            u, v = int(inverse[int(pair[0])]), int(inverse[int(pair[1])])
            return (u, v) if u <= v else (v, u)

        added = edits.get("added") or {}
        removed = edits.get("removed") or set()
        edits["added"] = {_remap_pair(k): v for k, v in added.items()}
        edits["removed"] = {_remap_pair(k) for k in removed}

    for frame_field in ("frames", "frames_raw"):
        val = getattr(state, frame_field, None)
        if val is None:
            continue
        arr = np.asarray(val)
        if arr.ndim == 3 and arr.shape[1] == n_atoms:
            setattr(state, frame_field, arr[:, order, :])
            moved_fields += 1

    return {"fields": moved_fields, "bonds": remapped_bonds}


def subset_atom_state(state, keep: np.ndarray) -> dict[str, int]:
    """Trim all atom-indexed state arrays according to a boolean survival mask.

    Parameters
    ----------
    state : _MolViewObjectState
        Object state to trim.
    keep : numpy.ndarray
        Boolean mask where True indicates atoms to preserve.

    Returns
    -------
    dict
        ``{"fields": count, "bonds": count}`` summary of trimmed arrays
        and surviving bonds.
    """
    _drop_backbone_map(state)
    keep = np.asarray(keep, dtype=bool)
    n_old = keep.shape[0]
    moved_fields = 0

    for field_name in ATOM_INDEXED_FIELDS:
        val = getattr(state, field_name, None)
        if val is None:
            continue
        arr = np.asarray(val)
        if arr.shape[0] != n_old:
            continue
        setattr(state, field_name, arr[keep])
        moved_fields += 1

    remap = np.full(n_old, -1, dtype=int)
    remap[keep] = np.arange(int(keep.sum()))
    _move_labels(state, remap)

    kept_bonds = 0
    pairs = getattr(state, "bond_pairs", None)
    if pairs is not None:
        arr = np.asarray(pairs, dtype=int)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            surviving = (remap[arr[:, 0]] >= 0) & (remap[arr[:, 1]] >= 0)
            state.bond_pairs = remap[arr[surviving][:, :2]]
            kept_bonds = int(surviving.sum())

    edits = getattr(state, "bond_edits", None)
    if isinstance(edits, dict):
        def _survives(pair: tuple[int, int]) -> bool:
            a, b = int(pair[0]), int(pair[1])
            return 0 <= a < n_old and 0 <= b < n_old and remap[a] >= 0 and remap[b] >= 0

        def _remap_pair(pair: tuple[int, int]) -> tuple[int, int]:
            u, v = int(remap[int(pair[0])]), int(remap[int(pair[1])])
            return (u, v) if u <= v else (v, u)

        added = edits.get("added") or {}
        removed = edits.get("removed") or set()
        edits["added"] = {_remap_pair(k): v for k, v in added.items() if _survives(k)}
        edits["removed"] = {_remap_pair(k) for k in removed if _survives(k)}

    for frame_field in ("frames", "frames_raw"):
        val = getattr(state, frame_field, None)
        if val is None:
            continue
        arr = np.asarray(val)
        if arr.ndim == 3 and arr.shape[1] == n_old:
            setattr(state, frame_field, arr[:, keep, :])
            moved_fields += 1

    for mask_attr, flag_attr in (
        ("ball_mask", "show_atoms"),
        ("sticks_mask", "show_sticks"),
    ):
        mask = getattr(state, mask_attr, None)
        if mask is not None and not np.asarray(mask, dtype=bool).any():
            setattr(state, flag_attr, False)

    return {"fields": moved_fields, "bonds": kept_bonds}
