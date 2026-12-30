"""Guide-atom and bead-model helpers over an atom array or an object state."""
from __future__ import annotations

import numpy as np


PET_ELEMENTS = ("O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "O9", "OA", "OB", "OC")

#: One-entry memo for :func:`_bead_mask`: the load path, the scene build and
#: the residue masks all ask about the *same* atom array, and normalising
#: millions of strings three times was 10 s of the postsynapse's open. A strong
#: reference keeps the id valid; a new array simply replaces the entry.
_mask_memo: tuple[np.ndarray | None, np.ndarray] | None = None


def _u32_codes(arr) -> "np.ndarray | None":
    """A fixed-width Unicode column as ``(n, width)`` uint32 codepoints."""
    a = np.ascontiguousarray(arr)
    if a.dtype.kind != "U" or a.ndim != 1:
        return None
    width = a.dtype.itemsize // 4
    return a.view(np.uint32).reshape(a.shape[0], width)


def _normalise_codes(v: np.ndarray) -> np.ndarray:
    """Uppercase and drop trailing spaces, in codepoint space.

    `np.char.upper`/`strip` call Python string methods per element, which is
    seconds over a 3.45M-row column; the same transform on the uint32 view is
    a handful of vector ops. Leading spaces are handled by the callers'
    shifted key variants, not here.
    """
    v = np.where(v == 32, 0, v)
    return np.where((v >= 97) & (v <= 122), v - 32, v)


def _key_variants(text: str, width: int) -> list[np.ndarray]:
    """The uint32 keys a left-padded column could hold for *text*, normalised.

    Rows are normalised with **every** space turned to a NUL, so a left-padded
    row of ``text`` becomes NULs, then the text, then NULs -- and the keys are
    built to match exactly that.
    """
    out = []
    for lead in range(max(width - len(text), 0) + 1):
        padded = ("\x00" * lead + text).ljust(width, "\x00")
        out.append(np.frombuffer(padded.encode("utf-32-le"), dtype=np.uint32))
    return out


#: The first codepoint of every bead marker this module knows ('BEA', 'OBJ',
#: 'O1'..'OC'), plus the space a left-padded column may still carry.
_MARKER_INITIALS = (32, 66, 79)  # ' ', 'B', 'O'


def _bead_mask(atoms) -> np.ndarray | None:
    """Which rows are beads rather than atoms, one entry per row.

    Per row, and over the *whole* array, because an integrative entry is
    routinely a mixture: the mmCIF reader writes every atomic row before every
    sphere row, so a model with one resolved subunit and 200,000 beads opens
    with an atom at the head of the array. Judging the array by a sample of its
    first rows classified that model as a protein and put the whole
    cartoon-through-beads pathology back; judging a bead-first array the same
    way stripped a resolved subunit of its cartoon. Neither is a rare shape --
    it is what depositing both `atom_site` and `ihm_sphere_obj_site` records
    produces, which is the normal shape of an integrative model.

    A row is a bead when its residue name is ``BEA`` (an integrative sphere),
    its element is one of YASARA's ``O1..Oc`` pet atoms, or its residue name
    starts ``OBJ`` (the multi-object reader's synthetic name). The string work
    runs on uint32 codepoints behind a first-letter prefilter, so the
    multi-million-row case costs milliseconds where ``np.char`` cost seconds.

    Parameters
    ----------
    atoms : numpy.ndarray or None
        Structured per-atom array carrying ``res_name``.

    Returns
    -------
    numpy.ndarray or None
        Boolean mask of length ``len(atoms)``, or ``None`` when there is no
        usable atom array.
    """
    global _mask_memo  # noqa: PLW0603
    if atoms is None:
        return None
    if _mask_memo is not None and _mask_memo[0] is atoms:
        return _mask_memo[1]

    from ...io.atoms import BEAD_RES_NAME  # noqa: PLC0415

    try:
        res = _u32_codes(atoms["res_name"])
    except Exception:
        res = None
    try:
        el = _u32_codes(atoms["element"]) if "element" in (atoms.dtype.names or ()) else None
    except Exception:
        el = None

    mask = None
    n = len(atoms)
    if res is not None:
        rv = _normalise_codes(res)
        mask = np.zeros(n, dtype=bool)
        # Only rows whose first non-space codepoint could start a marker can
        # match anything -- in *either* column, because a pet file's residue
        # names are ordinary ('PROT') and the marker lives in the element
        # column instead. The full-width comparisons then run on that subset.
        head = rv[:, : min(3, rv.shape[1])]
        cand = np.isin(head, _MARKER_INITIALS).any(axis=1)
        if el is not None:
            ehead = el[:, : min(3, el.shape[1])]
            cand |= np.isin(ehead, _MARKER_INITIALS).any(axis=1)
        rows = np.flatnonzero(cand)
        if rows.size:
            sub = rv[rows]
            sub_mask = np.zeros(rows.size, dtype=bool)
            for key in _key_variants(BEAD_RES_NAME, res.shape[1]):
                sub_mask |= np.all(sub == key[None, :], axis=1)
            lead = (sub != 0).argmax(axis=1)
            obj = np.frombuffer("OBJ".encode("utf-32-le"), dtype=np.uint32)
            obj_mask = np.ones(rows.size, dtype=bool)
            for j in range(3):
                col = np.minimum(lead + j, sub.shape[1] - 1)
                obj_mask &= np.take_along_axis(sub, col[:, None], axis=1)[:, 0] == obj[j]
            sub_mask |= obj_mask
            if el is not None:
                ev = _normalise_codes(el)[rows]
                for pet in PET_ELEMENTS:
                    for key in _key_variants(pet, el.shape[1]):
                        sub_mask |= np.all(ev == key[None, :], axis=1)
            mask[rows[sub_mask]] = True

    _mask_memo = (atoms, mask if mask is not None else np.zeros(n, dtype=bool))
    return _mask_memo[1]


def _is_bead_model(atoms) -> bool:
    """Whether these "atoms" are *entirely* the beads of a coarse-grained model.

    A bead stands for a range of residues and has no backbone, so every
    backbone-derived analysis is not merely wasted on it but meaningless.
    Secondary-structure assignment was 4 of the 10 seconds it took to open one
    spoke of the nuclear pore -- computed over 29,273 beads that have no
    hydrogen bonds to find.

    For a model that mixes beads with resolved atoms, ask :func:`_bead_mask`
    instead and treat each part as what it is.
    """
    mask = _bead_mask(atoms)
    return bool(mask is not None and mask.all())

def _ca_indices_for(state) -> "np.ndarray | None":
    """Where the guide atoms are in a state's atom array, computed on demand.

    Returns
    -------
    numpy.ndarray or None
        Indices of the ``CA`` atoms, cached on the state; ``None`` when the
        state has no atoms to look in.

    Notes
    -----
    This used to be read straight off ``state._ca_indices``, and that field is
    only filled by ``set_coordinates``. Loading a PDB by any other route left it
    ``None`` -- and then a trajectory laid onto that object could not extract a
    CA trace, so the render trace fell back to **every atom in the file**.

    The visible result was a cartoon splined through all 5,235 atoms of a
    570-residue protein instead of through its 570 guide atoms: a spiky
    hairball rather than a ribbon, and only ever after ``load_traj``, which is
    what made it look like a trajectory bug. The same molecule drew perfectly
    from the PDB alone.

    Deriving it here rather than at the one call site that happened to fill it
    is the fix: a value that every frame needs should not depend on which door
    the structure came in through.
    """
    cached = getattr(state, "_ca_indices", None)
    if cached is not None:
        return cached
    atoms = getattr(state, "atoms", None)
    if atoms is None:
        return None
    try:
        names = np.asarray(atoms["atom_name"], dtype=str)
        found = np.where(np.char.strip(names) == "CA")[0]
    except Exception:  # noqa: BLE001 - a state with no atom names
        return None
    state._ca_indices = found
    return found
