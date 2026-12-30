"""Classification of atoms and residues by structural and chemical composition.

This module provides structural category masks (polymer, protein, nucleic, organic,
solvent, inorganic, metal, hydrogen) and component partitioning (backbone, sidechain,
guide atoms) for molecular structures.

Classification is derived from the elemental and atomic composition of each residue
rather than static residue-name tables. This content-based approach accurately handles
modified residues, non-standard residues, unusual ligands, and incomplete fragments:
- Residues containing full peptide backbone markers (CA, N, C, O) classify as protein.
- Residues containing complete nucleic sugar-phosphate backbone markers classify as nucleic.
- Residues outside polymer classes that contain carbon classify as organic ligands.
- Single-atom water molecules (lone O or OH2) classify as solvent.
- Non-carbon, non-solvent residues with heavy atoms classify as inorganic species or ions.
- Metallic elements are identified by proton count according to chemical periodicity.
- Polymer residues are partitioned into backbone and sidechain atoms.
- Tracing guide coordinates are assigned per polymer residue (CA for protein, C4'/C3' for nucleic).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

__all__ = [
    "AtomClasses",
    "ATOMIC_NUMBER",
    "BACKBONE_NAMES",
    "classify_atoms",
    "is_metal",
    "residue_runs",
]

#: Standard atom names constituting protein and nucleic acid polymer backbones.
BACKBONE_NAMES: tuple[str, ...] = (
    # Protein backbone
    "CA", "C", "O", "N", "OXT", "H",
    # Nucleic acid backbone
    "P", "OP1", "OP2", "OP3",
    "C1'", "C2'", "O2'", "C3'", "O3'", "C4'", "O4'", "C5'", "O5'",
    "H1'", "H3'", "H4'",
    "H2'", "H2''", "H12'", "H22'",
    "H5'", "H5''", "H15'", "H25'",
    "HO2'", "HO3'", "HO5'",
)

#: Standard atomic numbers (proton counts) for chemical elements 1 to 118 (IUPAC).
ATOMIC_NUMBER: dict[str, int] = {
    symbol: z
    for z, symbol in enumerate(
        (
            "H HE LI BE B C N O F NE NA MG AL SI P S CL AR K CA SC TI V CR MN FE "
            "CO NI CU ZN GA GE AS SE BR KR RB SR Y ZR NB MO TC RU RH PD AG CD IN SN "
            "SB TE I XE CS BA LA CE PR ND PM SM EU GD TB DY HO ER TM YB LU HF TA W "
            "RE OS IR PT AU HG TL PB BI PO AT RN FR RA AC TH PA U NP PU AM CM BK CF "
            "ES FM MD NO LR RF DB SG BH HS MT DS RG CN NH FL MC LV TS OG"
        ).split(),
        start=1,
    )
}

# Core required backbone atoms for amino acid residues
_PROTEIN_CORE_ATOMS = frozenset({"CA", "N", "C", "O"})

# Required backbone atom positions for nucleic acids, supporting both modern prime
# and legacy star nomenclature.
_NUCLEIC_CORE_POSITIONS = (
    frozenset({"O3'", "O3*"}),
    frozenset({"C3'", "C3*"}),
    frozenset({"C4'", "C4*"}),
    frozenset({"C5'", "C5*"}),
    frozenset({"O5'", "O5*"}),
)

# Preferred candidate order for nucleic acid guide atoms
_NUCLEIC_GUIDE_CANDIDATES = (
    ("C4'", "C4*"),
    ("C3'", "C3*"),
)

# Solvent single-atom identifiers
_SOLVENT_NAMES = frozenset({"O", "OH2"})

# Hydrogen isotopes / elements
_HYDROGEN_ELEMENTS = frozenset({"H", "D"})


@dataclass
class AtomClasses:
    """Per-atom boolean classification masks for structural and chemical categories."""

    protein: np.ndarray
    nucleic: np.ndarray
    organic: np.ndarray
    solvent: np.ndarray
    inorganic: np.ndarray
    guide: np.ndarray
    backbone: np.ndarray
    sidechain: np.ndarray
    hydrogen: np.ndarray
    metal: np.ndarray

    @property
    def polymer(self) -> np.ndarray:
        """Mask identifying all polymer atoms (protein or nucleic acid)."""
        return self.protein | self.nucleic


def is_metal(elements: np.ndarray) -> np.ndarray:
    """Identify metallic elements from chemical symbols based on atomic numbers.

    Parameters
    ----------
    elements : numpy.ndarray
        Array or sequence of chemical element symbols.

    Returns
    -------
    numpy.ndarray
        Boolean array where True indicates a metallic element.
    """
    cleaned = np.char.upper(np.char.strip(np.asarray(elements).astype(str)))
    protons = np.array([ATOMIC_NUMBER.get(sym, 0) for sym in cleaned], dtype=int)

    # Periodic table metallic element intervals:
    # Alkali / alkaline earth (Li, Be: 3-4)
    # Light metals (Na, Mg, Al: 11-13)
    # Period 4 metals (K to Ga: 19-31)
    # Period 5 metals (Rb to Sn: 37-50)
    # Period 6 metals and lanthanides (Cs to Po: 55-84)
    # Period 7 metals and actinides (Fr onwards: 87+)
    return (
        ((protons >= 3) & (protons <= 4))
        | ((protons >= 11) & (protons <= 13))
        | ((protons >= 19) & (protons <= 31))
        | ((protons >= 37) & (protons <= 50))
        | ((protons >= 55) & (protons <= 84))
        | (protons >= 87)
    )


def residue_runs(atoms: np.ndarray) -> list[tuple[int, int]]:
    """Segment an atom array into contiguous residue slices based on chain/residue IDs.

    Parameters
    ----------
    atoms : numpy.ndarray
        Structured atom array with metadata fields (chain, res_id, segi).

    Returns
    -------
    list of tuple of int
        Half-open index ranges (start, stop) for each contiguous residue run.
    """
    total = len(atoms)
    if total == 0:
        return []

    available = atoms.dtype.names or ()
    grouping_keys: list[np.ndarray] = [
        np.asarray(atoms[key]).astype(str)
        for key in ("chain", "res_id", "segi")
        if key in available
    ]

    if not grouping_keys:
        return [(0, total)]

    boundaries = np.zeros(total, dtype=bool)
    for key in grouping_keys:
        boundaries[1:] |= (key[1:] != key[:-1])

    break_indices = np.concatenate(([0], np.nonzero(boundaries)[0]))
    end_indices = np.concatenate((break_indices[1:], [total]))
    return [(int(start), int(end)) for start, end in zip(break_indices, end_indices)]


def _get_atom_names(atoms: np.ndarray) -> np.ndarray:
    """Extract stripped, uppercase atom names from an atom array."""
    field_names = atoms.dtype.names or ()
    if "atom_name" in field_names:
        return np.char.upper(np.char.strip(atoms["atom_name"].astype(str)))
    return np.full(len(atoms), "", dtype=object).astype(str)


def _get_element_symbols(atoms: np.ndarray, names: np.ndarray) -> np.ndarray:
    """Extract stripped, uppercase element symbols or infer them from atom names."""
    field_names = atoms.dtype.names or ()
    if "element" in field_names:
        elements = np.char.upper(np.char.strip(atoms["element"].astype(str)))
        if np.any(elements != ""):
            return elements

    # Fallback to the leading character of the atom name when element is unavailable
    return np.array([name[:1] for name in names], dtype="U2")


def _find_first_matching_atom(residue_names: np.ndarray, candidates: Sequence[str]) -> int | None:
    """Return the relative index of the first atom in the residue matching any candidate."""
    for candidate in candidates:
        matches = np.nonzero(residue_names == candidate)[0]
        if matches.size > 0:
            return int(matches[0])
    return None


def classify_atoms(atoms: np.ndarray) -> AtomClasses:
    """Classify atoms into structural, chemical, and functional categories.

    Parameters
    ----------
    atoms : numpy.ndarray
        Structured atom array containing atom names and optional metadata.

    Returns
    -------
    AtomClasses
        Container of boolean masks for all classification categories.
    """
    count = len(atoms)
    names = _get_atom_names(atoms)
    elements = _get_element_symbols(atoms, names)

    protein = np.zeros(count, dtype=bool)
    nucleic = np.zeros(count, dtype=bool)
    organic = np.zeros(count, dtype=bool)
    solvent = np.zeros(count, dtype=bool)
    inorganic = np.zeros(count, dtype=bool)
    guide = np.zeros(count, dtype=bool)

    hydrogen = np.isin(elements, list(_HYDROGEN_ELEMENTS))
    metal = is_metal(elements)

    for start, stop in residue_runs(atoms):
        res_names = names[start:stop]
        res_elements = elements[start:stop]
        present_names = set(res_names.tolist())

        is_protein_res = _PROTEIN_CORE_ATOMS.issubset(present_names)
        is_nucleic_res = all(
            bool(pos_set & present_names)
            for pos_set in _NUCLEIC_CORE_POSITIONS
        )

        if is_protein_res:
            protein[start:stop] = True
            ca_idx = _find_first_matching_atom(res_names, ("CA",))
            if ca_idx is not None:
                guide[start + ca_idx] = True

        elif is_nucleic_res:
            nucleic[start:stop] = True
            for candidates in _NUCLEIC_GUIDE_CANDIDATES:
                guide_idx = _find_first_matching_atom(res_names, candidates)
                if guide_idx is not None:
                    guide[start + guide_idx] = True
                    break

        elif np.any(res_elements == "C"):
            organic[start:stop] = True

        elif (stop - start == 1) and bool(present_names & _SOLVENT_NAMES):
            solvent[start:stop] = True

        elif not np.all(hydrogen[start:stop]):
            inorganic[start:stop] = True

    polymer = protein | nucleic
    is_backbone_atom = np.isin(names, BACKBONE_NAMES)
    backbone = polymer & is_backbone_atom
    sidechain = polymer & ~is_backbone_atom

    return AtomClasses(
        protein=protein,
        nucleic=nucleic,
        organic=organic,
        solvent=solvent,
        inorganic=inorganic,
        guide=guide,
        backbone=backbone,
        sidechain=sidechain,
        hydrogen=hydrogen,
        metal=metal,
    )
