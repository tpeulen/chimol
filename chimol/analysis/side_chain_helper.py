"""Side-chain helper for cartoon and ribbon representations.

When cartoon ribbons and stick or line representations are displayed together
on protein residues, the standard peptide backbone bonds run inside the cartoon
ribbon and poke out visually. The side-chain helper suppresses these backbone
bonds in stick and line rendering so that side chains cleanly emerge from the
cartoon ribbon.

The helper operates as a bond-level filter rather than an atom filter:
- Atoms remain in the data model and retain their coordinates, selections,
  and pickability.
- Only bonds between polymer atoms that are both covered by an active cartoon
  representation are eligible for suppression.
- Specific backbone bonds are hidden:
  * Carbonyl carbon to alpha carbon (C-CA),
  * Backbone nitrogen to alpha carbon (N-CA),
  * Backbone peptide bond (C-N),
  * Carbonyl oxygen bond (C-O, C-OXT),
  * Hydrogens attached to CA or N.
- Key exceptions preserve visual continuity:
  * Side-chain anchor bond CA-CB is always preserved.
  * Proline's N-CA bond is always preserved because it forms part of the
    pyrrolidine ring.
  * Cartoon boundary atoms (atoms covered by cartoon but bonded to polymer
    neighbours outside the cartoon) preserve their backbone bonds so sticks
    connecting across the boundary remain attached.
"""

from __future__ import annotations

import numpy as np

__all__ = ["mark_cartoon_boundary_atoms", "hidden_backbone_bonds"]


def _extract_str_field(atoms, name: str) -> np.ndarray | None:
    """Extract a field from structured atoms as uppercase, stripped strings."""
    if atoms is None:
        return None
    dtype = getattr(atoms, "dtype", None)
    names = getattr(dtype, "names", None)
    if not names or name not in names:
        return None
    return np.char.upper(np.char.strip(np.asarray(atoms[name]).astype(str)))


# Backward-compatible alias
_field = _extract_str_field


def mark_cartoon_boundary_atoms(
    bonds: np.ndarray, cartoon: np.ndarray, polymer: np.ndarray
) -> np.ndarray:
    """Identify polymer atoms at the boundary of a cartoon-covered segment.

    A cartoon boundary atom is defined as a polymer atom with an active cartoon
    that is bonded to at least one polymer neighbour without an active cartoon.
    These boundary atoms retain their backbone bonds so stick/line representations
    remain connected at the boundary rather than floating disconnected.

    Parameters
    ----------
    bonds : ndarray of int, shape (M, 2)
        Indices of bonded atom pairs.
    cartoon : ndarray of bool
        Boolean mask indicating whether cartoon is enabled per atom.
    polymer : ndarray of bool
        Boolean mask indicating whether each atom belongs to a polymer chain.

    Returns
    -------
    ndarray of bool
        Boolean mask of shape (N,) indicating marked boundary atoms.
    """
    n_atoms = len(cartoon)
    marked = np.zeros(n_atoms, dtype=bool)
    if bonds.size == 0 or len(polymer) != n_atoms:
        return marked

    u = bonds[:, 0]
    v = bonds[:, 1]
    both_polymer = polymer[u] & polymer[v]

    # Boundary: atom with cartoon bonded to polymer atom without cartoon
    u_boundary = both_polymer & cartoon[u] & ~cartoon[v]
    v_boundary = both_polymer & cartoon[v] & ~cartoon[u]

    if u_boundary.any():
        np.logical_or.at(marked, u[u_boundary], True)
    if v_boundary.any():
        np.logical_or.at(marked, v[v_boundary], True)

    return marked


def hidden_backbone_bonds(
    atoms,
    bonds: np.ndarray,
    cartoon: np.ndarray,
    polymer: np.ndarray,
) -> np.ndarray:
    """Identify backbone bonds to suppress when cartoon is enabled.

    Determines which bonds in stick and line representations should be hidden
    because they run inside an active cartoon ribbon.

    Parameters
    ----------
    atoms : numpy structured array
        Atom table containing at least ``atom_name`` and ``element`` fields.
        ``res_name`` is checked for the Proline exception.
    bonds : ndarray of int, shape (M, 2)
        Indices of bonded atom pairs.
    cartoon : ndarray of bool
        Boolean mask indicating whether cartoon is enabled per atom.
    polymer : ndarray of bool
        Boolean mask indicating whether each atom belongs to a polymer chain.

    Returns
    -------
    ndarray of bool
        Boolean mask of shape (M,) where True means the bond should be hidden.
    """
    n_bonds = bonds.shape[0] if bonds.ndim == 2 else 0
    if n_bonds == 0:
        return np.zeros(0, dtype=bool)

    atom_names = _extract_str_field(atoms, "atom_name")
    elements = _extract_str_field(atoms, "element")
    if atom_names is None or elements is None:
        return np.zeros(n_bonds, dtype=bool)

    u = bonds[:, 0]
    v = bonds[:, 1]

    # Pre-check eligibility: both atoms must belong to polymer and have cartoon on
    eligible = polymer[u] & polymer[v] & cartoon[u] & cartoon[v]
    if not eligible.any():
        return np.zeros(n_bonds, dtype=bool)

    # Determine boundary atoms where cartoon meets non-cartoon segments
    marked = mark_cartoon_boundary_atoms(bonds, cartoon, polymer)

    # Atom classification masks across all atoms
    is_ca = (elements == "C") & (atom_names == "CA")
    is_c = (elements == "C") & (atom_names == "C")
    is_n = (elements == "N") & (atom_names == "N")
    is_o = (elements == "O") & ((atom_names == "O") | (atom_names == "OXT"))
    is_h = elements == "H"

    hidden = np.zeros(n_bonds, dtype=bool)

    # 1. Carbonyl carbon to alpha carbon (C - CA)
    # Hidden unless the carbonyl carbon is at the cartoon boundary
    c_ca_u = is_c[u] & is_ca[v]
    c_ca_v = is_c[v] & is_ca[u]
    hidden |= (c_ca_u & ~marked[u]) | (c_ca_v & ~marked[v])

    # 2. Peptide bond (C - N)
    # Hidden unless the backbone nitrogen is at the cartoon boundary
    c_n_u = is_c[u] & is_n[v]
    c_n_v = is_c[v] & is_n[u]
    hidden |= (c_n_u & ~marked[v]) | (c_n_v & ~marked[u])

    # 3. Carbonyl oxygen (C - O, C - OXT)
    # Hidden unless the carbonyl carbon is at the cartoon boundary
    c_o_u = is_c[u] & is_o[v]
    c_o_v = is_c[v] & is_o[u]
    hidden |= (c_o_u & ~marked[u]) | (c_o_v & ~marked[v])

    # 4. Backbone nitrogen to alpha carbon (N - CA)
    # Hidden unless N is at the cartoon boundary or residue is Proline
    # (Proline's pyrrolidine ring requires N-CA to stay closed)
    res_names = _extract_str_field(atoms, "res_name")
    is_pro_atom = (res_names == "PRO") if res_names is not None else np.zeros(len(atom_names), dtype=bool)

    n_ca_u = is_n[u] & is_ca[v]
    n_ca_v = is_n[v] & is_ca[u]
    pro_bond = is_pro_atom[u] | is_pro_atom[v]
    hidden |= (n_ca_u & ~marked[u] & ~pro_bond) | (n_ca_v & ~marked[v] & ~pro_bond)

    # 5. Backbone hydrogens on CA (CA - H)
    ca_h = (is_ca[u] & is_h[v]) | (is_ca[v] & is_h[u])
    hidden |= ca_h

    # 6. Backbone hydrogens on N (N - H)
    n_h = (is_n[u] & is_h[v]) | (is_n[v] & is_h[u])
    hidden |= n_h

    # Only eligible bonds are hidden
    hidden &= eligible
    return hidden
