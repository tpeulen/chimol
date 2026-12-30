"""Viewer: the bonds methods (a mixin; see viewer.py)."""
from __future__ import annotations

import logging

from ._common import (  # noqa: F401
    _DISPLAY_CONFIG,
    _build_bond_pairs,
    build_bond_pairs_by_element,
    np,
)
from ._surface import Base

logger = logging.getLogger(__name__)


class BondsMixin(Base):
    # ------------------------------------------------------------------
    # Bonds (PyMOL ``bond`` / ``unbond`` / ``get_bonds``)
    # ------------------------------------------------------------------
    @staticmethod
    def _bond_key(i: int, j: int) -> tuple[int, int]:
        """Canonical key for a bond: sorted, so i-j and j-i are one bond."""
        a, b = int(i), int(j)
        return (a, b) if a <= b else (b, a)
    def _apply_bond_edits(self, pairs: np.ndarray | None) -> np.ndarray | None:
        """Replay the manual bond edits over a freshly inferred bond list.

        Called wherever ``_infer_bonds`` result is stored, which is the only way
        a hand-made bond survives a coordinate change.

        Parameters
        ----------
        pairs : numpy.ndarray or None
            Inferred ``(N, 2)`` bond list.

        Returns
        -------
        numpy.ndarray or None
            The list with manual additions merged in and removals taken out.
        """
        edits = self._bond_edits or {}
        added = edits.get("added") or {}
        removed = edits.get("removed") or set()
        if not added and not removed:
            return pairs

        keys: list[tuple[int, int]] = []
        if pairs is not None:
            arr = np.asarray(pairs, dtype=int)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                keys = [self._bond_key(a, b) for a, b in arr[:, :2]]
        live = [k for k in keys if k not in removed]
        seen = set(live)
        for key in added:
            if key not in seen and key not in removed:
                live.append(key)
                seen.add(key)
        if not live:
            return np.zeros((0, 2), dtype=int)
        return np.asarray(live, dtype=int)
    def bond_list(self) -> np.ndarray:
        """Current bonds as an ``(N, 2)`` array of atom indices."""
        pairs = self._bond_pairs
        if pairs is None:
            return np.zeros((0, 2), dtype=int)
        arr = np.asarray(pairs, dtype=int)
        if arr.ndim != 2 or arr.shape[1] < 2:
            return np.zeros((0, 2), dtype=int)
        return arr[:, :2]
    def bond_order(self, i: int, j: int) -> int:
        """Order of one bond. Inferred bonds are single unless said otherwise."""
        edits = self._bond_edits or {}
        return int((edits.get("added") or {}).get(self._bond_key(i, j), 1))
    def bond_orders(self, pairs: np.ndarray | None = None) -> np.ndarray:
        """Orders of many bonds at once, aligned with ``bond_list()`` rows.

        A bond is order 1 unless a bond edit said otherwise, and almost all
        of them are, so the edits' dict is the only thing consulted: the
        per-pair loop this replaces was a thousand dictionary misses per
        scene build to learn what was already known. *pairs*, when given,
        selects and returns one order per row of that array -- the filtered
        bond list a representation actually draws.
        """
        arr = np.asarray(self.bond_list() if pairs is None else pairs, dtype=int)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return np.ones(arr.shape[0] if arr.ndim == 2 else 0, dtype=int)
        orders = np.ones(arr.shape[0], dtype=int)
        added = (self._bond_edits or {}).get("added") or {}
        if not added:
            return orders
        first, second = arr[:, 0], arr[:, 1]
        lo = np.minimum(first, second)
        hi = np.maximum(first, second)
        for (i, j), order in added.items():
            hit = (lo == i) & (hi == j)
            if hit.any():
                orders[hit] = int(order)
        return orders
    def add_bond(self, i: int, j: int, order: int = 1) -> bool:
        """Bond two atoms. False when they are already bonded or i == j.

        Parameters
        ----------
        i, j : int
            Atom indices within the active object.
        order : int, optional
            Bond order; 1 unless given.
        """
        if int(i) == int(j):
            return False
        coords = self._all_atom_coords
        if coords is None:
            return False
        n_atoms = int(np.asarray(coords).shape[0])
        if not (0 <= int(i) < n_atoms and 0 <= int(j) < n_atoms):
            return False

        key = self._bond_key(i, j)
        existing = {self._bond_key(a, b) for a, b in self.bond_list()}
        edits = self._bond_edits or {"added": {}, "removed": set()}
        # An explicit `bond` outranks an earlier `unbond` of the same pair.
        edits.setdefault("removed", set()).discard(key)
        if key in existing:
            # Already bonded: record the order anyway, since `bond a, b, 2` on an
            # existing single bond is how its order is changed.
            edits.setdefault("added", {})[key] = int(order)
            self._bond_edits = edits
            return False
        edits.setdefault("added", {})[key] = int(order)
        self._bond_edits = edits
        self._bond_pairs = self._apply_bond_edits(self._bond_pairs)
        self.update_view()
        return True
    def remove_bonds(self, pairs: list[tuple[int, int]]) -> int:
        """Remove bonds between the given index pairs. Returns how many went.

        Pairs that are not bonded are skipped rather than reported: ``unbond``
        takes two *selections* and removes every bond between them, so most
        candidate pairs in a real call are legitimately not bonded.
        """
        if not pairs:
            return 0
        existing = {self._bond_key(a, b) for a, b in self.bond_list()}
        edits = self._bond_edits or {"added": {}, "removed": set()}
        removed = edits.setdefault("removed", set())
        added = edits.setdefault("added", {})
        gone = 0
        for i, j in pairs:
            key = self._bond_key(i, j)
            if key not in existing:
                continue
            removed.add(key)
            added.pop(key, None)
            gone += 1
        if gone:
            self._bond_edits = edits
            self._bond_pairs = self._apply_bond_edits(self._bond_pairs)
            self.update_view()
        return gone
    def _unbonded_atom_mask(self) -> np.ndarray | None:
        """Atoms that take part in no bond at all.

        These are what PyMOL calls nonbonded -- ordered waters, free ions -- and
        the only atoms its ``nonbonded_size`` shrinks. Derived from the inferred
        bond list so it agrees with the ``nonbonded`` selection keyword rather
        than being a second, drifting opinion about what counts as solvent.

        Returns
        -------
        numpy.ndarray or None
            Boolean mask over all atoms, or None when no bonds are known -- in
            which case no atom should be treated as nonbonded, since every atom
            would otherwise qualify.
        """
        pairs = self._bond_pairs
        coords = self._all_atom_coords
        if pairs is None or coords is None:
            return None
        pairs = np.asarray(pairs, dtype=int)
        if pairs.ndim != 2 or pairs.size == 0:
            return None
        n_atoms = int(np.asarray(coords).shape[0])
        bonded = np.zeros(n_atoms, dtype=bool)
        flat = pairs.reshape(-1)
        flat = flat[(flat >= 0) & (flat < n_atoms)]
        bonded[flat] = True
        return ~bonded
    def _infer_bonds(self, coords, atoms) -> np.ndarray | None:
        """Infer covalent bonds from radii, as PyMOL does.

        A single global distance cutoff has to be wide enough for the longest real
        bond, which makes it wide enough for a mere *contact* between two heavier
        atoms -- and every bond-based selection inherits the false bonds that
        follow. Per-element radii fix that at the source.

        Falls back to the old global cutoff when the structure carries no radii,
        since some coordinate-only objects do.
        """
        if coords is None:
            return None
        raw = np.asarray(coords, dtype=float)

        # A gigastructure (millions of atoms) is opened to be *looked at*, not
        # bonded: the neighbour grid it would take is gigabytes and the pair
        # list minutes, and no sticks representation survives at that scale
        # anyway. The cap sits above the largest model that worked before this
        # guard (the 234k-bead nuclear pore, whose beads skip this path).
        if raw.shape[0] > 400_000:
            logger.info(
                "skipping bond inference on %d atoms (gigastructure guard)",
                raw.shape[0],
            )
            return None

        names = (atoms.dtype.names or ()) if atoms is not None else ()
        if atoms is not None and "radius" in names and len(atoms) == raw.shape[0]:
            radii = np.asarray(atoms["radius"], dtype=float)
            if np.any(radii > 0):
                elements = (
                    atoms["element"] if "element" in names
                    else np.full(len(atoms), "C")
                )
                sticks_cfg = _DISPLAY_CONFIG.get("sticks", {})
                return build_bond_pairs_by_element(
                    raw, radii, elements,
                    cutoff=float(sticks_cfg.get("connect_cutoff", 0.35)),
                )

        sticks_cfg = _DISPLAY_CONFIG.get("sticks", {})
        max_bond_len = float(sticks_cfg.get("bond_max_length", 1.9))
        if np.isfinite(max_bond_len) and max_bond_len > 0.0:
            return _build_bond_pairs(raw, max_bond_len)
        return None
