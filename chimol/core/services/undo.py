"""Per-object circular undo buffer for spatial coordinates.

Maintains an in-memory ring buffer of coordinate snapshots per object.
Unlike general-purpose command or scene history, coordinate undo operates
specifically on geometric conformations and spatial positions (atom Cartesian
coordinates, bounding centers, extents, and multi-frame trajectory positions).
Other object modifications, such as visual representations, color schemes,
or object deletions, are outside its domain.

Reversibility is achieved via a symmetric single-ring walk: when moving backward
(undo) or forward (redo), the active state is recorded at the current slot before
stepping the index. When stepping into a valid snapshot, its coordinates are
applied and the slot is vacated. If the target slot is empty or if the atom
count has changed, the move is safely rolled back without mutating the object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["UNDO_SLOTS", "CoordinateSnapshot", "UndoRing"]

#: Number of snapshot slots per object ring buffer.
UNDO_SLOTS: int = 16

#: Coordinate-bearing attribute names saved within each snapshot.
_COORDINATE_FIELDS: tuple[str, ...] = (
    "coords",
    "all_atom_coords",
    "frames",
    "center",
    "radius",
)


@dataclass
class CoordinateSnapshot:
    """Captured coordinates and atom count for an object at a single point in time.

    Attributes
    ----------
    arrays : dict[str, Any]
        Dictionary mapping coordinate attribute names to their copied values.
    atom_xyz : np.ndarray | None
        Defensive copy of the structured atom array coordinates, if present.
    n_atoms : int
        The atom count when the snapshot was recorded.
    """

    arrays: dict[str, Any]
    atom_xyz: np.ndarray | None
    n_atoms: int


def _atom_count(state: Any) -> int:
    """Determine the number of atoms represented by the given state."""
    atoms = getattr(state, "atoms", None)
    if atoms is not None:
        try:
            return int(len(atoms))
        except (TypeError, ValueError):
            pass
    for attr in ("all_atom_coords", "coords"):
        val = getattr(state, attr, None)
        if val is not None:
            try:
                arr = np.asarray(val)
                if arr.ndim >= 1 and arr.shape[0] > 0:
                    return int(arr.shape[0])
            except Exception:
                pass
    return 0


def _capture(state: Any) -> CoordinateSnapshot | None:
    """Capture a snapshot of coordinate data from the state, or None if none exist."""
    arrays: dict[str, Any] = {}
    has_coords = False

    for attr in _COORDINATE_FIELDS:
        val = getattr(state, attr, None)
        if val is None:
            arrays[attr] = None
        elif isinstance(val, np.ndarray):
            arrays[attr] = val.copy()
            has_coords = True
        else:
            arrays[attr] = val

    atom_xyz: np.ndarray | None = None
    atoms = getattr(state, "atoms", None)
    if atoms is not None and hasattr(atoms, "dtype") and atoms.dtype.names and "xyz" in atoms.dtype.names:
        try:
            atom_xyz = np.asarray(atoms["xyz"], dtype=float).copy()
            has_coords = True
        except Exception:
            atom_xyz = None

    if not has_coords:
        return None

    return CoordinateSnapshot(
        arrays=arrays,
        atom_xyz=atom_xyz,
        n_atoms=_atom_count(state),
    )


def _restore(state: Any, snapshot: CoordinateSnapshot) -> None:
    """Apply snapshot coordinates back onto the target state."""
    for attr, val in snapshot.arrays.items():
        if isinstance(val, np.ndarray):
            setattr(state, attr, val.copy())
        else:
            setattr(state, attr, val)

    if snapshot.atom_xyz is not None:
        atoms = getattr(state, "atoms", None)
        if atoms is not None and hasattr(atoms, "dtype") and atoms.dtype.names and "xyz" in atoms.dtype.names:
            atoms["xyz"] = snapshot.atom_xyz


@dataclass
class UndoRing:
    """Circular ring buffer holding coordinate snapshots for an object.

    Attributes
    ----------
    slots : list[CoordinateSnapshot | None]
        Fixed-size circular list of snapshot slots.
    iterator : int
        Current cursor position within the ring.
    """

    slots: list[CoordinateSnapshot | None] = field(
        default_factory=lambda: [None] * UNDO_SLOTS
    )
    iterator: int = 0

    def push(self, state: Any) -> bool:
        """Record the current coordinates into the ring.

        Parameters
        ----------
        state : Any
            Object state carrying coordinates.

        Returns
        -------
        bool
            True if coordinates were captured and stored; False if state has no coordinates.
        """
        snapshot = _capture(state)
        if snapshot is None:
            return False

        self.slots[self.iterator] = snapshot
        self.iterator = (self.iterator + 1) % UNDO_SLOTS
        return True

    def step(self, state: Any, direction: int) -> str:
        """Walk the ring buffer in the given direction (negative for undo, positive for redo).

        Parameters
        ----------
        state : Any
            The current object state to modify in place.
        direction : int
            Negative (-1) to undo, positive (+1) to redo.

        Returns
        -------
        str
            "restored" on success,
            "empty" if no history exists in that direction,
            "resized" if the atom count does not match the snapshot.
        """
        step_offset = 1 if direction >= 0 else -1
        target_idx = (self.iterator + step_offset) % UNDO_SLOTS
        target_snapshot = self.slots[target_idx]

        if target_snapshot is None:
            return "empty"

        if target_snapshot.n_atoms != _atom_count(state):
            return "resized"

        # Deposit current state so reversing direction restores it
        self.slots[self.iterator] = _capture(state)
        self.iterator = target_idx
        _restore(state, target_snapshot)
        self.slots[self.iterator] = None
        return "restored"

    def depth(self) -> int:
        """Return the count of active snapshots stored in the ring."""
        return sum(1 for slot in self.slots if slot is not None)
