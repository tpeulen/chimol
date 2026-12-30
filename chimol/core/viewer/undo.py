"""Viewer: the undo methods (a mixin; see viewer.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    UndoRing,
)
from ._surface import Base


class UndoMixin(Base):
    def push_undo(self, *, object_id: str | None = None) -> bool:
        """Snapshot an object's coordinates onto its undo ring (PyMOL ``push_undo``).

        Parameters
        ----------
        object_id : str, optional
            Object to snapshot; defaults to the active one.

        Returns
        -------
        bool
            False when there is no such object, or it carries no coordinates.

        See Also
        --------
        chimol.core.services.undo.UndoRing : the ring, and why it is not a stack pair.
        """
        target = object_id or self._active_object_id
        entry = self.objects.get(target) if target else None
        state = getattr(entry, "state", None)
        if state is None:
            return False
        return self._undo_ring(target).push(state)
    def undo(self, *, direction: int = -1, object_id: str | None = None) -> str:
        """Undo or redo an object's last coordinate change (PyMOL ``undo``/``redo``).

        Parameters
        ----------
        direction : int, optional
            ``-1`` to undo, ``+1`` to redo. One routine serves both, as
            ``ObjectMoleculeUndo`` does: it leaves the present state in the ring
            before stepping, so the walk is reversible.
        object_id : str, optional
            Object to act on; defaults to the active one.

        Returns
        -------
        str
            ``"restored"``, ``"empty"`` when the history holds nothing in that
            direction, ``"resized"`` when the atom count has changed since the
            snapshot -- PyMOL refuses that too, since old coordinates cannot be
            poured into a differently sized object -- or ``"no object"``.
        """
        target = object_id or self._active_object_id
        entry = self.objects.get(target) if target else None
        state = getattr(entry, "state", None)
        if state is None:
            return "no object"

        outcome = self._undo_ring(target).step(state, direction)
        if outcome != "restored":
            return outcome

        if target == self._active_object_id:
            # The globals mirror the active object's arrays.
            self._coords = state.coords
            self._center = state.center
            self._radius = state.radius
        self.update_view()
        return "restored"
    def undo_depth(self, *, object_id: str | None = None) -> int:
        """Number of coordinate snapshots stored for an object."""
        target = object_id or self._active_object_id
        ring = self._undo_rings.get(target) if target else None
        return ring.depth() if ring is not None else 0
    def _undo_ring(self, object_id: str) -> UndoRing:
        """The undo ring for an object, created on first use."""
        ring = self._undo_rings.get(object_id)
        if ring is None:
            ring = UndoRing()
            self._undo_rings[object_id] = ring
        return ring
