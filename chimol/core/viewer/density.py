"""Which density does an unqualified gesture mean? One policy, stated once.

Two call sites used to carry the same answer under different rules --
``VolumesMixin._volview_for`` with no name (the active object's volume,
else the viewer's open-volume slot) and the density panel's
``VolumeViewModel._grid`` unpinned (active, then the newest density) --
and the space between the rules was a defect class: a scene with a map,
an annotation object made active by a wizard, and two ``.tomo.pto``
volumes let the crosshair read one volume while the panel edited
another, and neither could say which rule the other was following.

The rule lives here now, for every reader:

1. an **explicit** choice (an object id, the panel's pinned selection)
   is the caller's business -- this function never sees it;
2. with nothing chosen, the **active** object's density wins -- clicking
   a map in the object list points both the gestures and the panel at it;
3. otherwise the **newest** density -- last in object-list order, the
   order the object list draws and the user can see, not a private
   open-order list that a failed session reopen can leave pointing at a
   view no entry holds.

``predicate`` narrows what counts as a density: pass
:func:`chimol.render.vol.is_vol_view` for the gestures that mean a
``.tomo.pto`` volume specifically, nothing for any density (a map grid
too). The narrowing never changes the *rule*, only the candidates --
which is the whole point of keeping it in one place.
"""

from __future__ import annotations

from typing import Any, Callable, Hashable, Mapping


def state_density(state) -> Any:
    """The density an object state carries: a map grid or a `.tomo.pto` VolView.

    Both live in ``state.volume`` -- the VolView reuses the map field
    and every panel control works on it 1:1 -- so one question
    is all any reader needs.
    """
    return getattr(state, "volume", None)


def resolve_density(
    objects: Mapping[Hashable, Any],
    active_id: Hashable | None = None,
    *,
    predicate: Callable[[Any], bool] | None = None,
) -> tuple[Hashable | None, Any]:
    """The density behind an unqualified reference, as ``(object_id, density)``.

    ``objects`` is the viewer's registry (any mapping; its insertion order
    is the object list's order), ``active_id`` its active object. The
    active object's density first; failing that, the newest one. ``(None,
    None)`` when the scene holds nothing that qualifies. Never raises for
    a missing active id; an entry without a state or without a density
    simply carries no vote.

    ``predicate`` narrows the candidates (see the module docstring): the
    rule -- active, then newest -- is the same for every caller.
    """

    def _density_of(entry: Any) -> Any:
        density = state_density(getattr(entry, "state", None))
        if density is None:
            return None
        if predicate is not None and not predicate(density):
            return None
        return density

    if active_id is not None:
        density = _density_of(objects.get(active_id))
        if density is not None:
            return active_id, density
    for object_id, entry in reversed(list(objects.items())):
        density = _density_of(entry)
        if density is not None:
            return object_id, density
    return None, None
