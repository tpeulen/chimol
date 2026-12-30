from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def _copy_array(value):
    """Return a defensive copy of arbitrary array-like payloads."""

    if value is None:
        return None
    try:
        return np.array(value, copy=True)
    except Exception:
        try:
            return copy.deepcopy(value)
        except Exception:
            return value


def _coerce_covariance_array(value):
    """Normalize covariance payloads into ``(N, 3, 3)`` arrays."""

    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=float)
    except Exception:
        return None
    if arr.ndim == 3 and arr.shape[1:] == (3, 3):
        return arr
    if arr.ndim == 2 and arr.shape[1] == 9:
        return arr.reshape(-1, 3, 3)
    if arr.ndim == 2 and arr.shape[1] == 6:
        out = np.zeros((arr.shape[0], 3, 3), dtype=float)
        out[:, 0, 0] = arr[:, 0]
        out[:, 1, 1] = arr[:, 1]
        out[:, 2, 2] = arr[:, 2]
        out[:, 0, 1] = out[:, 1, 0] = arr[:, 3]
        out[:, 0, 2] = out[:, 2, 0] = arr[:, 4]
        out[:, 1, 2] = out[:, 2, 1] = arr[:, 5]
        return out
    return None


@dataclass
class _MolViewObjectState:
    coords: Optional[np.ndarray] = None
    center: Optional[np.ndarray] = None
    raw_center: Optional[np.ndarray] = None
    radius: float = 1.0
    atoms: Optional[np.ndarray] = None
    all_atom_coords: Optional[np.ndarray] = None
    all_atom_res_ids: Optional[np.ndarray] = None
    all_atom_radii: Optional[np.ndarray] = None
    atom_features: dict[str, object] = field(default_factory=dict)
    atom_feature_meta: dict[str, dict] = field(default_factory=dict)
    residue_ids: Optional[np.ndarray] = None
    residue_names: Optional[np.ndarray] = None
    residue_oneletter: Optional[np.ndarray] = None
    residue_chain_ids: Optional[np.ndarray] = None
    selected_residues: list[int] = field(default_factory=list)
    color_mode: str = "single"
    colors_per_ca: Optional[np.ndarray] = None
    colors_per_residue_override: Optional[np.ndarray] = None
    colors_per_atom_override: Optional[np.ndarray] = None
    secondary_structure: Optional[np.ndarray] = None
    #: ``(n_res, 3)`` atom indices of each residue's N, C and O -- see
    #: :func:`~chimol.geometry.cartoon.backbone_index_map`. Pure topology, so it
    #: survives a trajectory frame change, where only ``atoms["xyz"]`` is
    #: replaced. Consulted *only* on that path and cleared wherever the topology
    #: is genuinely rebuilt, so it cannot drift from the atom array.
    backbone_map: Optional[np.ndarray] = None
    #: Frame position actually shown, which may sit between two stored frames.
    frame_position: float = 0.0
    #: A voxel map, when this object is one -- see :mod:`chimol.core.model.volume` --
    #: **or** a `.tomo.pto` streaming volume (a
    #: :class:`~chimol.render.vol.VolView`; PRD-122: the VolView deliberately
    #: reuses the map field so every Density panel control works 1:1 -- tell
    #: them apart with :func:`chimol.render.vol.is_vol_view`). A map object
    #: has no ``coords``, so every path that assumes coordinates has to
    #: ask about this too rather than skipping the object silently.
    volume: Optional[object] = None
    #: Contours to draw on ``volume``: ``[{"level": float, "color": (r,g,b,a),
    #: "style": "surface"|"mesh"}]``. A list because reading a density means
    #: seeing more than one level at once -- a dense core inside a diffuse shell.
    volume_levels: list = field(default_factory=list)
    #: Continuous smoothing override for the contour, in relaxation passes.
    #: ``-1`` follows the quality preset; ``0..N`` pins it. Set from the
    #: Density panel's Smooth slider.
    volume_smoothing: int = -1
    #: For a mean-position object (``av_<position>_mp``): the object id of
    #: the accessible volume it is the mean of, so a wizard pick on the bead
    #: can reach the dye cloud behind it.
    mp_for_av: str | None = None
    #: The one-bead object at an AV's mean position (``av_<position>_mp``),
    #: so a dye can be deleted with its marker and distances can be rebuilt.
    av_mean_object_id: str | None = None
    #: The rotamers conformer ensemble object (``<position>_rotamers``)
    #: associated with an AV object.
    av_rotamers_object_id: str | None = None
    #: For a rotamers conformers object: the object id of the AV it belongs to.
    rotamers_for_av: str | None = None
    #: An accessible-volume object, when this object is one -- see
    #: :mod:`chimol.plugins.labelling.av`. An AV object carries no ``coords`` either:
    #: it is drawn from its sampled points, which ``_update_av`` turns into a
    #: surface overlay plus a mean-position marker.
    av: Optional[object] = None
    #: A `.chm.pto`/`.smlm.pto` streaming container, when this object is one
    #: (:class:`~chimol.render.chm.ContainerView`). Same reasoning: the
    #: object carries the handle, never the atoms.
    stream_view: Optional[object] = None
    #: PRD-128 WP7: this object's own ``material`` (ChimeraX's names:
    #: ``reflectivity``, ``specular_reflectivity``, ``exponent``,
    #: ``ambient_reflectivity``), set by ``material <preset>, <selection>``;
    #: ``None`` draws with the global one.
    material: Optional[dict] = None
    #: PRD-128 WP8: this object's own opacity per representation family,
    #: ``{"surface"|"cartoon"|"atoms": alpha}``, set by ``transparency``;
    #: absent families draw as their representation does.
    transparency: Optional[dict] = None
    #: PRD-128 WP12: colour this object's surface by geometry or by a map --
    #: ``{"mode": "radial"|"cylindrical"|"height"|"map", "palette": str,
    #: "range": (lo, hi) | None, "center": xyz | None, "axis": xyz | None,
    #: "map": object name}`` (world coordinates), set by ``color radial`` and
    #: ``color_by_map``; ``None`` colours it from its atoms.
    surface_coloring: Optional[dict] = None
    #: PRD-128 WP12: a map shown only near atoms (``volume_zone``):
    #: ``{"points": (n, 3) world, "range": angstroms}``, or ``None``.
    volume_zone: Optional[dict] = None
    #: World-space annotations: a list of
    #: ``{"kind": "point"|"line"|"mesh", "positions": (n, 3), ...}`` records
    #: -- landmarks, IMOD contours, ROI boxes. Drawn by the scene builder's
    #: coords-less path from *world* coordinates (``_transform_world_coords_
    #: to_scene``), so an annotation placed against a tomogram lands where
    #: the tomogram is whatever the scene anchor is. A coords-less object
    #: like this is how the annotations plugin stays a plugin: it owns the
    #: features, the core owns the one generic payload.
    annotations: list = field(default_factory=list)
    #: A pseudobond group: dashed cylinders between atom pairs of
    #: *other* objects -- crosslinks, FRET pairs, restraints. Atom references,
    #: never positions (``geometry/pseudobonds.py`` lists the keys), so the
    #: scene builder re-measures them from the current frame. The
    #: ``pseudobonds`` plugin writes it; ``None`` on every other object.
    pseudobonds: Optional[dict] = None
    #: Colour the AV surface with; a fresh default per AV is chosen by the
    #: command that created it, so two AVs in one scene are distinguishable.
    av_color: Optional[tuple] = None
    #: Per-object state of the *registered* representations (plugins'), by
    #: name -- see :mod:`chimol.core.services.representations`. The built-ins keep
    #: their own ``show_*`` flags and masks below.
    reps: dict = field(default_factory=dict)
    #: Draw this object's meshes once per transform (see :mod:`chimol.core.model.instances`).
    instances: Optional[object] = None
    representation_mode: str = "cartoon"
    trace_ups: Optional[np.ndarray] = None
    show_cartoon: bool = True
    show_trace: bool = False
    show_atoms: bool = False
    show_dots: bool = False
    show_sticks: bool = False
    # PyMOL's default pair: per-bond wireframe plus crosses on the
    # atoms that draw no bond (auto_show_lines / auto_show_nonbonded).
    show_lines: bool = False
    show_nonbonded: bool = False
    #: {atom index: text} for the label representation.
    labels: dict = field(default_factory=dict)
    show_labels: bool = True
    sidechains_visible: bool = True
    show_atom_gaussians: bool = False
    cartoon_mask: Optional[np.ndarray] = None
    ball_mask: Optional[np.ndarray] = None
    sticks_mask: Optional[np.ndarray] = None
    #: Per-atom/per-residue scoping masks for the remaining representations,
    #: ``None`` meaning *all atoms/residues* (no scoping). Set only by a scoped
    #: ``show``/``hide``/``as`` with a selection, so ``as X, sele`` changes
    #: exactly the selection and nothing outside it.
    trace_mask: Optional[np.ndarray] = None
    lines_mask: Optional[np.ndarray] = None
    nonbonded_mask: Optional[np.ndarray] = None
    label_mask: Optional[np.ndarray] = None
    dots_mask: Optional[np.ndarray] = None
    surface_mask: Optional[np.ndarray] = None
    metaball_mask: Optional[np.ndarray] = None
    bond_pairs: Optional[np.ndarray] = None
    bond_edits: dict = field(default_factory=lambda: {"added": {}, "removed": set()})
    """Manual ``bond``/``unbond`` edits, kept as *deltas* over the inferred list.

    Bonds are re-inferred from the coordinates whenever a structure is loaded or
    its coordinates change, so a hand-made bond stored only in ``bond_pairs``
    would silently disappear the next time anything moved an atom. Recording the
    edits instead and replaying them over each fresh inference is what makes
    ``bond`` stick, and it is one-directional -- the edits are the source of
    truth for the deltas, ``bond_pairs`` is derived -- so the two cannot drift.

    ``added`` maps a sorted ``(i, j)`` index pair to its bond order; ``removed``
    holds pairs to take out. Orders live here rather than as a third column of
    ``bond_pairs`` because several consumers flatten that array to ask "which
    atoms have a bond", and an order column would read as an atom index.
    """
    show_cell: bool = False
    """Whether the unit cell is drawn as a wireframe box (PyMOL's ``cell``).

    Per object, not global: two structures in a scene can come from different
    crystals, and the box belongs to the one it was read with.
    """
    symmetry: Optional[dict] = None
    """Crystal cell, space group and operators, when set or read from the file.

    ``{"cell": UnitCell, "space_group": str, "operators": [str, ...]}``. Kept on
    the object rather than globally because two loaded structures can come from
    different crystals, and a single global cell would silently expand one of them
    with the other's lattice.
    """
    masked_mask: Optional[np.ndarray] = None
    """Atoms made unpickable by ``mask``, as a boolean over all atoms.

    PyMOL's ``mask`` stops the mouse selecting an atom, which is what makes a
    molecule in front workable when another sits behind it. Kept separate from
    ``protected_mask``: one is about the mouse, the other about transforms, and
    conflating them would mean hiding an atom from selection also froze it.
    """
    protected_mask: Optional[np.ndarray] = None
    """Atoms held in place by ``protect``, as a boolean over all atoms.

    PyMOL's ``protect`` shields atoms from the editing transforms, which is how
    part of a structure is moved while the rest stays put. Stored as a mask
    rather than a list of indices so it survives an atom-count change no worse
    than the other per-atom arrays do -- and so the check at the transform seam
    is one array operation rather than a membership test per atom.
    """
    surface_visible: bool = False
    metaballs_visible: bool = False
    point_overlays: dict[str, dict] = field(default_factory=dict)
    frames: Optional[np.ndarray] = None
    frames_raw: Optional[np.ndarray] = None
    #: ``(n_frames, n_rows)`` radii, when the file gives a radius per frame. A
    #: simulation whose particles grow, or that has not created one yet, says so
    #: here; ``None`` means the one radius in ``all_atom_radii`` holds for the
    #: whole trajectory.
    frame_radii: Optional[np.ndarray] = None
    #: ``(n_frames, n_rows, 3)`` colours, when the file gives a colour per
    #: frame. This is how a particle's *state* over time reaches the picture --
    #: a cell that changes what it is doing changes colour without moving.
    frame_colors: Optional[np.ndarray] = None
    #: Rows with no size in the current frame: a bead the file has not created
    #: yet, or one that has gone. Kept apart from ``hidden_mask`` for the reason
    #: ``representation_mask`` is: they answer different questions, and one mask
    #: serving both means stepping the movie silently un-hides what you switched
    #: off. Composed in :meth:`Viewer.visible_row_mask`.
    absent_mask: Optional[np.ndarray] = None
    active_frame: int = 0
    measurements: dict[str, dict] = field(default_factory=dict)
    rmf_hierarchy: Optional[object] = None  # HierarchyNode, whoever built it
    #: Rows of the coordinate array to leave undrawn, one flag each. This is
    #: *visibility*, not representation: the hierarchy panel switches whole
    #: molecules and chains off with it, and every representation honours it.
    hidden_mask: Optional[np.ndarray] = None
    #: Per row, the resolution of the representation it belongs to; ``None``
    #: when the file states a single one. "Resolution" is residues per bead, so
    #: a larger number is a coarser depiction.
    resolutions: Optional[np.ndarray] = None
    #: Rows of the representation currently *chosen*, one flag each. Kept apart
    #: from ``hidden_mask`` deliberately: the two answer different questions --
    #: "which depiction of this model" and "which parts of it did I switch off"
    #: -- and one mask serving both means picking a resolution silently
    #: un-hides whatever you had hidden. They are combined at draw time.
    representation_mask: Optional[np.ndarray] = None
    restraints: list[dict] = field(default_factory=list)
    rmf_provenance: list[dict] = field(default_factory=list)
    rmf_frame_series: dict[str, object] = field(default_factory=dict)
    rmf_frame_metadata: dict[str, object] = field(default_factory=dict)
    rmf_resolutions: list[float] = field(default_factory=list)
    _ca_indices: Optional[np.ndarray] = None
    #: Which residue each atom belongs to, keyed on chain *and* id -- the cache
    #: :meth:`~chimol.core.viewer.Viewer._atom_residue_indices` fills in on
    #: first use. Declared here, with the rest of the state, because a field
    #: that exists only once something has written it raises ``AttributeError``
    #: on every object that took a loading path which does not: picking and
    #: per-residue visibility both read it before anything writes it.
    atom_res_index: Optional[np.ndarray] = None
    #: ``(lengths, angles)`` per frame for a trajectory with a periodic box, or
    #: ``None``. Unscaled, matching ``frames_raw``.
    cell: object = None

    def __setattr__(self, name, value):
        """Count every write to the state, whichever door it came through.

        There were two doors. The viewer's descriptors
        (:class:`_StateField`) bumped a revision counter; a great deal of code
        writes ``entry.state.field = ...`` instead -- the colour commands, the
        loaders, the trajectory service -- and those bumped nothing. So the
        scene cache could not be built on the counters alone, and fell back to
        comparing the *address* of each array a builder reads. Addresses are
        reused: `color green` freed one override array and numpy handed the
        replacement the same address and the same size, so the cache served the
        previous colour. The picture was yellow and nothing was wrong with it.

        Counting here instead makes the counters complete, because this is
        where the state is. Writing back the value that is already there is
        still not a change -- otherwise a *read* that recomputes and stores
        (the sequence strip's per-residue colours) dirties everything it looks
        at.

        Names starting with an underscore are the object's own bookkeeping and
        are not counted; a leading underscore is how a cache of other fields
        says it is not state.
        """
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        previous = self.__dict__.get(name, _UNSET)
        object.__setattr__(self, name, value)
        if previous is value or (
            isinstance(value, (bool, int, float, str, bytes))
            and type(previous) is type(value)
            and previous == value
        ):
            return
        revisions = self.__dict__.get("_field_revisions")
        if revisions is None:
            revisions = {}
            object.__setattr__(self, "_field_revisions", revisions)
        revisions[name] = revisions.get(name, 0) + 1


class _Unset:
    """A value no assignment can be, so the first write to a field counts."""

    __slots__ = ()


_UNSET = _Unset()


def copy_state(state: _MolViewObjectState) -> _MolViewObjectState:
    """Return an independent copy of an object's render state.

    Every array is copied rather than shared, which is the whole point: a copied
    object that aliased its source's coordinates would move when the original was
    transformed, and the two would be indistinguishable until someone edited one.

    Parameters
    ----------
    state : _MolViewObjectState
        The state to duplicate.

    Returns
    -------
    _MolViewObjectState
        A new state sharing nothing mutable with the original.
    """
    duplicate = _MolViewObjectState()
    for name in state.__dataclass_fields__:
        value = getattr(state, name, None)
        if isinstance(value, np.ndarray):
            setattr(duplicate, name, value.copy())
        elif isinstance(value, (list, dict, set)):
            setattr(duplicate, name, copy.deepcopy(value))
        else:
            setattr(duplicate, name, value)
    return duplicate


@dataclass
class _MolViewObjectEntry:
    object_id: str
    name: str
    state: _MolViewObjectState = field(default_factory=_MolViewObjectState)
    visible: bool = True
    placeholder: bool = False
    source_path: Optional[str] = None
    group: Optional[str] = None
    """Name of the group this object belongs to, or None for a top-level object.

    Membership is stored on the member rather than as a list on the group, so
    there is exactly one place that says where an object sits. A list on the
    group plus a back-pointer here would be two, and the two would drift the
    first time an object was deleted -- which is the failure this codebase keeps
    finding in its own colour, keyword and representation state.
    """
    built_scene_objects: Optional[list] = field(default=None, repr=False, compare=False)
    #: What :attr:`built_scene_objects` was built from -- see
    #: :func:`build_fingerprint`. Equal means the geometry is still correct,
    #: which is how a change to one object stops costing a rebuild of every
    #: object in the scene.
    built_fingerprint: Optional[tuple] = field(default=None, repr=False, compare=False)
    """The :class:`SceneObject` list this object last built, for
    :meth:`~chimol.core.viewer.Viewer.update_view`'s visibility-only path.

    Rebuilding a cartoon, a surface mesh and every other representation is
    real work -- a marching-cubes surface on 148L alone was measured in the
    tens of milliseconds -- and none of it depends on whether the object is
    *drawn*. Disabling one object used to pay that cost for *every visible
    object in the scene*, because ``update_view`` rebuilt everything on every
    call with no way to tell "only a boolean changed" from "the geometry
    moved". This is that memory: what got built, so a pure visibility flip can
    hand the same list back rather than re-deriving it.
    """
    built_generation: int = field(default=-1, repr=False, compare=False)
    """The :attr:`Viewer._scene_build_generation` this entry was built at.

    A full rebuild (the only kind that can happen for a reason *other* than
    this object's own ``visible`` flag -- colouring, editing, a representation
    change, `set`, all of it) bumps the generation and always rebuilds
    unconditionally, so it can never read stale. The visibility-only path
    trusts :attr:`built_scene_objects` exactly when this still matches the
    current generation; anything older is rebuilt for real. An object that has
    never been visible carries the default ``-1``, which matches no
    generation and so is never mistaken for a cache hit.
    """

    def forget_geometry(self) -> None:
        """Drop what this object was drawn with; the next build makes it again."""
        self.built_scene_objects = None
        self.built_fingerprint = None
        self.built_generation = -1

    def held_bytes(self) -> int:
        """Bytes of the arrays this object keeps: atoms, frames, colours, map."""
        total, seen = 0, set()
        todo = [vars(self.state), getattr(self.state.volume, "__dict__", None)]
        while todo:
            value = todo.pop()
            if isinstance(value, np.ndarray):
                if id(value) not in seen:
                    seen.add(id(value))
                    total += value.nbytes
            elif isinstance(value, dict):
                todo.extend(value.values())
            elif isinstance(value, (list, tuple)) and value and not isinstance(value[0], (int, str)):
                todo.extend(value)
        return total


#: Fields that are *caches of other fields*, and so cannot change a picture.
#:
#: They are filled lazily by whoever needs them -- a pick, a selection, a
#: `drawable_rows` call -- which is to say **after** the build that stored the
#: fingerprint. Counting their assignments therefore invalidates geometry that
#: does not depend on them, and does it from a read. Each one is a pure
#: function of state that *is* counted, so leaving them out is safe by
#: construction rather than by inspection.
_DERIVED_FIELDS = frozenset({
    "atom_res_index", "ca_indices", "backbone_map", "atom_features",
    "ca_rgba_cache", "residue_projection_cache", "colors_per_ca_key",
})


def build_fingerprint(entry) -> tuple:
    """Everything one object's scene geometry is built from, as one value.

    The scene used to be rebuilt *whole* whenever anything changed: colouring
    one object of seven re-extruded seven cartoons and recomputed seven
    ambient-occlusion neighbour searches -- measured at 766 ms for a one-object
    colour, and 541 ms for an `update_view()` that changed nothing at all. The
    only invalidation available was a single generation counter for the entire
    viewer, which cannot say *which* object changed.

    This is the per-object answer. Most of it comes free from the field
    revisions the state keeps for itself (:meth:`_MolViewObjectState.
    __setattr__` counts one per assignment, whichever door the assignment came
    through, which is why they can be trusted); the rest is the containers that
    are mutated *in place* -- labels, contour levels, per-representation state,
    bond edits, measurements -- where an assignment counter sees nothing.

    It counts every field rather than the ones a builder happens to read: a
    field left out is stale geometry, a field counted needlessly is one extra
    rebuild, and those are not the same mistake. The exception is the caches of
    other fields, which cannot change a picture -- see `_DERIVED_FIELDS`.

    That is what the sweep test is for: it drives every interaction the viewer
    offers and compares the cached geometry against a fresh build, which is the
    same guarantee the chrome's fingerprint has.

    State the *build itself* derives needs no exception: the scene builder
    compares this before a build and stores it after one, so the per-residue
    colours and the absent-row mask are already part of the stored value.
    """
    state = entry.state
    revisions = state.__dict__.get("_field_revisions") or {}
    volume = getattr(state, "volume", None)
    levels = getattr(state, "volume_levels", None) or ()
    labels = getattr(state, "labels", None) or {}
    reps = getattr(state, "reps", None) or {}
    edits = getattr(state, "bond_edits", None) or {}
    instances = getattr(state, "instances", None)
    return (
        # The assignment counters: coords, colours, masks, flags, everything
        # written onto the state, less the caches of it.
        tuple(sorted(
            (name, count) for name, count in revisions.items()
            if name not in _DERIVED_FIELDS
        )),
        bool(entry.visible),
        # Measurements and the selection highlight are per-object state, and
        # were briefly in the *shared* key -- which read them off whichever
        # object happened to be active, so one object's selection invalidated
        # the scene.
        len(getattr(state, "measurements", None) or ()),
        len(getattr(state, "annotations", None) or ()),
        tuple(sorted(getattr(state, "selected_residues", None) or ()))[:64],
        # ...and the mutable containers, described rather than counted.
        len(labels), tuple(sorted(labels.items()))[:64],
        tuple(
            (
                round(float(level.get("level", 0.0)), 6),
                tuple(level.get("color", ()) or ()),
                str(level.get("style", "")),
            )
            for level in levels
        ),
        tuple(sorted((str(name), repr(value)[:64]) for name, value in reps.items())),
        len(edits.get("added", ()) or ()), len(edits.get("removed", ()) or ()),
        id(volume), getattr(volume, "revision", None),
        _instances_key(instances),
        getattr(state, "active_frame", None),
        round(float(getattr(state, "frame_position", 0.0) or 0.0), 6),
        _overlays_key(getattr(state, "point_overlays", None)),
    )


def _overlays_key(overlays):
    """The point and surface overlays (``add_sphere``, ``add_surface_overlay``, ...) of an object.

    They are added and replaced by writing into the dict, which the assignment
    counters never see: a host that recoloured its surfaces or added a marker
    after the first build got the first build back, so nothing it changed was
    drawn until something else invalidated the object. Each add stores a fresh
    entry, so its identity plus what it looks like is enough.
    """
    if not overlays:
        return ()
    return tuple(
        (
            str(key), id(entry),
            repr(entry.get("color"))[:64] if isinstance(entry, dict) else "",
            entry.get("alpha") if isinstance(entry, dict) else None,
        )
        for key, entry in sorted(overlays.items(), key=lambda kv: str(kv[0]))
    )


def _instances_key(instances):
    """How many instances an object carries, and which generation of them.

    Deliberately not ``len(transforms or ())``: ``or`` on an ``(n, 4, 4)``
    array asks it for its truth value, which numpy rightly refuses -- so
    fingerprinting an object that *had* instances raised, and the only thing
    that saved the scene was that nothing else did.
    """
    if instances is None:
        return None
    transforms = getattr(instances, "transforms", None)
    try:
        count = 0 if transforms is None else int(np.asarray(transforms).shape[0])
    except Exception:
        count = -1
    return (getattr(instances, "revision", None), count)


def _input_key(value):
    """A cheap identity for one build input.

    ``id`` plus a size: a reassignment changes the identity, and a value that
    is small enough to compare directly (a flag, a mode, a radius) is compared
    directly, because two different booleans can share an id in CPython and a
    cache that cannot tell ``True`` from ``False`` is worse than none.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    size = getattr(value, "size", None)
    if size is None:
        size = len(value) if hasattr(value, "__len__") else None
    return (id(value), size)


class _StateField:
    """Descriptor that proxies attribute access to the active object state."""

    def __init__(self, attr_name: str):
        self.attr_name = attr_name

    def __get__(self, instance, owner):  # type: ignore[override]
        if instance is None:
            return self
        # Reading from an empty viewer answers "nothing", not an exception.
        # `_get_active_state` raises when the last object has been deleted, and
        # every reader of these fields already handles ``None`` -- so raising
        # turned `delete` of the final object into a crash in whatever touched
        # `viewer._atoms` next, which in a GUI is the following repaint.
        try:
            state = instance._get_active_state()
        except RuntimeError:
            return None
        return getattr(state, self.attr_name)

    def __set__(self, instance, value):  # type: ignore[override]
        # Just the write. Counting it is the state object's job -- see
        # `_MolViewObjectState.__setattr__` -- because half the writes in the
        # codebase never come through here at all, and a counter that misses
        # half the writes is a cache that serves the wrong picture.
        #
        # That counter is what the sequence strip needed. It re-read the whole
        # per-residue colour array on **every frame** purely to notice a
        # `spectrum` or a `color`, because there was no signal to listen to --
        # and on an integrative model that array is 234,184 x 4, so noticing
        # cost more than everything else in the frame put together.
        #
        # A counter rather than a callback: a callback fires during a command,
        # when the chrome may be half-updated, and it would have to be
        # unsubscribed. An integer is read when convenient and cannot dangle.
        setattr(instance._get_active_state(), self.attr_name, value)


__all__ = [
    "build_fingerprint",
    "_copy_array",
    "_coerce_covariance_array",
    "_MolViewObjectState",
    "_MolViewObjectEntry",
    "_StateField",
]
