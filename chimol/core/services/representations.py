"""``RepresentationRegistry``: representations a plugin can add.

The nineteen built-in representations are methods of the viewer's scene
builder (``_update_cartoon`` ... ``_update_selection_highlight``), called in
a fixed order from ``_build_scene_for_current_object``. This registry is how
a representation that is **not** one of those gets into the scene: a
:class:`RepresentationSpec` names it, says how to build its geometry from a
:class:`BuildContext`, and where in the draw order it goes; the viewer keeps
a per-object :class:`RepState` (visible, atom mask) for it, and ``show``/
``hide``/``as`` accept its name and aliases like a built-in's.

The geometry a builder returns is ordinary :class:`~chimol.render.scene.SceneObject`
lists of the kinds the backends draw -- ``mesh``, ``points``, ``cylinders``,
``line`` -- so a new representation needs no new shader; one that does adds a
pipeline through :mod:`chimol.render.pipelines`.

Owner tags follow the command registry's rule: first owner keeps a name;
``unregister_owner`` takes a plugin's representations out again.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np


@dataclass
class RepState:
    """One object's state for one registered representation."""

    visible: bool = False
    #: Per-atom mask (``None`` = every atom draws), the ``show rep, sele`` scope.
    mask: Optional[np.ndarray] = None
    #: Anything the builder wants to remember between rebuilds (a cache).
    cache: dict = field(default_factory=dict)


@dataclass
class BuildContext:
    """What a builder is handed for one object.

    Attributes
    ----------
    viewer, state, object_id
        The viewer, the object's state, and its id.
    coords : ndarray (n_res, 3) or None
        The per-residue guide (CA) coordinates the built-ins draw traces from.
    atoms : structured ndarray or None
        The atom table (``ATOM_DTYPE``); ``all_atom_coords`` its ``(n, 3)`` xyz.
    residue_colors : ndarray (n_res, 4) or None
        The per-residue colours as currently drawn.
    rep : RepState
        This representation's state on this object (visible is ``True`` here).
    config : dict
        The display configuration (``_DISPLAY_CONFIG``), read-only by contract.
    prefix : str or None
        The object prefix the viewer qualifies scene ids with; a builder does
        not need it -- ids are qualified after it returns.
    """

    viewer: Any
    state: Any
    object_id: str
    coords: Optional[np.ndarray]
    atoms: Optional[np.ndarray]
    all_atom_coords: Optional[np.ndarray]
    residue_colors: Optional[np.ndarray]
    rep: RepState
    config: dict
    prefix: Optional[str] = None

    def atom_colors(self) -> Optional[np.ndarray]:
        """Per-atom RGBA as currently drawn (``(n, 4)`` or ``None``)."""
        rgba = self.viewer._atom_rgba(self.residue_colors)   # noqa: SLF001 - the viewer's own door
        return None if rgba is None else np.asarray(rgba, dtype=float)

    def atom_feature(self, name: str):
        """A per-atom array a reader attached to this object (``anisou`` ...), or ``None``."""
        features = getattr(self.viewer, "_atom_features", None) or {}  # noqa: SLF001 - the viewer's own door
        value = features.get(name)
        return None if value is None else np.asarray(value)

    def atom_occlusion(self, centres, colours, radii):
        """Bake the ambient occlusion of atoms drawn as *centres*.

        The same per-atom bake the impostor spheres get -- the neighbourhood
        estimate, or the multishadow bake when one is selected -- with the
        drawn atoms themselves as the occluders. Normals point out from their
        centroid, as for the spheres (a point has no normal of its own).

        Returns
        -------
        tuple
            ``(colours, occlusion)``: the colours darkened by it and the
            ``(n,)`` occlusion, or the colours unchanged and ``None`` when
            occlusion is off or cannot be computed.
        """
        centres = np.ascontiguousarray(centres, dtype=float).reshape(-1, 3)
        colours = np.asarray(colours, dtype=float)
        if centres.shape[0] == 0:
            return colours, None
        outward = centres - centres.mean(axis=0)
        length = np.linalg.norm(outward, axis=1, keepdims=True)
        normals = np.divide(outward, np.where(length > 1e-6, length, 1.0))
        radii = np.asarray(radii, dtype=float).reshape(-1)
        shade = getattr(self.viewer, "_shade_by_occlusion", None)  # noqa: SLF001 - the viewer's own door
        if shade is None:
            return colours, None
        return shade(centres, normals, colours, self_radii=radii, casters=(centres, radii))

    def display(self, section: str) -> dict:
        """One section of the display configuration (``"sticks"`` ...)."""
        value = self.config.get(section)
        return value if isinstance(value, dict) else {}

    def masked(self, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Boolean per-atom mask combining the rep's scope and *mask*."""
        n = 0 if self.all_atom_coords is None else int(self.all_atom_coords.shape[0])
        out = np.ones(n, dtype=bool)
        if self.rep.mask is not None and self.rep.mask.shape[0] == n:
            out &= self.rep.mask.astype(bool)
        if mask is not None and np.asarray(mask).shape[0] == n:
            out &= np.asarray(mask, dtype=bool)
        return out


Builder = Callable[[BuildContext], "Sequence[Any] | None"]


#: The two things a scope mask can be indexed by. A representation's mask says
#: *which rows* of the object it draws, and the rows are either the atoms or the
#: residues of the guide trace -- 1363 and 163 of them for 148L. Which one is a
#: fact about the representation, and until it was written down here every
#: writer guessed: ``hide everything`` sized ``ball_mask`` from ``state.coords``,
#: the per-*residue* trace, and wrote 163 booleans into a per-*atom* field. The
#: readers guard on the length and fall back when it does not match, so nothing
#: raised -- the spheres simply stopped scoping, and the ray tracer traced the
#: whole molecule for a scene that showed one ligand.
ATOMS = "atoms"
RESIDUES = "residues"


@dataclass(frozen=True)
class RepresentationSpec:
    """A representation: its name, its state, its builder, its draw order.

    One entry per representation, and every part of the program that needs to
    know something about a representation asks this rather than carrying its own
    list. There were seven such lists -- three in the show/hide command alone
    (the names, the aliases, the mask-and-flag pairs), plus the global setters,
    the session's mask list, the completion names and the menus -- and they had
    drifted: ``mesh`` toggled metaballs globally but was not a scoped name,
    ``plane`` could not be scoped at all, and ``metaball``/``metaballs`` were
    each known to a different half.
    """

    name: str
    #: How the geometry is built, for a representation a plugin adds. The
    #: built-ins are methods of the scene builder called in a fixed order, and
    #: leave this ``None``: they are here for the *mapping*, which is what the
    #: commands, the menus and the session need, not for the build loop.
    build: Optional[Builder] = None
    aliases: tuple[str, ...] = ()
    #: After the built-ins (which occupy 0..99 in their fixed order).
    order: int = 100
    default_visible: bool = False
    #: What a change to invalidates it (advisory today; the dirty flags come with the scene builder).
    depends_on: frozenset = frozenset({"coords", "colors", "selection"})
    doc: str = ""
    #: The per-object state this representation scopes itself with: the mask
    #: field naming which rows draw, the boolean saying whether it draws at all,
    #: and the domain the mask is indexed by (:data:`ATOMS` or :data:`RESIDUES`).
    mask_field: Optional[str] = None
    flag_field: Optional[str] = None
    domain: str = ATOMS
    #: The viewer method that turns it on or off for a whole object.
    setter: Optional[str] = None

    @property
    def is_builtin(self) -> bool:
        """Built by the scene builder rather than by a registered builder."""
        return self.build is None


class RepresentationRegistry:
    """Registered representations, by name and alias, owner-tagged."""

    def __init__(self) -> None:
        self._specs: dict[str, RepresentationSpec] = {}
        self._aliases: dict[str, str] = {}
        self._owners: dict[str, list[str]] = {}

    def register(self, spec: RepresentationSpec, *, owner: str = "core") -> bool:
        key = spec.name.lower()
        if key in self._specs or key in self._aliases:
            return False
        self._specs[key] = spec
        for alias in spec.aliases:
            self._aliases.setdefault(alias.lower(), key)
        self._owners.setdefault(owner, []).append(key)
        return True

    def unregister_owner(self, owner: str) -> None:
        for key in self._owners.pop(owner, []):
            self._specs.pop(key, None)
            for alias in [a for a, k in self._aliases.items() if k == key]:
                del self._aliases[alias]

    def get(self, name: str) -> Optional[RepresentationSpec]:
        key = (name or "").strip().lower()
        return self._specs.get(self._aliases.get(key, key))

    def names(self) -> list[str]:
        return list(self._specs)

    def specs(self) -> list[RepresentationSpec]:
        """Every registered representation, in draw order."""
        return sorted(self._specs.values(), key=lambda s: (s.order, s.name))

    def built(self) -> list[RepresentationSpec]:
        """Those with a builder of their own -- what the scene loop draws."""
        return [spec for spec in self.specs() if spec.build is not None]

    def builtins(self) -> list[RepresentationSpec]:
        """Those the scene builder draws by its own methods."""
        return [spec for spec in self.specs() if spec.build is None]

    def scoped(self, name: str) -> Optional[RepresentationSpec]:
        """The spec for *name*, if it can be scoped to a selection."""
        spec = self.get(name)
        return spec if spec is not None and spec.mask_field else None

    def all_names(self) -> list[str]:
        """Every name and alias a user may type."""
        return sorted(set(self._specs) | set(self._aliases))

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None

    def __len__(self) -> int:
        return len(self._specs)


#: The one registry the viewer builds from and the commands consult.
REPRESENTATIONS = RepresentationRegistry()


#: The representations the scene builder draws itself, in its draw order.
#:
#: The bond family -- ``sticks``, ``lines``, ``nonbonded`` -- is *not* here
#: any more: it is built by the ``representations`` plugin
#: (:mod:`chimol.plugins.representations`), which registers those names with
#: builders through :class:`RepresentationSpec` exactly as a third-party
#: plugin would. Their per-object state is still the fields named by their
#: specs' ``flag_field``/``mask_field`` -- session, presets and the scoped
#: show/hide read those -- which is why :func:`rep_view` below, not
#: ``state.reps``, is how a builder's gate is resolved.
#:
#: Aliases are PyMOL's where PyMOL has one: ``ribbon`` is the CA trace and not
#: the cartoon (``ribbon_trace``). They belong to the representation,
#: not to the command that happened to accept them.
BUILTIN_REPRESENTATIONS: tuple[RepresentationSpec, ...] = (
    RepresentationSpec(
        name="cartoon", order=10, aliases=(), default_visible=True,
        mask_field="cartoon_mask", flag_field="show_cartoon", domain=RESIDUES,
        setter="set_cartoon_visible",
        doc="The secondary-structure ribbon, drawn through the guide trace.",
    ),
    RepresentationSpec(
        name="trace", order=20, aliases=("ribbon", "ca_trace", "ribbon_trace"),
        mask_field="trace_mask", flag_field="show_trace", domain=RESIDUES,
        setter="set_trace_visible",
        doc="The CA trace on its own (PyMOL's ribbon).",
    ),
    RepresentationSpec(
        name="atoms", order=30, aliases=("spheres", "balls", "ball"),
        mask_field="ball_mask", flag_field="show_atoms", domain=ATOMS,
        setter="set_atoms_visible",
        doc="One sphere per atom.",
    ),
    RepresentationSpec(
        name="dots", order=70, aliases=("points",),
        mask_field="dots_mask", flag_field="show_dots", domain=ATOMS,
        setter="set_dots_visible",
        doc="A dot cloud over the atoms.",
    ),
    RepresentationSpec(
        name="surface", order=80, aliases=("surf",),
        mask_field="surface_mask", flag_field="surface_visible", domain=ATOMS,
        setter="set_surface_visible",
        doc="The solvent-excluded surface.",
    ),
    RepresentationSpec(
        name="metaball", order=85, aliases=("metaballs", "mesh"),
        mask_field="metaball_mask", flag_field="metaballs_visible", domain=ATOMS,
        setter="set_metaballs_visible",
        doc="A blended isosurface over the atoms.",
    ),
    RepresentationSpec(
        name="labels", order=90, aliases=("label",),
        mask_field="label_mask", flag_field="show_labels", domain=ATOMS,
        setter="set_labels_visible",
        doc="The per-atom text.",
    ),
    RepresentationSpec(
        name="plane", order=95, aliases=("grid",),
        flag_field="show_plane", setter="set_plane_visible",
        doc="The reference plane. Whole-object only -- it has no per-row scope.",
    ),
)

for _spec in BUILTIN_REPRESENTATIONS:
    REPRESENTATIONS.register(_spec, owner="core")
del _spec


def rep_view(state: Any, spec: RepresentationSpec) -> RepState:
    """The per-object state *spec* draws from, wherever it is stored.

    A representation's ``visible`` and scope ``mask`` have two homes. The
    scene builder's own representations keep them in named fields of the
    object state (``state.show_atoms``, ``state.ball_mask`` ...) -- that is
    what sessions write, what the scoped ``show``/``hide`` writes, and what
    the loader's defaults consult -- while a purely plugin-added one keeps a
    :class:`RepState` in ``state.reps``. Which home applies is *declared* by
    the spec (``flag_field``), so asking here, once, is what lets a
    representation move from the scene builder to a plugin -- as the bond
    family did -- without any of its state following it.

    Returns a :class:`RepState` either way, so a caller needs no branch.
    """
    if spec.flag_field:
        visible = bool(getattr(state, spec.flag_field, False))
        mask = getattr(state, spec.mask_field, None) if spec.mask_field else None
        return RepState(visible=visible, mask=mask)
    rep = state.reps.get(spec.name)
    if rep is None:
        return RepState(visible=spec.default_visible)
    return rep


__all__ = [
    "ATOMS", "RESIDUES", "BUILTIN_REPRESENTATIONS", "BuildContext", "Builder",
    "REPRESENTATIONS", "RepState", "RepresentationRegistry", "RepresentationSpec",
    "rep_view",
]
