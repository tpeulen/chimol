"""The bond-family representations, as a plugin.

``sticks``, ``lines`` and ``nonbonded`` were the scene builder's own methods
-- three of the nineteen representations hard-wired into its fixed build
order -- and they are the proof the representation registry does not need
them: registered here through the same
:class:`~chimol.plugins.api.PluginAPI.add_representation` a third-party
plugin gets, they draw through ``_update_registered_reps`` like any other
built representation, and everything that names them keeps working, because
*the registry is the mapping* the commands, the menus and the session read.

Two things are deliberately **not** moved with the geometry:

*the per-object state*. Each spec still declares the state fields it scopes
itself with (``sticks_mask``/``show_sticks`` and friends), because that is
what sessions write, what a scoped ``show sticks, resi 5`` writes, and what
the loader's ligand defaults consult. :func:`chimol.core.services.representations.rep_view`
resolves a spec's visibility from wherever its ``flag_field`` says, so a
representation can move between the scene builder and a plugin without its
state following it. This is also what the remaining built-ins will do as
they migrate: the geometry is a plugin's; the state is the object's.

*the setting names*. ``sticks.radius`` and the rest keep their paths, so a
saved ``chimol_display.json`` and a ``set stick_radius 0.3`` mean what they
always meant.

The builders draw to ChimeraX's stick model -- see ``sticks.py`` for what
was measured and adopted.
"""
from __future__ import annotations

from ...core.services.representations import ATOMS, RepresentationSpec
from .ellipsoids import PIPELINE as ELLIPSOID_PIPELINE, build_ellipsoids
from .lines import build_lines
from .nonbonded import build_nonbonded
from .sticks import build_sticks


class RepresentationsPlugin:
    name = "representations"

    def register(self, api) -> None:
        api.add_representation(RepresentationSpec(
            name="sticks", order=40, aliases=("bonds", "licorice"),
            build=build_sticks,
            mask_field="sticks_mask", flag_field="show_sticks", domain=ATOMS,
            setter="set_sticks_visible",
            doc="Bonds as analytic cylinders, split at the midpoint (ChimeraX's stick model).",
        ))
        api.add_representation(RepresentationSpec(
            name="lines", order=50, aliases=("wire", "wireframe"),
            build=build_lines,
            mask_field="lines_mask", flag_field="show_lines", domain=ATOMS,
            setter="set_lines_visible",
            doc="The per-bond wireframe.",
        ))
        api.add_representation(RepresentationSpec(
            name="nonbonded", order=60, aliases=("nb_spheres",),
            build=build_nonbonded,
            mask_field="nonbonded_mask", flag_field="show_nonbonded", domain=ATOMS,
            setter="set_nonbonded_visible",
            doc="Crosses on atoms that no bond reaches.",
        ))
        # PRD-128 WP11: thermal ellipsoids from ANISOU, an analytic quadric
        # impostor of their own.
        api.add_pipeline(ELLIPSOID_PIPELINE)
        api.add_representation(RepresentationSpec(
            name="ellipsoids", order=65, aliases=("aniso", "ellipsoid"),
            build=build_ellipsoids, domain=ATOMS,
            doc="Thermal ellipsoids from the ANISOU records, at ellipsoid_probability.",
        ))


plugin = RepresentationsPlugin()

__all__ = ["RepresentationsPlugin", "plugin"]
