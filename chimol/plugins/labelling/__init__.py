"""Labelling subsystem: accessible volumes, distances, and fps.json documents.

Chimol's native FRET-labelling tooling. The subsystem owns the dye preset
table (:mod:`chimol.plugins.labelling.dyes`), the fps.json document model
(:mod:`chimol.plugins.labelling.fps`), accessible-volume objects computed on the
IMP.bff or LabelLib backends (:mod:`chimol.plugins.labelling.av`), and distance
objects between AVs (:mod:`chimol.plugins.labelling.distance`).

The command layer (:mod:`chimol.plugins.labelling.commands`) and the labelling wizard
(:mod:`chimol.ui.wizards.base`) build on these; the objects are stored in the viewer's
object registry so an AV shows, hides, colours and transforms like any other
object.
"""

from __future__ import annotations

from chimol.i18n import mark

from .av import (
    AccessibleVolume,
    active_backend,
    available_backends,
    compute_av,
    compute_avs_for_structure,
    find_attachment_point,
    load_structure_with_vdw,
    select_backend,
    strip_residue_atoms,
)
from .distance import Distance, DISTANCE_TYPES, fret_averaged_distance, mean_distance
from .dyes import DyePreset, dye_parameters, get_dye, list_dyes, preset_names
from .fps import (
    FpsModel,
    load_fps,
    normalize_payload,
    save_fps,
    summarize_payload,
    validate_payload,
)


class LabellingPlugin:
    """Dye labelling as a plugin: ``add_dye``, ``load_fps``, ``save_fps`` and friends."""

    name = "labelling"

    def register(self, api) -> None:
        from .commands import LabellingCommands  # noqa: PLC0415
        from .wizard import LabellingRunner  # noqa: PLC0415

        from .circle_window import make_fps_circle_panel  # noqa: PLC0415

        from ...core.services.session import register_session_section  # noqa: PLC0415
        from .editor import session_restore, session_save  # noqa: PLC0415

        api.add_group(LabellingCommands)
        # Scoring groups and FlexFit sets live in the document, not the scene: without this a
        # session reloads with its dye clouds and none of the plan around them.
        register_session_section("labelling", session_save, session_restore)
        api.add_wizard("labelling", LabellingRunner, aliases=("label",))
        api.add_panel("fps_circle", make_fps_circle_panel, title="Labelling network")
        # One submenu, not a scatter of rows with "Labelling:" typed in front
        # of each: everything this plugin offers lives under Tools > Labelling,
        # which is where somebody labelling a structure looks for it.
        from ...ui.menus.bar import MenuEntry  # noqa: PLC0415

        api.add_menu(mark("Tools"), [MenuEntry(
            mark("Labelling"), None,
            mark("Dyes, accessible volumes and the fps.json plan"),
            children=(
                MenuEntry(mark("Attach a dye\u2026"), "wizard labelling",
                          mark("Pick a residue, mutate it, attach a dye")),
                MenuEntry(mark("Labelling network\u2026"), "fps_circle",
                          mark("The plan as a circle: positions on the rim, "
                          "distances as chords")),
                MenuEntry(mark("Positions\u2026"), "fps_circle , , Positions",
                          mark("Edit the plan's labelling positions")),
                MenuEntry(mark("Distances\u2026"), "fps_circle , , Distances",
                          mark("Edit the plan's distances")),
                MenuEntry(mark("FlexFit\u2026"), "fps_circle , , FlexFit",
                          mark("Edit the plan's flexible residues and bonds")),
                MenuEntry(mark("Edit fps.json\u2026"), "fps_edit",
                          mark("The document itself, in the same window")),
                MenuEntry(mark("Load a plan\u2026"), "fps_load",
                          mark("Read an fps.json and compute every position's AV")),
                MenuEntry(mark("Save the plan\u2026"), "fps_save",
                          mark("Write the scene's dyes as an fps.json")),
            ),
        )])


plugin = LabellingPlugin()

__all__ = [
    "LabellingPlugin",
    "plugin",
    "AccessibleVolume",
    "active_backend",
    "available_backends",
    "compute_av",
    "compute_avs_for_structure",
    "find_attachment_point",
    "load_structure_with_vdw",
    "select_backend",
    "strip_residue_atoms",
    "Distance",
    "DISTANCE_TYPES",
    "fret_averaged_distance",
    "mean_distance",
    "DyePreset",
    "dye_parameters",
    "get_dye",
    "list_dyes",
    "preset_names",
    "FpsModel",
    "load_fps",
    "normalize_payload",
    "save_fps",
    "summarize_payload",
    "validate_payload",
]
