"""User commands for native 3D localization particle averaging."""
from __future__ import annotations

from pathlib import Path

from chimol.i18n import tr

from ...commands.registry import CommandGroup, command


class SmlmCommands(CommandGroup):
    @command("smlm_npc")
    def smlm_npc(self, components: str = "all"):
        """Display measured NPC component densities with human 7R5J context.

        `smlm_npc nup96` keeps the single-component view. Default `all` uses
        paired reference-only registration for all five partner acquisitions.
        """
        from ..demos.catalog import resolve_structure
        from .material import npc_component_specs

        if str(components).lower() not in ("all", "nup96"):
            raise ValueError("smlm_npc components must be all or nup96")
        maps = [(resolve_structure("npc_average.mrc"), "NPC_Nup96", (1.0, 0.65, 0.15, 0.6))]
        if str(components).lower() == "all":
            specifications = npc_component_specs()
            if {item["component"] for item in specifications} != {"Elys", "Nup133", "Nup62", "Nup153", "WGA"}:
                raise ValueError("The six-component NPC demo needs verified sources for every partner")
            maps.extend((resolve_structure(f"npc_{spec['component'].lower()}_average.mrc"),
                         "NPC_"+spec["component"], tuple(spec["color"])) for spec in specifications)
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        for path, name, color in maps:
            self.invoke("load_map", path, name)
            map_id = viewer.get_active_object_id()
            grid = viewer.get_volume(map_id)
            if grid is None:
                raise ValueError(f"The {name} density did not load")
            # Display threshold only: retain the complete measured map, while
            # showing its higher-density support instead of every weak halo.
            fraction = {"NPC_Elys": 0.55, "NPC_Nup133": 0.15}.get(name, 0.35)
            level = max(grid.default_level(), fraction*grid.value_range()[1])
            viewer.set_volume_levels([
                {"level": level, "style": "surface", "color": color}
            ], object_id=map_id)
        self.invoke("load", resolve_structure("npc_human_scaffold.ihm.npz"), "human_NPC")
        self.invoke("color", "#B3B3B366", "human_NPC")
        self.invoke("set", "sphere_scale", "0.25")
        self.invoke("reset")
        self.invoke("zoom", "all", complete=True, buffer=2500.0)
        self.invoke("info_panel", "off")
        self.invoke("density_panel", "on")
        # The normal density window already stacks every map's independent
        # controls. Give those rows room in this multi-map preset.
        if len(maps) > 1:
            window = viewer.gui.window("density")
            if window is not None:
                window.h = max(window.h, 120+48*len(maps))
                window.desired_h = window.h
        self._emit_message(tr("NPC: independently colored measured component densities; partner poses "
                           "come only from paired Nup96. WGA is a stain, not a single protein. "
                           "7R5J is structural context at physical scale, not a six-color structural fit."))

    @command("smlm_average")
    def smlm_average(self, filename: str = "", name: str = "NPC_average", selection: str = "",
                     reference: str = ""):
        """Average a measured 3D localization archive and load its MRC map.

        `smlm_average data.smlm.npz, name [, 626 627 629]` selects source pore
        IDs. With no selection, use all groups passing measured precision and
        count gates. BFF holds the data throughout alignment and accumulation.
        """
        if not filename:
            self._emit_error(tr("Usage: smlm_average file.smlm.npz [, name [, particle IDs]]"))
            return
        from ..demos.catalog import resolve_structure
        from ..demos.material import cache_dir
        from .average import compute_average

        try:
            path = Path(resolve_structure(filename))
            ids = [int(v) for v in str(selection).split()] if selection else []
            destination = cache_dir() / f"{Path(name).name}.mrc"
            reference_path = Path(resolve_structure(reference)) if reference else None
            written, report = compute_average(path, destination, particle_ids=ids,
                                             reference=reference_path)
            self.invoke("load_map", str(written), name)
            self._emit_message(tr("SMLM average: {n_report} pores, {report:,} localizations; particle half maps and provenance beside {name}").format(n_report=len(report['selected_particle_ids']), report=report['selected_localizations'], name=written.name))
        except (ValueError, RuntimeError, OSError) as exc:
            self._emit_error(tr("smlm_average: {exc}").format(exc=exc))
