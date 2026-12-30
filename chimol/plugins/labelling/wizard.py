"""The labelling wizard's machine: pick a residue, mutate it (CYS by default), attach a dye.

State (rows, prompt, menus) is :class:`chimol.ui.wizards.base.LabellingWizard`;
this is the runtime, registered by the labelling plugin (``wizard labelling``).
Attach = ``mutate`` (the mutagenesis machinery, least-strained rotamer) when a
target is set, then the accessible volume at the attachment atom, computed
from the structure **as it is on screen** (``_attach_dye`` writes the live
atoms to a scratch PDB).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from chimol.i18n import mark, tr

from ...ui.gui import WizardRow
from ...ui.menus.objects import MenuEntry
from ...ui.wizards.base import RESIDUE_CHOICES, Wizard

__all__ = ["LabellingRunner"]

#: The attachment atom for ``auto``: the first of these the residue has.
_AUTO_ATOMS = ("SG", "CB", "CA")


@dataclass
class LabellingWizard(Wizard):
    """Pick a residue, mutate it if you like (CYS by default), choose the atom and the dye -- Attach.

    As simple as introducing a mutation, and one step past it: labelling a
    protein means putting a cysteine where the dye goes and hanging the dye
    off it. So the wizard picks a **residue** (a click, or the current
    selection when it starts), offers *Mutate to* (CYS by default; ``keep``
    leaves the residue as it is), *Attach at* (SG for a cysteine, else CB,
    else CA), the dye menu, and Attach does all of it: the mutation with the
    least-strained rotamer, then the accessible volume at that atom, from the
    structure as it is on screen.

    Attributes
    ----------
    residue : tuple
        ``(object_id, chain, resseq, resn)`` of the picked residue, or ``()``.
    target : str
        What the residue becomes on Attach; ``""`` keeps it.
    attach_atom : str
        The attachment atom's name; ``"auto"`` = SG / CB / CA whichever exists.
    dye : str
        The chosen dye spec -- a preset name, or a full spec typed at the prompt.
    created : list of str
        Object ids of the AVs this wizard has made, newest last.
    """

    title = mark("Labelling")
    scene_wide_picks: bool = True

    residue: tuple = ()
    target: str = "CYS"
    attach_atom: str = "auto"
    model: str = "AV"
    dye: str = ""
    created: list = field(default_factory=list)
    active_rotamer: int = 0
    total_rotamers: int = 0

    #: The attachment atoms offered.
    ATTACH_CHOICES = ("auto", "SG", "CB", "CA", "N", "C", "O")

    def panel(self) -> list[WizardRow]:
        rows = [WizardRow("title", tr(self.title))]
        model_name = tr("AV (default)") if self.model.upper() == "AV" else tr("Rotamer")
        rotamer_row = tr("< rotamer {n}/{total} >").format(
            n=self.active_rotamer + 1, total=self.total_rotamers)
        if not self.residue:
            rows.append(WizardRow("menu", tr("No residue picked"), "residue"))
            rows.append(WizardRow("menu", tr("Model: {model}").format(model=model_name), "model"))
            rows.append(WizardRow("menu", tr("Dye: {dye}").format(dye=self.dye or "..."), "dye"))
            if self.total_rotamers > 0:
                rows.append(WizardRow("button", rotamer_row, "wizard rotamer, next"))
                rows.append(WizardRow("menu", tr("Choose rotamer..."), "rotamer"))
            if self.created:
                rows.append(WizardRow("button", tr("Delete Last"), "wizard delete, last"))
                rows.append(WizardRow("button", tr("Delete All"), "wizard delete, all"))
            rows.append(WizardRow("button", tr("Done"), "wizard done"))
            return rows
        _obj, chain, resseq, resn = self.residue
        where = f"{resn}`{resseq}" + (f"/{chain}" if chain else "")
        rows.append(WizardRow("menu", tr("Residue {where}   ×").format(where=where), "residue"))
        rows.append(WizardRow("menu", tr("Mutate to: {target}").format(
            target=self.target or tr("keep")), "target"))
        rows.append(WizardRow("menu", tr("Attach at: {atom}").format(atom=self.attach_atom), "atom"))
        rows.append(WizardRow("menu", tr("Model: {model}").format(model=model_name), "model"))
        rows.append(WizardRow("menu", tr("Dye: {dye}").format(dye=self.dye or "..."), "dye"))
        if self.dye:
            rows.append(WizardRow("button", tr("Attach"), "wizard apply"))
        if self.total_rotamers > 0:
            rows.append(WizardRow("button", rotamer_row, "wizard rotamer, next"))
            rows.append(WizardRow("menu", tr("Choose rotamer..."), "rotamer"))
        if self.created:
            rows.append(WizardRow("button", tr("Delete Last"), "wizard delete, last"))
            rows.append(WizardRow("button", tr("Delete All"), "wizard delete, all"))
        rows.append(WizardRow("button", tr("Done"), "wizard done"))
        return rows

    def prompt(self) -> list[str]:
        if not self.residue:
            return [tr("Labelling: pick a residue")]
        if not self.dye:
            model_tag = "AV" if self.model.upper() == "AV" else tr("Rotamer")
            return [tr("Labelling: choose a dye ({model})").format(model=model_tag)]
        if self.target:
            return [tr("Labelling: Attach to mutate to {target} and place the dye ({model})").format(
                target=self.target, model=self.model.upper())]
        return [tr("Labelling: Attach to place the dye ({model})").format(model=self.model.upper())]

    def menu(self, tag: str):
        if tag == "residue":
            return (MenuEntry(tr("Unpick"), "wizard unpick"),)
        if tag == "target":
            entries: list[MenuEntry] = [MenuEntry(tr("keep (no mutation)"), "wizard target, keep"), MenuEntry("")]
            for group in RESIDUE_CHOICES:
                if len(entries) > 2:
                    entries.append(MenuEntry(""))
                entries.extend(MenuEntry(name, f"wizard target, {name}") for name in group)
            return tuple(entries)
        if tag == "atom":
            return tuple(MenuEntry(name, f"wizard atom, {name}") for name in self.ATTACH_CHOICES)
        if tag in ("model", "mode", "simulation_type"):
            return (
                MenuEntry(tr("AV (accessible volume, default)"), "wizard model, AV",
                          tr("Continuous flexible-linker accessible volume")),
                MenuEntry(tr("Rotamer (conformer ensemble)"), "wizard model, ROTAMER",
                          tr("Dye rotamer library conformers and transition dipoles")),
            )
        if tag in ("rotamer", "rotamer_step"):
            entries = [
                MenuEntry(tr("Rotamer {n}").format(n=i + 1), f"wizard rotamer, {i + 1}")
                for i in range(min(self.total_rotamers, 50))
            ]
            if self.total_rotamers > 50:
                entries.append(MenuEntry(tr("... ({total} total)").format(total=self.total_rotamers),
                                         "wizard rotamer, next"))
            return tuple(entries)
        if tag != "dye":
            return ()

        entries = []
        if self.model.upper() == "ROTAMER":
            from ...plugins.labelling.dyes import registered_rotamer_libraries  # noqa: PLC0415

            try:
                rot_libs = registered_rotamer_libraries()
            except Exception:
                rot_libs = []
            if rot_libs:
                entries.extend(
                    MenuEntry(lib, f"wizard dye, rotamer '{lib}'",
                              tr("Dye rotamer library for {lib}").format(lib=lib))
                    for lib in rot_libs
                )
            if entries:
                entries.append(MenuEntry(""))
            entries.append(MenuEntry(
                tr("rotamer library..."), "wizard dye, rotamer {text}",
                tr("Open rotamer library file (*.pdb, *.drot, *.drot.pto, *.bcif)"),
                file_prompt=("open", tr("Rotamer library (*.pdb, *.drot, *.drot.pto, *.bcif)"),
                             "*.pdb *.drot *.drot.pto *.bcif"),
            ))
        else:  # AV
            from ...plugins.labelling.dyes import list_dyes  # noqa: PLC0415

            presets = list_dyes()
            types = []
            for preset in presets:
                if preset.simulation_type not in types:
                    types.append(preset.simulation_type)
            for simulation_type in types:
                if entries:
                    entries.append(MenuEntry(""))
                entries.extend(
                    MenuEntry(preset.name, f"wizard dye, {preset.name}")
                    for preset in presets
                    if preset.simulation_type == simulation_type
                )
            entries.append(MenuEntry(""))
            entries.append(MenuEntry(
                "av1...", "wizard dye, av1 {text}",
                tr("one dye radius on a flexible linker"),
                prompt=(tr("AV1 dye model"), tr("params (linker_length linker_width radius1):")),
            ))
            entries.append(MenuEntry(
                "av3...", "wizard dye, av3 {text}",
                tr("three dye radii on a flexible linker"),
                prompt=(tr("AV3 dye model"),
                        tr("params (linker_length linker_width radius1 radius2 radius3):")),
            ))
        try:
            from ...plugins.labelling.models import DYE_MODELS  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            DYE_MODELS = {}
        extra = [m for name, m in DYE_MODELS.items() if name not in ("AV1", "AV3", "ROTAMER")]
        if extra:
            entries.append(MenuEntry(""))
            for model in extra:
                first = model.parameters[0] if model.parameters else "spec"
                entries.append(MenuEntry(
                    f"{model.name.lower()}...", f"wizard dye, {model.name.lower()} {{text}}",
                    tr(model.doc), prompt=(tr("Dye model {name}").format(name=model.name), f"{first}:"),
                ))
        return tuple(entries)

class LabellingRunner(LabellingWizard):
    """``wizard labelling``: the dye wizard, running."""

    name = "labelling"
    aliases = ("label",)

    # -- lifecycle ---------------------------------------------------------- #
    def start(self, cmd, viewer, argument: str = "") -> None:
        viewer.wizard = self
        arg = (argument or "").strip().upper()
        if arg in ("ROTAMER", "ROT"):
            self.model = "ROTAMER"
        elif arg in ("AV", "AV1", "AV3"):
            self.model = "AV"
        if viewer.selected_residues:
            self.adopt_selection(cmd, viewer)
        self.listen(cmd, viewer)
        self.refresh(cmd, viewer)
        cmd._emit_message(tr("wizard: labelling ({model}) -- pick a residue, choose a dye, Attach").format(model=self.model))

    def action(self, cmd, viewer, name: str, argument: str = "") -> bool:
        if name == "pick":
            self.pick(cmd, viewer, argument)
        elif name == "unpick":
            self.unpick(cmd, viewer)
        elif name == "target":
            self.set_target(cmd, viewer, argument)
        elif name == "atom":
            self.set_atom(cmd, viewer, argument)
        elif name in ("model", "mode", "simulation_type"):
            self.set_model(cmd, viewer, argument)
        elif name == "dye":
            self.set_dye(cmd, viewer, argument)
        elif name == "apply":
            self.apply(cmd, viewer)
        elif name == "delete":
            self.delete(cmd, viewer, argument)
        elif name in ("rotamer", "rotamer_step"):
            self.step_rotamer(cmd, viewer, argument)
        else:
            return False
        return True

    def step_rotamer(self, cmd, viewer, argument: str = "") -> None:
        """Step or choose rotamer conformer frame."""
        if not self.total_rotamers:
            return
        arg = str(argument).strip().lower()
        if arg in ("", "next", "+"):
            self.active_rotamer = (self.active_rotamer + 1) % self.total_rotamers
        elif arg in ("prev", "previous", "-"):
            self.active_rotamer = (self.active_rotamer - 1) % self.total_rotamers
        else:
            try:
                self.active_rotamer = max(0, min(int(arg) - 1, self.total_rotamers - 1))
            except ValueError:
                pass
        viewer.set_current_frame(self.active_rotamer)
        self.refresh(cmd, viewer)
        cmd._emit_message(tr("labelling: rotamer {value}/{total_rotamers}").format(value=self.active_rotamer + 1, total_rotamers=self.total_rotamers))

    def set_model(self, cmd, viewer, argument: str) -> None:
        val = str(argument).strip().upper()
        new_model = "ROTAMER" if val in ("ROTAMER", "ROT") else "AV"
        if new_model != self.model:
            self.model = new_model
            if self.dye:
                from .dyes import adapt_dye_model  # noqa: PLC0415

                self.dye = adapt_dye_model(self.dye, self.model)
        self.refresh(cmd, viewer)
        cmd._emit_message(
            tr("labelling: model {model} ({value})").format(model=self.model, value='accessible volume (default)' if self.model == 'AV' else 'rotamer library')
        )

    def finish(self, cmd, viewer, keep: bool = False) -> None:
        # Every Attach already wrote a finished AV object into the scene, so
        # Done only ends the picking.
        try:
            viewer.set_selected_residues([])
            viewer.atomSelectionChanged.emit([])
        except Exception:
            pass
        super().finish(cmd, viewer, keep)
        cmd._emit_message(tr("wizard: done"))

    def on_pick(self, cmd, viewer, atom_index) -> bool:
        self.pick(cmd, viewer, str(atom_index) if not isinstance(atom_index, str) else atom_index)
        return True

    # -- the residue ------------------------------------------------------------ #
    def on_selection(self, cmd, viewer, payload: dict) -> None:
        """A residue chosen in the sequence strip (or by ``select``) is the pick."""
        residues = list(payload.get("residues") or [])
        if not residues:
            return
        before = self.residue
        self.adopt_selection(cmd, viewer, object_id=payload.get("object_id"), residues=residues)
        if self.residue and self.residue != before:
            _o, chain, resseq, resn = self.residue
            self.refresh(cmd, viewer)
            cmd._emit_message(tr("labelling: {resn}{resseq}{value} picked from the selection").format(resn=resn, resseq=resseq, value='/' + chain if chain else ''))

    def adopt_selection(self, cmd, viewer, object_id=None, residues=None) -> None:
        """Take the current selection's first residue as the subject."""
        object_id = object_id or viewer.get_active_object_id()
        entry = viewer.objects.get(object_id) if object_id else None
        state = getattr(entry, "state", None)
        atoms = getattr(state, "atoms", None)
        selected = list(residues) if residues is not None else viewer.selected_residues
        residue_ids = getattr(state, "residue_ids", None)
        chain_ids = getattr(state, "residue_chain_ids", None)
        if (atoms is None or not len(atoms) or residue_ids is None) and viewer.objects:
            for oid, obj in viewer.objects.items():
                st = getattr(obj, "state", None)
                if (
                    st
                    and getattr(st, "av", None) is None
                    and getattr(st, "mp_for_av", None) is None
                    and getattr(st, "rotamers_for_av", None) is None
                    and getattr(st, "atoms", None) is not None
                    and getattr(st, "residue_ids", None) is not None
                ):
                    object_id = oid
                    entry = obj
                    state = st
                    atoms = st.atoms
                    residue_ids = st.residue_ids
                    chain_ids = getattr(st, "residue_chain_ids", None)
                    break
        if atoms is None or not len(atoms) or not selected or residue_ids is None:
            return
        try:
            sel_idx = int(selected[0])
            resi = int(np.asarray(residue_ids)[sel_idx])
            chain = str(chain_ids[sel_idx]).strip() if chain_ids is not None and sel_idx < len(chain_ids) else ""
        except Exception:  # noqa: BLE001
            return
        rows = np.asarray(atoms["res_id"]) == resi
        if chain and "chain" in (atoms.dtype.names or ()):
            rows = rows & (np.char.strip(np.asarray(atoms["chain"], dtype=str)) == chain)
        indices = np.where(rows)[0]
        if not len(indices):
            return
        self._take(object_id, atoms, int(indices[0]))

    def _take(self, object_id, atoms, index: int) -> None:
        names = atoms.dtype.names or ()
        chain = str(atoms["chain"][index]).strip() if "chain" in names else ""
        resseq = int(atoms["res_id"][index]) if "res_id" in names else 0
        resn = str(atoms["res_name"][index]).strip() if "res_name" in names else ""
        self.residue = (object_id, chain, resseq, resn)

    def pick(self, cmd, viewer, argument: str) -> None:
        """A picked atom names its residue."""
        text = str(argument).strip()
        if not text:
            return
        object_id = viewer.get_active_object_id()
        if ":" in text:
            object_id, _sep, text = text.partition(":")
        try:
            atom_index = int(text)
        except Exception:  # noqa: BLE001
            cmd._emit_error(tr("wizard: {argument!r} is not an atom index").format(argument=argument))
            return
        entry = viewer.objects.get(object_id)
        state = getattr(entry, "state", None) if entry else None

        # If the clicked object is an AV / mean bead / rotamers object, resolve to structure
        if state is not None:
            if (
                getattr(state, "mp_for_av", None)
                or getattr(state, "rotamers_for_av", None)
                or getattr(state, "av", None)
            ):
                for oid, other_entry in viewer.objects.items():
                    ostate = getattr(other_entry, "state", None)
                    if (
                        ostate
                        and getattr(ostate, "av", None) is None
                        and getattr(ostate, "mp_for_av", None) is None
                        and getattr(ostate, "rotamers_for_av", None) is None
                        and getattr(ostate, "atoms", None) is not None
                    ):
                        object_id = oid
                        entry = other_entry
                        state = ostate
                        break

        atoms = getattr(state, "atoms", None)
        if atoms is None or atom_index >= len(atoms):
            resolved = False
            for oid, other_entry in viewer.objects.items():
                ostate = getattr(other_entry, "state", None)
                oatoms = getattr(ostate, "atoms", None)
                if (
                    ostate
                    and getattr(ostate, "av", None) is None
                    and getattr(ostate, "mp_for_av", None) is None
                    and getattr(ostate, "rotamers_for_av", None) is None
                    and oatoms is not None
                    and atom_index < len(oatoms)
                ):
                    object_id = oid
                    entry = other_entry
                    state = ostate
                    atoms = oatoms
                    resolved = True
                    break
            if not resolved:
                cmd._emit_error(tr("labelling: no atoms in that object"))
                return

        self._take(object_id, atoms, atom_index)
        _o, chain, resseq, resn = self.residue

        # Highlight picked residue in viewer and sequence
        residue_ids = getattr(state, "residue_ids", None)
        chain_ids = getattr(state, "residue_chain_ids", None)
        if residue_ids is not None:
            res_arr = np.asarray(residue_ids, dtype=int)
            matches = np.nonzero(res_arr == resseq)[0]
            if len(matches) > 1 and chain_ids is not None:
                ch_arr = np.char.strip(np.asarray(chain_ids, dtype=str))
                ch_matches = matches[ch_arr[matches] == chain]
                if len(ch_matches) > 0:
                    matches = ch_matches
            if len(matches) > 0:
                res_idx = int(matches[0])
                try:
                    viewer.set_selected_residues([res_idx], object_id=object_id)
                except Exception:
                    pass
        try:
            viewer.atomSelectionChanged.emit([atom_index])
        except Exception:
            pass

        self.refresh(cmd, viewer)
        cmd._emit_message(tr("labelling: {resn}{resseq}{value} picked").format(resn=resn, resseq=resseq, value='/' + chain if chain else ''))

    def unpick(self, cmd, viewer) -> None:
        self.residue = ()
        try:
            viewer.set_selected_residues([])
            viewer.atomSelectionChanged.emit([])
        except Exception:
            pass
        self.refresh(cmd, viewer)

    # -- the choices ---------------------------------------------------------- #
    def set_target(self, cmd, viewer, argument: str) -> None:
        wanted = str(argument).strip().upper()
        self.target = "" if wanted in ("", "KEEP", "NONE", "-") else wanted
        self.refresh(cmd, viewer)

    def set_atom(self, cmd, viewer, argument: str) -> None:
        wanted = str(argument).strip()
        self.attach_atom = wanted.upper() if wanted and wanted.lower() != "auto" else "auto"
        self.refresh(cmd, viewer)

    def set_dye(self, cmd, viewer, argument: str) -> None:
        """Choose the dye, from the preset menu or typed as a full spec."""
        from .dyes import parse_dye_spec  # noqa: PLC0415

        spec = str(argument).strip()
        if not spec:
            return
        try:
            p = parse_dye_spec(spec, model=self.model)
            sim_type = p.get("simulation_type", "")
            if sim_type == "ROTAMER" and self.model != "ROTAMER":
                self.model = "ROTAMER"
            elif sim_type in ("AV1", "AV3") and self.model != "AV":
                self.model = "AV"
        except ValueError as exc:
            cmd._emit_error(tr("labelling: {exc}").format(exc=exc))
            return
        self.dye = spec
        self.refresh(cmd, viewer)
        cmd._emit_message(tr("labelling: dye {spec}").format(spec=spec))

    # -- Attach ---------------------------------------------------------------- #
    def apply(self, cmd, viewer) -> None:
        """Mutate (if asked), then attach the dye at the chosen atom; the wizard stays up.

        Attach ends the *pick*, not the wizard: labelling is usually several
        sites with one dye, so the next click names the next position while
        the dye and the choices keep their values.
        """
        from .commands import _attach_dye  # noqa: PLC0415

        if not self.residue or not self.dye:
            cmd._emit_message(tr("labelling: pick a residue and choose a dye first"))
            return
        object_id, chain, resseq, resn = self.residue
        selection = f"resi {resseq}" + (f" and chain {chain}" if chain else "")
        if self.target and self.target != resn.upper():
            viewer.set_active_object(object_id)
            errors: list[str] = []
            keep = cmd._error_callback
            cmd.set_error_callback(errors.append)
            try:
                cmd.mutate(selection, self.target)
            finally:
                cmd.set_error_callback(keep)
            if errors:
                cmd._emit_error(tr("labelling: mutation failed -- {errors}").format(errors=errors[-1]))
                return
            resn = self.target
            self.residue = (object_id, chain, resseq, resn)
        entry = viewer.objects.get(object_id)
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        atom_name = self._resolve_atom(atoms, chain, resseq)
        if atom_name is None:
            cmd._emit_error(
                tr("labelling: {resn}{resseq} has no {value} atom").format(resn=resn, resseq=resseq, value=self.attach_atom if self.attach_atom != 'auto' else '/'.join(_AUTO_ATOMS))
            )
            return
        new_id = _attach_dye(
            cmd, viewer, object_id, chain, resseq, atom_name, self.dye, model=self.model
        )
        if new_id is None:
            return
        self.created.append(new_id)
        entry = viewer.objects.get(new_id)
        rot_id = getattr(getattr(entry, "state", None), "av_rotamers_object_id", None)
        if rot_id and rot_id in viewer.objects:
            rot_frames = getattr(getattr(viewer.objects[rot_id], "state", None), "frames", None)
            if rot_frames is not None and getattr(rot_frames, "ndim", 0) == 3:
                self.total_rotamers = int(rot_frames.shape[0])
                self.active_rotamer = 0
        self.residue = ()
        try:
            viewer.set_selected_residues([])
            viewer.atomSelectionChanged.emit([])
        except Exception:
            pass
        self.refresh(cmd, viewer)

    def _resolve_atom(self, atoms, chain: str, resseq: int):
        if atoms is None:
            return None
        names = atoms.dtype.names or ()
        rows = np.asarray(atoms["res_id"]) == resseq
        if chain and "chain" in names:
            rows &= np.char.strip(np.asarray(atoms["chain"], dtype=str)) == chain
        present = {str(n).strip() for n in np.asarray(atoms["atom_name"])[rows]} if "atom_name" in names else set()
        if self.attach_atom != "auto":
            return self.attach_atom if self.attach_atom in present else None
        for candidate in _AUTO_ATOMS:
            if candidate in present:
                return candidate
        return None

    # -- Delete ------------------------------------------------------------------ #
    def delete(self, cmd, viewer, which: str) -> None:
        """Remove AV objects this wizard made -- PyMOL's Delete, on objects."""
        wanted = str(which).strip().lower() or "last"
        if not self.created:
            cmd._emit_message(tr("labelling: nothing to delete"))
            return
        doomed = list(self.created) if wanted == "all" else [self.created.pop()]
        if wanted == "all":
            self.created = []
        for object_id in doomed:
            entry = viewer.objects.get(object_id)
            mp_id = getattr(getattr(entry, "state", None), "av_mean_object_id", None)
            if mp_id and mp_id in viewer.objects:
                viewer.remove_object(mp_id)
            rot_id = getattr(getattr(entry, "state", None), "av_rotamers_object_id", None)
            if rot_id and rot_id in viewer.objects:
                viewer.remove_object(rot_id)
            if object_id in viewer.objects:
                viewer.remove_object(object_id)
        if not self.created:
            self.total_rotamers = 0
            self.active_rotamer = 0
        viewer.update_view()
        self.refresh(cmd, viewer)
        cmd._emit_message(tr("labelling: deleted {n_doomed}").format(n_doomed=len(doomed)))



