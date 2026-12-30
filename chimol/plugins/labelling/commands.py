"""Labelling commands: attach dyes to a structure, load and save fps.json.

PyMOL's names and argument order, per the compatibility contract, with the
labelling workflow's own commands after them rather than in place of them.
The one new thing here is :meth:`LabellingCommands.add_dye`, which is the whole
point: ``add_dye <selection>, <dye spec>`` turns an atom you can point at into
an accessible-volume object in the scene, so a dye appears where its linker
could actually put it -- not as a dot at the attachment atom.

The selection is ordinary PyMOL syntax (``resi 344 and name CB``, ``chain A and
resn 344 and elem C``...), so any way of naming the attachment atom works. A
selection that reaches several atoms is ambiguous -- a dye attaches to *one*
atom -- so the command warns and takes the first atom in the selection, which
is the same answer the reference viewer would give for an atom-named residue.

The dye spec is the general grammar :func:`chimol.plugins.labelling.dyes.parse_dye_spec`
accepts: a preset name (``Cy5``), a simulation type plus numbers (``av1 20
0.5 3.5``), or ``name=value`` keyword overrides. The grammar is deliberately
extensible so a future dye model is a new simulation type, not a new command.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from chimol.i18n import tr

from ...commands.registry import CommandGroup, command

logger = logging.getLogger(__name__)


def _unquote(text: str) -> str:
    text = (text or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


def _first_atom_identity(state, mask: np.ndarray) -> tuple[str, int, str]:
    """``(chain, residue_seq_number, atom_name)`` of the first masked atom.

    Raises ``ValueError`` when the object carries no atom names -- a bead-only
    object (raw coordinates, no residue table) has nothing to label.
    """
    atoms = getattr(state, "atoms", None)
    if atoms is None:
        raise ValueError("that object has no atoms")
    fields = atoms.dtype.names or ()
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("the selection matched no atoms")
    index = int(np.where(mask)[0][0])
    chain = ""
    if "chain" in fields:
        chain = str(atoms["chain"][index]).strip()
    resseq = int(atoms["res_id"][index]) if "res_id" in fields else 0
    atom_name = ""
    if "atom_name" in fields:
        atom_name = str(atoms["atom_name"][index]).strip()
    if not atom_name:
        raise ValueError(
            "that object carries no atom names (beads/raw coordinates), "
            "so no dye attachment atom can be named"
        )
    return chain, resseq, atom_name


def _attach_dye(cmd, viewer, object_id: str, chain: str, resseq: int,
                atom_name: str, dye_spec: str, name: str = "", model: str = "") -> str | None:
    """Compute one dye's accessible volume and add it to the scene.

    The body of :meth:`LabellingCommands.add_dye` from the point where the
    attachment atom's identity is known, factored out because the labelling
    wizard reaches the same place by *picking* the atom instead of naming it
    in a selection -- one implementation, two surfaces.

    Returns the new object's id, or ``None`` (with the reason emitted) when
    the dye could not be attached.
    """
    entry = viewer.objects.get(object_id)
    state = getattr(entry, "state", None) if entry is not None else None
    obj_name = getattr(entry, "name", object_id) if entry is not None else object_id
    pdb_path = getattr(entry, "source_path", None) if entry is not None else None
    if state is None:
        cmd._emit_error(tr("add_dye: could not find the selected object"))
        return None

    from .av import compute_av
    from .dyes import parse_dye_spec

    try:
        params = parse_dye_spec(dye_spec, model=model)
    except ValueError as exc:
        cmd._emit_error(tr("add_dye: {exc}").format(exc=exc))
        return None

    params.update(
        {
            "chain_identifier": chain,
            "residue_seq_number": resseq,
            "atom_name": atom_name,
            "_position_name": name or f"{chain or ''}{resseq}_{atom_name}",
        }
    )

    # The AV backends read the structure from a PDB **file**. The file on
    # disk is not what is on screen once a residue was mutated, an atom moved
    # or hydrogens added -- so the object's *current* atoms are written to a
    # scratch PDB in the settings directory and that is what the dye is
    # attached to. The recorded source is only the fallback for an object
    # whose atom table cannot be written (a bead model without residues).
    atoms = getattr(state, "atoms", None)
    scratch = _current_structure_pdb(obj_name, atoms)
    if scratch is not None:
        pdb_path = str(scratch)
    if not pdb_path or not Path(pdb_path).is_file():
        cmd._emit_error(
            tr("add_dye: the structure {obj_name!r} has no atoms to write and no source PDB file recorded, so the dye's accessible volume cannot be computed").format(obj_name=obj_name)
        )
        return None

    try:
        with cmd.progress(
            tr("Computing accessible volume"),
            message=f"{chain or ''}{resseq}/{atom_name} {params.get('simulation_type')}",
        ) as report:
            report(0.0)
            av = compute_av(pdb_path, params)
    except Exception as exc:
        cmd._emit_error(tr("add_dye: {exc}").format(exc=exc))
        return None

    position_name = params["_position_name"]
    new_id = viewer.add_av(av, name=position_name, color=_position_color(position_name))
    shown = str(getattr(viewer.objects.get(new_id), "name", "") or position_name)
    if av.params.get("simulation_type") == "ROTAMER":
        kept = av.params.get("_rotamers_kept", av.n_points)
        total = av.params.get("_rotamers_total", av.n_points)
        z_part = av.params.get("partition", None)
        z_info = f", Z={z_part:.3f}" if z_part is not None else ""
        cmd._emit_message(
            tr("add_dye: {shown} attached to {value}{resseq}/{atom_name}, {kept}/{total} rotamers kept{z_info}, mean {mean:.2f} A from attachment  [{new_id}]").format(shown=shown, value=chain or '?', resseq=resseq, atom_name=atom_name, kept=kept, total=total, z_info=z_info, mean=np.asarray(av.mean_position).mean(), new_id=new_id)
        )
    else:
        cmd._emit_message(
            tr("add_dye: {shown} attached to {value}{resseq}/{atom_name}, {n_points:,} sampled points, mean {mean:.2f} A from attachment  [{new_id}]").format(shown=shown, value=chain or '?', resseq=resseq, atom_name=atom_name, n_points=av.n_points, mean=np.asarray(av.mean_position).mean(), new_id=new_id)
        )
    return new_id


def _current_structure_pdb(obj_name: str, atoms) -> Path | None:
    """Write *atoms* (the object's live table, file units in ``xyz``) to a scratch PDB.

    Returns the path, or ``None`` when there is nothing writable.
    """
    if atoms is None:
        return None
    try:
        names = atoms.dtype.names or ()
        if "xyz" not in names or "atom_name" not in names or len(atoms) == 0:
            return None
        from ...core.settings.dirs import settings_dir  # noqa: PLC0415
        from ...io.export import write_pdb  # noqa: PLC0415

        folder = settings_dir(create=True) / "labelling"
        folder.mkdir(parents=True, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(obj_name)) or "structure"
        path = folder / f"{safe}.current.pdb"
        write_pdb(path, atoms, np.asarray(atoms["xyz"], dtype=float), title=f"chimol {obj_name} (live atoms)")
        return path
    except Exception:  # noqa: BLE001 - fall back to the recorded source
        return None


def _resolve_plan(path: str) -> str:
    """An fps.json by name, looked for where a demo's material lives.

    ``load 148l.pdb`` finds the shipped structure through the demo data
    directories; a plan that ships beside it has to be findable the same way,
    or a demo can name its structure and not its labelling network. The same
    resolver, so the two cannot disagree about where the data is.
    """
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return str(candidate)
    try:
        from ..demos.catalog import resolve_structure  # noqa: PLC0415

        return str(resolve_structure(str(candidate)))
    except Exception:  # noqa: BLE001 - no demo material here; keep the name
        return str(candidate)


class LabellingCommands(CommandGroup):
    """Dye attachment, and fps.json load/save."""

    @command("add_dye", aliases=("dye",))
    def add_dye(self, selection: str = "", dye: str = "", name: str = "", model: str = "") -> None:
        """Attach a dye to the atoms a selection names.

        ``add_dye <selection>, <dye spec> [, <name>] [, model=<av|rotamer>]``. The selection is
        ordinary PyMOL syntax, so the attachment atom can be named any way
        that names one: ``resi 344 and name CB``, ``chain A and resn 344 and
        elem C``, or a named selection. A selection reaching more than one
        atom warns and takes the first atom in the selection.

        The dye spec is the general grammar from
        :func:`chimol.plugins.labelling.dyes.parse_dye_spec`: a preset name (``Cy5``),
        a simulation type plus numbers (``av1 20 0.5 3.5``), or ``name=value``
        keyword overrides. Model can be selected via ``model=rotamer`` or ``model=av``
        (defaulting to AV).

        The accessible volume is computed and shown as an object of its own,
        with a marker at the density-weighted mean position -- which is where
        a distance measurement attaches.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        sel = (selection or "").strip()
        if not sel:
            self._emit_error(tr("Usage: add_dye <selection>, <dye spec> [, name] [, model=av|rotamer]"))
            return
        dye_spec = (dye or "").strip()
        if not dye_spec:
            self._emit_error(tr("Usage: add_dye <selection>, <dye spec> [, name] [, model=av|rotamer]"))
            return

        name_str = (name or "").strip()
        model_str = (model or "").strip()
        if name_str.lower() in ("rotamer", "rot", "av", "av1", "av3") and not model_str:
            model_str = name_str
            name_str = ""

        try:
            hits = self._resolve_selection_to_atom_masks(viewer, sel)
        except Exception as exc:
            self._emit_error(tr("add_dye: {exc}").format(exc=exc))
            return
        if not hits:
            self._emit_error(tr("add_dye: '{sel}' matched no atoms").format(sel=sel))
            return

        # Which object to attach to: the first one the selection reached, and
        # its structure file -- the AV backends resolve the attachment atom by
        # identity from the PDB, and strip the residue's atoms before the walk.
        object_id, obj_name, mask = hits[0]
        entry = viewer.objects.get(object_id)
        state = getattr(entry, "state", None) if entry is not None else None
        if state is None:
            self._emit_error(tr("add_dye: could not find the selected object"))
            return

        try:
            chain, resseq, atom_name = _first_atom_identity(state, mask)
        except ValueError as exc:
            self._emit_error(tr("add_dye: {exc}").format(exc=exc))
            return

        n_matched = int(np.asarray(mask, dtype=bool).sum())
        if n_matched > 1:
            self._emit_message(
                tr("add_dye: '{sel}' matched {n_matched} atoms; attaching to the first ({value}{resseq}/{atom_name})").format(sel=sel, n_matched=n_matched, value=chain or '?', resseq=resseq, atom_name=atom_name)
            )

        _attach_dye(self, viewer, object_id, chain, resseq, atom_name,
                    dye_spec, name_str, model=model_str)

    @command("fps_load")
    def fps_load(self, path: str = "", structure: str = "") -> None:
        """Load an fps.json: its structures, and every position's accessible volume.

        ``fps_load <fps.json> [, <structure.pdb>]``. Each position is computed
        on the structure *it* names (``pdb_path``, relative to the document),
        so a plan spanning a protein and a DNA file loads whole; each structure
        it names is loaded into the scene once. A structure given here is used
        for every position instead; a position that names none takes the active
        structure. Each position becomes an AV object named as in the document,
        and the plan becomes the labelling editor's document.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        path = _unquote(path)
        if not path:
            self._emit_error(tr("Usage: fps_load <fps.json> [, structure.pdb]"))
            return
        path = _resolve_plan(path)
        override = _unquote(structure)
        if override and not Path(override).expanduser().is_file():
            self._emit_error(tr("fps_load: no such structure file {path}").format(path=override))
            return

        editor = self._fps_editor()
        if not editor.load(path, compute=False, structure=override):
            self._emit_error(tr("fps_load: {exc}").format(exc=editor.status))
            return
        names = list(editor.doc.positions)
        if not names:
            self._emit_error(tr("fps_load: {path} has no positions").format(path=path))
            return
        if not any(editor.structure_path(name) for name in names):
            self._emit_error(
                tr("fps_load: no structure given and the active object has no "
                "source PDB file")
            )
            return

        with self.progress(
            tr("Computing accessible volumes"),
            message=tr("{n_positions} positions").format(n_positions=len(names)),
        ):
            editor.compute(wait=True)
        computed = [name for name in names if editor.av_object(name) is not None]
        failed = [name for name in names if name not in computed]
        for name in failed:
            reason = editor.av_state.get(name) or tr("no structure file, attachment or volume")
            self._emit_message(tr("fps_load: {name} has no accessible volume: {reason}").format(
                name=name, reason=reason))
        if not computed:
            self._emit_error(tr("fps_load: no position of {name} could be computed").format(
                name=Path(path).name))
            return

        # Two rows in the object list, not thirty-four. A network's clouds and
        # its mean positions are two kinds of thing, each wanted or not wanted
        # as a set -- `disable av_clouds` is one click where seventeen eyes are
        # seventeen. Seventeen clouds drawn over the structure hide it, so the
        # set starts switched off: decided here, by the code that made them.
        grouped = False
        if len(computed) > 4:
            cloud_names, mean_names = [], []
            for name in computed:
                object_id = editor.av_object(name)
                entry = viewer.objects.get(object_id)
                cloud_names.append(str(getattr(entry, "name", "") or object_id))
                mean_id = getattr(getattr(entry, "state", None), "av_mean_object_id", None)
                if mean_id and mean_id in viewer.objects:
                    mean_names.append(str(getattr(viewer.objects[mean_id], "name", "") or mean_id))
            self.do(f"group av_clouds, {' '.join(cloud_names)}")
            self.do("group av_clouds, close")
            self.do("disable av_clouds")
            grouped = True
            if mean_names:
                self.do(f"group av_means, {' '.join(mean_names)}")
                self.do("group av_means, close")

        made = skipped = 0
        for distance_name, fields in editor.doc.distances.items():
            one = str(fields.get("position1_name", ""))
            two = str(fields.get("position2_name", ""))
            if one in computed and two in computed:
                made += 1
                continue
            skipped += 1
            self._emit_message(
                tr("fps_load: distance {distance_name!r} skipped -- one of its positions has no accessible volume").format(distance_name=distance_name)
            )

        # A host that ships an fps.json editor of its own gets the document --
        # the same host-hook shape `load` uses for `on_open_structure`.
        open_editor = getattr(window, "on_open_fps_editor", None)
        if callable(open_editor):
            try:
                open_editor(editor.doc.payload)
            except Exception as exc:
                self._emit_error(tr("fps_load: the host editor could not be opened: {exc}").format(exc=exc))

        # Remembered so `fps_edit` with no argument opens the plan just loaded.
        self.cmd._last_fps_path = str(path)
        self._emit_message(
            tr("fps_load: {n_avs} positions from {name}").format(n_avs=len(computed), name=Path(path).name)
            + (tr(", {made} distances drawn").format(made=made) if made else "")
            + (tr(" ({skipped} skipped)").format(skipped=skipped) if skipped else "")
            + (tr(" -- clouds grouped as av_clouds and switched off; "
               "`enable av_clouds` shows them") if grouped else "")
        )

    @command("fps_circle", aliases=("fps_plot", "labelling_network"))
    def fps_circle(self, path: str = "", dataset: str = "", tab: str = "") -> None:
        """Show the labelling plan as a circle: chains on the rim, distances as chords.

        ``fps_circle`` draws the scene's own plan and follows it -- attach a
        dye and it appears. ``fps_circle <plan.fps.json>`` draws a file
        instead, which is how a plan is looked at before it is loaded and
        computed: the layout costs nothing, the accessible volumes cost
        minutes.

        A distance's chord is coloured by the FRET efficiency at its declared
        value and Förster radius, because "is this pair measurable" is the
        question a distance list makes you compute in your head.

        Parameters
        ----------
        path : str, optional
            An fps.json to draw. Empty draws the scene; ``off`` closes.
        tab : str, optional
            Which tab to open: ``Network`` (the default), ``Positions``,
            ``Distances`` or ``JSON``.
        dataset : str, optional
            Which of the document's distance sets to draw -- the chooser at the
            top of the panel, from the command line. A document can declare
            several (an fps.json's chi-squared sections are the subsets each
            conformer model was scored against), and the choice governs the
            lines between the dye clouds as well as the chords.
        """
        target = _unquote(path)
        if target.strip().lower() in ("off", "hide"):
            self.cmd.panels.toggle(self.cmd, "fps_circle", "off")
            return
        self.cmd.panels.toggle(self.cmd, "fps_circle", "on")
        panel = self.cmd.window.viewer.gui.panels.get("fps_circle")
        if panel is None:
            return
        if not target:
            if not panel.editor.follow_scene and not panel.editor.doc.positions:
                panel.model = None                   # nothing edited: follow the scene again
            panel.refresh()
            wanted = _unquote(dataset)
            if wanted:
                panel.choose(wanted)
            self._open_tab(panel, tab)
            self._emit_message(
                (tr("fps_circle: {n_positions} positions from the scene") if panel.editor.follow_scene
                 else tr("fps_circle: {n_positions} positions")).format(
                    n_positions=len(panel.model.positions))
            )
            return
        file_path = Path(_resolve_plan(target))
        # Drawn before it is computed: the layout costs nothing, the
        # accessible volumes cost minutes -- Compute AVs (`fps_compute`) does that.
        if not panel.editor.load(str(file_path), compute=False):
            self._emit_error(tr("fps_circle: {exc}").format(exc=panel.editor.status))
            return
        panel.source = str(file_path)
        wanted = _unquote(dataset)
        if wanted and not panel.choose(wanted):
            self._emit_error(
                tr("fps_circle: {name} declares no distance set {wanted!r} -- it has ").format(name=file_path.name, wanted=wanted)
                + ", ".join(label for label, _keys in panel.datasets())
            )
        self._open_tab(panel, tab)
        self._emit_message(
            tr("fps_circle: {n_positions} positions, {n_distances} distances from {name}").format(n_positions=len(panel.model.positions), n_distances=len(panel.distances()), name=file_path.name)
            + (f" ({panel.dataset})" if wanted else "")
        )

    def _open_tab(self, panel, tab: str) -> None:
        """Open one of the panel's tabs by its (English) name, whatever language it is shown in."""
        wanted = _unquote(tab).strip()
        if not wanted or panel.open_tab(wanted):
            return
        from .circle_window import TABS  # noqa: PLC0415

        self._emit_error(
            tr("fps_circle: no such tab {tab!r} -- it has ").format(tab=tab) + ", ".join(TABS)
        )

    @command("fps_edit", aliases=("edit_fps",))
    def fps_edit(self, path: str = "") -> None:
        """Edit the labelling plan (``fps_edit``), or a file (``fps_edit plan.fps.json``).

        With no argument this opens the **labelling network** on its JSON tab:
        the plan, its positions, its distances and its text are one window, so
        editing the document and seeing what it means are not two places that
        have to be kept in step by hand.

        With a file it opens that file in a plain editor window, which is a
        different job -- a document that is not the plan on screen. Saving (the
        Save button, ``ctrl+s``) writes it and reloads it as the plan, so an
        edited position shows at once.
        """
        if not _unquote(path):
            self.fps_circle("", "", "JSON")
            return
        target = _unquote(path) or str(getattr(self.cmd, "_last_fps_path", "") or "")
        if not target:
            from ...core.settings.dirs import settings_dir  # noqa: PLC0415

            target = str(settings_dir(create=True) / "labelling.fps.json")
            self.fps_save(target)
        target_path = Path(target).expanduser()
        if not target_path.is_file():
            self._emit_error(tr("fps_edit: no such file {target_path}").format(target_path=target_path))
            return

        cmd = self.cmd

        def _reload(saved_path, _text) -> None:
            cmd.do(f'fps_load "{saved_path}"')

        from ...ui.panels.windows import open_editor_window  # noqa: PLC0415

        editor = cmd.editor(str(target_path), "json", window=False)
        open_editor_window(cmd, editor, target_path, on_save=_reload)
        cmd._last_fps_path = str(target_path)
        self._emit_message(tr("fps_edit: {name} -- Save reloads the plan").format(name=target_path.name))

    @command("fps_save")
    def fps_save(self, path: str = "") -> None:
        """Save the labelling plan as an fps.json.

        ``fps_save <fps.json>``. The plan is the labelling editor's document:
        every position (with the fields its accessible volume was computed
        from, so ``fps_load`` on the file reproduces the same clouds), every
        distance, the scoring groups and the FlexFit sets. Until something has
        been edited, the plan is the scene's -- every AV object a position.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        path = _unquote(path)
        editor = self._fps_editor()
        if not path:
            path = editor.path
        if not path:
            self._emit_error(tr("Usage: fps_save <fps.json>"))
            return
        editor.refresh()
        if not editor.doc.positions:
            self._emit_error(
                tr("fps_save: no accessible volumes in the scene; add one with "
                "`add_dye <selection>, <dye spec>` first")
            )
            return
        if not editor.save(path):
            self._emit_error(tr("fps_save: {exc}").format(exc=editor.status))
            return
        self._emit_message(
            tr("fps_save: {written} positions written to {name}").format(
                written=len(editor.doc.positions), name=Path(editor.path).name)
        )

    # -- the labelling plan, edited ------------------------------------------ #
    def _fps_editor(self):
        """The session's labelling-plan editor (:func:`.editor.editor_for`)."""
        from .editor import editor_for  # noqa: PLC0415

        return editor_for(self.cmd)

    def _panel_open(self) -> bool:
        viewer = getattr(getattr(self.cmd, "window", None), "viewer", None)
        gui = getattr(viewer, "gui", None)
        try:
            window = gui.window("fps_circle") if gui is not None else None
        except Exception:  # noqa: BLE001
            window = None
        return bool(window is not None and getattr(window, "visible", False))

    def _fps_report(self, editor, ok: bool = True) -> None:
        """Echo what the editor said, as the command's feedback line."""
        if editor.status:
            if editor.status_error or not ok:
                self._emit_error(editor.status)
            else:
                self._emit_message(editor.status)
        viewer = getattr(getattr(self.cmd, "window", None), "viewer", None)
        gui = getattr(viewer, "gui", None)
        try:
            window = gui.window("fps_circle") if gui is not None else None
            if window is not None:
                window.body_revision += 1
        except Exception:  # noqa: BLE001
            pass

    def _fps_compute(self, editor, names=None) -> None:
        """Compute AVs: beside the frame while the editor is open, else before returning."""
        if self._panel_open():
            editor.compute(names)
            return
        with self.progress(tr("Computing accessible volumes")):
            editor.compute(names, wait=True)

    @command("fps_position")
    def fps_position(self, name: str = "", chain: str = "", residue: str = "", atom: str = "",
                     structure: str = "") -> None:
        """Add a labelling position to the plan.

        ``fps_position`` adds an empty row (named once it has a chain and a
        residue); ``fps_position A132, A, 132, CB [, structure.pdb]`` adds a
        named one at that atom and computes its accessible volume. An empty
        name is made from the chain and residue (``A132``).
        """
        editor = self._fps_editor()
        if not (chain or residue):
            editor.add_position_row()
            self._fps_report(editor)
            return
        rid = editor.add_position(_unquote(name), _unquote(chain), _unquote(residue),
                                  _unquote(atom), structure=_unquote(structure))
        if not rid:
            self._fps_report(editor, False)
            return
        if not self._panel_open():
            editor.wait()
        self._emit_message(tr("fps_position: {name} at {chain} {residue} {atom}").format(
            name=rid, chain=chain, residue=residue, atom=editor.position(rid).get("atom_name", "")))

    @command("fps_set")
    def fps_set(self, record: str = "", field: str = "", value: str = "") -> None:
        """Set one field of a position or a distance of the plan.

        ``fps_set A132, linker_length, 22`` / ``fps_set 36_132, Forster_radius, 60``.
        A position's accessible volume is recomputed when the field is one it
        is computed from.
        """
        editor = self._fps_editor()
        record, field = _unquote(record), _unquote(field)
        if not record or not field:
            self._emit_error(tr("Usage: fps_set <position or distance>, <field>, <value>"))
            return
        editor.detach()
        if editor.position(record) is not None:
            ok = editor.set_position(record, field, _unquote(value))
        elif editor.distance(record) is not None:
            ok = editor.set_distance(record, field, _unquote(value))
        else:
            self._emit_error(tr("fps_set: the plan has no position or distance {name!r}").format(
                name=record))
            return
        self._fps_report(editor, ok)

    @command("fps_rename")
    def fps_rename(self, old: str = "", new: str = "", what: str = "position") -> None:
        """Rename a position (its distances follow) or, with ``distance``, a distance."""
        editor = self._fps_editor()
        old, new = _unquote(old), _unquote(new)
        if not old or not new:
            self._emit_error(tr("Usage: fps_rename <old>, <new> [, distance]"))
            return
        if str(what).strip().lower().startswith("dist"):
            ok = editor.set_distance(old, "name", new)
        else:
            ok = editor.rename_position(old, new)
        if ok:
            self._emit_message(tr("fps_rename: {old} is now {new}").format(old=old, new=new))
        self._fps_report(editor, ok)

    @command("fps_delete")
    def fps_delete(self, names: str = "", what: str = "position") -> None:
        """Delete positions (with their distances and clouds), only their AVs, or distances.

        ``fps_delete A132 D36`` removes the positions, the distances that use
        them and their dye clouds; ``fps_delete A132, av`` only the cloud;
        ``fps_delete 36_132, distance`` a distance.
        """
        editor = self._fps_editor()
        wanted = [_unquote(n) for n in str(names).split() if _unquote(n)]
        if not wanted:
            self._emit_error(tr("Usage: fps_delete <names> [, av | distance]"))
            return
        kind = str(what).strip().lower()
        if kind in ("av", "avs", "cloud"):
            editor.delete_avs(wanted)
        elif kind.startswith("dist"):
            editor.delete_distances(wanted)
        else:
            editor.delete_positions(wanted)
        self._fps_report(editor)

    @command("fps_attach")
    def fps_attach(self, position: str = "", selection: str = "sele") -> None:
        """Attach a position to the first atom of a selection (a new position when none is named).

        ``fps_attach A132`` moves A132 to the atom just clicked (``sele``);
        ``fps_attach , resi 44 and name CB`` starts a new position there. The
        way to place a dye by pointing at the structure: click an atom, then
        **Attach to selection** in the Positions tab.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        editor = self._fps_editor()
        sel = _unquote(selection).strip() or "sele"
        try:
            hits = self._resolve_selection_to_atom_masks(viewer, sel)
        except Exception as exc:  # noqa: BLE001
            self._emit_error(tr("fps_attach: {exc}").format(exc=exc))
            return
        if not hits:
            self._emit_error(tr("fps_attach: '{sel}' matched no atoms -- click an atom first").format(
                sel=sel))
            return
        object_id, obj_name, mask = hits[0]
        entry = viewer.objects.get(object_id)
        state = getattr(entry, "state", None)
        try:
            chain, resseq, atom_name = _first_atom_identity(state, mask)
        except ValueError as exc:
            self._emit_error(tr("fps_attach: {exc}").format(exc=exc))
            return
        source = str(getattr(entry, "source_path", "") or "")
        if not (source.lower().endswith((".pdb", ".ent")) and Path(source).is_file()):
            written = _current_structure_pdb(obj_name, getattr(state, "atoms", None))
            source = str(written) if written is not None else ""
        name = _unquote(position)
        if name and editor.position(name) is not None:
            if source:
                editor.position(name)["pdb_path"] = source
            editor.set_position(name, "chain_identifier", chain)
            editor.set_position(name, "residue_seq_number", resseq)
            ok = editor.set_position(name, "atom_name", atom_name)
            rid = name
        else:
            rid = editor.add_position(name, chain, resseq, atom_name, structure=source)
            ok = bool(rid)
        if ok:
            editor.selected_pos = rid
            if not self._panel_open():
                editor.wait()
            self._emit_message(tr("fps_attach: {name} at {chain} {residue} {atom}").format(
                name=rid, chain=chain, residue=resseq, atom=atom_name))
        self._fps_report(editor, ok)

    @command("fps_step")
    def fps_step(self, name: str = "", step: str = "1") -> None:
        """Move a position to the next (``1``) or previous (``-1``) residue of its chain."""
        editor = self._fps_editor()
        name = _unquote(name) or editor.selected_pos
        try:
            delta = int(float(step))
        except ValueError:
            self._emit_error(tr("Usage: fps_step <position>, <+1 | -1>"))
            return
        ok = editor.step_residue(name, delta)
        if ok:
            editor.selected_pos = editor.selected_pos or name
            params = editor.position(editor.selected_pos) or {}
            self._emit_message(tr("fps_step: {name} at {chain} {residue} {atom}").format(
                name=editor.selected_pos, chain=params.get("chain_identifier", ""),
                residue=params.get("residue_seq_number", ""), atom=params.get("atom_name", "")))
            if not self._panel_open():
                editor.wait()
        self._fps_report(editor, ok)

    @command("fps_structure")
    def fps_structure(self, position: str = "", source: str = "") -> None:
        """Give a position its structure: a PDB file, or a 4-character ID fetched from the RCSB.

        ``fps_structure A132, model.pdb`` / ``fps_structure A132, 148L``. An
        empty position starts a new row on that structure.
        """
        editor = self._fps_editor()
        source = _unquote(source)
        if not source:
            self._emit_error(tr("Usage: fps_structure <position>, <file.pdb | PDB ID>"))
            return
        ok = editor.set_structure(_unquote(position), source)
        self._fps_report(editor, ok)

    @command("fps_compute", aliases=("fps_av",))
    def fps_compute(self, names: str = "") -> None:
        """Compute the accessible volume of every position of the plan (or of the named ones)."""
        editor = self._fps_editor()
        wanted = [_unquote(n) for n in str(names).split() if _unquote(n)] or None
        self._fps_compute(editor, wanted)
        self._emit_message(tr("fps_compute: {n} position(s)").format(
            n=len(wanted or editor.position_names)))
        self._fps_report(editor)

    @command("fps_mrc")
    def fps_mrc(self, path: str = "", names: str = "") -> None:
        """Save accessible volumes as MRC maps.

        ``fps_mrc A132.mrc, A132`` writes one; ``fps_mrc maps/`` writes every
        computed one into a folder, one file per position.
        """
        editor = self._fps_editor()
        path = _unquote(path)
        if not path:
            self._emit_error(tr("Usage: fps_mrc <file.mrc | folder> [, names]"))
            return
        wanted = [_unquote(n) for n in str(names).split() if _unquote(n)] or editor.position_names
        written = editor.write_mrc(wanted, path)
        self._fps_report(editor, bool(written))

    @command("fps_distance")
    def fps_distance(self, position1: str = "", position2: str = "", type: str = "dRDA",
                     R0: str = "", distance: str = "", error_neg: str = "", error_pos: str = "",
                     score_set: str = "") -> None:
        """Add a distance between two positions of the plan.

        ``fps_distance`` adds an empty row; ``fps_distance D36, A132, dRDA, 52,
        37.6, 5.8, 5.8 [, set]`` a complete one (type dRDA, dRDAE, dRMP or
        pRDA; Förster radius, distance and errors in angstrom).
        """
        editor = self._fps_editor()
        if not (position1 and position2):
            editor.add_distance_row()
            self._fps_report(editor)
            return
        rid = editor.add_distance(_unquote(position1), _unquote(position2), _unquote(type),
                                  R0, distance, error_neg, error_pos, _unquote(score_set))
        if rid in editor.doc.distances:
            self._emit_message(tr("fps_distance: {name}").format(name=rid))
        self._fps_report(editor, rid in editor.doc.distances)

    @command("fps_distribution")
    def fps_distribution(self, distance: str = "", path: str = "") -> None:
        """Load a pRDA distance's distribution: R_DA and p(R_DA) in two columns, one header line."""
        editor = self._fps_editor()
        if not distance or not path:
            self._emit_error(tr("Usage: fps_distribution <distance>, <file>"))
            return
        ok = editor.load_distribution(_unquote(distance), _unquote(path))
        self._fps_report(editor, ok)

    @command("fps_score_set")
    def fps_score_set(self, name: str = "", action: str = "add") -> None:
        """Add a scoring group (a chi-squared set of distances), or remove one with ``remove``."""
        editor = self._fps_editor()
        name = _unquote(name)
        if not name:
            self._emit_error(tr("Usage: fps_score_set <name> [, remove]"))
            return
        if str(action).strip().lower() in ("remove", "delete", "off"):
            ok = editor.remove_score_set(name)
        else:
            ok = editor.add_score_set(name)
        self._fps_report(editor, ok)

    @command("fps_flexfit")
    def fps_flexfit(self, name: str = "", action: str = "add", first: str = "",
                    second: str = "") -> None:
        """Edit the plan's FlexFit sets: flexible residues and bonds.

        ``fps_flexfit loop1`` adds a set, ``fps_flexfit loop1, remove`` removes
        it; ``fps_flexfit loop1, residue, A 12`` adds a flexible residue,
        ``fps_flexfit loop1, bond, A 12 CA, A 13 N`` a bond;
        ``remove_residue, 0`` / ``remove_bond, 0`` remove one by row.
        """
        editor = self._fps_editor()
        name = _unquote(name)
        verb = str(action).strip().lower()
        if not name:
            self._emit_error(tr("Usage: fps_flexfit <set> [, add | remove | residue | bond | "
                                "remove_residue | remove_bond, ...]"))
            return
        if verb == "add":
            ok = editor.add_flexfit_set(name)
        elif verb == "remove":
            ok = editor.remove_flexfit_set(name)
        else:
            if name not in editor.flexfit:
                self._emit_error(tr("fps_flexfit: no FlexFit set {name!r}").format(name=name))
                return
            editor.select_flexfit_set(name)
            if verb == "residue":
                parts = _unquote(first).split()
                ok = editor.add_flexfit_residue(*(parts + ["", 0])[:2])
            elif verb == "bond":
                ok = editor.add_flexfit_bond(tuple(_unquote(first).split()),
                                             tuple(_unquote(second).split()))
            elif verb in ("remove_residue", "remove_bond"):
                try:
                    index = int(_unquote(first))
                except ValueError:
                    self._emit_error(tr("fps_flexfit: {verb} needs a row number").format(verb=verb))
                    return
                ok = (editor.remove_flexfit_residue(index) if verb == "remove_residue"
                      else editor.remove_flexfit_bond(index))
            else:
                self._emit_error(tr("fps_flexfit: unknown action {verb!r}").format(verb=verb))
                return
        self._fps_report(editor, ok)

    @command("fps_clear")
    def fps_clear(self) -> None:
        """Clear the labelling plan: every position, distance and dye cloud."""
        editor = self._fps_editor()
        editor.clear()
        self._fps_report(editor)

    @command("save_rotamers", aliases=("rotamers_save",))
    def save_rotamers(self, name: str = "", path: str = "") -> None:
        """Save rotamer conformers of an AV object to a multi-MODEL PDB file.

        ``save_rotamers <av_object_name>, <filename.pdb>``.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        name = _unquote(name).strip()
        path = _unquote(path).strip()
        if not name or not path:
            self._emit_error(tr("Usage: save_rotamers <av_object_name>, <filename.pdb>"))
            return

        target_entry = None
        for object_id, entry in viewer.objects.items():
            if object_id == name or getattr(entry, "name", "") == name:
                target_entry = entry
                break
            av_cand = getattr(getattr(entry, "state", None), "av", None)
            if av_cand is not None and getattr(av_cand, "position_name", "") == name:
                target_entry = entry
                break

        if target_entry is None:
            self._emit_error(tr("save_rotamers: object {name!r} not found in scene").format(name=name))
            return

        av = getattr(getattr(target_entry, "state", None), "av", None)
        if av is None or getattr(av, "conformer_coords", None) is None or len(av.conformer_coords) == 0:
            self._emit_error(tr("save_rotamers: {name!r} has no rotamer conformers").format(name=name))
            return

        try:
            pdb_str = av.rotamer_pdb()
            out_path = Path(path).expanduser().resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(pdb_str, encoding="utf-8")
            self._emit_message(
                tr("save_rotamers: saved {n_conformer_coords} conformers of {name!r} to {name2}").format(n_conformer_coords=len(av.conformer_coords), name=name, name2=out_path.name)
            )
        except Exception as exc:
            self._emit_error(tr("save_rotamers: {exc}").format(exc=exc))


def _distance_label(
    distance_name: str,
    positions: np.ndarray,
    experiment: float | None = None,
) -> str:
    """A distance row's label: the fps name with model -- and experiment.

    A document that declares a FRET pair is a *measurement plan*, and the
    line between the dye clouds' means is where the plan meets the model:
    the label carries both, ``exp 52.1 / model 49.8 A``, so the drawn
    geometry and the declared experiment are readable in one place. Without
    a declared value it stays the model distance alone.
    """
    value = float(np.linalg.norm(positions[0] - positions[1]))
    if experiment is not None:
        return f"{distance_name}: exp {experiment:.1f} / model {value:.1f} A"
    return f"{distance_name}: {value:.1f} A"


def _position_color(
    position_name: str, *, alpha: float | None = None
) -> tuple[float, float, float, float]:
    """A stable surface colour for a position, distinct from its neighbours.

    Two AVs in one scene have to be distinguishable, so the colour comes from
    the position name rather than a fixed default. The palette is the same
    well-spaced set the measurement dash colours use. The alpha is the value
    the labelling tool this replaces shipped as its "beautiful default
    transparency" -- kept, because the look people expect from that tool is
    the look this one owes them, and overridable for a scene with a dozen
    clouds in it, where that alpha is fog.

    Parameters
    ----------
    position_name : str
        The position the colour belongs to.
    alpha : float, optional
        Replace the palette's transparency.
    """
    palette = [
        (0.25, 0.65, 0.90, 0.35),
        (0.90, 0.40, 0.20, 0.35),
        (0.30, 0.75, 0.40, 0.35),
        (0.75, 0.30, 0.65, 0.35),
        (0.90, 0.75, 0.20, 0.35),
        (0.40, 0.40, 0.90, 0.35),
    ]
    index = sum(ord(ch) for ch in position_name) % len(palette)
    colour = palette[index]
    if alpha is None:
        return colour
    return colour[:3] + (float(alpha),)


__all__ = ["LabellingCommands"]
