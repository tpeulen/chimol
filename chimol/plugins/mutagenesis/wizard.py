"""The mutagenesis wizard: pick a residue, choose what it becomes, step, apply.

Its **state** (rows, prompt, menus) and its **runtime** are both here.  The
state used to live in ``chimol.ui.wizards.base`` -- the module that says what a
wizard *is* -- along with the state of every other wizard, so the generic
machinery carried a class per feature and each feature was split across two
directories.

The rotamers come from :mod:`.rotamers` and are written into the structure by
:func:`.edit.apply_mutation`, which the ``mutate`` command calls too. That was
``cmd._apply_mutation``, a private helper on the command object this reached
into -- fine while both halves were one mixin, silently broken the moment they
were not.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from chimol.i18n import mark, tr

from ...ui.gui._common import WizardRow
from .rotamers import MutationSite
from ...ui.menus.objects import MenuEntry

from contextlib import contextmanager

import numpy as np

from ...ui.wizards.base import RESIDUE_CHOICES, Wizard

__all__ = ["MutagenesisRunner"]


@dataclass
class MutagenesisWizard(Wizard):
    """Pick a residue, choose what it becomes, step the rotamers, apply.

    Attributes
    ----------
    object_id, object_name : str
        Which object the picked residue belongs to.
    residue : tuple
        ``(chain, resi, resn)`` of the residue being mutated.
    target : str
        The residue it would become, or ``""`` before one is chosen.
    rotamer : int
        Which conformation is being previewed, zero-based.
    bump_check : bool
        Whether the clash lines are drawn for the previewed conformation --
        PyMOL's `bump_check`, on by default, and the reason the wizard exists
        rather than a command.
    """

    title = mark("Mutagenesis")

    object_id: str = ""
    object_name: str = ""
    residue: tuple = ()
    target: str = ""
    rotamer: int = 0
    bump_check: bool = True
    #: ``(frequency, strain)`` per rotamer of the current target, for the panel.
    scores: list[tuple[float, float]] = field(default_factory=list)
    #: The built rotamers, scored once. PyMOL builds them into an object with a
    #: state each and never rebuilds; so does this, and stepping is a frame.
    site: MutationSite | None = None
    #: The object id of that preview -- PyMOL's `mutation`.
    preview_id: str = ""

    def panel(self) -> list[WizardRow]:
        """Return PyMOL's panel: banner, pop-up, stepper, toggle, buttons."""
        rows = [WizardRow("title", tr(self.title))]
        if not self.residue:
            rows.append(WizardRow("menu", tr("No residue picked"), "residue"))
            rows.append(WizardRow("button", tr("Done"), "wizard done"))
            return rows

        chain, resi, resn = self.residue
        where = f"{resn}`{resi}" + (f"/{chain}" if chain else "")
        rows.append(WizardRow("menu", tr("Mutate {where} to {target}").format(
                                  where=where, target=self.target or "..."),
                              "residue"))
        if self.target and self.scores:
            frequency, strain = self.scores[self.rotamer]
            rows.append(WizardRow(
                "button",
                tr("< rotamer {n}/{total} >").format(n=self.rotamer + 1, total=len(self.scores)),
                "wizard rotamer, next",
            ))
            rows.append(WizardRow(
                "menu",
                tr("   {percent:.0f}%  strain {strain:.1f}").format(
                    percent=frequency * 100, strain=strain),
                "rotamer",
            ))
        rows.append(WizardRow(
            "button",
            tr("Bump check: on") if self.bump_check else tr("Bump check: off"),
            "wizard bump, toggle",
        ))
        rows.append(WizardRow("button", tr("Apply"), "wizard apply"))
        rows.append(WizardRow("button", tr("Clear"), "wizard clear"))
        rows.append(WizardRow("button", tr("Done"), "wizard done"))
        return rows

    def prompt(self) -> list[str]:
        """Return one line, saying what is being waited for."""
        if not self.residue:
            return [tr("Mutagenesis: pick a residue")]
        if not self.target:
            return [tr("Mutagenesis: choose what it becomes")]
        return [
            tr("Mutagenesis: {n} of {total} rotamers -- Apply to keep it").format(
                n=self.rotamer + 1, total=len(self.scores))
        ]

    def menu(self, tag: str):
        """Return the residue chooser, or the rotamer list."""
        if tag == "residue":
            entries: list[MenuEntry] = []
            for group in RESIDUE_CHOICES:
                if entries:
                    entries.append(MenuEntry(""))
                entries.extend(
                    MenuEntry(name, f"wizard target, {name}") for name in group
                )
            return tuple(entries)
        if tag == "rotamer":
            return tuple(
                MenuEntry(
                    tr("{n:3d}  {percent:5.1f}%  strain {strain:6.2f}").format(
                        n=index + 1, percent=freq * 100, strain=strain),
                    f"wizard rotamer, {index + 1}",
                )
                for index, (freq, strain) in enumerate(self.scores)
            )
        return ()

class MutagenesisRunner(MutagenesisWizard):
    """``wizard mutagenesis``: the mutagenesis wizard, running."""

    name = "mutagenesis"
    aliases = ("mutate", "")
    #: The preview object's name and the bump-check group, as the mixin named them.
    PREVIEW_OBJECT = "mutation"
    BUMP_OBJECT = "_bump_check"

    def start(self, cmd, viewer, argument: str = "") -> None:
        viewer.wizard = self
        # A selection already made is the residue: starting the wizard with a
        # residue picked and then being asked to pick one is the sort of thing
        # that makes a panel feel like it is not listening.
        selected = viewer.selected_residues
        if selected:
            self.adopt_selection(cmd, viewer)
        # And it keeps listening: a residue clicked in the sequence strip
        # while the wizard runs becomes the subject (the sequence is how a
        # residue is picked when the 3-D view is crowded).
        self.listen(cmd, viewer)
        self.refresh(cmd, viewer)
        cmd._emit_message(tr("wizard: mutagenesis -- pick a residue"))

    def on_pick(self, cmd, viewer, atom_index) -> bool:
        # The mutagenesis wizard's clicks stay ordinary selections (PyMOL's
        # does the same); adoption happens through the selection change.
        return False

    def on_selection(self, cmd, viewer, payload: dict) -> None:
        if not payload.get("residues"):
            return
        before = self.residue
        self.adopt_selection(cmd, viewer)
        if self.residue and self.residue != before:
            # a new residue: the old target and preview no longer apply
            self.delete_preview(cmd, viewer)
            self.target = ""
            self.scores = []
            self.site = None
            self.refresh(cmd, viewer)

    def action(self, cmd, viewer, name: str, argument: str = "") -> bool:
        if name == "target":
            self.set_target(cmd, viewer, argument)
        elif name == "rotamer":
            self.step(cmd, viewer, argument)
        elif name == "bump":
            self.bump_check = not self.bump_check
            self.show_state(cmd, viewer)
        elif name == "apply":
            self.finish(cmd, viewer, keep=True)
        elif name == "clear":
            self.delete_preview(cmd, viewer)
            self.target = ""
            self.scores = []
            self.site = None
            self.bumps(cmd, viewer)
            self.refresh(cmd, viewer)
        else:
            return False
        return True

    def finish(self, cmd, viewer, keep: bool = False) -> None:
        """End the wizard: Apply writes the state in, anything else drops it.

        The source structure is only ever touched here. Everything before this
        was a separate object, which is what makes Clear and Done free -- there
        is nothing to undo, only an object to delete.
        """
        if keep:
            self.commit(cmd, viewer)
        self.delete_preview(cmd, viewer)
        from ..interactions.overlay import clear_overlay_group  # noqa: PLC0415

        for group in (self.BUMP_OBJECT, "clashes"):
            clear_overlay_group(viewer, group)
        viewer.measurements = {
            k: v for k, v in viewer.measurements.items()
            if k not in (
                "clashes", "clashes_ok", self.BUMP_OBJECT, f"{self.BUMP_OBJECT}_ok",
            )
        }
        # Leaving is not a scrub: whatever is on screen now is what the user
        # will be looking at, so it is drawn at full quality.
        viewer.end_scrub()
        super().finish(cmd, viewer, keep)
        cmd._emit_message(tr("wizard: applied") if keep else tr("wizard: done"))

    def adopt_selection(self, cmd, viewer) -> None:
        """Take the current selection's residue as the wizard's subject."""
        object_id = viewer.get_active_object_id()
        entry = viewer.objects.get(object_id) if object_id else None
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        if atoms is None or not len(atoms):
            return
        selected = viewer.selected_residues
        if not selected:
            return
        residue_ids = getattr(viewer.active_state(), "residue_ids", None)
        if residue_ids is None:
            return
        try:
            resi = int(np.asarray(residue_ids)[selected[0]])
        except Exception:
            return
        names = atoms.dtype.names or ()
        chains = (
            np.array([str(c) for c in atoms["chain"]]) if "chain" in names
            else np.array([""] * len(atoms))
        )
        rows = [
            i for i in range(len(atoms))
            if int(atoms["res_id"][i]) == resi
        ]
        if not rows:
            return
        self.object_id = object_id
        self.object_name = getattr(entry, "name", object_id)
        self.residue = (
            chains[rows[0]], resi, str(atoms["res_name"][rows[0]]).strip()
        )

    def set_target(self, cmd, viewer, residue_name: str) -> None:
        """Choose what the residue becomes, and preview the best rotamer."""
        if not self.residue:
            cmd._emit_error(tr("wizard: pick a residue first"))
            return
        self.target = str(residue_name).strip().upper()
        self.rotamer = 0
        self.preview(cmd, viewer, choose_best=True)

    def step(self, cmd, viewer, argument: str) -> None:
        """Move to another rotamer -- ``next`` or a 1-based number."""
        if not self.scores:
            return
        text = str(argument).strip().lower()
        if text in ("", "next", "+"):
            self.rotamer = (self.rotamer + 1) % len(self.scores)
        elif text in ("prev", "previous", "-"):
            self.rotamer = (self.rotamer - 1) % len(self.scores)
        else:
            try:
                self.rotamer = max(0, min(int(text) - 1, len(self.scores) - 1))
            except ValueError:
                cmd._emit_error(tr("wizard: rotamer must be a number or 'next'"))
                return
        # A state change, not a rebuild: the rotamers are already there.
        self.show_state(cmd, viewer)

    def preview(self, cmd, viewer, choose_best: bool = False) -> None:
        """Build every rotamer once, as **states of a preview object**.

        PyMOL's `do_library`, 1:1: it creates an object called `mutation` with
        one state per rotamer -- `cmd.create(obj_name, frag_name, 1, state)` in
        a loop, each state titled with the rotamer's frequency -- scores every
        state once, and leaves the source structure **untouched** until Apply.
        Stepping a rotamer is then a *frame change*, not a rebuild.

        Which is also why it is fast. Rebuilding the residue inside the source
        object, as this did before, re-ran `set_structure` on the whole
        molecule for every step: 2.2 s per rotamer on a 1363-atom protein, of
        which 0.97 s was recomputing ambient occlusion for atoms that had not
        moved. A separate object with the states already in it costs that once.
        """
        from .rotamers import build_rotamers, score_rotamers

        if not self.residue or not self.target:
            self.refresh(cmd, viewer)
            return
        entry = viewer.objects.get(self.object_id)
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        if atoms is None or not len(atoms):
            return

        chain, resi, _resn = self.residue
        rows = self.residue_rows(cmd, atoms, chain, resi)
        if not rows:
            cmd._emit_error(tr("wizard: the residue is no longer there"))
            return

        xyz = np.asarray(atoms["xyz"], dtype=float)
        atom_names = np.array([str(n).strip() for n in atoms["atom_name"]])
        elements = np.array([str(e).strip() for e in atoms["element"]])
        backbone = {
            atom_names[i]: xyz[i] for i in rows if atom_names[i] in ("N", "CA", "C", "O")
        }
        hydrogens = bool(np.any(np.isin(np.char.upper(elements), ("H", "D"))))
        try:
            site = build_rotamers(self.target, backbone, hydrogens=hydrogens)
        except (KeyError, ValueError) as exc:
            cmd._emit_error(tr("wizard: {exc}").format(exc=exc))
            return

        # Scored against the neighbourhood once, for every state, exactly as
        # the wizard scores every state before showing you any of them.
        centre = xyz[rows].mean(axis=0)
        near = np.linalg.norm(xyz - centre, axis=1) <= 12.0
        near[rows] = False
        site = score_rotamers(site, xyz[near], elements[near])

        self.site = site
        self.scores = [(rot.frequency, rot.strain) for rot in site.rotamers]
        if choose_best:
            self.rotamer = int(min(
                range(len(site.rotamers)),
                key=lambda k: (site.rotamers[k].strain, -site.rotamers[k].frequency),
            ))
        self.rotamer = max(0, min(self.rotamer, len(site.rotamers) - 1))

        self.show_states(cmd, viewer, site)
        self.show_state(cmd, viewer)

    def residue_rows(self, cmd, atoms, chain, resi) -> list[int]:
        """Every row of one residue, by chain and number."""
        names = atoms.dtype.names or ()
        chains = (
            np.array([str(c) for c in atoms["chain"]]) if "chain" in names
            else np.array([""] * len(atoms))
        )
        return [
            i for i in range(len(atoms))
            if int(atoms["res_id"][i]) == int(resi) and chains[i] == chain
        ]

    def show_states(self, cmd, viewer, site) -> None:
        """Create the `mutation` object, one state per rotamer.

        PyMOL names it `mutation` and so does this: it appears in the object
        list, it can be switched off, and `delete mutation` gets rid of it --
        the preview is an object like any other rather than a mode the panel
        owns.
        """
        from ...io.structure import StructurePayload

        self.delete_preview(cmd, viewer)
        keep_camera = self.keeps_the_camera(cmd, viewer)
        keep_camera.__enter__()

        frames = np.stack([rot.coords for rot in site.rotamers])
        first = frames[0]
        dtype = np.dtype([
            ("atom_name", "U4"), ("res_name", "U4"), ("res_id", "i4"),
            ("chain", "U2"), ("element", "U2"), ("xyz", "f8", 3),
        ])
        chain, resi, _resn = self.residue
        rows = np.array(
            [
                (name, self.target, int(resi), chain, element, tuple(xyz))
                for name, element, xyz in zip(site.names, site.elements, first)
            ],
            dtype=dtype,
        )
        payload = StructurePayload(
            coords=first,
            atoms=rows,
            bonds=np.asarray(site.bonds, dtype=int) if site.bonds else None,
            frames=frames,
            reader="mutation",
        )
        self.preview_id = viewer.add_payload(
            payload, name=self.PREVIEW_OBJECT, fit_camera=False
        )
        # In the source's frame, not its own. An object centred on its own
        # centroid is drawn at the middle of the scene, so a fourteen-atom
        # residue previewed that way appears nowhere near the residue it
        # replaces -- and the camera refits to it on top of that.
        viewer.set_frames(
            frames,
            object_id=self.preview_id,
            active_frame=self.rotamer,
            share_frame_with=self.object_id,
        )
        # Sticks and lines, which is what PyMOL shows a mutation object as
        # (`cmd.show(cmd.rep, obj_name)` with `rep` defaulting to lines, plus
        # `cmd.show('lines', obj_name)` unconditionally). Left at the default a
        # fourteen-atom residue is drawn as a *cartoon*, which splines a ribbon
        # through one residue and is the blob this first produced.
        with viewer.activate_object(self.preview_id), viewer.suspend_updates():
            viewer.set_cartoon_visible(False)
            viewer.set_trace_visible(False)
            viewer.set_atoms_visible(False)
            viewer.set_surface_visible(False)
            viewer.set_sticks_visible(True)
            viewer.set_lines_visible(True)
            viewer.set_nonbonded_visible(False)
        window = cmd._require_window_and_viewer()[0]
        if window is not None and hasattr(window, "refresh_objects"):
            try:
                window.refresh_objects()
            except Exception:
                pass
        keep_camera.__exit__(None, None, None)

    @contextmanager
    def keeps_the_camera(self, cmd, viewer):
        """Hold the framing across a wizard update.

        PyMOL sets `auto_zoom 0` around `do_library` for this reason: you have
        framed the residue you are mutating, and creating an object beside it
        must not take that away. chimol has more ways to move the camera than
        one flag covers -- a new object shifts the scene centre, a state change
        re-derives the radius -- so the view is saved and put back, which is
        the same promise made where it cannot be missed.
        """
        try:
            view = viewer.get_view_state()
        except Exception:
            view = None
        try:
            yield
        finally:
            if view is not None:
                try:
                    viewer.set_view_state(view)
                except Exception:
                    pass

    def show_state(self, cmd, viewer) -> None:
        """Show one rotamer: the frame, the bumps for it, and the panel.

        **One redraw**, and a draft one. Stepping used to cost three full
        rebuilds of every visible object -- the frame change, the bumps and the
        panel each asked for their own -- with an ambient-occlusion bake of the
        whole protein inside each. The molecule has not moved; only which state
        of a fourteen-atom object is shown has.
        """
        # No draft mode here, deliberately. Stepping a rotamer is not
        # scrubbing a trajectory: you are *looking* at each one to judge it,
        # and the draft path drops the occlusion bake, which is most of what
        # makes the picture readable. One suspended redraw is enough -- the
        # step costs about as much as a single rebuild rather than three.
        with self.keeps_the_camera(cmd, viewer), viewer.suspend_updates():
            if self.preview_id and self.site is not None:
                # The preview's own state, not the global timeline. PyMOL's
                # states *are* global; chimol's drive trajectory playback for
                # every object at once, and asking the whole scene for state
                # seven to step a nine-state rotamer re-derives the scene
                # bounds from a fourteen-atom object -- measured: the protein
                # shrinks to a speck and the camera cannot be put back, because
                # the zoom is derived rather than stored. Stepping the preview's
                # own state renders correctly and costs 32 ms. The panel says
                # which rotamer is on screen; the movie transport stays the
                # movie transport.
                with viewer.activate_object(self.preview_id):
                    preview_state = viewer.active_state()
                    viewer.select_state_frame(preview_state, self.rotamer)
            self.bumps(cmd, viewer)
            self.refresh(cmd, viewer)

    def bumps(self, cmd, viewer) -> None:
        """Draw the bump check for the state on screen, or clear it.

        PyMOL builds a `_bump_check` object out of the side chain and its
        surroundings and lets sculpting draw into it. The drawing is the same
        (:func:`~chimol.analysis.clashes.find_clashes` and PyMOL's own colour);
        what is different is that chimol has an overlay to draw into and does
        not need a second object to hang the geometry off.
        """
        from ...analysis.clashes import ClashCriteria, find_clashes, radii_for
        from .rotamers import BACKBONE

        measurements = {
            key: value for key, value in viewer.measurements.items()
            if key not in (self.BUMP_OBJECT, f"{self.BUMP_OBJECT}_ok")
        }
        viewer.measurements = measurements
        if not self.bump_check or self.site is None:
            viewer.update_view()
            return

        entry = viewer.objects.get(self.object_id)
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        if atoms is None:
            return
        chain, resi, _resn = self.residue
        rows = self.residue_rows(cmd, atoms, chain, resi)
        xyz = np.asarray(atoms["xyz"], dtype=float)
        elements = np.array([str(e).strip() for e in atoms["element"]])
        centre = xyz[rows].mean(axis=0) if rows else xyz.mean(axis=0)
        near = np.linalg.norm(xyz - centre, axis=1) <= 12.0
        near[rows] = False

        site = self.site
        rotamer = site.rotamers[self.rotamer]
        side_chain = [
            index for index, name in enumerate(site.names) if name not in BACKBONE
        ]
        combined = np.vstack([rotamer.coords[side_chain], xyz[near]])
        radii = np.concatenate([
            radii_for([site.elements[i] for i in side_chain]),
            radii_for(elements[near]),
        ])
        position = {atom: row for row, atom in enumerate(side_chain)}
        bonds = [
            (position[i], position[j]) for i, j in site.bonds
            if i in position and j in position
        ]
        subject = np.zeros(len(combined), dtype=bool)
        subject[: len(side_chain)] = True
        criteria = ClashCriteria.from_config()
        report = find_clashes(
            combined, radii, bonds, subject=subject, criteria=criteria
        )
        # The interactions plugin draws these marks, and draws them for the
        # `clashes` command too -- PyMOL's `bump_check` is the same geometry.
        # Declared as a dependency (`MutagenesisPlugin.requires`), so the boot
        # loads it first and says so if it is missing.
        from ..interactions.overlay import draw_clashes  # noqa: PLC0415

        draw_clashes(
            cmd, viewer, self.BUMP_OBJECT, None, report, criteria,
            coords=combined, radii=radii,
        )

    def delete_preview(self, cmd, viewer) -> None:
        """Remove the `mutation` object, if there is one."""
        preview = getattr(self, "preview_id", "")
        if not preview:
            return
        try:
            viewer.remove_object(preview)
        except Exception:
            try:
                viewer.objects.pop(preview, None)
            except Exception:
                pass
        self.preview_id = ""

    def commit(self, cmd, viewer) -> None:
        """Write the state on screen into the source residue -- PyMOL's Apply."""
        from .edit import apply_mutation
        from .rotamers import MutationResult

        if self.site is None or not self.residue:
            return
        entry = viewer.objects.get(self.object_id)
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        if atoms is None:
            return
        chain, resi, _resn = self.residue
        rows = self.residue_rows(cmd, atoms, chain, resi)
        if not rows:
            cmd._emit_error(tr("wizard: the residue is no longer there"))
            return
        self.site.indices = rows
        result = MutationResult(
            site=self.site, chosen=self.rotamer, residue_name=self.target
        )
        apply_mutation(
            cmd, viewer, self.object_id, self.object_name, atoms, result
        )


# Registered by the plugin (`chimol.plugins.mutagenesis`), not here: a wizard
# that registers itself on import is a wizard that cannot be unloaded, and
# "owner=core" was the claim that it could not be.
