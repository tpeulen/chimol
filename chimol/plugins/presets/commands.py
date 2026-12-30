"""The ``preset`` family: one command from a loaded structure to a figure.

A preset is a short recipe of ordinary commands -- hide, show, colour, a
couple of settings -- that takes the selection from whatever state it is in
to the picture its name promises. The names here are the molecular-viewing
world's shared vocabulary: users arriving from any other viewer look for
``simple``, ``pretty``, ``technical``, ``ligands`` and find them here doing
what those names mean everywhere else.

The recipes are chimol's own. Each is written against what its name must
produce for a fluorescence structure -- a cartoon that reads at presentation
size, ligands distinguishable from their pocket, colours that survive a
projector -- using chimol's command set and chimol's selection classes
(``polymer``, ``solvent``, ``hetatm``, the element selectors). Nothing here
is a port of another program's code; where another viewer's preset does
something chimol cannot express, the step is **skipped and named** rather
than approximated -- :meth:`PresetCommands._preset_note` collects the skips
and the command reports them once, so a preset never quietly does less than
its name promises. Three chimol facts shape every recipe:

* ``ribbon``-class cartoons: chimol draws one cartoon, and a preset that
  wants a thinner one says so rather than faking it.
* polar contacts come from :mod:`~chimol.analysis.hbonds` through the
  ``distance`` command; the presets draw them for real, unlabelled -- a
  protein draws a few hundred, and a number over each is unreadable.
* chimol's settings are one global display config where another viewer
  scopes a setting to a selection. A preset that *chooses* a value says
  once that the choice reaches everything
  (:meth:`PresetCommands._set_global`); restoring a default everywhere
  needs no note, because that is what "reset" means.

The colour helpers are commands in their own right (``util.cbc`` and
friends) so the presets -- and a user at the prompt -- can reach them:
``cbc`` colours each chain from :data:`~chimol.core.colors.CHAIN_COLOR_CYCLE`,
``cnc`` colours everything *except* carbon by element, ``cbac``/``cbag`` do
that and then set carbon to one colour, and ``chainbow`` runs a spectrum
along each chain.
"""

from __future__ import annotations

import numpy as np

from chimol.i18n import mark, tr

from ...core.colors import CHAIN_COLOR_CYCLE, _build_element_color_array, as_rgba
from ...commands.registry import CommandGroup, command
from ...core.selection.types import Selection

# --------------------------------------------------------------------------- #
# The atom groups the recipes speak in, spelled from chimol's own selection
# classes -- the parser's chemical grammar is the authority, so a modified
# residue engineered into the sequence stays in the macromolecule and a
# buffer component stays out without this module listing residue names.
# --------------------------------------------------------------------------- #
#: Everything belonging to the macromolecule: protein and nucleic acid both.
MACROMOLECULE = "polymer"

#: Water plus what chimol classes as solvent.
SOLVENT = "solvent"

#: Structural ions that crystallography drops into the solvent. chimol
#: classes them with the water; a recipe that must survive a dialysis
#: buffer keeps them visible through this group instead.
IONS = "resn CA+HG+K+NA+ZN+MG+CL"

#: Small-molecule chemistry: heterogeneous atoms that are neither
#: macromolecule nor solvent. Water networks bridging a ligand are
#: addressed where a recipe needs them, not lumped in here.
HETERO = f"hetatm and not ({SOLVENT}) and not ({IONS})"

#: Hetero plus solvent: everything that is not the macromolecule proper.
NON_MACROMOLECULE = f"(({HETERO}) or ({SOLVENT}) or ({IONS}))"


def load_reference_presets() -> dict[str, dict]:
    """The declared presets, keyed by name, in file order.

    Read on demand rather than at import, so a retuned preset takes effect on
    the next invocation -- which is the point of having them as data while
    someone is adjusting one and looking at the result.

    Returns
    -------
    dict
        ``{key: {"title", "description", "commands"}}``. Empty rather than
        raising when the file is missing or malformed: a broken preset table
        must not stop the viewer starting.
    """
    import json  # noqa: PLC0415
    import pathlib  # noqa: PLC0415

    path = pathlib.Path(__file__).resolve().parents[2] / "ui" / "data" / "presets.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}

    presets: dict[str, dict] = {}
    for entry in data.get("presets") or ():
        key = str(entry.get("key") or "").strip()
        if not key:
            continue
        presets[key] = {
            "title": str(entry.get("title") or key),
            "description": str(entry.get("description") or ""),
            "commands": [str(line) for line in entry.get("commands") or ()],
        }
    return presets


class PresetCommands(CommandGroup):
    """The ``preset`` command and the ``util`` colour helpers it is built from."""

    #: name -> (menu label, one-line description). The order is the object
    #: menu's order: the overview presets first, then the ligand-focused
    #: ones, then the resting state.
    PRESETS: dict[str, str] = {
        "classified": mark("representations by atom class, colours untouched"),
        "simple": mark("chain colours, cartoon, ligands as sticks"),
        "simple_no_solv": mark("simple, with the solvent hidden"),
        "ball_and_stick": mark("everything as balls and sticks"),
        "b_factor_putty": mark("a putty cartoon ramped by b-factor"),
        "technical": mark("chain rainbow, lines everywhere, ligands as sticks"),
        "ligands": mark("the ligands and what surrounds them"),
        "ligand_sites": mark("ligand sites, with a surface on the pocket"),
        "ligand_cartoon": mark("ligand sites, drawn as a cartoon"),
        "pretty": mark("cartoon ramped along the sequence, ligands as sticks"),
        "pretty_solv": mark("pretty, keeping the solvent"),
        "publication": mark("pretty, with smoothed loops"),
        "pub_solv": mark("publication, keeping the solvent"),
        "interface": mark("chains coloured, interface residues as sticks"),
        "default": mark("lines and nonbonded, coloured by element"),
    }

    #: The declared look preset set, **declared in JSON** rather than written
    #: here: `chimol/ui/data/presets.json` carries each one's title, its
    #: one-line documentation and the commands it runs. Two reasons, and the
    #: second is the one that matters.
    #:
    #: A preset *is* a list of commands -- there was no Python in any of them
    #: worth keeping -- so as data one can be added or retuned without touching
    #: code, which is what makes adjusting one while looking at the result
    #: bearable.
    #:
    #: And the description is the menu's tooltip, the `preset_cx` listing and
    #: the documentation, from **one copy**. Three transcriptions of one
    #: sentence is how a tooltip ends up describing what a control used to do.
    #:
    #: This set is *complementary* to :attr:`PRESETS`: those choose what to
    #: **show** (ligands, sites, interfaces), these choose how what is shown
    #: should **look**.
    @property
    def CHIMERAX_PRESETS(self) -> dict[str, str]:  # noqa: N802 - it is a table
        """``key -> description`` for the declared presets."""
        return {
            key: entry["description"]
            for key, entry in load_reference_presets().items()
        }

    @command("preset_cx", aliases=("cxpreset",))
    def preset_cx(self, name: str = "", selection: str = "all") -> None:
        """Apply one of the declared look presets.

        A separate command from :meth:`preset` because it is a separate set --
        see :attr:`CHIMERAX_PRESETS`. Run with no name to list them.

        Parameters
        ----------
        name : str
            One of the keys in ``ui/data/presets.json``.
        selection : str, optional
            What to apply it to; everything by default. The lighting presets
            are global whatever is passed, and say so.
        """
        declared = load_reference_presets()
        key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
        if not key:
            if not declared:
                self._emit_error(tr("preset_cx: ui/data/presets.json could not be read"))
                return
            width = max(len(k) for k in declared)
            for entry_key, entry in declared.items():
                self._emit_message(f"  {entry_key:<{width}}  {tr(entry['description'])}")
            return
        if key not in declared:
            self._emit_error(
                tr("Unknown preset '{name}'. Use one of: ").format(name=name) + ", ".join(declared)
            )
            return

        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        sel = str(selection).strip() or "all"
        self._preset_skipped = []
        for line in declared[key]["commands"]:
            step = str(line).replace("{sel}", sel)
            try:
                self._run_preset_command(step)
            except Exception as exc:  # noqa: BLE001
                self._emit_error(tr("preset_cx {key}: '{step}': {exc}").format(key=key, step=step, exc=exc))
                return
        message = tr("preset_cx {key}: {title}, applied to ({selection})").format(
            key=key, title=tr(declared[key]["title"]), selection=sel)
        if self._preset_skipped:
            message += "; " + "; ".join(self._preset_skipped)
        self._emit_message(message)

    @command("preset")
    def preset(self, name: str = "", selection: str = "all") -> None:
        """Apply one of the named presets.

        Parameters
        ----------
        name : str
            One of :attr:`PRESETS`. With no name, the available presets are
            listed.
        selection : str, optional
            What to apply it to; everything by default.
        """
        key = str(name).strip().lower().replace(" ", "_")
        if not key:
            self._emit_message(
                tr("preset: ")
                + ", ".join(
                    f"{n} ({tr(d)})" for n, d in self.PRESETS.items()
                )
            )
            return
        if key not in self.PRESETS:
            self._emit_error(
                tr("Unknown preset '{name}'. Use one of: ").format(name=name)
                + ", ".join(self.PRESETS)
            )
            return

        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        sel = str(selection).strip() or "all"
        self._preset_skipped: list[str] = []
        try:
            getattr(self, f"_preset_{key}")(sel)
        except Exception as exc:
            self._emit_error(tr("preset {key}: {exc}").format(key=key, exc=exc))
            return

        message = tr("preset {key}: applied to ({selection})").format(key=key, selection=sel)
        if self._preset_skipped:
            # Named, not silently dropped: a preset that quietly does less
            # than its name promises is the failure this module exists to
            # avoid.
            message += tr(" -- not applied: {skipped}").format(
                skipped="; ".join(dict.fromkeys(self._preset_skipped)))
        self._emit_message(message)

    # ------------------------------------------------------------------ #
    # Shared steps
    # ------------------------------------------------------------------ #
    def _preset_note(self, what: str) -> None:
        """Record a step chimol cannot perform, to report once at the end."""
        self._preset_skipped.append(what)

    def _preset_reset(self, sel: str) -> None:
        """Return the selection to the resting state, colours untouched.

        Every preset starts here, so presets compose: applying one after
        another replaces the picture instead of stacking on top of it. The
        values are chimol's own defaults, written out because a preset that
        must first *undo* its siblings cannot rely on them still holding.
        """
        self._run_preset_command(f"cartoon auto, {sel}")
        self._run_preset_command(f"hide everything, {sel}")
        self._set_global("sphere_scale", 1.0, note=False)
        self._set_global("stick_radius", 0.15, note=False)
        self._set_global("cartoon_flat_sheets", "on", note=False)
        self._set_global("cartoon_smooth_loops", "off", note=False)
        self._set_global("cartoon_side_chain_helper", "off", note=False)

    #: The recipes call the reset by its shorter working name.
    _preset_prepare = _preset_reset

    def _set_global(self, name: str, value, *, note: bool = True) -> None:
        """Write a setting, noting that chimol's are not per-selection.

        chimol keeps one display config, so the change reaches everything.
        The note is what stops that being a surprise on the second object --
        but it is only worth making when the preset is *choosing* a value.
        The resets in :meth:`_preset_reset` pass ``note=False``: restoring a
        default everywhere is what "undo the other presets" means anyway.
        """
        self._run_preset_command(f"set {name}, {value}")
        if note:
            self._preset_note(
                f"{name} is global in chimol, so it was not scoped to the selection"
            )

    def _run_preset_command(self, line: str) -> None:
        """Run one step, letting a failure abort the preset with its message."""
        self.do(line)

    def _polar_contacts(
        self, sele1: str, sele2: str, *, name: str,
        dash_width: float | None = None, require: str | None = None,
    ) -> None:
        """Draw the polar contacts between two selections, unlabelled.

        Unlabelled on purpose: a protein draws a few hundred contacts and a
        number over each is unreadable.

        Parameters
        ----------
        sele1, sele2 : str
            The two sides of the contact search.
        name : str
            Measurement name, so re-running a preset replaces its contacts
            rather than stacking a second set on top.
        dash_width : float, optional
            A thinner dash where the preset draws a dense picture.
        require : str, optional
            A selection that must match something first. With no ligand
            there is nothing to contact, and an empty measurement object is
            worse than none.
        """
        if require is not None and not self._count_atoms(require):
            return
        self._run_preset_command(
            f"distance {name}, {sele1}, {sele2}, mode=2, label=0, quiet=1"
        )
        if dash_width is not None:
            self._set_global("dash_width", dash_width)

    def _count_atoms(self, sele: str) -> int:
        """How many atoms a selection reaches, across every object."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return 0
        try:
            hits = self._resolve_selection_to_atom_masks(viewer, sele)
        except ValueError:
            return 0
        return sum(int(np.count_nonzero(mask)) for _id, _name, mask in hits)

    # -- the util colour helpers ---------------------------------------- #
    def _chains_in(self, sel: str) -> list[str]:
        """Chain identifiers the selection touches, sorted as ``get_chains`` is."""
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return []
        found: set[str] = set()
        for obj_id, _name, mask in self._resolve_selection_to_atom_masks(viewer, sel):
            state = getattr(viewer.objects.get(obj_id), "state", None)
            atoms = getattr(state, "atoms", None)
            if atoms is None or "chain" not in (atoms.dtype.names or ()):
                continue
            chains = np.asarray(atoms["chain"])[np.asarray(mask, dtype=bool)]
            found.update(str(c).strip() for c in chains.tolist() if str(c).strip())
        return sorted(found)

    # ------------------------------------------------------------------ #
    # The `util` colour helpers, as commands
    # ------------------------------------------------------------------ #
    # They exist as *commands*, not only as methods the presets call, for two
    # reasons. A user coming from another viewer types `util.cbc` and it must
    # answer. And the declared presets in `ui/data/presets.json` are command
    # lists: a preset that needs a helper no command exposes cannot be
    # written as data at all.

    @command("util.cbc", aliases=("cbc",))
    def util_cbc(self, selection: Selection = "all") -> None:
        """One colour per chain, from the shared cycle."""
        self._cbc(str(selection) or "all")

    @command("util.chainbow", aliases=("chainbow",))
    def util_chainbow(self, selection: Selection = "all") -> None:
        """A rainbow along each chain separately."""
        self._chainbow(str(selection) or "all")

    @command("util.cnc", aliases=("cnc",))
    def util_cnc(self, selection: Selection = "all") -> None:
        """Colour non-carbon atoms by element, leaving carbon."""
        self._color_by_element(str(selection) or "all")

    @command("util.cbag", aliases=("cbag",))
    def util_cbag(self, selection: Selection = "all") -> None:
        """Colour by element with green carbon."""
        self._color_by_element(str(selection) or "all", carbon="green")

    @command("util.cbac", aliases=("cbac",))
    def util_cbac(self, selection: Selection = "all") -> None:
        """Colour by element with cyan carbon."""
        self._color_by_element(str(selection) or "all", carbon="cyan")

    @command("util.cbay", aliases=("cbay",))
    def util_cbay(self, selection: Selection = "all") -> None:
        """Colour by element with yellow carbon."""
        self._color_by_element(str(selection) or "all", carbon="yellow")

    def _cbc(self, sel: str) -> None:
        """One colour per chain, walking chimol's shared cycle."""
        for index, chain in enumerate(self._chains_in(sel)):
            colour = CHAIN_COLOR_CYCLE[index % len(CHAIN_COLOR_CYCLE)]
            self._run_preset_command(f"color {colour}, chain {chain} and ({sel})")

    def _chainbow(self, sel: str) -> None:
        """A rainbow along each chain separately."""
        chains = self._chains_in(sel)
        if not chains:
            self._run_preset_command(f"spectrum count, rainbow, {sel}")
            return
        for chain in chains:
            self._run_preset_command(
                f"spectrum count, rainbow, chain {chain} and ({sel})"
            )

    @command("cnc")
    def cnc(self, sel: str = "all") -> None:
        """Colour non-carbon atoms by element.

        Carbon keeps whatever colour it has, so a cartoon stays the colour
        you gave it and only N/O/S pick up their element colours. The whole
        point is that it reaches a *selection* -- a colour **mode** belongs
        to an object and repaints the entire molecule.

        Parameters
        ----------
        sel : str, optional
            Atoms to colour. Defaults to everything.
        """
        self._color_by_element(sel or "all")

    @command("cba")
    def cba(self, carbon: str = "green", sel: str = "all") -> None:
        """Colour by element, with a chosen carbon.

        Parameters
        ----------
        carbon : str, optional
            Colour for carbon; every other element takes its element colour.
        sel : str, optional
            Atoms to colour.
        """
        self._color_by_element(sel or "all", carbon=str(carbon).strip() or "green")

    @command("cbh")
    def cbh(self, hydrogen: str = "white", sel: str = "all") -> None:
        """Colour hydrogens, leaving everything else.

        Only the hydrogens are touched, which is what makes it useful on a
        structure that is already coloured.

        Written as per-atom overrides rather than as ``color …, elem H and
        (…)`` for one reason worth keeping: **most crystal structures have
        no hydrogens at all**, and the delegated spelling then resolved to
        nothing and reported *"Selection did not resolve to an object"*.
        Colouring nothing, quietly, is right: there was nothing to colour.

        Parameters
        ----------
        hydrogen : str, optional
            Colour for the hydrogens.
        sel : str, optional
            Atoms to consider.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        colour = as_rgba(hydrogen)
        if colour is None:
            self._emit_error(tr("cbh: unknown color '{hydrogen}'").format(hydrogen=hydrogen))
            return
        for obj_id, _name, mask in self._resolve_selection_to_atom_masks(
            viewer, sel or "all"
        ):
            state = getattr(viewer.objects.get(obj_id), "state", None)
            atoms = getattr(state, "atoms", None)
            if atoms is None or "element" not in (atoms.dtype.names or ()):
                continue
            elements = np.char.upper(
                np.char.strip(np.asarray(atoms["element"]).astype(str))
            )
            chosen = np.nonzero(np.asarray(mask, dtype=bool) & (elements == "H"))[0]
            if not chosen.size:
                continue
            viewer.set_atom_color_override(
                chosen, np.tile(colour, (chosen.size, 1)), object_id=obj_id
            )

    def _color_by_element(self, sel: str, carbon: str | None = None) -> None:
        """Element colours for the non-carbon atoms of a selection; carbon
        takes ``carbon`` when one is given and is left alone otherwise.

        Written straight as per-atom overrides rather than through a
        by-element colour *mode*, because a mode belongs to a whole object
        and this has to reach a subset.
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        for obj_id, _name, mask in self._resolve_selection_to_atom_masks(viewer, sel):
            state = getattr(viewer.objects.get(obj_id), "state", None)
            atoms = getattr(state, "atoms", None)
            if atoms is None or "element" not in (atoms.dtype.names or ()):
                continue
            mask = np.asarray(mask, dtype=bool)
            elements = np.char.upper(
                np.char.strip(np.asarray(atoms["element"]).astype(str))
            )
            chosen = np.nonzero(mask & (elements != "C"))[0]
            if not chosen.size:
                continue
            colours = _build_element_color_array(elements[chosen], chosen.size)
            viewer.set_atom_color_override(chosen, colours, object_id=obj_id)
        if carbon:
            self._run_preset_command(f"color {carbon}, elem C and ({sel})")

    # ------------------------------------------------------------------ #
    # The presets
    #
    # Each is written from its name's contract; recipes share steps only
    # where the contracts genuinely overlap.
    # ------------------------------------------------------------------ #
    def _preset_classified(self, sel: str) -> None:
        """Representations from the atom classes, colours untouched."""
        self._preset_reset(sel)
        self._run_preset_command(f"show cartoon, polymer and ({sel})")
        self._run_preset_command(f"show sticks, organic and ({sel})")
        self._run_preset_command(f"show spheres, inorganic and ({sel})")

    def _preset_simple(self, sel: str) -> None:
        """Chains coloured, the polymer as cartoon, small chemistry as sticks."""
        self._preset_reset(sel)
        self._cbc(sel)
        self._run_preset_command(f"show cartoon, {sel}")
        self._run_preset_command(f"show sticks, ({HETERO}) and ({sel})")
        self._run_preset_command(f"show nonbonded, ({NON_MACROMOLECULE}) and ({sel})")
        self._run_preset_command(f"show lines, ({NON_MACROMOLECULE}) and ({sel})")
        # The small chemistry takes element colours so it reads against the
        # chain-coloured cartoon; the atoms are named directly because
        # chimol's representation visibility is per object, so "what the
        # sticks representation currently holds" is not answerable here.
        self._color_by_element(f"({NON_MACROMOLECULE}) and ({sel})")

    def _preset_simple_no_solv(self, sel: str) -> None:
        """``simple`` with the solvent out of the picture."""
        self._preset_simple(sel)
        self._run_preset_command(f"hide everything, ({NON_MACROMOLECULE}) and ({sel})")

    def _preset_ball_and_stick(self, sel: str) -> None:
        """Every atom a sphere, every bond a stick: all-atom and dense."""
        self._preset_reset(sel)
        self._set_global("stick_radius", 0.14)
        self._set_global("sphere_scale", 0.25)
        self._run_preset_command(f"show sticks, {sel}")
        self._run_preset_command(f"show spheres, {sel}")
        self._preset_note("white sticks (chimol has no per-bond stick_color)")

    def _preset_b_factor_putty(self, sel: str) -> None:
        """The polymer as a putty cartoon whose radius follows the b-factor."""
        self._preset_reset(sel)
        self._set_global("cartoon_flat_sheets", "off")
        self._run_preset_command(f"cartoon putty, {sel}")
        self._run_preset_command(f"show cartoon, {sel}")
        self._run_preset_command(f"spectrum b, rainbow, {sel}")

    def _preset_technical(self, sel: str) -> None:
        """The inspection picture: everything visible, ligands emphasised."""
        self._preset_reset(sel)
        self._chainbow(sel)
        self._cbc(f"({HETERO}) and ({sel})")
        self._color_by_element(sel)
        self._run_preset_command(f"show nonbonded, {sel}")
        self._run_preset_command(f"show lines, (({sel}) and not ({HETERO}))")
        self._run_preset_command(f"show sticks, ({HETERO}) and ({sel})")
        self._run_preset_command(f"show cartoon, {sel}")
        self._polar_contacts(sel, sel, name="polar_conts", dash_width=1.5)

    def _preset_ligands(self, sel: str) -> None:
        """Each ligand, its pocket residues, and the contacts between them."""
        self._preset_reset(sel)
        host = f"({MACROMOLECULE}) and ({sel})"
        lig = f"({HETERO}) and ({sel})"
        self._chainbow(host)
        self._cbc(lig)
        self._color_by_element(sel)
        self._run_preset_command(f"hide everything, {sel}")
        self._run_preset_command(f"show cartoon, {host}")
        self._run_preset_command(f"show lines, byres (({host}) within 5 of ({lig}))")
        self._run_preset_command(f"show sticks, {lig}")
        self._run_preset_command(f"show nonbonded, {lig}")
        # Water bridging the ligand to its host belongs in a contact
        # picture: within 4 A of the ligand, a water joins the search on
        # both sides. Skipped entirely when the selection holds no ligand
        # -- an empty contact object left behind is worse than none.
        near_solvent = f"({SOLVENT}) and ({sel}) and (({lig}) around 4)"
        self._polar_contacts(
            f"({host}) or ({near_solvent})",
            f"({lig}) or ({near_solvent})",
            name="polar_conts",
            require=lig,
        )

    def _preset_ligand_sites(self, sel: str) -> None:
        """``ligands`` with a surface drawn over the pocket."""
        self._preset_ligands(sel)
        lig = f"({HETERO}) and ({sel})"
        self._run_preset_command(
            f"show surface, (({sel}) and (byres (({sel}) within 6 of ({lig}))))"
        )
        self._set_global("two_sided_lighting", "on")
        self._set_global("transparency", 0.0)
        self._set_global("surface_quality", 0)

    def _preset_ligand_cartoon(self, sel: str) -> None:
        """``ligand_sites`` reading as a cartoon instead of a surface."""
        self._preset_ligand_sites(sel)
        self._run_preset_command(f"hide surface, {sel}")
        self._run_preset_command(f"show cartoon, {sel}")
        self._set_global("cartoon_side_chain_helper", "on")

    def _preset_pretty(self, sel: str, *, solvent: bool = False) -> None:
        """The presentation picture: rainbow cartoon, ligands emphasised."""
        self._preset_reset(sel)
        self._run_preset_command("dss")
        self._run_preset_command(f"cartoon auto, {sel}")
        self._run_preset_command(f"show cartoon, {sel}")
        chem = f"({NON_MACROMOLECULE})" if solvent else f"({HETERO})"
        self._run_preset_command(f"show sticks, {chem} and ({sel})")
        self._cbc(f"{chem} and ({sel})")
        self._color_by_element(f"{chem} and ({sel})")
        self._run_preset_command(
            f"spectrum count, rainbow, elem C and ({sel}) and not {chem}"
        )
        self._set_global("cartoon_flat_sheets", "on")
        self._set_global("cartoon_smooth_loops", "off")
        self._set_global("cartoon_side_chain_helper", "off")
        self._preset_note(
            "cartoon_highlight_color and cartoon_fancy_helices "
            "(not implemented by chimol's cartoon)"
        )

    def _preset_pretty_solv(self, sel: str) -> None:
        """``pretty`` keeping the solvent."""
        self._preset_pretty(sel, solvent=True)

    def _preset_publication(self, sel: str, *, solvent: bool = False) -> None:
        """``pretty`` smoothed for print: loops relaxed, sheets flat."""
        self._preset_pretty(sel, solvent=solvent)
        self._set_global("cartoon_smooth_loops", "on")
        self._set_global("cartoon_flat_sheets", "on")

    def _preset_pub_solv(self, sel: str) -> None:
        """``publication`` keeping the solvent."""
        self._preset_publication(sel, solvent=True)

    def _preset_interface(self, sel: str) -> None:
        """Chains coloured, the residues touching another chain as sticks."""
        self._preset_reset(sel)
        chains = self._chains_in(sel)
        self._cbc(sel)
        self._color_by_element(sel)
        self._run_preset_command(f"as cartoon, {sel}")
        if len(chains) < 2:
            self._preset_note("interface residues (the selection has one chain)")
            return
        # A residue is interface when it stands within contact distance of
        # any *other* chain; spelling it per-chain keeps a chain from being
        # called its own neighbour.
        around = " or ".join(
            f"(((chain {c}) around 4.5) and not (chain {c}))" for c in chains
        )
        interface = f"({sel}) and ({around})"
        self._run_preset_command(f"show sticks, byres ({interface})")
        self._run_preset_command(f"show nonbonded, {interface}")

    def _preset_default(self, sel: str) -> None:
        """The resting state: lines and nonbonded, carbons neutral."""
        self._preset_reset(sel)
        self._run_preset_command(f"show lines, {sel}")
        self._run_preset_command(f"show nonbonded, {sel}")
        self._color_by_element(sel, carbon="carbon")
