"""The per-object A / S / H / L / C menus, at the shape users already know.

The object panel is how most people drive a molecular viewer: every molecule
gets five buttons, and almost everything you do day to day is in them. The
tables below keep the **menu contract** users navigate by — the same entries,
order, separators and labels (including the ones with an odd space or
abbreviation, so they read identically) — as a matter of interoperability: a
label or a menu position is what a user's hands remember, and those are not
what this file is authored from. The entries are authored against chimol's own
command set; where the two disagree, the entry is greyed out with the reason.

Each entry carries the **chimol** command it runs. Where chimol has no
equivalent, ``command`` is ``None`` and the entry is rendered greyed out with a
note saying so. That is deliberate: dropping the entry would make the menu a
different shape from PyMOL's and hide the gap, while wiring it to something
approximate would lie about what happened. A disabled entry with a reason is the
honest middle, and it keeps the menu navigable by muscle memory.

``{sele}`` in a command is replaced by the object or selection the menu was
opened on. ``{text}`` marks a command that first asks for a value.

This table is engine data, not host code: the panel the renderer draws inside
the viewport reads it on every host.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from chimol.i18n import mark


@dataclass(frozen=True)
class MenuEntry:
    """One row of an object menu.

    Attributes
    ----------
    label : str
        PyMOL's own label, verbatim, including leading spaces used for
        indentation in its sub-groupings.
    command : str or None
        Chimol command template, with ``{sele}`` for the target and ``{text}``
        for a prompted value. ``None`` means chimol has no equivalent; the entry
        is shown disabled.
    note : str
        Shown as the tooltip. For an unsupported entry this says what is missing;
        for a supported one that differs from PyMOL, what the difference is.
    prompt : tuple of str
        ``(title, question)`` when the command needs a value first.
    children : tuple of MenuEntry
        Submenu entries.
    color : str or None
        ``#rrggbb`` for entries PyMOL tints. It marks the destructive ones with
        an RGB (9, 3, 3) escape on its 0-9 scale, and that warning is worth
        keeping.
    """

    label: str
    command: str | None = None
    note: str = ""
    prompt: tuple[str, str] | None = None
    #: ``(mode, title, filter)`` with mode ``"save"`` or ``"open"``: the value
    #: is asked for with the host's *file dialog* instead of a text box, so a
    #: saved file lands where the user chose rather than wherever the process
    #: happens to be running. Takes precedence over ``prompt``.
    file_prompt: tuple[str, str, str] | None = None
    children: tuple["MenuEntry", ...] = field(default_factory=tuple)
    color: str | None = None

    @property
    def is_separator(self) -> bool:
        """Whether this row is a gap between groups rather than an entry."""
        return self.label == ""

    @property
    def is_submenu(self) -> bool:
        """Whether this row opens a submenu."""
        return bool(self.children)


SEP = MenuEntry("")


def _pymol_color(escape: str) -> str:
    """Convert a PyMOL colour escape such as ``933`` into ``#rrggbb``."""
    return "#" + "".join(f"{round(int(d) / 9 * 255):02x}" for d in escape)


#: PyMOL's `del_col`/`rem_col`, the tint it puts on destructive entries.
DESTRUCTIVE = _pymol_color("933")

_NO_LABELS = mark("Chimol has no label representation yet.")
_NO_SURFACE_TYPE = (
    mark("Chimol draws one solid surface: it has no surface_type (dot/mesh) and no "
    "per-object transparency, so these variants would all look the same.")
)
_NO_EDIT = mark("Chimol has no structure editing yet.")
_NO_MATRIX = mark("Chimol has no per-object matrix dragging yet.")


# --------------------------------------------------------------------------- #
# A — Action  (pymol.menu.mol_action)
# --------------------------------------------------------------------------- #
ACTION_MENU: tuple[MenuEntry, ...] = (
    MenuEntry(mark("zoom"), "zoom {sele}"),
    MenuEntry(mark("orient"), "orient {sele}"),
    MenuEntry(mark("center"), "center {sele}"),
    MenuEntry(mark("origin"), "origin {sele}",
              mark("Rotate about this selection's centre. Nothing appears to happen "
              "until you rotate: the pivot moves, the picture is preserved.")),
    SEP,
    MenuEntry(mark("drag matrix"), None, _NO_MATRIX),
    MenuEntry(mark("reset matrix"), None, _NO_MATRIX),
    SEP,
    MenuEntry(mark("drag coordinates"), None, _NO_MATRIX),
    MenuEntry(mark("clean"), None, _NO_EDIT),
    SEP,
    # The preset menu. The names are the shared vocabulary of molecular
    # viewing; each entry runs its own recipe in `plugins/presets/commands.py`,
    # which reports whatever step chimol cannot do.
    MenuEntry(mark("preset"), None, "", children=(
        MenuEntry(mark("classified"), "preset classified, {sele}"),
        SEP,
        MenuEntry(mark("simple"), "preset simple, {sele}"),
        MenuEntry(mark("simple (no solvent)"), "preset simple_no_solv, {sele}"),
        MenuEntry(mark("ball and stick"), "preset ball_and_stick, {sele}"),
        MenuEntry(mark("b factor putty"), "preset b_factor_putty, {sele}"),
        MenuEntry(mark("technical"), "preset technical, {sele}"),
        MenuEntry(mark("ligands"), "preset ligands, {sele}"),
        # PyMOL's "ligand sites" is itself a submenu (`menu.preset_ligand_sites`)
        # of six surface variants. The three that differ only by `surface_type`
        # / `surface_quality` / transparency are the ones chimol cannot tell
        # apart yet, so they are shown disabled with the reason rather than
        # dropped -- the menu keeps PyMOL's shape and the gap stays visible.
        MenuEntry(mark("ligand sites"), None, "", children=(
            MenuEntry(mark("cartoon"), "preset ligand_cartoon, {sele}"),
            SEP,
            MenuEntry(mark("solid surface"), "preset ligand_sites, {sele}"),
            MenuEntry(mark("solid (better)"), None, _NO_SURFACE_TYPE),
            SEP,
            MenuEntry(mark("transparent surface"), None, _NO_SURFACE_TYPE),
            MenuEntry(mark("transparent (better)"), None, _NO_SURFACE_TYPE),
            SEP,
            MenuEntry(mark("dot surface"), None, _NO_SURFACE_TYPE),
            MenuEntry(mark("mesh surface"), None, _NO_SURFACE_TYPE),
        )),
        MenuEntry(mark("pretty"), "preset pretty, {sele}"),
        MenuEntry(mark("pretty (with solvent)"), "preset pretty_solv, {sele}"),
        MenuEntry(mark("publication"), "preset publication, {sele}"),
        MenuEntry(mark("publication (with solvent)"), "preset pub_solv, {sele}"),
        SEP,
        MenuEntry(mark("protein interface"), "preset interface, {sele}"),
        SEP,
        MenuEntry(mark("default"), "preset default, {sele}"),
    )),
    # PyMOL's `find` submenu, from menu.py::find/polar, halogen_bond and
    # salt_bridge. The polar-contact arm is one detector; halogen bonds, salt
    # bridges and pi interactions are three more (`distance` modes 5-10), and
    # each keeps the command PyMOL's own menu sends.
    MenuEntry(mark("find"), None, "", children=(
        MenuEntry(mark("polar contacts"), None, "", children=(
            MenuEntry(mark("within selection"),
                      "distance {sele}_polar_conts, {sele}, {sele}, "
                      "mode=2, label=0"),
            MenuEntry(mark("involving side chains"),
                      "distance {sele}_polar_conts, ({sele}), "
                      "({sele}) and sidechain, mode=2, label=0"),
            MenuEntry(mark("involving solvent"),
                      "distance {sele}_polar_conts, ({sele}) and solvent, "
                      "({sele}) and not solvent, mode=2, label=0"),
            MenuEntry(mark("excluding solvent"),
                      "distance {sele}_polar_conts, ({sele}) and not solvent, "
                      "({sele}) and not solvent, mode=2, label=0"),
            MenuEntry(mark("excluding main chain"),
                      "distance {sele}_polar_conts, ({sele}) and not backbone, "
                      "({sele}) and not backbone, mode=2, label=0"),
            MenuEntry(mark("excluding intra-main chain"),
                      "distance {sele}_polar_conts, ({sele}), "
                      "({sele}) and not backbone, mode=2, label=0"),
            MenuEntry(mark("just intra-side chain"),
                      "distance {sele}_polar_conts, ({sele}) and sidechain, "
                      "({sele}) and sidechain, mode=2, label=0"),
            MenuEntry(mark("just intra-main chain"),
                      "distance {sele}_polar_conts, ({sele}) and backbone, "
                      "({sele}) and backbone, mode=2, label=0"),
            SEP,
            MenuEntry(mark("to any atoms"),
                      "distance {sele}_polar_conts, ({sele}), not ({sele}), "
                      "mode=2, label=0"),
            MenuEntry(mark("to any excluding solvent"),
                      "distance {sele}_polar_conts, ({sele}) and not solvent, "
                      "(not ({sele})) and not solvent, mode=2, label=0"),
        )),
        MenuEntry(mark("any contacts"), None, "", children=(
            # PyMOL offers the same three radii, each running
            # `util.interchain_distances` -- every pair of chains in turn,
            # collected under one name. The whole selection at once would bury
            # the interface under every contact inside each chain.
            *(
                MenuEntry(
                    f"between chains within {radius:.1f}A",
                    "interchain_distances {sele}_interchain_any, {sele}, "
                    f"{radius:.1f}",
                )
                for radius in (3.0, 3.5, 4.0)
            ),
            MenuEntry(mark("between chains (polar)"),
                      "interchain_distances {sele}_interchain_polar, {sele}, "
                      "-1, 2"),
            MenuEntry(mark("within selection, 4.0A"),
                      "distance {sele}_contacts, {sele}, {sele}, 4.0, "
                      "mode=3, label=0"),
        )),
        MenuEntry(mark("halogen-bond interactions"),
                  "distance {sele}_halogen_bond, {sele}, {sele}, "
                  "mode=9, label=0",
                  mark("A halogen donating through its sigma hole (D-X...A, nearly "
                  "straight) or accepting side-on (D-H...X-B, 90-170 degrees). "
                  "PyMOL's halogen_bond_* criteria.")),
        MenuEntry(mark("salt-bridge interactions"),
                  "distance {sele}_salt_bridge, {sele}, {sele}, "
                  "mode=10, label=0",
                  mark("Oppositely charged heavy atoms within 5 A. The charges come "
                  "from residue nomenclature -- ARG NH1, LYS NZ, ASP OD2, GLU "
                  "OE2, a nucleotide's OP2 -- so a plain HIS is neutral.")),
        MenuEntry(mark("pi interactions"), None, "", children=(
            MenuEntry(mark("all"),
                      "pi_interactions {sele}_pi_interactions, {sele}",
                      mark("Ring stacking and cation-ring contacts together.")),
            MenuEntry(mark("pi-pi"),
                      "distance {sele}_pi_pi, {sele}, {sele}, mode=6, label=0",
                      mark("Rings stacked face-to-face (within 4.4 A, normals "
                      "within 30 degrees) or edge-to-face (within 5.5 A, "
                      "normals over 60 degrees apart).")),
            MenuEntry(mark("pi-cation"),
                      "distance {sele}_pi_cation, {sele}, {sele}, "
                      "mode=7, label=0",
                      mark("A positive charge over a ring's face: within 6.6 A of "
                      "the centre and 30 degrees of the ring's axis.")),
        )),
        # Below PyMOL's own entries, never among them: the target's rule is
        # that extensions are additive, so a PyMOL user finds their menu where
        # they left it. PyMOL groups nothing -- it returns a bundle of dashes
        # and leaves the networks to the eye.
        SEP,
        MenuEntry(mark("hbond networks"), "hbond_network {sele}, bridge, 2",
                  mark("Groups the polar contacts into networks -- the connected "
                  "components of the contact graph -- and draws each in its "
                  "own colour. Water bridges two halves of a network.")),
        MenuEntry(mark("hbond networks (no water)"),
                  "hbond_network {sele}, exclude, 2",
                  mark("The same, with every water-mediated contact dropped: the "
                  "protein's own network.")),
        MenuEntry(mark("water wires"), "hbond_network {sele}, only, 2",
                  mark("Water-to-water chains only.")),
        SEP,
        MenuEntry(mark("clashes"), "clashes {sele}",
                  mark("PyMOL's bump check: every van der Waals overlap involving "
                  "this selection, green where the contact is comfortable and "
                  "red where the two atoms are inside each other.")),
    )),
    MenuEntry(mark("align"), None, "", children=(
        MenuEntry(mark("align to ..."), "align {sele}, {text}",
                  prompt=(mark("Align"), mark("Align onto which object?"))),
        MenuEntry(mark("super to ..."), "super {sele}, {text}",
                  prompt=(mark("Super"), mark("Superpose onto which object?"))),
    )),
    # PyMOL's `mol_generate`. Its "selection" and "vacuum electrostatics" arms
    # are absent -- the first duplicates chimol's own selection commands, the
    # second needs a Poisson-Boltzmann solver chimol does not ship. Symmetry
    # mates are the arm that matters and `symexp` has been there for a while;
    # this entry claimed otherwise until 2026-08-07.
    MenuEntry(mark("generate"), None, "", children=(
        MenuEntry(mark("symmetry mates"), None, "", children=tuple(
            MenuEntry(
                f"within {radius:g} A",
                "symexp {sele}_, {sele}, " + f"{radius:g}, 1",
                mark("One object per mate, named for the operator and the lattice "
                "translation that made it."),
            )
            for radius in (4, 5, 6, 8, 12, 20, 50)
        )),
        MenuEntry(mark("vacuum electrostatics"), None,
                  mark("Chimol has no Poisson-Boltzmann solver.")),
    )),
    SEP,
    MenuEntry(mark("assign sec. struc."), "dss"),
    SEP,
    MenuEntry(mark("rename object"), "set_name {sele}, {text}",
              prompt=(mark("Rename object"), mark("New name:"))),
    MenuEntry(mark("copy to object"), "copy {text}, {sele}",
              prompt=(mark("Copy to object"), mark("Name of the copy:"))),
    # PyMOL's `move_to_group` builds this submenu at open time so it can list
    # every existing group. This table is static, so the prompt does that job:
    # typing a group that already exists moves the object into it, which is what
    # picking it from PyMOL's list does. The note says so rather than leaving the
    # difference to be discovered.
    MenuEntry(mark("group"), None, "", children=(
        MenuEntry(mark("move to group..."), "group {text}, {sele}",
                  mark("Type an existing group to join it, or a new name to start "
                  "one. PyMOL lists the existing groups here; chimol asks."),
                  prompt=(mark("Move to group"), mark("Group name:"))),
        MenuEntry(mark("ungroup"), "ungroup {sele}"),
    )),
    MenuEntry(mark("delete object"), "delete {sele}", color=DESTRUCTIVE),
    SEP,
    MenuEntry(mark("hydrogens"), None, "", children=(
        MenuEntry(mark("add"), "h_add {sele}",
                  mark("Place the hydrogens the residue templates say are missing. "
                  "Worth doing before looking for ring stacking in a ligand: "
                  "flatness is measured from the bond angles, and a ring carbon "
                  "needs three neighbours before there is an angle to measure.")),
        MenuEntry(mark("add polar"), "h_add ({sele}) and (donors or acceptors)",
                  mark("Only where a hydrogen bond could form, which is PyMOL's "
                  "`h_add sele & (don.|acc.)`.")),
        MenuEntry(mark("remove"), "remove elem H and {sele}", color=DESTRUCTIVE),
    )),
    MenuEntry(mark("remove waters"), "remove solvent and {sele}",
              color=DESTRUCTIVE),
    SEP,
    MenuEntry(mark("state"), None, mark("Chimol frames are driven by the timeline panel.")),
    MenuEntry(mark("masking"), None, mark("Chimol has no atom masking yet.")),
    MenuEntry(mark("sequence"), None, "", children=(
        MenuEntry(mark("show"), "set seq_view, on"),
        MenuEntry(mark("hide"), "set seq_view, off"),
    )),
    MenuEntry(mark("movement"), None, mark("Chimol has no per-object motion yet.")),
    MenuEntry(mark("compute"), None, "", children=(
        MenuEntry(mark("count atoms"), "count_atoms {sele}"),
    )),
)


# --------------------------------------------------------------------------- #
# S / H — Show and Hide  (pymol.menu.mol_show / mol_hide, via rep_action)
# --------------------------------------------------------------------------- #
# PyMOL's wire/licorice pairs are one representation with a fine-grained
# sub-entry; chimol has a single representation each, so both rows drive it.
_LINES_NOTE = mark("Chimol's lines are the backbone trace, not per-bond wireframe.")
_NB_NOTE = mark("Mapped to the non-polymer atoms, which is what PyMOL's nonbonded "\
           "glyphs mark.")
_NO_FLAG = mark("Chimol has no per-atom flags yet.")
_NO_VALENCE = mark("Chimol does not draw bond valences.")

#: PyMOL's disulfide expression, verbatim from menu.py. The `bound_to` is the
#: whole of it: without it this shows every cysteine, bridged or not.
_DISULFIDE_SHOW = (
    "show REP, (byres ((({sele}) and resn CYS+CYX and name SG) and "
    "bound_to (({sele}) and resn CYS+CYX and name SG))) and name CA+CB+SG"
)


def _rep_action(action: str) -> tuple[MenuEntry, ...]:
    """PyMOL's ``rep_action`` table, shared by the Show and Hide menus."""
    return (
        MenuEntry(mark("wire"), f"{action} lines, {{sele}}", _LINES_NOTE),
        MenuEntry(mark("  lines"), f"{action} lines, {{sele}}", _LINES_NOTE),
        MenuEntry(mark("  nonbonded"), f"{action} spheres, hetatm and {{sele}}", _NB_NOTE),
        SEP,
        MenuEntry(mark("licorice"), f"{action} sticks, {{sele}}"),
        MenuEntry(mark("  sticks"), f"{action} sticks, {{sele}}"),
        MenuEntry(mark("  nb_spheres"), f"{action} spheres, hetatm and {{sele}}", _NB_NOTE),
        SEP,
        MenuEntry(mark("ribbon"), f"{action} cartoon, {{sele}}",
                  mark("Chimol draws one cartoon; set cartoon_tube_radius for a "
                  "ribbon-like tube.")),
        MenuEntry(mark("cartoon"), f"{action} cartoon, {{sele}}"),
        SEP,
        MenuEntry(mark("label"), f"{action} labels, {{sele}}"),
        # Not a representation of the atoms, so not part of show/hide -- the
        # `cell` command takes on/off. An object with no CRYST1 record has no
        # cell and says so, which is more use than an empty `show cell`.
        MenuEntry(mark("cell"), "cell {sele}, " + ("on" if action == "show" else "off"),
                  mark("The crystallographic unit cell as a wireframe box, in the "
                  "object's own frame. Needs a CRYST1 record.")),
        SEP,
        MenuEntry(mark("dots"), f"{action} dots, {{sele}}"),
        MenuEntry(mark("spheres"), f"{action} spheres, {{sele}}"),
        SEP,
        MenuEntry(mark("mesh"), f"{action} metaball, {{sele}}",
                  mark("Chimol's mesh is the metaball surface.")),
        MenuEntry(mark("surface"), f"{action} surface, {{sele}}"),
        MenuEntry(mark("flag ignore"), None, _NO_FLAG),
    )


def _chimol_extra_reps(action: str) -> tuple[MenuEntry, ...]:
    """Representations ChiMOL has that PyMOL's menus do not name.

    They were reachable only from the toolbar, so a menu-driven session could not
    get at them at all -- which is the whole reason the menus exist. ``metaball``
    is the clearest case: PyMOL has no equivalent, so a PyMOL user has no reason
    to go looking for it.

    Appended **after** PyMOL's entries, never among them: the target's rule is
    that extensions are additive, so the familiar part of the menu stays exactly
    where a PyMOL user expects it.
    """
    return (
        SEP,
        MenuEntry(mark("trace"), f"{action} trace, {{sele}}",
                  mark("The CA trace on its own -- PyMOL's ribbon_trace.")),
        MenuEntry(mark("nonbonded"), f"{action} nonbonded, {{sele}}",
                  mark("Crosses on atoms that draw no bond: waters and free ions.")),
        MenuEntry(mark("metaball"), f"{action} metaball, {{sele}}",
                  mark("A blended isosurface over the atoms.")),
    )


def _as_action() -> tuple[MenuEntry, ...]:
    """The ``as`` submenu: every representation ChiMOL can show, PyMOL-named.

    PyMOL's ``as rep`` switches the object to a single representation, and its
    mouse-free equivalent is the toolbar buttons ChiMOL is removing. The submenu
    that replaced them must therefore offer everything the buttons did -- which
    is the whole point of the request "show as opengl menu misses
    representations; include all". Each entry routes through the ``as`` command,
    which now understands every representation ``show``/``hide`` do, so the
    submenu and the command cannot drift apart.

    Every entry carries ``, {sele}`` like the Show/Hide entries do: ``as`` is
    "show this, hide the rest", and the rest is *the selection*. Without a
    target the entry ran ``as sticks`` with no selection at all, which switched
    the whole molecule; from the ``sele`` row it must switch only the
    selection.
    """
    return (
        MenuEntry(mark("cartoon"), "as cartoon, {sele}"),
        MenuEntry(mark("ribbon"), "as cartoon, {sele}",
                  mark("Chimol draws one cartoon; set cartoon_tube_radius for a "
                  "ribbon-like tube.")),
        MenuEntry(mark("trace"), "as trace, {sele}",
                  mark("The CA trace on its own -- PyMOL's ribbon_trace.")),
        MenuEntry(mark("lines"), "as lines, {sele}", _LINES_NOTE),
        MenuEntry(mark("wire"), "as lines, {sele}", _LINES_NOTE),
        MenuEntry(mark("nonbonded"), "as nonbonded, {sele}", _NB_NOTE),
        SEP,
        MenuEntry(mark("sticks"), "as sticks, {sele}"),
        MenuEntry(mark("licorice"), "as sticks, {sele}"),
        MenuEntry(mark("atoms"), "as atoms, {sele}"),
        MenuEntry(mark("spheres"), "as atoms, {sele}"),
        SEP,
        MenuEntry(mark("dots"), "as dots, {sele}"),
        MenuEntry(mark("surface"), "as surface, {sele}"),
        MenuEntry(mark("metaball"), "as metaball, {sele}",
                  mark("A blended isosurface over the atoms.")),
        MenuEntry(mark("labels"), "as labels, {sele}"),
    )


SHOW_MENU: tuple[MenuEntry, ...] = (
    MenuEntry(mark("as"), None, mark("Switch to a single representation."), children=_as_action()),
    SEP,
    *_rep_action("show"),
    SEP,
    MenuEntry(mark("organic"), "show spheres, organic and {sele}"),
    MenuEntry(mark("main chain"), "show sticks, name N+CA+C+O and {sele}"),
    MenuEntry(mark("side chain"), "show sticks, not name N+CA+C+O and {sele}"),
    # PyMOL's own expression, from menu.py: the SG atoms that are bonded to
    # another SG, widened to their residues and then narrowed to the three
    # atoms that draw the bridge. `bound_to` is what makes it a *disulfide*
    # rather than every cysteine in the structure.
    MenuEntry(mark("disulfides"), None, "", children=(
        MenuEntry(mark("lines"), _DISULFIDE_SHOW.replace("REP", "lines")),
        MenuEntry(mark("sticks"), _DISULFIDE_SHOW.replace("REP", "sticks")),
        MenuEntry(mark("spheres"), _DISULFIDE_SHOW.replace("REP", "spheres")),
    )),
    SEP,
    MenuEntry(mark("valence"), None, _NO_VALENCE),
) + _chimol_extra_reps("show")


HIDE_MENU: tuple[MenuEntry, ...] = (
    MenuEntry(mark("everything"), "hide everything, {sele}"),
    SEP,
    *_rep_action("hide"),
    SEP,
    MenuEntry(mark("main chain"), "hide sticks, name N+CA+C+O and {sele}"),
    MenuEntry(mark("side chain"), "hide sticks, not name N+CA+C+O and {sele}"),
    MenuEntry(mark("waters"), "hide everything, solvent and {sele}"),
    SEP,
    MenuEntry(mark("hydrogens"), "hide everything, elem H and {sele}"),
    SEP,
    MenuEntry(mark("unselected"), "hide everything, not {sele}"),
    SEP,
    MenuEntry(mark("valence"), None, _NO_VALENCE),
) + _chimol_extra_reps("hide")


# --------------------------------------------------------------------------- #
# L — Label  (pymol.menu.mol_labels)
# --------------------------------------------------------------------------- #
# Kept in full and entirely disabled: chimol has no label representation, and a
# menu that silently loses fifteen entries is harder to trust than one that says
# what it cannot do.
LABEL_MENU: tuple[MenuEntry, ...] = (
    MenuEntry(mark("clear"), 'label {sele}, ""'),
    SEP,
    MenuEntry(mark("residues"), 'label {sele}, "%s-%s" % (resn, resi)'),
    MenuEntry(mark("residues (oneletter)"), "label {sele}, oneletter + resi"),
    MenuEntry(mark("chains"), "label {sele}, chain"),
    MenuEntry(mark("segments"), "label {sele}, segi",
              mark("Chimol does not read segment identifiers from PDB files, so this "
              "labels with an empty string on most structures.")),
    SEP,
    MenuEntry(mark("atom name"), "label {sele}, name"),
    MenuEntry(mark("element symbol"), "label {sele}, elem"),
    MenuEntry(mark("residue name"), "label {sele}, resn"),
    MenuEntry(mark("one letter code"), "label {sele}, oneletter"),
    MenuEntry(mark("residue identifier"), "label {sele}, resi"),
    MenuEntry(mark("chain identifier"), "label {sele}, chain"),
    MenuEntry(mark("segment identifier"), "label {sele}, segi"),
    SEP,
    MenuEntry(mark("b-factor"), "label {sele}, '%1.2f' % b"),
    MenuEntry(mark("occupancy"), "label {sele}, '%1.2f' % q"),
    MenuEntry(mark("vdw radius"), "label {sele}, '%1.2f' % vdw"),
    SEP,
    MenuEntry(mark("other properties"), None,
              mark("Chimol carries no user-defined atom properties.")),
    SEP,
    MenuEntry(mark("atom identifiers"), None, "", children=(
        MenuEntry(mark("index"), "label {sele}, index"),
        MenuEntry(mark("name + index"), 'label {sele}, "%s/%s" % (name, index)'),
    )),
)


# --------------------------------------------------------------------------- #
# C — Color  (pymol.menu.mol_color)
# --------------------------------------------------------------------------- #
#: PyMOL's carbon colours for **C > by element**, in its own order and grouped
#: into the sets its submenu uses (`by_elem`, `by_elem2` .. `by_elem5` in
#: ``modules/pymol/menu.py``). Every entry is "colour by atom, with *this*
#: carbon" -- `util.cba` -- which is why the carbon name is the label.
_CARBON_SETS: tuple[tuple[str, ...], ...] = (
    ("tv_green", "cyan", "lightmagenta", "yellow",
     "salmon", "grey90", "slate", "orange"),
    ("lime", "deepteal", "hotpink", "yelloworange",
     "violetpurple", "grey70", "marine", "olive"),
    ("smudge", "teal", "dirtyviolet", "wheat",
     "deepsalmon", "lightpink", "aquamarine", "paleyellow"),
    ("limegreen", "skyblue", "warmpink", "limon",
     "violet", "bluewhite", "greencyan", "sand"),
    ("forest", "lightteal", "darksalmon", "splitpea",
     "raspberry", "grey50", "deepblue", "brown"),
)

#: And its hydrogen colours -- PyMOL's "set 6/H", `util.cbh`.
_HYDROGEN_SET: tuple[str, ...] = (
    "tv_red", "lightmagenta", "tv_blue", "orange",
    "olive", "teal", "chocolate", "black",
)


def _by_element_menu() -> tuple[MenuEntry, ...]:
    """PyMOL's **C > by element** submenu: CNOS, then the carbon sets.

    Not one entry. PyMOL offers forty-nine, and the difference is the point:
    the first is ``util.cnc`` -- colour N/O/S by element and **leave carbon
    alone**, which is what keeps a cartoon the colour you gave it -- and the
    rest are ``util.cba`` with a carbon of your choosing.

    chimol had a single leaf wired to ``color byelement``, which is a colour
    *mode*: a property of an object, so it repainted the whole molecule and
    ignored the selection entirely.
    """
    first, *rest = _CARBON_SETS
    entries: list[MenuEntry] = [
        MenuEntry(mark("H N O S (keep carbon)"), "cnc {sele}",
                  mark("Colour non-carbon atoms by element; carbon keeps the "
                  "colour it has. PyMOL's util.cnc.")),
        SEP,
    ]
    entries.extend(
        MenuEntry(f"C {name}", f"cba {name}, {{sele}}") for name in first
    )
    for index, carbons in enumerate(rest, start=2):
        entries.append(MenuEntry(f"set {index}", None, "", children=tuple(
            MenuEntry(f"C {name}", f"cba {name}, {{sele}}") for name in carbons
        )))
    entries.append(MenuEntry(mark("set 6/H"), None, "", children=tuple(
        MenuEntry(f"H {name}", f"cbh {name}, {{sele}}") for name in _HYDROGEN_SET
    )))
    return tuple(entries)


def _color_shades(name: str, colors: tuple[str, ...]) -> MenuEntry:
    """One of PyMOL's colour-family submenus."""
    return MenuEntry(name, None, "", children=tuple(
        MenuEntry(c, f"color {c}, {{sele}}") for c in colors
    ))


COLOR_MENU: tuple[MenuEntry, ...] = (
    MenuEntry(mark("by element"), None, "", children=_by_element_menu()),
    MenuEntry(mark("by chain"), None, "", children=(
        MenuEntry(mark("by chain"), "color bychain, {sele}"),
    )),
    # PyMOL's label carries trailing spaces; kept for an exact match.
    MenuEntry(mark("by ss  "), None, "", children=(
        MenuEntry(mark("by secondary structure"), "color by_ss, {sele}"),
    )),
    MenuEntry(mark("by rep"), None, mark("Chimol colours per object and selection, "
                              "not per representation.")),
    MenuEntry(mark("spectrum"), None, "", children=(
        MenuEntry(mark("by sequence"), "color by_sequence, {sele}"),
        MenuEntry(mark("spectrum"), "spectrum"),
    )),
    SEP,
    MenuEntry(mark("auto"), None, mark("Chimol has no automatic per-object colour cycle.")),
    SEP,
    _color_shades(mark("reds"), ("red", "firebrick", "salmon", "darksalmon")),
    _color_shades(mark("greens"), ("green", "forest", "limon", "palegreen")),
    _color_shades(mark("blues"), ("blue", "skyblue", "marine", "slate")),
    _color_shades(mark("yellows"), ("yellow", "paleyellow", "wheat", "sand")),
    _color_shades(mark("magentas"), ("magenta", "hotpink", "violet", "purple")),
    _color_shades(mark("cyans"), ("cyan", "palecyan", "aquamarine", "teal")),
    _color_shades(mark("oranges"), ("orange", "brightorange", "olive", "deepolive")),
    # PyMOL's own tints, from its `menu.py`. An earlier list here invented
    # `yellowtint`, which is not a PyMOL colour and so could never be applied.
    _color_shades(mark("tints"), ("wheat", "palegreen", "lightblue", "paleyellow",
                            "lightpink", "palecyan", "lightorange", "bluewhite")),
    _color_shades(mark("grays"), ("white", "gray90", "gray70", "gray50", "gray30",
                            "black")),
)


#: The five buttons, in PyMOL's order, with their menus.
OBJECT_MENUS: tuple[tuple[str, str, tuple[MenuEntry, ...]], ...] = (
    ("A", mark("Action"), ACTION_MENU),
    ("S", mark("Show"), SHOW_MENU),
    ("H", mark("Hide"), HIDE_MENU),
    ("L", mark("Label"), LABEL_MENU),
    ("C", mark("Color"), COLOR_MENU),
)


__all__ = [
    "GROUP_AWARE",
    "quote_selection_name",
    "targets_for",
    "MenuEntry",
    "SEP",
    "ACTION_MENU",
    "SHOW_MENU",
    "HIDE_MENU",
    "LABEL_MENU",
    "COLOR_MENU",
    "OBJECT_MENUS",
    "DESTRUCTIVE",
]

#: Commands that take a group name themselves, so must not be expanded into one
#: call per member. ``group kinases, toggle`` run per member would toggle
#: nothing and complain about objects that are not groups.
GROUP_AWARE = ("group", "ungroup", "order", "delete", "del")


def targets_for(viewer, line: str, name: str) -> list[str]:
    """Names to substitute for ``{sele}`` -- a group becomes its members.

    PyMOL: "Group objects can typically be used as arguments to commands. In
    such cases, the command should be applied to all members of the group."
    The selection resolver answers for one object at a time, so the expansion
    happens where the target is known instead: a group's row runs the entry
    once per member.

    Without it a menu entry on a group silently applies to the group name,
    which resolves to nothing.

    Parameters
    ----------
    viewer : object or None
        Asked for ``group_members`` and ``list_objects``. Anything missing
        means "not a group", which is the safe answer: the name is used as-is.
    line : str
        The command template, for the verb. Only the first word matters.
    name : str
        The object, group or selection the menu was opened on.

    Returns
    -------
    list of str
        One or more names. Never empty -- an empty group is still its own
        target, or the entry would do nothing at all.
    """
    verb = line.split(None, 1)[0].strip().lower() if line.strip() else ""
    if verb in GROUP_AWARE:
        return [name]
    members = getattr(viewer, "group_members", None)
    if not callable(members):
        return [name]
    try:
        ids = members(name)
    except Exception:
        return [name]
    if not ids:
        return [name]
    try:
        by_id = {
            str(o.get("id")): str(o.get("name", "")) for o in viewer.list_objects()
        }
    except Exception:
        return [name]
    return [by_id.get(oid) or oid for oid in ids]


def quote_selection_name(name: str) -> str:
    """Quote an object name unless it lexes as a bare identifier.

    Object names are not chosen by the selection grammar. An EMDB map arrives
    called `EMD-3061`, and a hyphen there is the range operator `resi 1-40`
    needs -- so the name split into three tokens and **every** menu command on
    that object was a parse error. Quoting is unambiguous and the parser takes
    it verbatim; a name that needs no quotes gets none, so the commands the
    prompt echoes stay readable.
    """
    text = str(name)
    if text and _BARE_NAME.fullmatch(text):
        return text
    return '"' + text.replace('"', '') + '"'


#: What may be written without quotes: the shape the tokenizer's IDENT accepts.
_BARE_NAME = __import__("re").compile(r"[A-Za-z_%*][A-Za-z0-9_*?]*|\d[A-Za-z0-9_]*[A-Za-z_][A-Za-z0-9_]*")
