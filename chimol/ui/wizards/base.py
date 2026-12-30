"""What a wizard is, and the registry ``wizard <name>`` looks in.

PyMOL's wizards are the simplest GUI it has: a block of rows in the internal
GUI column -- a banner, some pop-ups, a couple of buttons -- plus a prompt in
the top-left of the viewport saying what it is waiting for. No dialog, no
window, nothing to arrange; ``Wizard.get_panel()`` returns
``[[1, 'Mutagenesis', ''], [3, 'Mutate to LYS', 'mode'], [2, 'Apply', '...']]``
and the viewport draws it.

That shape is what :class:`~chimol.ui.gui.WizardRow` models -- the row, with
the three positional codes spelled out as names -- along with the registry a
wizard is looked up in and the residue vocabulary two of them share. **And
nothing else.** It used to carry the state class of every wizard there is,
and the tables each of those read: mutagenesis (which is a plugin now),
measurement, and labelling -- whose runner had already left to be a plugin
while its state stayed behind here. A module that grows a class per feature is
a module every feature has to be changed in.

A wizard's state and its runner live together, with the feature:

* ``chimol.plugins.mutagenesis`` -- pick a residue, choose what it becomes,
  step the rotamers, apply;
* ``chimol.plugins.labelling`` -- put a dye where a cysteine would go;
* ``chimol.ui.wizards.measurement`` -- the one that stays core, because
  measuring is not a feature you would remove.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing import Callable, Optional

from chimol.i18n import mark, tr

from ..menus.objects import MenuEntry
from ..gui import WizardRow

__all__ = [
    "WIZARDS",
    "Wizard",
    "WizardRegistry",
    "RESIDUE_CHOICES",
]



#: The residues offered, in the order PyMOL's own menu lists them: by class,
#: not alphabetically, because that is how anyone thinks about a substitution.
#:
#: The one piece of vocabulary that stays here, because two wizards ask it --
#: mutagenesis, to choose what a residue becomes, and labelling, to put a
#: cysteine where a dye will go. Each wizard's *state*, and each table only one
#: of them reads, moved out to the feature it belongs to: this module is the
#: machinery (`Wizard`, `WizardRegistry`) and nothing else. It held three
#: feature state classes and three feature tables, one of them for a wizard
#: that had already left to be a plugin.
RESIDUE_CHOICES: tuple[tuple[str, ...], ...] = (
    ("ALA", "GLY", "PRO", "VAL", "LEU", "ILE", "MET"),
    ("PHE", "TRP", "TYR"),
    ("SER", "THR", "CYS", "ASN", "GLN"),
    ("ASP", "GLU", "LYS", "ARG", "HIS"),
)


class Wizard:
    """What the viewport needs from a wizard -- rows, a prompt, menus -- and how it runs.

    The *state* half (``panel``, ``prompt``, ``menu``) is what the chrome
    draws. The *runtime* half is polymorphic hooks the ``wizard`` command
    calls -- ``start``, ``action``, ``finish``, ``on_pick`` -- so the command
    is one dispatcher and each wizard owns its own machine (they were an
    ``isinstance`` ladder in ``plugins/interactions/commands.py``). Every hook takes
    the command object (``cmd``: messages, errors, selection helpers, other
    commands) and the viewer.

    A wizard is registered by name in :data:`WIZARDS`; ``wizard <name>``
    creates a fresh instance and starts it. Picks reach a running wizard
    through :meth:`on_pick` when it asked for them (``listen``).
    """

    #: The name ``wizard <name>`` starts it by, and other spellings.
    name: str = ""
    aliases: tuple[str, ...] = ()
    #: Shown in the banner row.
    title = mark("Wizard")
    #: Ask the viewer for picks in every visible object, not only the active one.
    scene_wide_picks: bool = False

    # -- what the chrome draws ------------------------------------------- #
    def panel(self) -> list[WizardRow]:
        """Return the rows to draw. PyMOL's ``get_panel``."""
        return [WizardRow("title", tr(self.title))]

    def prompt(self) -> list[str]:
        """Return the instruction shown in the viewport. PyMOL's ``get_prompt``."""
        return []

    def menu(self, tag: str):
        """Return the entries for a pop-up row. PyMOL's ``get_menu``."""
        return ()

    def cleanup(self) -> None:
        """Undo anything not committed. PyMOL's ``cleanup``."""

    # -- how it runs -------------------------------------------------------- #
    def start(self, cmd, viewer, argument: str = "") -> None:
        """Install and begin: ``viewer.wizard = self``, listen if picks are wanted, refresh."""
        viewer.wizard = self
        self.refresh(cmd, viewer)

    def action(self, cmd, viewer, name: str, argument: str = "") -> bool:
        """Perform ``wizard <name>, <argument>`` on the running wizard; ``False`` = unknown action."""
        return False

    def finish(self, cmd, viewer, keep: bool = False) -> None:
        """End it: stop listening, clear the rows, leave the viewer as it should be.

        ``keep`` is Apply (the wizard writes its result in) as against Done.
        The base clears the panel and the pick hook; a wizard with something to
        commit or a preview to delete overrides and calls ``super().finish``.
        """
        self.stop_listening(viewer)
        viewer.wizard = None
        gui = viewer.gui
        if gui is not None:
            gui.wizard_rows = []
            gui.wizard_prompt = []
            gui.wizard_menu = None
        viewer.update_view()

    def on_pick(self, cmd, viewer, atom_index: int) -> bool:
        """A viewport pick while listening; return ``True`` to consume it."""
        return False

    def on_gesture(self, phase: str, x: float, y: float, button: int,
                   modifiers: int) -> bool:
        """A pointer gesture while listening -- the press/move/release the
        **canvas** routes before the mouse-mode table, in logical pixels.

        Optional; a wizard without it never hears the pointer, which is the
        atom-pick world every wizard lived in before (a click that hit no
        atom was silence). Return ``True`` from the ``"press"`` to own the
        gesture: the moves and the release then come here instead of to
        the camera -- a landmark placement and a ROI box draw are draws,
        not clicks, and a draw that also rotated the camera is both.

        ``phase`` is ``"press"``, ``"move"`` or ``"release"``; ``button``
        and ``modifiers`` are the emtk event constants (zero on a hover
        move).
        """
        return False

    def on_selection(self, cmd, viewer, payload: dict) -> None:
        """The selection changed while the wizard runs -- a click in the sequence strip, a ``select``.

        ``payload`` is the bus's ``selection.changed`` record (``object_id``,
        ``residues``, ``atoms``). A wizard that takes a residue adopts it here.
        """
        return None

    # -- helpers ------------------------------------------------------------- #
    def listen(self, cmd, viewer) -> None:
        """Route viewport picks to :meth:`on_pick` instead of the selection.

        The viewer knows nothing about wizards and must not: it exposes one
        hook and calls it with the atom it picked; a truthy return consumes
        the click, so a wizard pick does not also toggle the residue in and
        out of ``sele`` -- what PyMOL's wizard does too.
        """
        wizard = self

        def _picked(atom_index) -> bool:
            if viewer.wizard is not wizard:
                return False
            try:
                return bool(wizard.on_pick(cmd, viewer, atom_index))
            except Exception as exc:  # noqa: BLE001 - reported at the prompt
                cmd._emit_error(f"{wizard.name or 'wizard'}: {exc}")
                return True

        viewer.set_pick_hook(_picked, scene_wide=self.scene_wide_picks)
        # And the selection: a residue clicked in the sequence strip (or
        # named at the prompt) is a pick too -- picking from the sequence is
        # how a residue is chosen when the 3-D view is crowded.
        bus = getattr(viewer, "bus", None)
        if bus is not None and self._selection_sub is None:
            def _changed(payload) -> None:
                if viewer.wizard is not wizard:
                    return
                try:
                    wizard.on_selection(cmd, viewer, payload or {})
                except Exception as exc:  # noqa: BLE001
                    cmd._emit_error(f"{wizard.name or 'wizard'}: {exc}")

            self._selection_sub = bus.subscribe("selection.changed", _changed, owner=f"wizard:{self.name}")

    _selection_sub = None

    def stop_listening(self, viewer) -> None:
        """Give clicks back to the selection, and stop following it."""
        try:
            viewer.set_pick_hook(None)
        except Exception:  # noqa: BLE001 - a viewer without the hook
            pass
        sub = getattr(self, "_selection_sub", None)
        if sub is not None:
            try:
                sub.cancel()
            except Exception:  # noqa: BLE001
                pass
            self._selection_sub = None

    def refresh(self, cmd, viewer) -> None:
        """Push the rows and the prompt into the viewport panel."""
        gui = viewer.gui
        if gui is None:
            return
        gui.wizard_rows = self.panel()
        gui.wizard_prompt = self.prompt()
        gui.wizard_menu = self.menu
        viewer.update_view()


class WizardRegistry:
    """Wizards by name and alias, owner-tagged; ``wizard <name>`` looks here."""

    def __init__(self) -> None:
        self._factories: dict[str, tuple[Callable[[], Wizard], str]] = {}
        self._aliases: dict[str, str] = {}

    def register(self, name: str, factory: Callable[[], Wizard], *, aliases: tuple[str, ...] = (),
                 owner: str = "core") -> bool:
        key = name.lower()
        if key in self._factories or key in self._aliases:
            return False
        self._factories[key] = (factory, owner)
        for alias in aliases:
            self._aliases.setdefault(alias.lower(), key)
        return True

    def unregister_owner(self, owner: str) -> None:
        for key in [k for k, (_f, o) in self._factories.items() if o == owner]:
            del self._factories[key]
            for alias in [a for a, k in self._aliases.items() if k == key]:
                del self._aliases[alias]

    def create(self, name: str) -> Optional[Wizard]:
        key = (name or "").strip().lower()
        entry = self._factories.get(self._aliases.get(key, key))
        return None if entry is None else entry[0]()

    def names(self) -> list[str]:
        return list(self._factories)

    def __contains__(self, name: str) -> bool:
        key = (name or "").strip().lower()
        return key in self._factories or key in self._aliases


WIZARDS = WizardRegistry()






