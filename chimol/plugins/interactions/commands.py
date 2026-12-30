"""Hydrogen-bond networks and steric clashes, as commands.

Those two, and nothing else. It also carried ``mutate`` and the generic
``wizard`` launcher, because the mutagenesis wizard's bump check is the clash
finder -- one shared function, and three unrelated features filed together.
Mutagenesis is :mod:`chimol.plugins.mutagenesis` now and ``wizard`` is
:mod:`.wizards`; the clash finder stays in :mod:`~chimol.analysis.clashes`,
where both can ask it.

Two things a viewer is asked for constantly and PyMOL answers only halfway:

* it finds polar contacts (`distance ... mode=2`) and draws them as one
  undifferentiated bundle of dashes. Which of them form a **network** -- the
  triad, the water wire, the ladder holding two strands together -- is left to
  the eye, and the eye misses a four-bond water-mediated path every time. The
  contacts here are PyMOL's, atom for atom (:mod:`~chimol.analysis.hbonds`);
  the grouping and the colouring are the part that is new.
* it has no clash command at all. What it has is the bump check inside the
  mutagenesis wizard: sculpting's van der Waals term, one iteration, with
  `sculpt_vdw_vis_mode` on. That check is implemented in
  :mod:`~chimol.analysis.clashes` and exposed here as `clashes`, so the check
  can be run on anything rather than only on a residue being mutated.
"""

from __future__ import annotations

import numpy as np

from chimol.i18n import tr

from ...analysis.clashes import ClashCriteria, clash_color, find_clashes
from ...analysis.hbond_networks import (
    NetworkOptions,
    find_hbond_networks,
    network_colors,
)
from ...commands.registry import CommandGroup, command
from .overlay import clear_overlay_group, colour_rgba, draw_clashes

#: How `hbond_network`'s water argument is spelled. PyMOL has no equivalent, so
#: the words are chosen to say what they do rather than to match anything.
WATER_MODES = ("bridge", "exclude", "only")


class InteractionCommands(CommandGroup):
    """`hbond_network`, `clashes` and the `wizard`."""

    # ------------------------------------------------------------------ #
    # Hydrogen-bond networks
    # ------------------------------------------------------------------ #
    @command("hbond_network", aliases=("hbnet",))
    def hbond_network(
        self,
        selection: str = "all",
        waters: str = "bridge",
        min_size: str | int = 1,
        name: str = "hbnet",
    ) -> None:
        """Group polar contacts into networks and draw each in its own colour.

        Parameters
        ----------
        selection : str
            What to search. Contacts are found *within* it, both directions,
            using the same criteria as ``distance ..., mode=2``.
        waters : {"bridge", "exclude", "only"}
            Whether an ordered water joins two halves of a network
            (``bridge``, the default), is ignored (``exclude``), or is the only
            thing looked at (``only``, the water wire alone).
        min_size : int
            Drop networks with fewer bonds than this. Every structure has
            dozens of lone surface contacts and they bury the ones that matter.
        name : str
            Prefix for the measurement objects: ``hbnet_1`` is the largest.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        mode = str(waters).strip().lower()
        if mode not in WATER_MODES:
            self._emit_error(
                tr("hbond_network: waters must be one of {join}").format(join=', '.join(WATER_MODES))
            )
            return
        try:
            floor = max(int(min_size), 1)
        except (TypeError, ValueError):
            self._emit_error(tr("hbond_network: min_size must be a whole number"))
            return

        try:
            combined = self._combined_atom_table(viewer, selection, selection)
        except ValueError as exc:
            self._emit_error(str(exc))
            return
        if combined is None:
            self._emit_error(tr("hbond_network: selection matched no atoms"))
            return
        atoms, bond_pairs, mask, _mask2, _names = combined

        networks = find_hbond_networks(
            atoms, bond_pairs, mask, mask,
            options=NetworkOptions(waters=mode, min_size=floor),
        )
        clear_overlay_group(viewer, name)
        if not networks:
            self._emit_message(tr("hbond_network: no networks found"))
            viewer.update_view()
            return

        xyz = np.asarray(atoms["xyz"], dtype=float)
        colours = network_colors(len(networks))
        measurements = dict(viewer.measurements)
        for index, (network, colour) in enumerate(zip(networks, colours), start=1):
            pairs = np.empty((network.size * 2, 3), dtype=float)
            pairs[0::2] = xyz[[bond.donor for bond in network.bonds]]
            pairs[1::2] = xyz[[bond.acceptor for bond in network.bonds]]
            measurements[f"{name}_{index}"] = {
                "kind": "dashes",
                "positions": pairs,
                "label": "",
                "labels": [],
                "color": list(colour_rgba(colour)),
            }
        viewer.measurements = measurements
        viewer.update_view()

        self._emit_message(
            tr("hbond_network: {n_networks} networks over {sum} contacts").format(n_networks=len(networks), sum=sum(n.size for n in networks))
        )
        for index, (network, colour) in enumerate(zip(networks, colours), start=1):
            self._emit_message(f"  {name}_{index} ({colour}): {network.describe()}")

    # ------------------------------------------------------------------ #
    # Clashes
    # ------------------------------------------------------------------ #
    @command("clashes", aliases=("bump_check",))
    def clashes(
        self,
        selection: str = "all",
        against: str = "",
        name: str = "clashes",
    ) -> None:
        """Report and draw van der Waals overlaps, as PyMOL's bump check does.

        Parameters
        ----------
        selection : str
            The atoms to check. Every overlap involving one of them is
            reported.
        against : str, optional
            Restrict the other side. Defaults to everything loaded, which is
            what the mutagenesis wizard does with the residue's surroundings.
        name : str
            The measurement object the bumps are drawn into.

        Notes
        -----
        The colour is PyMOL's: green at the edge of contact, red once the pair
        is `sculpt_vdw_vis_max` (0.3 A) inside itself, and nothing at all until
        the pair is closer than the sum of its radii plus
        `sculpt_vdw_vis_min` -- which is negative, so a comfortable contact is
        still drawn, in green. Hydrogen bonds are *not* clashes: the cutoff
        drops by `sculpt_hb_overlap` for the hydrogen and
        `sculpt_hb_overlap_base` for the heavy-atom pair, without which every
        hydrogen bond in the structure reports as an overlap.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        other = against.strip() or "all"
        try:
            combined = self._combined_atom_table(viewer, selection, other)
        except ValueError as exc:
            self._emit_error(str(exc))
            return
        if combined is None:
            self._emit_error(tr("clashes: selection matched no atoms"))
            return
        atoms, bond_pairs, subject, _partner, _names = combined

        report = self._clash_report(atoms, bond_pairs, subject)
        criteria = ClashCriteria.from_config()
        draw_clashes(self, viewer, name, atoms, report, criteria)

        overlapping = [c for c in report.clashes if c.overlap > 0]
        self._emit_message(
            tr("clashes: {n_overlapping} overlapping of {n_clashes} contacts, strain {strain:.2f}").format(n_overlapping=len(overlapping), n_clashes=len(report.clashes), strain=report.strain)
        )
        labels = self._atom_labels(atoms)
        for clash in report.worst(8):
            if clash.overlap <= 0:
                break
            self._emit_message(
                tr("  {labels} -- {labels2}: {distance:.2f} A ({overlap:.2f} A overlap)").format(labels=labels[clash.i], labels2=labels[clash.j], distance=clash.distance, overlap=clash.overlap)
            )














































    # ------------------------------------------------------------------ #
    # Shared helpers
    # ------------------------------------------------------------------ #
    def _clash_report(self, atoms, bond_pairs, subject):
        """Run the bump check over a combined atom table."""
        from ...analysis.hbonds import type_atoms

        names = atoms.dtype.names or ()
        xyz = np.asarray(atoms["xyz"], dtype=float)
        radii = (
            np.asarray(atoms["radius"], dtype=float)
            if "radius" in names
            else np.full(len(atoms), 1.7)
        )
        elements = (
            np.array([str(e).upper() for e in atoms["element"]])
            if "element" in names
            else np.array([""] * len(atoms))
        )
        typing = type_atoms(atoms, bond_pairs)
        return find_clashes(
            xyz, radii, bond_pairs,
            subject=subject,
            donors=typing.donor,
            acceptors=typing.acceptor,
            is_hydrogen=np.isin(elements, ("H", "D")),
            criteria=ClashCriteria.from_config(),
        )


    @staticmethod
    def _atom_labels(atoms) -> list[str]:
        """``LYS`128/NZ`` per atom, PyMOL's own way of naming one."""
        names = atoms.dtype.names or ()
        out = []
        for index in range(len(atoms)):
            resn = str(atoms["res_name"][index]) if "res_name" in names else ""
            resi = atoms["res_id"][index] if "res_id" in names else ""
            atom = str(atoms["atom_name"][index]) if "atom_name" in names else ""
            out.append(f"{resn}`{resi}/{atom}".strip())
        return out


