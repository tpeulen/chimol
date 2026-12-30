"""``mutate``: the mutagenesis wizard's work, as one command line.

The wizard is the surface this feature is *for* -- choosing a rotamer means
looking at each one -- but a script cannot look, so the same machinery is a
command too: name the residue, name what it becomes, take a rotamer by number
or by rank. Both go through :mod:`.rotamers`, so the command and the wizard
cannot disagree about what a mutation is.

It lived in ``plugins/interactions/commands.py``, beside hydrogen bonds and
clash detection, which are analyses of a structure as it stands. This one
*edits* the structure, and it is a wizard's command half; the two have nothing
to do with each other beyond both having used the clash finder.
"""

from __future__ import annotations

import numpy as np

from chimol.i18n import tr

from ...commands.registry import CommandGroup, command
from ...core.selection.types import Selection
from .edit import apply_mutation


class MutagenesisCommands(CommandGroup):
    """``mutate`` -- PyMOL's mutagenesis wizard, driven from the prompt."""

    # ------------------------------------------------------------------ #
    # Mutagenesis
    # ------------------------------------------------------------------ #
    @command("mutate")
    def mutate(
        self,
        selection: str = "",
        residue_name: str = "",
        rotamer: str | int = "",
    ) -> None:
        """Mutate one residue, PyMOL's mutagenesis wizard as a command.

        Parameters
        ----------
        selection : str
            Anything that resolves to a **single residue** -- ``resi 54``,
            ``sele``, a picked atom.
        residue_name : str
            The three-letter code it becomes.
        rotamer : int, optional
            Which conformation, 1-based as the report lists them. Omitted, the
            least strained is taken -- the wizard's `state_best`.

        Notes
        -----
        The backbone stays where it is and the side chain is built onto it from
        an idealised fragment, then set to each rotamer of PyMOL's library in
        turn and scored by the bump check. `mutate resi 54, TRP` with no
        rotamer prints the table and applies the best; run it again with a
        number to take another one.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        if not selection or not residue_name:
            self._emit_error(tr("Usage: mutate <selection>, <residue name> [, rotamer]"))
            return

        from .rotamers import mutate_residue

        try:
            hits = self._resolve_selection_to_atom_masks(viewer, selection)
        except Exception as exc:
            self._emit_error(str(exc))
            return
        picked = [(oid, name, mask) for oid, name, mask in hits if mask.any()]
        if not picked:
            self._emit_error(tr("mutate: selection matched no atoms"))
            return
        if len(picked) > 1:
            self._emit_error(tr("mutate: the selection spans more than one object"))
            return

        obj_id, obj_name, mask = picked[0]
        entry = viewer.objects.get(obj_id)
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        if atoms is None or not len(atoms):
            self._emit_error(tr("mutate: {obj_name} has no atoms").format(obj_name=obj_name))
            return

        residue = self._single_residue(atoms, mask)
        if residue is None:
            return

        index = None
        if str(rotamer).strip():
            try:
                index = int(rotamer) - 1
            except ValueError:
                self._emit_error(tr("mutate: the rotamer must be a number"))
                return

        try:
            result = mutate_residue(atoms, residue, residue_name, rotamer=index)
        except KeyError:
            self._emit_error(
                tr("mutate: no fragment for {upper} -- the twenty standard residues are available").format(upper=residue_name.upper())
            )
            return
        except ValueError as exc:
            self._emit_error(tr("mutate: {exc}").format(exc=exc))
            return

        self._report_rotamers(result)
        apply_mutation(self, viewer, obj_id, obj_name, atoms, result)

    def _single_residue(self, atoms, mask) -> list[int] | None:
        """Every atom of the one residue the selection picks, or an error.

        PyMOL's wizard works on one residue at a time and takes the *whole*
        residue however few of its atoms were picked -- clicking a side-chain
        carbon mutates the residue, not the atom.
        """
        names = atoms.dtype.names or ()
        chain = (
            np.array([str(c) for c in atoms["chain"]]) if "chain" in names
            else np.array([""] * len(atoms))
        )
        resid = (
            np.asarray(atoms["res_id"], dtype=int) if "res_id" in names
            else np.zeros(len(atoms), dtype=int)
        )
        keys = {(chain[i], int(resid[i])) for i in np.nonzero(mask)[0]}
        if not keys:
            self._emit_error(tr("mutate: selection matched no atoms"))
            return None
        if len(keys) > 1:
            self._emit_error(
                tr("mutate: the selection spans {n_keys} residues -- pick one").format(n_keys=len(keys))
            )
            return None
        key = keys.pop()
        return [
            i for i in range(len(atoms))
            if (chain[i], int(resid[i])) == key
        ]
    def _report_rotamers(self, result) -> None:
        """Print the wizard's panel as console lines: frequency and strain."""
        site = result.site
        self._emit_message(
            tr("mutate: {residue_name}, {n_rotamers} rotamers (taking #{value})").format(residue_name=result.residue_name, n_rotamers=len(site.rotamers), value=result.chosen + 1)
        )
        order = sorted(
            range(len(site.rotamers)),
            key=lambda k: -site.rotamers[k].frequency,
        )[:8]
        for k in order:
            rot = site.rotamers[k]
            mark = "*" if k == result.chosen else " "
            chis = ", ".join(
                f"{'-'.join(quad)}={angle:.0f}" for quad, angle in rot.chis.items()
            )
            self._emit_message(
                tr(" {mark}{value:3d}  {value2:5.1f}%  strain {strain:6.2f}  {chis}").format(mark=mark, value=k + 1, value2=rot.frequency * 100, strain=rot.strain, chis=chis)
            )
