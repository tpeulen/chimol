"""``wizard``: start one, drive the one that is running, end it.

The launcher for every wizard there is, and it knows none of them: it looks the
name up in :data:`chimol.ui.wizards.base.WIZARDS`, hands the rest of the line to
whatever is running, and lets a plugin's wizard be started exactly as a
built-in one is.

It used to live in ``interactions.py``, between hydrogen-bond networks and
clash detection, because the mutagenesis wizard was the first thing it started
and the ``mutate`` command was in that file too. Mutagenesis is a plugin now
(:mod:`chimol.plugins.mutagenesis`), which left a generic launcher sitting in a
module about two specific analyses -- and the file's own docstring described
only those two.
"""

from __future__ import annotations

from chimol.i18n import tr

from ..base import BaseCmd
from ..registry import command


class WizardMixin(BaseCmd):
    """The one command that starts, drives and ends a wizard."""

    @command("wizard")
    def wizard(self, name: str = "", argument: str = "") -> None:
        """Run a wizard, or drive the one that is running.

        ``wizard mutagenesis`` starts it, ``wizard done`` ends it, and the
        panel's own rows send the rest -- ``wizard target, LYS``,
        ``wizard rotamer, next``, ``wizard apply``. PyMOL's is the same
        command with the same first argument. ``wizard measurement`` and
        ``wizard labelling`` (or ``dye``... no: ``dye`` is the running
        labelling wizard's *action*) start the others; a plugin registers its
        own in :data:`chimol.ui.wizards.base.WIZARDS`.

        Parameters
        ----------
        name : str
            The wizard to start, or an action for the running one.
        argument : str, optional
            What the action needs: a residue name, a rotamer number or
            ``next``.
        """
        from ...ui.wizards.base import WIZARDS  # noqa: PLC0415
        from ...ui import wizards as _builtin_wizards  # noqa: F401,PLC0415 - registers the built-ins

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        action = str(name).strip().lower()
        running = viewer.wizard

        if action == "done":
            if running is not None:
                running.finish(self, viewer, keep=False)
            return
        # An action the running wizard knows wins over a wizard name: `wizard
        # dye, Cy5` sets the labelling wizard's dye, it does not restart it.
        if running is not None and action not in ("", "mutagenesis", "measurement", "labelling") \
                and running.action(self, viewer, action, argument):
            return
        fresh = WIZARDS.create(action or "mutagenesis")
        if fresh is not None:
            if running is not None:
                running.finish(self, viewer, keep=False)
            fresh.start(self, viewer, argument)
            return
        if running is None:
            self._emit_error(tr("wizard: no wizard is running"))
            return
        self._emit_error(tr("wizard: unknown action {action!r}").format(action=action))
