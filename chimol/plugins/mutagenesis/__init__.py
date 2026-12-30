"""Mutagenesis: pick a residue, choose what it becomes, step the rotamers, apply.

A **wizard**, and that is the whole reason this is a plugin rather than a
corner of the analysis package. Choosing a rotamer means looking at each one:
the strain and the frequency are on screen while you step, the source structure
is untouched until Apply, and Clear and Done are free because the preview is a
different object. None of that is analysis, and none of it belongs to the
viewer -- a molecular viewer that cannot mutate a residue is still a molecular
viewer.

What it was before: the rotamer machinery in ``analysis/mutate.py`` beside the
hydrogen-bond finder and the surface-area calculator; its 865-line rotamer
library in ``analysis/residue_library.py``; the wizard's state in
``ui/wizards/base.py``, the module that says what a wizard *is*; its runner in
``ui/wizards/mutagenesis.py``; and the ``mutate`` command in
``plugins/interactions/commands.py``, between hydrogen bonds and clashes. Five
directories for one feature, and no directory that held the feature.

Now: :mod:`.rotamers` builds and scores them, :mod:`.library` is the library
they come from, :mod:`.wizard` is the panel and its state machine, and
:mod:`.commands` is ``mutate`` for a script that cannot look. The clash finder
stays in ``analysis`` -- it is a general question about a structure, asked by
the ``clashes`` command too.
"""

from __future__ import annotations

from ..api import PluginAPI


class MutagenesisPlugin:
    """The mutagenesis wizard and its command."""

    name = "mutagenesis"

    #: The bump check draws the marks the `clashes` command draws, from
    #: :mod:`chimol.plugins.interactions.overlay`. Declared rather than assumed:
    #: the boot loads what a plugin needs before the plugin, and says so when
    #: what it needs is not there.
    requires = ("interactions",)

    def register(self, api: PluginAPI) -> None:
        from .commands import MutagenesisCommands  # noqa: PLC0415 - numpy-heavy
        from .wizard import MutagenesisRunner  # noqa: PLC0415

        api.add_group(MutagenesisCommands)
        api.add_wizard("mutagenesis", MutagenesisRunner, aliases=("mutate",))


plugin = MutagenesisPlugin()

__all__ = ["MutagenesisPlugin", "plugin"]
