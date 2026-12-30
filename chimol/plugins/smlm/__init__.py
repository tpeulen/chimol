"""Selective localization averaging computed by IMP.bff and viewed in ChiMOL."""
from __future__ import annotations


class SmlmPlugin:
    name = "smlm"

    def register(self, api):
        from .commands import SmlmCommands

        api.add_group(SmlmCommands)


plugin = SmlmPlugin()
