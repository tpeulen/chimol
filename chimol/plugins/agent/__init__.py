"""``agent on|off|status``: let a program drive this window (see :mod:`chimol.agent`)."""
from __future__ import annotations


class AgentPlugin:
    name = "agent"

    def register(self, api) -> None:
        from .commands import AgentCommands  # noqa: PLC0415

        api.add_group(AgentCommands)


plugin = AgentPlugin()

__all__ = ["AgentPlugin", "plugin"]
