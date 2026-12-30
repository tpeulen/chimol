"""The ``agent`` command: open or close the window's agent bridge."""
from __future__ import annotations

from chimol.commands.registry import CommandGroup, command
from chimol.i18n import tr

#: The one bridge per process, so ``agent off`` finds what ``agent on`` opened.
_BRIDGE: dict = {}


def stop_for(viewer) -> None:
    """Stop listening if it is *viewer* that is driven: its window closes."""
    server = _BRIDGE.get("server")
    if server is not None and server.session.viewer is viewer:
        server.stop()
        _BRIDGE.pop("server", None)


class AgentCommands(CommandGroup):
    """Commands of the agent plugin."""

    @command("agent")
    def agent(self, action: str = "status", port: int = 0) -> "str | None":
        """Let an agent drive this window: ``agent on [, port]``, ``agent off``, ``agent status``.

        ``on`` listens on 127.0.0.1 and advertises the port and a token in
        ``agent.json`` in the settings directory; ``chimol mcp`` (an MCP server
        an agent starts) finds it there and sends its calls to this window
        instead of a headless viewer, so what the agent does appears here.
        """
        from chimol.agent.bridge import BridgeServer, schedule_for  # noqa: PLC0415
        from chimol.agent.session import Session  # noqa: PLC0415

        action = (action or "status").strip().lower()
        live = _BRIDGE.get("server")
        if action in ("on", "start", "1"):
            if live is not None:
                return tr("agent: already listening on 127.0.0.1:{port}").format(port=live.port)
            _, viewer = self._require_window_and_viewer()
            if viewer is None:
                return None
            session = Session.attach(viewer, self.cmd)
            server = BridgeServer(session, schedule_for(viewer), port=int(port or 0)).start()
            _BRIDGE["server"] = server
            return tr("agent: listening on 127.0.0.1:{port} -- `chimol mcp` will drive this window").format(port=server.port)
        if action in ("off", "stop", "0"):
            if live is None:
                return tr("agent: not listening")
            live.stop()
            _BRIDGE.pop("server", None)
            return tr("agent: stopped")
        if action == "status":
            if live is None:
                return tr("agent: not listening (`agent on` to let an agent drive this window)")
            return tr("agent: listening on 127.0.0.1:{port}").format(port=live.port)
        self._emit_error(tr("agent: unknown action {action!r}; use on, off or status").format(action=action))
        return None
