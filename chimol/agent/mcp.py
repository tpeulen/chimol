"""``chimol mcp``: chimol as Model Context Protocol tools, over stdio.

Register it with an agent (Claude Code: ``claude mcp add chimol -- chimol mcp``)
and the agent can load structures, run any chimol command, read the results as
data, and *look* at what it made. Each call goes to a window that ran
``agent on`` when one is listening (the user watches), else to a headless
:class:`~.session.Session` started on first use.

Dependency-free on purpose -- chimol pulls nothing at install time, and the
protocol subset a tool server needs (``initialize``, ``tools/list``,
``tools/call``, ``ping``) is a page of JSON-RPC. Messages are newline-delimited
JSON on stdin/stdout; everything chimol prints goes to stderr, because a stray
line on stdout corrupts the stream.
"""
from __future__ import annotations

import contextlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

from .protocol import ProtocolError, handle

logger = logging.getLogger(__name__)

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = """\
chimol is a molecular viewer driven by a PyMOL-style command language (300 commands).
Workflow: chimol_commands {filter} to find a command, chimol_describe {name} for its
parameters, chimol_run {script} to execute (several lines or ';'-separated), chimol_state
to see objects/selections/view, chimol_render to look at the result (returns a PNG).
Load data with `load <path>` or `fetch <pdb-id>`; style with `show/hide/as <rep>, <sel>`,
`color <color>, <sel>`, `orient`; selections are PyMOL algebra (`chain A and resi 10-20`).
Commands that compute (count_atoms, get_view, distance, intra_rms, get_area ...) return
values in the run result's `values`; files a run wrote are listed in `files`. Check
`ok`/`errors` after every run. Render after visual changes to verify them -- a command
can succeed and still not look right. Write files with absolute paths (`png /abs/fig.png,
2400, 1800`, `save /abs/model.cif`, `save /abs/scene.glb`, `session_save /abs/s.cms`).
If a chimol window ran `agent on`, calls drive that window (chimol_status says which).
The full guide is the resource chimol://skill (also the prompt `chimol`)."""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "chimol_run",
        "description": "Run chimol command lines (PyMOL syntax; newline- or ';'-separated). "
                       "Returns ok, messages, errors, the values computing commands returned, "
                       "and the files the run wrote.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "script": {"type": "string", "description": "Command lines, e.g. 'fetch 1crn; as cartoon; color ss'"},
                "stop_on_error": {"type": "boolean", "default": False},
            },
            "required": ["script"],
        },
    },
    {
        "name": "chimol_render",
        "description": "Render the current view and return it as an image. With `path`, write "
                       "the PNG there instead (set `inline` to also get the image back). "
                       "`ray` ray-traces (shadows; slower).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "width": {"type": "integer", "description": "pixels (default: session/window size)"},
                "height": {"type": "integer"},
                "path": {"type": "string", "description": "also write the PNG here"},
                "supersample": {"type": "integer", "default": 2},
                "ray": {"type": "boolean", "default": False},
                "inline": {"type": "boolean", "default": False,
                           "description": "with path: also return the image"},
                "transparent": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "chimol_state",
        "description": "The scene as JSON: objects (atoms, visibility, source), named selections, view matrix, frame.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "chimol_commands",
        "description": "List chimol commands (name, usage, one-line summary), filtered by a substring.",
        "inputSchema": {
            "type": "object",
            "properties": {"filter": {"type": "string", "description": "e.g. 'color', 'surface', 'rms'"}},
        },
    },
    {
        "name": "chimol_describe",
        "description": "One command in full: parameters with types and defaults, and its documentation.",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "chimol_status",
        "description": "Whether calls go to a chimol window the user sees (bridged) or a headless viewer.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

_METHOD_OF = {
    "chimol_run": "run",
    "chimol_render": "render",
    "chimol_state": "state",
    "chimol_commands": "commands",
    "chimol_describe": "describe",
    "chimol_status": "ping",
}


class Backend:
    """Routes calls to a listening window, else to a lazily started headless session."""

    def __init__(self, *, size=(1024, 768), allow_bridge: bool = True) -> None:
        self.size = size
        self.allow_bridge = allow_bridge
        self._client = None
        self._session = None

    def _bridge(self):
        if not self.allow_bridge:
            return None
        if self._client is None:
            from .bridge import BridgeClient

            self._client = BridgeClient.find()
        return self._client

    def call(self, method: str, params: dict) -> Any:
        client = self._bridge()
        if client is not None:
            try:
                return client.call(method, params)
            except (ConnectionError, OSError):
                # The window closed; fall through to headless, and look again next time.
                client.close()
                self._client = None
        if self._session is None:
            from .session import Session

            self._session = Session(size=self.size)
        return handle(self._session, method, params)


def _text(payload: Any) -> dict:
    return {"type": "text", "text": payload if isinstance(payload, str)
            else json.dumps(payload, indent=1)}


def call_tool(backend: Backend, name: str, arguments: dict) -> dict:
    """Answer ``tools/call``: MCP content blocks, ``isError`` on failure."""
    method = _METHOD_OF.get(name)
    if method is None:
        return {"content": [_text(f"unknown tool {name!r}")], "isError": True}
    try:
        result = backend.call(method, dict(arguments or {}))
    except ProtocolError as exc:
        return {"content": [_text(str(exc))], "isError": True}
    except Exception as exc:  # noqa: BLE001 - a tool error, not a server crash
        logger.exception("tool %s failed", name)
        return {"content": [_text(f"{type(exc).__name__}: {exc}")], "isError": True}
    if method == "render":
        png = result.pop("png_base64", None)
        content = [_text(result)]
        if png:
            content.insert(0, {"type": "image", "data": png, "mimeType": "image/png"})
        return {"content": content, "isError": False}
    if method == "run":
        return {"content": [_text(result)], "isError": not result.get("ok", True)}
    return {"content": [_text(result)], "isError": False}


def skill_text() -> str:
    """The agent guide shipped with chimol (``chimol/agent/skill/SKILL.md``)."""
    return (Path(__file__).parent / "skill" / "SKILL.md").read_text(encoding="utf-8")


RESOURCES = [{
    "uri": "chimol://skill",
    "name": "chimol agent guide",
    "description": "How to drive chimol: workflow, commands, selections, rendering, files.",
    "mimeType": "text/markdown",
}]
PROMPTS = [{
    "name": "chimol",
    "description": "Load the chimol agent guide before working with molecular structures.",
}]


def respond(backend: Backend, message: dict) -> dict | None:
    """One JSON-RPC message in; the response, or ``None`` for a notification."""
    method = message.get("method")
    rid = message.get("id")
    if rid is None:
        return None  # notifications (initialized, cancelled): nothing to say
    params = message.get("params") or {}
    if method == "initialize":
        from .. import __version__

        asked = params.get("protocolVersion")
        result = {
            "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False},
                             "resources": {"listChanged": False},
                             "prompts": {"listChanged": False}},
            "serverInfo": {"name": "chimol", "version": str(__version__)},
            "instructions": INSTRUCTIONS,
        }
    elif method == "ping":
        result = {}
    elif method == "resources/list":
        result = {"resources": RESOURCES}
    elif method == "resources/read":
        if params.get("uri") != "chimol://skill":
            return {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32002, "message": f"no resource {params.get('uri')!r}"}}
        result = {"contents": [{"uri": "chimol://skill", "mimeType": "text/markdown",
                                "text": skill_text()}]}
    elif method == "prompts/list":
        result = {"prompts": PROMPTS}
    elif method == "prompts/get":
        result = {"description": PROMPTS[0]["description"],
                  "messages": [{"role": "user",
                                "content": {"type": "text", "text": skill_text()}}]}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        result = call_tool(backend, str(params.get("name", "")), params.get("arguments") or {})
    else:
        return {"jsonrpc": "2.0", "id": rid,
                "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def serve(stdin=None, stdout=None, *, backend: Backend | None = None) -> int:
    """Serve MCP on *stdin*/*stdout* until EOF."""
    stdin = stdin or sys.stdin
    out = stdout or sys.stdout
    backend = backend or Backend()
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            reply = {"jsonrpc": "2.0", "id": None,
                     "error": {"code": -32700, "message": f"parse error: {exc}"}}
        else:
            # Anything chimol prints while answering goes to stderr.
            with contextlib.redirect_stdout(sys.stderr):
                reply = respond(backend, message)
        if reply is not None:
            out.write(json.dumps(reply) + "\n")
            out.flush()
    return 0
