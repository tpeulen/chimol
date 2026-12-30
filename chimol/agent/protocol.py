"""The methods every transport serves, and how each is answered.

One table, so the MCP server, the window bridge and ``chimol run --json`` cannot
come to disagree about what ``render`` takes or what ``run`` returns.

=============  ===========================================  ==============================
method         params                                       result
=============  ===========================================  ==============================
``run``        ``script``, ``stop_on_error=False``          :meth:`Result.to_dict`
``render``     ``width``, ``height``, ``path``,             ``{width, height, path?,
               ``supersample=2``, ``transparent=False``,     png_base64?}``
               ``ray=False``, ``inline=False``
``state``      --                                           :meth:`Session.state`
``commands``   ``filter=""``                                list of catalog rows
``describe``   ``name``                                     one command, or an error
``ping``       --                                           ``{pong, pid, bridged}``
=============  ===========================================  ==============================
"""
from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any


class ProtocolError(Exception):
    """A call that cannot be answered (unknown method, bad params)."""


METHODS = ("run", "render", "state", "commands", "describe", "ping")


def handle(session, method: str, params: dict[str, Any] | None = None, *,
           bridged: bool = False) -> Any:
    """Answer one call against *session*.

    Parameters
    ----------
    session : chimol.agent.Session
    method : str
        One of :data:`METHODS`.
    params : dict, optional
    bridged : bool, optional
        Whether *session* is a window the user sees (reported by ``ping``).

    Raises
    ------
    ProtocolError
    """
    params = dict(params or {})
    if method == "ping":
        return {"pong": True, "pid": os.getpid(), "bridged": bridged,
                "can_render": session.can_render, "cwd": os.getcwd()}
    if method == "run":
        script = params.get("script")
        if not isinstance(script, str):
            raise ProtocolError("run: 'script' (a string of command lines) is required")
        return session.run(script, stop_on_error=bool(params.get("stop_on_error"))).to_dict()
    if method == "render":
        width = params.get("width")
        height = params.get("height")
        path = params.get("path")
        kwargs = {"supersample": int(params.get("supersample", 2)),
                  "transparent": bool(params.get("transparent", False)),
                  "ray": bool(params.get("ray", False))}
        try:
            image = session.render(path, int(width) if width else None,
                                   int(height) if height else None, **kwargs)
        except RuntimeError as exc:
            raise ProtocolError(f"render: {exc}") from exc
        out: dict[str, Any] = {"width": int(image.shape[1]), "height": int(image.shape[0])}
        if path:
            out["path"] = str(Path(path).expanduser().resolve())
        if not path or params.get("inline"):
            import io

            from PIL import Image

            buf = io.BytesIO()
            Image.fromarray(image).save(buf, format="PNG")
            out["png_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
        return out
    if method == "state":
        return session.state()
    if method == "commands":
        return session.commands(str(params.get("filter", "")))
    if method == "describe":
        name = str(params.get("name", "")).strip()
        found = session.describe(name) if name else None
        if found is None:
            raise ProtocolError(f"describe: no command answers to {name!r}")
        return found
    raise ProtocolError(f"unknown method {method!r}; known: {', '.join(METHODS)}")
