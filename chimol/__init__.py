"""ChiMOL -- the molecular viewer.

Nothing is imported eagerly here, and that is deliberate: a caller that only
wants :mod:`chimol.render.pack` -- a module of numpy array normalisation -- does
not have to load the viewer. The engine (the renderer, the scene builders, the
shaders, the layout arithmetic) is meant to run wherever a GPU does, including
where no window system exists.

So the names below resolve on first use, through :pep:`562`. ``import chimol``
costs nothing; ``chimol.Viewer`` costs the engine, at the moment someone asks
for a viewer.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - for type checkers and IDEs only
    from .commands import Cmd
    from .core.settings.config import _DISPLAY_CONFIG, reload_display_config
    from .core.viewer import Viewer
    from .hosts.notebook import NotebookViewer
    from .plugins import load_plugins

__all__ = [
    "_DISPLAY_CONFIG",
    "Cmd",
    "NotebookViewer",
    "Viewer",
    "__version__",
    "load_plugins",
    "reload_display_config",
]

#: Where each public name lives. Kept as data rather than a chain of ``if``
#: statements so that :func:`__dir__` and the guard test can both read it.
_LAZY: dict[str, str] = {
    "NotebookViewer": ".hosts.notebook",
    "Viewer": ".core.viewer",
    "Cmd": ".commands",
    "load_plugins": ".plugins",
    "_DISPLAY_CONFIG": ".core.settings.config",
    "reload_display_config": ".core.settings.config",
}


def _resolve_version() -> str:
    """What build this is, wherever it is running.

    Three sources, in the order they can be trusted:

    1. ``chimol/_version.py``, which :func:`chimol.hosts.web.serve.pack` writes
       into the archive. A page unpacks a zip and has no installed metadata to
       ask, so `diagnose` on the browser answered "(source checkout)" for every
       build ever shipped -- and "which build is this?" is the first question
       asked of a bug reported from a web page.
    2. The installed distribution's metadata, which is the desktop's answer.
    3. ``(source checkout)``, which is the honest answer in a working tree.
    """
    try:
        from ._version import __version__ as baked  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - not a packed build
        pass
    else:
        if baked:
            return str(baked)
    try:
        from importlib.metadata import version as _version  # noqa: PLC0415

        return _version("chimol")
    except Exception:  # noqa: BLE001 - a source checkout has no metadata
        return "(source checkout)"


def __getattr__(name: str):
    """Resolve a public name on first access.

    Parameters
    ----------
    name : str
        The attribute being looked up.

    Returns
    -------
    object
        The requested object, also bound into the module namespace so the
        import happens once.

    Raises
    ------
    AttributeError
        If ``name`` is not one of :data:`__all__`.
    """
    if name == "__version__":
        value = _resolve_version()
        globals()[name] = value
        return value
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the module's attributes, including the ones not yet imported."""
    return sorted({*globals(), *__all__})
