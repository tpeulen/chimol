"""Rendering: the scene, the shaders, the camera and the backends that drive them.

``Viewer`` resolves lazily, for the reason given in :mod:`chimol`: importing it
here would load the whole engine for every module in this package, also for
:mod:`~chimol.render.depth_cue` and :mod:`~chimol.render.lighting`, which are a
handful of floats each.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - for type checkers and IDEs only
    from ..core.viewer import Viewer

__all__ = [
    "Viewer",
]


def __getattr__(name: str):
    """Resolve :class:`~chimol.core.viewer.Viewer` on first access.

    Parameters
    ----------
    name : str
        The attribute being looked up.

    Returns
    -------
    object

    Raises
    ------
    AttributeError
        If ``name`` is not in :data:`__all__`.
    """
    if name == "Viewer":
        from ..core.viewer import Viewer

        globals()["Viewer"] = Viewer
        return Viewer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the module's attributes, including the ones not yet imported."""
    return sorted({*globals(), *__all__})
