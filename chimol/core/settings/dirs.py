"""Where chimol keeps a user's settings, with or without ChiSurf around it.

Why this exists
---------------
chimol has two homes. Inside ChiSurf it is a plugin and its settings belong
with everything else the application keeps, in ``~/.chisurf``. Run on its own
-- ``python -m chimol``, with no toolkit and no host application -- there is no
ChiSurf to ask.

Both places that needed a directory resolved it the same way and returned
``None`` when ChiSurf was missing: :func:`chimol.core.settings.config.get_user_display_config_path`
and :func:`chimol.ui.gui.windows.window_state_path`. ``None`` meant "do not
persist", so **standalone chimol silently forgot every setting and every window
position between runs** -- the display config fell back to the package copy,
which is shared by every install and must not be written to, and the window
layout was simply lost. Nothing failed; the settings just never came back.

The host tells chimol, not the other way round
----------------------------------------------
This module used to *ask*: ``import chisurf.core.settings`` inside a ``try``,
and fall back when it raised. That worked, and it was backwards. chimol is
being packaged to run where there is no ChiSurf at all, so a module that names
ChiSurf -- even guarded, even in a fallback -- is one the move has to keep
explaining. It also made the dependency invisible to anyone reading the plugin:
nothing on the ChiSurf side said "chimol stores its settings with mine", the
knowledge lived in chimol.

So the host **injects**. ``chisurf/plugins/chimol/__init__.py`` calls
:func:`set_settings_dir` with ChiSurf's own settings path when the plugin is
imported, which is the only moment at which that answer is both known and
correct. chimol names nobody.

Resolution order
----------------
* ``$CHIMOL_SETTINGS_DIR`` when set. An operator's override, and the one a CI
  job can use without importing anything;
* whatever a host injected with :func:`set_settings_dir`;
* ``~/.chimol`` -- hidden, as a dotfile directory is.

The directory is created on demand, not at import: resolving where settings
*would* go is a question worth answering without leaving a directory behind for
someone who only asked.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

__all__ = [
    "ENV_VAR",
    "FALLBACK",
    "injected_settings_dir",
    "set_settings_dir",
    "settings_dir",
    "settings_path",
]

logger = logging.getLogger(__name__)

#: Overrides everything, including an injected directory. An operator's escape
#: hatch: a host that gets it wrong can be corrected without editing the host.
ENV_VAR = "CHIMOL_SETTINGS_DIR"

#: The standalone home. Hidden, beside the other dotfile directories.
FALLBACK = "~/.chimol"

#: What a host injected, if one did. Module-level rather than passed down
#: through every caller, because the answer is a property of the *process* --
#: there is one user, with one settings directory, however many viewers are open.
_INJECTED: Path | None = None


def set_settings_dir(path: "str | os.PathLike[str] | None") -> None:
    """Tell chimol where the host keeps its settings.

    Called by the host at the point it knows the answer -- for the ChiSurf
    plugin, when the plugin package is imported. Passing ``None`` forgets the
    injection and returns chimol to its own default, which is what a test does
    when it is finished.

    Parameters
    ----------
    path : path-like or None
        The directory. Not created here; :func:`settings_dir` creates it on
        demand, so injecting a path costs nothing for a session that never
        saves.
    """
    global _INJECTED
    previous = settings_dir()
    _INJECTED = Path(path).expanduser() if path is not None else None

    # A host can discover and import chimol before it imports the package that
    # injects the host's settings directory.  In that order ``config`` has
    # already populated its long-lived dictionary from ~/.chimol.  Merely
    # changing the directory here then leaves the process using values from
    # the old file (most visibly, a saved ``show_menubar: false``), even though
    # every subsequent path lookup correctly points at the host directory.
    # Reload only when the effective directory changed and config is already
    # fully imported; ``reload_display_config`` updates the existing dict in
    # place, so renderers that imported it earlier see the corrected values.
    current = settings_dir()
    config = sys.modules.get("chimol.core.settings.config")
    reload_config = getattr(config, "reload_display_config", None)
    if current != previous and callable(reload_config):
        reload_config()


def injected_settings_dir() -> Path | None:
    """What a host injected, or ``None``. Mainly for tests and diagnostics."""
    return _INJECTED


def settings_dir(create: bool = False) -> Path:
    """Return the directory chimol's user settings live in.

    Parameters
    ----------
    create : bool, optional
        Create the directory (and its parents) if it is missing. Left ``False``
        for callers that only want to *read*, so asking where settings would go
        does not create a directory for someone who never saves one.

    Returns
    -------
    pathlib.Path
        An absolute path. Always a real directory -- never ``None`` -- so a
        caller cannot accidentally treat "nowhere to save" as "do not save".
    """
    override = os.environ.get(ENV_VAR, "").strip()
    if override:
        path = Path(override).expanduser()
    elif _INJECTED is not None:
        path = _INJECTED
    else:
        path = Path(FALLBACK).expanduser()

    if create:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            # A read-only home is survivable: settings stop persisting, which
            # is what happened before this module existed. It must be said out
            # loud rather than swallowed, because the symptom otherwise is
            # "chimol forgets things" with nothing anywhere to explain it.
            logger.warning("chimol cannot create %s; settings will not persist", path)
    return path


def settings_path(name: str, create: bool = False) -> Path:
    """Return the full path of one settings file.

    Parameters
    ----------
    name : str
        A file name, e.g. ``"chimol_display.json"``.
    create : bool, optional
        Create the containing directory. Pass ``True`` when about to write.

    Returns
    -------
    pathlib.Path
    """
    return settings_dir(create=create) / str(name)
