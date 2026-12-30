"""Which of emtk's themes ChiMOL's interface has.

A theme (:mod:`emtk.theme`) belongs to the whole process, so who opens the window chooses it:

* ChiMOL's own window and its page in the browser call :func:`start` before their first layout.
  It takes the theme of the setting ``internal_gui_theme``; ``auto``, its default, is emtk's
  default theme or the one the environment variable ``EMTK_THEME`` names. The variable is for
  one run and goes before the setting, until the setting is changed.
* Inside a program that has applied a theme (ChiSurf), ChiMOL looks like that program. The
  setting does nothing there.

:func:`follow_setting` runs with every frame, so a change of the setting is seen at once.
Drawn parts that are kept from frame to frame carry :func:`look_key` in their key.
"""
from __future__ import annotations

import logging
import os

from emtk import fonts, theme

__all__ = ["AUTO", "follow_setting", "look_key", "start"]

logger = logging.getLogger(__name__)

#: The value of the setting that leaves the choice to emtk.
AUTO = "auto"

_revision = 0
#: Whether the theme in effect was applied by this module, and whether it is applying one now.
_ours = False
_applying = False
#: The theme ``auto`` stands for, and the value of the setting that was followed last.
_start: str | None = None
_followed = AUTO


def _changed(_name: str) -> None:
    """A theme was applied, by whomever: what is drawn is out of date."""
    global _revision, _ours
    _revision += 1
    _ours = _applying


theme.on_change(_changed)


def look_key() -> tuple:
    """What the look of a drawn part depends on: compare it to know whether to draw again."""
    return (theme.current_theme(), _revision, fonts.generation())


def _setting() -> str:
    from ..core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

    section = _DISPLAY_CONFIG.get("layout")
    value = section.get("theme") if isinstance(section, dict) else None
    return str(value or AUTO).strip().lower()


def _apply(change) -> None:
    global _applying
    _applying = True
    try:
        change()
    finally:
        _applying = False


def start() -> str:
    """Give a window of ChiMOL's own its theme; returns the name of the one in effect.

    Does nothing when a theme was applied before: the program around ChiMOL has chosen.
    """
    global _start, _followed
    _apply(theme.apply_default)
    if _ours:
        if _start is None:
            _start = theme.current_theme()
            if os.environ.get(theme.ENV, "").strip() in theme.THEMES:
                _followed = _setting()
        follow_setting()
    return theme.current_theme()


def follow_setting() -> None:
    """Apply the theme of the setting when it has changed and the look is ChiMOL's to choose."""
    global _followed
    if not _ours:
        return
    wanted = _setting()
    if wanted == _followed:
        return
    _followed = wanted
    name = _start if wanted == AUTO else wanted
    if name not in theme.THEMES:
        logger.warning("chimol: there is no theme %r (%s)", name, ", ".join(theme.THEMES))
    elif name != theme.current_theme():
        _apply(lambda: theme.apply_theme(name))
