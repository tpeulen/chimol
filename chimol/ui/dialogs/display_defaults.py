"""Ask whether to take the shipped display defaults, once per start.

The settings file is the user's, so it is never rewritten behind their back --
but it also must not strand them. A default that moved twice inside one
released version left copies holding a value nobody intended and no migration
could name, and the only symptom was that the viewer looked wrong in a way the
person reporting it could not have diagnosed. Comparing against the package
says what actually differs, whatever the version stamp claims.

Declining is remembered only if asked for: the tick box writes the preference,
and the Settings panel turns it back on. The question is an in-viewport
:mod:`~chimol.ui.dialogs.choice` window, so every host asks it the same way.
"""

from __future__ import annotations

import logging
from typing import Callable

from chimol.i18n import tr

from .choice import Answer, ChoiceDialog, open_choice_dialog

__all__ = ["WINDOW_KEY", "offer_package_display_defaults", "apply_answer"]

logger = logging.getLogger(__name__)

#: The question window's key on the chrome.
WINDOW_KEY = "display_defaults"


def _plural(count: int, one: str, many: str) -> str:
    return (one if count == 1 else many).format(count=count)


def apply_answer(answer: Answer, differences: dict,
                 on_status: Callable[[str], None] | None = None) -> list[str]:
    """Do what *answer* says: remember the tick box, adopt the values on "update".

    Parameters
    ----------
    answer : Answer
        The question's answer.
    differences : dict
        ``{name: (yours, shipped)}`` as :func:`diff_against_package` returned it.
    on_status : callable, optional
        ``(message) -> None``: where "Adopted N display defaults" is said.

    Returns
    -------
    list of str
        The names adopted (empty unless the answer was "update").
    """
    from chimol.core.settings import config

    if answer.checked:
        config.set_update_prompt_enabled(False)
    if answer.key != "update":
        return []
    adopted = config.adopt_package_values(differences)
    if adopted:
        config.reload_display_config()
        if on_status is not None:
            on_status(_plural(
                len(adopted),
                tr("Adopted {count} display default from this version"),
                tr("Adopted {count} display defaults from this version"),
            ))
    return adopted


def offer_package_display_defaults(
    gui, *, on_status: Callable[[str], None] | None = None,
    view_width: float | None = None,
) -> ChoiceDialog | None:
    """Open the question on *gui* when the settings differ from the package.

    Nothing is asked when the user opted out or nothing differs.

    Parameters
    ----------
    gui : chimol.ui.gui.InternalGui
        The chrome to ask on.
    on_status : callable, optional
        Where the outcome is said (the chrome's status line by default).
    view_width : float, optional
        The viewport width to centre the window in (see :func:`open_choice_dialog`).

    Returns
    -------
    ChoiceDialog or None
        The question now showing, or ``None`` when there is nothing to ask.
    """
    from chimol.core.settings import config

    try:
        if not config.get_update_prompt_enabled():
            return None
        differences = config.diff_against_package()
    except Exception:  # noqa: BLE001 - a broken file is reported elsewhere; do not ask about it
        logger.debug("Could not compare the display config with the package", exc_info=True)
        return None
    if not differences:
        return None

    if on_status is None:
        def on_status(message: str) -> None:
            try:
                gui.status_text = message
            except Exception:  # noqa: BLE001 - a chrome without a status line
                logger.info("%s", message)

    count = len(differences)
    # ASCII arrow: the chrome's glyph atlas draws a glyph it lacks as nothing.
    listed = "\n".join(
        f"{name}: {yours!r} -> {shipped!r}"
        for name, (yours, shipped) in sorted(differences.items())
    )
    return open_choice_dialog(
        gui,
        tr("ChiMOL display settings"),
        _plural(
            count,
            tr("{count} display setting differs from the one this version ships with."),
            tr("{count} display settings differ from the ones this version ships with."),
        ),
        {"update": tr("Use the new defaults"), "keep": tr("Keep mine")},
        key=WINDOW_KEY,
        view_width=view_width,
        default="keep",
        informative=tr(
            "Settings you changed on purpose are worth keeping. These are "
            "listed under Show details so you can tell which is which."
        ),
        detail=listed,
        checkbox=tr("Don't ask again"),
        on_answer=lambda answer: apply_answer(answer, differences, on_status),
    )
