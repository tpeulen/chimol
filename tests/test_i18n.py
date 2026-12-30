"""chimol speaks German and French: every display string reaches a catalogue.

chimol owns no translation machinery -- it is a domain (``"chimol"``) on
:mod:`emtk.i18n`. These guards hold the three ends of that together:

* no literal reaches a display sink without ``tr()`` (the toolkit's widget
  sinks, and chimol's own: the command feedback, the info panel, the status
  line and the chrome painter);
* the catalogues are current -- re-extracting finds nothing they lack -- and
  every entry is translated, with its ``{placeholders}`` intact;
* the language is the host's: switching :mod:`emtk.i18n` switches chimol.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

emtk_i18n = pytest.importorskip("emtk.i18n")
from emtk.i18n.catalogue import read_messages  # noqa: E402
from emtk.i18n.testing import untranslated_literals  # noqa: E402

from chimol.i18n import CATALOGUES, DOMAIN, tr  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1] / "chimol"
LANGUAGES = ("de", "fr")

#: chimol's own display sinks: the argument index that is shown.
CHIMOL_SINKS = {
    "_emit_message": 0,          # a command's feedback line
    "_emit_error": 0,            # a command's error line
    "report_status": 0,          # the host's status bar
    "_show_in_info_panel": 0,    # the info overlay (help, keys, log)
    "_show_listing_in_info_panel": 0,
    "set_system_info_text": 0,
    "text": 5,                   # the chrome painter: p.text(x, y, w, h, align, string, ...)
}
CHIMOL_RECEIVERS = {"self", "p", "painter", "viewer", "cmd", "self._cmd", "self.cmd"}

_PLACEHOLDER = re.compile(r"\{[^{}]*\}")


def test_no_literal_reaches_a_toolkit_widget_untranslated():
    """``im.text("Open")`` and friends anywhere in chimol go through ``tr()``."""
    found = untranslated_literals(PACKAGE)
    assert not found, "\n".join(f.key for f in found)


def test_no_literal_reaches_a_chimol_sink_untranslated():
    """Command feedback, info panel, status line and painted chrome go through ``tr()``."""
    found = untranslated_literals(PACKAGE, sinks=CHIMOL_SINKS, keywords=(),
                                  receivers=CHIMOL_RECEIVERS)
    assert not found, "\n".join(f.key for f in found)


@pytest.mark.parametrize("language", LANGUAGES)
def test_catalogue_is_complete_and_current(language):
    """Every message is translated, none is stale, and placeholders survive."""
    path = CATALOGUES / f"{DOMAIN}_{language}.ts"
    assert path.is_file(), f"missing catalogue {path}"
    _, messages = read_messages(path)
    live = [m for m in messages if m.status not in ("obsolete", "vanished")]
    assert len(live) > 1000, "the catalogue collapsed"
    unfinished = [m.source for m in live if m.status == "unfinished" or not m.translation]
    assert not unfinished, f"{len(unfinished)} untranslated, e.g. {unfinished[:5]}"
    broken = [
        (m.source, m.translation) for m in live
        if sorted(_PLACEHOLDER.findall(m.source)) != sorted(_PLACEHOLDER.findall(m.translation))
    ]
    assert not broken, f"placeholders changed: {broken[:5]}"


def test_extraction_finds_nothing_the_catalogue_lacks():
    """A string added to the code without re-extracting fails here, not in German."""
    from tools.i18n_extract import collect_all  # noqa: PLC0415

    wanted = {source for (_context, source) in collect_all()}
    _, messages = read_messages(CATALOGUES / f"{DOMAIN}_de.ts")
    have = {m.source for m in messages if m.status not in ("obsolete", "vanished")}
    missing = sorted(wanted - have)
    assert not missing, f"re-run tools/i18n_extract.py: {missing[:10]}"


@pytest.fixture
def language():
    before = emtk_i18n.language()
    yield emtk_i18n.set_language
    emtk_i18n.set_language(before)


def test_language_follows_emtk(language):
    """The host chooses the language; chimol's lookups follow at once."""
    language("de")
    assert tr("Display") == "Anzeige"
    language("fr")
    assert tr("Display") == "Affichage"
    language("en")
    assert tr("Display") == "Display"


def test_commands_stay_pymol_and_their_help_is_translated(language):
    """The command language is untouched; what ``help`` says about it is not.

    Names and arguments never pass through ``tr()`` -- a script runs the same
    in every language -- while a command's summary (its docstring's first
    line, collected by the extractor) reads in the user's language.
    """
    from chimol.commands import Cmd  # noqa: PLC0415
    from chimol.commands.registry import collect_commands, translated_summary  # noqa: PLC0415

    registry = collect_commands(Cmd())
    language("en")
    names = sorted(registry.names())
    summary = translated_summary(registry.resolve("zoom").doc)
    language("de")
    assert sorted(registry.names()) == names
    assert {"zoom", "show", "color", "load", "fetch"} <= set(names)
    german = translated_summary(registry.resolve("zoom").doc)
    assert german and german != summary
