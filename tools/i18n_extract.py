"""Re-extract chimol's translatable strings into ``chimol/locales``.

    python tools/i18n_extract.py            # de fr
    python tools/i18n_extract.py de fr es   # more languages

One call to :func:`emtk.i18n.extract.extract`; this file only *declares* what
chimol adds to emtk's defaults (``tr()``/``mark()`` literals and the
``*view.json`` specs): its own JSON data files with the keys that hold display
text, and the ``@command`` docstring summaries the ``help`` listing shows.
Existing translations are merged, never lost; new strings arrive
``unfinished`` and :mod:`tests.test_i18n` fails until they are translated.
"""
from __future__ import annotations

import sys
from pathlib import Path

from emtk.i18n.extract import collect, extract

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "chimol"
DOMAIN = "chimol"
OUT = PACKAGE / "locales"
LANGUAGES = ("de", "fr")

#: chimol's JSON data files and the keys holding display text. Identities
#: (``command``, ``key``, ``commands``, ``target``, ``expect``) stay out.
EXTRA_SPECS = {
    "ui/data/menus.json": ("label", "note", "prompt", "file_prompt", "menu_bar"),
    "ui/data/presets.json": ("title", "description"),
    "data/tours/*.json": ("title", "text", "hint"),
}

#: Decorators whose functions' docstring summary is shown as help text.
DOCSTRINGS_OF = ("command",)


def collect_all():
    """``{(context, source): locations}`` of everything chimol translates."""
    return collect(PACKAGE, DOMAIN, extra_specs=EXTRA_SPECS, docstrings_of=DOCSTRINGS_OF)


def main(argv: list[str] | None = None) -> int:
    """Merge a fresh extraction into each language's ``.ts`` catalogue."""
    languages = tuple(argv if argv else LANGUAGES)
    written = extract(PACKAGE, DOMAIN, languages, OUT,
                      extra_specs=EXTRA_SPECS, docstrings_of=DOCSTRINGS_OF)
    for code, path in written.items():
        print(f"{code}: {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
