"""chimol's translation domain on :mod:`emtk.i18n`.

chimol owns no translation machinery: catalogues, the active language and the
lookup are emtk's, and the host decides the language (ChiSurf passes its own;
the standalone viewer takes ``--lang``, ``EMTK_LANG`` or the OS locale, see
:mod:`chimol.__main__`). This module only names chimol's *domain* and registers
its catalogues (``chimol/locales``) the first time any chimol text is looked up.

What is translated is display text -- menu titles, button labels, notes,
feedback. What is not: PyMOL command names and their arguments (they are a
language of their own), object and selection names, and any string used as an
identity (a menu path, a window key, a setting name). Translate where the text
is *shown*, never where it is stored, so a translated label never becomes a key.

Re-extract after changing text (one call to ``emtk.i18n.extract``, plus the
JSON data files and ``@command`` summaries chimol declares)::

    python tools/i18n_extract.py
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from emtk import i18n as _i18n

#: The catalogue domain every chimol string is looked up in.
DOMAIN = "chimol"

#: Where the ``.ts`` catalogues live (one per language).
CATALOGUES = Path(__file__).resolve().parent / "locales"

_i18n.add_catalogue(DOMAIN, CATALOGUES)

#: ``tr(source)`` in chimol's domain -- the only call chimol code makes.
tr = partial(_i18n.tr, domain=DOMAIN)

#: ``mark(source)``: declare a string for extraction where it is defined, and
#: translate it with :func:`tr` where it is shown.
mark = _i18n.mark

__all__ = ["CATALOGUES", "DOMAIN", "mark", "tr"]
