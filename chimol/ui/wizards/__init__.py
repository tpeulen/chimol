"""The core wizard: measurement. Everything else is a plugin.

Importing this package registers what it holds in
:data:`chimol.ui.wizards.base.WIZARDS`. It used to import ``mutagenesis`` too,
which is now :mod:`chimol.plugins.mutagenesis` -- a wizard, its rotamers, its
library and its command in one directory instead of five.
"""
from . import measurement  # noqa: F401 - registration

__all__ = ["measurement"]
