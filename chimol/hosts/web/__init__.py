"""The browser target: chimol as an emtk app in a page.

There is no renderer here and no loader. chimol's engine is WGSL shaders and
the Python that hands them to a driver, and the browser runs *that* -- through
Pyodide, with :mod:`emtk.gpu.browser` in place of ``wgpu-py``. The page, the
loader and the dev server are :mod:`emtk.web`'s; this package holds chimol's
half: :mod:`.page` (the viewer as an :class:`emtk.app.Surface`) and
:mod:`.serve` (what the page ships).
"""
from __future__ import annotations

__all__: list[str] = []
