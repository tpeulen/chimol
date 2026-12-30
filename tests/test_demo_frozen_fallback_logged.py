"""A demo that falls back to its frozen copy says why.

When generating a demo's material fails (the simulator does not import, the
run failed), ``resolve_structure`` serves a frozen copy of one run instead.
That substitution used to be silent; it must log the reason.
"""

from __future__ import annotations

import logging
import pathlib

from chimol.plugins.demos import material


def test_the_frozen_fallback_is_logged(monkeypatch, tmp_path, caplog):
    from chimol.plugins.demos import catalog

    def unavailable(name):
        raise material.DemoDataUnavailable("the simulator is not importable")

    frozen = tmp_path / "biofilm_growth.rmf.npz"
    frozen.write_bytes(b"")
    monkeypatch.setattr(catalog, "_data_dirs", lambda: [])
    monkeypatch.setattr(material, "generated_demo_path", unavailable)
    monkeypatch.setattr(catalog, "_frozen_copy", lambda name: frozen)
    with caplog.at_level(logging.WARNING, logger=catalog.__name__):
        resolved = catalog.resolve_structure("biofilm_growth.rmf")
    assert pathlib.Path(resolved) == frozen
    assert "frozen copy" in caplog.text and "not importable" in caplog.text
