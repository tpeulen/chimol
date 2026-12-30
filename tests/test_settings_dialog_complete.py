"""Every registered setting is a row in the settings dialog, and short lists are drop-downs.

The dialog is derived from the live display configuration, so a setting whose
path the shipped ``chimol_display.json`` does not carry has no row: the five
``nanite_*`` settings were registered, worked through ``set``, and
were missing from the dialog. The JSON and the code's fallback literal had
also drifted by 21 keys. This pins both, and that a setting with a short list
of values is offered as a choice rather than a text field to type into.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from chimol.core.settings import registry as settings
from chimol.ui.panels.settings import build_model
from emtk.widgets.settings_editor import CHOICE

SHIPPED = Path(settings.__file__).resolve().parent / "chimol_display.json"


def _rows():
    model = build_model()
    rows = getattr(model, "settings", None) or getattr(model, "rows", None)
    assert rows, "the settings model exposes no rows"
    return {row.key: row for row in rows}


def test_every_registered_setting_has_a_row():
    rows = _rows()
    by_path: dict[tuple, list[str]] = {}
    for spec in settings.iter_settings():
        by_path.setdefault(spec.path, []).append(spec.name)
    # Aliases share one config entry, and so one row.
    missing = [spec.name for spec in settings.iter_settings()
               if not any(name in rows for name in by_path[spec.path])]
    assert missing == []


def test_the_shipped_json_carries_every_registered_path():
    shipped = json.loads(SHIPPED.read_text())
    missing = []
    for spec in settings.iter_settings():
        node = shipped
        for part in spec.path:
            if not isinstance(node, dict) or part not in node:
                missing.append(".".join(spec.path))
                break
            node = node[part]
    assert missing == []


@pytest.mark.parametrize("name", ["nanite", "nanite_tau", "nanite_min_atoms",
                                  "nanite_meshes", "nanite_mesh_min_triangles"])
def test_nanite_is_in_the_dialog(name):
    assert name in _rows()


def test_a_short_list_is_a_drop_down():
    rows = _rows()
    listed = [spec for spec in settings.iter_settings() if spec.choices]
    assert len(listed) >= 10
    for spec in listed:
        row = rows.get(spec.name)
        if row is None:  # an alias of a path whose row carries another name
            continue
        assert row.kind == CHOICE, spec.name
        assert set(spec.choices) <= set(row.options), spec.name
