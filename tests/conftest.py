"""Every test reads the shipped display configuration, never the developer's.

The display config is loaded when :mod:`chimol.core.settings.config` is first
imported, from ``CHIMOL_SETTINGS_DIR`` or the user's ``~/.chimol``. Test modules
set that variable in their fixtures with ``os.environ.setdefault`` -- which is
too late as soon as any earlier test has imported chimol: the whole suite then
renders with the developer's own settings. A ``balls.radius_multiplier`` of
0.25 in one such file made five picture tests fail in the suite and pass alone.
Set here, before collection imports anything.
"""
from __future__ import annotations

import os
import tempfile

_SETTINGS = tempfile.mkdtemp(prefix="chimol-test-settings-")
os.environ["CHIMOL_SETTINGS_DIR"] = _SETTINGS


import copy  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_display_config():
    """The display config is process-wide: undo whatever a test `set`.

    A demo run in one test (the NPC demo sets ``sphere_scale, 0.25``) otherwise
    shrinks every sphere in every later test of the run. Restored in place --
    modules hold its sections by name, so the dicts must stay the same objects.
    """
    from chimol.core.settings import config

    before = copy.deepcopy(dict(config._DISPLAY_CONFIG))
    yield
    config._merge_in_place(config._DISPLAY_CONFIG, before)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Demo data git does not carry: a fresh clone skips what needs it, CI fetches it."""
    try:
        return (yield)
    except FileNotFoundError as exc:
        import json
        from pathlib import Path

        registry = Path(__file__).parents[1] / "chimol" / "data" / "registry.json"
        name = Path(str(exc.filename or "")).name
        if os.environ.get("CI") or name not in {Path(key).name for key in json.loads(registry.read_text())}:
            raise
        pytest.skip(f"{name} is not here: python tools/data_registry.py --fetch")
