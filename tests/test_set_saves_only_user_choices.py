"""`set` saves what the user chose, not what a demo or a preset chose for them.

`set` autosaves to ``chimol_display.json``: a setting the user changed is a
preference. Demos and presets set things too -- the NPC demo and the
ball-and-stick preset both run ``set sphere_scale, 0.25`` -- and those were
saved as if typed, so one run of the demo shrank every later session's spheres
to a quarter. Only a `set` at the top of the command stack is saved now.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("wgpu")


def _saved_scale():
    from chimol.core.settings.dirs import settings_dir

    path = settings_dir() / "chimol_display.json"
    return json.loads(path.read_text())["balls"]["radius_multiplier"]


@pytest.fixture
def app():
    from chimol.core.settings import registry as settings
    from chimol.core.settings.config import save_user_display_config
    from chimol.hosts.native.app import ChimolApp

    before = settings.get_setting("sphere_scale")
    application = ChimolApp(size=(160, 120), backend="offscreen")
    application.renderer._internal_gui._persist_enabled = False
    yield application
    application.close()
    settings.set_setting("sphere_scale", before)
    save_user_display_config()


def test_a_typed_set_is_saved(app):
    app.cmd.do("set sphere_scale, 0.4")
    assert _saved_scale() == pytest.approx(0.4)


def test_a_presets_set_is_for_this_session_only(app):
    from chimol.core.settings import registry as settings

    app.cmd.do("set sphere_scale, 0.9")
    assert _saved_scale() == pytest.approx(0.9)
    app.cmd.do("preset ball_and_stick")
    assert settings.get_setting("sphere_scale") == pytest.approx(0.25)  # applied
    assert _saved_scale() == pytest.approx(0.9)  # not saved


def test_a_command_run_by_another_command_is_not_saved(app):
    app.cmd.do("set sphere_scale, 0.9")
    app.cmd.do("alias shrink, set sphere_scale, 0.3")
    app.cmd.do("shrink")
    assert _saved_scale() == pytest.approx(0.9)
