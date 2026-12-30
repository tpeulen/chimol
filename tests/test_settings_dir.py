"""Settings-directory injection must update already-loaded configuration."""

from __future__ import annotations

import copy
import json


def test_late_host_injection_reloads_display_config(tmp_path, monkeypatch):
    """An early chimol import must not strand a host on standalone settings."""
    from chimol.core.settings import config, dirs

    standalone = tmp_path / "standalone"
    host = tmp_path / "host"
    standalone.mkdir()
    host.mkdir()
    (standalone / "chimol_display.json").write_text(
        json.dumps({"layout": {"show_menubar": False}}), encoding="utf-8"
    )
    (host / "chimol_display.json").write_text(
        json.dumps({"layout": {"show_menubar": True}}), encoding="utf-8"
    )

    original_dir = dirs.injected_settings_dir()
    original_config = copy.deepcopy(config._DISPLAY_CONFIG)
    monkeypatch.delenv(dirs.ENV_VAR, raising=False)
    try:
        dirs.set_settings_dir(standalone)
        assert config._DISPLAY_CONFIG["layout"]["show_menubar"] is False

        # This is ChiSurf's real import order when another module has already
        # imported chimol before the plugin package injects ~/.chisurf.
        dirs.set_settings_dir(host)

        assert dirs.settings_dir() == host
        assert config._DISPLAY_CONFIG["layout"]["show_menubar"] is True
    finally:
        dirs.set_settings_dir(original_dir)
        config._DISPLAY_CONFIG.clear()
        config._DISPLAY_CONFIG.update(original_config)
