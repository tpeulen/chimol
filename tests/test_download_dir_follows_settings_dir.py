"""Fetched entries land under CHISURF_SETTINGS_DIR when it is set (a test session's own folder)."""

from __future__ import annotations

from chimol.commands.builtin.loader import _download_dir


def test_the_fetch_cache_follows_the_settings_override(tmp_path, monkeypatch):
    monkeypatch.setenv("CHISURF_SETTINGS_DIR", str(tmp_path))
    assert _download_dir() == tmp_path / "structures" / "chimol"
    assert _download_dir().is_dir()


def test_without_the_override_it_is_the_users_chisurf_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("CHISURF_SETTINGS_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what Windows asks
    assert _download_dir() == tmp_path / ".chisurf" / "structures" / "chimol"
