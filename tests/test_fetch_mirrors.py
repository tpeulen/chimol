"""A database that cannot be reached is asked for at its mirror (EMDB was down on 2026-12-30)."""

import urllib.error

import pytest

from chimol.commands.builtin import loader
from chimol.io import net


def test_the_mirror_answers_when_the_first_server_does_not(monkeypatch):
    asked = []

    def download(url, timeout):
        asked.append(url)
        if url == "a":
            raise OSError("a is down")
        return b"map"

    monkeypatch.setattr(net, "download", download)
    assert loader._download_from(["a", "b", "c"], timeout=1) == b"map"
    assert asked == ["a", "b"]


def test_a_missing_entry_is_not_asked_for_twice(monkeypatch):
    asked = []

    def download(url, timeout):
        asked.append(url)
        raise urllib.error.HTTPError(url, 404, "not found", None, None)

    monkeypatch.setattr(net, "download", download)
    with pytest.raises(urllib.error.HTTPError):
        loader._download_from(["a", "b"], timeout=1)
    assert asked == ["a"]


def test_the_error_is_that_of_the_first_server(monkeypatch):
    def download(url, timeout):
        raise OSError(f"{url} is down")

    monkeypatch.setattr(net, "download", download)
    with pytest.raises(OSError, match="a is down"):
        loader._download_from(["a", "b"], timeout=1)


def test_emdb_has_a_mirror():
    spec = loader.LoaderCommands.REPOSITORIES["emdb"]
    assert len({url.split("/")[2] for url in (spec["url"], *spec["mirrors"])}) == 2
