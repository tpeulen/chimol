"""`fetch shareloc-…` and `fetch AF-…` ask the repository which file belongs to the entry.

They asked with `urllib`, which a page cannot use (no sockets). ShareLoc then took the address of
the record's file *list*, stored that list as the data, and every later `fetch` of the entry ended
in "File is not a zip file"; so it did on the desktop after one interrupted request.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("emtk")

from chimol.commands.builtin import loader
from chimol.io import net

RECORD = {"files": [
    {"key": "preview.png", "size": 9, "links": {"self": "https://zenodo.org/a/preview.png"}},
    {"key": "table.csv", "size": 900, "links": {"self": "https://zenodo.org/a/table.csv"}},
    {"key": "field.smlm", "size": 90, "links": {"self": "https://zenodo.org/a/field.smlm"}},
]}


@pytest.fixture()
def no_sockets(monkeypatch):
    """The host seam answers, `urllib` does not: the state of a page."""
    import urllib.request

    def refused(*args, **kwargs):
        raise OSError("no sockets here")

    monkeypatch.setattr(urllib.request, "urlopen", refused)


def test_the_file_of_a_shareloc_record(no_sockets, monkeypatch):
    monkeypatch.setattr(net, "download", lambda url, timeout=0: json.dumps(RECORD).encode())
    assert loader._shareloc_file_url("7182237") == "https://zenodo.org/a/field.smlm"


def test_the_current_file_of_an_alphafold_entry(no_sockets, monkeypatch):
    entry = [{"cifUrl": "https://alphafold.ebi.ac.uk/files/AF-P69905-F1-model_v9.cif"}]
    monkeypatch.setattr(net, "download", lambda url, timeout=0: json.dumps(entry).encode())
    assert loader._alphafold_url("P69905") == entry[0]["cifUrl"]


@pytest.mark.parametrize("answer, said", [
    (OSError("the line is down"), "could not reach"),
    (json.dumps({"files": RECORD["files"][:1]}).encode(), "has no entry"),
])
def test_without_an_address_nothing_is_stored(monkeypatch, tmp_path, answer, said):
    def download(url, timeout=0):
        assert url == "https://zenodo.org/api/records/7182237", "an address nobody named was asked"
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(net, "download", download)
    monkeypatch.setattr(loader, "_download_dir", lambda: tmp_path)
    from chimol.hosts.native.app import ChimolApp

    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # no WebGPU adapter on this machine
        pytest.skip(str(exc))
    errors: list[str] = []
    app.cmd.set_error_callback(errors.append)
    app.cmd.do("fetch shareloc-7182237, field")
    app.close()
    assert len(errors) == 1 and said in errors[0] and "ShareLoc" in errors[0], errors
    assert not list(tmp_path.glob("chimol_*"))
