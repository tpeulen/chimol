"""The page's archive carries every registry file a shipped demo names.

``hgbp1_transition.dcd`` left the checkout for the download host
(``chimol/data/registry.json``), and the page -- no sockets, no CORS header on
the host -- could no longer reach it: ``demo trajectory`` failed with
``[Errno 44] No such file or directory``. The packer now takes such files from
the checkout or the demo cache, checked against their sums, and refuses to
build without them.

The first three tests run offline against a fake registry; the last two use
the real files and skip where this machine has never fetched them.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import zipfile

import pytest

from chimol.hosts.web import serve
from chimol.plugins.demos import fetch as fetcher

DCD = "hgbp1_transition.dcd"


@pytest.fixture
def fake_registry(tmp_path, monkeypatch):
    """A registry with one recorded DCD and an empty demo cache."""
    payload = b"not really a trajectory, but recorded" * 100
    entry = {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
    monkeypatch.setattr(fetcher, "_REGISTRY_CACHE", {f"demos/{DCD}": entry})
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("CHIMOL_DEMO_CACHE", str(cache))
    yield cache, payload
    fetcher._REGISTRY_CACHE = None


def test_the_built_zip_carries_a_cached_registry_file(fake_registry, tmp_path):
    cache, payload = fake_registry
    (cache / DCD).write_bytes(payload)
    zip_path = serve.pack(tmp_path / "app.zip")
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.read(f"chimol/data/demos/{DCD}") == payload


def test_a_missing_registry_file_stops_the_build(fake_registry, tmp_path):
    with pytest.raises(serve.MissingDemoData, match=r"hgbp1_transition\.dcd.*trajectory"):
        serve.pack(tmp_path / "app.zip")
    assert not (tmp_path / "app.zip").exists()


def test_a_cached_copy_that_does_not_match_stops_the_build(fake_registry, tmp_path):
    cache, payload = fake_registry
    (cache / DCD).write_bytes(payload[:-1] + b"X")
    with pytest.raises(serve.MissingDemoData, match="does not match"):
        serve.pack(tmp_path / "app.zip")


def _real_files_or_skip() -> dict:
    fetcher._REGISTRY_CACHE = None
    try:
        return serve.registry_demo_files()
    except serve.MissingDemoData as exc:
        pytest.skip(f"the registry's demo files are not on this machine: {exc}")


def test_the_real_zip_carries_every_registry_file_a_demo_names(tmp_path):
    _real_files_or_skip()
    registry = json.loads(pathlib.Path(fetcher._REGISTRY_PATH).read_text())
    zip_path = serve.pack(tmp_path / "app.zip")
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        for key, entry in registry.items():
            stem = key.rsplit("/", 1)[-1]
            member = f"chimol/data/demos/{stem}"
            assert member in names, f"{member} is not in the page's archive"
            got = hashlib.sha256(archive.read(member)).hexdigest()
            assert got == entry["sha256"], member


_RESOLVE = """
import sys
sys.path.insert(0, sys.argv[2])
import urllib.request
def refuse(*a, **k):
    raise AssertionError("urllib was asked: " + repr(a))
urllib.request.urlopen = refuse
from chimol.plugins.demos.catalog import resolve_structure
print(resolve_structure(sys.argv[1]))
"""


def test_the_unpacked_archive_resolves_the_dcd_without_the_network(tmp_path):
    """What the page does: import chimol *from the archive* and resolve the
    demo's file, with ``urllib`` poisoned and an empty demo cache."""
    _real_files_or_skip()
    zip_path = serve.pack(tmp_path / "app.zip")
    site = tmp_path / "site"
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(site)
    env = {**os.environ, "CHIMOL_DEMO_CACHE": str(tmp_path / "empty")}
    env.pop("PYTHONPATH", None)
    out = subprocess.run([sys.executable, "-c", _RESOLVE, DCD, str(site)],
                         capture_output=True, text=True, env=env, cwd=tmp_path, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    resolved = pathlib.Path(out.stdout.strip().splitlines()[-1])
    assert resolved == site / "chimol" / "data" / "demos" / DCD
