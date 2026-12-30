"""A container written by an older format is rebuilt, not opened.

The demo cache is one of the data directories `resolve_structure` searches, so
it returned a cached `.chm.pto` simply because it existed -- before the step
that checks whether generated material is still current. After the v7 format
change, `stream postsynmushroom.chm.pto` announced "Building ... the format
changed" and then opened the v6 file and failed with ".chm version 6 != 7".
"""
from __future__ import annotations

from chimol.plugins.demos import catalog, material

NAME = "postsynmushroom.chm.pto"


def test_a_stale_cached_container_goes_to_its_builder(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    stale = cache / NAME
    stale.write_bytes(b"old format")
    built = []

    def fake_builder(destination):
        built.append(destination)
        destination.write_bytes(b"new format")
        return destination

    monkeypatch.setattr(catalog, "_data_dirs", lambda: [tmp_path / "shipped", cache])
    monkeypatch.setattr(material, "cache_dir", lambda: cache)
    monkeypatch.setitem(material.GENERATED_DEMO_DATA, NAME, fake_builder)
    monkeypatch.setitem(material.GENERATED_DEMO_VALID, NAME,
                        lambda path: path.read_bytes() == b"new format")

    assert catalog.resolve_structure(NAME) == str(stale)
    assert built == [stale]
    assert stale.read_bytes() == b"new format"


def test_a_current_cached_container_is_not_rebuilt(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / NAME).write_bytes(b"new format")

    def must_not_build(destination):
        raise AssertionError("a current container was rebuilt")

    monkeypatch.setattr(catalog, "_data_dirs", lambda: [cache])
    monkeypatch.setattr(material, "cache_dir", lambda: cache)
    monkeypatch.setitem(material.GENERATED_DEMO_DATA, NAME, must_not_build)
    monkeypatch.setitem(material.GENERATED_DEMO_VALID, NAME,
                        lambda path: path.read_bytes() == b"new format")

    assert catalog.resolve_structure(NAME) == str(cache / NAME)
