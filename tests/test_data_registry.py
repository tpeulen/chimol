"""The data files git does not carry, and the fetch that brings them back.

Three things are checked, and the first is the one that matters: **no large
file may be committed**. The registry, the ignore list and the fetch have to
agree, or a clone either carries twenty megabytes it should not or misses a
file no demo can run without.

Offline, all of it: the fetch is exercised against a ``file://`` host built in
a temporary directory, which is the same code path an ``https://`` host takes.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess

import pytest

import tools.data_registry as reg
from chimol.plugins.demos import fetch as fetcher

ROOT = pathlib.Path(reg.ROOT)
DATA = pathlib.Path(reg.DATA)


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _clear_registry_cache():
    """The module reads the registry once; a test that repoints the host has
    to start from a clean read, and must not leave its own reading behind."""
    fetcher._REGISTRY_CACHE = None
    yield
    fetcher._REGISTRY_CACHE = None


def test_the_registry_describes_real_files():
    registry = json.loads((DATA / "registry.json").read_text())
    assert registry, "chimol/data/registry.json is empty"
    for key, entry in registry.items():
        assert not key.startswith("/") and ".." not in key.split("/"), key
        assert len(entry["sha256"]) == 64 and int(entry["bytes"]) > 0, key
    # one base name per entry: a demo names a file, not a path
    stems = [k.rsplit("/", 1)[-1] for k in registry]
    assert len(stems) == len(set(stems)), f"two recorded files share a name: {stems}"


def test_every_large_data_file_is_registered_and_ignored():
    """The point of the arrangement: nothing big reaches a commit."""
    registry = json.loads((DATA / "registry.json").read_text())
    big = [p for p in reg.large_files()]
    for path in big:
        key = reg.key_of(path)
        assert key in registry, (
            f"{key} is {path.stat().st_size / 1e6:.1f} MB and unrecorded; "
            "run python tools/data_registry.py")
    # git must refuse to track them, and must not be tracking them already
    for key in registry:
        rel = (DATA / key).relative_to(ROOT).as_posix()
        ignored = subprocess.run(["git", "check-ignore", "-q", rel], cwd=ROOT, check=False)
        assert ignored.returncode == 0, f"{rel} is not in .gitignore"
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel],
                                 cwd=ROOT, capture_output=True, check=False)
        assert tracked.returncode != 0, f"{rel} is committed; it should be fetched"


def test_large_files_committed_on_purpose_stay_under_their_caps():
    """The one exception to the rule above is named, capped and not ignored."""
    for key, cap in reg.SHIPPED_LARGE.items():
        path = DATA / key
        assert path.is_file(), f"{key} is listed as shipped and is not here"
        assert path.stat().st_size <= cap, f"{key} is {path.stat().st_size:,} bytes, over {cap:,}"
        rel = path.relative_to(ROOT).as_posix()
        ignored = subprocess.run(["git", "check-ignore", "-q", rel], cwd=ROOT, check=False)
        assert ignored.returncode != 0, f"{rel} is shipped but ignored"
        assert key not in json.loads((DATA / "registry.json").read_text()), key


def test_the_checkout_matches_the_registry():
    """Whatever recorded files are here must be the recorded bytes."""
    assert reg.verify(quiet=True) == 0


def _fake_host(tmp_path: pathlib.Path, key: str, payload: bytes) -> str:
    """A ``file://`` download host carrying one file under its registry key."""
    host = tmp_path / "host"
    (host / key).parent.mkdir(parents=True, exist_ok=True)
    (host / key).write_bytes(payload)
    return host.resolve().as_uri() + "/"


def test_a_recorded_file_is_fetched_and_checked(tmp_path, monkeypatch):
    registry = json.loads((DATA / "registry.json").read_text())
    key, entry = sorted(registry.items(), key=lambda kv: kv[1]["bytes"])[0]
    source = DATA / key
    if not source.is_file():
        pytest.skip(f"{key} is not in this checkout; nothing to serve")

    monkeypatch.setattr(fetcher, "DATA_URL", _fake_host(tmp_path, key, source.read_bytes()))
    monkeypatch.setenv("CHIMOL_DEMO_CACHE", str(tmp_path / "cache"))

    name = key.rsplit("/", 1)[-1]
    assert fetcher.registry_key(name) == key
    assert fetcher.url_for(name).endswith(key)

    got = fetcher.fetch(name, quiet=True)
    assert got is not None and got.is_file()
    assert sha256(got) == entry["sha256"]
    assert got.stat().st_size == entry["bytes"]

    # a second call is the cache, not the host: break the host and ask again
    shutil.rmtree(tmp_path / "host")
    assert fetcher.fetch(name, quiet=True) == got


def test_a_download_that_does_not_match_the_registry_is_refused(tmp_path, monkeypatch):
    registry = json.loads((DATA / "registry.json").read_text())
    key = sorted(registry, key=lambda k: registry[k]["bytes"])[0]
    monkeypatch.setattr(fetcher, "DATA_URL", _fake_host(tmp_path, key, b"not the file"))
    cache = tmp_path / "cache"
    monkeypatch.setenv("CHIMOL_DEMO_CACHE", str(cache))

    name = key.rsplit("/", 1)[-1]
    assert fetcher.fetch(name, quiet=True) is None
    # and nothing was left behind for the next run to trust
    assert not (cache / name).exists()


def test_a_cached_copy_that_stopped_matching_is_replaced(tmp_path, monkeypatch):
    registry = json.loads((DATA / "registry.json").read_text())
    key, entry = sorted(registry.items(), key=lambda kv: kv[1]["bytes"])[0]
    source = DATA / key
    if not source.is_file():
        pytest.skip(f"{key} is not in this checkout; nothing to serve")
    name = key.rsplit("/", 1)[-1]
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / name).write_bytes(b"a stale mirror left this here")

    monkeypatch.setattr(fetcher, "DATA_URL", _fake_host(tmp_path, key, source.read_bytes()))
    monkeypatch.setenv("CHIMOL_DEMO_CACHE", str(cache))
    got = fetcher.fetch(name, quiet=True)
    assert got is not None and sha256(got) == entry["sha256"]


def test_fetch_through_a_cache_directory(tmp_path, monkeypatch):
    """What CI does: a directory kept between runs, so the host is touched once."""
    registry = json.loads((DATA / "registry.json").read_text())
    key, entry = sorted(registry.items(), key=lambda kv: kv[1]["bytes"])[0]
    source = DATA / key
    if not source.is_file():
        pytest.skip(f"{key} is not in this checkout; nothing to serve")
    monkeypatch.setattr(fetcher, "DATA_URL", _fake_host(tmp_path, key, source.read_bytes()))
    cache = tmp_path / "ci-cache"

    got = fetcher.fetch_registry_file(key, cache=str(cache), quiet=True)
    assert got is not None and sha256(got) == entry["sha256"]
    assert got.parent == cache

    shutil.rmtree(tmp_path / "host")          # the host is gone; the cache answers
    again = fetcher.fetch_registry_file(key, cache=str(cache), quiet=True)
    assert again == got


def test_an_unknown_name_is_not_guessed_at():
    assert fetcher.registry_key("no_such_file.pto") is None
    assert fetcher.url_for("no_such_file.pto") is None


def test_generated_material_and_downloads_share_the_overridden_cache(tmp_path, monkeypatch):
    """Built containers follow ``CHIMOL_DEMO_CACHE`` as downloads do.

    Only the download half honoured it, so a test run -- whose settings
    directory is a throwaway -- rebuilt every demo container, minutes apiece,
    while the models they are built from sat in the override directory.
    """
    from chimol.plugins.demos import material

    monkeypatch.setenv("CHIMOL_DEMO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    assert material.cache_dir() == tmp_path / "cache"
    assert fetcher.cache_dir() == material.cache_dir()
