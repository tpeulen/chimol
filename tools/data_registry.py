#!/usr/bin/env python3
"""``chimol/data/registry.json``: the data files git does not carry.

Why
---
A repository is not a delivery mechanism for bulk data. Three of the demo
files -- a cryo-ET tomogram and a trajectory -- are 22 of the
24 megabytes under ``chimol/data``, they never change, and every clone and
every wheel would pay for them whether or not anyone opens the demo that uses
them. So they live on the download host and arrive on first use, checked
against the sums recorded here.

This is the same arrangement the mesoscale sources already have
(``chimol/plugins/demos/fetch.py``): the difference is only that these files
are *ours*, so their sums are ours to record and to check.

Using it
--------
::

    python tools/data_registry.py                 # write chimol/data/registry.json
    python tools/data_registry.py --verify        # the tree against the registry
    python tools/data_registry.py --fetch         # bring the files into the checkout
    python tools/data_registry.py --fetch --cache DIR   # via a cache (CI)
    python tools/data_registry.py --publish DIR   # stage the files for the host

The host is ``CHIMOL_DATA_URL``, by default
``https://www.peulen.xyz/downloads/chimol/``, and a registry key is the path
under it: ``demos/cryoet.tomo.pto`` is
``https://www.peulen.xyz/downloads/chimol/demos/cryoet.tomo.pto``. The local
mirror of that host is ``/Volumes/Downloads/chimol``.

``tests/test_data_registry.py`` keeps the registry, the ignore list and a
fetched tree in step, and does it offline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "chimol" / "data"
REGISTRY = DATA / "registry.json"

#: A data file at or above this size is fetched, not committed. The line is
#: arbitrary and has to be somewhere; half a megabyte keeps every script, every
#: small structure and every tour in the checkout -- what a test needs to run
#: offline -- and takes out only the three bulk files.
LARGE_BYTES = 512 * 1024

#: Where the fetched files are published. Keys are paths under it.
DATA_URL = os.environ.get("CHIMOL_DATA_URL", "https://www.peulen.xyz/downloads/chimol/")


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


#: Large files that are **committed on purpose**, each with the most it may
#: weigh. A browser page cannot fetch (no sockets; the download host sends no
#: CORS header), so material a page demo needs and the packer cannot take from
#: a fetched copy ships in the checkout. Only a frozen *result* belongs here --
#: the owner's gate for the NPC one was 5 MB.
SHIPPED_LARGE: dict[str, int] = {
    "demos/npc_integrative.frozen.npz": 5_000_000,
}


def large_files(data: pathlib.Path = DATA) -> list[pathlib.Path]:
    """Every file under ``chimol/data`` big enough to be fetched.

    Not :data:`SHIPPED_LARGE`'s files, which are committed on purpose
    (``test_data_registry.py`` holds them to their caps).
    """
    out = []
    for path in sorted(data.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.name == "registry.json":
            continue
        if path.relative_to(data).as_posix() in SHIPPED_LARGE:
            continue
        if path.stat().st_size >= LARGE_BYTES:
            out.append(path)
    return out


def key_of(path: pathlib.Path, data: pathlib.Path = DATA) -> str:
    return path.relative_to(data).as_posix()


def read_registry() -> dict:
    if not REGISTRY.is_file():
        return {}
    return json.loads(REGISTRY.read_text())


def write_registry(quiet: bool = False) -> dict:
    """Record every large file under ``chimol/data``; returns the registry."""
    entries = {}
    for path in large_files():
        entries[key_of(path)] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    merged = dict(read_registry())
    merged.update(entries)
    # A file that shrank below the threshold, or was deleted, leaves the
    # registry: an entry nothing can produce is a fetch that always fails.
    here = {key_of(p) for p in large_files()}
    on_disk_small = {k for k in merged if k not in here and (DATA / k).is_file()}
    gone = {k for k in merged if k not in here and not (DATA / k).is_file()}
    for k in on_disk_small:
        del merged[k]
    REGISTRY.write_text(json.dumps(dict(sorted(merged.items())), indent=1) + "\n")
    if not quiet:
        for k, v in sorted(merged.items()):
            state = "here" if (DATA / k).is_file() else "fetched"
            print(f"{v['bytes'] / 1e6:8.1f} MB  {k}  ({state})")
        if gone:
            print(f"note: {len(gone)} entr{'y' if len(gone) == 1 else 'ies'} "
                  "not in the checkout; kept, since the host still serves them")
    return merged


def verify(quiet: bool = False) -> int:
    """0 when every registry file present in the checkout matches its sum."""
    registry = read_registry()
    if not registry:
        print("no registry", file=sys.stderr)
        return 1
    bad = 0
    for key, want in sorted(registry.items()):
        path = DATA / key
        if not path.is_file():
            if not quiet:
                print(f"absent   {key}  (fetch it with --fetch)")
            continue
        got = sha256(path)
        if got != want["sha256"]:
            print(f"DIFFERS  {key}\n  registry {want['sha256']}\n  on disk  {got}",
                  file=sys.stderr)
            bad += 1
        elif not quiet:
            print(f"ok       {key}")
    # A large file nobody recorded is the failure this exists to prevent: it
    # would be committed.
    for path in large_files():
        if key_of(path) not in registry:
            print(f"UNRECORDED  {key_of(path)} is {path.stat().st_size / 1e6:.1f} MB "
                  "and is not in the registry; run tools/data_registry.py",
                  file=sys.stderr)
            bad += 1
    return 1 if bad else 0


def fetch(cache: str | None = None, quiet: bool = False) -> int:
    """Bring every registry file into the checkout, checked against its sum."""
    from chimol.plugins.demos import fetch as fetcher  # noqa: PLC0415

    registry = read_registry()
    for key, want in sorted(registry.items()):
        target = DATA / key
        if target.is_file() and sha256(target) == want["sha256"]:
            if not quiet:
                print(f"have     {key}")
            continue
        got = fetcher.fetch_registry_file(key, cache=cache, quiet=quiet)
        if got is None:
            print(f"FAILED   {key}", file=sys.stderr)
            return 1
        target.parent.mkdir(parents=True, exist_ok=True)
        if got != target:
            shutil.copy2(got, target)
        if not quiet:
            print(f"fetched  {key}")
    return 0


def publish(destination: str, quiet: bool = False) -> int:
    """Stage the registry and every recorded file into ``destination``.

    The layout is the one the URL implies -- ``demos/cryoet.tomo.pto`` under
    the root -- so the directory can be copied to the host as it stands. The
    local mirror is ``/Volumes/Downloads/chimol``.
    """
    root = pathlib.Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    registry = read_registry()
    if not registry:
        print("no registry to publish", file=sys.stderr)
        return 1
    missing = [k for k in registry if not (DATA / k).is_file()]
    if missing:
        print("not in the checkout, so not published: " + ", ".join(sorted(missing)),
              file=sys.stderr)
    for key in sorted(registry):
        source = DATA / key
        if not source.is_file():
            continue
        target = root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if not quiet:
            print(f"published  {key}")
    shutil.copy2(REGISTRY, root / "registry.json")
    if not quiet:
        print(f"published  registry.json  -> {root}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--verify", action="store_true", help="check the tree against the registry")
    p.add_argument("--fetch", action="store_true", help="bring the recorded files into the checkout")
    p.add_argument("--cache", help="fetch through this directory (CI keeps it between runs)")
    p.add_argument("--publish", metavar="DIR", help="stage the files and the registry for the host")
    p.add_argument("-q", "--quiet", action="store_true")
    args = p.parse_args(argv)
    if args.verify:
        return verify(args.quiet)
    if args.fetch:
        return fetch(args.cache, args.quiet)
    if args.publish:
        return publish(args.publish, args.quiet)
    write_registry(args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
