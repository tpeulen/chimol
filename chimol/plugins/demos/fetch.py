"""Fetch the data the big demos are built from, and cache it.

Why these are not shipped
-------------------------
The mesoscale demos are built from PetWorld's whole-cell mmCIF models, and
those are between twenty megabytes and half a gigabyte each -- 1.6 GB for the
set. A repository is not a delivery mechanism for that: the files are
immutable, they are already published, and every clone would pay for them
whether or not anyone opened a demo. So they are downloaded on first use and
kept in the demo cache beside the containers built from them, which is exactly
where a second run looks before touching the network.

Nothing here decides *when* to fetch. `catalog.resolve_structure` does, when a
demo script names a file that is not on disk; this module knows only where a
name comes from and how to bring it down without leaving half a file behind.

The set is PetWorld's (Kroon & Vriend, YASARA), one directory per model at
``download.yasara.org/petworld``.

Two sources, one door
---------------------
The same argument applies to chimol's *own* bulk data -- a tomogram, a
trajectory: 22 megabytes that would otherwise sit under ``chimol/data``,
never changing, needed by one demo each. Those are published on
``CHIMOL_DATA_URL`` and recorded with their sums in
``chimol/data/registry.json`` (see ``tools/data_registry.py``), and this
module fetches them by the same route. The difference is that these files are
ours, so a fetched copy is **checked against its recorded sha256** and a
mismatch is refused rather than cached: a truncated proxy response or a stale
mirror is exactly the failure that otherwise looks like a corrupt demo.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import time
import urllib.request

__all__ = ["KEYS", "cache_dir", "cached", "url_for", "fetch", "main",
           "DATA_URL", "registry", "registry_key", "fetch_registry_file"]

#: The models, and with it the prefix every one of their files carries. A name
#: like ``postsynmushroom_2.cif.gz`` belongs to the key it starts with.
KEYS = (
    "flagellarmotor", "hiv", "postsynmushroom", "postsynstubby", "presynapse",
    "sarscov2", "syngap", "synvesicle", "t7phage", "t7phageentry",
)

#: Where the PetWorld models come from.
BASE_URL = "http://download.yasara.org/petworld"

#: Where chimol's own bulk data is published. A registry key is the path under
#: it: ``demos/cryoet.tomo.pto``. The local mirror of the host is
#: ``/Volumes/Downloads/chimol``; ``CHIMOL_DATA_URL`` points a test or a
#: mirror somewhere else, and a ``file://`` URL works, which is how the tests
#: exercise this offline.
DATA_URL = os.environ.get("CHIMOL_DATA_URL", "https://www.peulen.xyz/downloads/chimol/")

#: ``chimol/data/registry.json``, read once.
_REGISTRY_PATH = pathlib.Path(__file__).resolve().parents[2] / "data" / "registry.json"
_REGISTRY_CACHE: dict | None = None


def registry() -> dict:
    """The recorded files: ``{"demos/x.pto": {"sha256": ..., "bytes": ...}}``.

    Empty when the file is missing, which is what a source tree that carries
    every data file looks like -- nothing to fetch, nothing to check.
    """
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is None:
        try:
            _REGISTRY_CACHE = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _REGISTRY_CACHE = {}
    return _REGISTRY_CACHE


def registry_key(name: str) -> str | None:
    """The registry key a demo's file name refers to, or ``None``.

    A demo script says ``load cryoet.tomo.pto``, not the path under the host,
    so the lookup is by base name. Two recorded files with one base name would
    make that ambiguous; the registry tool refuses to write such a pair.
    """
    stem = pathlib.Path(name).name
    for key in registry():
        if key.rsplit("/", 1)[-1] == stem:
            return key
    return None


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

#: How much to move at a time. Large enough that the progress line is not the
#: expensive part of a half-gigabyte download.
CHUNK = 1 << 20


def cache_dir() -> pathlib.Path:
    """Where downloaded sources are kept between sessions.

    The demos' own cache directory -- the one `material.cache_dir` builds
    containers into, ``CHIMOL_DEMO_CACHE`` included -- so a model and the
    container built from it sit together and a single directory can be
    deleted to reclaim the lot.
    """
    from .material import cache_dir as demo_cache  # noqa: PLC0415

    return demo_cache()


def url_for(name: str) -> str | None:
    """Where *name* is published, or ``None`` if it is not one of these.

    chimol's own recorded data first, then the PetWorld models.

    **Longest key first**, for PetWorld. ``t7phageentry_1.cif.gz`` starts with
    ``t7phage`` as well as with its own key, and taking the first match sent
    it to the wrong directory for a 404.
    """
    key = registry_key(name)
    if key is not None:
        return DATA_URL.rstrip("/") + "/" + key
    stem = pathlib.Path(name).name
    for other in sorted(KEYS, key=len, reverse=True):
        if stem.startswith(other):
            return f"{BASE_URL}/{other}/{stem}"
    return None


def cached(name: str) -> pathlib.Path | None:
    """The cached copy of *name*, if there is a complete one."""
    path = cache_dir() / pathlib.Path(name).name
    return path if path.is_file() and path.stat().st_size else None


def _report(name: str, done: int, total: int, started: float) -> None:
    """One progress line, rewritten in place when someone is watching."""
    rate = done / max(time.monotonic() - started, 1e-6) / 1e6
    if total:
        line = (f"  {name}  {done / 1e6:8.1f} / {total / 1e6:.1f} MB "
                f"({done / total:4.0%})  {rate:5.1f} MB/s")
    else:
        line = f"  {name}  {done / 1e6:8.1f} MB  {rate:5.1f} MB/s"
    if sys.stderr.isatty():
        sys.stderr.write("\r" + line)
    else:
        sys.stderr.write(line + "\n")
    sys.stderr.flush()


def fetch(name: str, *, quiet: bool = False, timeout: float = 30.0
          ) -> pathlib.Path | None:
    """Return a local copy of *name*, downloading it only if it is missing.

    Parameters
    ----------
    name : str
        A file the demos name, such as ``presynapse_1.cif.gz``. Anything that
        is not one of :data:`KEYS`' files returns ``None`` rather than
        guessing at a URL.
    quiet : bool, optional
        Suppress the progress line, and the reason a download failed.
    timeout : float, optional
        Seconds to wait for the server, per read.

    Returns
    -------
    pathlib.Path or None
        The cached file, or ``None`` when the name is not one of these or the
        download failed. The caller decides what a failure means -- an
        interactive demo says so and stops, a build may have another source.

    Notes
    -----
    **Resumable, and never half a file.** The bytes land in ``<name>.part``
    and are renamed only once the server's ``Content-Length`` has arrived, so
    an interrupted download leaves something to continue from and never
    something that looks finished. A partial file continues with a ``Range``
    request where the server allows it, which for half a gigabyte over a
    domestic line is the difference between an inconvenience and starting
    again.
    """
    url = url_for(name)
    if url is None:
        return None
    key = registry_key(name)
    hit = cached(name)
    if hit is not None:
        # A recorded file is only a hit if it is the recorded file. A cached
        # copy from a truncated download or a stale mirror is worse than no
        # copy: every later run would keep using it.
        if key is None or _sha256(hit) == registry()[key]["sha256"]:
            return hit
        if not quiet:
            print(f"  {name}: the cached copy does not match the registry; "
                  "fetching it again", file=sys.stderr)
        hit.unlink()

    destination = cache_dir() / pathlib.Path(name).name
    partial = destination.with_suffix(destination.suffix + ".part")
    have = partial.stat().st_size if partial.is_file() else 0
    request = urllib.request.Request(url)
    if have:
        request.add_header("Range", f"bytes={have}-")
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            resuming = response.status == 206
            if have and not resuming:
                have = 0                      # server ignored the range
            length = int(response.headers.get("Content-Length") or 0)
            total = length + have
            with open(partial, "ab" if resuming else "wb") as handle:
                if not resuming:
                    handle.truncate(0)
                done = have
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    handle.write(block)
                    done += len(block)
                    if not quiet:
                        _report(pathlib.Path(name).name, done, total, started)
            if total and done < total:
                if not quiet:                 # short read: keep the .part
                    print(f"  {name}: {done / 1e6:.1f} of {total / 1e6:.1f} MB "
                          f"arrived; run again to continue", file=sys.stderr)
                return None
    except Exception as error:                # noqa: BLE001 - offline, 404, ...
        # **Said out loud.** The version of this that lived in
        # `catalog.resolve_structure` swallowed everything, so a demo whose
        # model was one typo or one proxy away from arriving reported only
        # that a file did not exist.
        if not quiet:
            print(f"  {name}: {error}", file=sys.stderr)
        return None
    finally:
        if not quiet and sys.stderr.isatty():
            sys.stderr.write("\n")
    if key is not None:
        got = _sha256(partial)
        want = registry()[key]["sha256"]
        if got != want:
            partial.unlink()
            if not quiet:
                print(f"  {name}: sha256 {got[:16]}... does not match the "
                      f"registry's {want[:16]}...; discarded", file=sys.stderr)
            return None
    partial.replace(destination)
    return destination


def fetch_registry_file(key: str, *, cache: str | None = None,
                        quiet: bool = False) -> pathlib.Path | None:
    """Fetch one recorded file **by its registry key**, checked against its sum.

    What ``tools/data_registry.py --fetch`` calls. ``cache`` is a directory
    kept between runs -- a CI cache -- used in place of the demo cache, so a
    second job takes the file from disk and never touches the host.
    """
    entry = registry().get(key)
    if entry is None:
        return None
    name = key.rsplit("/", 1)[-1]
    if cache:
        directory = pathlib.Path(cache).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / name
        if target.is_file() and _sha256(target) == entry["sha256"]:
            return target
        previous = os.environ.get("CHIMOL_DEMO_CACHE")
        os.environ["CHIMOL_DEMO_CACHE"] = str(directory)
        try:
            return fetch(name, quiet=quiet)
        finally:
            if previous is None:
                os.environ.pop("CHIMOL_DEMO_CACHE", None)
            else:
                os.environ["CHIMOL_DEMO_CACHE"] = previous
    return fetch(name, quiet=quiet)


def main(argv: list[str] | None = None) -> int:
    """``python -m chimol.plugins.demos.fetch`` -- get one model, or all of them."""
    args = list(sys.argv[1:] if argv is None else argv)
    if "--list" in args or "-l" in args:
        print(f"cache: {cache_dir()}")
        for key in KEYS:
            names = [f"{key}_1.cif.gz", f"{key}_2.cif.gz"]
            have = [n for n in names if cached(n)]
            print(f"  {key:<16} {len(have)} of {len(names)} cached")
        return 0
    wanted: list[str] = []
    for arg in args or list(KEYS):
        if arg.endswith(".cif.gz"):
            wanted.append(arg)
        else:
            # A model names up to two files, and not every model has both;
            # asking for one that is not published simply misses.
            wanted += [f"{arg}_1.cif.gz", f"{arg}_2.cif.gz"]
    missed = 0
    for name in wanted:
        if cached(name):
            print(f"  {name}  cached")
            continue
        if url_for(name) is None:
            print(f"  {name}  not a demo source", file=sys.stderr)
            missed += 1
            continue
        if fetch(name) is None:
            print(f"  {name}  unavailable", file=sys.stderr)
            missed += 1
    return 1 if missed and not any(cached(n) for n in wanted) else 0


if __name__ == "__main__":
    raise SystemExit(main())
