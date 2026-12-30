"""``chimol-fps``: the fps.json plan from the command line.

The labelling editor is the window; this is the same document without one, for
scripts and pipelines: check a plan's references, summarise it, rewrite it in
canonical form, or fetch the structure a plan names. Paths go in and JSON comes
out, so a host application (ChiSurf's RPC, a notebook) wraps it without a GUI.

::

    chimol-fps validate plan.fps.json      # exits 1 when the plan has errors
    chimol-fps summarize plan.fps.json
    chimol-fps normalize plan.fps.json -o canonical.fps.json
    chimol-fps fetch-pdb 148l -o 148l.pdb
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

from .fps import FpsModel, normalize_payload, summarize_payload, validate_payload

__all__ = ["download_pdb", "main", "normalize_pdb_id"]

#: Where a four-character PDB code is fetched from (the same source as the viewer's ``fetch``).
RCSB_PDB_URL = "https://files.rcsb.org/download/{id}.pdb"
_PDB_ID = re.compile(r"^[0-9][a-z0-9]{3}$", re.IGNORECASE)


def normalize_pdb_id(pdb_id: str) -> str:
    """A four-character RCSB PDB code, lower case; anything else raises ``ValueError``."""
    code = str(pdb_id).strip().lower()
    if not _PDB_ID.fullmatch(code):
        raise ValueError(f"not a four-character RCSB PDB ID: {pdb_id!r}")
    return code


def download_pdb(pdb_id: str, output: str | Path) -> Path:
    """Download ``<pdb_id>.pdb`` from RCSB to *output* (a file, or a folder for ``<id>.pdb``).

    Parameters
    ----------
    pdb_id : str
        Four-character PDB code.
    output : str or pathlib.Path
        Target file, or an existing folder.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    from ...commands.builtin.loader import (
        _tls_context,  # noqa: PLC0415 - the viewer's trust store
    )

    code = normalize_pdb_id(pdb_id)
    target = Path(output)
    if target.is_dir():
        target = target / f"{code}.pdb"
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RCSB_PDB_URL.format(id=code), timeout=30,
                                context=_tls_context()) as response:
        data = response.read()
    if not data:
        raise OSError(f"RCSB returned nothing for {code}")
    target.write_bytes(data)
    return target


def _read(path: str) -> dict:
    model = FpsModel()
    model.load_file(path)
    return model.payload


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    """Run ``chimol-fps``; returns the exit code."""
    parser = argparse.ArgumentParser(prog="chimol-fps", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("validate", "Check the plan's sections and references (exit 1 on errors)."),
                       ("summarize", "Counts, names, unused positions, dangling references.")):
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("path", help="fps.json (or .fps.json.gz)")
    p = sub.add_parser("normalize", help="Rewrite the plan in canonical form.")
    p.add_argument("path")
    p.add_argument("-o", "--output", help="write here instead of printing")
    p = sub.add_parser("fetch-pdb", help="Download a structure from RCSB by its four-character ID.")
    p.add_argument("pdb_id")
    p.add_argument("-o", "--output", default=".", help="a file, or a folder for <id>.pdb (default: .)")
    args = parser.parse_args(argv)

    try:
        if args.command == "fetch-pdb":
            print(download_pdb(args.pdb_id, args.output))
            return 0
        payload = _read(args.path)
    except (OSError, ValueError) as exc:
        print(f"chimol-fps: {exc}", file=sys.stderr)
        return 2
    if args.command == "validate":
        result = validate_payload(payload)
        _print(result)
        return 0 if result["valid"] else 1
    if args.command == "summarize":
        _print(summarize_payload(payload))
        return 0
    text = json.dumps(normalize_payload(payload), indent=2, sort_keys=True, ensure_ascii=False)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
