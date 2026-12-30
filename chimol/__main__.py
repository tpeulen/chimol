"""ChiMol package entry point.

Three run modes, none of which needs a GUI toolkit::

    python -m chimol             # the desktop window (no GUI toolkit)
    python -m chimol cli ...     # headless ptpython REPL
    python -m chimol convert IN [OUT]  # a community format to a container
    python -m chimol run|commands|describe|mcp|skill ...  # scripts, CI, agents

``--lang de`` (or ``--lang=fr``) picks the interface language; without it
the language is :func:`emtk.i18n.language`'s -- ``EMTK_LANG``, else the
operating-system locale, else English. A host embedding chimol (ChiSurf)
sets the language itself and chimol follows it.

The default opens chimol's own window on a ``rendercanvas`` surface and drives
the same viewer and the same command layer every host does (ChiSurf's emtk
surface, the notebook, the browser page). See :mod:`chimol.hosts.native.app`.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _take_language(args: list[str]) -> list[str]:
    """Apply and remove a ``--lang CODE`` / ``--lang=CODE`` option.

    Parameters
    ----------
    args : list of str
        The command line after the program name.

    Returns
    -------
    list of str
        *args* without the option.
    """
    rest: list[str] = []
    code = None
    it = iter(args)
    for arg in it:
        if arg == "--lang":
            code = next(it, None)
        elif arg.startswith("--lang="):
            code = arg.split("=", 1)[1]
        else:
            rest.append(arg)
    if code:
        from emtk.i18n import set_language  # noqa: PLC0415

        set_language(code)
    return rest


def _dispatch(argv: list[str] | None = None) -> int:
    """Route the command line to one of the three run modes.

    Parameters
    ----------
    argv : list of str, optional
        Arguments after the program name; ``sys.argv[1:]`` by default.

    Returns
    -------
    int
        A process exit code.
    """
    args = _take_language(list(sys.argv[1:] if argv is None else argv))

    if args and args[0].lower() == "convert":
        # `chimol convert <input> [<output>]` -- the dependency-free front
        # door: reads a community format and writes a streaming container,
        # without opening a viewer (see commands/builtin/convert.py).
        from .commands.builtin.convert import convert_imod, convert_smlm, \
            convert_volume

        if len(args) < 2:
            print("usage: python -m chimol convert <input> [<output>]")
            return 2
        source = Path(args[1])
        destination = Path(args[2]) if len(args) > 2 else source.with_suffix("")
        suffix = source.suffix.lower()
        try:
            if source.name.lower().endswith(".mod"):
                out = convert_imod(source, destination)
            elif suffix in (".csv", ".mat", ".h5", ".hdf5", ".smlm"):
                out = convert_smlm(source, destination)
            elif suffix in (".mrc", ".map", ".ccp4", ".rec", ".tif", ".tiff"):
                out = convert_volume(source, destination)
            else:
                print(f"convert: unknown input kind: {source.name}")
                return 2
        except (ValueError, FileNotFoundError) as error:
            print(f"convert: {error}")
            return 1
        print(f"converted {source} -> {out}")
        return 0

    if args and args[0].lower() in ("run", "commands", "describe", "mcp", "skill"):
        # The non-interactive front door for scripts, CI and agents
        # (chimol.agent): structured results, exit codes, an MCP server.
        from .agent.cli import main as agent_main

        return agent_main(args)

    if args and args[0].lower() == "cli":
        # Strip the "cli" subcommand so argparse in cli.main() sees clean args
        sys.argv = [sys.argv[0] + " cli"] + args[1:]
        from .cli import main as cli_main

        cli_main()
        return 0

    from .hosts.native.app import main as run_main

    return run_main(args)


def main(argv: list[str] | None = None) -> int:
    """The ``chimol`` console script (``[project.scripts]``) -- same as ``-m``."""
    return _dispatch(argv)


if __name__ == "__main__":
    raise SystemExit(_dispatch())
