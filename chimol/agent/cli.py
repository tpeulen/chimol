"""The non-interactive command line: ``chimol run | commands | describe | mcp``.

::

    chimol run 1abc.pdb -e "as cartoon; color ss; orient" --png out.png
    chimol run figure.cml --json            # one JSON object on stdout
    chimol commands surface                 # what is there, by substring
    chimol describe png                     # one command's parameters and doc
    chimol mcp                              # MCP server on stdio, for agents
    chimol skill --install                  # the agent guide -> ~/.claude/skills/chimol

``run`` exits 0 when every statement succeeded, 1 when one reported an error
(it stops there unless ``--keep-going``), 2 on bad usage -- so a figure script
can sit in CI and fail loudly.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

SCRIPT_SUFFIXES = (".cml", ".pml", ".txt")


def _size(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    try:
        w, h = (int(p) for p in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"size must look like 1024x768, not {text!r}")
    return w, h


def _quote(path: str) -> str:
    return f'"{path}"' if any(c in path for c in " ,;") else path


def _plan(inputs: list[str], execs: list[str]) -> list[str]:
    """The command lines ``run`` will execute, in order."""
    lines: list[str] = []
    for item in inputs:
        path = Path(item)
        if path.suffix.lower() in SCRIPT_SUFFIXES:
            lines.append(f"@{path.expanduser().resolve()}")
        elif path.exists():
            lines.append(f"load {_quote(str(path.expanduser().resolve()))}")
        else:
            # Not a file: a PDB id (`chimol run 1crn`) is the common case.
            lines.append(f"fetch {item}")
    lines.extend(execs)
    return lines


def cmd_run(args) -> int:
    from .session import Session

    lines = _plan(args.inputs, args.exec or [])
    if not lines and not args.png:
        print("chimol run: nothing to do (give files, scripts, PDB ids or -e)", file=sys.stderr)
        return 2
    size = args.size or (1024, 768)
    # Chimol's own chatter must not interleave with a --json document.
    quiet = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with quiet:
        session = Session(size=size, gpu=not args.no_gpu)
        steps, ok = [], True
        for line in lines:
            result = session.run(line, stop_on_error=not args.keep_going)
            steps.append({"line": line, **result.to_dict()})
            if not args.json:
                for m in result.messages:
                    print(m)
                for e in result.errors:
                    print(f"error: {e}", file=sys.stderr)
            if not result.ok:
                ok = False
                if not args.keep_going:
                    break
        png = None
        if args.png and ok:
            try:
                session.render(args.png, *size, supersample=args.supersample,
                               transparent=args.transparent)
                png = str(Path(args.png).expanduser())
                if not args.json:
                    print(f"wrote {png}")
            except RuntimeError as exc:
                ok = False
                steps.append({"line": "<render>", "ok": False, "errors": [str(exc)]})
                if not args.json:
                    print(f"error: {exc}", file=sys.stderr)
        state = session.state() if args.json else None
    if args.json:
        json.dump({"ok": ok, "steps": steps, "png": png, "state": state}, sys.stdout, indent=1)
        sys.stdout.write("\n")
    return 0 if ok else 1


def _catalog_session():
    from .session import Session

    with contextlib.redirect_stdout(sys.stderr):
        return Session(gpu=False)


def cmd_commands(args) -> int:
    rows = _catalog_session().commands(args.filter or "")
    if args.json:
        json.dump(rows, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 0
    width = max((len(r["name"]) for r in rows), default=0)
    for r in rows:
        print(f"{r['name']:<{width}}  {r['summary']}")
    print(f"\n{len(rows)} command(s). `chimol describe <name>` for parameters.", file=sys.stderr)
    return 0


def cmd_describe(args) -> int:
    found = _catalog_session().describe(args.name)
    if found is None:
        print(f"chimol describe: no command answers to {args.name!r}", file=sys.stderr)
        return 1
    if args.json:
        json.dump(found, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 0
    print(found["usage"])
    if found["aliases"]:
        print("aliases: " + ", ".join(found["aliases"]))
    print(f"owner: {found['owner']}\n")
    print(found["doc"])
    return 0


SKILL = Path(__file__).parent / "skill" / "SKILL.md"


def cmd_skill(args) -> int:
    """Print the agent skill, its path, or install it into a skills folder."""
    if args.path:
        print(SKILL)
        return 0
    if args.install is None:
        sys.stdout.write(SKILL.read_text(encoding="utf-8"))
        return 0
    base = Path(args.install).expanduser() if args.install else Path.home() / ".claude" / "skills"
    target = base / "chimol" / "SKILL.md"
    if target.exists() and not args.force and target.read_text(encoding="utf-8") != SKILL.read_text(encoding="utf-8"):
        print(f"chimol skill: {target} exists and differs; --force to overwrite", file=sys.stderr)
        return 1
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(SKILL.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"installed {target}")
    return 0


def cmd_mcp(args) -> int:
    from .mcp import Backend, serve

    return serve(backend=Backend(size=args.size or (1024, 768), allow_bridge=not args.headless))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="chimol", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run commands and scripts headless; exit 1 on error")
    run.add_argument("inputs", nargs="*", help="structure files, .cml/.pml scripts, or PDB ids")
    run.add_argument("-e", "--exec", action="append", metavar="CMDS",
                     help="command line(s) to run after the inputs; repeatable")
    run.add_argument("--png", metavar="OUT", help="render the final view to this PNG")
    run.add_argument("--size", type=_size, metavar="WxH", help="render size (default 1024x768)")
    run.add_argument("--supersample", type=int, default=3)
    run.add_argument("--transparent", action="store_true")
    run.add_argument("--json", action="store_true", help="one JSON document on stdout")
    run.add_argument("--keep-going", action="store_true", help="do not stop at the first error")
    run.add_argument("--no-gpu", action="store_true", help="no renderer (faster start; no --png)")
    run.set_defaults(func=cmd_run)

    commands = sub.add_parser("commands", help="list commands, optionally filtered")
    commands.add_argument("filter", nargs="?", default="")
    commands.add_argument("--json", action="store_true")
    commands.set_defaults(func=cmd_commands)

    describe = sub.add_parser("describe", help="one command's parameters and documentation")
    describe.add_argument("name")
    describe.add_argument("--json", action="store_true")
    describe.set_defaults(func=cmd_describe)

    mcp = sub.add_parser("mcp", help="Model Context Protocol server on stdio, for agents")
    mcp.add_argument("--headless", action="store_true",
                     help="never drive a window, even when one ran `agent on`")
    mcp.add_argument("--size", type=_size, metavar="WxH")
    mcp.set_defaults(func=cmd_mcp)

    skill = sub.add_parser("skill", help="the agent guide (SKILL.md): print, locate or install it")
    skill.add_argument("--install", nargs="?", const="", default=None, metavar="DIR",
                       help="copy to DIR/chimol/SKILL.md (default ~/.claude/skills)")
    skill.add_argument("--path", action="store_true", help="print where the packaged file is")
    skill.add_argument("--force", action="store_true", help="overwrite a different installed copy")
    skill.set_defaults(func=cmd_skill)

    args = parser.parse_args(argv)
    return int(args.func(args) or 0)
