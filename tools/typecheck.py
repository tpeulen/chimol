#!/usr/bin/env python
"""Run mypy over chimol and hold the line, per error code.

The codebase is largely unannotated, so a bare ``mypy --strict`` reports
thousands of missing annotations and the handful of findings that are *bugs*
drown in them. The two real ones found the day this was written -- a ``logger``
that does not exist in the handler that reports a failed plugin reload, and a
``ListView.press(x, y, *box)`` that would raise ``TypeError`` on any click in
the labelling panel's lists -- were four and five lines into two thousand.

So the budget is per error code, and it may only go down. A code at zero is a
class of mistake that cannot come back; a code with a budget is one being paid
off. This is the same shape as ``tools/deps.py --check``, and for the same
reason: a number that can only shrink turns a wall of findings into a ratchet.

Usage
-----
    python tools/typecheck.py            # report, and show which codes moved
    python tools/typecheck.py --check    # fail if any code is over budget
    python tools/typecheck.py --update   # write the current counts as the budget
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUDGET = ROOT / "tools" / "typecheck_budget.json"

#: What the checker is told. Not ``--strict``: the annotations are not there
#: yet, and demanding them all at once buys nothing that this ratchet does not.
ARGS = ["--ignore-missing-imports", "--no-error-summary", "--no-color-output"]

_CODE = re.compile(r"\[([a-z-]+)\]$")


def run() -> dict[str, int]:
    """Every error mypy reports, counted by code."""
    proc = subprocess.run(
        [sys.executable, "-m", "mypy", *ARGS, "chimol"],
        cwd=ROOT, capture_output=True, text=True,
    )
    counts: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        match = _CODE.search(line.strip())
        if match:
            counts[match.group(1)] = counts.get(match.group(1), 0) + 1
    if not counts and proc.returncode not in (0, 1):
        print(proc.stdout[-2000:], file=sys.stderr)
        print(proc.stderr[-2000:], file=sys.stderr)
        raise SystemExit("mypy did not run")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()

    counts = run()
    if args.update:
        BUDGET.write_text(json.dumps(dict(sorted(counts.items())), indent=2) + "\n")
        print(f"budget written: {sum(counts.values())} errors, {len(counts)} codes")
        return 0

    budget = json.loads(BUDGET.read_text()) if BUDGET.exists() else {}
    over, under, new = [], [], []
    for code in sorted(set(counts) | set(budget)):
        now, allowed = counts.get(code, 0), budget.get(code)
        if allowed is None:
            new.append(f"{code}: {now} (new code, not in the budget)")
        elif now > allowed:
            over.append(f"{code}: {now} > {allowed}")
        elif now < allowed:
            under.append(f"{code}: {now} < {allowed}")

    print(f"{sum(counts.values())} errors in {len(counts)} codes")
    for line in under:
        print(f"  improved  {line}")
    for line in new + over:
        print(f"  OVER      {line}")
    if args.check and (over or new):
        print("\nover budget. Fix the finding, or -- if it is genuinely not a "
              "defect -- annotate the code and run --update.")
        return 1
    if under and not args.check:
        print("\nrun --update to hold the new line.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
