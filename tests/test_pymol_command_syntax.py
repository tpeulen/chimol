"""chimol reads a PyMOL command line the way PyMOL does.

PyMOL's argument syntax is the signature of the function behind each keyword,
transcribed into ``chimol/commands/pymol_keywords.py``. These tests hold
chimol's commands to it and exercise the language around the commands: Python
lines and blocks, ``alias``, ``?``, and the prefix rule that must not turn a
PyMOL name chimol lacks into a different command.
"""
from __future__ import annotations

import inspect
import os
import tempfile

import pytest

from chimol.commands.argparse2 import CommandError, pymol_pairs
from chimol.commands.pymol_keywords import KEYWORDS

#: Commands that share a PyMOL name but still bind arguments differently, and
#: why. Shrinks; never add to it to get a test green.
KNOWN_DEVIATIONS = {
    "isomesh": "contours atoms (metaball), not a map: (name, selection, level)",
    "isosurface": "as isomesh",
    "volume": "opens a .tomo.pto container: (path, mode)",
    "pseudoatom": "(name, selection, ...) where PyMOL has (object, selection, name, ...)",
    "symexp": "no `object` argument; `shells` extension",
    "split_chains": "no leading `selection`",
    "toggle": "toggles a setting, PyMOL's toggles a representation",
    "log": "shows chimol's own log; PyMOL's writes a command log",
}


def _cmd():
    os.environ.setdefault("CHIMOL_SETTINGS_DIR", tempfile.mkdtemp())
    from chimol.commands import Cmd

    return Cmd()


def test_parameter_names_in_pymols_range_are_pymols():
    """A chimol parameter at a PyMOL position must carry a PyMOL name.

    Positional values bind by PyMOL's names, so a chimol-only name there
    (``sel`` for ``selection``) would be unreachable by position and by name.
    """
    cmd = _cmd()
    wrong = {}
    for name, entry in KEYWORDS.items():
        spec = cmd._registry.specs.get(name)
        if spec is None or "params" not in entry or not spec.pymol or name in KNOWN_DEVIATIONS:
            continue
        pymol = [n for n, _ in entry["params"] if n != "quiet"]
        params = inspect.signature(spec.func).parameters.values()
        ours = [p.name for p in params if p.kind is p.POSITIONAL_OR_KEYWORD]
        stray = [p for p in ours[: len(pymol)] if p not in pymol]
        if stray:
            wrong[name] = stray
    assert not wrong, f"chimol parameter names PyMOL does not have: {wrong}"


def test_known_deviations_are_real():
    """An entry that no longer deviates must leave the list."""
    cmd = _cmd()
    for name in KNOWN_DEVIATIONS:
        assert name in KEYWORDS and cmd._registry.specs.get(name) is not None, name


def _show(representation: str = "", selection: str = ""):
    return representation, selection


def test_positional_and_named_bind_by_pymols_names():
    entry = KEYWORDS["show"]
    assert pymol_pairs([(None, "sticks"), (None, "resn LYS")], entry, _show, "show") == [
        ("representation", "sticks"), ("selection", "resn LYS")]
    assert pymol_pairs([("selection", "all"), ("quiet", "1")], entry, _show, "show") == [
        ("selection", "all")]


def test_unsupported_pymol_argument_is_dropped_only_at_its_default():
    def zoom(selection="", buffer=0.0, complete=False):
        return selection

    entry = KEYWORDS["zoom"]
    assert pymol_pairs([(None, "lys"), ("state", "0")], entry, zoom, "zoom") == [
        ("selection", "lys")]
    with pytest.raises(CommandError, match="state"):
        pymol_pairs([(None, "lys"), ("state", "2")], entry, zoom, "zoom")


def test_legacy_mode_reads_name_equals_value():
    def set_(name="", value=""):
        return name, value

    assert pymol_pairs([("cartoon_transparency", "0.5")], KEYWORDS["set"], set_, "set") == [
        ("name", "cartoon_transparency"), ("value", "0.5")]


def test_varargs_command_takes_pymol_keywords_as_positions():
    def distance(*seles, cutoff=-1.0):
        return seles

    got = pymol_pairs([("name", "d1"), ("selection1", "a"), ("selection2", "b")],
                      KEYWORDS["distance"], distance, "distance")
    assert got == [(None, "d1"), (None, "a"), (None, "b")]
    with pytest.raises(CommandError):
        pymol_pairs([("selection2", "b")], KEYWORDS["distance"], distance, "distance")


def test_language_python_alias_usage_and_prefix_rule():
    cmd = _cmd()
    messages, errors = [], []
    cmd._message_callback = messages.append
    cmd._error_callback = errors.append

    cmd.do("x = 20 + 1")
    cmd.do("/print(x)")
    cmd.do("python")
    cmd.do("for i in range(2):")
    cmd.do("    print('row', i)")
    cmd.do("python end")
    assert messages[:3] == ["21", "row 0", "row 1"], messages

    cmd.do("alias hello, print('hi')")
    cmd.do("hello")
    assert messages[-1] == "hi"

    cmd.do("show ?")
    assert messages[-1].startswith("Usage: show [ representation [, selection")

    errors.clear()
    cmd.do("fit a, b")  # PyMOL's `fit`: never the prefix of `fitmap`
    assert errors and "'fit'" in errors[-1]
    assert not errors[-1].startswith("fitmap")
