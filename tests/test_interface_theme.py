"""The interface has the look of emtk's theme: its colours, looked up while drawing.

A colour in a constant is the colour of the theme that was there at the import, and it stays when
the theme changes. So the sources are searched for such constants, each theme is checked for text
that can be read on its ground, and a change of the theme has to draw the interface again.
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("emtk")

from emtk import style, theme  # noqa: E402

from chimol.ui import palette, parts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted(path for part in ("ui", "plugins") for path in (ROOT / "chimol" / part).rglob("*.py"))

#: ``(file below chimol, constant or function)`` of the numbers that are not the theme's.
KEPT = {
    ("ui/palette.py", "FIXED"): "the pink of the selection, as in the 3-D view",
    ("ui/palette.py", "_button_off"): "black behind a ground that lets the scene through",
    ("ui/palette.py", "readable"): "white and black, the ends a colour is mixed with",
    ("ui/gui/_common.py", "COLOR_BUTTON_STOPS"): "the rainbow of the colour button",
    ("plugins/density/triview.py", "_CROSSHAIR"): "a line on the slice of the volume",
    ("plugins/density/window.py", "_MARKER"): "a contour level without a colour of its own",
    ("plugins/exporting/commands.py", "_parse_background"): "the paper of an exported picture",
    ("plugins/labelling/circle_window.py", "SELECTED"): "drawn on the structure as well",
    ("plugins/labelling/circle_window.py", "PARTNER"): "drawn on the structure as well",
    ("plugins/labelling/circle_window.py", "MUTED"): "drawn on the structure as well",
    ("plugins/labelling/circle_window.py", "_HIGHLIGHT"): "drawn on the structure as well",
    ("plugins/labelling/circle_window.py", "_FADED"): "the other chords of a highlighted one",
    ("plugins/labelling/circle_window.py", "_CHAIN_COLOURS"): "one colour per chain",
    ("plugins/labelling/circle_window.py", "_position_colour"): "the colour of a dye",
    ("plugins/smlm/average.py", "compute_average"): "a size, not a colour",
    ("plugins/smlm/paired.py", "compute_paired_average"): "sizes, not colours",
}


def _numbers(node) -> bool:
    """Whether *node* is three or four whole numbers a colour could be made of."""
    if not (isinstance(node, ast.Tuple) and len(node.elts) in (3, 4)):
        return False
    values = [one.value if isinstance(one, ast.Constant) else None for one in node.elts]
    return all(type(v) is int and 0 <= v <= 255 for v in values) and max(values) >= 20


def _owners(tree):
    """``(name, node)`` of each constant and function of a module and of its classes."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            yield from _owners(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            yield getattr(target, "id", ast.unparse(target)), node
        else:
            yield getattr(node, "name", ""), node


def _read_at_import(node):
    """The parts of a statement that run at the import: not the body of a function or a lambda."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default is not None:
                yield from _read_at_import(default)
        return
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _read_at_import(child)


def _name(path: Path) -> str:
    return path.relative_to(ROOT / "chimol").as_posix()


def test_no_interface_colour_is_written_in_numbers():
    found, kept = [], set()
    for path in SOURCES:
        for name, owner in _owners(ast.parse(path.read_text(encoding="utf-8"))):
            for node in ast.walk(owner):
                if _numbers(node):
                    if (_name(path), name) in KEPT:
                        kept.add((_name(path), name))
                    else:
                        found.append(f"{_name(path)}:{node.lineno} {name}: {ast.unparse(node)}")
    assert not found, "take these from chimol.ui.palette or emtk.style:\n" + "\n".join(found)
    assert kept == set(KEPT), "KEPT names what is no longer there"


def test_no_theme_colour_is_kept_from_the_import():
    found = []
    for path in SOURCES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] in ("style", "palette"):
                found += [f"{_name(path)}:{node.lineno} imports {one.name}"
                          for one in node.names if one.name.isupper() and one.name not in palette.__all__]
        for name, owner in _owners(tree):
            for node in _read_at_import(owner):
                if (isinstance(node, ast.Attribute) and node.attr.isupper()
                        and isinstance(node.value, ast.Name) and node.value.id in ("style", "palette")):
                    found.append(f"{_name(path)}:{node.lineno} {name} = {ast.unparse(node)}")
    assert not found, "look these up while drawing:\n" + "\n".join(found)


def test_every_colour_that_is_asked_for_exists_and_every_name_is_used():
    used = set()
    for path in SOURCES:
        if path.name == "palette.py":
            continue
        text = path.read_text(encoding="utf-8")
        used |= set(re.findall(r"\bpalette\.([A-Z][A-Z_]+)\b", text))
        for name in re.findall(r"\bstyle\.([A-Z][A-Z_]+)\b", text):
            assert hasattr(style, name), f"{_name(path)}: emtk.style has no {name}"
    names = {**palette.ROLES, **palette.DERIVED, **palette.FIXED}
    assert used <= set(names) | set(palette.__all__), used - set(names)
    assert set(names) <= used, f"nothing draws with {sorted(set(names) - used)}"


@pytest.fixture(params=sorted(theme.THEMES))
def themed(request):
    """The name of a theme that is in effect."""
    before = theme.apply_theme(request.param)
    yield request.param
    theme.apply_theme(before)


def _seen(ground, behind):
    """The opaque colour of *ground* over *behind*."""
    return style.composite(ground, (*behind[:3], 255)) if len(ground) == 4 else ground


def test_text_can_be_read_on_its_ground(themed):
    window = _seen(palette.WINDOW_BG, (0, 0, 0))
    for text, ground in palette.READABLE_PAIRS:
        # The scene behind the panels without a window may be black or white.
        behind = [(0, 0, 0), (255, 255, 255)] if ground == "OVERLAY_BG" else [window]
        for one in behind:
            ratio = style.contrast_ratio(getattr(palette, text), _seen(getattr(palette, ground), one))
            assert ratio >= 4.5, f"{themed}: {text} on {ground} over {one}: {ratio:.2f}"


def test_the_letters_of_the_sequence_can_be_read(themed):
    ground = _seen(palette.SEQ_BG, _seen(palette.WINDOW_BG, (0, 0, 0)))
    for colour in [(0, 0, 255), (255, 255, 0), (0, 255, 0), (255, 0, 0), (255, 255, 255), (0, 0, 0)]:
        shown = palette.readable(colour, ground)
        assert style.contrast_ratio(shown, ground) >= 4.5, (themed, colour, shown)
        if style.contrast_ratio(colour, ground) >= 4.5:
            assert shown == colour, "a colour that can be read stays as it is"


def test_a_selected_residue_is_pink_in_every_theme(themed):
    assert palette.SEQ_SELECTED_BG == (255, 96, 176)


def test_the_setting_offers_the_themes_of_emtk():
    from chimol.core.settings.registry import resolve

    assert set(resolve("internal_gui_theme").choices) == {"auto", *theme.THEMES}


class _Boxes:
    """Takes every call and notes the colours in it."""

    _emtk_font = (None, 0.0)

    def __init__(self):
        self.colours = []

    def text_width(self, text):
        return 7.0 * len(text)

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.colours += [one for one in (*args, *kwargs.values()) if isinstance(one, tuple)]
        return call


def test_a_button_is_drawn_in_the_colours_of_the_theme_in_effect():
    before = theme.apply_theme("classic_dark")
    try:
        seen = []
        for name in ("classic_dark", "classic_light"):
            theme.apply_theme(name)
            painter = _Boxes()
            parts.button(painter, 0.0, 0.0, 60.0, 18.0, "ok")
            assert tuple(style.BUTTON) in painter.colours
            seen.append(painter.colours)
        assert seen[0] != seen[1]
    finally:
        theme.apply_theme(before)


@pytest.fixture
def app():
    from chimol.hosts.native.app import ChimolApp

    before = theme.current_theme()
    try:
        app = ChimolApp(size=(640, 480), backend="offscreen")
    except RuntimeError as exc:  # no WebGPU adapter on this machine
        pytest.skip(str(exc))
    yield app
    app.close()
    theme.apply_theme(before)


def test_a_change_of_the_theme_draws_the_interface_again(app):
    def frame():
        app.renderer.draw_frame()
        gui = app.viewer.gui
        keys = [key for key, _paint in gui.paint_blocks(_Boxes)]
        return keys, app.renderer.grab_image(chrome=True)[..., :3].astype(int)

    theme.apply_theme("dark")
    dark, picture = frame()
    assert frame()[0] == dark, "nothing changed, so nothing is drawn again"
    theme.apply_theme("light")
    light, lighter = frame()
    assert len(light) == len(dark) > 2
    assert not set(light) & set(dark), "every block carries the theme in its key"
    # The menu bar is at the top; its middle is ground without letters.
    assert picture[2, 500].max() < 80 and lighter[2, 500].min() > 180
    # The scene is not the theme's.
    assert (picture[300, 60] == lighter[300, 60]).all()


def test_the_info_panel_has_the_colours_of_the_theme_until_they_are_set(app):
    viewer, do = app.viewer, app.cmd.do
    assert viewer.info_overlay_colors() == {}
    do("set info_text_color, red")
    assert viewer.info_overlay_colors() == {"text": (255, 0, 0, 255)}
    do("set info_text_color, default")
    assert viewer.info_overlay_colors() == {}


def test_the_setting_reaches_the_next_frame(app, monkeypatch):
    from chimol.ui import theme as look

    theme.apply_theme("dark")
    monkeypatch.setattr(look, "_ours", True)        # as in a window of ChiMOL's own
    monkeypatch.setattr(look, "_followed", "dark")
    app.cmd.do("set internal_gui_theme, light")
    app.renderer.draw_frame()
    assert theme.current_theme() == "light"
    app.cmd.do("unset internal_gui_theme")          # the setting is kept in a file


def _run(script: str, settings: Path, **env) -> list[str]:
    """The output of *script* in a process whose theme nobody has chosen yet."""
    env = {**{k: v for k, v in os.environ.items() if k != theme.ENV}, **env}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(Path(theme.__file__).parents[1]), env.get("PYTHONPATH", "")])
    env["CHIMOL_SETTINGS_DIR"] = str(settings)
    done = subprocess.run([sys.executable, "-c", _HEAD + script], env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


_HEAD = """
from emtk import theme
from chimol.ui import theme as look
from chimol.core.settings.config import _DISPLAY_CONFIG
def choose(name):
    _DISPLAY_CONFIG["layout"]["theme"] = name
    look.follow_setting()
    print(theme.current_theme())
"""


def test_a_window_of_its_own_starts_with_the_default_and_follows_the_setting(tmp_path):
    said = _run("print(look.start()); choose('light'); choose('classic_dark'); choose('auto')",
                tmp_path)
    assert said == [theme.DEFAULT, "light", "classic_dark", theme.DEFAULT]


def test_the_setting_is_there_from_the_first_frame(tmp_path):
    said = _run("_DISPLAY_CONFIG['layout']['theme'] = 'light'; print(look.start())", tmp_path)
    assert said == ["light"]


def test_the_environment_variable_goes_before_the_setting_until_that_changes(tmp_path):
    said = _run("_DISPLAY_CONFIG['layout']['theme'] = 'light'\n"
                "print(look.start()); look.follow_setting(); print(theme.current_theme())\n"
                "choose('dark'); choose('auto')", tmp_path, EMTK_THEME="classic_light")
    assert said == ["classic_light", "classic_light", "dark", "classic_light"]


def test_inside_a_program_with_a_theme_the_program_chooses(tmp_path):
    said = _run("theme.apply_theme('light'); print(look.start()); choose('classic_dark')\n"
                "theme.apply_theme('dark'); choose('light')", tmp_path)
    assert said == ["light", "light", "dark"]
