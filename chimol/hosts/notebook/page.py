"""Notebook initialization around the existing browser surface."""
from __future__ import annotations

import json
import pathlib

from ..web.page import Page


class NotebookPage(Page):
    """The normal browser viewer with a notebook's files and startup script."""

    def startup(self) -> None:
        # Initialization runs after emtk boot, through callPromising: commands
        # such as ray/PNG may read GPU buffers and need a suspendable stack.
        from ...core.settings.registry import set_setting

        root = pathlib.Path(__file__).parent
        (root / "files").mkdir(exist_ok=True)
        startup = json.loads((root / "startup.json").read_text(encoding="utf-8"))
        # Old saved snapshots carried only the action list.
        options = startup if isinstance(startup, dict) else {}
        self.actions = options.get("actions", startup)
        self.minimal = options.get("minimal", False)
        # Apply the notebook default before user commands, so an explicit
        # bg_color still wins and raster/ray output use the same background.
        self.cmd.bg_color("white")
        if not options.get("include_demos", True):
            self.gui.menubar = [(title, entries) for title, entries in self.gui.menubar if title != "Demo"]
        set_setting("show_command_line", options.get("command_line", not self.minimal))
        if self.minimal:
            self.gui.visible = False
            self.gui.sequence_visible = False
            self.gui.draw_windows = False
            self.gui.menus_visible = False
            for name in ("show_menubar", "show_toolbar", "show_status"):
                set_setting(name, False)
            self.host.show_load_info = False
            self.host.viewer.set_system_info_visible(False)

    def user_files_dir(self) -> str:
        """Prefer mounted/dropped files, then the notebook's captured inputs."""
        from emtk.web.page import user_files_dir

        return user_files_dir(str(pathlib.Path(__file__).parent / "files"))

    def initialize(self) -> None:
        root = pathlib.Path(__file__).parent
        for action in self.actions:
            kind = action["kind"]
            if kind == "load":
                self.cmd.load(str(root / action["path"]), object=action["name"])
            elif kind == "fetch":
                self.cmd.fetch(action["code"], name=action["name"], type=action["type"])
            elif kind == "command":
                self.cmd.do(action["line"])
            else:
                raise ValueError(f"Unknown notebook startup action: {kind!r}")


def make_app() -> NotebookPage:
    return NotebookPage()
