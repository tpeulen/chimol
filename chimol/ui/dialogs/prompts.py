"""Asking for a path: one dialog, one wiring, every host.

The file chooser looks and behaves the same however the viewer was started. It
is drawn in the viewport, because nothing in a browser page may spawn the
process a system dialog needs.

This is the shared half: the two things a host is asked for -- *open a
structure* and *this menu entry names a file* -- expressed once against the
chrome's own :mod:`~chimol.ui.dialogs.file_dialog`. A toolkit houses the
application; picking a file is the application's own business.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from chimol.i18n import mark, tr

__all__ = ["STRUCTURE_FILTER", "file_prompt", "last_open_dir", "open_structure_dialog"]

#: What ``load`` understands, as a dialog filter -- a labelling document
#: included, so opening a ``.fps.json`` through the dialog runs the same
#: plan-loading path that typing its name does.
#: A source string: :func:`open_structure_dialog` translates it as it opens.
STRUCTURE_FILTER = mark(
    "Structure / map / labelling files "
    "(*.pdb *.ent *.gro *.cif *.mmcif *.bcif *.mrc *.map *.ccp4 "
    "*.mrc.gz *.map.gz *.ccp4.gz *.rmf.npz *.dcd *.fps.json);;"
    "All files (*.*)"
)


def last_open_dir(viewer) -> str:
    """Where a file dialog should open: the active object's folder, or home.

    A viewer's file choices cluster -- one session loads from one project
    folder -- so the folder the current structure came from is the best first
    guess anyone has.
    """
    try:
        active = viewer.get_active_object_id()
        entry = viewer.objects.get(str(active)) if active else None
        source = getattr(entry, "source_path", None) if entry else None
        if source:
            parent = Path(source).expanduser().parent
            if parent.is_dir():
                return str(parent)
    except Exception:  # noqa: BLE001 - a guess is not worth a failure
        pass
    return str(Path.home())


def open_structure_dialog(gui, cmd, *, start_dir: Optional[str] = None,
                          title: str | None = None,
                          file_type: str = STRUCTURE_FILTER) -> None:
    """Ask for a structure and ``load`` it.

    What ``load`` with no path does on every host, and therefore what File ▸
    Open and the toolbar's Open button reach.
    """
    from .file_dialog import open_file_dialog  # noqa: PLC0415

    open_file_dialog(
        gui,
        mode="open",
        title=tr(title) if title else tr("Open structure file"),
        file_type=tr(file_type),
        start_dir=start_dir,
        on_choose=lambda path: cmd.do(f'load "{path}"'),
    )


def file_prompt(gui, cmd, line: str, mode: str, title: str,
                name_filter: str, *, start_dir: Optional[str] = None) -> None:
    """Ask for one path and run *line* with ``{text}`` replaced by it.

    The host half of a menu entry with a ``file_prompt`` (``Save Molecule
    As...``, ``Save Image As...``, the exports): the entry supplies the
    template, the dialog supplies the path, and cancelling runs nothing.
    """
    from .file_dialog import open_file_dialog  # noqa: PLC0415

    open_file_dialog(
        gui,
        mode=mode,
        title=tr(title) if title else tr("Choose a file"),
        file_type=tr(name_filter) if name_filter else name_filter,
        start_dir=start_dir,
        on_choose=lambda path: cmd.do(line.replace("{text}", f'"{path}"')),
    )
