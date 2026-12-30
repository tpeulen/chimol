"""The section panel's eye, and the index it hangs on.

An eye that hides a plane is only safe if the panel and the viewer agree on
what "plane 1" means. They did not: the panel listed ``viewer.sections``,
which is the *enabled* planes flattened for the renderer, while
``update_section`` and ``remove_section`` index ``section_planes``, which
counts hidden ones too. The two agree exactly while everything is visible --
so the bug could not appear until the eye existed, and would then have moved
or deleted the wrong plane on the first click.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from chimol.core.camera.section import coerce
from chimol.ui.panels.section import SectionWindow


class _Viewer:
    """Only the section API the panel touches."""

    def __init__(self):
        self._sections = [coerce((1.0, 0.0, 0.0, -10.0)),
                          coerce((0.0, 1.0, 0.0, -20.0)),
                          coerce((0.0, 0.0, 1.0, -30.0))]

    @property
    def section_planes(self):
        return list(self._sections)

    @property
    def sections(self):
        return [plane.vector for plane in self._sections if plane.enabled]

    def enable_section(self, index, on=None):
        plane = self._sections[index]
        wanted = (not plane.enabled) if on is None else bool(on)
        self._sections[index] = replace(plane, enabled=wanted)
        return wanted

    def update_section(self, index, plane):
        old = self._sections[index]
        self._sections[index] = replace(coerce(plane), id=old.id,
                                        name=old.name, enabled=old.enabled)

    def remove_section(self, index=None):
        if index is None:
            self._sections = []
        else:
            del self._sections[index]


class _Painter:
    """Enough painter for the panel to lay itself out."""

    def line_height(self):
        return 14.0

    def fill_rect(self, *args, **kwargs):
        pass

    def stroke_rect(self, *args, **kwargs):
        pass

    def text(self, *args, **kwargs):
        pass

    def text_width(self, string):
        return len(string) * 7.0

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class _Rect:
    x = y = 0.0
    w, h = 460.0, 240.0


@pytest.fixture
def panel():
    viewer = _Viewer()
    window = SectionWindow(viewer=viewer, on_change=lambda: None)
    window.draw(_Painter(), _Rect())
    return window, viewer


def _hits(window, kind):
    return [hit for hit in window._hits if hit[4][0] == kind]


def _click(window, hit):
    x, y, w, h, _action = hit
    window.press(x + w * 0.5, y + h * 0.5, _Rect())


def test_every_plane_gets_an_eye(panel):
    window, viewer = panel
    assert len(_hits(window, "enable")) == len(viewer.section_planes) == 3


def test_the_eye_hides_without_deleting(panel):
    window, viewer = panel
    before = viewer.section_planes[1]
    _click(window, _hits(window, "enable")[1])

    assert [p.enabled for p in viewer.section_planes] == [True, False, True]
    assert len(viewer.sections) == 2, "the renderer stops seeing it"
    assert len(viewer.section_planes) == 3, "but it is still there"
    after = viewer.section_planes[1]
    assert after.id == before.id and after.vector == before.vector


def test_the_eye_toggles_back(panel):
    window, viewer = panel
    _click(window, _hits(window, "enable")[1])
    window.draw(_Painter(), _Rect())
    _click(window, _hits(window, "enable")[1])
    assert all(p.enabled for p in viewer.section_planes)


def test_a_hidden_plane_does_not_shift_the_others(panel):
    """The whole reason the eye needed the index fixed first."""
    window, viewer = panel
    _click(window, _hits(window, "enable")[0])          # hide the first
    window.draw(_Painter(), _Rect())

    was = [p.vector[3] for p in viewer.section_planes]
    nudge = [h for h in _hits(window, "nudge") if h[4][1] == 2 and h[4][2] > 0]
    assert nudge, "plane 2 still has its own nudge button"
    _click(window, nudge[0])

    now = [p.vector[3] for p in viewer.section_planes]
    assert now[0] == was[0] and now[1] == was[1], "only plane 2 moved"
    assert now[2] != was[2]


def test_removing_a_plane_after_hiding_removes_that_plane(panel):
    window, viewer = panel
    _click(window, _hits(window, "enable")[0])
    window.draw(_Painter(), _Rect())
    doomed = viewer.section_planes[2].id
    _click(window, _hits(window, "remove")[2])
    assert doomed not in [p.id for p in viewer.section_planes]
    assert len(viewer.section_planes) == 2
