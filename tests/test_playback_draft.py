"""A playing movie draws draft frames whatever its rate; pausing bakes the frame it stops on."""
from __future__ import annotations

import time

from chimol.core.services.playback import Playback


class _Viewer:
    def __init__(self):
        self.position, self.draft, self.views = 0.0, False, 0
        self.movie_step, self.movie_interpolate = 1.0, 1

    def get_total_frames(self):
        return 10

    def get_frame_position(self):
        return self.position

    def set_frame_position(self, p):
        self.position = p
        time.sleep(0.05)   # a slow frame: rate alone would never call this playback

    def begin_scrub(self):
        self.draft = True

    def end_scrub(self):
        self.draft = False

    def update_view(self):
        self.views += 1


def test_slow_playback_still_draws_drafts_and_pause_bakes():
    v = _Viewer()
    pb = Playback(v)
    pb.play(1)
    pb.pump(now=time.perf_counter() + 1.0)
    assert v.draft, "a playing step is a scrub, however slow"
    pb.pause()
    assert not v.draft and v.views == 1, "the frame it stops on is drawn at full quality"


def test_a_slow_computer_scrubs_in_drafts_too(monkeypatch):
    """Frames in a row, each of which takes a second to draw: it is the pause between them that
    makes a movie. Counted from start to start none was one, and each paid for the shading."""
    from chimol.core.viewer import HeadlessViewer, trajectory

    clock = [100.0]
    monkeypatch.setattr(trajectory.time, "perf_counter", lambda: clock[0])
    viewer = HeadlessViewer()
    viewer._total_frames = 20
    monkeypatch.setattr(viewer, "_sync_timeline_length", lambda: None)
    drafts = []

    def slow_view(*args, **kwargs):
        drafts.append(viewer._draft_quality)
        clock[0] += 1.0

    monkeypatch.setattr(viewer, "update_view", slow_view)
    viewer.set_current_frame(3)
    for frame in (4, 5, 6):
        clock[0] += 0.02
        viewer.set_current_frame(frame)
    assert drafts == [False, True, True, True]
    clock[0] += 1.0
    viewer.set_current_frame(9)
    assert drafts[-1] is False, "a frame after a pause is a picture to look at"
