"""``labels`` and ``ray_image`` are claimed by the hosts that really draw them.

Both are drawn by the shared :class:`~chimol.viewport.canvas.CanvasRenderer`:
label quads go into the frame's ``chrome`` and a traced frame into its
``overlay`` (:meth:`~chimol.viewport.canvas.CanvasRenderer.frame_arguments`).
The desktop window (``CanvasView``) and the browser page (whose renderer is a
``SceneSink``) both draw from that description, so both claim the two features
-- and the claim is checked here against the frame, not believed.
"""

from __future__ import annotations

import numpy as np


def _sink():
    from chimol.core.viewer import Viewer

    viewer = Viewer()  # the page's renderer class: SceneSink
    sink = viewer.renderer
    sink.resize_viewport(640, 480)
    return sink


def test_a_label_reaches_the_frame():
    # PRD-128 WP10: 3-D labels are scene overlays, drawn by the renderer from
    # `frame_arguments()["labels"]` (depth-tested on request, in every export);
    # they no longer ride in the chrome. Every host draws from this dict.
    from chimol.viewport.canvas import Label

    sink = _sink()
    plain = sink.frame_arguments()
    assert plain["labels"] is None
    sink._labels = [Label(np.zeros(3), "LABEL", (1.0, 1.0, 1.0, 1.0))]
    arguments = sink.frame_arguments()
    assert [label.text for label in arguments["labels"]] == ["LABEL"]
    assert arguments["label_style"]["size"] > 0
    assert len(arguments["chrome"]) == len(plain["chrome"])


def test_a_traced_frame_reaches_the_frames_overlay():
    sink = _sink()
    assert sink.frame_arguments()["overlay"] is None
    assert sink.show_ray_image(np.full((50, 80, 4), 200, np.uint8))
    overlay = sink.frame_arguments()["overlay"]
    assert overlay is not None and overlay.shape[:2] == (480, 640)


def test_both_hosts_claim_what_they_draw():
    from chimol.hosts.native.canvas import CanvasView
    from chimol.hosts.web.page import Page
    from chimol.testing.parity import HOST_FEATURES

    keys = dict(HOST_FEATURES)
    for host in (CanvasView._BASE_FEATURES, Page.supported_features):
        assert {"labels", "ray_image"} <= host
        assert host <= set(keys)
