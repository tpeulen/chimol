"""ChimolApp hands its Viewer the options an embedder gives it.

A host whose coordinates are in Angstrom (ChiSurf) passes ``scale_factor=1.0``.
An app that ignores it draws the same structure at the nanometre scale (10x).
"""

from __future__ import annotations

import pytest


def test_viewer_options_reach_the_viewer():
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(backend="offscreen", size=(400, 300), scale_factor=1.0,
                        representation_mode="atoms")
    except RuntimeError as problem:  # no WebGPU adapter on this machine
        pytest.skip(str(problem))
    try:
        assert app.viewer.scale_factor == 1.0
    finally:
        app.close()
