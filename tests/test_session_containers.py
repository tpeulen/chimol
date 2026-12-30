"""PRD-120: a session brings its streamed containers back, where they were and as they looked."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chimol.core.services.session import load_session, save_session

pytest.importorskip("wgpu")

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"


@pytest.fixture
def cloud(tmp_path):
    from chimol.render.chm import build_smlm

    rng = np.random.default_rng(4)
    xyz = rng.normal(0.0, 1.5, (4000, 3)) + [4.0, 0.0, 0.0]
    return build_smlm(xyz, np.full((4000, 2), 0.4), np.tile([[1.0, 0.9, 0.2, 1.0]], (4000, 1)),
                      tmp_path / "cloud", units="nm", opacity=np.full(4000, 0.2),
                      chunk_atoms=1024, levels=2)


@pytest.fixture
def make_app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    apps = []

    def make():
        try:
            app = ChimolApp(size=(320, 240), backend="offscreen")
        except RuntimeError as exc:  # pragma: no cover
            pytest.skip(str(exc))
        app.renderer._internal_gui._persist_enabled = False
        apps.append(app)
        return app

    yield make
    for app in apps:
        app.close()


def _picture(app):
    return app.renderer.grab_image(chrome=False)[:, :, :3].astype(int)


@pytest.mark.parametrize("order", ["structure first", "container first"])
def test_the_picture_comes_back(make_app, cloud, tmp_path, order):
    first = make_app()
    lines = [f"load {PDB}", f"stream {cloud}, 6"]
    for line in lines if order == "structure first" else lines[::-1]:
        first.cmd.do(line)
    first.cmd.do("turn y, 30")
    want = _picture(first)
    first.cmd.do("delete all")
    empty = _picture(first)

    second = make_app()
    for line in lines if order == "structure first" else lines[::-1]:
        second.cmd.do(line)
    second.cmd.do("turn y, 30")
    viewer = second.viewer
    saved = save_session(viewer, tmp_path / "s.cms")
    assert saved["skipped"] == []

    third = make_app()
    third.cmd.do(f"stream {cloud}")  # what is open before the load goes
    target = third.viewer
    before = target.container
    loaded = load_session(target, tmp_path / "s.cms")
    assert loaded["objects"] == 2 and loaded["skipped"] == []
    assert target.container is not before
    assert target.container.detail_px == 6.0 and not target.container.adaptive
    got = _picture(third)
    assert np.abs(want - empty).max() > 60
    assert np.abs(got - want).max() <= 2


def test_a_missing_container_is_named(make_app, cloud, tmp_path):
    app = make_app()
    app.cmd.do(f"load {PDB}")
    app.cmd.do(f"stream {cloud}")
    viewer = app.viewer
    save_session(viewer, tmp_path / "s.cms")
    app.cmd.do("delete all")
    cloud.unlink()
    loaded = load_session(viewer, tmp_path / "s.cms")
    assert loaded["objects"] == 2 and viewer.container is None
    assert any(str(cloud) in note for note in loaded["skipped"])
