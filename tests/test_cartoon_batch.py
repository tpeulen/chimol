"""PRD-128: the cartoon is built in batches and draws the same picture.

The segments of a cartoon are extruded together (one ring computation per
cross-section for every block of every segment), their occlusion is baked in
one dispatch, and the parallel transport of the ribbon's up-vector is
vectorised where every step has a hint. Asserted: the meshes are bit-identical
to the per-segment calls, the transport to the loop, and the rendered cartoons
of 148L and a two-chain DNA-protein complex equal the per-segment build's.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PDB = ROOT / "chimol" / "data" / "demos" / "148l.pdb"


def test_vectorised_transport_is_the_loop_bit_for_bit(monkeypatch):
    from chimol.geometry import cartoon as cg

    rng = np.random.default_rng(1)
    for _ in range(40):
        m = int(rng.integers(2, 300))
        t = rng.normal(size=(m, 3))
        t /= np.linalg.norm(t, axis=1)[:, None]
        h = rng.normal(size=(m, 3))
        fast = np.zeros((m, 3))
        assert cg._transport_ups_vectorised(t, h, True, fast)
        slow = np.zeros((m, 3))
        monkeypatch.setattr(cg, "_transport_ups_vectorised", lambda *a: False)
        cg._transport_ups(t, h, True, slow)
        monkeypatch.undo()
        assert np.array_equal(fast, slow)


def _segments(app):
    """The per-segment arguments the scene builder passed, captured."""
    import chimol.core.viewer.scene as scene

    captured = []
    real = scene._generate_cartoon_tube_arrays_many

    def spy(calls):
        captured.extend(dict(c) for c in calls)
        return real(calls)

    scene._generate_cartoon_tube_arrays_many = spy
    try:
        entry = next(iter(app.viewer.objects.values()))
        entry.built_scene_objects = None
        app.viewer.update_view()
    finally:
        scene._generate_cartoon_tube_arrays_many = real
    return captured


@pytest.fixture
def app(tmp_path, monkeypatch):
    pytest.importorskip("wgpu")
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(400, 300), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    yield app
    app.close()


def _load(app, path):
    app.cmd.do(f"load {path}")
    app.cmd.do("hide everything")
    app.cmd.do("show cartoon")


def _structures():
    out = [PDB]
    rtd = Path("~/dev/chisurf/test/data/atomic_coordinates/pdb_files/1rtd.pdb").expanduser()
    if rtd.exists():
        out.append(rtd)
    return out


@pytest.mark.parametrize("path", _structures(), ids=lambda p: p.stem)
def test_batched_meshes_equal_the_per_segment_calls(app, path):
    from chimol.geometry.cartoon import (
        _generate_cartoon_tube_arrays, _generate_cartoon_tube_arrays_many,
    )

    _load(app, path)
    calls = _segments(app)
    assert calls
    batched = _generate_cartoon_tube_arrays_many(calls)
    for kw, got in zip(calls, batched):
        want = _generate_cartoon_tube_arrays(**kw)
        assert (got is None) == (want is None)
        if want is None:
            continue
        for a, b in zip(got, want):
            assert (a is None) == (b is None)
            if a is not None:
                assert a.shape == b.shape and np.array_equal(a, b)


@pytest.mark.parametrize("path", _structures(), ids=lambda p: p.stem)
def test_batched_cartoon_draws_the_per_segment_picture(app, path, monkeypatch):
    import chimol.core.viewer.scene as scene
    from chimol.geometry.cartoon import _generate_cartoon_tube_arrays

    _load(app, path)
    app.cmd.do("orient")
    batched = app.renderer.grab_image(chrome=False).astype(int)

    # The old route: one tube call and one occlusion bake per segment.
    monkeypatch.setattr(scene, "_generate_cartoon_tube_arrays_many",
                        lambda calls: [_generate_cartoon_tube_arrays(**c) for c in calls])
    viewer = app.viewer
    real = type(viewer)._shade_by_occlusion_batch

    def one_at_a_time(self, items, **kw):
        out = []
        for item in items:
            out += real(self, [item], **kw)
        return out

    monkeypatch.setattr(type(viewer), "_shade_by_occlusion_batch", one_at_a_time)
    entry = next(iter(viewer.objects.values()))
    entry.built_scene_objects = None
    viewer.update_view()
    single = app.renderer.grab_image(chrome=False).astype(int)
    assert (batched.max(-1) > 0).mean() > 0.05
    assert np.abs(batched - single).max() <= 1


# -- round 5: each segment written once ------------------------------------- #

@pytest.mark.parametrize("path", _structures(), ids=lambda p: p.stem)
def test_a_segment_written_once_equals_its_blocks_finished_one_by_one(app, path):
    """`_ExtrusionBatch.finish` assembles a segment straight from the rings;
    it equals finishing every block on its own and concatenating them."""
    from chimol.geometry import cartoon as cg

    _load(app, path)
    calls = _segments(app)
    batch = cg._ExtrusionBatch()
    cg._ACTIVE_BATCH = batch
    try:
        outs = [cg._generate_cartoon_tube_arrays(**kw) for kw in calls]
    finally:
        cg._ACTIVE_BATCH = None
    batch.run()
    arrows = 0
    for out in outs:
        if not isinstance(out, cg._DeferredCartoon):
            continue
        once = batch.finish(out.results)
        blocks = cg._concat_blocks([batch._finish_job(r) if isinstance(r, dict) else r
                                    for r in out.results])
        arrows += sum(1 for r in out.results if isinstance(r, dict) and r["arrow"] is not None)
        for a, b in zip(once, blocks):
            assert a.shape == b.shape and np.array_equal(a, b)
    assert arrows > 0          # the arrowheads' fans were exercised


def test_segment_bounds_without_the_per_residue_loop():
    from chimol.core.viewer.scene import _segment_bounds_vectorised

    def loop(res, chains, n):
        bounds, start = [], 0
        for i in range(n - 1):
            gap = str(chains[i]).strip() != str(chains[i + 1]).strip()
            gap = gap or int(res[i + 1]) - int(res[i]) != 1
            if gap:
                if i + 1 - start >= 2:
                    bounds.append((start, i + 1))
                start = i + 1
        if n - start >= 2:
            bounds.append((start, n))
        return bounds or ([(0, n)] if n >= 2 else [])

    rng = np.random.default_rng(3)
    for _ in range(200):
        n = int(rng.integers(2, 60))
        res = np.cumsum(rng.choice([1, 1, 1, 2, -3], size=n))
        chains = rng.choice(np.array(["A", " A", "B"]), size=n)
        assert _segment_bounds_vectorised(res, chains, n) == loop(res, chains, n)
    assert _segment_bounds_vectorised(np.array(["1", "2"]), None, 2) is None
