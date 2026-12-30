"""PRD-124: a splat field that would come out the same is kept, and only then.

Every picture is compared with one of a renderer that kept nothing, so a knob
the comparison forgot shows as a stale picture.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render.chm import ChmIndex, ChunkResidency, ContainerView, build_smlm

pytest.importorskip("wgpu")

SIZE = (320, 240)


@pytest.fixture(scope="module")
def cloud(tmp_path_factory):
    rng = np.random.default_rng(4)
    xyz = np.concatenate([rng.normal(0.0, 3.0, (12_000, 3)),
                          rng.normal(0.0, 3.0, (3_000, 3)) + [80.0, 0.0, 0.0]])
    path = build_smlm(xyz, np.full((len(xyz), 2), 2.0), np.tile([[1.0, 0.9, 0.2, 1.0]], (len(xyz), 1)),
                      tmp_path_factory.mktemp("cloud") / "cloud", units="nm",
                      opacity=np.full(len(xyz), 0.05), chunk_atoms=1024, levels=2)
    index = ChmIndex.open(path)
    yield index
    index.close()


def _renderer():
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    try:
        renderer = WgpuMeshRenderer(*SIZE)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    renderer.SPLAT_GAUSS = (0.25, 2.0, 1.0, 0.5)
    return renderer


class Viewed:
    """One renderer with its own view of the cloud."""

    def __init__(self, index):
        self.renderer = _renderer()
        self.view = ContainerView(index=index, residency=ChunkResidency(index, 64 << 20))

    def picture(self, *, turn=0.0, **options):
        from chimol.render import pack, scene

        view, c, s = self.view, float(np.cos(turn)), float(np.sin(turn))
        empty = pack.pack_scene(scene.Scene(objects=[], center=tuple(view.center), radius=view.radius))
        state = [c, 0, -s, 0, 1, 0, s, 0, c, 0.0, 0.0, -float(view.radius * 2.2),
                 *view.center, 0.1, float(view.radius * 20.0), 45.0]
        return self.renderer.render(empty, state, container=view, **options)


@pytest.fixture
def still(cloud):
    viewed = Viewed(cloud)
    for _ in range(12):  # until the choice of chunks has settled
        picture = viewed.picture()
        if viewed.renderer.field_kept:
            return viewed, picture
    pytest.fail("a still camera never kept the field")


def test_a_still_camera_draws_no_splats(still):
    viewed, first = still
    before = viewed.renderer.fields_kept
    drawn = []
    original = viewed.renderer._splat_draw
    viewed.renderer._splat_draw = lambda *args, **kwargs: (drawn.append(1), original(*args, **kwargs))
    for _ in range(3):
        assert np.array_equal(viewed.picture(), first)
    assert viewed.renderer.fields_kept == before + 3 and not drawn


@pytest.mark.parametrize("change", ["turn", "exposure", "decay", "section", "size", "weights"])
def test_every_change_draws_the_field_again(still, cloud, change):
    viewed, first = still
    renderer, options = viewed.renderer, {}

    def apply(target):
        if change == "turn":
            options["turn"] = 0.4
        elif change == "exposure":
            target.renderer.SPLAT_GAUSS = (0.25, 0.8, 1.0, 1.5)
        elif change == "decay":
            target.renderer.SPLAT_GAUSS = (1.5, 2.0, 1.0, 0.5)
        elif change == "section":
            options["section"] = [np.array([1.0, 0.0, 0.0, -float(target.view.center[0])])]
        elif change == "size":
            target.renderer.resize(200, 160)
        else:
            select = target.view.select

            def faded(*args, **kwargs):
                chosen = select(*args, **kwargs)
                target.view.weight = np.tile([0.5, 1.0], (len(chosen), 1)).astype(np.float32)
                return chosen

            target.view.select = faded

    apply(viewed)
    changed = viewed.picture(**options)
    assert not renderer.field_kept
    if change not in ("decay", "weights"):  # a cloud has no decay; half of everything is normalised away
        assert changed.shape != first.shape or not np.array_equal(changed, first)
    fresh = Viewed(cloud)
    fresh.picture()
    apply(fresh)
    for _ in range(12):
        expected = fresh.picture(**options)
        kept = viewed.picture(**options)
    assert np.array_equal(kept, expected)


def test_a_failed_frame_leaves_no_field(still, monkeypatch):
    viewed, first = still
    renderer = viewed.renderer
    with monkeypatch.context() as patch:
        patch.setattr(renderer, "_resolve_gauss", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            viewed.picture(turn=0.4)
    viewed.picture()
    assert not renderer.field_kept
