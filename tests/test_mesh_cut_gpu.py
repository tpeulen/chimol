"""PRD-129 N3: mesh clusters cut and culled on the GPU, one indirect draw.

A mesh above the gate is drawn from its cluster DAG (N2): ``mesh_cull.wgsl``
keeps the clusters on the cut that are inside the frustum and compacts their
indices; the mesh pipeline draws them with ``drawIndexedIndirect``. Asserted:
the GPU keeps exactly the indices the CPU reference keeps (read back from the
indirect arguments); a zoom through the levels never shows the green core
through a crack, in the rendered frame; a close-up culls clusters off screen;
at tau 0 the picture is the plain mesh's; below the gate (and with
``nanite_meshes`` off, the default) nothing is built and the frame is
bit-identical.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render.nanite import lod, meshes

pytest.importorskip("wgpu")


def _icosphere(level: int):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(level):
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        e.sort(1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        mid = len(v) + inv.reshape(3, -1).T
        v = np.concatenate([v, (v[u[:, 0]] + v[u[:, 1]]) / 2])
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        ab, bc, ca = mid[:, 0], mid[:, 1], mid[:, 2]
        f = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1),
                            np.stack([c, ca, bc], 1), np.stack([ab, bc, ca], 1)])
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    v = v * (1 + 0.1 * np.sin(5 * v[:, :1]) * np.cos(3 * v[:, 1:2]))
    return v, f


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
        return adapter.request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


@pytest.fixture(scope="module")
def sphere():
    v, f = _icosphere(5)
    n = v / np.linalg.norm(v, axis=1, keepdims=True)
    return v.astype(np.float32), f, n.astype(np.float32)


def _scene(sphere, core_radius=None):
    from chimol.render import pack, scene

    v, f, n = sphere
    mesh = scene.Geometry(kind="mesh", positions=v, indices=f.reshape(-1).astype(np.uint32),
                          normals=n, colors=np.tile([[0.8, 0.25, 0.2, 1.0]], (len(v), 1)))
    objects = [scene.SceneObject("surface", mesh)]
    if core_radius is not None:
        core = scene.Geometry(
            kind="points", positions=np.zeros((1, 3), np.float32),
            colors=np.array([[0.0, 1.0, 0.0, 1.0]], np.float32),
            radii=np.array([core_radius], np.float32), meta={"world_radius": True, "unlit": True})
        objects.append(scene.SceneObject("core", core))
    return pack.pack_scene(scene.Scene(objects=objects, center=(0.0, 0.0, 0.0), radius=1.2))


def _state(distance, x=0.0):
    return [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -distance, x, 0.0, 0.0,
            max(distance - 2.0, 0.05), distance + 2.0, -30.0]


def _render(device, packed, state, size=320):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    renderer = WgpuMeshRenderer(size, size, device=device)
    image = renderer.render(packed, state, depth_cue={"enabled": False})
    return image, renderer


@pytest.fixture
def gate(monkeypatch, tmp_path):
    monkeypatch.setenv("CHIMOL_NANITE_MESHES", "on")
    monkeypatch.setenv("CHIMOL_NANITE_MESH_MIN", "1000")
    # The simplified levels in the frame that wants them, cached per test.
    monkeypatch.setenv("CHIMOL_DAG_THREAD", "0")
    monkeypatch.setenv("CHIMOL_DAG_CACHE", str(tmp_path / "dag"))
    return monkeypatch


def _entry(renderer):
    return next(iter(renderer.__dict__["_mesh_dag_cache"].values()))


def _dag(renderer):
    """The DAG the frame drew from: the full one once built, else the leaves."""
    entry = _entry(renderer)
    return (entry["full"] or entry["leaves"])[1]


def _drawn_indices(renderer) -> int:
    state = next(iter(renderer.__dict__["_mesh_culler_state"]._objects.values()))
    args = np.frombuffer(renderer.device.queue.read_buffer(state["args"]), np.uint32)
    return int(args[0])


def _camera(renderer, distance, size=320, x=0.0):
    """``(eye, scale, ortho)`` and the frustum planes of ``_state(distance)``."""
    eye = np.array([x, 0.0, distance])
    scale = size / 2.0 / np.tan(np.radians(15.0))
    return eye, scale


def test_the_gpu_keeps_what_the_cpu_cut_keeps(device, sphere, gate):
    gate.setenv("CHIMOL_NANITE_TAU", "3")
    packed = _scene(sphere)
    for distance in (2.4, 6.0, 20.0, 80.0):
        image, renderer = _render(device, packed, _state(distance))
        dag = _dag(renderer)
        eye, scale = _camera(renderer, distance)
        keep = meshes.select(dag, eye, scale, False, 3.0)
        # Everything in front of this camera is on screen except at 2.4.
        if distance > 3.0:
            assert _drawn_indices(renderer) == int(dag.count[keep].sum()), distance
        else:
            assert 0 < _drawn_indices(renderer) <= int(dag.count[keep].sum())
        assert image.any(-1).mean() > 0.001


def test_no_crack_shows_the_core_through_a_zoom(device, sphere, gate):
    gate.setenv("CHIMOL_NANITE_TAU", "4")
    mixed = 0
    for distance in np.geomspace(2.2, 60.0, 9):
        packed = _scene(sphere, core_radius=0.5)
        image, renderer = _render(device, packed, _state(distance))
        dag = _dag(renderer)
        eye, scale = _camera(renderer, distance)
        sel = lod.select(dag.lod, eye, scale, False, 4.0)
        mixed += len(np.unique(dag.level[sel])) > 1
        core = 0.9 - float(dag.lod[sel, 8].max()) - 0.03
        if core < 0.05:
            continue
        image, _ = _render(device, _scene(sphere, core_radius=core), _state(distance))
        rgb = image.astype(int)
        green = int(((rgb[..., 1] > 60) & (rgb[..., 1] > 2 * (rgb[..., 0] + rgb[..., 2]))).sum())
        assert green == 0, f"crack at distance {distance:.1f}"
    assert mixed >= 3, "control: the cuts must mix levels"


def test_a_close_up_culls_what_is_off_screen(device, sphere, gate):
    gate.setenv("CHIMOL_NANITE_TAU", "1")
    _, renderer = _render(device, _scene(sphere), _state(1.6, x=0.9))
    dag = _dag(renderer)
    leaves = int(dag.count[dag.level == 0].sum())
    assert 0 < _drawn_indices(renderer) < leaves // 2


def test_at_tau_zero_the_picture_is_the_plain_meshes(device, sphere, gate, monkeypatch):
    gate.setenv("CHIMOL_NANITE_TAU", "0")
    packed = _scene(sphere)
    got, renderer = _render(device, packed, _state(5.0))
    assert "_mesh_culler_state" in renderer.__dict__
    monkeypatch.setenv("CHIMOL_NANITE_MESHES", "off")
    want, plain = _render(device, packed, _state(5.0))
    assert "_mesh_culler_state" not in plain.__dict__
    a, b = got.astype(int), want.astype(int)
    cov_a, cov_b = a.any(-1), b.any(-1)
    iou = (cov_a & cov_b).sum() / max((cov_a | cov_b).sum(), 1)
    assert iou >= 0.999
    assert (np.abs(a - b).max(axis=2) > 8).mean() < 0.002


def test_under_the_gate_nothing_changes(device, sphere, monkeypatch):
    packed = _scene(sphere)
    monkeypatch.delenv("CHIMOL_NANITE_MESHES", raising=False)
    base, plain = _render(device, packed, _state(5.0))
    # Default (off): nothing built.
    assert "_mesh_dag_cache" not in plain.__dict__
    # On, but the mesh is under the gate: nothing built, bit-identical.
    monkeypatch.setenv("CHIMOL_NANITE_MESHES", "on")
    got, renderer = _render(device, packed, _state(5.0))
    assert "_mesh_dag_cache" not in renderer.__dict__
    assert np.array_equal(base, got)


# -- PRD-129 item 3: lazy, cached builds ------------------------------------


def test_a_close_up_builds_only_the_leaves(device, sphere, gate):
    """Too close for any simplified level to pass: no simplification runs."""
    gate.setenv("CHIMOL_NANITE_TAU", "1")
    _, renderer = _render(device, _scene(sphere), _state(1.6, x=0.9))
    entry = _entry(renderer)
    assert entry["full"] is None and entry["future"] is None
    assert int(entry["leaves"][1].level.max()) == 0


def test_a_far_view_builds_the_levels_and_the_cache_serves_the_next(device, sphere, gate,
                                                                   monkeypatch):
    from chimol.geometry import clusters

    gate.setenv("CHIMOL_NANITE_TAU", "4")
    calls = []
    real = clusters.build

    def counting(*a, **k):
        calls.append(k.get("max_levels", 24))
        return real(*a, **k)

    monkeypatch.setattr(clusters, "build", counting)
    packed = _scene(sphere)
    first, renderer = _render(device, packed, _state(60.0))
    full = _entry(renderer)["full"][1]
    assert int(full.level.max()) >= 3
    assert sorted(calls) == [0, 24]                 # the leaves, then the levels once
    calls.clear()
    second, renderer = _render(device, packed, _state(60.0))
    assert calls == [0], "the levels came from the disk cache"
    cached = _entry(renderer)["full"][1]
    assert cached.timings.get("cached")
    for name in ("positions", "indices", "lod", "first", "count", "bounds"):
        assert np.array_equal(getattr(cached, name), getattr(full, name)), name
    assert np.array_equal(first, second)


def test_the_leaves_draw_while_the_levels_build_in_the_background(device, sphere, gate,
                                                                   monkeypatch):
    import threading

    from chimol.render.nanite import meshes as nm

    gate.setenv("CHIMOL_NANITE_TAU", "4")
    gate.setenv("CHIMOL_DAG_THREAD", "1")
    release = threading.Event()
    real = nm.build

    def slow(geom):
        release.wait(30)
        return real(geom)

    monkeypatch.setattr(nm, "build", slow)
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    renderer = WgpuMeshRenderer(320, 320, device=device)
    packed = _scene(sphere)
    leaves_frame = renderer.render(packed, _state(60.0), depth_cue={"enabled": False})
    entry = _entry(renderer)
    assert entry["full"] is None and entry["future"] is not None
    assert leaves_frame.any(-1).mean() > 0.0005        # the leaves drew
    release.set()
    entry["future"].result(60)
    renderer.render(packed, _state(60.0), depth_cue={"enabled": False})
    assert _entry(renderer)["full"] is not None
    assert int(_dag(renderer).level.max()) >= 3
