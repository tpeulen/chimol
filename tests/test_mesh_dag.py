"""PRD-129 N2: the mesh cluster DAG and its locked-boundary simplifier.

The simplifier (`geometry/simplify.py`) must keep a closed mesh closed, keep
locked vertices exactly where they are and stay within the error it reports.
The DAG (`geometry/clusters.py`) must make every cut -- the clusters with
``own <= tau < parent`` -- crack-free: asserted on rendered pixels (a green
core inside a closed surface shows through any crack, and does when a cluster
is removed from the cut) and on the cut's edges, welded by position. The
triangles a cut draws fall with distance roughly as 1/d^2.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.geometry import clusters
from chimol.geometry.simplify import simplify
from chimol.render.nanite import lod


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
    return v, f


def _bumpy(level=5):
    """A closed bumpy sphere; its radius is 1 + 0.1 sin(5x) cos(3y), in [0.9, 1.1]."""
    v, f = _icosphere(level)
    v = v * (1 + 0.1 * np.sin(5 * v[:, :1]) * np.cos(3 * v[:, 1:2]))
    return v, f


def _open_edges(tri):
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e.sort(1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum()), int((c > 2).sum())


def test_simplify_halves_a_closed_mesh_and_keeps_it_closed():
    v, f = _bumpy(5)
    pos, tri, err = simplify(v, f, len(f) // 2)
    assert len(tri) <= len(f) // 2 + 2
    assert _open_edges(tri) == (0, 0)
    # Every surviving vertex stays near the true surface: within the error
    # (distance to the original planes) plus the original chords' sag.
    used = np.unique(tri)
    p = pos[used]
    r = np.linalg.norm(p, axis=1)
    u = p / r[:, None]
    true_r = 1 + 0.1 * np.sin(5 * u[:, 0]) * np.cos(3 * u[:, 1])
    assert np.abs(r - true_r).max() <= err + 0.02
    assert 0.0 < err < 0.05


def test_locked_vertices_and_open_boundaries_do_not_move():
    v, f = _bumpy(4)
    lock = v[:, 2] > 0.5
    keep = v[:, 0] > -0.3                      # an open patch: drop the rest
    f_open = f[keep[f].all(axis=1)]
    pos, tri, _err = simplify(v, f_open, len(f_open) // 4, locked=lock)
    assert len(tri) < len(f_open) * 0.6, "control: the patch simplified"
    assert np.array_equal(pos[lock], v[lock])
    # The patch's outline survives exactly: every open edge before is one after.
    def boundary(t):
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        e.sort(1)
        u, c = np.unique(e, axis=0, return_counts=True)
        return {tuple(x) for x in u[c == 1]}
    assert boundary(f_open) == boundary(tri)


@pytest.fixture(scope="module")
def dag():
    v, f = _bumpy(5)
    normals = v / np.linalg.norm(v, axis=1, keepdims=True)
    return clusters.build(v, f, normals=normals)


def test_dag_errors_and_spheres_are_monotone(dag):
    has = dag.group >= 0
    assert (dag.lod[has, 9] >= dag.lod[has, 8]).all(), "a group less exact than its member"
    gap = (np.linalg.norm(dag.lod[has, 4:7] - dag.lod[has, 0:3], axis=1)
           + dag.lod[has, 3] - dag.lod[has, 7])
    assert (gap <= 1e-4 + 1e-3 * dag.lod[has, 7]).all(), "a LOD sphere outside its group's"
    assert (dag.lod[dag.level == 0, 8] == 0).all()
    # Clusters made from one group share its error and sphere.
    for lv in range(1, int(dag.level.max()) + 1):
        m = dag.level == lv
        assert len(np.unique(dag.lod[m, 8])) <= m.sum()
    leaves = int(dag.count[dag.level == 0].sum()) // 3
    level1 = int(dag.count[dag.level == 1].sum()) // 3
    assert level1 <= leaves // 2 + 8


@pytest.mark.parametrize("ortho", [False, True])
def test_every_cut_is_watertight(dag, ortho):
    """No open edge in any cut, from 30 random cameras (welded by position)."""
    rng = np.random.default_rng(1)
    levels_seen = set()
    for _ in range(30):
        eye = rng.normal(size=3)
        eye *= rng.uniform(1.5, 200.0) / np.linalg.norm(eye)
        tau = float(rng.uniform(0.25, 16.0))
        scale = float(rng.uniform(100.0, 2000.0)) if not ortho else float(
            np.exp(rng.uniform(np.log(5.0), np.log(5000.0))))
        sel = lod.select(dag.lod, eye, scale, ortho, tau)
        levels_seen.update(np.unique(dag.level[sel]).tolist())
        assert clusters.watertight(dag, sel) == 0
    assert len(levels_seen) >= 4, "control: the cameras must reach several levels"
    # Control: dropping one cluster opens the cut.
    sel = lod.select(dag.lod, np.array([0.0, 0.0, 6.0]), 500.0, False, 2.0)
    sel[np.flatnonzero(sel)[0]] = False
    assert clusters.watertight(dag, sel) > 0


def test_triangles_fall_with_distance_and_stay_under_tau(dag):
    """The drawn triangle count falls steadily with distance, never above tau.

    How fast it falls is the surface's: a smooth one simplifies with error
    growing as the square of the edge length, so triangles fall as ~1/d (this
    bumpy sphere: slope ~ -1); a surface rough at every scale, like a
    molecular surface, as ~1/d^2 (PRD-129 "Verified" measures 3J9M's).
    """
    distances = np.geomspace(4.0, 40.0, 8)
    tris = []
    for d in distances:
        eye = np.array([0.0, 0.0, d])
        sel = lod.select(dag.lod, eye, 1000.0, False, 1.0)
        own = lod.projected_error(dag.lod[sel, 0:4], dag.lod[sel, 8], eye, 1000.0, False)
        assert (own <= 1.0).all()
        tris.append(dag.count[sel].sum() / 3)
    assert all(b <= a for a, b in zip(tris, tris[1:])), tris
    assert tris[0] >= 4 * tris[-1], tris
    slope = np.polyfit(np.log(distances), np.log(tris), 1)[0]
    assert -2.5 <= slope <= -0.6, slope


# ---- pixels: a green core shows through any crack ----------------------------

wgpu = pytest.importorskip("wgpu")


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
        return adapter.request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


def _render_cut(device, dag, selected, distance, core_radius):
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    tri = dag.triangles(selected)
    used = np.unique(tri)
    remap = np.full(len(dag.positions), -1, dtype=np.intp)
    remap[used] = np.arange(len(used))
    pos = dag.positions[used]
    mesh = scene.Geometry(
        kind="mesh", positions=pos, indices=remap[tri].reshape(-1).astype(np.uint32),
        normals=dag.normals[used], colors=np.tile([[0.8, 0.25, 0.2, 1.0]], (len(pos), 1)))
    core = scene.Geometry(
        kind="points", positions=np.zeros((1, 3), np.float32),
        colors=np.array([[0.0, 1.0, 0.0, 1.0]], np.float32),
        radii=np.array([core_radius], np.float32), meta={"world_radius": True, "unlit": True})
    packed = pack.pack_scene(scene.Scene(
        objects=[scene.SceneObject("surface", mesh), scene.SceneObject("core", core)],
        center=(0.0, 0.0, 0.0), radius=1.2))
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -distance, 0.0, 0.0, 0.0,
             max(distance - 2.0, 0.05), distance + 2.0, -30.0]
    renderer = WgpuMeshRenderer(320, 320, device=device)
    return renderer.render(packed, state, depth_cue={"enabled": False})


def _green(image):
    rgb = image.astype(int)
    return int(((rgb[..., 1] > 60) & (rgb[..., 1] > 2 * (rgb[..., 0] + rgb[..., 2]))).sum())


def test_no_crack_shows_the_core_through_a_zoom(device, dag):
    """Zoom through the levels: never a core pixel; a removed cluster shows it."""
    mixed = 0
    for distance in np.geomspace(2.2, 60.0, 10):
        eye = np.array([0.0, 0.0, distance])
        sel = lod.select(dag.lod, eye, 160.0 / np.tan(np.radians(15.0)), False, 4.0)
        mixed += len(np.unique(dag.level[sel])) > 1
        core = 0.9 - float(dag.lod[sel, 8].max()) - 0.03
        image = _render_cut(device, dag, sel, distance, core)
        assert (image.any(-1)).mean() > 0.001, "control: the surface is in view"
        assert _green(image) == 0, f"crack at distance {distance:.1f}"
    assert mixed >= 3, "control: the cuts must mix levels"
    # Control: a hole in the front of the cut shows the core.
    sel = lod.select(dag.lod, np.array([0.0, 0.0, 3.0]), 160.0 / np.tan(np.radians(15.0)),
                     False, 4.0)
    front = np.flatnonzero(sel & (dag.bounds[:, 2] > 0.5))
    sel[front[: max(len(front) // 4, 1)]] = False
    image = _render_cut(device, dag, sel, 3.0, 0.5)
    assert _green(image) > 0, "control: a hole must show the core"
