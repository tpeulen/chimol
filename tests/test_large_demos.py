"""The large-data demos and the NPC fetch source.

The shipped material (built by ``tools/build_demo_material.py``) exists, the
demo scripts parse, the fetch source routes ``npc-cellN`` to S-BIAD563, and
the volume's ``set`` intercepts move real slice positions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chimol.commands.builtin.loader import _npc_cell_id
from chimol.io.registry import FETCH
from chimol.core.model.volume import VolumeGrid
from chimol.render.vol import build_volume, VolView

DEMO_DIR = Path(__file__).parents[1] / "chimol" / "data" / "demos"


def test_demo_material_ships():
    assert (DEMO_DIR / "npc.smlm.pto").stat().st_size > 10_000
    assert (DEMO_DIR / "npc_model.pdb").exists()
    assert 100_000 < (DEMO_DIR / "npc_ihm_spoke.ihm.npz").stat().st_size < 500_000
    assert (DEMO_DIR / "cryoet.tomo.pto").stat().st_size > 1_000_000
    # the zip budget: cryoET container stays under 25 MB
    assert (DEMO_DIR / "cryoet.tomo.pto").stat().st_size < 25_000_000


def test_demo_scripts_are_registered():
    from chimol.plugins.demos.catalog import DEMOS, _demo_header

    names = {key for key, _title, _note in DEMOS}
    assert {"npc_smlm", "npc_shareloc", "npc_integrative", "cryoet"} <= names
    title, note = _demo_header(DEMO_DIR / "npc_smlm.cml")
    assert "SMLM" in title
    title, note = _demo_header(DEMO_DIR / "npc_integrative.cml")
    assert "3D SMLM average" in title and "7R5J" in note
    title, note = _demo_header(DEMO_DIR / "npc_shareloc.cml")
    assert "ShareLoc" in title and "603,151" in note
    title, note = _demo_header(DEMO_DIR / "cryoet.cml")
    assert "tomogram" in title.lower()


def test_integrative_npc_demo_loads_computed_density_and_human_scaffold():
    """The default NPC scene uses the native SMLM average and same-species context."""
    lines = [
        line.strip()
        for line in (DEMO_DIR / "npc_integrative.cml").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines[0] == "delete all"
    assert "smlm_npc" in lines
    assert "load npc_ihm_spoke.ihm.npz, yeast_npc" not in lines
    assert "stream npc.smlm.pto" not in lines
    assert lines[-1] == "smlm_npc"


def test_cyclic_instances_rebuild_an_eightfold_pore_about_its_world_origin():
    """A deposited spoke can be rotated without orbiting a shifted scene."""
    from chimol.core.model.instances import InstanceSet

    pivot = np.array([-150_000.0, 20_000.0, 5_000.0])
    point = pivot + np.array([5_000.0, 0.0, 300.0])
    instances = InstanceSet.cyclic(8, pivot=pivot)
    homogeneous = np.append(point, 1.0)
    placed = np.einsum("nij,j->ni", instances.transforms, homogeneous)[:, :3]

    np.testing.assert_allclose(
        np.linalg.norm(placed[:, :2] - pivot[:2], axis=1),
        np.full(8, 5_000.0), atol=1e-2,
    )
    np.testing.assert_allclose(placed[:, 2], np.full(8, point[2]), atol=1e-3)
    angles = np.mod(
        np.degrees(np.arctan2(
            placed[:, 1] - pivot[1], placed[:, 0] - pivot[0]
        )),
        360.0,
    )
    np.testing.assert_allclose(np.sort(angles), np.arange(0.0, 360.0, 45.0), atol=1e-3)


def test_instanced_pore_expands_scene_and_camera_bounds():
    """Camera framing measures the complete assembly, not one prototype spoke."""
    from chimol.core.model.instances import InstanceSet
    from chimol.core.viewer.viewer import Viewer
    from chimol.io.structure import load_structure_payload

    class _Sink:
        def set_scene(self, scene):
            self.scene = scene

        def set_container(self, _view):
            pass

        def look_at(self, _target):
            pass

        def fit_to_radius(self, radius):
            self.fitted = radius

    sink = _Sink()
    viewer = Viewer(parent=None, scale_factor=10.0,
                    renderer_factory=lambda *args, **kwargs: sink)
    _structure, payload = load_structure_payload(DEMO_DIR / "npc_ihm_spoke.ihm.npz")
    object_id = viewer.add_payload(payload, name="yeast_npc", fit_camera=False)
    prototype_radius = float(viewer._scene.radius)
    raw_center = viewer.object_raw_center(object_id)
    pivot = -np.asarray(raw_center, dtype=float) * viewer.scale_factor
    prototype_framing = viewer._framing_radius()
    viewer.set_instances(object_id, InstanceSet.cyclic(8, pivot=pivot))

    assert viewer._scene.radius > prototype_radius
    assert sink.fitted == pytest.approx(viewer._scene.radius)

    # ``reset`` frames the assembly by the same box rule ``zoom`` uses, over
    # every copy's atoms -- not the prototype spoke, and not the loose
    # bounding sphere the scene carries.
    from chimol.core.camera.view_state import framing_radius

    instances = InstanceSet.cyclic(8, pivot=pivot)
    atoms = np.asarray(viewer._all_atom_coords, dtype=float)
    rot = instances.transforms[:, :3, :3].astype(float)
    shift = instances.transforms[:, :3, 3].astype(float)
    assembly = (np.einsum("nij,mj->nmi", rot, atoms) + shift[:, None, :]).reshape(-1, 3)
    expected = framing_radius(assembly, scale=viewer.scale_factor)
    assert viewer._framing_radius() == pytest.approx(expected, rel=1e-5)
    assert viewer._framing_radius() > 1.5 * prototype_framing
    assert viewer._framing_radius() <= viewer._scene.radius


def test_instanced_framing_points_over_budget_never_clips(monkeypatch):
    """Over the point budget the box corners are expanded: a superset, never a clip."""
    from chimol.core.camera import view_state
    from chimol.core.model.instances import InstanceSet

    rng = np.random.default_rng(3)
    pts = rng.normal(size=(500, 3)) * [30.0, 5.0, 2.0] + [40.0, 0.0, 0.0]
    tf = InstanceSet.cyclic(8).transforms
    exact = view_state.instanced_framing_points(pts, tf)
    assert exact.shape == (8 * 500, 3)
    monkeypatch.setattr(view_state, "_INSTANCED_POINT_BUDGET", 10)
    corners = view_state.instanced_framing_points(pts, tf)
    assert corners.shape == (8 * 8, 3)
    assert np.all(corners.min(axis=0) <= exact.min(axis=0) + 1e-9)
    assert np.all(corners.max(axis=0) >= exact.max(axis=0) - 1e-9)


def test_npc_fetch_source_routes():
    source = FETCH.get("npc")
    assert source is not None
    assert "S-BIAD563" in source.label
    assert _npc_cell_id("npc-cell2") == "2"
    assert _npc_cell_id("NPC_CELL5") == "5"
    url = source.url.format(num=_npc_cell_id("npc-cell3"))
    assert url == ("https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/563/"
                   "S-BIAD563/Files/nuclear_pore_complex/"
                   "210121_U2OS_Nup96-SNAP-AF647_cell3_sml.csv")
    import re

    assert re.match(source.pattern, "npc-cell1")
    assert re.match(source.pattern, "NPCCell_2".lower())
    assert not re.match(source.pattern, "1crn")


def test_shipped_containers_open():
    from chimol.render.chm import ChmIndex
    from chimol.render.vol import VolIndex

    index = ChmIndex.open(DEMO_DIR / "npc.smlm.pto")
    try:
        assert index.meta["profile"] == "smlm"
        assert index.meta["n_atoms"] == 600
    finally:
        index.close()
    vol = VolIndex.open(DEMO_DIR / "cryoet.tomo.pto")
    try:
        assert vol.shape == (256, 256, 128)
        assert "EMD-82614" in vol.meta["source"]
    finally:
        vol.close()


def test_npc_smlm_display_kernel_does_not_fill_the_pore():
    """Display splats stay narrow while raw precision remains in the sidecar."""
    from chimol.render.chm import CHUNK_GAUSS_ROW, ChmIndex, ChunkResidency

    index = ChmIndex.open(DEMO_DIR / "npc.smlm.pto")
    residency = ChunkResidency(index, 8 << 20)
    try:
        sigmas = []
        for chunk_id, row in enumerate(index.table):
            if int(row["level"]) != 0:
                continue
            packed = np.frombuffer(
                residency.rows(chunk_id), dtype=CHUNK_GAUSS_ROW
            )
            span = float(row["r_max"]) - float(row["r_min"])
            sigmas.append(
                float(row["r_min"])
                + packed["scale"][:, :3].astype(float) / 65535.0 * span
            )
        sigma = np.concatenate(sigmas)
        # Angstrom: 0.75-1.25 nm xy spots and at most 1.5 nm along z. The previous
        # 10-20+ nm display kernels overlapped across every pixel and produced
        # the user's uniform yellow sheet.
        assert 7.4 <= sigma[:, :2].min()
        assert sigma[:, :2].max() <= 12.6
        assert sigma[:, 2].max() <= 15.1
        assert float(index.table[0]["r_max"]) < 0.12 * 537.0
    finally:
        residency.close()
        index.close()


def test_shipped_ihm_spoke_snapshot_keeps_the_deposited_model():
    from chimol.io.structure import load_structure_payload

    structure, payload = load_structure_payload(
        DEMO_DIR / "npc_ihm_spoke.ihm.npz"
    )
    assert structure is None and payload is not None
    assert payload.reader == "ihm_snapshot"
    assert len(payload.coords) == 29_273
    np.testing.assert_allclose(
        [payload.coords[:, 0].min(), payload.coords[:, 0].max()],
        [199.378, 545.079], atol=1e-3,
    )
    assert payload.hierarchy is not None
    assert len(payload.hierarchy.children) == 31
    assert [node.name for node in payload.hierarchy.children[:3]] == [
        "Nup84", "Nup85", "Nup120"
    ]


def test_deposited_ihm_spoke_uses_the_smlm_world_frame():
    """The deposited NPC spoke keeps its physical position over the pore."""
    from chimol.core.viewer.viewer import Viewer
    from chimol.io.structure import load_structure_payload

    class _Sink:
        def set_container(self, _view):
            pass

        def set_scene(self, _scene):
            pass

        def look_at(self, _target):
            pass

        def fit_to_radius(self, _radius):
            pass

    viewer = Viewer(
        parent=None, scale_factor=10.0,
        renderer_factory=lambda *args, **kwargs: _Sink(),
    )
    viewer.open_container(DEMO_DIR / "npc.smlm.pto", fit_camera=False)
    _structure, payload = load_structure_payload(
        DEMO_DIR / "npc_ihm_spoke.ihm.npz"
    )
    object_id = viewer.add_payload(
        payload, name="PDBDEV_00000010", fit_camera=False
    )

    view = viewer.container
    state = viewer.objects[object_id].state
    expected = (
        np.asarray(payload.coords, dtype=float)
        - np.asarray(view.scene_origin, dtype=float)
    ) * view.scene_scale
    np.testing.assert_allclose(state.all_atom_coords, expected)

    # Both deposits define the NPC axis through raw world (0, 0). The one-spoke
    # entry occupies the positive-x sector at the same 20-58 nm radial range as
    # the shared world origin, rather than being independently recentered.
    pore_center = -np.asarray(view.scene_origin, dtype=float) * view.scene_scale
    radial = np.linalg.norm(
        np.asarray(state.all_atom_coords)[:, :2] - pore_center[:2], axis=1
    ) / view.scene_scale
    assert 200.0 < radial.min() < 220.0
    assert 340.0 < np.median(radial) < 365.0
    assert 570.0 < radial.max() < 600.0

    model_z = np.array([
        float(line[46:54])
        for line in (DEMO_DIR / "npc_model.pdb").read_text().splitlines()
    ])
    ihm_z = (
        np.asarray(state.all_atom_coords)[:, 2] - pore_center[2]
    ) / view.scene_scale
    assert ihm_z.min() < model_z.min() < model_z.max() < ihm_z.max()


def test_shipped_model_overlays_the_cloud():
    """The illustrative starting rings use Angstrom, like the measured cloud."""
    from chimol.render.chm import ChmIndex

    index = ChmIndex.open(DEMO_DIR / "npc.smlm.pto")
    try:
        lo, hi = np.asarray(index.meta["world_bounds"], dtype=float)
        text = (DEMO_DIR / "npc_model.pdb").read_text().splitlines()
        xyz = np.array([[float(line[30:38]), float(line[38:46]),
                         float(line[46:54])] for line in text])
        assert len(xyz) == 64
        # every model point inside the cloud's world bounds (both in A)
        assert (xyz[:, 0] > lo[0]).all() and (xyz[:, 0] < hi[0]).all()
        assert (xyz[:, 1] > lo[1]).all() and (xyz[:, 1] < hi[1]).all()
        radius = np.linalg.norm(
            xyz[:, :2] - xyz[:, :2].mean(axis=0), axis=1)
        assert 500.0 < np.median(radius) < 600.0        # 53.7 nm in A
        # the recentered world stays small enough for a scene
        assert np.abs(xyz).max() < 100_000.0
    finally:
        index.close()


@pytest.mark.parametrize("container_first", [True, False])
def test_shipped_model_and_smlm_share_viewer_coordinates(container_first):
    """Starting-model and measured coordinates use the same physical scene frame.

    Comparing the PDB and container metadata is insufficient: structures are
    centred and converted from Angstrom into scene units when they enter the
    viewer.  The streamed container must receive that same transform or an
    apparently registered pair is drawn at different positions and scales.
    """
    from chimol.core.viewer.viewer import Viewer
    from chimol.io.structure import _parse_pdb_backbone
    from chimol.render.chm import CHUNK_GAUSS_ROW

    class _Sink:
        def set_container(self, _view):
            pass

        def set_scene(self, _scene):
            pass

        def look_at(self, _target):
            pass

        def fit_to_radius(self, _radius):
            pass

    viewer = Viewer(
        parent=None, scale_factor=10.0,
        renderer_factory=lambda *args, **kwargs: _Sink(),
    )
    payload = _parse_pdb_backbone(str(DEMO_DIR / "npc_model.pdb"))
    if container_first:
        viewer.open_container(DEMO_DIR / "npc.smlm.pto", fit_camera=False)
        object_id = viewer.add_payload(payload, name="npc_model", fit_camera=False)
    else:
        object_id = viewer.add_payload(payload, name="npc_model", fit_camera=False)
        viewer.open_container(DEMO_DIR / "npc.smlm.pto", fit_camera=False)

    view = viewer.container
    assert view is not None
    state = viewer.objects[object_id].state
    np.testing.assert_allclose(state.raw_center, view.scene_origin)
    assert view.scene_scale == pytest.approx(viewer.scale_factor)

    localizations = []
    world_localizations = []
    for chunk_id, row in enumerate(view.scene_table):
        if int(row["level"]) != 0:
            continue
        packed = np.frombuffer(view.rows(chunk_id), dtype=CHUNK_GAUSS_ROW)
        localizations.append(
            np.asarray(row["anchor"], dtype=float)
            + packed["dpos"][:, :3].astype(float) * float(row["pos_scale"])
        )
        world_row = view.index.table[chunk_id]
        world_localizations.append(
            np.asarray(world_row["anchor"], dtype=float)
            + packed["dpos"][:, :3].astype(float) * float(world_row["pos_scale"])
        )
    cloud_scene = np.concatenate(localizations)
    model_scene = np.asarray(state.all_atom_coords, dtype=float)

    # The selected pore was median-centred at world (0, 0, 0) when the demo
    # material was built.  Locate that same point after the viewer's shared
    # origin and Angstrom-to-scene transform, then ask about both datasets in
    # the coordinate array actually handed to the renderer.
    pore_center = -np.asarray(view.scene_origin, dtype=float) * view.scene_scale
    model_xy_center = model_scene[:, :2].mean(axis=0)
    np.testing.assert_allclose(model_xy_center, pore_center[:2], atol=1.0)

    relative = cloud_scene - pore_center
    radial = np.linalg.norm(relative[:, :2], axis=1)
    assert len(cloud_scene) == 600
    expected_scene = (np.concatenate(world_localizations)-view.scene_origin)*view.scene_scale
    np.testing.assert_allclose(cloud_scene, expected_scene, atol=0.05)

    model_radius = np.linalg.norm(model_scene[:, :2] - model_xy_center, axis=1)
    assert 500.0 * view.scene_scale < np.median(model_radius) \
        < 600.0 * view.scene_scale
    ring = (radial > 437.0 * view.scene_scale) \
        & (radial < 637.0 * view.scene_scale)
    for plane in np.unique(model_scene[:, 2]):
        # The illustrative histogram planes intersect measured rows, but this
        # does not establish a fit or license model-conditioned data cropping.
        assert np.count_nonzero(
            ring & (np.abs(cloud_scene[:, 2] - plane) < 150.0 * view.scene_scale)
        ) >= 35


def test_volume_settings_intercepts(tmp_path):
    """``set slice_z`` moves the real slice position; mode switches path."""
    rng = np.random.default_rng(1)
    values = rng.normal(size=(64, 64, 64)).astype(np.float32)
    path = build_volume(VolumeGrid.from_array(values, name="v"), tmp_path / "v")
    view = VolView.open(path)

    class _Window:
        viewer = None

    class _State:
        # The VolView rides in `state.volume` (PRD-126 WP0 removed the
        # never-assigned `volume_view` twin the dead branches read).
        volume = view

    class _Entry:
        state = _State()
        name = "cryoet.tomo"
        visible = True

    class _Viewer:
        def __init__(self):
            self.volume = view
            self.container = None
            self.objects = {"obj1": _Entry()}

        def get_active_object_id(self):
            return "obj1"

        def update_view(self, *args, **kwargs):
            self.updated = True

    from chimol.commands.builtin.settings import SettingsMixin

    class _Cmd(SettingsMixin):
        def __init__(self):
            self.window = _Window()
            self.window.viewer = _Viewer()
            self.messages = []

        def _emit_message(self, text):
            self.messages.append(text)

        def _emit_error(self, text):
            self.messages.append("E: " + text)

    try:
        cmd = _Cmd()
        assert cmd._apply_volume_setting("slice_z", "0.75")
        lo, hi = view.index.meta["world_bounds"]
        assert view.slice_positions[2] == pytest.approx(
            lo[2] + 0.75 * (hi[2] - lo[2]), abs=1e-3)
        assert cmd._apply_volume_setting("volume_mode", "raymarch")
        # "raymarch" is the historical spelling of the MIP render mode
        # (PRD-126 WP0: the command drives `render_mode`, which the
        # renderer reads -- the old `raymarch`/`slice_axes` attributes
        # were never read by anything).
        assert view.render_mode == "mip"
        assert cmd._apply_volume_setting("volume_mode", "both")
        assert view.render_mode == "slices+mip"
        assert cmd._apply_volume_setting("slice_alpha", "0.5")
        assert view.slice_alpha == pytest.approx(0.5)
        assert not cmd._apply_volume_setting("cartoon", "on")
    finally:
        view.close()


def test_shipped_model_parses_with_the_builtin_parser():
    """PRD-123: the demo model must load through the real PDB reader.

    The writer once put the atom name one column left, which put a letter
    in the altLoc field and dropped every row: "No atom coordinates found".
    """
    import warnings

    import chimol.io.structure as st

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        payload = st._parse_pdb_backbone(str(DEMO_DIR / "npc_model.pdb"))
        coordinate_warnings = [w for w in caught
                               if "coordinates" in str(w.message)]
    assert not coordinate_warnings, coordinate_warnings
    xyz = np.asarray(payload.atoms["xyz"] if getattr(payload.atoms, "dtype", None)
                     and "xyz" in payload.atoms.dtype.names else payload.atoms)
    assert len(xyz) == 64
    radius = np.linalg.norm(xyz[:, :2] - xyz[:, :2].mean(axis=0), axis=1)
    assert 500.0 < radius.mean() < 600.0


def test_density_panel_edits_the_tomogram(tmp_path):

    """PRD-122's embrace: the panel's markers are the volume's LUT stops."""
    from chimol.plugins.density.model import VolumeViewModel
    from chimol.render.vol import VolView

    rng = np.random.default_rng(1)
    values = rng.normal(size=(64, 64, 64)).astype(np.float32)
    path = build_volume(VolumeGrid.from_array(values, name="v"), tmp_path / "v")
    view = VolView.open(path)

    class _State:
        # The VolView rides in `state.volume` (PRD-126 WP0 removed the
        # never-assigned `volume_view` twin the dead branches read).
        volume = view

    class _Entry:
        state = _State()
        name = "cryoet.tomo"
        visible = True

    class _Viewer:
        volume = view
        container = None
        objects = {"obj1": _Entry()}

        def get_active_object_id(self):
            return "obj1"

        def update_view(self, *args, **kwargs):
            self.updated = True

    model = VolumeViewModel(_Viewer())
    lo, hi = model.value_range()
    assert hi > lo
    counts, edges = model.level_histogram_data()
    assert counts.sum() > 0
    assert len(model.levels) == 4          # the default stops, draggable
    model.levels = [{"level": lo, "color": (1.0, 0.0, 0.0, 1.0)},
                    {"level": hi, "color": (1.0, 0.0, 0.0, 1.0)}]
    assert view.lut_levels is not None and len(view.lut_levels) == 2
    assert view._lut_version == 1
    view.close()


def test_npc_demo_container_is_leaf_only():
    """One pore needs no LOD parents: parents drew as big blobs."""
    from chimol.render.chm import ChmIndex

    index = ChmIndex.open(DEMO_DIR / "npc.smlm.pto")
    try:
        assert index.meta["levels"] == 1
    finally:
        index.close()
