"""Viewer: the class -- its attributes, ``__init__`` and what no mixin took.

The topical halves are the mixins beside this file; ``_common.py`` is the
module level they all share. Split by tools/split_class.py, bodies verbatim.
"""
from __future__ import annotations

from ..toolkit import HeadlessSignal, HeadlessTimer, HeadlessWidget
from ._common import (  # noqa: F401
    EventBus,
    ObjectRegistry,
    Playback,
    Renderer,
    Scene,
    UndoRing,
    _DISPLAY_CONFIG,
    _StateField,
    logger,
    np,
    register_update_listener,
    unregister_update_listener,
)
from .objects import ObjectsMixin
from .colors import ColorsMixin
from .overlays import OverlaysMixin
from .trajectory import TrajectoryMixin
from .info import InfoMixin
from .camera import CameraMixin
from .undo import UndoMixin
from .representations import RepresentationsMixin
from .structure import StructureMixin
from .picking import PickingMixin
from .bonds import BondsMixin
from .labels import LabelsMixin
from .scene import SceneMixin
from .volumes import VolumesMixin
from .container import ContainerMixin
from .session import SessionMixin


class _ViewerCore(SessionMixin, ObjectsMixin, ColorsMixin, OverlaysMixin, TrajectoryMixin, InfoMixin, CameraMixin, UndoMixin, RepresentationsMixin, StructureMixin, PickingMixin, BondsMixin, LabelsMixin, SceneMixin, VolumesMixin, ContainerMixin):
    """Minimal 3D protein viewer (Chimol): everything but the toolkit base.

    It holds a renderer its host hands it (the WebGPU canvas of the desktop
    window and of ChiSurf's emtk surface, the browser's backend, or the
    scene-only ``SceneSink``) and is never a toolkit widget.

    Public methods
    --------------
    - :meth:`set_structure(structure)`: accept a ChiSurf ``Structure``-like
      object with ``atoms``/``xyz`` attributes.
    - :meth:`set_coordinates(xyz)`: accept an ``(N, 3)`` coordinate array.

    The concrete class :class:`Viewer` adds the widget stand-in and the
    signals (:mod:`chimol.core.toolkit`).
    """

    _coords = _StateField("coords")
    _center = _StateField("center")
    _raw_center = _StateField("raw_center")
    _radius = _StateField("radius")
    _atoms = _StateField("atoms")
    _all_atom_coords = _StateField("all_atom_coords")
    _all_atom_res_ids = _StateField("all_atom_res_ids")
    _all_atom_radii = _StateField("all_atom_radii")
    _atom_features = _StateField("atom_features")
    _atom_feature_meta = _StateField("atom_feature_meta")
    _residue_ids = _StateField("residue_ids")
    #: Cached (chain, residue-id) -> residue-index map; see
    #: `_atom_residue_indices`. Per object, because it is derived from that
    #: object's atom table, and cleared wherever `_residue_ids` is written.
    _atom_res_index = _StateField("atom_res_index")
    _residue_names = _StateField("residue_names")
    _residue_oneletter = _StateField("residue_oneletter")
    _residue_chain_ids = _StateField("residue_chain_ids")
    _selected_residues = _StateField("selected_residues")
    _color_mode = _StateField("color_mode")
    _colors_per_ca = _StateField("colors_per_ca")
    _colors_per_residue_override = _StateField("colors_per_residue_override")
    _colors_per_atom_override = _StateField("colors_per_atom_override")
    _secondary_structure = _StateField("secondary_structure")
    _representation_mode = _StateField("representation_mode")
    _trace_ups = _StateField("trace_ups")
    _backbone_map = _StateField("backbone_map")
    _volume = _StateField("volume")
    _volume_levels = _StateField("volume_levels")
    _show_cartoon = _StateField("show_cartoon")
    _show_trace = _StateField("show_trace")
    _show_atoms = _StateField("show_atoms")
    _show_dots = _StateField("show_dots")
    _show_sticks = _StateField("show_sticks")
    _show_lines = _StateField("show_lines")
    _show_nonbonded = _StateField("show_nonbonded")
    _labels = _StateField("labels")
    _show_labels = _StateField("show_labels")
    _sidechains_visible = _StateField("sidechains_visible")
    _show_atom_gaussians = _StateField("show_atom_gaussians")
    _cartoon_mask = _StateField("cartoon_mask")
    _ball_mask = _StateField("ball_mask")
    _sticks_mask = _StateField("sticks_mask")
    _trace_mask = _StateField("trace_mask")
    _lines_mask = _StateField("lines_mask")
    _nonbonded_mask = _StateField("nonbonded_mask")
    _label_mask = _StateField("label_mask")
    _dots_mask = _StateField("dots_mask")
    _surface_mask = _StateField("surface_mask")
    _metaball_mask = _StateField("metaball_mask")
    _bond_pairs = _StateField("bond_pairs")
    _bond_edits = _StateField("bond_edits")
    _protected_mask = _StateField("protected_mask")
    _masked_mask = _StateField("masked_mask")
    _surface_visible = _StateField("surface_visible")
    _metaballs_visible = _StateField("metaballs_visible")
    _point_overlays = _StateField("point_overlays")
    _ca_indices = _StateField("_ca_indices")
    _measurements = _StateField("measurements")
    _rmf_hierarchy = _StateField("rmf_hierarchy")
    _hidden_mask = _StateField("hidden_mask")
    _resolutions = _StateField("resolutions")
    _representation_mask = _StateField("representation_mask")
    _absent_mask = _StateField("absent_mask")
    _frame_radii = _StateField("frame_radii")
    _frame_colors = _StateField("frame_colors")
    _rmf_resolutions = _StateField("rmf_resolutions")
    _restraints = _StateField("restraints")
    _rmf_provenance = _StateField("rmf_provenance")


















































    #: Trajectory frames advanced per displayed playback step (``mplay 5``).
    movie_step: float = 1.0

    #: Positions drawn between successive frames (``minterpolate``); 1 is off.
    movie_interpolate: int = 1










                # Also update center/radius if needed, but maybe defer for performance?
                # PyMOL usually doesn't re-center automatically during movie playback.










    # ------------------------------------------------------------------
    # Info overlay API
    # ------------------------------------------------------------------








    def __init__(
        self,
        parent=None,
        background: str | None = None,
        *,
        renderer_factory=None,
        representation_mode: str | None = None,
        show_cartoon: bool | None = None,
        show_trace: bool | None = None,
        show_atoms: bool | None = None,
        show_sticks: bool | None = None,
        sidechains_visible: bool | None = None,
        grid_visible: bool | None = None,
        surface_visible: bool | None = None,
        scale_factor: float | None = None,
    ) -> None:
        super().__init__(parent)

        #: **The** object list. Everything on screen is a view of it -- the
        #: object panel, the sequence strip, the density controls, the
        #: hierarchy, the desktop window's list, the browser's -- and it is an
        #: `ObjectRegistry` rather than a dict so that it counts its own
        #: changes. Views compare `objects_revision()` and re-read; nothing is
        #: dispatched to them. See `core/model/objects.py` for why pull
        #: rather than push.
        #: Engine -> anyone: typed topics, many subscribers (core/services/events.py).
        self.bus = EventBus()
        self.objects: ObjectRegistry = ObjectRegistry(
            on_change=lambda change: self.bus.publish("objects.changed", change)
        )
        self._active_object_id: str | None = None
        self._object_counter: int = 0
        #: Bumped by every *general* rebuild in :meth:`update_view` -- never
        #: by a visibility-only one. Each entry remembers which generation its
        #: cached scene was built at (`_MolViewObjectEntry.built_generation`),
        #: so a pure ``enable``/``disable`` can tell "still current" from
        #: "something changed while this was disabled" with one integer
        #: comparison, without tracking what changed.
        self._scene_build_generation: int = 0
        # Groups hold only what is *not* derivable from their members: whether
        # the row is expanded. Membership lives on the member entry, so a group
        # cannot disagree with its objects about who belongs to it.
        self._group_open: dict[str, bool] = {}
        # Coordinate undo is per object, as PyMOL's is; see core/services/undo.py.
        self._undo_rings: dict[str, UndoRing] = {}
        # Allow creating an initial entry during startup; turned off when last object is deleted.
        self._auto_create_enabled: bool = True

        # Animation / Timeline state
        self._total_frames: int = 1
        self._current_frame: int = 0  # 0-indexed internally
        #: The movie clock: ``mplay``/``mpause`` drive it, the host timer ticks it.
        self.playback = Playback(self)
        from ...ui.input.mouse_modes import normalize_selection_level

        #: What a viewport click selects -- PyMOL's `mouse_selection_mode`.
        #: Read at every click by `handle_mouse_click`; it was a constant for a
        #: long time, painted in the block's "Selecting" row and consulted by
        #: nothing, so the row said "Residues" and residues is all there was.
        self.selection_mode: str = normalize_selection_level(
            _DISPLAY_CONFIG.get("selection", {}).get(
                "mouse_selection_mode", "Residues"
            )
        )
        #: Atom indices selected directly, used only at the `Atoms` level. The
        #: residue list stays the coarse truth everything downstream reads --
        #: the sequence strip, `sele`, the object panel -- so this is the extra
        #: precision rather than a second, competing selection.
        self._selected_atoms: list[int] = []

        #: What a toolkit host once embedded; always ``None`` -- the renderer
        #: is a canvas the host draws, never a widget. Kept as an attribute
        #: because hosts ask for it.
        self.view = None
        #: Why there is no picture, in words, for the host to show.
        #: ``None`` while the renderer is fine.
        self._disabled_reason: str | None = None

        # Stored geometry
        self._coords: np.ndarray | None = None
        self._center: np.ndarray | None = None
        self._radius: float = 1.0

        self._atoms = None
        self._all_atom_coords = None
        self._all_atom_res_ids = None
        self._all_atom_radii = None
        self._atom_features = {}
        self._atom_feature_meta = {}

        # Residue / sequence metadata (valid when a Structure is set)
        self._residue_ids = None
        self._residue_names = None
        self._residue_oneletter = None
        self._residue_chain_ids = None
        self._selected_residues = []

        display_defaults = _DISPLAY_CONFIG.get("defaults", {})
        scaling_cfg = _DISPLAY_CONFIG.get("scaling", {})
        camera_cfg = _DISPLAY_CONFIG.get("camera", {})

        # Coloring state
        # "single", "by_residue" (AA type), "by_secondary_structure" (H/E/C)
        # or "by_sequence" (gradient along the CA index)
        self._color_mode = str(
            display_defaults.get("color_mode", "single")
        )
        colors_cfg = _DISPLAY_CONFIG.get("colors", {})
        base_col = np.asarray(colors_cfg.get("base", [0.8, 0.8, 1.0, 1.0]), dtype=float)
        if base_col.shape[0] != 4:
            base_col = np.array([0.8, 0.8, 1.0, 1.0], dtype=float)
        self._base_color_single = tuple(float(x) for x in base_col)
        self._colors_per_ca = None
        self._colors_per_residue_override = None
        self._colors_per_atom_override = None
        self._secondary_structure = None

        rep_mode_default = str(display_defaults.get("representation_mode", "cartoon")).lower()
        self._representation_mode = str(
            representation_mode or rep_mode_default
        ).lower()
        self._trace_ups = None

        # Global representation flags to allow independent toggling from the
        # plugin UI (cartoon / trace / atoms / sticks).
        self._show_cartoon = bool(
            show_cartoon if show_cartoon is not None else display_defaults.get("show_cartoon", True)
        )
        self._show_trace = bool(
            show_trace if show_trace is not None else display_defaults.get("show_trace", False)
        )
        self._show_atoms = bool(
            show_atoms if show_atoms is not None else display_defaults.get("show_atoms", False)
        )
        self._show_dots = bool(display_defaults.get("show_dots", False))
        self._show_sticks = bool(
            show_sticks if show_sticks is not None else display_defaults.get("show_sticks", False)
        )

        # Side-chain visibility flag for atom / ball view.
        self._sidechains_visible = bool(
            sidechains_visible if sidechains_visible is not None else display_defaults.get("sidechains_visible", True)
        )

        # Per-residue representation masks (per CA index)
        self._cartoon_mask = None
        self._ball_mask = None

        # Cached bond list for sticks representation: array of shape (M, 2)
        # with integer indices into the all-atom coordinate array.
        self._bond_pairs = None

        self._info_text: str = ""
        #: Set by the command layer while a wizard is collecting atom picks;
        #: called with the picked atom index, and a truthy return consumes the
        #: click. See `handle_mouse_click`.
        self._wizard_pick = None
        self._wizard_pick_all = False
        self._wizard = None
        #: Atoms a wizard has picked and not yet turned into anything, drawn
        #: with the selection marker. Not part of the selection: see
        #: `set_pick_markers`.
        self._pick_markers: list[int] = []
        self._info_visible: bool = False

        # Render backend
        self.renderer: Renderer | None = None
        self._point_overlays = {}

        # Reference plane (grid) is hidden by default; the toolbar button
        # can toggle it on when needed.
        self._grid_visible: bool = bool(
            grid_visible if grid_visible is not None else display_defaults.get("grid_visible", False)
        )

        self._surface_visible: bool = bool(
            surface_visible if surface_visible is not None else display_defaults.get("surface_visible", False)
        )

        self._scale_factor = float(
            scale_factor if scale_factor is not None else scaling_cfg.get("structure", 10.0)
        )

        def _camera_val(key: str, default: float) -> float:
            try:
                return float(camera_cfg.get(key, default))
            except Exception:
                return float(default)

        self._camera_min_near_clip = max(_camera_val("min_near_clip", 0.005), 1e-4)
        self._camera_max_near_clip = max(
            _camera_val("max_near_clip", 5.0), self._camera_min_near_clip * 1.01
        )
        self._camera_near_clip = min(
            max(_camera_val("near_clip", 0.1), self._camera_min_near_clip), self._camera_max_near_clip
        )
        far_default = _camera_val("far_clip", 1000.0)
        self._camera_far_clip = far_default if far_default > self._camera_near_clip else self._camera_near_clip * 200.0
        clip_wheel_scale = _camera_val("clip_wheel_scale", 0.85)
        if not (0.0 < clip_wheel_scale < 1.0):
            clip_wheel_scale = 0.85
        self._camera_clip_wheel_scale = clip_wheel_scale

        # Camera defaults
        self._default_elevation = 20
        self._default_azimuth = 45
        self._scene: Scene | None = None

        # The backend is the host's choice: the desktop window and ChiSurf's emtk
        # surface pass the WebGPU canvas (`hosts.native.canvas.renderer_factory`),
        # the browser and the notebook their own. With none, the viewer builds
        # its scene into `SceneSink` -- no window, no GPU -- which is what a
        # script, the ray tracer and the scene tests need, and is honest about
        # drawing nothing rather than opening a window nobody hosts.
        factory = renderer_factory
        if factory is None:
            from ...viewport.headless import SceneSink

            factory = SceneSink
        #: Why there is no renderer, for the host to say.
        self.renderer_error: Exception | None = None
        try:
            renderer = factory(controller=self, parent=self)
        except Exception as error:  # noqa: BLE001 - the host decides whether it can go on
            logger.warning("no renderer: %s", error, exc_info=True)
            self.renderer_error = error
            renderer = None
        # A renderer that could not be *constructed* disables the view; one
        # with no window (the scene sink) is still a renderer. Treating "no
        # widget" as "no renderer" would make `update_view` return before
        # assembling a scene, and the terminal prompt would produce no geometry.
        self.renderer = renderer

        if self.renderer is None:
            self._show_disabled_label()

        # Register to recompute representations when display config changes.
        self._config_listener = self._on_display_config_changed
        register_update_listener(self._config_listener)
        self.destroyed.connect(self._unregister_config_listener)



    def _unregister_config_listener(self) -> None:
        """Remove the config-change listener on widget destruction."""
        try:
            unregister_update_listener(self._config_listener)
        except Exception:
            pass

    def _on_display_config_changed(self) -> None:
        """Recompute scene objects when display config is reloaded."""
        # The info panel's colours are re-read by the chrome each frame, so a
        # config reload needs nothing here for them.
        if getattr(self, "_coords", None) is not None:
            try:
                self.update_view()
            except Exception:
                pass
















    @property
    def gui(self):
        """The in-viewport chrome (``InternalGui``) of the renderer, or ``None``.

        The one door to the chrome for the command layer and the plugins:
        panels are opened on it, tours run in it, the wizard rows live in it.
        """
        return getattr(self.renderer, "_internal_gui", None)


























































    # ------------------------------------------------------------------
    # Picking / mouse interaction
    # ------------------------------------------------------------------































    #: How a cartoon is coarsened while a trajectory is being scrubbed.
    #:
    #: All but the last are **tessellation**: how finely the ribbon is sampled
    #: along the chain and around its cross-section. They change how many
    #: triangles the same ribbon is drawn with, not where it goes, so the draft
    #: does not slide around and then settle somewhere else. Everything
    #: downstream scales with them, down to the vertices uploaded to the GPU.
    #:
    #: ``round_helices`` is the one exception and is here deliberately: it lifts
    #: the spline back onto the helix cylinder, and switching it off leaves a
    #: helix about 13% narrower through the middle of each turn (2.17 A against
    #: 1.88 A on 148L). That is a real difference, and it is included because it
    #: buys the per-residue helix-axis fit -- which tessellation cannot reduce,
    #: since it runs per residue rather than per sampled point. Rendered side by
    #: side against the settled frame the fold, the helices and the strands are
    #: indistinguishable, which is why it is an acceptable trade *while moving*.
    #: Anything that flipped the ribbon's face -- ``refine_normals``,
    #: ``flat_sheets`` -- is deliberately **not** here: a ribbon that twists
    #: differently mid-scrub and then snaps is worse than a coarser one.
    _DRAFT_CARTOON = {
        "cartoon_sampling": 3,
        "subdivisions": 3,
        "segments_circle": 8,
        "loop_quality": 7,
        "oval_quality": 8,
        "tube_quality": 8,
        "profile_segments": 8,
        "round_helices": False,
    }


    #: Metaball settings while scrubbing. The isosurface is sampled on a grid,
    #: so the cost falls with the **cube** of the resolution: 128 -> 96 is 42% of
    #: the voxels. The blob's shape survives -- an isosurface of fused Gaussians
    #: is smooth by construction and has no fine detail to lose at this step --
    #: while the shading skipped in draft is what actually dominated the build.
    _DRAFT_METABALL = {
        # 96 was chosen when the field was wide enough that the mesh cost little;
        # a tighter sigma follows the molecule, which is the point of it, and
        # costs more triangles to do so. At the shipped width 96 builds 148L at
        # 18.8 fps -- under the 20 the scrub path exists to hold -- and 80 builds
        # it at 29. The elongated trajectory molecule is cheaper either way (46
        # and 64 fps), so this is sized by the worst case, not the average.
        "max_dim": 80,
    }


    #: A frame change arriving sooner than this after the previous one counts as
    #: a scrub rather than a look. Comfortably longer than a bake, so a
    #: trajectory played at any watchable rate stays in the cheap path.
    _SCRUB_INTERVAL_S = 0.35

    #: How long the frame has to hold still before the full-quality bake runs.
    _SETTLE_MS = 220









    #: Vertices that may be shaded per object before baking is dropped. Baking
    #: is per *segment*, and cost grows with segments times occluders -- so on a
    #: model built of thousands of short chains it stops being the finishing
    #: touch and becomes the load time. Measured on one NPC spoke: 1608 segments,
    #: 24 seconds of a 33-second load, for shading nobody can see at that scale.
    #: Counts *sampled* vertices (see ``_shade_by_occlusion``), so a single large
    #: sphere mesh stays eligible while thousands of short segments still trip it.
    _OCCLUSION_VERTEX_BUDGET = 400_000

    #: Vertices above which the bake is sampled -- every *stride*-th vertex is
    #: shaded and the rest interpolated. A smooth occlusion field needs far fewer
    #: samples than a sphere mesh has vertices; this keeps a large mesh both
    #: within ``_OCCLUSION_VERTEX_BUDGET`` and quick to bake.
    _OCCLUSION_SAMPLE_FLOOR = 120_000


class Viewer(_ViewerCore, HeadlessWidget):
    """The viewer: :class:`_ViewerCore` on the toolkit stand-ins.

    Never a toolkit widget. Every host builds this class and hands it a
    renderer; the signals below are :mod:`chimol.core.toolkit`'s.
    """

    # Emitted when residues are selected via picking in the 3D view. The
    # payload is a list of integer residue indices along the CA trace.
    residueSelectionChanged = HeadlessSignal(object)
    objectResidueSelectionChanged = HeadlessSignal(object, object)
    # Emitted when atoms are selected via picking in the 3D view. The
    # payload is a list of integer atom indices.
    atomSelectionChanged = HeadlessSignal(object)
    # A short line for the status bar, for things the view does that have no
    # other trace. A mouse gesture that changes a mode silently -- clipping,
    # say -- is undiagnosable when it is triggered by accident, and clipping
    # was: a slab cut into a closed surface reads as broken transparency.
    statusMessage = HeadlessSignal(str)

    #: Whether this viewer is a toolkit widget. It never is.
    uses_toolkit = False
    #: The clock this viewer's timers come from (see ``core.toolkit.make_timer``).
    timer_class = HeadlessTimer


#: A second name for the same class, for the imports that use it.
HeadlessViewer = Viewer
