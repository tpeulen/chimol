from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np


class _FakeSignal:
    def __init__(self):
        self._slots = []

    def connect(self, fn):
        self._slots.append(fn)


class _FakeTimer:
    """A single-shot timer that never fires on its own: the test steps it."""

    def __init__(self):
        self.timeout = _FakeSignal()
        self.interval = None
        self.single_shot = False

    def setSingleShot(self, flag):  # noqa: N802 - the toolkit name
        self.single_shot = bool(flag)

    def start(self, ms):
        self.interval = int(ms)

    def stop(self):
        self.interval = None


class MockViewer:
    """Headless implementation of Viewer protocol for testing."""

    class MockState:
        def __init__(self):
            self.atoms = None
            self.all_atom_coords = None
            self.all_atom_res_ids = None
            self.all_atom_chain_ids = None
            self.all_atom_radii = None
            self.residue_names = None
            self.residue_ids = None
            self.residue_chain_ids = None
            self.ball_mask = None
            self.sticks_mask = None
            self.cartoon_mask = None
            self.measurements = {}
            self.frames = None
            self.frames_raw = None
            self.active_frame = 0
            self.colors_per_atom_override = None
            self.secondary_structure = None
            self.bond_pairs = None
            self.labels = None

    class MockEntry:
        """Stands in for ``_MolViewObjectEntry``, and must match its shape.

        The field is ``object_id``, not ``id``: while the double disagreed,
        ``copy_object`` was written against *this* class, used ``copied.id``, and
        raised AttributeError against the real viewer every time -- a bug no test
        could see, because the tests only ever met the double.
        """

        def __init__(self, oid, name):
            self.object_id = oid
            self.name = name
            self.state = MockViewer.MockState()
            self.visible = True
            self.placeholder = False
            self.source_path = None

    def __init__(self):
        super().__init__()
        self._background_color = "black"
        self.objects: dict[str, MockViewer.MockEntry] = {}
        self._active_object_id: str | None = None
        self._total_frames = 1
        self._current_frame = 0
        from ..core.services.events import EventBus
        from ..core.services.playback import Playback

        self.bus = EventBus()

        self.playback = Playback(self, timer_factory=_FakeTimer)
        self._color_mode = "single"
        self._selected_residues: list[int] = []
        self._view_state = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            30.0, 20.0, 45.0,
            0.0, 0.0, 0.0,
            0.1, 1000.0, 45.0,
        ]
        self._field_of_view = 20.0
        self._max_fps = 60.0
        self._ss_recomputes = 0
        self._show_atoms = True
        self._show_cartoon = True
        self._reps: dict[str, bool] = {
            "cartoon": True,
            "ca_trace": False,
            "atoms": False,
            "sticks": True,
            "dots": False,
            "surface": False,
            "plane": False
        }

    # -- streaming containers -------------------------------------------- #
    #
    # Part of the viewer protocol (`core/api.py::ViewerAPI.open_container`), and
    # it was missing here -- so `stream <file>.chm.pto` worked in the window and
    # failed in `chimol -s demo.cml` with an AttributeError. That made the two
    # gigastructure demos unrunnable headlessly, which is exactly where a demo
    # most wants to be checkable.

    def open_container(self, path, *, detail_px=None, budget_bytes=None,
                       fit_camera: bool = True) -> str:
        """Open a `.chm.pto` and keep it; returns the name the viewer would use."""
        from ..render.chm import ContainerView  # noqa: PLC0415

        options = {}
        if detail_px is not None:
            options["detail_px"] = float(detail_px)
        if budget_bytes is not None:
            options["budget_bytes"] = int(budget_bytes)
        self._container = ContainerView.open(str(path), **options)
        self._container_name = str(path).split("/")[-1]
        return self._container_name

    # Section planes: part of the viewer protocol (`core/viewer/container.py`).
    SECTION_MAX = 4

    @staticmethod
    def _as_plane(plane):
        from ..core.camera.section import coerce  # noqa: PLC0415

        return coerce(plane)

    @property
    def section_planes(self) -> list:
        return list(getattr(self, "_sections", ()))

    @property
    def sections(self) -> list:
        return [p.vector for p in self.section_planes if p.enabled]

    def section_state(self) -> list:
        from ..core.camera.section import capture  # noqa: PLC0415

        return capture(self.section_planes)

    def apply_section_state(self, state) -> None:
        from ..core.camera.section import restore  # noqa: PLC0415

        self._sections = list(restore(state))[: self.SECTION_MAX]

    @property
    def section(self):
        planes = self.sections
        return planes[0] if planes else None

    def set_section(self, plane) -> str:
        self._sections = [] if plane is None else [self._as_plane(plane)]
        return "off" if not self._sections else "on"

    def add_section(self, plane) -> int:
        planes = self.section_planes
        if len(planes) >= self.SECTION_MAX:
            raise ValueError(f"at most {self.SECTION_MAX} section planes")
        planes.append(self._as_plane(plane))
        self._sections = planes
        return len(planes) - 1

    def update_section(self, index: int, plane) -> None:
        from dataclasses import replace  # noqa: PLC0415

        planes = self.section_planes
        if not 0 <= int(index) < len(planes):
            raise IndexError(f"no section plane {index}")
        old = planes[int(index)]
        planes[int(index)] = replace(self._as_plane(plane), id=old.id,
                                     name=old.name, enabled=old.enabled)
        self._sections = planes

    def remove_section(self, index=None) -> None:
        if index is None:
            self._sections = []
        else:
            planes = self.section_planes
            if not 0 <= int(index) < len(planes):
                raise IndexError(f"no section plane {index}")
            del planes[int(index)]
            self._sections = planes

    @property
    def figure(self) -> dict:
        from ..render.figure import copy_figure  # noqa: PLC0415

        return copy_figure(getattr(self, "_figure", None))

    def set_figure(self, figure) -> None:
        from ..render.figure import copy_figure  # noqa: PLC0415

        self._figure = copy_figure(figure)

    def close_container(self) -> None:
        container, self._container = getattr(self, "_container", None), None
        self._container_name = ""
        if container is not None:
            container.close()

    @property
    def container(self):
        return getattr(self, "_container", None)

    def get_total_frames(self): return self._total_frames
    def set_total_frames(self, n): self._total_frames = n
    def get_current_frame(self): return self._current_frame
    def set_current_frame(self, i): self._current_frame = i

    def mset(self, first=1, last=1):
        self._total_frames = max(int(last), int(first), 1)

    renderer = None
    wizard = None
    pick_hook = None

    @property
    def gui(self):
        return getattr(self.renderer, "_internal_gui", None)

    def set_pick_hook(self, hook, *, scene_wide=False):
        self.pick_hook = hook

    scale_factor = 1.0

    # The doors the representation builders ask through BuildContext. A mock
    # that answers "nothing to draw, nothing hidden" keeps plugin builders
    # inert in the tests that use this double, rather than raising.
    def drawable_rows(self, mask, n_rows):
        return mask

    def cartoon_atom_mask(self):
        return None

    def bond_list(self):
        import numpy as np
        return np.zeros((0, 2), dtype=int)

    def bond_orders(self, pairs=None):
        import numpy as np
        arr = np.asarray(self.bond_list() if pairs is None else pairs, dtype=int)
        return np.ones(arr.shape[0] if arr.ndim == 2 else 0, dtype=int)
    info_visible = False

    @property
    def selected_residues(self):
        return list(getattr(self, "_selected_residues", None) or [])

    @property
    def selected_atoms(self):
        return list(getattr(self, "_selected_atoms", None) or [])

    def active_state(self):
        entry = self.objects.get(self._active_object_id or "")
        return None if entry is None else entry.state

    def request_chrome_redraw(self):
        pass

    def start_animation(self):
        self.playback.running = True

    def stop_animation(self):
        self.playback.running = False
        self._current_frame = 0

    def set_background_color(self, color: str):
        self._background_color = color

    def set_field_of_view(self, fov: float):
        self._field_of_view = float(fov)

    def set_max_fps(self, max_fps: float):
        self._max_fps = float(max_fps)

    def recompute_secondary_structure(self) -> int:
        """Stand in for the real assignment; reports how many residues it saw."""
        self._ss_recomputes += 1
        entry = self.objects.get(self._active_object_id or "")
        atoms = getattr(entry.state, "atoms", None) if entry is not None else None
        return 0 if atoms is None else int(len(atoms))

    def set_structure(self, structure: Any):
        if self._active_object_id is None:
             self._add_mock_object("obj1", "obj1")
        entry = self.objects[self._active_object_id]
        entry.state.atoms = getattr(structure, "atoms", None)
        entry.state.all_atom_coords = getattr(structure, "xyz", None)
        if entry.state.atoms is not None:
             dtype = entry.state.atoms.dtype
             if "res_id" in dtype.names:
                  entry.state.all_atom_res_ids = entry.state.atoms["res_id"]
                  entry.state.residue_ids = np.unique(entry.state.all_atom_res_ids)
             # `chain`, as every reader writes it -- the double used to look for
             # `chain_id`, so this never populated on a real atom array.
             if "chain" in dtype.names:
                  entry.state.all_atom_chain_ids = entry.state.atoms["chain"]
                  entry.state.residue_chain_ids = np.array([b"A"] * len(entry.state.residue_ids)) # Mock
        self.update_view()

    def add_structure(self, structure: Any, *, name: str | None = None, source_path: str | None = None):
        entry = self.create_object(name=name)
        self.set_structure(structure)
        return entry.object_id

    def add_coordinates(
        self,
        coords,
        *,
        name: str | None = None,
        source_path: str | None = None,
        trace_coords=None,
        res_ids=None,
        res_names=None,
        chain_ids=None,
    ):
        entry = self.create_object(name=name)
        oid = entry.object_id
        entry.state.all_atom_coords = np.asarray(coords, dtype=float)
        entry.state.residue_ids = res_ids
        entry.state.residue_names = res_names
        entry.state.residue_chain_ids = chain_ids
        return oid

    def set_frames(self, frames, *, object_id=None):
        oid = object_id or self._active_object_id
        if not oid or oid not in self.objects:
            oid = self.create_object().object_id
        arr = np.asarray(frames, dtype=float)
        self.objects[oid].state.frames = arr
        self.objects[oid].state.frames_raw = arr
        self.objects[oid].state.active_frame = 0
        self._total_frames = max(self._total_frames, int(arr.shape[0]))

    def append_frame(self, frame, *, object_id=None):
        oid = object_id or self._active_object_id
        if not oid or oid not in self.objects:
            oid = self.create_object().object_id
        arr = np.asarray(frame, dtype=float)
        state = self.objects[oid].state
        if state.frames_raw is None:
            state.frames_raw = arr[np.newaxis, :, :]
        else:
            state.frames_raw = np.concatenate([state.frames_raw, arr[np.newaxis, :, :]], axis=0)
        state.frames = state.frames_raw
        state.active_frame = state.frames.shape[0] - 1
        self._total_frames = max(self._total_frames, int(state.frames.shape[0]))
        return int(state.frames.shape[0])

    def get_active_state(self):
        if self._active_object_id:
             return self.objects[self._active_object_id].state
        return None

    def update_view(self):
        pass

    def list_objects(self) -> list[dict[str, Any]]:
        return [
            {"id": oid, "name": entry.name, "visible": entry.visible}
            for oid, entry in self.objects.items()
        ]

    def get_active_object_id(self) -> str | None:
        return self._active_object_id

    def set_active_object(self, object_id: str):
        if object_id in self.objects:
            self._active_object_id = object_id

    def create_object(self, name: str | None = None, source_path: str | None = None,
                       *, placeholder: bool = False):
        """Return the *entry*, as ``Viewer.create_object`` does."""
        idx = len(self.objects) + 1
        oid = f"obj{idx}"
        entry = self._add_mock_object(oid, name or oid)
        entry.source_path = source_path
        entry.placeholder = placeholder
        return entry

    def _add_mock_object(self, object_id: str, name: str):
        entry = MockViewer.MockEntry(object_id, name)
        self.objects[object_id] = entry
        self._active_object_id = object_id
        return entry

    def reset_session(self, *, keep_objects: bool = False) -> None:
        """Return to the state a freshly built viewer is in.

        Part of :class:`~chimol.core.api.ViewerAPI`, so the double has it: it
        is what ``reinitialize`` asks the viewer for, and a double missing the
        one call the command makes turns "reinit resets everything" into
        "reinit reports a failure and resets nothing" -- which is what
        happened, and what the editing test caught.

        The chrome half is the chrome's own (``gui.reset_session``), asked for
        here exactly as the viewer asks for it, so a test with a real chrome
        behind a mock viewer resets both.

        Parameters
        ----------
        keep_objects : bool, optional
            Leave what is loaded alone -- what ``reinitialize settings`` means.
        """
        if not keep_objects:
            self.objects.clear()
            self._active_object_id = None
            self._selected_residues = []
            self._selected_atoms = []
        reset = getattr(self.gui, "reset_session", None)
        if callable(reset):
            reset()

    def remove_object(self, object_id: str) -> bool:
        if object_id in self.objects:
            del self.objects[object_id]
            if self._active_object_id == object_id:
                self._active_object_id = next(iter(self.objects)) if self.objects else None
            return True
        return False

    def undo(self, *, direction: str = "undo", object_id: str | None = None) -> str:
        """Declared in `ViewerAPI`, so the double answers to it.

        It returns "nothing" -- the mock keeps no coordinate history -- which
        is a real answer the command reports, rather than the silent nothing a
        `hasattr` guard in the product used to produce.
        """
        return "nothing"

    def copy_object(self, object_id: str, *, name: str | None = None):
        if object_id not in self.objects:
            return None
        old = self.objects[object_id]
        new_id = self.create_object(name=name or f"{old.name}_copy").object_id
        new = self.objects[new_id]
        new.state = copy.deepcopy(old.state)
        new.visible = old.visible
        self._active_object_id = new_id
        return new_id

    def set_object_visible(self, object_id: str, visible: bool):
        if object_id in self.objects:
            self.objects[object_id].visible = bool(visible)

    def set_atom_color_override(self, indices, colors, *, object_id=None) -> bool:
        """Mirror ``Viewer.set_atom_color_override``: colour some atoms only."""
        entry = self.objects.get(object_id or self._active_object_id or "")
        if entry is None or entry.state.atoms is None:
            return False
        n_atoms = int(len(entry.state.atoms))
        base = entry.state.colors_per_atom_override
        if base is None or len(base) != n_atoms:
            base = np.ones((n_atoms, 4), dtype=float)
        else:
            base = np.asarray(base, dtype=float).copy()
        arr = np.asarray(colors, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 3:
            return False
        if arr.shape[1] == 3:
            arr = np.column_stack([arr, np.ones(arr.shape[0])])
        base[np.asarray(indices, dtype=int)] = arr[:, :4]
        entry.state.colors_per_atom_override = base
        return True

    def set_color_mode(self, mode: str):
        self._color_mode = str(mode)

    def split_chains(self, *, prefix: str | None = None, object_ids: list[str] | None = None) -> int:
        target_ids = object_ids or list(self.objects.keys())
        created = 0
        for oid in target_ids:
            entry = self.objects.get(oid)
            if entry is None or entry.state.atoms is None:
                continue
            atoms = entry.state.atoms
            dtype = atoms.dtype
            field = "chain" if "chain" in dtype.names else ("chain_id" if "chain_id" in dtype.names else None)
            if field is None:
                continue
            chains = atoms[field]
            try:
                uniq_chains = np.unique(chains)
            except Exception:
                continue
            for ch in uniq_chains:
                created += 1
                try:
                    ch_str = ch.decode('utf-8', errors='ignore') if isinstance(ch, bytes) else str(ch)
                except Exception:
                    ch_str = str(ch)
                new_id = self.create_object(
                    name=f"{prefix or entry.name}_{ch_str}"
                ).object_id
                sub_atoms = atoms[chains == ch].copy()
                self.objects[new_id].state.atoms = sub_atoms
            entry.visible = False
        return created

    def clear_color_overrides(self):
        pass

    def reset_view(self):
        pass

    def set_representation_visible(
        self,
        name: str,
        visible: bool,
        *,
        object_id: str | None = None,
        every_object: bool = False,
    ) -> bool:
        """The one door the real viewer offers, so the double offers it too.

        The product calls this for every show/hide -- the eleven named setters
        are delegates to it -- and a double that answered only to the delegates
        made `set cartoon, off` report "'MockViewer' object has no attribute
        set_representation_visible" the moment the last caller was converted.
        Filling the gap here is the double's job: the alternative is the
        product carrying a `hasattr` around a method it declares.

        Aliases resolve through the registry, so `spheres` reaches `atoms` as
        it does in the real one.
        """
        from ..core.services.representations import REPRESENTATIONS  # noqa: PLC0415

        spec = REPRESENTATIONS.get(name)
        if spec is None:
            return False
        key = "ca_trace" if spec.name == "trace" else spec.name
        self._reps[key] = bool(visible)
        if spec.name == "atoms":
            self._show_atoms = bool(visible)
        elif spec.name == "cartoon":
            self._show_cartoon = bool(visible)
        return True

    def set_cartoon_visible(self, visible: bool):
        self._reps["cartoon"] = bool(visible)

    def set_trace_visible(self, visible: bool):
        self._reps["ca_trace"] = bool(visible)

    def set_sticks_visible(self, visible: bool):
        self._reps["sticks"] = bool(visible)

    def set_dots_visible(self, visible: bool):
        self._reps["dots"] = bool(visible)

    def set_surface_visible(self, visible: bool):
        self._reps["surface"] = bool(visible)

    def set_metaballs_visible(self, visible: bool):
        self._reps["metaball"] = bool(visible)

    def set_plane_visible(self, visible: bool):
        self._reps["plane"] = bool(visible)

    def get_view_state(self):
        return list(self._view_state)

    def set_view_state(self, view):
        vals = [float(v) for v in view]
        if len(vals) != 18:
            raise ValueError("view must contain 18 floats")
        self._view_state = vals

    def get_ray_view_state(self) -> list:
        return self.get_view_state()

    def get_atom_sphere_data(self) -> tuple:
        state = self.get_active_state()
        if state is None:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))
        coords = state.all_atom_coords
        if coords is None:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))
        n = coords.shape[0]
        positions = np.asarray(coords, dtype=float)
        colors = np.full((n, 3), 0.8, dtype=float)
        radii = np.full(n, 1.5, dtype=float)
        return positions, colors, radii

    def get_residue_positions(self, indices=None, *, object_id=None):
        oid = object_id or self._active_object_id
        if not oid or oid not in self.objects:
            return np.zeros((0, 3))
        state = self.objects[oid].state
        coords = state.all_atom_coords
        if coords is None:
             return np.zeros((0, 3))
        # For simplicity in mock, just return all if indices is None
        return coords

    def set_selected_residues(self, indices, *, object_id=None):
        self._selected_residues = [int(i) for i in list(indices)]

    def apply_transform_to_object(self, rotation, translation, *, object_id=None):
        oid = object_id or self._active_object_id
        if not oid or oid not in self.objects:
            return
        state = self.objects[oid].state
        # Match Viewer: row-vector coords are transformed as coords @ R^T + t,
        # so ``rotation`` applies the rotation matrix R to each point.
        if state.all_atom_coords is not None:
             state.all_atom_coords = (state.all_atom_coords @ rotation.T) + translation
        if state.atoms is not None:
             state.atoms["xyz"] = (state.atoms["xyz"] @ rotation.T) + translation

    def turn(self, axis, angle):
        self._nav_calls = getattr(self, "_nav_calls", [])
        self._nav_calls.append(("turn", str(axis), float(angle)))

    def move(self, axis, dist):
        self._nav_calls = getattr(self, "_nav_calls", [])
        self._nav_calls.append(("move", str(axis), float(dist)))

    def clip(self, mode, dist):
        self._nav_calls = getattr(self, "_nav_calls", [])
        self._nav_calls.append(("clip", str(mode), float(dist)))

class MockWindow:
    """Minimal window substitute for Cmd."""

    def __init__(self, viewer: MockViewer | None = None):
        self.viewer = viewer or MockViewer()
        self._object_counter = 0

    def refresh_objects(self):
        pass

    def load_structure_from_path(self, path: Path, name: str | None = None):
        self._object_counter += 1
        obj_id = f"obj_{self._object_counter}"
        obj_name = name or path.stem
        self.viewer._add_mock_object(obj_id, obj_name)
        return obj_id
