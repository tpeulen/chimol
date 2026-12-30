"""Annotations: landmarks, IMOD overlays, the volume crosshair.

Vaa3D's annotation model is three things on the data you are looking at:
**landmarks** you click into the volume, **IMOD models** (.mod) drawn in the
tomogram's own coordinates, and the **crosshair** that says where you are.
This plugin is all three, written through the two core seams WP6 added --
``viewer.world_point_at`` (the un-projected click, in the data's own space)
and the wizard **gesture hook** (the pointer itself, not just atom picks) --
plus the generic ``state.annotations`` payload the scene builder draws.

The feature lives in one directory, per the house rule: the wizard, the
commands, the ``.mod`` loader and the menu rows are all here, and the core
gained only the hooks any annotation feature would need.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from chimol.i18n import mark, tr

from ..api import PluginAPI
from ...commands.registry import CommandGroup, command
from ...io.imod import read_imod_model
from ...io.registry import FormatSpec
from ...ui.wizards.base import Wizard

logger = logging.getLogger(__name__)

__all__ = ["AnnotationsCommands", "LandmarkWizard", "plugin"]


#: Where a landmark sits when no plane answers: this many Å of sphere,
#: scaled to the volume so it reads at any zoom.
_LANDMARK_RADIUS_FRACTION = 0.012


class LandmarkWizard(Wizard):
    """``wizard landmarks``: click a volume, place a landmark on the plane.

    Vaa3D's Ctrl+click landmark, translated to this chrome's gesture: every
    press on the viewport un-projects through the frame's own matrices and
    intersects the volume's slice planes, and the hit becomes an
    annotation point in the **annotations** object -- list-visible,
    deletable, exportable like any object. ``done`` ends it.
    """

    name = "landmarks"
    title = mark("Place landmarks")

    def __init__(self) -> None:
        self._placed = 0
        self._cmd = None
        self._viewer = None
        self._dead = False

    def start(self, cmd, viewer, argument: str = "") -> None:
        super().start(cmd, viewer, argument)
        self._cmd, self._viewer = cmd, viewer
        if getattr(viewer, "volume", None) is None:
            self._dead = True
            cmd._emit_error(tr("landmarks need an open volume (`volume <file>)"))

    def prompt(self) -> list[str]:
        if self._dead:
            return [tr("Open a volume first; `done` leaves the wizard.")]
        return [tr("Click the volume to place landmarks ({placed} placed); `done` finishes.").format(
            placed=self._placed)]

    def on_gesture(self, phase, x, y, button, modifiers) -> bool:
        if self._dead:
            return False
        if phase != "press":
            return phase == "move"
        point, _axis = self._viewer.world_point_at(x, y)
        if point is None:
            self._cmd._emit_message(tr("landmark: click inside the volume"))
            return True
        view = self._viewer.volume
        radius = max(view.radius * _LANDMARK_RADIUS_FRACTION, 0.5)
        self._viewer.add_annotation(
            "point", point.reshape(1, 3), radii=radius,
            color=(1.0, 0.85, 0.1, 1.0),
            name=f"landmark_{self._placed}")
        self._placed += 1
        self._cmd._emit_message(
            tr("landmark {placed} at ({point:.1f}, {point2:.1f}, {point3:.1f})").format(placed=self._placed, point=point[0], point2=point[1], point3=point[2]))
        self.refresh(self._cmd, self._viewer)
        return True


def _volume_world_transform(viewer):
    """The open volume's pixel->world rule: ``world = origin + p * step``."""
    view = getattr(viewer, "volume", None)
    if view is None:
        return None
    index = view.index
    return (np.asarray(index.origin, dtype=float),
            np.asarray(index.step, dtype=float), view)


def load_imod_annotations(path, viewer) -> str:
    """A ``.mod`` as annotations, in the open volume's world space.

    IMOD contour points are model (pixel) coordinates; the model's own
    header offset/scale applies first (``to_world``), and a pixel-unit
    model is placed against the **open volume** -- pixel ``p`` lands at
    ``volume.origin + p * volume.step``, which is what "annotating this
    tomogram" means. Contours become lines, meshes become meshes,
    scattered objects become point sets.
    """
    path = Path(path)
    model = read_imod_model(path)
    transform = _volume_world_transform(viewer)
    if transform is None:
        raise ValueError(
            "a .mod needs an open volume to be placed against "
            "(`volume <file.tomo.pto>)")
    origin, step, _view = transform
    scale = model.angstroms_per_pixel
    placed = 0
    for obj in model.objects:
        colour = tuple(np.asarray(obj.rgba, dtype=float)[:4]) \
            if obj.rgba is not None else (0.3, 0.9, 1.0, 1.0)
        world = model.to_world(obj.points)
        if scale is None:
            # pixel units: place against the volume's own grid
            world = origin + world * step
        if obj.is_scattered:
            viewer.add_annotation("point", world, radii=np.maximum(
                np.mean(step) * 2.0, 0.5), color=colour,
                name=f"{obj.name or 'scattered'}")
            placed += 1
            continue
        for contour in obj.contours:
            if len(contour.points) < 2:
                continue
            viewer.add_annotation(
                "line", model.to_world(contour.points)
                if scale is not None else
                origin + model.to_world(contour.points) * step,
                color=colour, width=2.0,
                name=f"{obj.name or 'imod'}_{placed}")
            placed += 1
        for mesh in obj.meshes:
            if mesh.vertices is None or not len(mesh.vertices):
                continue
            vertices = model.to_world(mesh.vertices)
            if scale is None:
                vertices = origin + vertices * step
            viewer.add_annotation(
                "mesh", vertices, indices=mesh.indices, color=colour,
                name=f"{obj.name or 'imod'}_mesh")
            placed += 1
    if not placed:
        raise ValueError(f"{path.name}: nothing drawable (no contours, "
                         "meshes or points)")
    return f"{path.stem}: {placed} annotation(s)"


class AnnotationsCommands(CommandGroup):
    @command("annotations_load")
    def annotations_load(self, filename: str = "") -> None:
        """Load an IMOD ``.mod`` against the open volume (`load` routes too)."""
        if not filename:
            self._emit_error(tr("Usage: annotations_load <file.mod>"))
            return
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        path = Path(filename).expanduser()
        if not path.is_file():
            self._emit_error(tr("No such file: {filename}").format(filename=filename))
            return
        try:
            message = load_imod_annotations(path, viewer)
        except Exception as exc:               # noqa: BLE001 - a message, not a crash
            self._emit_error(tr("annotations: {exc}").format(exc=exc))
            return
        self._emit_message(message)

    @command("annotations_clear")
    def annotations_clear(self) -> None:
        """Drop every annotation (landmarks, IMOD overlays)."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        count = viewer.clear_annotations()
        self._emit_message(tr("cleared {count} annotation(s)").format(count=count))

    @command("volume_crosshair")
    def volume_crosshair(self, on: str = "on") -> None:
        """Toggle the orthoplane crosshair (Vaa3D's slice marker)."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        view = getattr(viewer, "volume", None)
        if view is None:
            self._emit_error(tr("no volume is open"))
            return
        view.crosshair = str(on).strip().lower() in ("on", "1", "true", "")
        viewer.update_view()
        self._emit_message(
            tr("crosshair {value}").format(value='on' if view.crosshair else 'off'))

    @command("isosurface")
    def isosurface(self, level: float = 0.0) -> None:
        """Draw an isosurface of the open volume (Vaa3D's surface mode).

        Marches the volume's own data at ``level`` (the active channel and
        timepoint) and adds the mesh as an annotation object -- the same
        world space the landmarks and IMOD overlays live in, so it lists,
        hides and clears with them. Without a level, the volume's own
        default contour (its transfer function's first opaque stop) is used.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        view = getattr(viewer, "volume", None)
        if view is None:
            self._emit_error(tr("isosurface: no volume is open"))
            return
        try:
            from ...geometry.marching_cubes import marching_cubes
        except Exception as exc:               # pragma: no cover
            self._emit_error(tr("isosurface: {exc}").format(exc=exc))
            return
        stops = list(getattr(view, "lut_levels", None)
                     or view.default_levels())
        if not float(level):
            level = float(stops[-1]["level"]) if stops else \
                view.sample_stats()[1] * 0.8
        shape = np.asarray(view.index.shape, dtype=int)
        # A display level keeps the march honest on big volumes: the whole
        # point of the container is never holding level 0.
        march_level = 0
        for candidate in range(view.index.levels):
            if max(view.index.level_shape(candidate)) <= 384:
                march_level = candidate
                break
        else:
            march_level = view.index.levels - 1
        data = view.read_level_box(
            march_level, [(0, int(n)) for n in
                          view.index.level_shape(march_level)])
        spacing = tuple(np.asarray(view.index.step, dtype=float)
                        * float(1 << march_level))
        verts, faces, _normals = marching_cubes(data, float(level),
                                                spacing=spacing)
        if not len(verts):
            self._emit_error(tr("isosurface: nothing crosses {level:.4g}").format(level=float(level)))
            return
        origin = view.index.origin
        viewer.add_annotation(
            "mesh", np.asarray(verts, dtype=float) + origin,
            indices=np.asarray(faces, dtype=np.intp),
            color=(0.55, 0.75, 1.0, 0.85), name=f"iso_{float(level):.4g}")
        self._emit_message(
            tr("isosurface at {level:.4g}: {n_verts} vertices").format(level=float(level), n_verts=len(verts)))

    @command("roi_clip")
    def roi_clip(self, on: str = "on") -> None:
        """Clip the view to the ROI box (Vaa3D's crop view, WP12).

        The last box the ROI wizard drew (or ``crop``'s coordinates)
        becomes six section planes: everything outside the box -- the
        volume *and* the structures -- stops drawing, which is what
        "focus on this region" means with the wall left standing.
        ``roi_clip off`` takes the walls down.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        from .roi import last_box

        if str(on).strip().lower() in ("off", "0", "false"):
            viewer.set_section(None)
            self._emit_message(tr("roi clip off"))
            return
        box = last_box()
        if box is None:
            self._emit_error(
                tr("roi_clip: no box -- `wizard roi` and drag one first"))
            return
        lo = np.minimum(np.asarray(box[0], float), np.asarray(box[1], float))
        hi = np.maximum(np.asarray(box[0], float), np.asarray(box[1], float))
        planes = []
        for axis in range(3):
            keep_in = np.zeros(3)
            keep_in[axis] = 1.0
            # `dot(view, xyz) + w >= 0` survives: the two walls per axis.
            planes.append((keep_in[0], keep_in[1], keep_in[2],
                           -float(lo[axis])))
            planes.append((-keep_in[0], -keep_in[1], -keep_in[2],
                           float(hi[axis])))
        viewer.set_section(None)
        for plane in planes:
            viewer.add_section(plane)
        self._emit_message(tr("roi clip on"))

    @command("crop")
    def crop(self, x0: float = 0.0, y0: float = 0.0, z0: float = 0.0,
             x1: float = 0.0, y1: float = 0.0, z1: float = 0.0,
             filename: str = "") -> None:
        """Crop the open volume to a box; a `.tomo.pto` object of its own.

        The box is the last one the ROI wizard drew, or six world
        coordinates given here (``crop x0 y0 z0 x1 y1 z1 [file]``). The
        crop keeps the channels and timepoints, carries the placement, and
        opens as a volume object -- the full render path, not a screenshot.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        from .roi import crop_volume, last_box

        box = last_box()
        coords = [float(v) for v in (x0, y0, z0, x1, y1, z1)]
        if any(abs(v) > 0.0 for v in coords):
            box = (tuple(coords[:3]), tuple(coords[3:]))
        if box is None:
            self._emit_error(
                tr("crop: no box -- `wizard roi` and drag one, or give six "
                "coordinates"))
            return
        destination = Path(filename).expanduser() if filename else \
            Path(f"{getattr(viewer.volume, 'name', 'crop')}_crop")
        try:
            path = crop_volume(viewer, box, destination)
        except Exception as exc:               # noqa: BLE001 - a message
            self._emit_error(tr("crop: {exc}").format(exc=exc))
            return
        self._emit_message(tr("cropped -> {name}").format(name=path.name))


class _Plugin:
    name = "annotations"

    def register(self, api: PluginAPI) -> None:
        from .roi import RoiWizard  # noqa: PLC0415

        api.add_group(AnnotationsCommands)
        api.add_wizard("landmarks", LandmarkWizard)
        api.add_wizard("roi", RoiWizard)
        api.add_format(FormatSpec(
            name="IMOD model",
            suffixes=(".mod",),
            kind="annotation",
            doc="IMOD annotation model, placed against the open volume",
        ))
        api.add_menu(mark("Tools"), [
            (mark("Place landmarks…"), "wizard landmarks"),
            (mark("Crop a region…"), "wizard roi"),
            (mark("Volume crosshair"), "volume_crosshair on"),
            (mark("Clear annotations"), "annotations_clear"),
        ])


plugin = _Plugin()
