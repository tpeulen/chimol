from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from chimol.i18n import tr

from ...io.export import unscale_coordinates, write_structure
from ...io.registry import names_a_session
from ...commands.base import secondary_structure_by_residue, unquote_argument
from ...commands.registry import CommandGroup, command
from ...core.selection.types import Selection



class ExportCommands(CommandGroup):
    """Image and data export commands."""



    @command("save")
    def save(self, filename: str = "", selection: Selection = "") -> None:
        """Write a structure or image (PyMOL ``save filename [, selection]``).

        The format follows the extension: ``.pdb``/``.ent``/``.pqr`` write PDB,
        ``.cif``/``.mmcif`` write mmCIF, ``.png`` saves the viewport, and anything
        unrecognised writes PDB -- which is PyMOL's own rule rather than an
        error, since a mistyped extension should still leave a usable file.

        What is written is the structure **as the viewer holds it**: coordinates
        as currently transformed, atoms as currently present. Re-exporting the
        source file instead would silently discard whatever the user did.

        The secondary structure goes with it -- the file's own or ``dss``'s:
        ``HELIX``/``SHEET`` records in PDB, ``_struct_conf``/
        ``_struct_sheet_range`` in mmCIF -- and ``load`` reads it back.
        """
        if not filename:
            self._emit_error(tr("Usage: save <filename> [, selection]"))
            return

        # A path from the in-viewport file dialog (and from a typed line)
        # arrives quoted so commas and spaces survive the parser; the quotes
        # are packaging, not part of the name.
        path = Path(unquote_argument(str(filename))).expanduser()
        if path.suffix.lower() == ".png":
            self.png(str(path))
            return
        if path.suffix.lower() in (".stl", ".wrl", ".vrml", ".glb", ".gltf", ".obj", ".ply"):
            self._save_scene_mesh(path)
            return
        # A session, not a structure: `save figure.pse` is how a PyMOL user
        # saves their work, so the extension has to route there.
        if names_a_session(path):
            self.invoke("session_save", str(path))
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        # Which object to write: the one the selection resolved against, not
        # whichever happens to be active. `save out.pdb, sugars` must write
        # `sugars`; reading the active object's arrays while masking with another
        # object's selection is a length mismatch when the two differ in size and,
        # worse, silently writes the wrong atoms when they do not.
        mask = None
        state = None
        selection = str(selection).strip()
        if selection:
            try:
                object_id, _, mask = self._resolve_selection_to_atom_mask(
                    viewer, selection
                )
            except Exception as exc:
                self._emit_error(tr("save: {exc}").format(exc=exc))
                return
            if mask is None or not np.asarray(mask, dtype=bool).any():
                self._emit_error(tr("save: selection '{selection}' matched no atoms").format(selection=selection))
                return
            entry = viewer.objects.get(object_id)
            state = getattr(entry, "state", None)

        if state is not None:
            atoms = getattr(state, "atoms", None)
            coords = getattr(state, "all_atom_coords", None)
            centre = getattr(state, "raw_center", None)
        else:
            state = viewer.active_state()
            atoms = getattr(state, "atoms", None)
            coords = getattr(state, "all_atom_coords", None)
            centre = getattr(state, "raw_center", None)

        if atoms is None or coords is None:
            self._emit_error(
                tr("save: that object has no atoms to write "
                "(load a structure first)")
            )
            return

        xyz = unscale_coordinates(
            coords,
            viewer.scale_factor,
            centre,
        )

        try:
            # The per-residue assignment the object holds -- read from its
            # file or computed by `dss` -- goes out as HELIX/SHEET records or
            # `_struct_conf`/`_struct_sheet_range`, so it survives the file.
            fmt, written = write_structure(
                path, atoms, xyz, mask=mask,
                title=str(getattr(window, "windowTitle", lambda: "")() or ""),
                secondary_structure=secondary_structure_by_residue(state),
            )
        except Exception as exc:
            self._emit_error(tr("save: could not write {path}: {exc}").format(path=path, exc=exc))
            return

        self._emit_message(tr("Wrote {written} atoms as {upper}: {path}").format(written=written, upper=fmt.upper(), path=path))

    def _save_scene_mesh(self, path: Path) -> None:
        """Write the drawn scene as a 3-D model file, routed by extension.

        ``.glb``/``.gltf`` write binary glTF -- the format PowerPoint's
        Insert ▸ 3D Models takes; ``.stl`` writes triangles for printing and
        CAD; ``.wrl``/``.vrml`` write VRML 2.0 with per-vertex colours;
        ``.obj`` and ``.ply`` write per-vertex-coloured meshes for Blender and
        MeshLab.
        Spheres and sticks -- analytic on screen -- are tessellated back into
        triangles; lines, labels and the translucent map fog are skipped.
        """
        from ...io.mesh_export import scene_mesh_objects, write_glb, write_stl, write_wrl  # noqa: PLC0415

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        scene = viewer.get_current_scene()
        # Through the overlay: tessellating a mesoscale scene and writing it is
        # seconds of work with nothing on screen to say so, which is the same
        # "is it hung?" the loader had.
        with self.progress(tr("Exporting {name}").format(name=path.name)) as report:
            report(0.1, tr("collecting triangles"))
            objects = scene_mesh_objects(scene) if scene is not None else []
            report(0.5, tr("{sum:,} triangles").format(sum=sum(len(o['faces']) for o in objects)))
            self._write_scene_mesh(path, objects, report)
        return

    def _write_scene_mesh(self, path: Path, objects: list, report) -> None:
        """Write *objects* in the format *path*'s extension names."""
        from ...io.mesh_export import write_glb, write_obj, write_ply, write_stl, write_wrl  # noqa: PLC0415

        if not objects:
            self._emit_error(
                tr("save: the scene has no triangles to export -- load and show "
                "something first")
            )
            return
        suffix = path.suffix.lower()
        report(0.6, tr("writing {value}").format(value=suffix.lstrip('.') or 'the model'))
        try:
            if suffix in (".glb", ".gltf"):
                count = write_glb(path, objects)
                note = tr(" (binary glTF; PowerPoint: Insert ▸ 3D Models)")
            elif suffix == ".stl":
                count = write_stl(path, objects)
                note = tr(" (no colours; STL carries geometry only)")
            elif suffix == ".obj":
                count = write_obj(path, objects)
                note = ""
            elif suffix == ".ply":
                count = write_ply(path, objects)
                note = ""
            else:
                count = write_wrl(path, objects)
                note = ""
        except (OSError, ValueError) as error:
            self._emit_error(tr("save: {error}").format(error=error))
            return
        self._emit_message(
            tr("save: wrote {path} -- {n_objects} object(s), {count:,} triangles{note}").format(path=path, n_objects=len(objects), count=count, note=note)
        )

    @command("png")
    def png(
        self,
        filename: str = "",
        width: int = 0,
        height: int = 0,
        dpi: int = 0,
        ray: bool = False,
        *,
        supersample: int = 3,
        transparent: bool = False,
        camera: str = "",
    ) -> None:
        """Save the scene as a PNG of any size, supersampled, optionally transparent.

        PyMOL syntax plus two options: ``png file [, width [, height [, dpi
        [, ray]]]] [, supersample=3] [, transparent=0]``. Width and height
        default to the viewport's scene column (one alone keeps its aspect);
        the framing is the window's. ``supersample=s`` averages s x s sub-pixel
        samples; ``transparent=1`` writes RGBA with the background at alpha 0;
        ``dpi`` is stored in the file. Images larger than the GPU's texture
        limit are drawn in tiles.
        """
        if not filename:
            self._emit_error(tr("Usage: png filename [, width [, height [, dpi [, ray]]]] [, supersample=3] [, transparent=0]"))
            return

        width = int(width) if width and int(width) > 0 else None
        height = int(height) if height and int(height) > 0 else None

        path = Path(unquote_argument(str(filename))).expanduser()
        if path.suffix.lower() != ".png":
            path = path.with_suffix(".png")

        if ray:
            # The *traced* picture, in the named file. This traced into a
            # temporary file and then wrote the raster export here, so
            # `png file, ray=1` saved the rasteriser's image under the
            # tracer's name (found comparing the two in PRD-128 WP18).
            self.ray(str(path), str(width or 0), str(height or 0),
                     transparent=bool(transparent))
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        try:
            # Straight to the renderer. A speculative `save_png` on the
            # viewer was tried first and raised `AttributeError` every time on
            # every host -- no viewer has ever had that method, only the test
            # double did -- so the fallback *was* the implementation, and the
            # tests took a branch the product never reached.
            ok = self._save_png_from_renderer(
                viewer, path, width=width, height=height, dpi=int(dpi or 0),
                supersample=max(int(supersample or 1), 1), transparent=bool(transparent),
                camera=str(camera or "").strip().lower())
        except Exception as exc:
            self._emit_error(tr("Failed to write PNG {path}: {exc}").format(path=path, exc=exc))
            return

        if ok:
            self._emit_message(tr("Wrote PNG: {path}").format(path=path))
        else:
            self._emit_error(tr("Failed to write PNG {path}").format(path=path))

    @command("volume_png")
    def volume_png(self, filename: str = "") -> None:
        """Save the current **volume** view.

        The frame already carries the tomogram -- this is ``png`` with the
        guarantee that there is a volume to save: without one it says so
        rather than writing an empty scene as though it had.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        from ...render.vol import is_vol_view  # noqa: PLC0415

        if not any(is_vol_view(getattr(e.state, "volume", None))
                   for e in viewer.objects.values()):
            self._emit_error(tr("volume_png: no volume is open (`volume <file>)"))
            return
        self.invoke("png", filename)

    @command("movie")
    def movie(self, filename: str = "", frames: int = 36) -> None:
        """Render a 360-degree orbit as frames.

        One PNG per frame beside ``<filename>`` (``orbit_000.png`` ...),
        plus an animated ``.gif`` when the name says one. The camera comes
        back to where it was; the frames are the scene alone, no chrome --
        the same picture ``png`` takes, turned.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        renderer = viewer.renderer
        grab = getattr(renderer, "grab_image", None)
        if not callable(grab):
            self._emit_error(tr("movie: this renderer cannot grab frames"))
            return
        from PIL import Image  # noqa: PLC0415

        base = Path(str(filename or "orbit")).expanduser()
        if base.suffix.lower() == ".gif":
            base = base.with_suffix("")
        frames = max(min(int(frames), 360), 4)
        turn = 360.0 / frames
        saved_view = viewer.get_view_state()
        images = []
        try:
            for index in range(frames):
                viewer.turn("y", turn)
                viewer.update_view()
                with self._windows_hidden(renderer):
                    image = grab(chrome=False)
                if image is None:
                    self._emit_error(tr("movie: a frame failed to render"))
                    return
                frame_path = base.parent / \
                    f"{base.name}_{index:03d}.png"
                Image.fromarray(np.asarray(image)).save(frame_path)
                images.append(np.asarray(image))
        finally:
            viewer.set_view_state(saved_view)
            viewer.update_view()
        gif = base.parent / f"{base.name}.gif"
        frames_out = []
        for image in images:
            frames_out.append(
                Image.fromarray(image).convert("P", palette=Image.ADAPTIVE))
        frames_out[0].save(gif, save_all=True, append_images=frames_out[1:],
                           duration=[80] * len(images), loop=0)
        self._emit_message(
            tr("movie: {n_images} frames + {name} in {parent}").format(n_images=len(images), name=gif.name, parent=base.parent))

    @staticmethod
    def _scene_pixel_size(viewer) -> tuple[int, int]:
        """The size of the rectangle the viewport draws the scene into.

        Asks the GL widget, which is the only thing that knows how much of
        itself the panel and the sequence strip have taken. Falls back to the
        widget's own size, and then to 800x600, so a viewer without a real
        widget -- the mock the tests use, a headless session -- still traces
        something rather than refusing.
        """
        default = (800, 600)
        renderer = viewer.renderer
        if renderer is None:
            return default

        # The **renderer** is asked first, not `renderer.widget()`: a window
        # owns a canvas beside the renderer and answers `widget()` with None,
        # so going through the widget falls to the 800x600 default.
        #
        # That default puts a 4:3 image in a 16:10 viewport. The blit
        # preserves aspect -- it must, or a traced frame is a different picture
        # from the one that was traced -- so the image was letterboxed and the
        # *live* scene showed through the bars on either side. It read as "ray
        # only traced part of the view", and the cause was that nothing had
        # asked the view how big it was.
        for source in (renderer, getattr(renderer, "widget", lambda: None)()):
            if source is None:
                continue
            sizer = getattr(source, "scene_pixel_size", None)
            if callable(sizer):
                try:
                    width, height = sizer()
                    if width > 0 and height > 0:
                        return int(width), int(height)
                except Exception:  # noqa: BLE001
                    pass
            for pair in (("width", "height"), ("_width", "_height")):
                try:
                    w, h = (getattr(source, pair[0]), getattr(source, pair[1]))
                    w, h = (w() if callable(w) else w), (h() if callable(h) else h)
                    if w and h and w > 0 and h > 0:
                        return int(w), int(h)
                except Exception:  # noqa: BLE001
                    pass
        return default

    @command("ray")
    def ray(self, *tokens: str, ao: int = 0, dof: float = 0.0, focus: str = "",
            transparent: bool = False) -> None:
        """Ray-trace the current scene.

        PyMOL syntax: ray [width, [height]] or ray filename, width, height
        Default output: chimol_ray_YYYYMMDD_HHMMSS.png

        PRD-128 WP13 options: ``ao=N`` ambient occlusion from N cosine-weighted
        rays per hit (reach 10 A); ``dof=<aperture A>`` depth of field,
        focused at ``focus=<selection>`` (the centre of rotation by default);
        ``transparent=1`` an RGBA image with the background at alpha 0. An
        orthoscopic view traces orthographically.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        args = list(tokens)
        default_w, default_h = 800, 600
        width = default_w
        height = default_h

        # Rejoin with commas so the filename-vs-size detection below keeps the
        # structure the central tokenizer already split on.
        joined = ", ".join(args).strip()
        output_path: str | None = None

        if joined:
            if "," in joined:
                parts = [p.strip() for p in joined.split(",")]

                def _number(text: str) -> int | None:
                    """*text* as an int, or ``None`` when it is not a number."""
                    try:
                        return int(float(text))
                    except (ValueError, TypeError):
                        return None

                # A leading *number* is a width, not a filename. PyMOL spells
                # this `ray 200, 150`, and reading the first field as a name
                # unconditionally turned that into a file called `200.png`
                # traced at the default size -- so the one form users actually
                # type both ignored the size it was given and littered the
                # working directory.
                first = _number(parts[0]) if parts[0] else None
                if parts[0] and first is None:
                    output_path = parts[0]
                    rest = parts[1:]
                else:
                    rest = parts
                nums = [n for n in (_number(p) for p in rest) if n is not None]
            else:
                nums = []
                for tok in joined.split():
                    try:
                        nums.append(int(float(tok)))
                    except (ValueError, TypeError):
                        continue
        else:
            nums = []

        # What the viewport actually shows, which is the scene *column* and not
        # the widget -- the panel has a column of its own and the sequence
        # viewer a band. PyMOL: "default width and height are taken from the
        # current viewpoint. If one is specified but not the other, then the
        # missing value is scaled so as to preserve the current aspect ratio."
        scene_w, scene_h = self._scene_pixel_size(viewer)

        explicit_size = False
        if len(nums) >= 2 and nums[0] > 0 and nums[1] > 0:
            width, height = nums[0], nums[1]
            explicit_size = True
        elif len(nums) >= 1 and nums[0] > 0:
            width = nums[0]
            # The current aspect, not a fixed 4:3. A hard-coded 0.75 traces a
            # different field from the one on screen for every window that is
            # not 4:3, which is most of them.
            height = max(1, int(round(width * scene_h / max(scene_w, 1))))
            explicit_size = True

        if not explicit_size:
            width, height = scene_w, scene_h

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if output_path:
            out_path = Path(output_path).expanduser()
        else:
            out_path = Path(tempfile.gettempdir()) / f"chimol_ray_{timestamp}.png"
        if out_path.suffix.lower() != ".png":
            out_path = out_path.with_suffix(".png")

        # (A "grab the live viewport instead of tracing" shortcut used to sit
        # here, guarded by `if callable(grab_current)` where `grab_current` was
        # assigned `None` on the line above -- twenty-one lines that could not
        # run. Removed rather than repaired: `ray` traces, and `png` grabs.)

        view_state_func = getattr(viewer, "get_ray_view_state", None)
        if not callable(view_state_func):
            self._emit_message(tr("ray: viewer does not support ray tracing"))
            return

        from ...core.settings.config import _DISPLAY_CONFIG
        from ...render.raytracer import (
            TRACEABLE_KINDS,
            Sphere,
            _camera_from_view_state,
            render_scene,
            trace,
            traceable_geometry_counts,
        )

        try:
            view = view_state_func()
        except Exception as exc:
            self._emit_error(tr("ray: failed to read the camera: {exc}").format(exc=exc))
            return
        camera = _camera_from_view_state(view)
        scale = float(getattr(viewer, "scale_factor", 1.0) or 1.0)
        if float(dof or 0.0) > 0.0 and not camera.orthographic:
            camera.aperture = float(dof) * scale
            if str(focus).strip():
                try:
                    hits = self._resolve_selection_to_atom_masks(viewer, str(focus))
                except ValueError as exc:
                    self._emit_error(tr("ray: focus: {exc}").format(exc=exc))
                    return
                points = []
                for object_id, _name, mask in hits:
                    entry = viewer.objects.get(object_id)
                    coords = getattr(getattr(entry, "state", None), "all_atom_coords", None)
                    m = np.asarray(mask, dtype=bool)
                    if coords is not None and np.asarray(coords).shape[0] == m.shape[0]:
                        points.append(np.asarray(coords, dtype=float)[m])
                if points:
                    centre = np.concatenate(points).mean(axis=0)
                    camera.focus = float((centre - camera.origin) @ camera.forward)
        trace_extras = {
            "ao_samples": max(int(ao or 0), 0),
            "ao_distance": 10.0 * scale,
            "lens_samples": 16,
            "transparent": bool(transparent),
        }

        # The scene is what the viewport draws -- cartoon, sticks, surface,
        # spheres, wireframe -- and the tracer takes all of it. This decision
        # used to be made from the *sphere* count instead, so a cartoon-only
        # display (the default) counted zero and `ray` refused with a message
        # about a limitation the tracer no longer had. Ask the scene.
        scene = None
        scene_func = getattr(viewer, "get_current_scene", None)
        if callable(scene_func):
            try:
                scene = scene_func()
            except Exception:
                scene = None
        counts = traceable_geometry_counts(scene)
        dropped = {k: v for k, v in counts.items() if k not in TRACEABLE_KINDS}
        use_scene_path = any(k in TRACEABLE_KINDS for k in counts)

        # Where the depth cue starts and ends. `render_scene` derives these from
        # the scene's own bounds; the sphere fallback below has to say it here.
        fog_front: float | None = None
        fog_back: float | None = None

        spheres: list = []
        if not use_scene_path:
            if scene is not None:
                # A viewer that produced a scene has told us everything it draws.
                # Falling through to the atoms here gave a second opinion that
                # disagreed: after `hide everything` the scene was empty and the
                # viewport blank, while `get_atom_sphere_data(visible_only=True)`
                # still offered the 32 ligand atoms -- and `ray` drew them.
                if dropped:
                    kinds = ", ".join(sorted(dropped))
                    self._emit_error(
                        tr("ray: the only thing shown is {kinds} geometry, which the ray tracer does not draw. Use 'png' to capture it as displayed.").format(kinds=kinds)
                    )
                else:
                    self._emit_message(tr("ray: nothing is shown; nothing to trace"))
                return

            sphere_data = getattr(viewer, "get_atom_sphere_data", None)
            if not callable(sphere_data):
                self._emit_message(tr("ray: viewer does not support ray tracing"))
                return
            try:
                # What is *drawn*, not every atom: `ray` used to trace the whole
                # molecule in every state, so `hide everything` and
                # `show spheres, resn NAG` gave the identical picture.
                positions, colors_rgb, radii = sphere_data(visible_only=True)
            except TypeError:
                positions, colors_rgb, radii = sphere_data()
            except Exception as exc:
                self._emit_error(tr("ray: failed to extract scene data: {exc}").format(exc=exc))
                return

            if positions.shape[0] == 0:
                # Distinguish "nothing is shown" from "what is shown cannot be
                # traced": only the second is a limitation of the tracer, and the
                # user can act on either.
                if dropped:
                    kinds = ", ".join(sorted(dropped))
                    self._emit_error(
                        tr("ray: the only thing shown is {kinds} geometry, which the ray tracer does not draw. Use 'png' to capture it as displayed.").format(kinds=kinds)
                    )
                else:
                    self._emit_message(tr("ray: nothing is shown; nothing to trace"))
                return

            for i in range(positions.shape[0]):
                spheres.append(Sphere(
                    center=positions[i],
                    radius=float(radii[i]) if i < len(radii) else 1.0,
                    color=np.clip(colors_rgb[i], 0.0, 1.0),
                ))

            try:
                along = (positions - camera.origin) @ camera.forward
                fog_front = float(np.nanmin(along - radii))
                fog_back = float(np.nanmax(along + radii))
            except Exception:
                fog_front = fog_back = None

        # A gap that is shown beats a gap that is hidden: labels are rasterised
        # glyphs and the tracer has no glyph, so say they are missing from the
        # image rather than let the user hunt for them in it.
        if dropped:
            kinds = ", ".join(f"{n} {k}" for k, n in sorted(dropped.items()))
            self._emit_message(tr("ray: not traced and absent from the image: {kinds}").format(kinds=kinds))


        ray_cfg = _DISPLAY_CONFIG.get("ray", {})
        light_cfg = _DISPLAY_CONFIG.get("lighting", {})

        # Legacy single light direction (fallback)
        legacy_light_dir = np.asarray(
            light_cfg.get("light_direction", [0.0, 0.0, 1.0]),
            dtype=float,
        )
        # New multi-light from ray config
        light_dirs = ray_cfg.get("light_directions", [[0.0, 0.0, 1.0]])
        light_dirs_arr = np.asarray(light_dirs, dtype=float)
        if light_dirs_arr.ndim == 1:
            light_dirs_arr = light_dirs_arr.reshape(1, 3)

        ambient = float(ray_cfg.get("ambient", 0.14))
        diffuse = float(ray_cfg.get("diffuse", 0.45))
        specular = float(ray_cfg.get("specular", 0.25))
        shininess = float(ray_cfg.get("shininess", 40.0))
        direct_specular = float(ray_cfg.get("direct_specular", 0.30))
        direct_specular_power = float(ray_cfg.get("direct_specular_power", 55.0))
        reflect_power = float(ray_cfg.get("reflect_power", 1.0))
        direct = float(ray_cfg.get("direct", 0.45))
        direct_power = float(ray_cfg.get("power", 1.0))
        legacy_lighting = float(ray_cfg.get("legacy_lighting", 0.0))
        ssaa_val = int(ray_cfg.get("antialias", 2))
        gamma = float(ray_cfg.get("gamma", 2.2))
        shadow_enabled = bool(ray_cfg.get("shadow", True))
        shadow_fudge = float(ray_cfg.get("shadow_fudge", 0.001))
        shadow_decay_factor = float(ray_cfg.get("shadow_decay_factor", 0.2))
        shadow_decay_range = float(ray_cfg.get("shadow_decay_range", 1.8))
        # The same three the viewport reads: PyMOL's depth cue is global, so
        # a traced image and the screen must not be able to disagree about it.
        cue_cfg = _DISPLAY_CONFIG.get("depth_cue", {}) or {}
        depth_cue = bool(cue_cfg.get("enabled", True))
        fog_start = float(cue_cfg.get("start", 0.45))
        fog_intensity = float(cue_cfg.get("intensity", 1.0))
        color_blend = bool(ray_cfg.get("color_blend", True))
        color_blend_red = float(ray_cfg.get("color_blend_red", 0.17))
        color_blend_green = float(ray_cfg.get("color_blend_green", 0.25))
        color_blend_blue = float(ray_cfg.get("color_blend_blue", 0.14))

        # The *live* background, not the configured one. `bg_color` writes to
        # the renderer and `ray` read the configuration, so the two disagreed
        # from the moment anyone set a background: `bg_color white; ray` traced
        # onto black. The configuration is the fallback for a viewer that has no
        # renderer yet, which is the only case it is right for.
        # Asked for rather than assumed: `ray` is written against any viewer
        # that can describe its scene, and one that cannot say what its
        # background is falls back to the configured value.
        reader = getattr(viewer, "get_background_color", None)
        live_background = reader() if callable(reader) else None
        bg_rgb = self._parse_background(
            live_background
            if live_background is not None
            else _DISPLAY_CONFIG.get("background", "k")
        )

        # PyMOL's own two settings for how thick a traced line comes out; see
        # `line_radius_for_camera`.
        line_width = float(_DISPLAY_CONFIG.get("line_width", 1.0))
        line_radius = float(ray_cfg.get("line_radius", 0.0))

        # PRD-128 WP13: the section planes cut the traced picture as they cut
        # the window's, capped by the same setting. Planes naming one object
        # are the rasteriser's alone for now.
        clip_planes = [tuple(row[:4]) for row in (getattr(viewer, "sections", None) or [])
                       if len(row) == 4]
        clip_caps = bool((_DISPLAY_CONFIG.get("section") or {}).get("caps", True))

        progress = np.zeros(1, dtype=np.int64)
        cancel = np.zeros(1, dtype=np.int64)
        total_rows = height * max(1, ssaa_val)

        # The first render of a session compiles the tracer's shader, which is a
        # fraction of a second rather than the ~30 s the numba build cost -- but
        # it is still the largest part of a small render, and with nothing said
        # it reads as "ray is slow". The note is cheap; say it once.
        from ...render import compute

        if not compute.shader_compiled("raytrace.wgsl"):
            self._emit_message(
                tr("ray: compiling the tracer -- once per session, well under a second")
            )

        if use_scene_path:
            shown = ", ".join(f"{n} {k}" for k, n in sorted(counts.items()) if k in TRACEABLE_KINDS)
            self._emit_message(
                tr("ray: rendering the current scene ({shown}) at {width}x{height} ...").format(shown=shown, width=width, height=height)
            )

            def _render_scene() -> np.ndarray:
                return render_scene(
                    scene=scene,
                    camera=camera,
                    light_directions=light_dirs_arr,
                    width=width,
                    height=height,
                    background=bg_rgb,
                    ambient=ambient,
                    diffuse=diffuse,
                    specular=specular,
                    shininess=shininess,
                    ssaa=ssaa_val,
                    direct_specular=direct_specular,
                    direct_specular_power=direct_specular_power,
                    reflect_power=reflect_power,
                    direct=direct,
                    direct_power=direct_power,
                    legacy_lighting=legacy_lighting,
                    shadow=shadow_enabled,
                    shadow_fudge=shadow_fudge,
                    shadow_decay_factor=shadow_decay_factor,
                    shadow_decay_range=shadow_decay_range,
                    gamma=gamma,
                    depth_cue=depth_cue,
                    fog_start=fog_start,
                    fog_intensity=fog_intensity,
                    color_blend=color_blend,
                    color_blend_red=color_blend_red,
                    color_blend_green=color_blend_green,
                    color_blend_blue=color_blend_blue,
                    line_width=line_width,
                    line_radius=line_radius,
                    clip_planes=clip_planes,
                    clip_caps=clip_caps,
                    progress=progress,
                    cancel=cancel,
                    **trace_extras,
                )

            render_func = _render_scene
        else:
            self._emit_message(tr("ray: tracing {n_spheres} spheres at {width}x{height} ...").format(n_spheres=len(spheres), width=width, height=height))

            def _render_trace() -> np.ndarray:
                return trace(
                    spheres=spheres,
                    camera=camera,
                    light_directions=light_dirs_arr,
                    width=width,
                    height=height,
                    background=bg_rgb,
                    ambient=ambient,
                    diffuse=diffuse,
                    specular=specular,
                    shininess=shininess,
                    ssaa=ssaa_val,
                    direct_specular=direct_specular,
                    direct_specular_power=direct_specular_power,
                    reflect_power=reflect_power,
                    direct=direct,
                    direct_power=direct_power,
                    legacy_lighting=legacy_lighting,
                    shadow=shadow_enabled,
                    shadow_fudge=shadow_fudge,
                    shadow_decay_factor=shadow_decay_factor,
                    shadow_decay_range=shadow_decay_range,
                    gamma=gamma,
                    depth_cue=depth_cue,
                    fog_start=fog_start,
                    fog_intensity=fog_intensity,
                    fog_front=fog_front,
                    fog_back=fog_back,
                    color_blend=color_blend,
                    color_blend_red=color_blend_red,
                    color_blend_green=color_blend_green,
                    color_blend_blue=color_blend_blue,
                    clip_planes=clip_planes,
                    clip_caps=clip_caps,
                    progress=progress,
                    cancel=cancel,
                    **trace_extras,
                )

            render_func = _render_trace

        self._render_ray_async(
            render_func=render_func,
            progress=progress,
            cancel=cancel,
            total_rows=total_rows,
            out_path=out_path,
            width=width,
            height=height,
            viewer=viewer,
            window=window,
        )

    def _render_ray_in_viewport(
        self,
        render_func: Callable[[], np.ndarray],
        progress: np.ndarray,
        cancel: np.ndarray,
        total_rows: int,
        out_path: Path,
        width: int,
        height: int,
        viewer: object,
        window: object | None,
    ) -> None:
        """Trace with the **in-viewport** progress overlay.

        The render runs on a worker thread while this one owns the frame: it
        polls the counter the tracer writes, drives the chrome's overlay and
        repaints. That is the right way round, because drawing must happen on
        the thread that owns the surface.

        Cancelling works by writing into the same shared array the tracer polls.
        """
        import threading  # noqa: PLC0415

        started = time.time()
        result: dict[str, object] = {}

        def _work() -> None:
            try:
                result["image"] = render_func()
            except Exception as exc:  # noqa: BLE001 - reported on the main thread
                result["error"] = exc

        thread = threading.Thread(target=_work, name="chimol-ray", daemon=True)
        overlay = self._progress_overlay()
        with self.progress(
            tr("Ray tracing {width}x{height}").format(width=width, height=height),
            message=tr("starting the tracer"),
            cancellable=True,
        ) as report:
            try:
                thread.start()
            except RuntimeError:
                # No threads on this host (Pyodide without pthreads): trace
                # on this thread. The overlay shows "starting" and the frame
                # after it shows the result; there is nothing to poll.
                _work()
            else:
                while thread.is_alive():
                    thread.join(timeout=1.0 / 15.0)
                    done = int(progress[0]) if len(progress) else 0
                    fraction = (done / total_rows) if total_rows > 0 else None
                    report(fraction, tr("{done:,} of {total_rows:,} rows").format(done=done, total_rows=total_rows))
                    if overlay is not None and overlay.cancelled:
                        # The tracer polls this and returns early.
                        cancel[0] = 1
                thread.join()

        error = result.get("error")
        if error is not None:
            self._emit_error(tr("ray: {error}").format(error=error))
            return
        if overlay is not None and overlay.cancelled:
            self._emit_message(tr("ray: cancelled"))
            return
        image = result.get("image")
        if image is None:
            self._emit_error(tr("ray: render returned no image"))
            return
        self._finish_ray(image, out_path, width, height, viewer, window, started)

    def _render_ray_async(
        self,
        render_func: Callable[[], np.ndarray],
        progress: np.ndarray,
        cancel: np.ndarray,
        total_rows: int,
        out_path: Path,
        width: int,
        height: int,
        viewer: object,
        window: object | None,
    ) -> None:
        """Run *render_func* with the in-viewport progress overlay.

        One path for every host: the chrome draws a bar, an ETA and a Cancel
        button on its own.
        """
        self._render_ray_in_viewport(
            render_func, progress, cancel, total_rows,
            out_path, width, height, viewer, window,
        )


    def _finish_ray(
        self,
        image: object,
        out_path: Path,
        width: int,
        height: int,
        viewer: object,
        window: object | None,
        started: float | None = None,
    ) -> None:
        """Save the ray-traced image, show the overlay and emit a message.

        The elapsed time is part of the message because `ray` is the one command
        whose cost varies by orders of magnitude with the scene, and a report of
        "slow" that carries no number cannot be acted on -- it took a session of
        measuring to establish that a render this tool called slow was under a
        second, and the machine was loaded. Saying it costs one string.
        """
        try:
            if image is None:
                self._emit_error(tr("ray: render returned no image"))
                return
            from PIL import Image
            # PRD-128 WP10: the figure overlays and 3-D labels, rasterised at
            # the traced size and laid over the traced picture.
            over = getattr(getattr(viewer, "renderer", None), "with_figure", None)
            if callable(over):
                try:
                    image = over(np.asarray(image))
                except Exception:  # noqa: BLE001 - the traced picture still saves
                    pass
            img = Image.fromarray(image)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(str(out_path), "PNG")
            show_overlay = getattr(viewer, "show_ray_overlay", None)
            if callable(show_overlay):
                # The array itself, not an image object of a toolkit: the
                # renderer takes arrays only.
                try:
                    show_overlay(np.ascontiguousarray(image))
                except Exception:  # noqa: BLE001 - the file is already written
                    pass
            took = "" if started is None else f" in {time.time() - started:.1f}s"
            self._emit_message(
                tr("ray: wrote {out_path} ({width}x{height}){took}").format(out_path=out_path, width=width, height=height, took=took)
            )
        except Exception as exc:
            self._emit_error(tr("ray: failed to save image: {exc}").format(exc=exc))
        finally:
            try:
                if window is not None:
                    window.update_sequence_view()
            except Exception:
                pass

    def _parse_background(self, spec) -> tuple:
        if isinstance(spec, str):
            spec = spec.strip().lower()
            if spec in ("k", "black"):
                return (0, 0, 0)
            if spec in ("w", "white"):
                return (255, 255, 255)
        try:
            items = np.asarray(spec, dtype=float).flatten()
            # RGBA as well as RGB: the renderer keeps an alpha, and taking only
            # a three-long sequence sent every live background to the fallback.
            if len(items) in (3, 4):
                return tuple(int(max(0, min(255, x * 255))) for x in items[:3])
        except Exception:
            pass
        return (0, 0, 0)

    def _save_png_from_renderer(
        self,
        viewer,
        path: Path,
        *,
        width: int | None,
        height: int | None,
        dpi: int = 0,
        supersample: int = 1,
        transparent: bool = False,
        camera: str = "",
    ) -> bool:
        renderer = viewer.renderer
        if renderer is None:
            return False
        from ...render.export import write_png  # noqa: PLC0415

        # PRD-128 WP14: a stereo pair or a 360 panorama (`camera`, or the
        # `camera` command's mode).
        from ...core.settings.registry import get_setting  # noqa: PLC0415

        mode = camera or str(get_setting("stereo_mode") or "mono")
        if mode not in ("", "mono"):
            export_camera = getattr(renderer, "export_camera", None)
            if callable(export_camera):
                scale = float(getattr(viewer, "scale_factor", 1.0) or 1.0)
                image = export_camera(
                    mode, width, height, supersample=supersample, transparent=transparent,
                    separation=float(get_setting("stereo_separation") or 0.0) * scale,
                    convergence=float(get_setting("stereo_convergence") or 0.0) * scale)
                if image is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_png(path, image, dpi=dpi or None)
                    return True

        parent = path.parent
        parent.mkdir(parents=True, exist_ok=True)
        # PRD-128 WP1: any size, supersampled, optionally transparent -- the
        # scene alone, drawn offscreen through the window's own renderer.
        export = getattr(renderer, "export_image", None)
        if callable(export):
            image = export(width, height, supersample=supersample, transparent=transparent)
            if image is not None:
                write_png(path, image, dpi=dpi or None)
                return True

        # A host without the export path (a page's scene sink): the frame as
        # it is, at the viewport's size.
        #
        # `grab_image` re-renders the frame into an offscreen target through
        # the same code, which is more correct than reading a window back.
        grab = getattr(renderer, "grab_image", None)
        if not callable(grab):
            return False
        if width or height or transparent or supersample > 1:
            self._emit_message(
                tr("png: this host draws the frame at the viewport's size, opaque")
            )
        # A saved image is a picture of the *scene*: `chrome=False` leaves out
        # the menu bar, the sequence strip, the panels and the status line,
        # and the in-viewport windows come out for the grab -- PyMOL's own
        # output carries no GUI either.
        with self._windows_hidden(renderer):
            try:
                image = grab(chrome=False)
            except TypeError:
                # A renderer whose grab takes no arguments.
                image = grab()
        if image is None:
            return False
        write_png(path, np.ascontiguousarray(image)[..., :3], dpi=dpi or None)
        return True

    @contextmanager
    def _windows_hidden(self, renderer):
        """Draw a frame without the in-viewport windows, then restore them."""
        gui = getattr(renderer, "_internal_gui", None)
        if gui is None or not getattr(gui, "draw_windows", False):
            yield
            return
        gui.draw_windows = False
        try:
            update = getattr(renderer, "update", None)
            repaint = getattr(renderer, "repaint", None)
            # `repaint` rather than `update`: the grab happens inside this block
            # and an `update` only *schedules* a paint, so the windows would
            # still be in the buffer that gets saved.
            (repaint or update or (lambda: None))()
            yield
        finally:
            gui.draw_windows = True
            update = getattr(renderer, "update", None)
            if callable(update):
                update()

    def _parse_optional_int(self, parts: list[str], index: int) -> int | None:
        if index >= len(parts):
            return None
        text = parts[index].strip()
        if not text:
            return None
        if "=" in text:
            _, text = text.split("=", 1)
            text = text.strip()
        try:
            value = int(float(text))
        except Exception:
            return None
        return value if value > 0 else None

    def _parse_optional_bool(self, parts: list[str], index: int) -> bool:
        if index >= len(parts):
            return False
        text = parts[index].strip().lower()
        if "=" in text:
            _, text = text.split("=", 1)
            text = text.strip().lower()
        return text in ("1", "true", "yes", "on")
