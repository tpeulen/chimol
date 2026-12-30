"""Viewer: the `.chm.pto` container a camera flies through (a mixin; see viewer.py).

A container is not an object. Every other thing the viewer holds is a
:class:`~chimol.render.scene.SceneObject` -- atoms in memory, packed into buffers,
rebuilt when anything about them changes. A gigastructure container is the
opposite arrangement: the atoms stay on disk, the frame decides which of them
exist for the next 16 milliseconds, and nothing is ever rebuilt. Giving it an
object entry would mean promising an object's API over 10^9 atoms -- select
them, colour them, copy them -- and none of that is what a container answers.

So it sits beside the scene rather than in it: one slot on the viewer, handed
to the renderer with the frame (``frame_arguments``), drawn into the same pass
as the objects and against the same depth buffer. What the two share is the
camera -- and the scene's **anchor**, which is why an empty scene still carries
the container's centre and radius: the anchor is what keeps float32 precision
where the camera is (PRD-103 Phase A), and a container 6x10^5 A from the origin
against an anchor of ``(0, 0, 0)`` is the jitter that rule exists to prevent.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from ._common import logger, np
from ._surface import Base


class ContainerMixin(Base):
    @property
    def container(self):
        """The open :class:`~chimol.render.chm.ContainerView`, or ``None``."""
        return getattr(self, "_container", None)

    def open_container(self, path, *, detail_px: Optional[float] = None,
                       budget_bytes: Optional[int] = None,
                       fit_camera: bool = True, entry=None) -> str:
        """Open a `.chm.pto` container and fly the camera to it.

        Parameters
        ----------
        path:
            The container file.
        detail_px:
            Screen-space error, in pixels, at which a chunk is opened into its
            children. Bigger = coarser = fewer bytes.
        budget_bytes:
            What one frame's cut may name. Crossing it makes the picture
            coarser, never partial.
        entry:
            The object that takes the container (a session restoring its
            objects); a new one without it.

        Returns
        -------
        str
            The container's name, for the caller to report.
        """
        from ...render.chm import ContainerView  # noqa: PLC0415

        opened = Path(path)
        view = ContainerView.open(
            opened,
            **({} if detail_px is None else {"detail_px": float(detail_px)}),
            **({} if budget_bytes is None else {"budget_bytes": int(budget_bytes)}),
        )
        # Containers are stored in physical world coordinates; ordinary
        # objects are centred and scaled on load.  Choose one raw-world origin
        # for both before the container enters the scene.  An existing
        # structure owns the origin; otherwise the container's own bounds do,
        # so a later structure can adopt it through `_shared_raw_center`.
        origin = None
        for existing in self.objects.values():
            candidate = getattr(existing.state, "raw_center", None)
            if candidate is not None:
                origin = np.asarray(candidate, dtype=float).reshape(3)
                break
        if origin is None:
            lo, hi = np.asarray(view.index.meta["world_bounds"], dtype=float)
            origin = (lo + hi) * 0.5
        view.set_scene_transform(
            origin, float(getattr(self, "_scale_factor", 1.0) or 1.0)
        )
        # A real object entry carries the handle (see `open_volume`): the
        # object list shows what is streaming, visibility works, and the
        # Density panel can see a `.smlm.pto` cloud beside the maps.
        self.close_container()
        self._container = view
        if entry is None:
            entry = self.create_object(name=opened.stem.replace(".pto", ""))
        entry.state.stream_view = view
        entry.placeholder = False
        logger.info(
            "container %s: %s atoms, %s chunks over %s levels",
            opened.name, view.index.meta.get("n_atoms"),
            view.index.meta.get("n_chunks"), view.index.meta.get("levels"),
        )
        self._push_container(view)
        if fit_camera:
            self.frame_container()
        self.update_view()
        return opened.name

    def frame_container(self) -> None:
        """Aim the camera at the whole container."""
        view = self.container
        if view is None or self.renderer is None:
            return
        try:
            self.renderer.look_at(np.asarray(view.center, dtype=float))
            self.renderer.fit_to_radius(float(view.radius))
        except Exception:  # noqa: BLE001 - a renderer without a camera (a sink)
            logger.debug("container: this renderer has no camera to frame with")

    def close_container(self) -> None:
        """Close the open container, if there is one."""
        view = getattr(self, "_container", None)
        self._container = None
        self._push_container(None)
        for entry in self.objects.values():
            if getattr(entry.state, "stream_view", None) is view:
                entry.state.stream_view = None
        if view is not None:
            try:
                view.close()
            except Exception:  # noqa: BLE001 - closing twice is not an error
                logger.debug("container: close failed", exc_info=True)

    # -- the volume slots -------------------------------------------------- #
    #
    # A `.tomo.pto` volume is the same arrangement as a container -- too big
    # to hold, so the frame decides which tiles exist -- and gets the same
    # shape: slots beside the scene, handed to the renderer with the frame,
    # drawn against the same depth buffer. PRD-126 WP3 widened it from one
    # slot to N: Vaa3D opens volumes side by side, and the old "one at a
    # time" close-on-open made a second tomogram impossible. Each volume is
    # a real object entry, so the Density panel and the eyes already know
    # how to tell them apart.

    @property
    def volume(self):
        """The most recently opened :class:`~chimol.render.vol.VolView`.

        The ``set slice_*``/``volume_mode`` commands act on this one -- a
        script means "the volume I just opened", and the panel edits per
        object. **Not** ``self._volume``: the `Viewer` class declares
        ``_volume = _StateField("volume")`` for the map objects, so a write
        of that name forwards the value into the active object's state --
        which contoured the VolView as a map and crashed the frame. The
        list lives under ``_volume_views``, a name no descriptor claims.
        """
        views = getattr(self, "_volume_views", None) or []
        return views[-1] if views else None

    def open_volume(self, path, *, fit_camera: bool = True,
                    entry=None) -> str:
        """Open a `.tomo.pto` volume container and fly the camera to it.

        The volume becomes a **real object** -- an entry in the object list
        whose ``state.volume`` carries the
        :class:`~chimol.render.vol.VolView` -- so the Density panel, the
        switcher and visibility see it through the same machinery a map
        uses. The object carries the handle; the tiles stay on disk.
        Opening a second volume keeps the first (Vaa3D's side-by-side
        viewing); the list draws in open order, later volumes veiling
        earlier ones like transparent objects.

        ``entry`` adopts an existing object (a session restoring its
        objects) instead of creating one; the volume still opens.
        """
        from ...render.vol import VolView  # noqa: PLC0415

        opened = Path(path)
        view = VolView.open(opened)
        views = list(getattr(self, "_volume_views", None) or [])
        views.append(view)
        self._volume_views = views
        # A real object entry: the Object List shows it, the Density panel
        # edits its transfer function, visibility toggles the draw. The
        # VolView goes into `state.volume` — the SAME field a map uses — so
        # every existing Density panel control works 1:1 without
        # special-casing. The scene builder skips it (it draws through the
        # streaming path, not through contouring).
        created = entry is None
        if created:
            entry = self.create_object(name=opened.stem)
        entry.state.volume = view
        entry.state.volume_levels = view.default_levels()
        entry.placeholder = False
        if not getattr(entry, "source_path", None):
            entry.source_path = str(opened)
        logger.info(
            "volume %s: %s voxels over %s levels, %s tiles",
            opened.name, view.index.shape, view.index.levels,
            view.index.meta.get("n_tiles"),
        )
        self._push_volumes(self._visible_volume_views())
        if fit_camera:
            self.frame_volume()
        # A time-series volume grows the playback timeline:
        # the clock asks for the count, the count must know about the file.
        sync_timeline = getattr(self, "_sync_timeline_length", None)
        if callable(sync_timeline):
            sync_timeline()
        self.update_view()
        return opened.name

    def frame_volume(self) -> None:
        """Aim the camera at the whole (most recent) volume."""
        view = self.volume
        if view is None or self.renderer is None:
            return
        try:
            self.renderer.look_at(np.asarray(view.center, dtype=float))
            self.renderer.fit_to_radius(float(view.radius))
        except Exception:  # noqa: BLE001 - a renderer without a camera (a sink)
            logger.debug("volume: this renderer has no camera to frame with")

    def _visible_volume_views(self) -> list:
        """The volume views whose object entries are visible, in open order."""
        from ...render.vol import is_vol_view  # noqa: PLC0415

        views = []
        for view in getattr(self, "_volume_views", None) or []:
            for entry in self.objects.values():
                if getattr(entry.state, "volume", None) is view and \
                        getattr(entry, "visible", True):
                    views.append(view)
                    break
        # In-memory maps drawn by the raymarch, visible
        # entries only, in object order.
        map_views = self.__dict__.get("_map_volume_views") or {}
        for object_id, entry in self.objects.items():
            view = map_views.get(object_id)
            if view is not None and getattr(entry, "visible", True):
                views.append(view)
        return views

    def close_volume(self, view=None) -> None:
        """Close every open volume, or just ``view`` when one is named.

        ``view`` is the per-object remove path; without it this is the
        ``volume`` command's "close them all".
        """
        from ...render.vol import is_vol_view  # noqa: PLC0415

        views = list(getattr(self, "_volume_views", None) or [])
        closing = [v for v in views if v is view] if is_vol_view(view) \
            else views
        if not closing:
            return
        self._volume_views = [v for v in views if v not in closing]
        for view_ in closing:
            for entry in self.objects.values():
                if getattr(entry.state, "volume", None) is view_:
                    entry.state.volume = None
                    entry.state.volume_levels = []
            try:
                view_.close()
            except Exception:  # noqa: BLE001 - closing twice is not an error
                logger.debug("volume: close failed", exc_info=True)
        self._push_volumes(self._visible_volume_views())
        # Re-run the timeline sync: grow-only by design (a stale longer
        # timeline is an empty late frame, not a wrong one), but a reopen
        # after a close may still need to grow it back.
        sync_timeline = getattr(self, "_sync_timeline_length", None)
        if callable(sync_timeline):
            sync_timeline()

    def _push_volumes(self, views) -> None:
        """Hand the volumes to whatever is drawing, the way a scene is handed.

        A renderer without a volume path (the ray tracer, a mock) says so by
        not having the method, and the volumes simply do not appear.
        """
        push = getattr(self.renderer, "set_volumes", None) if self.renderer \
            else None
        if not callable(push):
            push = getattr(self.renderer, "set_volume", None) \
                if self.renderer else None
        if callable(push):
            try:
                push(list(views))
            except Exception:  # noqa: BLE001 - a renderer that cannot still draws
                logger.debug("volume: renderer refused it", exc_info=True)

    def _sync_streaming_slots(self) -> None:
        """Re-push the streaming slots after a visibility-only change.

        The slots live on the renderer, visibility lives on the object
        entries: an eye toggle in the object list must reach the draw, or
        hiding a volume/container would leave it on screen while the list
        claimed otherwise.
        """
        for object_id, entry in self.objects.items():
            stream = getattr(entry.state, "stream_view", None)
            if stream is not None:
                self._push_container(stream if entry.visible else None)
        self._push_volumes(self._visible_volume_views())

    # -- section planes ---------------------------------------------------- #
    #
    # Kept on the viewer, beside the container, for the same reason: they are a
    # property of what is being *looked at*, not of the widget looking. Planes
    # held on the canvas cannot be set from a script with no window, which is
    # where a demo and a test both live.
    #
    # A *list*, because one plane is a half-space: opening a model from two
    # sides, or cutting a corner out of it, needs their intersection. Six is
    # the renderer's limit (`shading.wgsl::CLIP_MAX`).

    #: How many section planes the renderer will take. Six since PRD-126
    #: WP12: three make a corner, and six make a box -- an ROI's crop-view.
    SECTION_MAX = 6

    @property
    def section_planes(self) -> list:
        """The live :class:`~chimol.core.camera.section.SectionPlane` objects.

        Carry an id, a name and an enabled flag -- what a keyframe needs to
        name a plane and blend towards it. :attr:`sections` is the same list
        flattened to what the renderer takes.
        """
        return list(getattr(self, "_sections", ()))

    @property
    def sections(self) -> list:
        """The live cuts as ``(nx, ny, nz, d)``, which is what a frame takes."""
        return [plane.row for plane in self.section_planes if plane.enabled]

    def section_state(self) -> list:
        """Plain data for every plane: a keyframe, a session or a script."""
        from ..camera.section import capture  # noqa: PLC0415

        return capture(self.section_planes)

    def apply_section_state(self, state) -> None:
        """Replace the planes with a captured state (the inverse of the above).

        This is the seam an animation drives: a movie interpolates two captured
        states with `camera.section.blend_all` and hands the result here every
        frame. Nothing about it needs a window, so a sweep can be rendered
        offscreen exactly as it looks live.
        """
        from ..camera.section import restore  # noqa: PLC0415

        self._sections = list(restore(state))[: self.SECTION_MAX]
        self._push_section()

    @property
    def section(self):
        """The first cut as ``(nx, ny, nz, d)``, or ``None`` -- the shorthand."""
        planes = self.sections
        return planes[0] if planes else None

    @staticmethod
    def _as_plane(plane):
        """A `SectionPlane` from a plane object, a 4-tuple or plain data."""
        from ..camera.section import coerce  # noqa: PLC0415

        return coerce(plane)

    def set_section(self, plane) -> str:
        """Replace every section with ``plane``; ``None`` clears them all.

        Unlike ``clip``, which moves the near and far planes and can therefore
        only cut perpendicular to the view, a section plane is fixed in the
        **model**: cut the spine along its axis, then orbit and look at the cut
        face.
        """
        self._sections = [] if plane is None else [self._as_plane(plane)]
        self._push_section()
        return "off" if not self._sections else "on"

    def add_section(self, plane) -> int:
        """Add another cutting plane; returns its index.

        Raises when the renderer's limit is reached rather than silently
        dropping it -- a cut that does not appear reads as a broken plane, not
        as a full table.
        """
        planes = self.section_planes
        if len(planes) >= self.SECTION_MAX:
            raise ValueError(f"at most {self.SECTION_MAX} section planes")
        planes.append(self._as_plane(plane))
        self._sections = planes
        self._push_section()
        return len(planes) - 1

    def update_section(self, index: int, plane) -> None:
        """Move or re-aim the ``index``-th plane."""
        planes = self.section_planes
        if not 0 <= int(index) < len(planes):
            raise IndexError(f"no section plane {index}")
        # Keep the plane's id and name: a keyframe refers to it, and moving a
        # cut is not making a different one.
        from dataclasses import replace  # noqa: PLC0415

        fresh = self._as_plane(plane)
        old_plane = planes[int(index)]
        planes[int(index)] = replace(fresh, id=old_plane.id, name=old_plane.name,
                                     enabled=old_plane.enabled,
                                     object=fresh.object or old_plane.object)
        self._sections = planes
        self._push_section()

    def enable_section(self, index: int, on: Optional[bool] = None) -> bool:
        """Show or hide the ``index``-th plane without deleting it; returns it.

        Hiding rather than removing is the difference between "is this cut the
        one I want" and "start again": the plane keeps its id, its name and its
        offset, so a keyframe still refers to it and turning it back on returns
        the exact cut. ``on=None`` toggles.

        Indices are into :attr:`section_planes`, which counts hidden planes
        too. :attr:`sections` -- what the renderer takes -- does not, so the
        two only agree while everything is visible.
        """
        from dataclasses import replace  # noqa: PLC0415

        planes = self.section_planes
        if not 0 <= int(index) < len(planes):
            raise IndexError(f"no section plane {index}")
        plane = planes[int(index)]
        wanted = (not plane.enabled) if on is None else bool(on)
        planes[int(index)] = replace(plane, enabled=wanted)
        self._sections = planes
        self._push_section()
        return wanted

    def remove_section(self, index: Optional[int] = None) -> None:
        """Drop one plane, or all of them when ``index`` is ``None``."""
        if index is None:
            self._sections = []
        else:
            planes = self.section_planes
            if not 0 <= int(index) < len(planes):
                raise IndexError(f"no section plane {index}")
            del planes[int(index)]
            self._sections = planes
        self._push_section()

    def _push_section(self) -> None:
        """Hand the planes to whatever is drawing; a renderer without one ignores."""
        planes = self.sections or None
        for target in (getattr(self, "canvas", None), self.renderer):
            push = getattr(target, "set_section", None) if target else None
            if callable(push):
                try:
                    push(planes)
                except Exception:  # noqa: BLE001 - a renderer that cannot cut still draws
                    logger.debug("section: target refused it", exc_info=True)

    # -- figure overlays -------------------------------------
    @property
    def figure(self) -> dict:
        """The figure overlays, as plain data (a copy; change it with :meth:`set_figure`).

        ``key``, ``scalebar``, ``labels2d``, ``arrows2d`` and the last
        ``spectrum`` (what ``key auto`` shows); see :mod:`chimol.render.figure`.
        """
        from ...render.figure import copy_figure  # noqa: PLC0415

        return copy_figure(getattr(self, "_figure", None))

    def set_figure(self, figure) -> None:
        """Replace the figure overlays; ``None`` clears them."""
        from ...render.figure import copy_figure  # noqa: PLC0415

        self._figure = copy_figure(figure)
        self._push_figure()

    def _push_figure(self) -> None:
        """Hand the figure to whatever is drawing, the way the section planes go."""
        figure = getattr(self, "_figure", None)
        if figure is not None:
            # Scene units per angstrom: the scale bar measures in angstroms,
            # the scene is drawn scaled (`_scale_factor`).
            figure["scene_scale"] = float(getattr(self, "_scale_factor", 1.0) or 1.0)
        for target in (getattr(self, "canvas", None), self.renderer):
            push = getattr(target, "set_figure", None) if target else None
            if callable(push):
                try:
                    push(figure)
                except Exception:  # noqa: BLE001 - a renderer without overlays still draws
                    logger.debug("figure: target refused it", exc_info=True)
                break

    def _push_container(self, view) -> None:
        """Hand the container to whatever is drawing, the way a scene is handed.

        A renderer that has no streaming path (the ray tracer, a mock) says so
        by not having the method, and a container simply does not appear in
        what it draws.
        """
        push = getattr(self.renderer, "set_container", None) if self.renderer else None
        if callable(push):
            try:
                push(view)
            except Exception:  # noqa: BLE001 - a renderer that cannot stream still draws
                logger.debug("container: renderer refused it", exc_info=True)
