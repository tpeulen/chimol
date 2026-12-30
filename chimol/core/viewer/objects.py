"""Viewer: the objects methods (a mixin; see viewer.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    DEPOSITED_SS_SUFFIXES,
    _DEFAULT_ATOM_RADIUS_A,
    _DISPLAY_CONFIG,
    _bead_mask,
    _build_trace_ups,
    _compute_center_radius,
    _extract_ca_trace,
    _is_bead_model,
    _MolViewObjectEntry,
    _MolViewObjectState,
    _rgba,
    _three_to_one_array,
    assign_ss_c3_from_atoms,
    bead_mask,
    contextmanager,
    copy_state,
    logger,
    np,
)
from ._surface import Base


#: Atoms above which no secondary structure is searched (the gigastructure guard).
_SS_ATOM_LIMIT = 400_000


class ObjectsMixin(Base):
    def apply_payload(
        self, payload, *, object_id: str | None = None, fit_camera: bool = True
    ) -> None:
        """Load everything a reader recovered from a file into one object.

        The single route from a file into the viewer. RMF used to have its own
        -- ``set_rmf_data``, which filled a parallel set of state fields -- and
        the consequence was not that RMF looked slightly different but that it
        received nothing the common path knew: beads drawn at one default radius
        instead of their own, decimated to a fraction of themselves rather than
        drawn as impostors, and a hierarchy whose check boxes moved nothing at
        all.

        Parameters
        ----------
        payload : StructurePayload
            What the reader produced.
        object_id : str, optional
            Which object to load into; the active one by default.
        fit_camera : bool, optional
            Frame the result -- PyMOL's ``auto_zoom``, which its own wizard
            turns **off** before building a preview (`cmd.set('auto_zoom', 0)`
            in `do_library`). An object created beside the one you are looking
            at must not throw your framing away.
        """
        extras = getattr(payload, "extras", None) or {}
        # One picture at the end, not one per thing the payload brings.
        with self.suspend_updates(), self.activate_object(object_id):
            entry = self.objects.get(self._active_object_id)
            source = str(getattr(entry, "source_path", None) or "")
            deposited = source.lower().endswith(DEPOSITED_SS_SUFFIXES)
            self.set_coordinates(
                payload.coords,
                assign_secondary_structure=not deposited,
                fit_camera=fit_camera,
                trace_coords=payload.trace_coords,
                res_ids=payload.res_ids,
                res_names=payload.res_names,
                chain_ids=payload.chain_ids,
                atoms=payload.atoms,
                atom_radii=payload.atom_radii,
                bonds=payload.bonds,
                hierarchy=payload.hierarchy,
                resolutions=payload.resolutions,
                resolution_default_mask=payload.resolution_default_mask,
                bead_occlusion=extras.get("bead_occlusion"),
            )
            if extras.get("anisou") is not None:
                # PRD-128 WP11: the per-atom ANISOU tensors, for `ellipsoids`.
                features = dict(getattr(self, "_atom_features", None) or {})
                features["anisou"] = np.asarray(extras["anisou"], dtype=float)
                self._atom_features = features

            # Real coordinates have landed, so the entry that received them is no
            # longer the placeholder a fresh viewer keeps for pre-load settings.
            # Nothing else cleared the flag, so a viewer built by calling this
            # directly -- the CLI, a test, the headless path -- reported
            # `is_empty()` True with a structure loaded, and every command that
            # guards on it refused. `show cartoon` does not guard, which is why
            # geometry appeared while `color` and `spectrum` answered "nothing is
            # loaded" and the difference showed up as a colourless render.
            active_entry = self.objects.get(self._active_object_id)
            if active_entry is not None:
                active_entry.placeholder = False

            state = self._get_active_state()
            if extras.get("restraints"):
                state.restraints = extras["restraints"]
            if extras.get("rmf_provenance"):
                state.rmf_provenance = extras["rmf_provenance"]
            if extras.get("rmf_frame_series") is not None:
                state.rmf_frame_series = extras["rmf_frame_series"]
            if extras.get("rmf_frame_metadata") is not None:
                state.rmf_frame_metadata = extras["rmf_frame_metadata"]
            if extras.get("frame_radii") is not None:
                # Scaled here, once, into the units ``all_atom_radii`` is kept
                # in -- the frame seam that reads it has no view to ask.
                state.frame_radii = (
                    np.asarray(extras["frame_radii"], dtype=float)
                    * float(self._scale_factor)
                )
            if extras.get("frame_colors") is not None:
                state.frame_colors = np.asarray(extras["frame_colors"], dtype=float)
            if extras.get("bead_colors") is not None:
                # The file's own colours, so a model that states them is drawn
                # as it says rather than in the viewer's default. `color` still
                # overrides, as it does for a structure read from a PDB.
                state.colors_per_atom_override = _rgba(extras["bead_colors"])

            # Frames last. `set_frames` centres and scales over the *whole*
            # trajectory, which is what stops the model jumping about as it
            # plays; doing it before `set_coordinates` would leave the object
            # centred on one frame instead.
            if payload.frames is not None and len(payload.frames) > 0:
                self.set_frames(np.asarray(payload.frames, dtype=float))

            # The file's own HELIX/SHEET records or `_struct_conf` rows, as
            # `add_structure` does; the computed assignment where it has none.
            if deposited and not self._apply_deposited_secondary_structure(source):
                self._assign_raw_secondary_structure()
    def add_payload(
        self,
        payload,
        *,
        name: str | None = None,
        source_path: str | None = None,
        fit_camera: bool = True,
    ) -> str:
        """Create an object from a reader payload and return its id.

        Parameters
        ----------
        payload : StructurePayload
            What the reader produced.
        name : str, optional
            Display name for the object list.
        source_path : str, optional
            Where it came from, for the info panel and for deposited
            secondary-structure lookup.

        Returns
        -------
        str
            The new object's id.
        """
        entry = self.create_object(name=name, source_path=source_path)
        self.apply_payload(
            payload, object_id=entry.object_id, fit_camera=fit_camera
        )
        if source_path and not str(source_path).lower().endswith(DEPOSITED_SS_SUFFIXES):
            # (a structure suffix was already read by apply_payload)
            self._apply_deposited_secondary_structure(source_path)
        return entry.object_id
    @staticmethod
    def _residue_bead_mask(res_names) -> np.ndarray | None:
        """Which *traced residues* are beads, one entry per trace point.

        The atom-level mask says which rows are beads; the cartoon is built per
        residue, so it needs the same question asked of the trace. In an
        integrative entry one bead contributes exactly one trace point, which is
        what makes the two masks line up with each other.

        Parameters
        ----------
        res_names : sequence or None
            Per-trace-point residue names, as handed to ``set_coordinates``.

        Returns
        -------
        numpy.ndarray or None
            Boolean mask over trace points, or ``None`` when there are no names.
        """
        return bead_mask(res_names)
    def is_empty(self) -> bool:
        """Whether the viewer holds nothing a command could act on.

        A fresh viewer -- and one just emptied by ``delete all`` -- keeps a
        **placeholder** entry so that settings made before anything is loaded
        survive the first load. It is not a molecule. Answering commands about
        it as though it were is how an empty viewer came to report ``zoom all``
        as "matched no atoms" and ``spectrum`` as "that object has no atoms to
        colour": both describe a broken molecule, where in fact there is none.

        Returns
        -------
        bool
            True when every entry is a placeholder, or there are no entries.
        """
        return not any(
            not entry.placeholder for entry in self.objects.values()
        )
    def _prune_placeholders(self) -> None:
        """Drop any placeholder-only entries."""
        removed_any = False
        for oid in list(self.objects.keys()):
            entry = self.objects.get(oid)
            if entry is not None and entry.placeholder:
                self.objects.pop(oid, None)
                removed_any = True
        if removed_any and self._active_object_id not in self.objects:
            self._active_object_id = next(iter(self.objects), None)
        if not self.objects:
            self._auto_create_enabled = False
    def create_object(
        self,
        name: str | None = None,
        source_path: str | None = None,
        *,
        placeholder: bool = False,
    ) -> _MolViewObjectEntry:
        if not placeholder:
            self._prune_placeholders()
        self._object_counter += 1
        object_id = f"obj{self._object_counter}"
        entry = _MolViewObjectEntry(
            object_id=object_id,
            # Unique, always. Every command that names an object resolves the
            # *first* match, so two objects called `twin` meant the second was
            # unreachable by name: `color red, twin` painted one of them
            # silently, `activate twin` could never reach the other, and
            # `delete twin` left a `twin` behind. PyMOL and the reference
            # viewer both keep names unique for the same reason -- a name is
            # an address here, and an address that resolves to two things is
            # not one.
            name=self.unique_object_name(name or f"Object {self._object_counter}"),
            source_path=source_path,
            placeholder=placeholder,
        )
        defaults = _DISPLAY_CONFIG.get("defaults", {})
        try:
            entry.state.color_mode = str(defaults.get("color_mode", "single"))
        except Exception:
            entry.state.color_mode = "single"
        self.objects[object_id] = entry
        self._active_object_id = object_id
        self._auto_create_enabled = True
        return entry
    def unique_object_name(self, name: str, *, exclude: str | None = None) -> str:
        """*name*, or the first free ``name_2``, ``name_3`` after it.

        Parameters
        ----------
        name : str
            What the caller asked for.
        exclude : str, optional
            An object id whose own name does not count as a clash -- for a
            rename that keeps the name it already has.

        Returns
        -------
        str
            A name no other object holds -- ``name``, then ``name_2``,
            ``name_3``. That is PyMOL's own scheme, from
            ``ExecutiveProcessObjectName``: pattern ``_%d``, starting at 2.

        Notes
        -----
        PyMOL gates this on ``auto_rename_duplicate_objects``, which it ships
        **off**: a second `load` under an existing name replaces that object
        rather than making a second one. chimol registers the same setting and
        ships it **on**, and the difference is deliberate -- PyMOL stacks
        states inside one object, chimol does not, so "replace" there means
        "keep both, addressed by state" and here would mean "lose the first".
        Turn it off for PyMOL's behaviour; duplicates are then allowed and a
        name addresses whichever came first.
        """
        if not self._auto_rename_duplicates():
            return str(name or "").strip() or "object"
        wanted = str(name or "").strip() or "object"
        taken = {
            str(getattr(entry, "name", ""))
            for object_id, entry in self.objects.items()
            if object_id != exclude
        }
        if wanted not in taken:
            return wanted
        index = 2
        while f"{wanted}_{index}" in taken:
            index += 1
        return f"{wanted}_{index}"
    @staticmethod
    def _auto_rename_duplicates() -> bool:
        """Whether a duplicate name gets a suffix; PyMOL's setting, our default."""
        try:
            from ..settings import registry as settings_api  # noqa: PLC0415

            return bool(settings_api.get_setting("auto_rename_duplicate_objects"))
        except Exception:  # noqa: BLE001 - a viewer without the settings module
            return True
    def rename_object(self, object_id: str, name: str) -> str:
        """Rename an object, keeping names unique, and return the name used.

        On the viewer rather than in the command, because uniqueness is a
        property of the object list and the list is what owns it -- a second
        caller renaming through `entry.name` directly would reintroduce exactly
        the duplicate this prevents.
        """
        entry = self.objects.get(str(object_id))
        if entry is None:
            raise KeyError(object_id)
        chosen = self.unique_object_name(name, exclude=str(object_id))
        entry.name = chosen
        self.objects.touch("touch", str(object_id), "name",
                            label=f"rename to {chosen}")
        return chosen
    def _ensure_active_entry(self, create_if_missing: bool = True) -> _MolViewObjectEntry | None:
        if self._active_object_id in self.objects:
            return self.objects[self._active_object_id]
        if self.objects:
            # Prefer a non-placeholder entry
            for oid, entry in self.objects.items():
                if not entry.placeholder:
                    self._active_object_id = oid
                    return entry
            # Fallback to first placeholder if that's all we have
            oid, entry = next(iter(self.objects.items()))
            self._active_object_id = oid
            return entry
        if create_if_missing and self._auto_create_enabled:
            return self.create_object(placeholder=True)
        return None
    def _get_active_state(self) -> _MolViewObjectState:
        entry = self._ensure_active_entry()
        if entry is None:
            raise RuntimeError("No active object available")
        return entry.state
    def get_active_object_id(self) -> str | None:
        return self._active_object_id
    def set_active_object(self, object_id: str) -> bool:
        if object_id not in self.objects:
            return False
        if self._active_object_id == object_id:
            return True
        self._active_object_id = object_id
        self.update_view()
        return True
    def set_object_visible(self, object_id: str, visible: bool) -> None:
        entry = self.objects.get(object_id)
        if entry is None:
            return
        entry.visible = bool(visible)
        # Visibility is a property of the *entry*, so the mapping never sees
        # the change; the registry has to be told, and told *what* changed --
        # a history of "something happened" is a history nobody can replay.
        # Named, not numbered: `touch obj3` in the action list tells a reader
        # nothing, and the id is not what the object list shows them.
        self.objects.touch(
            "touch", str(object_id), "shown" if visible else "hidden",
            label=f"{'show' if visible else 'hide'} {getattr(entry, 'name', object_id)}",
        )
        # Nothing about this object's geometry changed -- only whether it is
        # drawn -- so this asks `update_view` for the visibility-only path
        # rather than the unconditional rebuild every other mutation needs.
        self.update_view(visibility_only=True)
        # Streaming slots (a `.tomo.pto` volume, a `.chm.pto`/`.smlm.pto`
        # container) are not scene geometry: their show/hide reaches the
        # draw through the renderer push, not the scene rebuild. The method
        # lives on the container mixin of the same combined viewer.
        sync = getattr(self, "_sync_streaming_slots", None)
        if callable(sync):
            sync()
    def remove_object(self, object_id: str) -> bool:
        if object_id not in self.objects:
            return False
        # An accessible volume's mean-position bead is part of the dye, not
        # an object in its own right: deleting the dye takes the bead with
        # it, or the scene keeps a marker addressing a dead object -- the
        # measurement wizard then refuses the distance the bead was put
        # there to make.
        entry = self.objects.get(object_id)
        mp_id = getattr(getattr(entry, "state", None), "av_mean_object_id", None)
        if mp_id and mp_id != object_id and mp_id in self.objects:
            self.objects.pop(mp_id, None)
        rot_id = getattr(getattr(entry, "state", None), "av_rotamers_object_id", None)
        if rot_id and rot_id != object_id and rot_id in self.objects:
            self.objects.pop(rot_id, None)
        # A `.tomo.pto` volume object owns an open container (a mmap, a
        # residency cache): deleting it closes that view -- which also
        # clears the render slots -- rather than leaking it open.
        from ...render.vol import is_vol_view  # noqa: PLC0415

        held = getattr(getattr(entry, "state", None), "volume", None)
        if is_vol_view(held):
            close = getattr(self, "close_volume", None)
            if callable(close):
                close(held)
        self.objects.pop(object_id, None)
        # Deleting the last member of a group must take the group with it, or
        # the panel keeps an empty row nothing can be dragged out of.
        self._prune_group_state()
        if self._active_object_id == object_id:
            self._active_object_id = None
        if self.objects:
            # Promote the first remaining non-placeholder object to active.
            for oid, entry in self.objects.items():
                if not entry.placeholder:
                    self._active_object_id = oid
                    break
            else:
                self._active_object_id = next(iter(self.objects))
        else:
            # Disable auto-creation when all objects are gone to avoid ghost entries.
            self._auto_create_enabled = False
        # If only placeholders remain, drop them.
        if self.objects and all(entry.placeholder for entry in self.objects.values()):
            self.objects.clear()
            self._active_object_id = None
            self._auto_create_enabled = False
        # A deleted object may have been a stream (a `.tomo.pto` volume, a
        # `.chm.pto` container): its draw is a renderer *slot*, not scene
        # geometry, so removing the entry must re-push the slots or the
        # deleted thing keeps drawing (PRD-126 WP3 found this for volumes;
        # containers had the same latent hole).
        sync = getattr(self, "_sync_streaming_slots", None)
        if callable(sync):
            sync()
        self.update_view()
        return True
    # ------------------------------------------------------------------
    # Groups (PyMOL ``group`` / ``ungroup`` / ``order``)
    # ------------------------------------------------------------------
    def group_names(self) -> list[str]:
        """Every group that currently has at least one member, in panel order.

        Derived from membership rather than kept as a list, so a group cannot
        outlive its last member as a phantom row -- which is what PyMOL's
        ``ExecutiveGroupPurge`` exists to clean up after.
        """
        seen: list[str] = []
        for entry in self.objects.values():
            if entry.group and entry.group not in seen:
                seen.append(entry.group)
        return seen
    def group_members(self, group: str) -> list[str]:
        """Object ids belonging to ``group``, in panel order."""
        name = str(group).strip()
        return [
            oid for oid, entry in self.objects.items()
            if entry.group == name and not entry.placeholder
        ]
    def set_object_group(self, object_id: str, group: str | None) -> bool:
        """Put an object in a group, or take it out with ``None``."""
        entry = self.objects.get(object_id)
        if entry is None:
            return False
        name = str(group).strip() if group else None
        if name and name == entry.name:
            # A group cannot contain itself; PyMOL rejects this too, and the
            # alternative is a row that is its own parent.
            return False
        entry.group = name or None
        if name:
            self._group_open.setdefault(name, True)
        self._prune_group_state()
        # Grouping changes what the panel *draws* -- a header row appears and
        # the members indent under it -- without changing the mapping, which is
        # the case `touch` is documented for. Missing it meant `group ligands,
        # lig nag` left the in-viewport panel showing a flat list until some
        # unrelated command bumped the revision.
        self.objects.touch("group", object_id=str(object_id), detail=name or "")
        return True
    def is_group_open(self, group: str) -> bool:
        """Whether a group's members are shown in the panel."""
        return bool(self._group_open.get(str(group).strip(), True))
    def set_group_open(self, group: str, open_: bool) -> bool:
        """Expand or collapse a group row. False when no such group exists."""
        name = str(group).strip()
        if name not in self.group_names():
            return False
        self._group_open[name] = bool(open_)
        # Same reason as `set_object_group`: collapsing a group removes its
        # members' rows from the panel, which no view learns about unless the
        # revision moves.
        self.objects.touch("group_open", detail=name)
        return True
    def _prune_group_state(self) -> None:
        """Forget the open/closed flag of groups that no longer have members."""
        live = set(self.group_names())
        for name in [n for n in self._group_open if n not in live]:
            self._group_open.pop(name, None)
    def reorder_objects(self, object_ids: list[str]) -> None:
        """Move the named objects into the given relative order.

        Objects not mentioned keep their positions relative to each other, and
        the named ones are placed at the first position any of them occupied --
        which is what PyMOL's ``order`` with the default ``location=current``
        does. Passing ids that do not exist is ignored rather than an error, so
        a script naming an object that failed to load still orders the rest.
        """
        wanted = [oid for oid in object_ids if oid in self.objects]
        if not wanted:
            return
        current = list(self.objects.keys())
        anchor = min(current.index(oid) for oid in wanted)
        rest = [oid for oid in current if oid not in wanted]
        # The anchor counts positions in the original list, so translate it to
        # an index into the remaining ones.
        before = [oid for oid in current[:anchor] if oid not in wanted]
        new_order = before + wanted + rest[len(before):]
        self.objects.reorder(new_order)
    def move_objects_to_edge(self, object_ids: list[str], *, top: bool) -> None:
        """Move the named objects to the top or bottom of the panel."""
        wanted = [oid for oid in object_ids if oid in self.objects]
        if not wanted:
            return
        rest = [oid for oid in self.objects if oid not in wanted]
        new_order = wanted + rest if top else rest + wanted
        self.objects.reorder(new_order)
    def copy_object(self, object_id: str, *, name: str | None = None) -> str | None:
        """Create a deep copy of an existing loaded object."""
        entry = self.objects.get(object_id)
        if entry is None:
            return None
        copied = self.create_object(
            name=name or f"{entry.name}_copy",
            source_path=entry.source_path,
            placeholder=entry.placeholder,
        )
        copied.state = copy_state(entry.state)
        copied.visible = bool(entry.visible)
        # `object_id`, not `id`: the entry has no `id`, so this raised
        # AttributeError, which the `copy` command caught as "no such method" and
        # answered with a fallback that left a second, broken object behind.
        self._active_object_id = copied.object_id
        self.update_view()
        return copied.object_id
    def list_objects(self) -> list[dict]:
        objects: list[dict] = []
        for entry in self.objects.values():
            if entry.placeholder:
                continue
            state = entry.state
            has_geometry = state.coords is not None and state.coords.size > 0 if state.coords is not None else False
            objects.append(
                {
                    "id": entry.object_id,
                    "name": entry.name,
                    "visible": entry.visible,
                    "source_path": entry.source_path,
                    "has_geometry": bool(has_geometry),
                    "group": entry.group,
                    "group_open": (
                        self.is_group_open(entry.group) if entry.group else True
                    ),
                }
            )
        return objects
    # ------------------------------------------------------------------
    # Chain utilities
    # ------------------------------------------------------------------
    def get_chain_ids(self, object_id: str | None = None) -> list[str]:
        """Return sorted chain identifiers for the given object (or active)."""
        with self.activate_object(object_id):
            state = self._get_active_state()
            chains = state.residue_chain_ids
            if chains is None:
                return []
            try:
                arr = np.asarray(chains)
                uniq = np.unique(arr)
                uniq = uniq[uniq != ""]
                return [str(x) for x in uniq]
            except Exception:
                return []
    def create_from_selection(
        self,
        mask: np.ndarray,
        *,
        name: str,
        source_id: str | None = None,
        extract: bool = False,
    ) -> str | None:
        """Make a new object from a selection (PyMOL ``create`` / ``extract``).

        ``extract`` additionally removes the atoms from the source, which is the
        only difference between the two commands in PyMOL.

        The new object is placed **in the same frame as its parent**. Every object
        is otherwise centred on its own centroid for rendering, so a subset would
        be drawn at the scene origin and appear to jump away from the structure it
        came from. The fix is applied to the *render-space* arrays only: the stored
        ``atoms["xyz"]`` keeps its true coordinates, so ``save`` on the new object
        writes where the atoms really are rather than where they are drawn. An
        earlier approach (still visible in ``split_chains``) shifted the stored
        coordinates instead, which looks identical on screen and writes a wrong
        file.

        Parameters
        ----------
        mask : numpy.ndarray
            Boolean per-atom selection into the source object.
        name : str
            Name for the new object.
        source_id : str, optional
            Object to take atoms from; defaults to the active one.
        extract : bool, optional
            Remove the atoms from the source as well.

        Returns
        -------
        str or None
            The new object's id, or ``None`` when the selection was empty or the
            source has no atoms.
        """
        source = source_id or self._active_object_id
        entry = self.objects.get(source) if source else None
        if entry is None:
            return None

        atoms = getattr(entry.state, "atoms", None)
        if atoms is None or getattr(atoms.dtype, "fields", None) is None:
            return None

        keep = np.asarray(mask, dtype=bool)
        if keep.shape[0] != len(atoms) or not keep.any():
            return None

        parent_centre = np.asarray(entry.state.raw_center, dtype=float) \
            if entry.state.raw_center is not None else None

        class _Subset:
            """The minimal shape :meth:`add_structure` needs."""

        subset = _Subset()
        subset.atoms = atoms[keep].copy()
        subset.xyz = np.asarray(subset.atoms["xyz"], dtype=float)
        subset.n_atoms = int(len(subset.atoms))

        new_id = self.add_structure(
            subset, name=name, source_path=entry.source_path
        )
        if new_id is None:
            return None

        if parent_centre is not None:
            self.reframe_to(new_id, parent_centre)

        if extract:
            self._remove_atoms(source, keep)

        # Adding an object makes it active, which would silently re-scope the next
        # command: `create sugars, resn NAG` followed by `extract stem, resn DAL`
        # would look for DAL inside `sugars` and report that nothing matched. The
        # source stays active, as it does in PyMOL, where creating an object does
        # not change what an unqualified selection means.
        if self.objects.get(source) is not None:
            self._active_object_id = source

        self.update_view()
        return new_id
    def reframe_to(self, object_id: str, centre: np.ndarray) -> None:
        """Redraw an object about ``centre`` instead of its own centroid.

        Only the render-space arrays move; the stored coordinates are the truth
        and must not be touched (see :meth:`create_from_selection`).
        """
        with self.activate_object(object_id):
            own = self._raw_center
            if own is None:
                return
            shift = (np.asarray(own, dtype=float) - np.asarray(centre, dtype=float))
            shift = shift * float(self._scale_factor)
            for attr in ("_coords", "_all_atom_coords"):
                arr = getattr(self, attr, None)
                if arr is not None:
                    setattr(self, attr, np.asarray(arr, dtype=float) + shift)
            self._raw_center = np.asarray(centre, dtype=float)
    def _remove_atoms(self, object_id: str, mask: np.ndarray) -> None:
        """Drop the masked atoms from an object (the ``extract`` half).

        Rebuilt through :meth:`add_structure`'s own path rather than by editing
        the arrays in place, because a dozen derived arrays -- the trace, the
        secondary structure, the bond list, every per-atom mask -- would otherwise
        be left describing atoms that are no longer there.
        """
        entry = self.objects.get(object_id)
        if entry is None:
            return
        atoms = getattr(entry.state, "atoms", None)
        if atoms is None:
            return

        keep = ~np.asarray(mask, dtype=bool)
        centre = entry.state.raw_center
        if not keep.any():
            self.remove_object(object_id)
            return

        class _Remaining:
            """The minimal shape :meth:`set_structure` needs."""

        remaining = _Remaining()
        remaining.atoms = atoms[keep].copy()
        remaining.xyz = np.asarray(remaining.atoms["xyz"], dtype=float)
        remaining.n_atoms = int(len(remaining.atoms))

        with self.activate_object(object_id):
            self.set_structure(remaining)
        if centre is not None:
            self.reframe_to(object_id, np.asarray(centre, dtype=float))
    def split_chains(self, *, prefix: str | None = None, object_ids: list[str] | None = None) -> int:
        """Create a new object for each chain in the specified objects.

        Returns the number of new objects created. Original objects are
        hidden (disabled) after splitting, similar to PyMOL.
        """
        target_ids = object_ids or list(self.objects.keys())
        created = 0

        for obj_id in target_ids:
            entry = self.objects.get(obj_id)
            if entry is None:
                continue
            atoms = entry.state.atoms
            if atoms is None or getattr(atoms.dtype, "fields", None) is None:
                continue
            fields = set(atoms.dtype.fields or {})
            if "chain" not in fields:
                continue

            try:
                chains = np.char.strip(atoms["chain"].astype(str))
            except Exception:
                chains = np.array([str(c).strip() for c in atoms["chain"]])

            # Compute the original object's center so each chain sub-object
            # can be positioned relative to the same origin.
            all_xyz = np.asarray(atoms["xyz"], dtype=float)
            orig_center, _ = _compute_center_radius(all_xyz)

            unique_chains = np.unique(chains)
            for chain_id in unique_chains:
                chain_str = str(chain_id)
                mask = chains == chain_id
                if not mask.any():
                    continue
                sub_atoms = atoms[mask].copy()
                # Shift the chain's raw coordinates so its center matches
                # the original object's center. This ensures the chain
                # stays in the same position after splitting.
                sub_xyz = sub_atoms["xyz"]
                chain_center = np.asarray(sub_xyz, dtype=float).mean(axis=0)
                sub_xyz[:] = np.asarray(sub_xyz, dtype=float) + (orig_center - chain_center)
                # Build a simple structure-like container
                class _Struct:
                    pass
                struct = _Struct()
                struct.atoms = sub_atoms

                created += 1
                if prefix:
                    name = f"{prefix}{created:04d}"
                else:
                    base = entry.name or obj_id
                    name = f"{base}_{chain_str or ''}"

                self.add_structure(struct, name=name, source_path=entry.source_path)

            # Hide original object after splitting
            entry.visible = False

        if created > 0:
            self.update_view()
        return created
    def add_structure(
        self,
        structure: object,
        *,
        name: str | None = None,
        source_path: str | None = None,
    ) -> str:
        entry = self.create_object(name=name, source_path=source_path)
        self.set_structure(structure)
        self._apply_deposited_secondary_structure(source_path)
        return entry.object_id
    @contextmanager
    def activate_object(self, object_id: str | None):
        prev = self._active_object_id
        if object_id is not None and object_id in self.objects:
            self._active_object_id = object_id
        self._ensure_active_entry(create_if_missing=False)
        try:
            yield
        finally:
            self._active_object_id = prev
    def objects_revision(self) -> int:
        """How many times the object list has changed.

        The signal every view of the list reads: the object panel, the
        sequence strip, the density controls, the hierarchy. Compare it against
        the last value acted on and re-read only when they differ -- rebuilding
        a panel per frame is what this exists to avoid, and polling the list
        itself means building a comparable copy of it per frame instead.

        Bumped by an addition, a removal, a reorder, a rename, a visibility
        change and a **grouping** change; see
        :mod:`~chimol.core.model.objects`. The panel reads only this, so a
        change that does not bump it appears late or not at all.
        """
        try:
            return int(self.objects.revision)
        except AttributeError:  # pragma: no cover - a viewer built from a dict
            return 0
    def undo_objects(self):
        """Take back the last change to the object *list*, and say what it was.

        Deliberately separate from the coordinate ring in
        :mod:`~chimol.core.services.undo`, which is PyMOL's ``undo`` and walks
        snapshots of an object's *atoms*. "Put that object back" and "put those
        atoms back" are not the same act, and answering both from one stack
        would mean guessing which the user meant.

        Returns
        -------
        Change or None
            ``None`` when there is nothing to undo.
        """
        change = self.objects.undo() if hasattr(self.objects, "undo") else None
        if change is not None:
            self.update_view()
        return change
    def redo_objects(self):
        """Re-apply the last undone change to the object list."""
        change = self.objects.redo() if hasattr(self.objects, "redo") else None
        if change is not None:
            self.update_view()
        return change
    def object_history(self) -> tuple:
        """Every remembered change to the object list, oldest first."""
        try:
            return self.objects.history()
        except AttributeError:  # pragma: no cover - a viewer built from a dict
            return ()
    def object_changes_since(self, revision: int) -> tuple:
        """What happened to the object list after *revision*.

        The richer half of :meth:`objects_revision`, for a consumer that would
        rather update two rows than rebuild forty -- and the seam anything
        wanting a *history* of the scene hangs off: an undo stack, a provenance
        record, a log in the debug overlay. Every mutation of the list passes
        through one place, so there is one place recording them.

        A consumer that has fallen further behind than the ring remembers can
        tell: compare its own revision against
        :meth:`~chimol.core.model.objects.ObjectRegistry.forgot_before`,
        and rebuild rather than replaying a history with holes in it.
        """
        try:
            return self.objects.changes_since(int(revision))
        except AttributeError:  # pragma: no cover - a viewer built from a dict
            return ()
    def field_revision(self, name: str, object_id: str | None = None) -> int:
        """How many times a state field has been assigned, for *object_id*.

        A cheap change signal. Watchers that would otherwise re-derive a value
        every frame just to notice it moved can compare this integer instead --
        see :func:`~.gui_state.refresh_gui_state`, which used to rebuild a
        234,184-row colour array on every frame for exactly that reason.

        Parameters
        ----------
        name : str
            The state field, e.g. ``"colors_per_ca"``.
        object_id : str, optional
            Which object; the active one by default.

        Returns
        -------
        int
            Monotonic per object and per field. ``0`` when the object or the
            field is unknown -- which reads as "never assigned" and therefore
            errs towards the watcher doing its work.
        """
        entry = None
        if object_id is None:
            entry = getattr(self, "_active_entry", None)
            state = getattr(entry, "state", None)
            if state is None:
                try:
                    state = self._get_active_state()
                except Exception:  # noqa: BLE001 - an empty viewer has no state
                    return 0
        else:
            entry = self.objects.get(object_id)
            state = getattr(entry, "state", None)
        if state is None:
            return 0
        return int(state.__dict__.get("_field_revisions", {}).get(name, 0))
    def set_instances(self, object_id: str | None, instances) -> bool:
        """Draw an object's meshes once per transform of *instances* (``None`` = once).

        *instances* is an :class:`~chimol.core.model.instances.InstanceSet` (or
        anything with a ``block()`` returning an ``InstanceBlock``). Returns
        ``False`` for an unknown object.
        """
        oid = object_id or self._active_object_id
        entry = self.objects.get(oid) if oid else None
        if entry is None:
            return False
        entry.state.instances = instances
        self.objects.touch("touch", oid, "instances",
                           label=f"instances {getattr(instances, 'count', 0) if instances is not None else 0}")
        # Instancing can turn one asymmetric prototype into an assembly many
        # times wider than it. Rebuild and fit the assembly bounds; retaining
        # the prototype's camera is why the eight-spoke NPC initially showed
        # one cropped spoke despite all copies being present.
        self.update_view(fit_camera=True)
        return True
    def add_coordinates(
        self,
        coords: np.ndarray,
        *,
        name: str | None = None,
        source_path: str | None = None,
        trace_coords: np.ndarray | None = None,
        res_ids: np.ndarray | None = None,
        res_names: np.ndarray | None = None,
        chain_ids: np.ndarray | None = None,
        atoms: np.ndarray | None = None,
        atom_radii: np.ndarray | None = None,
        hierarchy: object | None = None,
    ) -> str:
        entry = self.create_object(name=name, source_path=source_path)
        self.set_coordinates(
            coords,
            trace_coords=trace_coords,
            res_ids=res_ids,
            res_names=res_names,
            chain_ids=chain_ids,
            atoms=atoms,
            atom_radii=atom_radii,
            hierarchy=hierarchy,
        )
        self._apply_deposited_secondary_structure(source_path)
        return entry.object_id
    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_structure(self, structure: object, *, fit_camera: bool = True) -> None:
        """Set structure from a ChiSurf ``Structure``-like object.

        The object is expected to provide either:
        - ``atoms``: NumPy structured array with fields ``'xyz'`` and
          ``'atom_name'`` (as in :mod:`chisurf.core.structure`), or
        - ``xyz``: array-like of shape ``(N, 3)``.

        Parameters
        ----------
        structure : object
            The structure to show.
        fit_camera : bool, optional
            Frame the result -- PyMOL's ``auto_zoom``, which applies to a
            *newly created* object. This is also the one path that re-derives
            everything after an edit (see
            ``EditingMixin._rebuild_after_coordinate_change``), and re-deriving
            is not loading: ``h_add`` on a residue you have zoomed into must
            not throw the framing away.
        """
        self._atoms = None
        self._all_atom_coords = None
        self._all_atom_res_ids = None
        self._all_atom_radii = None
        self._atom_features = {}
        self._atom_feature_meta = {}
        self._show_atom_gaussians = False
        self._bond_pairs = None
        self._bond_pairs = None
        self._secondary_structure = None

        # Case 1: explicit atoms array with xyz/atom_name fields (preferred)
        atoms = getattr(structure, "atoms", None)
        if isinstance(atoms, np.ndarray) and {"xyz", "atom_name"}.issubset(
            set(atoms.dtype.fields or {})
        ):
            self._atoms = atoms
            fields_atoms = set(atoms.dtype.fields or {})

            coords_all_raw: np.ndarray | None
            try:
                coords_all_raw = np.asarray(atoms["xyz"], dtype=float)
            except Exception:
                coords_all_raw = None
            self._all_atom_coords = None if coords_all_raw is None else coords_all_raw.copy()
            if "res_id" in fields_atoms:
                try:
                    self._all_atom_res_ids = np.asarray(atoms["res_id"])
                except Exception:
                    self._all_atom_res_ids = None
            else:
                self._all_atom_res_ids = None
            if "radius" in fields_atoms:
                try:
                    self._all_atom_radii = np.asarray(atoms["radius"], dtype=float)
                except Exception:
                    self._all_atom_radii = None
            else:
                self._all_atom_radii = None

            # Pre-compute simple covalent bonds for sticks representation
            # using a distance cutoff in *raw* (unscaled) coordinates so the
            # list is independent of the global scaling we apply for viewing.
            self._bond_pairs = self._apply_bond_edits(
                self._infer_bonds(coords_all_raw, atoms)
            )

            coords, res_ids, res_names, chain_ids = _extract_ca_trace(atoms)
            if coords is None:
                coords = np.asarray(atoms["xyz"], dtype=float)
                res_ids = None
                res_names = None
                chain_ids = None

            self._residue_ids = res_ids
            self._atom_res_index = None
            self._residue_names = res_names
            self._residue_oneletter = _three_to_one_array(res_names)
            self._residue_chain_ids = chain_ids

            coords_arr = np.asarray(coords, dtype=float)

            # Determine a common center/radius from all atoms if available,
            # otherwise from the CA trace, then center and scale geometry.
            if self._all_atom_coords is not None:
                center, radius = _compute_center_radius(self._all_atom_coords)
                center, radius = self._adopt_scene_frame(
                    self._all_atom_coords, center, radius
                )
            else:
                center, radius = _compute_center_radius(coords_arr)
                center, radius = self._adopt_scene_frame(coords_arr, center, radius)

            scale = float(self._scale_factor)
            coords_arr = (coords_arr - center) * scale
            self._coords = coords_arr

            if self._all_atom_coords is not None:
                self._all_atom_coords = (self._all_atom_coords - center) * scale
            if self._all_atom_radii is not None:
                try:
                    self._all_atom_radii = (
                        np.asarray(self._all_atom_radii, dtype=float) * scale
                    )
                except Exception:
                    self._all_atom_radii = None

            self._center = np.zeros(3, dtype=float)
            self._raw_center = np.asarray(center, dtype=float)
            self._radius = float(radius * scale)
            if getattr(self, "_ca_indices", None) is None:
                try:
                    _atom_names = np.asarray(atoms["atom_name"], dtype=str)
                    self._ca_indices = np.where(
                        np.char.strip(_atom_names) == "CA"
                    )[0]
                except Exception:
                    self._ca_indices = None
            self._backbone_map = None  # topology replaced; the map must be rebuilt
            self._trace_ups = _build_trace_ups(atoms, self._residue_ids, self._coords, chain_ids)

            try:
                n_res = int(self._coords.shape[0])
            except Exception:
                n_res = 0
            if atoms is not None and n_res > 0:
                try:
                    ss_codes = (
                        None if _is_bead_model(atoms)
                        else assign_ss_c3_from_atoms(atoms, n_res, verbose=False)
                    )
                except Exception:
                    ss_codes = None
                if ss_codes:
                    try:
                        self._secondary_structure = np.asarray(ss_codes, dtype="U1")
                    except Exception:
                        self._secondary_structure = None

            n_res = self._coords.shape[0]
            n_atoms = self._all_atom_coords.shape[0] if self._all_atom_coords is not None else 0

            # As in set_coordinates: keep per-atom state that still fits, and
            # only fall back to the defaults when it does not. `remove` trims
            # these arrays itself and then rebuilds, so re-deriving here undid
            # the trim and re-applied the hetero-ball default -- which is how
            # deleting the waters put a sphere on the zinc.
            keep_reps = (
                self._ball_mask is not None
                and len(self._ball_mask) == n_atoms
                and self._sticks_mask is not None
                and len(self._sticks_mask) == n_atoms
            )
            if self._cartoon_mask is None or len(self._cartoon_mask) != n_res:
                self._cartoon_mask = np.ones(n_res, dtype=bool)
            if not keep_reps:
                self._ball_mask = self._hetero_atom_mask(atoms, n_atoms)
                self._sticks_mask = np.zeros(n_atoms, dtype=bool)
            if not keep_reps and self._ball_mask.any():
                # Waters and ligands are not part of any cartoon, so leaving them
                # off means a deposited entry silently loses content the file
                # carries. PyMOL shows them too (as nonbonded dots) until hidden.
                self._show_atoms = True

            self.update_view(fit_camera=fit_camera)
            return

        # Case 2: fallback to ``structure.xyz`` attribute
        xyz_attr = getattr(structure, "xyz", None)
        if xyz_attr is not None:
            self.set_coordinates(
                np.asarray(xyz_attr, dtype=float), fit_camera=fit_camera
            )
            return

        raise TypeError(
            "Unsupported structure type for Chimol: " f"{type(structure)!r}"
        )
    def _assign_raw_secondary_structure(self) -> None:
        """Helices and strands of the resolved atoms, for an object of raw coordinates."""
        if self._atoms is None or self._coords is None or self._atoms.shape[0] > _SS_ATOM_LIMIT:
            return
        beads = _bead_mask(self._atoms)
        has_beads = beads is not None and bool(beads.any())
        all_beads = beads is not None and bool(beads.all())
        try:
            n_res = int(self._coords.shape[0])
            if all_beads:
                # Nothing to find: no bead has a backbone.
                ss_codes = None
            elif has_beads:
                # Search the resolved atoms only, then scatter the answer
                # back over the full residue list. Running it over the
                # beads as well is the 4-seconds-a-spoke cost, spent on
                # rows that cannot contribute a hydrogen bond.
                atomic = np.nonzero(~beads)[0]
                res_beads = self._residue_bead_mask(self._residue_names)
                # Only when the residue-level mask really describes this
                # trace: without one there is no way to say which code
                # belongs to which residue, and a mis-scattered assignment
                # is worse than none.
                if res_beads is not None and res_beads.shape[0] == n_res:
                    n_atomic_res = int((~res_beads).sum())
                    codes = assign_ss_c3_from_atoms(
                        self._atoms[atomic], n_atomic_res, verbose=False
                    )
                    if codes:
                        full = np.full(n_res, "C", dtype="U1")
                        full[~res_beads] = np.asarray(codes, dtype="U1")[
                            :n_atomic_res
                        ]
                        ss_codes = full.tolist()
                    else:
                        ss_codes = None
                else:
                    ss_codes = None
            else:
                ss_codes = assign_ss_c3_from_atoms(
                    self._atoms, n_res, verbose=False
                )
        except Exception:
            logger.warning("Secondary-structure assignment failed for raw "
                           "coordinates", exc_info=True)
            ss_codes = None
        if ss_codes:
            try:
                self._secondary_structure = np.asarray(ss_codes, dtype="U1")
            except Exception:
                self._secondary_structure = None

    def set_coordinates(
        self,
        xyz: np.ndarray,
        *,
        trace_coords: np.ndarray | None = None,
        res_ids: np.ndarray | None = None,
        res_names: np.ndarray | None = None,
        chain_ids: np.ndarray | None = None,
        atoms: np.ndarray | None = None,
        atom_radii: np.ndarray | None = None,
        bonds: np.ndarray | None = None,
        hierarchy: object | None = None,
        resolutions: np.ndarray | None = None,
        resolution_default_mask: np.ndarray | None = None,
        bead_occlusion: object | None = None,
        assign_secondary_structure: bool = True,
        fit_camera: bool = True,
    ) -> None:
        """Set raw coordinates for visualization.

        Parameters
        ----------
        xyz:
            Array of shape ``(N, 3)`` with Cartesian coordinates.
        trace_coords:
            Optional CA trace of shape ``(M, 3)``. When given it drives the
            cartoon/trace geometry instead of ``xyz``, mirroring what
            :meth:`set_structure` does.
        res_ids, res_names, chain_ids:
            Optional per-CA residue metadata of length ``M``. Supplying these
            is what lets the trace break at chain and residue gaps; without
            them the viewer draws one polyline through every point in ``xyz``.
        atoms:
            Optional structured per-atom array aligned with ``xyz``, carrying at
            least ``atom_name``, ``xyz``, ``res_id`` and ``chain``. This is what
            separates a *cartoon* from a bare spring: secondary structure is
            assigned from N/CA/C/O, and the ribbon takes its up-vector from the
            backbone carbonyl. Without it the viewer can only tube the CA trace.
        atom_radii:
            Optional per-atom radii in the same (unscaled) units as ``xyz``.
            An integrative model's beads differ in size by an order of
            magnitude and the sizes *are* the shape of the thing, so a single
            default radius does not describe it. Scaled here with the
            coordinates so every downstream renderer stays in one frame.
        bonds:
            Optional ``(K, 2)`` connectivity the *file states*. When given it is
            used verbatim: it outranks both the distance-cutoff inference and
            the rule that a bead model has no bonds, because a reader that knows
            the topology is a better source than either.
        hierarchy:
            The tree the file describes -- molecules, and the copies of them
            this model places -- as a
            :class:`~chimol.core.model.hierarchy.HierarchyNode`.
            An integrative mmCIF carries one, in the same shape the RMF reader
            builds, and it feeds the same panel.
        resolutions:
            Optional per-row resolution of the representation each row belongs
            to, for a file that offers more than one. ``None`` means there is
            nothing to choose between.
        resolution_default_mask:
            Optional per-row mask of the representation to show on opening --
            the one that lives in the file's own tree. Rows outside it are
            present but not drawn until asked for, so a file opens looking as it
            always did.
        assign_secondary_structure:
            Search for helices and strands. ``False`` for a caller that has the
            assignment of the file itself.
        """
        arr = np.asarray(xyz, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("xyz must have shape (N, 3)")

        self._atoms = atoms if isinstance(atoms, np.ndarray) else None
        # The same field the RMF reader fills: one hierarchy per object, however
        # it was read, so the panel does not have to know which reader ran.
        self._rmf_hierarchy = hierarchy
        self._set_representations(arr.shape[0], resolutions, resolution_default_mask)
        # Which residue each atom belongs to. `set_structure` fills this from
        # the same field and this method only cleared it, so **every object
        # loaded through a payload** -- which is every reader except the PDB
        # structure path: RMF, mmCIF, bead models -- had no atom-to-residue map
        # at all. Clicking one picked the atom and then found no residue to
        # select, which looks exactly like picking being broken.
        self._all_atom_res_ids = None
        if isinstance(atoms, np.ndarray) and "res_id" in set(atoms.dtype.fields or {}):
            try:
                self._all_atom_res_ids = np.asarray(atoms["res_id"])
            except Exception:
                self._all_atom_res_ids = None
        elif res_ids is not None:
            # No atom table, so the coordinates *are* the residues -- one row
            # each, which is what a coarse bead model gives.
            candidate = np.asarray(res_ids)
            if candidate.shape[0] == arr.shape[0]:
                self._all_atom_res_ids = candidate
        self._atom_features = {}
        if bead_occlusion is not None:
            self._atom_features["bead_occlusion"] = bead_occlusion
        self._atom_feature_meta = {}
        self._show_atom_gaussians = False

        # Bonds for the sticks representation are computed from *raw* (unscaled)
        # coordinates so the distance cutoff is independent of the view scaling,
        # exactly as in :meth:`set_structure`. Without this a raw-coordinate
        # object (the PDB fallback) has no bonds and sticks never render.
        raw_all = arr.copy()

        center, radius = _compute_center_radius(arr)
        center, radius = self._adopt_scene_frame(arr, center, radius)
        scale = float(self._scale_factor)
        arr = (arr - center) * scale

        self._all_atom_coords = arr

        # A raw-coordinate object has no per-atom radii, but the surface and
        # metaball density renderers derive their Gaussian sigmas from
        # ``_all_atom_radii`` in the *scaled* coordinate frame. Leaving it None
        # makes them fall back to a constant sigma sized for *unscaled* Angstrom,
        # which is ~``scale``x too small once the coordinates are scaled -- the
        # density barely overlaps between atoms and the surface breaks up. Seed a
        # uniform atomic radius scaled the same way ``set_structure`` scales the
        # real ``radius`` field so every density path stays in the right units.
        self._all_atom_radii = np.full(
            arr.shape[0], _DEFAULT_ATOM_RADIUS_A * scale, dtype=float
        )
        if atom_radii is not None:
            radii_arr = np.asarray(atom_radii, dtype=float).ravel()
            if radii_arr.shape[0] == arr.shape[0]:
                good = np.isfinite(radii_arr) & (radii_arr > 0.0)
                self._all_atom_radii[good] = radii_arr[good] * scale
            else:
                logger.warning(
                    "atom_radii has %d entries for %d coordinates; ignoring them.",
                    radii_arr.shape[0],
                    arr.shape[0],
                )

        # Named apart from the imported `bead_mask` helper: a local of the same
        # name shadows it for the whole function body, which is a trap for the
        # next edit rather than a bug today.
        beads = _bead_mask(self._atoms)
        has_beads = beads is not None and bool(beads.any())
        all_beads = beads is not None and bool(beads.all())

        # Replay any manual bond/unbond over the fresh inference: a hand-made
        # bond stored only in bond_pairs vanishes the moment coordinates change.
        #
        # A bead has no bonds to infer. It stands for a *range* of residues, so
        # no interatomic distance cutoff means anything on it, and the search is
        # not free: it is 0.7 s of the 4.3 s one nuclear-pore spoke takes to
        # open, for pairs that would be wrong if it found any. A model that
        # mixes beads with resolved atoms is bonded over the atoms alone, with
        # the pair indices mapped back to the full array.
        #
        # Bonds the *file states* are not inferred and not guessed away: a
        # reader that knows the connectivity outranks both the distance cutoff
        # and the rule that a bead model has none. An RMF names its bonds, and
        # they are often the restraint topology someone opened the file to see.
        if bonds is not None:
            stated = np.asarray(bonds, dtype=int).reshape(-1, 2)
            self._bond_pairs = self._apply_bond_edits(stated)
        elif all_beads:
            self._bond_pairs = self._apply_bond_edits(np.zeros((0, 2), dtype=int))
        elif has_beads:
            atomic = np.nonzero(~beads)[0]
            pairs = self._infer_bonds(raw_all[atomic], self._atoms[atomic])
            pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
            self._bond_pairs = self._apply_bond_edits(
                atomic[pairs] if pairs.size else pairs
            )
        else:
            self._bond_pairs = self._apply_bond_edits(
                self._infer_bonds(raw_all, self._atoms)
            )

        trace_arr = None
        if trace_coords is not None:
            trace_arr = np.asarray(trace_coords, dtype=float)
            if trace_arr.ndim != 2 or trace_arr.shape[1] != 3 or trace_arr.shape[0] < 2:
                trace_arr = None

        if trace_arr is not None:
            self._coords = (trace_arr - center) * scale
            self._residue_ids = res_ids
            self._atom_res_index = None
            self._residue_names = res_names
            self._residue_oneletter = _three_to_one_array(res_names)
            self._residue_chain_ids = chain_ids
        else:
            self._coords = arr
            self._residue_ids = None
            self._residue_names = None
            self._residue_oneletter = None
            self._residue_chain_ids = None

        self._center = np.zeros(3, dtype=float)
        self._raw_center = np.asarray(center, dtype=float)
        self._radius = float(radius * scale)

        # With a real atom array the fallback is not a second-class citizen: it
        # can orient the ribbon and assign secondary structure exactly as
        # set_structure does, so a missing core reader costs metadata rather
        # than the picture.
        self._secondary_structure = None
        self._trace_ups = None
        self._backbone_map = None  # topology replaced; the map must be rebuilt
        # The gigastructure guard: an all-atom file with millions of rows and
        # no residue trace has no secondary structure to find, and the
        # hydrogen-bond search that looks for one is what stalled (and then
        # OOM-killed) the 3.45M-atom postsynapse on open. The cap sits above
        # the 234k-bead nuclear pore, whose bead path never reaches here.
        _giant = arr.shape[0] > _SS_ATOM_LIMIT
        if _giant:
            logger.info(
                "skipping trace/secondary-structure assignment on %d atoms "
                "(gigastructure guard)",
                arr.shape[0],
            )
        if not _giant and self._atoms is not None and self._coords is not None:
            self._trace_ups = _build_trace_ups(
                self._atoms, self._residue_ids, self._coords, self._residue_chain_ids
            )
            if assign_secondary_structure:
                self._assign_raw_secondary_structure()

        # A bead is drawn as a bead, and an atom is not. The rule lives here,
        # in the viewer, rather than in each reader -- or the readers of the same
        # kind of model disagree about how to draw it: an
        # integrative mmCIF came out as a cartoon splined through beads that
        # have no backbone -- meaningless as a depiction, and the reason the
        # eight-spoke nuclear pore took seven minutes to open.
        #
        # The two depictions coexist in one object, because an integrative entry
        # routinely holds both: the beads take the ball mask, the resolved
        # residues keep their cartoon. The masks are set *before* the first
        # `update_view` so no cartoon is ever built through a bead, and they
        # survive the `_fits` defaults below because they fit.
        if has_beads:
            # `self._residue_names`, not the argument: with no usable trace the
            # viewer clears them, and the mask has to describe the trace the
            # cartoon is actually built from.
            res_beads = self._residue_bead_mask(self._residue_names)
            n_res_total = (
                len(self._residue_ids) if self._residue_ids is not None else 0
            )
            # Beads, plus whatever the atomic part would have shown as balls on
            # its own -- a hybrid entry's waters and ligands are not forfeited
            # because the entry also contains beads.
            self._ball_mask = beads.copy()
            if not all_beads:
                hetero = self._hetero_atom_mask(self._atoms, arr.shape[0])
                if hetero is not None and len(hetero) == arr.shape[0]:
                    self._ball_mask |= np.asarray(hetero, dtype=bool)
            self._sticks_mask = np.zeros(arr.shape[0], dtype=bool)
            if res_beads is not None and res_beads.shape[0] == n_res_total:
                self._cartoon_mask = ~res_beads
                atomic_residues = bool((~res_beads).any())
            else:
                self._cartoon_mask = np.zeros(n_res_total, dtype=bool)
                atomic_residues = False
            self._show_atoms = True
            self._show_cartoon = atomic_residues
            self._show_trace = False
            self._show_lines = False
            self._show_nonbonded = False
        elif trace_arr is None:
            # No recognisable backbone AND no beads: a bare point cloud (a
            # gigastructure's all-atom prototype, a tomogram pick). Splining
            # the cartoon through every atom is meaningless as a depiction and
            # -- at millions of rows -- the transport loop that builds it is
            # what stalled the postsynapse for minutes before the OOM kill.
            # Balls are the only honest depiction; the user can still ask for
            # anything else explicitly. Every row is a ball: with no trace
            # there is no polymer/hetero distinction to draw on, and the
            # hetero-only default mask would draw nothing at all.
            self._ball_mask = np.ones(arr.shape[0], dtype=bool)
            self._sticks_mask = np.zeros(arr.shape[0], dtype=bool)
            self._show_atoms = True
            self._show_cartoon = False
            self._show_trace = False

        self.update_view(fit_camera=fit_camera)

        # No sequence information when only raw coordinates are provided
        if self._residue_ids is None and self._residue_names is None:
            self._colors_per_ca = None
        self._colors_per_residue_override = None
        # Per-atom state is *kept* when it still fits the atoms, and only
        # re-derived when it does not.
        #
        # Clobbering it unconditionally meant every coordinate change threw away
        # what the user had set: `remove solvent` turned `show spheres, solvent`
        # into a sphere on the zinc -- an atom nobody had selected -- because the
        # hetero-ball default was re-applied over the top, and a `spectrum`
        # colouring vanished the next time anything moved. The default belongs on
        # a *fresh* structure, not on every rebuild of one.
        n_atoms = arr.shape[0]

        def _fits(value) -> bool:
            return value is not None and len(np.asarray(value)) == n_atoms

        if not _fits(self._colors_per_atom_override):
            self._colors_per_atom_override = None
        if not _fits(self._absent_mask):
            self._absent_mask = None
        # The per-frame series are indexed by *row*, so a structure whose atom
        # count changed under them describes a different model and they go.
        for _series in ("_frame_radii", "_frame_colors"):
            value = getattr(self, _series)
            if value is not None and np.asarray(value).shape[1] != n_atoms:
                setattr(self, _series, None)
        n_residues = len(self._residue_ids) if self._residue_ids is not None else 0
        if self._cartoon_mask is None or len(self._cartoon_mask) != n_residues:
            self._cartoon_mask = None

        if not _fits(self._ball_mask):
            self._ball_mask = self._hetero_atom_mask(self._atoms, n_atoms)
            if self._ball_mask.any():
                self._show_atoms = True
        if not _fits(self._sticks_mask):
            self._sticks_mask = np.zeros(n_atoms, dtype=bool)
    def active_state(self):
        """The active object's state (``ObjectState``), or ``None`` on an empty viewer."""
        try:
            return self._get_active_state()
        except RuntimeError:
            return None
