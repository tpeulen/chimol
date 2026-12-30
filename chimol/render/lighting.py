"""The light rig, resolved once for every backend.

Why this is its own module
--------------------------
The WebGPU backend shipped with its own dictionary of "the OpenGL backend's
defaults", written from reading the shader rather than from reading the config.
It was wrong in the way a transcribed constant always eventually is, and the
symptom was not "the lighting differs" -- it was *"the WGSL cartoon is markedly
darker than the baseline, but only against a white background"*. The rig had a
key light 25 degrees off-axis where the configured one points straight down the
camera, and a fill light at 0.45 where the configuration asks for none. Off-axis
key plus fill gives a strongly modelled ribbon with dark flanks; head-on key
gives a flat, evenly lit one. Against black both read as "dark" and the pair
looked fine; against white the difference is the whole image.

So the numbers live here, once, and both backends resolve them from the same
display config. A backend that wants a different look overrides the rig
explicitly -- which is a decision in the caller rather than a divergence nobody
can see.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

__all__ = ["LightRig", "resolve_light_rig"]

#: ChimeraX's parameter names, as ``set_lighting`` and the presets use them,
#: mapped onto this rig's fields. Kept beside the rig so a preset stays a plain
#: dict and no call site needs a translation table.
CHIMERAX_NAMES: dict[str, str] = {
    "key_light_intensity": "key",
    "fill_light_intensity": "fill",
    "ambient_light_intensity": "ambient",
    "specular_strength": "specular",
    "shininess": "shininess",
    "rim_strength": "rim_strength",
    "rim_power": "rim_power",
}


@dataclass
class LightRig:
    """A two-light rig plus the surface terms every backend's shader reads.

    Attributes
    ----------
    light_dir, fill_dir : tuple of float
        Key and fill directions, in view space.
    key, fill, ambient, specular : float
        Intensities. ``ambient`` is a *mixing* weight, not an additive term: the
        diffuse contribution is scaled by ``1 - ambient``, so the total stays in
        range and a value above 1 would make a lit face darker than an unlit one.
    shininess : float
        Specular exponent, also the floor of the environment sun's exponent.
    rim_strength, rim_power : float
        The edge glow.
    """

    light_dir: tuple[float, float, float] = (-0.577, 0.577, 0.577)
    fill_dir: tuple[float, float, float] = (0.204, 0.204, 0.958)
    key: float = 1.0
    #: ChimeraX's fill: half the key, mostly head-on (direction (-0.2, -0.2,
    #: -0.959) is the direction the light *travels*; toward the light is the
    #: negation). It catches what the off-axis key leaves unlit without
    #: flattening it.
    fill: float = 0.5
    #: ChimeraX's `ambient_light_intensity` is 0.4 against a diffuse
    #: reflectivity of 0.8, so ambient carries 0.32 and diffuse up to 0.8 --
    #: a 0.4 ratio. Here ambient is a *mixing* weight (`ambient * 0.7` against
    #: `1 - ambient * 0.7`), and 0.41 lands on the same ratio: 0.287 vs 0.713.
    #: 0.62 was why every cylinder shaded toward its own average: the modeled
    #: part of the light was a third of the picture and the flat part two
    #: thirds of it.
    ambient: float = 0.41
    #: ChimeraX's `Material.specular_reflectivity` (0.3) times its key
    #: intensity (1.0), read off the app bundle. The highlight is what makes a
    #: stick read as a *rod* -- a bright thread along the lit flank -- rather
    #: than as a coloured stripe.
    specular: float = 0.3
    #: ChimeraX's `Material.specular_exponent`.
    shininess: float = 30.0
    #: ChimeraX has no rim light. An edge glow is a *look* -- a soft, CAD-like
    #: one -- and it was fighting the key light for exactly the pixels that
    #: say "solid cylinder here": the silhouette. Zero keeps the parameter for
    #: the presets that want the look.
    rim_strength: float = 0.0
    rim_power: float = 2.4
    #: PRD-128 WP7: the lights' colours, linear RGB in 0..1 (white: the old rig).
    key_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    fill_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ambient_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    #: Whether the lights turn with the camera (the default, and the old rig)
    #: or stay fixed in the scene; then ``light_dir``/``fill_dir`` are in
    #: scene space and the renderer turns them into view space every frame.
    move_with_camera: bool = True
    #: The material's diffuse and ambient reflectivity relative to ChimeraX's
    #: default 0.8 (``material reflectivity=0.8`` is 1.0 here).
    diffuse: float = 1.0
    ambient_reflectivity: float = 1.0

    def replace(self, **values) -> "LightRig":
        """Return a copy with ``values`` applied, under this class's own names."""
        unknown = set(values) - set(self.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown lighting parameter(s): {', '.join(sorted(unknown))}"
            )
        return LightRig(**{**self.__dict__, **values})


#: ChimeraX's material defaults, the reference the ``material`` command's
#: reflectivities are relative to.
CHIMERAX_REFLECTIVITY = 0.8

#: ``material`` presets, in ChimeraX's parameter names. ``default`` is
#: ChimeraX's own material, which is what the rig already draws; ``shiny`` and
#: ``dull`` raise and remove the highlight; ``classic`` is chimol's
#: pre-PRD-128 look (a tighter, brighter highlight).
MATERIAL_PRESETS: dict[str, dict[str, float]] = {
    "default": {"reflectivity": 0.8, "specular_reflectivity": 0.3, "exponent": 30.0,
                "ambient_reflectivity": 0.8},
    "shiny": {"reflectivity": 0.8, "specular_reflectivity": 1.0, "exponent": 50.0,
              "ambient_reflectivity": 0.8},
    "dull": {"reflectivity": 0.8, "specular_reflectivity": 0.0, "exponent": 30.0,
             "ambient_reflectivity": 0.8},
    "classic": {"reflectivity": 0.8, "specular_reflectivity": 0.5, "exponent": 60.0,
                "ambient_reflectivity": 0.8},
}


def material_rig_values(material: Optional[dict]) -> dict:
    """A ``material`` dict (ChimeraX's names) as :class:`LightRig` field values."""
    out: dict = {}
    if not material:
        return out
    if material.get("specular_reflectivity") is not None:
        out["specular"] = float(material["specular_reflectivity"])
    if material.get("exponent") is not None:
        out["shininess"] = float(material["exponent"])
    if material.get("reflectivity") is not None:
        out["diffuse"] = float(material["reflectivity"]) / CHIMERAX_REFLECTIVITY
    if material.get("ambient_reflectivity") is not None:
        out["ambient_reflectivity"] = (float(material["ambient_reflectivity"])
                                       / CHIMERAX_REFLECTIVITY)
    return out


def _colour(value, fallback=(1.0, 1.0, 1.0)) -> tuple[float, float, float]:
    try:
        r, g, b = (float(v) for v in list(value)[:3])
    except (TypeError, ValueError):
        return tuple(float(v) for v in fallback)  # type: ignore[return-value]
    return (min(max(r, 0.0), 4.0), min(max(g, 0.0), 4.0), min(max(b, 0.0), 4.0))


def _direction(value, fallback: Sequence[float]) -> tuple[float, float, float]:
    """Read a three-vector from config, falling back when it is absent or short."""
    try:
        x, y, z = (float(v) for v in list(value)[:3])
    except (TypeError, ValueError):
        return tuple(float(v) for v in fallback)  # type: ignore[return-value]
    return (x, y, z)


def resolve_light_rig(config: Optional[dict] = None) -> LightRig:
    """Build the rig from the ``lighting`` display-config section.

    Parameters
    ----------
    config : dict, optional
        The ``lighting`` section. ``None`` reads the live display config, which
        is what a renderer wants; passing a dict is how a test pins the rig.

    Returns
    -------
    LightRig
    """
    material = None
    if config is None:
        from ..core.settings.config import _DISPLAY_CONFIG

        config = _DISPLAY_CONFIG.get("lighting") or {}
        material = _DISPLAY_CONFIG.get("material") or {}

    base = LightRig()
    rig = LightRig(
        light_dir=_direction(config.get("light_direction"), base.light_dir),
        fill_dir=_direction(config.get("fill_light_direction"), base.fill_dir),
        key=float(config.get("key_light_intensity", base.key)),
        fill=float(config.get("fill_light_intensity", base.fill)),
        # `ambient_strength` in the config file, `ambient_light_intensity` in
        # ChimeraX's vocabulary. Both are accepted rather than one being
        # renamed: the file name is what users' saved configs contain.
        ambient=float(
            config.get(
                "ambient_strength",
                config.get("ambient_light_intensity", base.ambient),
            )
        ),
        specular=float(config.get("specular_strength", base.specular)),
        shininess=float(config.get("shininess", base.shininess)),
        rim_strength=float(config.get("rim_strength", base.rim_strength)),
        rim_power=float(config.get("rim_power", base.rim_power)),
        key_color=_colour(config.get("key_color"), base.key_color),
        fill_color=_colour(config.get("fill_color"), base.fill_color),
        ambient_color=_colour(config.get("ambient_color"), base.ambient_color),
        move_with_camera=bool(config.get("move_with_camera", True)),
    )
    # The global `material` sets the surface terms.
    values = material_rig_values(material)
    return rig.replace(**values) if values else rig
