"""``render_mode``: the scalability presets of PRD-128 (performance / balanced / quality).

A preset is nothing but a table of individually overridable settings: each
effect has its own setting whose value ``auto`` means "what the preset says",
and any other value overrides the preset for that effect alone. The renderer
asks :func:`effective` for each effect it is about to pay for; an effect the
table switches off costs nothing (no target, no pass, no allocation).

The rows follow the PRD's table. Rows whose effect does not exist yet are
listed so the table reads whole, and are inert until their WP lands.
"""
from __future__ import annotations

from typing import Any, Optional

#: The default preset.
DEFAULT_MODE = "performance"

PRESETS: dict[str, dict[str, Any]] = {
    "performance": {
        # WP6: temporal AA/upscaling; dynamic resolution floor while moving.
        "antialias": "taa",
        "accumulate_samples": 16,
        "motion_scale_floor": 0.5,
        # PRD-129 G4: contrast-adaptive sharpening of a moving or upscaled
        # TAA frame (0 = no pass).
        "sharpen": 0.5,
        # WP4: GPU culling is on in every preset.
        "gpu_cull": True,
        # WP5 (owner ruling): baked shadows and AO.
        "shadows": "baked",
        "ao": "baked",
        # WP5: the multishadow bake (directions); 0 = the cheaper estimate.
        "multishadow": 0,
        # The ray tracer in the viewport, progressive while idle.
        "ray_viewport": False,
    },
    "balanced": {
        "antialias": "taa",
        "accumulate_samples": 16,
        "motion_scale_floor": 0.67,
        "sharpen": 0.3,
        "gpu_cull": True,
        "shadows": "map",
        "ao": "baked+gtao_low",
        "multishadow": 0,
        # The ray tracer in the viewport, progressive while idle.
        "ray_viewport": False,
    },
    "quality": {
        "antialias": "taa",
        "accumulate_samples": 32,
        "motion_scale_floor": 1.0,
        "sharpen": 0.0,
        "gpu_cull": True,
        "shadows": "map+contact",
        "ao": "baked+gtao_high",
        "multishadow": 64,
        # The ray tracer in the viewport, progressive while idle.
        "ray_viewport": True,
    },
}

#: What each effect setting is called in the display config's ``renderer``
#: section; ``auto`` (or absent) defers to the preset.
SETTING_PATHS = {
    "antialias": ("renderer", "antialias"),
    "accumulate_samples": ("renderer", "accumulate_samples"),
    "shadows": ("renderer", "shadows"),
    "ao": ("renderer", "ao"),
    "multishadow": ("occlusion", "multishadow"),
    "ray_viewport": ("renderer", "ray_viewport"),
    "sharpen": ("renderer", "sharpen"),
}


def multishadow_directions(config: Optional[dict] = None) -> int:
    """How many directions the occlusion bake uses (0: the cheaper estimate)."""
    try:
        return max(0, min(int(float(effective("multishadow", config))), 1024))
    except (TypeError, ValueError):
        return 0


def preset_value(mode: Optional[str], key: str) -> Any:
    """``key`` in preset ``mode`` (unknown modes read as the default)."""
    table = PRESETS.get(str(mode or DEFAULT_MODE).lower(), PRESETS[DEFAULT_MODE])
    return table[key]


def apply_to_renderer(renderer, config: Optional[dict] = None) -> None:
    """Set a host's GPU renderer from the effective settings, once per frame.

    Cheap (a few dictionary reads), so a ``set antialias, fxaa`` takes effect
    on the next frame without any notification plumbing.
    """
    from .temporal import resolve_mode  # noqa: PLC0415

    if renderer is None:
        return
    renderer.antialias = resolve_mode(effective("antialias", config), current_mode(config))
    renderer.shadows_mode = str(effective("shadows", config))
    renderer.ao_mode = str(effective("ao", config))
    section = (config if config is not None else _config()).get("renderer") or {}
    renderer.shadow_quality = section.get("shadow_quality", "normal")
    try:
        renderer.accumulate_samples = int(effective("accumulate_samples", config))
    except (TypeError, ValueError):
        renderer.accumulate_samples = int(preset_value(current_mode(config), "accumulate_samples"))
    try:
        renderer.sharpen = min(max(float(effective("sharpen", config)), 0.0), 1.0)
    except (TypeError, ValueError):
        renderer.sharpen = float(preset_value(current_mode(config), "sharpen"))


def _config() -> dict:
    from ..core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

    return _DISPLAY_CONFIG


def current_mode(config: Optional[dict] = None) -> str:
    """The configured ``render_mode`` (``renderer.render_mode``)."""
    if config is None:
        from ..core.settings.config import _DISPLAY_CONFIG as config  # noqa: PLC0415
    section = config.get("renderer") if isinstance(config, dict) else None
    mode = str((section or {}).get("render_mode", DEFAULT_MODE)).lower()
    return mode if mode in PRESETS else DEFAULT_MODE


def effective(key: str, config: Optional[dict] = None) -> Any:
    """The value of effect ``key``: its own setting unless ``auto``, else the preset's."""
    if config is None:
        from ..core.settings.config import _DISPLAY_CONFIG as config  # noqa: PLC0415
    path = SETTING_PATHS.get(key)
    if path is not None:
        node: Any = config
        for part in path:
            node = node.get(part) if isinstance(node, dict) else None
        if node is not None and str(node).lower() != "auto":
            return node
    return preset_value(current_mode(config), key)
