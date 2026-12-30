"""The dynamic-resolution control law.

Decides the scene's render scale while the camera moves, from how long frames
take against a budget. Written after the published description of Unreal's
dynamic resolution: a budget with headroom, a minimum change and a minimum
period between changes so the scale does not hunt, a clamp to the preset's
range, and a model of what a change will do -- a fill-bound frame costs in
proportion to its *area*, so the scale that meets the budget is
``scale * sqrt(target / measured)``.

The measurement is the GPU time of the scene pass when the device has
timestamp queries (read one frame late, without a stall: :class:`LatentGpuTimer`
in :mod:`.gpu_timer`), else the interval between frames.

What the old rule did, and why it changed: it multiplied the scale by 0.88
whenever the *interval* exceeded 13 ms and by 1.06 when it was under 7.8 ms.
Under the window's frame cap (64 fps, 15.6 ms) the interval never goes below
the cap, so every moving frame looked over budget and the scale walked to the
floor whatever the frame actually cost.
"""
from __future__ import annotations

import math
import time
from typing import Optional


class DynamicResolution:
    """Scale controller.

    Parameters
    ----------
    budget_ms : float
        What a frame may cost (16.7 for a 60 fps target).
    floor, ceiling : float
        The clamp, from the ``render_mode`` preset (performance 0.5,
        balanced 0.67, quality 1.0 = off).
    headroom : float
        Aim at this fraction of the budget, so noise does not push the frame
        over it.
    min_change : float
        Ignore a correction smaller than this (in scale units).
    min_period_s : float
        At most one change in this many seconds.
    step : float
        Scales are quantised to multiples of this.
    """

    def __init__(self, budget_ms: float = 1000.0 / 60.0, floor: float = 0.5,
                 ceiling: float = 1.0, headroom: float = 0.85, min_change: float = 0.05,
                 min_period_s: float = 0.2, step: float = 1.0 / 64.0,
                 smoothing: float = 0.7) -> None:
        self.budget_ms = float(budget_ms)
        self.floor = float(floor)
        self.ceiling = float(ceiling)
        self.headroom = float(headroom)
        self.min_change = float(min_change)
        self.min_period_s = float(min_period_s)
        self.step = float(step)
        self.smoothing = float(smoothing)
        self.scale = self.ceiling
        self._ema: Optional[float] = None
        self._changed_at = -1e9

    def reset(self, scale: Optional[float] = None) -> None:
        """Forget the measurements (a still camera, a new scene)."""
        self.scale = self.ceiling if scale is None else float(scale)
        self._ema = None

    def _clamp(self, value: float) -> float:
        lo, hi = min(self.floor, self.ceiling), self.ceiling
        if self.step > 0:
            value = round(value / self.step) * self.step
        return min(max(value, lo), hi)

    def update(self, frame_ms: float, now: Optional[float] = None) -> float:
        """Feed one frame's cost; returns the scale for the next frame."""
        now = time.perf_counter() if now is None else float(now)
        frame_ms = max(float(frame_ms), 1e-3)
        if self._ema is None:
            self._ema = frame_ms
        else:
            self._ema = self.smoothing * self._ema + (1.0 - self.smoothing) * frame_ms
        target = self.budget_ms * self.headroom
        desired = self._clamp(self.scale * math.sqrt(target / self._ema))
        if (abs(desired - self.scale) >= self.min_change - 1e-9
                and now - self._changed_at >= self.min_period_s):
            # Predict what the new scale will cost, so the average does not
            # spend the next frames arguing with the old one.
            self._ema *= (desired / max(self.scale, 1e-6)) ** 2
            self.scale = desired
            self._changed_at = now
        elif desired in (self.floor, self.ceiling) and desired != self.scale \
                and now - self._changed_at >= self.min_period_s:
            # The clamp itself is always reachable, however small the step.
            self._ema *= (desired / max(self.scale, 1e-6)) ** 2
            self.scale = desired
            self._changed_at = now
        return self.scale
