"""Turn whatever a command returns into something JSON can carry.

Commands return what is natural for Python callers -- numpy arrays, tuples of
floats, dicts of atoms, occasionally an object. A program reading the result
over a pipe needs plain JSON, and it needs it *bounded*: ``intra_rms`` on a long
trajectory returns thousands of floats, and an agent's context is not the place
for them all. So arrays past :data:`MAX_ITEMS` are summarised (shape, dtype,
range, and the head) rather than truncated silently.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import PurePath
from typing import Any

import numpy as np

#: Longest list or array carried in full.
MAX_ITEMS = 2000
#: How many leading items a summarised sequence keeps.
HEAD = 20
#: Deepest nesting followed before falling back to ``repr``.
MAX_DEPTH = 8


def _number(x: float) -> Any:
    """A float JSON can hold; NaN and infinities become strings."""
    if math.isfinite(x):
        return x
    return str(x)


def _summary(arr: np.ndarray) -> dict:
    flat = arr.ravel()
    out: dict[str, Any] = {
        "summary": "array",
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "head": jsonable(flat[:HEAD].tolist()),
    }
    if arr.size and np.issubdtype(arr.dtype, np.number):
        out["min"] = _number(float(np.nanmin(arr)))
        out["max"] = _number(float(np.nanmax(arr)))
        out["mean"] = _number(float(np.nanmean(arr)))
    return out


def jsonable(value: Any, _depth: int = 0) -> Any:
    """Return *value* as JSON-safe data, large arrays summarised.

    Parameters
    ----------
    value : object

    Returns
    -------
    object
        ``None``, bool, int, float, str, list or dict.
    """
    if _depth > MAX_DEPTH:
        return repr(value)
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _number(float(value))
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, np.ndarray):
        if value.size > MAX_ITEMS:
            return _summary(value)
        return jsonable(value.tolist(), _depth + 1)
    if isinstance(value, dict):
        return {str(k): jsonable(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        if len(items) > MAX_ITEMS:
            try:
                return _summary(np.asarray(items))
            except Exception:  # noqa: BLE001 - ragged; keep the head
                return {"summary": "sequence", "length": len(items),
                        "head": jsonable(items[:HEAD], _depth + 1)}
        return [jsonable(v, _depth + 1) for v in items]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return jsonable(dataclasses.asdict(value), _depth + 1)
    return repr(value)
