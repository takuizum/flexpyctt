"""What every result class offers: ``summary()`` and a one-line ``str()``.

Private. The result classes are frozen dataclasses that inherit :class:`ResultMixin`
(CONTRIBUTING.md, "API conventions"); their fields stay the interface, and the two methods here
only print them.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from flexpyctt.errors import SpecificationError

__all__ = ["ResultMixin"]

_MAX_ROWS = 30
_MAX_NAMES = 8
_MAX_VALUES = 12


def _number(value: float, digits: int) -> str:
    """Fixed-point text; a nonzero value that would print as 0 keeps its leading digits."""
    if np.isnan(value):
        return "NaN"
    if not np.isfinite(value):
        return str(value)
    if value != 0.0 and abs(value) < 0.5 * 10.0**-digits:
        return f"{value:.{max(digits, 1)}g}"
    return f"{value:.{digits}f}"


def _names(values: Any) -> str:
    items = [str(v) for v in values]
    if len(items) > _MAX_NAMES:
        return ", ".join(items[: _MAX_NAMES - 1]) + f", ... ({len(items)} in all)"
    return ", ".join(items) if items else "(none)"


def _is_real(value: object) -> bool:
    return isinstance(value, (float, np.floating)) and not isinstance(value, bool)


def _inline(value: object, digits: int) -> str | None:
    """Return a one-line text for a small value, or ``None`` if it needs a block or is too big."""
    if value is None or isinstance(value, (bool, np.bool_, str)):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if _is_real(value):
        return _number(float(value), digits)  # type: ignore[arg-type]
    if isinstance(value, np.ndarray):
        if value.ndim == 1 and value.size <= _MAX_VALUES and value.dtype.kind in "fiub":
            return ", ".join(_inline(v, digits) or "" for v in value.tolist())
        return f"array of shape {value.shape}"
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, (list, tuple)) for v in value):
            return " | ".join(_names(v) for v in value)
        if all(_is_real(v) or isinstance(v, (int, np.integer)) for v in value) and value:
            return "(" + ", ".join(_inline(v, digits) or "" for v in value) + ")"
        return _names(value)
    if isinstance(value, dict):
        if value and all(_is_real(v) for v in value.values()) and len(value) <= _MAX_VALUES:
            return ", ".join(f"{k}={_number(float(v), digits)}" for k, v in value.items())
        return f"{len(value)} entries ({_names(value)})"
    return None


def _block(value: pd.DataFrame | pd.Series, digits: int) -> str:
    text: str = value.to_string(
        float_format=lambda v: f"{v:.{digits}f}", na_rep="NaN", max_rows=_MAX_ROWS
    )
    return text


class ResultMixin:
    """``summary()`` and ``str()`` for a result dataclass.

    A class lists the fields (or properties) to print, in order, in ``_summary_fields``; without
    it every field is printed.
    """

    _summary_fields: ClassVar[tuple[str, ...] | None] = None

    def _summary_items(self) -> list[tuple[str, Any]]:
        names = self._summary_fields
        if names is None:
            names = tuple(f.name for f in dataclasses.fields(self))  # type: ignore[arg-type]
        return [(name, getattr(self, name)) for name in names]

    def summary(self, *, digits: int = 4) -> str:
        """Return a plain-text summary of the result.

        Single values come first, one per line, then each table. Values that do not apply
        (``None``) are left out and long tables are cut in the middle; the attributes hold
        everything.

        Parameters
        ----------
        digits : int, default 4
            Decimal places of floating-point values.

        Returns
        -------
        str

        Raises
        ------
        SpecificationError
            ``digits`` is not a non-negative integer.
        """
        if isinstance(digits, bool) or not isinstance(digits, int) or digits < 0:
            raise SpecificationError(f"digits must be a non-negative integer, got {digits!r}.")
        lines: list[tuple[str, str]] = []
        blocks: list[tuple[str, str]] = []
        for name, value in self._summary_items():
            if value is None:
                continue
            if isinstance(value, (pd.DataFrame, pd.Series)):
                blocks.append((name, _block(value, digits)))
                continue
            text = _inline(value, digits)
            lines.append((name, str(value) if text is None else text))
        width = max((len(name) for name, _ in lines), default=0) + 1
        out = [f"flexpyctt {type(self).__name__}"]
        out += [f"  {name + ':':<{width}}  {text}" for name, text in lines]
        for name, text in blocks:
            out += ["", f"{name}:", text]
        return "\n".join(out)

    def __str__(self) -> str:
        """Return the class name with the result's single values on one line."""
        parts = []
        for name, value in self._summary_items():
            if isinstance(value, (bool, np.bool_, str, int, np.integer)):
                parts.append(f"{name}={value!r}")
            elif _is_real(value):
                parts.append(f"{name}={float(value):.4g}")
        return f"{type(self).__name__}({', '.join(parts)})"
