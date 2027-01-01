"""Checks of arguments that several public functions share.

Private: the public functions call these so that the same argument is read, checked and reported
the same way everywhere (CONTRIBUTING.md, "API conventions").
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import numpy as np

from flexpyctt.errors import SpecificationError

__all__ = ["as_generator", "renamed_arguments"]

_P = ParamSpec("_P")
_R = TypeVar("_R")


def as_generator(
    rng: np.random.Generator | int | None, *, required: bool = False
) -> np.random.Generator:
    """Return the generator that ``rng`` stands for.

    Parameters
    ----------
    rng : numpy.random.Generator, int or None
        A generator is returned as it is (so its state advances), a non-negative integer seeds a
        new generator, and ``None`` gives a generator seeded from the operating system.
    required : bool, default False
        Reject ``None``: for functions whose result is a decision that should be reproducible.

    Raises
    ------
    SpecificationError
        ``rng`` is none of the above (a bool, a negative integer, a float, ...), or ``None``
        when ``required``.
    """
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None and not required:
        return np.random.default_rng()
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool) and rng >= 0:
        return np.random.default_rng(int(rng))
    raise SpecificationError(
        f"rng must be a numpy.random.Generator or a non-negative integer seed, got {rng!r}."
    )


def renamed_arguments(**renamed: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Keep accepting keyword arguments under their former names, with a warning.

    ``@renamed_arguments(old="new")`` makes the function take ``old=value`` as ``new=value`` and
    emit a ``DeprecationWarning`` that points at the caller. The former name is not in the
    signature (so ``inspect.signature()``, ``help()`` and type checkers show the current one);
    it is described under "Deprecated" in the docstring and removed one minor version after
    the rename (CONTRIBUTING.md, "API conventions").

    Parameters
    ----------
    **renamed : str
        ``former_name="current_name"`` for each renamed keyword-only argument.

    Raises
    ------
    SpecificationError
        From the decorated function, when a call passes both the former and the current name.
    """

    def decorate(function: Callable[_P, _R]) -> Callable[_P, _R]:
        name = function.__name__

        @functools.wraps(function)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            for old, new in renamed.items():
                if old not in kwargs:
                    continue
                if new in kwargs:
                    raise SpecificationError(
                        f"{name}() got both {new}= and its former name {old}=; pass {new}= only."
                    )
                warnings.warn(
                    f"{name}({old}=) is deprecated and will be removed in a later minor "
                    f"release; use {new}= instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)

        return wrapper

    return decorate
