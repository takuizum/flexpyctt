"""Checks of arguments that several public functions share.

Private: the public functions call these so that the same argument is read, checked and reported
the same way everywhere (CONTRIBUTING.md, "API conventions").
"""

from __future__ import annotations

import numpy as np

from flexpyctt.errors import SpecificationError

__all__ = ["as_generator"]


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
