from __future__ import annotations

from typing import Callable, TypeVar

T = TypeVar("T")


def euler_step(state: T, derivative_fn: Callable[[T], T], dt: float) -> T:
    """Small extension point for future non-mutating integrators.

    The current HSV dynamics update is implemented directly in `dynamics.py`
    because the legacy model mutates a state object in place.
    """

    del state, derivative_fn, dt
    raise NotImplementedError("Generic Euler integration is not wired for the mutable HSV state yet.")
