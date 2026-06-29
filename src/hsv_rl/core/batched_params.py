from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BatchedVehicleParams:
    """Vehicle constants mirrored from the CPU simulation path."""

    Mass: float = 63500.0
    Jx: float = 569443.39
    Jy: float = 5694433.39
    Jz: float = 5694433.39
    S: float = 334.73
    b_span: float = 18.288
    c_chord: float = 24.384
