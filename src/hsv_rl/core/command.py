from __future__ import annotations

from dataclasses import dataclass

from .units import DEG_TO_RAD


@dataclass
class ReferenceCommand:
    Alpha_Ref: float = 8.0 * DEG_TO_RAD
    Beta_Ref: float = 0.0
    Mu_Ref: float = 4.0 * DEG_TO_RAD

    @classmethod
    def from_degrees(cls, alpha_deg: float = 8.0, beta_deg: float = 0.0, mu_deg: float = 4.0) -> "ReferenceCommand":
        return cls(alpha_deg * DEG_TO_RAD, beta_deg * DEG_TO_RAD, mu_deg * DEG_TO_RAD)

