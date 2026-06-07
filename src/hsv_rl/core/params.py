from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VehicleParams:
    Mass: float = 63500.0
    Jx: float = 569443.39
    Jy: float = 5694433.39
    Jz: float = 5694433.39
    L: float = 60.96
    S: float = 334.73
    b_span: float = 18.288
    Xcg: float = 4.44806
    c_chord: float = 24.384


@dataclass(frozen=True)
class ControllerParameters:
    A_a: float
    B_a: float
    M_a: float
    A_aL: float
    B_aL: float
    M_aL: float
    A_a_eta: float
    B_a_eta: float
    M_a_eta: float

    @classmethod
    def from_mapping(cls, values: dict[str, float]) -> "ControllerParameters":
        return cls(
            A_a=float(values["A_a"]),
            B_a=float(values["B_a"]),
            M_a=float(values["M_a"]),
            A_aL=float(values["A_aL"]),
            B_aL=float(values["B_aL"]),
            M_aL=float(values["M_aL"]),
            A_a_eta=float(values["A_a_eta"]),
            B_a_eta=float(values["B_a_eta"]),
            M_a_eta=float(values["M_a_eta"]),
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "A_a": self.A_a,
            "B_a": self.B_a,
            "M_a": self.M_a,
            "A_aL": self.A_aL,
            "B_aL": self.B_aL,
            "M_aL": self.M_aL,
            "A_a_eta": self.A_a_eta,
            "B_a_eta": self.B_a_eta,
            "M_a_eta": self.M_a_eta,
        }
