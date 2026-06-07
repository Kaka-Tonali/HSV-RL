from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hsv_rl.core.command import ReferenceCommand


@dataclass
class TrajectorySnapshot:
    vehicle_state: object
    controller_state: object
    reference: ReferenceCommand
    reward: float = 0.0
    raw_reward: float = 0.0
    done_reason: str = ""


class TrajectoryRecorder:
    COLUMNS = [
        "time",
        "Alpha",
        "Beta",
        "Mu",
        "Alpha_Ref",
        "Beta_Ref",
        "Mu_Ref",
        "e_Alpha",
        "e_Beta",
        "e_Mu",
        "p",
        "q",
        "r",
        "s_Alpha",
        "s_Beta",
        "s_Mu",
        "delta_e",
        "delta_a",
        "delta_r",
        "Ma",
        "rho",
        "q_bar",
        "moment_error_x",
        "moment_error_y",
        "moment_error_z",
        "reward",
        "raw_reward",
        "done_reason",
    ]

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.history: dict[str, list[float | str]] = {key: [] for key in self.COLUMNS}

    def record(self, snapshot: TrajectorySnapshot) -> None:
        vehicle = snapshot.vehicle_state
        controller = snapshot.controller_state
        ref = snapshot.reference
        rad = 57.2958
        err = np.asarray(getattr(controller, "Err", np.zeros((3, 2))), dtype=np.float64)
        moment_error = err[:, 1] - err[:, 0] if err.shape == (3, 2) else np.zeros(3)
        rho = float(getattr(vehicle, "rho", 0.0))
        velocity = float(getattr(vehicle, "V", 0.0))

        row = {
            "time": float(getattr(vehicle, "Time", 0.0)),
            "Alpha": float(getattr(vehicle, "Alpha", 0.0)) * rad,
            "Beta": float(getattr(vehicle, "Beta", 0.0)) * rad,
            "Mu": float(getattr(vehicle, "Mu", 0.0)) * rad,
            "Alpha_Ref": ref.Alpha_Ref * rad,
            "Beta_Ref": ref.Beta_Ref * rad,
            "Mu_Ref": ref.Mu_Ref * rad,
            "e_Alpha": float(ref.Alpha_Ref - getattr(vehicle, "Alpha", 0.0)) * rad,
            "e_Beta": float(ref.Beta_Ref - getattr(vehicle, "Beta", 0.0)) * rad,
            "e_Mu": float(ref.Mu_Ref - getattr(vehicle, "Mu", 0.0)) * rad,
            "p": float(np.asarray(getattr(vehicle, "p", 0.0)).squeeze()),
            "q": float(np.asarray(getattr(vehicle, "q", 0.0)).squeeze()),
            "r": float(np.asarray(getattr(vehicle, "r", 0.0)).squeeze()),
            "s_Alpha": float(np.asarray(getattr(controller, "s_Alpha", 0.0)).squeeze()),
            "s_Beta": float(np.asarray(getattr(controller, "s_Beta", 0.0)).squeeze()),
            "s_Mu": float(np.asarray(getattr(controller, "s_Mu", 0.0)).squeeze()),
            "delta_e": float(getattr(controller, "delta_e_deg", 0.0)),
            "delta_a": float(getattr(controller, "delta_a_deg", 0.0)),
            "delta_r": float(getattr(controller, "delta_r_deg", 0.0)),
            "Ma": float(getattr(vehicle, "Ma", 0.0)),
            "rho": rho,
            "q_bar": 0.5 * rho * velocity**2,
            "moment_error_x": float(moment_error[0]),
            "moment_error_y": float(moment_error[1]),
            "moment_error_z": float(moment_error[2]),
            "reward": float(snapshot.reward),
            "raw_reward": float(snapshot.raw_reward),
            "done_reason": snapshot.done_reason,
        }
        for key in self.COLUMNS:
            self.history[key].append(row[key])

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)
