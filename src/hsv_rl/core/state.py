from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class VehicleState:
    Time: float = 0.0
    V: float = 5000.0
    Alpha: float = 2.0 / 57.2958
    Beta: float = 1.0 / 57.2958
    Mu: float = 1.0 / 57.2958
    Gamma: float = 0.0
    Chi: float = 0.0
    p: float = 0.0
    q: float = 0.0
    r: float = 0.0
    X: float = 0.0
    Y: float = 0.0
    Z: float = 45000.0
    Var_theta: float = 0.0
    Psi: float = 0.0
    Phi_b: float = 0.0
    Ma: float = 0.0
    rho: float = 0.0


@dataclass
class ControllerState:
    Delta: np.ndarray = field(default_factory=lambda: np.zeros((3, 1)))
    e_Alpha_Pre: float = 0.0
    e_Beta_Pre: float = 0.0
    e_Mu_Pre: float = 0.0
    Le_Alpha: float = 0.0
    Le_Beta: float = 0.0
    Le_Mu: float = 0.0
    s_Alpha_0: float = 0.0
    s_Beta_0: float = 0.0
    s_Mu_0: float = 0.0
    s_Alpha: float = 0.0
    s_Beta: float = 0.0
    s_Mu: float = 0.0
    A_a_eta: float = 0.08
    B_a_eta: float = 0.08
    M_a_eta: float = 0.08
    A_a: float = 0.0
    B_a: float = 0.0
    M_a: float = 0.0
    A_aL: float = 0.0
    B_aL: float = 0.0
    M_aL: float = 0.0
    Err: np.ndarray = field(default_factory=lambda: np.zeros((3, 2)))
    M_c: np.ndarray = field(default_factory=lambda: np.zeros((3, 1)))
    delta_e_deg: float = 0.0
    delta_a_deg: float = 0.0
    delta_r_deg: float = 0.0
    current_deltas_rad: np.ndarray = field(default_factory=lambda: np.zeros(3))
    current_param_state: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ControlOutput:
    desired_moment: np.ndarray
    actual_moment: np.ndarray
    deltas_rad: np.ndarray


@dataclass
class StepResult:
    vehicle_state: VehicleState
    controller_state: ControllerState
    reward: float = 0.0
    done: bool = False
    done_reason: str = ""
