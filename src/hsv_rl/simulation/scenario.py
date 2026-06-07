from __future__ import annotations

from hsv_rl.control.config import default_parameter_state
from hsv_rl.core.params import VehicleParams
from hsv_rl.core.state import ControllerState, VehicleState
from hsv_rl.physics.atmosphere import Atmo_get


def create_vehicle_params() -> VehicleParams:
    return VehicleParams()


def create_vehicle_state(
    velocity: float = 5000.0,
    altitude: float = 45000.0,
    alpha_deg: float = 2.0,
    beta_deg: float = 1.0,
    mu_deg: float = 1.0,
) -> VehicleState:
    rad = 57.2958
    atmo = Atmo_get(altitude)
    return VehicleState(
        V=velocity,
        Alpha=alpha_deg / rad,
        Beta=beta_deg / rad,
        Mu=mu_deg / rad,
        Z=altitude,
        Ma=velocity / atmo.a if atmo.a != 0 else 0.0,
        rho=atmo.rho,
    )


def create_controller_state() -> ControllerState:
    parameter_state = default_parameter_state()
    return ControllerState(
        A_a_eta=parameter_state["A_a_eta"],
        B_a_eta=parameter_state["B_a_eta"],
        M_a_eta=parameter_state["M_a_eta"],
        current_param_state=dict(parameter_state),
    )
