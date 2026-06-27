"""Adaptive sliding-mode controller for the HSV attitude baseline."""

from __future__ import annotations

from math import cos, exp, sin, tan
from typing import Any

import numpy as np

from hsv_rl.control.config import controller_parameters_from_state
from hsv_rl.control.saturation import sat_a
from hsv_rl.core.params import ControllerParameters


class AdaptiveSMCController:
    """Compute desired moments and allocated surface deflections for SMC."""

    def __init__(self, dt: float = 0.005, rad: float = 57.2958) -> None:
        self.dt = dt
        self.rad = rad

    def update(
        self,
        Vehicle_State: Any,
        Controller_State: Any,
        Vehicle_Para: Any,
        Allocator: Any,
        controller_params: dict[str, float] | ControllerParameters,
        Alpha_Ref: float | None = None,
        Beta_Ref: float | None = None,
        Mu_Ref: float | None = None,
    ) -> Any:
        """Update controller state for one control period.

        The controller tracks angle-of-attack, sideslip, and bank-angle
        references. It forms sliding surfaces from tracking error, error rate,
        and integrated error, solves for the desired moment, then delegates the
        final surface deflection command to `ControlAllocator`.
        """
        params = (
            controller_params
            if isinstance(controller_params, ControllerParameters)
            else ControllerParameters.from_mapping(controller_params)
        )

        Time = Vehicle_State.Time
        V = Vehicle_State.V
        Alpha = Vehicle_State.Alpha
        Beta = Vehicle_State.Beta
        Mu = Vehicle_State.Mu
        p = Vehicle_State.p
        q = Vehicle_State.q
        r = Vehicle_State.r
        Ma = Vehicle_State.Ma
        rho = Vehicle_State.rho

        Jx = Vehicle_Para.Jx
        Jy = Vehicle_Para.Jy
        Jz = Vehicle_Para.Jz

        e_Alpha_Pre = Controller_State.e_Alpha_Pre
        e_Beta_Pre = Controller_State.e_Beta_Pre
        e_Mu_Pre = Controller_State.e_Mu_Pre
        Le_Alpha = Controller_State.Le_Alpha
        Le_Beta = Controller_State.Le_Beta
        Le_Mu = Controller_State.Le_Mu
        s_Alpha_0 = Controller_State.s_Alpha_0
        s_Beta_0 = Controller_State.s_Beta_0
        s_Mu_0 = Controller_State.s_Mu_0

        if Alpha_Ref is None:
            Alpha_Ref = 8.0 / self.rad
        if Beta_Ref is None:
            Beta_Ref = 0.0 / self.rad
        if Mu_Ref is None:
            Mu_Ref = 4.0 / self.rad

        dd_Alpha_Ref = 0.0
        dd_Beta_Ref = 0.0
        dd_Mu_Ref = 0.0

        e_Alpha = Alpha_Ref - Alpha
        e_Beta = Beta_Ref - Beta
        e_Mu = Mu_Ref - Mu

        de_Alpha = (e_Alpha - e_Alpha_Pre) / self.dt
        de_Beta = (e_Beta - e_Beta_Pre) / self.dt
        de_Mu = (e_Mu - e_Mu_Pre) / self.dt

        Le_Alpha += e_Alpha * self.dt
        Le_Beta += e_Beta * self.dt
        Le_Mu += e_Mu * self.dt

        # Backstepping-style model terms map moment dynamics into the three
        # attitude tracking channels.
        f1 = (Jy - Jz) * q * r / Jx
        f2 = (Jz - Jx) * p * r / Jy
        f3 = (Jx - Jy) * p * q / Jz
        f4 = -p * cos(Alpha) * tan(Beta) + q - r * sin(Alpha) * tan(Beta)
        f5 = p * sin(Alpha) - r * cos(Alpha)

        F_Back = [
            [
                -f1 * cos(Alpha) * tan(Beta)
                + f2
                - f3 * sin(Alpha) * tan(Beta)
                + f4 * (p * sin(Alpha) * tan(Beta) - r * cos(Alpha) * tan(Beta))
                + f5 * (-p * cos(Alpha) - r * sin(Alpha)) / (cos(Beta) ** 2)
            ],
            [f1 * sin(Alpha) - f3 * cos(Alpha) + f4 * (p * cos(Alpha) + r * sin(Alpha))],
            [
                f1 * cos(Alpha) / cos(Beta)
                + f3 * sin(Alpha) / cos(Beta)
                + f4 * (-p * sin(Alpha) / cos(Beta) + r * cos(Alpha) / cos(Beta))
                + f5
                * (
                    p * cos(Alpha) * tan(Beta) / cos(Beta)
                    + r * sin(Alpha) * tan(Beta) / cos(Beta)
                )
            ],
        ]
        E_Back = [
            [-cos(Alpha) * tan(Beta) / Jx, 1 / Jy, -sin(Alpha) * tan(Beta) / Jz],
            [sin(Alpha) / Jx, 0, -cos(Alpha) / Jz],
            [cos(Alpha) / cos(Beta) / Jx, 0, sin(Alpha) / cos(Beta) / Jz],
        ]

        A_lambda = 60.0
        B_lambda = 60.0
        M_lambda = 60.0

        # Sliding surfaces combine proportional, derivative, integral, and
        # decaying initial-condition terms for each controlled attitude axis.
        s_Alpha = params.A_a * e_Alpha + de_Alpha + params.A_aL * Le_Alpha + s_Alpha_0 * exp(-A_lambda * Time)
        s_Beta = params.B_a * e_Beta + de_Beta + params.B_aL * Le_Beta + s_Beta_0 * exp(-B_lambda * Time)
        s_Mu = params.M_a * e_Mu + de_Mu + params.M_aL * Le_Mu + s_Mu_0 * exp(-M_lambda * Time)

        v_c = [
            [
                params.A_aL * e_Alpha
                + params.A_a * de_Alpha
                + params.A_a_eta * sat_a(s_Alpha, params.A_a_eta, 0.01)
                + dd_Alpha_Ref
                - s_Alpha_0 * A_lambda * exp(-A_lambda * Time)
            ],
            [
                params.B_aL * e_Beta
                + params.B_a * de_Beta
                + params.B_a_eta * sat_a(s_Beta, params.B_a_eta, 0.01)
                + dd_Beta_Ref
                - s_Beta_0 * B_lambda * exp(-B_lambda * Time)
            ],
            [
                params.M_aL * e_Mu
                + params.M_a * de_Mu
                + params.M_a_eta * sat_a(s_Mu, params.M_a_eta, 0.01)
                + dd_Mu_Ref
                - s_Mu_0 * M_lambda * exp(-M_lambda * Time)
            ],
        ]

        v_c = np.asarray(v_c, dtype=np.float64).reshape(-1, 1)
        F_Back = np.asarray(F_Back, dtype=np.float64).reshape(-1, 1)
        E_Back = np.asarray(E_Back, dtype=np.float64)

        # Solve desired moments, then allocate them to elevator/aileron/rudder.
        M_c = np.linalg.solve(E_Back, v_c - F_Back)
        M_c_desired = M_c.flatten()

        current_deltas_rad = getattr(Controller_State, "current_deltas_rad", np.zeros(3, dtype=np.float64))
        optimal_deltas_rad = Allocator.calculate_deflections(
            Ma, Alpha, Beta, current_deltas_rad, V, p, q, r, M_c_desired, rho
        )
        M_actual = Allocator.calculate_actual_moment(
            Ma, Alpha, Beta, optimal_deltas_rad, V, p, q, r, rho
        )
        delta_e_deg, delta_a_deg, delta_r_deg = np.rad2deg(optimal_deltas_rad)

        Err = np.zeros((3, 2))
        Err[:, 0] = M_c_desired
        Err[:, 1] = M_actual

        Controller_State.e_Alpha_Pre = e_Alpha
        Controller_State.e_Beta_Pre = e_Beta
        Controller_State.e_Mu_Pre = e_Mu
        Controller_State.Le_Alpha = Le_Alpha
        Controller_State.Le_Beta = Le_Beta
        Controller_State.Le_Mu = Le_Mu
        Controller_State.s_Alpha = s_Alpha
        Controller_State.s_Beta = s_Beta
        Controller_State.s_Mu = s_Mu
        Controller_State.A_a = params.A_a
        Controller_State.B_a = params.B_a
        Controller_State.M_a = params.M_a
        Controller_State.A_aL = params.A_aL
        Controller_State.B_aL = params.B_aL
        Controller_State.M_aL = params.M_aL
        Controller_State.A_a_eta = params.A_a_eta
        Controller_State.B_a_eta = params.B_a_eta
        Controller_State.M_a_eta = params.M_a_eta
        Controller_State.M_c = M_c
        Controller_State.Err = Err
        Controller_State.delta_e_deg = delta_e_deg
        Controller_State.delta_a_deg = delta_a_deg
        Controller_State.delta_r_deg = delta_r_deg
        Controller_State.current_deltas_rad = optimal_deltas_rad

        return Controller_State


def build_controller_parameter_dict(parameter_state: dict[str, float]) -> dict[str, float]:
    """Convert PPO-style normalized parameter state to concrete SMC gains."""
    return controller_parameters_from_state(parameter_state).as_dict()


def RL_Controller_Update_CA(
    Vehicle_State,
    Controller_State,
    Vehicle_Para,
    Allocator,
    controller_params: dict[str, float],
    Alpha_Ref=None,
    Beta_Ref=None,
    Mu_Ref=None,
):
    return AdaptiveSMCController().update(
        Vehicle_State,
        Controller_State,
        Vehicle_Para,
        Allocator,
        controller_params,
        Alpha_Ref,
        Beta_Ref,
        Mu_Ref,
    )


CAController = AdaptiveSMCController
CAControllerParameters = ControllerParameters
