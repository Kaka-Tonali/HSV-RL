"""One control-step bridge between controller/allocation and vehicle dynamics."""

from __future__ import annotations

import math

import numpy as np

from hsv_rl.control.allocation import ControlAllocator
from hsv_rl.control.config import controller_parameters_from_state, default_parameter_state
from hsv_rl.control.smc import AdaptiveSMCController
from hsv_rl.core.command import ReferenceCommand
from hsv_rl.core.params import ControllerParameters, VehicleParams
from hsv_rl.core.state import ControllerState, StepResult, VehicleState
from hsv_rl.physics.dynamics import step_dynamics


class SimulationStepper:
    """Advance the nonlinear HSV model under either SMC or direct surfaces."""

    def __init__(
        self,
        vehicle_params: VehicleParams,
        allocator: ControlAllocator,
        controller: AdaptiveSMCController | None = None,
        dynamics_dt: float = 0.001,
        control_dt: float = 0.005,
    ) -> None:
        self.vehicle_params = vehicle_params
        self.allocator = allocator
        self.dynamics_dt = float(dynamics_dt)
        self.control_dt = float(control_dt)
        self.vehicle_updates_per_control_step = max(1, int(round(self.control_dt / self.dynamics_dt)))
        self.controller = controller or AdaptiveSMCController(dt=self.control_dt)

    def control_step(
        self,
        vehicle_state: VehicleState,
        controller_state: ControllerState,
        reference: ReferenceCommand,
        controller_params: ControllerParameters | dict[str, float] | None = None,
    ) -> StepResult:
        """Run one SMC control update followed by dynamics substeps."""
        if controller_params is None:
            controller_params = controller_parameters_from_state(
                getattr(controller_state, "current_param_state", None) or default_parameter_state()
            )
        try:
            controller_state = self.controller.update(
                vehicle_state,
                controller_state,
                self.vehicle_params,
                self.allocator,
                controller_params,
                reference.Alpha_Ref,
                reference.Beta_Ref,
                reference.Mu_Ref,
            )
            for _ in range(self.vehicle_updates_per_control_step):
                vehicle_state = step_dynamics(vehicle_state, controller_state, self.vehicle_params, self.dynamics_dt)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError, OverflowError):
            return StepResult(vehicle_state, controller_state, done=True, done_reason="numerical_stop")

        stop_reason = self.stop_reason(vehicle_state, controller_state)
        return StepResult(
            vehicle_state=vehicle_state,
            controller_state=controller_state,
            done=stop_reason is not None,
            done_reason=stop_reason or "",
        )

    def direct_surface_step(
        self,
        vehicle_state: VehicleState,
        controller_state: ControllerState,
        deltas_rad: np.ndarray,
    ) -> StepResult:
        """Run one direct surface command step for SAC-style control."""
        try:
            deltas = np.asarray(deltas_rad, dtype=np.float64).reshape(3)
            deltas = np.clip(deltas, -self.allocator.delta_limit_rad, self.allocator.delta_limit_rad)
            actual_moment = self.allocator.calculate_actual_moment(
                vehicle_state.Ma,
                vehicle_state.Alpha,
                vehicle_state.Beta,
                deltas,
                vehicle_state.V,
                vehicle_state.p,
                vehicle_state.q,
                vehicle_state.r,
                vehicle_state.rho,
            )
            controller_state.current_deltas_rad = deltas
            controller_state.delta_e_deg, controller_state.delta_a_deg, controller_state.delta_r_deg = np.rad2deg(deltas)
            controller_state.M_c = np.asarray(actual_moment, dtype=np.float64).reshape(3, 1)
            controller_state.Err = np.zeros((3, 2), dtype=np.float64)
            controller_state.Err[:, 1] = actual_moment
            for _ in range(self.vehicle_updates_per_control_step):
                vehicle_state = step_dynamics(vehicle_state, controller_state, self.vehicle_params, self.dynamics_dt)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError, OverflowError):
            return StepResult(vehicle_state, controller_state, done=True, done_reason="numerical_stop")

        stop_reason = self.stop_reason(vehicle_state, controller_state)
        return StepResult(
            vehicle_state=vehicle_state,
            controller_state=controller_state,
            done=stop_reason is not None,
            done_reason=stop_reason or "",
        )

    @staticmethod
    def stop_reason(vehicle_state: VehicleState, controller_state: ControllerState) -> str | None:
        """Return a terminal reason when the state leaves the valid envelope."""
        arrays = [
            getattr(controller_state, "current_deltas_rad", None),
            getattr(controller_state, "Err", None),
            getattr(controller_state, "M_c", None),
        ]
        if any(value is not None and not np.all(np.isfinite(np.asarray(value, dtype=np.float64))) for value in arrays):
            return "allocator_failure"
        values = np.asarray(
            [
                vehicle_state.Time,
                vehicle_state.V,
                vehicle_state.Alpha,
                vehicle_state.Beta,
                vehicle_state.Mu,
                vehicle_state.Gamma,
                vehicle_state.Chi,
                vehicle_state.p,
                vehicle_state.q,
                vehicle_state.r,
                vehicle_state.X,
                vehicle_state.Y,
                vehicle_state.Z,
                vehicle_state.Ma,
                vehicle_state.rho,
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)) or vehicle_state.V <= 0.0 or vehicle_state.rho < 0.0:
            return "numerical_stop"
        q_bar = 0.5 * vehicle_state.rho * vehicle_state.V**2
        if not math.isfinite(q_bar) or q_bar <= 1.0e-6 or vehicle_state.Ma <= 0.01 or vehicle_state.Ma > 35.0:
            return "numerical_stop"
        rad = 57.2958
        if (
            abs(vehicle_state.Alpha * rad) > 45.0
            or abs(vehicle_state.Beta * rad) > 30.0
            or abs(vehicle_state.Mu * rad) > 120.0
            or max(abs(vehicle_state.p), abs(vehicle_state.q), abs(vehicle_state.r)) > 5.0
        ):
            return "state_limit"
        return None
