"""Base CPU environment utilities for HSV reinforcement-learning tasks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hsv_rl.control.allocation import ControlAllocator
from hsv_rl.core.command import ReferenceCommand
from hsv_rl.simulation.config import TimeConfig
from hsv_rl.simulation.scenario import create_controller_state, create_vehicle_params, create_vehicle_state
from hsv_rl.simulation.stepper import SimulationStepper


class BaseHSVControlEnv:
    """Common vehicle, baseline, metric, and abnormal-episode utilities."""

    success_band_deg: tuple[float, float, float] = (1.0, 0.5, 1.0)

    def _init_common_hsv(
        self,
        *,
        max_rl_steps: int,
        deterministic: bool,
        time_config: TimeConfig | None,
        delta_limit_deg: float,
        results_dir: str | None,
        save_abnormal_episodes: bool,
        terminate_on_success: bool,
    ) -> None:
        """Initialize reusable simulation objects for derived RL environments."""
        self.time_config = time_config or TimeConfig()
        self.max_rl_steps = int(max_rl_steps)
        self.deterministic = deterministic
        self.delta_limit_deg = float(delta_limit_deg)
        self.delta_limit_rad = np.deg2rad(self.delta_limit_deg)
        self.results_dir = results_dir
        self.save_abnormal_episodes = save_abnormal_episodes
        self.terminate_on_success = terminate_on_success

        self.rad = 57.2958
        self.rl_decision_interval = max(1, int(round(self.time_config.rl_dt / self.time_config.control_dt)))
        self.abnormal_done_reasons = {"numerical_stop", "state_limit", "allocator_failure"}

        self.vehicle_state = create_vehicle_state()
        self.controller_state = create_controller_state()
        self.vehicle_params = create_vehicle_params()
        self.base_vehicle_state = create_vehicle_state()
        self.base_controller_state = create_controller_state()
        self.base_vehicle_params = create_vehicle_params()
        self.reference = ReferenceCommand.from_degrees()
        self.stepper = self._build_stepper(self.vehicle_params)
        self.base_stepper = self._build_stepper(self.base_vehicle_params)
        self.history: dict[str, list[float | str]] = {}

    def _build_stepper(self, vehicle_params: Any) -> SimulationStepper:
        allocator = ControlAllocator(
            c_ref=vehicle_params.c_chord,
            b_ref=vehicle_params.b_span,
            s_ref=vehicle_params.S,
            delta_limit_deg=self.delta_limit_deg,
        )
        return SimulationStepper(
            vehicle_params=vehicle_params,
            allocator=allocator,
            dynamics_dt=self.time_config.dynamics_dt,
            control_dt=self.time_config.control_dt,
        )

    def _deterministic_scenario(self) -> tuple[float, float, float, float, float, float]:
        return (8.0, 0.0, 4.0, 0.0, 1.0, 0.0)

    def _reset_common_episode_state(self, episode_index: int) -> None:
        self.current_episode_index = episode_index
        self.rl_step_count = 0
        self.sim_step_count = 0
        self.stable_hold_count = 0
        self.base_done = False
        self.base_done_reason: str | None = None
        self.done_reason: str | None = None
        self.success_step_index: int | None = None
        self.abnormal_episode_saved = False

    def _reset_vehicle_scenario(self, scenario: tuple[float, float, float, float, float, float]) -> None:
        """Reset controlled and baseline vehicles from one degree-based scenario."""
        alpha_ref_deg, beta_ref_deg, mu_ref_deg, alpha0_deg, beta0_deg, mu0_deg = scenario
        self.reference = ReferenceCommand.from_degrees(alpha_ref_deg, beta_ref_deg, mu_ref_deg)

        self.vehicle_state = create_vehicle_state(alpha_deg=alpha0_deg, beta_deg=beta0_deg, mu_deg=mu0_deg)
        self.controller_state = create_controller_state()
        self.vehicle_params = create_vehicle_params()
        self.stepper = self._build_stepper(self.vehicle_params)

        self.base_vehicle_state = create_vehicle_state(alpha_deg=alpha0_deg, beta_deg=beta0_deg, mu_deg=mu0_deg)
        self.base_controller_state = create_controller_state()
        self.base_vehicle_params = create_vehicle_params()
        self.base_stepper = self._build_stepper(self.base_vehicle_params)

    def _reset_common_metric_buffers(self, task_scale_floor: float) -> None:
        """Clear episode metrics after vehicle/reference reset."""
        self.prev_e_Alpha = self.reference.Alpha_Ref - self.vehicle_state.Alpha
        self.prev_e_Beta = self.reference.Beta_Ref - self.vehicle_state.Beta
        self.prev_e_Mu = self.reference.Mu_Ref - self.vehicle_state.Mu
        self.prev_error_norm = self.compute_tracking_error_norm(self.vehicle_state)
        self.initial_error_norm = self.prev_error_norm
        self.reward_task_scale = max(self.initial_error_norm, task_scale_floor)

        self.tracking_errors: list[float] = []
        self.base_tracking_errors: list[float] = []
        self.rl_costs: list[float] = []
        self.base_costs: list[float] = []
        self.episode_reward_total = 0.0
        self.raw_episode_reward_total = 0.0
        self.tracking_iae = 0.0
        self.base_tracking_iae = 0.0
        self.tracking_itae = 0.0
        self.base_tracking_itae = 0.0
        self.initial_error_deg = self.tracking_error_vector_deg(self.vehicle_state)
        self.base_initial_error_deg = self.tracking_error_vector_deg(self.base_vehicle_state)
        self.max_overshoot_by_axis = np.zeros(3, dtype=np.float32)
        self.base_max_overshoot_by_axis = np.zeros(3, dtype=np.float32)
        self.history = {key: [] for key in self.history_columns()}

    @staticmethod
    def history_columns() -> list[str]:
        raise NotImplementedError

    def tracking_error_vector_deg(self, vehicle_state: Any) -> np.ndarray:
        return np.asarray(
            [
                float((self.reference.Alpha_Ref - vehicle_state.Alpha) * self.rad),
                float((self.reference.Beta_Ref - vehicle_state.Beta) * self.rad),
                float((self.reference.Mu_Ref - vehicle_state.Mu) * self.rad),
            ],
            dtype=np.float32,
        )

    def compute_tracking_error_norm(self, vehicle_state: Any) -> float:
        e_alpha, e_beta, e_mu = self.tracking_error_vector_deg(vehicle_state)
        return float(math.sqrt((float(e_alpha) / 8.0) ** 2 + (float(e_beta) / 3.0) ** 2 + (float(e_mu) / 6.0) ** 2))

    def tracking_error_sum_deg(self, vehicle_state: Any) -> float:
        return float(np.sum(np.abs(self.tracking_error_vector_deg(vehicle_state))))

    def inside_success_band(self, vehicle_state: Any) -> bool:
        e_alpha, e_beta, e_mu = np.abs(self.tracking_error_vector_deg(vehicle_state))
        alpha_limit, beta_limit, mu_limit = self.success_band_deg
        return bool(e_alpha < alpha_limit and e_beta < beta_limit and e_mu < mu_limit)

    def _update_integral_metrics(self, rl_cost: float, base_cost: float) -> None:
        dt = self.time_config.control_dt
        time = self.vehicle_state.Time
        self.tracking_iae += rl_cost * dt
        self.base_tracking_iae += base_cost * dt
        self.tracking_itae += rl_cost * time * dt
        self.base_tracking_itae += base_cost * time * dt
        err_abs = np.abs(self.tracking_error_vector_deg(self.vehicle_state)) - np.abs(self.initial_error_deg)
        base_err_abs = np.abs(self.tracking_error_vector_deg(self.base_vehicle_state)) - np.abs(self.base_initial_error_deg)
        self.max_overshoot_by_axis = np.maximum(self.max_overshoot_by_axis, np.maximum(err_abs, 0.0))
        self.base_max_overshoot_by_axis = np.maximum(self.base_max_overshoot_by_axis, np.maximum(base_err_abs, 0.0))

    def _maybe_save_abnormal_episode(self) -> None:
        if not self.save_abnormal_episodes or self.results_dir is None or self.abnormal_episode_saved:
            return
        if not self._is_abnormal_episode():
            return
        abnormal_dir = Path(self.results_dir) / "abnormal_episodes"
        abnormal_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.history).to_csv(abnormal_dir / f"episode_{self.current_episode_index:05d}_trajectory.csv", index=False)
        self.abnormal_episode_saved = True

    def _is_abnormal_episode(self) -> bool:
        raise NotImplementedError


__all__ = ["BaseHSVControlEnv"]
