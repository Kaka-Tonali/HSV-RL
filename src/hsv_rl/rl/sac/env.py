from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from hsv_rl.control.allocation import ControlAllocator
from hsv_rl.control.config import DEFAULT_PARAM_SCALES, controller_parameters_from_state
from hsv_rl.core.command import ReferenceCommand
from hsv_rl.simulation.config import TimeConfig
from hsv_rl.simulation.scenario import create_controller_state, create_vehicle_params, create_vehicle_state
from hsv_rl.simulation.stepper import SimulationStepper


@dataclass
class SACRewardConfig:
    error_penalty_weight: float = 0.7
    progress_weight: float = 5.0
    control_effort_weight: float = 0.08
    delta_rate_weight: float = 0.02
    saturation_penalty: float = 0.15
    hold_bonus_per_step: float = 0.28
    failure_penalty: float = 8.0
    task_scale_floor: float = 0.3
    delta_rate_ref_deg_s: float = 600.0
    step_reward_min: float = -10.0
    step_reward_max: float = 3.0


@dataclass
class SACEpisodeMetrics:
    total_reward: float = 0.0
    raw_total_reward: float = 0.0
    tracking_error_mean: float = 0.0
    base_tracking_error_mean: float = 0.0
    rl_cost_mean: float = 0.0
    base_cost_mean: float = 0.0
    tracking_iae: float = 0.0
    base_tracking_iae: float = 0.0
    tracking_itae: float = 0.0
    base_tracking_itae: float = 0.0
    overshoot_deg: float = 0.0
    base_overshoot_deg: float = 0.0
    control_effort_mean: float = 0.0
    delta_rate_mean: float = 0.0
    saturation_rate: float = 0.0
    success: bool = False
    diverged: bool = False
    terminated_early: bool = False
    convergence_time: float | None = None
    done_reason: str = ""
    abnormal: bool = False


class SACControlEnv:
    def __init__(
        self,
        max_rl_steps: int = 200,
        deterministic: bool = False,
        time_config: TimeConfig | None = None,
        delta_limit_deg: float = 30.0,
        action_smoothing: float = 0.0,
        scenario_mode: Literal["fixed", "stage1", "stage2"] = "stage2",
        results_dir: str | None = None,
        save_abnormal_episodes: bool = True,
        reward_config: SACRewardConfig | None = None,
        terminate_on_success: bool = True,
    ) -> None:
        self.time_config = time_config or TimeConfig()
        self.max_rl_steps = int(max_rl_steps)
        self.deterministic = deterministic
        self.delta_limit_deg = float(delta_limit_deg)
        self.delta_limit_rad = np.deg2rad(self.delta_limit_deg)
        self.action_smoothing = float(np.clip(action_smoothing, 0.0, 0.99))
        self.scenario_mode = scenario_mode
        self.results_dir = results_dir
        self.save_abnormal_episodes = save_abnormal_episodes
        self.reward_config = reward_config or SACRewardConfig()
        self.terminate_on_success = terminate_on_success

        self.rad = 57.2958
        self.rl_decision_interval = max(1, int(round(self.time_config.rl_dt / self.time_config.control_dt)))
        self.stable_hold_required = 300
        self.abnormal_done_reasons = {"numerical_stop", "state_limit", "allocator_failure"}
        self.abnormal_config = {"raw_reward_min": -1000.0, "tracking_error_max": 100.0}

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
        self.reset()

    def _build_stepper(self, vehicle_params):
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

    def _generate_stage1_scenario(self) -> tuple[float, float, float, float, float, float]:
        return (
            8.0,
            0.0,
            4.0,
            float(np.random.uniform(0.0, 2.0)),
            float(np.random.uniform(-1.0, 1.0)),
            float(np.random.uniform(0.0, 1.5)),
        )

    def _generate_stage2_scenario(self) -> tuple[float, float, float, float, float, float]:
        return (
            float(np.random.uniform(6.0, 9.0)),
            0.0,
            float(np.random.uniform(5.0, 6.0)),
            float(np.random.uniform(0.0, 3.0)),
            float(np.random.uniform(-2.0, 2.0)),
            float(np.random.uniform(0.0, 2.0)),
        )

    def _generate_random_scenario(self) -> tuple[float, float, float, float, float, float]:
        if self.scenario_mode == "fixed":
            return self._deterministic_scenario()
        if self.scenario_mode == "stage1":
            return self._generate_stage1_scenario()
        return self._generate_stage2_scenario()

    def reset(
        self,
        episode_index: int = 0,
        scenario_override: tuple[float, float, float, float, float, float] | None = None,
    ) -> np.ndarray:
        self.current_episode_index = episode_index
        self.rl_step_count = 0
        self.sim_step_count = 0
        self.stable_hold_count = 0
        self.done_reason: str | None = None
        self.base_done = False
        self.base_done_reason: str | None = None
        self.success_step_index: int | None = None
        self.abnormal_episode_saved = False
        self.last_action = np.zeros(3, dtype=np.float32)
        self.last_deltas_rad = np.zeros(3, dtype=np.float64)
        self.last_delta_rate_deg_s = np.zeros(3, dtype=np.float64)

        scenario = scenario_override or (self._deterministic_scenario() if self.deterministic else self._generate_random_scenario())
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

        self.prev_e_Alpha = self.reference.Alpha_Ref - self.vehicle_state.Alpha
        self.prev_e_Beta = self.reference.Beta_Ref - self.vehicle_state.Beta
        self.prev_e_Mu = self.reference.Mu_Ref - self.vehicle_state.Mu
        self.prev_error_norm = self.compute_tracking_error_norm(self.vehicle_state)
        self.initial_error_norm = self.prev_error_norm
        self.reward_task_scale = max(self.initial_error_norm, self.reward_config.task_scale_floor)

        self.tracking_errors: list[float] = []
        self.base_tracking_errors: list[float] = []
        self.rl_costs: list[float] = []
        self.base_costs: list[float] = []
        self.control_efforts: list[float] = []
        self.delta_rates: list[float] = []
        self.saturation_flags: list[float] = []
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
        return self.get_state()

    @staticmethod
    def history_columns() -> list[str]:
        return [
            "time",
            "Alpha",
            "Beta",
            "Mu",
            "base_Alpha",
            "base_Beta",
            "base_Mu",
            "Alpha_Ref",
            "Beta_Ref",
            "Mu_Ref",
            "e_Alpha",
            "e_Beta",
            "e_Mu",
            "base_e_Alpha",
            "base_e_Beta",
            "base_e_Mu",
            "delta_e",
            "delta_a",
            "delta_r",
            "base_delta_e",
            "base_delta_a",
            "base_delta_r",
            "p",
            "q",
            "r",
            "Ma",
            "rho",
            "q_bar",
            "M_actual_x",
            "M_actual_y",
            "M_actual_z",
            "action_0",
            "action_1",
            "action_2",
            "delta_rate",
            "control_effort",
            "saturated",
            "reward",
            "raw_reward",
            "rl_cost",
            "base_cost",
            "done_reason",
        ]

    def get_state(self) -> np.ndarray:
        e_alpha = self.reference.Alpha_Ref - self.vehicle_state.Alpha
        e_beta = self.reference.Beta_Ref - self.vehicle_state.Beta
        e_mu = self.reference.Mu_Ref - self.vehicle_state.Mu
        dt = self.time_config.rl_dt
        if self.rl_step_count == 0:
            de_alpha = de_beta = de_mu = 0.0
        else:
            de_alpha = (e_alpha - self.prev_e_Alpha) / dt
            de_beta = (e_beta - self.prev_e_Beta) / dt
            de_mu = (e_mu - self.prev_e_Mu) / dt
        self.prev_e_Alpha = e_alpha
        self.prev_e_Beta = e_beta
        self.prev_e_Mu = e_mu

        values = [
            np.clip(e_alpha * self.rad / 20.0, -1.0, 1.0),
            np.clip(e_beta * self.rad / 8.0, -1.0, 1.0),
            np.clip(e_mu * self.rad / 15.0, -1.0, 1.0),
            np.clip(de_alpha * self.rad / 20.0, -1.0, 1.0),
            np.clip(de_beta * self.rad / 10.0, -1.0, 1.0),
            np.clip(de_mu * self.rad / 20.0, -1.0, 1.0),
            np.clip(self.reference.Alpha_Ref * self.rad / 15.0, -1.0, 1.0),
            np.clip(self.reference.Beta_Ref * self.rad / 8.0, -1.0, 1.0),
            np.clip(self.reference.Mu_Ref * self.rad / 15.0, -1.0, 1.0),
            np.clip(self.vehicle_state.Alpha * self.rad / 20.0, -1.0, 1.0),
            np.clip(self.vehicle_state.Beta * self.rad / 8.0, -1.0, 1.0),
            np.clip(self.vehicle_state.Mu * self.rad / 30.0, -1.0, 1.0),
            np.clip(float(self.vehicle_state.p) / 1.2, -1.0, 1.0),
            np.clip(float(self.vehicle_state.q) / 1.2, -1.0, 1.0),
            np.clip(float(self.vehicle_state.r) / 1.2, -1.0, 1.0),
            np.clip((float(self.vehicle_state.V) - 5000.0) / 1000.0, -1.0, 1.0),
            np.clip((float(self.vehicle_state.Z) - 45000.0) / 5000.0, -1.0, 1.0),
            np.clip((float(self.vehicle_state.Ma) - 15.0) / 10.0, -1.0, 1.0),
            np.clip(self.last_deltas_rad[0] / self.delta_limit_rad, -1.0, 1.0),
            np.clip(self.last_deltas_rad[1] / self.delta_limit_rad, -1.0, 1.0),
            np.clip(self.last_deltas_rad[2] / self.delta_limit_rad, -1.0, 1.0),
            np.clip(self.vehicle_state.Time / max(self.time_config.duration, self.time_config.rl_dt), 0.0, 1.0),
        ]
        return np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)

    def tracking_error_vector_deg(self, vehicle_state) -> np.ndarray:
        return np.asarray(
            [
                float((self.reference.Alpha_Ref - vehicle_state.Alpha) * self.rad),
                float((self.reference.Beta_Ref - vehicle_state.Beta) * self.rad),
                float((self.reference.Mu_Ref - vehicle_state.Mu) * self.rad),
            ],
            dtype=np.float32,
        )

    def compute_tracking_error_norm(self, vehicle_state) -> float:
        e_alpha, e_beta, e_mu = self.tracking_error_vector_deg(vehicle_state)
        return float(math.sqrt((float(e_alpha) / 8.0) ** 2 + (float(e_beta) / 3.0) ** 2 + (float(e_mu) / 6.0) ** 2))

    def tracking_error_sum_deg(self, vehicle_state) -> float:
        return float(np.sum(np.abs(self.tracking_error_vector_deg(vehicle_state))))

    def control_effort(self) -> float:
        return float(np.sum(np.abs(self.last_deltas_rad)))

    def is_saturated(self) -> bool:
        return bool(np.any(np.abs(self.last_deltas_rad) > 0.95 * self.delta_limit_rad))

    def inside_success_band(self, vehicle_state) -> bool:
        e_alpha, e_beta, e_mu = np.abs(self.tracking_error_vector_deg(vehicle_state))
        return bool(e_alpha < 0.1 and e_beta < 0.05 and e_mu < 0.1)

    def _compute_reward(
        self,
        rl_cost: float,
        prev_error_norm: float,
        saturated: bool,
        inside_success_band: bool,
        delta_rate_deg_s: float,
        done_reason: str | None,
    ) -> float:
        cfg = self.reward_config
        task_scale = max(self.reward_task_scale, cfg.task_scale_floor)
        normalized_error = rl_cost / task_scale
        normalized_progress = (prev_error_norm - rl_cost) / task_scale
        control_effort = self.control_effort() / (3.0 * self.delta_limit_rad)
        rate_effort = delta_rate_deg_s / cfg.delta_rate_ref_deg_s
        reward = -cfg.error_penalty_weight * normalized_error
        reward += cfg.progress_weight * normalized_progress
        reward -= cfg.control_effort_weight * control_effort
        reward -= cfg.delta_rate_weight * rate_effort
        if saturated:
            reward -= cfg.saturation_penalty
        if inside_success_band:
            reward += cfg.hold_bonus_per_step
        if done_reason in self.abnormal_done_reasons:
            reward -= cfg.failure_penalty
        return float(reward)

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

    def _record_history(self, reward: float, raw_reward: float, rl_cost: float, base_cost: float, delta_rate: float) -> None:
        e = self.tracking_error_vector_deg(self.vehicle_state)
        be = self.tracking_error_vector_deg(self.base_vehicle_state)
        actual_moment = np.asarray(self.controller_state.Err[:, 1], dtype=np.float64)
        rho = float(getattr(self.vehicle_state, "rho", 0.0))
        velocity = float(getattr(self.vehicle_state, "V", 0.0))
        row = {
            "time": self.vehicle_state.Time,
            "Alpha": self.vehicle_state.Alpha * self.rad,
            "Beta": self.vehicle_state.Beta * self.rad,
            "Mu": self.vehicle_state.Mu * self.rad,
            "base_Alpha": self.base_vehicle_state.Alpha * self.rad,
            "base_Beta": self.base_vehicle_state.Beta * self.rad,
            "base_Mu": self.base_vehicle_state.Mu * self.rad,
            "Alpha_Ref": self.reference.Alpha_Ref * self.rad,
            "Beta_Ref": self.reference.Beta_Ref * self.rad,
            "Mu_Ref": self.reference.Mu_Ref * self.rad,
            "e_Alpha": e[0],
            "e_Beta": e[1],
            "e_Mu": e[2],
            "base_e_Alpha": be[0],
            "base_e_Beta": be[1],
            "base_e_Mu": be[2],
            "delta_e": self.controller_state.delta_e_deg,
            "delta_a": self.controller_state.delta_a_deg,
            "delta_r": self.controller_state.delta_r_deg,
            "base_delta_e": getattr(self.base_controller_state, "delta_e_deg", 0.0),
            "base_delta_a": getattr(self.base_controller_state, "delta_a_deg", 0.0),
            "base_delta_r": getattr(self.base_controller_state, "delta_r_deg", 0.0),
            "p": float(np.asarray(getattr(self.vehicle_state, "p", 0.0)).squeeze()),
            "q": float(np.asarray(getattr(self.vehicle_state, "q", 0.0)).squeeze()),
            "r": float(np.asarray(getattr(self.vehicle_state, "r", 0.0)).squeeze()),
            "Ma": float(getattr(self.vehicle_state, "Ma", 0.0)),
            "rho": rho,
            "q_bar": 0.5 * rho * velocity**2,
            "M_actual_x": actual_moment[0],
            "M_actual_y": actual_moment[1],
            "M_actual_z": actual_moment[2],
            "action_0": self.last_action[0],
            "action_1": self.last_action[1],
            "action_2": self.last_action[2],
            "delta_rate": delta_rate,
            "control_effort": self.control_effort(),
            "saturated": float(self.is_saturated()),
            "reward": reward,
            "raw_reward": raw_reward,
            "rl_cost": rl_cost,
            "base_cost": base_cost,
            "done_reason": self.done_reason or "",
        }
        for key in self.history:
            self.history[key].append(row[key])

    def _is_abnormal_episode(self) -> bool:
        raw_reward_bad = self.raw_episode_reward_total < self.abnormal_config["raw_reward_min"]
        tracking_bad = bool(self.tracking_errors and max(self.tracking_errors) > self.abnormal_config["tracking_error_max"])
        done_bad = self.done_reason in self.abnormal_done_reasons
        return bool(raw_reward_bad or tracking_bad or done_bad)

    def _maybe_save_abnormal_episode(self) -> None:
        if not self.save_abnormal_episodes or self.results_dir is None or self.abnormal_episode_saved:
            return
        if not self._is_abnormal_episode():
            return
        abnormal_dir = Path(self.results_dir) / "abnormal_episodes"
        abnormal_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.history).to_csv(abnormal_dir / f"episode_{self.current_episode_index:05d}_trajectory.csv", index=False)
        self.abnormal_episode_saved = True

    def _build_info(self, reward: float, raw_reward: float) -> dict[str, float | bool | str | np.ndarray]:
        tracking_error = self.tracking_error_vector_deg(self.vehicle_state)
        return {
            "deltas_deg": np.rad2deg(self.last_deltas_rad).astype(np.float32),
            "actual_moment": np.asarray(self.controller_state.Err[:, 1], dtype=np.float32),
            "tracking_error_deg": tracking_error,
            "control_effort": self.control_effort(),
            "delta_rate": float(np.mean(np.abs(self.last_delta_rate_deg_s))),
            "done_reason": self.done_reason or "",
            "saturated": self.is_saturated(),
            "success": self.done_reason == "success",
            "reward": float(reward),
            "raw_reward": float(raw_reward),
        }

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        action_array = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_array.size < 3:
            action_array = np.pad(action_array, (0, 3 - action_array.size), constant_values=0.0)
        clipped_action = np.clip(action_array[:3], -1.0, 1.0).astype(np.float32)
        target_deltas_rad = clipped_action.astype(np.float64) * self.delta_limit_rad
        prev_deltas_rad = self.last_deltas_rad.copy()
        if self.action_smoothing > 0.0:
            applied_deltas_rad = self.action_smoothing * prev_deltas_rad + (1.0 - self.action_smoothing) * target_deltas_rad
        else:
            applied_deltas_rad = target_deltas_rad
        applied_deltas_rad = np.clip(applied_deltas_rad, -self.delta_limit_rad, self.delta_limit_rad)
        self.last_action = np.clip(applied_deltas_rad / self.delta_limit_rad, -1.0, 1.0).astype(np.float32)
        self.last_deltas_rad = applied_deltas_rad
        self.last_delta_rate_deg_s = np.rad2deg((applied_deltas_rad - prev_deltas_rad) / self.time_config.rl_dt)
        delta_rate_scalar = float(np.mean(np.abs(self.last_delta_rate_deg_s)))

        base_controller_params = controller_parameters_from_state(DEFAULT_PARAM_SCALES)
        accumulated_reward = 0.0
        accumulated_raw_reward = 0.0
        done = False
        for _ in range(self.rl_decision_interval):
            result = self.stepper.direct_surface_step(self.vehicle_state, self.controller_state, applied_deltas_rad)
            self.vehicle_state = result.vehicle_state
            self.controller_state = result.controller_state
            self.done_reason = result.done_reason or self.done_reason
            done = result.done

            if not self.base_done:
                base_result = self.base_stepper.control_step(
                    self.base_vehicle_state,
                    self.base_controller_state,
                    self.reference,
                    base_controller_params,
                )
                self.base_vehicle_state = base_result.vehicle_state
                self.base_controller_state = base_result.controller_state
                if base_result.done:
                    self.base_done = True
                    self.base_done_reason = base_result.done_reason

            rl_cost = self.compute_tracking_error_norm(self.vehicle_state)
            base_cost = self.compute_tracking_error_norm(self.base_vehicle_state)
            raw_reward = self._compute_reward(
                rl_cost=rl_cost,
                prev_error_norm=self.prev_error_norm,
                saturated=self.is_saturated(),
                inside_success_band=self.inside_success_band(self.vehicle_state),
                delta_rate_deg_s=delta_rate_scalar,
                done_reason=self.done_reason,
            )
            reward = float(np.clip(raw_reward, self.reward_config.step_reward_min, self.reward_config.step_reward_max))
            self.prev_error_norm = rl_cost
            accumulated_reward += reward
            accumulated_raw_reward += raw_reward
            self.episode_reward_total += reward
            self.raw_episode_reward_total += raw_reward
            self.tracking_errors.append(self.tracking_error_sum_deg(self.vehicle_state))
            self.base_tracking_errors.append(self.tracking_error_sum_deg(self.base_vehicle_state))
            self.rl_costs.append(rl_cost)
            self.base_costs.append(base_cost)
            self.control_efforts.append(self.control_effort())
            self.delta_rates.append(delta_rate_scalar)
            self.saturation_flags.append(float(self.is_saturated()))
            self._update_integral_metrics(rl_cost, base_cost)
            self._record_history(reward, raw_reward, rl_cost, base_cost, delta_rate_scalar)
            self.sim_step_count += 1

            if self.inside_success_band(self.vehicle_state):
                self.stable_hold_count += 1
                if self.success_step_index is None:
                    self.success_step_index = self.sim_step_count
            else:
                self.stable_hold_count = 0
            if self.stable_hold_count >= self.stable_hold_required:
                self.done_reason = "success"
                if self.terminate_on_success:
                    done = True
            if done:
                break

        self.rl_step_count += 1
        if not done and self.rl_step_count >= self.max_rl_steps:
            done = True
            if self.done_reason != "success":
                self.done_reason = "time_limit"
        if done and self.history.get("done_reason"):
            self.history["done_reason"][-1] = self.done_reason or ""
            self._maybe_save_abnormal_episode()
        next_state = self.get_state()
        step_reward = float(accumulated_reward / max(1, self.rl_decision_interval))
        raw_step_reward = float(accumulated_raw_reward / max(1, self.rl_decision_interval))
        info = self._build_info(step_reward, raw_step_reward)
        return next_state, step_reward, done, info

    def get_episode_metrics(self) -> SACEpisodeMetrics:
        success = self.success_step_index is not None or self.done_reason == "success"
        diverged = self.done_reason not in (None, "", "time_limit", "success")
        convergence_time = self.success_step_index * self.time_config.control_dt if self.success_step_index is not None else None
        return SACEpisodeMetrics(
            total_reward=float(self.episode_reward_total),
            raw_total_reward=float(self.raw_episode_reward_total),
            tracking_error_mean=float(np.mean(self.tracking_errors)) if self.tracking_errors else 0.0,
            base_tracking_error_mean=float(np.mean(self.base_tracking_errors)) if self.base_tracking_errors else 0.0,
            rl_cost_mean=float(np.mean(self.rl_costs)) if self.rl_costs else 0.0,
            base_cost_mean=float(np.mean(self.base_costs)) if self.base_costs else 0.0,
            tracking_iae=float(self.tracking_iae),
            base_tracking_iae=float(self.base_tracking_iae),
            tracking_itae=float(self.tracking_itae),
            base_tracking_itae=float(self.base_tracking_itae),
            overshoot_deg=float(np.sum(self.max_overshoot_by_axis)),
            base_overshoot_deg=float(np.sum(self.base_max_overshoot_by_axis)),
            control_effort_mean=float(np.mean(self.control_efforts)) if self.control_efforts else 0.0,
            delta_rate_mean=float(np.mean(self.delta_rates)) if self.delta_rates else 0.0,
            saturation_rate=float(np.mean(self.saturation_flags)) if self.saturation_flags else 0.0,
            success=success,
            diverged=diverged,
            terminated_early=self.done_reason not in (None, "", "time_limit"),
            convergence_time=convergence_time,
            done_reason=self.done_reason or "",
            abnormal=self._is_abnormal_episode(),
        )
