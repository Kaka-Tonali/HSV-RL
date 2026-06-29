"""Residual-TD3 CPU environment built on the SMC baseline controller."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from hsv_rl.control.config import DEFAULT_PARAM_SCALES, controller_parameters_from_state
from hsv_rl.rl.sac.env import SACEpisodeMetrics, SACControlEnv, SACRewardConfig, ScenarioMode
from hsv_rl.simulation.scenario import create_controller_state


@dataclass
class TD3EpisodeMetrics(SACEpisodeMetrics):
    residual_norm_mean: float = 0.0
    residual_norm_max: float = 0.0
    delta_smc_norm_mean: float = 0.0
    residual_to_smc_ratio_mean: float = 0.0
    lambda_residual_mean: float = 0.0


class ResidualTD3ControlEnv(SACControlEnv):
    """Single-env residual controller: SMC baseline plus TD3 surface residual."""

    def __init__(
        self,
        max_rl_steps: int = 200,
        deterministic: bool = False,
        delta_limit_deg: float = 30.0,
        residual_limit_deg: Sequence[float] | float = (10.0, 10.0, 10.0),
        fixed_lambda: float = 1.0,
        include_smc_delta_in_obs: bool = True,
        residual_penalty_weight: float = 0.0,
        action_smoothing: float = 0.0,
        use_actuator_model: bool = True,
        actuator_tau: float = 0.08,
        delta_rate_limit_deg_s: float = 180.0,
        success_delta_rate_limit_deg_s: float = 30.0,
        scenario_mode: ScenarioMode = "stage2",
        results_dir: str | None = None,
        save_abnormal_episodes: bool = True,
        reward_config: SACRewardConfig | None = None,
        terminate_on_success: bool = True,
    ) -> None:
        residual_limit = np.asarray(residual_limit_deg, dtype=np.float64)
        if residual_limit.ndim == 0:
            residual_limit = np.full(3, float(residual_limit), dtype=np.float64)
        if residual_limit.size != 3:
            raise ValueError("residual_limit_deg must be a scalar or length-3 sequence")
        self.residual_limit_deg = residual_limit.astype(np.float64)
        self.residual_limit_rad = np.deg2rad(self.residual_limit_deg)
        self.fixed_lambda = float(fixed_lambda)
        self.include_smc_delta_in_obs = bool(include_smc_delta_in_obs)
        self.residual_penalty_weight = float(max(residual_penalty_weight, 0.0))
        self.smc_controller_state = create_controller_state()
        self.pending_delta_smc_rad = np.zeros(3, dtype=np.float64)
        self.pending_smc_controller_state = create_controller_state()
        self.last_delta_smc_rad = np.zeros(3, dtype=np.float64)
        self.last_delta_residual_rad = np.zeros(3, dtype=np.float64)
        self.last_delta_cmd_rad = np.zeros(3, dtype=np.float64)
        self.last_lambda_residual = self.fixed_lambda
        self.last_residual_norm = 0.0
        self.last_delta_smc_norm = 0.0
        self.last_residual_to_smc_ratio = 0.0
        super().__init__(
            max_rl_steps=max_rl_steps,
            deterministic=deterministic,
            delta_limit_deg=delta_limit_deg,
            action_smoothing=action_smoothing,
            use_actuator_model=use_actuator_model,
            actuator_tau=actuator_tau,
            delta_rate_limit_deg_s=delta_rate_limit_deg_s,
            success_delta_rate_limit_deg_s=success_delta_rate_limit_deg_s,
            scenario_mode=scenario_mode,
            results_dir=results_dir,
            save_abnormal_episodes=save_abnormal_episodes,
            reward_config=reward_config,
            terminate_on_success=terminate_on_success,
        )

    @staticmethod
    def history_columns() -> list[str]:
        return SACControlEnv.history_columns() + [
            "delta_smc_e",
            "delta_smc_a",
            "delta_smc_r",
            "delta_residual_e",
            "delta_residual_a",
            "delta_residual_r",
            "delta_cmd_e",
            "delta_cmd_a",
            "delta_cmd_r",
            "delta_exec_e",
            "delta_exec_a",
            "delta_exec_r",
            "residual_norm",
            "delta_smc_norm",
            "residual_to_smc_ratio",
            "lambda_residual",
        ]

    def reset(
        self,
        episode_index: int = 0,
        scenario_override: tuple[float, float, float, float, float, float] | None = None,
    ) -> np.ndarray:
        self.pending_delta_smc_rad = np.zeros(3, dtype=np.float64)
        state = super().reset(episode_index=episode_index, scenario_override=scenario_override)
        del state
        self.smc_controller_state = create_controller_state()
        self.pending_delta_smc_rad, self.pending_smc_controller_state = self._preview_smc_delta()
        self.last_delta_smc_rad = self.pending_delta_smc_rad.copy()
        self.last_delta_residual_rad = np.zeros(3, dtype=np.float64)
        self.last_delta_cmd_rad = self.pending_delta_smc_rad.copy()
        self.last_lambda_residual = self.fixed_lambda
        self.residual_norms: list[float] = []
        self.delta_smc_norms: list[float] = []
        self.residual_to_smc_ratios: list[float] = []
        self.lambda_residuals: list[float] = []
        return self.get_state()

    def get_state(self) -> np.ndarray:
        state = super().get_state()
        if not self.include_smc_delta_in_obs:
            return state
        smc_delta = np.clip(self.pending_delta_smc_rad / self.delta_limit_rad, -1.0, 1.0).astype(np.float32)
        return np.concatenate((state, smc_delta), dtype=np.float32)

    def _preview_smc_delta(self) -> tuple[np.ndarray, object]:
        controller_state = copy.deepcopy(self.smc_controller_state)
        controller_state.current_deltas_rad = self.last_deltas_rad.copy()
        params = controller_parameters_from_state(DEFAULT_PARAM_SCALES)
        next_controller_state = self.stepper.controller.update(
            self.vehicle_state,
            controller_state,
            self.vehicle_params,
            self.stepper.allocator,
            params,
            self.reference.Alpha_Ref,
            self.reference.Beta_Ref,
            self.reference.Mu_Ref,
        )
        return np.asarray(next_controller_state.current_deltas_rad, dtype=np.float64).reshape(3), next_controller_state

    def _apply_actuator_and_limits(self, delta_cmd_rad: np.ndarray) -> tuple[np.ndarray, float]:
        prev_deltas_rad = self.last_deltas_rad.copy()
        if self.use_actuator_model:
            max_delta_change = self.delta_rate_limit_rad_s * self.time_config.rl_dt
            delta_next = prev_deltas_rad + (self.time_config.rl_dt / self.actuator_tau) * (delta_cmd_rad - prev_deltas_rad)
            delta_change = np.clip(delta_next - prev_deltas_rad, -max_delta_change, max_delta_change)
            applied_deltas_rad = prev_deltas_rad + delta_change
        elif self.action_smoothing > 0.0:
            applied_deltas_rad = self.action_smoothing * prev_deltas_rad + (1.0 - self.action_smoothing) * delta_cmd_rad
        else:
            applied_deltas_rad = delta_cmd_rad
        applied_deltas_rad = np.clip(applied_deltas_rad, -self.delta_limit_rad, self.delta_limit_rad)
        self.last_deltas_rad = applied_deltas_rad
        self.last_delta_rate_deg_s = np.rad2deg((applied_deltas_rad - prev_deltas_rad) / self.time_config.rl_dt)
        return applied_deltas_rad, float(np.mean(np.abs(self.last_delta_rate_deg_s)))

    def _update_residual_logs(self, delta_smc: np.ndarray, residual_delta: np.ndarray, delta_cmd: np.ndarray, applied_delta: np.ndarray) -> None:
        self.last_delta_smc_rad = delta_smc.astype(np.float64)
        self.last_delta_residual_rad = residual_delta.astype(np.float64)
        self.last_delta_cmd_rad = delta_cmd.astype(np.float64)
        self.last_action = np.clip(residual_delta / np.maximum(self.residual_limit_rad, 1e-12), -1.0, 1.0).astype(np.float32)
        self.last_residual_norm = float(np.linalg.norm(residual_delta))
        self.last_delta_smc_norm = float(np.linalg.norm(delta_smc))
        self.last_residual_to_smc_ratio = float(self.last_residual_norm / (self.last_delta_smc_norm + 1e-6))
        self.residual_norms.append(self.last_residual_norm)
        self.delta_smc_norms.append(self.last_delta_smc_norm)
        self.residual_to_smc_ratios.append(self.last_residual_to_smc_ratio)
        self.lambda_residuals.append(self.last_lambda_residual)
        self.controller_state.current_deltas_rad = applied_delta
        self.controller_state.delta_e_deg, self.controller_state.delta_a_deg, self.controller_state.delta_r_deg = np.rad2deg(applied_delta)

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
            "delta_smc_e": np.rad2deg(self.last_delta_smc_rad[0]),
            "delta_smc_a": np.rad2deg(self.last_delta_smc_rad[1]),
            "delta_smc_r": np.rad2deg(self.last_delta_smc_rad[2]),
            "delta_residual_e": np.rad2deg(self.last_delta_residual_rad[0]),
            "delta_residual_a": np.rad2deg(self.last_delta_residual_rad[1]),
            "delta_residual_r": np.rad2deg(self.last_delta_residual_rad[2]),
            "delta_cmd_e": np.rad2deg(self.last_delta_cmd_rad[0]),
            "delta_cmd_a": np.rad2deg(self.last_delta_cmd_rad[1]),
            "delta_cmd_r": np.rad2deg(self.last_delta_cmd_rad[2]),
            "delta_exec_e": np.rad2deg(self.last_deltas_rad[0]),
            "delta_exec_a": np.rad2deg(self.last_deltas_rad[1]),
            "delta_exec_r": np.rad2deg(self.last_deltas_rad[2]),
            "residual_norm": self.last_residual_norm,
            "delta_smc_norm": self.last_delta_smc_norm,
            "residual_to_smc_ratio": self.last_residual_to_smc_ratio,
            "lambda_residual": self.last_lambda_residual,
        }
        for key in self.history:
            self.history[key].append(row[key])

    def _build_info(self, reward: float, raw_reward: float) -> dict[str, float | bool | str | np.ndarray]:
        info = super()._build_info(reward, raw_reward)
        info.update(
            {
                "delta_smc_deg": np.rad2deg(self.last_delta_smc_rad).astype(np.float32),
                "delta_residual_deg": np.rad2deg(self.last_delta_residual_rad).astype(np.float32),
                "delta_cmd_deg": np.rad2deg(self.last_delta_cmd_rad).astype(np.float32),
                "delta_exec_deg": np.rad2deg(self.last_deltas_rad).astype(np.float32),
                "residual_norm": self.last_residual_norm,
                "delta_smc_norm": self.last_delta_smc_norm,
                "residual_to_smc_ratio": self.last_residual_to_smc_ratio,
                "lambda_residual": self.last_lambda_residual,
            }
        )
        return info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        action_array = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_array.size < 3:
            action_array = np.pad(action_array, (0, 3 - action_array.size), constant_values=0.0)
        clipped_action = np.clip(action_array[:3], -1.0, 1.0).astype(np.float32)
        residual_delta_rad = clipped_action.astype(np.float64) * self.residual_limit_rad
        self.last_lambda_residual = self.fixed_lambda

        base_controller_params = controller_parameters_from_state(DEFAULT_PARAM_SCALES)
        accumulated_reward = 0.0
        accumulated_raw_reward = 0.0
        done = False
        first_control_update = True
        for _ in range(self.rl_decision_interval):
            if first_control_update:
                delta_smc_rad = self.pending_delta_smc_rad.copy()
                smc_state_after = copy.deepcopy(self.pending_smc_controller_state)
                first_control_update = False
            else:
                delta_smc_rad, smc_state_after = self._preview_smc_delta()
            delta_cmd_rad = delta_smc_rad + self.last_lambda_residual * residual_delta_rad
            applied_deltas_rad, delta_rate_scalar = self._apply_actuator_and_limits(delta_cmd_rad)
            self._update_residual_logs(delta_smc_rad, residual_delta_rad, delta_cmd_rad, applied_deltas_rad)

            result = self.stepper.direct_surface_step(self.vehicle_state, self.controller_state, applied_deltas_rad)
            self.vehicle_state = result.vehicle_state
            self.controller_state = result.controller_state
            self.done_reason = result.done_reason or self.done_reason
            done = result.done
            self.smc_controller_state = smc_state_after
            self.smc_controller_state.current_deltas_rad = applied_deltas_rad.copy()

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
            inside_band = self.inside_success_band(self.vehicle_state)
            raw_reward = self._compute_reward(
                rl_cost=rl_cost,
                prev_error_norm=self.prev_error_norm,
                saturated=self.is_saturated(),
                inside_success_band=inside_band,
                inside_hold_gate=self.inside_hold_gate(self.vehicle_state),
                delta_rate_deg_s=delta_rate_scalar,
                done_reason=self.done_reason,
            )
            raw_reward -= self.residual_penalty_weight * self.last_residual_norm**2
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

            success_allowed = self._success_allowed()
            inside_success_gate = success_allowed and inside_band and self.inside_success_delta_rate_gate()
            if inside_success_gate:
                self.stable_hold_count += 1
            else:
                self.stable_hold_count = 0
            if inside_success_gate and self.stable_hold_count >= self.stable_hold_required:
                if self.success_step_index is None:
                    self.success_step_index = self.sim_step_count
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
        if not done:
            self._apply_piecewise_switch()
            self.pending_delta_smc_rad, self.pending_smc_controller_state = self._preview_smc_delta()
        if done and self.history.get("done_reason"):
            self.history["done_reason"][-1] = self.done_reason or ""
            self._maybe_save_abnormal_episode()
        next_state = self.get_state()
        step_reward = float(accumulated_reward / max(1, self.rl_decision_interval))
        raw_step_reward = float(accumulated_raw_reward / max(1, self.rl_decision_interval))
        info = self._build_info(step_reward, raw_step_reward)
        return next_state, step_reward, done, info

    def get_episode_metrics(self) -> TD3EpisodeMetrics:
        base = super().get_episode_metrics()
        return TD3EpisodeMetrics(
            **base.__dict__,
            residual_norm_mean=float(np.mean(self.residual_norms)) if self.residual_norms else 0.0,
            residual_norm_max=float(np.max(self.residual_norms)) if self.residual_norms else 0.0,
            delta_smc_norm_mean=float(np.mean(self.delta_smc_norms)) if self.delta_smc_norms else 0.0,
            residual_to_smc_ratio_mean=float(np.mean(self.residual_to_smc_ratios)) if self.residual_to_smc_ratios else 0.0,
            lambda_residual_mean=float(np.mean(self.lambda_residuals)) if self.lambda_residuals else 0.0,
        )
