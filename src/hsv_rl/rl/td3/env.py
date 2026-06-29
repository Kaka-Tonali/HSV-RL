"""Residual-TD3 CPU environment built on the SMC baseline controller."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from hsv_rl.control.config import DEFAULT_PARAM_SCALES, controller_parameters_from_state
from hsv_rl.rl.base_env.direct_surface_env import (
    DirectSurfaceControlEnv,
    DirectSurfaceEpisodeMetrics,
    DirectSurfaceRewardConfig,
    ScenarioMode,
)
from hsv_rl.simulation.scenario import create_controller_state


@dataclass
class TD3EpisodeMetrics(DirectSurfaceEpisodeMetrics):
    residual_norm_mean: float = 0.0
    residual_norm_max: float = 0.0
    delta_smc_norm_mean: float = 0.0
    residual_to_smc_ratio_mean: float = 0.0
    lambda_residual_mean: float = 0.0


@dataclass
class TD3RewardConfig(DirectSurfaceRewardConfig):
    """TD3-facing reward config with room for residual-specific fields."""


@dataclass
class ResidualTD3StepContext:
    residual_delta_rad: np.ndarray
    is_first_control_update: bool = True


class ResidualTD3ControlEnv(DirectSurfaceControlEnv):
    """Single-env residual controller: SMC baseline plus TD3 surface residual."""

    reward_config_class = TD3RewardConfig
    episode_metrics_class = TD3EpisodeMetrics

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
        reward_config: TD3RewardConfig | None = None,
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

    @classmethod
    def extra_history_columns(cls) -> list[str]:
        return [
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

    def _prepare_policy_action(self, action: np.ndarray) -> ResidualTD3StepContext:
        clipped_action = self._clip_policy_action(action)
        self.last_lambda_residual = self.fixed_lambda
        return ResidualTD3StepContext(residual_delta_rad=clipped_action.astype(np.float64) * self.residual_limit_rad)

    def _apply_policy_action_for_control_step(
        self,
        action_context: ResidualTD3StepContext,
        is_first_control_step: bool,
    ) -> tuple[np.ndarray, float]:
        del is_first_control_step
        if action_context.is_first_control_update:
            delta_smc_rad = self.pending_delta_smc_rad.copy()
            smc_state_after = copy.deepcopy(self.pending_smc_controller_state)
            action_context.is_first_control_update = False
        else:
            delta_smc_rad, smc_state_after = self._preview_smc_delta()

        residual_delta_rad = action_context.residual_delta_rad
        delta_cmd_rad = delta_smc_rad + self.last_lambda_residual * residual_delta_rad
        applied_deltas_rad, delta_rate_scalar = self._apply_actuator_and_limits(delta_cmd_rad)
        self._update_residual_logs(delta_smc_rad, residual_delta_rad, delta_cmd_rad, applied_deltas_rad)
        self.smc_controller_state = smc_state_after
        self.smc_controller_state.current_deltas_rad = applied_deltas_rad.copy()
        return applied_deltas_rad, delta_rate_scalar

    def _adjust_raw_reward(self, raw_reward: float) -> float:
        return raw_reward - self.residual_penalty_weight * self.last_residual_norm**2

    def _after_policy_step(self, done: bool) -> None:
        if not done:
            self.pending_delta_smc_rad, self.pending_smc_controller_state = self._preview_smc_delta()

    def _extra_history_row(self) -> dict[str, float | str]:
        return {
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

    def _extra_info(self) -> dict[str, float | bool | str | np.ndarray]:
        return {
            "delta_smc_deg": np.rad2deg(self.last_delta_smc_rad).astype(np.float32),
            "delta_residual_deg": np.rad2deg(self.last_delta_residual_rad).astype(np.float32),
            "delta_cmd_deg": np.rad2deg(self.last_delta_cmd_rad).astype(np.float32),
            "delta_exec_deg": np.rad2deg(self.last_deltas_rad).astype(np.float32),
            "residual_norm": self.last_residual_norm,
            "delta_smc_norm": self.last_delta_smc_norm,
            "residual_to_smc_ratio": self.last_residual_to_smc_ratio,
            "lambda_residual": self.last_lambda_residual,
        }

    def get_episode_metrics(self) -> TD3EpisodeMetrics:
        return TD3EpisodeMetrics(
            **self._episode_metrics_kwargs(),
            residual_norm_mean=float(np.mean(self.residual_norms)) if self.residual_norms else 0.0,
            residual_norm_max=float(np.max(self.residual_norms)) if self.residual_norms else 0.0,
            delta_smc_norm_mean=float(np.mean(self.delta_smc_norms)) if self.delta_smc_norms else 0.0,
            residual_to_smc_ratio_mean=float(np.mean(self.residual_to_smc_ratios)) if self.residual_to_smc_ratios else 0.0,
            lambda_residual_mean=float(np.mean(self.lambda_residuals)) if self.lambda_residuals else 0.0,
        )
