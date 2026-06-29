"""TD3 evaluation entrypoints built on the CPU residual environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from hsv_rl.rl.evaluation import BaseEvaluator
from hsv_rl.rl.sac.env import SACRewardConfig
from hsv_rl.rl.td3.agent import TD3Agent
from hsv_rl.rl.td3.env import ResidualTD3ControlEnv


ScenarioMode = Literal["fixed", "stage1", "stage2", "stage2_mixed", "stage3_piecewise"]


@dataclass
class TD3EvaluationConfig:
    model_dir: str = "models/td3/default"
    num_episodes: int = 10
    deterministic: bool = True
    max_rl_steps: int = 200
    duration_s: float | None = 30.0
    results_dir: str = "evaluation/td3/default"
    state_dim: int | None = None
    action_dim: int = 3
    hidden_dim: int = 256
    scenario_mode: ScenarioMode = "stage2"
    residual_limit_deg: tuple[float, float, float] = (10.0, 10.0, 10.0)
    fixed_lambda: float = 1.0
    include_smc_delta_in_obs: bool = True
    residual_penalty_weight: float = 0.0
    action_smoothing: float = 0.0
    use_actuator_model: bool = True
    actuator_tau: float = 0.08
    delta_rate_limit_deg_s: float = 180.0
    success_delta_rate_limit_deg_s: float = 30.0
    reward_config: SACRewardConfig | None = None


class TD3Evaluator(BaseEvaluator):
    algorithm_name = "td3"
    progress_description = "TD3 evaluation"

    @staticmethod
    def _max_rl_steps(config: TD3EvaluationConfig) -> int:
        return BaseEvaluator.max_rl_steps_from_duration(config)

    def create_env(self, config: TD3EvaluationConfig) -> ResidualTD3ControlEnv:
        return ResidualTD3ControlEnv(
            max_rl_steps=self._max_rl_steps(config),
            deterministic=config.deterministic,
            scenario_mode=config.scenario_mode,
            residual_limit_deg=config.residual_limit_deg,
            fixed_lambda=config.fixed_lambda,
            include_smc_delta_in_obs=config.include_smc_delta_in_obs,
            residual_penalty_weight=config.residual_penalty_weight,
            action_smoothing=config.action_smoothing,
            use_actuator_model=config.use_actuator_model,
            actuator_tau=config.actuator_tau,
            delta_rate_limit_deg_s=config.delta_rate_limit_deg_s,
            success_delta_rate_limit_deg_s=config.success_delta_rate_limit_deg_s,
            reward_config=config.reward_config,
            results_dir=config.results_dir,
            save_abnormal_episodes=True,
            terminate_on_success=False,
        )

    def create_agent(self, config: TD3EvaluationConfig) -> TD3Agent:
        initial_state = self.env.reset(episode_index=0)
        state_dim = int(config.state_dim or initial_state.shape[0])
        return TD3Agent(state_dim, config.action_dim, hidden_dim=config.hidden_dim, replay_size=1)

    def select_eval_action(self, state: np.ndarray) -> np.ndarray:
        return self.agent.select_action(state, deterministic=True)

    def step_env(self, action_payload: Any) -> tuple[np.ndarray, bool]:
        state, _reward, done, _info = self.env.step(action_payload)
        return state, done

    def metrics_to_row(self, metrics: Any) -> dict[str, float | str]:
        return {
            "episode_reward": metrics.total_reward,
            "raw_reward": metrics.raw_total_reward,
            "tracking_error": metrics.tracking_error_mean,
            "base_tracking_error": metrics.base_tracking_error_mean,
            "rl_cost": metrics.rl_cost_mean,
            "base_cost": metrics.base_cost_mean,
            "tracking_iae": metrics.tracking_iae,
            "base_tracking_iae": metrics.base_tracking_iae,
            "tracking_itae": metrics.tracking_itae,
            "base_tracking_itae": metrics.base_tracking_itae,
            "overshoot_deg": metrics.overshoot_deg,
            "base_overshoot_deg": metrics.base_overshoot_deg,
            "control_effort": metrics.control_effort_mean,
            "delta_rate": metrics.delta_rate_mean,
            "saturation_rate": metrics.saturation_rate,
            "residual_norm": metrics.residual_norm_mean,
            "residual_norm_max": metrics.residual_norm_max,
            "delta_smc_norm": metrics.delta_smc_norm_mean,
            "residual_to_smc_ratio": metrics.residual_to_smc_ratio_mean,
            "lambda_residual": metrics.lambda_residual_mean,
            "success": float(metrics.success),
            "diverged": float(metrics.diverged),
            "done_reason": metrics.done_reason,
            "abnormal": float(metrics.abnormal),
            "convergence_time": metrics.convergence_time if metrics.convergence_time is not None else np.nan,
        }

    def extra_summary(self, df: pd.DataFrame) -> dict[str, float]:
        if df.empty:
            return {
                "avg_saturation_rate": 0.0,
                "avg_residual_norm": 0.0,
                "avg_delta_smc_norm": 0.0,
                "avg_residual_to_smc_ratio": 0.0,
            }
        return {
            "avg_saturation_rate": float(100.0 * df["saturation_rate"].mean()),
            "avg_residual_norm": float(df["residual_norm"].mean()),
            "avg_delta_smc_norm": float(df["delta_smc_norm"].mean()),
            "avg_residual_to_smc_ratio": float(df["residual_to_smc_ratio"].mean()),
        }


def evaluate_td3(config: TD3EvaluationConfig) -> dict[str, float | str | None] | None:
    return TD3Evaluator(config).run()
