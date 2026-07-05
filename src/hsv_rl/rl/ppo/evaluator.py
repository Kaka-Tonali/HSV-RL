from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from hsv_rl.rl.base_env.evaluation import BaseEvaluator
from hsv_rl.rl.ppo.agent import PPOAgent
from hsv_rl.rl.ppo.env import PPOControlEnv


@dataclass
class PPOEvaluationConfig:
    model_dir: str = "models/ppo/default"
    num_episodes: int = 10
    deterministic: bool = True
    max_rl_steps: int = 200
    duration_s: float | None = 30.0
    results_dir: str = "evaluation/ppo/default"
    state_dim: int = 20
    action_dim: int = 5
    hidden_dim: int = 256
    parameter_action_mode: Literal["delta", "direct", "full_direct"] = "delta"
    use_baseline_comparison: bool = True
    terminate_on_success: bool = False
    parameter_penalty_weight: float = 0.08


class PPOEvaluator(BaseEvaluator):
    algorithm_name = "ppo"
    progress_description = "PPO evaluation"

    @staticmethod
    def _max_rl_steps(config: PPOEvaluationConfig) -> int:
        return BaseEvaluator.max_rl_steps_from_duration(config)

    def create_env(self, config: PPOEvaluationConfig) -> PPOControlEnv:
        return PPOControlEnv(
            max_rl_steps=self._max_rl_steps(config),
            deterministic=config.deterministic,
            total_training_episodes=12000,
            use_baseline_comparison=config.use_baseline_comparison,
            parameter_action_mode=config.parameter_action_mode,
            results_dir=config.results_dir,
            terminate_on_success=config.terminate_on_success,
            parameter_penalty_weight=config.parameter_penalty_weight,
        )

    def create_agent(self, config: PPOEvaluationConfig) -> PPOAgent:
        expected_state_dim = int(getattr(self.env, "state_dim", config.state_dim))
        expected_action_dim = int(getattr(self.env, "action_dim", config.action_dim))
        if int(config.state_dim) != expected_state_dim:
            raise ValueError(
                f"state_dim={config.state_dim} does not match {config.parameter_action_mode} "
                f"environment state_dim={expected_state_dim}"
            )
        if int(config.action_dim) != expected_action_dim:
            raise ValueError(
                f"action_dim={config.action_dim} does not match {config.parameter_action_mode} "
                f"environment action_dim={expected_action_dim}"
            )
        return PPOAgent(config.state_dim, config.action_dim, hidden_dim=config.hidden_dim)

    def select_eval_action(self, state: np.ndarray) -> tuple[np.ndarray, float, float]:
        return self.agent.select_action(state, add_noise=False)

    def step_env(self, action_payload: Any) -> tuple[np.ndarray, bool]:
        state, _reward, done = self.env.step(action_payload)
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
            "relative_reward": metrics.relative_reward_mean,
            "relative_improvement": metrics.relative_improvement_mean,
            "success": float(metrics.success),
            "diverged": float(metrics.diverged),
            "done_reason": metrics.done_reason,
            "abnormal": float(metrics.abnormal),
            "convergence_time": metrics.convergence_time if metrics.convergence_time is not None else np.nan,
        }


def evaluate_ppo(config: PPOEvaluationConfig) -> dict[str, float | str | None] | None:
    return PPOEvaluator(config).run()
