"""SAC evaluation entrypoints built on the CPU environment.

Evaluation uses `SACControlEnv` even for GPU-trained policies so the output
contains complete trajectories, SMC baseline comparison, and plot artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from hsv_rl.rl.evaluation import BaseEvaluator
from hsv_rl.rl.sac.agent import SACAgent
from hsv_rl.rl.sac.env import SACControlEnv, SACRewardConfig


ScenarioMode = Literal["fixed", "stage1", "stage2", "stage2_mixed", "stage3_piecewise"]


@dataclass
class SACEvaluationConfig:
    """Settings for loading a SAC checkpoint and writing evaluation artifacts."""

    model_dir: str = "models/sac/default"
    num_episodes: int = 10
    deterministic: bool = True
    max_rl_steps: int = 200
    duration_s: float | None = 30.0
    results_dir: str = "evaluation/sac/default"
    state_dim: int | None = None
    action_dim: int = 3
    hidden_dim: int = 256
    scenario_mode: ScenarioMode = "stage2"
    action_smoothing: float = 0.0
    use_actuator_model: bool = False
    actuator_tau: float = 0.08
    delta_rate_limit_deg_s: float = 120.0
    success_delta_rate_limit_deg_s: float = 5.0
    reward_config: SACRewardConfig | None = None


class SACEvaluator(BaseEvaluator):
    """BaseEvaluator adapter for deterministic or stochastic SAC rollouts."""

    algorithm_name = "sac"
    progress_description = "SAC evaluation"

    @staticmethod
    def _max_rl_steps(config: SACEvaluationConfig) -> int:
        return BaseEvaluator.max_rl_steps_from_duration(config)

    def create_env(self, config: SACEvaluationConfig) -> SACControlEnv:
        return SACControlEnv(
            max_rl_steps=self._max_rl_steps(config),
            deterministic=config.deterministic,
            scenario_mode=config.scenario_mode,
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

    def create_agent(self, config: SACEvaluationConfig) -> SACAgent:
        initial_state = self.env.reset(episode_index=0)
        # Infer state_dim from the live environment by default so CPU/GPU
        # checkpoint compatibility follows the encoded observation shape.
        state_dim = int(config.state_dim or initial_state.shape[0])
        return SACAgent(state_dim, config.action_dim, hidden_dim=config.hidden_dim, replay_size=1)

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
            "success": float(metrics.success),
            "diverged": float(metrics.diverged),
            "done_reason": metrics.done_reason,
            "abnormal": float(metrics.abnormal),
            "convergence_time": metrics.convergence_time if metrics.convergence_time is not None else np.nan,
        }

    def extra_summary(self, df: pd.DataFrame) -> dict[str, float]:
        return {"avg_saturation_rate": float(100.0 * df["saturation_rate"].mean()) if not df.empty else 0.0}


def evaluate_sac(config: SACEvaluationConfig) -> dict[str, float | str | None] | None:
    return SACEvaluator(config).run()
