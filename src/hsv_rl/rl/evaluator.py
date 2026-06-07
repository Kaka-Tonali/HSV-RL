from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm import tqdm

from hsv_rl.rl.agent import PPOAgent
from hsv_rl.rl.env import ControlAllocationEnv


@dataclass
class PPOEvaluationConfig:
    model_dir: str = "models/ppo_allocation/default"
    num_episodes: int = 10
    deterministic: bool = True
    max_rl_steps: int = 200
    results_dir: str = "evaluation/ppo_allocation/default"
    state_dim: int = 20
    action_dim: int = 5
    hidden_dim: int = 256


class PPOEvaluator:
    def __init__(self, config: PPOEvaluationConfig) -> None:
        self.config = config
        os.makedirs(config.results_dir, exist_ok=True)
        self.env = ControlAllocationEnv(
            max_rl_steps=config.max_rl_steps,
            deterministic=config.deterministic,
            total_training_episodes=12000,
            results_dir=config.results_dir,
        )
        self.agent = PPOAgent(config.state_dim, config.action_dim, hidden_dim=config.hidden_dim)

    def run(self) -> dict[str, float | str | None] | None:
        try:
            self.agent.load(self.config.model_dir)
        except Exception as exc:
            print(f"Model load failed: {exc}")
            return None

        metrics_rows: list[dict[str, float | str]] = []
        last_history = None
        for episode in tqdm(range(self.config.num_episodes), desc="PPO allocation evaluation"):
            state = self.env.reset(episode_index=episode)
            done = False
            while not done:
                action, value, log_prob = self.agent.select_action(state, add_noise=False)
                state, reward, done = self.env.step((action, value, log_prob))
            metrics = self.env.get_episode_metrics()
            metrics_rows.append(
                {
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
            )
            last_history = {key: list(value) for key, value in self.env.history.items()}

        summary_path = os.path.join(self.config.results_dir, "evaluation_summary.csv")
        trajectory_path = os.path.join(self.config.results_dir, "detailed_trajectory.csv")
        metrics_df = pd.DataFrame(metrics_rows)
        metrics_df.to_csv(summary_path, index=False)
        if last_history is not None:
            pd.DataFrame(last_history).to_csv(trajectory_path, index=False)
        return self.summary(metrics_df, summary_path, trajectory_path if last_history is not None else None)

    @staticmethod
    def _improvement_pct(base_value: float, rl_value: float) -> float:
        return float(100.0 * (base_value - rl_value) / (abs(base_value) + 1e-6))

    def summary(self, df: pd.DataFrame, summary_path: str, trajectory_path: str | None) -> dict[str, float | str | None]:
        avg_tracking_error = float(df["tracking_error"].mean()) if not df.empty else 0.0
        avg_base_tracking_error = float(df["base_tracking_error"].mean()) if not df.empty else 0.0
        avg_tracking_iae = float(df["tracking_iae"].mean()) if not df.empty else 0.0
        avg_base_tracking_iae = float(df["base_tracking_iae"].mean()) if not df.empty else 0.0
        return {
            "avg_reward": float(df["episode_reward"].mean()) if not df.empty else 0.0,
            "avg_raw_reward": float(df["raw_reward"].mean()) if not df.empty else 0.0,
            "avg_tracking_error": avg_tracking_error,
            "avg_base_tracking_error": avg_base_tracking_error,
            "tracking_improvement_pct": self._improvement_pct(avg_base_tracking_error, avg_tracking_error),
            "avg_tracking_iae": avg_tracking_iae,
            "avg_base_tracking_iae": avg_base_tracking_iae,
            "iae_improvement_pct": self._improvement_pct(avg_base_tracking_iae, avg_tracking_iae),
            "success_rate": float(100.0 * df["success"].mean()) if not df.empty else 0.0,
            "divergence_rate": float(100.0 * df["diverged"].mean()) if not df.empty else 0.0,
            "abnormal_episodes": float(df["abnormal"].sum()) if not df.empty else 0.0,
            "summary_csv": summary_path,
            "trajectory_csv": trajectory_path,
        }


def evaluate_ppo_allocation(config: PPOEvaluationConfig) -> dict[str, float | str | None] | None:
    return PPOEvaluator(config).run()
