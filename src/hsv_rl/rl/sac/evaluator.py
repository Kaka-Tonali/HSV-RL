from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from tqdm import tqdm

from hsv_rl.plotting import plot_evaluation_report
from hsv_rl.rl.sac.agent import SACAgent
from hsv_rl.rl.sac.env import SACControlEnv
from hsv_rl.simulation.config import TimeConfig


@dataclass
class SACEvaluationConfig:
    model_dir: str = "models/sac/default"
    num_episodes: int = 10
    deterministic: bool = True
    max_rl_steps: int = 200
    duration_s: float | None = 30.0
    results_dir: str = "evaluation/sac/default"
    state_dim: int | None = None
    action_dim: int = 3
    hidden_dim: int = 256
    scenario_mode: Literal["fixed", "stage1", "stage2"] = "stage2"
    action_smoothing: float = 0.0


class SACEvaluator:
    def __init__(self, config: SACEvaluationConfig) -> None:
        self.config = config
        os.makedirs(config.results_dir, exist_ok=True)
        self.env = SACControlEnv(
            max_rl_steps=self._max_rl_steps(config),
            deterministic=config.deterministic,
            scenario_mode=config.scenario_mode,
            action_smoothing=config.action_smoothing,
            results_dir=config.results_dir,
            save_abnormal_episodes=True,
            terminate_on_success=False,
        )
        initial_state = self.env.reset(episode_index=0)
        state_dim = int(config.state_dim or initial_state.shape[0])
        self.agent = SACAgent(state_dim, config.action_dim, hidden_dim=config.hidden_dim, replay_size=1)

    @staticmethod
    def _max_rl_steps(config: SACEvaluationConfig) -> int:
        if config.duration_s is None:
            return int(config.max_rl_steps)
        return max(1, int(round(float(config.duration_s) / TimeConfig().rl_dt)))

    def run(self) -> dict[str, float | str | None] | None:
        try:
            self.agent.load(self.config.model_dir)
        except Exception as exc:
            print(f"Model load failed: {exc}")
            return None

        metrics_rows: list[dict[str, float | str]] = []
        last_history = None
        for episode in tqdm(range(self.config.num_episodes), desc="SAC evaluation"):
            state = self.env.reset(episode_index=episode)
            done = False
            while not done:
                action = self.agent.select_action(state, deterministic=True)
                state, _reward, done, _info = self.env.step(action)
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
                    "control_effort": metrics.control_effort_mean,
                    "delta_rate": metrics.delta_rate_mean,
                    "saturation_rate": metrics.saturation_rate,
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
        trajectory_df = pd.DataFrame(last_history) if last_history is not None else pd.DataFrame()
        if last_history is not None:
            trajectory_df.to_csv(trajectory_path, index=False)
        figure_paths = plot_evaluation_report(metrics_df, trajectory_df, os.path.join(self.config.results_dir, "figures"), algorithm="sac")
        summary = self.summary(metrics_df, summary_path, trajectory_path if last_history is not None else None)
        summary["figures_dir"] = os.path.join(self.config.results_dir, "figures") if figure_paths else None
        return summary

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
            "avg_saturation_rate": float(100.0 * df["saturation_rate"].mean()) if not df.empty else 0.0,
            "abnormal_episodes": float(df["abnormal"].sum()) if not df.empty else 0.0,
            "summary_csv": summary_path,
            "trajectory_csv": trajectory_path,
        }


def evaluate_sac(config: SACEvaluationConfig) -> dict[str, float | str | None] | None:
    return SACEvaluator(config).run()
