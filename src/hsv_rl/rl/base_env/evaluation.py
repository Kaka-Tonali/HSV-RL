from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from hsv_rl.plotting import plot_evaluation_report
from hsv_rl.simulation.config import TimeConfig


class BaseEvaluator(ABC):
    algorithm_name: str
    progress_description: str

    def __init__(self, config: Any) -> None:
        self.config = config
        os.makedirs(config.results_dir, exist_ok=True)
        self.env = self.create_env(config)
        self.agent = self.create_agent(config)

    @staticmethod
    def max_rl_steps_from_duration(config: Any) -> int:
        if config.duration_s is None:
            return int(config.max_rl_steps)
        return max(1, int(round(float(config.duration_s) / TimeConfig().rl_dt)))

    @abstractmethod
    def create_env(self, config: Any) -> Any:
        ...

    @abstractmethod
    def create_agent(self, config: Any) -> Any:
        ...

    @abstractmethod
    def select_eval_action(self, state: np.ndarray) -> Any:
        ...

    @abstractmethod
    def step_env(self, action_payload: Any) -> tuple[np.ndarray, bool]:
        ...

    @abstractmethod
    def metrics_to_row(self, metrics: Any) -> dict[str, float | str]:
        ...

    def run(self) -> dict[str, float | str | None] | None:
        try:
            self.agent.load(self.config.model_dir)
        except Exception as exc:
            print(f"Model load failed: {exc}")
            return None

        metrics_rows: list[dict[str, float | str]] = []
        last_history = None
        for episode in tqdm(range(self.config.num_episodes), desc=self.progress_description):
            state = self.env.reset(episode_index=episode)
            done = False
            while not done:
                action_payload = self.select_eval_action(state)
                state, done = self.step_env(action_payload)
            metrics = self.env.get_episode_metrics()
            metrics_rows.append(self.metrics_to_row(metrics))
            last_history = {key: list(value) for key, value in self.env.history.items()}

        return self.save_outputs(metrics_rows, last_history)

    def save_outputs(
        self,
        metrics_rows: list[dict[str, float | str]],
        last_history: dict[str, list[float | str]] | None,
    ) -> dict[str, float | str | None]:
        summary_path = os.path.join(self.config.results_dir, "evaluation_summary.csv")
        trajectory_path = os.path.join(self.config.results_dir, "detailed_trajectory.csv")
        metrics_df = pd.DataFrame(metrics_rows)
        metrics_df.to_csv(summary_path, index=False)
        trajectory_df = pd.DataFrame(last_history) if last_history is not None else pd.DataFrame()
        if last_history is not None:
            trajectory_df.to_csv(trajectory_path, index=False)
        figure_paths = plot_evaluation_report(
            metrics_df,
            trajectory_df,
            os.path.join(self.config.results_dir, "figures"),
            algorithm=self.algorithm_name,
        )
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
        summary = {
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
        summary.update(self.extra_summary(df))
        return summary

    def extra_summary(self, df: pd.DataFrame) -> dict[str, float]:
        return {}
