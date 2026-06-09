from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from hsv_rl.plotting import plot_training_report
from hsv_rl.rl.ppo.agent import PPOAgent, set_global_seeds
from hsv_rl.rl.ppo.env import PPOControlEnv


@dataclass
class PPOTrainingConfig:
    num_episodes: int = 12000
    max_rl_steps: int = 200
    batch_size: int = 256
    rollout_steps: int = 4096
    state_dim: int = 20
    action_dim: int = 5
    hidden_dim: int = 256
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    gamma: float = 0.995
    gae_lambda: float = 0.97
    clip_epsilon: float = 0.15
    entropy_coef: float = 0.005
    ppo_epochs: int = 10
    deterministic: bool = False
    model_dir: str = "models/ppo/default"
    results_dir: str = "results/ppo/default"
    save_interval: int = 100
    log_interval: int = 10
    verbose: bool = True
    seed: int | None = None


class TrainingHistory:
    KEYS = [
        "episode",
        "reward",
        "raw_reward",
        "tracking_error",
        "base_tracking_error",
        "rl_cost",
        "base_cost",
        "tracking_iae",
        "base_tracking_iae",
        "tracking_itae",
        "base_tracking_itae",
        "overshoot_deg",
        "base_overshoot_deg",
        "relative_reward",
        "relative_improvement",
        "success",
        "diverged",
        "done_reason",
        "abnormal",
        "convergence_time",
        "final_gain_delta",
        "final_integral_delta",
        "final_A_a_eta_delta",
        "final_B_a_eta_delta",
        "final_M_a_eta_delta",
        "final_gain_scale",
        "final_integral_scale",
        "final_A_a_eta",
        "final_B_a_eta",
        "final_M_a_eta",
        "actor_loss",
        "critic_loss",
        "entropy",
    ]

    def __init__(self) -> None:
        self.data: dict[str, list[float | str]] = {key: [] for key in self.KEYS}

    def append_episode(self, episode: int, metrics, parameter_state: dict[str, float], update_stats: dict[str, float]) -> None:
        self.data["episode"].append(episode)
        self.data["reward"].append(metrics.total_reward)
        self.data["raw_reward"].append(metrics.raw_total_reward)
        self.data["tracking_error"].append(metrics.tracking_error_mean)
        self.data["base_tracking_error"].append(metrics.base_tracking_error_mean)
        self.data["rl_cost"].append(metrics.rl_cost_mean)
        self.data["base_cost"].append(metrics.base_cost_mean)
        self.data["tracking_iae"].append(metrics.tracking_iae)
        self.data["base_tracking_iae"].append(metrics.base_tracking_iae)
        self.data["tracking_itae"].append(metrics.tracking_itae)
        self.data["base_tracking_itae"].append(metrics.base_tracking_itae)
        self.data["overshoot_deg"].append(metrics.overshoot_deg)
        self.data["base_overshoot_deg"].append(metrics.base_overshoot_deg)
        self.data["relative_reward"].append(metrics.relative_reward_mean)
        self.data["relative_improvement"].append(metrics.relative_improvement_mean)
        self.data["success"].append(float(metrics.success))
        self.data["diverged"].append(float(metrics.diverged))
        self.data["done_reason"].append(metrics.done_reason)
        self.data["abnormal"].append(float(metrics.abnormal))
        self.data["convergence_time"].append(metrics.convergence_time if metrics.convergence_time is not None else np.nan)
        for key in ("gain_delta", "integral_delta", "A_a_eta_delta", "B_a_eta_delta", "M_a_eta_delta"):
            self.data[f"final_{key}"].append(parameter_state[key])
        for key in ("gain_scale", "integral_scale", "A_a_eta", "B_a_eta", "M_a_eta"):
            self.data[f"final_{key}"].append(parameter_state[key])
        self.data["actor_loss"].append(update_stats["actor_loss"])
        self.data["critic_loss"].append(update_stats["critic_loss"])
        self.data["entropy"].append(update_stats["entropy"])

    def as_dict(self) -> dict[str, list[float | str]]:
        return self.data

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.data)


class PPOTrainer:
    def __init__(self, config: PPOTrainingConfig) -> None:
        self.config = config
        set_global_seeds(config.seed)
        os.makedirs(config.model_dir, exist_ok=True)
        os.makedirs(config.results_dir, exist_ok=True)
        self.env = PPOControlEnv(
            max_rl_steps=config.max_rl_steps,
            deterministic=config.deterministic,
            total_training_episodes=config.num_episodes,
            results_dir=config.results_dir,
        )
        self.agent = PPOAgent(
            state_dim=config.state_dim,
            action_dim=config.action_dim,
            hidden_dim=config.hidden_dim,
            lr_actor=config.lr_actor,
            lr_critic=config.lr_critic,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            clip_epsilon=config.clip_epsilon,
            entropy_coef=config.entropy_coef,
            batch_size=config.batch_size,
            ppo_epochs=config.ppo_epochs,
            seed=config.seed,
        )
        self.history = TrainingHistory()
        self.last_update_stats = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}

    def run(self) -> TrainingHistory:
        start_time = time.time()
        progress = tqdm(range(self.config.num_episodes), desc="PPO training", disable=not self.config.verbose)
        for episode in progress:
            state = self.env.reset(episode_index=episode)
            done = False
            while not done:
                action, value, log_prob = self.agent.select_action(state, add_noise=True)
                next_state, reward, done = self.env.step((action, value, log_prob))
                self.agent.rollout_buffer.push(state, action, reward, value, log_prob, done)
                state = next_state
                if len(self.agent.rollout_buffer) >= self.config.rollout_steps:
                    last_value = 0.0 if done else self.agent.value(state)
                    self.last_update_stats = self.agent.update(last_value)

            metrics = self.env.get_episode_metrics()
            self.history.append_episode(episode, metrics, dict(self.env.current_param_state), self.last_update_stats)
            if len(self.agent.rollout_buffer) > 0 and episode == self.config.num_episodes - 1:
                self.last_update_stats = self.agent.update(last_value=0.0)
            if episode > 0 and episode % self.config.save_interval == 0:
                self.agent.save(self.config.model_dir)
            if self.config.verbose and episode % self.config.log_interval == 0:
                progress.set_postfix(reward=f"{metrics.total_reward:.2f}", done=metrics.done_reason)

        self.agent.save(self.config.model_dir)
        torch.save(self.agent.actor.state_dict(), os.path.join(self.config.model_dir, "best_actor.pt"))
        torch.save(self.agent.critic.state_dict(), os.path.join(self.config.model_dir, "best_critic.pt"))
        self.save_outputs()
        if self.config.verbose:
            print(f"Training finished in {time.time() - start_time:.2f}s")
        return self.history

    def save_outputs(self) -> None:
        df = self.history.to_frame()
        df.to_csv(os.path.join(self.config.results_dir, "training_data.csv"), index=False)
        summary = {
            "episodes": len(df),
            "mean_reward_last_100": float(df["reward"].tail(100).mean()) if not df.empty else 0.0,
            "mean_raw_reward_last_100": float(df["raw_reward"].tail(100).mean()) if not df.empty else 0.0,
            "abnormal_episodes": float(df["abnormal"].sum()) if not df.empty else 0.0,
            "success_rate_last_100": float(100.0 * df["success"].tail(100).mean()) if not df.empty else 0.0,
            "divergence_rate_last_100": float(100.0 * df["diverged"].tail(100).mean()) if not df.empty else 0.0,
        }
        pd.DataFrame([{"metric": key, "value": value} for key, value in summary.items()]).to_csv(
            os.path.join(self.config.results_dir, "training_summary.csv"),
            index=False,
        )
        plot_training_report(df, os.path.join(self.config.results_dir, "figures", "training"), algorithm="ppo")


def train_ppo(config: PPOTrainingConfig) -> TrainingHistory:
    return PPOTrainer(config).run()
