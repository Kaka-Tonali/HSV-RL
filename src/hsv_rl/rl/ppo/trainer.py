from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from hsv_rl.control.config import controller_parameters_from_state
from hsv_rl.rl.common import ensure_directories, save_training_artifacts
from hsv_rl.rl.ppo.agent import BatchedRolloutBuffer, PPOAgent, device as ppo_device, set_global_seeds
from hsv_rl.rl.ppo.batched_env import BatchedPPOEpisodeMetrics, BatchedPPOSMCEnv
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
    parameter_action_mode: Literal["delta", "direct", "full_direct"] = "delta"
    env_backend: Literal["cpu_single", "gpu_batch"] = "cpu_single"
    num_envs: int = 1
    device: str | None = None
    scenario_mode: str = "stage2"
    rollout_steps_per_env: int = 32
    use_baseline_comparison: bool = True
    action_smoothing: float = 0.0
    use_actuator_model: bool = False
    actuator_tau: float = 0.08
    delta_rate_limit_deg_s: float = 120.0
    success_delta_rate_limit_deg_s: float = 5.0
    terminate_on_success: bool = True
    parameter_penalty_weight: float = 0.08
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
        "final_A_a",
        "final_B_a",
        "final_M_a",
        "final_A_aL",
        "final_B_aL",
        "final_M_aL",
        "final_A_a_eta",
        "final_B_a_eta",
        "final_M_a_eta",
        "actor_loss",
        "critic_loss",
        "entropy",
        "total_steps",
        "update_steps",
        "vector_steps",
    ]

    def __init__(self) -> None:
        self.data: dict[str, list[float | str]] = {key: [] for key in self.KEYS}

    def append_episode(
        self,
        episode: int,
        metrics,
        parameter_state: dict[str, float],
        update_stats: dict[str, float],
        total_steps: int = 0,
        update_steps: int = 0,
        vector_steps: int = 0,
    ) -> None:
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
        self.data["relative_reward"].append(getattr(metrics, "relative_reward_mean", 0.0))
        self.data["relative_improvement"].append(getattr(metrics, "relative_improvement_mean", 0.0))
        self.data["success"].append(float(metrics.success))
        self.data["diverged"].append(float(metrics.diverged))
        self.data["done_reason"].append(metrics.done_reason)
        self.data["abnormal"].append(float(metrics.abnormal))
        self.data["convergence_time"].append(metrics.convergence_time if metrics.convergence_time is not None else np.nan)
        full_state = controller_parameters_from_state(parameter_state).as_dict()
        for key in ("gain_delta", "integral_delta", "A_a_eta_delta", "B_a_eta_delta", "M_a_eta_delta"):
            self.data[f"final_{key}"].append(parameter_state.get(key, np.nan))
        for key in ("gain_scale", "integral_scale", "A_a_eta", "B_a_eta", "M_a_eta"):
            self.data[f"final_{key}"].append(parameter_state.get(key, np.nan))
        for key in ("A_a", "B_a", "M_a", "A_aL", "B_aL", "M_aL"):
            self.data[f"final_{key}"].append(full_state[key])
        self.data["actor_loss"].append(update_stats.get("actor_loss", 0.0))
        self.data["critic_loss"].append(update_stats.get("critic_loss", 0.0))
        self.data["entropy"].append(update_stats.get("entropy", 0.0))
        self.data["total_steps"].append(total_steps)
        self.data["update_steps"].append(update_steps)
        self.data["vector_steps"].append(vector_steps)

    def as_dict(self) -> dict[str, list[float | str]]:
        return self.data

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.data)


class PPOTrainer:
    def __init__(self, config: PPOTrainingConfig) -> None:
        self.config = config
        set_global_seeds(config.seed)
        ensure_directories(config.model_dir, config.results_dir)
        self.torch_device = self._resolve_device(config.device)
        if config.env_backend == "gpu_batch":
            self.env = BatchedPPOSMCEnv(
                num_envs=config.num_envs,
                device=self.torch_device,
                max_rl_steps=config.max_rl_steps,
                deterministic=config.deterministic,
                scenario_mode=config.scenario_mode,
                action_smoothing=config.action_smoothing,
                use_actuator_model=config.use_actuator_model,
                actuator_tau=config.actuator_tau,
                delta_rate_limit_deg_s=config.delta_rate_limit_deg_s,
                success_delta_rate_limit_deg_s=config.success_delta_rate_limit_deg_s,
                terminate_on_success=config.terminate_on_success,
                parameter_penalty_weight=config.parameter_penalty_weight,
                parameter_action_mode=config.parameter_action_mode,
                seed=config.seed,
            )
            state_dim = int(config.state_dim or self.env.state_dim)
        else:
            self.env = PPOControlEnv(
                max_rl_steps=config.max_rl_steps,
                deterministic=config.deterministic,
                total_training_episodes=config.num_episodes,
                use_baseline_comparison=config.use_baseline_comparison,
                parameter_action_mode=config.parameter_action_mode,
                results_dir=config.results_dir,
                terminate_on_success=config.terminate_on_success,
                parameter_penalty_weight=config.parameter_penalty_weight,
            )
            state_dim = config.state_dim
        self._validate_dimensions(state_dim, config.action_dim)
        self.agent = PPOAgent(
            state_dim=state_dim,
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
            torch_device=self.torch_device,
        )
        self.history = TrainingHistory()
        self.last_update_stats = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}
        self.total_steps = 0
        self.update_steps = 0
        self.vector_steps = 0

    def run(self) -> TrainingHistory:
        if self.config.env_backend == "gpu_batch":
            return self._run_gpu_batch()
        return self._run_cpu_single()

    @staticmethod
    def _resolve_device(device_name: str | None) -> torch.device:
        if device_name is None:
            return ppo_device
        requested = torch.device(device_name)
        if requested.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return requested

    def _validate_dimensions(self, state_dim: int, action_dim: int) -> None:
        expected_state_dim = int(getattr(self.env, "state_dim", state_dim))
        expected_action_dim = int(getattr(self.env, "action_dim", action_dim))
        if int(state_dim) != expected_state_dim:
            raise ValueError(
                f"state_dim={state_dim} does not match {self.config.parameter_action_mode} "
                f"environment state_dim={expected_state_dim}"
            )
        if int(action_dim) != expected_action_dim:
            raise ValueError(
                f"action_dim={action_dim} does not match {self.config.parameter_action_mode} "
                f"environment action_dim={expected_action_dim}"
            )

    def _run_cpu_single(self) -> TrainingHistory:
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
                    self.update_steps += 1

            metrics = self.env.get_episode_metrics()
            self.total_steps += int(getattr(self.env, "rl_step_count", 0))
            self.history.append_episode(episode, metrics, dict(self.env.current_param_state), self.last_update_stats, self.total_steps, self.update_steps)
            if len(self.agent.rollout_buffer) > 0 and episode == self.config.num_episodes - 1:
                self.last_update_stats = self.agent.update(last_value=0.0)
                self.update_steps += 1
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

    def _run_gpu_batch(self) -> TrainingHistory:
        env = self.env
        if not isinstance(env, BatchedPPOSMCEnv):
            raise TypeError("gpu_batch backend requires BatchedPPOSMCEnv")
        rollout_buffer = BatchedRolloutBuffer(
            rollout_steps=self.config.rollout_steps_per_env,
            num_envs=env.num_envs,
            torch_device=self.torch_device,
        )
        start_time = time.time()
        states = env.reset()
        completed_episodes = 0
        progress = tqdm(total=self.config.num_episodes, desc="PPO-SMC gpu-batch training", disable=not self.config.verbose)
        interrupted = False
        try:
            while completed_episodes < self.config.num_episodes:
                actions, values, log_probs = self.agent.select_action_batch(states, add_noise=not self.config.deterministic)
                step = env.step(actions)
                next_states = step.states
                rollout_buffer.push(states, actions, step.rewards, values, log_probs, step.dones)
                self.vector_steps += 1
                self.total_steps += env.num_envs

                if rollout_buffer.is_full():
                    last_values = self.agent.value_batch(next_states)
                    batch = rollout_buffer.build_batch(self.config.gamma, self.config.gae_lambda, last_values)
                    self.last_update_stats = self.agent.update_from_batch(batch)
                    rollout_buffer.clear()
                    self.update_steps += 1

                for metrics in env.pop_completed_metrics():
                    if completed_episodes >= self.config.num_episodes:
                        break
                    self.history.append_episode(
                        completed_episodes,
                        metrics,
                        self._parameter_state_from_metrics(metrics),
                        self.last_update_stats,
                        self.total_steps,
                        self.update_steps,
                        self.vector_steps,
                    )
                    if completed_episodes > 0 and completed_episodes % self.config.save_interval == 0:
                        self.agent.save(self.config.model_dir)
                    if self.config.verbose and completed_episodes % self.config.log_interval == 0:
                        progress.set_postfix(
                            reward=f"{metrics.total_reward:.2f}",
                            done=metrics.done_reason,
                            updates=self.update_steps,
                        )
                    completed_episodes += 1
                    progress.update(1)

                states = next_states
                if bool(step.dones.any().item()):
                    reset_states = env.reset_done(step.dones)
                    states = states.clone()
                    states[step.dones] = reset_states[step.dones]
        except KeyboardInterrupt:
            interrupted = True
            if self.config.verbose:
                print("PPO-SMC gpu-batch training interrupted; saving latest model and outputs.")
        finally:
            if len(rollout_buffer) > 0:
                last_values = self.agent.value_batch(states)
                batch = rollout_buffer.build_batch(self.config.gamma, self.config.gae_lambda, last_values)
                self.last_update_stats = self.agent.update_from_batch(batch)
                rollout_buffer.clear()
                self.update_steps += 1
            progress.close()
            self.agent.save(self.config.model_dir)
            torch.save(self.agent.actor.state_dict(), os.path.join(self.config.model_dir, "best_actor.pt"))
            torch.save(self.agent.critic.state_dict(), os.path.join(self.config.model_dir, "best_critic.pt"))
            self.save_outputs()
        if self.config.verbose:
            status = "interrupted" if interrupted else "finished"
            print(f"Training {status} in {time.time() - start_time:.2f}s")
        return self.history

    def _parameter_state_from_metrics(self, metrics: BatchedPPOEpisodeMetrics) -> dict[str, float]:
        parameter_state = {
            "A_a": metrics.A_a,
            "B_a": metrics.B_a,
            "M_a": metrics.M_a,
            "A_aL": metrics.A_aL,
            "B_aL": metrics.B_aL,
            "M_aL": metrics.M_aL,
            "A_a_eta": metrics.A_a_eta,
            "B_a_eta": metrics.B_a_eta,
            "M_a_eta": metrics.M_a_eta,
        }
        if self.config.parameter_action_mode != "full_direct":
            parameter_state.update(
                {
                    "gain_delta": metrics.gain_delta,
                    "integral_delta": metrics.integral_delta,
                    "A_a_eta_delta": metrics.A_a_eta_delta,
                    "B_a_eta_delta": metrics.B_a_eta_delta,
                    "M_a_eta_delta": metrics.M_a_eta_delta,
                    "gain_scale": metrics.gain_scale,
                    "integral_scale": metrics.integral_scale,
                }
            )
        return parameter_state

    def save_outputs(self) -> None:
        df = self.history.to_frame()
        summary = {
            "episodes": len(df),
            "total_steps": self.total_steps,
            "update_steps": self.update_steps,
            "vector_steps": self.vector_steps,
            "mean_reward_last_100": float(df["reward"].tail(100).mean()) if not df.empty else 0.0,
            "mean_raw_reward_last_100": float(df["raw_reward"].tail(100).mean()) if not df.empty else 0.0,
            "abnormal_episodes": float(df["abnormal"].sum()) if not df.empty else 0.0,
            "success_rate_last_100": float(100.0 * df["success"].tail(100).mean()) if not df.empty else 0.0,
            "divergence_rate_last_100": float(100.0 * df["diverged"].tail(100).mean()) if not df.empty else 0.0,
        }
        save_training_artifacts(df, self.config.results_dir, summary, algorithm="ppo")


def train_ppo(config: PPOTrainingConfig) -> TrainingHistory:
    return PPOTrainer(config).run()
