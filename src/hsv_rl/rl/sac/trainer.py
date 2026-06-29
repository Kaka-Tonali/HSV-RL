"""SAC training orchestration for CPU single-env and GPU batch backends."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from hsv_rl.rl.common import ensure_directories, mean_stats, save_training_artifacts
from hsv_rl.rl.sac.agent import SACAgent, device as sac_device, set_global_seeds
from hsv_rl.rl.sac.batched_env import BatchedSACDirectEnv
from hsv_rl.rl.sac.env import SACControlEnv, SACRewardConfig
from hsv_rl.rl.torch_env.config import BatchedTrackingRewardConfig


ScenarioMode = Literal["fixed", "stage1", "stage2", "stage2_mixed", "stage3_piecewise"]


@dataclass
class SACTrainingConfig:
    """Runtime settings for SAC training and checkpoint/report output."""

    num_episodes: int = 12000
    max_rl_steps: int = 200
    state_dim: int | None = None
    action_dim: int = 3
    hidden_dim: int = 256
    replay_size: int = 1_000_000
    batch_size: int = 256
    start_steps: int = 2_000
    updates_per_step: int = 1
    updates_per_vector_step: int | None = None
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    deterministic: bool = False
    scenario_mode: ScenarioMode = "stage2"
    action_smoothing: float = 0.0
    use_actuator_model: bool = False
    actuator_tau: float = 0.08
    delta_rate_limit_deg_s: float = 120.0
    success_delta_rate_limit_deg_s: float = 5.0
    terminate_on_success: bool = True
    reward_config: SACRewardConfig | None = None
    env_backend: Literal["cpu_single", "gpu_batch"] = "gpu_batch"
    num_envs: int = 1
    device: str | None = None
    init_model_dir: str | None = None
    model_save_interval_vector_steps: int | None = 50
    eval_freq: int | None = 1000
    model_dir: str = "models/sac/default"
    results_dir: str = "results/sac/default"
    save_interval: int = 100
    log_interval: int = 10
    verbose: bool = True
    seed: int | None = None


class SACTrainingHistory:
    """Column-oriented training log persisted as `training_data.csv`."""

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
        "control_effort",
        "delta_rate",
        "saturation_rate",
        "success",
        "diverged",
        "done_reason",
        "abnormal",
        "convergence_time",
        "deterministic_eval_reward",
        "deterministic_eval_tracking_error",
        "deterministic_eval_success",
        "deterministic_eval_done_reason",
        "deterministic_eval_convergence_time",
        "deterministic_eval_delta_rate",
        "deterministic_eval_saturation_rate",
        "actor_loss",
        "critic_loss",
        "alpha_loss",
        "alpha",
        "q1",
        "q2",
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
        update_stats: dict[str, float],
        total_steps: int,
        update_steps: int = 0,
        vector_steps: int = 0,
        deterministic_eval_metrics=None,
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
        self.data["control_effort"].append(metrics.control_effort_mean)
        self.data["delta_rate"].append(metrics.delta_rate_mean)
        self.data["saturation_rate"].append(metrics.saturation_rate)
        self.data["success"].append(float(metrics.success))
        self.data["diverged"].append(float(metrics.diverged))
        self.data["done_reason"].append(metrics.done_reason)
        self.data["abnormal"].append(float(metrics.abnormal))
        self.data["convergence_time"].append(metrics.convergence_time if metrics.convergence_time is not None else np.nan)
        self._append_deterministic_eval(deterministic_eval_metrics)
        for key in ("actor_loss", "critic_loss", "alpha_loss", "alpha", "q1", "q2"):
            self.data[key].append(update_stats.get(key, 0.0))
        self.data["total_steps"].append(total_steps)
        self.data["update_steps"].append(update_steps)
        self.data["vector_steps"].append(vector_steps)

    def _append_deterministic_eval(self, metrics) -> None:
        if metrics is None:
            self.data["deterministic_eval_reward"].append(np.nan)
            self.data["deterministic_eval_tracking_error"].append(np.nan)
            self.data["deterministic_eval_success"].append(np.nan)
            self.data["deterministic_eval_done_reason"].append("")
            self.data["deterministic_eval_convergence_time"].append(np.nan)
            self.data["deterministic_eval_delta_rate"].append(np.nan)
            self.data["deterministic_eval_saturation_rate"].append(np.nan)
            return

        self.data["deterministic_eval_reward"].append(metrics.total_reward)
        self.data["deterministic_eval_tracking_error"].append(metrics.tracking_error_mean)
        self.data["deterministic_eval_success"].append(float(metrics.success))
        self.data["deterministic_eval_done_reason"].append(metrics.done_reason)
        self.data["deterministic_eval_convergence_time"].append(metrics.convergence_time if metrics.convergence_time is not None else np.nan)
        self.data["deterministic_eval_delta_rate"].append(metrics.delta_rate_mean)
        self.data["deterministic_eval_saturation_rate"].append(metrics.saturation_rate)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.data)


class SACTrainer:
    """Coordinate environment rollout, replay insertion, SAC updates, and saving."""

    def __init__(self, config: SACTrainingConfig) -> None:
        self.config = config
        set_global_seeds(config.seed)
        ensure_directories(config.model_dir, config.results_dir)
        self.torch_device = self._resolve_device(config.device)
        self.reward_config = config.reward_config or SACRewardConfig()
        if config.env_backend == "gpu_batch":
            # GPU batch training keeps state rollout and replay storage on the
            # selected torch device to avoid per-step host transfers.
            self.env = BatchedSACDirectEnv(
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
                reward_config=BatchedTrackingRewardConfig(**asdict(self.reward_config)),
                seed=config.seed,
            )
            initial_state = self.env.reset()
            state_dim = int(config.state_dim or initial_state.shape[-1])
            replay_storage_device: str | torch.device = self.torch_device
        else:
            # CPU single-env training shares the same environment used by
            # evaluation, including detailed trajectory and baseline metrics.
            self.env = SACControlEnv(
                max_rl_steps=config.max_rl_steps,
                deterministic=config.deterministic,
                scenario_mode=config.scenario_mode,
                action_smoothing=config.action_smoothing,
                use_actuator_model=config.use_actuator_model,
                actuator_tau=config.actuator_tau,
                delta_rate_limit_deg_s=config.delta_rate_limit_deg_s,
                success_delta_rate_limit_deg_s=config.success_delta_rate_limit_deg_s,
                reward_config=self.reward_config,
                terminate_on_success=config.terminate_on_success,
                results_dir=config.results_dir,
            )
            initial_state = self.env.reset(episode_index=0)
            state_dim = int(config.state_dim or initial_state.shape[0])
            replay_storage_device = "cpu"
        self.agent = SACAgent(
            state_dim=state_dim,
            action_dim=config.action_dim,
            hidden_dim=config.hidden_dim,
            replay_size=config.replay_size,
            lr_actor=config.lr_actor,
            lr_critic=config.lr_critic,
            lr_alpha=config.lr_alpha,
            gamma=config.gamma,
            tau=config.tau,
            replay_storage_device=replay_storage_device,
            seed=config.seed,
        )
        self._load_initial_model()
        self.history = SACTrainingHistory()
        self.last_update_stats = {"actor_loss": 0.0, "critic_loss": 0.0, "alpha_loss": 0.0, "alpha": float(self.agent.alpha.item()), "q1": 0.0, "q2": 0.0}
        self.total_steps = 0
        self.update_steps = 0
        self.vector_steps = 0
        self.deterministic_eval_env: SACControlEnv | None = None
        self.deterministic_eval_rng = np.random.RandomState(self._periodic_eval_seed(config.seed))

    def run(self) -> SACTrainingHistory:
        if self.config.env_backend == "gpu_batch":
            return self._run_gpu_batch()
        return self._run_cpu_single()

    @staticmethod
    def _resolve_device(device_name: str | None) -> torch.device:
        if device_name is None:
            return sac_device
        requested = torch.device(device_name)
        if requested.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return requested

    def _load_initial_model(self) -> None:
        """Load a warm-start SAC checkpoint when `init_model_dir` is provided."""
        if not self.config.init_model_dir:
            return
        init_dir = Path(self.config.init_model_dir)
        actor_path = init_dir / "actor.pt"
        if not init_dir.exists():
            raise FileNotFoundError(f"SAC init_model_dir does not exist: {init_dir}")
        if not actor_path.exists():
            raise FileNotFoundError(f"SAC init_model_dir is missing actor.pt: {actor_path}")
        try:
            self.agent.load(str(init_dir))
        except Exception as exc:
            raise RuntimeError(f"Failed to load SAC init_model_dir '{init_dir}': {exc}") from exc
        if self.config.verbose:
            print(f"Loaded SAC initial model from {init_dir}")

    @staticmethod
    def _periodic_eval_seed(seed: int | None) -> int | None:
        if seed is None:
            return None
        return int(seed + 1_000_003) % (2**32 - 1)

    def _eval_freq(self) -> int | None:
        if self.config.eval_freq is None or self.config.eval_freq <= 0:
            return None
        return int(self.config.eval_freq)

    def _should_run_deterministic_eval(self, episode: int) -> bool:
        eval_freq = self._eval_freq()
        return eval_freq is not None and (episode + 1) % eval_freq == 0

    def _get_deterministic_eval_env(self) -> SACControlEnv:
        if self.deterministic_eval_env is None:
            self.deterministic_eval_env = SACControlEnv(
                max_rl_steps=self.config.max_rl_steps,
                deterministic=self.config.deterministic,
                scenario_mode=self.config.scenario_mode,
                action_smoothing=self.config.action_smoothing,
                use_actuator_model=self.config.use_actuator_model,
                actuator_tau=self.config.actuator_tau,
                delta_rate_limit_deg_s=self.config.delta_rate_limit_deg_s,
                success_delta_rate_limit_deg_s=self.config.success_delta_rate_limit_deg_s,
                reward_config=self.reward_config,
                terminate_on_success=False,
                save_abnormal_episodes=False,
            )
        return self.deterministic_eval_env

    def _run_deterministic_eval(self, episode: int):
        """Run periodic CPU evaluation without advancing the training RNG stream."""
        if not self._should_run_deterministic_eval(episode):
            return None

        eval_env = self._get_deterministic_eval_env()
        training_rng_state = np.random.get_state()
        np.random.set_state(self.deterministic_eval_rng.get_state())
        try:
            state = eval_env.reset(episode_index=episode)
            done = False
            while not done:
                action = self.agent.select_action(state, deterministic=True)
                state, _reward, done, _info = eval_env.step(action)
            self.deterministic_eval_rng.set_state(np.random.get_state())
            return eval_env.get_episode_metrics()
        finally:
            np.random.set_state(training_rng_state)

    def _best_model_dir(self) -> str:
        return str(Path(self.config.model_dir) / "best")

    def _has_history(self) -> bool:
        return bool(self.history.data["episode"])

    def _save_latest_and_outputs(self) -> None:
        self.agent.save(self.config.model_dir)
        if self._has_history():
            self.save_outputs()

    def _run_cpu_single(self) -> SACTrainingHistory:
        """Train from one environment transition per loop iteration."""
        start_time = time.time()
        progress = tqdm(range(self.config.num_episodes), desc="SAC training", disable=not self.config.verbose)
        best_reward = -np.inf
        interrupted = False
        try:
            for episode in progress:
                state = self.env.reset(episode_index=episode)
                done = False
                while not done:
                    if self.total_steps < self.config.start_steps:
                        action = np.random.uniform(-1.0, 1.0, size=self.config.action_dim).astype(np.float32)
                    else:
                        action = self.agent.select_action(state, deterministic=False)

                    next_state, reward, done, _info = self.env.step(action)
                    self.agent.replay_buffer.push(state, action, reward, next_state, done)
                    state = next_state
                    self.total_steps += 1
                    self.vector_steps += 1

                    if self.total_steps >= self.config.start_steps:
                        update_stats = []
                        for _ in range(self.config.updates_per_step):
                            update_stats.append(self.agent.update(self.config.batch_size))
                            self.update_steps += 1
                        self.last_update_stats = self._mean_update_stats(update_stats)

                metrics = self.env.get_episode_metrics()
                eval_metrics = self._run_deterministic_eval(episode)
                self.history.append_episode(
                    episode,
                    metrics,
                    self.last_update_stats,
                    self.total_steps,
                    self.update_steps,
                    self.vector_steps,
                    deterministic_eval_metrics=eval_metrics,
                )
                if metrics.total_reward > best_reward:
                    best_reward = metrics.total_reward
                    self.agent.save(self._best_model_dir())
                if episode > 0 and episode % self.config.save_interval == 0:
                    self.agent.save(self.config.model_dir)
                if self.config.verbose and episode % self.config.log_interval == 0:
                    progress.set_postfix(
                        reward=f"{metrics.total_reward:.2f}",
                        done=metrics.done_reason,
                        alpha=f"{self.last_update_stats.get('alpha', 0.0):.3f}",
                        eval_success="" if eval_metrics is None else int(eval_metrics.success),
                    )
        except KeyboardInterrupt:
            interrupted = True
            if self.config.verbose:
                print("SAC training interrupted; saving latest model and outputs.")
        finally:
            progress.close()
            self._save_latest_and_outputs()
        if self.config.verbose:
            status = "interrupted" if interrupted else "finished"
            print(f"Training {status} in {time.time() - start_time:.2f}s")
        return self.history

    def _run_gpu_batch(self) -> SACTrainingHistory:
        """Train from vector steps where one env step yields `num_envs` samples."""
        env = self.env
        if not isinstance(env, BatchedSACDirectEnv):
            raise TypeError("gpu_batch backend requires BatchedSACDirectEnv")
        start_time = time.time()
        states = env.reset()
        completed_episodes = 0
        best_reward = -np.inf
        progress = tqdm(total=self.config.num_episodes, desc="SAC gpu-batch training", disable=not self.config.verbose)
        interrupted = False
        try:
            while completed_episodes < self.config.num_episodes:
                if self.total_steps < self.config.start_steps:
                    actions = torch.empty((env.num_envs, self.config.action_dim), device=self.torch_device, dtype=states.dtype).uniform_(-1.0, 1.0)
                else:
                    actions = self.agent.select_action_batch(states, deterministic=False).to(self.torch_device)

                step = env.step(actions)
                self.vector_steps += 1
                next_states = step.states
                rewards = step.rewards
                dones = step.dones
                self.agent.replay_buffer.push_many(states, actions, rewards, next_states, dones)
                self.total_steps += env.num_envs

                if self.total_steps >= self.config.start_steps:
                    update_stats = []
                    # `updates_per_vector_step` is the main GPU-batch intensity
                    # knob: it counts optimizer calls after one vector step.
                    if self.config.updates_per_vector_step is None:
                        update_count = max(1, self.config.updates_per_step * env.num_envs)
                    else:
                        update_count = max(0, self.config.updates_per_vector_step)
                    for _ in range(update_count):
                        update_stats.append(self.agent.update(self.config.batch_size))
                        self.update_steps += 1
                    if update_stats:
                        self.last_update_stats = self._mean_update_stats(update_stats)
                save_interval = self.config.model_save_interval_vector_steps
                if save_interval is not None and save_interval > 0 and self.vector_steps % save_interval == 0:
                    self.agent.save(self.config.model_dir)
                if self.config.verbose and self.vector_steps % max(1, self.config.log_interval) == 0:
                    progress.set_postfix(
                        vstep=self.vector_steps,
                        updates=self.update_steps,
                        buffer=len(self.agent.replay_buffer),
                        alpha=f"{self.last_update_stats.get('alpha', 0.0):.3f}",
                    )
                    progress.refresh()

                for metrics in env.pop_completed_metrics():
                    if completed_episodes >= self.config.num_episodes:
                        break
                    eval_metrics = self._run_deterministic_eval(completed_episodes)
                    self.history.append_episode(
                        completed_episodes,
                        metrics,
                        self.last_update_stats,
                        self.total_steps,
                        self.update_steps,
                        self.vector_steps,
                        deterministic_eval_metrics=eval_metrics,
                    )
                    if metrics.total_reward > best_reward:
                        best_reward = metrics.total_reward
                        self.agent.save(self._best_model_dir())
                    if completed_episodes > 0 and completed_episodes % self.config.save_interval == 0:
                        self.agent.save(self.config.model_dir)
                    if self.config.verbose and completed_episodes % self.config.log_interval == 0:
                        progress.set_postfix(
                            reward=f"{metrics.total_reward:.2f}",
                            done=metrics.done_reason,
                            alpha=f"{self.last_update_stats.get('alpha', 0.0):.3f}",
                            eval_success="" if eval_metrics is None else int(eval_metrics.success),
                        )
                    completed_episodes += 1
                    progress.update(1)

                states = next_states
                if bool(dones.any().item()):
                    reset_states = env.reset_done(dones)
                    states = states.clone()
                    states[dones] = reset_states[dones]
        except KeyboardInterrupt:
            interrupted = True
            if self.config.verbose:
                print("SAC gpu-batch training interrupted; saving latest model and outputs.")
        finally:
            progress.close()
            self._save_latest_and_outputs()
        if self.config.verbose:
            status = "interrupted" if interrupted else "finished"
            print(f"Training {status} in {time.time() - start_time:.2f}s")
        return self.history

    @staticmethod
    def _mean_update_stats(update_stats: list[dict[str, float]]) -> dict[str, float]:
        return mean_stats(
            update_stats,
            {"actor_loss": 0.0, "critic_loss": 0.0, "alpha_loss": 0.0, "alpha": 0.0, "q1": 0.0, "q2": 0.0},
        )

    def save_outputs(self) -> None:
        df = self.history.to_frame()
        deterministic_eval_rows = df.dropna(subset=["deterministic_eval_success"]) if not df.empty else df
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
            "saturation_rate_last_100": float(100.0 * df["saturation_rate"].tail(100).mean()) if not df.empty else 0.0,
            "deterministic_eval_count": float(len(deterministic_eval_rows)),
            "deterministic_eval_success_rate": float(100.0 * deterministic_eval_rows["deterministic_eval_success"].mean())
            if not deterministic_eval_rows.empty
            else 0.0,
            "deterministic_eval_last_success": float(deterministic_eval_rows["deterministic_eval_success"].iloc[-1])
            if not deterministic_eval_rows.empty
            else 0.0,
            "deterministic_eval_last_convergence_time": float(deterministic_eval_rows["deterministic_eval_convergence_time"].iloc[-1])
            if not deterministic_eval_rows.empty
            else np.nan,
        }
        save_training_artifacts(df, self.config.results_dir, summary, algorithm="sac")


def train_sac(config: SACTrainingConfig) -> SACTrainingHistory:
    return SACTrainer(config).run()
