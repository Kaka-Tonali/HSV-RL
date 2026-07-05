import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hsv_rl.rl.ppo.evaluator import PPOEvaluationConfig, evaluate_ppo
from hsv_rl.rl.ppo.trainer import PPOTrainingConfig, train_ppo

import draccus

@dataclass
class TrainingConfig:
    num_episodes: int = 12000
    max_rl_steps: int = 200
    batch_size: int = 256
    rollout_steps: int = 4096
    rollout_steps_per_env: int = 32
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
    use_baseline_comparison: bool = True
    action_smoothing: float = 0.0
    use_actuator_model: bool = False
    actuator_tau: float = 0.08
    delta_rate_limit_deg_s: float = 120.0
    success_delta_rate_limit_deg_s: float = 5.0
    terminate_on_success: bool = True
    parameter_penalty_weight: float = 0.08


@dataclass
class EvaluationConfig:
    num_episodes: int = 10
    deterministic: bool = True
    max_rl_steps: int = 200
    duration_s: float | None = 30.0
    state_dim: int = 20
    action_dim: int = 5
    hidden_dim: int = 256
    parameter_action_mode: Literal["delta", "direct", "full_direct"] = "delta"
    use_baseline_comparison: bool = True
    terminate_on_success: bool = False
    parameter_penalty_weight: float = 0.08


@dataclass
class PathConfig:
    run_name: str = "default"
    model_root: str = "models/ppo"
    results_root: str = "results/ppo"
    eval_root: str = "evaluation/ppo"

    @property
    def model_dir(self) -> str:
        return os.path.join(self.model_root, self.run_name)

    @property
    def results_dir(self) -> str:
        return os.path.join(self.results_root, self.run_name)

    @property
    def eval_dir(self) -> str:
        return os.path.join(self.eval_root, self.run_name)


@dataclass
class MainConfig:
    mode: Literal["train", "evaluate", "both"] = "train"
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    save_interval: int = 100
    log_interval: int = 10
    verbose: bool = True
    seed: int | None = None


def _wrap_main(fn):
    if draccus is not None:
        return draccus.wrap()(fn)

    def wrapper(config: MainConfig | None = None):
        return fn(config or MainConfig())

    return wrapper


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_training_config(config: MainConfig) -> PPOTrainingConfig:
    return PPOTrainingConfig(
        num_episodes=config.training.num_episodes,
        max_rl_steps=config.training.max_rl_steps,
        batch_size=config.training.batch_size,
        rollout_steps=config.training.rollout_steps,
        rollout_steps_per_env=config.training.rollout_steps_per_env,
        state_dim=config.training.state_dim,
        action_dim=config.training.action_dim,
        hidden_dim=config.training.hidden_dim,
        lr_actor=config.training.lr_actor,
        lr_critic=config.training.lr_critic,
        gamma=config.training.gamma,
        gae_lambda=config.training.gae_lambda,
        clip_epsilon=config.training.clip_epsilon,
        entropy_coef=config.training.entropy_coef,
        ppo_epochs=config.training.ppo_epochs,
        deterministic=config.training.deterministic,
        parameter_action_mode=config.training.parameter_action_mode,
        env_backend=config.training.env_backend,
        num_envs=config.training.num_envs,
        device=config.training.device,
        scenario_mode=config.training.scenario_mode,
        use_baseline_comparison=config.training.use_baseline_comparison,
        action_smoothing=config.training.action_smoothing,
        use_actuator_model=config.training.use_actuator_model,
        actuator_tau=config.training.actuator_tau,
        delta_rate_limit_deg_s=config.training.delta_rate_limit_deg_s,
        success_delta_rate_limit_deg_s=config.training.success_delta_rate_limit_deg_s,
        terminate_on_success=config.training.terminate_on_success,
        parameter_penalty_weight=config.training.parameter_penalty_weight,
        model_dir=config.paths.model_dir,
        results_dir=config.paths.results_dir,
        save_interval=config.save_interval,
        log_interval=config.log_interval,
        verbose=config.verbose,
        seed=config.seed,
    )


def build_evaluation_config(config: MainConfig) -> PPOEvaluationConfig:
    state_dim = config.evaluation.state_dim
    action_dim = config.evaluation.action_dim
    hidden_dim = config.evaluation.hidden_dim
    if config.mode == "both" and state_dim == EvaluationConfig.state_dim:
        state_dim = config.training.state_dim
    if config.mode == "both" and action_dim == EvaluationConfig.action_dim:
        action_dim = config.training.action_dim
    if config.mode == "both" and hidden_dim == EvaluationConfig.hidden_dim:
        hidden_dim = config.training.hidden_dim
    parameter_action_mode = config.evaluation.parameter_action_mode
    use_baseline_comparison = config.evaluation.use_baseline_comparison
    parameter_penalty_weight = config.evaluation.parameter_penalty_weight
    if config.mode == "both" and parameter_action_mode == EvaluationConfig.parameter_action_mode:
        parameter_action_mode = config.training.parameter_action_mode
        use_baseline_comparison = config.training.use_baseline_comparison
        parameter_penalty_weight = config.training.parameter_penalty_weight
    return PPOEvaluationConfig(
        model_dir=config.paths.model_dir,
        num_episodes=config.evaluation.num_episodes,
        deterministic=config.evaluation.deterministic,
        max_rl_steps=config.evaluation.max_rl_steps,
        duration_s=config.evaluation.duration_s,
        results_dir=config.paths.eval_dir,
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        parameter_action_mode=parameter_action_mode,
        use_baseline_comparison=use_baseline_comparison,
        terminate_on_success=config.evaluation.terminate_on_success,
        parameter_penalty_weight=parameter_penalty_weight,
    )


@_wrap_main
def main(config: MainConfig) -> None:
    set_seed(config.seed)
    if config.verbose:
        print("PPO experiment")
        print(f"Mode: {config.mode}")
        print(f"Model dir: {config.paths.model_dir}")
    if config.mode in {"train", "both"}:
        train_ppo(build_training_config(config))
    if config.mode in {"evaluate", "both"}:
        metrics = evaluate_ppo(build_evaluation_config(config))
        if metrics is not None and config.verbose:
            print("Evaluation summary")
            for key, value in metrics.items():
                print(f"{key}: {value}")


if __name__ == "__main__":
    main()
