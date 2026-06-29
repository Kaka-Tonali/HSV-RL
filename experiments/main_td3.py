import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hsv_rl.rl.base_env.direct_surface_env import ScenarioMode
from hsv_rl.rl.td3.env import TD3RewardConfig
from hsv_rl.rl.td3.evaluator import TD3EvaluationConfig, evaluate_td3
from hsv_rl.rl.td3.trainer import TD3TrainingConfig, train_td3

import draccus


@dataclass
class TrainingConfig:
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
    gamma: float = 0.99
    tau: float = 0.005
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    exploration_noise: float = 0.1
    deterministic: bool = False
    scenario_mode: ScenarioMode = "stage2"
    residual_limit_deg: list[float] = field(default_factory=lambda: [10.0, 10.0, 10.0])
    fixed_lambda: float = 1.0
    include_smc_delta_in_obs: bool = True
    residual_penalty_weight: float = 0.0
    action_smoothing: float = 0.0
    use_actuator_model: bool = True
    actuator_tau: float = 0.08
    delta_rate_limit_deg_s: float = 180.0
    success_delta_rate_limit_deg_s: float = 30.0
    terminate_on_success: bool = True
    env_backend: str = "gpu_batch"
    num_envs: int = 1
    device: str | None = None
    init_model_dir: str | None = None
    model_save_interval_vector_steps: int | None = 50
    eval_freq: int | None = 1000


@dataclass
class EvaluationConfig:
    num_episodes: int = 10
    deterministic: bool = True
    max_rl_steps: int = 200
    duration_s: float | None = 30.0
    state_dim: int | None = None
    action_dim: int = 3
    hidden_dim: int = 256
    scenario_mode: ScenarioMode = "stage2"
    residual_limit_deg: list[float] = field(default_factory=lambda: [10.0, 10.0, 10.0])
    fixed_lambda: float = 1.0
    include_smc_delta_in_obs: bool = True
    residual_penalty_weight: float = 0.0
    action_smoothing: float = 0.0
    use_actuator_model: bool = True
    actuator_tau: float = 0.08
    delta_rate_limit_deg_s: float = 180.0
    success_delta_rate_limit_deg_s: float = 30.0


@dataclass
class PathConfig:
    run_name: str = "default"
    model_root: str = "models/td3"
    results_root: str = "results/td3"
    eval_root: str = "evaluation/td3"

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
    mode: str = "train"
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    reward: TD3RewardConfig = field(default_factory=TD3RewardConfig)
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


def build_training_config(config: MainConfig) -> TD3TrainingConfig:
    return TD3TrainingConfig(
        num_episodes=config.training.num_episodes,
        max_rl_steps=config.training.max_rl_steps,
        state_dim=config.training.state_dim,
        action_dim=config.training.action_dim,
        hidden_dim=config.training.hidden_dim,
        replay_size=config.training.replay_size,
        batch_size=config.training.batch_size,
        start_steps=config.training.start_steps,
        updates_per_step=config.training.updates_per_step,
        updates_per_vector_step=config.training.updates_per_vector_step,
        lr_actor=config.training.lr_actor,
        lr_critic=config.training.lr_critic,
        gamma=config.training.gamma,
        tau=config.training.tau,
        policy_noise=config.training.policy_noise,
        noise_clip=config.training.noise_clip,
        policy_delay=config.training.policy_delay,
        exploration_noise=config.training.exploration_noise,
        deterministic=config.training.deterministic,
        scenario_mode=config.training.scenario_mode,
        residual_limit_deg=tuple(config.training.residual_limit_deg),
        fixed_lambda=config.training.fixed_lambda,
        include_smc_delta_in_obs=config.training.include_smc_delta_in_obs,
        residual_penalty_weight=config.training.residual_penalty_weight,
        action_smoothing=config.training.action_smoothing,
        use_actuator_model=config.training.use_actuator_model,
        actuator_tau=config.training.actuator_tau,
        delta_rate_limit_deg_s=config.training.delta_rate_limit_deg_s,
        success_delta_rate_limit_deg_s=config.training.success_delta_rate_limit_deg_s,
        terminate_on_success=config.training.terminate_on_success,
        reward_config=config.reward,
        env_backend=config.training.env_backend,
        num_envs=config.training.num_envs,
        device=config.training.device,
        init_model_dir=config.training.init_model_dir,
        model_save_interval_vector_steps=config.training.model_save_interval_vector_steps,
        eval_freq=config.training.eval_freq,
        model_dir=config.paths.model_dir,
        results_dir=config.paths.results_dir,
        save_interval=config.save_interval,
        log_interval=config.log_interval,
        verbose=config.verbose,
        seed=config.seed,
    )


def build_evaluation_config(config: MainConfig) -> TD3EvaluationConfig:
    hidden_dim = config.evaluation.hidden_dim
    if config.mode == "both" and hidden_dim == EvaluationConfig.hidden_dim:
        hidden_dim = config.training.hidden_dim
    return TD3EvaluationConfig(
        model_dir=config.paths.model_dir,
        num_episodes=config.evaluation.num_episodes,
        deterministic=config.evaluation.deterministic,
        max_rl_steps=config.evaluation.max_rl_steps,
        duration_s=config.evaluation.duration_s,
        results_dir=config.paths.eval_dir,
        state_dim=config.evaluation.state_dim,
        action_dim=config.evaluation.action_dim,
        hidden_dim=hidden_dim,
        scenario_mode=config.evaluation.scenario_mode,
        residual_limit_deg=tuple(config.evaluation.residual_limit_deg),
        fixed_lambda=config.evaluation.fixed_lambda,
        include_smc_delta_in_obs=config.evaluation.include_smc_delta_in_obs,
        residual_penalty_weight=config.evaluation.residual_penalty_weight,
        action_smoothing=config.evaluation.action_smoothing,
        use_actuator_model=config.evaluation.use_actuator_model,
        actuator_tau=config.evaluation.actuator_tau,
        delta_rate_limit_deg_s=config.evaluation.delta_rate_limit_deg_s,
        success_delta_rate_limit_deg_s=config.evaluation.success_delta_rate_limit_deg_s,
        reward_config=config.reward,
    )


@_wrap_main
def main(config: MainConfig) -> None:
    set_seed(config.seed)
    if config.verbose:
        print("TD3 experiment")
        print(f"Mode: {config.mode}")
        print(f"Model dir: {config.paths.model_dir}")
    if config.mode in {"train", "both"}:
        train_td3(build_training_config(config))
    if config.mode in {"evaluate", "both"}:
        metrics = evaluate_td3(build_evaluation_config(config))
        if metrics is not None and config.verbose:
            print("Evaluation summary")
            for key, value in metrics.items():
                print(f"{key}: {value}")


if __name__ == "__main__":
    main()
