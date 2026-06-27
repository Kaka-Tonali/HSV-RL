"""Dataclasses shared by the batched GPU SAC environment."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BatchedVehicleParams:
    """Vehicle constants mirrored from the CPU simulation path."""

    Mass: float = 63500.0
    Jx: float = 569443.39
    Jy: float = 5694433.39
    Jz: float = 5694433.39
    S: float = 334.73
    b_span: float = 18.288
    c_chord: float = 24.384


@dataclass(frozen=True)
class BatchedEnvConfig:
    """Vectorized environment settings for one GPU-batch SAC rollout pool."""

    num_envs: int
    device: torch.device
    dtype: torch.dtype = torch.float32
    max_rl_steps: int = 200
    dynamics_dt: float = 0.001
    control_dt: float = 0.005
    rl_dt: float = 0.05
    duration: float = 30.0
    delta_limit_deg: float = 30.0
    deterministic: bool = False
    scenario_mode: str = "stage2"
    action_smoothing: float = 0.0
    use_actuator_model: bool = False
    actuator_tau: float = 0.08
    delta_rate_limit_deg_s: float = 120.0
    success_delta_rate_limit_deg_s: float = 5.0
    terminate_on_success: bool = True
    seed: int | None = None


@dataclass
class BatchedSACRewardConfig:
    """Torch-side copy of `SACRewardConfig` used without CPU object access."""

    error_penalty_weight: float = 0.7
    progress_weight: float = 5.0
    control_effort_weight: float = 0.08
    delta_rate_weight: float = 0.02
    saturation_penalty: float = 0.15
    hold_bonus_per_step: float = 0.28
    failure_penalty: float = 8.0
    task_scale_floor: float = 0.3
    delta_rate_ref_deg_s: float = 600.0
    hold_rate_weight: float = 0.2
    hold_rate_ref_deg_s: float = 100.0
    hold_alpha_gate_deg: float = 0.3
    hold_beta_gate_deg: float = 0.15
    hold_mu_gate_deg: float = 0.3
    step_reward_min: float = -10.0
    step_reward_max: float = 3.0


@dataclass
class BatchedSACEpisodeMetrics:
    """Episode metrics emitted when individual batched environments finish."""

    total_reward: float = 0.0
    raw_total_reward: float = 0.0
    tracking_error_mean: float = 0.0
    base_tracking_error_mean: float = 0.0
    rl_cost_mean: float = 0.0
    base_cost_mean: float = 0.0
    tracking_iae: float = 0.0
    base_tracking_iae: float = 0.0
    tracking_itae: float = 0.0
    base_tracking_itae: float = 0.0
    overshoot_deg: float = 0.0
    base_overshoot_deg: float = 0.0
    control_effort_mean: float = 0.0
    delta_rate_mean: float = 0.0
    saturation_rate: float = 0.0
    success: bool = False
    diverged: bool = False
    terminated_early: bool = False
    convergence_time: float | None = None
    done_reason: str = ""
    abnormal: bool = False
