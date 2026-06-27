"""Vectorized SAC reward and gate utilities.

These functions intentionally mirror `hsv_rl.rl.sac.env.SACControlEnv` so GPU
batch training and CPU evaluation optimize the same task semantics.
"""

from __future__ import annotations

import torch

from hsv_rl.env_gpu.state import BatchedVehicleState
from hsv_rl.env_gpu.config import BatchedSACRewardConfig


RAD = 57.2958


def tracking_error_deg(vehicle_state: BatchedVehicleState, reference: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            (reference[:, 0] - vehicle_state.Alpha) * RAD,
            (reference[:, 1] - vehicle_state.Beta) * RAD,
            (reference[:, 2] - vehicle_state.Mu) * RAD,
        ),
        dim=-1,
    )


def tracking_error_norm(
    vehicle_state: BatchedVehicleState,
    reference: torch.Tensor,
    config: BatchedSACRewardConfig,
) -> torch.Tensor:
    """Return RMS tracking cost normalized by hold-gate degrees."""
    errors = tracking_error_deg(vehicle_state, reference)
    scales = torch.as_tensor(
        [
            max(config.hold_alpha_gate_deg, 1e-6),
            max(config.hold_beta_gate_deg, 1e-6),
            max(config.hold_mu_gate_deg, 1e-6),
        ],
        device=errors.device,
        dtype=errors.dtype,
    )
    return torch.sqrt((errors / scales).pow(2).mean(dim=-1))


def tracking_error_sum_deg(vehicle_state: BatchedVehicleState, reference: torch.Tensor) -> torch.Tensor:
    return tracking_error_deg(vehicle_state, reference).abs().sum(dim=-1)


def inside_success_band(vehicle_state: BatchedVehicleState, reference: torch.Tensor, band_deg: tuple[float, float, float]) -> torch.Tensor:
    errors = tracking_error_deg(vehicle_state, reference).abs()
    return (errors[:, 0] < band_deg[0]) & (errors[:, 1] < band_deg[1]) & (errors[:, 2] < band_deg[2])


def inside_hold_gate(vehicle_state: BatchedVehicleState, reference: torch.Tensor, config: BatchedSACRewardConfig) -> torch.Tensor:
    errors = tracking_error_deg(vehicle_state, reference).abs()
    return (
        (errors[:, 0] < config.hold_alpha_gate_deg)
        & (errors[:, 1] < config.hold_beta_gate_deg)
        & (errors[:, 2] < config.hold_mu_gate_deg)
    )


def compute_sac_reward(
    *,
    rl_cost: torch.Tensor,
    prev_error_norm: torch.Tensor,
    control_effort: torch.Tensor,
    delta_rate_deg_s: torch.Tensor,
    saturated: torch.Tensor,
    inside_band: torch.Tensor,
    inside_hold_gate: torch.Tensor,
    done_reason_code: torch.Tensor,
    reward_task_scale: torch.Tensor,
    delta_limit_rad: float,
    config: BatchedSACRewardConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute clipped and raw SAC rewards for every active environment."""
    task_scale = torch.clamp(reward_task_scale, min=config.task_scale_floor)
    normalized_error = rl_cost / task_scale
    normalized_progress = (prev_error_norm - rl_cost) / task_scale
    normalized_control = control_effort / (3.0 * delta_limit_rad)
    normalized_rate = delta_rate_deg_s / config.delta_rate_ref_deg_s
    normalized_hold_rate = (delta_rate_deg_s / max(config.hold_rate_ref_deg_s, 1e-6)).pow(2)
    # Dense terms reward progress and penalize error, surface usage, and rate.
    reward = -config.error_penalty_weight * normalized_error
    reward = reward + config.progress_weight * normalized_progress
    reward = reward - config.control_effort_weight * normalized_control
    reward = reward - config.delta_rate_weight * normalized_rate
    reward = torch.where(inside_hold_gate, reward - config.hold_rate_weight * normalized_hold_rate, reward)
    reward = torch.where(saturated, reward - config.saturation_penalty, reward)
    reward = torch.where(inside_band, reward + config.hold_bonus_per_step, reward)
    abnormal = (done_reason_code == 1) | (done_reason_code == 2)
    reward = torch.where(abnormal, reward - config.failure_penalty, reward)
    reward = torch.nan_to_num(reward, nan=config.step_reward_min, posinf=config.step_reward_max, neginf=config.step_reward_min)
    clipped = torch.clamp(reward, min=config.step_reward_min, max=config.step_reward_max)
    return clipped, reward
