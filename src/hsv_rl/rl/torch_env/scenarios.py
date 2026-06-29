"""Scenario sampling and initial-state construction for torch tracking environments."""

from __future__ import annotations

import torch

from hsv_rl.core.batched_state import BatchedVehicleState
from hsv_rl.physics.atmosphere_torch import batched_atmosphere


RAD = 57.2958


def _rand(
    num_envs: int,
    low: float,
    high: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> torch.Tensor:
    return torch.empty(num_envs, device=device, dtype=dtype).uniform_(low, high, generator=generator)


def _random_sign(
    num_envs: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> torch.Tensor:
    draws = _rand(num_envs, 0.0, 1.0, device=device, dtype=dtype, generator=generator)
    return torch.where(draws < 0.5, torch.full_like(draws, -1.0), torch.ones_like(draws))


def _rand_between(
    low: torch.Tensor,
    high: torch.Tensor,
    *,
    generator: torch.Generator | None,
) -> torch.Tensor:
    draws = torch.empty_like(low).uniform_(0.0, 1.0, generator=generator)
    return low + draws * (high - low)


def _sample_stage2_mixed_scenarios(
    num_envs: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Sample mixed ascending/descending alpha and mu tasks.

    The tuple layout matches the CPU environment:
    `(Alpha_Ref, Beta_Ref, Mu_Ref, Alpha0, Beta0, Mu0)` in degrees.
    """
    scenarios = torch.empty((num_envs, 6), device=device, dtype=dtype)
    one = torch.ones(num_envs, device=device, dtype=dtype)

    alpha_delta = _rand(num_envs, 3.0, 6.0, device=device, dtype=dtype, generator=generator)
    alpha_sign = _random_sign(num_envs, device=device, dtype=dtype, generator=generator)
    alpha0_low = torch.where(alpha_sign > 0.0, one, torch.maximum(one, alpha_delta))
    alpha0_high = torch.where(
        alpha_sign > 0.0,
        torch.minimum(torch.full_like(alpha_delta, 8.0), 11.0 - alpha_delta),
        torch.full_like(alpha_delta, 8.0),
    )
    alpha0 = _rand_between(alpha0_low, alpha0_high, generator=generator)
    alpha_ref = alpha0 + alpha_sign * alpha_delta

    beta0 = _random_sign(num_envs, device=device, dtype=dtype, generator=generator) * _rand(
        num_envs,
        1.0,
        2.0,
        device=device,
        dtype=dtype,
        generator=generator,
    )

    mu_delta = _rand(num_envs, 2.0, 5.0, device=device, dtype=dtype, generator=generator)
    mu_sign = _random_sign(num_envs, device=device, dtype=dtype, generator=generator)
    mu0_low = torch.where(
        mu_sign > 0.0,
        torch.zeros_like(mu_delta),
        torch.maximum(torch.zeros_like(mu_delta), mu_delta - 2.0),
    )
    mu0_high = torch.where(
        mu_sign > 0.0,
        torch.minimum(torch.full_like(mu_delta, 6.0), 9.0 - mu_delta),
        torch.full_like(mu_delta, 6.0),
    )
    mu0 = _rand_between(mu0_low, mu0_high, generator=generator)
    mu_ref = mu0 + mu_sign * mu_delta
    scenarios[:, 0] = alpha_ref
    scenarios[:, 1] = 0.0
    scenarios[:, 2] = mu_ref
    scenarios[:, 3] = alpha0
    scenarios[:, 4] = beta0
    scenarios[:, 5] = mu0
    return scenarios


def sample_piecewise_tracking_scenarios(
    num_envs: int,
    *,
    deterministic: bool,
    scenario_mode: str,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample stage3 tasks with an initial and a later reference."""
    scenarios = torch.empty((num_envs, 6), device=device, dtype=dtype)
    if deterministic or scenario_mode == "fixed":
        scenarios[:, 0] = 8.0
        scenarios[:, 1] = 0.0
        scenarios[:, 2] = 4.0
        scenarios[:, 3] = 0.0
        scenarios[:, 4] = 1.0
        scenarios[:, 5] = 0.0
        return scenarios, scenarios[:, :3] / RAD

    alpha0 = _rand(num_envs, 1.0, 8.0, device=device, dtype=dtype, generator=generator)
    beta0 = _rand(num_envs, -2.0, 2.0, device=device, dtype=dtype, generator=generator)
    mu0 = _rand(num_envs, 0.0, 6.0, device=device, dtype=dtype, generator=generator)
    alpha_ref_1 = torch.clamp(
        alpha0 + _rand(num_envs, 2.0, 5.0, device=device, dtype=dtype, generator=generator),
        min=0.0,
        max=11.0,
    )
    mu_ref_1 = torch.clamp(
        mu0 + _rand(num_envs, 1.5, 4.0, device=device, dtype=dtype, generator=generator),
        min=-2.0,
        max=9.0,
    )
    alpha_ref_2 = torch.clamp(
        alpha_ref_1 - _rand(num_envs, 2.0, 5.0, device=device, dtype=dtype, generator=generator),
        min=0.0,
        max=11.0,
    )
    mu_ref_2 = torch.clamp(
        mu_ref_1 - _rand(num_envs, 1.5, 4.0, device=device, dtype=dtype, generator=generator),
        min=-2.0,
        max=9.0,
    )
    scenarios[:, 0] = alpha_ref_1
    scenarios[:, 1] = 0.0
    scenarios[:, 2] = mu_ref_1
    scenarios[:, 3] = alpha0
    scenarios[:, 4] = beta0
    scenarios[:, 5] = mu0
    second_reference = torch.stack((alpha_ref_2, torch.zeros_like(alpha_ref_2), mu_ref_2), dim=-1) / RAD
    return scenarios, second_reference


def sample_tracking_scenarios(
    num_envs: int,
    *,
    deterministic: bool,
    scenario_mode: str,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Sample the shared tracking curriculum modes."""
    scenarios = torch.empty((num_envs, 6), device=device, dtype=dtype)
    if deterministic or scenario_mode == "fixed":
        scenarios[:, 0] = 8.0
        scenarios[:, 1] = 0.0
        scenarios[:, 2] = 4.0
        scenarios[:, 3] = 0.0
        scenarios[:, 4] = 1.0
        scenarios[:, 5] = 0.0
        return scenarios

    if scenario_mode == "stage1":
        scenarios[:, 0] = 8.0
        scenarios[:, 1] = 0.0
        scenarios[:, 2] = 4.0
        scenarios[:, 3] = _rand(num_envs, 0.0, 2.0, device=device, dtype=dtype, generator=generator)
        scenarios[:, 4] = _rand(num_envs, -1.0, 1.0, device=device, dtype=dtype, generator=generator)
        scenarios[:, 5] = _rand(num_envs, 0.0, 1.5, device=device, dtype=dtype, generator=generator)
        return scenarios
    if scenario_mode == "stage2_mixed":
        return _sample_stage2_mixed_scenarios(num_envs, device=device, dtype=dtype, generator=generator)
    if scenario_mode == "stage3_piecewise":
        piecewise_scenarios, _second_reference = sample_piecewise_tracking_scenarios(
            num_envs,
            deterministic=deterministic,
            scenario_mode=scenario_mode,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        return piecewise_scenarios

    scenarios[:, 0] = _rand(num_envs, 6.0, 9.0, device=device, dtype=dtype, generator=generator)
    scenarios[:, 1] = 0.0
    scenarios[:, 2] = _rand(num_envs, 5.0, 6.0, device=device, dtype=dtype, generator=generator)
    scenarios[:, 3] = _rand(num_envs, 0.0, 3.0, device=device, dtype=dtype, generator=generator)
    scenarios[:, 4] = _rand(num_envs, -2.0, 2.0, device=device, dtype=dtype, generator=generator)
    scenarios[:, 5] = _rand(num_envs, 0.0, 2.0, device=device, dtype=dtype, generator=generator)
    return scenarios


def vehicle_state_from_scenarios(scenarios_deg: torch.Tensor) -> tuple[BatchedVehicleState, torch.Tensor]:
    """Convert degree-based scenario tuples into torch vehicle state tensors."""
    num_envs = scenarios_deg.shape[0]
    device = scenarios_deg.device
    dtype = scenarios_deg.dtype
    zeros = torch.zeros(num_envs, device=device, dtype=dtype)
    velocity = torch.full((num_envs,), 5000.0, device=device, dtype=dtype)
    altitude = torch.full((num_envs,), 45000.0, device=device, dtype=dtype)
    sound_speed, rho, _g = batched_atmosphere(altitude)
    reference = scenarios_deg[:, :3] / RAD
    vehicle_state = BatchedVehicleState(
        Time=zeros.clone(),
        V=velocity,
        Alpha=scenarios_deg[:, 3] / RAD,
        Beta=scenarios_deg[:, 4] / RAD,
        Mu=scenarios_deg[:, 5] / RAD,
        Gamma=zeros.clone(),
        Chi=zeros.clone(),
        p=zeros.clone(),
        q=zeros.clone(),
        r=zeros.clone(),
        X=zeros.clone(),
        Y=zeros.clone(),
        Z=altitude,
        Ma=velocity / sound_speed,
        rho=rho,
    )
    return vehicle_state, reference
