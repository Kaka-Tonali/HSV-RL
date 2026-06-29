from __future__ import annotations

import torch

from hsv_rl.core.batched_params import BatchedVehicleParams
from hsv_rl.core.batched_state import BatchedVehicleState
from hsv_rl.physics.aerodynamics_torch import coefficients_six_dof_fand_m_torch
from hsv_rl.physics.atmosphere_torch import batched_atmosphere


def batched_actual_moment(
    vehicle_state: BatchedVehicleState,
    deltas_rad: torch.Tensor,
    params: BatchedVehicleParams,
) -> torch.Tensor:
    coeffs = coefficients_six_dof_fand_m_torch(
        vehicle_state.Ma,
        vehicle_state.Alpha,
        vehicle_state.Beta,
        deltas_rad[:, 0],
        deltas_rad[:, 1],
        deltas_rad[:, 2],
        params.c_chord,
        params.b_span,
        vehicle_state.V,
        vehicle_state.p,
        vehicle_state.q,
        vehicle_state.r,
    )
    moment_coeffs = coeffs[:, 3:6]
    q_bar = 0.5 * vehicle_state.rho * vehicle_state.V.pow(2)
    scales = torch.stack(
        (
            q_bar * params.S * params.b_span,
            q_bar * params.S * params.c_chord,
            q_bar * params.S * params.b_span,
        ),
        dim=-1,
    )
    return torch.nan_to_num(moment_coeffs * scales, nan=0.0, posinf=1.0e20, neginf=-1.0e20)


def batched_step_dynamics(
    vehicle_state: BatchedVehicleState,
    deltas_rad: torch.Tensor,
    actual_moment: torch.Tensor,
    params: BatchedVehicleParams,
    dt: float,
) -> BatchedVehicleState:
    v = vehicle_state.V
    alpha = vehicle_state.Alpha
    beta = vehicle_state.Beta
    mu = vehicle_state.Mu
    gamma = vehicle_state.Gamma
    chi = vehicle_state.Chi
    p = vehicle_state.p
    q = vehicle_state.q
    r = vehicle_state.r
    z = vehicle_state.Z

    sound_speed, rho, g = batched_atmosphere(z)
    ma = torch.where(sound_speed.abs() > 1.0e-12, v / sound_speed, torch.zeros_like(v))
    q_dynamic = 0.5 * rho * v.pow(2)

    coeffs = coefficients_six_dof_fand_m_torch(
        ma,
        alpha,
        beta,
        deltas_rad[:, 0],
        deltas_rad[:, 1],
        deltas_rad[:, 2],
        params.c_chord,
        params.b_span,
        v,
        p,
        q,
        r,
    )
    cd_total = coeffs[:, 0]
    cl_total = coeffs[:, 1]
    cy_total = coeffs[:, 2]

    f_d = cd_total * q_dynamic * params.S
    f_l = cl_total * q_dynamic * params.S
    f_y = cy_total * q_dynamic * params.S
    m_x = actual_moment[:, 0]
    m_y = actual_moment[:, 1]
    m_z = actual_moment[:, 2]

    cos_alpha = torch.cos(alpha)
    sin_alpha = torch.sin(alpha)
    cos_beta = torch.cos(beta)
    sin_mu = torch.sin(mu)
    cos_mu = torch.cos(mu)
    sin_gamma = torch.sin(gamma)
    cos_gamma = torch.cos(gamma)
    safe_v = torch.clamp(v, min=1.0e-6)
    safe_cos_beta = torch.where(cos_beta.abs() > 1.0e-9, cos_beta, torch.sign(cos_beta + 1.0e-12) * 1.0e-9)
    safe_cos_gamma = torch.where(cos_gamma.abs() > 1.0e-9, cos_gamma, torch.sign(cos_gamma + 1.0e-12) * 1.0e-9)
    tan_beta = torch.where(cos_beta.abs() < 1.0e-9, 1.0e9 * torch.sign(beta + 1.0e-12), torch.tan(beta))

    d_v = (-f_d - params.Mass * g * sin_gamma) / params.Mass
    d_gamma = (f_l * cos_mu - f_y * sin_mu - params.Mass * g * cos_gamma) / (params.Mass * safe_v)
    d_chi = (f_l * sin_mu + f_y * cos_mu) / (params.Mass * safe_v * safe_cos_gamma)

    d_alpha_nominal = (
        q
        - tan_beta * (p * cos_alpha + r * sin_alpha)
        + (-f_l + params.Mass * g * cos_gamma * cos_mu) / (params.Mass * safe_v * safe_cos_beta)
    )
    d_alpha = torch.where((v.abs() > 1.0e-12) & (cos_beta.abs() > 1.0e-9), d_alpha_nominal, q)
    d_beta_nominal = p * sin_alpha - r * cos_alpha + (f_y + params.Mass * g * cos_gamma * sin_mu) / (params.Mass * safe_v)
    d_beta = torch.where(v.abs() > 1.0e-12, d_beta_nominal, p * sin_alpha - r * cos_alpha)
    d_mu = (p * cos_alpha + r * sin_alpha) / safe_cos_beta

    d_p = (m_x + (params.Jy - params.Jz) * q * r) / params.Jx
    d_q = (m_y + (params.Jz - params.Jx) * p * r) / params.Jy
    d_r = (m_z + (params.Jx - params.Jy) * p * q) / params.Jz

    h = float(dt)
    next_v = v + d_v * h
    next_alpha = alpha + d_alpha * h
    next_beta = beta + d_beta * h
    next_mu = mu + d_mu * h
    next_gamma = gamma + d_gamma * h
    next_chi = chi + d_chi * h
    next_p = p + d_p * h
    next_q = q + d_q * h
    next_r = r + d_r * h
    next_x = vehicle_state.X + next_v * torch.cos(next_chi) * torch.cos(next_gamma) * h
    next_y = vehicle_state.Y + next_v * torch.sin(next_chi) * torch.cos(next_gamma) * h
    next_z = z - next_v * torch.sin(next_gamma) * h

    return BatchedVehicleState(
        Time=vehicle_state.Time + h,
        V=next_v,
        Alpha=next_alpha,
        Beta=next_beta,
        Mu=next_mu,
        Gamma=next_gamma,
        Chi=next_chi,
        p=next_p,
        q=next_q,
        r=next_r,
        X=next_x,
        Y=next_y,
        Z=next_z,
        Ma=ma,
        rho=rho,
    )


def stop_reason_codes(vehicle_state: BatchedVehicleState, actual_moment: torch.Tensor | None = None) -> torch.Tensor:
    values = torch.stack(
        (
            vehicle_state.Time,
            vehicle_state.V,
            vehicle_state.Alpha,
            vehicle_state.Beta,
            vehicle_state.Mu,
            vehicle_state.Gamma,
            vehicle_state.Chi,
            vehicle_state.p,
            vehicle_state.q,
            vehicle_state.r,
            vehicle_state.X,
            vehicle_state.Y,
            vehicle_state.Z,
            vehicle_state.Ma,
            vehicle_state.rho,
        ),
        dim=-1,
    )
    finite = torch.isfinite(values).all(dim=-1)
    if actual_moment is not None:
        finite = finite & torch.isfinite(actual_moment).all(dim=-1)
    q_bar = 0.5 * vehicle_state.rho * vehicle_state.V.pow(2)
    numerical = (
        (~finite)
        | (vehicle_state.V <= 0.0)
        | (vehicle_state.rho < 0.0)
        | (~torch.isfinite(q_bar))
        | (q_bar <= 1.0e-6)
        | (vehicle_state.Ma <= 0.01)
        | (vehicle_state.Ma > 35.0)
    )
    rad = 57.2958
    state_limit = (
        (vehicle_state.Alpha.abs() * rad > 45.0)
        | (vehicle_state.Beta.abs() * rad > 30.0)
        | (vehicle_state.Mu.abs() * rad > 120.0)
        | torch.maximum(torch.maximum(vehicle_state.p.abs(), vehicle_state.q.abs()), vehicle_state.r.abs()).gt(5.0)
    )
    return torch.where(numerical, torch.ones_like(vehicle_state.Time, dtype=torch.long), torch.where(state_limit, torch.full_like(vehicle_state.Time, 2, dtype=torch.long), torch.zeros_like(vehicle_state.Time, dtype=torch.long)))
