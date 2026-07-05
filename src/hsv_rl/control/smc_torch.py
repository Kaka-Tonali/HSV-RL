"""Torch batched SMC controller and control allocation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from hsv_rl.control.config import BASE_CONTROLLER_PARAMS, CONTROLLER_PARAMETER_ORDER, DEFAULT_PARAM_SCALES
from hsv_rl.core.batched_params import BatchedVehicleParams
from hsv_rl.core.batched_state import BatchedVehicleState
from hsv_rl.physics.aerodynamics_torch import coefficients_six_dof_fand_m_torch
from hsv_rl.physics.dynamics_torch import batched_actual_moment


RAD = 57.2958


@dataclass
class BatchedControllerParams:
    A_a: torch.Tensor
    B_a: torch.Tensor
    M_a: torch.Tensor
    A_aL: torch.Tensor
    B_aL: torch.Tensor
    M_aL: torch.Tensor
    A_a_eta: torch.Tensor
    B_a_eta: torch.Tensor
    M_a_eta: torch.Tensor


@dataclass
class BatchedSMCState:
    e_alpha_pre: torch.Tensor
    e_beta_pre: torch.Tensor
    e_mu_pre: torch.Tensor
    le_alpha: torch.Tensor
    le_beta: torch.Tensor
    le_mu: torch.Tensor
    s_alpha_0: torch.Tensor
    s_beta_0: torch.Tensor
    s_mu_0: torch.Tensor
    s_alpha: torch.Tensor
    s_beta: torch.Tensor
    s_mu: torch.Tensor
    current_deltas_rad: torch.Tensor

    @classmethod
    def zeros(cls, num_envs: int, *, device: torch.device, dtype: torch.dtype) -> "BatchedSMCState":
        zeros = torch.zeros(num_envs, device=device, dtype=dtype)
        return cls(
            e_alpha_pre=zeros.clone(),
            e_beta_pre=zeros.clone(),
            e_mu_pre=zeros.clone(),
            le_alpha=zeros.clone(),
            le_beta=zeros.clone(),
            le_mu=zeros.clone(),
            s_alpha_0=zeros.clone(),
            s_beta_0=zeros.clone(),
            s_mu_0=zeros.clone(),
            s_alpha=zeros.clone(),
            s_beta=zeros.clone(),
            s_mu=zeros.clone(),
            current_deltas_rad=torch.zeros((num_envs, 3), device=device, dtype=dtype),
        )

    def clone(self) -> "BatchedSMCState":
        return BatchedSMCState(
            e_alpha_pre=self.e_alpha_pre.clone(),
            e_beta_pre=self.e_beta_pre.clone(),
            e_mu_pre=self.e_mu_pre.clone(),
            le_alpha=self.le_alpha.clone(),
            le_beta=self.le_beta.clone(),
            le_mu=self.le_mu.clone(),
            s_alpha_0=self.s_alpha_0.clone(),
            s_beta_0=self.s_beta_0.clone(),
            s_mu_0=self.s_mu_0.clone(),
            s_alpha=self.s_alpha.clone(),
            s_beta=self.s_beta.clone(),
            s_mu=self.s_mu.clone(),
            current_deltas_rad=self.current_deltas_rad.clone(),
        )

    def where(self, mask: torch.Tensor, other: "BatchedSMCState") -> "BatchedSMCState":
        mask = mask.to(dtype=torch.bool)
        mask_2d = mask.unsqueeze(-1)
        return BatchedSMCState(
            e_alpha_pre=torch.where(mask, self.e_alpha_pre, other.e_alpha_pre),
            e_beta_pre=torch.where(mask, self.e_beta_pre, other.e_beta_pre),
            e_mu_pre=torch.where(mask, self.e_mu_pre, other.e_mu_pre),
            le_alpha=torch.where(mask, self.le_alpha, other.le_alpha),
            le_beta=torch.where(mask, self.le_beta, other.le_beta),
            le_mu=torch.where(mask, self.le_mu, other.le_mu),
            s_alpha_0=torch.where(mask, self.s_alpha_0, other.s_alpha_0),
            s_beta_0=torch.where(mask, self.s_beta_0, other.s_beta_0),
            s_mu_0=torch.where(mask, self.s_mu_0, other.s_mu_0),
            s_alpha=torch.where(mask, self.s_alpha, other.s_alpha),
            s_beta=torch.where(mask, self.s_beta, other.s_beta),
            s_mu=torch.where(mask, self.s_mu, other.s_mu),
            current_deltas_rad=torch.where(mask_2d, self.current_deltas_rad, other.current_deltas_rad),
        )


@dataclass
class BatchedSMCOutput:
    deltas_rad: torch.Tensor
    desired_moment: torch.Tensor
    actual_moment: torch.Tensor
    state: BatchedSMCState


def _as_tensor(value, template: torch.Tensor) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=template.dtype, device=template.device)
    if tensor.ndim == 0:
        tensor = tensor.expand_as(template)
    return tensor


def default_batched_controller_params(
    num_envs: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    parameter_state: Mapping[str, float | torch.Tensor] | None = None,
) -> BatchedControllerParams:
    template = torch.zeros(num_envs, device=device, dtype=dtype)
    state = parameter_state or DEFAULT_PARAM_SCALES
    if all(key in state for key in CONTROLLER_PARAMETER_ORDER):
        return BatchedControllerParams(
            A_a=_as_tensor(state["A_a"], template),
            B_a=_as_tensor(state["B_a"], template),
            M_a=_as_tensor(state["M_a"], template),
            A_aL=_as_tensor(state["A_aL"], template),
            B_aL=_as_tensor(state["B_aL"], template),
            M_aL=_as_tensor(state["M_aL"], template),
            A_a_eta=_as_tensor(state["A_a_eta"], template),
            B_a_eta=_as_tensor(state["B_a_eta"], template),
            M_a_eta=_as_tensor(state["M_a_eta"], template),
        )

    gain_scale = _as_tensor(state.get("gain_scale", DEFAULT_PARAM_SCALES["gain_scale"]), template)
    integral_scale = _as_tensor(state.get("integral_scale", DEFAULT_PARAM_SCALES["integral_scale"]), template)
    return BatchedControllerParams(
        A_a=BASE_CONTROLLER_PARAMS["A_a_base"] * gain_scale,
        B_a=BASE_CONTROLLER_PARAMS["B_a_base"] * gain_scale,
        M_a=BASE_CONTROLLER_PARAMS["M_a_base"] * gain_scale,
        A_aL=BASE_CONTROLLER_PARAMS["A_aL_base"] * integral_scale,
        B_aL=BASE_CONTROLLER_PARAMS["B_aL_base"] * integral_scale,
        M_aL=BASE_CONTROLLER_PARAMS["M_aL_base"] * integral_scale,
        A_a_eta=_as_tensor(state.get("A_a_eta", DEFAULT_PARAM_SCALES["A_a_eta"]), template),
        B_a_eta=_as_tensor(state.get("B_a_eta", DEFAULT_PARAM_SCALES["B_a_eta"]), template),
        M_a_eta=_as_tensor(state.get("M_a_eta", DEFAULT_PARAM_SCALES["M_a_eta"]), template),
    )


def batched_allocate_deflections(
    vehicle_state: BatchedVehicleState,
    current_deltas_rad: torch.Tensor,
    desired_moment: torch.Tensor,
    vehicle_params: BatchedVehicleParams,
    delta_limit_rad: float,
) -> torch.Tensor:
    """Torch batch equivalent of `ControlAllocator.calculate_deflections`."""
    linear_rad = torch.as_tensor(0.01 / RAD, dtype=current_deltas_rad.dtype, device=current_deltas_rad.device)
    coeff_base = coefficients_six_dof_fand_m_torch(
        vehicle_state.Ma,
        vehicle_state.Alpha,
        vehicle_state.Beta,
        current_deltas_rad[:, 0],
        current_deltas_rad[:, 1],
        current_deltas_rad[:, 2],
        vehicle_params.c_chord,
        vehicle_params.b_span,
        vehicle_state.V,
        vehicle_state.p,
        vehicle_state.q,
        vehicle_state.r,
    )
    moment_base = coeff_base[:, 3:6]

    columns = []
    for idx in range(3):
        plus = current_deltas_rad.clone()
        minus = current_deltas_rad.clone()
        plus[:, idx] = plus[:, idx] + linear_rad
        minus[:, idx] = minus[:, idx] - linear_rad
        coeff_plus = coefficients_six_dof_fand_m_torch(
            vehicle_state.Ma,
            vehicle_state.Alpha,
            vehicle_state.Beta,
            plus[:, 0],
            plus[:, 1],
            plus[:, 2],
            vehicle_params.c_chord,
            vehicle_params.b_span,
            vehicle_state.V,
            vehicle_state.p,
            vehicle_state.q,
            vehicle_state.r,
        )
        coeff_minus = coefficients_six_dof_fand_m_torch(
            vehicle_state.Ma,
            vehicle_state.Alpha,
            vehicle_state.Beta,
            minus[:, 0],
            minus[:, 1],
            minus[:, 2],
            vehicle_params.c_chord,
            vehicle_params.b_span,
            vehicle_state.V,
            vehicle_state.p,
            vehicle_state.q,
            vehicle_state.r,
        )
        columns.append((coeff_plus[:, 3:6] - coeff_minus[:, 3:6]) / (2.0 * linear_rad))
    k_delta = torch.stack(columns, dim=-1)
    b_delta = moment_base - torch.bmm(k_delta, current_deltas_rad.unsqueeze(-1)).squeeze(-1)

    q_bar = 0.5 * vehicle_state.rho * vehicle_state.V.pow(2)
    moment_to_coeff = torch.stack(
        (
            1.0 / (q_bar * vehicle_params.S * vehicle_params.b_span),
            1.0 / (q_bar * vehicle_params.S * vehicle_params.c_chord),
            1.0 / (q_bar * vehicle_params.S * vehicle_params.b_span),
        ),
        dim=-1,
    )
    desired_coeff = desired_moment * moment_to_coeff
    target_diff = desired_coeff - b_delta
    theoretical = torch.bmm(torch.linalg.pinv(k_delta), target_diff.unsqueeze(-1)).squeeze(-1)
    return torch.clamp(torch.nan_to_num(theoretical, nan=0.0), -float(delta_limit_rad), float(delta_limit_rad))


def _sat_a(value: torch.Tensor, eta: torch.Tensor, limit: float) -> torch.Tensor:
    return torch.clamp(eta * value / float(limit), -1.0, 1.0)


def batched_smc_step(
    vehicle_state: BatchedVehicleState,
    smc_state: BatchedSMCState,
    reference: torch.Tensor,
    vehicle_params: BatchedVehicleParams,
    *,
    controller_params: BatchedControllerParams | None = None,
    dt: float = 0.005,
    delta_limit_rad: float = 30.0 / RAD,
) -> BatchedSMCOutput:
    """Compute one batched SMC control update without advancing dynamics."""
    num_envs = vehicle_state.Alpha.shape[0]
    if controller_params is None:
        controller_params = default_batched_controller_params(
            num_envs,
            device=vehicle_state.Alpha.device,
            dtype=vehicle_state.Alpha.dtype,
        )

    alpha = vehicle_state.Alpha
    beta = vehicle_state.Beta
    mu = vehicle_state.Mu
    p = vehicle_state.p
    q = vehicle_state.q
    r = vehicle_state.r
    time = vehicle_state.Time

    e_alpha = reference[:, 0] - alpha
    e_beta = reference[:, 1] - beta
    e_mu = reference[:, 2] - mu
    de_alpha = (e_alpha - smc_state.e_alpha_pre) / float(dt)
    de_beta = (e_beta - smc_state.e_beta_pre) / float(dt)
    de_mu = (e_mu - smc_state.e_mu_pre) / float(dt)
    le_alpha = smc_state.le_alpha + e_alpha * float(dt)
    le_beta = smc_state.le_beta + e_beta * float(dt)
    le_mu = smc_state.le_mu + e_mu * float(dt)

    cos_alpha = torch.cos(alpha)
    sin_alpha = torch.sin(alpha)
    cos_beta = torch.cos(beta)
    tan_beta = torch.tan(beta)
    safe_cos_beta = torch.where(cos_beta.abs() > 1.0e-9, cos_beta, torch.sign(cos_beta + 1.0e-12) * 1.0e-9)

    f1 = (vehicle_params.Jy - vehicle_params.Jz) * q * r / vehicle_params.Jx
    f2 = (vehicle_params.Jz - vehicle_params.Jx) * p * r / vehicle_params.Jy
    f3 = (vehicle_params.Jx - vehicle_params.Jy) * p * q / vehicle_params.Jz
    f4 = -p * cos_alpha * tan_beta + q - r * sin_alpha * tan_beta
    f5 = p * sin_alpha - r * cos_alpha

    f_back = torch.stack(
        (
            -f1 * cos_alpha * tan_beta
            + f2
            - f3 * sin_alpha * tan_beta
            + f4 * (p * sin_alpha * tan_beta - r * cos_alpha * tan_beta)
            + f5 * (-p * cos_alpha - r * sin_alpha) / safe_cos_beta.pow(2),
            f1 * sin_alpha - f3 * cos_alpha + f4 * (p * cos_alpha + r * sin_alpha),
            f1 * cos_alpha / safe_cos_beta
            + f3 * sin_alpha / safe_cos_beta
            + f4 * (-p * sin_alpha / safe_cos_beta + r * cos_alpha / safe_cos_beta)
            + f5 * (p * cos_alpha * tan_beta / safe_cos_beta + r * sin_alpha * tan_beta / safe_cos_beta),
        ),
        dim=-1,
    )
    zeros = torch.zeros_like(alpha)
    e_back = torch.stack(
        (
            torch.stack((-cos_alpha * tan_beta / vehicle_params.Jx, 1.0 / vehicle_params.Jy + zeros, -sin_alpha * tan_beta / vehicle_params.Jz), dim=-1),
            torch.stack((sin_alpha / vehicle_params.Jx, zeros, -cos_alpha / vehicle_params.Jz), dim=-1),
            torch.stack((cos_alpha / safe_cos_beta / vehicle_params.Jx, zeros, sin_alpha / safe_cos_beta / vehicle_params.Jz), dim=-1),
        ),
        dim=-2,
    )

    s_alpha = controller_params.A_a * e_alpha + de_alpha + controller_params.A_aL * le_alpha + smc_state.s_alpha_0 * torch.exp(-60.0 * time)
    s_beta = controller_params.B_a * e_beta + de_beta + controller_params.B_aL * le_beta + smc_state.s_beta_0 * torch.exp(-60.0 * time)
    s_mu = controller_params.M_a * e_mu + de_mu + controller_params.M_aL * le_mu + smc_state.s_mu_0 * torch.exp(-60.0 * time)

    v_c = torch.stack(
        (
            controller_params.A_aL * e_alpha
            + controller_params.A_a * de_alpha
            + controller_params.A_a_eta * _sat_a(s_alpha, controller_params.A_a_eta, 0.01)
            - smc_state.s_alpha_0 * 60.0 * torch.exp(-60.0 * time),
            controller_params.B_aL * e_beta
            + controller_params.B_a * de_beta
            + controller_params.B_a_eta * _sat_a(s_beta, controller_params.B_a_eta, 0.01)
            - smc_state.s_beta_0 * 60.0 * torch.exp(-60.0 * time),
            controller_params.M_aL * e_mu
            + controller_params.M_a * de_mu
            + controller_params.M_a_eta * _sat_a(s_mu, controller_params.M_a_eta, 0.01)
            - smc_state.s_mu_0 * 60.0 * torch.exp(-60.0 * time),
        ),
        dim=-1,
    )

    rhs = v_c - f_back
    desired_moment = torch.bmm(torch.linalg.pinv(e_back), rhs.unsqueeze(-1)).squeeze(-1)
    desired_moment = torch.nan_to_num(desired_moment, nan=0.0, posinf=1.0e20, neginf=-1.0e20)
    deltas = batched_allocate_deflections(
        vehicle_state,
        smc_state.current_deltas_rad,
        desired_moment,
        vehicle_params,
        delta_limit_rad,
    )
    actual_moment = batched_actual_moment(vehicle_state, deltas, vehicle_params)
    next_state = BatchedSMCState(
        e_alpha_pre=e_alpha,
        e_beta_pre=e_beta,
        e_mu_pre=e_mu,
        le_alpha=le_alpha,
        le_beta=le_beta,
        le_mu=le_mu,
        s_alpha_0=smc_state.s_alpha_0,
        s_beta_0=smc_state.s_beta_0,
        s_mu_0=smc_state.s_mu_0,
        s_alpha=s_alpha,
        s_beta=s_beta,
        s_mu=s_mu,
        current_deltas_rad=deltas,
    )
    return BatchedSMCOutput(deltas_rad=deltas, desired_moment=desired_moment, actual_moment=actual_moment, state=next_state)
