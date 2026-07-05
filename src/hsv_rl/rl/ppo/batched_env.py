"""Vectorized PPO-SMC environment with direct SMC parameter actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from hsv_rl.control.config import BASE_CONTROLLER_PARAMS, DEFAULT_PARAM_SCALES
from hsv_rl.control.smc_torch import BatchedSMCState, batched_smc_step, default_batched_controller_params
from hsv_rl.core.batched_state import where_vehicle_state
from hsv_rl.physics.dynamics_torch import batched_actual_moment, batched_step_dynamics, stop_reason_codes
from hsv_rl.rl.interfaces import BatchedEnvStep
from hsv_rl.rl.torch_env.config import BatchedTrackingEpisodeMetrics, BatchedTrackingRewardConfig
from hsv_rl.rl.torch_env.reward import (
    compute_tracking_reward,
    inside_hold_gate,
    inside_success_band,
    tracking_error_deg,
    tracking_error_norm,
)
from hsv_rl.rl.torch_env.tracking_env import BatchedTrackingEnvBase
from hsv_rl.rl.ppo.parameter_adapter import (
    DIRECT_PARAM_BOUNDS,
    DIRECT_PARAM_ORDER,
    FULL_DIRECT_PARAM_BOUNDS,
    FULL_DIRECT_PARAM_ORDER,
)

RAD = 57.29577951308232


@dataclass
class BatchedPPOEpisodeMetrics(BatchedTrackingEpisodeMetrics):
    relative_reward_mean: float = 0.0
    relative_improvement_mean: float = 0.0
    gain_delta: float = 0.0
    integral_delta: float = 0.0
    A_a_eta_delta: float = 0.0
    B_a_eta_delta: float = 0.0
    M_a_eta_delta: float = 0.0
    gain_scale: float = 1.0
    integral_scale: float = 1.0
    A_a: float = BASE_CONTROLLER_PARAMS["A_a_base"]
    B_a: float = BASE_CONTROLLER_PARAMS["B_a_base"]
    M_a: float = BASE_CONTROLLER_PARAMS["M_a_base"]
    A_aL: float = BASE_CONTROLLER_PARAMS["A_aL_base"]
    B_aL: float = BASE_CONTROLLER_PARAMS["B_aL_base"]
    M_aL: float = BASE_CONTROLLER_PARAMS["M_aL_base"]
    A_a_eta: float = DEFAULT_PARAM_SCALES["A_a_eta"]
    B_a_eta: float = DEFAULT_PARAM_SCALES["B_a_eta"]
    M_a_eta: float = DEFAULT_PARAM_SCALES["M_a_eta"]


class BatchedPPOSMCEnv(BatchedTrackingEnvBase):
    """GPU/torch batch environment where PPO directly selects SMC parameters."""

    state_dim = 20

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        max_rl_steps: int = 200,
        deterministic: bool = False,
        scenario_mode: str = "stage2",
        action_smoothing: float = 0.0,
        use_actuator_model: bool = False,
        actuator_tau: float = 0.08,
        delta_rate_limit_deg_s: float = 120.0,
        success_delta_rate_limit_deg_s: float = 5.0,
        delta_limit_deg: float = 30.0,
        dynamics_dt: float = 0.001,
        control_dt: float = 0.005,
        rl_dt: float = 0.05,
        duration: float = 30.0,
        terminate_on_success: bool = True,
        reward_config: BatchedTrackingRewardConfig | None = None,
        parameter_penalty_weight: float = 0.08,
        parameter_action_mode: Literal["delta", "direct", "full_direct"] = "direct",
        dtype: torch.dtype = torch.float32,
        seed: int | None = None,
    ) -> None:
        if parameter_action_mode == "delta":
            parameter_action_mode = "direct"
        self.parameter_action_mode = parameter_action_mode
        self.state_dim = 24 if parameter_action_mode == "full_direct" else 20
        self.action_dim = len(FULL_DIRECT_PARAM_ORDER) if parameter_action_mode == "full_direct" else len(DIRECT_PARAM_ORDER)
        self.parameter_penalty_weight = float(parameter_penalty_weight)
        super().__init__(
            num_envs=num_envs,
            device=device,
            max_rl_steps=max_rl_steps,
            deterministic=deterministic,
            scenario_mode=scenario_mode,
            action_smoothing=action_smoothing,
            use_actuator_model=use_actuator_model,
            actuator_tau=actuator_tau,
            delta_rate_limit_deg_s=delta_rate_limit_deg_s,
            success_delta_rate_limit_deg_s=success_delta_rate_limit_deg_s,
            delta_limit_deg=delta_limit_deg,
            dynamics_dt=dynamics_dt,
            control_dt=control_dt,
            rl_dt=rl_dt,
            duration=duration,
            terminate_on_success=terminate_on_success,
            reward_config=reward_config,
            dtype=dtype,
            seed=seed,
        )

    def _allocate_tensors(self) -> None:
        super()._allocate_tensors()
        self.smc_state = BatchedSMCState.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        self.last_moment_error = self._zeros(self.num_envs, 3)
        self._set_parameter_state(self._default_parameter_state())

    def _reset_mask(self, mask: torch.Tensor) -> None:
        super()._reset_mask(mask)
        if not hasattr(self, "smc_state"):
            return
        zero_state = BatchedSMCState.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        self.smc_state = zero_state.where(mask, self.smc_state)
        self.last_moment_error[mask] = 0.0
        for key, value in self._default_parameter_state().items():
            getattr(self, key)[mask] = value[mask]
        self._refresh_effective_parameter_state()

    def _default_parameter_state(self) -> dict[str, torch.Tensor]:
        if self.parameter_action_mode == "full_direct":
            defaults = {
                "A_a": BASE_CONTROLLER_PARAMS["A_a_base"],
                "B_a": BASE_CONTROLLER_PARAMS["B_a_base"],
                "M_a": BASE_CONTROLLER_PARAMS["M_a_base"],
                "A_aL": BASE_CONTROLLER_PARAMS["A_aL_base"],
                "B_aL": BASE_CONTROLLER_PARAMS["B_aL_base"],
                "M_aL": BASE_CONTROLLER_PARAMS["M_aL_base"],
                "A_a_eta": DEFAULT_PARAM_SCALES["A_a_eta"],
                "B_a_eta": DEFAULT_PARAM_SCALES["B_a_eta"],
                "M_a_eta": DEFAULT_PARAM_SCALES["M_a_eta"],
            }
            return {
                key: torch.full((self.num_envs,), float(defaults[key]), device=self.device, dtype=self.dtype)
                for key in FULL_DIRECT_PARAM_ORDER
            }
        return {
            key: torch.full((self.num_envs,), float(DEFAULT_PARAM_SCALES[key]), device=self.device, dtype=self.dtype)
            for key in DIRECT_PARAM_ORDER
        }

    def _set_parameter_state(self, parameter_state: dict[str, torch.Tensor]) -> None:
        for key in parameter_state:
            setattr(self, key, parameter_state[key])
        self._refresh_effective_parameter_state()

    def _refresh_effective_parameter_state(self) -> None:
        if self.parameter_action_mode == "full_direct":
            self.gain_scale = (
                self.A_a / BASE_CONTROLLER_PARAMS["A_a_base"]
                + self.B_a / BASE_CONTROLLER_PARAMS["B_a_base"]
                + self.M_a / BASE_CONTROLLER_PARAMS["M_a_base"]
            ) / 3.0
            self.integral_scale = (
                self.A_aL / BASE_CONTROLLER_PARAMS["A_aL_base"]
                + self.B_aL / BASE_CONTROLLER_PARAMS["B_aL_base"]
                + self.M_aL / BASE_CONTROLLER_PARAMS["M_aL_base"]
            ) / 3.0
        else:
            self.A_a = BASE_CONTROLLER_PARAMS["A_a_base"] * self.gain_scale
            self.B_a = BASE_CONTROLLER_PARAMS["B_a_base"] * self.gain_scale
            self.M_a = BASE_CONTROLLER_PARAMS["M_a_base"] * self.gain_scale
            self.A_aL = BASE_CONTROLLER_PARAMS["A_aL_base"] * self.integral_scale
            self.B_aL = BASE_CONTROLLER_PARAMS["B_aL_base"] * self.integral_scale
            self.M_aL = BASE_CONTROLLER_PARAMS["M_aL_base"] * self.integral_scale

    def _direct_parameters_from_actions(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        action_tensor = torch.as_tensor(actions, device=self.device, dtype=self.dtype)
        if action_tensor.ndim == 1:
            action_tensor = action_tensor.unsqueeze(0)
        if action_tensor.shape[0] != self.num_envs:
            raise ValueError(f"actions must have shape [{self.num_envs}, action_dim]")
        if self.parameter_action_mode == "full_direct":
            if action_tensor.shape[1] < len(FULL_DIRECT_PARAM_ORDER):
                raise ValueError(f"full_direct actions must have shape [{self.num_envs}, {len(FULL_DIRECT_PARAM_ORDER)}]")
            clipped = torch.clamp(action_tensor[:, : len(FULL_DIRECT_PARAM_ORDER)], -1.0, 1.0)
            values: dict[str, torch.Tensor] = {}
            for idx, key in enumerate(FULL_DIRECT_PARAM_ORDER):
                low, high = FULL_DIRECT_PARAM_BOUNDS[key]
                values[key] = float(low) + 0.5 * (clipped[:, idx] + 1.0) * float(high - low)
            return values

        if action_tensor.shape[1] < len(DIRECT_PARAM_ORDER):
            action_tensor = torch.nn.functional.pad(action_tensor, (0, len(DIRECT_PARAM_ORDER) - action_tensor.shape[1]))
        clipped = torch.clamp(action_tensor[:, : len(DIRECT_PARAM_ORDER)], -1.0, 1.0)
        values: dict[str, torch.Tensor] = {}
        for idx, key in enumerate(DIRECT_PARAM_ORDER):
            low, high = DIRECT_PARAM_BOUNDS[key]
            values[key] = float(low) + 0.5 * (clipped[:, idx] + 1.0) * float(high - low)
        max_integral = values["gain_scale"] + 0.05
        low, high = DIRECT_PARAM_BOUNDS["integral_scale"]
        values["integral_scale"] = torch.clamp(values["integral_scale"], min=float(low), max=float(high))
        values["integral_scale"] = torch.minimum(values["integral_scale"], max_integral)
        return values

    def _controller_parameter_state(self) -> dict[str, torch.Tensor]:
        order = FULL_DIRECT_PARAM_ORDER if self.parameter_action_mode == "full_direct" else DIRECT_PARAM_ORDER
        return {key: getattr(self, key) for key in order}

    def _apply_actuator_and_limits(self, target_deltas: torch.Tensor, active: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prev_deltas = self.last_deltas_rad.clone()
        if self.config.use_actuator_model:
            max_delta_change = self.config.delta_rate_limit_deg_s * 0.017453292519943295 * self.config.rl_dt
            delta_next = prev_deltas + (self.config.rl_dt / self.config.actuator_tau) * (target_deltas - prev_deltas)
            delta_change = torch.clamp(delta_next - prev_deltas, -max_delta_change, max_delta_change)
            applied_deltas = prev_deltas + delta_change
        elif self.config.action_smoothing > 0.0:
            applied_deltas = self.config.action_smoothing * prev_deltas + (1.0 - self.config.action_smoothing) * target_deltas
        else:
            applied_deltas = target_deltas
        applied_deltas = torch.clamp(applied_deltas, -self.delta_limit_rad, self.delta_limit_rad)
        self.last_deltas_rad = torch.where(active.unsqueeze(-1), applied_deltas, self.last_deltas_rad)
        self.last_delta_rate_deg_s = torch.where(
            active.unsqueeze(-1),
            (self.last_deltas_rad - prev_deltas) / self.config.rl_dt * RAD,
            self.last_delta_rate_deg_s,
        )
        self.last_actions = torch.clamp(self.last_deltas_rad / self.delta_limit_rad, -1.0, 1.0)
        return self.last_deltas_rad, self.last_delta_rate_deg_s.abs().mean(dim=-1)

    def _parameter_deviation_penalty(self) -> torch.Tensor:
        if self.parameter_penalty_weight == 0.0:
            return self._zeros(self.num_envs)
        if self.parameter_action_mode == "full_direct":
            penalty = self._zeros(self.num_envs)
            defaults = {
                "A_a": BASE_CONTROLLER_PARAMS["A_a_base"],
                "B_a": BASE_CONTROLLER_PARAMS["B_a_base"],
                "M_a": BASE_CONTROLLER_PARAMS["M_a_base"],
                "A_aL": BASE_CONTROLLER_PARAMS["A_aL_base"],
                "B_aL": BASE_CONTROLLER_PARAMS["B_aL_base"],
                "M_aL": BASE_CONTROLLER_PARAMS["M_aL_base"],
                "A_a_eta": DEFAULT_PARAM_SCALES["A_a_eta"],
                "B_a_eta": DEFAULT_PARAM_SCALES["B_a_eta"],
                "M_a_eta": DEFAULT_PARAM_SCALES["M_a_eta"],
            }
            for key in FULL_DIRECT_PARAM_ORDER:
                low, high = FULL_DIRECT_PARAM_BOUNDS[key]
                penalty = penalty + (getattr(self, key) - float(defaults[key])).abs() / float(high - low)
            return self.parameter_penalty_weight * penalty

        eta_deviation = (
            (self.A_a_eta - DEFAULT_PARAM_SCALES["A_a_eta"]).abs()
            + (self.B_a_eta - DEFAULT_PARAM_SCALES["B_a_eta"]).abs()
            + (self.M_a_eta - DEFAULT_PARAM_SCALES["M_a_eta"]).abs()
        ) / 0.03
        gain_deviation = (self.gain_scale - DEFAULT_PARAM_SCALES["gain_scale"]).abs()
        integral_deviation = (self.integral_scale - DEFAULT_PARAM_SCALES["integral_scale"]).abs()
        return self.parameter_penalty_weight * (gain_deviation + integral_deviation + 0.3 * eta_deviation)

    def step(self, actions: torch.Tensor) -> BatchedEnvStep:
        self._set_parameter_state(self._direct_parameters_from_actions(actions))
        controller_params = default_batched_controller_params(
            self.num_envs,
            device=self.device,
            dtype=self.dtype,
            parameter_state=self._controller_parameter_state(),
        )

        accumulated_reward = self._zeros(self.num_envs)
        accumulated_raw_reward = self._zeros(self.num_envs)
        done_this_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        step_reason = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        delta_rate_scalar = self._zeros(self.num_envs)
        control_effort = self.last_deltas_rad.abs().sum(dim=-1)
        saturated = (self.last_deltas_rad.abs() > 0.95 * self.delta_limit_rad).any(dim=-1)

        for _ in range(self.rl_decision_interval):
            active = ~done_this_step
            if not bool(active.any().item()):
                break
            smc_output = batched_smc_step(
                self.vehicle_state,
                self.smc_state,
                self.reference,
                self.params,
                controller_params=controller_params,
                dt=self.config.control_dt,
                delta_limit_rad=self.delta_limit_rad,
            )
            applied_deltas, delta_rate_scalar = self._apply_actuator_and_limits(smc_output.deltas_rad, active)
            control_effort = self.last_deltas_rad.abs().sum(dim=-1)
            saturated = (self.last_deltas_rad.abs() > 0.95 * self.delta_limit_rad).any(dim=-1)
            self.actual_moment = batched_actual_moment(self.vehicle_state, applied_deltas, self.params)
            self.last_moment_error = torch.where(
                active.unsqueeze(-1),
                smc_output.desired_moment - self.actual_moment,
                self.last_moment_error,
            )
            reason_after_moment = stop_reason_codes(self.vehicle_state, self.actual_moment)
            for _vehicle_update in range(self.vehicle_updates_per_control_step):
                next_state = batched_step_dynamics(
                    self.vehicle_state,
                    applied_deltas,
                    self.actual_moment,
                    self.params,
                    self.config.dynamics_dt,
                )
                self.vehicle_state = where_vehicle_state(active, next_state, self.vehicle_state)

            self.smc_state = smc_output.state.where(active, self.smc_state)
            self.smc_state.current_deltas_rad = torch.where(active.unsqueeze(-1), self.last_deltas_rad, self.smc_state.current_deltas_rad)
            reason_after_dynamics = stop_reason_codes(self.vehicle_state, self.actual_moment)
            current_reason = torch.where(reason_after_moment != 0, reason_after_moment, reason_after_dynamics)
            current_reason = torch.where(active, current_reason, torch.zeros_like(current_reason))
            self.done_reason_code = torch.where((self.done_reason_code == 0) & (current_reason != 0), current_reason, self.done_reason_code)

            rl_cost = tracking_error_norm(self.vehicle_state, self.reference, self.reward_config)
            band = inside_success_band(self.vehicle_state, self.reference, self.success_band_deg)
            hold_gate = inside_hold_gate(self.vehicle_state, self.reference, self.reward_config)
            success_rate_ok = self.last_delta_rate_deg_s.abs().amax(dim=-1) <= self.config.success_delta_rate_limit_deg_s
            reward, raw_reward = compute_tracking_reward(
                rl_cost=rl_cost,
                prev_error_norm=self.prev_error_norm,
                control_effort=control_effort,
                delta_rate_deg_s=delta_rate_scalar,
                saturated=saturated,
                inside_band=band,
                inside_hold_gate=hold_gate,
                done_reason_code=self.done_reason_code,
                reward_task_scale=self.reward_task_scale,
                delta_limit_rad=self.delta_limit_rad,
                config=self.reward_config,
            )
            raw_reward = raw_reward - self._parameter_deviation_penalty()
            reward = torch.clamp(raw_reward, min=self.reward_config.step_reward_min, max=self.reward_config.step_reward_max)
            active_f = active.to(self.dtype)
            accumulated_reward = accumulated_reward + reward * active_f
            accumulated_raw_reward = accumulated_raw_reward + raw_reward * active_f
            self.episode_reward_total = self.episode_reward_total + reward * active_f
            self.raw_episode_reward_total = self.raw_episode_reward_total + raw_reward * active_f
            self._update_episode_stats(rl_cost, control_effort, delta_rate_scalar, saturated, active)
            self.prev_error_norm = torch.where(active, rl_cost, self.prev_error_norm)
            self.sim_step_count = self.sim_step_count + active.to(torch.long)

            success_gate = active & band & success_rate_ok
            self.stable_hold_count = torch.where(
                success_gate,
                self.stable_hold_count + 1,
                torch.where(active, torch.zeros_like(self.stable_hold_count), self.stable_hold_count),
            )
            success_now = success_gate & (self.stable_hold_count >= self.stable_hold_required)
            first_success = success_now & (self.success_step_index < 0)
            self.success_step_index = torch.where(first_success, self.sim_step_count, self.success_step_index)
            self.done_reason_code = torch.where(success_now, torch.full_like(self.done_reason_code, 4), self.done_reason_code)
            done_now = active & ((current_reason != 0) | (success_now & self.config.terminate_on_success))
            done_this_step = done_this_step | done_now
            step_reason = torch.where((step_reason == 0) & done_now, self.done_reason_code, step_reason)

        self.rl_step_count = self.rl_step_count + 1
        time_limit = (~done_this_step) & (self.rl_step_count >= self.config.max_rl_steps)
        self.done_reason_code = torch.where(time_limit & (self.done_reason_code == 0), torch.full_like(self.done_reason_code, 3), self.done_reason_code)
        done_this_step = done_this_step | time_limit
        step_reason = torch.where((step_reason == 0) & done_this_step, self.done_reason_code, step_reason)

        if bool(done_this_step.any().item()):
            self._collect_completed(done_this_step)

        states = self._encode_state()
        rewards = accumulated_reward / float(max(1, self.rl_decision_interval))
        raw_rewards = accumulated_raw_reward / float(max(1, self.rl_decision_interval))
        infos = {
            "deltas_deg": self.last_deltas_rad * RAD,
            "actual_moment": self.actual_moment,
            "tracking_error_deg": tracking_error_deg(self.vehicle_state, self.reference),
            "control_effort": control_effort,
            "delta_rate": delta_rate_scalar,
            "done_reason_code": step_reason,
            "saturated": saturated.to(self.dtype),
            "success": (step_reason == 4).to(self.dtype),
            "raw_reward": raw_rewards,
            "gain_scale": self.gain_scale,
            "integral_scale": self.integral_scale,
            "A_a": self.A_a,
            "B_a": self.B_a,
            "M_a": self.M_a,
            "A_aL": self.A_aL,
            "B_aL": self.B_aL,
            "M_aL": self.M_aL,
            "A_a_eta": self.A_a_eta,
            "B_a_eta": self.B_a_eta,
            "M_a_eta": self.M_a_eta,
        }
        return BatchedEnvStep(states=states, rewards=rewards, dones=done_this_step, infos=infos)

    def _metrics_for_index(self, idx: int) -> BatchedPPOEpisodeMetrics:
        base = super()._metrics_for_index(idx)
        gain = float(self.gain_scale[idx].detach().cpu().item())
        integral = float(self.integral_scale[idx].detach().cpu().item())
        a_gain = float(self.A_a[idx].detach().cpu().item())
        b_gain = float(self.B_a[idx].detach().cpu().item())
        m_gain = float(self.M_a[idx].detach().cpu().item())
        a_integral = float(self.A_aL[idx].detach().cpu().item())
        b_integral = float(self.B_aL[idx].detach().cpu().item())
        m_integral = float(self.M_aL[idx].detach().cpu().item())
        a_eta = float(self.A_a_eta[idx].detach().cpu().item())
        b_eta = float(self.B_a_eta[idx].detach().cpu().item())
        m_eta = float(self.M_a_eta[idx].detach().cpu().item())
        return BatchedPPOEpisodeMetrics(
            **base.__dict__,
            gain_delta=gain - DEFAULT_PARAM_SCALES["gain_scale"],
            integral_delta=integral - DEFAULT_PARAM_SCALES["integral_scale"],
            A_a_eta_delta=a_eta - DEFAULT_PARAM_SCALES["A_a_eta"],
            B_a_eta_delta=b_eta - DEFAULT_PARAM_SCALES["B_a_eta"],
            M_a_eta_delta=m_eta - DEFAULT_PARAM_SCALES["M_a_eta"],
            gain_scale=gain,
            integral_scale=integral,
            A_a=a_gain,
            B_a=b_gain,
            M_a=m_gain,
            A_aL=a_integral,
            B_aL=b_integral,
            M_aL=m_integral,
            A_a_eta=a_eta,
            B_a_eta=b_eta,
            M_a_eta=m_eta,
        )

    def _encode_state(self) -> torch.Tensor:
        errors = torch.stack(
            (
                self.reference[:, 0] - self.vehicle_state.Alpha,
                self.reference[:, 1] - self.vehicle_state.Beta,
                self.reference[:, 2] - self.vehicle_state.Mu,
            ),
            dim=-1,
        )
        derivatives = torch.where(
            (self.rl_step_count == 0).unsqueeze(-1),
            torch.zeros_like(errors),
            (errors - self.prev_errors) / self.config.rl_dt,
        )
        self.prev_errors = errors
        parameter_state = self._normalized_parameter_state()
        values = (
            torch.clamp(errors[:, 0] * RAD / 20.0, -1.0, 1.0),
            torch.clamp(errors[:, 1] * RAD / 8.0, -1.0, 1.0),
            torch.clamp(errors[:, 2] * RAD / 15.0, -1.0, 1.0),
            torch.clamp(derivatives[:, 0] * RAD / 10.0, -1.0, 1.0),
            torch.clamp(derivatives[:, 1] * RAD / 5.0, -1.0, 1.0),
            torch.clamp(derivatives[:, 2] * RAD / 10.0, -1.0, 1.0),
            torch.clamp(self.vehicle_state.p / 1.2, -1.0, 1.0),
            torch.clamp(self.vehicle_state.q / 1.2, -1.0, 1.0),
            torch.clamp(self.vehicle_state.r / 1.2, -1.0, 1.0),
            torch.clamp(self.smc_state.s_alpha / 1.5, -1.0, 1.0),
            torch.clamp(self.smc_state.s_beta / 1.5, -1.0, 1.0),
            torch.clamp(self.smc_state.s_mu / 1.5, -1.0, 1.0),
            torch.clamp(self.last_moment_error[:, 0] / 5.0e8, -1.0, 1.0),
            torch.clamp(self.last_moment_error[:, 1] / 5.0e8, -1.0, 1.0),
            torch.clamp(self.last_moment_error[:, 2] / 5.0e8, -1.0, 1.0),
            *[parameter_state[:, idx] for idx in range(parameter_state.shape[1])],
        )
        state = torch.stack(values, dim=-1)
        state = torch.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        self._last_encoded_state = state
        return state

    def _normalized_parameter_state(self) -> torch.Tensor:
        values = []
        order = FULL_DIRECT_PARAM_ORDER if self.parameter_action_mode == "full_direct" else DIRECT_PARAM_ORDER
        bounds = FULL_DIRECT_PARAM_BOUNDS if self.parameter_action_mode == "full_direct" else DIRECT_PARAM_BOUNDS
        for key in order:
            low, high = bounds[key]
            tensor = getattr(self, key)
            values.append(torch.clamp(2.0 * (tensor - float(low)) / float(high - low) - 1.0, -1.0, 1.0))
        return torch.stack(values, dim=-1)
