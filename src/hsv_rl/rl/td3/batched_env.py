"""Vectorized Residual-TD3 environment with batched SMC baseline control."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hsv_rl.control.smc_torch import BatchedSMCState, batched_smc_step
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
from hsv_rl.rl.torch_env.tracking_env import BatchedTrackingEnvBase, DONE_REASON_STRINGS


@dataclass
class BatchedTD3EpisodeMetrics(BatchedTrackingEpisodeMetrics):
    residual_norm_mean: float = 0.0
    residual_norm_max: float = 0.0
    delta_smc_norm_mean: float = 0.0
    residual_to_smc_ratio_mean: float = 0.0
    lambda_residual_mean: float = 0.0


class BatchedResidualTD3Env(BatchedTrackingEnvBase):
    """GPU batch environment for SMC plus TD3 residual surface commands."""

    state_dim = 25

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        residual_limit_deg: tuple[float, float, float] | list[float] = (10.0, 10.0, 10.0),
        fixed_lambda: float = 1.0,
        residual_penalty_weight: float = 0.0,
        include_smc_delta_in_obs: bool = True,
        max_rl_steps: int = 200,
        deterministic: bool = False,
        scenario_mode: str = "stage2",
        action_smoothing: float = 0.0,
        use_actuator_model: bool = True,
        actuator_tau: float = 0.08,
        delta_rate_limit_deg_s: float = 180.0,
        success_delta_rate_limit_deg_s: float = 30.0,
        delta_limit_deg: float = 30.0,
        dynamics_dt: float = 0.001,
        control_dt: float = 0.005,
        rl_dt: float = 0.05,
        duration: float = 30.0,
        terminate_on_success: bool = True,
        reward_config: BatchedTrackingRewardConfig | None = None,
        dtype: torch.dtype = torch.float32,
        seed: int | None = None,
    ) -> None:
        self.fixed_lambda = float(fixed_lambda)
        self.residual_penalty_weight = float(max(residual_penalty_weight, 0.0))
        self.include_smc_delta_in_obs = bool(include_smc_delta_in_obs)
        self._residual_limit_deg_input = tuple(float(v) for v in residual_limit_deg)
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
        self.residual_limit_rad = torch.as_tensor(
            self._residual_limit_deg_input,
            device=self.device,
            dtype=self.dtype,
        ) * 0.017453292519943295
        self.smc_state = BatchedSMCState.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        self.pending_smc_state = BatchedSMCState.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        self.pending_delta_smc_rad = self._zeros(self.num_envs, 3)
        self.last_delta_smc_rad = self._zeros(self.num_envs, 3)
        self.last_delta_residual_rad = self._zeros(self.num_envs, 3)
        self.last_delta_cmd_rad = self._zeros(self.num_envs, 3)
        self.residual_norm_sum = self._zeros(self.num_envs)
        self.residual_norm_max = self._zeros(self.num_envs)
        self.delta_smc_norm_sum = self._zeros(self.num_envs)
        self.residual_to_smc_ratio_sum = self._zeros(self.num_envs)
        self.lambda_residual_sum = self._zeros(self.num_envs)

    def _reset_mask(self, mask: torch.Tensor) -> None:
        super()._reset_mask(mask)
        if not hasattr(self, "smc_state"):
            return
        zero_state = BatchedSMCState.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        self.smc_state = zero_state.where(mask, self.smc_state)
        self.pending_smc_state = zero_state.where(mask, self.pending_smc_state)
        self.pending_delta_smc_rad[mask] = 0.0
        self.last_delta_smc_rad[mask] = 0.0
        self.last_delta_residual_rad[mask] = 0.0
        self.last_delta_cmd_rad[mask] = 0.0
        self.residual_norm_sum[mask] = 0.0
        self.residual_norm_max[mask] = 0.0
        self.delta_smc_norm_sum[mask] = 0.0
        self.residual_to_smc_ratio_sum[mask] = 0.0
        self.lambda_residual_sum[mask] = 0.0
        self._update_pending_smc(mask)

    def _preview_smc(self):
        preview_state = self.smc_state.clone()
        preview_state.current_deltas_rad = self.last_deltas_rad.clone()
        return batched_smc_step(
            self.vehicle_state,
            preview_state,
            self.reference,
            self.params,
            dt=self.config.control_dt,
            delta_limit_rad=self.delta_limit_rad,
        )

    def _update_pending_smc(self, mask: torch.Tensor) -> None:
        output = self._preview_smc()
        self.pending_delta_smc_rad = torch.where(mask.unsqueeze(-1), output.deltas_rad, self.pending_delta_smc_rad)
        self.pending_smc_state = output.state.where(mask, self.pending_smc_state)
        self.last_delta_smc_rad = torch.where(mask.unsqueeze(-1), output.deltas_rad, self.last_delta_smc_rad)

    def _apply_actuator_and_limits(self, delta_cmd: torch.Tensor, active: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prev_deltas = self.last_deltas_rad.clone()
        if self.config.use_actuator_model:
            max_delta_change = self.config.delta_rate_limit_deg_s * 0.017453292519943295 * self.config.rl_dt
            delta_next = prev_deltas + (self.config.rl_dt / self.config.actuator_tau) * (delta_cmd - prev_deltas)
            delta_change = torch.clamp(delta_next - prev_deltas, -max_delta_change, max_delta_change)
            applied_deltas = prev_deltas + delta_change
        elif self.config.action_smoothing > 0.0:
            applied_deltas = self.config.action_smoothing * prev_deltas + (1.0 - self.config.action_smoothing) * delta_cmd
        else:
            applied_deltas = delta_cmd
        applied_deltas = torch.clamp(applied_deltas, -self.delta_limit_rad, self.delta_limit_rad)
        self.last_deltas_rad = torch.where(active.unsqueeze(-1), applied_deltas, self.last_deltas_rad)
        self.last_delta_rate_deg_s = torch.where(
            active.unsqueeze(-1),
            (self.last_deltas_rad - prev_deltas) / self.config.rl_dt * 57.29577951308232,
            self.last_delta_rate_deg_s,
        )
        return self.last_deltas_rad, self.last_delta_rate_deg_s.abs().mean(dim=-1)

    def step(self, actions: torch.Tensor) -> BatchedEnvStep:
        action_tensor = torch.as_tensor(actions, device=self.device, dtype=self.dtype)
        if action_tensor.ndim == 1:
            action_tensor = action_tensor.unsqueeze(0)
        if action_tensor.shape[0] != self.num_envs:
            raise ValueError(f"actions must have shape [{self.num_envs}, action_dim]")
        if action_tensor.shape[1] < 3:
            action_tensor = torch.nn.functional.pad(action_tensor, (0, 3 - action_tensor.shape[1]))
        clipped_action = torch.clamp(action_tensor[:, :3], -1.0, 1.0)
        residual_delta = clipped_action * self.residual_limit_rad.unsqueeze(0)
        lambda_tensor = torch.full((self.num_envs,), self.fixed_lambda, device=self.device, dtype=self.dtype)
        self.last_actions = clipped_action

        accumulated_reward = self._zeros(self.num_envs)
        accumulated_raw_reward = self._zeros(self.num_envs)
        done_this_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        step_reason = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        first_control_update = True
        delta_rate_scalar = self._zeros(self.num_envs)
        control_effort = self.last_deltas_rad.abs().sum(dim=-1)
        saturated = (self.last_deltas_rad.abs() > 0.95 * self.delta_limit_rad).any(dim=-1)

        for _ in range(self.rl_decision_interval):
            active = ~done_this_step
            if not bool(active.any().item()):
                break
            if first_control_update:
                delta_smc = self.pending_delta_smc_rad
                smc_after = self.pending_smc_state
                first_control_update = False
            else:
                output = self._preview_smc()
                delta_smc = output.deltas_rad
                smc_after = output.state
            delta_cmd = delta_smc + lambda_tensor.unsqueeze(-1) * residual_delta
            applied_deltas, delta_rate_scalar = self._apply_actuator_and_limits(delta_cmd, active)
            self.last_delta_smc_rad = torch.where(active.unsqueeze(-1), delta_smc, self.last_delta_smc_rad)
            self.last_delta_residual_rad = torch.where(active.unsqueeze(-1), residual_delta, self.last_delta_residual_rad)
            self.last_delta_cmd_rad = torch.where(active.unsqueeze(-1), delta_cmd, self.last_delta_cmd_rad)
            residual_norm = residual_delta.norm(dim=-1)
            delta_smc_norm = delta_smc.norm(dim=-1)
            residual_to_smc_ratio = residual_norm / (delta_smc_norm + 1e-6)
            control_effort = self.last_deltas_rad.abs().sum(dim=-1)
            saturated = (self.last_deltas_rad.abs() > 0.95 * self.delta_limit_rad).any(dim=-1)

            self.actual_moment = batched_actual_moment(self.vehicle_state, self.last_deltas_rad, self.params)
            reason_after_moment = stop_reason_codes(self.vehicle_state, self.actual_moment)
            for _vehicle_update in range(self.vehicle_updates_per_control_step):
                next_state = batched_step_dynamics(
                    self.vehicle_state,
                    self.last_deltas_rad,
                    self.actual_moment,
                    self.params,
                    self.config.dynamics_dt,
                )
                self.vehicle_state = where_vehicle_state(active, next_state, self.vehicle_state)

            self.smc_state = smc_after.where(active, self.smc_state)
            self.smc_state.current_deltas_rad = torch.where(active.unsqueeze(-1), self.last_deltas_rad, self.smc_state.current_deltas_rad)
            reason_after_dynamics = stop_reason_codes(self.vehicle_state, self.actual_moment)
            current_reason = torch.where(reason_after_moment != 0, reason_after_moment, reason_after_dynamics)
            current_reason = torch.where(active, current_reason, torch.zeros_like(current_reason))
            self.done_reason_code = torch.where((self.done_reason_code == 0) & (current_reason != 0), current_reason, self.done_reason_code)

            rl_cost = tracking_error_norm(self.vehicle_state, self.reference, self.reward_config)
            band = inside_success_band(self.vehicle_state, self.reference, self.success_band_deg)
            hold_gate = inside_hold_gate(self.vehicle_state, self.reference, self.reward_config)
            success_allowed = self._success_allowed(active)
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
            raw_reward = raw_reward - self.residual_penalty_weight * residual_norm.pow(2)
            reward = torch.clamp(raw_reward, self.reward_config.step_reward_min, self.reward_config.step_reward_max)
            active_f = active.to(self.dtype)
            accumulated_reward = accumulated_reward + reward * active_f
            accumulated_raw_reward = accumulated_raw_reward + raw_reward * active_f
            self.episode_reward_total = self.episode_reward_total + reward * active_f
            self.raw_episode_reward_total = self.raw_episode_reward_total + raw_reward * active_f
            self._update_episode_stats(rl_cost, control_effort, delta_rate_scalar, saturated, active)
            self._update_residual_stats(residual_norm, delta_smc_norm, residual_to_smc_ratio, lambda_tensor, active)
            self.prev_error_norm = torch.where(active, rl_cost, self.prev_error_norm)
            self.sim_step_count = self.sim_step_count + active.to(torch.long)

            success_gate = active & band & success_allowed & success_rate_ok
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
        active_after_step = ~done_this_step
        self._apply_piecewise_switch(active_after_step)
        self._update_pending_smc(active_after_step)

        if bool(done_this_step.any().item()):
            self._collect_completed(done_this_step)

        states = self._encode_state()
        rewards = accumulated_reward / float(max(1, self.rl_decision_interval))
        raw_rewards = accumulated_raw_reward / float(max(1, self.rl_decision_interval))
        infos = {
            "deltas_deg": self.last_deltas_rad * 57.29577951308232,
            "delta_smc_deg": self.last_delta_smc_rad * 57.29577951308232,
            "delta_residual_deg": self.last_delta_residual_rad * 57.29577951308232,
            "delta_cmd_deg": self.last_delta_cmd_rad * 57.29577951308232,
            "actual_moment": self.actual_moment,
            "tracking_error_deg": tracking_error_deg(self.vehicle_state, self.reference),
            "control_effort": control_effort,
            "delta_rate": delta_rate_scalar,
            "inside_hold_gate": inside_hold_gate(self.vehicle_state, self.reference, self.reward_config).to(self.dtype),
            "done_reason_code": step_reason,
            "saturated": saturated.to(self.dtype),
            "success": (step_reason == 4).to(self.dtype),
            "raw_reward": raw_rewards,
            "residual_norm": self.last_delta_residual_rad.norm(dim=-1),
            "delta_smc_norm": self.last_delta_smc_rad.norm(dim=-1),
            "residual_to_smc_ratio": self.last_delta_residual_rad.norm(dim=-1) / (self.last_delta_smc_rad.norm(dim=-1) + 1e-6),
            "lambda_residual": lambda_tensor,
        }
        return BatchedEnvStep(states=states, rewards=rewards, dones=done_this_step, infos=infos)

    def _update_residual_stats(
        self,
        residual_norm: torch.Tensor,
        delta_smc_norm: torch.Tensor,
        residual_to_smc_ratio: torch.Tensor,
        lambda_tensor: torch.Tensor,
        active: torch.Tensor,
    ) -> None:
        active_f = active.to(self.dtype)
        self.residual_norm_sum = self.residual_norm_sum + residual_norm * active_f
        self.residual_norm_max = torch.maximum(self.residual_norm_max, residual_norm * active_f)
        self.delta_smc_norm_sum = self.delta_smc_norm_sum + delta_smc_norm * active_f
        self.residual_to_smc_ratio_sum = self.residual_to_smc_ratio_sum + residual_to_smc_ratio * active_f
        self.lambda_residual_sum = self.lambda_residual_sum + lambda_tensor * active_f

    def _metrics_for_index(self, idx: int) -> BatchedTD3EpisodeMetrics:
        base = super()._metrics_for_index(idx)
        count = max(float(self.metric_count[idx].detach().cpu().item()), 1.0)
        return BatchedTD3EpisodeMetrics(
            **base.__dict__,
            residual_norm_mean=float((self.residual_norm_sum[idx] / count).detach().cpu().item()),
            residual_norm_max=float(self.residual_norm_max[idx].detach().cpu().item()),
            delta_smc_norm_mean=float((self.delta_smc_norm_sum[idx] / count).detach().cpu().item()),
            residual_to_smc_ratio_mean=float((self.residual_to_smc_ratio_sum[idx] / count).detach().cpu().item()),
            lambda_residual_mean=float((self.lambda_residual_sum[idx] / count).detach().cpu().item()),
        )

    def _encode_state(self) -> torch.Tensor:
        state = super()._encode_state()
        if not self.include_smc_delta_in_obs:
            return state[:, :22]
        smc_delta = torch.clamp(self.pending_delta_smc_rad / self.delta_limit_rad, -1.0, 1.0)
        state = torch.cat((state[:, :22], smc_delta), dim=-1)
        self._last_encoded_state = state
        return state
