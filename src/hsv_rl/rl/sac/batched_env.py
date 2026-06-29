"""Vectorized direct-surface SAC environment."""

from __future__ import annotations

import torch

from hsv_rl.core.batched_state import where_vehicle_state
from hsv_rl.physics.dynamics_torch import batched_actual_moment, batched_step_dynamics, stop_reason_codes
from hsv_rl.rl.interfaces import BatchedEnvStep
from hsv_rl.rl.torch_env.reward import (
    compute_tracking_reward,
    inside_hold_gate,
    inside_success_band,
    tracking_error_deg,
    tracking_error_norm,
)
from hsv_rl.rl.torch_env.tracking_env import BatchedTrackingEnvBase


class BatchedSACDirectEnv(BatchedTrackingEnvBase):
    """Torch-native SAC environment pool for direct control-surface commands."""

    state_dim = 22

    def step(self, actions: torch.Tensor) -> BatchedEnvStep:
        """Advance all environments by one SAC decision step."""
        action_tensor = torch.as_tensor(actions, device=self.device, dtype=self.dtype)
        if action_tensor.ndim == 1:
            action_tensor = action_tensor.unsqueeze(0)
        if action_tensor.shape[0] != self.num_envs:
            raise ValueError(f"actions must have shape [{self.num_envs}, action_dim]")
        if action_tensor.shape[1] < 3:
            action_tensor = torch.nn.functional.pad(action_tensor, (0, 3 - action_tensor.shape[1]))
        clipped_action = torch.clamp(action_tensor[:, :3], -1.0, 1.0)
        # Policy actions are normalized surface positions. Optional actuator
        # dynamics keep the executed deltas closer to a physical command path.
        target_deltas = clipped_action * self.delta_limit_rad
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
        self.last_deltas_rad = applied_deltas
        self.last_actions = torch.clamp(applied_deltas / self.delta_limit_rad, -1.0, 1.0)
        self.last_delta_rate_deg_s = (applied_deltas - prev_deltas) / self.config.rl_dt * 57.29577951308232
        delta_rate_scalar = self.last_delta_rate_deg_s.abs().mean(dim=-1)
        control_effort = self.last_deltas_rad.abs().sum(dim=-1)
        saturated = (self.last_deltas_rad.abs() > 0.95 * self.delta_limit_rad).any(dim=-1)

        accumulated_reward = self._zeros(self.num_envs)
        accumulated_raw_reward = self._zeros(self.num_envs)
        done_this_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        step_reason = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        for _ in range(self.rl_decision_interval):
            active = ~done_this_step
            if not bool(active.any().item()):
                break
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
            active_f = active.to(self.dtype)
            accumulated_reward = accumulated_reward + reward * active_f
            accumulated_raw_reward = accumulated_raw_reward + raw_reward * active_f
            self.episode_reward_total = self.episode_reward_total + reward * active_f
            self.raw_episode_reward_total = self.raw_episode_reward_total + raw_reward * active_f
            self._update_episode_stats(rl_cost, control_effort, delta_rate_scalar, saturated, active)
            self.prev_error_norm = torch.where(active, rl_cost, self.prev_error_norm)
            self.sim_step_count = self.sim_step_count + active.to(torch.long)

            # Keep success semantics aligned with the CPU environment: tight
            # attitude band, smooth per-axis delta rate, and sustained hold.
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
        self._apply_piecewise_switch(~done_this_step)

        if bool(done_this_step.any().item()):
            self._collect_completed(done_this_step)

        states = self._encode_state()
        rewards = accumulated_reward / float(max(1, self.rl_decision_interval))
        raw_rewards = accumulated_raw_reward / float(max(1, self.rl_decision_interval))
        infos = {
            "deltas_deg": self.last_deltas_rad * 57.29577951308232,
            "actual_moment": self.actual_moment,
            "tracking_error_deg": tracking_error_deg(self.vehicle_state, self.reference),
            "control_effort": control_effort,
            "delta_rate": delta_rate_scalar,
            "inside_hold_gate": inside_hold_gate(self.vehicle_state, self.reference, self.reward_config).to(self.dtype),
            "done_reason_code": step_reason,
            "saturated": saturated.to(self.dtype),
            "success": (step_reason == 4).to(self.dtype),
            "raw_reward": raw_rewards,
        }
        return BatchedEnvStep(states=states, rewards=rewards, dones=done_this_step, infos=infos)
