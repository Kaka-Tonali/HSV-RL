"""Vectorized direct-surface SAC environment.

This backend is optimized for large-scale GPU training. It mirrors the CPU
`SACControlEnv` task definition but omits full trajectory export and the SMC
baseline rollout so thousands of environments can step in parallel.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

from hsv_rl.env_gpu.config import BatchedEnvConfig, BatchedSACEpisodeMetrics, BatchedSACRewardConfig, BatchedVehicleParams
from hsv_rl.env_gpu.dynamics import batched_actual_moment, batched_step_dynamics, stop_reason_codes
from hsv_rl.env_gpu.reset import sample_sac_piecewise_scenarios, sample_sac_scenarios, vehicle_state_from_scenarios
from hsv_rl.env_gpu.reward import (
    inside_hold_gate,
    inside_success_band,
    tracking_error_deg,
    tracking_error_norm,
    tracking_error_sum_deg,
    compute_sac_reward,
)
from hsv_rl.env_gpu.state import BatchedEnvStep, BatchedVehicleState, where_vehicle_state


DONE_REASON_STRINGS = {
    0: "",
    1: "numerical_stop",
    2: "state_limit",
    3: "time_limit",
    4: "success",
}


class BatchedSACDirectEnv:
    """Torch-native SAC environment pool for direct control-surface commands."""

    state_dim = 22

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
        reward_config: BatchedSACRewardConfig | None = None,
        dtype: torch.dtype = torch.float32,
        seed: int | None = None,
    ) -> None:
        torch_device = torch.device(device)
        self.config = BatchedEnvConfig(
            num_envs=int(num_envs),
            device=torch_device,
            dtype=dtype,
            max_rl_steps=max_rl_steps,
            dynamics_dt=dynamics_dt,
            control_dt=control_dt,
            rl_dt=rl_dt,
            duration=duration,
            delta_limit_deg=delta_limit_deg,
            deterministic=deterministic,
            scenario_mode=scenario_mode,
            action_smoothing=float(max(0.0, min(0.99, action_smoothing))),
            use_actuator_model=bool(use_actuator_model),
            actuator_tau=float(max(actuator_tau, 1e-6)),
            delta_rate_limit_deg_s=float(max(delta_rate_limit_deg_s, 0.0)),
            success_delta_rate_limit_deg_s=float(max(success_delta_rate_limit_deg_s, 0.0)),
            terminate_on_success=terminate_on_success,
            seed=seed,
        )
        self.params = BatchedVehicleParams()
        self.reward_config = reward_config or BatchedSACRewardConfig()
        self.num_envs = self.config.num_envs
        self.device = self.config.device
        self.dtype = self.config.dtype
        self.delta_limit_rad = float(torch.deg2rad(torch.tensor(self.config.delta_limit_deg)).item())
        self.rl_decision_interval = max(1, int(round(self.config.rl_dt / self.config.control_dt)))
        self.vehicle_updates_per_control_step = max(1, int(round(self.config.control_dt / self.config.dynamics_dt)))
        self.success_band_deg = (0.05, 0.01, 0.05)
        self.stable_hold_required = 300
        self.piecewise_switch_step = max(1, int(self.config.max_rl_steps) // 2)
        self._completed_metrics: list[BatchedSACEpisodeMetrics] = []
        self._generator = torch.Generator(device=self.device)
        if seed is not None:
            self._generator.manual_seed(int(seed))
        self._allocate_tensors()
        self.reset()

    def _zeros(self, *shape: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.zeros(*shape, device=self.device, dtype=dtype or self.dtype)

    def _allocate_tensors(self) -> None:
        n = self.num_envs
        self.vehicle_state, self.reference = vehicle_state_from_scenarios(
            sample_sac_scenarios(
                n,
                deterministic=True,
                scenario_mode="fixed",
                device=self.device,
                dtype=self.dtype,
                generator=self._generator,
            )
        )
        self.last_actions = self._zeros(n, 3)
        self.last_deltas_rad = self._zeros(n, 3)
        self.last_delta_rate_deg_s = self._zeros(n, 3)
        self.actual_moment = self._zeros(n, 3)
        self.second_reference = self._zeros(n, 3)
        self.reference_switched = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.prev_errors = self._zeros(n, 3)
        self.prev_error_norm = self._zeros(n)
        self.initial_error_deg = self._zeros(n, 3)
        self.reward_task_scale = self._zeros(n)
        self.rl_step_count = self._zeros(n, dtype=torch.long)
        self.sim_step_count = self._zeros(n, dtype=torch.long)
        self.stable_hold_count = self._zeros(n, dtype=torch.long)
        self.success_step_index = torch.full((n,), -1, device=self.device, dtype=torch.long)
        self.done_reason_code = self._zeros(n, dtype=torch.long)
        self.episode_reward_total = self._zeros(n)
        self.raw_episode_reward_total = self._zeros(n)
        self.metric_count = self._zeros(n)
        self.tracking_error_sum = self._zeros(n)
        self.tracking_error_max = self._zeros(n)
        self.rl_cost_sum = self._zeros(n)
        self.control_effort_sum = self._zeros(n)
        self.delta_rate_sum = self._zeros(n)
        self.saturation_sum = self._zeros(n)
        self.tracking_iae = self._zeros(n)
        self.tracking_itae = self._zeros(n)
        self.max_overshoot_by_axis = self._zeros(n, 3)
        self._last_encoded_state = self._zeros(n, self.state_dim)

    def reset(self) -> torch.Tensor:
        mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self._reset_mask(mask)
        return self._encode_state()

    def reset_done(self, done: torch.Tensor) -> torch.Tensor:
        mask = torch.as_tensor(done, device=self.device, dtype=torch.bool).reshape(-1)
        if mask.numel() != self.num_envs:
            raise ValueError(f"done mask must have shape [{self.num_envs}]")
        if not bool(mask.any().item()):
            return self._last_encoded_state
        previous_states = self._last_encoded_state.clone()
        self._reset_mask(mask)
        reset_states = self._encode_state()
        previous_states[mask] = reset_states[mask]
        self._last_encoded_state = previous_states
        return previous_states

    def pop_completed_metrics(self) -> list[BatchedSACEpisodeMetrics]:
        metrics = self._completed_metrics
        self._completed_metrics = []
        return metrics

    def _reset_mask(self, mask: torch.Tensor) -> None:
        """Reset only environments selected by `mask`, preserving active states."""
        indices = torch.nonzero(mask, as_tuple=False).flatten()
        if indices.numel() == 0:
            return
        if self.config.scenario_mode == "stage3_piecewise":
            scenarios, new_second_reference = sample_sac_piecewise_scenarios(
                int(indices.numel()),
                deterministic=self.config.deterministic,
                scenario_mode=self.config.scenario_mode,
                device=self.device,
                dtype=self.dtype,
                generator=self._generator,
            )
        else:
            scenarios = sample_sac_scenarios(
                int(indices.numel()),
                deterministic=self.config.deterministic,
                scenario_mode=self.config.scenario_mode,
                device=self.device,
                dtype=self.dtype,
                generator=self._generator,
            )
            new_second_reference = scenarios[:, :3] / 57.2958
        new_state, new_reference = vehicle_state_from_scenarios(scenarios)
        current = self.vehicle_state
        self.vehicle_state = BatchedVehicleState(
            Time=current.Time.clone(),
            V=current.V.clone(),
            Alpha=current.Alpha.clone(),
            Beta=current.Beta.clone(),
            Mu=current.Mu.clone(),
            Gamma=current.Gamma.clone(),
            Chi=current.Chi.clone(),
            p=current.p.clone(),
            q=current.q.clone(),
            r=current.r.clone(),
            X=current.X.clone(),
            Y=current.Y.clone(),
            Z=current.Z.clone(),
            Ma=current.Ma.clone(),
            rho=current.rho.clone(),
        )
        for field_name in self.vehicle_state.__dataclass_fields__:
            getattr(self.vehicle_state, field_name)[indices] = getattr(new_state, field_name)
        self.reference[indices] = new_reference
        self.second_reference[indices] = new_second_reference
        self.reference_switched[indices] = False
        self.last_actions[indices] = 0.0
        self.last_deltas_rad[indices] = 0.0
        self.last_delta_rate_deg_s[indices] = 0.0
        self.actual_moment[indices] = 0.0
        errors = tracking_error_deg(self.vehicle_state, self.reference)
        cost = tracking_error_norm(self.vehicle_state, self.reference, self.reward_config)
        self.prev_errors[indices] = errors[indices]
        self.prev_error_norm[indices] = cost[indices]
        self.initial_error_deg[indices] = errors[indices]
        self.reward_task_scale[indices] = torch.clamp(cost[indices], min=self.reward_config.task_scale_floor)
        self.rl_step_count[indices] = 0
        self.sim_step_count[indices] = 0
        self.stable_hold_count[indices] = 0
        self.success_step_index[indices] = -1
        self.done_reason_code[indices] = 0
        self.episode_reward_total[indices] = 0.0
        self.raw_episode_reward_total[indices] = 0.0
        self.metric_count[indices] = 0.0
        self.tracking_error_sum[indices] = 0.0
        self.tracking_error_max[indices] = 0.0
        self.rl_cost_sum[indices] = 0.0
        self.control_effort_sum[indices] = 0.0
        self.delta_rate_sum[indices] = 0.0
        self.saturation_sum[indices] = 0.0
        self.tracking_iae[indices] = 0.0
        self.tracking_itae[indices] = 0.0
        self.max_overshoot_by_axis[indices] = 0.0

    def _apply_piecewise_switch(self, mask: torch.Tensor) -> None:
        """Switch active stage3 environments to their second reference."""
        if self.config.scenario_mode != "stage3_piecewise":
            return
        switch_mask = mask & (~self.reference_switched) & (self.rl_step_count >= self.piecewise_switch_step)
        if not bool(switch_mask.any().item()):
            return
        self.reference = self.reference.clone()
        self.reference[switch_mask] = self.second_reference[switch_mask]
        self.reference_switched[switch_mask] = True
        errors = torch.stack(
            (
                self.reference[:, 0] - self.vehicle_state.Alpha,
                self.reference[:, 1] - self.vehicle_state.Beta,
                self.reference[:, 2] - self.vehicle_state.Mu,
            ),
            dim=-1,
        )
        cost = tracking_error_norm(self.vehicle_state, self.reference, self.reward_config)
        self.prev_errors[switch_mask] = errors[switch_mask]
        self.prev_error_norm[switch_mask] = cost[switch_mask]
        self.reward_task_scale[switch_mask] = torch.clamp(cost[switch_mask], min=self.reward_config.task_scale_floor)
        self.initial_error_deg[switch_mask] = tracking_error_deg(self.vehicle_state, self.reference)[switch_mask]
        self.max_overshoot_by_axis[switch_mask] = 0.0

    def _success_allowed(self, active: torch.Tensor) -> torch.Tensor:
        if self.config.scenario_mode != "stage3_piecewise":
            return active
        return active & self.reference_switched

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
            reward, raw_reward = compute_sac_reward(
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

    def _update_episode_stats(
        self,
        rl_cost: torch.Tensor,
        control_effort: torch.Tensor,
        delta_rate_scalar: torch.Tensor,
        saturated: torch.Tensor,
        active: torch.Tensor,
    ) -> None:
        active_f = active.to(self.dtype)
        err_sum = tracking_error_sum_deg(self.vehicle_state, self.reference)
        self.metric_count = self.metric_count + active_f
        self.tracking_error_sum = self.tracking_error_sum + err_sum * active_f
        self.tracking_error_max = torch.maximum(self.tracking_error_max, err_sum * active_f)
        self.rl_cost_sum = self.rl_cost_sum + rl_cost * active_f
        self.control_effort_sum = self.control_effort_sum + control_effort * active_f
        self.delta_rate_sum = self.delta_rate_sum + delta_rate_scalar * active_f
        self.saturation_sum = self.saturation_sum + saturated.to(self.dtype) * active_f
        self.tracking_iae = self.tracking_iae + rl_cost * self.config.control_dt * active_f
        self.tracking_itae = self.tracking_itae + rl_cost * self.vehicle_state.Time * self.config.control_dt * active_f
        overshoot = torch.clamp(tracking_error_deg(self.vehicle_state, self.reference).abs() - self.initial_error_deg.abs(), min=0.0)
        self.max_overshoot_by_axis = torch.where(active.unsqueeze(-1), torch.maximum(self.max_overshoot_by_axis, overshoot), self.max_overshoot_by_axis)

    def _collect_completed(self, done_mask: torch.Tensor) -> None:
        indices = torch.nonzero(done_mask, as_tuple=False).flatten().detach().cpu().tolist()
        for idx in indices:
            self._completed_metrics.append(self._metrics_for_index(int(idx)))

    def _metrics_for_index(self, idx: int) -> BatchedSACEpisodeMetrics:
        count = max(float(self.metric_count[idx].detach().cpu().item()), 1.0)
        done_code = int(self.done_reason_code[idx].detach().cpu().item())
        done_reason = DONE_REASON_STRINGS.get(done_code, "")
        success = done_code == 4 or int(self.success_step_index[idx].detach().cpu().item()) >= 0
        diverged = done_reason not in ("", "time_limit", "success")
        convergence_time = None
        success_step = int(self.success_step_index[idx].detach().cpu().item())
        if success_step >= 0:
            convergence_time = success_step * self.config.control_dt
        tracking_error_mean = float((self.tracking_error_sum[idx] / count).detach().cpu().item())
        rl_cost_mean = float((self.rl_cost_sum[idx] / count).detach().cpu().item())
        tracking_iae = float(self.tracking_iae[idx].detach().cpu().item())
        overshoot = float(self.max_overshoot_by_axis[idx].sum().detach().cpu().item())
        raw_total = float(self.raw_episode_reward_total[idx].detach().cpu().item())
        abnormal = bool(raw_total < -1000.0 or float(self.tracking_error_max[idx].detach().cpu().item()) > 100.0 or done_reason in {"numerical_stop", "state_limit", "allocator_failure"})
        return BatchedSACEpisodeMetrics(
            total_reward=float(self.episode_reward_total[idx].detach().cpu().item()),
            raw_total_reward=raw_total,
            tracking_error_mean=tracking_error_mean,
            base_tracking_error_mean=tracking_error_mean,
            rl_cost_mean=rl_cost_mean,
            base_cost_mean=rl_cost_mean,
            tracking_iae=tracking_iae,
            base_tracking_iae=tracking_iae,
            tracking_itae=float(self.tracking_itae[idx].detach().cpu().item()),
            base_tracking_itae=float(self.tracking_itae[idx].detach().cpu().item()),
            overshoot_deg=overshoot,
            base_overshoot_deg=overshoot,
            control_effort_mean=float((self.control_effort_sum[idx] / count).detach().cpu().item()),
            delta_rate_mean=float((self.delta_rate_sum[idx] / count).detach().cpu().item()),
            saturation_rate=float((self.saturation_sum[idx] / count).detach().cpu().item()),
            success=success,
            diverged=diverged,
            terminated_early=done_reason not in ("", "time_limit"),
            convergence_time=convergence_time,
            done_reason=done_reason,
            abnormal=abnormal,
        )

    def _encode_state(self) -> torch.Tensor:
        """Encode the 22-D observation used by the SAC policy."""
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
        values: Iterable[torch.Tensor] = (
            torch.clamp(errors[:, 0] * 57.2958 / 20.0, -1.0, 1.0),
            torch.clamp(errors[:, 1] * 57.2958 / 8.0, -1.0, 1.0),
            torch.clamp(errors[:, 2] * 57.2958 / 15.0, -1.0, 1.0),
            torch.clamp(derivatives[:, 0] * 57.2958 / 20.0, -1.0, 1.0),
            torch.clamp(derivatives[:, 1] * 57.2958 / 10.0, -1.0, 1.0),
            torch.clamp(derivatives[:, 2] * 57.2958 / 20.0, -1.0, 1.0),
            torch.clamp(self.reference[:, 0] * 57.2958 / 15.0, -1.0, 1.0),
            torch.clamp(self.reference[:, 1] * 57.2958 / 8.0, -1.0, 1.0),
            torch.clamp(self.reference[:, 2] * 57.2958 / 15.0, -1.0, 1.0),
            torch.clamp(self.vehicle_state.Alpha * 57.2958 / 20.0, -1.0, 1.0),
            torch.clamp(self.vehicle_state.Beta * 57.2958 / 8.0, -1.0, 1.0),
            torch.clamp(self.vehicle_state.Mu * 57.2958 / 30.0, -1.0, 1.0),
            torch.clamp(self.vehicle_state.p / 1.2, -1.0, 1.0),
            torch.clamp(self.vehicle_state.q / 1.2, -1.0, 1.0),
            torch.clamp(self.vehicle_state.r / 1.2, -1.0, 1.0),
            torch.clamp((self.vehicle_state.V - 5000.0) / 1000.0, -1.0, 1.0),
            torch.clamp((self.vehicle_state.Z - 45000.0) / 5000.0, -1.0, 1.0),
            torch.clamp((self.vehicle_state.Ma - 15.0) / 10.0, -1.0, 1.0),
            torch.clamp(self.last_deltas_rad[:, 0] / self.delta_limit_rad, -1.0, 1.0),
            torch.clamp(self.last_deltas_rad[:, 1] / self.delta_limit_rad, -1.0, 1.0),
            torch.clamp(self.last_deltas_rad[:, 2] / self.delta_limit_rad, -1.0, 1.0),
            torch.clamp(self.vehicle_state.Time / max(self.config.duration, self.config.rl_dt), 0.0, 1.0),
        )
        state = torch.stack(tuple(values), dim=-1)
        state = torch.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        self._last_encoded_state = state
        return state
